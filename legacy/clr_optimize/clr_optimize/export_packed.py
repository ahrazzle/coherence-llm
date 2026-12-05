"""Export CLR-optimized weights in packed RHT format for the Rust runtime.

This bridges the Python optimization pipeline (which validates quality in
float16) to the Rust runtime (which needs actually-packed bit formats).

The export writes:
  - weights_rht.bin: packed RHT-quantized weight data
  - weights_rht.json: metadata (shapes, scales, block_size, bits, seed)
  - config.json, tokenizer.json: copied from HF model
  - clr_meta.json: pipeline metadata
  - runtime_hooks.json: KV/MLP compression config

The Rust binary `clr-run` loads these directly.

Format per weight matrix:
  1. Partition into blocks of block_size (power of 2, default 32)
  2. Per block: scale (f32) stored in metadata
  3. Values: random sign flip -> WHT -> Lloyd-Max quantize -> pack
  4. 3-bit: 8 indices per 3 bytes = 3.0 bits/weight + scale overhead
  5. 4-bit: 2 indices per byte = 4.0 bits/weight + scale overhead
"""

from __future__ import annotations
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from clr_optimize.model_info import ModelInfo
from clr_optimize.anatomy import AnatomyResult


# ---------- Walsh-Hadamard Transform (matching Rust implementation) ----------

def _hadamard_transform(data: np.ndarray) -> np.ndarray:
    """In-place Walsh-Hadamard Transform via butterfly algorithm."""
    n = len(data)
    assert n > 0 and (n & (n - 1)) == 0, f"length must be power of 2, got {n}"
    out = data.copy().astype(np.float32)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x, y = out[j], out[j + h]
                out[j] = x + y
                out[j + h] = x - y
        h *= 2
    out /= math.sqrt(n)
    return out


def _random_sign_flips(data: np.ndarray, seed: int, block_idx: int) -> np.ndarray:
    """Deterministic sign flips matching Rust implementation."""
    rng = np.random.RandomState(seed ^ block_idx)
    signs = rng.randint(0, 2, size=len(data)) * 2 - 1  # +1 or -1
    return data * signs.astype(np.float32), signs


# ---------- Lloyd-Max codebook (matching Rust/Python implementations) ----------

def _build_lloyd_max_codebook(bits: int, std: float = 1.0, n_iter: int = 100) -> np.ndarray:
    """Build Lloyd-Max optimal codebook for N(0, std^2)."""
    n_levels = 2 ** bits
    samples = np.random.RandomState(42).randn(100000).astype(np.float32) * std
    centroids = np.linspace(-3 * std, 3 * std, n_levels).astype(np.float32)
    for _ in range(n_iter):
        dists = np.abs(samples[:, None] - centroids[None, :])
        assignments = dists.argmin(axis=1)
        for i in range(n_levels):
            mask = assignments == i
            if mask.sum() > 0:
                centroids[i] = samples[mask].mean()
    centroids.sort()
    return centroids


def _quantize_to_codebook(values: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Quantize values to nearest codebook entry, return indices."""
    boundaries = (centroids[:-1] + centroids[1:]) / 2
    return np.searchsorted(boundaries, values).astype(np.uint8)


# ---------- Bit packing ----------

def _pack_3bit(indices: np.ndarray) -> bytes:
    """Pack 3-bit indices: 8 values per 3 bytes."""
    out = bytearray()
    n = len(indices)
    for i in range(0, n, 8):
        chunk = indices[i:i+8]
        # Pad to 8
        if len(chunk) < 8:
            chunk = np.pad(chunk, (0, 8 - len(chunk)))
        # Pack 8 x 3-bit values into 24 bits = 3 bytes
        bits = 0
        for j in range(8):
            bits |= (int(chunk[j]) & 0x7) << (j * 3)
        out.append(bits & 0xFF)
        out.append((bits >> 8) & 0xFF)
        out.append((bits >> 16) & 0xFF)
    return bytes(out)


def _pack_4bit(indices: np.ndarray) -> bytes:
    """Pack 4-bit indices: 2 values per byte (nibble packing)."""
    out = bytearray()
    n = len(indices)
    for i in range(0, n, 2):
        lo = int(indices[i]) & 0x0F
        hi = int(indices[i + 1]) & 0x0F if i + 1 < n else 0
        out.append(lo | (hi << 4))
    return bytes(out)


# ---------- Main export ----------

@dataclass
class PackedExportResult:
    export_dir: str
    n_matrices: int
    total_orig_bytes: int
    total_packed_bytes: int
    compression: float
    time: float


def export_packed(
    model,
    tokenizer,
    info: ModelInfo,
    results: dict,
    output_dir: str | Path,
    *,
    anatomy: AnatomyResult | None = None,
    source_model: str = "unknown",
    stages_applied: str = "all",
    runtime_hooks: dict | None = None,
    default_bits: int = 4,
    boundary_bits: int = 8,
    block_size: int = 32,
    seed: int = 42,
) -> PackedExportResult:
    """Export model with RHT-packed weight quantization for the Rust runtime.

    Parameters
    ----------
    default_bits : int
        Weight quantization bits for non-boundary layers (3 or 4).
    boundary_bits : int
        Bits for boundary layers (first 2 + last ceil(n/12)). Use 8 for safety.
    block_size : int
        WHT block size (must be power of 2). 32 is the llama.cpp standard.
    """
    print(f"\n{'=' * 70}")
    print(f"EXPORT: RHT-PACKED FORMAT ({default_bits}-bit, block={block_size})")
    print(f"{'=' * 70}")

    export_dir = Path(output_dir) / "packed_model"
    export_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Per-layer bit allocation (same logic as weights.py)
    n_layers = info.n_layers
    n_boundary_last = max(1, math.ceil(n_layers / 12))
    layer_bits = {}
    for l_idx in range(n_layers):
        is_boundary = (l_idx < 2) or (l_idx >= n_layers - n_boundary_last)
        if is_boundary:
            layer_bits[l_idx] = boundary_bits
        else:
            layer_bits[l_idx] = default_bits

    # Build codebooks
    codebooks = {}
    for bits in set(layer_bits.values()):
        if bits <= 8:
            codebooks[bits] = _build_lloyd_max_codebook(min(bits, 4), std=1.0)

    # Process all weight matrices
    weight_manifest = []
    all_packed_data = bytearray()
    total_orig = 0
    total_packed = 0
    n_matrices = 0

    layers = list(info.layer_list)
    for l_idx, layer in enumerate(layers):
        bits = layer_bits[l_idx]
        mods = info.get_all_weight_modules(layer)

        for mod in mods:
            if not (hasattr(mod, "weight") and mod.weight.dim() == 2):
                continue

            W = mod.weight.data.float().cpu().numpy()
            rows, cols = W.shape
            total_orig += rows * cols * 2  # float16 = 2 bytes

            if bits >= 8:
                # 8-bit: simple absmax, store as int8 + scale per row
                scales = np.abs(W).max(axis=1).clip(min=1e-8) / 127.0
                W_q = np.clip(np.round(W / scales[:, None]), -127, 127).astype(np.int8)
                packed_bytes = W_q.tobytes()
                scale_bytes = scales.astype(np.float32).tobytes()
                entry = {
                    "name": f"layer.{l_idx}.{n_matrices}",
                    "shape": [rows, cols],
                    "bits": 8,
                    "format": "int8_absmax",
                    "data_offset": len(all_packed_data),
                    "data_size": len(packed_bytes),
                    "scale_offset": len(all_packed_data) + len(packed_bytes),
                    "scale_size": len(scale_bytes),
                }
                all_packed_data.extend(packed_bytes)
                all_packed_data.extend(scale_bytes)
                total_packed += len(packed_bytes) + len(scale_bytes)
            else:
                # RHT quantization
                codebook = codebooks[bits]
                n_levels = len(codebook)

                # Pad cols to multiple of block_size
                pad_cols = ((cols + block_size - 1) // block_size) * block_size
                if pad_cols > cols:
                    W_padded = np.zeros((rows, pad_cols), dtype=np.float32)
                    W_padded[:, :cols] = W
                else:
                    W_padded = W

                all_scales = []
                all_indices = []

                for r in range(rows):
                    for b_start in range(0, pad_cols, block_size):
                        block = W_padded[r, b_start:b_start + block_size].copy()
                        block_idx = r * (pad_cols // block_size) + b_start // block_size

                        # Scale
                        scale = float(np.abs(block).max())
                        if scale < 1e-8:
                            scale = 1e-8
                        all_scales.append(scale)
                        block /= scale

                        # Random sign flips
                        block, _ = _random_sign_flips(block, seed, block_idx)

                        # WHT
                        block = _hadamard_transform(block)

                        # Normalize by std for codebook
                        std = float(np.std(block))
                        if std < 1e-8:
                            std = 1e-8
                        block_norm = block / std

                        # Quantize to codebook
                        indices = _quantize_to_codebook(block_norm, codebook)
                        all_indices.append(indices)

                all_indices = np.concatenate(all_indices)
                scales_array = np.array(all_scales, dtype=np.float32)

                # Pack indices
                if bits == 3:
                    packed_bytes = _pack_3bit(all_indices)
                else:  # 4-bit
                    packed_bytes = _pack_4bit(all_indices)

                scale_bytes = scales_array.tobytes()

                entry = {
                    "name": f"layer.{l_idx}.{n_matrices}",
                    "shape": [rows, cols],
                    "padded_cols": pad_cols,
                    "bits": bits,
                    "format": "rht",
                    "block_size": block_size,
                    "seed": seed,
                    "n_levels": n_levels,
                    "codebook": [float(c) for c in codebook],
                    "data_offset": len(all_packed_data),
                    "data_size": len(packed_bytes),
                    "scale_offset": len(all_packed_data) + len(packed_bytes),
                    "scale_size": len(scale_bytes),
                    "n_blocks": len(all_scales),
                }
                all_packed_data.extend(packed_bytes)
                all_packed_data.extend(scale_bytes)
                total_packed += len(packed_bytes) + len(scale_bytes)

            weight_manifest.append(entry)
            n_matrices += 1

        if l_idx % 10 == 0 or l_idx == n_layers - 1:
            elapsed = time.time() - t0
            print(f"  Layer {l_idx}/{n_layers}: {n_matrices} matrices, "
                  f"{total_packed / 1e9:.2f} GB packed ({elapsed:.0f}s)")

    # Write packed data
    data_path = export_dir / "weights_rht.bin"
    data_path.write_bytes(bytes(all_packed_data))

    # Write manifest
    manifest = {
        "format_version": "1.0",
        "source_model": source_model,
        "default_bits": default_bits,
        "boundary_bits": boundary_bits,
        "block_size": block_size,
        "seed": seed,
        "n_matrices": n_matrices,
        "layer_bits": {str(k): v for k, v in layer_bits.items()},
        "matrices": weight_manifest,
    }
    (export_dir / "weights_rht.json").write_text(json.dumps(manifest, indent=2))

    # Save config, tokenizer, metadata (same as regular export)
    model.config.save_pretrained(export_dir)
    tokenizer.save_pretrained(export_dir)

    meta = {
        "pipeline_version": "2.0",
        "package_version": "0.1.0",
        "source_model": source_model,
        "tau": info.tau,
        "stages_applied": stages_applied,
        "results": results,
        "architecture": info.summary(),
        "packed_format": "rht",
        "weight_bits": default_bits,
    }
    (export_dir / "clr_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    if runtime_hooks:
        (export_dir / "runtime_hooks.json").write_text(
            json.dumps(runtime_hooks, indent=2, default=str)
        )

    export_time = time.time() - t0
    compression = total_orig / max(total_packed, 1)

    print(f"\n  Packed export complete:")
    print(f"    Matrices: {n_matrices}")
    print(f"    Original: {total_orig / 1e9:.2f} GB (float16)")
    print(f"    Packed:   {total_packed / 1e9:.2f} GB")
    print(f"    Compression: {compression:.1f}x")
    print(f"    Time: {export_time:.0f}s")
    print(f"    Output: {export_dir}")

    return PackedExportResult(
        export_dir=str(export_dir),
        n_matrices=n_matrices,
        total_orig_bytes=total_orig,
        total_packed_bytes=total_packed,
        compression=round(compression, 1),
        time=round(export_time, 1),
    )
