"""Generate a CLR-informed importance matrix for llama-quantize.

Standard imatrix: calibration forward pass → per-row activation norms.
CLR imatrix: per-head eligibility from anatomy → per-row importance weights
that tell the quantizer to give MORE BITS to important heads and FEWER to
dead/low-elig heads.

This is gauge-informed weight quantization: the fiber bundle framework
identifies which attention subspaces carry task-relevant information (via
CLR eligibility), and the quantizer concentrates bit budget there.

The imatrix format is a binary file:
  - n_entries (int32)
  - For each tensor: name_length (int32), name (bytes), n_values (int32),
    values (float32 × n_values)

Usage:
    python -m clr_optimize.imatrix model_name --output clr_imatrix.dat
    llama-quantize model.gguf model-q3.gguf Q3_K_M --imatrix clr_imatrix.dat
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import torch

from clr_optimize.model_info import ModelInfo
from clr_optimize.anatomy import scan as anatomy_scan, AnatomyResult
from clr_optimize.calibration import load_calibration
from clr_optimize.hf_loader import load_hf_text_model, load_tokenizer_like


def generate_clr_imatrix(
    anatomy: AnatomyResult,
    info: ModelInfo,
    *,
    boost_important: float = 2.0,
    suppress_dead: float = 0.1,
) -> dict[str, np.ndarray]:
    """Generate per-tensor importance weights from anatomy eligibility.

    For Q-proj and O-proj: rows/columns corresponding to high-elig heads
    get boosted importance (more bits), dead heads get suppressed (fewer bits).

    For MLP weights: use anatomy eligibility as a per-layer multiplier.

    Returns dict: tensor_name → importance array [n_rows] (same length as
    the tensor's output dimension).
    """
    n_layers = info.n_layers
    n_heads = info.n_heads
    head_dim = info.head_dim
    n_kv = info.n_kv_heads
    d_model = info.d_model
    d_ff = info.d_ff

    imatrix: dict[str, np.ndarray] = {}

    for l_idx in range(n_layers):
        profile = anatomy.profile[l_idx] if anatomy.profile else {}
        layer_elig = abs(profile.get("elig", 0.5))

        # Per-head importance from dead head identification
        dead_heads = set()
        for tier_name in ("ultra_safe", "conservative", "aggressive"):
            for (ll, hh) in anatomy.tiers.get(tier_name, []):
                if ll == l_idx:
                    dead_heads.add(hh)

        # Build per-row importance for Q-proj [n_heads * head_dim, d_model]
        q_importance = np.ones(n_heads * head_dim, dtype=np.float32)
        for h in range(n_heads):
            hs, he = h * head_dim, (h + 1) * head_dim
            if h in dead_heads:
                q_importance[hs:he] = suppress_dead
            elif layer_elig > 0.2:
                q_importance[hs:he] = boost_important

        # O-proj [d_model, n_heads * head_dim] — importance on OUTPUT rows
        # is uniform (every output dim matters), but we use layer elig
        o_importance = np.ones(d_model, dtype=np.float32) * max(0.5, layer_elig)

        # K, V — GQA heads, use layer-level importance
        kv_importance = np.ones(n_kv * head_dim, dtype=np.float32) * max(0.5, layer_elig)

        # MLP — layer-level importance
        gate_importance = np.ones(d_ff, dtype=np.float32) * max(0.5, layer_elig)
        up_importance = np.ones(d_ff, dtype=np.float32) * max(0.5, layer_elig)
        down_importance = np.ones(d_model, dtype=np.float32) * max(0.3, layer_elig * 1.5)

        # Map to GGUF tensor names (Llama-family convention)
        prefix = f"blk.{l_idx}"
        imatrix[f"{prefix}.attn_q.weight"] = q_importance
        imatrix[f"{prefix}.attn_k.weight"] = kv_importance
        imatrix[f"{prefix}.attn_v.weight"] = kv_importance
        imatrix[f"{prefix}.attn_output.weight"] = o_importance
        imatrix[f"{prefix}.ffn_gate.weight"] = gate_importance
        imatrix[f"{prefix}.ffn_up.weight"] = up_importance
        imatrix[f"{prefix}.ffn_down.weight"] = down_importance

    return imatrix


def write_imatrix(imatrix: dict[str, np.ndarray], output_path: str | Path):
    """Write the importance matrix in llama.cpp's binary format."""
    path = Path(output_path)
    with open(path, "wb") as f:
        # Header: n_entries
        f.write(struct.pack("i", len(imatrix)))

        for name, values in imatrix.items():
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("i", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("i", len(values)))
            f.write(values.tobytes())

    print(f"  Wrote {len(imatrix)} tensor importance entries to {path}")
    print(f"  Size: {path.stat().st_size / 1024:.1f} KB")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="HuggingFace model name")
    parser.add_argument("--output", default="clr_imatrix.dat")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--n-cal", type=int, default=8)
    parser.add_argument("--boost", type=float, default=2.0,
                        help="Importance boost for high-elig heads")
    parser.add_argument("--suppress", type=float, default=0.1,
                        help="Importance suppression for dead heads")
    args = parser.parse_args()

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                   "float32": torch.float32}[args.dtype]

    print(f"Generating CLR importance matrix for {args.model}")
    model = load_hf_text_model(args.model, load_kwargs={"torch_dtype": torch_dtype})
    model = model.to(args.device).eval()
    info = ModelInfo(model)

    tokenizer = load_tokenizer_like(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cal, _ = load_calibration(tokenizer, seq_len=128, n_cal=args.n_cal, n_eval=0, seed=42)

    print("  Running anatomy scan...")
    anatomy = anatomy_scan(model, info, cal, args.device)
    n_dead = len(anatomy.dead_heads)
    n_aggressive = len(anatomy.tiers.get("aggressive", []))
    print(f"  Dead: {n_dead}, Aggressive-tier: {n_aggressive}")

    imatrix = generate_clr_imatrix(
        anatomy, info,
        boost_important=args.boost,
        suppress_dead=args.suppress,
    )
    write_imatrix(imatrix, args.output)

    print(f"\nUsage:")
    print(f"  llama-quantize model.gguf model-q3.gguf Q3_K_M --imatrix {args.output}")


if __name__ == "__main__":
    main()
