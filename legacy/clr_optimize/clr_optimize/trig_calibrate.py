"""Calibrate Q/K centers for TriAttention trigonometric self-speculative decoding.

Collects pre-RoPE Q vectors during calibration, computes per-head:
- Q center (mean complex vector per frequency band)
- Mean Resultant Length R (concentration metric)
- Amplitude and phase for trigonometric series

Based on TriAttention (Mao et al., 2025): Q/K concentration in pre-RoPE space
enables attention approximation via trigonometric series in Q-K distance.

Reference: TriAttention: Efficient Long Reasoning with Trigonometric KV Compression
  Mao et al., 2025 — https://github.com/WeianMao/triattention
"""

from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from clr_optimize.model_info import ModelInfo


@dataclass
class TrigHead:
    """Per-head trigonometric calibration data."""
    layer: int
    head: int
    R: float                     # Mean Resultant Length (concentration)
    amplitudes: list[float]      # ||E[q_f]|| per frequency band
    phases: list[float]          # arg(E[q_f]) per frequency band
    n_freq: int                  # number of frequency bands


def calibrate_trig_centers(
    model,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    n_cal_batches: int = 8,
    rope_base: float = 10000.0,
) -> dict[tuple[int, int], TrigHead]:
    """Collect pre-RoPE Q vectors and compute per-head centers.

    Returns dict keyed by (layer_idx, head_idx) -> TrigHead.
    """
    print("  Trig calibration: collecting pre-RoPE Q vectors...")
    layers = list(info.layer_list)
    n_layers = len(layers)
    hd = info.head_dim
    n_freq = hd // 2

    # Accumulate pre-RoPE Q outputs
    q_accum: dict[int, list[torch.Tensor]] = {}
    hooks = []

    for l_idx, layer in enumerate(layers):
        attn = info._get_attn(layer)
        if attn is None or not hasattr(attn, 'q_proj'):
            continue

        layer_hd = info.get_head_dim(layer)

        def make_hook(l=l_idx, head_dim=layer_hd):
            def _hook(mod, inp, out):
                x = out.detach().float().cpu()
                if x.dim() == 3:
                    batch, seq, dim = x.shape
                    if dim % head_dim != 0:
                        return
                    nh = dim // head_dim
                    x = x.reshape(batch * seq, nh, head_dim)
                    # Subsample if too many tokens
                    if x.shape[0] > 4096:
                        idx = torch.randperm(x.shape[0])[:4096]
                        x = x[idx]
                    q_accum.setdefault(l, []).append(x)
            return _hook
        hooks.append(attn.q_proj.register_forward_hook(make_hook()))

    with torch.no_grad():
        for b in cal_batches[:n_cal_batches]:
            model(input_ids=b.to(device), use_cache=False, return_dict=True)

    for h in hooks:
        h.remove()

    # Compute centers and R per (layer, head)
    results: dict[tuple[int, int], TrigHead] = {}
    r_sum = 0.0
    n_total = 0
    n_high_r = 0

    for l_idx, chunks in q_accum.items():
        data = torch.cat(chunks, dim=0)  # [N, n_heads, head_dim]
        N = data.shape[0]
        nh = data.shape[1]

        layer_hd = info.get_head_dim(layers[l_idx])
        layer_n_freq = layer_hd // 2

        for h in range(nh):
            q_h = data[:, h, :]  # [N, head_dim]

            amplitudes = []
            phases = []
            R_per_freq = []

            for f in range(layer_n_freq):
                re = q_h[:, 2 * f]
                im = q_h[:, 2 * f + 1]
                z = torch.complex(re, im)

                mean_z = z.mean()
                mean_norm = z.abs().mean().item()
                R_f = mean_z.abs().item() / max(mean_norm, 1e-8)

                amplitudes.append(mean_z.abs().item())
                phases.append(mean_z.angle().item())
                R_per_freq.append(R_f)

            # Overall R for this head (mean across freq bands)
            R_mean = sum(R_per_freq) / max(len(R_per_freq), 1)

            results[(l_idx, h)] = TrigHead(
                layer=l_idx,
                head=h,
                R=R_mean,
                amplitudes=amplitudes,
                phases=phases,
                n_freq=layer_n_freq,
            )

            r_sum += R_mean
            n_total += 1
            if R_mean > 0.90:
                n_high_r += 1

    mean_R = r_sum / max(n_total, 1)
    print(f"  Trig calibration: {n_total} heads calibrated")
    print(f"  Mean R: {mean_R:.3f}")
    print(f"  Heads with R > 0.90: {n_high_r}/{n_total} ({n_high_r / max(n_total, 1) * 100:.0f}%)")
    print(f"  Heads with R > 0.95: {sum(1 for t in results.values() if t.R > 0.95)}/{n_total}")

    return results


def export_trig_centers(
    results: dict[tuple[int, int], TrigHead],
    output_path: str | Path,
    *,
    R_threshold: float = 0.90,
    rope_base: float = 10000.0,
    rope_base_swa: float = 10000.0,
) -> None:
    """Export trig centers as JSON sidecar for llama.cpp."""
    heads = {}
    n_trig = 0
    for (l_idx, h_idx), th in results.items():
        key = f"{l_idx}.{h_idx}"
        heads[key] = {
            "R": round(th.R, 4),
            "use_trig": th.R > R_threshold,
            "amplitudes": [round(a, 6) for a in th.amplitudes],
            "phases": [round(p, 6) for p in th.phases],
            "n_freq": th.n_freq,
        }
        if th.R > R_threshold:
            n_trig += 1

    data = {
        "heads": heads,
        "R_threshold": R_threshold,
        "rope_base": rope_base,
        "rope_base_swa": rope_base_swa,
        "n_heads_total": len(heads),
        "n_heads_trig": n_trig,
        "mean_R": round(sum(t.R for t in results.values()) / max(len(results), 1), 4),
        "attribution": "TriAttention (Mao et al., 2025) + CLR BKT framework",
    }

    Path(output_path).write_text(json.dumps(data, indent=2))
    print(f"  Wrote trig centers: {output_path}")
    print(f"  {n_trig}/{len(heads)} heads use trig approximation (R > {R_threshold})")
