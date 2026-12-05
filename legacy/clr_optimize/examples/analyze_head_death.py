#!/usr/bin/env python3
"""Gemma 3 4B: Per-head geometry, ablation validation, and SVD pruning.

Measures:
1. Per-head ambient coupling (standard death observable)
2. Per-head tangent coupling (rotation specialist detection)
3. Individual head ablation for precision validation
4. SVD-k compensation quality
5. Mean-compensated pruning quality

This is the 6th model family test of the universal threshold.

Usage:
  python -u exp_gemma3_heads.py
"""
import json
import math
import sys
import time
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, ".")

from clr_optimize.model_info import ModelInfo
from clr_optimize.calibration import load_calibration
from clr_optimize._utils import eval_loss
from clr_optimize.anatomy import scan as anatomy_scan
from clr_optimize.heads import prune_heads


def measure_per_head_tangent(model, info, cal_batches, device, n_batches=8):
    """Measure per-head ambient AND tangent coupling.

    For each head h in each layer l:
      ambient_h = mean cos(write_back_h, residual)   [standard death observable]
      tangent_h = mean ||write_back_tangent_h|| / ||residual||  [rotation magnitude]

    Returns dict[(layer, head)] -> {ambient, tangent, normalized_z}
    """
    print("\n  Measuring per-head tangent coupling...")
    layers = list(info.layer_list)
    n_layers = len(layers)

    head_ambient = defaultdict(list)
    head_tangent = defaultdict(list)
    pre_residuals = {}
    head_handles = []

    for l_idx, layer in enumerate(layers):
        def _capture_pre(mod, inp, l=l_idx):
            pre_residuals[l] = inp[0].detach()
        head_handles.append(layer.register_forward_pre_hook(_capture_pre))

        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue

        def _capture_oproj(mod, inp, out, l=l_idx):
            if len(inp) == 0:
                return
            attn_out = inp[0].detach().float()
            residual = pre_residuals.get(l)
            if residual is None:
                return
            residual = residual.to(attn_out.device).float()
            w = mod.weight.data.float()

            d_in = w.shape[1]
            d_out = w.shape[0]
            hd = info.get_head_dim(layer)
            n_h = d_in // max(hd, 1)

            x_norm = residual.reshape(-1, d_out).norm(dim=-1, keepdim=True).clamp(min=1e-8)
            x_hat = residual.reshape(-1, d_out) / x_norm

            for h_idx in range(n_h):
                s, e = h_idx * hd, (h_idx + 1) * hd
                if e > d_in or e > attn_out.shape[-1]:
                    break
                head_input = attn_out[:, :, s:e]
                w_slice = w[:, s:e]
                head_signal = (head_input @ w_slice.T).reshape(-1, d_out)

                # Ambient: cos(signal, residual)
                cos = F.cosine_similarity(
                    head_signal, residual.reshape(-1, d_out)[:head_signal.shape[0]],
                    dim=-1, eps=1e-8,
                )
                head_ambient[(l, h_idx)].append(float(cos.mean()))

                # Tangent: ||signal - (signal·x̂)x̂|| / ||x||
                x_h = x_hat[:head_signal.shape[0]]
                radial = (head_signal * x_h).sum(dim=-1, keepdim=True) * x_h
                tangent = head_signal - radial
                tang_mag = tangent.norm(dim=-1) / x_norm[:head_signal.shape[0]].squeeze()
                head_tangent[(l, h_idx)].append(float(tang_mag.mean()))

        head_handles.append(o_proj.register_forward_hook(_capture_oproj))

    model.eval()
    with torch.no_grad():
        for b_idx in range(min(n_batches, len(cal_batches))):
            pre_residuals.clear()
            model(input_ids=cal_batches[b_idx].to(device), use_cache=False)

    for h in head_handles:
        h.remove()

    # Aggregate
    results = {}
    tau = info.tau
    for (l, h), vals in head_ambient.items():
        amb = float(np.mean(vals))
        tang = float(np.mean(head_tangent.get((l, h), [0])))
        z = amb * math.sqrt(info.d_model)
        results[(l, h)] = {
            "ambient": round(amb, 6),
            "tangent": round(tang, 6),
            "z_normalized": round(z, 4),
            "ambient_dead": abs(amb) < tau,
            "rotation_specialist": abs(amb) < tau and tang > tau * 2,
            "truly_dead": abs(amb) < tau and tang < tau,
        }

    return results


def ablation_validate(model, info, eval_batches, device, dead_heads, base_loss):
    """Individual head ablation: zero each dead head one at a time, measure loss.

    A head is a true positive if zeroing it causes < 5% of baseline loss increase.
    """
    print(f"\n  Individual head ablation on {len(dead_heads)} dead heads...")
    layers = list(info.layer_list)
    results = []

    for dh in dead_heads:
        l_idx, h_idx = dh["layer"], dh["head"]
        layer = layers[l_idx]
        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue

        hd = info.get_head_dim(layer)
        s, e = h_idx * hd, (h_idx + 1) * hd
        w = o_proj.weight.data

        # Save and zero
        w_saved = w[:, s:e].clone()
        w[:, s:e] = 0

        # Measure
        loss = eval_loss(model, eval_batches, device)
        delta = loss - base_loss
        is_safe = delta < base_loss * 0.05  # <5% baseline = safe

        # Restore
        w[:, s:e] = w_saved

        results.append({
            "layer": l_idx, "head": h_idx,
            "elig": dh["elig"],
            "ablation_delta": round(delta, 6),
            "safe": is_safe,
        })
        print(f"    L{l_idx}H{h_idx}: elig={dh['elig']:+.5f}, "
              f"ablation_delta={delta:+.4f} {'SAFE' if is_safe else 'FALSE POS'}")

    n_safe = sum(1 for r in results if r["safe"])
    precision = n_safe / len(results) if results else 0
    print(f"\n  Ablation precision: {n_safe}/{len(results)} = {precision:.1%}")
    return results, precision


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-3-4b-pt"

    print("=" * 70)
    print(f"GEMMA 3 4B: HEAD GEOMETRY + ABLATION + SVD PRUNING")
    print(f"  Device: {device}")
    print("=" * 70)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\nLoading {model_id} (BF16)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)
    model.eval()

    info = ModelInfo(model)
    print(f"  {info.summary()}")

    # Calibration
    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=16, n_eval=8, seed=42,
    )

    # Baseline
    base_loss = eval_loss(model, eval_batches, device)
    print(f"\n  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")

    # ============================================================
    # 1. Anatomy scan (standard)
    # ============================================================
    anatomy = anatomy_scan(model, info, cal_batches, device)

    # ============================================================
    # 2. Per-head tangent coupling
    # ============================================================
    tangent_data = measure_per_head_tangent(model, info, cal_batches, device)

    # Print per-head results
    print(f"\n  PER-HEAD GEOMETRY:")
    print(f"  {'L':>3s}{'H':>3s} {'ambient':>10s} {'tangent':>10s} {'z':>8s} {'status':>18s}")
    print(f"  " + "-" * 55)

    n_ambient_dead = 0
    n_rotation = 0
    n_truly_dead = 0

    for (l, h), data in sorted(tangent_data.items()):
        status = "TRULY DEAD" if data["truly_dead"] else \
                 "ROTATION SPEC" if data["rotation_specialist"] else \
                 "ambient-dead" if data["ambient_dead"] else "alive"
        if data["ambient_dead"]:
            n_ambient_dead += 1
            if data["rotation_specialist"]:
                n_rotation += 1
            if data["truly_dead"]:
                n_truly_dead += 1
            print(f"  {l:3d}{h:3d} {data['ambient']:>+10.5f} {data['tangent']:>10.5f} "
                  f"{data['z_normalized']:>+8.3f} {status:>18s}")

    n_total = len(tangent_data)
    print(f"\n  Summary ({n_total} total heads):")
    print(f"    Ambient-dead:        {n_ambient_dead} ({n_ambient_dead/n_total*100:.1f}%)")
    print(f"    Rotation specialists: {n_rotation} ({n_rotation/n_ambient_dead*100:.0f}% of dead)"
          if n_ambient_dead > 0 else "")
    print(f"    Truly dead:          {n_truly_dead} ({n_truly_dead/n_total*100:.1f}%)")
    print(f"    τ_death = {info.tau:.6f}, tangent threshold = {info.tau * 2:.6f}")

    # ============================================================
    # 3. Individual head ablation (precision validation)
    # ============================================================
    ablation_results, precision = ablation_validate(
        model, info, eval_batches, device, anatomy.dead_heads, base_loss,
    )

    # ============================================================
    # 4. SVD-k pruning (aggressive tier)
    # ============================================================
    print(f"\n{'=' * 70}")
    print("SVD-32 HEAD PRUNING (aggressive tier)")
    print(f"{'=' * 70}")

    hp = prune_heads(model, info, anatomy, device, tier="aggressive", rank=32)
    post_svd_loss = eval_loss(model, eval_batches, device)
    svd_delta = post_svd_loss - base_loss
    print(f"  Post-SVD loss: {post_svd_loss:.4f} (delta={svd_delta:+.4f})")

    # ============================================================
    # Save results
    # ============================================================
    results = {
        "model": model_id,
        "d_model": info.d_model,
        "n_heads": info.n_heads,
        "n_kv_heads": info.n_kv_heads,
        "head_dim": info.head_dim,
        "n_layers": info.n_layers,
        "tau_death": info.tau,
        "baseline_loss": round(base_loss, 4),
        "baseline_ppl": round(math.exp(base_loss), 2),
        "anatomy_dead_heads": len(anatomy.dead_heads),
        "anatomy_dead_fraction": round(len(anatomy.dead_heads) / (info.n_heads * info.n_layers), 4),
        "tangent_summary": {
            "total_heads": n_total,
            "ambient_dead": n_ambient_dead,
            "rotation_specialists": n_rotation,
            "rotation_pct_of_dead": round(n_rotation / max(n_ambient_dead, 1) * 100, 1),
            "truly_dead": n_truly_dead,
        },
        "ablation_precision": round(precision, 4),
        "ablation_results": ablation_results,
        "svd_pruning": {
            "tier": "aggressive",
            "rank": 32,
            "n_pruned": hp.n_pruned,
            "post_loss": round(post_svd_loss, 4),
            "delta": round(svd_delta, 4),
        },
        "per_head_tangent": {f"L{l}H{h}": d for (l, h), d in tangent_data.items()
                             if d["ambient_dead"]},
    }

    out_path = Path("../results/gemma3_4b_head_experiment.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Results saved: {out_path}")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'=' * 70}")
    print("GEMMA 3 4B HEAD GEOMETRY SUMMARY")
    print(f"{'=' * 70}")
    print(f"  τ_death = {info.tau:.6f} (0.96/√{info.d_model})")
    print(f"  Dead heads: {len(anatomy.dead_heads)}/{info.n_heads * info.n_layers}")
    print(f"  Ablation precision: {precision:.1%}")
    print(f"  Rotation specialists: {n_rotation}/{n_ambient_dead} "
          f"({n_rotation/max(n_ambient_dead,1)*100:.0f}% of dead)")
    print(f"  Truly dead: {n_truly_dead}")
    print(f"  SVD-32 delta: {svd_delta:+.4f}")
    print(f"  Baseline PPL: {math.exp(base_loss):.2f}")


if __name__ == "__main__":
    main()
