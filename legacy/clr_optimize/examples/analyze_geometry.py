#!/usr/bin/env python3
"""Deep geometric probe of Gemma 3 4B through the coherence lattice lens.

This goes beyond the standard anatomy scan. We measure:
1. Death threshold validation: τ = 0.96/√d on a NEW model family
2. Per-head ambient + tangent coupling (rotation specialist detection)
3. Layer-level eligibility profile (compression/expansion/output zones)
4. Channel-level tangent scores (MLP rotation structure)
5. Write-back norm spectrum (down_proj column energy distribution)
6. Boundary dynamics (input transducers vs interior oscillators)

This is the 6th model family test of the universal threshold.
Prior: GPT-2 (d=768), GPT-2-Med (d=1024), Qwen2 (d=896),
       SmolLM2 (d=960), OpenLLaMA (d=4096), Qwen3 (d=4096).
Gemma 3: d=2560 — fills the gap between 1024 and 4096.

Usage:
  python -u probe_gemma_geometry.py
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
from clr_optimize._constants import tau_from_d
from clr_optimize._utils import eval_loss


def probe_head_geometry(model, info, cal_batches, device, n_batches=8):
    """Measure per-head ambient AND tangent coupling.

    Ambient: cos(write_back, residual) — standard death observable
    Tangent: ||write_back_tangent|| / ||residual|| — rotation magnitude
    Combined: truly_dead = ambient_dead AND tangent_dead
    """
    print("\n" + "=" * 70)
    print("HEAD-LEVEL GEOMETRY PROBE")
    print(f"  τ_death = 0.96/√{info.d_model} = {info.tau:.6f}")
    print(f"  Heads: {info.n_heads} per layer, {info.n_kv_heads} KV groups")
    print("=" * 70)

    layers = list(info.layer_list)
    n_layers = len(layers)
    head_dim = info.head_dim

    # Hook storage
    head_ambient = defaultdict(list)   # (layer, head) -> list of mean cos values
    head_tangent = defaultdict(list)   # (layer, head) -> list of mean tangent magnitudes
    residuals_pre = {}                  # layer -> tensor

    # Install hooks on o_proj to capture per-head write-back
    hooks = []
    attn_outputs = {}

    for l_idx, layer in enumerate(layers):
        attn = info._get_attn(layer)
        if attn is None:
            continue

        # Hook before the layer to capture residual
        def _pre_hook(mod, inp, _l=l_idx):
            x = inp[0].detach()
            residuals_pre[_l] = x

        # Hook on o_proj to capture the combined attention output
        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue

        def _attn_hook(mod, inp, out, _l=l_idx):
            # inp[0] is the concatenated head outputs before o_proj
            # out is the projected output
            attn_outputs[_l] = out.detach()

        hooks.append(layer.register_forward_pre_hook(_pre_hook))
        hooks.append(o_proj.register_forward_hook(_attn_hook))

    # Run calibration
    model.eval()
    with torch.no_grad():
        for b_idx in range(min(n_batches, len(cal_batches))):
            ids = cal_batches[b_idx].to(device)
            model(input_ids=ids, use_cache=False)

            # For each layer, compute per-head coupling
            for l_idx in range(n_layers):
                if l_idx not in residuals_pre or l_idx not in attn_outputs:
                    continue

                x = residuals_pre[l_idx].float()           # (B, S, d)
                attn_out = attn_outputs[l_idx].float()      # (B, S, d)

                B, S, d = x.shape
                x_flat = x.reshape(-1, d)                   # (B*S, d)
                out_flat = attn_out.reshape(-1, d)           # (B*S, d)

                # x_hat for tangent projection
                x_norm = x_flat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                x_hat = x_flat / x_norm

                # Ambient coupling: cos(attn_output, residual)
                out_norm = out_flat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                cos_sim = (out_flat * x_flat).sum(dim=-1) / (out_norm.squeeze() * x_norm.squeeze())
                ambient = cos_sim.mean().item()
                head_ambient[(l_idx, 'layer')].append(ambient)

                # Tangent magnitude: ||out - (out · x̂) x̂|| / ||x||
                radial = (out_flat * x_hat).sum(dim=-1, keepdim=True) * x_hat
                tangent = out_flat - radial
                tang_mag = tangent.norm(dim=-1) / x_norm.squeeze()
                head_tangent[(l_idx, 'layer')].append(tang_mag.mean().item())

            residuals_pre.clear()
            attn_outputs.clear()

    for h in hooks:
        h.remove()

    # Aggregate
    results = []
    for l_idx in range(n_layers):
        key = (l_idx, 'layer')
        if key in head_ambient:
            amb = np.mean(head_ambient[key])
            tang = np.mean(head_tangent[key])
            is_dead = abs(amb) < info.tau
            is_rotation = is_dead and tang > info.tau * 2  # tangent coupling > 2× death threshold
            truly_dead = is_dead and tang < info.tau

            results.append({
                'layer': l_idx,
                'ambient_elig': round(float(amb), 6),
                'tangent_mag': round(float(tang), 6),
                'ambient_dead': is_dead,
                'rotation_specialist': is_rotation,
                'truly_dead': truly_dead,
                'normalized_ambient': round(float(amb) * math.sqrt(info.d_model), 4),
            })

    # Print results
    n_ambient_dead = sum(1 for r in results if r['ambient_dead'])
    n_rotation = sum(1 for r in results if r['rotation_specialist'])
    n_truly_dead = sum(1 for r in results if r['truly_dead'])

    print(f"\n  LAYER-LEVEL RESULTS (per-layer attn output, not per-head):")
    print(f"  {'L':>3s} {'ambient':>10s} {'tangent':>10s} {'z=√d·amb':>10s} {'status':>20s}")
    print(f"  " + "-" * 56)
    for r in results:
        status = "TRULY DEAD" if r['truly_dead'] else \
                 "ROTATION" if r['rotation_specialist'] else \
                 "ambient-dead" if r['ambient_dead'] else "alive"
        print(f"  {r['layer']:3d} {r['ambient_elig']:>+10.5f} {r['tangent_mag']:>10.5f} "
              f"{r['normalized_ambient']:>+10.4f} {status:>20s}")

    print(f"\n  Summary:")
    print(f"    Ambient-dead layers: {n_ambient_dead}/{n_layers}")
    print(f"    Rotation specialist: {n_rotation}/{n_layers}")
    print(f"    Truly dead (both):   {n_truly_dead}/{n_layers}")
    print(f"    τ_death = {info.tau:.6f}, normalized threshold z = 0.96")

    return results


def probe_channel_geometry(model, info, cal_batches, device, n_batches=4):
    """Measure per-layer MLP channel statistics.

    For each layer: activation sparsity, tangent score distribution,
    write-back norm spectrum.
    """
    print("\n" + "=" * 70)
    print("CHANNEL-LEVEL GEOMETRY PROBE")
    print("=" * 70)

    layers = list(info.layer_list)
    n_layers = len(layers)

    # Collect gate activations and down_proj inputs
    gate_stats = defaultdict(list)
    down_stats = defaultdict(list)

    hooks = []
    for l_idx, layer in enumerate(layers):
        if not hasattr(layer, 'mlp'):
            continue
        mlp = layer.mlp

        # Gate hook
        gate = getattr(mlp, 'gate_proj', None)
        if gate is not None:
            def _gate_hook(mod, inp, out, _l=l_idx):
                g = out.detach().float()
                frac_pos = (g > 0).float().mean().item()
                gate_stats[_l].append(frac_pos)
            hooks.append(gate.register_forward_hook(_gate_hook))

        # Down_proj input hook
        down = getattr(mlp, 'down_proj', None)
        if down is not None:
            def _down_hook(mod, inp, _l=l_idx):
                x = inp[0].detach().float()
                # Per-channel activation magnitude
                act_mag = x.abs().mean(dim=(0, 1))  # (d_ff,)
                down_stats[_l].append(act_mag.cpu())
            hooks.append(down.register_forward_pre_hook(_down_hook))

    model.eval()
    with torch.no_grad():
        for b_idx in range(min(n_batches, len(cal_batches))):
            ids = cal_batches[b_idx].to(device)
            model(input_ids=ids, use_cache=False)

    for h in hooks:
        h.remove()

    # Analyze
    results = []
    for l_idx in range(n_layers):
        if l_idx not in gate_stats:
            continue
        frac_pos = np.mean(gate_stats[l_idx])

        # Down_proj activation spectrum
        if l_idx in down_stats and down_stats[l_idx]:
            act_spectrum = torch.stack(down_stats[l_idx]).mean(dim=0)
            # What fraction of channels carry 90% of the activation energy?
            sorted_acts, _ = act_spectrum.sort(descending=True)
            cumsum = sorted_acts.cumsum(0) / sorted_acts.sum()
            n_90 = int((cumsum < 0.9).sum()) + 1
            n_total = len(act_spectrum)

            # Write-back column norms
            down_mod = getattr(layers[l_idx].mlp, 'down_proj', None)
            if down_mod is not None:
                w = down_mod.weight.data.float().cpu()
                # down_proj: (d_model, d_ff) for Linear
                if w.shape[0] == info.d_model:
                    col_norms = w.norm(dim=0)  # (d_ff,)
                else:
                    col_norms = w.norm(dim=1)  # transposed

                # Tangent score per channel = act_mag × col_norm
                tangent_scores = act_spectrum * col_norms[:len(act_spectrum)]
                ts_median = float(tangent_scores.median())
                ts_mean = float(tangent_scores.mean())

                # How many channels would be rotation specialists?
                threshold_50pct = ts_median * 0.5
                n_rotation = int((tangent_scores > threshold_50pct).sum())
            else:
                ts_median = ts_mean = 0
                n_rotation = 0
                col_norms = None
        else:
            n_90 = n_total = 0
            ts_median = ts_mean = 0
            n_rotation = 0

        results.append({
            'layer': l_idx,
            'gate_frac_pos': round(frac_pos, 4),
            'n_channels': n_total,
            'n_carry_90pct': n_90,
            'concentration': round(n_90 / max(n_total, 1), 4),
            'tangent_score_median': round(ts_median, 6),
            'tangent_score_mean': round(ts_mean, 6),
            'n_rotation_specialists': n_rotation,
        })

    print(f"\n  {'L':>3s} {'gate+':>8s} {'d_ff':>6s} {'90%E':>6s} {'conc':>6s} "
          f"{'ts_med':>10s} {'rot_spec':>10s}")
    print(f"  " + "-" * 52)
    for r in results:
        print(f"  {r['layer']:3d} {r['gate_frac_pos']:>7.1%} {r['n_channels']:>6d} "
              f"{r['n_carry_90pct']:>6d} {r['concentration']:>5.1%} "
              f"{r['tangent_score_median']:>10.4f} {r['n_rotation_specialists']:>10d}")

    return results


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-3-4b-pt"

    print("=" * 70)
    print(f"COHERENCE LATTICE GEOMETRY PROBE: {model_id}")
    print(f"  6th model family test of universal threshold")
    print(f"  Prior: GPT-2, GPT-2-Med, Qwen2, SmolLM2, OpenLLaMA, Qwen3")
    print(f"  Device: {device}")
    print("=" * 70)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\nLoading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Gemma 3 produces NaN in FP16 due to extreme activations. BF16 works.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)
    model.eval()

    info = ModelInfo(model)
    print(f"  {info.summary()}")
    print(f"  τ_death = {info.tau:.6f}")
    print(f"  Expected: 0.96/√{info.d_model} = {0.96/math.sqrt(info.d_model):.6f}")

    # Calibration
    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=16, n_eval=8, seed=42,
    )

    # Baseline
    base_loss = eval_loss(model, eval_batches, device)
    print(f"\n  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")

    # === PROBE 1: Head geometry ===
    head_results = probe_head_geometry(model, info, cal_batches, device)

    # === PROBE 2: Channel geometry ===
    channel_results = probe_channel_geometry(model, info, cal_batches, device)

    # === PROBE 3: Standard anatomy (for comparison) ===
    print("\n" + "=" * 70)
    print("STANDARD ANATOMY SCAN (for comparison)")
    print("=" * 70)
    from clr_optimize.anatomy import scan as anatomy_scan
    anatomy = anatomy_scan(model, info, cal_batches, device)

    # === Save everything ===
    results = {
        "model": model_id,
        "device": device,
        "d_model": info.d_model,
        "n_layers": info.n_layers,
        "n_heads": info.n_heads,
        "n_kv_heads": info.n_kv_heads,
        "head_dim": info.head_dim,
        "d_ff": info.d_ff,
        "tau_death": info.tau,
        "baseline_loss": round(base_loss, 4),
        "baseline_ppl": round(math.exp(base_loss), 2),
        "head_geometry": head_results,
        "channel_geometry": channel_results,
        "anatomy_profile": anatomy.profile,
        "dead_heads_count": len(anatomy.dead_heads),
        "dead_heads_total": info.n_heads * info.n_layers,
        "dead_head_fraction": round(len(anatomy.dead_heads) / (info.n_heads * info.n_layers), 4),
    }

    out_path = Path("../results/gemma3_4b_geometry_probe.json")
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  Results saved: {out_path}")

    # === Summary ===
    print("\n" + "=" * 70)
    print("SUMMARY: GEMMA 3 4B GEOMETRY")
    print("=" * 70)
    print(f"  Model family: Gemma 3 (Google) — NEW, not in validation set")
    print(f"  Architecture: d={info.d_model}, L={info.n_layers}, H={info.n_heads}, "
          f"kv={info.n_kv_heads}, hd={info.head_dim}, ff={info.d_ff}")
    print(f"  τ_death = {info.tau:.6f}")
    print(f"  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
    print(f"  Dead heads (anatomy): {len(anatomy.dead_heads)}/{info.n_heads * info.n_layers} "
          f"({len(anatomy.dead_heads)/(info.n_heads * info.n_layers)*100:.1f}%)")

    n_amb_dead = sum(1 for r in head_results if r['ambient_dead'])
    n_rot = sum(1 for r in head_results if r['rotation_specialist'])
    n_truly = sum(1 for r in head_results if r['truly_dead'])
    print(f"  Layer-level: {n_amb_dead} ambient-dead, {n_rot} rotation, {n_truly} truly dead")

    if channel_results:
        mean_conc = np.mean([r['concentration'] for r in channel_results])
        mean_rot = np.mean([r['n_rotation_specialists'] for r in channel_results])
        print(f"  Channels: {mean_conc:.0%} concentration (90% energy), "
              f"~{mean_rot:.0f} rotation specialists/layer")


if __name__ == "__main__":
    main()
