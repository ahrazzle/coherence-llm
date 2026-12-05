#!/usr/bin/env python3
"""A/B comparison: old uniform channel pruning vs anatomy-guided.

Hypothesis: anatomy-guided channel pruning (elig-modulated batch fraction,
high-elig layer protection, stricter tau for active layers) produces
significantly less quality loss than the old uniform approach.

Old: all non-boundary layers pruned at uniform 5% batch fraction
New: high-elig layers protected or pruned conservatively, low-elig pruned normally

Usage:
  python -u test_channel_pruning_comparison.py                # Qwen2.5-0.5B (fast)
  python -u test_channel_pruning_comparison.py --model 8b     # Qwen3-8B (slower, canonical)
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, ".")

from clr_optimize.model_info import ModelInfo
from clr_optimize.calibration import load_calibration
from clr_optimize.anatomy import scan as anatomy_scan
from clr_optimize.channels import prune_channels
from clr_optimize._utils import eval_loss


def run_comparison(model_id: str):
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print("=" * 70)
    print(f"CHANNEL PRUNING A/B: {model_id}")
    print(f"  Old: uniform batch_frac=5%, no anatomy guidance")
    print(f"  New: anatomy-guided (elig-modulated frac, high-elig protection)")
    print(f"  Device: {device}")
    print("=" * 70)

    # Load
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(device)
    model.eval()
    info = ModelInfo(model)
    print(f"  {info.summary()}")

    # Calibration
    n_cal = 16 if "0.5B" in model_id else 32
    n_eval = 8 if "0.5B" in model_id else 16
    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=n_cal, n_eval=n_eval, seed=42,
    )

    # Baseline
    base_loss = eval_loss(model, eval_batches, device)
    print(f"\n  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")

    # Anatomy (shared between both runs)
    anatomy = anatomy_scan(model, info, cal_batches, device)

    # ================================================================
    # RUN A: OLD — uniform channel pruning (anatomy=None)
    # Channel pruning is structural (changes tensor shapes), so we
    # must reload the model from scratch for Run B.
    # ================================================================
    print("\n" + "=" * 70)
    print("RUN A: UNIFORM CHANNEL PRUNING (no anatomy)")
    print("=" * 70)

    t0 = time.time()
    result_old = prune_channels(model, info, cal_batches, device, anatomy=None)
    loss_old = eval_loss(model, eval_batches, device)
    delta_old = loss_old - base_loss
    time_old = time.time() - t0

    print(f"\n  OLD RESULT:")
    print(f"    Loss:     {loss_old:.4f} (delta={delta_old:+.4f}, {delta_old/base_loss*100:+.1f}%)")
    print(f"    PPL:      {math.exp(loss_old):.2f}")
    print(f"    Removed:  {result_old.n_dead_channels}/{result_old.n_total_channels} "
          f"({result_old.dead_pct}%)")
    print(f"    BB saved: {result_old.n_backbone_saved}")
    print(f"    Batches:  {result_old.batches}")
    print(f"    Time:     {time_old:.1f}s")

    # ================================================================
    # RELOAD — structural pruning changes shapes, must reload fresh.
    # Aggressively free memory first (8B models are tight on MPS).
    # ================================================================
    print("\n  Freeing old model and reloading for Run B...")
    del model, info
    import gc
    gc.collect()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    import time as _time; _time.sleep(2)  # let MPS reclaim

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(device)
    model.eval()
    info = ModelInfo(model)

    # Verify reload
    reload_loss = eval_loss(model, eval_batches, device)
    assert abs(reload_loss - base_loss) < 0.01, \
        f"Reload failed: {reload_loss:.4f} vs baseline {base_loss:.4f}"
    print(f"  Reloaded loss: {reload_loss:.4f} (matches baseline)")

    # ================================================================
    # RUN B: NEW — anatomy-guided channel pruning
    # ================================================================
    print("\n" + "=" * 70)
    print("RUN B: ANATOMY-GUIDED CHANNEL PRUNING")
    print("=" * 70)

    t0 = time.time()
    result_new = prune_channels(model, info, cal_batches, device, anatomy=anatomy)
    loss_new = eval_loss(model, eval_batches, device)
    delta_new = loss_new - base_loss
    time_new = time.time() - t0

    print(f"\n  NEW RESULT:")
    print(f"    Loss:     {loss_new:.4f} (delta={delta_new:+.4f}, {delta_new/base_loss*100:+.1f}%)")
    print(f"    PPL:      {math.exp(loss_new):.2f}")
    print(f"    Removed:  {result_new.n_dead_channels}/{result_new.n_total_channels} "
          f"({result_new.dead_pct}%)")
    print(f"    BB saved: {result_new.n_backbone_saved}")
    print(f"    Batches:  {result_new.batches}")
    print(f"    Time:     {time_new:.1f}s")

    # ================================================================
    # COMPARISON
    # ================================================================
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(f"{'Metric':<30} {'Old (uniform)':>15} {'New (anatomy)':>15} {'Change':>15}")
    print("-" * 75)
    print(f"{'Delta loss':<30} {delta_old:>+15.4f} {delta_new:>+15.4f} "
          f"{(1 - delta_new/delta_old)*100 if delta_old != 0 else 0:>+14.1f}%")
    print(f"{'Channels removed':<30} {result_old.n_dead_channels:>15d} "
          f"{result_new.n_dead_channels:>15d} "
          f"{result_new.n_dead_channels - result_old.n_dead_channels:>+15d}")
    print(f"{'Dead %':<30} {result_old.dead_pct:>14.1f}% {result_new.dead_pct:>14.1f}%")
    print(f"{'Backbone saved':<30} {result_old.n_backbone_saved:>15d} "
          f"{result_new.n_backbone_saved:>15d}")
    print(f"{'Time':<30} {time_old:>14.1f}s {time_new:>14.1f}s")

    if delta_old > 0 and delta_new > 0:
        quality_per_channel_old = delta_old / max(result_old.n_dead_channels, 1)
        quality_per_channel_new = delta_new / max(result_new.n_dead_channels, 1)
        print(f"\n  Quality cost per channel removed:")
        print(f"    Old: {quality_per_channel_old:.6f} delta/channel")
        print(f"    New: {quality_per_channel_new:.6f} delta/channel")
        if quality_per_channel_old > 0:
            print(f"    Efficiency gain: {(1 - quality_per_channel_new/quality_per_channel_old)*100:+.1f}%")

    # Save
    results = {
        "model": model_id,
        "device": device,
        "baseline_loss": round(base_loss, 4),
        "baseline_ppl": round(math.exp(base_loss), 2),
        "old_uniform": {
            "loss": round(loss_old, 4),
            "delta": round(delta_old, 4),
            "delta_pct": round(delta_old / base_loss * 100, 2),
            "ppl": round(math.exp(loss_old), 2),
            "channels_removed": result_old.n_dead_channels,
            "channels_total": result_old.n_total_channels,
            "dead_pct": result_old.dead_pct,
            "backbone_saved": result_old.n_backbone_saved,
            "batches": result_old.batches,
            "time": round(time_old, 1),
        },
        "new_anatomy_guided": {
            "loss": round(loss_new, 4),
            "delta": round(delta_new, 4),
            "delta_pct": round(delta_new / base_loss * 100, 2),
            "ppl": round(math.exp(loss_new), 2),
            "channels_removed": result_new.n_dead_channels,
            "channels_total": result_new.n_total_channels,
            "dead_pct": result_new.dead_pct,
            "backbone_saved": result_new.n_backbone_saved,
            "batches": result_new.batches,
            "time": round(time_new, 1),
        },
    }
    if delta_old > 0:
        improvement = (1 - delta_new / delta_old) * 100
        results["improvement_pct"] = round(improvement, 1)

    safe_name = model_id.replace("/", "_")
    out_path = Path(f"../results/{safe_name}_channel_pruning_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Results saved: {out_path}")


if __name__ == "__main__":
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        model_arg = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else "0.5b"
    else:
        model_arg = "0.5b"

    models = {
        "0.5b": "Qwen/Qwen2.5-0.5B",
        "8b": "Qwen/Qwen3-8B",
    }
    model_id = models.get(model_arg.lower(), model_arg)
    run_comparison(model_id)
