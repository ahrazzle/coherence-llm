#!/usr/bin/env python3
"""A/B comparison: old uniform wquant vs new role-aware on Qwen3-8B.

Compares at min_bits=4 for fair comparison against stored baseline:
  Old:  uniform 4-bit, GPTQ, single-scale → delta=+0.3393
  New:  role-aware (attn/read=4b, write=6b), dual-scale, pre-computed codebook

Also runs at default min_bits (safe_bit_floor) for the quality-safe version.

Usage:
  python -u test_qwen3_8b_comparison.py           # wquant-only comparison
  python -u test_qwen3_8b_comparison.py --full     # full pipeline comparison
"""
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
from clr_optimize.weights import (
    quantize_weights, _allocate_weight_bits, safe_bit_floor, LayerQuantPolicy,
)
from clr_optimize._utils import eval_loss


def main():
    full_pipeline = "--full" in sys.argv
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print("=" * 70)
    print("QWEN3-8B: ROLE-AWARE WEIGHT QUANTIZATION COMPARISON")
    print("=" * 70)
    print(f"  Device: {device}")
    print(f"  Mode: {'full pipeline' if full_pipeline else 'wquant-only'}")

    # Load stored baseline
    baseline_path = Path("../results/qwen3_8b_full_pipeline.json")
    if baseline_path.exists():
        with open(baseline_path) as f:
            old_results = json.load(f)
        old_wquant = old_results.get("wquant", {})
        print(f"\n  OLD BASELINE (stored):")
        print(f"    Loss:        {old_results['baseline']['loss']:.4f}")
        print(f"    wquant delta: +{old_wquant.get('delta', 'N/A')}")
        print(f"    wquant bits:  {old_wquant.get('avg_bits', 'N/A')} avg")
        print(f"    Compression:  {old_wquant.get('compression', 'N/A')}x")
        print(f"    Method:       GPTQ ({old_wquant.get('n_gptq', 0)}) + absmax ({old_wquant.get('n_simple_absmax', 0)})")
    else:
        old_results = None
        print("  (No stored baseline found)")

    # Load model
    print(f"\nLoading Qwen/Qwen3-8B...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    info = ModelInfo(model)
    print(f"  {info.summary()}")

    # What would safe_bit_floor give?
    n_params = sum(p.numel() for p in model.parameters())
    default_min = safe_bit_floor(n_params)
    print(f"  safe_bit_floor({n_params/1e9:.1f}B) = {default_min}")

    # Calibration
    print("\nLoading calibration data...")
    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=32, n_eval=16, seed=42,
    )

    # Baseline loss
    print("\nMeasuring baseline...")
    base_loss = eval_loss(model, eval_batches, device)
    print(f"  Baseline loss: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")

    # Anatomy scan
    anatomy = anatomy_scan(model, info, cal_batches, device)

    # Show policy for min_bits=4 (fair comparison)
    print("\n" + "=" * 70)
    print("POLICY PREVIEW")
    print("=" * 70)

    for label, mb in [("min_bits=4 (fair A/B)", 4), (f"min_bits={default_min} (safe default)", default_min)]:
        policies = _allocate_weight_bits(info, anatomy, min_bits=mb)
        sample = next((p for p in policies.values() if not p.is_boundary), None)
        n_boundary = sum(1 for p in policies.values() if p.is_boundary)
        if sample:
            print(f"\n  {label}:")
            print(f"    Interior: attn={sample.attn_bits}b, ffn_read={sample.ffn_read_bits}b, "
                  f"ffn_write={sample.ffn_write_bits}b")
            print(f"    Boundary: {n_boundary} layers at 8b")

    # ============================================================
    # RUN: Role-aware at min_bits=4 (fair comparison vs old baseline)
    # ============================================================
    print("\n" + "=" * 70)
    print("RUN 1: ROLE-AWARE @ min_bits=4 (fair comparison)")
    print("=" * 70)

    # Need a fresh model copy for each run
    import copy

    # Save original state for second run
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    wq_4 = quantize_weights(
        model, info, cal_batches, eval_batches, device,
        anatomy=anatomy,
        min_bits=4,
    )
    post_loss_4 = eval_loss(model, eval_batches, device)
    delta_4 = post_loss_4 - base_loss
    elapsed_4 = time.time() - t0

    print(f"\n  === ROLE-AWARE (4/4/6) RESULTS ===")
    print(f"  Loss:        {post_loss_4:.4f} (delta={delta_4:+.4f})")
    print(f"  PPL:         {math.exp(post_loss_4):.2f}")
    print(f"  Eff bits:    {wq_4.effective_bits}")
    print(f"  Compression: {wq_4.compression}x ({wq_4.savings_pct}% savings)")
    print(f"  Time:        {elapsed_4:.1f}s")

    if old_results:
        old_delta = old_results["wquant"]["delta"]
        improvement = ((old_delta - delta_4) / old_delta) * 100
        print(f"\n  vs OLD BASELINE:")
        print(f"    Old delta:   +{old_delta:.4f}")
        print(f"    New delta:   {delta_4:+.4f}")
        print(f"    Improvement: {improvement:+.1f}% less quality loss")
        print(f"    Old compress: {old_results['wquant']['compression']}x")
        print(f"    New compress: {wq_4.compression}x")

    # ============================================================
    # RUN 2: Role-aware at safe default (quality-safe version)
    # ============================================================
    if default_min != 4:
        print("\n" + "=" * 70)
        print(f"RUN 2: ROLE-AWARE @ min_bits={default_min} (safe default)")
        print("=" * 70)

        # Restore original weights
        model.load_state_dict(orig_state)

        t0 = time.time()
        wq_safe = quantize_weights(
            model, info, cal_batches, eval_batches, device,
            anatomy=anatomy,
            # min_bits=0 means auto-detect via safe_bit_floor
        )
        post_loss_safe = eval_loss(model, eval_batches, device)
        delta_safe = post_loss_safe - base_loss
        elapsed_safe = time.time() - t0

        print(f"\n  === ROLE-AWARE (safe default) RESULTS ===")
        print(f"  Loss:        {post_loss_safe:.4f} (delta={delta_safe:+.4f})")
        print(f"  PPL:         {math.exp(post_loss_safe):.2f}")
        print(f"  Eff bits:    {wq_safe.effective_bits}")
        print(f"  Compression: {wq_safe.compression}x ({wq_safe.savings_pct}% savings)")
        print(f"  Time:        {elapsed_safe:.1f}s")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Config':<35} {'Delta':>10} {'Compress':>10} {'Eff bits':>10}")
    print("-" * 70)
    if old_results:
        print(f"{'Old uniform GPTQ (stored)':<35} {'+' + str(old_results['wquant']['delta']):>10} "
              f"{str(old_results['wquant']['compression']) + 'x':>10} "
              f"{str(old_results['wquant']['effective_bits']):>10}")
    print(f"{'New role-aware 4/4/6':<35} {delta_4:>+10.4f} "
          f"{str(wq_4.compression) + 'x':>10} "
          f"{str(wq_4.effective_bits):>10}")
    if default_min != 4:
        print(f"{'New role-aware (safe default)':<35} {delta_safe:>+10.4f} "
              f"{str(wq_safe.compression) + 'x':>10} "
              f"{str(wq_safe.effective_bits):>10}")

    # Save results
    results = {
        "model": "Qwen/Qwen3-8B",
        "device": device,
        "baseline_loss": round(base_loss, 4),
        "baseline_ppl": round(math.exp(base_loss), 2),
        "old_stored": old_results["wquant"] if old_results else None,
        "new_role_aware_4b": {
            "min_bits": 4,
            "policy": "attn=4, ffn_read=4, ffn_write=6",
            "loss": round(post_loss_4, 4),
            "delta": round(delta_4, 4),
            "ppl": round(math.exp(post_loss_4), 2),
            "effective_bits": wq_4.effective_bits,
            "compression": wq_4.compression,
            "savings_pct": wq_4.savings_pct,
            "time": round(elapsed_4, 1),
        },
    }
    if default_min != 4:
        results["new_role_aware_safe"] = {
            "min_bits": default_min,
            "policy": f"attn={default_min}, ffn_read={default_min}, ffn_write={min(8, default_min+2)}",
            "loss": round(post_loss_safe, 4),
            "delta": round(delta_safe, 4),
            "ppl": round(math.exp(post_loss_safe), 2),
            "effective_bits": wq_safe.effective_bits,
            "compression": wq_safe.compression,
            "savings_pct": wq_safe.savings_pct,
            "time": round(elapsed_safe, 1),
        }

    out_path = Path("../results/qwen3_8b_role_aware_comparison.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Results saved: {out_path}")


if __name__ == "__main__":
    main()
