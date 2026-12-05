#!/usr/bin/env python3
"""Gemma 4 E4B: Phone compression v3 — use pipeline's calibration-aware quantizer.

v1/v2 naive WHT quantization destroyed model (delta +10.9) because
E4B's PLE architecture needs calibration-aware quantization.

v3: Use the REAL pipeline stages — just skip structural pruning.
  1. Strip vision + audio towers
  2. Anatomy scan (for weight quant guidance)
  3. Weight quantization (calibration-aware, Hessian-guided)
  4. KV compression (runtime)

NO head pruning, NO channel pruning (PLE amplifies structural changes).
"""
import json, math, sys, time, gc
from pathlib import Path
import torch
sys.path.insert(0, ".")

from clr_optimize.model_info import ModelInfo
from clr_optimize.calibration import load_calibration
from clr_optimize._utils import eval_loss
from clr_optimize.anatomy import scan as anatomy_scan
from clr_optimize.weights import quantize_weights
from clr_optimize.kv import compress_kv


def strip_towers(model):
    removed = 0
    for name in ['vision_tower', 'audio_tower', 'embed_vision', 'embed_audio']:
        tower = getattr(model.model, name, None)
        if tower is not None:
            n = sum(p.numel() for p in tower.parameters())
            removed += n
            setattr(model.model, name, None)
            print(f"    Stripped {name}: {n/1e6:.0f}M params")
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()
    return removed


def run_config(model_id, device, min_bits, label):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n{'='*70}")
    print(f"E4B PHONE: {label} (min_bits={min_bits})")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    total_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9

    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=32, n_eval=16, seed=42)

    base_loss = eval_loss(model, eval_batches, device)
    print(f"  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.1f})")

    # 1. Strip towers
    print("  Stripping vision + audio...")
    stripped = strip_towers(model)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-strip: {l:.4f} (d={l-base_loss:+.4f}) [{stripped/1e6:.0f}M removed]")

    # 2. ModelInfo + Anatomy (needed for weight quant guidance)
    info = ModelInfo(model)
    print(f"  {info.summary()}")
    anatomy = anatomy_scan(model, info, cal_batches, device)
    print(f"  Dead heads: {len(anatomy.dead_heads)} (for reference, NOT pruning)")

    # 3. Weight quantization (calibration-aware, the REAL one)
    wq = quantize_weights(model, info, cal_batches, eval_batches, device,
                          anatomy=anatomy, min_bits=min_bits)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-wquant: {l:.4f} (d={l-base_loss:+.4f}) [eff={wq.effective_bits}b, {wq.compression}x]")

    # 4. KV compression
    kv = compress_kv(model, info, eval_batches, device, anatomy=anatomy, kv_bits=4)
    final_loss = eval_loss(model, eval_batches, device)
    delta = final_loss - base_loss
    print(f"  Post-KV: {final_loss:.4f} (d={delta:+.4f})")

    final_params = sum(p.numel() for p in model.parameters())
    eff_bits = wq.effective_bits
    packed_gb = final_params * eff_bits / 8 / 1e9

    print(f"\n  {label} RESULT:")
    print(f"    Baseline:  {base_loss:.4f} (PPL {math.exp(base_loss):.1f})")
    print(f"    Final:     {final_loss:.4f} (PPL {math.exp(final_loss):.1f})")
    print(f"    Delta:     {delta:+.4f} ({delta/base_loss*100:+.1f}%)")
    print(f"    Eff bits:  {eff_bits}b")
    print(f"    Packed:    ~{packed_gb:.2f} GB (from {total_gb:.1f} GB)")
    print(f"    Compress:  {total_gb/max(packed_gb, 0.1):.1f}x")

    for phone, ram in [("iPhone 16 Pro", 4.0), ("Galaxy S24 Ultra", 6.0),
                       ("Pixel 9 Pro", 8.0)]:
        fits = "✓" if packed_gb <= ram else "✗"
        print(f"    {phone} ({ram}GB): {fits}")

    result = {
        "label": label, "min_bits": min_bits,
        "baseline_loss": round(base_loss, 4),
        "baseline_ppl": round(math.exp(base_loss), 1),
        "final_loss": round(final_loss, 4),
        "final_ppl": round(math.exp(final_loss), 1),
        "delta": round(delta, 4),
        "delta_pct": round(delta/base_loss*100, 1),
        "eff_bits": wq.effective_bits,
        "packed_gb": round(packed_gb, 2),
        "original_gb": round(total_gb, 1),
        "compression": wq.compression,
        "stripped_M": round(stripped/1e6),
    }

    del model; gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()
    return result


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-4-E4B"

    results = {}

    # Config 1: Quality (auto bits — should give ~5b for 8B params)
    results["quality"] = run_config(model_id, device, min_bits=0,
                                     label="QUALITY (auto-bits)")

    # Config 2: Aggressive 4-bit
    results["aggressive"] = run_config(model_id, device, min_bits=4,
                                        label="AGGRESSIVE (4-bit floor)")

    # Config 3: Ultra 3-bit
    results["ultra"] = run_config(model_id, device, min_bits=3,
                                   label="ULTRA (3-bit floor)")

    # Summary
    print(f"\n{'='*70}")
    print("E4B PHONE: COMPARISON (weight-quant only, no structural pruning)")
    print(f"{'='*70}")
    print(f"  {'Config':<30s} {'Delta':>8s} {'Bits':>6s} {'Size':>8s} {'PPL':>10s}")
    print(f"  {'-'*64}")
    for r in results.values():
        print(f"  {r['label']:<30s} {r['delta']:>+8.4f} {str(r['eff_bits'])+'b':>6s} "
              f"{str(r['packed_gb'])+'GB':>8s} {r['final_ppl']:>10.1f}")

    out = Path("../results/gemma4_e4b_phone_v3.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\n  Results: {out}")


if __name__ == "__main__":
    main()
