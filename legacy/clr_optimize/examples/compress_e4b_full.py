#!/usr/bin/env python3
"""Gemma 4 E4B: Full improved CLR pipeline (local, MPS).

Validates all improvements on Gemma 4 architecture before 31B cloud run:
  - Auto BF16 (Gemma needs it)
  - SVD auto-rank (head_dim/4 = 64)
  - Anatomy-guided channel pruning + mean comp + tangent protection
  - Role-aware weight quantization (dual-scale)
  - NO spectral dampening (Gemma has QK-norm)
  - Mixed-precision MLP

Two runs: 6/6/8 (quality) and 4/4/6 (aggressive).
"""
import json, math, sys, time, gc
from pathlib import Path
import torch
sys.path.insert(0, ".")

from clr_optimize.model_info import ModelInfo
from clr_optimize.calibration import load_calibration
from clr_optimize._utils import eval_loss, time_inference
from clr_optimize.anatomy import scan as anatomy_scan
from clr_optimize.heads import prune_heads
from clr_optimize.kv import compress_kv
from clr_optimize.channels import prune_channels
from clr_optimize.weights import quantize_weights
from clr_optimize.mlp import apply_mixed_mlp


def run_pipeline(model_id, device, min_bits, label):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n{'='*70}")
    print(f"GEMMA 4 E4B: {label} (min_bits={min_bits})")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)
    model.eval()
    info = ModelInfo(model)
    print(f"  {info.summary()}")

    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=128, n_cal=32, n_eval=16, seed=42,
    )

    base_loss = eval_loss(model, eval_batches, device)
    print(f"  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")

    # Anatomy
    anatomy = anatomy_scan(model, info, cal_batches, device)

    # Heads (SVD auto-rank)
    hp = prune_heads(model, info, anatomy, device, tier="aggressive")
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-heads: {l:.4f} (d={l-base_loss:+.4f}) [{hp.n_pruned} heads, rank={hp.rank}]")

    # KV
    kv = compress_kv(model, info, eval_batches, device, anatomy=anatomy, kv_bits=4)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-KV: {l:.4f} (d={l-base_loss:+.4f})")

    # Channels
    ch = prune_channels(model, info, cal_batches, device, anatomy=anatomy)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-channels: {l:.4f} (d={l-base_loss:+.4f}) [{ch.n_dead_channels} removed]")

    # Weight quant (role-aware)
    wq = quantize_weights(model, info, cal_batches, eval_batches, device,
                          anatomy=anatomy, min_bits=min_bits)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-wquant: {l:.4f} (d={l-base_loss:+.4f}) [eff={wq.effective_bits}b, {wq.compression}x]")

    # Mixed MLP
    mm = apply_mixed_mlp(model, info, eval_batches, device, gate_neg_bits=4)
    final_loss = eval_loss(model, eval_batches, device)
    delta = final_loss - base_loss
    print(f"  Post-mixmlp: {final_loss:.4f} (d={delta:+.4f})")

    final_params = sum(p.numel() for p in model.parameters())

    # Packed size estimate
    eff_bits = wq.effective_bits
    packed_gb = final_params * eff_bits / 8 / 1e9 + 0.67  # + embeddings

    print(f"\n  {'='*60}")
    print(f"  {label} RESULT:")
    print(f"    Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
    print(f"    Final:    {final_loss:.4f} (PPL {math.exp(final_loss):.2f})")
    print(f"    Delta:    {delta:+.4f} ({delta/base_loss*100:+.1f}%)")
    print(f"    Packed:   ~{packed_gb:.2f} GB (from {final_params*2/1e9:.2f} GB BF16)")
    print(f"  {'='*60}")

    result = {
        "model": model_id, "config": label, "min_bits": min_bits,
        "baseline_loss": round(base_loss, 4), "baseline_ppl": round(math.exp(base_loss), 2),
        "final_loss": round(final_loss, 4), "final_ppl": round(math.exp(final_loss), 2),
        "delta": round(delta, 4), "delta_pct": round(delta/base_loss*100, 2),
        "heads_pruned": hp.n_pruned, "svd_rank": hp.rank,
        "channels_removed": ch.n_dead_channels, "channels_pct": ch.dead_pct,
        "wquant_eff_bits": wq.effective_bits, "wquant_compression": wq.compression,
        "packed_gb_est": round(packed_gb, 2),
        "params_B": round(final_params/1e9, 2),
        "dead_heads_total": len(anatomy.dead_heads),
        "anatomy_dead_pct": round(len(anatomy.dead_heads)/(info.n_heads*info.n_layers)*100, 1),
    }

    del model; gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()

    return result


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-4-E4B"

    results = {}

    # Run 1: Quality (6/6/8)
    results["quality_6_6_8"] = run_pipeline(model_id, device, min_bits=0, label="QUALITY 6/6/8")

    # Run 2: Aggressive (4/4/6)
    results["aggressive_4_4_6"] = run_pipeline(model_id, device, min_bits=4, label="AGGRESSIVE 4/4/6")

    # Summary
    print(f"\n{'='*70}")
    print("GEMMA 4 E4B: COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Config':<20s} {'Delta':>10s} {'PPL':>8s} {'Packed':>10s} {'Heads':>8s} {'Channels':>10s}")
    print(f"  {'-'*68}")
    for key, r in results.items():
        print(f"  {r['config']:<20s} {r['delta']:>+10.4f} {r['final_ppl']:>8.1f} "
              f"{str(r['packed_gb_est'])+'GB':>10s} {r['heads_pruned']:>8d} "
              f"{r['channels_removed']:>10d}")

    out_path = Path("../results/gemma4_e4b_full_pipeline.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Results: {out_path}")


if __name__ == "__main__":
    main()
