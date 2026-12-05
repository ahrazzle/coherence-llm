#!/usr/bin/env python3
"""Gemma 3 4B: Full CLR pipeline with all improvements.

Runs all stages including the newly-enabled channel pruning:
  1. Anatomy scan
  2. Head pruning (SVD auto-rank = head_dim/4 = 64)
  3. KV compression (CLR mixed-precision)
  4. Channel pruning (anatomy-guided + mean comp + tangent protection)
  5. Spectral dampening
  6. Weight quantization (role-aware + dual-scale)
  7. Mixed-precision MLP
  8. Evaluation + export

Usage:
  python -u run_gemma3_full_pipeline.py
"""
import json
import math
import sys
import time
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
from clr_optimize.dampen import dampen_weights
from clr_optimize.weights import quantize_weights
from clr_optimize.mlp import apply_mixed_mlp


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-3-4b-pt"

    print("=" * 70)
    print(f"GEMMA 3 4B: FULL CLR PIPELINE")
    print(f"  All stages including anatomy-guided channel pruning")
    print(f"  SVD auto-rank, role-aware wquant, tangent protection")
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
        tokenizer, seq_len=128, n_cal=32, n_eval=16, seed=42,
    )

    # Baseline
    base_loss = eval_loss(model, eval_batches, device)
    base_time = time_inference(model, eval_batches, device)
    base_params = sum(p.numel() for p in model.parameters())
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"\n  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
    print(f"  Params: {base_params/1e9:.2f}B, Size: {base_bytes/1e9:.2f} GB")
    print(f"  Time: {base_time*1000:.1f}ms/batch")

    results = {
        "model": model_id,
        "device": device,
        "info": info.summary(),
        "baseline": {
            "loss": round(base_loss, 4),
            "ppl": round(math.exp(base_loss), 2),
            "params_B": round(base_params / 1e9, 2),
            "size_GB": round(base_bytes / 1e9, 2),
            "time_ms": round(base_time * 1000, 1),
        },
    }

    # ================================================================
    # Stage 1: Anatomy
    # ================================================================
    anatomy = anatomy_scan(model, info, cal_batches, device)
    results["anatomy"] = {
        "dead_heads": len(anatomy.dead_heads),
        "total_heads": info.n_heads * info.n_layers,
        "dead_pct": round(len(anatomy.dead_heads) / (info.n_heads * info.n_layers) * 100, 1),
    }

    # ================================================================
    # Stage 2: Head pruning (SVD auto-rank)
    # ================================================================
    hp = prune_heads(model, info, anatomy, device, tier="aggressive")
    post_hp_loss = eval_loss(model, eval_batches, device)
    hp_delta = post_hp_loss - base_loss
    print(f"  Post-head-prune: {post_hp_loss:.4f} (delta={hp_delta:+.4f})")
    results["head_pruning"] = {
        "tier": "aggressive",
        "rank": hp.rank,
        "n_pruned": hp.n_pruned,
        "loss": round(post_hp_loss, 4),
        "delta": round(hp_delta, 4),
    }

    # ================================================================
    # Stage 3: KV compression
    # ================================================================
    first_layer = list(info.layer_list)[0]
    has_kv = bool(info.get_kv_projs(first_layer)) or info.get_fused_qkv_proj(first_layer) is not None
    if has_kv:
        kv_result = compress_kv(
            model, info, eval_batches, device,
            anatomy=anatomy, kv_bits=4,
        )
        post_kv_loss = eval_loss(model, eval_batches, device)
        kv_delta = post_kv_loss - base_loss
        print(f"  Post-KV: {post_kv_loss:.4f} (delta={kv_delta:+.4f})")
        results["kv"] = {
            "avg_bits": getattr(kv_result, "avg_bits", 4),
            "loss": round(post_kv_loss, 4),
            "delta": round(kv_delta, 4),
        }
    else:
        print("  KV: skipped (no K/V projections found)")

    # ================================================================
    # Stage 3b: Channel pruning (anatomy-guided + mean comp + tangent)
    # ================================================================
    ch = prune_channels(model, info, cal_batches, device, anatomy=anatomy)
    post_ch_loss = eval_loss(model, eval_batches, device)
    ch_delta = post_ch_loss - base_loss
    print(f"  Post-channel-prune: {post_ch_loss:.4f} (delta={ch_delta:+.4f})")
    results["channel_pruning"] = {
        "n_removed": ch.n_dead_channels,
        "n_total": ch.n_total_channels,
        "dead_pct": ch.dead_pct,
        "backbone_saved": ch.n_backbone_saved,
        "loss": round(post_ch_loss, 4),
        "delta": round(ch_delta, 4),
    }

    # ================================================================
    # Stage 4: Spectral dampening
    # ================================================================
    dr = dampen_weights(model, info, damping=0.10)
    post_damp_loss = eval_loss(model, eval_batches, device)
    damp_delta = post_damp_loss - base_loss
    print(f"  Post-dampen: {post_damp_loss:.4f} (delta={damp_delta:+.4f})")
    results["dampen"] = {
        "loss": round(post_damp_loss, 4),
        "delta": round(damp_delta, 4),
    }

    # ================================================================
    # Stage 4b: Weight quantization (role-aware + dual-scale)
    # ================================================================
    wq = quantize_weights(
        model, info, cal_batches, eval_batches, device,
        anatomy=anatomy,
    )
    post_wq_loss = eval_loss(model, eval_batches, device)
    wq_delta = post_wq_loss - base_loss
    print(f"  Post-wquant: {post_wq_loss:.4f} (delta={wq_delta:+.4f})")
    results["weight_quant"] = {
        "avg_bits": wq.avg_bits,
        "effective_bits": wq.effective_bits,
        "compression": wq.compression,
        "savings_pct": wq.savings_pct,
        "loss": round(post_wq_loss, 4),
        "delta": round(wq_delta, 4),
        "time": wq.time,
    }

    # ================================================================
    # Stage 4c: Mixed-precision MLP
    # ================================================================
    mm = apply_mixed_mlp(model, info, eval_batches, device, gate_neg_bits=4)
    post_mm_loss = eval_loss(model, eval_batches, device)
    mm_delta = post_mm_loss - base_loss
    print(f"  Post-mixmlp: {post_mm_loss:.4f} (delta={mm_delta:+.4f})")
    results["mixed_mlp"] = {
        "gate_neg_bits": mm.gate_neg_bits,
        "loss": round(post_mm_loss, 4),
        "delta": round(mm_delta, 4),
    }

    # ================================================================
    # Final evaluation
    # ================================================================
    print(f"\n{'=' * 70}")
    print("FINAL EVALUATION")
    print(f"{'=' * 70}")

    final_loss = eval_loss(model, eval_batches, device)
    final_time = time_inference(model, eval_batches, device)
    final_params = sum(p.numel() for p in model.parameters())
    final_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    final_delta = final_loss - base_loss
    speedup = base_time / final_time if final_time > 0 else 0

    results["final"] = {
        "loss": round(final_loss, 4),
        "delta": round(final_delta, 4),
        "ppl": round(math.exp(final_loss), 2),
        "params_B": round(final_params / 1e9, 2),
        "size_GB": round(final_bytes / 1e9, 2),
        "time_ms": round(final_time * 1000, 1),
        "speedup": round(speedup, 2),
    }

    # ================================================================
    # Report
    # ================================================================
    print(f"\n{'=' * 70}")
    print("GEMMA 3 4B: FULL PIPELINE REPORT")
    print(f"{'=' * 70}")
    print(f"\n  {'Stage':<25s} {'Loss':>8s} {'Delta':>10s} {'Notes':>30s}")
    print(f"  {'-'*75}")
    print(f"  {'Baseline':<25s} {base_loss:>8.4f} {'---':>10s} {'PPL '+str(round(math.exp(base_loss),1)):>30s}")

    stages = [
        ("Head pruning (SVD-auto)", results.get("head_pruning", {})),
        ("KV compression", results.get("kv", {})),
        ("Channel pruning", results.get("channel_pruning", {})),
        ("Spectral dampening", results.get("dampen", {})),
        ("Weight quant (role)", results.get("weight_quant", {})),
        ("Mixed-precision MLP", results.get("mixed_mlp", {})),
    ]

    for name, stage in stages:
        if "loss" in stage:
            notes = ""
            if "n_pruned" in stage:
                notes = f"{stage['n_pruned']} heads"
            elif "n_removed" in stage:
                notes = f"{stage['n_removed']} channels ({stage['dead_pct']}%)"
            elif "compression" in stage:
                notes = f"{stage['compression']}x compress"
            elif "avg_bits" in stage and "compression" not in stage:
                notes = f"{stage['avg_bits']}-bit avg"
            print(f"  {name:<25s} {stage['loss']:>8.4f} {stage['delta']:>+10.4f} {notes:>30s}")

    print(f"  {'-'*75}")
    print(f"  {'FINAL':<25s} {final_loss:>8.4f} {final_delta:>+10.4f} "
          f"{'PPL '+str(round(math.exp(final_loss),1)):>30s}")

    print(f"\n  Size: {base_bytes/1e9:.2f} GB -> {final_bytes/1e9:.2f} GB "
          f"({(1-final_bytes/base_bytes)*100:.0f}% reduction)")
    print(f"  Params: {base_params/1e9:.2f}B -> {final_params/1e9:.2f}B")
    print(f"  Speed: {base_time*1000:.1f}ms -> {final_time*1000:.1f}ms "
          f"({speedup:.2f}x)")

    # Save
    out_path = Path("../results/gemma3_4b_full_pipeline.json")
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  Results: {out_path}")


if __name__ == "__main__":
    main()
