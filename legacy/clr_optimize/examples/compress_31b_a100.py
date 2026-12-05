#!/usr/bin/env python3
"""Gemma 4 31B: Full improved CLR pipeline (dual A100s).

All improvements validated on Gemma 3 4B (delta -3.9%, PPL improved):
NOTE: E4B has Per-Layer Embeddings (PLE) which amplify pruning damage.
      31B has NO PLE (hidden_size_per_layer_input=0) — standard dense transformer.
  - BF16 (Gemma requires it — 262K vocab + extreme activations)
  - SVD auto-rank (head_dim/4 = 64)
  - Anatomy-guided channel pruning + mean comp + tangent protection
  - Role-aware weight quantization (dual-scale, ffn_write +2 bits)
  - NO spectral dampening (Gemma has QK-norm, 4 layernorms/block)
  - Mixed-precision MLP (gate negative bits = 4)

Architecture (from config):
  d=5376, L=60, H=32, kv=16, hd=256, ff=21504
  50 sliding + 10 full attention layers (5:1 ratio)
  31.27B params, ~62.5 GB BF16

Three configs:
  1. Quality   (6/6/8): minimal loss, maximum quality
  2. Balanced  (5/5/7): good tradeoff
  3. Aggressive(4/4/6): maximum compression

Usage (dual A100 80GB):
  python -u run_gemma4_31b_pipeline.py
  # or with CUDA_VISIBLE_DEVICES=0,1 if needed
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
    print(f"GEMMA 4 31B: {label} (min_bits={min_bits})")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model (BF16, device_map=auto for dual A100)...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",  # splits across both GPUs
    )
    model.eval()
    load_time = time.time() - t0
    print(f"  Loaded in {load_time:.0f}s")

    info = ModelInfo(model)
    print(f"  {info.summary()}")

    # Longer calibration for 31B — more layers need good statistics
    cal_batches, eval_batches = load_calibration(
        tokenizer, seq_len=256, n_cal=64, n_eval=32, seed=42,
    )

    base_loss = eval_loss(model, eval_batches, device)
    base_time = time_inference(model, eval_batches, device)
    base_params = sum(p.numel() for p in model.parameters())
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
    print(f"  Params: {base_params/1e9:.2f}B, Size: {base_bytes/1e9:.2f} GB")
    print(f"  Time: {base_time*1000:.1f}ms/batch")

    # Anatomy
    anatomy = anatomy_scan(model, info, cal_batches, device)
    print(f"  Dead heads: {len(anatomy.dead_heads)}/{info.n_heads*info.n_layers} "
          f"({len(anatomy.dead_heads)/(info.n_heads*info.n_layers)*100:.1f}%)")

    # Heads (SVD auto-rank = head_dim/4 = 64)
    hp = prune_heads(model, info, anatomy, device, tier="aggressive")
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-heads: {l:.4f} (d={l-base_loss:+.4f}) [{hp.n_pruned} heads, rank={hp.rank}]")

    # KV
    kv = compress_kv(model, info, eval_batches, device, anatomy=anatomy, kv_bits=4)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-KV: {l:.4f} (d={l-base_loss:+.4f})")

    # Channels (anatomy-guided + mean comp + tangent protection)
    ch = prune_channels(model, info, cal_batches, device, anatomy=anatomy)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-channels: {l:.4f} (d={l-base_loss:+.4f}) [{ch.n_dead_channels} removed]")

    # NO spectral dampening — Gemma has QK-norm

    # Weight quant (role-aware, dual-scale)
    wq = quantize_weights(model, info, cal_batches, eval_batches, device,
                          anatomy=anatomy, min_bits=min_bits)
    l = eval_loss(model, eval_batches, device)
    print(f"  Post-wquant: {l:.4f} (d={l-base_loss:+.4f}) [eff={wq.effective_bits}b, {wq.compression}x]")

    # Mixed MLP
    mm = apply_mixed_mlp(model, info, eval_batches, device, gate_neg_bits=4)
    final_loss = eval_loss(model, eval_batches, device)
    final_time = time_inference(model, eval_batches, device)
    delta = final_loss - base_loss
    print(f"  Post-mixmlp: {final_loss:.4f} (d={delta:+.4f})")

    final_params = sum(p.numel() for p in model.parameters())
    final_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    # Packed size estimate
    eff_bits = wq.effective_bits
    packed_gb = final_params * eff_bits / 8 / 1e9 + 2.0  # + embeddings/overhead

    speedup = base_time / final_time if final_time > 0 else 0

    print(f"\n  {'='*60}")
    print(f"  {label} RESULT:")
    print(f"    Baseline: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
    print(f"    Final:    {final_loss:.4f} (PPL {math.exp(final_loss):.2f})")
    print(f"    Delta:    {delta:+.4f} ({delta/base_loss*100:+.1f}%)")
    print(f"    Packed:   ~{packed_gb:.2f} GB (from {base_bytes/1e9:.2f} GB BF16)")
    print(f"    Speed:    {base_time*1000:.1f}ms -> {final_time*1000:.1f}ms ({speedup:.2f}x)")
    print(f"    Params:   {base_params/1e9:.2f}B -> {final_params/1e9:.2f}B")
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
        "params_B_before": round(base_params/1e9, 2),
        "params_B_after": round(final_params/1e9, 2),
        "size_GB_before": round(base_bytes/1e9, 2),
        "size_GB_after": round(final_bytes/1e9, 2),
        "time_ms_before": round(base_time*1000, 1),
        "time_ms_after": round(final_time*1000, 1),
        "speedup": round(speedup, 2),
        "dead_heads_total": len(anatomy.dead_heads),
        "anatomy_dead_pct": round(len(anatomy.dead_heads)/(info.n_heads*info.n_layers)*100, 1),
        "load_time_s": round(load_time, 0),
    }

    del model; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "google/gemma-4-31B"

    if device != "cuda":
        print("WARNING: No CUDA detected. Gemma 4 31B requires dual A100 GPUs.")
        print("  Available: " + ("MPS" if torch.backends.mps.is_available() else "CPU only"))
        sys.exit(1)

    # Check GPU memory
    n_gpus = torch.cuda.device_count()
    total_mem = sum(torch.cuda.get_device_properties(i).total_memory / 1e9
                    for i in range(n_gpus))
    print(f"GPUs: {n_gpus}, Total VRAM: {total_mem:.0f} GB")
    if total_mem < 100:
        print(f"WARNING: {total_mem:.0f} GB may be insufficient for 31B BF16 (~62.5 GB)")

    results = {}

    # Run 1: Quality (6/6/8) — minimal loss
    results["quality_6_6_8"] = run_pipeline(model_id, device, min_bits=0, label="QUALITY 6/6/8")

    # Run 2: Balanced (5/5/7)
    results["balanced_5_5_7"] = run_pipeline(model_id, device, min_bits=5, label="BALANCED 5/5/7")

    # Run 3: Aggressive (4/4/6) — maximum compression
    results["aggressive_4_4_6"] = run_pipeline(model_id, device, min_bits=4, label="AGGRESSIVE 4/4/6")

    # Comparison
    print(f"\n{'='*70}")
    print("GEMMA 4 31B: FULL COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Config':<20s} {'Delta':>10s} {'D%':>8s} {'PPL':>8s} "
          f"{'Packed':>10s} {'Heads':>8s} {'Channels':>10s} {'Speed':>8s}")
    print(f"  {'-'*82}")
    for key, r in results.items():
        print(f"  {r['config']:<20s} {r['delta']:>+10.4f} {r['delta_pct']:>+7.1f}% "
              f"{r['final_ppl']:>8.1f} {str(r['packed_gb_est'])+'GB':>10s} "
              f"{r['heads_pruned']:>8d} {r['channels_removed']:>10d} "
              f"{str(r['speedup'])+'x':>8s}")

    # Compare with old pipeline
    old_path = Path("../results/gemma4_31b_prune_compare_summary.json")
    if old_path.exists():
        import json as j
        old = j.loads(old_path.read_text())
        print(f"\n  vs OLD PIPELINE (head-only, rank=32, no anatomy):")
        print(f"    Old conservative: delta={old['conservative']['final']['delta']:+.4f}")
        print(f"    Old aggressive:   delta={old['aggressive']['final']['delta']:+.4f}")
        print(f"    New quality:      delta={results['quality_6_6_8']['delta']:+.4f}")
        print(f"    New aggressive:   delta={results['aggressive_4_4_6']['delta']:+.4f}")

    out_path = Path("../results/gemma4_31b_improved_pipeline.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Results: {out_path}")


if __name__ == "__main__":
    main()
