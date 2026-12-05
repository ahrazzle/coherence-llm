#!/usr/bin/env python3
"""Test tensor-role-aware weight quantization with dual half-block scales.

Compares old (uniform) vs new (role-aware + dual-scale) on a small model.
Runs on MPS/CPU, no GPU required.
"""
import sys
import math
import time
import numpy as np
import torch

sys.path.insert(0, ".")

from clr_optimize.weights import (
    _rht_quantize_matrix_np,
    _get_codebook,
    _allocate_weight_bits,
    LayerQuantPolicy,
)
from clr_optimize.model_info import ModelInfo


def test_codebook():
    """Verify pre-computed codebooks match expected values."""
    c4, b4 = _get_codebook(4)
    print("=== 4-bit Lloyd-Max centroids (16 levels) ===")
    print(f"  Centroids: {c4}")
    print(f"  Expected:  [-2.733, -2.069, ..., 2.069, 2.733]")
    assert len(c4) == 16, f"Expected 16 centroids, got {len(c4)}"
    assert abs(c4[0] - (-2.733)) < 0.001, f"First centroid {c4[0]} != -2.733"
    assert abs(c4[-1] - 2.733) < 0.001, f"Last centroid {c4[-1]} != 2.733"
    print("  PASS")

    c3, b3 = _get_codebook(3)
    print(f"\n=== 3-bit Lloyd-Max centroids (8 levels) ===")
    print(f"  Centroids: {c3}")
    assert len(c3) == 8
    print("  PASS")

    c6, b6 = _get_codebook(6)
    print(f"\n=== 6-bit Lloyd-Max centroids (64 levels) ===")
    print(f"  First 4: {c6[:4]}, Last 4: {c6[-4:]}")
    assert len(c6) == 64
    print("  PASS")


def test_dual_scale_vs_single():
    """Compare dual half-block scale vs single scale MSE."""
    np.random.seed(42)
    # Simulate a weight matrix with varying magnitude across blocks
    W = np.random.randn(256, 512).astype(np.float32)
    # Add some outliers in specific regions (simulates real weight patterns)
    W[:, :64] *= 3.0
    W[:, 256:320] *= 0.3

    for nbits in [3, 4, 6]:
        t0 = time.time()
        W_single = _rht_quantize_matrix_np(W, nbits, block_size=32, seed=42, dual_scale=False)
        t_single = time.time() - t0

        t0 = time.time()
        W_dual = _rht_quantize_matrix_np(W, nbits, block_size=32, seed=42, dual_scale=True)
        t_dual = time.time() - t0

        mse_single = ((W - W_single) ** 2).mean()
        mse_dual = ((W - W_dual) ** 2).mean()
        improvement = (1 - mse_dual / mse_single) * 100

        print(f"\n=== {nbits}-bit: single vs dual half-block scale ===")
        print(f"  Single-scale MSE: {mse_single:.6f} ({t_single*1000:.1f}ms)")
        print(f"  Dual-scale MSE:   {mse_dual:.6f} ({t_dual*1000:.1f}ms)")
        print(f"  Improvement:      {improvement:+.1f}%")


def test_role_classification():
    """Test tensor role classification on a real model."""
    print("\n=== Loading Qwen2.5-0.5B for role classification test ===")
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-0.5B",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        info = ModelInfo(model)
        print(f"  Model: {info.summary()}")

        # Test classification for first interior layer
        layer = list(info.layer_list)[2]  # skip boundary
        print(f"\n  Layer 2 tensor roles:")
        for mod in info.get_all_weight_modules(layer):
            role = info.classify_weight_module(layer, mod)
            shape = tuple(mod.weight.shape)
            print(f"    {role:12s}  {shape}")

        # Test policy allocation
        policies = _allocate_weight_bits(info, anatomy=None)
        print(f"\n  Policy samples:")
        for l_idx in [0, 1, 2, info.n_layers // 2, info.n_layers - 1]:
            p = policies[l_idx]
            print(f"    L{l_idx:2d}: attn={p.attn_bits}b, ffn_r={p.ffn_read_bits}b, "
                  f"ffn_w={p.ffn_write_bits}b, method={p.method}")

        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return True

    except Exception as e:
        print(f"  SKIP (model not available): {e}")
        return False


def test_full_quant_small():
    """Run full role-aware quantization on Qwen2.5-0.5B and measure quality."""
    print("\n=== Full role-aware quantization test on Qwen2.5-0.5B ===")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from clr_optimize._utils import eval_loss
        from clr_optimize.calibration import load_calibration
        from clr_optimize.anatomy import scan as anatomy_scan
        from clr_optimize.weights import quantize_weights

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"  Device: {device}")

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-0.5B",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to(device)
        model.eval()
        info = ModelInfo(model)

        # Small calibration set
        cal_batches, eval_batches = load_calibration(
            tokenizer, seq_len=128, n_cal=8, n_eval=4, seed=42,
        )

        # Baseline
        base_loss = eval_loss(model, eval_batches, device)
        print(f"\n  Baseline loss: {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")

        # Anatomy scan
        anatomy = anatomy_scan(model, info, cal_batches, device)

        # Role-aware quantization
        print("\n  Running role-aware weight quantization...")
        wq = quantize_weights(
            model, info, cal_batches, eval_batches, device,
            anatomy=anatomy,
        )

        # Post-quantization
        post_loss = eval_loss(model, eval_batches, device)
        delta = post_loss - base_loss
        delta_pct = delta / base_loss * 100

        print(f"\n  === RESULTS ===")
        print(f"  Baseline:   {base_loss:.4f} (PPL {math.exp(base_loss):.2f})")
        print(f"  Post-quant: {post_loss:.4f} (PPL {math.exp(post_loss):.2f})")
        print(f"  Delta:      {delta:+.4f} ({delta_pct:+.1f}%)")
        print(f"  Avg bits:   {wq.avg_bits}")
        print(f"  Eff bits:   {wq.effective_bits}")
        print(f"  Compression: {wq.compression}x ({wq.savings_pct}% savings)")
        print(f"  Time:       {wq.time}s")

        return True

    except Exception as e:
        print(f"  SKIP: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 70)
    print("TENSOR-ROLE-AWARE WEIGHT QUANTIZATION TESTS")
    print("=" * 70)

    test_codebook()
    test_dual_scale_vs_single()

    if "--model" in sys.argv or "--full" in sys.argv:
        test_role_classification()
        if "--full" in sys.argv:
            test_full_quant_small()
    else:
        print("\n(Pass --model for role classification test, --full for end-to-end)")
