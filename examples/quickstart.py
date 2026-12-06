"""Quickstart demonstrating all five plug-and-play pillars of coherence-llm on a tiny CPU Llama model.

Runs in <2 seconds with zero model downloads!
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from coherence_llm import (
    LivingCache,
    PortableVault,
    anatomy,
    attach_fold_memory,
    attach_monoid_fold,
    heal,
    optimize,
)


def main() -> None:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).eval()
    calib_ids = torch.randint(0, cfg.vocab_size, (4, 32))

    # 1. Lohe Dynamical Anatomy scan (||w_h||/||x|| kick, RoPE UV/IR bands, spectral PR)
    report = anatomy.scan(model, calib_ids, block_size=16)
    print("1) Lohe Anatomy Summary:", report.summary())

    # 2a. Flat W + O(log T) Real-Time Binary-Counter Monoid Folding
    long_prompt = torch.randint(0, cfg.vocab_size, (1, 160))
    with attach_monoid_fold(
        model,
        sink_tokens=4,
        exact_window=16,
        rung="c3l-gated",
        retain_evicted=True,
        auto_unfold_k=1,
    ) as mcache:
        with torch.inference_mode():
            _ = model(input_ids=long_prompt, past_key_values=mcache, use_cache=True)
        print("2a) MonoidFoldCache (Flat W+O(log T)) Stats:", mcache.memory_stats())

    # 2b. Drop-in M7+M8 Reversible Virtual Memory + LivingCache SHA-256 session resume
    with attach_fold_memory(
        model,
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        cold_bits=3,
        index_mode="ivf",
        rebase_positions=True,
    ) as cache:
        with torch.inference_mode():
            out = model(input_ids=long_prompt, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1:].argmax(dim=-1)
            _ = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
        print("2b) FoldKVCache (M7+M8 Virtual Memory) Stats:", cache.memory_stats())

        with tempfile.TemporaryDirectory() as td:
            lpath, digest = LivingCache.save(cache, Path(td) / "demo.lcache")
            resumed = LivingCache.load(lpath)
            print(f"2c) LivingCache persisted & verified: sha256={digest[:16]}..., seq_len={resumed.get_seq_length()}")

        # 3. Gate 18 Portable Memory Vault
        vault = PortableVault.from_cache(cache, source_model="tiny-llama-demo")
        print(f"3) PortableVault exported: sha256={vault.sha256[:16]}..., layers={sorted(vault.layer_arrays)}")

    # 4. Zero-training structural optimizations + physical GQA compaction + Zero-Backprop Tuning Fork healing
    pristine = heal.capture_pristine_targets(model, calib_ids, batch_size=2)
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=16)
    hf_rep = optimize.fold_heads_mean_bias(model, report, k_per_layer=1)
    tf_rep = heal.heal_closed_form_tuning_fork(model, calib_ids, pristine, batch_size=2)
    print("4a) SplitUVFactoredLinear:", uv_rep.to_dict())
    print("4b) Static Mean-Bias Head Fold:", hf_rep.to_dict())
    print(
        f"5) Zero-Backprop Tuning Fork: o_proj err {tf_rep.mean_o_proj_err_before:.4f} -> "
        f"{tf_rep.mean_o_proj_err_after:.4f} in {tf_rep.elapsed_seconds:.2f}s"
    )


if __name__ == "__main__":
    main()
