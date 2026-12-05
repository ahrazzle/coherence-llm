"""Quickstart demonstrating all four plug-and-play pillars of coherence-llm on a tiny CPU Llama model.

Runs in <2 seconds with zero model downloads!
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from coherence_llm import (
    CrossModelAligner,
    PortableVault,
    anatomy,
    attach_fold_memory,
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
    calib_ids = torch.randint(0, cfg.vocab_size, (2, 64))

    # 1. Lohe Dynamical Anatomy scan (||w_h||/||x|| kick, RoPE UV/IR bands, spectral PR)
    report = anatomy.scan(model, calib_ids, block_size=16)
    print("1) Lohe Anatomy Summary:", report.summary())

    # 2. Drop-in M7+M8 Reversible Virtual Memory (3-bit KIVI cold + clean IR radar + IVF + re-basing)
    long_prompt = torch.randint(0, cfg.vocab_size, (1, 160))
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
        print("2) FoldKVCache Memory Stats:", cache.memory_stats())

        # 3. Gate 18 Portable Memory Vault
        vault = PortableVault.from_cache(cache, source_model="tiny-llama-demo")
        print(f"3) PortableVault exported: sha256={vault.sha256[:16]}..., layers={sorted(vault.layer_arrays)}")

    # 4. Zero-training structural optimizations (Gate 13B/16A Split-UV + Gate 2/7 mean-bias head fold)
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=16)
    hf_rep = optimize.fold_heads_mean_bias(model, report, k_per_layer=1)
    print("4a) SplitUVFactoredLinear:", uv_rep.to_dict())
    print("4b) Static Mean-Bias Head Fold:", hf_rep.to_dict())


if __name__ == "__main__":
    main()
