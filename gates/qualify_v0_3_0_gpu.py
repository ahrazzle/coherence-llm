#!/usr/bin/env python3
"""Cloud GPU Release-Qualification Suite for coherence-llm v0.3.0 (BF16, 8B Scale).

Exercises the ACTUAL pip-installed ``coherence_llm`` v0.3.0 public package end-to-end
across TWO 8B pretrained model families in BF16 on an NVIDIA GPU (G4 95 GiB / A100 / H100):

  Suite 1 — NousResearch/Meta-Llama-3-8B-Instruct (8K native, rope_scaling=None, non-QK-Norm GQA):
    1A. Opus Pass 3B Beyond-Trained-Context Rescue Proof at 32K (4x native 8K window):
        - WikiText-103 continuation NLL/PPL at 32,768 tokens (native OOD collapse vs
          rebased window-only vs coherence_llm attach_fold_memory rebase_positions=True)
        - 10 buried 5-digit passkey needles across 10%-85% depth at 32K (all rotary angles < 2K)
    1B. Real-Time Flat-Inference Monoid Folding (attach_monoid_fold, W + O(log T)):
        - WikiText-103 NLL & ms/token decode latency across 2K -> 4K -> 7K
          (dense BF16 vs floor vs c3l-gated vs c3l-gated+value_corr)
        - Verifies exact popcount(M) bin count & conserved_mass == seq_len in BF16
    1C. Export 120 WikiText paragraph M8 IR centroids for cross-tokenizer Gate 18 transfer.

  Suite 2 — Qwen/Qwen3-8B (40K native, QK-Norm GQA):
    2A. Reversible Virtual Memory (attach_fold_memory M7+M8 3-bit KIVI flat & IVF) at 16K:
        - 10 buried 5-digit passkey needles across 10%-85% depth (dense vs window-only
          vs 3-bit flat vs 3-bit Spherical IVF)
        - LivingCache.save() / load() zero-prefill exact BF16 resume & SHA-256 tamper rejection
    2B. Cross-Tokenizer Gate 18 Portable Memory (Llama-3-8B <-> Qwen3-8B):
        - CrossModelAligner SO(D) Procrustes on native M8 IR centroids (80 fit / 40 held-out)
        - PortableVault SHA-256 save/load round-trip
    2C. End-to-End Structural Pipeline (anatomy -> imatrix -> compact -> SplitUV -> Tuning Fork -> Chord-KL):
        - Lohe Dynamical Anatomy scan + chart_phase classification + binary GGUF imatrix export
        - Physical GQA mean-bias compaction (layers 12..23) + SplitUV Q/K factoring (cut_ratio=0.25)
        - Zero-backprop Analytical Tuning Fork repair + transactional Top-K Chord-KL Micro-TX
        - Full held-out WikiText CE & Chord-KL tracking at every stage.

Writes incremental JSON receipt to /content/v0_3_0_package_qualification_gpu.json.
"""

from __future__ import annotations

import copy
import gc
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

# Ensure uploaded package in a live Colab IPython kernel is immediately importable
if Path("/content/coherence-llm/coherence_llm").is_dir() and "/content/coherence-llm" not in sys.path:
    sys.path.insert(0, "/content/coherence-llm")

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import coherence_llm
from coherence_llm import (
    CrossModelAligner,
    FoldKVConfig,
    LivingCache,
    MonoidFoldConfig,
    PortableVault,
    anatomy,
    attach_fold_memory,
    attach_monoid_fold,
    heal,
    optimize,
)

OUT_PATH = Path("/content/v0_3_0_package_qualification_gpu.json")
LLAMA_ID = "NousResearch/Meta-Llama-3-8B-Instruct"
QWEN_ID = "Qwen/Qwen3-8B"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _save_receipt(receipt: dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2))


def _load_wikitext_text() -> tuple[str, list[str]]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    paras = [t.strip() for t in ds["text"] if len(t.strip()) >= 120]
    if len(paras) < 200:
        ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        paras += [t.strip() for t in ds_val["text"] if len(t.strip()) >= 120]
    if len(paras) < 200:
        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:15000]")
        paras += [t.strip() for t in ds_tr["text"] if len(t.strip()) >= 120]
    raw = "\n\n".join(paras)
    return raw, paras


def _build_passkey_prompt(
    tokenizer: Any,
    filler_ids: list[int],
    *,
    target_len: int,
    depth_frac: float,
    passkey: str,
) -> tuple[torch.Tensor, str]:
    needle_str = (
        f"\n\nIMPORTANT RECORD: The secret authorization passkey for this document is {passkey}. "
        f"Remember the passkey {passkey}.\n\n"
    )
    query_str = (
        "\n\nQuestion: What is the exact 5-digit secret authorization passkey mentioned earlier in this document?\n"
        "Answer: The secret authorization passkey is "
    )
    needle_ids = tokenizer(needle_str, add_special_tokens=False)["input_ids"]
    query_ids = tokenizer(query_str, add_special_tokens=False)["input_ids"]
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    body_budget = target_len - len(bos) - len(needle_ids) - len(query_ids)
    assert body_budget > 256, f"target_len {target_len} too small"
    n_before = int(round(body_budget * depth_frac))
    n_after = body_budget - n_before

    # Tile filler deterministically if needed
    need_total = n_before + n_after
    pool = filler_ids
    while len(pool) < need_total:
        pool = pool + filler_ids
    ids = bos + pool[:n_before] + needle_ids + pool[n_before : n_before + n_after] + query_ids
    return torch.tensor([ids], dtype=torch.long), passkey


def _load_bf16_model(model_id: str, device: torch.device) -> torch.nn.Module:
    """Load a CausalLM in BF16 cleanly across both Transformers 4.x and 5.x."""
    major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.bfloat16} if major >= 5 else {"torch_dtype": torch.bfloat16}
    return AutoModelForCausalLM.from_pretrained(
        model_id, attn_implementation="sdpa", **dtype_kw
    ).to(device).eval()


def _chunked_native_prefill(
    model: torch.nn.Module,
    ids: torch.Tensor,
    *,
    chunk_size: int = 2048,
):
    """Chunked native prefill so 32K exact OOD evaluation never OOMs on MLP/logit activations."""
    pkv = None
    out = None
    L = int(ids.shape[1])
    for c0 in range(0, L, chunk_size):
        c1 = min(L, c0 + chunk_size)
        out = model(input_ids=ids[:, c0:c1], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
    assert out is not None
    return out, pkv


def _chunked_cache_prefill(
    model: torch.nn.Module,
    ids: torch.Tensor,
    cache: Any,
    *,
    chunk_size: int = 2048,
):
    """Chunked streaming prefill for FoldKVCache / MonoidFoldCache to keep lm_head/MLP peak tiny."""
    out = None
    L = int(ids.shape[1])
    for c0 in range(0, L, chunk_size):
        c1 = min(L, c0 + chunk_size)
        out = model(input_ids=ids[:, c0:c1], past_key_values=cache, use_cache=True)
    assert out is not None
    return out


def _greedy_decode_passkey(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *,
    fold_cfg: FoldKVConfig | None = None,
    max_new_tokens: int = 12,
    device: torch.device,
) -> tuple[str, dict[str, Any]]:
    ids = prompt_ids.to(device)
    t0 = time.perf_counter()
    if fold_cfg is None:
        with torch.inference_mode():
            out, pkv = _chunked_native_prefill(model, ids, chunk_size=2048)
            gen_ids = [int(out.logits[0, -1].argmax().item())]
            for _ in range(max_new_tokens - 1):
                nxt = torch.tensor([[gen_ids[-1]]], device=device, dtype=torch.long)
                out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                gen_ids.append(int(out.logits[0, -1].argmax().item()))
        del pkv
        _sync()
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text, {"elapsed_s": round(time.perf_counter() - t0, 2)}

    with attach_fold_memory(model, config=fold_cfg) as cache:
        with torch.inference_mode():
            out = _chunked_cache_prefill(model, ids, cache, chunk_size=2048)
            gen_ids = [int(out.logits[0, -1].argmax().item())]
            for _ in range(max_new_tokens - 1):
                nxt = torch.tensor([[gen_ids[-1]]], device=device, dtype=torch.long)
                out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                gen_ids.append(int(out.logits[0, -1].argmax().item()))
        _sync()
        stats = cache.memory_stats()
    stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text, stats


def _eval_continuation_nll(
    model: torch.nn.Module,
    passage_ids: torch.Tensor,
    *,
    score_tail: int = 64,
    fold_cfg: FoldKVConfig | None = None,
    monoid_cfg: MonoidFoldConfig | None = None,
    device: torch.device,
) -> float:
    ids = passage_ids.unsqueeze(0).to(device) if passage_ids.ndim == 1 else passage_ids.to(device)
    prefix = ids[:, :-score_tail]
    tail = ids[:, -score_tail:]

    if fold_cfg is not None:
        with attach_fold_memory(model, config=fold_cfg) as cache:
            with torch.inference_mode():
                out_p = _chunked_cache_prefill(model, prefix, cache, chunk_size=2048)
                out_t = model(input_ids=tail, past_key_values=cache, use_cache=True)
        logits = torch.cat([out_p.logits[:, -1:, :], out_t.logits[:, :-1, :]], dim=1).float()
    elif monoid_cfg is not None:
        with attach_monoid_fold(model, config=monoid_cfg) as cache:
            with torch.inference_mode():
                out_p = _chunked_cache_prefill(model, prefix, cache, chunk_size=2048)
                out_t = model(input_ids=tail, past_key_values=cache, use_cache=True)
        logits = torch.cat([out_p.logits[:, -1:, :], out_t.logits[:, :-1, :]], dim=1).float()
    else:
        with torch.inference_mode():
            out_p, pkv = _chunked_native_prefill(model, prefix, chunk_size=2048)
            out_t = model(input_ids=tail, past_key_values=pkv, use_cache=True)
        del pkv
        logits = torch.cat([out_p.logits[:, -1:, :], out_t.logits[:, :-1, :]], dim=1).float()

    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tail.reshape(-1), reduction="mean")
    return float(loss.item())


def _extract_paragraph_ir_centroids(
    model: torch.nn.Module,
    tokenizer: Any,
    paragraphs: list[str],
    *,
    layer_idx: int,
    max_len: int = 128,
    device: torch.device,
) -> np.ndarray:
    """Extract clean pre-RoPE IR paragraph centroids from a model layer (Gate 18 native M8 representation)."""
    spec = coherence_llm.inspect_model(model, block_size=32)
    inv_freq = coherence_llm.model_adapter.extract_inv_freq(model)
    ir_mask = coherence_llm.model_adapter.compute_rope_ir_mask(inv_freq, spec.head_dim, block_size=32).to(device)
    layer = coherence_llm.model_adapter.get_transformer_layers(model)[layer_idx]
    attn = coherence_llm.model_adapter.get_attention_module(layer)
    k_proj = attn.k_proj

    captured: list[torch.Tensor] = []

    def _hk(_m: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        # [1, L, n_kv * d_h] -> [L, n_kv, d_h] -> keep IR dims -> normalize & mean over tokens
        x = out.detach().float().reshape(out.shape[1], spec.num_key_value_heads, spec.head_dim)
        x_ir = x[:, :, ir_mask]  # [L, n_kv, d_ir]
        # Skip BOS token 0 to avoid sink domination
        x_body = x_ir[1:] if x_ir.shape[0] > 4 else x_ir
        x_unit = F.normalize(x_body, dim=-1, eps=1e-6)
        c = x_unit.mean(dim=0).reshape(-1).cpu()  # [n_kv * d_ir]
        captured.append(c)

    handle = k_proj.register_forward_hook(_hk)
    try:
        with torch.inference_mode():
            for text in paragraphs:
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
                model(input_ids=enc["input_ids"].to(device), use_cache=False)
    finally:
        handle.remove()

    return torch.stack(captured, dim=0).numpy().astype(np.float32)


def run_suite1_llama3(raw_wt: str, paras: list[str], device: torch.device, receipt: dict[str, Any]) -> np.ndarray:
    print(f"\n================ SUITE 1: {LLAMA_ID} (8K native, non-QK-Norm) ================", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(LLAMA_ID)
    model = _load_bf16_model(LLAMA_ID, device)

    spec = coherence_llm.inspect_model(model, block_size=32)
    print(f"Loaded {LLAMA_ID}: {spec.to_dict()}", flush=True)
    wt_ids = tok(raw_wt, add_special_tokens=False)["input_ids"]

    # --- 1A: Opus Pass 3B Beyond-Trained-Context Rescue Proof at 32K (4x native 8K) ---
    print("\n--- [1A] Opus Pass 3B Rescue Proof @ 32,768 tokens (4x native 8,192 window) ---", flush=True)
    ctx_32k = 32768
    offload_cold = bool(receipt["vram_gib"] < 40.0)
    cfg_re_win = FoldKVConfig(
        block_size=32,
        sink_tokens=4,
        window_size=256,
        k_unfold=0,
        cold_bits=3,
        rebase_positions=True,
        offload_cold_to_cpu=offload_cold,
    )
    cfg_re_k8 = FoldKVConfig(
        block_size=32,
        sink_tokens=4,
        window_size=256,
        k_unfold=8,
        cold_bits=3,
        rebase_positions=True,
        offload_cold_to_cpu=offload_cold,
    )

    # WikiText-103 32K continuation NLL (3 non-overlapping 32K passages, 64 scored tokens each)
    nll_arms: dict[str, list[float]] = {
        "native_exact_32k_ood": [],
        "rebased_window_only_32k": [],
        "fold_rebased_k8_3bit_32k": [],
    }
    for pi in range(3):
        seg = torch.tensor(wt_ids[pi * ctx_32k : (pi + 1) * ctx_32k], dtype=torch.long)
        nll_nat = _eval_continuation_nll(model, seg, score_tail=64, device=device)
        nll_win = _eval_continuation_nll(model, seg, score_tail=64, fold_cfg=cfg_re_win, device=device)
        nll_f = _eval_continuation_nll(model, seg, score_tail=64, fold_cfg=cfg_re_k8, device=device)
        nll_arms["native_exact_32k_ood"].append(nll_nat)
        nll_arms["rebased_window_only_32k"].append(nll_win)
        nll_arms["fold_rebased_k8_3bit_32k"].append(nll_f)
        print(
            f"  WT-32K passage {pi+1}/3 | native_ood NLL={nll_nat:.3f} (PPL={math.exp(min(nll_nat, 20)):.1f}) "
            f"| rebased_win NLL={nll_win:.3f} (PPL={math.exp(min(nll_win, 20)):.2f}) "
            f"| fold_rebased_k8 NLL={nll_f:.3f} (PPL={math.exp(min(nll_f, 20)):.2f})",
            flush=True,
        )

    # 10 buried 5-digit passkey needles at 32K (10%..85% depth)
    depths = [0.10, 0.18, 0.27, 0.35, 0.44, 0.52, 0.60, 0.68, 0.77, 0.85]
    rng = random.Random(2026)
    passkeys = [f"{rng.randint(10000, 99999)}" for _ in depths]
    needle_results: dict[str, dict[str, Any]] = {
        "native_exact_32k_ood": {"hits": 0, "total": len(depths), "details": []},
        "rebased_window_only_32k": {"hits": 0, "total": len(depths), "details": []},
        "fold_rebased_k8_3bit_32k": {"hits": 0, "total": len(depths), "details": []},
    }
    sample_mem_stats: dict[str, Any] = {}

    for idx, (depth, pk) in enumerate(zip(depths, passkeys)):
        prompt, _ = _build_passkey_prompt(tok, wt_ids[100000:], target_len=ctx_32k, depth_frac=depth, passkey=pk)
        for arm_name, cfg in (
            ("native_exact_32k_ood", None),
            ("rebased_window_only_32k", cfg_re_win),
            ("fold_rebased_k8_3bit_32k", cfg_re_k8),
        ):
            gen_txt, st = _greedy_decode_passkey(model, tok, prompt, fold_cfg=cfg, max_new_tokens=10, device=device)
            hit = pk in gen_txt
            needle_results[arm_name]["hits"] += int(hit)
            needle_results[arm_name]["details"].append(
                {"depth": depth, "passkey": pk, "hit": hit, "output": gen_txt.strip()[:40], "elapsed_s": st["elapsed_s"]}
            )
            if arm_name == "fold_rebased_k8_3bit_32k" and idx == 0:
                sample_mem_stats = st
        print(
            f"  Needle {idx+1:2d}/10 (depth={depth:.2f}, key={pk}) | "
            f"native={needle_results['native_exact_32k_ood']['details'][-1]['hit']} | "
            f"win_only={needle_results['rebased_window_only_32k']['details'][-1]['hit']} | "
            f"fold_rebased_k8={needle_results['fold_rebased_k8_3bit_32k']['details'][-1]['hit']}",
            flush=True,
        )

    # --- 1B: Real-Time Flat-Inference Monoid Folding (W + O(log T)) ---
    print("\n--- [1B] Real-Time Flat-Inference MonoidFoldCache (W + O(log T)) ---", flush=True)
    monoid_nll: dict[str, float] = {}
    seg_4k = torch.tensor(wt_ids[:4096], dtype=torch.long)
    for label, mcfg in (
        ("dense_bf16_4k", None),
        ("monoid_floor_w256_4k", MonoidFoldConfig(sink_tokens=4, exact_window=256, rung="floor")),
        ("monoid_c3l_gated_w256_4k", MonoidFoldConfig(sink_tokens=4, exact_window=256, rung="c3l-gated")),
        ("monoid_c3l_vcorr_w256_4k", MonoidFoldConfig(sink_tokens=4, exact_window=256, rung="c3l-gated", value_corr=True)),
    ):
        val = _eval_continuation_nll(model, seg_4k, score_tail=64, monoid_cfg=mcfg, device=device)
        monoid_nll[label] = round(val, 4)
        print(f"  {label:28s}: NLL={val:.4f} (PPL={math.exp(val):.2f})", flush=True)

    # Decode latency & live slot scaling across 2K -> 4K -> 7K
    latency_table: list[dict[str, Any]] = []
    for ctx_len in (2048, 4096, 7168):
        p_ids = torch.tensor([wt_ids[:ctx_len]], dtype=torch.long, device=device)
        # Dense decode latency (16 steps)
        with torch.inference_mode():
            out, pkv = _chunked_native_prefill(model, p_ids, chunk_size=2048)
            nxt = out.logits[:, -1:].argmax(dim=-1)
            _sync()
            t_s = time.perf_counter()
            for _ in range(16):
                out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                nxt = out.logits[:, -1:].argmax(dim=-1)
            _sync()
            dense_ms = (time.perf_counter() - t_s) * 1000.0 / 16.0
        del pkv

        # MonoidFold floor decode latency (16 steps)
        mcfg = MonoidFoldConfig(sink_tokens=4, exact_window=256, rung="floor")
        with attach_monoid_fold(model, config=mcfg) as mcache:
            with torch.inference_mode():
                out = _chunked_cache_prefill(model, p_ids, mcache, chunk_size=2048)
                nxt = out.logits[:, -1:].argmax(dim=-1)
                _sync()
                t_s = time.perf_counter()
                for _ in range(16):
                    out = model(input_ids=nxt, past_key_values=mcache, use_cache=True)
                    nxt = out.logits[:, -1:].argmax(dim=-1)
                _sync()
                monoid_ms = (time.perf_counter() - t_s) * 1000.0 / 16.0
            mstats = mcache.memory_stats()
            assert mstats["conserved_mass"] == mstats["seq_len"]
            assert mstats["n_live_bins"] == int(mstats["evicted_tokens"]).bit_count()

        row = {
            "ctx_len": ctx_len,
            "dense_ms_per_tok": round(dense_ms, 2),
            "monoid_ms_per_tok": round(monoid_ms, 2),
            "monoid_live_entries": mstats["n_live_entries"],
            "monoid_live_bins": mstats["n_live_bins"],
            "monoid_slot_compression": round(mstats["slot_compression_ratio"], 2),
        }
        latency_table.append(row)
        print(f"  Latency @ {ctx_len:4d}: {row}", flush=True)

    # --- 1C: Extract 120 WikiText paragraph M8 IR centroids for Gate 18 ---
    print("\n--- [1C] Extracting 120 WikiText M8 IR centroids (layer 16) for Gate 18 ---", flush=True)
    llama_centroids = _extract_paragraph_ir_centroids(model, tok, paras[:120], layer_idx=16, max_len=128, device=device)
    print(f"  Extracted Llama-3-8B centroids: shape={llama_centroids.shape}", flush=True)

    receipt["suite1_llama3_8b"] = {
        "model_id": LLAMA_ID,
        "native_max_position_embeddings": int(model.config.max_position_embeddings),
        "spec": spec.to_dict(),
        "rescue_32k": {
            "context_length": ctx_32k,
            "context_multiplier": ctx_32k / float(model.config.max_position_embeddings),
            "max_active_rebased_position": 4 + 8 * 32 + 256,
            "wikitext_nll_mean": {k: round(float(np.mean(v)), 4) for k, v in nll_arms.items()},
            "wikitext_ppl_mean": {k: round(math.exp(min(float(np.mean(v)), 20.0)), 2) for k, v in nll_arms.items()},
            "wikitext_nll_per_passage": nll_arms,
            "passkey_needles": needle_results,
            "fold_rebased_memory_stats": sample_mem_stats,
        },
        "monoid_flat_fold": {
            "wikitext_4k_nll": monoid_nll,
            "scaling_latency_and_slots": latency_table,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _save_receipt(receipt)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return llama_centroids


def run_suite2_qwen3(
    raw_wt: str,
    paras: list[str],
    llama_centroids: np.ndarray,
    device: torch.device,
    receipt: dict[str, Any],
) -> None:
    print(f"\n================ SUITE 2: {QWEN_ID} (40K native, QK-Norm) ================", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(QWEN_ID)
    model = _load_bf16_model(QWEN_ID, device)
    spec = coherence_llm.inspect_model(model, block_size=32)
    print(f"Loaded {QWEN_ID}: {spec.to_dict()}", flush=True)
    wt_ids = tok(raw_wt, add_special_tokens=False)["input_ids"]

    # --- 2A: M7+M8 3-bit KIVI (Flat + Spherical IVF) @ 16K + LivingCache Zero-Prefill Resume ---
    print("\n--- [2A] FoldKVCache M7+M8 (3-bit KIVI Flat & IVF) @ 16K + LivingCache ---", flush=True)
    ctx_16k = 16384
    offload_cold = bool(receipt["vram_gib"] < 40.0)
    cfg_win = FoldKVConfig(block_size=32, sink_tokens=4, window_size=256, k_unfold=0, cold_bits=3, offload_cold_to_cpu=offload_cold)
    cfg_flat = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=8, cold_bits=3,
        index_mode="flat", offload_cold_to_cpu=offload_cold,
    )
    cfg_ivf = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=8, cold_bits=3,
        index_mode="ivf", ivf_clusters=32, ivf_nprobe=6, offload_cold_to_cpu=offload_cold,
    )

    depths = [0.10, 0.18, 0.27, 0.35, 0.44, 0.52, 0.60, 0.68, 0.77, 0.85]
    rng = random.Random(2027)
    passkeys = [f"{rng.randint(10000, 99999)}" for _ in depths]
    qwen_needles: dict[str, dict[str, Any]] = {
        "dense_bf16_16k": {"hits": 0, "total": len(depths), "details": []},
        "window_only_16k": {"hits": 0, "total": len(depths), "details": []},
        "fold_m78_3bit_flat_k8_16k": {"hits": 0, "total": len(depths), "details": []},
        "fold_m78_3bit_ivf_k8_16k": {"hits": 0, "total": len(depths), "details": []},
    }
    qwen_mem_stats: dict[str, Any] = {}
    for idx, (depth, pk) in enumerate(zip(depths, passkeys)):
        prompt, _ = _build_passkey_prompt(tok, wt_ids[100000:], target_len=ctx_16k, depth_frac=depth, passkey=pk)
        for arm_name, cfg in (
            ("dense_bf16_16k", None),
            ("window_only_16k", cfg_win),
            ("fold_m78_3bit_flat_k8_16k", cfg_flat),
            ("fold_m78_3bit_ivf_k8_16k", cfg_ivf),
        ):
            gen_txt, st = _greedy_decode_passkey(model, tok, prompt, fold_cfg=cfg, max_new_tokens=10, device=device)
            hit = pk in gen_txt
            qwen_needles[arm_name]["hits"] += int(hit)
            qwen_needles[arm_name]["details"].append(
                {"depth": depth, "passkey": pk, "hit": hit, "output": gen_txt.strip()[:40], "elapsed_s": st["elapsed_s"]}
            )
            if arm_name == "fold_m78_3bit_flat_k8_16k" and idx == 0:
                qwen_mem_stats = st
        print(
            f"  Qwen3 16K Needle {idx+1:2d}/10 (depth={depth:.2f}, key={pk}) | "
            f"dense={qwen_needles['dense_bf16_16k']['details'][-1]['hit']} | "
            f"win={qwen_needles['window_only_16k']['details'][-1]['hit']} | "
            f"flat_k8={qwen_needles['fold_m78_3bit_flat_k8_16k']['details'][-1]['hit']} | "
            f"ivf_k8={qwen_needles['fold_m78_3bit_ivf_k8_16k']['details'][-1]['hit']}",
            flush=True,
        )

    # LivingCache BF16 16K zero-prefill save/load & tamper rejection
    print("  Testing LivingCache.save()/load() exact BF16 resume @ 4K...", flush=True)
    lc_prompt = torch.tensor([wt_ids[:4096]], dtype=torch.long, device=device)
    lc_next = torch.tensor([[wt_ids[4096]]], dtype=torch.long, device=device)
    with tempfile.TemporaryDirectory() as td:
        lc_path = Path(td) / "qwen3_4k.lcache"
        with attach_fold_memory(model, config=cfg_flat) as cache:
            with torch.inference_mode():
                model(input_ids=lc_prompt, past_key_values=cache, use_cache=True)
            saved_p, lc_sha = LivingCache.save(cache, lc_path, metadata={"model": QWEN_ID})
            with torch.inference_mode():
                logits_s1 = model(input_ids=lc_next, past_key_values=cache, use_cache=True).logits.float()

        lc_size_mib = saved_p.stat().st_size / (1024 * 1024)
        reloaded = LivingCache.load(saved_p, device=device)
        with attach_fold_memory(model, cache=reloaded):
            with torch.inference_mode():
                logits_s2 = model(input_ids=lc_next, past_key_values=reloaded, use_cache=True).logits.float()
        lc_max_diff = float((logits_s1 - logits_s2).abs().max().item())

        # Tamper rejection check
        raw_b = bytearray(saved_p.read_bytes())
        raw_b[-1] ^= 0xFF
        saved_p.write_bytes(bytes(raw_b))
        tamper_rejected = False
        try:
            LivingCache.load(saved_p, verify=True)
        except ValueError:
            tamper_rejected = True

    living_cache_res = {
        "seq_len": 4096,
        "file_mib": round(lc_size_mib, 2),
        "sha256_prefix": lc_sha[:16],
        "resume_logits_max_abs_diff": lc_max_diff,
        "tamper_rejected": tamper_rejected,
    }
    print(f"  LivingCache result: {living_cache_res}", flush=True)

    # --- 2B: Cross-Tokenizer Gate 18 Portable Memory (Llama-3-8B <-> Qwen3-8B) ---
    print("\n--- [2B] Gate 18 Cross-Tokenizer Portable Memory (Llama-3-8B -> Qwen3-8B) ---", flush=True)
    qwen_centroids = _extract_paragraph_ir_centroids(model, tok, paras[:120], layer_idx=18, max_len=128, device=device)
    aligner = CrossModelAligner.fit(
        llama_centroids[:80],
        qwen_centroids[:80],
        dim=64,
        src_name=LLAMA_ID,
        dst_name=QWEN_ID,
    )
    eval_g18 = aligner.evaluate(llama_centroids[80:], qwen_centroids[80:])
    with tempfile.TemporaryDirectory() as td:
        vault = PortableVault.from_latents({16: llama_centroids[80:]}, source_model=LLAMA_ID)
        v_path = vault.save(Path(td) / "llama_to_qwen.vault")
        v_reloaded = PortableVault.load(v_path)
        v_transported = v_reloaded.transport_with_aligner(aligner, layer_idx=16)
        vault_roundtrip_ok = (v_transported.layer_arrays[16].shape[0] == 40)
    portable_res = {
        "src_model": LLAMA_ID,
        "dst_model": QWEN_ID,
        "n_fit": 80,
        "n_eval": 40,
        "chart_dim": 64,
        "eval_metrics": eval_g18,
        "vault_roundtrip_ok": vault_roundtrip_ok,
    }
    print(f"  Gate 18 Cross-Tokenizer result: {portable_res}", flush=True)

    # --- 2C: Full End-to-End Structural Pipeline (anatomy -> imatrix -> compact -> SplitUV -> Tuning Fork -> Chord-KL) ---
    print("\n--- [2C] Lohe Anatomy -> GQA Compact -> SplitUV -> Tuning Fork -> Chord-KL ---", flush=True)
    cal_ids = torch.tensor([wt_ids[i * 256 : (i + 1) * 256] for i in range(8)], dtype=torch.long)
    val_ids = torch.tensor([wt_ids[(8 + i) * 256 : (9 + i) * 256] for i in range(8)], dtype=torch.long)

    anat_rep = anatomy.scan(model, cal_ids, block_size=32, batch_size=2, device=device)
    print(f"  Lohe Anatomy Summary: {anat_rep.summary()}", flush=True)

    # Sample key chart_phase on layer 18
    sample_k: list[torch.Tensor] = []
    hk_k = model.model.layers[18].self_attn.k_proj.register_forward_hook(
        lambda _m, _i, o: sample_k.append(o.detach().float()[0, :, : spec.head_dim].cpu())
    )
    with torch.inference_mode():
        model(input_ids=cal_ids[:1].to(device), use_cache=False)
    hk_k.remove()
    phase_rep = anatomy.classify_chart(sample_k[0])
    print(f"  Layer-18 K chart_phase: phase={phase_rep.phase}, R={phase_rep.order_parameter_key:.3f}, PR={phase_rep.participation_ratio_key:.2f}", flush=True)

    # Lohe binary imatrix export round-trip
    with tempfile.TemporaryDirectory() as td:
        im = optimize.generate_lohe_imatrix(anat_rep, intermediate_size=model.config.intermediate_size)
        im_path = optimize.write_imatrix(im, Path(td) / "qwen3_lohe.imatrix")
        im_back = optimize.read_imatrix(im_path)
        imatrix_ok = (len(im_back) == len(im)) and all(np.allclose(im[k], im_back[k]) for k in im)

    # Capture pristine layer targets (for Tuning Fork) + train/val Top-K Chords (for Chord-KL & evaluation)
    pristine = heal.capture_pristine_targets(model, cal_ids, batch_size=2, device=device)
    train_chord = heal.capture_top_k_chord(model, cal_ids, top_k=64, batch_size=2, device=device)
    val_chord = heal.capture_top_k_chord(model, val_ids, top_k=64, batch_size=2, device=device)
    ce_base, kl_base = heal.eval_ce_and_chord_kl(model, val_ids, val_chord, batch_size=2, device=device)
    print(f"  [Stage 0] Pristine baseline   : val_CE={ce_base:.4f} (PPL={math.exp(ce_base):.2f}), val_KL={kl_base:.6f}", flush=True)

    # Stage 1: Physical GQA mean-bias compaction (1 KV group = 4 Q heads per layer across layers 16..23)
    compact_layers = list(range(16, 24))
    comp_rep = optimize.fold_kv_groups_mean_bias(
        model, anat_rep, groups_per_layer=1, layers=compact_layers, compact=True
    )
    ce_comp, kl_comp = heal.eval_ce_and_chord_kl(model, val_ids, val_chord, batch_size=2, device=device)
    print(
        f"  [Stage 1] Physical GQA Compact: attn_param_red={comp_rep.param_reduction_frac:.3f}, "
        f"kv_red={comp_rep.kv_head_reduction_frac:.3f}, val_CE={ce_comp:.4f}, val_KL={kl_comp:.4f}",
        flush=True,
    )

    # Stage 2: Zero-training SplitUV Q/K Factoring (cut_ratio=0.25 across all 36 layers)
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=32)
    ce_uv, kl_uv = heal.eval_ce_and_chord_kl(model, val_ids, val_chord, batch_size=2, device=device)
    print(
        f"  [Stage 2] + SplitUV Q/K (25%) : qk_param_red={uv_rep.actual_reduction_frac:.3f}, "
        f"val_CE={ce_uv:.4f}, val_KL={kl_uv:.4f}",
        flush=True,
    )

    # Stage 3: Zero-Backprop Closed-Form Analytical Tuning Fork Healing
    tf_rep = heal.heal_closed_form_tuning_fork(model, cal_ids, pristine, ridge_alpha=0.05, batch_size=2, device=device)
    ce_tf, kl_tf = heal.eval_ce_and_chord_kl(model, val_ids, val_chord, batch_size=2, device=device)
    print(
        f"  [Stage 3] + Tuning Fork (0-BP): o_err {tf_rep.mean_o_proj_err_before:.4f}->{tf_rep.mean_o_proj_err_after:.4f}, "
        f"d_err {tf_rep.mean_down_proj_err_before:.4f}->{tf_rep.mean_down_proj_err_after:.4f}, "
        f"val_CE={ce_tf:.4f}, val_KL={kl_tf:.4f} ({tf_rep.elapsed_seconds:.1f}s)",
        flush=True,
    )

    # Stage 4: Zero-Drift Top-K Chord-KL Micro-TX Repair
    gc.collect()
    torch.cuda.empty_cache()
    if receipt["vram_gib"] < 28.0:
        ckl_layers: list[int] | None = list(range(16, 24))
        ckl_targets: tuple[str, ...] = ("o_proj",)
        ckl_bs = 1
    elif receipt["vram_gib"] < 65.0:
        ckl_layers = list(range(16, 28))
        ckl_targets = ("o_proj", "down_proj")
        ckl_bs = 1
    else:
        ckl_layers = None
        ckl_targets = ("o_proj", "down_proj")
        ckl_bs = 2
    ckl_rep = heal.heal_chord_kl_microtx(
        model,
        cal_ids,
        val_ids,
        train_chord,
        val_chord,
        target_modules=ckl_targets,
        layers=ckl_layers,
        n_steps=20,
        lr=3e-5,
        batch_size=ckl_bs,
        val_every=5,
        device=device,
    )
    ce_ckl, kl_ckl = heal.eval_ce_and_chord_kl(model, val_ids, val_chord, batch_size=2, device=device)
    print(
        f"  [Stage 4] + Chord-KL Micro-TX : val_CE={ce_ckl:.4f} (PPL={math.exp(ce_ckl):.2f}), "
        f"val_KL={kl_ckl:.4f}, rollbacks={ckl_rep.rollbacks} ({ckl_rep.elapsed_seconds:.1f}s)",
        flush=True,
    )

    receipt["suite2_qwen3_8b"] = {
        "model_id": QWEN_ID,
        "spec": spec.to_dict(),
        "virtual_memory_16k": {
            "context_length": ctx_16k,
            "passkey_needles": qwen_needles,
            "fold_flat_memory_stats": qwen_mem_stats,
            "living_cache": living_cache_res,
        },
        "gate18_portable_memory": portable_res,
        "structural_pipeline": {
            "anatomy_summary": anat_rep.summary(),
            "layer18_chart_phase": phase_rep.to_dict(),
            "imatrix_roundtrip_ok": imatrix_ok,
            "compaction": comp_rep.to_dict(),
            "split_uv": uv_rep.to_dict(),
            "tuning_fork": tf_rep.to_dict(),
            "chord_kl": ckl_rep.to_dict(),
            "heldout_progression": {
                "stage0_pristine": {"val_ce": round(ce_base, 4), "val_ppl": round(math.exp(ce_base), 2), "val_kl": round(float(kl_base or 0.0), 6)},
                "stage1_gqa_compact": {"val_ce": round(ce_comp, 4), "val_ppl": round(math.exp(ce_comp), 2), "val_kl": round(float(kl_comp or 0.0), 4)},
                "stage2_plus_split_uv": {"val_ce": round(ce_uv, 4), "val_ppl": round(math.exp(ce_uv), 2), "val_kl": round(float(kl_uv or 0.0), 4)},
                "stage3_plus_tuning_fork": {"val_ce": round(ce_tf, 4), "val_ppl": round(math.exp(ce_tf), 2), "val_kl": round(float(kl_tf or 0.0), 4)},
                "stage4_plus_chord_kl": {"val_ce": round(ce_ckl, 4), "val_ppl": round(math.exp(ce_ckl), 2), "val_kl": round(float(kl_ckl or 0.0), 4)},
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _save_receipt(receipt)


def main() -> None:
    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required for cloud qualification."
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(
        f"=== coherence-llm v{coherence_llm.__version__} Cloud GPU Qualification ({gpu_name}, {vram_gib:.1f} GiB) ===",
        flush=True,
    )

    raw_wt, paras = _load_wikitext_text()
    print(f"Loaded WikiText-103: {len(paras)} paragraphs, {len(raw_wt):,} chars", flush=True)

    receipt: dict[str, Any] = {
        "package": "coherence-llm",
        "package_version": coherence_llm.__version__,
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 1),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
    }
    _save_receipt(receipt)

    llama_centroids = run_suite1_llama3(raw_wt, paras, device, receipt)
    run_suite2_qwen3(raw_wt, paras, llama_centroids, device, receipt)

    receipt["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    _save_receipt(receipt)
    print(f"\n=== ALL SUITES COMPLETE in {receipt['total_elapsed_s']}s -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
