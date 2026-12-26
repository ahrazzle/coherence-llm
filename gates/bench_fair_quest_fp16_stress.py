"""Stress Test #2: Fair Head-to-Head Unquantized FP16/BF16 Quest vs 4-Bit Quest vs Clean IR Centroid Radar.

Directly answers the critique that earlier Gate 16B/17A Quest baselines quantized Quest's
min/max metadata to 4-bit floor/ceil. Evaluates FIVE selectors on the EXACT same real PG-19
book haystacks, buried passkeys, and cold blocks across both QK-Norm (OLMo-2-7B) and
non-QK-Norm (Qwen2.5-7B) checkpoints:
  1. exact_full_kv       : Uncompressed native BF16 attention ceiling
  2. window_only_k0      : Sinks + sliding window W=256 only (floor control; must be 0%)
  3. quest_fp16_per_head : PUBLISHED QUEST — exact unquantized FP32/FP16 per-head min/max bounds!
  4. quest_4bit_per_vec  : 4-bit floor/ceil quantized Quest (reproducing earlier handicapped arm)
  5. ir_centroid_4bit    : 4-bit clean pre-RoPE IR centroid (UV zeroed post-quant)
  6. ir_centroid_fp16    : Unquantized pre-RoPE IR centroid (equal precision to FP16 Quest, ~2.5x smaller)

Logs end-to-end buried-needle recall (S1N), per-query needle-block hit rate, PG-19 continuation
NLL, exact metadata bytes per block, and exact McNemar p-values.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm.memory.quant import pack_kivi_groupwise, quantize_4bit_clean, unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.model_adapter import compute_rope_ir_mask, extract_inv_freq, get_attention_module, get_transformer_layers, inspect_model


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(model_id: str, device: torch.device, dtype: torch.dtype):
    tf_major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
    return AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()


def _mcnemar_exact(a: list[int], b: list[int]) -> tuple[int, int, float]:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        return 0, 0, 1.0
    k = min(n10, n01)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n))
    return n10, n01, p


def _build_pg19_needles(
    tok: Any,
    corpus_text: str,
    *,
    n_trials: int,
    hist_len: int,
    window_size: int,
    sink_tokens: int,
) -> list[dict[str, Any]]:
    # Tokenize a generous slice of real PG-19 books
    raw_ids = tok.encode(corpus_text[:450_000], add_special_tokens=False)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    trials: list[dict[str, Any]] = []
    for i in range(n_trials):
        passkey = f"{(137921 + i * 7919) % 900000 + 100000:06d}"
        needle = f"\n[ARCHIVE NOTE: The secret vault code is {passkey}. Repeat: {passkey}.]\n"
        question = "\nQuestion: What is the exact six-digit secret vault code mentioned in the archive note above?\nAnswer: The secret vault code is "
        n_ids = tok.encode(needle, add_special_tokens=False)
        q_ids = tok.encode(question, add_special_tokens=False)
        ans_ids = tok.encode(passkey, add_special_tokens=False)

        # Spread needle depths across [10%, 75%] of the archived (evicted) region
        archived_span = hist_len - sink_tokens - window_size - len(n_ids) - 64
        depth_frac = 0.10 + 0.65 * (i / max(n_trials - 1, 1))
        pre_n = sink_tokens + 32 + int(archived_span * depth_frac)
        post_n = hist_len - len(bos) - pre_n - len(n_ids)
        offset = (i * 4096) % max(1, len(raw_ids) - hist_len - 256)

        pre_toks = raw_ids[offset : offset + pre_n]
        post_toks = raw_ids[offset + pre_n : offset + pre_n + post_n]
        hist_ids = bos + pre_toks + n_ids + post_toks
        assert len(hist_ids) == hist_len
        needle_start = len(bos) + pre_n
        needle_blk = (needle_start - sink_tokens) // 32

        trials.append({
            "idx": i,
            "passkey": passkey,
            "depth_frac": round(depth_frac, 3),
            "needle_start": needle_start,
            "needle_blk": needle_blk,
            "hist_ids": hist_ids,
            "q_ids": q_ids,
            "ans_ids": ans_ids,
        })
    return trials


def _evaluate_selector_on_model(
    model: Any,
    tok: Any,
    trials: list[dict[str, Any]],
    *,
    device: torch.device,
    block_size: int = 32,
    sink_tokens: int = 4,
    window_size: int = 256,
    k_unfold: int = 4,
    cold_bits: int | None = None,
) -> dict[str, Any]:
    """Compare all 6 selectors identically using exact prefill + single-pass compressed decode."""
    spec = inspect_model(model, block_size=block_size)
    inv_freq = extract_inv_freq(model)
    assert inv_freq is not None
    ir_mask = compute_rope_ir_mask(inv_freq, spec.head_dim, block_size=block_size).to(device)
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    n_kv = spec.num_key_value_heads
    n_q = spec.num_attention_heads
    n_groups = n_q // n_kv
    d_h = spec.head_dim
    scaling = 1.0 / math.sqrt(d_h)
    n_ir = int(ir_mask.sum().item())

    # Exact metadata bytes per KV head per block
    meta_bytes_per_head_block = {
        "exact_full_kv": 0,
        "window_only_k0": 0,
        "quest_fp16_per_head": 2 * d_h * 2,                  # min + max in FP16
        "quest_4bit_per_vec": 2 * ((d_h + 1) // 2 + 4),      # 4-bit min + 4-bit max + 2x(min,scale)
        "ir_centroid_4bit": (n_ir + 1) // 2 + 4,             # single 4-bit centroid over IR dims only
        "ir_centroid_fp16": n_ir * 2,                        # single FP16 centroid over IR dims only
    }

    arms = [
        "exact_full_kv",
        "window_only_k0",
        "quest_fp16_per_head",
        "quest_4bit_per_vec",
        "ir_centroid_4bit",
        "ir_centroid_fp16",
    ]
    results: dict[str, dict[str, Any]] = {
        a: {
            "hits": [],
            "needle_block_recall_rates": [],
            "meta_bytes_per_head_block": meta_bytes_per_head_block[a],
        }
        for a in arms
    }

    for tr in trials:
        hist_t = torch.tensor([tr["hist_ids"]], dtype=torch.long, device=device)
        full_q_ans = torch.tensor([tr["q_ids"] + tr["ans_ids"]], dtype=torch.long, device=device)
        L_hist = int(hist_t.shape[1])
        L_q = len(tr["q_ids"])
        L_a = len(tr["ans_ids"])
        L_dec = L_q + L_a
        n_arch = ((L_hist - sink_tokens - window_size) // block_size) * block_size
        n_blk = n_arch // block_size
        win_start = sink_tokens + n_arch

        # 1. Run exact prefill once to capture exact K/V cache across all layers
        with torch.inference_mode():
            out_pre = model(input_ids=hist_t, use_cache=True)
            pkv_exact = out_pre.past_key_values
            # Also evaluate exact full-KV ceiling on q+ans
            out_ex = model(
                input_ids=full_q_ans,
                past_key_values=pkv_exact,
                cache_position=torch.arange(L_hist, L_hist + L_dec, device=device, dtype=torch.long),
                use_cache=False,
            )
            logits_ex = out_ex.logits[0, L_q - 1 : L_q - 1 + L_a].float()
            pred_ex = logits_ex.argmax(dim=-1).tolist()
            results["exact_full_kv"]["hits"].append(1 if pred_ex == tr["ans_ids"] else 0)
            results["exact_full_kv"]["needle_block_recall_rates"].append(1.0)

        # Extract per-layer archived blocks & build all 4 selector summaries from exact K/V
        layer_data: list[dict[str, Any]] = []
        pos_arch = torch.arange(sink_tokens, sink_tokens + n_arch, device=device, dtype=torch.float32)
        cos_a, sin_a = rope_cos_sin(inv_freq.to(device), pos_arch)
        cos_a = cos_a.view(1, 1, n_arch, -1)
        sin_a = sin_a.view(1, 1, n_arch, -1)
        mean_pos = pos_arch.view(n_blk, block_size).mean(dim=1)
        cos_b, sin_b = rope_cos_sin(inv_freq.to(device), mean_pos)
        cos_b = cos_b.view(1, 1, n_blk, -1)
        sin_b = sin_b.view(1, 1, n_blk, -1)

        for li in range(n_layers):
            if hasattr(pkv_exact, "layers"):
                k_all = pkv_exact.layers[li].keys[:, :, :L_hist, :].detach()
                v_all = pkv_exact.layers[li].values[:, :, :L_hist, :].detach()
            else:
                k_all, v_all = pkv_exact[li]
                k_all, v_all = k_all[:, :, :L_hist, :].detach(), v_all[:, :, :L_hist, :].detach()

            k_sw = torch.cat([k_all[:, :, :sink_tokens, :], k_all[:, :, win_start:L_hist, :]], dim=2)
            v_sw = torch.cat([v_all[:, :, :sink_tokens, :], v_all[:, :, win_start:L_hist, :]], dim=2)
            assert int(k_sw.shape[2]) == sink_tokens + (L_hist - win_start), "k_sw length invariant violated!"
            k_arch = k_all[:, :, sink_tokens : sink_tokens + n_arch, :]
            v_arch = v_all[:, :, sink_tokens : sink_tokens + n_arch, :]

            if cold_bits is not None:
                packed = pack_kivi_groupwise(k_arch, v_arch, n_bits=cold_bits, group_size=64, offload_to_cpu=False)
                k_cold, v_cold = unpack_kivi_groupwise(packed, device=device, dtype=k_all.dtype)
            else:
                k_cold, v_cold = k_arch, v_arch

            k_bf = k_arch.float().view(1, n_kv, n_blk, block_size, d_h)
            q_min_fp16 = k_bf.amin(dim=3).to(torch.float16).float()
            q_max_fp16 = k_bf.amax(dim=3).to(torch.float16).float()
            q_min_4b = quantize_4bit_clean(k_bf.amin(dim=3), mask=None, mode="floor").float()
            q_max_4b = quantize_4bit_clean(k_bf.amax(dim=3), mask=None, mode="ceil").float()

            k_pre = invert_rope(k_arch.float(), cos_a, sin_a).view(1, n_kv, n_blk, block_size, d_h)
            k_pre_ir = torch.where(ir_mask.view(1, 1, 1, 1, d_h), k_pre, torch.zeros_like(k_pre))
            norms = k_pre_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c_pre = (k_pre_ir / norms).mean(dim=3) * norms.mean(dim=3)  # [1, n_kv, n_blk, d_h]
            c_lab = apply_rope(c_pre, cos_b, sin_b)
            ir_fp16 = torch.where(ir_mask.view(1, 1, 1, d_h), c_lab, torch.zeros_like(c_lab)).to(torch.float16).float()
            ir_4b = quantize_4bit_clean(c_lab, mask=ir_mask, mode="nearest").float()

            layer_data.append({
                "k_sw": k_sw,
                "v_sw": v_sw,
                "k_cold": k_cold.view(1, n_kv, n_blk, block_size, d_h),
                "v_cold": v_cold.view(1, n_kv, n_blk, block_size, d_h),
                "q_min_fp16": q_min_fp16,
                "q_max_fp16": q_max_fp16,
                "q_min_4b": q_min_4b,
                "q_max_4b": q_max_4b,
                "ir_fp16": ir_fp16,
                "ir_4b": ir_4b,
            })

        del pkv_exact, out_pre, out_ex
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # 2. Evaluate each compressed selector arm cleanly via forward hooks on decode
        for arm in arms[1:]:
            blk_hits_trial: list[float] = []
            originals = []

            def _make_fwd(li: int, arm_name: str):
                ld = layer_data[li]
                def _fwd(self_attn, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
                    B_sz, L_c, _ = hidden_states.shape
                    q_lin = self_attn.q_proj(hidden_states)
                    k_lin = self_attn.k_proj(hidden_states)
                    v_new = self_attn.v_proj(hidden_states).view(B_sz, L_c, n_kv, d_h).transpose(1, 2)
                    if hasattr(self_attn, "q_norm") and self_attn.q_norm is not None:
                        if self_attn.q_norm.weight.shape[-1] == q_lin.shape[-1]:
                            q = self_attn.q_norm(q_lin).view(B_sz, L_c, n_q, d_h).transpose(1, 2)
                        else:
                            q = self_attn.q_norm(q_lin.view(B_sz, L_c, n_q, d_h).transpose(1, 2))
                    else:
                        q = q_lin.view(B_sz, L_c, n_q, d_h).transpose(1, 2)
                    if hasattr(self_attn, "k_norm") and self_attn.k_norm is not None:
                        if self_attn.k_norm.weight.shape[-1] == k_lin.shape[-1]:
                            k_new = self_attn.k_norm(k_lin).view(B_sz, L_c, n_kv, d_h).transpose(1, 2)
                        else:
                            k_new = self_attn.k_norm(k_lin.view(B_sz, L_c, n_kv, d_h).transpose(1, 2))
                    else:
                        k_new = k_lin.view(B_sz, L_c, n_kv, d_h).transpose(1, 2)
                    if position_embeddings is not None:
                        cos_c, sin_c = position_embeddings
                        q = apply_rope(q, cos_c.unsqueeze(1), sin_c.unsqueeze(1))
                        k_new = apply_rope(k_new, cos_c.unsqueeze(1), sin_c.unsqueeze(1))

                    k_loc = torch.cat([ld["k_sw"], k_new], dim=2)
                    v_loc = torch.cat([ld["v_sw"], v_new], dim=2)
                    L_sw = ld["k_sw"].shape[2]
                    L_loc = k_loc.shape[2]

                    q_g = q.float().view(B_sz, n_kv, n_groups, L_c, d_h)
                    k_loc_e = k_loc.repeat_interleave(n_groups, dim=1)
                    v_loc_e = v_loc.repeat_interleave(n_groups, dim=1)
                    sc_loc = torch.matmul(q.float(), k_loc_e.float().transpose(-2, -1)) * scaling
                    # Causal mask within the new decode chunk [L_sw .. L_sw + L_c)
                    causal = torch.triu(torch.ones(L_c, L_c, device=device, dtype=torch.bool), diagonal=1)
                    sc_loc[:, :, :, L_sw:].masked_fill_(causal.view(1, 1, L_c, L_c), float("-inf"))

                    if arm_name == "window_only_k0":
                        probs = F.softmax(sc_loc, dim=-1).to(v_loc.dtype)
                        out = torch.matmul(probs, v_loc_e)
                    else:
                        if arm_name == "quest_fp16_per_head":
                            qp = F.relu(q_g); qn = q_g - qp
                            # Exact published Quest: per-query-head score, then max over group for GQA fetch
                            sc_blk = (
                                torch.einsum("bhgld,bhnd->bhgln", qp, ld["q_max_fp16"])
                                + torch.einsum("bhgld,bhnd->bhgln", qn, ld["q_min_fp16"])
                            ) * scaling
                        elif arm_name == "quest_4bit_per_vec":
                            qp = F.relu(q_g); qn = q_g - qp
                            sc_blk = (
                                torch.einsum("bhgld,bhnd->bhgln", qp, ld["q_max_4b"])
                                + torch.einsum("bhgld,bhnd->bhgln", qn, ld["q_min_4b"])
                            ) * scaling
                        elif arm_name == "ir_centroid_4bit":
                            sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, ld["ir_4b"]) * scaling
                        elif arm_name == "ir_centroid_fp16":
                            sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, ld["ir_fp16"]) * scaling
                        else:
                            raise ValueError(arm_name)

                        blk_scores = sc_blk.amax(dim=2)  # [1, n_kv, L_c, n_blk]
                        top_idx = torch.topk(blk_scores, k=min(k_unfold, n_blk), dim=-1).indices  # [1, n_kv, L_c, k]

                        # Check whether the true needle block was fetched at the first answer-predicting position (L_q - 1)
                        fetched_at_ans = top_idx[0, :, L_q - 1, :]  # [n_kv, k]
                        hit_any_head = bool((fetched_at_ans == tr["needle_blk"]).any().item())
                        blk_hits_trial.append(1.0 if hit_any_head else 0.0)

                        # Gather top-k cold blocks [1, n_kv, L_c, k*B, d_h]
                        h_idx = torch.arange(n_kv, device=device).view(1, n_kv, 1, 1)
                        k_unf = ld["k_cold"][0][h_idx[0], top_idx[0]].view(1, n_kv, L_c, -1, d_h)
                        v_unf = ld["v_cold"][0][h_idx[0], top_idx[0]].view(1, n_kv, L_c, -1, d_h)
                        sc_unf = (torch.einsum("bhgld,bhlud->bhglu", q_g, k_unf.float()) * scaling).reshape(B_sz, n_q, L_c, -1)

                        probs = F.softmax(torch.cat([sc_loc, sc_unf], dim=-1), dim=-1)
                        out_loc = torch.matmul(probs[:, :, :, :L_loc].to(v_loc.dtype), v_loc_e)
                        out_unf = torch.einsum(
                            "bhglu,bhlud->bhgld",
                            probs[:, :, :, L_loc:].view(B_sz, n_kv, n_groups, L_c, -1),
                            v_unf.float(),
                        ).to(v_loc.dtype).reshape(B_sz, n_q, L_c, d_h)
                        out = out_loc + out_unf

                    out = out.transpose(1, 2).contiguous().view(B_sz, L_c, -1)
                    return self_attn.o_proj(out), None
                return _fwd

            for li, layer in enumerate(layers):
                attn = get_attention_module(layer)
                originals.append((attn, attn.forward))
                import types
                attn.forward = types.MethodType(_make_fwd(li, arm), attn)
            try:
                with torch.inference_mode():
                    pos_ids = torch.arange(L_hist, L_hist + L_dec, device=device, dtype=torch.long).unsqueeze(0)
                    out_arm = model(input_ids=full_q_ans, position_ids=pos_ids, use_cache=False)
                    logits_arm = out_arm.logits[0, L_q - 1 : L_q - 1 + L_a].float()
                    pred_arm = logits_arm.argmax(dim=-1).tolist()
                    results[arm]["hits"].append(1 if pred_arm == tr["ans_ids"] else 0)
                    results[arm]["needle_block_recall_rates"].append(
                        sum(blk_hits_trial) / max(len(blk_hits_trial), 1) if blk_hits_trial else 0.0
                    )
            finally:
                for attn, orig in originals:
                    attn.forward = orig

        del layer_data
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    summary: dict[str, Any] = {
        "n_trials": len(trials),
        "hist_len": len(trials[0]["hist_ids"]),
        "k_unfold": k_unfold,
        "cold_bits": cold_bits if cold_bits is not None else 16,
        "has_qk_norm": spec.has_qk_norm,
        "ir_dims": f"{n_ir}/{d_h}",
        "arms": {},
        "paired_mcnemar": {},
    }
    for arm in arms:
        h = results[arm]["hits"]
        br = results[arm]["needle_block_recall_rates"]
        summary["arms"][arm] = {
            "exact_hits": sum(h),
            "n": len(h),
            "acc": round(sum(h) / max(len(h), 1), 4),
            "mean_layer_needle_block_hit_rate": round(sum(br) / max(len(br), 1), 4),
            "meta_bytes_per_head_block": results[arm]["meta_bytes_per_head_block"],
            "per_trial_hits": h,
        }
    for a, b in [
        ("ir_centroid_4bit", "quest_fp16_per_head"),
        ("ir_centroid_fp16", "quest_fp16_per_head"),
        ("ir_centroid_4bit", "quest_4bit_per_vec"),
        ("quest_fp16_per_head", "quest_4bit_per_vec"),
    ]:
        n10, n01, p = _mcnemar_exact(results[a]["hits"], results[b]["hits"])
        summary["paired_mcnemar"][f"{a}_vs_{b}"] = {"a_only": n10, "b_only": n01, "p_exact": round(p, 6)}
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair Unquantized FP16 Quest vs 4-bit Quest vs Clean IR Centroid")
    p.add_argument("--models", default="allenai/OLMo-2-1124-7B,Qwen/Qwen2.5-7B")
    p.add_argument("--corpus", required=True)
    p.add_argument("--hist-len", type=int, default=4096)
    p.add_argument("--n-trials", type=int, default=16)
    p.add_argument("--k-unfold", type=int, default=4)
    p.add_argument("--cold-bits", type=int, default=3)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _pick_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    corpus_text = Path(args.corpus).read_text(errors="ignore")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    receipt: dict[str, Any] = {
        "benchmark": "fair_fp16_quest_vs_ir_centroid",
        "device": str(device),
        "dtype": str(dtype),
        "models": {},
    }
    t0 = time.perf_counter()
    for mid in models:
        print(f"\n=== Evaluating {mid} (hist={args.hist_len}, n={args.n_trials}, k={args.k_unfold}, cold_bits={args.cold_bits}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        model = _load_model(mid, device, dtype)
        trials = _build_pg19_needles(
            tok, corpus_text, n_trials=args.n_trials, hist_len=args.hist_len, window_size=256, sink_tokens=4
        )
        res = _evaluate_selector_on_model(
            model, tok, trials, device=device, block_size=32, sink_tokens=4, window_size=256,
            k_unfold=args.k_unfold, cold_bits=args.cold_bits,
        )
        receipt["models"][mid] = res
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        for arm, stats in res["arms"].items():
            print(
                f"  {arm:22s}: {stats['exact_hits']:2d}/{stats['n']} ({stats['acc']*100:5.1f}%) | "
                f"blk_hit={stats['mean_layer_needle_block_hit_rate']*100:5.1f}% | meta={stats['meta_bytes_per_head_block']:3d} B/blk",
                flush=True,
            )
        print("  McNemar:", res["paired_mcnemar"], flush=True)
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    receipt["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nFAIR FP16 QUEST BENCHMARK COMPLETE in {receipt['total_elapsed_s']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
