#!/usr/bin/env python3
"""
Gate 9 (Track B): Pure-Geometry Architecture Compression Suite on Qwen/Qwen3-8B.

Tests three orthogonal pure-geometry compression mechanisms across the full 36-layer architecture:
  Exp B1 — Broad Self-Sampled + General Calibration Pruning Sweep (10%, 20%, 30% across ALL 36 layers):
           Generates diverse self-completions from pristine Qwen3-8B (history, science concepts, code,
           logic, everyday explanation — ZERO ARC-Challenge overlap!) + WikiText + GSM8K, then tests:
             * Lohe relative-kick ||w_h||/||x|| pruning + Static Mean-Bias Folding (ZERO backprop!)
             * + Broad-calibration Closed-Form Linear-Algebra Tuning Fork (ZERO backprop!)
           Evaluated on WikiText test, GSM8K test, and 500 untouched ARC-Challenge test items!

  Exp B2 — Cross-Layer KV Resonance Atlas & Adjacent-Layer KV Sharing (All 36 Layers):
           Measures pairwise adjacent-layer CKA / cosine alignment of K and V caches across all 35
           adjacent layer transitions, then tests live KV cache sharing for the top k in {4, 8, 12}
           most-resonant adjacent pairs (both direct KV reuse and closed-form linear transport M_K, M_V!).

  Exp B3 — Analytical U(1) RoPE UV/IR Frequency-Stratified Weight Compression on (W_Q, W_K):
           Tests whether UV (high-frequency) vs IR (low-frequency) RoPE planes inside static weight
           matrices W_Q and W_K have asymmetric low-rank compressibility at equal 25% and 50% QK param cuts!
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

MODEL_ID = "Qwen/Qwen3-8B"
OUT_PATH = Path("/content/gate9_trackB_geometry_compression_qwen3_8b.json")


def load_eval_and_cal_data(tokenizer: Any, model: Any, device: torch.device) -> dict[str, Any]:
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    arc_te = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    def pack(raw: str, n_seq: int, seq_len: int = 128) -> torch.Tensor:
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        return torch.tensor(ids[: n_seq * seq_len], dtype=torch.long).view(n_seq, seq_len)

    wt_tr_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    wt_te_txt = "\n".join(x for x in wt_te["text"] if len(x.strip()) > 0)
    gsm_tr_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_tr)
    gsm_te_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_te)

    # Generate diverse self-sampled completions from PRISTINE model (zero ARC overlap!)
    prompts = [
        "Explain how earthquakes occur along tectonic plate boundaries in clear terms:",
        "Write a concise Python function to compute the eigenvalues of a symmetric matrix:",
        "Compare the economic causes of the Industrial Revolution in Britain and Germany:",
        "Describe how photosynthesis converts sunlight into chemical energy step by step:",
        "Explain why ice floats on liquid water using molecular geometry:",
        "Summarize the difference between classical mechanics and statistical thermodynamics:",
        "Explain how antibiotics work against bacterial infections and why resistance emerges:",
        "Describe how a feedback loop stabilizes temperature inside a living organism:",
        "Explain how phase locking occurs in coupled pendulum clocks:",
        "Outline the major differences between parliamentary and presidential democracies:",
        "Describe how sound waves travel differently through air, water, and solid steel:",
        "Explain why seasons change over the course of a year on Earth:",
        "Describe the water cycle from ocean evaporation to groundwater recharge:",
        "Explain how neural synapses transmit chemical signals between cells:",
        "Compare renewable solar power with hydroelectric generation in grid stability:",
        "Explain the basic logic behind proof by mathematical induction with an example:",
    ]
    self_seqs = []
    print("  Generating 16 diverse self-sampled calibration completions from pristine Qwen3-8B...", flush=True)
    with torch.inference_mode():
        for p in prompts:
            inp = tokenizer(p, return_tensors="pt").to(device)
            gen = model.generate(
                **inp, max_new_tokens=112, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )[0].cpu().tolist()
            if len(gen) >= 128:
                self_seqs.append(gen[:128])
            else:
                self_seqs.append((gen + [tokenizer.eos_token_id or 0] * 128)[:128])
    self_t = torch.tensor(self_seqs, dtype=torch.long)  # [16, 128]

    # Broad 3-source calibration mix: 24 WT + 16 GSM8K + 16 Self-Generated = 56 seqs (7,168 tokens, ZERO ARC!)
    cal_broad = torch.cat([pack(wt_tr_txt, 24), pack(gsm_tr_txt, 16), self_t], dim=0)
    eval_wt = pack(wt_te_txt, 16)
    eval_gsm = pack(gsm_te_txt, 16)

    # 500 untouched ARC-Challenge test items
    arc_tok = []
    for r in arc_te:
        labels, texts, ans = r["choices"]["label"], r["choices"]["text"], r["answerKey"]
        if ans not in labels or len(labels) < 2:
            continue
        prompt = f"Question: {r['question']}\nAnswer:"
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        choice_seqs = []
        for ch in texts:
            c_ids = tokenizer(" " + ch, add_special_tokens=False)["input_ids"] or [tokenizer.eos_token_id or 0]
            choice_seqs.append((p_ids + c_ids, len(p_ids), len(c_ids)))
        arc_tok.append(dict(ans_idx=labels.index(ans), choice_seqs=choice_seqs))
        if len(arc_tok) >= 500:
            break

    return dict(cal_broad=cal_broad, eval_wt=eval_wt, eval_gsm=eval_gsm, arc_tok=arc_tok)


def eval_ce(model: Any, ids: torch.Tensor, device: torch.device) -> float:
    tot_l, tot_t = 0.0, 0
    with torch.inference_mode():
        for i in range(0, ids.shape[0], 4):
            b = ids[i : i + 4].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            tot_l += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
            tot_t += int(b[:, 1:].numel())
    return tot_l / max(tot_t, 1)


def eval_arc(model: Any, tok_items: list[dict[str, Any]], device: torch.device) -> tuple[float, float]:
    flat, slices, cur = [], [], 0
    for it in tok_items:
        n_c = len(it["choice_seqs"])
        slices.append((cur, cur + n_c, it["ans_idx"]))
        flat.extend(it["choice_seqs"])
        cur += n_c
    scores = np.zeros(len(flat), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, len(flat), 32):
            ch = flat[i : i + 32]
            ml = max(len(s[0]) for s in ch)
            batch = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            for bi, (f_ids, _, _) in enumerate(ch):
                L = len(f_ids)
                batch[bi, :L] = torch.tensor(f_ids, dtype=torch.long, device=device)
                am[bi, :L] = 1
            lp = F.log_softmax(model(input_ids=batch, attention_mask=am, use_cache=False).logits.float(), dim=-1)
            for bi, (f_ids, pl, cl) in enumerate(ch):
                tgt = batch[bi, pl : pl + cl]
                scores[i + bi] = float(lp[bi, pl - 1 : pl + cl - 1, :].gather(-1, tgt.unsqueeze(-1)).mean().item())
    accs, margins = [], []
    for s, e, ai in slices:
        sc = scores[s:e]
        g = sc[ai]
        bw = max(sc[j] for j in range(len(sc)) if j != ai)
        margins.append(g - bw)
        accs.append(1.0 if g > bw else 0.0)
    return float(np.mean(accs)), float(np.mean(margins))


# ==============================================================================
# EXP B2: Cross-Layer KV Resonance Atlas & Adjacent-Layer KV Sharing
# ==============================================================================
def run_exp_b2_cross_layer_kv_sharing(model: Any, data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    print("\n=== EXP B2: Cross-Layer KV Resonance Atlas & Adjacent-Layer KV Sharing (36 Layers) ===", flush=True)
    n_layers = model.config.num_hidden_layers
    cal_ids = data["cal_broad"][:12]  # 1,536 tokens for fast KV correlation + linear transport fit

    # Capture post-RoPE K and V at every layer [n_layers] -> CPU float32 [N_tok, n_kv*d_h]
    K_by_l: dict[int, list[torch.Tensor]] = {li: [] for li in range(n_layers)}
    V_by_l: dict[int, list[torch.Tensor]] = {li: [] for li in range(n_layers)}
    orig_fwd = modeling_qwen3.Qwen3Attention.forward

    def cap_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        _, k_lab = modeling_qwen3.apply_rotary_pos_emb(k_pre, k_pre, cos, sin)
        li = self.layer_idx
        K_by_l[li].append(k_lab.transpose(1, 2).reshape(-1, k_lab.shape[1] * self.head_dim).detach().float().cpu())
        V_by_l[li].append(v_raw.transpose(1, 2).reshape(-1, v_raw.shape[1] * self.head_dim).detach().float().cpu())
        return orig_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)

    with patch.object(modeling_qwen3.Qwen3Attention, "forward", cap_fwd):
        with torch.inference_mode():
            for i in range(0, cal_ids.shape[0], 4):
                model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)

    K_cat = {li: torch.cat(K_by_l[li], dim=0) for li in range(n_layers)}
    V_cat = {li: torch.cat(V_by_l[li], dim=0) for li in range(n_layers)}

    # Measure pairwise adjacent-layer cosine similarity & ridge linear-transport R^2!
    adj_rows = []
    transports: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for li in range(n_layers - 1):
        k0, k1 = K_cat[li].to(device), K_cat[li + 1].to(device)
        v0, v1 = V_cat[li].to(device), V_cat[li + 1].to(device)
        cos_k = float(F.cosine_similarity(k0, k1, dim=-1).mean().item())
        cos_v = float(F.cosine_similarity(v0, v1, dim=-1).mean().item())

        # Fit closed-form linear transport: k1 ≈ k0 @ M_k, v1 ≈ v0 @ M_v
        def fit_map(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, float]:
            G = A.T @ A
            lam = 0.05 * (torch.trace(G) / float(G.shape[0])).clamp_min(1e-6)
            G.diagonal().add_(lam)
            M = torch.linalg.solve(G, A.T @ B)
            pred = A @ M
            r2 = 1.0 - float((B - pred).pow(2).sum().item() / B.pow(2).sum().clamp_min(1e-8).item())
            return M.cpu(), r2

        Mk, r2_k = fit_map(k0, k1)
        Mv, r2_v = fit_map(v0, v1)
        transports[li + 1] = (Mk, Mv)
        adj_rows.append(
            dict(
                src=li, dst=li + 1,
                cos_k=round(cos_k, 4), cos_v=round(cos_v, 4),
                linear_r2_k=round(r2_k, 4), linear_r2_v=round(r2_v, 4),
                combined_r2=round(0.5 * (r2_k + r2_v), 4),
            )
        )

    ranked_pairs = sorted(adj_rows, key=lambda r: r["combined_r2"], reverse=True)
    print("  Top-5 most linearly resonant adjacent KV pairs:", [(r["src"], r["dst"], r["combined_r2"]) for r in ranked_pairs[:5]], flush=True)
    print("  Bottom-3 pairs:", [(r["src"], r["dst"], r["combined_r2"]) for r in ranked_pairs[-3:]], flush=True)

    # Test non-overlapping adjacent-layer KV sharing (so a donor layer isn't itself replaced!)
    base_wt = eval_ce(model, data["eval_wt"], device)
    base_arc, base_m = eval_arc(model, data["arc_tok"], device)

    sharing_results = []
    for k_share in [4, 8, 12]:
        # Greedily pick top k_share non-overlapping pairs (src -> dst where src is not in dst_set and dst is not in src_set)
        chosen: dict[int, int] = {}
        used_src, used_dst = set(), set()
        for r in ranked_pairs:
            s, d = r["src"], r["dst"]
            if s not in used_dst and d not in used_src and d not in used_dst:
                chosen[d] = s
                used_src.add(s)
                used_dst.add(d)
                if len(chosen) == k_share:
                    break

        for mode in ["direct_copy", "linear_transport"]:
            cache_k: dict[int, torch.Tensor] = {}
            cache_v: dict[int, torch.Tensor] = {}
            M_dev = {d: (transports[d][0].to(device=device, dtype=torch.bfloat16), transports[d][1].to(device=device, dtype=torch.bfloat16)) for d in chosen}

            def share_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                cos, sin = position_embeddings
                li = self.layer_idx

                if li in chosen:
                    src = chosen[li]
                    k_src, v_src = cache_k[src], cache_v[src]
                    if mode == "direct_copy":
                        k_lab, v_raw = k_src, v_src
                    else:
                        Mk, Mv = M_dev[li]
                        B, n_kv, T, dh = k_src.shape
                        k_lab = (k_src.transpose(1, 2).reshape(B, T, -1) @ Mk).reshape(B, T, n_kv, dh).transpose(1, 2)
                        v_raw = (v_src.transpose(1, 2).reshape(B, T, -1) @ Mv).reshape(B, T, n_kv, dh).transpose(1, 2)
                    q_lab, _ = modeling_qwen3.apply_rotary_pos_emb(q_pre, q_pre, cos, sin)
                else:
                    k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                    v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    q_lab, k_lab = modeling_qwen3.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)
                    if li in used_src:
                        cache_k[li] = k_lab
                        cache_v[li] = v_raw

                k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
                v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
                out = F.scaled_dot_product_attention(
                    q_lab, k_exp, v_exp,
                    attn_mask=attention_mask,
                    is_causal=(attention_mask is None),
                )
                out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return self.o_proj(out), None

            with patch.object(modeling_qwen3.Qwen3Attention, "forward", share_fwd):
                wt = eval_ce(model, data["eval_wt"], device)
                arc_a, arc_m = eval_arc(model, data["arc_tok"], device)

            row = dict(
                k_shared_layers=len(chosen),
                kv_memory_saved_pct=round(100.0 * len(chosen) / n_layers, 1),
                mode=mode,
                wt_ce=round(wt, 5),
                wt_delta_ce=round(wt - base_wt, 5),
                arc500_acc=round(arc_a, 4),
                arc500_delta_pp=round(100.0 * (arc_a - base_arc), 2),
                arc500_margin=round(arc_m, 5),
            )
            sharing_results.append(row)
            print(
                f"  [KV-Share k={len(chosen):2d} ({row['kv_memory_saved_pct']:4.1f}% saved) {mode:16s}] "
                f"WT ΔCE={row['wt_delta_ce']:+.4f} | ARC500={100*arc_a:5.2f}% ({row['arc500_delta_pp']:+.2f}pp)",
                flush=True,
            )

    return dict(base_wt=round(base_wt, 5), base_arc500=round(base_arc, 4), adjacent_atlas=adj_rows, sharing_interventions=sharing_results)


# ==============================================================================
# EXP B3: U(1) RoPE UV/IR Frequency-Stratified Weight Compression on (W_Q, W_K)
# ==============================================================================
def run_exp_b3_qk_uvir_weight_svd(model: Any, data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    print("\n=== EXP B3: Analytical U(1) RoPE UV/IR Weight Compression on (W_Q, W_K) ===", flush=True)
    layers = list(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    half = d_h // 2  # 64 RoPE planes: 0..31 = UV (high freq), 32..63 = IR (low freq)

    # Save pristine W_Q and W_K weights
    qk_snap = {}
    for li, layer in enumerate(layers):
        qk_snap[(li, "q")] = layer.self_attn.q_proj.weight.detach().cpu().clone()
        qk_snap[(li, "k")] = layer.self_attn.k_proj.weight.detach().cpu().clone()

    base_wt = eval_ce(model, data["eval_wt"], device)
    base_arc, _ = eval_arc(model, data["arc_tok"], device)

    def restore_qk():
        with torch.no_grad():
            for li, layer in enumerate(layers):
                layer.self_attn.q_proj.weight.copy_(qk_snap[(li, "q")].to(device))
                layer.self_attn.k_proj.weight.copy_(qk_snap[(li, "k")].to(device))

    # Measure singular-value spectrum energy concentration of UV (planes 0..31) vs IR (planes 32..63) in W_Q and W_K!
    uv_erank_q, ir_erank_q, uv_erank_k, ir_erank_k = [], [], [], []
    for li, layer in enumerate(layers):
        for tag, W_cpu, n_h, uv_l, ir_l in [
            ("q", qk_snap[(li, "q")], n_q, uv_erank_q, ir_erank_q),
            ("k", qk_snap[(li, "k")], n_kv, uv_erank_k, ir_erank_k),
        ]:
            W = W_cpu.float().view(n_h, d_h, -1)  # [n_h, 128, d_model]
            # RoPE rotate_half layout: plane m uses dims m and m + half!
            uv_dims = list(range(0, 32)) + list(range(64, 96))   # 64 UV dims (fastest 32 planes)
            ir_dims = list(range(32, 64)) + list(range(96, 128)) # 64 IR dims (slowest 32 planes)
            W_uv = W[:, uv_dims, :].reshape(-1, W.shape[-1]).to(device)
            W_ir = W[:, ir_dims, :].reshape(-1, W.shape[-1]).to(device)
            s_uv = torch.linalg.svdvals(W_uv)
            s_ir = torch.linalg.svdvals(W_ir)
            p_uv = (s_uv.pow(2) / s_uv.pow(2).sum()).clamp_min(1e-12)
            p_ir = (s_ir.pow(2) / s_ir.pow(2).sum()).clamp_min(1e-12)
            uv_l.append(float(torch.exp(-(p_uv * p_uv.log()).sum()).item()))
            ir_l.append(float(torch.exp(-(p_ir * p_ir.log()).sum()).item()))

    print(
        f"  Effective SVD Rank (all 36L mean): W_Q UV={np.mean(uv_erank_q):.1f} vs IR={np.mean(ir_erank_q):.1f} | "
        f"W_K UV={np.mean(uv_erank_k):.1f} vs IR={np.mean(ir_erank_k):.1f}",
        flush=True,
    )

    # Equal-parameter-cut SVD truncation: compress ONLY UV half vs ONLY IR half vs UNIFORM (both halves)
    # Cutting 1 half to rank_frac r_half removes (1 - r_half)/2 of total QK singular modes -> equal to uniform rank_frac = (1 + r_half)/2!
    uv_dims = list(range(0, 32)) + list(range(64, 96))
    ir_dims = list(range(32, 64)) + list(range(96, 128))
    svd_arms = []

    for total_keep_frac, mode in [
        (0.75, "uniform_svd"),
        (0.75, "compress_uv_only"),
        (0.75, "compress_ir_only"),
        (0.50, "uniform_svd"),
        (0.50, "compress_uv_only"),
        (0.50, "compress_ir_only"),
    ]:
        restore_qk()
        with torch.no_grad():
            for li, layer in enumerate(layers):
                for proj, n_h in [(layer.self_attn.q_proj, n_q), (layer.self_attn.k_proj, n_kv)]:
                    W = proj.weight.detach().float().view(n_h, d_h, -1)
                    d_in = W.shape[-1]
                    if mode == "uniform_svd":
                        M = W.reshape(n_h * d_h, d_in)
                        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
                        r = max(1, int(round(total_keep_frac * len(S))))
                        M_hat = (U[:, :r] * S[:r]) @ Vh[:r, :]
                        proj.weight.copy_(M_hat.to(proj.weight.dtype))
                    else:
                        # Keep one half exact (100% rank), compress the other half to rank_half = 2*total_keep_frac - 1
                        # Wait: at total_keep_frac=0.50, rank_half=0.0 would zero the half! Let's use 0.15/0.85 split for 0.50,
                        # and 0.50/1.00 split for 0.75 (exact same total rank sum!)
                        if total_keep_frac == 0.75:
                            r_lo, r_hi = 0.50, 1.00
                        else:
                            r_lo, r_hi = 0.15, 0.85
                        comp_dims = uv_dims if mode == "compress_uv_only" else ir_dims
                        keep_dims = ir_dims if mode == "compress_uv_only" else uv_dims
                        W_new = W.clone()
                        for dims_sub, rfrac in [(comp_dims, r_lo), (keep_dims, r_hi)]:
                            if rfrac >= 0.999:
                                continue
                            M = W[:, dims_sub, :].reshape(n_h * len(dims_sub), d_in)
                            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
                            r = max(1, int(round(rfrac * len(S))))
                            M_hat = (U[:, :r] * S[:r]) @ Vh[:r, :]
                            W_new[:, dims_sub, :] = M_hat.reshape(n_h, len(dims_sub), d_in)
                        proj.weight.copy_(W_new.reshape(n_h * d_h, d_in).to(proj.weight.dtype))

        wt = eval_ce(model, data["eval_wt"], device)
        arc_a, arc_m = eval_arc(model, data["arc_tok"], device)
        row = dict(
            keep_rank_frac=total_keep_frac, mode=mode,
            wt_ce=round(wt, 5), wt_delta_ce=round(wt - base_wt, 5),
            arc500_acc=round(arc_a, 4), arc500_delta_pp=round(100.0 * (arc_a - base_arc), 2),
        )
        svd_arms.append(row)
        print(f"  [QK-SVD keep={int(100*total_keep_frac)}% {mode:18s}] WT ΔCE={row['wt_delta_ce']:+.4f} | ARC500={100*arc_a:5.2f}% ({row['arc500_delta_pp']:+.2f}pp)", flush=True)

    restore_qk()
    return dict(
        base_wt=round(base_wt, 5), base_arc500=round(base_arc, 4),
        effective_rank_mean=dict(
            w_q_uv=round(float(np.mean(uv_erank_q)), 2), w_q_ir=round(float(np.mean(ir_erank_q)), 2),
            w_k_uv=round(float(np.mean(uv_erank_k)), 2), w_k_ir=round(float(np.mean(ir_erank_k)), 2),
        ),
        svd_interventions=svd_arms,
    )


# ==============================================================================
# EXP B1: Broad Self-Sampled Calibration Pruning Sweep (10% / 20% / 30% ALL 36L!)
# ==============================================================================
def run_exp_b1_broad_pruning_sweep(model: Any, data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    print("\n=== EXP B1: Broad Self-Sampled Pruning Sweep (10%, 20%, 30% across ALL 36 Layers) ===", flush=True)
    layers = list(model.model.layers)
    n_layers = len(layers)
    n_q = model.config.num_attention_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    cal_ids = data["cal_broad"]

    # Measure Lohe relative kick, mean head writes, MLP energies, and pristine layer targets in one pass
    cur_x: dict[int, torch.Tensor] = {}
    rk_sum = {li: torch.zeros(n_q) for li in range(n_layers)}
    mw_sum = {li: torch.zeros((n_q, model.config.hidden_size)) for li in range(n_layers)}
    sum_p2: dict[int, torch.Tensor] = {}
    y_o: dict[int, list[torch.Tensor]] = {li: [] for li in range(n_layers)}
    y_m: dict[int, list[torch.Tensor]] = {li: [] for li in range(n_layers)}
    tok_cnt = 0
    hs = []

    for li, layer in enumerate(layers):
        def mk_pre(l_i):
            def hk(_m, inp):
                cur_x[l_i] = inp[0].detach()
            return hk
        def mk_o(l_i, om):
            def hk(_m, inp, out):
                nonlocal tok_cnt
                y_o[l_i].append(out.detach().reshape(-1, out.shape[-1]).to(torch.float16).cpu())
                hi = inp[0].detach().float()
                B, T, _ = hi.shape
                if l_i == 0:
                    tok_cnt += B * T
                Wh = om.weight.detach().float().view(om.weight.shape[0], n_q, d_h)
                wh = torch.einsum("btnh,dnh->btnd", hi.view(B, T, n_q, d_h), Wh)
                xn = cur_x[l_i].float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                rk_sum[l_i] += (wh.norm(dim=-1) / xn).sum(dim=(0, 1)).cpu()
                mw_sum[l_i] += wh.sum(dim=(0, 1)).cpu()
            return hk
        def mk_m(l_i):
            def hk(_m, inp, out):
                y_m[l_i].append(out.detach().reshape(-1, out.shape[-1]).to(torch.float16).cpu())
                a = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                p2 = a.pow(2).sum(dim=0).cpu()
                sum_p2[l_i] = p2 if l_i not in sum_p2 else sum_p2[l_i] + p2
            return hk
        hs.append(layer.register_forward_pre_hook(mk_pre(li)))
        hs.append(layer.self_attn.o_proj.register_forward_hook(mk_o(li, layer.self_attn.o_proj)))
        hs.append(layer.mlp.down_proj.register_forward_hook(mk_m(li)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], 4):
            model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()

    rel_kick = {li: rk_sum[li] / max(tok_cnt, 1) for li in range(n_layers)}
    mean_write = {li: mw_sum[li] / max(tok_cnt, 1) for li in range(n_layers)}
    mlp_e = {li: sum_p2[li] * layers[li].mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu() for li in range(n_layers)}
    yo_cat = {li: torch.cat(y_o[li], dim=0) for li in range(n_layers)}
    ym_cat = {li: torch.cat(y_m[li], dim=0) for li in range(n_layers)}

    # Snapshot pristine o_proj & down_proj across all 36 layers
    prist_snap = {}
    for li, layer in enumerate(layers):
        prist_snap[(li, "o")] = layer.self_attn.o_proj.weight.detach().cpu().clone()
        prist_snap[(li, "m")] = layer.mlp.down_proj.weight.detach().cpu().clone()

    base_wt = eval_ce(model, data["eval_wt"], device)
    base_gsm = eval_ce(model, data["eval_gsm"], device)
    base_arc, base_m = eval_arc(model, data["arc_tok"], device)
    print(f"  PRISTINE: WT={base_wt:.4f} | GSM={base_gsm:.4f} | ARC500={100*base_arc:5.2f}% (margin={base_m:+.4f})", flush=True)

    sweep = []
    for pct, h_drop, m_frac in [(10, 3, 0.10), (20, 6, 0.20), (30, 9, 0.30)]:
        # Restore pristine
        with torch.no_grad():
            for li, layer in enumerate(layers):
                layer.self_attn.o_proj.weight.copy_(prist_snap[(li, "o")].to(device))
                layer.mlp.down_proj.weight.copy_(prist_snap[(li, "m")].to(device))

        masks_o, masks_m, biases_o = {}, {}, {}
        with torch.no_grad():
            for li, layer in enumerate(layers):
                # Prune heads by Lohe rel_kick
                drop_h = torch.topk(rel_kick[li], k=h_drop, largest=False).indices
                mo = torch.ones((1, n_q, d_h), dtype=torch.float32)
                b_sum = torch.zeros(model.config.hidden_size, dtype=torch.float32)
                for hi in drop_h.tolist():
                    mo[0, hi, :] = 0.0
                    b_sum += mean_write[li][hi]
                mo = mo.reshape(1, n_q * d_h)
                layer.self_attn.o_proj.weight.mul_(mo.to(device=device, dtype=torch.bfloat16))
                masks_o[li] = mo
                biases_o[li] = b_sum

                # Prune MLP by lowest write energy
                d_ff = len(mlp_e[li])
                drop_c = torch.topk(mlp_e[li], k=max(1, int(round(m_frac * d_ff))), largest=False).indices
                mm = torch.ones((1, d_ff), dtype=torch.float32)
                mm[0, drop_c] = 0.0
                layer.mlp.down_proj.weight.mul_(mm.to(device=device, dtype=torch.bfloat16))
                masks_m[li] = mm

        # Eval 1: Lohe + Static Mean-Bias Fold (ZERO repair!)
        b_hooks = []
        for li, layer in enumerate(layers):
            bv = biases_o[li].to(device=device, dtype=torch.bfloat16).view(1, 1, -1)
            def mk_b(b_vec):
                return lambda _m, _i, out: out + b_vec
            b_hooks.append(layer.self_attn.o_proj.register_forward_hook(mk_b(bv)))

        wt1, gsm1 = eval_ce(model, data["eval_wt"], device), eval_ce(model, data["eval_gsm"], device)
        arc1, m1 = eval_arc(model, data["arc_tok"], device)
        print(f"  [Cut {pct}% | Lohe+MeanBias       ] WT={wt1:.4f} | GSM={gsm1:.4f} | ARC500={100*arc1:5.2f}% (Δ={100*(arc1-base_arc):+.2f}pp, m={m1:+.4f})", flush=True)

        # Eval 2: + Broad-Calibration Closed-Form Linear Algebra Tuning Fork (ALL 36 layers, ZERO backprop!)
        t_cf = time.time()
        for li, layer in enumerate(layers):
            # Solve o_proj
            xo = []
            hk = layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: xo.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu()))
            with torch.inference_mode():
                for i in range(0, cal_ids.shape[0], 4):
                    model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
            hk.remove()
            X = torch.cat(xo, dim=0).to(device)
            Y = yo_cat[li].to(device=device, dtype=torch.float32) - biases_o[li].to(device).unsqueeze(0)
            W = layer.self_attn.o_proj.weight.detach().float()
            al = torch.nonzero(masks_o[li][0] > 0.5, as_tuple=False).squeeze(1).to(device)
            Xs, Ws = X[:, al], W[:, al]
            G = Xs.T @ Xs
            G.diagonal().add_(0.08 * (torch.trace(G) / float(G.shape[0])).clamp_min(1e-6))
            dW = torch.linalg.solve(G, Xs.T @ (Y - Xs @ Ws.T))
            with torch.no_grad():
                Wn = W.clone(); Wn[:, al] = Ws + dW.T; Wn.mul_(masks_o[li].to(device))
                layer.self_attn.o_proj.weight.copy_(Wn.to(torch.bfloat16))

            # Solve down_proj
            xm = []
            hk = layer.mlp.down_proj.register_forward_pre_hook(lambda _m, inp: xm.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu()))
            with torch.inference_mode():
                for i in range(0, cal_ids.shape[0], 4):
                    model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
            hk.remove()
            X = torch.cat(xm, dim=0).to(device)
            Y = ym_cat[li].to(device=device, dtype=torch.float32)
            W = layer.mlp.down_proj.weight.detach().float()
            al = torch.nonzero(masks_m[li][0] > 0.5, as_tuple=False).squeeze(1).to(device)
            Xs, Ws = X[:, al], W[:, al]
            G = Xs.T @ Xs
            G.diagonal().add_(0.08 * (torch.trace(G) / float(G.shape[0])).clamp_min(1e-6))
            dW = torch.linalg.solve(G, Xs.T @ (Y - Xs @ Ws.T))
            with torch.no_grad():
                Wn = W.clone(); Wn[:, al] = Ws + dW.T; Wn.mul_(masks_m[li].to(device))
                layer.mlp.down_proj.weight.copy_(Wn.to(torch.bfloat16))

        wt2, gsm2 = eval_ce(model, data["eval_wt"], device), eval_ce(model, data["eval_gsm"], device)
        arc2, m2 = eval_arc(model, data["arc_tok"], device)
        print(f"  [Cut {pct}% | +Broad ClosedForm   ] WT={wt2:.4f} | GSM={gsm2:.4f} | ARC500={100*arc2:5.2f}% (Δ={100*(arc2-base_arc):+.2f}pp, m={m2:+.4f}) ({time.time()-t_cf:.1f}s)", flush=True)
        for hk in b_hooks:
            hk.remove()

        sweep.append(
            dict(
                cut_pct=pct, heads_dropped_per_layer=h_drop, mlp_prune_frac=m_frac,
                lohe_meanbias=dict(wt_ce=round(wt1, 5), gsm_ce=round(gsm1, 5), arc500_acc=round(arc1, 4), arc500_margin=round(m1, 5)),
                broad_closed_form=dict(wt_ce=round(wt2, 5), gsm_ce=round(gsm2, 5), arc500_acc=round(arc2, 4), arc500_margin=round(m2, 5), solve_sec=round(time.time() - t_cf, 1)),
            )
        )

    return dict(pristine=dict(wt_ce=round(base_wt, 5), gsm_ce=round(base_gsm, 5), arc500_acc=round(base_arc, 4), arc500_margin=round(base_m, 5)), sweep=sweep)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 9 (TRACK B): Pure-Geometry Architecture Suite on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    data = load_eval_and_cal_data(tokenizer, model, device)

    res_b2 = run_exp_b2_cross_layer_kv_sharing(model, data, device)
    res_b3 = run_exp_b3_qk_uvir_weight_svd(model, data, device)
    res_b1 = run_exp_b1_broad_pruning_sweep(model, data, device)

    out = dict(
        model_id=MODEL_ID, gpu=gpu_name, elapsed_sec=round(time.time() - t0, 1),
        exp_b1_broad_pruning_sweep=res_b1,
        exp_b2_cross_layer_kv_sharing=res_b2,
        exp_b3_qk_uvir_weight_svd=res_b3,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 9 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
