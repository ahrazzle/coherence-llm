#!/usr/bin/env python3
"""
Gate 10: Minimum Falsifiable Proof of the "Geometric Reasoning Core" Thesis
(from geometric_reasoning_core_and_architecture_roadmap.md) on Qwen/Qwen3-8B.

Tests the exact core dissociation predicted by the blueprint using the SAME 300
official `allenai/sciq` test questions in two strictly matched modes:
  1. SciQ_CLOSED_BOOK : Question + 4 choices ONLY (tests static MLP encyclopedia)
  2. SciQ_OPEN_BOOK   : Exact `support` paragraph + Question + 4 choices
                        (tests pure in-context geometric reading & reasoning!)
  3. GSM8K_TEST       : Held-out mathematical reasoning CE
  4. NEEDLE_2K        : 16 buried 2K 5-digit passkey retrieval probes (tests routing/retrieval)

Compares across ALL 36 layers of Qwen/Qwen3-8B (ZERO backpropagation!):
  - pristine                     (100% weights)
  - wiki_mlp_30pct               (30% MLP cut ranked on WikiText encyclopedia)
  - reason_mlp_30pct             (30% MLP cut ranked strictly on open-book reasoning/math/code!)
  - reason_mlp_40pct             (40% MLP cut ranked strictly on open-book reasoning/math/code!)
  - geo_core_30pct_full          (30% reasoning-ranked MLP + 50% U(1) UV-only (W_Q,W_K) SVD +
                                  15% Lohe ||w||/||x|| heads with static mean-bias fold!)
  - geo_core_40pct_full          (40% reasoning-ranked MLP + 50% U(1) UV-only (W_Q,W_K) SVD +
                                  15% Lohe ||w||/||x|| heads with static mean-bias fold!)
  - geo_core_40pct_plus_ir_radar (same 40% carved core wired to Gate 6's U(1) IR-Radar + 4-bit KIVI Unfold!)

Includes paired bootstrap 95% CIs on (Open-Book retention - Closed-Book retention) to
prove or falsify the encyclopedia-vs-reasoning dissociation cleanly!
"""

from __future__ import annotations

import hashlib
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
OUT_PATH = Path("/content/gate10_reasoning_core_min_proof_qwen3_8b.json")


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def build_datasets(tokenizer: Any, n_sciq: int = 300) -> dict[str, Any]:
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    sciq_tr = load_dataset("allenai/sciq", split="train")
    sciq_te = load_dataset("allenai/sciq", split="test")

    def pack(raw: str, n_seq: int, seq_len: int = 128) -> torch.Tensor:
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        return torch.tensor(ids[: n_seq * seq_len], dtype=torch.long).view(n_seq, seq_len)

    wt_tr_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    wt_te_txt = "\n".join(x for x in wt_te["text"] if len(x.strip()) > 0)
    gsm_tr_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_tr)
    gsm_te_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_te)

    # Open-book reading comprehension calibration text (from SciQ TRAIN only — ZERO overlap with TEST!)
    ob_tr_parts = []
    for r in sciq_tr:
        sup = (r.get("support") or "").strip()
        if len(sup) > 60:
            ob_tr_parts.append(f"Context: {sup}\nQuestion: {r['question']}\nAnswer: {r['correct_answer']}")
        if len(ob_tr_parts) >= 200:
            break
    ob_tr_txt = "\n\n".join(ob_tr_parts)

    # Calibration 1: Pure WikiText encyclopedia (24 seqs = 3,072 tokens)
    cal_wiki = pack(wt_tr_txt, 24, 128)
    # Calibration 2: Pure Open-Book Reasoning + Math (12 SciQ-train open-book + 12 GSM8K-train = 3,072 tokens, ZERO SciQ test!)
    cal_reason = torch.cat([pack(ob_tr_txt, 12, 128), pack(gsm_tr_txt, 12, 128)], dim=0)

    eval_wt = pack(wt_te_txt, 16, 128)
    eval_gsm = pack(gsm_te_txt, 16, 128)

    # Build MATCHED 300 SciQ test items that have non-empty support paragraphs!
    rng = np.random.default_rng(42)
    sciq_closed, sciq_open = [], []
    item_ids = []
    for idx, r in enumerate(sciq_te):
        sup = (r.get("support") or "").strip()
        if len(sup) < 40:
            continue
        choices = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        perm = rng.permutation(4).tolist()
        shuf = [choices[p] for p in perm]
        ans_idx = perm.index(0)

        p_closed = f"Question: {r['question']}\nAnswer:"
        p_open = f"Passage: {sup}\nQuestion: {r['question']}\nAnswer:"

        for prompt_str, target_list in [(p_closed, sciq_closed), (p_open, sciq_open)]:
            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            # Truncate overly long passages slightly if > 320 tokens for clean L4 batching
            if len(p_ids) > 320:
                p_ids = p_ids[:320]
            c_seqs = []
            for ch in shuf:
                c_ids = tokenizer(" " + ch, add_special_tokens=False)["input_ids"] or [tokenizer.eos_token_id or 0]
                c_seqs.append((p_ids + c_ids, len(p_ids), len(c_ids)))
            target_list.append(dict(ans_idx=ans_idx, choice_seqs=c_seqs))
        item_ids.append(f"{idx}:{r['question'][:40]}")
        if len(sciq_closed) >= n_sciq:
            break

    # 16 buried 2K Passkey Needle probes (T_hist = 2052: S=4, F=1792 = 56*32, W=256)
    wt_te_ids = tokenizer(wt_te_txt, add_special_tokens=False)["input_ids"]
    S, F_len, W = 4, 1792, 256
    T_hist = S + F_len + W
    rng_n = np.random.default_rng(137)
    needles = []
    for i in range(16):
        code = str(int(rng_n.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        start = (i * T_hist) % max(1, len(wt_te_ids) - T_hist - 10)
        hist = list(wt_te_ids[start : start + T_hist])
        depth = 0.10 + 0.80 * (i / 15.0)
        ins = S + int(depth * (F_len - len(n_ids) - 64))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        needles.append(dict(tokens=torch.tensor(hist + a_ids, dtype=torch.long), ans_len=len(a_ids)))

    return dict(
        cal_wiki=cal_wiki,
        cal_reason=cal_reason,
        eval_wt=eval_wt,
        eval_gsm=eval_gsm,
        sciq_closed=sciq_closed,
        sciq_open=sciq_open,
        needles=needles,
        needle_cfg=dict(S=S, F_len=F_len, W=W, T_hist=T_hist),
        sciq_sha256=hashlib.sha256("\n".join(item_ids).encode()).hexdigest()[:16],
    )


def eval_ce(model: Any, ids: torch.Tensor, device: torch.device) -> float:
    tot_l, tot_t = 0.0, 0
    with torch.inference_mode():
        for i in range(0, ids.shape[0], 4):
            b = ids[i : i + 4].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
            tot_l += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
            tot_t += int(b[:, 1:].numel())
    return tot_l / max(tot_t, 1)


def eval_mc(model: Any, tok_items: list[dict[str, Any]], device: torch.device, batch_choices: int = 8) -> dict[str, Any]:
    flat, slices, cur = [], [], 0
    for it in tok_items:
        n_c = len(it["choice_seqs"])
        slices.append((cur, cur + n_c, it["ans_idx"]))
        flat.extend(it["choice_seqs"])
        cur += n_c
    scores = np.zeros(len(flat), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, len(flat), batch_choices):
            ch = flat[i : i + batch_choices]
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
    accs = np.zeros(len(tok_items), dtype=np.float64)
    margins = np.zeros(len(tok_items), dtype=np.float64)
    for idx, (s, e, ai) in enumerate(slices):
        sc = scores[s:e]
        g = sc[ai]
        bw = max(sc[j] for j in range(len(sc)) if j != ai)
        margins[idx] = g - bw
        accs[idx] = 1.0 if g > bw else 0.0
    return dict(acc=float(accs.mean()), margin=float(margins.mean()), per_acc=accs, per_margin=margins)


def eval_needles(model: Any, needles: list[dict[str, Any]], T_hist: int, device: torch.device) -> tuple[float, float]:
    hits, nlls = [], []
    with torch.inference_mode():
        for pr in needles:
            tok, al = pr["tokens"], pr["ans_len"]
            logits = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + al].float().cpu()
            tgt = tok[T_hist : T_hist + al].cpu()
            nlls.append(float(F.cross_entropy(logits, tgt).item()))
            hits.append(1.0 if bool((logits.argmax(-1) == tgt).all().item()) else 0.0)
    return float(np.mean(hits)), float(np.mean(nlls))


def measure_channel_and_head_stats(model: Any, cal_ids: torch.Tensor, device: torch.device) -> dict[str, Any]:
    layers = list(model.model.layers)
    n_layers = len(layers)
    n_q = model.config.num_attention_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)

    cur_x: dict[int, torch.Tensor] = {}
    rk_sum = {li: torch.zeros(n_q) for li in range(n_layers)}
    mw_sum = {li: torch.zeros((n_q, model.config.hidden_size)) for li in range(n_layers)}
    sum_p2: dict[int, torch.Tensor] = {}
    tok_cnt = 0
    hs = []

    for li, layer in enumerate(layers):
        def mk_pre(l_i):
            def hk(_m, inp):
                cur_x[l_i] = inp[0].detach()
            return hk
        def mk_o(l_i, om):
            def hk(_m, inp):
                nonlocal tok_cnt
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
            def hk(_m, inp):
                a = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                p2 = a.pow(2).sum(dim=0).cpu()
                sum_p2[l_i] = p2 if l_i not in sum_p2 else sum_p2[l_i] + p2
            return hk
        hs.append(layer.register_forward_pre_hook(mk_pre(li)))
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_o(li, layer.self_attn.o_proj)))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk_m(li)))

    with torch.inference_mode():
        for i in range(0, cal_ids.shape[0], 4):
            model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()

    mlp_e = {li: sum_p2[li] * layers[li].mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu() for li in range(n_layers)}
    return dict(
        rel_kick={li: rk_sum[li] / max(tok_cnt, 1) for li in range(n_layers)},
        mean_write={li: mw_sum[li] / max(tok_cnt, 1) for li in range(n_layers)},
        mlp_energy=mlp_e,
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def fake_quant_kivi_4bit(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kf = k.float()
    kmin, kmax = kf.amin(dim=-2, keepdim=True), kf.amax(dim=-2, keepdim=True)
    ksc = (kmax - kmin).clamp_min(1e-8) / 15.0
    kq = torch.round((kf - kmin) / ksc).clamp(0.0, 15.0) * ksc + kmin
    vf = v.float()
    vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
    vsc = (vmax - vmin).clamp_min(1e-8) / 15.0
    vq = torch.round((vf - vmin) / vsc).clamp(0.0, 15.0) * vsc + vmin
    return kq.to(k.dtype), vq.to(v.dtype)


def make_ir_radar_needle_fwd(inv_freq_gpu: torch.Tensor, S: int, F_len: int, W: int, n_kv: int, n_q: int, n_groups: int, d_h: int, k_unf: int = 4, B: int = 32):
    T_hist = S + F_len + W
    pos_fold = torch.arange(S, S + F_len, device=inv_freq_gpu.device, dtype=torch.float32)
    is_ir = (inv_freq_gpu * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_lab, k_lab = modeling_qwen3.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

        k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
        out_prefix = F.scaled_dot_product_attention(q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True)

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_raw[:, :, S + F_len :, :]
        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]

        N_b = F_len // B
        k_cold, v_cold = fake_quant_kivi_4bit(k_f_raw, v_f_raw)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        kc_bar = k_f_pre.float().reshape(n_kv, N_b, B, d_h).mean(dim=2)
        pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)
        freqs = pos_bar.unsqueeze(-1) * inv_freq_gpu
        emb = torch.cat((freqs, freqs), dim=-1)
        k_ir = apply_rope(kc_bar, emb.cos().unsqueeze(0), emb.sin().unsqueeze(0))
        k_ir = torch.where(ir_mask.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
        # 4-bit radar quant
        kmin, kmax = k_ir.amin(dim=-1, keepdim=True), k_ir.amax(dim=-1, keepdim=True)
        ksc = (kmax - kmin).clamp_min(1e-8) / 15.0
        k_ir_q = torch.round((k_ir - kmin) / ksc).clamp(0.0, 15.0) * ksc + kmin

        blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_unf_t = k_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)

        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        dec_start_sw = S + (W - 1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1)
        sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * B)
        probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
        out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
        out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
        out_all = torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 10: Geometric Reasoning Core Minimum Proof (SciQ Open vs Closed Book) on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    data = build_datasets(tokenizer, n_sciq=300)
    print(f"  Loaded 300 matched SciQ Open/Closed items (sha256={data['sciq_sha256']}) + 16 2K needles + WT/GSM", flush=True)

    layers = list(model.model.layers)
    n_layers = len(layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    inv_freq_gpu = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    # Snapshot pristine weights we modify (q_proj, k_proj, o_proj, down_proj) in CPU bf16
    snap = {}
    for li, layer in enumerate(layers):
        snap[(li, "q")] = layer.self_attn.q_proj.weight.detach().cpu().clone()
        snap[(li, "k")] = layer.self_attn.k_proj.weight.detach().cpu().clone()
        snap[(li, "o")] = layer.self_attn.o_proj.weight.detach().cpu().clone()
        snap[(li, "m")] = layer.mlp.down_proj.weight.detach().cpu().clone()

    def restore():
        with torch.no_grad():
            for li, layer in enumerate(layers):
                layer.self_attn.q_proj.weight.copy_(snap[(li, "q")].to(device))
                layer.self_attn.k_proj.weight.copy_(snap[(li, "k")].to(device))
                layer.self_attn.o_proj.weight.copy_(snap[(li, "o")].to(device))
                layer.mlp.down_proj.weight.copy_(snap[(li, "m")].to(device))

    # Measure both WikiText-ranked and Open-Book-Reasoning-ranked channel/head stats!
    stats_wiki = measure_channel_and_head_stats(model, data["cal_wiki"], device)
    stats_reason = measure_channel_and_head_stats(model, data["cal_reason"], device)

    # Precompute 50% UV-compressed (W_Q, W_K) matrices once on CPU so we don't repeat SVD!
    uv_dims = list(range(0, 32)) + list(range(64, 96))
    ir_dims = list(range(32, 64)) + list(range(96, 128))
    qk_uv50 = {}
    print("  Precomputing analytical 50% UV-plane SVD for (W_Q, W_K) across all 36 layers...", flush=True)
    for li in range(n_layers):
        for tag, n_h in [("q", n_q), ("k", n_kv)]:
            W = snap[(li, tag)].float().to(device).view(n_h, d_h, -1)
            d_in = W.shape[-1]
            W_new = W.clone()
            for dims_sub, rfrac in [(uv_dims, 0.15), (ir_dims, 0.85)]:
                M = W[:, dims_sub, :].reshape(n_h * len(dims_sub), d_in)
                U, S_v, Vh = torch.linalg.svd(M, full_matrices=False)
                r = max(1, int(round(rfrac * len(S_v))))
                W_new[:, dims_sub, :] = ((U[:, :r] * S_v[:r]) @ Vh[:r, :]).reshape(n_h, len(dims_sub), d_in)
            qk_uv50[(li, tag)] = W_new.reshape(n_h * d_h, d_in).to(torch.bfloat16).cpu()

    results = {}

    def eval_arm(name: str, active_param_frac: float, use_ir_radar_on_needles: bool = False) -> dict[str, Any]:
        ta = time.time()
        cl = eval_mc(model, data["sciq_closed"], device)
        op = eval_mc(model, data["sciq_open"], device)
        wt = eval_ce(model, data["eval_wt"], device)
        gsm = eval_ce(model, data["eval_gsm"], device)
        nc = data["needle_cfg"]
        if use_ir_radar_on_needles:
            fwd = make_ir_radar_needle_fwd(inv_freq_gpu, nc["S"], nc["F_len"], nc["W"], n_kv, n_q, n_q // n_kv, d_h, k_unf=4)
            with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd):
                n_acc, n_nll = eval_needles(model, data["needles"], nc["T_hist"], device)
        else:
            n_acc, n_nll = eval_needles(model, data["needles"], nc["T_hist"], device)

        print(
            f"  [{name:30s} | wt={100*active_param_frac:4.1f}%] "
            f"CLOSED={100*cl['acc']:5.2f}% (m={cl['margin']:+.3f}) | "
            f"OPEN={100*op['acc']:5.2f}% (m={op['margin']:+.3f}) | "
            f"NEEDLE={100*n_acc:5.1f}% | GSM={gsm:.3f} WT={wt:.3f} ({time.time()-ta:.1f}s)",
            flush=True,
        )
        return dict(
            active_weight_pct=round(100.0 * active_param_frac, 1),
            sciq_closed_acc=round(cl["acc"], 4), sciq_closed_margin=round(cl["margin"], 5),
            sciq_open_acc=round(op["acc"], 4), sciq_open_margin=round(op["margin"], 5),
            needle_2k_acc=round(n_acc, 4), needle_2k_nll=round(n_nll, 5),
            gsm_ce=round(gsm, 5), wt_ce=round(wt, 5),
            _cl_acc=cl["per_acc"], _op_acc=op["per_acc"],
            _cl_m=cl["per_margin"], _op_m=op["per_margin"],
        )

    def apply_carving(mlp_frac: float, stats_src: dict[str, Any], do_uv_qk: bool, head_drop: int) -> list[Any]:
        restore()
        b_hooks = []
        with torch.no_grad():
            for li, layer in enumerate(layers):
                # 1) Prune MLP channels
                if mlp_frac > 0:
                    e = stats_src["mlp_energy"][li]
                    d_ff = len(e)
                    drop_c = torch.topk(e, k=max(1, int(round(mlp_frac * d_ff))), largest=False).indices
                    mm = torch.ones((1, d_ff), device=device, dtype=torch.bfloat16)
                    mm[0, drop_c.to(device)] = 0.0
                    layer.mlp.down_proj.weight.mul_(mm)
                # 2) Optional 50% U(1) UV-plane SVD on W_Q, W_K
                if do_uv_qk:
                    layer.self_attn.q_proj.weight.copy_(qk_uv50[(li, "q")].to(device))
                    layer.self_attn.k_proj.weight.copy_(qk_uv50[(li, "k")].to(device))
                # 3) Optional Lohe relative-kick head pruning + static mean-bias fold
                if head_drop > 0:
                    drop_h = torch.topk(stats_src["rel_kick"][li], k=head_drop, largest=False).indices
                    mo = torch.ones((1, n_q, d_h), device=device, dtype=torch.bfloat16)
                    b_sum = torch.zeros(model.config.hidden_size, dtype=torch.float32)
                    for hi in drop_h.tolist():
                        mo[0, hi, :] = 0.0
                        b_sum += stats_src["mean_write"][li][hi]
                    layer.self_attn.o_proj.weight.mul_(mo.reshape(1, n_q * d_h))
                    bv = b_sum.to(device=device, dtype=torch.bfloat16).view(1, 1, -1)
                    def mk_b(b_vec):
                        return lambda _m, _i, out: out + b_vec
                    b_hooks.append(layer.self_attn.o_proj.register_forward_hook(mk_b(bv)))
        return b_hooks

    # Compute exact transformer-block active param fraction (MLP is ~78% of Qwen3-8B block params; QK is ~10%, OV is ~12%)
    def calc_active_frac(mlp_cut: float, uv_qk: bool, h_drop: int) -> float:
        # Per-layer params: MLP (gate+up+down = 3*4096*12288 = 151.0M), Q(16.8M)+K(4.2M)=21.0M, V(4.2M)+O(16.8M)=21.0M -> tot 193M
        # Note: pruning down_proj column j eliminates corresponding row j of gate_proj and up_proj too!
        mlp_rem = 151.0 * (1.0 - mlp_cut)
        qk_rem = 21.0 * (0.50 if uv_qk else 1.0)
        vo_rem = 4.2 + 16.8 * (1.0 - h_drop / float(n_q))
        return (mlp_rem + qk_rem + vo_rem) / 193.0

    results["pristine"] = eval_arm("pristine", 1.0)

    # 1) 30% MLP cut: WikiText-ranked vs Open-Book-Reasoning-ranked!
    apply_carving(0.30, stats_wiki, False, 0)
    results["wiki_mlp_30pct"] = eval_arm("wiki_mlp_30pct", calc_active_frac(0.30, False, 0))

    apply_carving(0.30, stats_reason, False, 0)
    results["reason_mlp_30pct"] = eval_arm("reason_mlp_30pct", calc_active_frac(0.30, False, 0))

    apply_carving(0.40, stats_reason, False, 0)
    results["reason_mlp_40pct"] = eval_arm("reason_mlp_40pct", calc_active_frac(0.40, False, 0))

    # 2) Full Geometric Core: Reasoning-ranked MLP + 50% UV (W_Q, W_K) + 15.6% (5/32) Lohe heads + Mean-Bias Fold!
    bh = apply_carving(0.30, stats_reason, True, 5)
    results["geo_core_30pct_full"] = eval_arm("geo_core_30pct_full", calc_active_frac(0.30, True, 5))
    for hk in bh:
        hk.remove()

    bh = apply_carving(0.40, stats_reason, True, 5)
    results["geo_core_40pct_full"] = eval_arm("geo_core_40pct_full", calc_active_frac(0.40, True, 5))
    results["geo_core_40pct_plus_ir_radar"] = eval_arm("geo_core_40pct_plus_ir_radar", calc_active_frac(0.40, True, 5), use_ir_radar_on_needles=True)
    for hk in bh:
        hk.remove()

    # Paired bootstrap test of the CORE DISSOCIATION:
    # For each carved arm, compute (open_drop - closed_drop) where drop = pristine - carved!
    # Positive dissociation = Closed-book trivia dropped MORE than Open-book reasoning!
    p_cl_a, p_op_a = results["pristine"]["_cl_acc"], results["pristine"]["_op_acc"]
    p_cl_m, p_op_m = results["pristine"]["_cl_m"], results["pristine"]["_op_m"]
    dissociation = {}
    for arm_k in ["wiki_mlp_30pct", "reason_mlp_30pct", "reason_mlp_40pct", "geo_core_30pct_full", "geo_core_40pct_full"]:
        cl_drop_a = p_cl_a - results[arm_k]["_cl_acc"]
        op_drop_a = p_op_a - results[arm_k]["_op_acc"]
        # dissociation > 0 means closed-book lost MORE accuracy than open-book!
        d_acc = cl_drop_a - op_drop_a
        am, alo, ahi = bootstrap_ci(d_acc)

        cl_drop_m = p_cl_m - results[arm_k]["_cl_m"]
        op_drop_m = p_op_m - results[arm_k]["_op_m"]
        mm, mlo, mhi = bootstrap_ci(cl_drop_m - op_drop_m)
        dissociation[arm_k] = dict(
            closed_acc_drop_pp=round(100.0 * float(cl_drop_a.mean()), 2),
            open_acc_drop_pp=round(100.0 * float(op_drop_a.mean()), 2),
            dissociation_closed_minus_open_pp=round(100.0 * am, 2),
            dissociation_ci95_pp=[round(100.0 * alo, 2), round(100.0 * ahi, 2)],
            margin_dissociation=round(mm, 4),
            margin_dissociation_ci95=[round(mlo, 4), round(mhi, 4)],
        )
        print(
            f"  [DISSOCIATION {arm_k:22s}] Closed drop={100*cl_drop_a.mean():+.2f}pp vs Open drop={100*op_drop_a.mean():+.2f}pp "
            f"-> Edge={100*am:+.2f}pp CI=[{100*alo:+.2f}, {100*ahi:+.2f}] | Margin edge={mm:+.4f} CI=[{mlo:+.4f}, {mhi:+.4f}]",
            flush=True,
        )

    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    out = dict(
        model_id=MODEL_ID, gpu=gpu_name, elapsed_sec=round(time.time() - t0, 1),
        sciq_sha256=data["sciq_sha256"], n_sciq_matched=len(data["sciq_closed"]),
        arms=clean, dissociation_bootstrap=dissociation,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 10 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
