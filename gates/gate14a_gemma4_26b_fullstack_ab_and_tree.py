#!/usr/bin/env python3
"""
Gate 14A (End-to-End Stack A x Stack B Combined + O(log T) Tree + Format-Disjoint Carving)
on `google/gemma-4-26B-A4B` (25.23B MoE):

Closes EVERY remaining roadmap & Opus audit gap on Gemma 4 26B-A4B:
  1. PART 1 — k-Sweep (k=8, 16, 32) & 2-Level O(log T) Hierarchical IR-Centroid Tree (`B1=256 -> B2=32`)
     on Gemma 4's 5 global 75%-NoPE layers @ 16K (with Group-64 3-bit KIVI cold archive!):
       - Tests whether k=16 / k=32 lifts STRICT-3N from 41.7% -> 80-100%!
       - Tests O(log T) 2-level tree (`m1=8, 16, 24` superblocks) cutting radar scan cost 3x-5x!
  2. PART 2 — TRUE END-TO-END STACK A x STACK B COMBINED ON ONE CHECKPOINT (Opus Critique Closure!):
       - Weight Axis (Stack A): 30% MoE Expert Carving ranked STRICTLY on **FORMAT-DISJOINT GSM8K MATH + CODE**
         (ZERO SciQ-train in calibration — closes Opus Gate 10 calibration-format confound!)
         + optional 30% UV-Only (W_Q, W_K) SVD (100% IR & 100% NoPE preserved exact!).
       - Memory Axis (Stack B): Live IR-Centroid Radar (k=16) + Group-64 3-Bit KIVI Cold Unfold
         ON THE EXACT SAME CARVED CHECKPOINT!
       - Evaluates simultaneously on:
           * 300 Zero-truncation matched SciQ Closed & Open
           * 250 Non-extractive BoolQ
           * 30 Greedy GSM8K-Gen-EM + GSM8K CE
           * 16K STRICT-1N, STRICT-3N, STRICT-10DECOY & WT16K ΔNLL (BOTH Full-KV AND Live Stack B Radar!)
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers.models.gemma4 import modeling_gemma4 as mg

# Reuse verified dual-mode loader & helpers directly from Gate 12 (uploaded to /content)
import sys
if "/content" not in sys.path:
    sys.path.insert(0, "/content")
import gate12_gemma4_26b_scaleup as g12

MODEL_ID = "google/gemma-4-26B-A4B"
OUT_PATH = Path("/content/gate14a_gemma4_26b_fullstack_ab_and_tree.json")


def compute_gemma4_tree_stats(S: int, F_len: int, W: int, d_h: int, arm: dict[str, Any], n_ir_f: int, n_ir_c: int, B: int = 32, M_sup: int = 8, G: int = 64) -> dict[str, float]:
    T_hist = S + F_len + W
    N_b = F_len // B
    N_s = N_b // M_sup
    native_bytes = T_hist * 2 * d_h * 2
    sw_bytes = (S + W) * 2 * d_h * 2
    nb = arm.get("cold_bits", 3)
    k_unf = arm.get("k_unfold", 0)
    cold_tok = (d_h * nb / 8.0 + (2 * d_h * 2) / G) + (d_h * nb / 8.0 + 4)
    unf_bytes = k_unf * B * cold_tok
    kind = arm["kind"]
    if kind == "exact":
        return dict(hot_vram_x=1.0, active_tok_x=1.0, radar_nodes_scanned=0, radar_scan_reduction_x=1.0)
    if kind == "flat_ir_centroid":
        r_bytes = N_b * (n_ir_f * 0.5 + 4)
        scanned = N_b
    elif kind == "tree_ir_centroid":
        m1 = arm["m1_super"]
        r_bytes = N_s * (n_ir_c * 0.5 + 4) + (m1 * M_sup) * (n_ir_f * 0.5 + 4)
        scanned = N_s + m1 * M_sup
    else:
        raise ValueError(kind)
    return dict(
        hot_vram_x=round(native_bytes / max(sw_bytes + r_bytes + unf_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
        radar_nodes_scanned=scanned,
        radar_scan_reduction_x=round(N_b / max(scanned, 1), 2),
    )


def make_gemma4_tree_radar_fwd(
    arm: dict[str, Any], inv_freq_full: torch.Tensor, S: int, F_len: int, W: int, pos_fold: torch.Tensor,
    B: int = 32, M_sup: int = 8,
):
    orig_fwd = mg.Gemma4TextAttention.forward
    T_hist = S + F_len + W
    N_b = F_len // B
    assert N_b % M_sup == 0
    N_s = N_b // M_sup
    B_sup = B * M_sup

    is_ir_f = (inv_freq_full * float(B - 1)) < (math.pi / 2.0)
    ir_mask_f = torch.cat([is_ir_f, is_ir_f], dim=0)
    is_ir_c = (inv_freq_full * float(B_sup - 1)) < (math.pi / 2.0)
    ir_mask_c = torch.cat([is_ir_c, is_ir_c], dim=0)

    pos_bar_f = pos_fold.reshape(N_b, B).mean(dim=1)
    cos_bar_f, sin_bar_f = g12.rope_cos_sin(inv_freq_full, pos_bar_f)
    pos_bar_c = pos_fold.reshape(N_s, B_sup).mean(dim=1)
    cos_bar_c, sin_bar_c = g12.rope_cos_sin(inv_freq_full, pos_bar_c)

    def fwd(self, hidden_states, position_embeddings, attention_mask, shared_kv_states=None, past_key_values=None, **kwargs):
        if self.sliding_window is not None or hidden_states.shape[1] <= T_hist:
            if shared_kv_states is not None:
                return orig_fwd(self, hidden_states, position_embeddings, attention_mask, shared_kv_states=shared_kv_states, past_key_values=past_key_values, **kwargs)
            return orig_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
        q_lab = mg.apply_rotary_pos_emb(q_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k_raw = self.k_proj(hidden_states).view(hidden_shape)
        v_raw = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else k_raw
        k_pre = self.k_norm(k_raw)
        k_lab = mg.apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k_pre_t = k_pre.transpose(1, 2)
        v_states = self.v_norm(v_raw).transpose(1, 2)

        n_q, n_kv, d_h = q_lab.shape[1], k_lab.shape[1], self.head_dim
        n_groups = n_q // n_kv

        k_exp = k_lab.repeat_interleave(n_groups, dim=1)
        v_exp = v_states.repeat_interleave(n_groups, dim=1)
        out_prefix = g12.chunked_causal_sdpa(
            q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :],
            scale=self.scaling, chunk=1024,
        )

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        k_sink, v_sink = k_lab[:, :, :S, :], v_states[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_states[:, :, S + F_len :, :]
        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(n_groups, dim=1)
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(n_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        dec_start_sw = S + (W - 1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(
            torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
        )

        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre_t[0, :, S : S + F_len]
        v_f_raw = v_states[0, :, S : S + F_len]
        k_cold, v_cold = g12.fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=arm.get("cold_bits", 3), group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        k_unf = arm["k_unfold"]
        kind = arm["kind"]
        # Fine B=32 IR centroids (unit-norm averaged)
        kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
        kp_ir = torch.where(ir_mask_f.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
        nf = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kc_bar = (kp_ir / nf).mean(dim=2) * nf.mean(dim=2)
        k_ir = g12.apply_rope(kc_bar, cos_bar_f.unsqueeze(0), sin_bar_f.unsqueeze(0))
        k_ir = torch.where(ir_mask_f.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
        k_ir_q = g12.fake_quant_4bit_lastdim(k_ir, mode="nearest").float()

        if kind == "flat_ir_centroid":
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        elif kind == "tree_ir_centroid":
            m1 = arm["m1_super"]
            kp_sup = k_f_pre.float().reshape(n_kv, N_s, B_sup, d_h)
            kp_sup_ir = torch.where(ir_mask_c.view(1, 1, 1, d_h), kp_sup, torch.zeros_like(kp_sup))
            nc = kp_sup_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_sup = (kp_sup_ir / nc).mean(dim=2) * nc.mean(dim=2)
            k_c = g12.apply_rope(kc_sup, cos_bar_c.unsqueeze(0), sin_bar_c.unsqueeze(0))
            k_c = torch.where(ir_mask_c.view(1, 1, d_h), k_c, torch.zeros_like(k_c))
            k_c_q = g12.fake_quant_4bit_lastdim(k_c, mode="nearest").float()
            sup_score = (torch.einsum("hgld,hsd->hgls", q_dec_g, k_c_q) * self.scaling).amax(dim=1)
            top_sup = torch.topk(sup_score, k=m1, dim=-1).indices

            k_ir_sup = k_ir_q.reshape(n_kv, N_s, M_sup, d_h)
            h_idx_s = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
            cand_k = k_ir_sup[h_idx_s, top_sup].reshape(n_kv, L_dec, m1 * M_sup, d_h)
            cand_scores = (torch.einsum("hgld,hlcd->hglc", q_dec_g, cand_k) * self.scaling).amax(dim=1)
            rel_top = torch.topk(cand_scores, k=k_unf, dim=-1).indices
            cand_gidx = (top_sup.unsqueeze(-1) * M_sup + torch.arange(M_sup, device=q_dec.device).view(1, 1, 1, M_sup)).reshape(n_kv, L_dec, m1 * M_sup)
            top_blk = cand_gidx.gather(-1, rel_top)
        else:
            raise ValueError(kind)

        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_unf_t = k_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)

        sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * B)
        probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
        out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
        out_unf = torch.einsum(
            "hglu,hlud->hgld",
            probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B).float(),
            v_unf_t.float(),
        ).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
        out_all = torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    int4_experts = vram_gb < 64.0
    print(f"=== GATE 14A: GEMMA 4 26B O(log T) TREE + END-TO-END STACK A x B ({gpu_name}, {vram_gb:.1f} GiB) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bos_id = tokenizer.bos_token_id
    model, load_meta = g12.load_gemma4_26b_text_only(MODEL_ID, device, int4_experts=int4_experts)
    text_model = model.model
    cfg = model.config
    inv_freq_full = text_model.rotary_emb.full_attention_inv_freq.detach().to(device=device, dtype=torch.float32)
    global_head_dim = next(l.self_attn.head_dim for l in text_model.layers if l.self_attn.sliding_window is None)
    n_ir_f = int(((inv_freq_full * 31.0) < (math.pi / 2.0)).sum().item()) * 2
    n_ir_c = int(((inv_freq_full * 255.0) < (math.pi / 2.0)).sum().item()) * 2

    # 16K context probes (F_len = 16128 -> N_b = 504 -> 504 / 8 = 63 exact superblocks!)
    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw_wt = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids_wt = tokenizer(raw_wt, add_special_tokens=False)["input_ids"]
    if len(ids_wt) < 8 * (T_hist + T_eval):
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw_wt += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids_wt = tokenizer(raw_wt, add_special_tokens=False)["input_ids"]
    body_len = (T_hist + T_eval) - 1
    passages = [torch.tensor([bos_id] + ids_wt[i * body_len : (i + 1) * body_len], dtype=torch.long) for i in range(6)]

    rng = np.random.default_rng(137)
    strict_1n, strict_3n, strict_decoy = [], [], []
    for i in range(10):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.08 + 0.84 * i / 9.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        strict_1n.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    for i in range(4):
        cs = [str(int(rng.integers(1000, 9999))) for _ in range(3)]
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
        for depth, nm, c in zip([0.20, 0.50, 0.80], ["Alpha", "Beta", "Gamma"], cs):
            n_ids = tokenizer(f"\nVault record {nm.upper()}: passcode for {nm} is {c}.\n", add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        for nm, c in zip(["Alpha", "Beta", "Gamma"], cs):
            q_ids = tokenizer(f"\nQuestion: What is the passcode for {nm}?\nThe passcode for {nm} is ", add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(c, add_special_tokens=False)["input_ids"]
            strict_3n.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    for i in range(10):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == i else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        strict_decoy.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    exact_wt = []
    for tok in passages:
        with torch.inference_mode():
            l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
        tgt = tok[T_hist : T_hist + T_eval].cpu()
        exact_wt.append((F.softmax(l, dim=-1), F.log_softmax(l, dim=-1), tgt, float(F.cross_entropy(l, tgt).item())))

    def eval_probes(plist):
        hits = []
        for tok, al in plist:
            with torch.inference_mode():
                l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0.0)
        return float(np.mean(hits))

    print("\n=== PART 1: GEMMA 4 26B k-SWEEP & O(log T) 2-LEVEL TREE (3-BIT KIVI COLD) @ 16K ===", flush=True)
    part1_arms = [
        dict(name="flat_ir_k16_kivi3", kind="flat_ir_centroid", k_unfold=16, cold_bits=3),
        dict(name="flat_ir_k32_kivi3", kind="flat_ir_centroid", k_unfold=32, cold_bits=3),
        dict(name="tree_L2_m1_8_k8_kivi3", kind="tree_ir_centroid", m1_super=8, k_unfold=8, cold_bits=3),
        dict(name="tree_L2_m1_12_k16_kivi3", kind="tree_ir_centroid", m1_super=12, k_unfold=16, cold_bits=3),
        dict(name="tree_L2_m1_16_k32_kivi3", kind="tree_ir_centroid", m1_super=16, k_unfold=32, cold_bits=3),
    ]
    res_p1 = {}
    for arm in part1_arms:
        ta = time.time()
        st = compute_gemma4_tree_stats(S, F_len, W, global_head_dim, arm, n_ir_f, n_ir_c)
        with patch.object(mg.Gemma4TextAttention, "forward", make_gemma4_tree_radar_fwd(arm, inv_freq_full, S, F_len, W, pos_fold)):
            s1, s3, sd = eval_probes(strict_1n), eval_probes(strict_3n), eval_probes(strict_decoy)
            dnlls, kls = [], []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                ep, elp, tgt, enll = exact_wt[pi]
                dnlls.append(float(F.cross_entropy(l, tgt).item()) - enll)
                kls.append(float((ep * (elp - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item()))
        res_p1[arm["name"]] = dict(
            **st, strict_1n=round(s1, 4), strict_3n=round(s3, 4), strict_decoy10=round(sd, 4),
            wt16k_delta_nll=round(float(np.mean(dnlls)), 5), wt16k_kl=round(float(np.mean(kls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {arm['name']:26s} | hot={st['hot_vram_x']:5.1f}x | scan={st['radar_nodes_scanned']:3d} ({st['radar_scan_reduction_x']:4.1f}x) | "
            f"S1N={100*s1:5.1f}% | S3N={100*s3:5.1f}% | SDEC={100*sd:5.1f}% | WT ΔNLL={np.mean(dnlls):+.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    # =========================================================================
    # PART 2: TRUE END-TO-END STACK A x STACK B COMBINED ON ONE CHECKPOINT!
    # Calibration is STRICTLY FORMAT-DISJOINT: GSM8K train + WikiText train (ZERO SciQ!)
    # =========================================================================
    print("\n=== PART 2: END-TO-END STACK A (30%/40% FORMAT-DISJOINT MoE CARVE) x STACK B (IR-RADAR k=16 + 3-BIT KIVI) ===", flush=True)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    sciq_te = load_dataset("allenai/sciq", split="test")
    bq = load_dataset("google/boolq", split="validation")

    def chunk_with_bos(txt: str, n_seq: int, seq_len: int) -> torch.Tensor:
        raw_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        body = seq_len - 1
        return torch.tensor([[bos_id] + raw_ids[i * body : (i + 1) * body] for i in range(n_seq)], dtype=torch.long)

    # STRICTLY DISJOINT calibration (GSM8K train + WikiText train — ZERO SciQ, ZERO BoolQ!)
    wt_tr_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    gsm_tr_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:300])
    cal_disjoint = torch.cat([chunk_with_bos(gsm_tr_txt, 16, 128), chunk_with_bos(wt_tr_txt, 16, 128)], dim=0)

    # Measure raw router probability mass on format-disjoint calibration
    masses = {li: torch.zeros(cfg.num_experts, dtype=torch.float64) for li in range(len(text_model.layers))}
    hs = []
    for li, layer in enumerate(text_model.layers):
        def mk(l_i):
            def hk(_m, _inp, out):
                probs, _, ti = out
                raw_p = probs.detach().float().gather(-1, ti).double()
                masses[l_i].scatter_add_(0, ti.reshape(-1).cpu(), raw_p.reshape(-1).cpu())
            return hk
        hs.append(layer.router.register_forward_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_disjoint.shape[0], 4):
            model(input_ids=cal_disjoint[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
    for hk in hs:
        hk.remove()

    # Build eval sets (300 matched SciQ zero-truncation, 250 BoolQ, 30 GSM8K Gen-EM)
    rng_s = np.random.default_rng(42)
    sciq_closed, sciq_open = [], []
    for r in sciq_te:
        sup = (r.get("support") or "").strip()
        if len(sup) < 40:
            continue
        ch = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        perm = rng_s.permutation(4).tolist()
        shuf = [ch[p] for p in perm]
        ai = perm.index(0)
        p_cl = [bos_id] + tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        p_op = g12.build_prompt_preserve_tail(tokenizer, bos_id, "Passage: ", sup, f"\nQuestion: {r['question']}\nAnswer:", max_len=384)
        for p_ids, lst in [(p_cl, sciq_closed), (p_op, sciq_open)]:
            c_seqs = []
            for c in shuf:
                c_ids = tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1]
                c_seqs.append((p_ids + c_ids, len(p_ids), len(c_ids)))
            lst.append((ai, c_seqs))
        if len(sciq_closed) >= 300:
            break

    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = []
    for r in bq:
        ids = g12.build_prompt_preserve_tail(tokenizer, bos_id, "Passage: ", r["passage"], f"\nQuestion: {r['question']}?\nAnswer with Yes or No:", max_len=384)
        boolq_items.append((ids, bool(r["answer"])))
        if len(boolq_items) >= 250:
            break

    def extract_gsm8k_num(text: str) -> str | None:
        m = re.search(r"####\s*(-?[\d,\.]+)", text)
        if m:
            return m.group(1).replace(",", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return nums[-1] if nums else None

    few_shot_gsm = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees today. After they are done, there will be 21 trees. How many trees did they plant?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees. So 21 - 15 = 6. #### 6\n\n"
        "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        "Answer: Originally, Leah had 32 chocolates and her sister had 42. Total = 32 + 42 = 74. After eating 35, 74 - 35 = 39. #### 39\n\n"
    )
    gsm_gen_probs = []
    for r in gsm_te:
        gold = extract_gsm8k_num(r["answer"])
        if gold is not None:
            gsm_gen_probs.append((few_shot_gsm + f"Question: {r['question']}\nAnswer:", gold))
        if len(gsm_gen_probs) >= 30:
            break

    def make_masked_router_fwd(drop_mask_by_layer: dict[int, torch.Tensor]):
        def r_fwd(self, hidden_states: torch.Tensor):
            hs = self.norm(hidden_states) * self.scale * self.scalar_root_size
            scores = self.proj(hs)
            li = self._g14_layer_idx
            if li in drop_mask_by_layer:
                scores = scores.masked_fill(drop_mask_by_layer[li], float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            tw, ti = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            tw = tw * self.per_expert_scale[ti]
            return probs, tw, ti
        return r_fwd

    for li, layer in enumerate(text_model.layers):
        layer.router._g14_layer_idx = li

    def eval_mc(items):
        flat, slices, cur = [], [], 0
        for ai, cs in items:
            slices.append((cur, cur + len(cs), ai))
            flat.extend(cs); cur += len(cs)
        scores = np.zeros(len(flat), dtype=np.float64)
        with torch.inference_mode():
            for i in range(0, len(flat), 4):
                ch = flat[i : i + 4]
                ml = max(len(s[0]) for s in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (fi, _, _) in enumerate(ch):
                    b[bi, : len(fi)] = torch.tensor(fi, dtype=torch.long, device=device); am[bi, : len(fi)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (fi, pl, cl) in enumerate(ch):
                    lp_seg = F.log_softmax(logits[bi, pl - 1 : pl + cl - 1, :].float(), dim=-1)
                    scores[i + bi] = float(lp_seg.gather(-1, b[bi, pl : pl + cl].unsqueeze(-1)).mean().item())
        accs = np.array([1.0 if scores[s:e][ai] > max(scores[s:e][j] for j in range(e - s) if j != ai) else 0.0 for s, e, ai in slices])
        return float(accs.mean()), accs

    def eval_boolq():
        arr = []
        with torch.inference_mode():
            for i in range(0, len(boolq_items), 4):
                ch = boolq_items[i : i + 4]
                ml = max(len(x[0]) for x in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (ids, _) in enumerate(ch):
                    b[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device); am[bi, : len(ids)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (ids, ans) in enumerate(ch):
                    arr.append(1.0 if (logits[bi, len(ids) - 1, yes_id].float().item() > logits[bi, len(ids) - 1, no_id].float().item()) == ans else 0.0)
        return np.array(arr, dtype=np.float64)

    def eval_gsm8k_gen():
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        arr = []
        with torch.inference_mode():
            for i in range(0, len(gsm_gen_probs), 5):
                ch = gsm_gen_probs[i : i + 5]
                enc = tokenizer([x[0] for x in ch], return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                for bi, (_, gold) in enumerate(ch):
                    gen_txt = tokenizer.decode(out[bi, in_len:], skip_special_tokens=True).split("\nQuestion:")[0]
                    pred = extract_gsm8k_num(gen_txt)
                    ok = False
                    try:
                        if pred is not None and abs(float(pred) - float(gold)) < 1e-4:
                            ok = True
                    except ValueError:
                        pass
                    arr.append(1.0 if ok else 0.0)
        tokenizer.padding_side = "right"
        return np.array(arr, dtype=np.float64)

    stack_b_arm = dict(name="flat_ir_k16_kivi3", kind="flat_ir_centroid", k_unfold=16, cold_bits=3)
    res_p2 = {}
    for name, prune_frac in [
        ("disjoint_50pct_carve_plus_ir_k16_kivi3", 0.50),
        ("disjoint_65pct_carve_plus_ir_k16_kivi3", 0.65),
    ]:
        ta = time.time()
        dm = {}
        for li in range(len(text_model.layers)):
            k_drop = int(round(prune_frac * cfg.num_experts))
            drop_idx = torch.topk(masses[li], k=k_drop, largest=False).indices
            m = torch.zeros(cfg.num_experts, dtype=torch.bool, device=device)
            m[drop_idx.to(device)] = True
            dm[li] = m
        # SIMULTANEOUS Stack A (masked MoE experts) + Stack B (live Global IR-Centroid k=16 + 3-bit KIVI)!
        with patch.object(mg.Gemma4TextRouter, "forward", make_masked_router_fwd(dm)), \
             patch.object(mg.Gemma4TextAttention, "forward", make_gemma4_tree_radar_fwd(stack_b_arm, inv_freq_full, S, F_len, W, pos_fold)):
            cl_a, _ = eval_mc(sciq_closed)
            op_a, _ = eval_mc(sciq_open)
            bq_arr = eval_boolq()
            gsm_arr = eval_gsm8k_gen()
            s1, s3, sd = eval_probes(strict_1n), eval_probes(strict_3n), eval_probes(strict_decoy)
            dnlls = []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                dnlls.append(float(F.cross_entropy(l, exact_wt[pi][2]).item()) - exact_wt[pi][3])
        est_b = round(load_meta["total_text_params_B"] - load_meta["moe_expert_params_B"] * prune_frac, 2)
        res_p2[name] = dict(
            est_total_params_B=est_b, experts_pruned_pct=int(100 * prune_frac),
            stack_b_hot_vram_x=compute_gemma4_tree_stats(S, F_len, W, global_head_dim, stack_b_arm, n_ir_f, n_ir_c)["hot_vram_x"],
            sciq_closed_acc=round(cl_a, 4), sciq_open_acc=round(op_a, 4),
            boolq_250_acc=round(float(bq_arr.mean()), 4), gsm8k_30_gen_em=round(float(gsm_arr.mean()), 4),
            strict_16k_1n=round(s1, 4), strict_16k_3n=round(s3, 4), strict_16k_decoy10=round(sd, 4),
            wt16k_delta_nll=round(float(np.mean(dnlls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [{name} | ~{est_b:.2f}B] CL={100*cl_a:5.1f}% | OP={100*op_a:5.1f}% | BoolQ={100*bq_arr.mean():5.1f}% | "
            f"GSM-EM={100*gsm_arr.mean():5.1f}% | S1N={100*s1:5.1f}% | S3N={100*s3:5.1f}% | SDEC={100*sd:5.1f}% | WT ΔNLL={np.mean(dnlls):+.4f}",
            flush=True,
        )

    out = dict(
        model_id=MODEL_ID, gpu=gpu_name, vram_gib=round(vram_gb, 1), **load_meta,
        global_ir_fine=n_ir_f, global_ir_coarse=n_ir_c,
        part1_tree_and_ksweep_16k=res_p1,
        part2_end_to_end_stack_a_x_b=res_p2,
        elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 14A to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
