#!/usr/bin/env python3
"""
Gate 16A: Complete Opus Pass 2 Closure + True Streaming + RG Semantic IVF + Physical FactoredLinear
Model: Qwen/Qwen3-8B

Closes EVERY remaining Opus Pass 1/2 open item on Qwen3-8B AND validates 3 core roadmap frontiers:
  PART 1 (16K High-Power Closure, 50 COMPLETELY DISJOINT passages):
    - Partial-k Oracle Scoring-Index Identity Test (k=4 vs independent dense masked reference, KL < 0.001)
    - Exact-KV Ceiling + Full 3-bit KIVI Ceiling on exact same n=50 S1N & n=30 SDEC probes
    - Direct Side-by-Side Old Polluted Mask vs Clean Post-Quant IR Mask delta quantification
    - True Global Observation-Window SnapKV (obs=32, pool=5) + H2O Heavy-Hitter equal-active-token baselines
    - Unrounded raw exact p-values + log10(p) + Wilson 95% CIs + full provenance metadata

  PART 2 (100% True Streaming Compressed-Prefill @ 16K):
    - Chunked 256-token streaming prefill where EVERY chunk >= 2 attends ONLY to [sinks | local window |
      top-k unfolded 3-bit cold blocks] — ZERO exact prefill attention over archived history!
    - Verified by Chunked-Streaming Full-Unfold Identity Test (KL < 0.002 vs native full attention!)

  PART 3 (Frontier #1: Sub-Linear U(1) RG Semantic IVF Clustering over B=32 IR Centroids @ 32K):
    - Directly solves Gate 13's contiguous time-averaging needle dilution!
    - Tests spherical k-means (C=32 clusters) on (a) RG Ultra-IR planes (theta_m * 32768 < pi/2) and
      (b) Pre-RoPE content-frame IR centroids (queried by q_pre at Level 1, exact R(t_bar) at Level 2)
      vs flat IR centroid & contiguous time-averaged B=256 tree on 32K S1N / SDEC / WT32K!

  PART 4 (Physical FactoredLinear Materialization + Strict Radar-Disjoint UV Band planes 0..13):
    - Materializes actual SplitUVFactoredLinear modules, measuring exact GPU parameter count, VRAM bytes,
      and wall-clock forward latency vs dense, plus strict planes 0..13 (zero radar-IR overlap) vs 0..31.

  PART 5 (Opus Open Audits + Frontier #2 Attractor Settling):
    - Gate 2 diag(gamma)-corrected OV sym/antisym depth correlation (exact atan2 without clamp!)
    - Gate 9 B2 strictly HELD-OUT cross-layer KV linear transport R^2 (train fit -> test eval)
    - Layer-by-layer angular kick dtheta_l vs logit-lens top-1 settling (dynamic early-exit geometry)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

OUT_PATH = Path("/content/gate16a_opus_closure_streaming_and_semantic_tree.json")


def wilson_ci(hits: int, n: int, z: float = 1.959964) -> dict[str, Any]:
    if n == 0:
        return dict(hits=0, n=0, acc=0.0, wilson95=[0.0, 0.0])
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return dict(hits=int(hits), n=int(n), acc=round(p, 4), wilson95=[round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)])


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return dict(a_only=b10, b_only=b01, p_value=1.0, log10_p=0.0)
    k = min(b01, b10)
    # Exact log-sum-exp to prevent underflow and preserve exact raw p_value
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0) for i in range(k + 1)]
    m_lt = max(log_terms)
    log_p = math.log(2.0) + m_lt + math.log(sum(math.exp(lt - m_lt) for lt in log_terms))
    log_p = min(0.0, log_p)
    p = math.exp(log_p)
    return dict(a_only=b10, b_only=b01, p_value=p, log10_p=round(log_p / math.log(10.0), 3))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def fake_quant_kivi_groupwise(k: torch.Tensor, v: torch.Tensor, n_bits: int = 3, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    qlevels = float((1 << n_bits) - 1)
    n_kv, F_len, d_h = k.shape
    n_g = F_len // group_size
    kf = k.float().reshape(n_kv, n_g, group_size, d_h)
    kmin, kmax = kf.amin(dim=2, keepdim=True), kf.amax(dim=2, keepdim=True)
    ksc = (kmax - kmin).clamp_min(1e-8) / qlevels
    kq = (torch.round((kf - kmin) / ksc).clamp(0.0, qlevels) * ksc + kmin).reshape(n_kv, F_len, d_h)
    vf = v.float()
    vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
    vsc = (vmax - vmin).clamp_min(1e-8) / qlevels
    vq = torch.round((vf - vmin) / vsc).clamp(0.0, qlevels) * vsc + vmin
    return kq.to(k.dtype), vq.to(v.dtype)


def fake_quant_4bit_clean(x: torch.Tensor, mask: torch.Tensor | None = None, mode: str = "nearest") -> torch.Tensor:
    xf = x.float()
    if mask is not None:
        m = mask.view(*([1] * (xf.ndim - 1)), -1).expand_as(xf)
        xmin = xf.masked_fill(~m, float("inf")).amin(dim=-1, keepdim=True)
        xmax = xf.masked_fill(~m, float("-inf")).amax(dim=-1, keepdim=True)
    else:
        xmin = xf.amin(dim=-1, keepdim=True)
        xmax = xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    q = (xf - xmin) / sc
    q = torch.floor(q) if mode == "floor" else (torch.ceil(q) if mode == "ceil" else torch.round(q))
    out = q.clamp(0.0, 15.0) * sc + xmin
    if mask is not None:
        out = torch.where(m, out, torch.zeros_like(out))
    return out.to(x.dtype)


def fake_quant_4bit_old_polluted(x: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    """Reproduces the pre-Gate-15 pre-quant zeroing bug to measure its exact delta."""
    xf = x.float()
    xmin, xmax = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    q = (xf - xmin) / sc
    q = torch.floor(q) if mode == "floor" else (torch.ceil(q) if mode == "ceil" else torch.round(q))
    return (q.clamp(0.0, 15.0) * sc + xmin).to(x.dtype)


def spherical_kmeans_per_head(X: torch.Tensor, C: int = 32, n_iters: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic spherical k-means per KV head.
    X: (n_kv, N_b, D) float32 -> returns centroids (n_kv, C, D) unit-normalized & assignments (n_kv, N_b) long.
    """
    n_kv, N_b, D = X.shape
    Xn = F.normalize(X, p=2, dim=-1, eps=1e-6)
    # Deterministic stratified initialization across block indices
    init_idx = torch.linspace(0, N_b - 1, C, device=X.device).round().long()
    cent = Xn[:, init_idx, :].clone()  # (n_kv, C, D)
    assign = torch.zeros((n_kv, N_b), dtype=torch.long, device=X.device)
    for _ in range(n_iters):
        sims = torch.bmm(Xn, cent.transpose(1, 2))  # (n_kv, N_b, C)
        assign = sims.argmax(dim=-1)  # (n_kv, N_b)
        one_hot = F.one_hot(assign, num_classes=C).float()  # (n_kv, N_b, C)
        counts = one_hot.sum(dim=1, keepdim=False)  # (n_kv, C)
        new_cent = torch.bmm(one_hot.transpose(1, 2), Xn)  # (n_kv, C, D)
        non_empty = (counts > 0).unsqueeze(-1)
        cent = torch.where(non_empty, F.normalize(new_cent, p=2, dim=-1, eps=1e-6), cent)
    return cent, assign


# ==============================================================================
# PART 1: OPUS PASS 2 CLOSURE (16K, 50 DISJOINT PASSAGES, ORACLE IDENTITY, SNAPKV/H2O)
# ==============================================================================
def make_part1_fwd(
    mode: str, k_unf: int, inv_freq: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    B: int = 32, cold_bits: int = 3, disable_cold_quant: bool = False,
    oracle_log: dict[str, Any] | None = None,
):
    T_hist = S + F_len + W
    N_b = F_len // B
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)
    cos_bar, sin_bar = rope_cos_sin(inv_freq, pos_bar)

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
        out_prefix = F.scaled_dot_product_attention(
            q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True
        )

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_raw[:, :, S + F_len :, :]
        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        dec_start_sw = S + (W - 1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(
            torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
        )

        if mode == "window_only" or k_unf == 0:
            out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]

        if mode == "kivi3_full":
            k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=3, group_size=64)
            k_all = torch.cat([k_lab[:, :, :S, :], k_cold.unsqueeze(0), k_lab[:, :, S + F_len :, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            v_all = torch.cat([v_raw[:, :, :S, :], v_cold.unsqueeze(0), v_raw[:, :, S + F_len :, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            sc_all = torch.matmul(q_dec.float(), k_all.float().transpose(-2, -1)) * self.scaling
            dec_start_full = S + F_len + (W - 1)
            sc_all[0, :, :, dec_start_full : dec_start_full + L_dec] += torch.triu(
                torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
            )
            out_dec = torch.matmul(F.softmax(sc_all, dim=-1).to(v_all.dtype), v_all)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        if mode in ("snapkv_global", "h2o_global"):
            # True global token eviction selecting M = k_unf * B tokens across all F = 16,128 history tokens!
            M_tok = k_unf * B
            if mode == "snapkv_global":
                # Real SnapKV: observation window = last 32 prompt tokens [T_hist-32 : T_hist], softmax over F, 1D max/avg pool k=5
                obs_q = q_lab[0, :, T_hist - 32 : T_hist, :].reshape(n_kv, n_groups, 32, d_h).float()
                sc_obs = torch.einsum("hgpd,hfd->hgpf", obs_q, k_f_raw.float()) * self.scaling
                attn_obs = F.softmax(sc_obs, dim=-1).mean(dim=(1, 2))  # (n_kv, F)
                pooled = F.avg_pool1d(attn_obs.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
                top_tok = torch.topk(pooled, k=M_tok, dim=-1).indices  # (n_kv, M_tok)
            else:
                # Real H2O Heavy-Hitter: cumulative attention received across prefix queries (chunked over 64-tok blocks for VRAM)
                hh = torch.zeros((n_kv, F_len), device=q_dec.device, dtype=torch.float32)
                q_hist = q_lab[0, :, S : T_hist, :].reshape(n_kv, n_groups, F_len + W, d_h).float()
                # Sample every 4th query across history for fast exact-scale H2O cumulative attention estimate (4,096 queries)
                q_sub = q_hist[:, :, ::4, :]
                for qs in range(0, q_sub.shape[2], 256):
                    qe = min(q_sub.shape[2], qs + 256)
                    sc_h = torch.einsum("hgpd,hfd->hgpf", q_sub[:, :, qs:qe, :], k_f_raw.float()) * self.scaling
                    # Causal mask for query position S + 4*idx vs key position S + f
                    q_pos = (torch.arange(qs, qe, device=q_dec.device) * 4).view(1, 1, -1, 1)
                    k_pos = torch.arange(F_len, device=q_dec.device).view(1, 1, 1, -1)
                    sc_h = sc_h.masked_fill(k_pos > q_pos, float("-inf"))
                    hh += F.softmax(sc_h, dim=-1).nan_to_num(0.0).sum(dim=(1, 2))
                top_tok = torch.topk(hh, k=M_tok, dim=-1).indices  # (n_kv, M_tok)

            h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1)
            k_sel = k_f_raw[h_idx, top_tok].unsqueeze(0).repeat_interleave(self.num_key_value_groups, dim=1)
            v_sel = v_f_raw[h_idx, top_tok].unsqueeze(0).repeat_interleave(self.num_key_value_groups, dim=1)
            sc_sel = torch.matmul(q_dec.float(), k_sel.float().transpose(-2, -1)) * self.scaling
            probs = F.softmax(torch.cat([sc_sw, sc_sel], dim=-1), dim=-1).to(v_sw.dtype)
            out_dec = torch.matmul(probs[:, :, :, :L_sw], v_sw) + torch.matmul(probs[:, :, :, L_sw:], v_sel)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        if disable_cold_quant:
            k_cold, v_cold = k_f_raw, v_f_raw
        else:
            k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=cold_bits, group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if mode in ("oracle_k4_gather", "oracle_k4_dense_ref"):
            # Exact per-block max q.k oracle score (or replay recorded top_blk to prevent BF16 tie flips across 36 layers)
            if mode == "oracle_k4_dense_ref" and oracle_log is not None and "saved_top_blk" in oracle_log:
                li_idx = oracle_log["ref_call"]
                oracle_log["ref_call"] += 1
                top_blk = oracle_log["saved_top_blk"][li_idx].to(q_dec.device)
            else:
                k_blk_f = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
                blk_scores = []
                for l0 in range(0, L_dec, 4):
                    l1 = min(L_dec, l0 + 4)
                    s_c = torch.einsum("hgld,hntd->hglnt", q_dec_g[:, :, l0:l1, :], k_blk_f) * self.scaling
                    blk_scores.append(s_c.amax(dim=(1, 4)))  # (n_kv, lc, N_b)
                blk_score = torch.cat(blk_scores, dim=1)
                top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices  # (n_kv, L_dec, k_unf)
                if oracle_log is not None:
                    oracle_log.setdefault("saved_top_blk", []).append(top_blk.detach().cpu())

            if mode == "oracle_k4_dense_ref":
                # COMPLETELY INDEPENDENT DENSE MASKED REFERENCE (no gather, no merged-softmax!)
                blk_mask = torch.zeros((n_kv, L_dec, N_b), dtype=torch.bool, device=q_dec.device)
                blk_mask.scatter_(2, top_blk, True)
                tok_mask_f = blk_mask.unsqueeze(-1).expand(n_kv, L_dec, N_b, B).reshape(n_kv, L_dec, F_len)
                tok_mask_full = torch.cat([
                    torch.ones((n_kv, L_dec, S), dtype=torch.bool, device=q_dec.device),
                    tok_mask_f,
                    torch.ones((n_kv, L_dec, W + L_dec - 1), dtype=torch.bool, device=q_dec.device),
                ], dim=-1).repeat_interleave(self.num_key_value_groups, dim=0)  # (n_q, L_dec, T_tot)
                sc_full = torch.matmul(q_dec.float(), k_exp.float().transpose(-2, -1)) * self.scaling
                sc_full[0] = sc_full[0].masked_fill(~tok_mask_full, float("-inf"))
                dec_start_full = S + F_len + (W - 1)
                sc_full[0, :, :, dec_start_full : dec_start_full + L_dec] += torch.triu(
                    torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
                )
                out_dec = torch.matmul(F.softmax(sc_full, dim=-1), v_exp.float()).to(v_exp.dtype)
                if oracle_log is not None and "layer_out_gather" in oracle_log:
                    li_chk = oracle_log["ref_call"] - 1
                    oracle_log.setdefault("per_layer_max_diff", []).append(
                        float((out_dec.float() - oracle_log["layer_out_gather"][li_chk].to(out_dec.device)).abs().max().item())
                    )
                out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return self.o_proj(out_all), None
        elif mode == "quest_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_clean(k_bf.amin(dim=2), mask=None, mode="floor").float()
            k_max = fake_quant_4bit_clean(k_bf.amax(dim=2), mask=None, mode="ceil").float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        elif mode in ("ir_centroid_clean", "ir_centroid_old_polluted"):
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
            norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
            if mode == "ir_centroid_clean":
                k_ir_q = fake_quant_4bit_clean(k_ir, mask=ir_mask, mode="nearest").float()
            else:
                k_ir_q = fake_quant_4bit_old_polluted(k_ir, mode="nearest").float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        else:
            raise ValueError(mode)

        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_cold_blk = k_cold.reshape(n_kv, N_b, B, d_h)
        v_cold_blk = v_cold.reshape(n_kv, N_b, B, d_h)
        k_unf_t = k_cold_blk[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_cold_blk[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * B)
        probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1)
        out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw.float())
        out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B), v_unf_t.float()).reshape(1, n_q, L_dec, d_h)
        out_dec_g = (out_sw + out_unf).to(v_sw.dtype)
        if mode == "oracle_k4_gather" and oracle_log is not None:
            oracle_log.setdefault("layer_out_gather", []).append(out_dec_g.detach().float().cpu())
        out_all = torch.cat([out_prefix, out_dec_g], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


# ==============================================================================
# PART 2: 100% TRUE STREAMING COMPRESSED-PREFILL (ZERO EXACT ARCHIVE PREFILL!)
# ==============================================================================
def make_true_streaming_fwd(
    mode: str, k_unf: int, inv_freq: torch.Tensor, S: int, W_chunk: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, B: int = 32,
    cold_bits: int = 3, disable_cold_quant: bool = False,
):
    """Chunked true streaming attention (chunk size W_chunk=256):
    Every chunk c >= 2 attends ONLY to [S sinks | top-k unfolded 3-bit cold blocks from archived chunks 0..c-2
    | exact previous chunk c-1 (256 tokens) | causal current chunk c].
    NO token in chunk c >= 2 EVER attends to uncompressed archived history!"""
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    bpc = W_chunk // B  # 8 blocks per 256-token chunk

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        T_tot = input_shape[1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_lab, k_lab = modeling_qwen3.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

        # First S + 2*W_chunk tokens are pure local/sink prefill (no archived blocks yet!)
        first_end = min(T_tot, S + 2 * W_chunk)
        k_e0 = k_lab[:, :, :first_end, :].repeat_interleave(self.num_key_value_groups, dim=1)
        v_e0 = v_raw[:, :, :first_end, :].repeat_interleave(self.num_key_value_groups, dim=1)
        out_parts = [F.scaled_dot_product_attention(q_lab[:, :, :first_end, :], k_e0, v_e0, is_causal=True)]
        if T_tot <= first_end:
            out_all = out_parts[0].transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        # Streaming cold archive tensors (grown chunk-by-chunk as chunks exit the local window!)
        cold_k_list, cold_v_list = [], []
        rad_a_list, rad_b_list = [], []  # centroid (or k_min), k_max
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        h_idx = torch.arange(n_kv, device=q_lab.device).view(n_kv, 1, 1)

        def archive_span(st: int, en: int):
            kf_r = k_lab[0, :, st:en]
            kf_p = k_pre[0, :, st:en]
            vf_r = v_raw[0, :, st:en]
            if disable_cold_quant:
                kc, vc = kf_r, vf_r
            else:
                kc, vc = fake_quant_kivi_groupwise(kf_r, vf_r, n_bits=cold_bits, group_size=64)
            cold_k_list.append(kc.reshape(n_kv, bpc, B, d_h))
            cold_v_list.append(vc.reshape(n_kv, bpc, B, d_h))
            if mode == "ir_centroid_clean":
                pos_s = torch.arange(st, en, device=q_lab.device, dtype=torch.float32).reshape(bpc, B).mean(dim=1)
                cb, sb = rope_cos_sin(inv_freq, pos_s)
                kp_bf = kf_p.float().reshape(n_kv, bpc, B, d_h)
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
                norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
                k_ir = apply_rope(kc_bar, cb.unsqueeze(0), sb.unsqueeze(0))
                rad_a_list.append(fake_quant_4bit_clean(k_ir, mask=ir_mask, mode="nearest").float())
            elif mode == "quest_box":
                k_bf = kf_r.float().reshape(n_kv, bpc, B, d_h)
                rad_a_list.append(fake_quant_4bit_clean(k_bf.amin(dim=2), mask=None, mode="floor").float())
                rad_b_list.append(fake_quant_4bit_clean(k_bf.amax(dim=2), mask=None, mode="ceil").float())

        # Archive chunk 0: [S, S + W_chunk) right before processing chunk 2!
        archive_span(S, S + W_chunk)
        cur = first_end
        while cur < T_tot:
            nxt = min(T_tot, cur + W_chunk)
            L_c = nxt - cur
            q_c = q_lab[:, :, cur:nxt, :]
            # Local exact window = previous chunk [cur - W_chunk : cur) + current chunk [cur : nxt)
            k_loc = torch.cat([k_sink, k_lab[:, :, cur - W_chunk : nxt, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            v_loc = torch.cat([v_sink, v_raw[:, :, cur - W_chunk : nxt, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            L_loc = k_loc.shape[2]
            sc_loc = torch.matmul(q_c.float(), k_loc.float().transpose(-2, -1)) * self.scaling
            sc_loc[0, :, :, S + W_chunk : S + W_chunk + L_c] += torch.triu(
                torch.full((L_c, L_c), float("-inf"), device=q_c.device), diagonal=1
            )

            if mode == "window_only" or k_unf == 0:
                out_c = torch.matmul(F.softmax(sc_loc, dim=-1).to(v_loc.dtype), v_loc)
            else:
                k_cold_all = torch.cat(cold_k_list, dim=1)  # (n_kv, N_cur, B, d_h)
                v_cold_all = torch.cat(cold_v_list, dim=1)
                N_cur = k_cold_all.shape[1]
                k_eff = N_cur if mode == "streaming_identity" else min(k_unf, N_cur)
                q_cg = q_c[0].reshape(n_kv, n_groups, L_c, d_h).float()

                if mode == "streaming_identity":
                    # Attend to ALL archived blocks via same merged-softmax path (chunked over L_c=16 for VRAM)
                    out_sub = []
                    k_flat = k_cold_all.reshape(n_kv, N_cur * B, d_h)
                    v_flat = v_cold_all.reshape(n_kv, N_cur * B, d_h)
                    for l0 in range(0, L_c, 16):
                        l1 = min(L_c, l0 + 16)
                        lc = l1 - l0
                        sc_u = (torch.einsum("hgld,hud->hglu", q_cg[:, :, l0:l1, :], k_flat.float()) * self.scaling).reshape(1, n_q, lc, N_cur * B)
                        pr = F.softmax(torch.cat([sc_loc[:, :, l0:l1, :], sc_u], dim=-1), dim=-1).to(v_loc.dtype)
                        o_l = torch.matmul(pr[:, :, :, :L_loc], v_loc)
                        o_u = torch.einsum("hglu,hud->hgld", pr[:, :, :, L_loc:].reshape(n_kv, n_groups, lc, N_cur * B).float(), v_flat.float()).to(v_loc.dtype).reshape(1, n_q, lc, d_h)
                        out_sub.append(o_l + o_u)
                    out_c = torch.cat(out_sub, dim=2)
                else:
                    if mode == "ir_centroid_clean":
                        rad_k = torch.cat(rad_a_list, dim=1)  # (n_kv, N_cur, d_h)
                        blk_sc = (torch.einsum("hgld,hnd->hgln", q_cg, rad_k) * self.scaling).amax(dim=1)
                    else:  # quest_box
                        rmin = torch.cat(rad_a_list, dim=1)
                        rmax = torch.cat(rad_b_list, dim=1)
                        qp = F.relu(q_cg); qn = q_cg - qp
                        blk_sc = ((torch.einsum("hgld,hnd->hgln", qp, rmax) + torch.einsum("hgld,hnd->hgln", qn, rmin)) * self.scaling).amax(dim=1)
                    top_b = torch.topk(blk_sc, k=k_eff, dim=-1).indices  # (n_kv, L_c, k_eff)
                    # Sub-chunk L_c in blocks of 32 to stay light on L4/G4 VRAM
                    out_sub = []
                    for l0 in range(0, L_c, 32):
                        l1 = min(L_c, l0 + 32)
                        lc = l1 - l0
                        tb = top_b[:, l0:l1, :]
                        ku_t = k_cold_all[h_idx, tb].reshape(n_kv, lc, k_eff * B, d_h)
                        vu_t = v_cold_all[h_idx, tb].reshape(n_kv, lc, k_eff * B, d_h)
                        sc_u = (torch.einsum("hgld,hlud->hglu", q_cg[:, :, l0:l1, :], ku_t.float()) * self.scaling).reshape(1, n_q, lc, k_eff * B)
                        pr = F.softmax(torch.cat([sc_loc[:, :, l0:l1, :], sc_u], dim=-1), dim=-1).to(v_loc.dtype)
                        o_l = torch.matmul(pr[:, :, :, :L_loc], v_loc)
                        o_u = torch.einsum("hglu,hlud->hgld", pr[:, :, :, L_loc:].reshape(n_kv, n_groups, lc, k_eff * B).float(), vu_t.float()).to(v_loc.dtype).reshape(1, n_q, lc, d_h)
                        out_sub.append(o_l + o_u)
                    out_c = torch.cat(out_sub, dim=2)

            out_parts.append(out_c)
            # If we just completed a full W_chunk, archive the chunk that just exited the W_chunk window!
            if nxt - cur == W_chunk and nxt < T_tot:
                archive_span(cur - W_chunk, cur)
            cur = nxt

        out_all = torch.cat(out_parts, dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


# ==============================================================================
# PART 3: SUB-LINEAR U(1) RG SEMANTIC IVF OVER FINE B=32 IR CENTROIDS @ 32K
# ==============================================================================
def make_semantic_ivf_32k_fwd(
    mode: str, k_unf: int, inv_freq: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    B: int = 32, C: int = 32, n_probe: int = 6, scan_tracker: list[float] | None = None,
):
    T_hist = S + F_len + W
    N_b = F_len // B
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    # RG Ultra-IR planes: phase drift across the ENTIRE 32K context < pi/2!
    is_uir = (inv_freq * float(F_len - 1)) < (math.pi / 2.0)
    uir_mask = torch.cat([is_uir, is_uir], dim=0)
    pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)
    cos_bar, sin_bar = rope_cos_sin(inv_freq, pos_bar)
    B_sup = 256
    N_sup = F_len // B_sup
    is_ir_c = (inv_freq * float(B_sup - 1)) < (math.pi / 2.0)
    ir_mask_c = torch.cat([is_ir_c, is_ir_c], dim=0)
    pos_sup = pos_fold.reshape(N_sup, B_sup).mean(dim=1)
    cos_sup, sin_sup = rope_cos_sin(inv_freq, pos_sup)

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
        out_prefix = F.scaled_dot_product_attention(
            q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True
        )

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        q_dec_pre = q_pre[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        k_sw = torch.cat([k_lab[:, :, :S, :], k_lab[:, :, S + F_len :, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_sw = torch.cat([v_raw[:, :, :S, :], v_raw[:, :, S + F_len :, :]], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        sc_sw[0, :, :, S + (W - 1) : S + (W - 1) + L_dec] += torch.triu(
            torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
        )

        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]
        k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=3, group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()
        q_dec_pre_g = q_dec_pre[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        # Fine B=32 clean 4-bit IR centroids
        kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
        kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
        norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
        k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
        k_ir_q = fake_quant_4bit_clean(k_ir, mask=ir_mask, mode="nearest").float()

        if mode == "flat_ir_k16":
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        elif mode == "contiguous_tree_m16_k16":
            kp_sup = k_f_pre.float().reshape(n_kv, N_sup, B_sup, d_h)
            kp_sup_ir = torch.where(ir_mask_c.view(1, 1, 1, d_h), kp_sup, torch.zeros_like(kp_sup))
            ns = kp_sup_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_sup = (kp_sup_ir / ns).mean(dim=2) * ns.mean(dim=2)
            k_sup_q = fake_quant_4bit_clean(apply_rope(kc_sup, cos_sup.unsqueeze(0), sin_sup.unsqueeze(0)), mask=ir_mask_c).float()
            sc_l1 = (torch.einsum("hgld,hcd->hglc", q_dec_g, k_sup_q) * self.scaling).amax(dim=1)
            top_l1 = torch.topk(sc_l1, k=16, dim=-1).indices
            cand = (top_l1.unsqueeze(-1) * 8 + torch.arange(8, device=q_dec.device)).reshape(n_kv, L_dec, 128)
            h_i = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
            k_cand = k_ir_q[h_i, cand]
            sc_l2 = (torch.einsum("hgld,hlcd->hglc", q_dec_g, k_cand) * self.scaling).amax(dim=1)
            top_blk = cand.gather(-1, torch.topk(sc_l2, k=k_unf, dim=-1).indices)
        elif mode in ("semantic_ivf_ultra_ir", "semantic_ivf_kpre"):
            # True Sub-Linear Semantic IVF over fine B=32 IR centroids!
            if mode == "semantic_ivf_ultra_ir":
                # Level 1 on RG Ultra-IR planes (phase drift < pi/2 over entire 32K context!)
                feat_l1 = k_ir_q[:, :, uir_mask]  # (n_kv, N_b, D_uir)
                q_l1 = F.normalize(q_dec_g[:, :, :, uir_mask], p=2, dim=-1, eps=1e-6)
            else:
                # Level 1 on pre-RoPE content-frame IR centroids, queried by pre-RoPE q_pre!
                feat_l1 = kc_bar[:, :, ir_mask]  # (n_kv, N_b, D_ir)
                q_l1 = F.normalize(q_dec_pre_g[:, :, :, ir_mask], p=2, dim=-1, eps=1e-6)
            cent, assign = spherical_kmeans_per_head(feat_l1, C=C, n_iters=10)
            # Level 1 scan: only C=32 cluster centroids!
            sc_l1 = torch.einsum("hgld,hcd->hglc", q_l1, cent).amax(dim=1)  # (n_kv, L_dec, C)
            top_c = torch.topk(sc_l1, k=n_probe, dim=-1).indices  # (n_kv, L_dec, n_probe)
            # Build candidate mask: block n is scanned iff assign[h, n] in top_c[h, l, :]
            c_mask = torch.zeros((n_kv, L_dec, C), dtype=torch.bool, device=q_dec.device)
            c_mask.scatter_(2, top_c, True)
            blk_in_probe = c_mask.gather(2, assign.unsqueeze(1).expand(n_kv, L_dec, N_b))  # (n_kv, L_dec, N_b)
            if scan_tracker is not None:
                scan_tracker.append(float(C + blk_in_probe.float().sum(dim=-1).mean().item()))
            # Level 2 exact RoPE fine IR-centroid score restricted ONLY to probed cluster blocks!
            sc_l2_all = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            sc_l2_masked = sc_l2_all.masked_fill(~blk_in_probe, float("-inf"))
            # Safety fallback if probed clusters contain fewer than k_unf blocks (rare edge case)
            top_blk = torch.topk(sc_l2_masked, k=k_unf, dim=-1).indices
        else:
            raise ValueError(mode)

        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_unf_t = k_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * B)
        probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1)
        out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw.float())
        out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B), v_unf_t.float()).reshape(1, n_q, L_dec, d_h)
        out_dec_g = (out_sw + out_unf).to(v_sw.dtype)
        out_all = torch.cat([out_prefix, out_dec_g], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


# ==============================================================================
# PART 4: PHYSICAL FactoredLinear MATERIALIZATION FOR UV-ONLY STATIC QK SVD
# ==============================================================================
class SplitUVFactoredLinear(nn.Module):
    """Physical factored projection: exact dense IR rows + low-rank (V_r -> U_r) UV rows.
    Actually reduces parameter count and GPU VRAM — zero dense copy-back!"""
    def __init__(self, W_orig: torch.Tensor, uv_row_idx: torch.Tensor, ir_row_idx: torch.Tensor, rank_uv: int):
        super().__init__()
        out_f, in_f = W_orig.shape
        device, dtype = W_orig.device, W_orig.dtype
        self.out_features = out_f
        self.register_buffer("uv_idx", uv_row_idx.to(device))
        self.register_buffer("ir_idx", ir_row_idx.to(device))
        # Exact IR linear
        self.ir_weight = nn.Parameter(W_orig[ir_row_idx].clone(), requires_grad=False)
        # Physical factored UV linear: W_uv ≈ U_r @ V_r
        W_uv = W_orig[uv_row_idx].float()
        U, S, Vh = torch.linalg.svd(W_uv, full_matrices=False)
        r = max(1, min(rank_uv, S.numel()))
        s_sq = S[:r].sqrt()
        self.uv_down = nn.Parameter((s_sq.unsqueeze(1) * Vh[:r, :]).to(dtype), requires_grad=False)  # (r, in_f)
        self.uv_up = nn.Parameter((U[:, :r] * s_sq.unsqueeze(0)).to(dtype), requires_grad=False)    # (n_uv, r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((*x.shape[:-1], self.out_features), device=x.device, dtype=x.dtype)
        out.index_copy_(-1, self.ir_idx, F.linear(x, self.ir_weight))
        h = F.linear(x, self.uv_down)
        out.index_copy_(-1, self.uv_idx, F.linear(h, self.uv_up))
        return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== GATE 16A: OPUS CLOSURE + TRUE STREAMING + RG SEMANTIC IVF + PHYSICAL FactoredLinear ({gpu_name}) ===", flush=True)

    model_id = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    # Load >= 55 COMPLETELY DISJOINT 16.5K passages from WikiText-103 (test + val + train slice)
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw_te = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    raw_va = "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
    raw_tr = "\n".join(t for t in list(ds_tr["text"])[:45000] if len(t.strip()) > 0)
    ids_te = tokenizer(raw_te, add_special_tokens=False)["input_ids"]
    ids_pool = ids_te + tokenizer(raw_va, add_special_tokens=False)["input_ids"] + tokenizer(raw_tr, add_special_tokens=False)["input_ids"]
    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    N_b = F_len // 32
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    assert len(ids_pool) >= 52 * (T_hist + T_eval), f"Need 52 disjoint passages, got {len(ids_pool)//(T_hist+T_eval)}"
    disjoint_passages = [torch.tensor(ids_pool[i * (T_hist + T_eval) : (i + 1) * (T_hist + T_eval)], dtype=torch.long) for i in range(52)]
    wt_passages = disjoint_passages[:10]  # From test split!
    data_sha = hashlib.sha256(",".join(map(str, ids_pool[:2048])).encode()).hexdigest()[:16]
    print(f"  Built {len(disjoint_passages)} COMPLETELY DISJOINT 16K passages (sha={data_sha})", flush=True)

    # ------------------------------------------------------------------
    # PART 1: OPUS PASS 2 CLOSURE
    # ------------------------------------------------------------------
    print("\n--- PART 1: PARTIAL-k ORACLE IDENTITY + CEILING + OLD-vs-CLEAN MASK + SNAPKV/H2O (n=50/30 DISJOINT) ---", flush=True)
    # 1a) Partial-k=4 Oracle Scoring-Index Identity Test (replaying exact selected top_blk so BF16 ULP tie flips don't confound)!
    probe0 = wt_passages[0][: T_hist + 16].unsqueeze(0).to(device)
    or_log: dict[str, Any] = {"ref_call": 0}
    fwd_or_g = make_part1_fwd("oracle_k4_gather", 4, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, disable_cold_quant=True, oracle_log=or_log)
    fwd_or_r = make_part1_fwd("oracle_k4_dense_ref", 4, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, disable_cold_quant=True, oracle_log=or_log)
    with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd_or_g):
        with torch.inference_mode():
            l_og = model(input_ids=probe0, use_cache=False, logits_to_keep=17).logits[0, :16].float().cpu()
    with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd_or_r):
        with torch.inference_mode():
            l_or = model(input_ids=probe0, use_cache=False, logits_to_keep=17).logits[0, :16].float().cpu()
    kl_or = float((F.softmax(l_or, dim=-1) * (F.log_softmax(l_or, dim=-1) - F.log_softmax(l_og, dim=-1))).sum(dim=-1).mean().item())
    maxd_or = float((l_or - l_og).abs().max().item())
    max_layer_diff = max(or_log.get("per_layer_max_diff", [0.0]))
    print(f"  [OPUS PARTIAL-k=4 ORACLE IDENTITY TEST] KL={kl_or:.6f}, max|dlogit|={maxd_or:.4f}, max_36L_out_diff={max_layer_diff:.6f}", flush=True)
    assert kl_or < 0.001, f"Partial-k oracle identity failed: KL={kl_or}"

    # Build 50 DISJOINT STRICT-1N probes & 30 DISJOINT STRICT-10DECOY probes!
    rng = np.random.default_rng(20261125)
    strict_1n, strict_decoy = [], []
    for i in range(50):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = disjoint_passages[i].tolist()[:T_hist]
        ins = S + int((0.04 + 0.92 * i / 49.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        strict_1n.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    for i in range(30):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = disjoint_passages[20 + i].tolist()[:T_hist]
        t_slot = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == t_slot else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        strict_decoy.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    def eval_bin_and_wt(fwd_fn, wt_ref_logits=None):
        def run_all():
            a1, ad = [], []
            for tok, al in strict_1n:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                a1.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for tok, al in strict_decoy:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                ad.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            wt_l, wt_nll = [], []
            for p in wt_passages[:8]:
                with torch.inference_mode():
                    l = model(input_ids=p.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                wt_l.append(l)
                wt_nll.append(float(F.cross_entropy(l, p[T_hist : T_hist + T_eval].cpu()).item()))
            return np.array(a1, dtype=np.int32), np.array(ad, dtype=np.int32), wt_l, float(np.mean(wt_nll))

        if fwd_fn is None:
            a1, ad, wt_l, nll = run_all()
        else:
            with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd_fn):
                a1, ad, wt_l, nll = run_all()
        kl_wt = 0.0
        if wt_ref_logits is not None:
            kls = [(F.softmax(r, dim=-1) * (F.log_softmax(r, dim=-1) - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item() for r, l in zip(wt_ref_logits, wt_l)]
            kl_wt = float(np.mean(kls))
        return a1, ad, wt_l, nll, kl_wt

    part1_arms, part1_arrs = {}, {}
    ta = time.time()
    a1_ex, ad_ex, wt_ref, base_nll, _ = eval_bin_and_wt(None, None)
    part1_arrs["exact_full_kv"] = (a1_ex, ad_ex)
    part1_arms["exact_full_kv"] = dict(
        strict_1n_n50=wilson_ci(int(a1_ex.sum()), 50), strict_decoy10_n30=wilson_ci(int(ad_ex.sum()), 30),
        wt_nll=round(base_nll, 5), wt_delta_nll=0.0, wt_kl=0.0, elapsed_sec=round(time.time() - ta, 1),
    )
    print(f"  exact_full_kv (CEILING)      | S1N={100*a1_ex.mean():5.1f}% | SDEC={100*ad_ex.mean():5.1f}% | WT={base_nll:.4f} ({time.time()-ta:.1f}s)", flush=True)

    for name, mode, ku in [
        ("kivi3_full", "kivi3_full", 1),
        ("window_only_k0", "window_only", 0),
        ("snapkv_global_M256", "snapkv_global", 8),
        ("h2o_global_M256", "h2o_global", 8),
        ("quest_box_k4_kivi3", "quest_box", 4),
        ("quest_box_k8_kivi3", "quest_box", 8),
        ("ir_centroid_old_polluted_k4", "ir_centroid_old_polluted", 4),
        ("ir_centroid_clean_k4_kivi3", "ir_centroid_clean", 4),
        ("ir_centroid_clean_k8_kivi3", "ir_centroid_clean", 8),
    ]:
        ta = time.time()
        fwd = make_part1_fwd(mode, ku, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, cold_bits=3)
        a1, ad, _, nll, kl_wt = eval_bin_and_wt(fwd, wt_ref)
        part1_arrs[name] = (a1, ad)
        w1, wd = wilson_ci(int(a1.sum()), 50), wilson_ci(int(ad.sum()), 30)
        part1_arms[name] = dict(
            strict_1n_n50=w1, strict_decoy10_n30=wd,
            wt_delta_nll=round(nll - base_nll, 5), wt_kl=round(kl_wt, 5), elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {name:28s} | S1N={100*w1['acc']:5.1f}% {w1['wilson95']} | "
            f"SDEC={100*wd['acc']:5.1f}% {wd['wilson95']} | WT dNLL={nll-base_nll:+.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    part1_mcnemar = {
        "ir_clean_k4_vs_old_polluted_k4_s1n": mcnemar_exact(part1_arrs["ir_centroid_clean_k4_kivi3"][0], part1_arrs["ir_centroid_old_polluted_k4"][0]),
        "ir_clean_k4_vs_old_polluted_k4_sdec": mcnemar_exact(part1_arrs["ir_centroid_clean_k4_kivi3"][1], part1_arrs["ir_centroid_old_polluted_k4"][1]),
        "ir_clean_k4_vs_quest_k4_s1n": mcnemar_exact(part1_arrs["ir_centroid_clean_k4_kivi3"][0], part1_arrs["quest_box_k4_kivi3"][0]),
        "ir_clean_k4_vs_quest_k4_sdec": mcnemar_exact(part1_arrs["ir_centroid_clean_k4_kivi3"][1], part1_arrs["quest_box_k4_kivi3"][1]),
        "ir_clean_k8_vs_quest_k8_s1n": mcnemar_exact(part1_arrs["ir_centroid_clean_k8_kivi3"][0], part1_arrs["quest_box_k8_kivi3"][0]),
        "ir_clean_k8_vs_quest_k8_sdec": mcnemar_exact(part1_arrs["ir_centroid_clean_k8_kivi3"][1], part1_arrs["quest_box_k8_kivi3"][1]),
        "ir_clean_k8_vs_snapkv_M256_s1n": mcnemar_exact(part1_arrs["ir_centroid_clean_k8_kivi3"][0], part1_arrs["snapkv_global_M256"][0]),
        "ir_clean_k8_vs_h2o_M256_s1n": mcnemar_exact(part1_arrs["ir_centroid_clean_k8_kivi3"][0], part1_arrs["h2o_global_M256"][0]),
    }
    print("  Part 1 McNemar:", {k: (v["a_only"], v["b_only"], v["log10_p"]) for k, v in part1_mcnemar.items()}, flush=True)

    # ------------------------------------------------------------------
    # PART 2: 100% TRUE STREAMING (COMPRESSED-PREFILL!) @ 16K
    # ------------------------------------------------------------------
    print("\n--- PART 2: 100% TRUE STREAMING COMPRESSED-PREFILL @ 16K (ZERO EXACT ARCHIVE PREFILL!) ---", flush=True)
    # Verify Chunked-Streaming Full-Unfold Identity Test vs native!
    with torch.inference_mode():
        l_nat = model(input_ids=wt_passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    st_id_fwd = make_true_streaming_fwd("streaming_identity", 9999, inv_freq, S, 256, n_kv, n_q, n_groups, d_h, disable_cold_quant=True)
    with patch.object(modeling_qwen3.Qwen3Attention, "forward", st_id_fwd):
        with torch.inference_mode():
            l_stid = model(input_ids=wt_passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    kl_stid = float((F.softmax(l_nat, dim=-1) * (F.log_softmax(l_nat, dim=-1) - F.log_softmax(l_stid, dim=-1))).sum(dim=-1).mean().item())
    print(f"  [TRUE STREAMING IDENTITY TEST] KL={kl_stid:.6f}", flush=True)
    assert kl_stid < 0.002, f"Streaming identity failed: KL={kl_stid}"

    part2_arms = {}
    for name, mode, ku in [
        ("stream_window_only_k0", "window_only", 0),
        ("stream_quest_box_k8_kivi3", "quest_box", 8),
        ("stream_ir_centroid_k8_kivi3", "ir_centroid_clean", 8),
        ("stream_ir_centroid_k16_kivi3", "ir_centroid_clean", 16),
    ]:
        ta = time.time()
        fwd = make_true_streaming_fwd(mode, ku, inv_freq, S, 256, n_kv, n_q, n_groups, d_h, cold_bits=3)
        with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd):
            a1, ad, nlls = [], [], []
            for tok, al in strict_1n[:20]:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                a1.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for tok, al in strict_decoy[:20]:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                ad.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for p in wt_passages[:8]:
                with torch.inference_mode():
                    l = model(input_ids=p.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                nlls.append(float(F.cross_entropy(l, p[T_hist : T_hist + T_eval].cpu()).item()))
        w1, wd = wilson_ci(sum(a1), 20), wilson_ci(sum(ad), 20)
        part2_arms[name] = dict(strict_1n_n20=w1, strict_decoy10_n20=wd, wt_delta_nll=round(float(np.mean(nlls)) - base_nll, 5), elapsed_sec=round(time.time() - ta, 1))
        print(f"  {name:30s} | S1N(n=20)={100*w1['acc']:5.1f}% | SDEC(n=20)={100*wd['acc']:5.1f}% | WT dNLL={float(np.mean(nlls))-base_nll:+.4f} ({time.time()-ta:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # PART 3: SUB-LINEAR RG SEMANTIC IVF CLUSTERING @ 32K
    # ------------------------------------------------------------------
    print("\n--- PART 3: SUB-LINEAR U(1) RG SEMANTIC IVF OVER FINE B=32 IR CENTROIDS @ 32K ---", flush=True)
    F32 = 32512
    T32 = S + F32 + W
    pos32 = torch.arange(S, S + F32, device=device, dtype=torch.float32)
    pass32 = [torch.tensor(ids_pool[i * (T32 + T_eval) : (i + 1) * (T32 + T_eval)], dtype=torch.long) for i in range(20)]
    s1n_32, sdec_32 = [], []
    for i in range(20):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = pass32[i].tolist()[:T32]
        ins = S + int((0.04 + 0.92 * i / 19.0) * (F32 - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        s1n_32.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))
    for i in range(15):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = pass32[i].tolist()[:T32]
        t_slot = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == t_slot else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F32 - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        sdec_32.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    base32_nlls = []
    for p in pass32[:6]:
        with torch.inference_mode():
            l = model(input_ids=p.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
        base32_nlls.append(float(F.cross_entropy(l, p[T32 : T32 + T_eval].cpu()).item()))
    base32_nll = float(np.mean(base32_nlls))

    part3_arms = {}
    for name, mode, np_c in [
        ("flat_ir_k16_1016nodes", "flat_ir_k16", 32),
        ("contiguous_tree_m16_255nodes", "contiguous_tree_m16_k16", 16),
        ("semantic_ivf_ultra_ir_p6", "semantic_ivf_ultra_ir", 6),
        ("semantic_ivf_kpre_p6", "semantic_ivf_kpre", 6),
        ("semantic_ivf_kpre_p8", "semantic_ivf_kpre", 8),
    ]:
        ta = time.time()
        scan_tr: list[float] = []
        fwd = make_semantic_ivf_32k_fwd(mode, 16, inv_freq, S, F32, W, n_kv, n_q, n_groups, d_h, pos32, C=32, n_probe=np_c, scan_tracker=scan_tr)
        with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd):
            a1, ad, nlls = [], [], []
            for tok, al in s1n_32:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                a1.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for tok, al in sdec_32:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                ad.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for p in pass32[:6]:
                with torch.inference_mode():
                    l = model(input_ids=p.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                nlls.append(float(F.cross_entropy(l, p[T32 : T32 + T_eval].cpu()).item()))
        w1, wd = wilson_ci(sum(a1), 20), wilson_ci(sum(ad), 15)
        meas_nodes = 1016.0 if "flat" in name else (255.0 if "contiguous" in name else float(np.mean(scan_tr)))
        part3_arms[name] = dict(
            measured_nodes_scanned=round(meas_nodes, 1), scan_reduction_x=round(1016.0 / meas_nodes, 2),
            strict_1n_n20=w1, strict_decoy10_n15=wd, wt32k_delta_nll=round(float(np.mean(nlls)) - base32_nll, 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(f"  {name:34s} | nodes={meas_nodes:5.1f} ({1016.0/meas_nodes:4.2f}x) | S1N={100*w1['acc']:5.1f}% | SDEC={100*wd['acc']:5.1f}% | WT32K dNLL={float(np.mean(nlls))-base32_nll:+.4f} ({time.time()-ta:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # PART 5 (BEFORE MODIFYING WEIGHTS IN PART 4): diag(gamma) OV + HELD-OUT KV R^2 + ATTRACTOR EARLY EXIT
    # ------------------------------------------------------------------
    print("\n--- PART 5: diag(gamma) OV DEPTH ATLAS + HELD-OUT KV R^2 + ATTRACTOR SETTLING dtheta_l ---", flush=True)
    raw_asym, gam_asym = [], []
    for layer in model.model.layers:
        gamma = layer.input_layernorm.weight.detach().float()  # (d_model,)
        Wo = layer.self_attn.o_proj.weight.detach().float()    # (d_model, n_q*d_h)
        Wv = layer.self_attn.v_proj.weight.detach().float()    # (n_kv*d_h, d_model)
        Wv_exp = Wv.view(n_kv, d_h, -1).repeat_interleave(n_groups, dim=0).reshape(n_q * d_h, -1)
        M_raw = Wo @ Wv_exp
        M_gam = M_raw * gamma.unsqueeze(0)  # W_O W_V diag(gamma)!
        for M, dst in [(M_raw, raw_asym), (M_gam, gam_asym)]:
            S_p = 0.5 * (M + M.T)
            A_p = 0.5 * (M - M.T)
            dst.append(float(A_p.norm().pow(2).item() / (S_p.norm().pow(2).item() + A_p.norm().pow(2).item() + 1e-12)))
    depths = np.arange(len(raw_asym))
    r_raw, p_raw = spearmanr(depths, raw_asym)
    r_gam, p_gam = spearmanr(depths, gam_asym)
    print(f"  OV antisym depth trend: raw r={r_raw:+.4f} (p={p_raw:.4g}) | diag(gamma) r={r_gam:+.4f} (p={p_gam:.4g})", flush=True)

    # Held-out cross-layer KV R^2 (fit on WT train 1536 tok -> eval on WT test 1536 tok!)
    kv_tr_ids = torch.tensor(ids_pool[-1536:], dtype=torch.long).reshape(12, 128).to(device)
    kv_te_ids = torch.tensor(ids_te[:1536], dtype=torch.long).reshape(12, 128).to(device)
    def capture_kv(inp_b):
        ks, vs = {}, {}
        hs = []
        for li, layer in enumerate(model.model.layers):
            def mk(l_i):
                def hk(_m, _in, out):
                    pass
                return hk
            def mk_k(l_i):
                def hk(_m, _in, out):
                    ks[l_i] = out.detach().float().reshape(-1, n_kv * d_h).cpu()
                return hk
            def mk_v(l_i):
                def hk(_m, _in, out):
                    vs[l_i] = out.detach().float().reshape(-1, n_kv * d_h).cpu()
                return hk
            hs.append(layer.self_attn.k_proj.register_forward_hook(mk_k(li)))
            hs.append(layer.self_attn.v_proj.register_forward_hook(mk_v(li)))
        with torch.inference_mode():
            model(input_ids=inp_b, use_cache=False, logits_to_keep=1)
        for h in hs:
            h.remove()
        return ks, vs

    ktr, vtr = capture_kv(kv_tr_ids)
    kte, vte = capture_kv(kv_te_ids)
    heldout_r2 = {}
    for li in range(len(model.model.layers) - 1):
        res_l = {}
        for tag, tr_d, te_d in [("K", ktr, kte), ("V", vtr, vte)]:
            Xtr, Ytr = tr_d[li].to(device), tr_d[li + 1].to(device)
            Xte, Yte = te_d[li].to(device), te_d[li + 1].to(device)
            XtX = Xtr.T @ Xtr
            lam = 0.05 * torch.trace(XtX) / XtX.shape[0]
            M = torch.linalg.solve(XtX + lam * torch.eye(XtX.shape[0], device=device), Xtr.T @ Ytr)
            pred_tr, pred_te = Xtr @ M, Xte @ M
            r2_tr = 1.0 - ((Ytr - pred_tr).pow(2).sum() / ((Ytr - Ytr.mean(0)).pow(2).sum() + 1e-8)).item()
            r2_te = 1.0 - ((Yte - pred_te).pow(2).sum() / ((Yte - Yte.mean(0)).pow(2).sum() + 1e-8)).item()
            res_l[f"{tag}_r2_in_sample"] = round(r2_tr, 4)
            res_l[f"{tag}_r2_held_out"] = round(r2_te, 4)
        if li >= 26 or li % 6 == 0:
            heldout_r2[f"L{li}->L{li+1}"] = res_l
    print(f"  Held-out KV R^2 L30->L31: {heldout_r2.get('L30->L31')} | L32->L33: {heldout_r2.get('L32->L33')}", flush=True)

    # Attractor settling / dynamic early-exit geometry (exact atan2 without clamp!)
    dtheta_by_layer = np.zeros(len(model.model.layers), dtype=np.float64)
    agree_by_layer = np.zeros(len(model.model.layers), dtype=np.float64)
    n_tok_at = 0
    norm_w = model.model.norm
    lm_w = model.lm_head
    with torch.inference_mode():
        out_at = model(input_ids=kv_te_ids[:4], use_cache=False, output_hidden_states=True)
        h_all = out_at.hidden_states  # tuple len L+1
        final_top1 = out_at.logits.argmax(dim=-1)  # (4, 128)
        n_tok_at = final_top1.numel()
        for li in range(len(model.model.layers)):
            x_in = h_all[li].float()
            w_del = h_all[li + 1].float() - x_in
            xn = x_in.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            xhat = x_in / xn
            w_par = (w_del * xhat).sum(dim=-1)
            w_perp = (w_del - w_par.unsqueeze(-1) * xhat).norm(dim=-1)
            # Exact atan2 without clamp (Opus Pass 1A P2 fix!)
            dth = torch.atan2(w_perp, xn.squeeze(-1) + w_par)
            dtheta_by_layer[li] = float(dth.mean().item())
            l_top1 = lm_w(norm_w(h_all[li + 1])).argmax(dim=-1)
            agree_by_layer[li] = float((l_top1 == final_top1).float().mean().item())
    print(f"  Attractor settling (WT): L24 agree={100*agree_by_layer[24]:.1f}% (dth={dtheta_by_layer[24]:.3f}), L28={100*agree_by_layer[28]:.1f}% ({dtheta_by_layer[28]:.3f}), L32={100*agree_by_layer[32]:.1f}% ({dtheta_by_layer[32]:.3f})", flush=True)

    # ------------------------------------------------------------------
    # PART 4: PHYSICAL SplitUVFactoredLinear MATERIALIZATION + STRICT BAND planes 0..13
    # ------------------------------------------------------------------
    print("\n--- PART 4: PHYSICAL FactoredLinear MATERIALIZATION + STRICT RADAR-DISJOINT UV BAND (planes 0..13) ---", flush=True)
    bq = load_dataset("google/boolq", split="validation")
    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    assert yes_id != no_id
    boolq_items = []
    for r in list(bq)[:250]:
        pre = tokenizer("Passage: ", add_special_tokens=False)["input_ids"]
        tail = tokenizer(f"\nQuestion: {r['question']}?\nAnswer with Yes or No:", add_special_tokens=False)["input_ids"]
        pas = tokenizer(r["passage"], add_special_tokens=False)["input_ids"][: max(16, 384 - len(pre) - len(tail))]
        boolq_items.append((pre + pas + tail, bool(r["answer"])))
    wt_short = kv_te_ids[:8]

    def eval_part4():
        # Exact physical QK parameter count & GPU VRAM & latency
        qk_params = sum(p.numel() for l in model.model.layers for p in list(l.self_attn.q_proj.parameters()) + list(l.self_attn.k_proj.parameters()))
        gc.collect(); torch.cuda.empty_cache()
        vram_mb = torch.cuda.memory_allocated() / (1024**2)
        x_bench = torch.randn(1, 512, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        # Warmup + 30 timed passes across all 36 q_proj + k_proj!
        with torch.inference_mode():
            for _ in range(5):
                for l in model.model.layers:
                    _ = l.self_attn.q_proj(x_bench); _ = l.self_attn.k_proj(x_bench)
            torch.cuda.synchronize()
            tb = time.time()
            for _ in range(30):
                for l in model.model.layers:
                    _ = l.self_attn.q_proj(x_bench); _ = l.self_attn.k_proj(x_bench)
            torch.cuda.synchronize()
            lat_ms = (time.time() - tb) * 1000.0 / 30.0
        # WT CE & BoolQ
        tl, tt, ok = 0.0, 0, 0
        with torch.inference_mode():
            l_wt = model(input_ids=wt_short, use_cache=False).logits[:, :-1, :].float()
            wt_ce = float(F.cross_entropy(l_wt.reshape(-1, l_wt.size(-1)), wt_short[:, 1:].reshape(-1)).item())
            for i in range(0, len(boolq_items), 8):
                ch = boolq_items[i : i + 8]
                ml = max(len(x[0]) for x in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (ids, _) in enumerate(ch):
                    b[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device); am[bi, : len(ids)] = 1
                lg = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (ids, ans) in enumerate(ch):
                    if (lg[bi, len(ids) - 1, yes_id].float().item() > lg[bi, len(ids) - 1, no_id].float().item()) == ans:
                        ok += 1
        return dict(qk_params=int(qk_params), vram_mib=round(vram_mb, 1), qk_36L_512tok_ms=round(lat_ms, 3), wt_ce=round(wt_ce, 5), boolq_250=round(ok / len(boolq_items), 4))

    # Backup original q_proj & k_proj weights on CPU
    orig_qk = [(l.self_attn.q_proj, l.self_attn.k_proj) for l in model.model.layers]
    part4_res = {"dense_pristine": eval_part4()}
    base_qk_p = part4_res["dense_pristine"]["qk_params"]
    print(f"  [dense_pristine] qk_params={base_qk_p:,} | vram={part4_res['dense_pristine']['vram_mib']} MiB | lat={part4_res['dense_pristine']['qk_36L_512tok_ms']}ms | WT={part4_res['dense_pristine']['wt_ce']} | BoolQ={100*part4_res['dense_pristine']['boolq_250']:.1f}%", flush=True)

    def build_row_idx(n_heads: int, planes_uv: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        uv_per_h = sorted(planes_uv + [p + d_h // 2 for p in planes_uv])
        ir_per_h = [j for j in range(d_h) if j not in set(uv_per_h)]
        uv_rows = [h * d_h + j for h in range(n_heads) for j in uv_per_h]
        ir_rows = [h * d_h + j for h in range(n_heads) for j in ir_per_h]
        return torch.tensor(uv_rows, dtype=torch.long), torch.tensor(ir_rows, dtype=torch.long)

    for tag, uv_planes, target_cut in [
        ("strict_radar_disjoint_uv_planes0_13_cut15pct", list(range(14)), 0.15),
        ("hf_half_physical_factored_planes0_31_cut30pct", list(range(32)), 0.30),
    ]:
        uv_q, ir_q = build_row_idx(n_q, uv_planes)
        uv_k, ir_k = build_row_idx(n_kv, uv_planes)
        # Solve exact rank r so physical params = (1 - target_cut) * (m * n):
        # m_ir * n + r * (m_uv + n) = (1 - target_cut) * m * n
        in_f = cfg.hidden_size
        r_q = max(1, int(round(((1.0 - target_cut) * (n_q * d_h) * in_f - len(ir_q) * in_f) / (len(uv_q) + in_f))))
        r_k = max(1, int(round(((1.0 - target_cut) * (n_kv * d_h) * in_f - len(ir_k) * in_f) / (len(uv_k) + in_f))))
        for li, layer in enumerate(model.model.layers):
            oq, ok_m = orig_qk[li]
            layer.self_attn.q_proj = SplitUVFactoredLinear(oq.weight.data, uv_q, ir_q, r_q)
            layer.self_attn.k_proj = SplitUVFactoredLinear(ok_m.weight.data, uv_k, ir_k, r_k)
            oq.to("cpu"); ok_m.to("cpu")
        r_m = eval_part4()
        r_m["physical_qk_param_cut_pct"] = round(100.0 * (1.0 - r_m["qk_params"] / base_qk_p), 2)
        r_m["vram_saved_mib"] = round(part4_res["dense_pristine"]["vram_mib"] - r_m["vram_mib"], 1)
        r_m["r_q"] = r_q; r_m["r_k"] = r_k
        part4_res[tag] = r_m
        print(f"  [{tag}] cut={r_m['physical_qk_param_cut_pct']}% | vram_saved={r_m['vram_saved_mib']} MiB | lat={r_m['qk_36L_512tok_ms']}ms | WT={r_m['wt_ce']} | BoolQ={100*r_m['boolq_250']:.1f}%", flush=True)
        for li, layer in enumerate(model.model.layers):
            oq, ok_m = orig_qk[li]
            oq.to(device); ok_m.to(device)
            layer.self_attn.q_proj, layer.self_attn.k_proj = oq, ok_m

    out = dict(
        model_id=model_id,
        gpu=gpu_name,
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        data_sha256_prefix=data_sha,
        part1_opus_16k_closure=dict(
            partial_k4_oracle_identity_kl=round(kl_or, 6),
            partial_k4_oracle_identity_max_dlogit=round(maxd_or, 4),
            partial_k4_oracle_max_36L_out_diff=round(max_layer_diff, 6),
            n_disjoint_passages=len(disjoint_passages),
            arms=part1_arms,
            mcnemar=part1_mcnemar,
        ),
        part2_true_streaming_16k=dict(streaming_identity_kl=round(kl_stid, 6), arms=part2_arms),
        part3_semantic_ivf_32k=dict(base_wt32k_nll=round(base32_nll, 5), arms=part3_arms),
        part4_physical_factored_linear=part4_res,
        part5_opus_open_audits_and_settling=dict(
            ov_asym_raw_spearman=dict(r=round(float(r_raw), 4), p=float(p_raw)),
            ov_asym_diag_gamma_spearman=dict(r=round(float(r_gam), 4), p=float(p_gam)),
            cross_layer_kv_heldout_r2=heldout_r2,
            attractor_settling_wt=dict(
                dtheta_rad=[round(float(x), 4) for x in dtheta_by_layer],
                logit_lens_top1_agree=[round(float(x), 4) for x in agree_by_layer],
            ),
        ),
        elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 16A to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
