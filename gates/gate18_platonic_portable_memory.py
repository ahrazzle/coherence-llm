#!/usr/bin/env python3
"""
Gate 18: Platonic Rotation for Cross-Model Portable Memory (Paths A & B)

Falsifiable geometric experiments testing whether the Canonical Resonance Transform (CRT / Platonic
Rotation, Sharpe 2026) enables cross-model memory portability without re-indexing or re-prefilling:

  PART B (Path B — Same-Tokenizer Direct MLA Latent-KV Procrustes Transport, ZERO Re-Prefill):
    Models: deepseek-ai/DeepSeek-V2-Lite (Base) -> deepseek-ai/DeepSeek-V2-Lite-Chat (Post-trained)
    - Both share identical tokenizer, 27 layers, and 512d pure-NoPE shared MLA latent c_KV + 64d k_pe.
    - Base prefills 16 disjoint calibration passages (~4096 tokens) + 20 disjoint 4K S1N needle contexts
      + 8 disjoint 4K WikiText continuation contexts, saving ONLY compressed (c_KV, k_pe_pre) latents.
    - Strictly on the 16 calibration passages (ZERO eval leakage), fit per-layer:
        (1) Raw Identity (R_l = I): zero-shot KV transplant
        (2) Pure Orthogonal Procrustes (R_l in SO(512), R_pe in SO(64))
        (3) Regularized Linear Gauge (Ridge W_l c + b_l, alpha=1e-2)
        (4) Cold 3-bit KIVI quantized Base latent + Procrustes / Ridge transport
        (5) Random Orthogonal Rotation control (R_rand in SO(512))
    - Measure layerwise geometric drift (cos_sim, ||R_l - I||_F/sqrt(512), effective angle deg,
      held-out latent R^2) AND end-to-end held-out S1N needle recall + WT-4K continuation NLL
      against chat_native_exact (ceiling) and chat_window_only (floor), with X2 exactness check.

  PART A (Path A — Universal Cross-Model Block Radar across DIFFERENT Families & Tokenizers):
    Models: Qwen/Qwen3-8B (Archive Builder, Qwen3 151,936 vocab, 36L)
            -> deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Swapped Reader, Llama-3 128,256 vocab, 32L)
    - Zero shared tokenizer, zero shared weights, different layer counts and RoPE bases.
    - Fit out-of-sample spherical-PCA + closed-form Procrustes R_{B->A} in SO(D*) strictly on
      N=500 disjoint anchor sentences (zero needles, zero eval passages), sweeping D* in
      {32, 64, 109, 128, 256} and both whitened & unwhitened CRT charts.
    - Archive features tested from Model A (both produced FREE during Model A's normal prefill):
        (F1) mid_hidden: Model A's layer-65% mean-pooled chunk hidden centroid
        (F2) m8_ir_key_centroid: Model A's ACTUAL native M8 pre-RoPE IR-Key block centroids
             concatenated across mid-late layers! (Tests if Model A's existing M8 KV radar IS
             already a universal cross-model Platonic memory atlas!)
    - Test 1: Held-out chunk identification on 200 unseen passages (Top-1, Top-4, Top-8, MRR@10)
      vs identity/random controls.
    - Test 2: End-to-End Cross-Model 16K S1N Needle Recall (n=30 disjoint haystacks) with Lazy
      JIT-Prefill: Model A archives all ~350 chunks once and is UNLOADED; Model B wakes up cold,
      queries Model A's archive via R_{B->A}, and lazily JIT-prefills ONLY top-k retrieved chunks
      (k=4, 8, 16) vs model_b_exact_full_16k, model_b_window_only, random_R_jit_k8, and
      model_b_native_radar_jit_k8, reporting chunk Recall@k, S1N exact accuracy, Wilson 95% CIs,
      McNemar exact p-values, and wall-clock JIT vs full-prefill latency!
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DeepseekV2ForCausalLM
from transformers.models.deepseek_v2 import modeling_deepseek_v2 as md

OUT_PATH = Path("/content/gate18_platonic_portable_memory.json")
CKPT_B_PATH = Path("/content/gate18_part_b_mla_transport_ckpt.json")

EPS = 1e-9


# ==============================================================================
# STATISTICAL & GEOMETRIC UTILITIES (EXACT CRT + OPUS METRICS)
# ==============================================================================
def wilson_ci(hits: int, n: int, z: float = 1.959964) -> dict[str, Any]:
    if n == 0:
        return dict(hits=0, n=0, acc=0.0, wilson95=[0.0, 0.0])
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return dict(
        hits=int(hits),
        n=int(n),
        acc=round(p, 4),
        wilson95=[round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)],
    )


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return dict(a_only=b10, b_only=b01, p_value=1.0, log10_p=0.0)
    k = min(b01, b10)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)
        for i in range(k + 1)
    ]
    m_lt = max(log_terms)
    log_p = min(0.0, math.log(2.0) + m_lt + math.log(sum(math.exp(lt - m_lt) for lt in log_terms)))
    return dict(a_only=b10, b_only=b01, p_value=math.exp(log_p), log10_p=round(log_p / math.log(10.0), 3))


def l2n_np(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True) + EPS
    return v / n


class OutOfSampleCRTChart:
    """Strictly out-of-sample Spherical-PCA chart (fit ONLY on training anchors, zero test leakage)."""

    def __init__(self, D: int, whiten_alpha: float = 0.5, reg_eps: float = 1e-3):
        self.D = D
        self.whiten_alpha = whiten_alpha  # 0.0=unwhitened, 0.5=sqrt-whitened, 1.0=full CRT whitening
        self.reg_eps = reg_eps
        self.mu: np.ndarray | None = None
        self.basis: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.var_captured: float = 0.0

    def fit(self, X_train: np.ndarray) -> "OutOfSampleCRTChart":
        X = np.asarray(X_train, dtype=np.float64)
        self.mu = X.mean(axis=0, keepdims=True)
        Xc = X - self.mu
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        D_eff = min(self.D, Vt.shape[0])
        self.D = D_eff
        self.basis = Vt[:D_eff].T  # (d, D)
        std = S[:D_eff] / math.sqrt(max(X.shape[0] - 1, 1))
        total_var = float(np.sum(S**2)) + EPS
        self.var_captured = float(np.sum(S[:D_eff] ** 2) / total_var)
        if self.whiten_alpha > 0.0:
            floor = self.reg_eps * float(std[0] if len(std) else 1.0)
            self.scale = np.power(np.sqrt(std**2 + floor**2), self.whiten_alpha)
        else:
            self.scale = np.ones(D_eff, dtype=np.float64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.basis is not None and self.scale is not None
        Xc = np.asarray(X, dtype=np.float64) - self.mu
        Y = (Xc @ self.basis) / self.scale[None, :]
        return l2n_np(Y)


def fit_procrustes_so(X_ref: np.ndarray, X_alt: np.ndarray) -> np.ndarray:
    """Closed-form orthogonal Procrustes R in SO(D) minimizing ||X_alt @ R - X_ref||_F."""
    Xr = np.asarray(X_ref, dtype=np.float64)
    Xa = np.asarray(X_alt, dtype=np.float64)
    M = Xa.T @ Xr
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def random_so(D: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D, D))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))[None, :]
    if np.linalg.det(Q) < 0:
        Q[:, -1] *= -1
    return Q


def fit_ridge_affine(X_ref: np.ndarray, X_alt: np.ndarray, alpha: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Regularized affine map X_alt @ W + b ~= X_ref in float64."""
    Xr = np.asarray(X_ref, dtype=np.float64)
    Xa = np.asarray(X_alt, dtype=np.float64)
    mu_r = Xr.mean(axis=0)
    mu_a = Xa.mean(axis=0)
    Ar = Xr - mu_r[None, :]
    Aa = Xa - mu_a[None, :]
    d = Aa.shape[1]
    reg = alpha * float(np.trace(Aa.T @ Aa) / max(d, 1))
    W = np.linalg.solve(Aa.T @ Aa + reg * np.eye(d), Aa.T @ Ar)
    b = mu_r - mu_a @ W
    return W, b


def r2_score_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2)) + EPS
    return 1.0 - ss_res / ss_tot


def fake_quant_3bit_g64_1d(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    F_len, D = x.shape
    pad = (group_size - (F_len % group_size)) % group_size
    xp = F.pad(x, (0, 0, 0, pad)) if pad > 0 else x
    n_g = xp.shape[0] // group_size
    xf = xp.float().reshape(n_g, group_size, D)
    xmin, xmax = xf.amin(dim=1, keepdim=True), xf.amax(dim=1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 7.0
    xq = (torch.round((xf - xmin) / sc).clamp(0.0, 7.0) * sc + xmin).reshape(xp.shape[0], D)
    return xq[:F_len].to(x.dtype)


def apply_complex_rope_pos(x: torch.Tensor, inv_freq: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    freqs = torch.outer(pos.float(), inv_freq.float())
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs_cis).flatten(-2).to(x.dtype)


# ==============================================================================
# DEEPSEEK-V2-LITE W4-EXPERTS + BF16 MLA LOADER (EXACTLY MATCHES GATE 17)
# ==============================================================================
class CleanInt4DeepseekExperts(nn.Module):
    def __init__(self, E, H, I, act_fn, G=64, dev=None):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn, self.group_size = E, H, I, act_fn, G
        self.register_buffer("gu_q", torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=dev), persistent=False)
        self.register_buffer("gu_sc", torch.empty((E, 2 * I, H // G), dtype=torch.float16, device=dev), persistent=False)
        self.register_buffer("gu_mn", torch.empty((E, 2 * I, H // G), dtype=torch.float16, device=dev), persistent=False)
        self.register_buffer("dn_q", torch.empty((E, H, I // 2), dtype=torch.uint8, device=dev), persistent=False)
        self.register_buffer("dn_sc", torch.empty((E, H, I // G), dtype=torch.float16, device=dev), persistent=False)
        self.register_buffer("dn_mn", torch.empty((E, H, I // G), dtype=torch.float16, device=dev), persistent=False)
        self.loaded_count = 0

    def load_one(self, ei: int, proj: str, w_cpu: torch.Tensor):
        O, I = w_cpu.shape
        G = self.group_size
        dev = self.gu_q.device
        wf = w_cpu.to(device=dev, dtype=torch.float32).reshape(O, I // G, G)
        wmin, wmax = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
        sc = (wmax - wmin).clamp_min(1e-8) / 15.0
        q = torch.round((wf - wmin) / sc).clamp(0.0, 15.0).to(torch.uint8).reshape(O, I // 2, 2)
        qp = (q[..., 0] << 4) | q[..., 1]
        scs, mns = sc.squeeze(-1).to(torch.float16), wmin.squeeze(-1).to(torch.float16)
        if proj == "gate_proj":
            self.gu_q[ei, : self.intermediate_dim] = qp
            self.gu_sc[ei, : self.intermediate_dim] = scs
            self.gu_mn[ei, : self.intermediate_dim] = mns
        elif proj == "up_proj":
            self.gu_q[ei, self.intermediate_dim :] = qp
            self.gu_sc[ei, self.intermediate_dim :] = scs
            self.gu_mn[ei, self.intermediate_dim :] = mns
        else:
            self.dn_q[ei], self.dn_sc[ei], self.dn_mn[ei] = qp, scs, mns
        self.loaded_count += 1

    def _unp(self, q_e, sc_e, mn_e, O, I):
        G = self.group_size
        w = torch.stack(((q_e >> 4).to(torch.float16), (q_e & 0x0F).to(torch.float16)), dim=-1).reshape(O, I // G, G)
        return (w * sc_e.unsqueeze(-1) + mn_e.unsqueeze(-1)).reshape(O, I).to(torch.bfloat16)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            em = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            eh = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
        for et in eh:
            ei = int(et[0].item())
            if ei == self.num_experts:
                continue
            tkp, ti = torch.where(em[ei])
            w_gu = self._unp(self.gu_q[ei], self.gu_sc[ei], self.gu_mn[ei], 2 * self.intermediate_dim, self.hidden_dim)
            g, u = F.linear(hidden_states[ti], w_gu).chunk(2, dim=-1)
            w_dn = self._unp(self.dn_q[ei], self.dn_sc[ei], self.dn_mn[ei], self.hidden_dim, self.intermediate_dim)
            out.index_add_(0, ti, (F.linear(self.act_fn(g) * u, w_dn) * top_k_weights[ti, tkp, None]).to(out.dtype))
        return out


def load_deepseek_v2_lite_w4(model_id: str, device: torch.device):
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(model_id)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = DeepseekV2ForCausalLM(cfg)
    for layer in model.model.layers:
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts = CleanInt4DeepseekExperts(
                cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, F.silu, 64, dev=device
            )
    model.model.rotary_emb = md.DeepseekV2RotaryEmbedding(cfg).to(device)
    idx = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())
    shards: dict[str, list[str]] = {}
    for k, sf in idx["weight_map"].items():
        shards.setdefault(sf, []).append(k)
    pat = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    non_exp = 0
    for sf, keys in sorted(shards.items()):
        p = hf_hub_download(model_id, sf)
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in keys:
                m = pat.match(k)
                if m:
                    li, ei, pr = int(m.group(1)), int(m.group(2)), m.group(3)
                    model.model.layers[li].mlp.experts.load_one(ei, pr, f.get_tensor(k))
                else:
                    w = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)
                    parts = k.split(".")
                    mod = model
                    for pt in parts[:-1]:
                        mod = mod[int(pt)] if pt.isdigit() else getattr(mod, pt)
                    setattr(mod, parts[-1], nn.Parameter(w, requires_grad=False))
                    non_exp += 1
    model.eval()
    exp_tot = sum(
        layer.mlp.experts.loaded_count for layer in model.model.layers if hasattr(layer.mlp, "experts")
    )
    assert exp_tot == 26 * 64 * 3, f"Expected {26 * 64 * 3} expert tensors, got {exp_tot}"
    print(
        f"  Loaded {model_id} in {time.time() - t0:.1f}s | experts={exp_tot} non_exp={non_exp} | "
        f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GiB",
        flush=True,
    )
    return model, cfg


def mla_forward_with_latents(
    model: DeepseekV2ForCausalLM,
    cfg: Any,
    input_ids: torch.Tensor,
    hist_len: int = 0,
    external_hist: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    return_latents: bool = False,
    window_only: bool = False,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
    """
    Exact MLA forward pass supporting:
      - Recording raw per-layer (c_kv [T, 512], k_pe_pre [T, 64]) in BF16 (when return_latents=True)
      - Injecting an external archived history of length `hist_len` (external_hist[li] = (c_kv_h, k_pe_pre_h))
        so that ONLY the suffix tokens [hist_len : T] are executed through the model's layers while
        attending over [archived_hist (0..hist_len-1), native_suffix (hist_len..T-1)]!
      - Or `window_only=True`: executing ONLY suffix tokens [hist_len : T] with NO archived history.
    """
    dev = device or input_ids.device
    inv_freq = model.model.rotary_emb.inv_freq.to(dev)
    H = cfg.num_attention_heads
    d_nope = cfg.qk_nope_head_dim
    d_rope = cfg.qk_rope_head_dim
    d_v = cfg.v_head_dim
    kv_r = cfg.kv_lora_rank
    scale = model.model.layers[0].self_attn.scaling

    if external_hist is not None or window_only:
        suf_ids = input_ids[:, hist_len:]
        S_len = suf_ids.shape[1]
        pos_suf = torch.arange(hist_len, hist_len + S_len, device=dev)
        pos_hist = torch.arange(0, hist_len, device=dev)
        h = model.model.embed_tokens(suf_ids)
    else:
        T = input_ids.shape[1]
        pos_all = torch.arange(0, T, device=dev)
        h = model.model.embed_tokens(input_ids)

    saved_latents: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if return_latents else None

    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        resid = h
        hn = layer.input_layernorm(h)

        # Query projection (DeepSeek-V2-Lite has q_lora_rank=None -> attn.q_proj)
        q = attn.q_proj(hn)
        B_sz, L_cur, _ = q.shape
        q = q.view(B_sz, L_cur, H, d_nope + d_rope).transpose(1, 2)  # (1, H, L_cur, d_nope+d_rope)
        q_nope, q_pe = torch.split(q, [d_nope, d_rope], dim=-1)

        # Native KV latent for current tokens
        kv_raw = attn.kv_a_proj_with_mqa(hn)  # (1, L_cur, 512 + 64)
        c_raw, k_pe_pre = torch.split(kv_raw, [kv_r, d_rope], dim=-1)
        c_kv_cur = attn.kv_a_layernorm(c_raw)[0]  # (L_cur, 512)
        k_pe_pre_cur = k_pe_pre[0]  # (L_cur, 64)

        if saved_latents is not None:
            saved_latents.append((c_kv_cur.detach().cpu(), k_pe_pre_cur.detach().cpu()))

        # Build total (c_kv, k_pe_rot) attended by current tokens
        if external_hist is not None:
            c_h = external_hist[li][0].to(dev, dtype=c_kv_cur.dtype)
            kpe_h_pre = external_hist[li][1].to(dev, dtype=k_pe_pre_cur.dtype)
            c_all = torch.cat([c_h, c_kv_cur], dim=0)  # (hist_len + S_len, 512)
            kpe_h_rot = apply_complex_rope_pos(kpe_h_pre, inv_freq, pos_hist)
            kpe_s_rot = apply_complex_rope_pos(k_pe_pre_cur, inv_freq, pos_suf)
            kpe_all = torch.cat([kpe_h_rot, kpe_s_rot], dim=0)
            q_pe_rot = apply_complex_rope_pos(q_pe, inv_freq, pos_suf)
            is_causal_full = False
            L_k = hist_len + L_cur
        elif window_only:
            c_all = c_kv_cur
            kpe_all = apply_complex_rope_pos(k_pe_pre_cur, inv_freq, pos_suf)
            q_pe_rot = apply_complex_rope_pos(q_pe, inv_freq, pos_suf)
            is_causal_full = True
            L_k = L_cur
        else:
            c_all = c_kv_cur
            kpe_all = apply_complex_rope_pos(k_pe_pre_cur, inv_freq, pos_all)
            q_pe_rot = apply_complex_rope_pos(q_pe, inv_freq, pos_all)
            is_causal_full = True
            L_k = L_cur

        # Expand MLA latent through Chat/Base's own kv_b_proj -> exact per-head K_nope, V
        kv_exp = attn.kv_b_proj(c_all).view(L_k, H, d_nope + d_v).transpose(0, 1).unsqueeze(0)  # (1, H, L_k, d_nope+d_v)
        k_nope, v = torch.split(kv_exp, [d_nope, d_v], dim=-1)
        k_pe_exp = kpe_all.view(1, 1, L_k, d_rope).expand(1, H, L_k, d_rope)
        k_full = torch.cat([k_nope, k_pe_exp], dim=-1)
        q_full = torch.cat([q_nope, q_pe_rot], dim=-1)

        if is_causal_full:
            attn_out = F.scaled_dot_product_attention(q_full, k_full, v, is_causal=True, scale=scale)
        else:
            # Suffix queries attend to ALL hist_len archived tokens + causally to suffix tokens
            mask = torch.zeros((L_cur, L_k), dtype=torch.bool, device=dev)
            mask[:, :hist_len] = True
            tril = torch.tril(torch.ones((L_cur, L_cur), dtype=torch.bool, device=dev))
            mask[:, hist_len:] = tril
            attn_out = F.scaled_dot_product_attention(q_full, k_full, v, attn_mask=mask, scale=scale)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B_sz, L_cur, H * d_v)
        h = resid + attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    logits = model.lm_head(model.model.norm(h))
    return logits, saved_latents


# ==============================================================================
# NEEDLE CORPUS BUILDER (STRICTLY DISJOINT PASSAGES, ZERO OVERLAP)
# ==============================================================================
ENTITIES_B = [
    ("Obsidian Vault", "access code"),
    ("Cobalt Station", "beacon code"),
    ("Helios Relay", "cipher key"),
    ("Vesper Archive", "entry token"),
    ("Boreal Sector", "clearance id"),
    ("Nadir Conduit", "dispatch code"),
    ("Aegis Foundry", "serial code"),
    ("Solstice Gate", "passcode"),
    ("Zephyr Spire", "override key"),
    ("Quarry Nine", "lock code"),
    ("Meridian Hub", "routing id"),
    ("Cinder Dock", "manifest id"),
    ("Lumen Spire", "vault pin"),
    ("Kestrel Base", "unlock key"),
    ("Tundra Outpost", "radio code"),
    ("Orion Depot", "permit code"),
    ("Sable Annex", "badge number"),
    ("Corona Lab", "door code"),
    ("Vanguard Pier", "dock code"),
    ("Pyrite Shaft", "shift code"),
    ("Amber Citadel", "gate token"),
    ("Stratos Node", "uplink key"),
    ("Granite Cell", "seal code"),
    ("Veridian Deck", "berth code"),
    ("Talisman Bay", "signal id"),
    ("Quartz Chamber", "locker pin"),
    ("Fjord Terminal", "ferry code"),
    ("Citrine Tower", "lift code"),
    ("Beryl Bunker", "hatch key"),
    ("Argon Vault", "safe code"),
]


def load_disjoint_wikitext_blocks() -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Partition WikiText-103-raw-v1 cleanly into 4 strictly disjoint pools (verified by SHA256):
      1. anchor_sentences: 500 standalone clean sentences/chunks (~20-35 words) for CRT/Procrustes fitting
      2. heldout_chunks:   200 standalone clean chunks (~20-35 words) for held-out cross-model ID test
      3. cal_passages:     16 long passages (~300 words each) for Part B MLA Procrustes fitting
      4. haystack_stream:  long continuous clean paragraphs for building 4K & 16K needle haystacks + WT eval
    """
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)

    def clean_lines(rows, max_chunks: int) -> list[str]:
        chunks = []
        buf_words: list[str] = []
        for r in rows:
            txt = r["text"].strip()
            if not txt or txt.startswith("=") or len(txt) < 40:
                continue
            words = txt.split()
            buf_words.extend(words)
            while len(buf_words) >= 28:
                chunks.append(" ".join(buf_words[:28]))
                buf_words = buf_words[28:]
                if len(chunks) >= max_chunks:
                    return chunks
        return chunks

    # Validation split -> 500 anchors + 200 held-out ID chunks + 16 calibration passages (~256 words each)
    val_chunks = clean_lines(ds, 1200)
    assert len(val_chunks) >= 950, f"Only got {len(val_chunks)} val chunks"
    anchor_sentences = val_chunks[:500]
    seen_anc = set(anchor_sentences)
    heldout_chunks = [c for c in val_chunks[550:] if c not in seen_anc][:200]
    seen_all = seen_anc | set(heldout_chunks)
    cal_pool = [c for c in val_chunks[800:] if c not in seen_all]
    cal_passages = [" ".join(cal_pool[i * 10 : (i + 1) * 10]) for i in range(16)]
    seen_all |= set(cal_pool[:160])

    # Test split -> strictly disjoint WT-4K evaluation passages + Part B 4K haystacks
    test_chunks = [c for c in clean_lines(ds_test, 3800) if c not in seen_all]
    # Train stream -> strictly disjoint Part A 16K haystacks (30 * 370 = 11,100 chunks)
    train_chunks = [c for c in clean_lines(ds_train, 16500) if c not in seen_all]

    assert len(anchor_sentences) == 500 and len(heldout_chunks) == 200 and len(cal_passages) == 16
    assert len(seen_anc & set(heldout_chunks)) == 0
    assert len(seen_anc & set(test_chunks)) == 0
    return anchor_sentences, heldout_chunks, cal_passages, test_chunks + train_chunks


# ==============================================================================
# PART B: SAME-TOKENIZER DIRECT MLA LATENT-KV PROCRUSTES TRANSPORT (ZERO RE-PREFILL)
# ==============================================================================
@torch.no_grad()
def run_part_b_mla_latent_transport(
    device: torch.device,
    cal_passages: list[str],
    eval_chunks: list[str],
) -> dict[str, Any]:
    print("\n=== GATE 18 PART B: DIRECT MLA LATENT-KV PROCRUSTES TRANSPORT (DeepSeek-V2-Lite Base -> Chat) ===", flush=True)
    t_part = time.time()
    base_id = "deepseek-ai/DeepSeek-V2-Lite"
    chat_id = "deepseek-ai/DeepSeek-V2-Lite-Chat"

    tok_base = AutoTokenizer.from_pretrained(base_id)
    tok_chat = AutoTokenizer.from_pretrained(chat_id)
    assert tok_base.vocab_size == tok_chat.vocab_size, "Tokenizer mismatch!"
    assert tok_base.encode("The quick brown fox jumps.") == tok_chat.encode("The quick brown fox jumps."), "Encode mismatch!"
    tok = tok_base
    print(f"  Tokenizer identity verified: vocab_size={tok.vocab_size}", flush=True)

    # Build 16 calibration token sequences (256 tokens each -> 4,096 paired latent vectors per layer!)
    cal_seqs = []
    for p in cal_passages:
        ids = tok.encode(p, add_special_tokens=True)[:256]
        if len(ids) == 256:
            cal_seqs.append(torch.tensor([ids], dtype=torch.long))
    assert len(cal_seqs) >= 12, f"Need >=12 cal_seqs, got {len(cal_seqs)}"
    print(f"  Calibration sequences: {len(cal_seqs)} x 256 tokens = {len(cal_seqs) * 256} paired tokens/layer", flush=True)

    # Build 20 strictly disjoint 4K S1N needle contexts (hist_len=3840 archived by Base, suffix=256 run by Chat)
    L_HIST = 3840
    L_SUF = 256
    N_S1N = 20
    N_WT = 8
    rng = random.Random(20261125)
    s1n_items = []
    chunk_ptr = 0
    for idx in range(N_S1N):
        ent, field = ENTITIES_B[idx]
        code = f"{rng.randint(10000, 99999)}"
        needle_str = f" Archive record: the {field} for {ent} is {code}."
        # Take ~135 chunks (~3900 tokens) strictly disjoint per item
        my_chunks = eval_chunks[chunk_ptr : chunk_ptr + 150]
        chunk_ptr += 150
        depth_frac = 0.10 + 0.78 * (idx / max(N_S1N - 1, 1))
        base_ids = tok.encode(" ".join(my_chunks), add_special_tokens=True)[:L_HIST]
        needle_ids = tok.encode(needle_str, add_special_tokens=False)
        ins_tok = int((L_HIST - len(needle_ids) - 64) * depth_frac)
        hist_ids = (base_ids[:ins_tok] + needle_ids + base_ids[ins_tok:])[:L_HIST]
        # Verify needle is strictly inside hist_ids!
        assert code in tok.decode(hist_ids), f"Needle {code} truncated out of hist_ids at idx={idx}!"
        # Suffix: 230 tokens of neutral continuation + question (ZERO needle in suffix!)
        tail_text = " ".join(eval_chunks[chunk_ptr : chunk_ptr + 12])
        chunk_ptr += 12
        q_str = f"\nQuestion: Based on the archive record above, what is the {field} for {ent}?\nAnswer: The {field} for {ent} is"
        q_ids = tok.encode(q_str, add_special_tokens=False)
        pad_tail_ids = tok.encode(tail_text, add_special_tokens=False)[: max(1, L_SUF - len(q_ids))]
        suf_ids = pad_tail_ids + q_ids
        assert code not in tok.decode(suf_ids), "Needle leaked into suffix!"
        full_ids = torch.tensor([hist_ids + suf_ids], dtype=torch.long)
        s1n_items.append(
            dict(
                idx=idx,
                entity=ent,
                field=field,
                code=code,
                depth_frac=round(depth_frac, 3),
                hist_len=len(hist_ids),
                suf_len=len(suf_ids),
                full_ids=full_ids,
            )
        )

    # Build 8 disjoint WT-4K continuation contexts (hist_len=3840, eval NLL on last 256 tokens)
    wt_items = []
    for wi in range(N_WT):
        my_chunks = eval_chunks[chunk_ptr : chunk_ptr + 170]
        chunk_ptr += 170
        ids = tok.encode(" ".join(my_chunks), add_special_tokens=True)[: L_HIST + L_SUF]
        assert len(ids) == L_HIST + L_SUF
        wt_items.append(torch.tensor([ids], dtype=torch.long))

    # --- PHASE B1: RUN BASE MODEL TO ARCHIVE CAL + S1N + WT LATENTS ---
    base_model, base_cfg = load_deepseek_v2_lite_w4(base_id, device)
    n_layers = base_cfg.num_hidden_layers

    # X2 Exactness Check on Base (our mla_forward_with_latents vs native HF DeepseekV2ForCausalLM)
    test_x2 = cal_seqs[0].to(device)
    logits_hf_base = base_model(test_x2, use_cache=False).logits[0, -1].float()
    logits_ours_base, _ = mla_forward_with_latents(base_model, base_cfg, test_x2, return_latents=False, device=device)
    logits_ours_base = logits_ours_base[0, -1].float()
    kl_base = float(
        F.kl_div(F.log_softmax(logits_ours_base, dim=-1), F.softmax(logits_hf_base, dim=-1), reduction="sum").item()
    )
    max_dl_base = float((logits_ours_base - logits_hf_base).abs().max().item())
    # Also verify external_hist split exactness on Base (0..128 archived + 128..256 suffix == full 256)
    _, full_lat_chk = mla_forward_with_latents(base_model, base_cfg, test_x2, return_latents=True, device=device)
    hist_chk = [(c[:128], kp[:128]) for (c, kp) in full_lat_chk]
    logits_split_base, _ = mla_forward_with_latents(
        base_model, base_cfg, test_x2, hist_len=128, external_hist=hist_chk, device=device
    )
    kl_split_base = float(
        F.kl_div(F.log_softmax(logits_split_base[0, -1].float(), dim=-1), F.softmax(logits_hf_base, dim=-1), reduction="sum").item()
    )
    print(
        f"  [X2 BASE EXACTNESS] full_KL={kl_base:.6f} max|dl|={max_dl_base:.4f} | split_hist_KL={kl_split_base:.6f}",
        flush=True,
    )
    assert kl_base < 0.005 and kl_split_base < 0.005, f"Base X2 check failed: {kl_base}, {kl_split_base}"

    # Collect Base calibration latents
    base_cal_c = [[] for _ in range(n_layers)]
    base_cal_pe = [[] for _ in range(n_layers)]
    for seq in cal_seqs:
        _, lats = mla_forward_with_latents(base_model, base_cfg, seq.to(device), return_latents=True, device=device)
        for li in range(n_layers):
            base_cal_c[li].append(lats[li][0].float().numpy())
            base_cal_pe[li].append(lats[li][1].float().numpy())
    base_cal_c = [np.concatenate(x, axis=0) for x in base_cal_c]
    base_cal_pe = [np.concatenate(x, axis=0) for x in base_cal_pe]

    # Collect Base archived history latents for S1N (hist_len=3840) and WT (hist_len=3840)
    # Also check Base's own S1N accuracy so we know Base itself understands the archive!
    base_s1n_hists = []
    base_s1n_hits = []
    for item in s1n_items:
        ids = item["full_ids"].to(device)
        hlen = item["hist_len"]
        # Run Base on hist_len ONLY to archive (c_KV, k_pe_pre) — strictly pre-question!
        _, h_lats = mla_forward_with_latents(base_model, base_cfg, ids[:, :hlen], return_latents=True, device=device)
        base_s1n_hists.append(h_lats)
        # Quick greedy 6-token decode on Base using its own archive to check Base ceiling
        gen_toks = []
        cur_ids = ids.clone()
        for _ in range(8):
            lg, _ = mla_forward_with_latents(base_model, base_cfg, cur_ids, hist_len=hlen, external_hist=h_lats, device=device)
            nxt = int(lg[0, -1].argmax().item())
            gen_toks.append(nxt)
            cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=device)], dim=1)
        pred = tok.decode(gen_toks)
        base_s1n_hits.append(int(item["code"] in pred))
    print(f"  Base archived {N_S1N} S1N histories | Base native S1N={sum(base_s1n_hits)}/{N_S1N}", flush=True)

    base_wt_hists = []
    for seq in wt_items:
        _, h_lats = mla_forward_with_latents(base_model, base_cfg, seq[:, :L_HIST].to(device), return_latents=True, device=device)
        base_wt_hists.append(h_lats)
    print(f"  Base archived {N_WT} WT-4K histories | Unloading Base...", flush=True)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- PHASE B2: LOAD CHAT MODEL, FIT PER-LAYER TRANSFORMS, MEASURE DRIFT & EVALUATE ---
    chat_model, chat_cfg = load_deepseek_v2_lite_w4(chat_id, device)
    assert chat_cfg.num_hidden_layers == n_layers and chat_cfg.kv_lora_rank == base_cfg.kv_lora_rank

    # X2 Exactness Check on Chat
    logits_hf_chat = chat_model(test_x2, use_cache=False).logits[0, -1].float()
    logits_ours_chat, _ = mla_forward_with_latents(chat_model, chat_cfg, test_x2, return_latents=False, device=device)
    kl_chat = float(
        F.kl_div(F.log_softmax(logits_ours_chat[0, -1].float(), dim=-1), F.softmax(logits_hf_chat, dim=-1), reduction="sum").item()
    )
    print(f"  [X2 CHAT EXACTNESS] full_KL={kl_chat:.6f}", flush=True)
    assert kl_chat < 0.005, f"Chat X2 check failed: {kl_chat}"

    # Collect Chat calibration latents on the EXACT same 16 calibration passages
    chat_cal_c = [[] for _ in range(n_layers)]
    chat_cal_pe = [[] for _ in range(n_layers)]
    for seq in cal_seqs:
        _, lats = mla_forward_with_latents(chat_model, chat_cfg, seq.to(device), return_latents=True, device=device)
        for li in range(n_layers):
            chat_cal_c[li].append(lats[li][0].float().numpy())
            chat_cal_pe[li].append(lats[li][1].float().numpy())
    chat_cal_c = [np.concatenate(x, axis=0) for x in chat_cal_c]
    chat_cal_pe = [np.concatenate(x, axis=0) for x in chat_cal_pe]

    # Split 16 cal passages into 12 train (3072 tokens) + 4 held-out diagnostic passages (1024 tokens)
    # to measure unbiased held-out latent R^2! (Then refit final transport maps on all 16 cal passages.)
    n_fit_diag = int(len(cal_seqs) * 0.75) * 256
    layer_geom_stats = []
    R_c_list, R_pe_list = [], []
    W_c_list, b_c_list, W_pe_list, b_pe_list = [], [], [], []
    R_rand_c_list, R_rand_pe_list = [], []

    for li in range(n_layers):
        bc_tr, bc_ho = base_cal_c[li][:n_fit_diag], base_cal_c[li][n_fit_diag:]
        cc_tr, cc_ho = chat_cal_c[li][:n_fit_diag], chat_cal_c[li][n_fit_diag:]
        bp_tr, bp_ho = base_cal_pe[li][:n_fit_diag], base_cal_pe[li][n_fit_diag:]
        cp_tr, cp_ho = chat_cal_pe[li][:n_fit_diag], chat_cal_pe[li][n_fit_diag:]

        # Diagnostic fit on 12 passages, eval on 4 held-out passages
        R_c_d = fit_procrustes_so(cc_tr, bc_tr)
        W_c_d, b_c_d = fit_ridge_affine(cc_tr, bc_tr, alpha=1e-2)
        R_p_d = fit_procrustes_so(cp_tr, bp_tr)
        W_p_d, b_p_d = fit_ridge_affine(cp_tr, bp_tr, alpha=1e-2)

        r2_raw_c = r2_score_matrix(cc_ho, bc_ho)
        r2_proc_c = r2_score_matrix(cc_ho, bc_ho @ R_c_d)
        r2_ridge_c = r2_score_matrix(cc_ho, bc_ho @ W_c_d + b_c_d[None, :])
        r2_raw_p = r2_score_matrix(cp_ho, bp_ho)
        r2_proc_p = r2_score_matrix(cp_ho, bp_ho @ R_p_d)
        r2_ridge_p = r2_score_matrix(cp_ho, bp_ho @ W_p_d + b_p_d[None, :])

        # Final fit on all 16 cal passages (still 100% disjoint from S1N and WT eval!)
        R_c = fit_procrustes_so(chat_cal_c[li], base_cal_c[li])
        R_pe = fit_procrustes_so(chat_cal_pe[li], base_cal_pe[li])
        W_c, b_c = fit_ridge_affine(chat_cal_c[li], base_cal_c[li], alpha=1e-2)
        W_pe, b_pe = fit_ridge_affine(chat_cal_pe[li], base_cal_pe[li], alpha=1e-2)

        D_c = R_c.shape[0]
        frob_dev = float(np.linalg.norm(R_c - np.eye(D_c), ord="fro") / math.sqrt(D_c))
        tr_c = float(np.trace(R_c)) / D_c
        eff_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, tr_c)))))
        cos_raw = float(np.mean(np.sum(l2n_np(cc_ho) * l2n_np(bc_ho), axis=1)))
        cos_proc = float(np.mean(np.sum(l2n_np(cc_ho) * l2n_np(bc_ho @ R_c_d), axis=1)))

        layer_geom_stats.append(
            dict(
                layer=li,
                cos_raw_c=round(cos_raw, 4),
                cos_proc_c=round(cos_proc, 4),
                r2_raw_c=round(r2_raw_c, 4),
                r2_proc_c=round(r2_proc_c, 4),
                r2_ridge_c=round(r2_ridge_c, 4),
                r2_raw_pe=round(r2_raw_p, 4),
                r2_proc_pe=round(r2_proc_p, 4),
                r2_ridge_pe=round(r2_ridge_p, 4),
                procrustes_frob_from_I=round(frob_dev, 4),
                procrustes_eff_angle_deg=round(eff_deg, 2),
            )
        )
        R_c_list.append(torch.from_numpy(R_c.astype(np.float32)).to(device))
        R_pe_list.append(torch.from_numpy(R_pe.astype(np.float32)).to(device))
        W_c_list.append(torch.from_numpy(W_c.astype(np.float32)).to(device))
        b_c_list.append(torch.from_numpy(b_c.astype(np.float32)).to(device))
        W_pe_list.append(torch.from_numpy(W_pe.astype(np.float32)).to(device))
        b_pe_list.append(torch.from_numpy(b_pe.astype(np.float32)).to(device))
        R_rand_c_list.append(torch.from_numpy(random_so(D_c, 1000 + li).astype(np.float32)).to(device))
        R_rand_pe_list.append(torch.from_numpy(random_so(64, 2000 + li).astype(np.float32)).to(device))

    mean_r2_raw = float(np.mean([s["r2_raw_c"] for s in layer_geom_stats]))
    mean_r2_proc = float(np.mean([s["r2_proc_c"] for s in layer_geom_stats]))
    mean_r2_ridge = float(np.mean([s["r2_ridge_c"] for s in layer_geom_stats]))
    mean_deg = float(np.mean([s["procrustes_eff_angle_deg"] for s in layer_geom_stats]))
    print(
        f"  [BASE->CHAT MLA LATENT GEOMETRY across 27L] mean held-out R2: raw={mean_r2_raw:.4f} | "
        f"SO(512) Procrustes={mean_r2_proc:.4f} | Ridge={mean_r2_ridge:.4f} | mean_rot={mean_deg:.2f} deg",
        flush=True,
    )

    def transform_hist(base_hist, arm: str):
        out = []
        for li in range(n_layers):
            c = base_hist[li][0].to(device, dtype=torch.float32)
            kp = base_hist[li][1].to(device, dtype=torch.float32)
            if "kivi3" in arm:
                c = fake_quant_3bit_g64_1d(c, 64).float()
                kp = fake_quant_3bit_g64_1d(kp, 64).float()
            if arm == "base_to_chat_raw_identity":
                ct, kpt = c, kp
            elif arm in ("base_to_chat_procrustes_so", "base_to_chat_kivi3_procrustes"):
                ct = c @ R_c_list[li]
                kpt = kp @ R_pe_list[li]
            elif arm in ("base_to_chat_ridge_linear", "base_to_chat_kivi3_ridge"):
                ct = c @ W_c_list[li] + b_c_list[li][None, :]
                kpt = kp @ W_pe_list[li] + b_pe_list[li][None, :]
            elif arm == "base_to_chat_random_so":
                ct = c @ R_rand_c_list[li]
                kpt = kp @ R_rand_pe_list[li]
            else:
                raise ValueError(arm)
            out.append((ct.to(torch.bfloat16), kpt.to(torch.bfloat16)))
        return out

    arms = [
        "chat_native_exact",
        "chat_window_only",
        "base_to_chat_raw_identity",
        "base_to_chat_procrustes_so",
        "base_to_chat_ridge_linear",
        "base_to_chat_kivi3_procrustes",
        "base_to_chat_kivi3_ridge",
        "base_to_chat_random_so",
    ]

    # Precompute Chat's own native archived histories for chat_native_exact (so decode loop is equally fast)
    chat_s1n_hists = []
    for item in s1n_items:
        ids = item["full_ids"].to(device)
        _, h_lats = mla_forward_with_latents(chat_model, chat_cfg, ids[:, : item["hist_len"]], return_latents=True, device=device)
        chat_s1n_hists.append(h_lats)
    chat_wt_hists = []
    for seq in wt_items:
        _, h_lats = mla_forward_with_latents(chat_model, chat_cfg, seq[:, :L_HIST].to(device), return_latents=True, device=device)
        chat_wt_hists.append(h_lats)

    arm_results: dict[str, Any] = {}
    s1n_hit_arrays: dict[str, np.ndarray] = {}
    wt_baseline_nll: float | None = None

    for arm in arms:
        ta = time.time()
        hits = []
        for ii, item in enumerate(s1n_items):
            ids = item["full_ids"].to(device)
            hlen = item["hist_len"]
            if arm == "chat_native_exact":
                ext = chat_s1n_hists[ii]
                wonly = False
            elif arm == "chat_window_only":
                ext = None
                wonly = True
            else:
                ext = transform_hist(base_s1n_hists[ii], arm)
                wonly = False

            gen_toks = []
            cur_ids = ids.clone()
            for _ in range(8):
                lg, _ = mla_forward_with_latents(
                    chat_model, chat_cfg, cur_ids, hist_len=hlen, external_hist=ext, window_only=wonly, device=device
                )
                nxt = int(lg[0, -1].argmax().item())
                gen_toks.append(nxt)
                cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=device)], dim=1)
            pred = tok.decode(gen_toks)
            hits.append(int(item["code"] in pred))

        # WT-4K continuation NLL on last 256 tokens (predicting token t+1 for t in [L_HIST .. L_HIST+L_SUF-2])
        wt_nlls = []
        for wi, seq in enumerate(wt_items):
            seq_d = seq.to(device)
            if arm == "chat_native_exact":
                ext = chat_wt_hists[wi]
                wonly = False
            elif arm == "chat_window_only":
                ext = None
                wonly = True
            else:
                ext = transform_hist(base_wt_hists[wi], arm)
                wonly = False
            lg, _ = mla_forward_with_latents(
                chat_model, chat_cfg, seq_d, hist_len=L_HIST, external_hist=ext, window_only=wonly, device=device
            )
            # lg shape (1, L_SUF, V) predicts seq_d[0, L_HIST+1 : L_HIST+L_SUF]
            loss = F.cross_entropy(lg[0, :-1].float(), seq_d[0, L_HIST + 1 :], reduction="mean")
            wt_nlls.append(float(loss.item()))

        mean_wt = float(np.mean(wt_nlls))
        if arm == "chat_native_exact":
            wt_baseline_nll = mean_wt
        dnll = mean_wt - (wt_baseline_nll or mean_wt)
        arr = np.array(hits, dtype=int)
        s1n_hit_arrays[arm] = arr
        ci = wilson_ci(int(arr.sum()), len(arr))
        arm_results[arm] = dict(
            s1n=ci,
            wt_4k_nll=round(mean_wt, 5),
            wt_4k_dnll=round(dnll, 5),
            elapsed_s=round(time.time() - ta, 1),
        )
        print(
            f"  {arm:32s} | S1N={ci['acc'] * 100:5.1f}% {ci['wilson95']} | "
            f"WT={mean_wt:.4f} (dNLL={dnll:+.4f}) ({time.time() - ta:.1f}s)",
            flush=True,
        )

    mcnemar_b = {
        "procrustes_vs_raw_identity": mcnemar_exact(
            s1n_hit_arrays["base_to_chat_procrustes_so"], s1n_hit_arrays["base_to_chat_raw_identity"]
        ),
        "ridge_vs_raw_identity": mcnemar_exact(
            s1n_hit_arrays["base_to_chat_ridge_linear"], s1n_hit_arrays["base_to_chat_raw_identity"]
        ),
        "procrustes_vs_window_only": mcnemar_exact(
            s1n_hit_arrays["base_to_chat_procrustes_so"], s1n_hit_arrays["chat_window_only"]
        ),
        "procrustes_vs_random_so": mcnemar_exact(
            s1n_hit_arrays["base_to_chat_procrustes_so"], s1n_hit_arrays["base_to_chat_random_so"]
        ),
        "procrustes_vs_chat_native": mcnemar_exact(
            s1n_hit_arrays["base_to_chat_procrustes_so"], s1n_hit_arrays["chat_native_exact"]
        ),
    }

    del chat_model, base_s1n_hists, chat_s1n_hists, base_wt_hists, chat_wt_hists
    gc.collect()
    torch.cuda.empty_cache()

    res_b = dict(
        base_model=base_id,
        chat_model=chat_id,
        x2_checks=dict(kl_base=round(kl_base, 6), kl_split_base=round(kl_split_base, 6), kl_chat=round(kl_chat, 6)),
        cal_tokens_per_layer=len(cal_seqs) * 256,
        eval_hist_len=L_HIST,
        eval_suf_len=L_SUF,
        base_native_s1n=wilson_ci(sum(base_s1n_hits), len(base_s1n_hits)),
        latent_geometry_summary=dict(
            mean_r2_raw_c=round(mean_r2_raw, 4),
            mean_r2_procrustes_c=round(mean_r2_proc, 4),
            mean_r2_ridge_c=round(mean_r2_ridge, 4),
            mean_procrustes_angle_deg=round(mean_deg, 2),
        ),
        per_layer_geometry=layer_geom_stats,
        arms=arm_results,
        mcnemar=mcnemar_b,
        elapsed_s=round(time.time() - t_part, 1),
    )
    CKPT_B_PATH.write_text(json.dumps(res_b, indent=2))
    print(f"  [SAVED PART B CKPT] {CKPT_B_PATH} ({res_b['elapsed_s']}s)", flush=True)

    # Colab disk hygiene: if free disk < 35 GB, remove DeepSeek-V2-Lite-Chat HF cache snapshot so Part A has room
    free_gb = shutil.disk_usage("/").free / 1e9
    print(f"  Disk free after Part B: {free_gb:.1f} GB", flush=True)
    if free_gb < 35.0:
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        for sub in ["models--deepseek-ai--DeepSeek-V2-Lite-Chat", "models--deepseek-ai--DeepSeek-V2-Lite"]:
            p = hf_cache / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
                print(f"  Cleared ephemeral HF cache {sub} -> free={shutil.disk_usage('/').free / 1e9:.1f} GB", flush=True)
    return res_b


# ==============================================================================
# PART A: UNIVERSAL CROSS-MODEL BLOCK RADAR (QWEN3-8B <-> LLAMA-3-8B)
# ==============================================================================
@torch.no_grad()
def extract_model_chunk_features(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    texts: list[str],
    layer_idx: int,
    m8_layers: list[int] | None,
    ir_mask_by_layer: dict[int, torch.Tensor] | None,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """
    Extract two clean per-chunk representations for a list of short text chunks:
      - `mid_hidden`: mean-pooled residual hidden state at `layer_idx` (shape N x H)
      - `m8_ir_key`:  (optional) mean-pooled pre-RoPE IR-Key block centroid concatenated across
                      `m8_layers` and KV heads! (Literally the native M8 KV radar vector!)
    """
    H = model.config.hidden_size
    hidden_out = []
    m8_out = [] if m8_layers else None

    # Hook pre-RoPE k_proj outputs on m8_layers if requested
    captured_k: dict[int, torch.Tensor] = {}
    hooks = []
    if m8_layers:
        assert ir_mask_by_layer is not None
        for li in m8_layers:
            attn = model.model.layers[li].self_attn
            n_kv = model.config.num_key_value_heads
            hd = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

            def _make_hook(layer_i, n_kv_h, head_d, attn_mod):
                def _hook(_mod, _inp, out):
                    # out: (B, T, n_kv * hd)
                    B_s, T_s, _ = out.shape
                    k = out.view(B_s, T_s, n_kv_h, head_d)
                    if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                        k = attn_mod.k_norm(k)
                    captured_k[layer_i] = k.detach()

                return _hook

            hooks.append(attn.k_proj.register_forward_hook(_make_hook(li, n_kv, hd, attn)))

    try:
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            captured_k.clear()
            out = model(**enc, output_hidden_states=True, use_cache=False)
            mask = enc["attention_mask"].float().unsqueeze(-1)  # (B, T, 1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            hs = out.hidden_states[layer_idx + 1].float()  # (B, T, H)
            pooled = (hs * mask).sum(dim=1) / denom
            hidden_out.append(pooled.cpu().numpy().astype(np.float32))

            if m8_layers and m8_out is not None:
                parts = []
                for li in m8_layers:
                    k = captured_k[li].float()  # (B, T, n_kv, hd)
                    ir_m = ir_mask_by_layer[li]  # (hd,) bool
                    k_ir = k[..., ir_m]  # (B, T, n_kv, d_ir)
                    # Mean-pool across tokens in chunk (pre-RoPE IR-Key block centroid!)
                    k_mean = (k_ir * mask.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)  # (B, n_kv, d_ir)
                    parts.append(k_mean.flatten(1))  # (B, n_kv * d_ir)
                m8_out.append(torch.cat(parts, dim=-1).cpu().numpy().astype(np.float32))
    finally:
        for hk in hooks:
            hk.remove()

    res = {"mid_hidden": np.concatenate(hidden_out, axis=0)}
    if m8_out is not None:
        res["m8_ir_key"] = np.concatenate(m8_out, axis=0)
    return res


def get_ir_mask_for_model(model: AutoModelForCausalLM, B_blk: int = 32, device: torch.device | None = None) -> torch.Tensor:
    """Compute exact U(1) half-split RoPE IR mask: theta_m * (B - 1) < pi/2."""
    hd = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    theta = getattr(model.config, "rope_theta", None)
    if theta is None and hasattr(model.config, "rope_parameters") and isinstance(model.config.rope_parameters, dict):
        theta = model.config.rope_parameters.get("rope_theta", 1000000.0)
    if theta is None:
        theta = 1000000.0
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))
    is_ir_pair = (inv_freq * (B_blk - 1)) < (math.pi / 2.0)
    # Half-split RoPE (Qwen3, Llama-3): [first half, second half]
    return torch.cat([is_ir_pair, is_ir_pair], dim=0)


@torch.no_grad()
def extract_16k_stream_chunk_features(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    chunks: list[str],
    layer_idx: int,
    m8_layers: list[int],
    ir_mask: torch.Tensor,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """
    Run ONE SINGLE 16K forward pass (sliding/chunked prefill in 4096-token windows or full 16K with
    attention) over the concatenated document chunks and harvest Model A's exact per-chunk
    (mid_hidden, m8_ir_key) centroids FREE from the streaming pass!
    To keep L4 VRAM < 20 GiB during 16K prefill, we run exact SDPA prefill in 2048-token chunks
    with a live KV cache (exact full causal attention over the whole 16K doc!).
    """
    # Tokenize each chunk and record exact token spans [start, end)
    all_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
    spans: list[tuple[int, int]] = []
    for ch in chunks:
        c_ids = tok.encode(" " + ch, add_special_tokens=False)
        st = len(all_ids)
        all_ids.extend(c_ids)
        spans.append((st, len(all_ids)))

    T_tot = len(all_ids)
    # Accumulate per-token hidden at layer_idx + per-token pre-RoPE IR-K on m8_layers on CPU
    H = model.config.hidden_size
    n_kv = model.config.num_key_value_heads
    hd = getattr(model.config, "head_dim", H // model.config.num_attention_heads)
    d_ir = int(ir_mask.sum().item())
    d_m8 = len(m8_layers) * n_kv * d_ir

    chunk_hid = np.zeros((len(chunks), H), dtype=np.float32)
    chunk_m8 = np.zeros((len(chunks), d_m8), dtype=np.float32)
    chunk_cnt = np.zeros(len(chunks), dtype=np.float32)

    # Map each token position to chunk index
    tok_to_chunk = np.full(T_tot, -1, dtype=np.int32)
    for ci, (st, en) in enumerate(spans):
        tok_to_chunk[st:en] = ci

    captured_h: list[torch.Tensor] = []
    captured_k: dict[int, torch.Tensor] = {}
    hooks = []

    def _h_hook(_mod, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured_h.append(hs.detach())

    hooks.append(model.model.layers[layer_idx].register_forward_hook(_h_hook))
    for li in m8_layers:
        attn = model.model.layers[li].self_attn

        def _make_kh(layer_i, attn_mod):
            def _kh(_mod, _inp, out):
                B_s, T_s, _ = out.shape
                k = out.view(B_s, T_s, n_kv, hd)
                if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                    k = attn_mod.k_norm(k)
                captured_k[layer_i] = k[..., ir_mask].detach()

            return _kh

        hooks.append(attn.k_proj.register_forward_hook(_make_kh(li, attn)))

    try:
        # Process in 2048-token exact causal KV chunks (exact full 16K attention, tiny peak VRAM!)
        past_kv = None
        step = 2048
        for pos in range(0, T_tot, step):
            en = min(T_tot, pos + step)
            inp = torch.tensor([all_ids[pos:en]], dtype=torch.long, device=device)
            captured_h.clear()
            captured_k.clear()
            out = model(input_ids=inp, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values

            hs_np = captured_h[0][0].float().cpu().numpy()  # (L_s, H)
            m8_parts = [captured_k[li][0].float().flatten(1).cpu().numpy() for li in m8_layers]
            m8_np = np.concatenate(m8_parts, axis=-1)  # (L_s, d_m8)

            c_ids_slice = tok_to_chunk[pos:en]
            for local_i, ci in enumerate(c_ids_slice):
                if ci >= 0:
                    chunk_hid[ci] += hs_np[local_i]
                    chunk_m8[ci] += m8_np[local_i]
                    chunk_cnt[ci] += 1.0
        del past_kv
    finally:
        for hk in hooks:
            hk.remove()
        torch.cuda.empty_cache()

    chunk_cnt = np.maximum(chunk_cnt, 1.0)[:, None]
    return {"mid_hidden": chunk_hid / chunk_cnt, "m8_ir_key": chunk_m8 / chunk_cnt, "total_tokens": T_tot}


def eval_retrieval_metrics(Y_ref: np.ndarray, Y_query: np.ndarray) -> dict[str, float]:
    S = l2n_np(Y_query) @ l2n_np(Y_ref).T  # (N, N)
    N = S.shape[0]
    order = np.argsort(-S, axis=1)
    top1 = float(np.mean(order[:, 0] == np.arange(N)))
    top4 = float(np.mean([i in order[i, :4] for i in range(N)]))
    top8 = float(np.mean([i in order[i, :8] for i in range(N)]))
    mrr = []
    for i in range(N):
        hits = np.where(order[i, :10] == i)[0]
        mrr.append(1.0 / (1 + int(hits[0])) if hits.size > 0 else 0.0)
    diag_cos = float(np.mean(np.diag(S)))
    return dict(
        top1=round(top1, 4),
        top4=round(top4, 4),
        top8=round(top8, 4),
        mrr10=round(float(np.mean(mrr)), 4),
        diag_cos=round(diag_cos, 4),
    )


@torch.no_grad()
def run_part_a_platonic_cross_model_radar(
    device: torch.device,
    anchor_sentences: list[str],
    heldout_chunks: list[str],
    haystack_chunks: list[str],
) -> dict[str, Any]:
    print("\n=== GATE 18 PART A: UNIVERSAL CROSS-MODEL BLOCK RADAR (Qwen3-8B -> Llama-3-8B) ===", flush=True)
    t_part = time.time()
    model_a_id = "Qwen/Qwen3-8B"
    model_b_id = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

    anc_sha = hashlib.sha256("\n".join(anchor_sentences).encode()).hexdigest()[:16]
    ho_sha = hashlib.sha256("\n".join(heldout_chunks).encode()).hexdigest()[:16]
    print(f"  Anchors={len(anchor_sentences)} (sha={anc_sha}) | Held-out={len(heldout_chunks)} (sha={ho_sha})", flush=True)

    # Build 30 strictly disjoint ~16K-token haystacks as lists of ~360 raw text chunks (~28 words each -> ~14K-16K toks)
    N_HAY = 30
    CHUNKS_PER_HAY = 360
    rng = random.Random(20261126)
    haystacks = []
    ptr = 4000  # skip well past Part B's slice!
    for hi in range(N_HAY):
        ent, field = ENTITIES_B[hi % len(ENTITIES_B)]
        code = f"{rng.randint(10000, 99999)}"
        my_chunks = list(haystack_chunks[ptr : ptr + CHUNKS_PER_HAY])
        ptr += CHUNKS_PER_HAY + 10
        depth_frac = 0.10 + 0.80 * (hi / max(N_HAY - 1, 1))
        needle_ci = int(CHUNKS_PER_HAY * depth_frac)
        # Keep chunk length realistic (~28 words) with the needle embedded cleanly inside chunk needle_ci
        my_chunks[needle_ci] = f"Archive registry update: the official {field} for {ent} is {code}. " + " ".join(
            my_chunks[needle_ci].split()[:16]
        )
        # Recent tail window (last 12 chunks, strictly NO needle!)
        assert needle_ci < CHUNKS_PER_HAY - 15
        q_text = f"What is the official {field} for {ent}?"
        q_prompt = (
            f"\nQuestion: Based on the archive excerpts above, what is the official {field} for {ent}?\n"
            f"Answer: The official {field} for {ent} is"
        )
        haystacks.append(
            dict(
                idx=hi,
                entity=ent,
                field=field,
                code=code,
                needle_ci=needle_ci,
                depth_frac=round(depth_frac, 3),
                chunks=my_chunks,
                q_text=q_text,
                q_prompt=q_prompt,
            )
        )

    # --- PHASE A1: MODEL A (Qwen3-8B) BUILDS THE ARCHIVE ONCE, THEN IS UNLOADED ---
    print(f"  Loading Model A ({model_a_id})...", flush=True)
    tok_a = AutoTokenizer.from_pretrained(model_a_id)
    model_a = AutoModelForCausalLM.from_pretrained(
        model_a_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    L_a = model_a.config.num_hidden_layers
    layer_a = int(round(0.65 * L_a))  # layer 23 of 36
    m8_layers_a = [int(round(0.50 * L_a)), layer_a, int(round(0.80 * L_a))]
    ir_mask_a = get_ir_mask_for_model(model_a, B_blk=32, device=device)
    ir_map_a = {li: ir_mask_a for li in m8_layers_a}
    print(
        f"  Model A loaded: L={L_a}, layer_a={layer_a}, m8_layers={m8_layers_a}, "
        f"IR_dims={int(ir_mask_a.sum())}/{len(ir_mask_a)}, VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GiB",
        flush=True,
    )

    feat_a_anc = extract_model_chunk_features(model_a, tok_a, anchor_sentences, layer_a, m8_layers_a, ir_map_a, device)
    feat_a_ho = extract_model_chunk_features(model_a, tok_a, heldout_chunks, layer_a, m8_layers_a, ir_map_a, device)

    # Archive all 30 16K haystacks BOTH:
    #   (a) in ONE single streaming 16K forward pass (free native M8 IR-Key & streaming mid_hidden), AND
    #   (b) standalone chunk-encoded mid_hidden (zero long-context position drift, Tier-1 Block Atlas mode!)
    hay_a_archives = []
    t_arch = time.time()
    tok_counts_a = []
    for hs in haystacks:
        arch = extract_16k_stream_chunk_features(
            model_a, tok_a, hs["chunks"], layer_a, m8_layers_a, ir_mask_a, device
        )
        arch_chunk = extract_model_chunk_features(
            model_a, tok_a, hs["chunks"], layer_a, None, None, device, batch_size=32
        )["mid_hidden"]
        tok_counts_a.append(arch["total_tokens"])
        hay_a_archives.append(
            dict(mid_hidden=arch["mid_hidden"], mid_hidden_chunk=arch_chunk, m8_ir_key=arch["m8_ir_key"])
        )
    print(
        f"  Model A archived {N_HAY} x ~{int(np.mean(tok_counts_a))} tokens in {time.time() - t_arch:.1f}s! Unloading Model A...",
        flush=True,
    )

    del model_a
    gc.collect()
    torch.cuda.empty_cache()

    # --- PHASE A2: MODEL B (Llama-3-8B) WAKES UP COLD — DIFFERENT FAMILY & TOKENIZER! ---
    print(f"  Loading Model B ({model_b_id})...", flush=True)
    tok_b = AutoTokenizer.from_pretrained(model_b_id)
    assert tok_b.vocab_size != tok_a.vocab_size, "Expected different tokenizers!"
    model_b = AutoModelForCausalLM.from_pretrained(
        model_b_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    L_b = model_b.config.num_hidden_layers
    layer_b = int(round(0.65 * L_b))  # layer 21 of 32
    print(
        f"  Model B loaded: L={L_b}, layer_b={layer_b}, vocab_A={tok_a.vocab_size} vs vocab_B={tok_b.vocab_size}, "
        f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GiB",
        flush=True,
    )

    # Encode the SAME 500 anchor sentences & 200 held-out chunks with Model B
    feat_b_anc = extract_model_chunk_features(model_b, tok_b, anchor_sentences, layer_b, None, None, device)
    feat_b_ho = extract_model_chunk_features(model_b, tok_b, heldout_chunks, layer_b, None, None, device)

    # --- TEST 1: HELD-OUT CROSS-MODEL CHUNK IDENTIFICATION (D* SWEEP, BOTH ARCHIVE FEATURES!) ---
    dstar_sweep = {}
    best_charts_and_R: dict[str, Any] = {}
    for feat_name in ["mid_hidden", "m8_ir_key"]:
        dstar_sweep[feat_name] = {}
        for whiten_label, w_alpha in [("whitened_sqrt", 0.5), ("whitened_full", 1.0), ("unwhitened", 0.0)]:
            dstar_sweep[feat_name][whiten_label] = {}
            for D in [32, 64, 109, 128, 256]:
                ch_a = OutOfSampleCRTChart(D=D, whiten_alpha=w_alpha).fit(feat_a_anc[feat_name])
                ch_b = OutOfSampleCRTChart(D=D, whiten_alpha=w_alpha).fit(feat_b_anc["mid_hidden"])
                Ya_anc = ch_a.transform(feat_a_anc[feat_name])
                Yb_anc = ch_b.transform(feat_b_anc["mid_hidden"])
                R_b2a = fit_procrustes_so(Ya_anc, Yb_anc)

                Ya_ho = ch_a.transform(feat_a_ho[feat_name])
                Yb_ho = ch_b.transform(feat_b_ho["mid_hidden"])
                Yb_ho_rot = l2n_np(Yb_ho @ R_b2a)

                met_rot = eval_retrieval_metrics(Ya_ho, Yb_ho_rot)
                met_id = eval_retrieval_metrics(Ya_ho, Yb_ho)
                met_rand = eval_retrieval_metrics(Ya_ho, l2n_np(Yb_ho @ random_so(D, 777 + D)))
                dstar_sweep[feat_name][whiten_label][str(D)] = dict(
                    var_a=round(ch_a.var_captured, 4),
                    var_b=round(ch_b.var_captured, 4),
                    procrustes=met_rot,
                    identity_unaligned=met_id,
                    random_so=met_rand,
                )
                if whiten_label == "whitened_sqrt" and D == 128:
                    best_charts_and_R[feat_name] = dict(ch_a=ch_a, ch_b=ch_b, R_b2a=R_b2a, D=D)
            r128 = dstar_sweep[feat_name][whiten_label]["128"]["procrustes"]
            r109 = dstar_sweep[feat_name][whiten_label]["109"]["procrustes"]
            print(
                f"  [TEST 1 HELD-OUT ID | A={feat_name:10s} | {whiten_label:13s}] "
                f"D=109: top1={r109['top1']*100:5.1f}% top8={r109['top8']*100:5.1f}% | "
                f"D=128: top1={r128['top1']*100:5.1f}% top8={r128['top8']*100:5.1f}% MRR={r128['mrr10']:.3f}",
                flush=True,
            )

    # Pick the best whitening variant at D=128 strictly on a 100-anchor internal validation? No — even cleaner:
    # use standard canonical CRT D=128 whitened_sqrt (fixed a priori, zero tuning on test!) AND also record
    # unwhitened D=128 if informative. Let's run End-to-End 16K Needle Recall with fixed canonical D=128!
    # Also compute Model B's query vectors for all 30 questions!
    q_texts = [hs["q_text"] for hs in haystacks]
    feat_b_q = extract_model_chunk_features(model_b, tok_b, q_texts, layer_b, None, None, device)["mid_hidden"]

    # Also compute Model B's native chunk vectors on the 30 haystacks (native upper bound — Model B re-indexing!)
    # (Done efficiently via batched chunk encoding, just for the native radar comparison arm)
    hay_b_native_charts = []
    ch_b_std = best_charts_and_R["mid_hidden"]["ch_b"]
    for hs in haystacks:
        fb = extract_model_chunk_features(model_b, tok_b, hs["chunks"], layer_b, None, None, device, batch_size=32)[
            "mid_hidden"
        ]
        hay_b_native_charts.append(ch_b_std.transform(fb))

    # --- TEST 2: END-TO-END CROSS-MODEL 16K S1N NEEDLE RECALL WITH LAZY JIT PREFILL ---
    def model_b_answer(context_text: str, q_prompt: str, max_new: int = 8) -> tuple[str, float, int]:
        t0 = time.time()
        ids = tok_b.encode(context_text + q_prompt, add_special_tokens=True)
        # If very long (~14K-16K), prefill in 2048-token exact causal KV chunks so L4 never OOMs
        past_kv = None
        step = 2048
        T_all = len(ids)
        for p in range(0, T_all, step):
            en = min(T_all, p + step)
            inp = torch.tensor([ids[p:en]], dtype=torch.long, device=device)
            out = model_b(input_ids=inp, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            last_logits = out.logits[:, -1, :]
        gen_toks = [int(last_logits[0].argmax().item())]
        for _ in range(max_new - 1):
            nxt_in = torch.tensor([[gen_toks[-1]]], dtype=torch.long, device=device)
            out = model_b(input_ids=nxt_in, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            gen_toks.append(int(out.logits[0, -1].argmax().item()))
        del past_kv
        torch.cuda.empty_cache()
        return tok_b.decode(gen_toks), (time.time() - t0) * 1000.0, T_all

    # Define Test 2 arms
    R_rand_128 = random_so(128, 9999)
    e2e_arms = [
        "model_b_exact_full_16k",
        "model_b_window_only",
        "random_so_jit_k8",
        "platonic_atlas_chunk_jit_k4",
        "platonic_atlas_chunk_jit_k8",
        "platonic_atlas_chunk_jit_k16",
        "platonic_stream_hidden_jit_k8",
        "platonic_m8_ir_key_jit_k8",
        "platonic_m8_ir_key_jit_k16",
        "model_b_native_radar_jit_k8",
    ]

    e2e_results: dict[str, Any] = {}
    e2e_hit_arrays: dict[str, np.ndarray] = {}

    for arm in e2e_arms:
        ta = time.time()
        hits = []
        chunk_recalls = []
        lat_ms_list = []
        toks_prefilled = []
        sample_preds = []

        for hi, hs in enumerate(haystacks):
            chunks = hs["chunks"]
            tail_chunks = chunks[-12:]  # recent window (~450 tokens)
            hist_chunks = chunks[:-12]
            needle_ci = hs["needle_ci"]

            if arm == "model_b_exact_full_16k":
                ctx = " ".join(chunks)
                c_rec = 1.0
            elif arm == "model_b_window_only":
                ctx = " ".join(tail_chunks)
                c_rec = 0.0
            else:
                if "atlas_chunk" in arm or arm == "random_so_jit_k8":
                    cfg_r = best_charts_and_R["mid_hidden"]
                    Ya_hist = cfg_r["ch_a"].transform(hay_a_archives[hi]["mid_hidden_chunk"][:-12])
                    qb = cfg_r["ch_b"].transform(feat_b_q[hi : hi + 1])[0]
                    R_use = R_rand_128 if arm == "random_so_jit_k8" else cfg_r["R_b2a"]
                    q_in_a = l2n_np((qb @ R_use)[None, :])[0]
                    scores = Ya_hist @ q_in_a
                elif "stream_hidden" in arm:
                    cfg_r = best_charts_and_R["mid_hidden"]
                    # Document-recentered streaming hidden removes long-context DC drift while preserving semantic geometry
                    raw_s = hay_a_archives[hi]["mid_hidden"][:-12]
                    raw_s = raw_s - raw_s.mean(axis=0, keepdims=True) + cfg_r["ch_a"].mu
                    Ya_hist = cfg_r["ch_a"].transform(raw_s)
                    qb = cfg_r["ch_b"].transform(feat_b_q[hi : hi + 1])[0]
                    q_in_a = l2n_np((qb @ cfg_r["R_b2a"])[None, :])[0]
                    scores = Ya_hist @ q_in_a
                elif "m8_ir_key" in arm:
                    cfg_r = best_charts_and_R["m8_ir_key"]
                    raw_k = hay_a_archives[hi]["m8_ir_key"][:-12]
                    raw_k = raw_k - raw_k.mean(axis=0, keepdims=True) + cfg_r["ch_a"].mu
                    Ya_hist = cfg_r["ch_a"].transform(raw_k)
                    qb = cfg_r["ch_b"].transform(feat_b_q[hi : hi + 1])[0]
                    q_in_a = l2n_np((qb @ cfg_r["R_b2a"])[None, :])[0]
                    scores = Ya_hist @ q_in_a
                elif arm == "model_b_native_radar_jit_k8":
                    Yb_hist = hay_b_native_charts[hi][:-12]
                    qb = ch_b_std.transform(feat_b_q[hi : hi + 1])[0]
                    scores = Yb_hist @ qb
                else:
                    raise ValueError(arm)

                k_sel = 4 if arm.endswith("_k4") else (16 if arm.endswith("_k16") else 8)
                top_idx = sorted(np.argsort(-scores)[:k_sel].tolist())
                c_rec = float(needle_ci in top_idx)
                sel_chunks = [hist_chunks[j] for j in top_idx]
                ctx = " ".join(sel_chunks + tail_chunks)

            pred, lat_ms, n_toks = model_b_answer(ctx, hs["q_prompt"], max_new=12)
            hits.append(int(hs["code"] in pred))
            chunk_recalls.append(c_rec)
            lat_ms_list.append(lat_ms)
            toks_prefilled.append(n_toks)
            if hi < 3:
                sample_preds.append(dict(code=hs["code"], pred=pred.strip()[:40], c_rec=c_rec))

        arr = np.array(hits, dtype=int)
        e2e_hit_arrays[arm] = arr
        ci = wilson_ci(int(arr.sum()), len(arr))
        mean_rec = float(np.mean(chunk_recalls))
        mean_ms = float(np.mean(lat_ms_list))
        mean_toks = float(np.mean(toks_prefilled))
        e2e_results[arm] = dict(
            s1n=ci,
            chunk_recall_at_k=round(mean_rec, 4),
            mean_jit_latency_ms=round(mean_ms, 1),
            mean_tokens_prefilled=round(mean_toks, 1),
            sample_preds=sample_preds,
            elapsed_s=round(time.time() - ta, 1),
        )
        print(
            f"  {arm:30s} | ChunkRec={mean_rec*100:5.1f}% | S1N={ci['acc']*100:5.1f}% {ci['wilson95']} | "
            f"toks={mean_toks:7.0f} | {mean_ms:6.1f} ms/q ({time.time() - ta:.1f}s)",
            flush=True,
        )

    mcnemar_a = {
        "platonic_atlas_k8_vs_random_k8": mcnemar_exact(
            e2e_hit_arrays["platonic_atlas_chunk_jit_k8"], e2e_hit_arrays["random_so_jit_k8"]
        ),
        "platonic_atlas_k8_vs_window": mcnemar_exact(
            e2e_hit_arrays["platonic_atlas_chunk_jit_k8"], e2e_hit_arrays["model_b_window_only"]
        ),
        "platonic_atlas_k8_vs_exact_16k": mcnemar_exact(
            e2e_hit_arrays["platonic_atlas_chunk_jit_k8"], e2e_hit_arrays["model_b_exact_full_16k"]
        ),
        "platonic_atlas_k8_vs_native_b_k8": mcnemar_exact(
            e2e_hit_arrays["platonic_atlas_chunk_jit_k8"], e2e_hit_arrays["model_b_native_radar_jit_k8"]
        ),
        "platonic_stream_k8_vs_random_k8": mcnemar_exact(
            e2e_hit_arrays["platonic_stream_hidden_jit_k8"], e2e_hit_arrays["random_so_jit_k8"]
        ),
        "platonic_m8_ir_k8_vs_random_k8": mcnemar_exact(
            e2e_hit_arrays["platonic_m8_ir_key_jit_k8"], e2e_hit_arrays["random_so_jit_k8"]
        ),
        "platonic_m8_ir_k16_vs_random_k8": mcnemar_exact(
            e2e_hit_arrays["platonic_m8_ir_key_jit_k16"], e2e_hit_arrays["random_so_jit_k8"]
        ),
    }

    del model_b
    gc.collect()
    torch.cuda.empty_cache()

    return dict(
        model_a=model_a_id,
        model_b=model_b_id,
        vocab_a=tok_a.vocab_size,
        vocab_b=tok_b.vocab_size,
        n_anchors=len(anchor_sentences),
        anchor_sha256=anc_sha,
        n_heldout_id=len(heldout_chunks),
        heldout_sha256=ho_sha,
        n_haystacks=N_HAY,
        chunks_per_haystack=CHUNKS_PER_HAY,
        mean_haystack_tokens_a=round(float(np.mean(tok_counts_a)), 1),
        test1_heldout_chunk_id_dstar_sweep=dstar_sweep,
        test2_e2e_16k_lazy_jit_prefill=e2e_results,
        mcnemar=mcnemar_a,
        elapsed_s=round(time.time() - t_part, 1),
    )


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GATE 18: PLATONIC PORTABLE MEMORY SUITE | device={device} ===", flush=True)
    anchor_sentences, heldout_chunks, cal_passages, eval_chunks = load_disjoint_wikitext_blocks()
    print(
        f"Loaded disjoint pools: anchors={len(anchor_sentences)} heldout={len(heldout_chunks)} "
        f"cal_passages={len(cal_passages)} eval_chunks={len(eval_chunks)}",
        flush=True,
    )

    if CKPT_B_PATH.exists():
        print(f"Found existing Part B checkpoint at {CKPT_B_PATH}, loading...", flush=True)
        res_b = json.loads(CKPT_B_PATH.read_text())
    else:
        res_b = run_part_b_mla_latent_transport(device, cal_passages, eval_chunks)

    res_a = run_part_a_platonic_cross_model_radar(device, anchor_sentences, heldout_chunks, eval_chunks)

    out = dict(
        gate="gate18_platonic_portable_memory",
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        part_b_same_tokenizer_mla_latent_transport=res_b,
        part_a_cross_model_platonic_block_radar=res_a,
        total_elapsed_s=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n=== GATE 18 COMPLETE! Saved {OUT_PATH} ({out['total_elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
