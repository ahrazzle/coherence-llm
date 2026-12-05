#!/usr/bin/env python3
"""
Opus Gate 1: Streaming-Causal Fiber-Bundle KV Folding & Analytical U(1) RoPE UV-Drop
at Scale on Qwen3-8B (36 layers, 32 Q heads, 8 KV heads = 4x GQA, d_h=128).

Directly addresses every Opus adversarial audit requirement (Section 6 #6, B4, B5):
  - 50 non-overlapping WikiText-103 passages at L=2K (F=2048, S=4, W=256, T_hist=2308)
    AND 16 non-overlapping passages at L=8K (F=7936, S=4, W=256, T_hist=8196),
    64 scored continuation tokens per passage.
  - Strictly streaming-causal past-window query prior: for each folded block b=[s, e),
    prior weights use ONLY queries from [e, e + P) (P=64 <= W=256), all of which have
    already been observed before block b exits the exact sliding window W=256.
  - Full whole-cache byte accounting (S=4 exact sinks + W=256 exact window + folded atoms
    + atom log-mass metadata) alongside folded-region compression ratios.
  - Equal-byte baselines: StreamingLLM eviction, uniform subsampling, strictly-causal
    SnapKV token eviction (identical byte budget to B=32, m=4), and 4-bit KIVI-style
    per-channel K / per-token V quantization.
  - Paired bootstrap 95% CIs (2,000 resamples) across passages.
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
OUT_PATH = Path("/content/gate1_causal_fiber_fold_qwen3_8b.json")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin_at_pos(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """inv_freq: [d_h/2] float32, pos: [...] float32 -> cos, sin: [..., d_h]."""
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def load_wikitext_passages(
    tokenizer: Any, n_passages: int, seq_len: int, seed: int = 42
) -> tuple[list[torch.Tensor], str]:
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        texts = [t for t in ds["text"] if len(t.strip()) > 0]
        raw = "\n".join(texts)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        if len(ids) < n_passages * seq_len:
            ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
            raw += "\n" + "\n".join(t for t in ds_val["text"] if len(t.strip()) > 0)
            ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        if len(ids) < n_passages * seq_len:
            ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:40000]")
            raw += "\n" + "\n".join(t for t in ds_tr["text"] if len(t.strip()) > 0)
            ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    except Exception:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        raw = "\n".join(t for t in ds["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]

    total_needed = n_passages * seq_len
    assert len(ids) >= total_needed, f"Not enough tokens: {len(ids)} < {total_needed}"
    passages = [
        torch.tensor(ids[i * seq_len : (i + 1) * seq_len], dtype=torch.long)
        for i in range(n_passages)
    ]
    h = hashlib.sha256(np.array(ids[:total_needed], dtype=np.int64).tobytes()).hexdigest()[:16]
    return passages, h


def fake_quant_kivi_4bit(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    KIVI-style asymmetric/symmetric 4-bit fake-quantization on folded region [n_kv, F, d_h]:
      - K quantized per-channel (along token axis F)
      - V quantized per-token (along head_dim axis d_h)
    """
    qmax = 7.0
    kf = k.float()
    k_scale = kf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    k_q = torch.clamp(torch.round(kf / k_scale), -qmax, qmax) * k_scale

    vf = v.float()
    v_scale = vf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    v_q = torch.clamp(torch.round(vf / v_scale), -qmax, qmax) * v_scale
    return k_q.to(k.dtype), v_q.to(v.dtype)


def compute_causal_past_prior(
    q_lab: torch.Tensor,      # [n_q, T_tot, d_h]
    k_lab_fold: torch.Tensor, # [n_kv, F, d_h]
    S: int,
    F_len: int,
    B: int,
    P: int,
    scaling: float,
    n_kv: int,
    n_groups: int,
) -> torch.Tensor:
    """
    Strictly streaming-causal past-window prior of shape [n_kv, N_b, B].
    For block b covering absolute positions [S + b*B, S + (b+1)*B),
    uses ONLY queries at absolute positions [S + (b+1)*B, S + (b+1)*B + P).
    """
    N_b = F_len // B
    d_h = q_lab.shape[-1]
    # q_slice: [n_q, (N_b - 1)*B + P, d_h]
    q_slice = q_lab[:, S + B : S + F_len + P, :]
    # unfold along token dim=1 -> [n_q, N_b, d_h, P] -> [n_kv, n_groups, N_b, P, d_h]
    q_win = q_slice.unfold(dimension=1, size=P, step=B).permute(0, 1, 3, 2).contiguous()
    q_win = q_win.reshape(n_kv, n_groups, N_b, P, d_h).float()

    k_blk = k_lab_fold.reshape(n_kv, N_b, B, d_h).float()
    # scores: [n_kv, n_groups, N_b, P, B]
    scores = torch.einsum("hgnpd,hnbd->hgnpb", q_win, k_blk) * scaling
    probs = F.softmax(scores, dim=-1)
    prior = probs.mean(dim=(1, 3))  # [n_kv, N_b, B]
    return prior.clamp_min(1e-12)


def compute_warm_oracle_prior(
    q_lab: torch.Tensor,      # [n_q, T_tot, d_h]
    k_lab_fold: torch.Tensor, # [n_kv, F, d_h]
    T_hist: int,
    B: int,
    scaling: float,
    n_kv: int,
    n_groups: int,
    n_warm: int = 16,
) -> torch.Tensor:
    """Non-causal oracle upper bound (warm queries right before eval)."""
    F_len = k_lab_fold.shape[1]
    N_b = F_len // B
    d_h = q_lab.shape[-1]
    q_w = q_lab[:, T_hist - n_warm - 1 : T_hist - 1, :].reshape(n_kv, n_groups, n_warm, d_h).float()
    k_blk = k_lab_fold.reshape(n_kv, N_b, B, d_h).float()
    scores = torch.einsum("hgpd,hnbd->hgnpb", q_w, k_blk) * scaling
    probs = F.softmax(scores, dim=-1)
    return probs.mean(dim=(1, 3)).clamp_min(1e-12)


def _fold_group_monopole_batched(
    k_c: torch.Tensor,       # [M, G, d_h] float32
    k_l: torch.Tensor,       # [M, G, d_h] float32
    v: torch.Tensor,         # [M, G, d_h] float32
    pos: torch.Tensor,       # [M, G] float32
    w: torch.Tensor,         # [M, G] float32 (normalized to sum=1)
    inv_freq: torch.Tensor,  # [d_h/2] float32
    uvir_mode: str,
    phi_c: float = math.pi / 2.0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Batched monopole reduction for M groups of size G. Returns k_rep [M, d_h], v_rep [M, d_h], n_active_dims."""
    d_h = k_c.shape[-1]
    v_rep = (w.unsqueeze(-1) * v).sum(dim=1)

    if uvir_mode == "lab":
        k_rep = (w.unsqueeze(-1) * k_l).sum(dim=1)
        return k_rep, v_rep, d_h

    pos_rep = (w * pos).sum(dim=1)  # [M]
    k_c_bar = (w.unsqueeze(-1) * k_c).sum(dim=1)  # [M, d_h]
    cos_r, sin_r = rope_cos_sin_at_pos(inv_freq, pos_rep)
    k_content_roped = apply_rope(k_c_bar, cos_r, sin_r)

    if uvir_mode == "content":
        return k_content_roped, v_rep, d_h

    # Phase span across group
    span = (pos.amax(dim=1) - pos.amin(dim=1)).mean().item()
    is_ir = (inv_freq * span) < phi_c  # [d_h/2]
    ir_mask = torch.cat([is_ir, is_ir], dim=0)  # [d_h]
    n_ir_dims = int(ir_mask.sum().item())

    if uvir_mode == "uvir_hybrid":
        k_l_bar = (w.unsqueeze(-1) * k_l).sum(dim=1)
        k_rep = torch.where(ir_mask.unsqueeze(0), k_content_roped, k_l_bar)
        return k_rep, v_rep, d_h

    if uvir_mode == "uvir_drop":
        k_rep = torch.where(ir_mask.unsqueeze(0), k_content_roped, torch.zeros_like(k_content_roped))
        return k_rep, v_rep, n_ir_dims

    raise ValueError(f"Unknown uvir_mode: {uvir_mode}")


def fold_batched_gpu(
    k_c: torch.Tensor,      # [n_kv, F, d_h]
    k_l: torch.Tensor,      # [n_kv, F, d_h]
    v: torch.Tensor,        # [n_kv, F, d_h]
    pos_fold: torch.Tensor, # [F] float32 on GPU
    inv_freq: torch.Tensor, # [d_h/2] float32 on GPU
    B: int,
    m_atoms: int,
    split_mode: str,        # "monopole" | "k_only" | "joint_kv" | "snapkv_evict" | "uniform_sub"
    uvir_mode: str,         # "content" | "lab" | "uvir_hybrid" | "uvir_drop"
    prior_w: torch.Tensor | None,  # [n_kv, N_b, B] or None
    phi_c: float = math.pi / 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Fully vectorized GPU folding across all KV heads and blocks.
    Returns (k_atoms [n_kv, N_a, d_h], v_atoms [n_kv, N_a, d_h], log_masses [n_kv, N_a], n_active_k_dims).
    """
    n_kv, F_len, d_h = k_c.shape
    N_b = F_len // B
    M = n_kv * N_b

    kc_b = k_c.float().reshape(M, B, d_h)
    kl_b = k_l.float().reshape(M, B, d_h)
    v_b = v.float().reshape(M, B, d_h)
    pos_b = pos_fold.reshape(1, N_b, B).expand(n_kv, N_b, B).reshape(M, B)

    if prior_w is None:
        w_b = torch.full((M, B), 1.0 / B, device=k_c.device, dtype=torch.float32)
    else:
        w_b = prior_w.reshape(M, B).float().clamp_min(1e-12)
        w_b = w_b / w_b.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    if split_mode == "uniform_sub":
        step = B // m_atoms
        idx = torch.arange(0, B, step, device=k_c.device)[:m_atoms]
        ka = kl_b[:, idx, :].reshape(n_kv, N_b * m_atoms, d_h)
        va = v_b[:, idx, :].reshape(n_kv, N_b * m_atoms, d_h)
        lm = torch.zeros((n_kv, N_b * m_atoms), device=k_c.device, dtype=torch.float32)
        return ka.to(k_c.dtype), va.to(v.dtype), lm, d_h

    if split_mode == "snapkv_evict":
        assert prior_w is not None
        idx = torch.topk(w_b, k=m_atoms, dim=-1).indices  # [M, m]
        idx_e = idx.unsqueeze(-1).expand(-1, -1, d_h)
        ka = torch.gather(kl_b, 1, idx_e).reshape(n_kv, N_b * m_atoms, d_h)
        va = torch.gather(v_b, 1, idx_e).reshape(n_kv, N_b * m_atoms, d_h)
        lm = torch.zeros((n_kv, N_b * m_atoms), device=k_c.device, dtype=torch.float32)
        return ka.to(k_c.dtype), va.to(v.dtype), lm, d_h

    if m_atoms == 1 or split_mode == "monopole":
        kr, vr, nd = _fold_group_monopole_batched(kc_b, kl_b, v_b, pos_b, w_b, inv_freq, uvir_mode, phi_c)
        ka = kr.reshape(n_kv, N_b, d_h)
        va = vr.reshape(n_kv, N_b, d_h)
        lm = torch.full((n_kv, N_b), math.log(float(B)), device=k_c.device, dtype=torch.float32)
        return ka.to(k_c.dtype), va.to(v.dtype), lm, nd

    # Recursive binary fiber-bundle quadrature split (power of 2 atoms) via exact batched Gram eigh
    n_splits = int(round(math.log2(m_atoms)))
    cur_kc, cur_kl, cur_v, cur_pos, cur_w = kc_b, kl_b, v_b, pos_b, w_b
    cur_G = B
    for _ in range(n_splits):
        # Normalize weights inside each active group [M_cur, cur_G]
        wg = cur_w / cur_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        k_bar = (wg.unsqueeze(-1) * cur_kl).sum(dim=1, keepdim=True)
        dk = cur_kl - k_bar
        sw = wg.sqrt().unsqueeze(-1)
        if split_mode == "k_only":
            feat = dk * sw
        elif split_mode == "joint_kv":
            v_bar = (wg.unsqueeze(-1) * cur_v).sum(dim=1, keepdim=True)
            dv = cur_v - v_bar
            kn = dk.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            vn = dv.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            feat = torch.cat([dk, (kn / vn) * dv], dim=-1) * sw
        else:
            raise ValueError(f"Unknown split_mode: {split_mode}")

        # Exact leading left singular vector via symmetric Gram matrix [M_cur, cur_G, cur_G]
        gram = torch.bmm(feat, feat.transpose(1, 2))
        _, evecs = torch.linalg.eigh(gram)
        proj = evecs[:, :, -1]  # [M_cur, cur_G]
        # Deterministic sign canonicalization
        sign = torch.where(proj[:, 0:1] >= 0, 1.0, -1.0)
        proj = proj * sign

        order = torch.argsort(proj, dim=-1)  # [M_cur, cur_G]
        half = cur_G // 2
        idx_e = order.unsqueeze(-1).expand(-1, -1, d_h)

        s_kc = torch.gather(cur_kc, 1, idx_e)
        s_kl = torch.gather(cur_kl, 1, idx_e)
        s_v = torch.gather(cur_v, 1, idx_e)
        s_pos = torch.gather(cur_pos, 1, order)
        s_w = torch.gather(cur_w, 1, order)

        # Reshape into 2*M_cur groups of size half
        cur_kc = torch.cat([s_kc[:, :half], s_kc[:, half : 2 * half]], dim=1).reshape(-1, half, d_h)
        cur_kl = torch.cat([s_kl[:, :half], s_kl[:, half : 2 * half]], dim=1).reshape(-1, half, d_h)
        cur_v = torch.cat([s_v[:, :half], s_v[:, half : 2 * half]], dim=1).reshape(-1, half, d_h)
        cur_pos = torch.cat([s_pos[:, :half], s_pos[:, half : 2 * half]], dim=1).reshape(-1, half)
        cur_w = torch.cat([s_w[:, :half], s_w[:, half : 2 * half]], dim=1).reshape(-1, half)
        cur_G = half

    wg = cur_w / cur_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    kr, vr, nd = _fold_group_monopole_batched(cur_kc, cur_kl, cur_v, cur_pos, wg, inv_freq, uvir_mode, phi_c)
    ka = kr.reshape(n_kv, N_b * m_atoms, d_h)
    va = vr.reshape(n_kv, N_b * m_atoms, d_h)
    lm = torch.full((n_kv, N_b * m_atoms), math.log(float(cur_G)), device=k_c.device, dtype=torch.float32)
    return ka.to(k_c.dtype), va.to(v.dtype), lm, nd


def whole_cache_bytes_stats(
    S: int, F_len: int, W: int, d_h: int, arm_cfg: dict[str, Any], active_k_dims: int
) -> dict[str, float]:
    """
    Exact per-layer per-KV-head byte accounting for the WHOLE cache (sinks + folded + window).
    Native BF16 = 2 bytes/element for both K and V.
    """
    T_hist = S + F_len + W
    native_bytes_per_tok = 2 * d_h * 2  # K(d_h) + V(d_h) in BF16
    native_whole = T_hist * native_bytes_per_tok
    native_folded = F_len * native_bytes_per_tok
    exact_sw = (S + W) * native_bytes_per_tok

    kind = arm_cfg["kind"]
    if kind == "exact":
        folded_bytes = native_folded
    elif kind == "streaming_evict":
        folded_bytes = 0
    elif kind == "kivi_4bit":
        # 4-bit K + 4-bit V = 0.5 bytes/elem + BF16 scales (d_h scales for K + F scales for V)
        folded_bytes = F_len * d_h * 1 + (d_h + F_len) * 2
    elif kind in ("uniform_sub", "snapkv_evict"):
        n_atoms = (F_len // arm_cfg["B"]) * arm_cfg["m"]
        folded_bytes = n_atoms * native_bytes_per_tok  # exact BF16 K+V, zero mass metadata
    elif kind == "fold":
        n_atoms = (F_len // arm_cfg["B"]) * arm_cfg["m"]
        # active_k_dims BF16 K + d_h BF16 V + 2 bytes BF16 log_mass per atom
        bytes_per_atom = (active_k_dims + d_h) * 2 + 2
        folded_bytes = n_atoms * bytes_per_atom
    else:
        raise ValueError(kind)

    whole_bytes = exact_sw + folded_bytes
    return dict(
        native_whole_bytes=float(native_whole),
        arm_whole_bytes=float(whole_bytes),
        whole_cache_compression_x=round(native_whole / max(whole_bytes, 1.0), 3),
        folded_region_compression_x=round(native_folded / max(folded_bytes, 1.0), 3) if folded_bytes > 0 else float("inf"),
        active_k_dims=int(active_k_dims),
    )


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def eval_regime(
    model: Any,
    passages: list[torch.Tensor],
    inv_freq_gpu: torch.Tensor,
    S: int,
    F_len: int,
    W: int,
    T_eval: int,
    arms: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    T_hist = S + F_len + W
    cfg = model.config
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    # First compute exact full-KV logits for all passages
    exact_data = []
    t_exact = time.time()
    for p_idx, tok in enumerate(passages):
        inp = tok.unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
        targets = tok[T_hist : T_hist + T_eval].cpu()
        nll = float(F.cross_entropy(logits, targets).item())
        exact_data.append(
            dict(
                logits=logits,
                probs=F.softmax(logits, dim=-1),
                log_probs=F.log_softmax(logits, dim=-1),
                top1=logits.argmax(dim=-1),
                targets=targets,
                nll=nll,
            )
        )
    exact_nlls = np.array([d["nll"] for d in exact_data])
    print(
        f"  [T_hist={T_hist}, n={len(passages)}] Exact baseline: mean NLL={exact_nlls.mean():.4f} "
        f"(PPL={math.exp(exact_nlls.mean()):.2f}) in {time.time()-t_exact:.1f}s",
        flush=True,
    )

    arm_results: dict[str, Any] = {}
    per_passage_dnll: dict[str, np.ndarray] = {}

    for arm in arms:
        name = arm["name"]
        t_a = time.time()
        dnlls, kls, top1s = [], [], []
        active_k_dims_recorded = d_h

        def make_fwd(a_cfg: dict[str, Any]):
            def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                nonlocal active_k_dims_recorded
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                q_lab, k_lab = modeling_qwen3.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

                T_tot = q_lab.shape[2]
                # Exact prefix [0 : T_hist - 1]
                k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
                v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
                out_prefix = F.scaled_dot_product_attention(
                    q_lab[:, :, : T_hist - 1, :],
                    k_exp[:, :, : T_hist - 1, :],
                    v_exp[:, :, : T_hist - 1, :],
                    is_causal=True,
                )

                # Decode region queries [T_hist - 1 : T_tot] (length T_eval)
                q_dec = q_lab[:, :, T_hist - 1 :, :]  # [1, n_q, T_eval, d_h]
                L_dec = q_dec.shape[2]

                # Sinks [0 : S] and recent exact window + decode tokens [S + F_len : T_tot]
                k_sink = k_lab[:, :, :S, :]
                v_sink = v_raw[:, :, :S, :]
                k_win = k_lab[:, :, S + F_len :, :]
                v_win = v_raw[:, :, S + F_len :, :]

                kind = a_cfg["kind"]
                if kind == "exact":
                    k_f = k_lab[:, :, S : S + F_len, :]
                    v_f = v_raw[:, :, S : S + F_len, :]
                    lm_f = None
                    active_k_dims_recorded = d_h
                elif kind == "streaming_evict":
                    k_f = k_lab[:, :, :0, :]
                    v_f = v_raw[:, :, :0, :]
                    lm_f = None
                    active_k_dims_recorded = 0
                elif kind == "kivi_4bit":
                    kq, vq = fake_quant_kivi_4bit(k_lab[0, :, S : S + F_len], v_raw[0, :, S : S + F_len])
                    k_f = kq.unsqueeze(0)
                    v_f = vq.unsqueeze(0)
                    lm_f = None
                    active_k_dims_recorded = d_h
                else:
                    B_loc = a_cfg["B"]
                    m_loc = a_cfg["m"]
                    prior_mode = a_cfg.get("prior", "none")
                    pw = None
                    if prior_mode == "causal_past":
                        pw = compute_causal_past_prior(
                            q_lab[0], k_lab[0, :, S : S + F_len],
                            S=S, F_len=F_len, B=B_loc, P=64,
                            scaling=self.scaling, n_kv=n_kv, n_groups=n_groups,
                        )
                    elif prior_mode == "warm_oracle":
                        pw = compute_warm_oracle_prior(
                            q_lab[0], k_lab[0, :, S : S + F_len],
                            T_hist=T_hist, B=B_loc,
                            scaling=self.scaling, n_kv=n_kv, n_groups=n_groups, n_warm=16,
                        )
                    ka, va, lm, nd = fold_batched_gpu(
                        k_pre[0, :, S : S + F_len],
                        k_lab[0, :, S : S + F_len],
                        v_raw[0, :, S : S + F_len],
                        pos_fold=pos_fold,
                        inv_freq=inv_freq_gpu,
                        B=B_loc,
                        m_atoms=m_loc,
                        split_mode=a_cfg["split"],
                        uvir_mode=a_cfg.get("uvir", "lab"),
                        prior_w=pw,
                    )
                    k_f = ka.unsqueeze(0)
                    v_f = va.unsqueeze(0)
                    lm_f = lm  # [n_kv, N_a]
                    active_k_dims_recorded = nd

                # Assemble full compressed KV for decode queries: [sink | folded | window+dec]
                k_cat = torch.cat([k_sink, k_f, k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
                v_cat = torch.cat([v_sink, v_f, v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
                L_k = k_cat.shape[2]
                N_f = k_f.shape[2]

                # Additive bias mask: [1, n_q, L_dec, L_k]
                attn_bias = torch.zeros((1, n_q, L_dec, L_k), device=q_dec.device, dtype=torch.float32)
                if lm_f is not None and N_f > 0:
                    lm_exp = lm_f.repeat_interleave(self.num_key_value_groups, dim=0)  # [n_q, N_f]
                    attn_bias[0, :, :, S : S + N_f] = lm_exp.unsqueeze(1)

                # Causal mask inside the decode tail (last L_dec keys correspond to positions T_hist-1..T_tot-1)
                # Window keys before T_hist-1 have length W - 1 (since pos T_hist-1 is the first decode query)
                # Wait: pos S+F_len .. T_tot-1 has length W + T_eval; pos T_hist-1 is at offset (W - 1) inside k_win!
                dec_start_in_k = S + N_f + (W - 1)
                tri = torch.triu(
                    torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device, dtype=torch.float32),
                    diagonal=1,
                )
                attn_bias[0, :, :, dec_start_in_k : dec_start_in_k + L_dec] = tri

                # Exact attention in float32 logits -> bf16 values
                scores = torch.matmul(q_dec.float(), k_cat.float().transpose(-2, -1)) * self.scaling
                scores = scores + attn_bias
                probs = F.softmax(scores, dim=-1).to(v_cat.dtype)
                out_dec = torch.matmul(probs, v_cat)

                out_all = torch.cat([out_prefix, out_dec], dim=2)
                out_all = out_all.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return self.o_proj(out_all), None

            return fwd

        with patch.object(modeling_qwen3.Qwen3Attention, "forward", make_fwd(arm)):
            for p_idx, tok in enumerate(passages):
                inp = tok.unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
                ed = exact_data[p_idx]
                nll = float(F.cross_entropy(logits, ed["targets"]).item())
                dnll = nll - ed["nll"]
                log_p = F.log_softmax(logits, dim=-1)
                kl = float((ed["probs"] * (ed["log_probs"] - log_p)).sum(dim=-1).mean().item())
                t1 = float((logits.argmax(dim=-1) == ed["top1"]).float().mean().item())
                if arm["kind"] == "exact" and p_idx == 0:
                    max_err = float((logits - ed["logits"]).abs().max().item())
                    mean_err = float((logits - ed["logits"]).abs().mean().item())
                    print(
                        f"    [SANITY CHECK] patched exact: max|Δlogit|={max_err:.4f}, mean|Δlogit|={mean_err:.4f}, "
                        f"ΔNLL={dnll:+.6f}, KL={kl:.6f}, top1={100*t1:.1f}%",
                        flush=True,
                    )
                    assert abs(dnll) < 0.02 and kl < 0.01, f"Patched attention mismatch: ΔNLL={dnll}, KL={kl}"
                dnlls.append(dnll)
                kls.append(kl)
                top1s.append(t1)

        dn_arr = np.array(dnlls)
        kl_arr = np.array(kls)
        t1_arr = np.array(top1s)
        per_passage_dnll[name] = dn_arr

        dn_m, dn_lo, dn_hi = bootstrap_ci(dn_arr)
        kl_m, kl_lo, kl_hi = bootstrap_ci(kl_arr)
        t1_m, t1_lo, t1_hi = bootstrap_ci(t1_arr)
        b_stats = whole_cache_bytes_stats(S, F_len, W, d_h, arm, active_k_dims_recorded)

        arm_results[name] = dict(
            **b_stats,
            delta_nll_mean=round(dn_m, 5),
            delta_nll_ci95=[round(dn_lo, 5), round(dn_hi, 5)],
            delta_nll_median=round(float(np.median(dn_arr)), 5),
            kl_mean=round(kl_m, 5),
            kl_ci95=[round(kl_lo, 5), round(kl_hi, 5)],
            top1_agree=round(t1_m, 4),
            top1_ci95=[round(t1_lo, 4), round(t1_hi, 4)],
            elapsed_sec=round(time.time() - t_a, 1),
        )
        print(
            f"    {name:34s} | whole={b_stats['whole_cache_compression_x']:5.2f}x "
            f"(fold={b_stats['folded_region_compression_x']:5.1f}x) | "
            f"ΔNLL={dn_m:+.4f} [{dn_lo:+.4f},{dn_hi:+.4f}] | KL={kl_m:.4f} | top1={100*t1_m:5.1f}% ({time.time()-t_a:.1f}s)",
            flush=True,
        )

    # Paired comparisons (bootstrap 95% CIs on per-passage differences)
    paired_tests = {}
    pairs = [
        ("gqa_joint_kv_B32_m4_causal", "snapkv_causal_evict_m4"),
        ("gqa_joint_kv_B32_m4_causal", "uniform_subsample_m4"),
        ("gqa_joint_kv_B32_m4_causal", "gqa_k_only_B32_m4_causal"),
        ("gqa_joint_kv_B32_m4_causal", "gqa_joint_kv_B32_m4_uniform"),
        ("gqa_joint_kv_B32_m4_uvir_drop_causal", "gqa_joint_kv_B32_m4_causal"),
        ("gqa_joint_kv_B32_m4_causal", "gqa_joint_kv_B32_m4_warm_oracle"),
        ("uvir_drop_B32_m1", "content_B32_m1"),
        ("uvir_drop_B32_m1", "streaming_llm_evict"),
        ("gqa_joint_kv_B32_m4_causal", "streaming_llm_evict"),
    ]
    for a, b in pairs:
        if a in per_passage_dnll and b in per_passage_dnll:
            diff = per_passage_dnll[a] - per_passage_dnll[b]  # negative = a beats b
            m, lo, hi = bootstrap_ci(diff)
            win_rate = float((diff < 0).mean())
            paired_tests[f"{a}__minus__{b}"] = dict(
                diff_mean=round(m, 5),
                diff_ci95=[round(lo, 5), round(hi, 5)],
                a_wins_rate=round(win_rate, 3),
            )

    return dict(
        T_hist=T_hist,
        S=S,
        F_len=F_len,
        W=W,
        T_eval=T_eval,
        n_passages=len(passages),
        total_scored_tokens=len(passages) * T_eval,
        exact_mean_nll=round(float(exact_nlls.mean()), 5),
        arms=arm_results,
        paired_bootstrap_tests=paired_tests,
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"=== OPUS GATE 1: Qwen3-8B Causal Fiber-Bundle KV Fold ({gpu_name}, {vram_gb:.1f} GiB) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    inv_freq_gpu = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    arms = [
        dict(name="exact_patch_check", kind="exact"),
        dict(name="streaming_llm_evict", kind="streaming_evict"),
        dict(name="int4_kivi_approx", kind="kivi_4bit"),
        dict(name="uniform_subsample_m4", kind="uniform_sub", B=32, m=4, split="uniform_sub"),
        dict(name="snapkv_causal_evict_m4", kind="snapkv_evict", B=32, m=4, split="snapkv_evict", prior="causal_past"),
        dict(name="content_B32_m1", kind="fold", B=32, m=1, split="monopole", uvir="content", prior="none"),
        dict(name="uvir_hybrid_B32_m1", kind="fold", B=32, m=1, split="monopole", uvir="uvir_hybrid", prior="none"),
        dict(name="uvir_drop_B32_m1", kind="fold", B=32, m=1, split="monopole", uvir="uvir_drop", prior="none"),
        dict(name="uvir_drop_B128_m1", kind="fold", B=128, m=1, split="monopole", uvir="uvir_drop", prior="none"),
        dict(name="gqa_joint_kv_B32_m4_uniform", kind="fold", B=32, m=4, split="joint_kv", uvir="uvir_hybrid", prior="none"),
        dict(name="gqa_k_only_B32_m4_causal", kind="fold", B=32, m=4, split="k_only", uvir="lab", prior="causal_past"),
        dict(name="gqa_joint_kv_B32_m4_causal", kind="fold", B=32, m=4, split="joint_kv", uvir="uvir_hybrid", prior="causal_past"),
        dict(name="gqa_joint_kv_B32_m4_uvir_drop_causal", kind="fold", B=32, m=4, split="joint_kv", uvir="uvir_drop", prior="causal_past"),
        dict(name="gqa_joint_kv_B32_m4_warm_oracle", kind="fold", B=32, m=4, split="joint_kv", uvir="uvir_hybrid", prior="warm_oracle"),
    ]

    # Regime 1: 50 passages at L=2K (T_hist=2308: S=4, F=2048, W=256, T_eval=64)
    print("\n--- Regime 1: 50 Passages @ L=2K (T_hist=2308, F=2048, 3200 scored tokens) ---", flush=True)
    p2k, h2k = load_wikitext_passages(tokenizer, n_passages=50, seq_len=2308 + 64)
    res_2k = eval_regime(model, p2k, inv_freq_gpu, S=4, F_len=2048, W=256, T_eval=64, arms=arms, device=device)
    res_2k["passages_sha256"] = h2k

    # Regime 2: 16 passages at L=8K (T_hist=8196: S=4, F=7936, W=256, T_eval=64)
    torch.cuda.empty_cache()
    print("\n--- Regime 2: 16 Passages @ L=8K (T_hist=8196, F=7936, 1024 scored tokens) ---", flush=True)
    p8k, h8k = load_wikitext_passages(tokenizer, n_passages=16, seq_len=8196 + 64)
    arms_8k = [a for a in arms if a["name"] != "exact_patch_check"]
    res_8k = eval_regime(model, p8k, inv_freq_gpu, S=4, F_len=7936, W=256, T_eval=64, arms=arms_8k, device=device)
    res_8k["passages_sha256"] = h8k

    out = dict(
        model_id=MODEL_ID,
        gpu=gpu_name,
        vram_gib=round(vram_gb, 2),
        elapsed_sec=round(time.time() - t0, 1),
        regime_2k_50passages=res_2k,
        regime_8k_16passages=res_8k,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 1 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
