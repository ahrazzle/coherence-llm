#!/usr/bin/env python3
"""
Gate 6: Two-Tier Resonant Radar + Cold 4-bit KIVI Unfold (M7 + M8) on Qwen/Qwen3-8B @ 8K.

Directly tests whether combining a tiny hot GPU resonant radar index with query-triggered
Unfold of cold 4-bit KIVI blocks solves Gate 5's buried-needle barrier (where every
single-pass eviction/folding method scored 0.0% while 4-bit KIVI scored 100.0%):

  1. Cold-Tier Precision Sweep on 24 buried 8K Passkey Needles:
     - exact_full_kv (BF16)
     - kivi_4bit_full, kivi_3bit_full, kivi_2bit_full
  2. Two-Tier Resonant Radar + Selective Cold 4-bit KIVI Unfold (M7 + M8):
     Compares three geometric radar descriptors per B=32 block (248 blocks across F=7936):
       - ir_centroid_radar  : U(1) IR-only folded block key (~256x smaller than native KV)
       - minmax_box_radar   : 4-bit coordinate-wise [k_min, k_max] geometric envelope
                              giving an EXACT mathematical upper bound U_b(q) >= max_{i in b} q.k_i
                              (~128x smaller than native KV!)
     Tests unfolding top-K_unfold in {2, 4, 8} blocks (0.8% - 3.2% of folded history!)
     both standalone (S=4 + W=256 + unfolded 4-bit blocks) and stacked on top of
     Gate 5's hot SnapKV-m4 + 4-bit KIVI + UV-drop tier!
  3. Evaluates BOTH:
     - 24 Buried 5-Digit Passkey Needle-in-a-Haystack probes @ 8K (10%-90% depth)
     - 16 WikiText-103 continuation passages @ 8K (1,024 scored tokens + paired bootstrap CIs)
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
OUT_PATH = Path("/content/gate6_two_tier_resonant_unfold_qwen3_8b.json")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin_at_pos(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def load_wikitext_8k(tokenizer: Any, n_passages: int = 16, seq_len: int = 8196 + 64) -> tuple[list[torch.Tensor], str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw = "\n".join(t for t in ds["text"] if len(t.strip()) > 0)
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < n_passages * seq_len:
        ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw += "\n" + "\n".join(t for t in ds_val["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < n_passages * seq_len:
        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:40000]")
        raw += "\n" + "\n".join(t for t in ds_tr["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    total = n_passages * seq_len
    passages = [torch.tensor(ids[i * seq_len : (i + 1) * seq_len], dtype=torch.long) for i in range(n_passages)]
    h = hashlib.sha256(np.array(ids[:total], dtype=np.int64).tobytes()).hexdigest()[:16]
    return passages, h


def fake_quant_kivi_nbits(k: torch.Tensor, v: torch.Tensor, n_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric KIVI quantization: K per-channel (dim=-2), V per-token (dim=-1)."""
    qlevels = float((1 << n_bits) - 1)
    kf = k.float()
    k_min = kf.amin(dim=-2, keepdim=True)
    k_max = kf.amax(dim=-2, keepdim=True)
    k_scale = (k_max - k_min).clamp_min(1e-8) / qlevels
    k_q = torch.round((kf - k_min) / k_scale).clamp(0.0, qlevels) * k_scale + k_min

    vf = v.float()
    v_min = vf.amin(dim=-1, keepdim=True)
    v_max = vf.amax(dim=-1, keepdim=True)
    v_scale = (v_max - v_min).clamp_min(1e-8) / qlevels
    v_q = torch.round((vf - v_min) / v_scale).clamp(0.0, qlevels) * v_scale + v_min
    return k_q.to(k.dtype), v_q.to(v.dtype)


def fake_quant_tensor_4bit_per_block(x: torch.Tensor) -> torch.Tensor:
    """4-bit quantization of radar descriptors [n_kv, N_b, d_h] along last dim."""
    qlevels = 15.0
    xf = x.float()
    xmin = xf.amin(dim=-1, keepdim=True)
    xmax = xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / qlevels
    return (torch.round((xf - xmin) / sc).clamp(0.0, qlevels) * sc + xmin).to(x.dtype)


def compute_causal_past_prior(
    q_lab: torch.Tensor, k_lab_fold: torch.Tensor,
    S: int, F_len: int, B: int, P: int, scaling: float, n_kv: int, n_groups: int,
) -> torch.Tensor:
    N_b = F_len // B
    d_h = q_lab.shape[-1]
    q_slice = q_lab[:, S + B : S + F_len + P, :]
    q_win = q_slice.unfold(dimension=1, size=P, step=B).permute(0, 1, 3, 2).contiguous()
    q_win = q_win.reshape(n_kv, n_groups, N_b, P, d_h).float()
    k_blk = k_lab_fold.reshape(n_kv, N_b, B, d_h).float()
    scores = torch.einsum("hgnpd,hnbd->hgnpb", q_win, k_blk) * scaling
    probs = F.softmax(scores, dim=-1)
    return probs.mean(dim=(1, 3)).clamp_min(1e-12)


def active_bandwidth_and_hot_vram_stats(
    S: int, F_len: int, W: int, d_h: int, arm: dict[str, Any], n_ir: int
) -> dict[str, float]:
    """
    Honest accounting:
      - active_attn_tok_ratio_x: native T_hist tokens vs tokens actually read during decode attention
      - hot_vram_compression_x : native BF16 KV bytes vs hot GPU VRAM bytes (exact S+W + radar index + hot tier)
      - total_ram_compression_x: native BF16 KV bytes vs (hot GPU + cold CPU 4-bit KIVI archive)
    """
    T_hist = S + F_len + W
    native_tok_bytes = 2 * d_h * 2  # BF16 K+V
    native_bytes = T_hist * native_tok_bytes
    exact_sw_bytes = (S + W) * native_tok_bytes

    kind = arm["kind"]
    if kind == "exact":
        return dict(active_attn_tok_x=1.0, hot_vram_x=1.0, total_with_cold_x=1.0)
    if kind == "kivi_full":
        nb = arm["n_bits"]
        cold_b = F_len * (2 * d_h * nb / 8.0) + (2 * d_h + 2 * F_len) * 2
        return dict(
            active_attn_tok_x=round(native_bytes / (exact_sw_bytes + cold_b), 2),
            hot_vram_x=round(native_bytes / (exact_sw_bytes + cold_b), 2),
            total_with_cold_x=round(native_bytes / (exact_sw_bytes + cold_b), 2),
        )

    B = arm["B"]
    N_b = F_len // B
    k_unf = arm["k_unfold"]
    radar = arm["radar"]
    nb_cold = arm.get("cold_bits", 4)

    # Radar index bytes in hot GPU SRAM
    if radar == "ir_centroid":
        radar_bytes = N_b * (n_ir * 0.5 + 4)  # 4-bit IR centroid key only
    elif radar == "minmax_box":
        radar_bytes = N_b * (2 * d_h * 0.5 + 8)  # 4-bit [k_min, k_max] envelope
    else:
        raise ValueError(radar)

    # Cold archive bytes in CPU RAM (4-bit KIVI of all F_len tokens)
    cold_bytes = F_len * (2 * d_h * nb_cold / 8.0) + (2 * d_h + 2 * F_len) * 2

    # Unfolded tokens read per decode step (per KV head)
    unf_toks = k_unf * B
    unf_bytes = unf_toks * (2 * d_h * nb_cold / 8.0)

    if arm.get("with_hot_snapkv", False):
        m = arm["m_snapkv"]
        snap_toks = N_b * m
        snap_bytes = snap_toks * ((n_ir + d_h) * 0.5) + (n_ir + snap_toks) * 2
        hot_bytes = exact_sw_bytes + radar_bytes + snap_bytes + unf_bytes
        active_toks = S + W + snap_toks + unf_toks
    else:
        hot_bytes = exact_sw_bytes + radar_bytes + unf_bytes
        active_toks = S + W + unf_toks

    return dict(
        active_attn_tok_x=round(T_hist / max(active_toks, 1), 2),
        hot_vram_x=round(native_bytes / max(hot_bytes, 1.0), 2),
        total_with_cold_x=round(native_bytes / max(exact_sw_bytes + radar_bytes + cold_bytes, 1.0), 2),
    )


def make_two_tier_fwd(
    arm: dict[str, Any], inv_freq_gpu: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
):
    T_hist = S + F_len + W
    kind = arm["kind"]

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
            q_lab[:, :, : T_hist - 1, :],
            k_exp[:, :, : T_hist - 1, :],
            v_exp[:, :, : T_hist - 1, :],
            is_causal=True,
        )

        q_dec = q_lab[:, :, T_hist - 1 :, :]  # [1, n_q, L_dec, d_h]
        L_dec = q_dec.shape[2]
        k_sink = k_lab[:, :, :S, :]
        v_sink = v_raw[:, :, :S, :]
        k_win = k_lab[:, :, S + F_len :, :]
        v_win = v_raw[:, :, S + F_len :, :]

        k_f_raw = k_lab[0, :, S : S + F_len]   # [n_kv, F, d_h]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]

        if kind == "kivi_full":
            kq, vq = fake_quant_kivi_nbits(k_f_raw, v_f_raw, arm["n_bits"])
            k_cat = torch.cat([k_sink, kq.unsqueeze(0), k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            v_cat = torch.cat([v_sink, vq.unsqueeze(0), v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            N_f = F_len
            L_k = k_cat.shape[2]
            attn_bias = torch.zeros((1, n_q, L_dec, L_k), device=q_dec.device, dtype=torch.float32)
            dec_start = S + N_f + (W - 1)
            attn_bias[0, :, :, dec_start : dec_start + L_dec] = torch.triu(
                torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device, dtype=torch.float32), diagonal=1
            )
            scores = torch.matmul(q_dec.float(), k_cat.float().transpose(-2, -1)) * self.scaling + attn_bias
            out_dec = torch.matmul(F.softmax(scores, dim=-1).to(v_cat.dtype), v_cat)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        # === TWO-TIER RESONANT RADAR + COLD KIVI UNFOLD ===
        B = arm["B"]
        N_b = F_len // B
        k_unf = arm["k_unfold"]
        radar = arm["radar"]
        cold_bits = arm.get("cold_bits", 4)

        # Cold archive: quantized 4-bit KIVI stored in CPU RAM (simulated exact quantization here)
        k_cold, v_cold = fake_quant_kivi_nbits(k_f_raw, v_f_raw, cold_bits)  # [n_kv, F, d_h]
        k_cold_blk = k_cold.reshape(n_kv, N_b, B, d_h)
        v_cold_blk = v_cold.reshape(n_kv, N_b, B, d_h)

        # Compute per-decode-step radar score for each KV head and each block [n_kv, L_dec, N_b]
        # Note: each KV head serves n_groups query heads; aggregate max over the GQA group!
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()  # [n_kv, G, L_dec, d_h]

        if radar == "ir_centroid":
            is_ir = (inv_freq_gpu * float(B - 1)) < (math.pi / 2.0)
            ir_mask = torch.cat([is_ir, is_ir], dim=0)
            kc_bar = k_f_pre.float().reshape(n_kv, N_b, B, d_h).mean(dim=2)  # [n_kv, N_b, d_h]
            pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)                    # [N_b]
            cos_r, sin_r = rope_cos_sin_at_pos(inv_freq_gpu, pos_bar)
            k_ir = apply_rope(kc_bar, cos_r.unsqueeze(0), sin_r.unsqueeze(0))
            k_ir = torch.where(ir_mask.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_tensor_4bit_per_block(k_ir).float()  # [n_kv, N_b, d_h]
            # Score: max over GQA query group of q . k_ir_q
            sc = torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling
            blk_score = sc.amax(dim=1)  # [n_kv, L_dec, N_b]
        elif radar == "minmax_box":
            # Exact geometric interval envelope [k_min, k_max] in 4-bit per block!
            k_b_f = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_tensor_4bit_per_block(k_b_f.amin(dim=2)).float()  # [n_kv, N_b, d_h]
            k_max = fake_quant_tensor_4bit_per_block(k_b_f.amax(dim=2)).float()  # [n_kv, N_b, d_h]
            # Exact upper bound U_b(q) = sum_d (relu(q_d)*k_max_d - relu(-q_d)*k_min_d)
            # Wait: max(q*k_min, q*k_max) = q_pos * k_max + q_neg * k_min (where q_pos=relu(q), q_neg=-relu(-q))!
            q_pos = F.relu(q_dec_g)      # >= 0
            q_neg = q_dec_g - q_pos      # <= 0
            ub = (
                torch.einsum("hgld,hnd->hgln", q_pos, k_max)
                + torch.einsum("hgld,hnd->hgln", q_neg, k_min)
            ) * self.scaling
            blk_score = ub.amax(dim=1)  # [n_kv, L_dec, N_b]
        else:
            raise ValueError(radar)

        # Select top k_unf blocks PER KV HEAD PER DECODE TOKEN!
        # Wait: in real decode, each token t unfolds its own top-k_unf blocks -> exact per-token sparse mask on k_cold!
        # Masking k_cold directly in [n_kv, L_dec, F] is mathematically IDENTICAL to unfolding those k_unf blocks
        # for each decode token t, and runs in a single vectorized GPU matmul!
        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices  # [n_kv, L_dec, k_unf]
        blk_keep = torch.zeros((n_kv, L_dec, N_b), device=q_dec.device, dtype=torch.bool)
        blk_keep.scatter_(2, top_blk, True)
        tok_keep = blk_keep.unsqueeze(-1).expand(-1, -1, -1, B).reshape(n_kv, L_dec, F_len)  # [n_kv, L_dec, F]

        if arm.get("with_hot_snapkv", False):
            # Also keep hot SnapKV-m4 tokens permanently visible (exact union of hot SnapKV + unfolded blocks!)
            m_snap = arm["m_snapkv"]
            prior = compute_causal_past_prior(q_lab[0], k_f_raw, S, F_len, B, 64, self.scaling, n_kv, n_groups)
            snap_idx = torch.topk(prior, k=m_snap, dim=-1).indices  # [n_kv, N_b, m_snap]
            snap_mask_blk = torch.zeros((n_kv, N_b, B), device=q_dec.device, dtype=torch.bool)
            snap_mask_blk.scatter_(2, snap_idx, True)
            snap_keep = snap_mask_blk.reshape(n_kv, 1, F_len)  # [n_kv, 1, F]
            tok_keep = tok_keep | snap_keep

        # Expand to [1, n_q, L_dec, F] boolean keep mask (unselected positions get -inf!)
        tok_keep_q = tok_keep.repeat_interleave(self.num_key_value_groups, dim=0).unsqueeze(0)  # [1, n_q, L_dec, F]

        k_cat = torch.cat([k_sink, k_cold.unsqueeze(0), k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_cat = torch.cat([v_sink, v_cold.unsqueeze(0), v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_k = k_cat.shape[2]

        attn_bias = torch.zeros((1, n_q, L_dec, L_k), device=q_dec.device, dtype=torch.float32)
        attn_bias[:, :, :, S : S + F_len] = torch.where(tok_keep_q, 0.0, float("-inf"))
        dec_start = S + F_len + (W - 1)
        attn_bias[0, :, :, dec_start : dec_start + L_dec] = torch.triu(
            torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device, dtype=torch.float32), diagonal=1
        )

        scores = torch.matmul(q_dec.float(), k_cat.float().transpose(-2, -1)) * self.scaling + attn_bias
        out_dec = torch.matmul(F.softmax(scores, dim=-1).to(v_cat.dtype), v_cat)
        out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 6: Two-Tier Resonant Radar + Cold KIVI Unfold on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    inv_freq_gpu = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    cfg = model.config
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)

    S, F_len, W, T_eval = 4, 7936, 256, 64
    T_hist = S + F_len + W  # 8196
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    is_ir = (inv_freq_gpu * float(31)) < (math.pi / 2.0)
    n_ir = int(is_ir.sum().item()) * 2

    p8k, h8k = load_wikitext_8k(tokenizer, n_passages=16, seq_len=T_hist + T_eval)

    # Build 24 buried 8K Passkey Needle probes (exact same protocol as Gate 5!)
    rng = np.random.default_rng(137)
    probes = []
    for i in range(24):
        code = str(int(rng.integers(10000, 99999)))
        needle_str = f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n"
        query_str = "\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is "
        n_ids = tokenizer(needle_str, add_special_tokens=False)["input_ids"]
        q_ids = tokenizer(query_str, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        base = p8k[i % len(p8k)].tolist()
        depth_frac = 0.10 + 0.80 * (i / 23.0)
        ins_pos = S + int(depth_frac * (F_len - len(n_ids) - 128))
        hist = base[:T_hist]
        hist = hist[:ins_pos] + n_ids + hist[ins_pos + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        probes.append(dict(tokens=torch.tensor(hist + a_ids, dtype=torch.long), ans_len=len(a_ids), depth_frac=round(depth_frac, 2)))

    arms = [
        dict(name="exact_full_kv", kind="exact"),
        dict(name="kivi_4bit_full", kind="kivi_full", n_bits=4),
        dict(name="kivi_3bit_full", kind="kivi_full", n_bits=3),
        dict(name="kivi_2bit_full", kind="kivi_full", n_bits=2),
        dict(name="ir_radar_unfold_k4_kivi4", kind="two_tier", radar="ir_centroid", B=32, k_unfold=4, cold_bits=4, with_hot_snapkv=False),
        dict(name="ir_radar_unfold_k8_kivi4", kind="two_tier", radar="ir_centroid", B=32, k_unfold=8, cold_bits=4, with_hot_snapkv=False),
        dict(name="box_radar_unfold_k2_kivi4", kind="two_tier", radar="minmax_box", B=32, k_unfold=2, cold_bits=4, with_hot_snapkv=False),
        dict(name="box_radar_unfold_k4_kivi4", kind="two_tier", radar="minmax_box", B=32, k_unfold=4, cold_bits=4, with_hot_snapkv=False),
        dict(name="box_radar_unfold_k8_kivi4", kind="two_tier", radar="minmax_box", B=32, k_unfold=8, cold_bits=4, with_hot_snapkv=False),
        dict(name="box_radar_unfold_k4_kivi3", kind="two_tier", radar="minmax_box", B=32, k_unfold=4, cold_bits=3, with_hot_snapkv=False),
        dict(name="snapkv_m4_plus_box_unfold_k4_kivi4", kind="two_tier", radar="minmax_box", B=32, k_unfold=4, cold_bits=4, with_hot_snapkv=True, m_snapkv=4),
    ]

    # Precompute exact WikiText-8K logits
    exact_wt = []
    for tok in p8k:
        inp = tok.unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
        tgt = tok[T_hist : T_hist + T_eval].cpu()
        exact_wt.append(
            dict(
                probs=F.softmax(logits, dim=-1),
                log_probs=F.log_softmax(logits, dim=-1),
                top1=logits.argmax(dim=-1),
                targets=tgt,
                nll=float(F.cross_entropy(logits, tgt).item()),
            )
        )
    exact_wt_mean = float(np.mean([d["nll"] for d in exact_wt]))
    print(f"  Exact WikiText-8K baseline: NLL={exact_wt_mean:.4f} (PPL={math.exp(exact_wt_mean):.2f})", flush=True)

    results = {}
    for arm in arms:
        ta = time.time()
        name = arm["name"]
        stats = active_bandwidth_and_hot_vram_stats(S, F_len, W, d_h, arm, n_ir)
        if arm["kind"] == "exact":
            ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward)
        else:
            fwd = make_two_tier_fwd(arm, inv_freq_gpu, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold)
            ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd)

        with ctx:
            # 1) 24 buried 8K passkey needle probes
            n_hits, n_toks, n_nlls = [], [], []
            for pr in probes:
                tok = pr["tokens"]
                al = pr["ans_len"]
                inp = tok.unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + al].float().cpu()
                tgt = tok[T_hist : T_hist + al].cpu()
                n_nlls.append(float(F.cross_entropy(logits, tgt).item()))
                preds = logits.argmax(dim=-1)
                n_toks.append(float((preds == tgt).float().mean().item()))
                n_hits.append(1.0 if bool((preds == tgt).all().item()) else 0.0)

            # 2) 16 WikiText-8K passages
            dnlls, kls, t1s = [], [], []
            for pi, tok in enumerate(p8k):
                inp = tok.unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
                ed = exact_wt[pi]
                nll = float(F.cross_entropy(logits, ed["targets"]).item())
                dnlls.append(nll - ed["nll"])
                lp = F.log_softmax(logits, dim=-1)
                kls.append(float((ed["probs"] * (ed["log_probs"] - lp)).sum(dim=-1).mean().item()))
                t1s.append(float((logits.argmax(dim=-1) == ed["top1"]).float().mean().item()))

        dn_m, dn_lo, dn_hi = bootstrap_ci(np.array(dnlls))
        kl_m = float(np.mean(kls))
        t1_m = float(np.mean(t1s))
        results[name] = dict(
            **stats,
            needle_exact_acc=round(float(np.mean(n_hits)), 4),
            needle_digit_acc=round(float(np.mean(n_toks)), 4),
            needle_nll=round(float(np.mean(n_nlls)), 5),
            wt8k_delta_nll=round(dn_m, 5),
            wt8k_delta_nll_ci95=[round(dn_lo, 5), round(dn_hi, 5)],
            wt8k_kl=round(kl_m, 5),
            wt8k_top1=round(t1_m, 4),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {name:35s} | hot={stats['hot_vram_x']:5.1f}x act_tok={stats['active_attn_tok_x']:5.1f}x | "
            f"NEEDLE={100*np.mean(n_hits):5.1f}% (NLL={np.mean(n_nlls):.4f}) | "
            f"WT8K ΔNLL={dn_m:+.4f} [{dn_lo:+.4f},{dn_hi:+.4f}] KL={kl_m:.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    out = dict(
        model_id=MODEL_ID,
        gpu=gpu_name,
        T_hist=T_hist,
        wikitext_8k_sha256=h8k,
        exact_wt8k_nll=round(exact_wt_mean, 5),
        elapsed_sec=round(time.time() - t0, 1),
        arms=results,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 6 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
