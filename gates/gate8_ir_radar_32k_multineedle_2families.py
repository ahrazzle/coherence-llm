#!/usr/bin/env python3
"""
Gate 8 (Track A): Scaling Analytical U(1) IR-Only Folded Key Radar + Cold 3/4-bit KIVI Unfold
to 32K Context, Multi-Needle Retrieval, and Two Independent 8B Model Families!

Model Family 1: Qwen/Qwen3-8B (36L, 32Q/8KV, QK-Norm, rope_theta=1e6) @ 32K (T_hist=32,772, F=32,512)
  - 16 buried single-needle 5-digit passkey probes (depths 5%-95% inside 32K folded history)
  - 12 buried multi-needle probes (3 distinct codes at 20%, 50%, 80% depth inside 32K!)
  - 8 WikiText-103 continuation passages @ 32K (512 scored tokens + paired bootstrap CIs)

Model Family 2: deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Llama-3.1-8B arch: 32L, 32Q/8KV,
  NO QK-Norm, rope_theta=500000, ungated!) @ 16K (T_hist=16,388, F=16,128)
  - 16 buried single-needle 5-digit passkey probes @ 16K
  - 12 buried multi-needle probes (3 codes per passage) @ 16K
  - 12 WikiText-103 continuation passages @ 16K (768 scored tokens)

Compares head-to-head:
  - exact_full_kv (BF16)
  - kivi_4bit_full, kivi_3bit_full
  - box_radar_unfold_k4_kivi4, box_radar_unfold_k8_kivi4 (Quest-class [k_min, k_max] envelope)
  - ir_radar_unfold_k4_kivi4, ir_radar_unfold_k8_kivi4   (OUR 4-bit U(1) IR-only folded radar!)
  - ir_radar_unfold_k8_kivi3, ir_radar_unfold_k16_kivi3  (OUR IR-radar + 3-bit KIVI 5x cold archive!)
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
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama
from transformers.models.qwen3 import modeling_qwen3

OUT_PATH = Path("/content/gate8_ir_radar_32k_multineedle_2families.json")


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


def load_wikitext_passages(tokenizer: Any, n_passages: int, seq_len: int) -> tuple[list[torch.Tensor], str]:
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < n_passages * seq_len:
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < n_passages * seq_len:
        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:60000]")
        raw += "\n" + "\n".join(t for t in ds_tr["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    total = n_passages * seq_len
    assert len(ids) >= total, f"Need {total} tokens, got {len(ids)}"
    passages = [torch.tensor(ids[i * seq_len : (i + 1) * seq_len], dtype=torch.long) for i in range(n_passages)]
    h = hashlib.sha256(np.array(ids[:total], dtype=np.int64).tobytes()).hexdigest()[:16]
    return passages, h


def fake_quant_kivi_nbits(k: torch.Tensor, v: torch.Tensor, n_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qlevels = float((1 << n_bits) - 1)
    kf = k.float()
    k_min = kf.amin(dim=-2, keepdim=True)
    k_max = kf.amax(dim=-2, keepdim=True)
    k_sc = (k_max - k_min).clamp_min(1e-8) / qlevels
    k_q = torch.round((kf - k_min) / k_sc).clamp(0.0, qlevels) * k_sc + k_min

    vf = v.float()
    v_min = vf.amin(dim=-1, keepdim=True)
    v_max = vf.amax(dim=-1, keepdim=True)
    v_sc = (v_max - v_min).clamp_min(1e-8) / qlevels
    v_q = torch.round((vf - v_min) / v_sc).clamp(0.0, qlevels) * v_sc + v_min
    return k_q.to(k.dtype), v_q.to(v.dtype)


def fake_quant_4bit_lastdim(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    xmin = xf.amin(dim=-1, keepdim=True)
    xmax = xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    return (torch.round((xf - xmin) / sc).clamp(0.0, 15.0) * sc + xmin).to(x.dtype)


def compute_compression_stats(S: int, F_len: int, W: int, d_h: int, arm: dict[str, Any], n_ir: int) -> dict[str, float]:
    T_hist = S + F_len + W
    native_tok = 2 * d_h * 2
    native_bytes = T_hist * native_tok
    sw_bytes = (S + W) * native_tok

    kind = arm["kind"]
    if kind == "exact":
        return dict(hot_vram_x=1.0, active_tok_x=1.0, total_with_cold_x=1.0)
    if kind == "kivi_full":
        nb = arm["n_bits"]
        cb = F_len * (2 * d_h * nb / 8.0) + (2 * d_h + 2 * F_len) * 2
        r = round(native_bytes / (sw_bytes + cb), 2)
        return dict(hot_vram_x=r, active_tok_x=r, total_with_cold_x=r)

    B = arm["B"]
    N_b = F_len // B
    k_unf = arm["k_unfold"]
    nb_c = arm["cold_bits"]
    radar_bytes = N_b * (n_ir * 0.5 + 4) if arm["radar"] == "ir_centroid" else N_b * (2 * d_h * 0.5 + 8)
    cold_bytes = F_len * (2 * d_h * nb_c / 8.0) + (2 * d_h + 2 * F_len) * 2
    unf_toks = k_unf * B
    unf_bytes = unf_toks * (2 * d_h * nb_c / 8.0)

    hot_bytes = sw_bytes + radar_bytes + unf_bytes
    active_toks = S + W + unf_toks
    return dict(
        hot_vram_x=round(native_bytes / max(hot_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(active_toks, 1), 2),
        total_with_cold_x=round(native_bytes / max(sw_bytes + radar_bytes + cold_bytes, 1.0), 2),
    )


def make_patched_fwd(
    arch: str,  # "qwen3" | "llama"
    arm: dict[str, Any], inv_freq_gpu: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
):
    T_hist = S + F_len + W
    kind = arm["kind"]
    rope_fn = modeling_qwen3.apply_rotary_pos_emb if arch == "qwen3" else modeling_llama.apply_rotary_pos_emb

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if arch == "qwen3":
            q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            q_pre = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k_pre = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q_lab, k_lab = rope_fn(q_pre, k_pre, cos, sin)

        # Prefix exact causal attention via Flash/SDPA (O(T) memory even at 32K!)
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
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_raw[:, :, S + F_len :, :]
        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]

        if kind == "kivi_full":
            kq, vq = fake_quant_kivi_nbits(k_f_raw, v_f_raw, arm["n_bits"])
            k_cat = torch.cat([k_sink, kq.unsqueeze(0), k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            v_cat = torch.cat([v_sink, vq.unsqueeze(0), v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
            L_k = k_cat.shape[2]
            attn_bias = torch.zeros((1, n_q, L_dec, L_k), device=q_dec.device, dtype=torch.float32)
            dec_start = S + F_len + (W - 1)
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
        cold_bits = arm["cold_bits"]

        k_cold, v_cold = fake_quant_kivi_nbits(k_f_raw, v_f_raw, cold_bits)  # [n_kv, F, d_h]
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if arm["radar"] == "ir_centroid":
            is_ir = (inv_freq_gpu * float(B - 1)) < (math.pi / 2.0)
            ir_mask = torch.cat([is_ir, is_ir], dim=0)
            kc_bar = k_f_pre.float().reshape(n_kv, N_b, B, d_h).mean(dim=2)
            pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)
            cos_r, sin_r = rope_cos_sin_at_pos(inv_freq_gpu, pos_bar)
            k_ir = apply_rope(kc_bar, cos_r.unsqueeze(0), sin_r.unsqueeze(0))
            k_ir = torch.where(ir_mask.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_4bit_lastdim(k_ir).float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
        elif arm["radar"] == "minmax_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2)).float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2)).float()
            q_pos = F.relu(q_dec_g)
            q_neg = q_dec_g - q_pos
            ub = (
                torch.einsum("hgld,hnd->hgln", q_pos, k_max)
                + torch.einsum("hgld,hnd->hgln", q_neg, k_min)
            ) * self.scaling
            blk_score = ub.amax(dim=1)
        else:
            raise ValueError(arm["radar"])

        # True sparse gather of ONLY the k_unf unfolded blocks per decode token!
        # Wait: at 32K, computing exact dense [n_q, L_dec, 32768] takes only ~270 MB on Blackwell,
        # OR sparse gather [n_kv, L_dec, k_unf * B, d_h] is even faster and uses < 20 MB!
        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices  # [n_kv, L_dec, k_unf]
        # Build sparse key/val per decode step: k_cold_blk [n_kv, N_b, B, d_h]
        k_c_blk = k_cold.reshape(n_kv, N_b, B, d_h)
        v_c_blk = v_cold.reshape(n_kv, N_b, B, d_h)
        # Gather: [n_kv, L_dec, k_unf, B, d_h] -> [n_kv, L_dec, k_unf*B, d_h]
        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_unf_t = k_c_blk[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_c_blk[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)

        # Compute attention logits in 3 exact pieces: [sink (S) | unfolded (k_unf*B) | window+dec (W + L_dec - 1)]
        # Piece 1: sink + window+dec (shared across all L_dec queries)
        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)  # [1, n_q, S+W+L_dec-1, d_h]
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling  # [1, n_q, L_dec, L_sw]
        dec_start_sw = S + (W - 1)
        tri = torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device, dtype=torch.float32), diagonal=1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += tri

        # Piece 2: unfolded blocks (per-query sparse!)
        # q_dec_g: [n_kv, G, L_dec, d_h], k_unf_t: [n_kv, L_dec, U, d_h] -> sc_unf: [n_kv, G, L_dec, U]
        sc_unf = torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling
        sc_unf_q = sc_unf.reshape(1, n_q, L_dec, k_unf * B)

        # Exact joint softmax over [sw | unfolded]
        sc_all = torch.cat([sc_sw, sc_unf_q], dim=-1)  # [1, n_q, L_dec, L_sw + U]
        probs_all = F.softmax(sc_all, dim=-1).to(v_sw.dtype)
        p_sw = probs_all[:, :, :, :L_sw]
        p_unf = probs_all[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B)

        out_sw = torch.matmul(p_sw, v_sw)  # [1, n_q, L_dec, d_h]
        out_unf = torch.einsum("hglu,hlud->hgld", p_unf.float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
        out_dec = out_sw + out_unf

        out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def run_model_long_context(
    model_id: str,
    arch: str,
    F_len: int,
    n_wt_passages: int,
    n_single_needles: int,
    n_multi_needles: int,
    device: torch.device,
) -> dict[str, Any]:
    t_m = time.time()
    S, W, T_eval = 4, 256, 64
    T_hist = S + F_len + W
    print(f"\n================ GATE 8 MODEL: {model_id} (arch={arch}, T_hist={T_hist}, F={F_len}) ================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    cfg = model.config
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq_gpu = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    n_ir = int(((inv_freq_gpu * 31.0) < (math.pi / 2.0)).sum().item()) * 2
    print(f"  Config: L={cfg.num_hidden_layers}, H_q={n_q}, H_kv={n_kv}, d_h={d_h}, IR_dims(B=32)={n_ir}/{d_h}", flush=True)

    passages, h_wt = load_wikitext_passages(tokenizer, n_passages=n_wt_passages, seq_len=T_hist + T_eval)

    # 1) Build single-needle passkey probes across depths 5%..95%
    rng = np.random.default_rng(137)
    single_probes = []
    for i in range(n_single_needles):
        code = str(int(rng.integers(10000, 99999)))
        needle = f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n"
        query = "\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is "
        n_ids = tokenizer(needle, add_special_tokens=False)["input_ids"]
        q_ids = tokenizer(query, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        base = passages[i % len(passages)].tolist()
        depth = 0.05 + 0.90 * (i / max(n_single_needles - 1, 1))
        ins = S + int(depth * (F_len - len(n_ids) - 128))
        hist = base[:T_hist]
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        single_probes.append(dict(tokens=torch.tensor(hist + a_ids, dtype=torch.long), ans_len=len(a_ids)))

    # 2) Build multi-needle probes (3 distinct codes buried at 20%, 50%, 80% depth!)
    multi_probes = []
    for i in range(n_multi_needles):
        c1 = str(int(rng.integers(1000, 9999)))
        c2 = str(int(rng.integers(1000, 9999)))
        c3 = str(int(rng.integers(1000, 9999)))
        n1 = tokenizer(f"\nVault record ALPHA: passcode for Alpha is {c1}.\n", add_special_tokens=False)["input_ids"]
        n2 = tokenizer(f"\nVault record BETA: passcode for Beta is {c2}.\n", add_special_tokens=False)["input_ids"]
        n3 = tokenizer(f"\nVault record GAMMA: passcode for Gamma is {c3}.\n", add_special_tokens=False)["input_ids"]
        # Query all 3 in sequence at the end!
        q_txt = "\nSummary of vault passcodes:\nAlpha:"
        # We evaluate 3 separate queries per haystack (one for Alpha, one for Beta, one for Gamma) so each answer is clean!
        base = passages[i % len(passages)].tolist()
        hist_base = base[:T_hist]
        for depth, n_ids in [(0.20, n1), (0.50, n2), (0.80, n3)]:
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_base = hist_base[:ins] + n_ids + hist_base[ins + len(n_ids) :]
        for key_name, code in [("Alpha", c1), ("Beta", c2), ("Gamma", c3)]:
            q_ids = tokenizer(f"\nQuestion: What is the passcode for {key_name}?\nThe passcode for {key_name} is ", add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
            hist = hist_base[: T_hist - len(q_ids)] + q_ids
            multi_probes.append(dict(tokens=torch.tensor(hist + a_ids, dtype=torch.long), ans_len=len(a_ids), key=key_name))

    # Exact WikiText logits
    exact_wt = []
    for tok in passages:
        inp = tok.unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
        tgt = tok[T_hist : T_hist + T_eval].cpu()
        exact_wt.append(dict(probs=F.softmax(logits, dim=-1), log_probs=F.log_softmax(logits, dim=-1), top1=logits.argmax(dim=-1), targets=tgt, nll=float(F.cross_entropy(logits, tgt).item())))
    exact_wt_mean = float(np.mean([d["nll"] for d in exact_wt]))
    print(f"  Exact WikiText ({T_hist} ctx, n={len(passages)}): NLL={exact_wt_mean:.4f} (PPL={math.exp(exact_wt_mean):.2f})", flush=True)

    arms = [
        dict(name="exact_full_kv", kind="exact"),
        dict(name="kivi_4bit_full", kind="kivi_full", n_bits=4),
        dict(name="kivi_3bit_full", kind="kivi_full", n_bits=3),
        dict(name="box_radar_unfold_k4_kivi4", kind="two_tier", radar="minmax_box", B=32, k_unfold=4, cold_bits=4),
        dict(name="box_radar_unfold_k8_kivi4", kind="two_tier", radar="minmax_box", B=32, k_unfold=8, cold_bits=4),
        dict(name="ir_radar_unfold_k4_kivi4", kind="two_tier", radar="ir_centroid", B=32, k_unfold=4, cold_bits=4),
        dict(name="ir_radar_unfold_k8_kivi4", kind="two_tier", radar="ir_centroid", B=32, k_unfold=8, cold_bits=4),
        dict(name="ir_radar_unfold_k8_kivi3", kind="two_tier", radar="ir_centroid", B=32, k_unfold=8, cold_bits=3),
        dict(name="ir_radar_unfold_k16_kivi3", kind="two_tier", radar="ir_centroid", B=32, k_unfold=16, cold_bits=3),
    ]

    attn_cls = modeling_qwen3.Qwen3Attention if arch == "qwen3" else modeling_llama.LlamaAttention
    res_arms = {}
    for arm in arms:
        ta = time.time()
        st = compute_compression_stats(S, F_len, W, d_h, arm, n_ir)
        if arm["kind"] == "exact":
            ctx = patch.object(attn_cls, "forward", attn_cls.forward)
        else:
            fwd = make_patched_fwd(arch, arm, inv_freq_gpu, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold)
            ctx = patch.object(attn_cls, "forward", fwd)

        with ctx:
            # Single-needle
            s_hits, s_nlls = [], []
            for pr in single_probes:
                tok, al = pr["tokens"], pr["ans_len"]
                with torch.inference_mode():
                    logits = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + al].float().cpu()
                tgt = tok[T_hist : T_hist + al].cpu()
                s_nlls.append(float(F.cross_entropy(logits, tgt).item()))
                s_hits.append(1.0 if bool((logits.argmax(-1) == tgt).all().item()) else 0.0)

            # Multi-needle (36 queries across 12 3-needle haystacks!)
            m_hits, m_nlls = [], []
            for pr in multi_probes:
                tok, al = pr["tokens"], pr["ans_len"]
                with torch.inference_mode():
                    logits = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + al].float().cpu()
                tgt = tok[T_hist : T_hist + al].cpu()
                m_nlls.append(float(F.cross_entropy(logits, tgt).item()))
                m_hits.append(1.0 if bool((logits.argmax(-1) == tgt).all().item()) else 0.0)

            # WikiText long-context continuation
            dnlls, kls, t1s = [], [], []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    logits = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
                ed = exact_wt[pi]
                dnlls.append(float(F.cross_entropy(logits, ed["targets"]).item()) - ed["nll"])
                lp = F.log_softmax(logits, dim=-1)
                kls.append(float((ed["probs"] * (ed["log_probs"] - lp)).sum(dim=-1).mean().item()))
                t1s.append(float((logits.argmax(-1) == ed["top1"]).float().mean().item()))

        dn_m, dn_lo, dn_hi = bootstrap_ci(np.array(dnlls))
        res_arms[arm["name"]] = dict(
            **st,
            single_needle_acc=round(float(np.mean(s_hits)), 4),
            single_needle_nll=round(float(np.mean(s_nlls)), 5),
            multi_needle_acc=round(float(np.mean(m_hits)), 4),
            multi_needle_nll=round(float(np.mean(m_nlls)), 5),
            wt_delta_nll=round(dn_m, 5),
            wt_delta_nll_ci95=[round(dn_lo, 5), round(dn_hi, 5)],
            wt_kl=round(float(np.mean(kls)), 5),
            wt_top1=round(float(np.mean(t1s)), 4),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {arm['name']:28s} | hot={st['hot_vram_x']:5.1f}x tok={st['active_tok_x']:5.1f}x | "
            f"1-NEEDLE={100*np.mean(s_hits):5.1f}% | 3-NEEDLE={100*np.mean(m_hits):5.1f}% | "
            f"WT ΔNLL={dn_m:+.4f} KL={np.mean(kls):.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        model_id=model_id, arch=arch, T_hist=T_hist, F_len=F_len, ir_dims_B32=n_ir, d_h=d_h,
        wt_sha256=h_wt, exact_wt_nll=round(exact_wt_mean, 5), arms=res_arms,
        elapsed_sec=round(time.time() - t_m, 1),
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 8 (TRACK A): 32K + Multi-Needle + 2 Families U(1) IR-Radar Unfold ({gpu_name}) ===", flush=True)

    res_qwen32k = run_model_long_context(
        "Qwen/Qwen3-8B", arch="qwen3", F_len=32512,
        n_wt_passages=8, n_single_needles=16, n_multi_needles=12, device=device,
    )
    res_llama16k = run_model_long_context(
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", arch="llama", F_len=16128,
        n_wt_passages=12, n_single_needles=16, n_multi_needles=12, device=device,
    )

    out = dict(
        gpu=gpu_name, elapsed_sec=round(time.time() - t0, 1),
        qwen3_8b_32k=res_qwen32k,
        llama31_8b_distill_16k=res_llama16k,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 8 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
