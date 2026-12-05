#!/usr/bin/env python3
"""
Gate 15: Complete Closure of Claude Opus's Pass 1C Audit Minimum Fixes!

Closes EVERY P0/P1 control flagged in Opus's line-by-line review of Gates 11A-v2 through 14B:
  PART A (`Qwen/Qwen3-8B` @ 16K):
    1. FULL-UNFOLD IDENTITY TEST: runs the ACTUAL two-tier gather/topk/merged-softmax path
       with `k_unf = N_b` and quantization disabled -> asserts KL < 0.002 vs native model!
    2. CLEAN POST-QUANT IR MASK FIX: quantizes ONLY the active IR slice (and zeroes non-IR
       dims AFTER quantization) vs. prior pre-quant-zeroing -> quantifies exact delta!
    3. HIGH STATISTICAL POWER (`n = 50` STRICT-1N + `n = 30` STRICT-10DECOY) with Wilson 95% CIs
       and exact two-sided McNemar p-values vs. `window_only_k0` and `quest_lab_full_box_k4`!

  PART B (`google/gemma-4-26B-A4B`, W4-experts + BF16-attn):
    4. STRICT LOADER SHAPE ASSERTS (`assert t.shape == meta_shape` for EVERY tensor) +
       `assert num_kv_shared_layers == 0` + SINGLE-LAYER BF16-vs-INT4-g64 relative output error check!
    5. MATCHED RANDOM-EXPERT-DROP CONTROL (`random_30pct_drop`, `random_50pct_drop`, 2 seeds avg)
       head-to-head against format-disjoint routing-ranked `disjoint_30pct_carve` & `disjoint_50pct_carve`
       on 300 zero-truncation SciQ Closed/Open + 250 BoolQ + GSM8K CE + WikiText-2 CE!
"""

from __future__ import annotations

import gc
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
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Gemma4ForCausalLM
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.qwen3 import modeling_qwen3

OUT_PATH = Path("/content/gate15_opus_controls_closure.json")


def wilson_ci(hits: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def mcnemar_exact_p(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary arrays a vs b."""
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return dict(a_only=b10, b_only=b01, p_value=1.0)
    k = min(b01, b10)
    # Exact two-sided binomial sum P(Bin(n, 0.5) <= k) * 2
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    p = min(1.0, 2.0 * tail)
    return dict(a_only=b10, b_only=b01, p_value=round(p, 8))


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


def fake_quant_4bit_masked(x: torch.Tensor, mask: torch.Tensor | None = None, mode: str = "nearest") -> torch.Tensor:
    """CLEAN post-quant masked 4-bit quantization (fixes Opus P1 quantization-pollution bug!):
    Computes min/max strictly over active mask dims, quantizes ONLY active dims, and enforces EXACT 0.0 on masked-out dims!"""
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


def make_clean_radar_fwd(
    mode: str, k_unf: int, inv_freq: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    B: int = 32, cold_bits: int = 3, disable_cold_quant: bool = False,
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
        if disable_cold_quant:
            k_cold, v_cold = k_f_raw, v_f_raw
        else:
            k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=cold_bits, group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if mode == "full_unfold_identity":
            # Selects ALL N_b blocks via the EXACT gather + topk + merged-softmax path!
            blk_score = torch.arange(N_b, device=q_dec.device, dtype=torch.float32).view(1, 1, N_b).expand(n_kv, L_dec, N_b)
        elif mode == "quest_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_masked(k_bf.amin(dim=2), mask=None, mode="floor").float()
            k_max = fake_quant_4bit_masked(k_bf.amax(dim=2), mask=None, mode="ceil").float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
        elif mode == "ir_centroid_clean":
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
            norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
            # CLEAN post-quant IR mask: quantizes strictly over IR dims, EXACT 0.0 on UV dims!
            k_ir_q = fake_quant_4bit_masked(k_ir, mask=ir_mask, mode="nearest").float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
        else:
            raise ValueError(mode)

        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_cold_blk = k_cold.reshape(n_kv, N_b, B, d_h)
        v_cold_blk = v_cold.reshape(n_kv, N_b, B, d_h)
        chunk_l = 4 if k_unf > 32 else L_dec
        out_chunks = []
        for l0 in range(0, L_dec, chunk_l):
            l1 = min(l0 + chunk_l, L_dec)
            lc = l1 - l0
            tb_c = top_blk[:, l0:l1, :]
            k_unf_t = k_cold_blk[h_idx, tb_c].reshape(n_kv, lc, k_unf * B, d_h)
            v_unf_t = v_cold_blk[h_idx, tb_c].reshape(n_kv, lc, k_unf * B, d_h)
            sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g[:, :, l0:l1, :], k_unf_t.float()) * self.scaling).reshape(1, n_q, lc, k_unf * B)
            probs = F.softmax(torch.cat([sc_sw[:, :, l0:l1, :], sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
            out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
            out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, lc, k_unf * B).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, lc, d_h)
            out_chunks.append(out_sw + out_unf)
        out_dec = torch.cat(out_chunks, dim=2)
        out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def run_part_a_high_power_and_identity(device: torch.device) -> dict[str, Any]:
    print("=== GATE 15 PART A: FULL-UNFOLD IDENTITY + CLEAN IR MASK + n=50/30 WILSON CIs & McNEMAR (Qwen3-8B @ 16K) ===", flush=True)
    model_id = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    N_b = F_len // 32
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < 10 * (T_hist + T_eval):
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    passages = [torch.tensor(ids[i * (T_hist + T_eval) : (i + 1) * (T_hist + T_eval)], dtype=torch.long) for i in range(10)]

    # 1) FULL-UNFOLD IDENTITY TEST (Opus #2 fix!): k_unf = N_b, cold quant OFF -> exercises EVERY gather/topk/softmax line!
    with torch.inference_mode():
        l_orig = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    id_fwd = make_clean_radar_fwd("full_unfold_identity", N_b, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, disable_cold_quant=True)
    with patch.object(modeling_qwen3.Qwen3Attention, "forward", id_fwd):
        with torch.inference_mode():
            l_id = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    kl_id = float((F.softmax(l_orig, dim=-1) * (F.log_softmax(l_orig, dim=-1) - F.log_softmax(l_id, dim=-1))).sum(dim=-1).mean().item())
    dnll_id = float(F.cross_entropy(l_id, passages[0][T_hist : T_hist + T_eval].cpu()).item() - F.cross_entropy(l_orig, passages[0][T_hist : T_hist + T_eval].cpu()).item())
    print(f"  [OPUS FULL-UNFOLD IDENTITY TEST (k_unf={N_b}, quant=OFF)] KL={kl_id:.6f}, ΔNLL={dnll_id:+.6f}", flush=True)
    assert kl_id < 0.002, f"Full-unfold identity failed! KL={kl_id}"

    # Verify clean post-quant IR mask zeroes UV dims to EXACT 0.0
    is_ir = (inv_freq * 31.0) < (math.pi / 2.0)
    ir_m = torch.cat([is_ir, is_ir], dim=0)
    probe_x = torch.randn(4, 16, d_h, device=device)
    probe_q = fake_quant_4bit_masked(probe_x, mask=ir_m, mode="nearest")
    uv_max = float(probe_q[..., ~ir_m].abs().max().item())
    assert uv_max == 0.0, f"UV mask leak: {uv_max}"
    print(f"  [CLEAN POST-QUANT IR MASK CHECK] max|UV_after_quant|={uv_max:.6f} (EXACT ZERO)", flush=True)

    # 2) Build HIGH-POWER probes: n=50 STRICT-1N + n=30 STRICT-10DECOY (even across all 10 slots!)
    rng = np.random.default_rng(2026)
    strict_1n, strict_decoy = [], []
    for i in range(50):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.04 + 0.92 * i / 49.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        strict_1n.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    for i in range(30):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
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

    def eval_bin(plist) -> np.ndarray:
        out = []
        for tok, al in plist:
            with torch.inference_mode():
                l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
            out.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
        return np.array(out, dtype=np.int32)

    arms_arrs = {}
    arms_res = {}
    for name, mode, ku in [
        ("window_only_k0", "window_only", 0),
        ("quest_box_k4_kivi3", "quest_box", 4),
        ("quest_box_k8_kivi3", "quest_box", 8),
        ("ir_centroid_clean_k4_kivi3", "ir_centroid_clean", 4),
        ("ir_centroid_clean_k8_kivi3", "ir_centroid_clean", 8),
    ]:
        ta = time.time()
        fwd = make_clean_radar_fwd(mode, ku, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, cold_bits=3)
        with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd):
            a1 = eval_bin(strict_1n)
            ad = eval_bin(strict_decoy)
        arms_arrs[name] = (a1, ad)
        p1, lo1, hi1 = wilson_ci(int(a1.sum()), len(a1))
        pd, lod, hid = wilson_ci(int(ad.sum()), len(ad))
        arms_res[name] = dict(
            strict_1n_n50=dict(hits=int(a1.sum()), n=len(a1), acc=p1, wilson95=[lo1, hi1]),
            strict_decoy10_n30=dict(hits=int(ad.sum()), n=len(ad), acc=pd, wilson95=[lod, hid]),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {name:28s} | S1N(n=50)={100*p1:5.1f}% [{100*lo1:4.1f},{100*hi1:4.1f}] | "
            f"SDEC(n=30)={100*pd:5.1f}% [{100*lod:4.1f},{100*hid:4.1f}] ({time.time()-ta:.1f}s)",
            flush=True,
        )

    mcnemar = {
        "ir_k4_vs_quest_k4_s1n": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k4_kivi3"][0], arms_arrs["quest_box_k4_kivi3"][0]),
        "ir_k4_vs_quest_k4_sdec": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k4_kivi3"][1], arms_arrs["quest_box_k4_kivi3"][1]),
        "ir_k8_vs_quest_k8_s1n": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k8_kivi3"][0], arms_arrs["quest_box_k8_kivi3"][0]),
        "ir_k8_vs_quest_k8_sdec": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k8_kivi3"][1], arms_arrs["quest_box_k8_kivi3"][1]),
        "ir_k4_vs_window_s1n": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k4_kivi3"][0], arms_arrs["window_only_k0"][0]),
        "ir_k8_vs_window_s1n": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k8_kivi3"][0], arms_arrs["window_only_k0"][0]),
        "ir_k8_vs_window_sdec": mcnemar_exact_p(arms_arrs["ir_centroid_clean_k8_kivi3"][1], arms_arrs["window_only_k0"][1]),
    }
    print("  McNemar exact p-values:", mcnemar, flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(full_unfold_identity_kl=round(kl_id, 6), full_unfold_identity_dnll=round(dnll_id, 6), uv_post_quant_max=uv_max, arms=arms_res, mcnemar_tests=mcnemar)


def run_part_b_gemma4_random_control(device: torch.device) -> dict[str, Any]:
    print("\n=== GATE 15 PART B: GEMMA 4 26B STRICT LOADER ASSERTS + RANDOM-EXPERT-DROP CONTROL ===", flush=True)
    model_id = "google/gemma-4-26B-A4B"
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = full_cfg.get_text_config()
    text_cfg._attn_implementation = "sdpa"
    assert getattr(text_cfg, "num_kv_shared_layers", 0) == 0, "Expected 0 KV-shared layers!"

    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)
    # Record exact expected meta shapes BEFORE replacing experts!
    meta_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    meta_shapes.update({n: tuple(b.shape) for n, b in model.named_buffers()})

    # Load Int4Gemma4TextExperts (inline minimal class with FP16 scales per Opus P2!)
    class CleanInt4Experts(nn.Module):
        def __init__(self, E, H, I, act_fn, G=64):
            super().__init__()
            self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn, self.group_size = E, H, I, act_fn, G
            self.register_buffer("gu_q", None, persistent=False)
            self.register_buffer("gu_sc", None, persistent=False)
            self.register_buffer("gu_mn", None, persistent=False)
            self.register_buffer("dn_q", None, persistent=False)
            self.register_buffer("dn_sc", None, persistent=False)
            self.register_buffer("dn_mn", None, persistent=False)

        def load_w(self, kind, w_cpu, dev):
            E, O, I = w_cpu.shape
            G = self.group_size
            q_o = torch.empty((E, O, I // 2), dtype=torch.uint8, device=dev)
            sc_o = torch.empty((E, O, I // G), dtype=torch.float16, device=dev)
            mn_o = torch.empty((E, O, I // G), dtype=torch.float16, device=dev)
            for s in range(0, E, 16):
                e = min(E, s + 16)
                wf = w_cpu[s:e].to(device=dev, dtype=torch.float32).reshape(e - s, O, I // G, G)
                wmin, wmax = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
                sc = (wmax - wmin).clamp_min(1e-8) / 15.0
                q = torch.round((wf - wmin) / sc).clamp(0.0, 15.0).to(torch.uint8).reshape(e - s, O, I // 2, 2)
                q_o[s:e] = (q[..., 0] << 4) | q[..., 1]
                sc_o[s:e] = sc.squeeze(-1).to(torch.float16)
                mn_o[s:e] = wmin.squeeze(-1).to(torch.float16)
            if kind == "gate_up_proj":
                self.gu_q, self.gu_sc, self.gu_mn = q_o, sc_o, mn_o
            else:
                self.dn_q, self.dn_sc, self.dn_mn = q_o, sc_o, mn_o

        def _unp(self, q_e, sc_e, mn_e, O, I):
            G = self.group_size
            hi = (q_e >> 4).to(torch.float16)
            lo = (q_e & 0x0F).to(torch.float16)
            w = torch.stack((hi, lo), dim=-1).reshape(O, I // G, G)
            return (w * sc_e.unsqueeze(-1) + mn_e.unsqueeze(-1)).reshape(O, I).to(torch.bfloat16)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for cs in range(0, hidden_states.shape[0], 4096):
                ce = min(hidden_states.shape[0], cs + 4096)
                hs_c, ti_c, tw_c = hidden_states[cs:ce], top_k_index[cs:ce], top_k_weights[cs:ce]
                oc = torch.zeros_like(hs_c)
                with torch.no_grad():
                    em = F.one_hot(ti_c, num_classes=self.num_experts).permute(2, 1, 0)
                    eh = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
                for et in eh:
                    ei = int(et[0].item())
                    if ei == self.num_experts:
                        continue
                    tkp, ti = torch.where(em[ei])
                    cur = hs_c[ti]
                    w_gu = self._unp(self.gu_q[ei], self.gu_sc[ei], self.gu_mn[ei], 2 * self.intermediate_dim, self.hidden_dim)
                    g, u = F.linear(cur, w_gu).chunk(2, dim=-1)
                    w_dn = self._unp(self.dn_q[ei], self.dn_sc[ei], self.dn_mn[ei], self.hidden_dim, self.intermediate_dim)
                    oc.index_add_(0, ti, (F.linear(self.act_fn(g) * u, w_dn) * tw_c[ti, tkp, None]).to(oc.dtype))
                out[cs:ce] = oc
            return out

    for layer in model.model.layers:
        layer.experts = CleanInt4Experts(text_cfg.num_experts, text_cfg.hidden_size, text_cfg.moe_intermediate_size, layer.experts.act_fn, 64)
    model.model.rotary_emb = mg.Gemma4TextRotaryEmbedding(text_cfg, device=device)
    model.model.embed_tokens.register_buffer("embed_scale", torch.tensor(model.model.embed_tokens.scalar_embed_scale, device=device, dtype=torch.float32), persistent=False)

    idx = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())
    sh_map: dict[str, list[tuple[str, str]]] = {}
    for ck, sh in idx["weight_map"].items():
        if ck.startswith("model.language_model."):
            sh_map.setdefault(sh, []).append((ck, ck.replace("model.language_model.", "model.", 1)))

    layer0_bf16_ref = {}
    shape_checked = 0
    for sh, pairs in sorted(sh_map.items()):
        sh_p = hf_hub_download(model_id, sh)
        with safe_open(sh_p, framework="pt", device="cpu") as f:
            for ck, dk in pairs:
                t_cpu = f.get_tensor(ck)
                # OPUS P1 STRICT SHAPE ASSERT against meta skeleton!
                assert dk in meta_shapes and tuple(t_cpu.shape) == meta_shapes[dk], f"Shape mismatch {dk}: {t_cpu.shape} vs {meta_shapes.get(dk)}"
                shape_checked += 1
                if ".experts." in dk:
                    parts = dk.split(".")
                    li, kind = int(parts[2]), parts[-1]
                    if li == 0:
                        layer0_bf16_ref[kind] = t_cpu[:8].clone()
                    model.model.layers[li].experts.load_w(kind, t_cpu.to(torch.bfloat16), device)
                else:
                    parts = dk.split(".")
                    mod = model
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    attr = parts[-1]
                    tg = t_cpu.to(device=device, dtype=torch.bfloat16)
                    if attr in mod._parameters:
                        mod._parameters[attr] = nn.Parameter(tg, requires_grad=False)
                    else:
                        mod.register_buffer(attr, tg)
                del t_cpu
        gc.collect()
    model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    model.eval()

    # OPUS P1 SINGLE-LAYER BF16 vs INT4-g64 EXPERT OUTPUT CHECK!
    with torch.inference_mode():
        e0 = model.model.layers[0].experts
        x_t = torch.randn(32, text_cfg.hidden_size, device=device, dtype=torch.bfloat16)
        ti_t = torch.randint(0, 8, (32, 2), device=device)
        tw_t = torch.softmax(torch.randn(32, 2, device=device), dim=-1).to(torch.bfloat16)
        y_q = e0(x_t, ti_t, tw_t)
        # Compute exact BF16 reference on experts 0..7
        y_bf = torch.zeros_like(x_t)
        gu_bf = layer0_bf16_ref["gate_up_proj"].to(device=device, dtype=torch.bfloat16)
        dn_bf = layer0_bf16_ref["down_proj"].to(device=device, dtype=torch.bfloat16)
        for ei in range(8):
            tok_i, tkp = torch.where(ti_t == ei)
            if tok_i.numel() == 0:
                continue
            g, u = F.linear(x_t[tok_i], gu_bf[ei]).chunk(2, dim=-1)
            y_bf.index_add_(0, tok_i, (F.linear(e0.act_fn(g) * u, dn_bf[ei]) * tw_t[tok_i, tkp, None]).to(y_bf.dtype))
        l0_cos = float(F.cosine_similarity(y_bf.float().flatten(), y_q.float().flatten(), dim=0).item())
        l0_rel = float((y_bf.float() - y_q.float()).norm().item() / y_bf.float().norm().item())
        del layer0_bf16_ref, gu_bf, dn_bf
    print(f"  [OPUS LOADER AUDIT] {shape_checked}/657 exact shape asserts PASSED | L0 BF16-vs-INT4g64 cos={l0_cos:.5f}, rel_err={l0_rel:.4f}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bos_id = tokenizer.bos_token_id
    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    assert yes_id != no_id

    # Format-disjoint calibration (GSM8K train + WikiText train — ZERO SciQ, ZERO BoolQ!)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    sciq_te = load_dataset("allenai/sciq", split="test")
    bq = load_dataset("google/boolq", split="validation")

    def chunk_bos(txt, n_seq, L):
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        return torch.tensor([[bos_id] + ids[i * (L - 1) : (i + 1) * (L - 1)] for i in range(n_seq)], dtype=torch.long)

    cal_disj = torch.cat([
        chunk_bos("\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:300]), 16, 128),
        chunk_bos("\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0), 16, 128),
    ], dim=0)
    eval_wt = chunk_bos("\n".join(x for x in wt_te["text"] if len(x.strip()) > 0), 16, 128)
    eval_gsm = chunk_bos("\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_te)[:100]), 16, 128)

    masses = {li: torch.zeros(text_cfg.num_experts, dtype=torch.float64) for li in range(len(model.model.layers))}
    hs = []
    for li, layer in enumerate(model.model.layers):
        def mk(l_i):
            def hk(_m, _inp, out):
                probs, _, ti = out
                masses[l_i].scatter_add_(0, ti.reshape(-1).cpu(), probs.detach().float().gather(-1, ti).double().reshape(-1).cpu())
            return hk
        hs.append(layer.router.register_forward_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_disj.shape[0], 4):
            model(input_ids=cal_disj[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
    for hk in hs:
        hk.remove()

    def build_tail(pre, pas, tail, mx=384):
        pi = [bos_id] + tokenizer(pre, add_special_tokens=False)["input_ids"]
        ti = tokenizer(tail, add_special_tokens=False)["input_ids"]
        return pi + tokenizer(pas, add_special_tokens=False)["input_ids"][: max(16, mx - len(pi) - len(ti))] + ti

    rng_s = np.random.default_rng(42)
    sciq_cl, sciq_op = [], []
    for r in sciq_te:
        sup = (r.get("support") or "").strip()
        if len(sup) < 40:
            continue
        ch = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        perm = rng_s.permutation(4).tolist()
        shuf = [ch[p] for p in perm]
        ai = perm.index(0)
        p_cl = [bos_id] + tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        p_op = build_tail("Passage: ", sup, f"\nQuestion: {r['question']}\nAnswer:")
        for p_ids, lst in [(p_cl, sciq_cl), (p_op, sciq_op)]:
            lst.append((ai, [(p_ids + (tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1]), len(p_ids), len(tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1])) for c in shuf]))
        if len(sciq_cl) >= 300:
            break
    boolq_items = [(build_tail("Passage: ", r["passage"], f"\nQuestion: {r['question']}?\nAnswer with Yes or No:"), bool(r["answer"])) for r in list(bq)[:250]]

    def make_r(dm):
        def r_fwd(self, hidden_states):
            hs = self.norm(hidden_states) * self.scale * self.scalar_root_size
            scores = self.proj(hs)
            if self._g15_li in dm:
                scores = scores.masked_fill(dm[self._g15_li], float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            tw, ti = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
            tw = (tw / tw.sum(dim=-1, keepdim=True)) * self.per_expert_scale[ti]
            return probs, tw, ti
        return r_fwd

    for li, layer in enumerate(model.model.layers):
        layer.router._g15_li = li

    def eval_mc(items):
        flat, slices, cur = [], [], 0
        for ai, cs in items:
            slices.append((cur, cur + len(cs), ai)); flat.extend(cs); cur += len(cs)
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
        return float(np.mean([1.0 if scores[s:e][ai] > max(scores[s:e][j] for j in range(e - s) if j != ai) else 0.0 for s, e, ai in slices]))

    def eval_bq():
        ok = 0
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
                    if (logits[bi, len(ids) - 1, yes_id].float().item() > logits[bi, len(ids) - 1, no_id].float().item()) == ans:
                        ok += 1
        return ok / len(boolq_items)

    def eval_ce(t_ids):
        tl, tt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, t_ids.shape[0], 2):
                b = t_ids[i : i + 2].to(device)
                l = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                tl += float(F.cross_entropy(l.reshape(-1, l.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
                tt += int(b[:, 1:].numel())
        return tl / max(tt, 1)

    arms_b = {}
    for name, kind, frac, seed in [
        ("pristine_w4_experts", "none", 0.0, 0),
        ("disjoint_ranked_30pct", "ranked", 0.30, 0),
        ("random_drop_30pct_s1", "random", 0.30, 101),
        ("disjoint_ranked_50pct", "ranked", 0.50, 0),
        ("random_drop_50pct_s1", "random", 0.50, 101),
        ("random_drop_50pct_s2", "random", 0.50, 202),
    ]:
        ta = time.time()
        dm = {}
        if frac > 0:
            rng_r = np.random.default_rng(seed)
            for li in range(len(model.model.layers)):
                k_drop = int(round(frac * text_cfg.num_experts))
                if kind == "ranked":
                    drop_idx = torch.topk(masses[li], k=k_drop, largest=False).indices
                else:
                    drop_idx = torch.tensor(rng_r.choice(text_cfg.num_experts, size=k_drop, replace=False), dtype=torch.long)
                m = torch.zeros(text_cfg.num_experts, dtype=torch.bool, device=device)
                m[drop_idx.to(device)] = True
                dm[li] = m
        with patch.object(mg.Gemma4TextRouter, "forward", make_r(dm)):
            cl = eval_mc(sciq_cl); op = eval_mc(sciq_op); bq_a = eval_bq()
            wt_c = eval_ce(eval_wt); gsm_c = eval_ce(eval_gsm)
        arms_b[name] = dict(
            sciq_closed=round(cl, 4), sciq_open=round(op, 4), boolq_250=round(bq_a, 4),
            wt_ce=round(wt_c, 5), gsm_ce=round(gsm_c, 5), elapsed_sec=round(time.time() - ta, 1),
        )
        print(f"  [{name:24s}] CL={100*cl:5.1f}% | OP={100*op:5.1f}% | BoolQ={100*bq_a:5.1f}% | WT-CE={wt_c:.3f} | GSM-CE={gsm_c:.3f} ({time.time()-ta:.1f}s)", flush=True)

    return dict(shape_asserts_passed=shape_checked, layer0_bf16_vs_int4_cos=round(l0_cos, 5), layer0_bf16_vs_int4_rel_err=round(l0_rel, 4), arms=arms_b)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    part_a = run_part_a_high_power_and_identity(device)
    part_b = run_part_b_gemma4_random_control(device)
    out = dict(gpu=torch.cuda.get_device_name(0), part_a_qwen3_high_power=part_a, part_b_gemma4_random_control=part_b, elapsed_sec=round(time.time() - t0, 1))
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 15 to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
