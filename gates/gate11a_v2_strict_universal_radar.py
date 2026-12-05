#!/usr/bin/env python3
"""
Gate 11A-v2 (Opus-Hardened Zero-Leakage Universal Radar @ 16K):
Incorporates EVERY P0 & P1 audit fix from Claude Opus's line-by-line review:
  1. Prepends BOS token (<|begin_of_text|> / <bos> if available) to every sequence (closes X4).
  2. Exact Patched-Forward Equivalence Assert on 16K sequence before any arm runs (closes X2).
  3. ZERO-LEAKAGE STRICT NEEDLE PROTOCOL (closes X1 P0!):
     - Standard Quest-style needles (question in exact prefill window) AND
     - STRICT zero-leakage needles (`strict_1N`, `strict_3N`, `strict_decoy10`) where the ENTIRE
       question + answer starts AT `T_hist`, so ZERO question tokens EVER attend to the haystack
       via exact prefill — the radar MUST literally retrieve the needle block from scratch!
     - Plus `window_only` (k=0, F dropped) and `random_blocks_k4` null arms!
  4. Real Group-Wise KIVI (G=64) instead of single 16K-token global scale (closes X3),
     with honest scale-byte accounting.
  5. Outward rounding (floor for k_min, ceil for k_max) for box radars so the quantized box is a
     true mathematical upper bound on the active dims.
  6. Even coverage across all 10 decoy slots + passage-length assertions.

Env var: GATE11A_MODEL=llama | qwen3 | both (avoids Colab IPython `-f` sys.argv quirk).
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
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


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def fake_quant_kivi_groupwise(k: torch.Tensor, v: torch.Tensor, n_bits: int = 4, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-wise per-channel K (groups of G tokens) and per-token V asymmetric quantization."""
    qlevels = float((1 << n_bits) - 1)
    n_kv, F_len, d_h = k.shape
    assert F_len % group_size == 0, f"F_len={F_len} must be divisible by group_size={group_size}"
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


def fake_quant_4bit_lastdim(x: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    """4-bit quantization along last dim; supports 'floor'/'ceil' for true outward box bounds."""
    xf = x.float()
    xmin, xmax = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    q = (xf - xmin) / sc
    if mode == "floor":
        q = torch.floor(q)
    elif mode == "ceil":
        q = torch.ceil(q)
    else:
        q = torch.round(q)
    return (q.clamp(0.0, 15.0) * sc + xmin).to(x.dtype)


def load_wikitext_passages(tokenizer: Any, n_passages: int, seq_len: int, bos_id: int | None) -> list[torch.Tensor]:
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < n_passages * seq_len:
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    body_len = seq_len - (1 if bos_id is not None else 0)
    assert len(ids) >= n_passages * body_len, f"Need {n_passages * body_len} WikiText tokens, got {len(ids)}"
    out = []
    for i in range(n_passages):
        seg = ids[i * body_len : (i + 1) * body_len]
        if bos_id is not None:
            seg = [bos_id] + seg
        assert len(seg) == seq_len
        out.append(torch.tensor(seg, dtype=torch.long))
    return out


def compute_radar_stats(S: int, F_len: int, W: int, d_h: int, radar: str, k_unf: int, n_ir: int, B: int = 32, G: int = 64) -> dict[str, float]:
    T_hist = S + F_len + W
    N_b = F_len // B
    native_bytes = T_hist * 2 * d_h * 2
    sw_bytes = (S + W) * 2 * d_h * 2
    # Group-wise KIVI-4bit unfolded block bytes (including per-group K min/scale & per-token V min/scale)
    cold_k_per_tok = d_h * 0.5 + (2 * d_h * 2) / G
    cold_v_per_tok = d_h * 0.5 + 4
    unf_bytes = k_unf * B * (cold_k_per_tok + cold_v_per_tok)
    if radar == "window_only":
        r_bytes = 0.0
    elif radar == "random_blocks":
        r_bytes = 0.0
    elif radar in ("ir_centroid_raw", "ir_centroid_norm"):
        r_bytes = N_b * (n_ir * 0.5 + 4)
    elif radar in ("lab_ir_only_box", "content_ir_only_box"):
        r_bytes = N_b * (2 * n_ir * 0.5 + 8)
    else:
        r_bytes = N_b * (2 * d_h * 0.5 + 8)
    return dict(
        hot_vram_x=round(native_bytes / max(sw_bytes + r_bytes + unf_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
        radar_bytes_per_block=round(r_bytes / N_b, 1),
    )


def make_universal_radar_fwd(
    arch: str, radar: str, k_unf: int, inv_freq_gpu: torch.Tensor,
    S: int, F_len: int, W: int, n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    B: int = 32, exact_patched: bool = False,
):
    T_hist = S + F_len + W
    N_b = F_len // B
    rope_fn = modeling_qwen3.apply_rotary_pos_emb if arch == "qwen3" else modeling_llama.apply_rotary_pos_emb
    is_ir = (inv_freq_gpu * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)

    pos_blk = pos_fold.reshape(N_b, B)
    pos_bar = pos_blk.mean(dim=1)
    cos_rel, sin_rel = rope_cos_sin(inv_freq_gpu, pos_blk - pos_bar.unsqueeze(1))
    cos_neg_bar, sin_neg_bar = rope_cos_sin(inv_freq_gpu, -pos_bar)
    cos_bar, sin_bar = rope_cos_sin(inv_freq_gpu, pos_bar)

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

        k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
        out_prefix = F.scaled_dot_product_attention(
            q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True
        )

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]

        if exact_patched:
            sc = torch.matmul(q_dec.float(), k_exp.float().transpose(-2, -1)) * self.scaling
            sc[0, :, :, T_hist - 1 : T_hist - 1 + L_dec] += torch.triu(
                torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
            )
            out_dec = torch.matmul(F.softmax(sc, dim=-1).to(v_exp.dtype), v_exp)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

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

        if radar == "window_only" or k_unf == 0:
            probs = F.softmax(sc_sw, dim=-1).to(v_sw.dtype)
            out_dec = torch.matmul(probs, v_sw)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]
        k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=4, group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if radar == "random_blocks":
            gen = torch.Generator(device=q_dec.device)
            gen.manual_seed(1337 + int(getattr(self, "layer_idx", 0)))
            blk_score = torch.rand((n_kv, L_dec, N_b), device=q_dec.device, generator=gen)
        elif radar == "quest_lab_full_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2), mode="floor").float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2), mode="ceil").float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
        elif radar == "lab_ir_only_box":
            k_bf = torch.where(ir_mask.view(1, 1, 1, d_h), k_f_raw.float().reshape(n_kv, N_b, B, d_h), torch.zeros(1, device=q_dec.device))
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2), mode="floor").float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2), mode="ceil").float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
        elif radar == "content_ir_only_box":
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            k_rel = apply_rope(kp_bf, cos_rel.unsqueeze(0), sin_rel.unsqueeze(0))
            k_rel_ir = torch.where(ir_mask.view(1, 1, 1, d_h), k_rel, torch.zeros_like(k_rel))
            k_min = fake_quant_4bit_lastdim(k_rel_ir.amin(dim=2), mode="floor").float()
            k_max = fake_quant_4bit_lastdim(k_rel_ir.amax(dim=2), mode="ceil").float()
            scores_l = []
            c_nb = cos_neg_bar.view(1, 1, 1, N_b, d_h)
            s_nb = sin_neg_bar.view(1, 1, 1, N_b, d_h)
            kmin_e = k_min.view(n_kv, 1, 1, N_b, d_h)
            kmax_e = k_max.view(n_kv, 1, 1, N_b, d_h)
            for ls in range(0, L_dec, 8):
                le = min(L_dec, ls + 8)
                qc = q_dec_g[:, :, ls:le, :].unsqueeze(3)
                qc_rot = (qc * c_nb) + (rotate_half(qc) * s_nb)
                qp = F.relu(qc_rot); qn = qc_rot - qp
                ub = ((qp * kmax_e) + (qn * kmin_e)).sum(dim=-1) * self.scaling
                scores_l.append(ub.amax(dim=1))
            blk_score = torch.cat(scores_l, dim=1)
        elif radar in ("ir_centroid_raw", "ir_centroid_norm"):
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            if radar == "ir_centroid_norm":
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
                norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
            else:
                kc_bar = kp_bf.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
            k_ir = torch.where(ir_mask.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_4bit_lastdim(k_ir, mode="nearest").float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
        else:
            raise ValueError(radar)

        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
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


def run_one_model(tag: str, device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    if tag == "llama":
        model_id, arch = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "llama"
    else:
        model_id, arch = "Qwen/Qwen3-8B", "qwen3"

    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    print(f"=== GATE 11A-v2 OPUS-HARDENED ZERO-LEAKAGE RADAR ({model_id}, T_hist={T_hist}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bos_id = tokenizer.bos_token_id  # Llama has <|begin_of_text|>; Qwen3 has None
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    n_ir = int(((inv_freq * 31.0) < (math.pi / 2.0)).sum().item()) * 2
    attn_cls = modeling_qwen3.Qwen3Attention if arch == "qwen3" else modeling_llama.LlamaAttention

    passages = load_wikitext_passages(tokenizer, n_passages=6, seq_len=T_hist + T_eval, bos_id=bos_id)

    # X2 EXACTNESS CHECK: Verify patched forward matches original forward within BF16 tolerance on 16K!
    with torch.inference_mode():
        l_orig = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    exact_fwd = make_universal_radar_fwd(arch, "window_only", 0, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, exact_patched=True)
    with patch.object(attn_cls, "forward", exact_fwd):
        with torch.inference_mode():
            l_patch = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    max_diff = float((l_orig - l_patch).abs().max().item())
    mean_diff = float((l_orig - l_patch).abs().mean().item())
    tgt0 = passages[0][T_hist : T_hist + T_eval].cpu()
    nll_orig = float(F.cross_entropy(l_orig, tgt0).item())
    nll_patch = float(F.cross_entropy(l_patch, tgt0).item())
    kl_patch = float((F.softmax(l_orig, dim=-1) * (F.log_softmax(l_orig, dim=-1) - F.log_softmax(l_patch, dim=-1))).sum(dim=-1).mean().item())
    print(f"  [X2 EXACTNESS CHECK] max|Δlogit|={max_diff:.5f}, mean={mean_diff:.6f}, ΔNLL={nll_patch-nll_orig:+.6f}, KL={kl_patch:.6f} (BOS={bos_id})", flush=True)
    assert abs(nll_patch - nll_orig) < 0.01 and kl_patch < 0.01, f"Patched forward mismatch! ΔNLL={nll_patch-nll_orig}, KL={kl_patch}"

    rng = np.random.default_rng(137)

    # Build BOTH STRICT zero-leakage probes (question ENTIRELY in decode tier >= T_hist!)
    # AND standard Quest-style probes (question in prefill window) so we directly quantify X1!
    strict_1n, quest_1n = [], []
    for i in range(10):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        base_h = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.05 + 0.90 * i / 9.0) * (F_len - len(n_ids) - 128))
        base_h = base_h[:ins] + n_ids + base_h[ins + len(n_ids) :]
        # STRICT: question sits STRICTLY AFTER T_hist (zero exact prefill attention to needle!)
        strict_1n.append((torch.tensor(base_h + q_ids + a_ids, dtype=torch.long), len(a_ids)))
        # QUEST-STYLE: question sits at end of T_hist (inside exact window W)
        qh = base_h[: T_hist - len(q_ids)] + q_ids
        quest_1n.append((torch.tensor(qh + a_ids, dtype=torch.long), len(a_ids)))

    strict_3n = []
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

    strict_decoy = []
    for i in range(10):  # All 10 decoy slots evenly covered (fixes Opus P2!)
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
            tgt = tok[-al:].cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    eq1 = eval_probes(quest_1n)
    es1 = eval_probes(strict_1n)
    es3 = eval_probes(strict_3n)
    esd = eval_probes(strict_decoy)
    print(f"  EXACT BASELINE: Quest-1N={100*eq1:5.1f}% | STRICT-1N={100*es1:5.1f}% | STRICT-3N={100*es3:5.1f}% | STRICT-10DECOY={100*esd:5.1f}% | WT_NLL={np.mean([x[3] for x in exact_wt]):.4f}", flush=True)

    configs = [
        ("window_only", 0),
        ("random_blocks", 4),
        ("quest_lab_full_box", 4),
        ("lab_ir_only_box", 4),
        ("content_ir_only_box", 4),
        ("ir_centroid_norm", 4),
        ("ir_centroid_raw", 4),
        ("ir_centroid_norm", 8),
        ("content_ir_only_box", 8),
    ]
    arms_out = dict(
        exact_full_kv=dict(
            quest_1n=eq1, strict_1n=es1, strict_3n=es3, strict_decoy10=esd,
            wt_delta_nll=0.0, wt_kl=0.0, exact_check_max_logit_diff=round(max_diff, 5),
        )
    )
    for radar, k_u in configs:
        ta = time.time()
        st = compute_radar_stats(S, F_len, W, d_h, radar, k_u, n_ir)
        fwd = make_universal_radar_fwd(arch, radar, k_u, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold)
        with patch.object(attn_cls, "forward", fwd):
            aq1 = eval_probes(quest_1n)
            as1 = eval_probes(strict_1n)
            as3 = eval_probes(strict_3n)
            asd = eval_probes(strict_decoy)
            dnlls, kls = [], []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                ep, elp, tgt, enll = exact_wt[pi]
                dnlls.append(float(F.cross_entropy(l, tgt).item()) - enll)
                kls.append(float((ep * (elp - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item()))
        key = f"{radar}_k{k_u}"
        arms_out[key] = dict(
            **st,
            quest_1n=round(aq1, 4), strict_1n=round(as1, 4), strict_3n=round(as3, 4), strict_decoy10=round(asd, 4),
            wt_delta_nll=round(float(np.mean(dnlls)), 5), wt_kl=round(float(np.mean(kls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {key:26s} | hot={st['hot_vram_x']:5.1f}x ({st['radar_bytes_per_block']:5.1f}B/blk) | "
            f"Q-1N={100*aq1:5.1f}% | S-1N={100*as1:5.1f}% | S-3N={100*as3:5.1f}% | S-DEC={100*asd:5.1f}% | "
            f"WT ΔNLL={np.mean(dnlls):+.4f} KL={np.mean(kls):.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )
    del model; gc.collect(); torch.cuda.empty_cache()
    out = dict(
        model_id=model_id, arch=arch, bos_id=bos_id, T_hist=T_hist, ir_dims=n_ir,
        kivi_group_size=64, outward_box_rounding=True, exact_check_max_logit_diff=round(max_diff, 5),
        elapsed_sec=round(time.time() - t0, 1), arms=arms_out,
    )
    out_p = Path(f"/content/gate11a_v2_strict_radar_{tag}.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_target = os.environ.get("GATE11A_MODEL", "").strip().lower()
    if env_target in ("llama", "qwen3", "both"):
        target = env_target
    elif len(sys.argv) > 1 and sys.argv[1] in ("llama", "qwen3", "both"):
        target = sys.argv[1]
    else:
        target = "llama"
    print(f"[Gate 11A-v2] target={target!r}", flush=True)
    if target == "both":
        run_one_model("llama", device)
        run_one_model("qwen3", device)
    else:
        run_one_model(target, device)


if __name__ == "__main__":
    main()
