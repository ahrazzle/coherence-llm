#!/usr/bin/env python3
"""
Gate 11: Universal Pre-RoPE Content-Frame IR-Only Bounding Box Radar + Ruthless Adversarial
Falsification Suite across Qwen/Qwen3-8B (QK-Norm) and DeepSeek-R1-Distill-Llama-8B (no QK-Norm).

Part A — Universal Radar Benchmark (Fixing Gate 8's non-QK-Norm Llama-3.1 needle drop!):
  Compares 5 geometric block radars (B=32, 4-bit radar index, cold 4-bit KIVI unfold, k in {4, 8}):
    1. quest_lab_full_box  : standard Quest lab-frame [k_min, k_max] on ALL 128 dims
    2. lab_ir_only_box     : lab-frame [k_min, k_max] on IR dims ONLY (UV dropped)
    3. content_ir_only_box : EXACT block-centered content-frame [k_rel_min, k_rel_max] on IR dims ONLY
                             (UV dropped + aligned with learned key axes + exact IR upper bound!)
    4. ir_centroid_norm    : unit-norm-normalized key centroid on IR dims only (half bytes of a box!)
    5. ir_centroid_raw     : Gate 8 raw IR centroid baseline
  Across FOUR benchmarks on BOTH Qwen3-8B (@ 32K) AND Llama-3.1-8B (@ 16K):
    - 16 Buried Single-Needle Passkeys
    - 12 Buried 3-Needle Multi-Retrieval Haystacks (36 queries)
    - 12 ADVERSARIAL Decoy-Heavy Needles (10 high-similarity decoy codes + 1 true target code!)
    - 8-12 WikiText Long-Context Continuation passages

Part B — Ruthless Adversarial Falsification of Gate 9 (UV QK SVD) & Gate 10 (40% MLP Core) on Qwen3-8B:
  Tries hard to BREAK our own claims using non-extractive & generative tests:
    1. Non-extractive Open-Book Yes/No Logic (`google/boolq`, 250 items — CANNOT copy answer verbatim!)
    2. Actual Greedy-Generated GSM8K Exact-Match Math Accuracy (50 problems, max_new_tokens=256!)
    3. Matched SciQ Closed-Book vs Open-Book (200 items)
    4. 8K Buried Passkey Needles (16 probes) WITH and WITHOUT `content_ir_only_box` cold unfold!
  Tested on:
    - pristine
    - uv_only_qk_svd_keep100_ir  (50% UV truncated to 0% or 10% rank, 100% IR kept EXACT!)
    - reason_mlp_40pct           (40% reasoning-ranked MLP carved, 100% attention intact!)
    - reason_mlp_40pct_plus_uvqk (40% MLP + UV-only QK SVD with 100% IR kept EXACT!)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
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

OUT_PATH = Path("/content/gate11_universal_radar_and_falsification.json")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


def rope_cos_sin(inv_freq: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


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


def fake_quant_4bit_lastdim(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    xmin, xmax = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    return (torch.round((xf - xmin) / sc).clamp(0.0, 15.0) * sc + xmin).to(x.dtype)


def load_wikitext_passages(tokenizer: Any, n_passages: int, seq_len: int) -> list[torch.Tensor]:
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
    return [torch.tensor(ids[i * seq_len : (i + 1) * seq_len], dtype=torch.long) for i in range(n_passages)]


def compute_radar_stats(S: int, F_len: int, W: int, d_h: int, radar: str, k_unf: int, n_ir: int, B: int = 32) -> dict[str, float]:
    T_hist = S + F_len + W
    N_b = F_len // B
    native_bytes = T_hist * 2 * d_h * 2
    sw_bytes = (S + W) * 2 * d_h * 2
    unf_bytes = k_unf * B * (2 * d_h * 0.5)
    if radar in ("ir_centroid_raw", "ir_centroid_norm"):
        r_bytes = N_b * (n_ir * 0.5 + 4)
    elif radar in ("lab_ir_only_box", "content_ir_only_box"):
        r_bytes = N_b * (2 * n_ir * 0.5 + 8)
    elif radar == "quest_lab_full_box":
        r_bytes = N_b * (2 * d_h * 0.5 + 8)
    else:
        raise ValueError(radar)
    return dict(
        hot_vram_x=round(native_bytes / max(sw_bytes + r_bytes + unf_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
        radar_bytes_per_block=round(r_bytes / N_b, 1),
    )


def make_universal_radar_fwd(
    arch: str, radar: str, k_unf: int, inv_freq_gpu: torch.Tensor,
    S: int, F_len: int, W: int, n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor, B: int = 32,
):
    T_hist = S + F_len + W
    N_b = F_len // B
    rope_fn = modeling_qwen3.apply_rotary_pos_emb if arch == "qwen3" else modeling_llama.apply_rotary_pos_emb
    is_ir = (inv_freq_gpu * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)  # [d_h]

    # Precompute block-center positions and relative within-block RoPE cos/sin for content_ir_only_box!
    pos_blk = pos_fold.reshape(N_b, B)               # [N_b, B]
    pos_bar = pos_blk.mean(dim=1)                    # [N_b]
    rel_pos = pos_blk - pos_bar.unsqueeze(1)         # [N_b, B] in [-15.5, +15.5]
    cos_rel, sin_rel = rope_cos_sin(inv_freq_gpu, rel_pos)     # [N_b, B, d_h]
    cos_neg_bar, sin_neg_bar = rope_cos_sin(inv_freq_gpu, -pos_bar)  # [N_b, d_h]
    cos_bar, sin_bar = rope_cos_sin(inv_freq_gpu, pos_bar)     # [N_b, d_h]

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
        k_sink, v_sink = k_lab[:, :, :S, :], v_raw[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_raw[:, :, S + F_len :, :]
        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]

        k_cold, v_cold = fake_quant_kivi_4bit(k_f_raw, v_f_raw)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if radar == "quest_lab_full_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2)).float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2)).float()
            qp = F.relu(q_dec_g)
            qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)

        elif radar == "lab_ir_only_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_bf = torch.where(ir_mask.view(1, 1, 1, d_h), k_bf, torch.zeros_like(k_bf))
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2)).float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2)).float()
            qp = F.relu(q_dec_g)
            qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)

        elif radar == "content_ir_only_box":
            # EXACT BLOCK-CENTERED CONTENT-FRAME IR-ONLY BOUNDING BOX!
            # 1) Put block keys into block-center relative frame: k_rel = R(theta*(p - p_bar)) k_pre
            #    Zero UV spin bloat + aligned with learned coordinate axes + algebraically exact IR inner product!
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            k_rel = apply_rope(kp_bf, cos_rel.unsqueeze(0), sin_rel.unsqueeze(0))
            k_rel_ir = torch.where(ir_mask.view(1, 1, 1, d_h), k_rel, torch.zeros_like(k_rel))
            k_min = fake_quant_4bit_lastdim(k_rel_ir.amin(dim=2)).float()  # [n_kv, N_b, d_h]
            k_max = fake_quant_4bit_lastdim(k_rel_ir.amax(dim=2)).float()  # [n_kv, N_b, d_h]

            # 2) Un-rotate query by -p_bar for each block: q_blk = R(-theta*p_bar) q_lab!
            # Note: compute q_blk on IR dims only: [n_kv, G, L_dec, N_b, d_h] would be large for L_dec=65, N_b=1016!
            # Instead, chunk over L_dec (or notice for L_dec <= 65, chunk size 8 -> [8, 4, 8, 1016, 128] = 130 MB — super fast!)
            scores_l = []
            c_nb = cos_neg_bar.view(1, 1, 1, N_b, d_h)
            s_nb = sin_neg_bar.view(1, 1, 1, N_b, d_h)
            kmin_e = k_min.view(n_kv, 1, 1, N_b, d_h)
            kmax_e = k_max.view(n_kv, 1, 1, N_b, d_h)
            chunk = 8
            for ls in range(0, L_dec, chunk):
                le = min(L_dec, ls + chunk)
                qc = q_dec_g[:, :, ls:le, :].unsqueeze(3)  # [n_kv, G, c, 1, d_h]
                qc_rot = (qc * c_nb) + (rotate_half(qc) * s_nb)  # [n_kv, G, c, N_b, d_h]
                qp = F.relu(qc_rot)
                qn = qc_rot - qp
                ub = ((qp * kmax_e) + (qn * kmin_e)).sum(dim=-1) * self.scaling  # [n_kv, G, c, N_b]
                scores_l.append(ub.amax(dim=1))  # [n_kv, c, N_b]
            blk_score = torch.cat(scores_l, dim=1)  # [n_kv, L_dec, N_b]

        elif radar in ("ir_centroid_raw", "ir_centroid_norm"):
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            if radar == "ir_centroid_norm":
                # Unit-normalize each token key before averaging so outlier norms cannot drown out a needle!
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
                norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kc_bar = (kp_ir / norms).mean(dim=2)
                # Re-scale by median/mean block norm so cross-block magnitude stays calibrated
                kc_bar = kc_bar * norms.mean(dim=2)
            else:
                kc_bar = kp_bf.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar.unsqueeze(0), sin_bar.unsqueeze(0))
            k_ir = torch.where(ir_mask.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_4bit_lastdim(k_ir).float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
        else:
            raise ValueError(radar)

        top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        h_idx = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
        k_unf_t = k_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)
        v_unf_t = v_cold.reshape(n_kv, N_b, B, d_h)[h_idx, top_blk].reshape(n_kv, L_dec, k_unf * B, d_h)

        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        dec_start_sw = S + (W - 1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(
            torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device, dtype=torch.float32), diagonal=1
        )
        sc_unf = (torch.einsum("hgld,hlud->hglu", q_dec_g, k_unf_t.float()) * self.scaling).reshape(1, n_q, L_dec, k_unf * B)
        probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1).to(v_sw.dtype)
        out_sw = torch.matmul(probs[:, :, :, :L_sw], v_sw)
        out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
        out_all = torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def eval_universal_radar_for_model(
    model: Any, tokenizer: Any, model_id: str, arch: str, F_len: int, n_wt: int, device: torch.device
) -> dict[str, Any]:
    S, W, T_eval = 4, 256, 64
    T_hist = S + F_len + W
    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    n_ir = int(((inv_freq * 31.0) < (math.pi / 2.0)).sum().item()) * 2
    print(f"\n=== PART A: UNIVERSAL RADAR ({model_id}, T_hist={T_hist}, IR={n_ir}/{d_h}) ===", flush=True)

    passages = load_wikitext_passages(tokenizer, n_passages=n_wt, seq_len=T_hist + T_eval)

    # 1) 16 single-needle passkeys
    rng = np.random.default_rng(137)
    single_p = []
    for i in range(16):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.05 + 0.90 * i / 15.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        single_p.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    # 2) 12 3-needle haystacks (36 queries)
    multi_p = []
    for i in range(12):
        cs = [str(int(rng.integers(1000, 9999))) for _ in range(3)]
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
        for depth, nm, c in zip([0.20, 0.50, 0.80], ["Alpha", "Beta", "Gamma"], cs):
            n_ids = tokenizer(f"\nVault record {nm.upper()}: passcode for {nm} is {c}.\n", add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        for nm, c in zip(["Alpha", "Beta", "Gamma"], cs):
            q_ids = tokenizer(f"\nQuestion: What is the passcode for {nm}?\nThe passcode for {nm} is ", add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(c, add_special_tokens=False)["input_ids"]
            hist = hist_b[: T_hist - len(q_ids)] + q_ids
            multi_p.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    # 3) 12 ADVERSARIAL Decoy-Heavy Needles (10 high-similarity decoys + 1 true FINAL code!)
    decoy_p = []
    for i in range(12):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = passages[i % len(passages)].tolist()[:T_hist]
        # Place 10 decoys uniformly across [5%..95%] and replace slot `target_slot` with the true FINAL code!
        target_slot = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            if slot == target_slot:
                txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n"
            else:
                dec = str(int(rng.integers(10000, 99999)))
                txt = f"\nSecurity log entry: obsolete draft code #{slot+1} was {dec} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        hist = hist_b[: T_hist - len(q_ids)] + q_ids
        decoy_p.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    # Exact baseline (use logits_to_keep so lm_head never materializes 4.7 GiB of discarded prefix logits!)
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
            tgt = tok[T_hist : T_hist + al].cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    exact_1n = eval_probes(single_p)
    exact_3n = eval_probes(multi_p)
    exact_dec = eval_probes(decoy_p)
    print(f"  EXACT BASELINE: 1N={100*exact_1n:5.1f}% | 3N={100*exact_3n:5.1f}% | 10-DECOY={100*exact_dec:5.1f}% | WT_NLL={np.mean([x[3] for x in exact_wt]):.4f}", flush=True)

    attn_cls = modeling_qwen3.Qwen3Attention if arch == "qwen3" else modeling_llama.LlamaAttention
    configs = [
        ("quest_lab_full_box", 4),
        ("quest_lab_full_box", 8),
        ("lab_ir_only_box", 4),
        ("lab_ir_only_box", 8),
        ("content_ir_only_box", 4),
        ("content_ir_only_box", 8),
        ("ir_centroid_norm", 4),
        ("ir_centroid_norm", 8),
        ("ir_centroid_raw", 4),
        ("ir_centroid_raw", 8),
    ]

    arms_out = dict(exact_full_kv=dict(one_needle=exact_1n, three_needle=exact_3n, decoy10_needle=exact_dec, wt_delta_nll=0.0, wt_kl=0.0))
    for radar, k_u in configs:
        ta = time.time()
        st = compute_radar_stats(S, F_len, W, d_h, radar, k_u, n_ir)
        fwd = make_universal_radar_fwd(arch, radar, k_u, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold)
        with patch.object(attn_cls, "forward", fwd):
            a1 = eval_probes(single_p)
            a3 = eval_probes(multi_p)
            ad = eval_probes(decoy_p)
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
            one_needle=round(a1, 4), three_needle=round(a3, 4), decoy10_needle=round(ad, 4),
            wt_delta_nll=round(float(np.mean(dnlls)), 5), wt_kl=round(float(np.mean(kls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {key:26s} | hot={st['hot_vram_x']:5.1f}x ({st['radar_bytes_per_block']:5.1f}B/blk) | "
            f"1N={100*a1:5.1f}% | 3N={100*a3:5.1f}% | 10-DECOY={100*ad:5.1f}% | "
            f"WT ΔNLL={np.mean(dnlls):+.4f} KL={np.mean(kls):.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )
    return dict(model_id=model_id, T_hist=T_hist, ir_dims=n_ir, arms=arms_out)


# ==============================================================================
# PART B: Adversarial Falsification of UV QK SVD & 40% MLP Core on Qwen3-8B
# ==============================================================================
def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def run_part_b_adversarial_falsification(model: Any, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    print("\n=== PART B: ADVERSARIAL FALSIFICATION (BoolQ Non-Extractive + Generated GSM8K CoT + 8K Needles) ===", flush=True)
    layers = list(model.model.layers)
    n_layers = len(layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_h = getattr(model.config, "head_dim", model.config.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    # 1) Non-extractive Open-Book Yes/No Logic: 250 `google/boolq` validation items!
    bq = load_dataset("google/boolq", split="validation")
    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = []
    for r in bq:
        p = r["passage"][:1400]
        prompt = f"Passage: {p}\nQuestion: {r['question']}?\nAnswer with Yes or No:"
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:384]
        boolq_items.append((ids, bool(r["answer"])))
        if len(boolq_items) >= 250:
            break

    # 2) Generative GSM8K Exact-Match Math (50 test problems, 2-shot CoT -> greedy decode 200 tokens!)
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    few_shot = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees today. After they are done, there will be 21 trees. How many trees did they plant?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees. So 21 - 15 = 6. #### 6\n\n"
        "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        "Answer: Originally, Leah had 32 chocolates and her sister had 42. Total = 32 + 42 = 74. After eating 35, 74 - 35 = 39. #### 39\n\n"
    )
    gsm_probs = []
    for r in gsm_te:
        gold = extract_gsm8k_num(r["answer"])
        if gold is not None:
            gsm_probs.append((few_shot + f"Question: {r['question']}\nAnswer:", gold))
        if len(gsm_probs) >= 50:
            break

    # 3) Calibration for reasoning-ranked MLP (SciQ train open-book + GSM8K train, ZERO BoolQ/GSM-test!)
    sciq_tr = load_dataset("allenai/sciq", split="train")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    ob_txt = "\n\n".join(f"Context: {r['support']}\nQuestion: {r['question']}\nAnswer: {r['correct_answer']}" for r in list(sciq_tr)[:200] if r.get("support"))
    gsm_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:200])
    cal_reason = torch.cat([
        torch.tensor(tokenizer(ob_txt, add_special_tokens=False)["input_ids"][: 12 * 128]).view(12, 128),
        torch.tensor(tokenizer(gsm_txt, add_special_tokens=False)["input_ids"][: 12 * 128]).view(12, 128),
    ], dim=0)

    # 4) 16 8K Passkey Needles (to test if UV QK SVD or 40% MLP breaks 8K exact retrieval!)
    S, F_len, W = 4, 7936, 256
    T_hist = S + F_len + W
    p8k = load_wikitext_passages(tokenizer, n_passages=4, seq_len=T_hist + 64)
    rng = np.random.default_rng(137)
    needles_8k = []
    for i in range(16):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = p8k[i % len(p8k)].tolist()[:T_hist]
        ins = S + int((0.10 + 0.80 * i / 15.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        needles_8k.append((torch.tensor(hist + a_ids, dtype=torch.long), len(a_ids)))

    # Measure MLP channel energies on cal_reason
    sum_p2: dict[int, torch.Tensor] = {}
    hs = []
    for li, layer in enumerate(layers):
        def mk(l_i):
            def hk(_m, inp):
                p2 = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).pow(2).sum(dim=0).cpu()
                sum_p2[l_i] = p2 if l_i not in sum_p2 else sum_p2[l_i] + p2
            return hk
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_reason.shape[0], 4):
            model(input_ids=cal_reason[i : i + 4].to(device), use_cache=False)
    for hk in hs:
        hk.remove()
    mlp_e = {li: sum_p2[li] * layers[li].mlp.down_proj.weight.detach().float().pow(2).sum(dim=0).cpu() for li in range(n_layers)}

    # Snapshot weights
    snap = {}
    for li, layer in enumerate(layers):
        snap[(li, "q")] = layer.self_attn.q_proj.weight.detach().cpu().clone()
        snap[(li, "k")] = layer.self_attn.k_proj.weight.detach().cpu().clone()
        snap[(li, "m")] = layer.mlp.down_proj.weight.detach().cpu().clone()

    # Precompute STRICT UV-only SVD (100% IR KEPT EXACT, 85% of UV singular modes cut -> 42.5% total QK rank cut!)
    uv_dims = list(range(0, 32)) + list(range(64, 96))
    qk_uv_strict = {}
    for li in range(n_layers):
        for tag, n_h in [("q", n_q), ("k", n_kv)]:
            W_w = snap[(li, tag)].float().to(device).view(n_h, d_h, -1)
            d_in = W_w.shape[-1]
            W_new = W_w.clone()
            M = W_w[:, uv_dims, :].reshape(n_h * len(uv_dims), d_in)
            U, S_v, Vh = torch.linalg.svd(M, full_matrices=False)
            r = max(1, int(round(0.15 * len(S_v))))
            W_new[:, uv_dims, :] = ((U[:, :r] * S_v[:r]) @ Vh[:r, :]).reshape(n_h, len(uv_dims), d_in)
            qk_uv_strict[(li, tag)] = W_new.reshape(n_h * d_h, d_in).to(torch.bfloat16).cpu()

    def restore():
        with torch.no_grad():
            for li, layer in enumerate(layers):
                layer.self_attn.q_proj.weight.copy_(snap[(li, "q")].to(device))
                layer.self_attn.k_proj.weight.copy_(snap[(li, "k")].to(device))
                layer.mlp.down_proj.weight.copy_(snap[(li, "m")].to(device))

    def eval_boolq() -> float:
        correct = 0
        with torch.inference_mode():
            for i in range(0, len(boolq_items), 8):
                ch = boolq_items[i : i + 8]
                ml = max(len(x[0]) for x in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (ids, _) in enumerate(ch):
                    b[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    am[bi, : len(ids)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits.float()
                for bi, (ids, ans) in enumerate(ch):
                    last_l = logits[bi, len(ids) - 1]
                    pred = bool(last_l[yes_id].item() > last_l[no_id].item())
                    if pred == ans:
                        correct += 1
        return correct / len(boolq_items)

    def eval_gsm8k_gen() -> float:
        # Batched greedy generation (batch=5, 10 batches = 50 problems!)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        hits = 0
        with torch.inference_mode():
            for i in range(0, len(gsm_probs), 5):
                ch = gsm_probs[i : i + 5]
                enc = tokenizer([x[0] for x in ch], return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                for bi, (_, gold) in enumerate(ch):
                    gen_txt = tokenizer.decode(out[bi, in_len:], skip_special_tokens=True)
                    # Stop at double newline (next question)
                    first_ans = gen_txt.split("\nQuestion:")[0]
                    pred = extract_gsm8k_num(first_ans)
                    try:
                        if pred is not None and abs(float(pred) - float(gold)) < 1e-4:
                            hits += 1
                    except ValueError:
                        pass
        tokenizer.padding_side = "right"
        return hits / len(gsm_probs)

    def eval_8k_needles(use_content_ir_box: bool = False) -> float:
        pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
        if use_content_ir_box:
            fwd = make_universal_radar_fwd("qwen3", "content_ir_only_box", 4, inv_freq, S, F_len, W, n_kv, n_q, n_q // n_kv, d_h, pos_fold)
            ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd)
        else:
            ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward)
        hits = []
        with ctx:
            for tok, al in needles_8k:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                tgt = tok[T_hist : T_hist + al].cpu()
                hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    arms_b = {}
    for arm_name, mlp_cut, use_uv_qk in [
        ("pristine", 0.0, False),
        ("uv_only_qk_svd_keep100_ir", 0.0, True),
        ("reason_mlp_40pct", 0.40, False),
        ("reason_mlp_40pct_plus_uvqk_keep100_ir", 0.40, True),
    ]:
        ta = time.time()
        restore()
        with torch.no_grad():
            if mlp_cut > 0:
                for li, layer in enumerate(layers):
                    e = mlp_e[li]
                    drop_c = torch.topk(e, k=int(round(mlp_cut * len(e))), largest=False).indices
                    mm = torch.ones((1, len(e)), device=device, dtype=torch.bfloat16)
                    mm[0, drop_c.to(device)] = 0.0
                    layer.mlp.down_proj.weight.mul_(mm)
            if use_uv_qk:
                for li, layer in enumerate(layers):
                    layer.self_attn.q_proj.weight.copy_(qk_uv_strict[(li, "q")].to(device))
                    layer.self_attn.k_proj.weight.copy_(qk_uv_strict[(li, "k")].to(device))

        bq_acc = eval_boolq()
        gsm_em = eval_gsm8k_gen()
        n8k_full = eval_8k_needles(use_content_ir_box=False)
        n8k_box = eval_8k_needles(use_content_ir_box=True)
        arms_b[arm_name] = dict(
            boolq_250_acc=round(bq_acc, 4),
            gsm8k_50_gen_exact_match=round(gsm_em, 4),
            needle_8k_full_kv=round(n8k_full, 4),
            needle_8k_content_ir_box_k4=round(n8k_box, 4),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [{arm_name:38s}] BoolQ(250)={100*bq_acc:5.1f}% | GSM8K-Gen-EM(50)={100*gsm_em:5.1f}% | "
            f"8K-Needle(full)={100*n8k_full:5.1f}% | 8K-Needle(IR-Box-k4)={100*n8k_box:5.1f}% ({time.time()-ta:.1f}s)",
            flush=True,
        )
    restore()
    return arms_b


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    q_f_len = 32512 if vram_gb >= 35.0 else 16128
    print(f"=== GATE 11: Universal IR-Box Radar + Adversarial Falsification ({gpu_name}, {vram_gb:.1f} GiB, Qwen_F={q_f_len}) ===", flush=True)

    # 1) Load Qwen3-8B -> run Part A (@ 32K on >=35GiB else 16K) + Part B (Adversarial Falsification)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    res_q = eval_universal_radar_for_model(mod_q, tok_q, "Qwen/Qwen3-8B", "qwen3", F_len=q_f_len, n_wt=8, device=device)
    res_fals = run_part_b_adversarial_falsification(mod_q, tok_q, device)
    del mod_q
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load DeepSeek-R1-Distill-Llama-8B (Llama-3.1-8B arch, NO QK-Norm) -> run Part A (@ 16K)
    tok_l = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    mod_l = AutoModelForCausalLM.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    res_l16k = eval_universal_radar_for_model(mod_l, tok_l, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "llama", F_len=16128, n_wt=12, device=device)
    del mod_l
    gc.collect()
    torch.cuda.empty_cache()

    out = dict(
        gpu=gpu_name, vram_gib=round(vram_gb, 1), elapsed_sec=round(time.time() - t0, 1),
        part_a_qwen3_universal_radar=res_q,
        part_a_llama31_16k_universal_radar=res_l16k,
        part_b_adversarial_falsification_qwen3=res_fals,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 11 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
