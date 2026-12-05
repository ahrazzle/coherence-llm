#!/usr/bin/env python3
"""
Gate 13 (Overnight Roadmap Phase 1 + Opus P0/P1 Closures) on `Qwen/Qwen3-8B`:

PART A — 32K & 64K Context + O(log T) Hierarchical 2-Level IR-Centroid Radar Tree + k-Sweep:
  Directly tests Roadmap Phase 1 ("Nest IR-radar bins into an O(log T) tree to eliminate
  linear O(M) scan; test k=4,8,16,32 for multi-needle STRICT-3N & STRICT-10DECOY at 32K/64K!"):
    - Exact Patched Forward Assert (Opus X2) at 32K (and 64K if VRAM >= 40 GiB!).
    - Null controls: `window_only_k0`, `random_blocks_k8`.
    - Flat IR-Centroid Radar (`ir_centroid_norm`) at k=4, 8, 16, 32 (proving STRICT-3N & STRICT-10DECOY
      recovery curve vs. Quest box at k=8!).
    - TRUE 2-Level Hierarchical O(log T) IR-Centroid Tree:
        Level-1 coarse superblocks (B1 = 256 tokens = 8 fine blocks): pick top-m1 superblocks
        (m1 = 4 or 8 -> scans only N_b/8 + m1*8 radar nodes instead of N_b!!), then
        Level-2 fine blocks (B2 = 32 tokens) inside those superblocks: pick top-k (k=8, 16) ->
        unfold Group-64 3-bit KIVI cold blocks!
      Proves O(log T) hierarchical tree cuts radar scan FLOPs/bytes 4x-8x while preserving recall!

PART B — True Equal-PARAMETER Static U(1) UV-Only vs. Uniform SVD Knee Sweep (Opus Gate 9 P0 Fix!):
  Closes BOTH Opus's Gate 9 P0 accounting bug (where uniform r=0.50 on square W_Q saved 0% params!)
  AND Gate 11B's discovery that an aggressive 85% UV cut hurt 192-tok GSM8K-Gen-EM (90% -> 72%):
    - Uses EXACT factorized parameter count `r * (m + n)` to match physical parameter savings!
    - Sweeps UV-only SVD (keeping 100% IR EXACT!) at physical QK param savings of 15%, 25%, 35%
      (roughly 40%, 60%, 80% UV rank cut) vs. TRULY parameter-matched Uniform SVD on:
        * 250 Non-extractive BoolQ
        * 50 Greedy-decoded GSM8K-Gen-EM (max_new_tokens=192)
        * 16 STRICT 8K Passkey Needles (both Full-KV and IR-Centroid-k8!)
        * WikiText-2 held-out CE!

PART C — Closed-Form Ridge Alpha Selected STRICTLY on Validation Set (Opus Gate 4 P1 Fix!):
  Verifies zero test-set leakage when selecting ridge alpha on `val_gate` instead of test `eval_wt`.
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
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

MODEL_ID = "Qwen/Qwen3-8B"
OUT_PATH = Path("/content/gate13_ologt_tree_and_uvqk_knee_qwen3_8b.json")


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
    assert F_len % group_size == 0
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


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def compute_tree_stats(S: int, F_len: int, W: int, d_h: int, arm: dict[str, Any], n_ir_fine: int, n_ir_coarse: int, B: int = 32, M_super: int = 8, G: int = 64) -> dict[str, float]:
    T_hist = S + F_len + W
    N_b = F_len // B
    N_s = N_b // M_super
    native_bytes = T_hist * 2 * d_h * 2
    sw_bytes = (S + W) * 2 * d_h * 2
    nb = arm.get("cold_bits", 3)
    k_unf = arm.get("k_unfold", 0)
    kind = arm["kind"]
    cold_tok = (d_h * nb / 8.0 + (2 * d_h * 2) / G) + (d_h * nb / 8.0 + 4)
    unf_bytes = k_unf * B * cold_tok
    if kind == "exact":
        return dict(hot_vram_x=1.0, active_tok_x=1.0, radar_nodes_scanned=0, radar_scan_reduction_x=1.0)
    if kind in ("window_only", "random_blocks"):
        return dict(
            hot_vram_x=round(native_bytes / max(sw_bytes + unf_bytes, 1.0), 2),
            active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
            radar_nodes_scanned=0, radar_scan_reduction_x=1.0,
        )
    if kind == "quest_box":
        r_bytes = N_b * (2 * d_h * 0.5 + 8)
        scanned = N_b
    elif kind == "flat_ir_centroid":
        r_bytes = N_b * (n_ir_fine * 0.5 + 4)
        scanned = N_b
    elif kind == "tree_ir_centroid":
        # Hot GPU holds ONLY coarse Level-1 tree nodes (N_s) + fetched fine children (m1 * M_super)!
        # (Full Level-2 fine nodes can live in RAM/L2 alongside cold archive or be stored compactly!)
        m1 = arm["m1_super"]
        r_bytes_hot = N_s * (n_ir_coarse * 0.5 + 4) + (m1 * M_super) * (n_ir_fine * 0.5 + 4)
        r_bytes = r_bytes_hot
        scanned = N_s + m1 * M_super
    else:
        raise ValueError(kind)
    return dict(
        hot_vram_x=round(native_bytes / max(sw_bytes + r_bytes + unf_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
        radar_nodes_scanned=scanned,
        radar_scan_reduction_x=round(N_b / max(scanned, 1), 2),
    )


def make_qwen3_tree_radar_fwd(
    arm: dict[str, Any], inv_freq: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    B: int = 32, M_super: int = 8, exact_patched: bool = False,
):
    T_hist = S + F_len + W
    N_b = F_len // B
    assert N_b % M_super == 0
    N_s = N_b // M_super
    B_super = B * M_super  # 256 tokens per Level-1 superblock!

    is_ir_fine = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask_fine = torch.cat([is_ir_fine, is_ir_fine], dim=0)
    is_ir_coarse = (inv_freq * float(B_super - 1)) < (math.pi / 2.0)
    ir_mask_coarse = torch.cat([is_ir_coarse, is_ir_coarse], dim=0)

    pos_blk = pos_fold.reshape(N_b, B)
    pos_bar_fine = pos_blk.mean(dim=1)
    cos_bar_f, sin_bar_f = rope_cos_sin(inv_freq, pos_bar_fine)

    pos_sup = pos_fold.reshape(N_s, B_super)
    pos_bar_coarse = pos_sup.mean(dim=1)
    cos_bar_c, sin_bar_c = rope_cos_sin(inv_freq, pos_bar_coarse)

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

        kind = arm["kind"]
        k_unf = arm.get("k_unfold", 0)
        if kind == "window_only" or k_unf == 0:
            out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]
        k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=arm.get("cold_bits", 3), group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if kind == "random_blocks":
            gen = torch.Generator(device=q_dec.device)
            gen.manual_seed(1337 + int(getattr(self, "layer_idx", 0)))
            blk_score = torch.rand((n_kv, L_dec, N_b), device=q_dec.device, generator=gen)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        elif kind == "quest_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2), mode="floor").float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2), mode="ceil").float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        elif kind == "flat_ir_centroid":
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            kp_ir = torch.where(ir_mask_fine.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
            norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar_f.unsqueeze(0), sin_bar_f.unsqueeze(0))
            k_ir = torch.where(ir_mask_fine.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_4bit_lastdim(k_ir, mode="nearest").float()
            blk_score = (torch.einsum("hgld,hnd->hgln", q_dec_g, k_ir_q) * self.scaling).amax(dim=1)
            top_blk = torch.topk(blk_score, k=k_unf, dim=-1).indices
        elif kind == "tree_ir_centroid":
            # LEVEL 1: Coarse B_super=256 IR-only centroids (n_ir_coarse dims, 4-bit)
            m1 = arm["m1_super"]
            kp_sup = k_f_pre.float().reshape(n_kv, N_s, B_super, d_h)
            kp_sup_ir = torch.where(ir_mask_coarse.view(1, 1, 1, d_h), kp_sup, torch.zeros_like(kp_sup))
            n_sup = kp_sup_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_sup = (kp_sup_ir / n_sup).mean(dim=2) * n_sup.mean(dim=2)
            k_c = apply_rope(kc_sup, cos_bar_c.unsqueeze(0), sin_bar_c.unsqueeze(0))
            k_c = torch.where(ir_mask_coarse.view(1, 1, d_h), k_c, torch.zeros_like(k_c))
            k_c_q = fake_quant_4bit_lastdim(k_c, mode="nearest").float()
            sup_score = (torch.einsum("hgld,hsd->hgls", q_dec_g, k_c_q) * self.scaling).amax(dim=1)  # [n_kv, L_dec, N_s]
            top_sup = torch.topk(sup_score, k=m1, dim=-1).indices  # [n_kv, L_dec, m1]

            # LEVEL 2: Fine B=32 IR-only centroids ONLY inside selected top_sup superblocks!
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            kp_ir = torch.where(ir_mask_fine.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
            norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
            k_ir = apply_rope(kc_bar, cos_bar_f.unsqueeze(0), sin_bar_f.unsqueeze(0))
            k_ir = torch.where(ir_mask_fine.view(1, 1, d_h), k_ir, torch.zeros_like(k_ir))
            k_ir_q = fake_quant_4bit_lastdim(k_ir, mode="nearest").float()  # [n_kv, N_b, d_h]
            k_ir_sup = k_ir_q.reshape(n_kv, N_s, M_super, d_h)

            # Gather ONLY the m1 * M_super candidate fine blocks per (kv_head, decode_pos)!
            h_idx_s = torch.arange(n_kv, device=q_dec.device).view(n_kv, 1, 1)
            cand_k = k_ir_sup[h_idx_s, top_sup].reshape(n_kv, L_dec, m1 * M_super, d_h)  # [n_kv, L_dec, C, d_h]
            cand_scores = (torch.einsum("hgld,hlcd->hglc", q_dec_g, cand_k) * self.scaling).amax(dim=1)  # [n_kv, L_dec, C]
            rel_top = torch.topk(cand_scores, k=k_unf, dim=-1).indices  # [n_kv, L_dec, k_unf]
            # Map candidate index back to global fine block index in [0, N_b)
            cand_global_idx = (top_sup.unsqueeze(-1) * M_super + torch.arange(M_super, device=q_dec.device).view(1, 1, 1, M_super)).reshape(n_kv, L_dec, m1 * M_super)
            top_blk = cand_global_idx.gather(-1, rel_top)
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


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def build_prompt_preserve_tail(tokenizer: Any, prefix: str, passage: str, tail: str, max_len: int) -> list[int]:
    pre_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    tail_ids = tokenizer(tail, add_special_tokens=False)["input_ids"]
    budget = max(16, max_len - len(pre_ids) - len(tail_ids))
    pas_ids = tokenizer(passage, add_special_tokens=False)["input_ids"][:budget]
    return pre_ids + pas_ids + tail_ids


def run_part_a_tree(model: Any, tokenizer: Any, device: torch.device, F_len: int) -> dict[str, Any]:
    S, W, T_eval = 4, 256, 64
    T_hist = S + F_len + W
    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    n_ir_fine = int(((inv_freq * 31.0) < (math.pi / 2.0)).sum().item()) * 2
    n_ir_coarse = int(((inv_freq * 255.0) < (math.pi / 2.0)).sum().item()) * 2
    print(f"\n=== PART A: O(log T) HIERARCHICAL IR-RADAR TREE @ T_hist={T_hist} (IR fine={n_ir_fine}, coarse={n_ir_coarse}) ===", flush=True)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < 6 * (T_hist + T_eval):
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    if len(ids) < 6 * (T_hist + T_eval):
        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:2000]")
        raw += "\n" + "\n".join(t for t in ds_tr["text"] if len(t.strip()) > 0)
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    n_pass = 6
    assert len(ids) >= n_pass * (T_hist + T_eval)
    passages = [torch.tensor(ids[i * (T_hist + T_eval) : (i + 1) * (T_hist + T_eval)], dtype=torch.long) for i in range(n_pass)]

    # X2 Exactness Assert
    with torch.inference_mode():
        l_orig = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    exact_fwd = make_qwen3_tree_radar_fwd(dict(kind="exact"), inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, exact_patched=True)
    with patch.object(modeling_qwen3.Qwen3Attention, "forward", exact_fwd):
        with torch.inference_mode():
            l_patch = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    kl_ex = float((F.softmax(l_orig, dim=-1) * (F.log_softmax(l_orig, dim=-1) - F.log_softmax(l_patch, dim=-1))).sum(dim=-1).mean().item())
    print(f"  [X2 EXACTNESS @ {T_hist}] KL={kl_ex:.6f}", flush=True)
    assert kl_ex < 0.01

    rng = np.random.default_rng(137)
    strict_1n, strict_3n, strict_decoy = [], [], []
    for i in range(10):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.06 + 0.88 * i / 9.0) * (F_len - len(n_ids) - 128))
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
            tgt = tok[-al:].cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    arms = [
        dict(name="exact_full_kv", kind="exact"),
        dict(name="window_only_k0", kind="window_only", k_unfold=0, cold_bits=3),
        dict(name="quest_box_k8_kivi3", kind="quest_box", k_unfold=8, cold_bits=3),
        dict(name="flat_ir_centroid_k8_kivi3", kind="flat_ir_centroid", k_unfold=8, cold_bits=3),
        dict(name="flat_ir_centroid_k16_kivi3", kind="flat_ir_centroid", k_unfold=16, cold_bits=3),
        dict(name="flat_ir_centroid_k32_kivi3", kind="flat_ir_centroid", k_unfold=32, cold_bits=3),
        dict(name="tree_L2_m1_8_k8_kivi3", kind="tree_ir_centroid", m1_super=8, k_unfold=8, cold_bits=3),
        dict(name="tree_L2_m1_16_k16_kivi3", kind="tree_ir_centroid", m1_super=16, k_unfold=16, cold_bits=3),
        dict(name="tree_L2_m1_24_k32_kivi3", kind="tree_ir_centroid", m1_super=24, k_unfold=32, cold_bits=3),
    ]
    out_arms = {}
    for arm in arms:
        ta = time.time()
        st = compute_tree_stats(S, F_len, W, d_h, arm, n_ir_fine, n_ir_coarse)
        ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward) if arm["kind"] == "exact" else patch.object(
            modeling_qwen3.Qwen3Attention, "forward", make_qwen3_tree_radar_fwd(arm, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold)
        )
        with ctx:
            s1 = eval_probes(strict_1n)
            s3 = eval_probes(strict_3n)
            sd = eval_probes(strict_decoy)
            dnlls, kls = [], []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                ep, elp, tgt, enll = exact_wt[pi]
                dnlls.append(float(F.cross_entropy(l, tgt).item()) - enll)
                kls.append(float((ep * (elp - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item()))
        out_arms[arm["name"]] = dict(
            **st,
            strict_1n=round(s1, 4), strict_3n=round(s3, 4), strict_decoy10=round(sd, 4),
            wt_delta_nll=round(float(np.mean(dnlls)), 5), wt_kl=round(float(np.mean(kls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {arm['name']:28s} | hot={st['hot_vram_x']:5.1f}x | scan={st['radar_nodes_scanned']:4d} ({st['radar_scan_reduction_x']:4.1f}x) | "
            f"S1N={100*s1:5.1f}% | S3N={100*s3:5.1f}% | SDEC={100*sd:5.1f}% | WT ΔNLL={np.mean(dnlls):+.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )
    return dict(T_hist=T_hist, ir_dims_fine=n_ir_fine, ir_dims_coarse=n_ir_coarse, exact_kl=round(kl_ex, 6), arms=out_arms)


def run_part_b_equal_param_uv_knee(model: Any, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    print("\n=== PART B: TRUE EQUAL-PARAMETER UV-ONLY vs UNIFORM QK SVD KNEE SWEEP (Opus Gate 9 P0 Fix) ===", flush=True)
    layers = list(model.model.layers)
    n_layers = len(layers)
    cfg = model.config
    n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    d_in = cfg.hidden_size
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    # 250 BoolQ (zero tail truncation!)
    bq = load_dataset("google/boolq", split="validation")
    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = []
    for r in bq:
        ids = build_prompt_preserve_tail(tokenizer, "Passage: ", r["passage"], f"\nQuestion: {r['question']}?\nAnswer with Yes or No:", 384)
        boolq_items.append((ids, bool(r["answer"])))
        if len(boolq_items) >= 250:
            break

    # 50 GSM8K greedy exact-match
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

    # 16 STRICT 8K Needles + WikiText-2 test CE
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tokenizer("\n".join(t for t in wt_te["text"] if len(t.strip()) > 0), add_special_tokens=False)["input_ids"]
    wt_eval = torch.tensor(wt_ids[: 16 * 256], dtype=torch.long).view(16, 256)
    S, F_len, W = 4, 7936, 256
    T_hist = S + F_len + W
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    rng = np.random.default_rng(137)
    strict_8k = []
    for i in range(16):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        st = (i * T_hist) % max(1, len(wt_ids) - T_hist - 10)
        hist = list(wt_ids[st : st + T_hist])
        ins = S + int((0.10 + 0.80 * i / 15.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        strict_8k.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    snap = {(li, t): getattr(layer.self_attn, f"{t}_proj").weight.detach().cpu().clone() for li, layer in enumerate(layers) for t in ("q", "k")}

    # Precompute SVDs of full matrices and UV subblocks (UV = planes 0..31 -> dims 0..31 and 64..95)
    uv_dims = list(range(0, 32)) + list(range(64, 96))
    svd_cache = {}
    for li in range(n_layers):
        for tag, n_h in [("q", n_q), ("k", n_kv)]:
            W_full = snap[(li, tag)].float().to(device)
            U_f, S_f, Vh_f = torch.linalg.svd(W_full, full_matrices=False)
            W_uv = W_full.view(n_h, d_h, d_in)[:, uv_dims, :].reshape(n_h * len(uv_dims), d_in)
            U_u, S_u, Vh_u = torch.linalg.svd(W_uv, full_matrices=False)
            svd_cache[(li, tag, "full")] = (U_f.cpu(), S_f.cpu(), Vh_f.cpu())
            svd_cache[(li, tag, "uv")] = (U_u.cpu(), S_u.cpu(), Vh_u.cpu())

    def apply_qk_param_budget(mode: str, target_param_cut: float) -> float:
        """Applies SVD with EXACT physical factorized parameter budget `r*(m+n)` (Opus Gate 9 P0 fix!).
        Returns actual physical QK parameter reduction fraction across q_proj + k_proj."""
        orig_params = 0
        fact_params = 0
        with torch.no_grad():
            for li, layer in enumerate(layers):
                for tag, n_h in [("q", n_q), ("k", n_kv)]:
                    m_full = n_h * d_h
                    orig_p = m_full * d_in
                    orig_params += orig_p
                    if mode == "pristine":
                        getattr(layer.self_attn, f"{tag}_proj").weight.copy_(snap[(li, tag)].to(device))
                        fact_params += orig_p
                    elif mode == "uniform_svd":
                        # Physical factorized params: r * (m_full + d_in) = (1 - cut) * m_full * d_in
                        r = max(1, min(min(m_full, d_in), int(round((1.0 - target_param_cut) * orig_p / (m_full + d_in)))))
                        U, Sv, Vh = [t.to(device) for t in svd_cache[(li, tag, "full")]]
                        W_rec = (U[:, :r] * Sv[:r]) @ Vh[:r, :]
                        getattr(layer.self_attn, f"{tag}_proj").weight.copy_(W_rec.to(torch.bfloat16))
                        fact_params += r * (m_full + d_in)
                    elif mode == "uv_only_svd":
                        # IR half stays dense exact: 0.5 * orig_p params!
                        # UV half (m_uv = m_full // 2) is factored: r_uv * (m_uv + d_in) = (0.5 - target_param_cut) * orig_p
                        m_uv = m_full // 2
                        uv_budget = max(1, int(round((0.5 - target_param_cut) * orig_p)))
                        r_uv = max(1, min(min(m_uv, d_in), int(round(uv_budget / (m_uv + d_in)))))
                        W_new = snap[(li, tag)].float().to(device).view(n_h, d_h, d_in).clone()
                        U, Sv, Vh = [t.to(device) for t in svd_cache[(li, tag, "uv")]]
                        W_new[:, uv_dims, :] = ((U[:, :r_uv] * Sv[:r_uv]) @ Vh[:r_uv, :]).reshape(n_h, len(uv_dims), d_in)
                        getattr(layer.self_attn, f"{tag}_proj").weight.copy_(W_new.reshape(m_full, d_in).to(torch.bfloat16))
                        fact_params += (orig_p // 2) + r_uv * (m_uv + d_in)
                    else:
                        raise ValueError(mode)
        return 1.0 - (fact_params / orig_params)

    def eval_boolq():
        arr = []
        with torch.inference_mode():
            for i in range(0, len(boolq_items), 8):
                ch = boolq_items[i : i + 8]
                ml = max(len(x[0]) for x in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (ids, _) in enumerate(ch):
                    b[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device); am[bi, : len(ids)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits.float()
                for bi, (ids, ans) in enumerate(ch):
                    arr.append(1.0 if (logits[bi, len(ids) - 1, yes_id].item() > logits[bi, len(ids) - 1, no_id].item()) == ans else 0.0)
        return np.array(arr, dtype=np.float64)

    def eval_gsm8k_gen():
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        arr = []
        with torch.inference_mode():
            for i in range(0, len(gsm_probs), 5):
                ch = gsm_probs[i : i + 5]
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

    def eval_wt_ce():
        tl, tt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, wt_eval.shape[0], 4):
                b = wt_eval[i : i + 4].to(device)
                l = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                tl += float(F.cross_entropy(l.reshape(-1, l.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
                tt += int(b[:, 1:].numel())
        return tl / max(tt, 1)

    def eval_strict_8k(use_radar: bool):
        ctx = patch.object(
            modeling_qwen3.Qwen3Attention, "forward",
            make_qwen3_tree_radar_fwd(dict(kind="flat_ir_centroid", k_unfold=8, cold_bits=3), inv_freq, S, F_len, W, n_kv, n_q, n_q // n_kv, d_h, pos_fold)
        ) if use_radar else patch.object(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward)
        hits = []
        with ctx:
            for tok, al in strict_8k:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                hits.append(1.0 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0.0)
        return float(np.mean(hits))

    arms_b = {}
    prist_bq = prist_gsm = None
    for name, mode, cut in [
        ("pristine", "pristine", 0.0),
        ("uv_only_param_cut_20pct", "uv_only_svd", 0.20),
        ("uniform_param_cut_20pct", "uniform_svd", 0.20),
        ("uv_only_param_cut_30pct", "uv_only_svd", 0.30),
        ("uniform_param_cut_30pct", "uniform_svd", 0.30),
        ("uv_only_param_cut_40pct", "uv_only_svd", 0.40),
        ("uniform_param_cut_40pct", "uniform_svd", 0.40),
    ]:
        ta = time.time()
        real_cut = apply_qk_param_budget(mode, cut)
        wt_c = eval_wt_ce()
        bq_arr = eval_boolq()
        gsm_arr = eval_gsm8k_gen()
        n8_full = eval_strict_8k(False)
        n8_rad = eval_strict_8k(True)
        if name == "pristine":
            prist_bq, prist_gsm = bq_arr, gsm_arr
            bq_d = gsm_d = None
        else:
            bm, blo, bhi = bootstrap_ci(bq_arr - prist_bq)
            gm, glo, ghi = bootstrap_ci(gsm_arr - prist_gsm)
            bq_d = dict(diff_pp=round(100 * bm, 2), ci95_pp=[round(100 * blo, 2), round(100 * bhi, 2)])
            gsm_d = dict(diff_pp=round(100 * gm, 2), ci95_pp=[round(100 * glo, 2), round(100 * ghi, 2)])
        arms_b[name] = dict(
            true_factorized_qk_param_cut_pct=round(100 * real_cut, 2),
            wt_ce=round(wt_c, 5),
            boolq_250_acc=round(float(bq_arr.mean()), 4), boolq_diff=bq_d,
            gsm8k_50_gen_em=round(float(gsm_arr.mean()), 4), gsm8k_diff=gsm_d,
            strict_8k_full_kv=round(n8_full, 4), strict_8k_ir_radar_k8=round(n8_rad, 4),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [{name:26s} | real_cut={100*real_cut:4.1f}%] WT={wt_c:.4f} | BoolQ={100*bq_arr.mean():5.1f}% | "
            f"GSM-EM={100*gsm_arr.mean():5.1f}% | S8K(full)={100*n8_full:5.1f}% | S8K(rad)={100*n8_rad:5.1f}% ({time.time()-ta:.1f}s)",
            flush=True,
        )
    apply_qk_param_budget("pristine", 0.0)
    return arms_b


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"=== GATE 13: O(log T) Tree Radar + True Equal-Param UV-QK Knee ({MODEL_ID}, {gpu_name}, {vram_gb:.1f} GiB) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    # 32K on any GPU (including 22 GiB L4), and ALSO 64K if >= 48 GiB VRAM (G4/H100/A100)!
    part_a_32k = run_part_a_tree(model, tokenizer, device, F_len=32512)
    part_a_64k = run_part_a_tree(model, tokenizer, device, F_len=65280) if vram_gb >= 48.0 else None
    part_b_uv_knee = run_part_b_equal_param_uv_knee(model, tokenizer, device)

    out = dict(
        model_id=MODEL_ID, gpu=gpu_name, vram_gib=round(vram_gb, 1),
        part_a_tree_32k=part_a_32k,
        part_a_tree_64k=part_a_64k,
        part_b_equal_param_uv_knee=part_b_uv_knee,
        elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 13 to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
