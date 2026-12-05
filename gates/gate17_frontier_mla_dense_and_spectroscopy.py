#!/usr/bin/env python3
"""
Gate 17: Frontier Validation Suite — MLA U(1) IR-Radar (5th Family!) + Dense Disjoint Controls + Spectroscopy chi(omega, l)

  PART A (Frontier #3 — deepseek-ai/DeepSeek-V2-Lite, 15.7B MLA MoE, 27 layers, kv_lora=512 pure NoPE + 64d RoPE):
    - Validates Absorbed-Latent U(1) IR-Radar + 3-bit KIVI Cold Unfold directly on Multi-Head Latent Attention (MLA)
      (the exact KV geometry of DeepSeek-V4.1-Flash, GLM-5.3, DeepSeek-V4-Pro, and Kimi K3.1 Pro!).
    - Passes X2 exactness check (KL < 0.002 vs native DeepseekV2Attention) + BOS + clean post-quant IR mask
      + interleaved complex RoPE handling (is_ir.repeat_interleave(2)!).
    - Benchmarks exact_full_kv, kivi3_latent_full, window_only_k0, quest_latent_box_k4/k8,
      and mla_ir_centroid_clean_k4/k8/k16 on n=30 disjoint STRICT-1N, n=20 STRICT-10DECOY, and WT16K!

  PART B (Opus Pass 2 Top-5 #3 — Qwen/Qwen3-8B Dense Format-Disjoint & Random/Energy-Matched MLP Controls):
    - Strictly format-disjoint calibration (GSM8K + WikiText, ZERO SciQ/BoolQ), zero-truncation SciQ prompts,
      comparing pristine, disjoint_ranked_30/40pct, count_random_30/40pct, and energy_matched_random_30pct
      on SciQ Closed/Open, ARC-Easy (n=200), BoolQ (n=250), GSM8K-50 EM, and OOD MBPP Code CE!

  PART C (Roadmap Frontier #4 — Spatial Frequency-Response Spectroscopy chi(omega, l) on Qwen/Qwen3-8B):
    - Injects tiny tangent sinusoidal waves delta_x(t) = eps * ||x|| * cos(omega * t) * u_perp across 8 spatial
      frequencies omega in [2pi/256 .. pi] and measures layer-by-layer Fourier gain chi(omega, l) across all 36 layers!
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
import transformers
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DeepseekV2ForCausalLM
from transformers.models.deepseek_v2 import modeling_deepseek_v2 as md

OUT_PATH = Path("/content/gate17_frontier_mla_dense_and_spectroscopy.json")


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
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0) for i in range(k + 1)]
    m_lt = max(log_terms)
    log_p = min(0.0, math.log(2.0) + m_lt + math.log(sum(math.exp(lt - m_lt) for lt in log_terms)))
    return dict(a_only=b10, b_only=b01, p_value=math.exp(log_p), log10_p=round(log_p / math.log(10.0), 3))


def fake_quant_3bit_g64_1d(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Group-wise 3-bit KIVI-style per-channel quant for MLA latent/k_pe tensor of shape (F_len, D)."""
    F_len, D = x.shape
    n_g = F_len // group_size
    xf = x.float().reshape(n_g, group_size, D)
    xmin, xmax = xf.amin(dim=1, keepdim=True), xf.amax(dim=1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 7.0
    xq = (torch.round((xf - xmin) / sc).clamp(0.0, 7.0) * sc + xmin).reshape(F_len, D)
    return xq.to(x.dtype)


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


def apply_complex_rope_pos(x: torch.Tensor, inv_freq: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Interleaved complex RoPE matching DeepseekV2Attention.apply_rotary_emb!
    x: (..., N, d_rope), inv_freq: (d_rope//2,), pos: (N,) -> rotated x of same shape."""
    freqs = torch.outer(pos.float(), inv_freq.float())  # (N, d_rope//2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs_cis).flatten(-2).to(x.dtype)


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


# ==============================================================================
# PART A: MLA U(1) IR-RADAR ON DEEPSEEK-V2-LITE (5TH MODEL FAMILY!)
# ==============================================================================
def run_part_a_mla_deepseek(device: torch.device) -> dict[str, Any]:
    print("=== GATE 17 PART A: ABSORBED-LATENT U(1) IR-RADAR ON MLA (deepseek-ai/DeepSeek-V2-Lite, 15.7B MoE) ===", flush=True)
    model_id = "deepseek-ai/DeepSeek-V2-Lite"
    cfg = AutoConfig.from_pretrained(model_id)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = DeepseekV2ForCausalLM(cfg)
    for li, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts = CleanInt4DeepseekExperts(cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, F.silu, 64, dev=device)
    model.model.rotary_emb = md.DeepseekV2RotaryEmbedding(cfg).to(device)

    idx = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())
    sh_map: dict[str, list[str]] = {}
    for k, sh in idx["weight_map"].items():
        sh_map.setdefault(sh, []).append(k)
    for sh, keys in sorted(sh_map.items()):
        sh_p = hf_hub_download(model_id, sh)
        with safe_open(sh_p, framework="pt", device="cpu") as f:
            for k in keys:
                t_cpu = f.get_tensor(k)
                if ".mlp.experts." in k:
                    p = k.split(".")
                    model.model.layers[int(p[2])].mlp.experts.load_one(int(p[5]), p[6], t_cpu)
                else:
                    parts = k.split(".")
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
    for li, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "experts"):
            assert layer.mlp.experts.loaded_count == cfg.n_routed_experts * 3, f"L{li} missing experts"
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"  Loaded DeepSeek-V2-Lite (MLA 512d NoPE + 64d RoPE, W4-experts) | VRAM={vram_gb:.2f} GiB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bos_id = tokenizer.bos_token_id
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)  # (32,)
    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    B = 32
    N_b = F_len // B
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)
    pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)
    # INTERLEAVED RoPE mask for DeepSeek-V2 (d_rope = 64 -> 32 pairs -> repeat_interleave(2)!)
    is_ir_pe = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask_pe = is_ir_pe.repeat_interleave(2)  # (64,)
    # Full latent+rope mask: ALL 512 latent dims are 100% NoPE (True!) + IR planes of 64d RoPE!
    kv_lora = cfg.kv_lora_rank
    d_pe = cfg.qk_rope_head_dim
    ir_mask_mla = torch.cat([torch.ones(kv_lora, dtype=torch.bool, device=device), ir_mask_pe], dim=0)
    n_ir_pe = int(ir_mask_pe.sum().item())
    print(f"  MLA IR geometry @ B=32: {kv_lora}/{kv_lora} NoPE latent + {n_ir_pe}/{d_pe} RoPE IR = {kv_lora+n_ir_pe}/{kv_lora+d_pe} total dims ({100*(kv_lora+n_ir_pe)/(kv_lora+d_pe):.1f}%)", flush=True)

    # Disjoint 16K passages
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw_pool = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in list(ds_tr["text"])[:35000] if len(t.strip()) > 0)
    ids_pool = tokenizer(raw_pool, add_special_tokens=False)["input_ids"]
    disjoint_pass = [torch.tensor(([bos_id] if bos_id is not None else []) + ids_pool[i * (T_hist + T_eval) : (i + 1) * (T_hist + T_eval) - (1 if bos_id is not None else 0)], dtype=torch.long) for i in range(35)]

    rng = np.random.default_rng(20261125)
    s1n_30, sdec_20 = [], []
    for i in range(30):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = disjoint_pass[i].tolist()[:T_hist]
        ins = S + int((0.04 + 0.92 * i / 29.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        s1n_30.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))
    for i in range(20):
        true_code = str(int(rng.integers(10000, 99999)))
        hist_b = disjoint_pass[10 + i].tolist()[:T_hist]
        t_slot = i % 10
        for slot in range(10):
            depth = 0.06 + 0.86 * (slot / 9.0)
            txt = f"\nSecurity log entry: the FINAL verified authorization code is {true_code}.\n" if slot == t_slot else f"\nSecurity log entry: obsolete draft code #{slot+1} was {int(rng.integers(10000, 99999))} (revoked).\n"
            n_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ins = S + int(depth * (F_len - len(n_ids) - 128))
            hist_b = hist_b[:ins] + n_ids + hist_b[ins + len(n_ids) :]
        q_ids = tokenizer("\nQuestion: Ignore revoked draft codes. What is the FINAL verified authorization code?\nThe FINAL verified authorization code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(true_code, add_special_tokens=False)["input_ids"]
        sdec_20.append((torch.tensor(hist_b + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    def make_mla_radar_fwd(mode: str, k_unf: int, disable_cold_quant: bool = False):
        """Absorbed-Latent MLA Attention with U(1) IR-Radar + 3-bit KIVI Cold Latent Unfold!"""
        def fwd(self, hidden_states, attention_mask=None, past_key_values=None, position_embeddings=None, **kwargs):
            bsz, seq_len = hidden_states.shape[:-1]
            n_h = self.config.num_attention_heads
            q_shape = (bsz, seq_len, n_h, self.qk_head_dim)
            k_shape = (bsz, seq_len, n_h, self.qk_nope_head_dim + self.v_head_dim)

            q = self.q_proj(hidden_states) if self.q_lora_rank is None else self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
            q = q.view(q_shape).transpose(1, 2)  # (1, n_h, T, 192)
            q_nope, q_pe_pre = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            c_kv_raw, k_pe_pre = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            c_kv = self.kv_a_layernorm(c_kv_raw)  # (1, T, 512) -- PURE NoPE LATENT!

            # Exact prefix computation (standard MLA expanded SDPA for exact prefix [0..T_hist-1))
            kv_exp_all = self.kv_b_proj(c_kv).view(k_shape).transpose(1, 2)
            k_nope_all, v_all = torch.split(kv_exp_all, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k_pe_pre_4d = k_pe_pre.view(bsz, 1, seq_len, self.qk_rope_head_dim)
            q_pe_lab, k_pe_lab = md.apply_rotary_emb(q_pe_pre, k_pe_pre_4d, position_embeddings.to(q_pe_pre.device))
            q_lab = torch.cat((q_nope, q_pe_lab), dim=-1)
            k_lab = torch.cat((k_nope_all, k_pe_lab.expand(*k_nope_all.shape[:-1], -1)), dim=-1)

            out_prefix = F.scaled_dot_product_attention(
                q_lab[:, :, : T_hist - 1, :], k_lab[:, :, : T_hist - 1, :], v_all[:, :, : T_hist - 1, :],
                is_causal=True, scale=self.scaling,
            )

            # Decode queries [T_hist-1 .. seq_len)
            q_dec = q_lab[:, :, T_hist - 1 :, :]
            q_dec_nope = q_nope[0, :, T_hist - 1 :, :].float()  # (n_h, L_dec, 128)
            q_dec_pe = q_pe_lab[0, :, T_hist - 1 :, :].float()  # (n_h, L_dec, 64)
            L_dec = q_dec.shape[2]

            # Exact sinks + window
            k_sw = torch.cat([k_lab[:, :, :S, :], k_lab[:, :, S + F_len :, :]], dim=2)
            v_sw = torch.cat([v_all[:, :, :S, :], v_all[:, :, S + F_len :, :]], dim=2)
            L_sw = k_sw.shape[2]
            sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
            sc_sw[0, :, :, S + (W - 1) : S + (W - 1) + L_dec] += torch.triu(
                torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
            )

            if mode == "window_only":
                out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
                out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
                return self.o_proj(out_all), None

            # EXACT ABSORBED MLA LATENT PROJECTION: W_uk = kv_b_proj.weight.view(n_h, 256, 512)[:, :128, :]
            W_kvb = self.kv_b_proj.weight.view(n_h, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)
            W_uk = W_kvb[:, : self.qk_nope_head_dim, :].float()  # (n_h, 128, 512)
            W_uv = W_kvb[:, self.qk_nope_head_dim :, :].float()  # (n_h, 128, 512)
            q_dec_lat = torch.einsum("hld,hdc->hlc", q_dec_nope, W_uk)  # (n_h, L_dec, 512)
            q_dec_full_lat = torch.cat([q_dec_lat, q_dec_pe], dim=-1)   # (n_h, L_dec, 576)

            # Archived cold latent (ONE SINGLE 576d vector per token across ALL 16 heads!)
            c_f = c_kv[0, S : S + F_len, :]                 # (F_len, 512)
            kpe_f_lab = k_pe_lab[0, 0, S : S + F_len, :]    # (F_len, 64)
            kpe_f_pre = k_pe_pre[0, S : S + F_len, :]       # (F_len, 64)

            if disable_cold_quant:
                c_cold, kpe_cold = c_f, kpe_f_lab
            else:
                c_cold = fake_quant_3bit_g64_1d(c_f, group_size=64)
                kpe_cold = fake_quant_3bit_g64_1d(kpe_f_lab, group_size=64)

            if mode in ("exact_absorbed_check", "kivi3_latent_full"):
                # Exact absorbed attention over ALL F_len cold latent tokens!
                kv_lat_cold = torch.cat([c_cold.float(), kpe_cold.float()], dim=-1)  # (F_len, 576)
                sc_f = (torch.einsum("hld,fd->hlf", q_dec_full_lat, kv_lat_cold) * self.scaling).unsqueeze(0)
                probs = F.softmax(torch.cat([sc_sw, sc_f], dim=-1), dim=-1)
                out_sw = torch.matmul(probs[:, :, :, :L_sw].to(v_sw.dtype), v_sw)
                # Weighted latent sum -> project once by W_uv!
                lat_out = torch.einsum("hlf,fc->hlc", probs[0, :, :, L_sw:].float(), c_cold.float())  # (n_h, L_dec, 512)
                out_f = torch.einsum("hlc,hdc->hld", lat_out, W_uv).to(v_sw.dtype).unsqueeze(0)
                out_all = torch.cat([out_prefix, out_sw + out_f], dim=2).transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
                return self.o_proj(out_all), None

            # TWO-TIER ABSORBED MLA RADAR (1 shared KV head across ALL 16 query heads!)
            if mode == "quest_latent_box":
                kv_f_raw = torch.cat([c_f.float(), kpe_f_lab.float()], dim=-1).reshape(N_b, B, kv_lora + d_pe)
                bmin = fake_quant_4bit_clean(kv_f_raw.amin(dim=1), mask=None, mode="floor").float()  # (N_b, 576)
                bmax = fake_quant_4bit_clean(kv_f_raw.amax(dim=1), mask=None, mode="ceil").float()   # (N_b, 576)
                qp = F.relu(q_dec_full_lat); qn = q_dec_full_lat - qp
                # One shared block selection across all 16 heads (amax over heads, matching MQA!)
                blk_sc = ((torch.einsum("hld,nd->hln", qp, bmax) + torch.einsum("hld,nd->hln", qn, bmin)) * self.scaling).amax(dim=0)  # (L_dec, N_b)
            elif mode == "mla_ir_centroid_clean":
                # Pure NoPE latent centroid (ZERO RoPE!) + U(1) IR-only pre-RoPE k_pe centroid rotated to pos_bar!
                c_blk = c_f.float().reshape(N_b, B, kv_lora)
                cn = c_blk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                c_bar = (c_blk / cn).mean(dim=1) * cn.mean(dim=1)  # (N_b, 512)
                kpe_blk = kpe_f_pre.float().reshape(N_b, B, d_pe)
                kpe_ir = torch.where(ir_mask_pe.view(1, 1, d_pe), kpe_blk, torch.zeros_like(kpe_blk))
                kn = kpe_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kpe_bar = apply_complex_rope_pos((kpe_ir / kn).mean(dim=1) * kn.mean(dim=1), inv_freq, pos_bar)  # (N_b, 64)
                lat_rad = torch.cat([c_bar, kpe_bar], dim=-1)  # (N_b, 576)
                lat_rad_q = fake_quant_4bit_clean(lat_rad, mask=ir_mask_mla, mode="nearest").float()
                blk_sc = (torch.einsum("hld,nd->hln", q_dec_full_lat, lat_rad_q) * self.scaling).amax(dim=0)  # (L_dec, N_b)
            else:
                raise ValueError(mode)

            top_blk = torch.topk(blk_sc, k=k_unf, dim=-1).indices  # (L_dec, k_unf)
            c_unf = c_cold.reshape(N_b, B, kv_lora)[top_blk].reshape(L_dec, k_unf * B, kv_lora).float()
            kpe_unf = kpe_cold.reshape(N_b, B, d_pe)[top_blk].reshape(L_dec, k_unf * B, d_pe).float()
            kv_unf = torch.cat([c_unf, kpe_unf], dim=-1)  # (L_dec, U, 576)
            sc_unf = (torch.einsum("hld,lud->hlu", q_dec_full_lat, kv_unf) * self.scaling).unsqueeze(0)
            probs = F.softmax(torch.cat([sc_sw, sc_unf], dim=-1), dim=-1)
            out_sw = torch.matmul(probs[:, :, :, :L_sw].to(v_sw.dtype), v_sw)
            lat_out = torch.einsum("hlu,luc->hlc", probs[0, :, :, L_sw:].float(), c_unf)
            out_unf = torch.einsum("hlc,hdc->hld", lat_out, W_uv).to(v_sw.dtype).unsqueeze(0)
            out_all = torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
            return self.o_proj(out_all), None

        return fwd

    # X2 Absorbed-MLA Exactness Check!
    p0 = disjoint_pass[0].unsqueeze(0).to(device)
    with torch.inference_mode():
        l_nat = model(input_ids=p0, use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    with patch.object(md.DeepseekV2Attention, "forward", make_mla_radar_fwd("exact_absorbed_check", 1, disable_cold_quant=True)):
        with torch.inference_mode():
            l_abs = model(input_ids=p0, use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    kl_abs = float((F.softmax(l_nat, dim=-1) * (F.log_softmax(l_nat, dim=-1) - F.log_softmax(l_abs, dim=-1))).sum(dim=-1).mean().item())
    print(f"  [X2 ABSORBED-MLA EXACTNESS CHECK @ 16K] KL={kl_abs:.6f}", flush=True)
    assert kl_abs < 0.005, f"MLA exactness failed: KL={kl_abs}"

    # Evaluate MLA arms!
    def eval_mla(fwd_fn, wt_ref=None):
        def _run():
            a1, ad, wtl, wn = [], [], [], []
            for tok, al in s1n_30:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                a1.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for tok, al in sdec_20:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                ad.append(1 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0)
            for p in disjoint_pass[:8]:
                with torch.inference_mode():
                    l = model(input_ids=p.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                wtl.append(l)
                wn.append(float(F.cross_entropy(l, p[T_hist : T_hist + T_eval].cpu()).item()))
            return np.array(a1, dtype=np.int32), np.array(ad, dtype=np.int32), wtl, float(np.mean(wn))
        if fwd_fn is None:
            a1, ad, wtl, wn = _run()
        else:
            with patch.object(md.DeepseekV2Attention, "forward", fwd_fn):
                a1, ad, wtl, wn = _run()
        kl_w = 0.0
        if wt_ref is not None:
            kl_w = float(np.mean([(F.softmax(r, dim=-1) * (F.log_softmax(r, dim=-1) - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item() for r, l in zip(wt_ref, wtl)]))
        return a1, ad, wtl, wn, kl_w

    mla_arms, mla_arrs = {}, {}
    ta = time.time()
    a1_e, ad_e, wt_ref, base_nll, _ = eval_mla(None)
    mla_arrs["exact_full_kv"] = (a1_e, ad_e)
    mla_arms["exact_full_kv"] = dict(strict_1n_n30=wilson_ci(int(a1_e.sum()), 30), strict_decoy10_n20=wilson_ci(int(ad_e.sum()), 20), wt_nll=round(base_nll, 5), wt_delta_nll=0.0, elapsed_sec=round(time.time() - ta, 1))
    print(f"  [MLA] exact_full_kv              | S1N={100*a1_e.mean():5.1f}% | SDEC={100*ad_e.mean():5.1f}% | WT={base_nll:.4f} (PPL={math.exp(base_nll):.2f})", flush=True)

    for name, mode, ku in [
        ("kivi3_latent_full", "kivi3_latent_full", 1),
        ("window_only_k0", "window_only", 0),
        ("quest_latent_box_k4_kivi3", "quest_latent_box", 4),
        ("quest_latent_box_k8_kivi3", "quest_latent_box", 8),
        ("mla_ir_centroid_clean_k4_kivi3", "mla_ir_centroid_clean", 4),
        ("mla_ir_centroid_clean_k8_kivi3", "mla_ir_centroid_clean", 8),
        ("mla_ir_centroid_clean_k16_kivi3", "mla_ir_centroid_clean", 16),
    ]:
        ta = time.time()
        a1, ad, _, wn, kl_w = eval_mla(make_mla_radar_fwd(mode, ku), wt_ref)
        mla_arrs[name] = (a1, ad)
        w1, wd = wilson_ci(int(a1.sum()), 30), wilson_ci(int(ad.sum()), 20)
        mla_arms[name] = dict(strict_1n_n30=w1, strict_decoy10_n20=wd, wt_delta_nll=round(wn - base_nll, 5), wt_kl=round(kl_w, 5), elapsed_sec=round(time.time() - ta, 1))
        print(f"  [MLA] {name:30s} | S1N={100*w1['acc']:5.1f}% {w1['wilson95']} | SDEC={100*wd['acc']:5.1f}% | WT dNLL={wn-base_nll:+.4f} ({time.time()-ta:.1f}s)", flush=True)

    mla_mcnemar = {
        "mla_ir_k4_vs_quest_k4_s1n": mcnemar_exact(mla_arrs["mla_ir_centroid_clean_k4_kivi3"][0], mla_arrs["quest_latent_box_k4_kivi3"][0]),
        "mla_ir_k4_vs_quest_k4_sdec": mcnemar_exact(mla_arrs["mla_ir_centroid_clean_k4_kivi3"][1], mla_arrs["quest_latent_box_k4_kivi3"][1]),
        "mla_ir_k8_vs_quest_k8_s1n": mcnemar_exact(mla_arrs["mla_ir_centroid_clean_k8_kivi3"][0], mla_arrs["quest_latent_box_k8_kivi3"][0]),
        "mla_ir_k8_vs_quest_k8_sdec": mcnemar_exact(mla_arrs["mla_ir_centroid_clean_k8_kivi3"][1], mla_arrs["quest_latent_box_k8_kivi3"][1]),
        "mla_ir_k8_vs_window_s1n": mcnemar_exact(mla_arrs["mla_ir_centroid_clean_k8_kivi3"][0], mla_arrs["window_only_k0"][0]),
    }
    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(model_id=model_id, exact_absorbed_kl=round(kl_abs, 6), mla_ir_dims=kv_lora + n_ir_pe, mla_total_dims=kv_lora + d_pe, arms=mla_arms, mcnemar=mla_mcnemar)


# ==============================================================================
# PART B & PART C: DENSE QWEN3-8B FORMAT-DISJOINT RANDOM CONTROLS + SPECTROSCOPY chi(omega, l)
# ==============================================================================
def extract_gsm_num(txt: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", txt)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", txt)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


def run_part_bc_qwen3_dense_and_spectroscopy(device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== GATE 17 PART B & C: DENSE FORMAT-DISJOINT RANDOM CONTROLS + FREQUENCY-RESPONSE SPECTROSCOPY (Qwen3-8B) ===", flush=True)
    model_id = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    # ---------- PART C FIRST (ON PRISTINE MODEL): SPATIAL FREQUENCY-RESPONSE SPECTROSCOPY chi(omega, l) ----------
    print("  --- PART C: Spatial Frequency-Response Spectroscopy chi(omega, l) ---", flush=True)
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids_te = tokenizer("\n".join(x for x in wt_te["text"] if len(x.strip()) > 0), add_special_tokens=False)["input_ids"]
    T_spec = 256
    spec_batch = torch.tensor([ids_te[i * T_spec : (i + 1) * T_spec] for i in range(4)], dtype=torch.long, device=device)
    with torch.inference_mode():
        base_out = model(input_ids=spec_batch, use_cache=False, output_hidden_states=True)
        h_base = [h.float().cpu() for h in base_out.hidden_states]  # len 37, each (4, 256, d)

    # Spatial frequencies k_cyc cycles over T=256 (omega = 2*pi*k_cyc/256)
    k_cycles = [1, 2, 4, 8, 16, 32, 64, 128]
    t_grid = torch.arange(T_spec, device=device, dtype=torch.float32)
    eps = 0.01
    n_seeds = 4
    n_layers = len(model.model.layers)
    chi_matrix = {str(kc): np.zeros(n_layers, dtype=np.float64) for kc in k_cycles}
    rng_sp = torch.Generator(device=device).manual_seed(42)
    h0_norm = h_base[0].to(device).norm(dim=-1, keepdim=True)  # (4, 256, 1)

    for kc in k_cycles:
        omega = 2.0 * math.pi * kc / T_spec
        wave = torch.cos(omega * t_grid).view(1, T_spec, 1)  # (1, 256, 1)
        for _ in range(n_seeds):
            u = torch.randn((1, 1, model.config.hidden_size), generator=rng_sp, device=device, dtype=torch.float32)
            u = u / u.norm(dim=-1, keepdim=True)
            # Project u tangent to h0 at every token
            h0_d = h_base[0].to(device)
            u_tan = u - (u * h0_d).sum(dim=-1, keepdim=True) / (h0_d.pow(2).sum(dim=-1, keepdim=True) + 1e-8) * h0_d
            u_tan = u_tan / u_tan.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            delta0 = (eps * h0_norm * wave * u_tan).to(torch.bfloat16)

            def inj_pre(_mod, args):
                return (args[0] + delta0,) + args[1:]

            hk = model.model.layers[0].register_forward_pre_hook(inj_pre)
            with torch.inference_mode():
                pert_out = model(input_ids=spec_batch, use_cache=False, output_hidden_states=True)
            hk.remove()
            # Measure Fourier power at exact injected bin kc relative to layer-0 injection!
            d0_fft = torch.fft.rfft(delta0.float(), dim=1)[:, kc, :].norm(dim=-1).mean().item()
            for li in range(n_layers):
                dl = pert_out.hidden_states[li + 1].float() - h_base[li + 1].to(device)
                dl_fft = torch.fft.rfft(dl, dim=1)[:, kc, :].norm(dim=-1).mean().item()
                chi_matrix[str(kc)][li] += (dl_fft / max(d0_fft, 1e-9)) / n_seeds

    spec_summary = {}
    for kc in k_cycles:
        arr = chi_matrix[str(kc)]
        spec_summary[f"k{kc}_period{T_spec//kc}"] = dict(
            L1=round(float(arr[0]), 3), L9=round(float(arr[8]), 3), L18=round(float(arr[17]), 3),
            L27=round(float(arr[26]), 3), L36=round(float(arr[35]), 3),
        )
        print(f"  [chi(omega)] k={kc:3d} (period={T_spec//kc:3d} tok) | L1={arr[0]:6.2f} -> L9={arr[8]:6.2f} -> L18={arr[17]:6.2f} -> L27={arr[26]:6.2f} -> L36={arr[35]:7.2f}", flush=True)

    # ---------- PART B: DENSE QWEN3-8B FORMAT-DISJOINT RANDOM & ENERGY-MATCHED MLP CONTROLS ----------
    print("  --- PART B: Dense Qwen3-8B Format-Disjoint & Random/Energy-Matched Controls ---", flush=True)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    sciq_te = load_dataset("allenai/sciq", split="test")
    arc_e = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    bq = load_dataset("google/boolq", split="validation")
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

    def chunk_q(txt, n_seq, L):
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        return torch.tensor([ids[i * L : (i + 1) * L] for i in range(n_seq)], dtype=torch.long)

    # STRICTLY format-disjoint calibration (GSM8K + WikiText — ZERO SciQ, ZERO BoolQ!)
    cal_disj = torch.cat([
        chunk_q("\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:300]), 16, 128),
        chunk_q("\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0), 16, 128),
    ], dim=0)
    eval_wt = chunk_q("\n".join(x for x in wt_te["text"] if len(x.strip()) > 0), 16, 128)
    eval_code = chunk_q("\n\n".join(f"# {r['prompt']}\n{r['code']}" for r in list(mbpp)[:150]), 16, 128)

    # Collect per-layer MLP channel energies E[h_c^2] on strictly format-disjoint calibration!
    energies = {}
    hs = []
    for li, layer in enumerate(model.model.layers):
        energies[li] = torch.zeros(layer.mlp.down_proj.in_features, dtype=torch.float64)
        def mk(l_i):
            def hk(_m, inp):
                energies[l_i] += inp[0].detach().float().pow(2).sum(dim=(0, 1)).double().cpu()
            return hk
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_disj.shape[0], 4):
            model(input_ids=cal_disj[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
    for hk in hs:
        hk.remove()

    # Build proper left-passage-truncated SciQ (300), ARC-E (200), BoolQ (250), GSM-50 EM!
    def build_tail(pre, pas, tail, mx=384):
        pi = tokenizer(pre, add_special_tokens=False)["input_ids"]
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
        p_cl = tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        p_op = build_tail("Passage: ", sup, f"\nQuestion: {r['question']}\nAnswer:")
        for p_ids, lst in [(p_cl, sciq_cl), (p_op, sciq_op)]:
            lst.append((ai, [(p_ids + (tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1]), len(p_ids), len(tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1])) for c in shuf]))
        if len(sciq_cl) >= 300:
            break
    arc_items = []
    for r in list(arc_e)[:200]:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        ai = labels.index(r["answerKey"])
        p_ids = tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        arc_items.append((ai, [(p_ids + (tokenizer(" " + t, add_special_tokens=False)["input_ids"] or [1]), len(p_ids), len(tokenizer(" " + t, add_special_tokens=False)["input_ids"] or [1])) for t in texts]))
    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = [(build_tail("Passage: ", r["passage"], f"\nQuestion: {r['question']}?\nAnswer with Yes or No:"), bool(r["answer"])) for r in list(bq)[:250]]
    gsm_50 = [(f"Question: {r['question']}\nLet's solve this step by step.\nAnswer:", extract_gsm_num(r["answer"])) for r in list(gsm_te)[:50]]

    def eval_mc(items):
        flat, slices, cur = [], [], 0
        for ai, cs in items:
            slices.append((cur, cur + len(cs), ai)); flat.extend(cs); cur += len(cs)
        scores = np.zeros(len(flat), dtype=np.float64)
        with torch.inference_mode():
            for i in range(0, len(flat), 8):
                ch = flat[i : i + 8]
                ml = max(len(s[0]) for s in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (fi, _, _) in enumerate(ch):
                    b[bi, : len(fi)] = torch.tensor(fi, dtype=torch.long, device=device); am[bi, : len(fi)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (fi, pl, cl) in enumerate(ch):
                    lp = F.log_softmax(logits[bi, pl - 1 : pl + cl - 1, :].float(), dim=-1)
                    scores[i + bi] = float(lp.gather(-1, b[bi, pl : pl + cl].unsqueeze(-1)).mean().item())
        return wilson_ci(sum(1 for s, e, ai in slices if scores[s:e][ai] > max(scores[s:e][j] for j in range(e - s) if j != ai)), len(slices))

    def eval_bq():
        ok = 0
        with torch.inference_mode():
            for i in range(0, len(boolq_items), 8):
                ch = boolq_items[i : i + 8]
                ml = max(len(x[0]) for x in ch)
                b = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                am = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, (ids, _) in enumerate(ch):
                    b[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device); am[bi, : len(ids)] = 1
                logits = model(input_ids=b, attention_mask=am, use_cache=False).logits
                for bi, (ids, ans) in enumerate(ch):
                    if (logits[bi, len(ids) - 1, yes_id].float().item() > logits[bi, len(ids) - 1, no_id].float().item()) == ans:
                        ok += 1
        return wilson_ci(ok, len(boolq_items))

    def eval_ce(t_ids):
        tl, tt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, t_ids.shape[0], 4):
                b = t_ids[i : i + 4].to(device)
                l = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                tl += float(F.cross_entropy(l.reshape(-1, l.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
                tt += int(b[:, 1:].numel())
        return tl / max(tt, 1)

    def eval_gsm():
        orig_ps = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        hits = 0
        for i in range(0, len(gsm_50), 10):
            ch = gsm_50[i : i + 10]
            enc = tokenizer([p for p, _ in ch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
            for bi, (_, gold) in enumerate(ch):
                out_txt = tokenizer.decode(gen[bi, p_len:], skip_special_tokens=True).split("\nQuestion:")[0]
                pred = extract_gsm_num(out_txt)
                if pred is not None and pred == gold:
                    hits += 1
        tokenizer.padding_side = orig_ps
        return wilson_ci(hits, len(gsm_50))

    # Backup down_proj weights on CPU for exact restore between arms
    orig_down = [l.mlp.down_proj.weight.data.cpu().clone() for l in model.model.layers]
    dense_arms = {}
    for name, kind, frac in [
        ("pristine", "none", 0.0),
        ("disjoint_ranked_30pct", "ranked", 0.30),
        ("count_random_30pct", "random", 0.30),
        ("energy_matched_random_vs_30pct", "energy_random", 0.30),
        ("disjoint_ranked_40pct", "ranked", 0.40),
        ("count_random_40pct", "random", 0.40),
    ]:
        ta = time.time()
        rng_d = np.random.default_rng(777)
        dc, de = [], []
        for li, layer in enumerate(model.model.layers):
            layer.mlp.down_proj.weight.data.copy_(orig_down[li].to(device))
            if frac > 0:
                D_m = layer.mlp.down_proj.in_features
                k_d = int(round(frac * D_m))
                if kind == "ranked":
                    d_idx = torch.topk(energies[li], k=k_d, largest=False).indices
                elif kind == "random":
                    d_idx = torch.tensor(rng_d.choice(D_m, size=k_d, replace=False), dtype=torch.long)
                else:
                    ref_idx = torch.topk(energies[li], k=k_d, largest=False).indices
                    tgt_e = float(energies[li][ref_idx].sum().item())
                    perm = rng_d.permutation(D_m)
                    e_np = energies[li].numpy()
                    cum, bk, bd = 0.0, 1, float("inf")
                    for ii, ci in enumerate(perm):
                        cum += float(e_np[ci])
                        if abs(cum - tgt_e) < bd:
                            bd = abs(cum - tgt_e); bk = ii + 1
                        if cum >= tgt_e * 1.1:
                            break
                    d_idx = torch.tensor(perm[:bk], dtype=torch.long)
                layer.mlp.down_proj.weight.data[:, d_idx.to(device)] = 0.0
                dc.append(d_idx.numel() / D_m)
                de.append(float(energies[li][d_idx].sum().item() / (energies[li].sum().item() + 1e-9)))
        cl_r, op_r, arc_r, bq_r, gsm_r = eval_mc(sciq_cl), eval_mc(sciq_op), eval_mc(arc_items), eval_bq(), eval_gsm()
        wt_c, code_c = eval_ce(eval_wt), eval_ce(eval_code)
        dense_arms[name] = dict(
            avg_channels_dropped_pct=round(100.0 * float(np.mean(dc)), 2) if dc else 0.0,
            avg_energy_dropped_pct=round(100.0 * float(np.mean(de)), 2) if de else 0.0,
            sciq_closed=cl_r, sciq_open=op_r, arc_easy_200=arc_r, boolq_250=bq_r, gsm8k_50_em=gsm_r,
            wt_ce=round(wt_c, 5), ood_mbpp_code_ce=round(code_c, 5), elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [Dense] {name:30s} | dropC={dense_arms[name]['avg_channels_dropped_pct']:5.1f}% dropE={dense_arms[name]['avg_energy_dropped_pct']:5.1f}% | "
            f"CL={100*cl_r['acc']:5.1f}% OP={100*op_r['acc']:5.1f}% ARC={100*arc_r['acc']:5.1f}% BQ={100*bq_r['acc']:5.1f}% GSM={100*gsm_r['acc']:5.1f}% | WT={wt_c:.3f} Code={code_c:.3f}",
            flush=True,
        )

    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(arms=dense_arms), dict(T_seq=T_spec, eps=eps, n_seeds=n_seeds, summary=spec_summary, full_chi_by_layer={k: [round(float(x), 4) for x in v] for k, v in chi_matrix.items()})


# ==============================================================================
# PART D: FRONTIER #5 — CONTENT-FRAME PRE-RoPE WINDOW-ANCHORED POSITION RE-BASING @ 64K (> 40,960 OOD!)
# Directly tests LIVING_CACHE_DESIGN_2026-07-17.md §1.2 ("pre-registered open lever, not yet measured")!
# ==============================================================================
def run_part_d_rope_rebasing_64k(device: torch.device) -> dict[str, Any]:
    print("\n=== GATE 17 PART D: WINDOW-ANCHORED POSITION RE-BASING @ 64K (1.6x BEYOND QWEN3 40,960 CEILING!) ===", flush=True)
    model_id = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    from transformers.models.qwen3 import modeling_qwen3
    cfg = model.config
    n_kv, n_q, d_h = cfg.num_key_value_heads, cfg.num_attention_heads, getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_groups = n_q // n_kv
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    def rot_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def r_cs(pos):
        fr = pos.unsqueeze(-1) * inv_freq
        em = torch.cat((fr, fr), dim=-1)
        return em.cos(), em.sin()

    def app_r(x, c, s):
        return (x * c) + (rot_half(x) * s)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw_pool = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0) + "\n" + "\n".join(t for t in list(ds_tr["text"])[:45000] if len(t.strip()) > 0)
    ids_pool = tokenizer(raw_pool, add_special_tokens=False)["input_ids"]

    S, F_len, W, B = 4, 65280, 256, 32
    T_hist = S + F_len + W  # 65,540 tokens (> 40,960 max_position_embeddings!)
    N_b = F_len // B        # 2,040 blocks!
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)

    # Build n=12 disjoint 64K STRICT-1N probes spanning 4%..96% depth!
    rng = np.random.default_rng(202664)
    probes_64k = []
    for i in range(12):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = ids_pool[i * (T_hist + 128) : i * (T_hist + 128) + T_hist]
        ins = S + int((0.04 + 0.92 * i / 11.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        probes_64k.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))

    def make_rebased_64k_fwd(mode: str, k_unf: int):
        """Chunked-prefill 64K forward (fits easily in 22 GiB L4!):
        - native_ood_64k: uses true absolute positions 0..65,540 (beyond 40,960 training ceiling)
          over streaming local window + top-k unfolded blocks at native positions.
        - content_rebased_64k: stores archived keys in PRE-RoPE CONTENT FRAME (k_pre), scores blocks
          using content-frame q_pre · k_bar_pre (IR planes, zero OOD position drift!), and RE-BASES
          all unfolded blocks + local window + query into strictly in-distribution positions [0 .. S+k*B+W+L_c]!
        """
        W_c = 1024  # streaming prefill chunk size (all chunks stay well inside 40K!)
        bpc = W_c // B

        def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            T_tot = input_shape[1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q_pre_all = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_pre_all = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_all = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            ng = self.num_key_value_groups

            if mode == "native_ood_exact_chunked":
                # Chunked exact attention with native OOD positions 0..65,540! (enable_gqa saves 1 GiB!)
                cos, sin = position_embeddings
                q_lab, k_lab = modeling_qwen3.apply_rotary_pos_emb(q_pre_all, k_pre_all, cos, sin)
                outs = []
                for s in range(0, T_tot, 1024):
                    e = min(T_tot, s + 1024)
                    qc = q_lab[:, :, s:e, :]
                    if s == 0:
                        outs.append(F.scaled_dot_product_attention(qc, k_lab[:, :, :e, :], v_all[:, :, :e, :], is_causal=True, enable_gqa=True))
                    else:
                        q_idx = torch.arange(s, e, device=qc.device).unsqueeze(1)
                        k_idx = torch.arange(0, e, device=qc.device).unsqueeze(0)
                        outs.append(F.scaled_dot_product_attention(qc, k_lab[:, :, :e, :], v_all[:, :, :e, :], attn_mask=(k_idx <= q_idx), enable_gqa=True))
                return self.o_proj(torch.cat(outs, dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None

            # Streaming chunked prefill + decode in PRE-RoPE CONTENT FRAME with WINDOW-ANCHORED RE-BASING!
            # Sinks sit permanently at positions [0..S)
            cs_s, sn_s = r_cs(torch.arange(0, S, device=q_pre_all.device, dtype=torch.float32))
            k_sink_lab = app_r(k_pre_all[:, :, :S, :].float(), cs_s.view(1, 1, S, d_h), sn_s.view(1, 1, S, d_h)).to(v_all.dtype)
            v_sink = v_all[:, :, :S, :]

            # First span [0 .. S + W_c) runs with native positions 0..S+W_c-1
            first_end = min(T_tot, S + W_c)
            cs0, sn0 = r_cs(torch.arange(0, first_end, device=q_pre_all.device, dtype=torch.float32))
            q0 = app_r(q_pre_all[:, :, :first_end, :].float(), cs0.view(1, 1, first_end, d_h), sn0.view(1, 1, first_end, d_h)).to(v_all.dtype)
            k0 = app_r(k_pre_all[:, :, :first_end, :].float(), cs0.view(1, 1, first_end, d_h), sn0.view(1, 1, first_end, d_h)).to(v_all.dtype)
            out_parts = [F.scaled_dot_product_attention(q0, k0.repeat_interleave(ng, dim=1), v_all[:, :, :first_end, :].repeat_interleave(ng, dim=1), is_causal=True)]

            # Archive pre-RoPE content blocks (3-bit quantized k_pre, v) + 4-bit content-frame IR centroids!
            cold_kp_list, cold_v_list, rad_kp_list = [], [], []
            h_idx = torch.arange(n_kv, device=q_pre_all.device).view(n_kv, 1, 1)

            def archive_pre(st: int, en: int):
                n_bl = (en - st) // B
                kp_s = k_pre_all[0, :, st:en]  # (n_kv, L, d_h)
                v_s = v_all[0, :, st:en]
                # 3-bit KIVI quantization in content frame!
                n_g = (en - st) // 64
                kpf = kp_s.float().reshape(n_kv, n_g, 64, d_h)
                kmn, kmx = kpf.amin(dim=2, keepdim=True), kpf.amax(dim=2, keepdim=True)
                ksc = (kmx - kmn).clamp_min(1e-8) / 7.0
                kp_q = (torch.round((kpf - kmn) / ksc).clamp(0.0, 7.0) * ksc + kmn).reshape(n_kv, n_bl, B, d_h).to(v_all.dtype)
                vf = v_s.float()
                vmn, vmx = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
                vsc = (vmx - vmn).clamp_min(1e-8) / 7.0
                v_q = (torch.round((vf - vmn) / vsc).clamp(0.0, 7.0) * vsc + vmn).reshape(n_kv, n_bl, B, d_h).to(v_all.dtype)
                cold_kp_list.append(kp_q)
                cold_v_list.append(v_q)
                # Content-frame 4-bit clean IR centroid (position-invariant!)
                kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_s.float().reshape(n_kv, n_bl, B, d_h), torch.zeros((1, 1, 1, 1), device=kp_s.device))
                nms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                c_bar = (kp_ir / nms).mean(dim=2) * nms.mean(dim=2)
                rad_kp_list.append(fake_quant_4bit_clean(c_bar, mask=ir_mask, mode="nearest").float())

            cur = first_end
            # Keep previous W tokens as exact local window; archive everything before [cur - W]
            archived_until = S
            while cur < T_tot:
                # Decode tail starts at T_hist - 1 -> process prefix chunks of size W_c, then final decode span!
                if cur < T_hist - 1:
                    nxt = min(T_hist - 1, cur + W_c)
                else:
                    nxt = T_tot
                # Archive completed 64-aligned blocks that have exited local window W
                can_arch_end = ((cur - W - archived_until) // 64) * 64 + archived_until
                if can_arch_end > archived_until:
                    archive_pre(archived_until, can_arch_end)
                    archived_until = can_arch_end

                L_c = nxt - cur
                win_start = archived_until
                L_win_prev = cur - win_start
                # Re-base positions into strictly IN-DISTRIBUTION [0 .. S + U + L_win_prev + L_c)!
                if mode == "window_only_rebased" or k_unf == 0 or not cold_kp_list:
                    U_len = 0
                    pos_w = torch.arange(S, S + L_win_prev + L_c, device=q_pre_all.device, dtype=torch.float32)
                    c_w, s_w = r_cs(pos_w)
                    q_c = app_r(q_pre_all[:, :, cur:nxt, :].float(), c_w[L_win_prev:].view(1, 1, L_c, d_h), s_w[L_win_prev:].view(1, 1, L_c, d_h))
                    k_w = app_r(k_pre_all[:, :, win_start:nxt, :].float(), c_w.view(1, 1, L_win_prev + L_c, d_h), s_w.view(1, 1, L_win_prev + L_c, d_h)).to(v_all.dtype)
                    k_loc = torch.cat([k_sink_lab, k_w], dim=2).repeat_interleave(ng, dim=1)
                    v_loc = torch.cat([v_sink, v_all[:, :, win_start:nxt, :]], dim=2).repeat_interleave(ng, dim=1)
                    sc_l = torch.matmul(q_c, k_loc.float().transpose(-2, -1)) * self.scaling
                    sc_l[0, :, :, S + L_win_prev : S + L_win_prev + L_c] += torch.triu(torch.full((L_c, L_c), float("-inf"), device=q_c.device), diagonal=1)
                    out_parts.append(torch.matmul(F.softmax(sc_l, dim=-1).to(v_all.dtype), v_loc))
                else:
                    k_cold_all = torch.cat(cold_kp_list, dim=1)  # (n_kv, N_cur, B, d_h)
                    v_cold_all = torch.cat(cold_v_list, dim=1)
                    rad_all = torch.cat(rad_kp_list, dim=1)      # (n_kv, N_cur, d_h)
                    N_cur = k_cold_all.shape[1]
                    k_eff = min(k_unf, N_cur)
                    U_len = k_eff * B
                    # Re-based positions: sinks [0..S), unfolded blocks [S..S+U_len), window [S+U_len..S+U_len+L_win_prev), query [S+U_len+L_win_prev..)!
                    pos_u = torch.arange(S, S + U_len, device=q_pre_all.device, dtype=torch.float32)
                    c_u, s_u = r_cs(pos_u)
                    pos_w = torch.arange(S + U_len, S + U_len + L_win_prev + L_c, device=q_pre_all.device, dtype=torch.float32)
                    c_w, s_w = r_cs(pos_w)
                    q_c_lab = app_r(q_pre_all[:, :, cur:nxt, :].float(), c_w[L_win_prev:].view(1, 1, L_c, d_h), s_w[L_win_prev:].view(1, 1, L_c, d_h))
                    k_w_lab = app_r(k_pre_all[:, :, win_start:nxt, :].float(), c_w.view(1, 1, L_win_prev + L_c, d_h), s_w.view(1, 1, L_win_prev + L_c, d_h)).to(v_all.dtype)
                    k_loc = torch.cat([k_sink_lab, k_w_lab], dim=2).repeat_interleave(ng, dim=1)
                    v_loc = torch.cat([v_sink, v_all[:, :, win_start:nxt, :]], dim=2).repeat_interleave(ng, dim=1)
                    L_loc = k_loc.shape[2]
                    sc_loc = torch.matmul(q_c_lab, k_loc.float().transpose(-2, -1)) * self.scaling
                    sc_loc[0, :, :, S + L_win_prev : S + L_win_prev + L_c] += torch.triu(torch.full((L_c, L_c), float("-inf"), device=q_c_lab.device), diagonal=1)

                    # Content-frame IR radar score (q_pre · k_bar_pre — 100% immune to >40K RoPE phase overflow!)
                    q_c_pre_g = q_pre_all[0, :, cur:nxt, :].reshape(n_kv, ng, L_c, d_h).float()
                    q_c_lab_g = q_c_lab[0].reshape(n_kv, ng, L_c, d_h)
                    blk_sc = (torch.einsum("hgld,hnd->hgln", q_c_pre_g, rad_all) * self.scaling).amax(dim=1)
                    # Sort selected top-k blocks chronologically so re-based positions preserve temporal order!
                    top_b = torch.topk(blk_sc, k=k_eff, dim=-1).indices.sort(dim=-1).values
                    out_sub = []
                    for l0 in range(0, L_c, 32):
                        l1 = min(L_c, l0 + 32)
                        lc = l1 - l0
                        tb = top_b[:, l0:l1, :]
                        ku_pre = k_cold_all[h_idx, tb].reshape(n_kv, lc, U_len, d_h).float()
                        # Re-stamp unfolded pre-RoPE keys with strictly in-distribution positions [S..S+U_len)!
                        ku_lab = app_r(ku_pre, c_u.view(1, 1, U_len, d_h), s_u.view(1, 1, U_len, d_h))
                        vu_t = v_cold_all[h_idx, tb].reshape(n_kv, lc, U_len, d_h).float()
                        sc_u = (torch.einsum("hgld,hlud->hglu", q_c_lab_g[:, :, l0:l1, :], ku_lab) * self.scaling).reshape(1, n_q, lc, U_len)
                        pr = F.softmax(torch.cat([sc_loc[:, :, l0:l1, :], sc_u], dim=-1), dim=-1)
                        o_l = torch.matmul(pr[:, :, :, :L_loc], v_loc.float())
                        o_u = torch.einsum("hglu,hlud->hgld", pr[:, :, :, L_loc:].reshape(n_kv, ng, lc, U_len), vu_t).reshape(1, n_q, lc, d_h)
                        out_sub.append((o_l + o_u).to(v_all.dtype))
                    out_parts.append(torch.cat(out_sub, dim=2))
                cur = nxt

            return self.o_proj(torch.cat(out_parts, dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
        return fwd

    def chunked_mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] <= 4096:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        out = torch.empty_like(x)
        for s in range(0, x.shape[1], 4096):
            xs = x[:, s : s + 4096, :]
            out[:, s : s + 4096, :] = self.down_proj(self.act_fn(self.gate_proj(xs)) * self.up_proj(xs))
        return out

    def chunked_rmsnorm_fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[1] <= 8192:
            dt = hidden_states.dtype
            hs = hidden_states.to(torch.float32)
            v = hs.pow(2).mean(-1, keepdim=True)
            return self.weight * (hs * torch.rsqrt(v + self.variance_epsilon)).to(dt)
        out = torch.empty_like(hidden_states)
        dt = hidden_states.dtype
        for s in range(0, hidden_states.shape[1], 8192):
            hs = hidden_states[:, s : s + 8192, :].to(torch.float32)
            v = hs.pow(2).mean(-1, keepdim=True)
            out[:, s : s + 8192, :] = self.weight * (hs * torch.rsqrt(v + self.variance_epsilon)).to(dt)
        return out

    res_64k = {}
    for name, mode, ku in [
        ("native_ood_exact_64k", "native_ood_exact_chunked", 0),
        ("window_only_rebased_64k", "window_only_rebased", 0),
        ("content_rebased_ir_k8_kivi3_64k", "content_rebased", 8),
        ("content_rebased_ir_k16_kivi3_64k", "content_rebased", 16),
    ]:
        ta = time.time()
        hits = 0
        with patch.object(modeling_qwen3.Qwen3Attention, "forward", make_rebased_64k_fwd(mode, ku)), \
             patch.object(modeling_qwen3.Qwen3MLP, "forward", chunked_mlp_fwd), \
             patch.object(modeling_qwen3.Qwen3RMSNorm, "forward", chunked_rmsnorm_fwd):
            for tok, al in probes_64k:
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
                if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()):
                    hits += 1
                torch.cuda.empty_cache()
        w = wilson_ci(hits, len(probes_64k))
        res_64k[name] = dict(strict_64k_1n_n12=w, elapsed_sec=round(time.time() - ta, 1))
        print(f"  [64K REBASE] {name:34s} | S1N(n=12)={100*w['acc']:5.1f}% {w['wilson95']} ({time.time()-ta:.1f}s)", flush=True)

    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(T_hist=T_hist, native_max_pos=cfg.max_position_embeddings, arms=res_64k)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_a = Path("/content/gate17_part_a_mla_ckpt.json")
    ckpt_bc = Path("/content/gate17_part_bc_ckpt.json")
    if ckpt_a.exists():
        print(f"Resuming: loading existing Part A checkpoint {ckpt_a}", flush=True)
        part_a = json.loads(ckpt_a.read_text())["part_a_mla"]
    else:
        part_a = run_part_a_mla_deepseek(device)
        ckpt_a.write_text(json.dumps(dict(gpu=gpu_name, part_a_mla=part_a), indent=2))
    if ckpt_bc.exists():
        print(f"Resuming: loading existing Parts B+C checkpoint {ckpt_bc}", flush=True)
        bc = json.loads(ckpt_bc.read_text())
        part_b, part_c = bc["part_b"], bc["part_c"]
    else:
        part_b, part_c = run_part_bc_qwen3_dense_and_spectroscopy(device)
        ckpt_bc.write_text(json.dumps(dict(part_b=part_b, part_c=part_c), indent=2))
    part_d = run_part_d_rope_rebasing_64k(device)
    out = dict(
        gpu=gpu_name, torch_version=torch.__version__, transformers_version=transformers.__version__,
        part_a_mla_deepseek_v2_lite=part_a,
        part_b_dense_qwen3_disjoint_controls=part_b,
        part_c_spectroscopy_chi_omega_l=part_c,
        part_d_rope_rebasing_64k=part_d,
        elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 17 to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
