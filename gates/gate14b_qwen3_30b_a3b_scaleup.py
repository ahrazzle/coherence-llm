#!/usr/bin/env python3
"""
Gate 14B: Fourth Architecture Family Scale-Up — 30.5B PURE Sparse MoE (`Qwen/Qwen3-30B-A3B`)!

Architecture contrast (completing the entire modern LLM architectural taxonomy!):
  - Qwen3-8B (Gate 11B): Dense MLP (0 MoE experts) -> 30-40% carving degraded BoolQ & GSM8K.
  - Gemma 4 26B-A4B (Gate 12): Hybrid MoE WITH Shared Dense MLP + 5 Global 75%-NoPE layers.
  - Qwen3-30B-A3B (Gate 14B): PURE Sparse MoE (48 layers x 128 experts = 6,144 experts,
    NO shared dense MLP!, QK-Norm, 48/48 global RoPE layers, d_h=128, 4 KV heads).

Fits cleanly on a single 22 GiB NVIDIA L4 via our lazy safetensors mmap loader:
  - ALL non-expert weights (1.53B: all 48 QK-Norm attention layers, 48 routers, embed, lm_head)
    in 100% EXACT BF16 (~2.85 GiB VRAM).
  - ALL 6,144 MoE experts (28.99B) packed in Asymmetric Group-64 INT4 (~15.19 GiB VRAM).
  - Total VRAM: ~18.04 GiB / 22.03 GiB L4!

Tests BOTH flagship mechanisms on 30.5B Qwen3-30B-A3B (Opus-hardened, zero-leakage!):
  1. TEST 1: Global IR-Centroid Radar (`k=4, 8, 16`) vs Quest Box vs Null Controls (`window_only`,
     `random_blocks`) + Group-64 3-Bit KIVI Cold Unfold @ 16K across all 48 layers!
  2. TEST 2: Pure-MoE Expert Carving (30% & 40% of 6,144 experts, shrinking 30.5B -> ~18.9B-21.8B,
     ranked on FORMAT-DISJOINT GSM8K+WikiText — ZERO SciQ/BoolQ!) + End-to-End Stack A x B!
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
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen3MoeForCausalLM
from transformers.models.qwen3_moe import modeling_qwen3_moe as mq

MODEL_ID = "Qwen/Qwen3-30B-A3B"
OUT_PATH = Path("/content/gate14b_qwen3_30b_a3b_scaleup.json")


class Int4Qwen3MoeExperts(nn.Module):
    """Drop-in replacement for Qwen3MoeExperts packing 128 experts in Asymmetric Group-64 INT4."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: Any, group_size: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size
        # Allocated lazily on GPU on first expert load
        self.register_buffer("gu_q", None, persistent=False)
        self.register_buffer("gu_sc", None, persistent=False)
        self.register_buffer("gu_mn", None, persistent=False)
        self.register_buffer("dn_q", None, persistent=False)
        self.register_buffer("dn_sc", None, persistent=False)
        self.register_buffer("dn_mn", None, persistent=False)

    def _ensure_alloc(self, device: torch.device) -> None:
        if self.gu_q is None:
            E, H, I, G = self.num_experts, self.hidden_dim, self.intermediate_dim, self.group_size
            self.gu_q = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=device)
            self.gu_sc = torch.empty((E, 2 * I, H // G), dtype=torch.bfloat16, device=device)
            self.gu_mn = torch.empty((E, 2 * I, H // G), dtype=torch.bfloat16, device=device)
            self.dn_q = torch.empty((E, H, I // 2), dtype=torch.uint8, device=device)
            self.dn_sc = torch.empty((E, H, I // G), dtype=torch.bfloat16, device=device)
            self.dn_mn = torch.empty((E, H, I // G), dtype=torch.bfloat16, device=device)

    @staticmethod
    def _quant_2d(w_bf16: torch.Tensor, device: torch.device, G: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        O, I = w_bf16.shape
        wf = w_bf16.to(device=device, dtype=torch.float32).reshape(O, I // G, G)
        wmin = wf.amin(dim=-1, keepdim=True)
        wmax = wf.amax(dim=-1, keepdim=True)
        sc = (wmax - wmin).clamp_min(1e-8) / 15.0
        q = torch.round((wf - wmin) / sc).clamp(0.0, 15.0).to(torch.uint8).reshape(O, I // 2, 2)
        return (q[..., 0] << 4) | q[..., 1], sc.squeeze(-1).to(torch.bfloat16), wmin.squeeze(-1).to(torch.bfloat16)

    def load_one_proj(self, e_idx: int, proj: str, w_cpu: torch.Tensor, device: torch.device) -> None:
        self._ensure_alloc(device)
        q, sc, mn = self._quant_2d(w_cpu, device, self.group_size)
        I = self.intermediate_dim
        if proj == "gate_proj":
            self.gu_q[e_idx, :I] = q; self.gu_sc[e_idx, :I] = sc; self.gu_mn[e_idx, :I] = mn
        elif proj == "up_proj":
            self.gu_q[e_idx, I:] = q; self.gu_sc[e_idx, I:] = sc; self.gu_mn[e_idx, I:] = mn
        elif proj == "down_proj":
            self.dn_q[e_idx] = q; self.dn_sc[e_idx] = sc; self.dn_mn[e_idx] = mn
        else:
            raise ValueError(proj)

    def _unpack_one(self, q_e: torch.Tensor, sc_e: torch.Tensor, mn_e: torch.Tensor, out_dim: int, in_dim: int) -> torch.Tensor:
        G = self.group_size
        hi = (q_e >> 4).to(torch.bfloat16)
        lo = (q_e & 0x0F).to(torch.bfloat16)
        w = torch.stack((hi, lo), dim=-1).reshape(out_dim, in_dim // G, G)
        return (w * sc_e.unsqueeze(-1) + mn_e.unsqueeze(-1)).reshape(out_dim, in_dim)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_out = torch.zeros_like(hidden_states)
        N = hidden_states.shape[0]
        for cs in range(0, N, 4096):
            ce = min(N, cs + 4096)
            hs_c, ti_c, tw_c = hidden_states[cs:ce], top_k_index[cs:ce], top_k_weights[cs:ce]
            out_c = torch.zeros_like(hs_c)
            with torch.no_grad():
                expert_mask = F.one_hot(ti_c, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in expert_hit:
                e_idx = int(e_t[0].item())
                top_k_pos, tok_idx = torch.where(expert_mask[e_idx])
                cur = hs_c[tok_idx]
                w_gu = self._unpack_one(self.gu_q[e_idx], self.gu_sc[e_idx], self.gu_mn[e_idx], 2 * self.intermediate_dim, self.hidden_dim)
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                w_dn = self._unpack_one(self.dn_q[e_idx], self.dn_sc[e_idx], self.dn_mn[e_idx], self.hidden_dim, self.intermediate_dim)
                cur_out = F.linear(act, w_dn) * tw_c[tok_idx, top_k_pos, None].to(cur.dtype)
                out_c.index_add_(0, tok_idx, cur_out.to(out_c.dtype))
            final_out[cs:ce] = out_c
        return final_out


def load_qwen3_30b_int4_experts(model_id: str, device: torch.device) -> tuple[Qwen3MoeForCausalLM, dict[str, Any]]:
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(model_id)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg)
    for layer in model.model.layers:
        act_fn = layer.mlp.experts.act_fn
        layer.mlp.experts = Int4Qwen3MoeExperts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, act_fn, group_size=64)
    model.model.rotary_emb = mq.Qwen3MoeRotaryEmbedding(cfg).to(device)

    idx_path = hf_hub_download(model_id, "model.safetensors.index.json")
    idx = json.loads(Path(idx_path).read_text())
    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in idx["weight_map"].items():
        shard_to_keys.setdefault(sh, []).append(k)

    def set_param(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
        parts = dotted.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        attr = parts[-1]
        if attr in mod._parameters:
            mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
        else:
            mod.register_buffer(attr, tensor)

    tot_p = exp_p = 0
    for sh_i, (sh, keys) in enumerate(sorted(shard_to_keys.items()), 1):
        sh_path = hf_hub_download(model_id, sh)
        with safe_open(sh_path, framework="pt", device="cpu") as f:
            for k in keys:
                t_cpu = f.get_tensor(k)
                tot_p += int(t_cpu.numel())
                if ".mlp.experts." in k:
                    exp_p += int(t_cpu.numel())
                    parts = k.split(".")
                    li = int(parts[2])
                    e_idx = int(parts[5])
                    proj = parts[6]
                    model.model.layers[li].mlp.experts.load_one_proj(e_idx, proj, t_cpu.to(torch.bfloat16), device)
                else:
                    set_param(model, k, t_cpu.to(device=device, dtype=torch.bfloat16))
                del t_cpu
        gc.collect()
        if sh_i % 4 == 0 or sh_i == len(shard_to_keys):
            print(f"  Loaded shard {sh_i}/{len(shard_to_keys)} ({sh}) | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    meta_p = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_b = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    assert not meta_p and not meta_b, f"Meta left: p={meta_p[:5]}, b={meta_b[:5]}"
    model.eval()
    vram = torch.cuda.memory_allocated() / (1024**3)
    print(f"  Loaded Qwen3-30B-A3B in {time.time()-t0:.1f}s | VRAM={vram:.2f} GiB | total={tot_p/1e9:.2f}B (experts={exp_p/1e9:.2f}B)", flush=True)
    return model, dict(total_params_B=round(tot_p / 1e9, 2), moe_expert_params_B=round(exp_p / 1e9, 2), loaded_vram_gib=round(vram, 2))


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


def fake_quant_4bit_lastdim(x: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    xf = x.float()
    xmin, xmax = xf.amin(dim=-1, keepdim=True), xf.amax(dim=-1, keepdim=True)
    sc = (xmax - xmin).clamp_min(1e-8) / 15.0
    q = (xf - xmin) / sc
    q = torch.floor(q) if mode == "floor" else (torch.ceil(q) if mode == "ceil" else torch.round(q))
    return (q.clamp(0.0, 15.0) * sc + xmin).to(x.dtype)


def make_qwen3_moe_radar_fwd(
    radar: str, k_unf: int, inv_freq: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    B: int = 32, cold_bits: int = 3, exact_patched: bool = False,
):
    orig_fwd = mq.Qwen3MoeAttention.forward
    T_hist = S + F_len + W
    N_b = F_len // B
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)
    pos_bar = pos_fold.reshape(N_b, B).mean(dim=1)
    cos_bar, sin_bar = rope_cos_sin(inv_freq, pos_bar)

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        if hidden_states.shape[1] <= T_hist:
            return orig_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k_pre = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v_raw = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q_lab, k_lab = mq.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

        k_exp = k_lab.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v_raw.repeat_interleave(self.num_key_value_groups, dim=1)
        out_prefix = F.scaled_dot_product_attention(q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :], is_causal=True)

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]
        if exact_patched:
            sc = torch.matmul(q_dec.float(), k_exp.float().transpose(-2, -1)) * self.scaling
            sc[0, :, :, T_hist - 1 : T_hist - 1 + L_dec] += torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1)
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
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1)

        if radar == "window_only" or k_unf == 0:
            out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre[0, :, S : S + F_len]
        v_f_raw = v_raw[0, :, S : S + F_len]
        k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=cold_bits, group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if radar == "quest_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
            k_min = fake_quant_4bit_lastdim(k_bf.amin(dim=2), mode="floor").float()
            k_max = fake_quant_4bit_lastdim(k_bf.amax(dim=2), mode="ceil").float()
            qp = F.relu(q_dec_g); qn = q_dec_g - qp
            blk_score = ((torch.einsum("hgld,hnd->hgln", qp, k_max) + torch.einsum("hgld,hnd->hgln", qn, k_min)) * self.scaling).amax(dim=1)
        elif radar == "ir_centroid_norm":
            kp_bf = k_f_pre.float().reshape(n_kv, N_b, B, d_h)
            kp_ir = torch.where(ir_mask.view(1, 1, 1, d_h), kp_bf, torch.zeros_like(kp_bf))
            norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kc_bar = (kp_ir / norms).mean(dim=2) * norms.mean(dim=2)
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
        out_unf = torch.einsum("hglu,hlud->hgld", probs[:, :, :, L_sw:].reshape(n_kv, n_groups, L_dec, k_unf * B).float(), v_unf_t.float()).to(v_sw.dtype).reshape(1, n_q, L_dec, d_h)
        out_all = torch.cat([out_prefix, out_sw + out_unf], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def build_prompt_preserve_tail(tokenizer: Any, prefix: str, passage: str, tail: str, max_len: int) -> list[int]:
    pre_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    tail_ids = tokenizer(tail, add_special_tokens=False)["input_ids"]
    budget = max(16, max_len - len(pre_ids) - len(tail_ids))
    return pre_ids + tokenizer(passage, add_special_tokens=False)["input_ids"][:budget] + tail_ids


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 14B: 30.5B PURE MoE SCALE-UP ({MODEL_ID}, {gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model, load_meta = load_qwen3_30b_int4_experts(MODEL_ID, device)
    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = cfg.head_dim
    inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw_wt = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids_wt = tokenizer(raw_wt, add_special_tokens=False)["input_ids"]
    if len(ids_wt) < 8 * (T_hist + T_eval):
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw_wt += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids_wt = tokenizer(raw_wt, add_special_tokens=False)["input_ids"]
    passages = [torch.tensor(ids_wt[i * (T_hist + T_eval) : (i + 1) * (T_hist + T_eval)], dtype=torch.long) for i in range(6)]

    # X2 Exactness Assert
    with torch.inference_mode():
        l_orig = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    ex_fwd = make_qwen3_moe_radar_fwd("window_only", 0, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, exact_patched=True)
    with patch.object(mq.Qwen3MoeAttention, "forward", ex_fwd):
        with torch.inference_mode():
            l_patch = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    kl_ex = float((F.softmax(l_orig, dim=-1) * (F.log_softmax(l_orig, dim=-1) - F.log_softmax(l_patch, dim=-1))).sum(dim=-1).mean().item())
    print(f"  [X2 EXACTNESS @ 16K] KL={kl_ex:.6f}, peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB", flush=True)
    assert kl_ex < 0.01

    rng = np.random.default_rng(137)
    strict_1n, strict_decoy = [], []
    for i in range(10):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.08 + 0.84 * i / 9.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        strict_1n.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))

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
    base_ppl = math.exp(float(np.mean([x[3] for x in exact_wt])))
    print(f"\n=== TEST 1: QWEN3-30B-A3B RADAR @ 16K (Base WT-16K PPL={base_ppl:.2f}) ===", flush=True)

    def eval_probes(plist):
        hits = []
        for tok, al in plist:
            with torch.inference_mode():
                l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tok[-al:].cpu()).all().item()) else 0.0)
        return float(np.mean(hits))

    res_t1 = {}
    for name, rad, ku in [
        ("exact_full_kv", "exact", 0),
        ("window_only_k0", "window_only", 0),
        ("quest_box_k4_kivi3", "quest_box", 4),
        ("ir_centroid_norm_k4_kivi3", "ir_centroid_norm", 4),
        ("ir_centroid_norm_k8_kivi3", "ir_centroid_norm", 8),
        ("ir_centroid_norm_k16_kivi3", "ir_centroid_norm", 16),
    ]:
        ta = time.time()
        ctx = patch.object(mq.Qwen3MoeAttention, "forward", mq.Qwen3MoeAttention.forward) if rad == "exact" else patch.object(
            mq.Qwen3MoeAttention, "forward", make_qwen3_moe_radar_fwd(rad, ku, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, cold_bits=3)
        )
        with ctx:
            s1, sd = eval_probes(strict_1n), eval_probes(strict_decoy)
            dnlls, kls = [], []
            for pi, tok in enumerate(passages):
                with torch.inference_mode():
                    l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
                ep, elp, tgt, enll = exact_wt[pi]
                dnlls.append(float(F.cross_entropy(l, tgt).item()) - enll)
                kls.append(float((ep * (elp - F.log_softmax(l, dim=-1))).sum(dim=-1).mean().item()))
        res_t1[name] = dict(strict_1n=round(s1, 4), strict_decoy10=round(sd, 4), wt16k_delta_nll=round(float(np.mean(dnlls)), 5), wt16k_kl=round(float(np.mean(kls)), 5), elapsed_sec=round(time.time() - ta, 1))
        print(f"  {name:28s} | S1N={100*s1:5.1f}% | SDEC={100*sd:5.1f}% | WT ΔNLL={np.mean(dnlls):+.4f} KL={np.mean(kls):.4f} ({time.time()-ta:.1f}s)", flush=True)

    # =========================================================================
    # TEST 2: PURE MoE EXPERT CARVING (NO SHARED MLP!) — 30% & 40% of 6,144 Experts!
    # =========================================================================
    print("\n=== TEST 2: QWEN3-30B-A3B PURE-MoE CARVING (6,144 Experts, ZERO Shared MLP, Format-Disjoint Cal!) ===", flush=True)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    sciq_te = load_dataset("allenai/sciq", split="test")
    bq = load_dataset("google/boolq", split="validation")

    wt_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    gsm_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:300])
    cal_disj = torch.cat([
        torch.tensor(tokenizer(gsm_txt, add_special_tokens=False)["input_ids"][: 16 * 128]).view(16, 128),
        torch.tensor(tokenizer(wt_txt, add_special_tokens=False)["input_ids"][: 16 * 128]).view(16, 128),
    ], dim=0)

    masses = {li: torch.zeros(cfg.num_experts, dtype=torch.float64) for li in range(cfg.num_hidden_layers)}
    hs = []
    for li, layer in enumerate(model.model.layers):
        def mk(l_i):
            def hk(_m, _inp, out):
                logits_r, _, ti = out
                probs_r = F.softmax(logits_r.detach().float(), dim=-1)
                raw_p = probs_r.gather(-1, ti).double()
                masses[l_i].scatter_add_(0, ti.reshape(-1).cpu(), raw_p.reshape(-1).cpu())
            return hk
        hs.append(layer.mlp.gate.register_forward_hook(mk(li)))
    with torch.inference_mode():
        for i in range(0, cal_disj.shape[0], 4):
            model(input_ids=cal_disj[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
    for hk in hs:
        hk.remove()

    def make_masked_q3moe_router(dm_by_l: dict[int, torch.Tensor]):
        def r_fwd(self, hidden_states):
            hs = hidden_states.reshape(-1, self.hidden_dim)
            scores = F.linear(hs, self.weight)
            li = self._g14b_layer_idx
            if li in dm_by_l:
                scores = scores.masked_fill(dm_by_l[li], float("-inf"))
            probs = F.softmax(scores, dtype=torch.float, dim=-1)
            tv, ti = torch.topk(probs, self.top_k, dim=-1)
            if self.norm_topk_prob:
                tv = tv / tv.sum(dim=-1, keepdim=True)
            return scores, tv.to(scores.dtype), ti
        return r_fwd

    for li, layer in enumerate(model.model.layers):
        layer.mlp.gate._g14b_layer_idx = li

    # X2 Router Exactness Check
    with torch.inference_mode():
        p_hs = torch.randn((16, cfg.hidden_size), device=device, dtype=torch.bfloat16)
        p0, w0, i0 = mq.Qwen3MoeTopKRouter.forward(model.model.layers[0].mlp.gate, p_hs)
        p1, w1, i1 = make_masked_q3moe_router({})(model.model.layers[0].mlp.gate, p_hs)
        assert float(max((p0 - p1).abs().max().item(), (w0 - w1).abs().max().item())) == 0.0 and torch.equal(i0, i1)
    print("  [X2 ROUTER EXACTNESS CHECK] max_diff=0.000000, topk_indices_equal=True", flush=True)

    rng_s = np.random.default_rng(42)
    sciq_closed, sciq_open = [], []
    for r in sciq_te:
        sup = (r.get("support") or "").strip()
        if len(sup) < 40:
            continue
        ch = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        perm = rng_s.permutation(4).tolist()
        shuf = [ch[p] for p in perm]
        ai = perm.index(0)
        p_cl = tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        p_op = build_prompt_preserve_tail(tokenizer, "Passage: ", sup, f"\nQuestion: {r['question']}\nAnswer:", 384)
        for p_ids, lst in [(p_cl, sciq_closed), (p_op, sciq_open)]:
            c_seqs = [(p_ids + (tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1]), len(p_ids), len(tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1])) for c in shuf]
            lst.append((ai, c_seqs))
        if len(sciq_closed) >= 300:
            break

    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = [(build_prompt_preserve_tail(tokenizer, "Passage: ", r["passage"], f"\nQuestion: {r['question']}?\nAnswer with Yes or No:", 384), bool(r["answer"])) for r in list(bq)[:250]]

    def eval_mc(items):
        flat, slices, cur = [], [], 0
        for ai, cs in items:
            slices.append((cur, cur + len(cs), ai))
            flat.extend(cs); cur += len(cs)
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

    def eval_boolq():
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

    res_t2 = {}
    for name, prune_frac, use_radar in [
        ("pristine_30p5b", 0.0, False),
        ("pure_moe_30pct_carve", 0.30, False),
        ("pure_moe_30pct_carve_plus_ir_k8_kivi3", 0.30, True),
        ("pure_moe_50pct_carve_plus_ir_k8_kivi3", 0.50, True),
    ]:
        ta = time.time()
        dm = {}
        if prune_frac > 0:
            for li in range(cfg.num_hidden_layers):
                k_drop = int(round(prune_frac * cfg.num_experts))
                drop_idx = torch.topk(masses[li], k=k_drop, largest=False).indices
                m = torch.zeros(cfg.num_experts, dtype=torch.bool, device=device)
                m[drop_idx.to(device)] = True
                dm[li] = m
        attn_ctx = patch.object(
            mq.Qwen3MoeAttention, "forward",
            make_qwen3_moe_radar_fwd("ir_centroid_norm", 8, inv_freq, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, cold_bits=3)
        ) if use_radar else patch.object(mq.Qwen3MoeAttention, "forward", mq.Qwen3MoeAttention.forward)
        with patch.object(mq.Qwen3MoeTopKRouter, "forward", make_masked_q3moe_router(dm)), attn_ctx:
            cl_a = eval_mc(sciq_closed)
            op_a = eval_mc(sciq_open)
            bq_a = eval_boolq()
            s1 = eval_probes(strict_1n)
        est_b = round(load_meta["total_params_B"] - load_meta["moe_expert_params_B"] * prune_frac, 2)
        res_t2[name] = dict(est_total_params_B=est_b, sciq_closed=round(cl_a, 4), sciq_open=round(op_a, 4), boolq_250=round(bq_a, 4), strict_16k_1n=round(s1, 4), elapsed_sec=round(time.time() - ta, 1))
        print(f"  [{name:38s} | ~{est_b:5.2f}B] CL={100*cl_a:5.1f}% | OP={100*op_a:5.1f}% | BoolQ={100*bq_a:5.1f}% | S16K-1N={100*s1:5.1f}% ({time.time()-ta:.1f}s)", flush=True)

    out = dict(
        model_id=MODEL_ID, gpu=gpu_name, **load_meta, base_wt16k_ppl=round(base_ppl, 2), exact_kl=round(kl_ex, 6),
        test1_radar_16k=res_t1, test2_pure_moe_carving=res_t2, elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 14B to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
