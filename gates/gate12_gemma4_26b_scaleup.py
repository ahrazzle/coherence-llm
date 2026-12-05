#!/usr/bin/env python3
"""
Gate 12 (Opus-Hardened, Dual-Mode BF16 / L4-INT4-Experts):
26B MoE Scale-Up on `google/gemma-4-26B-A4B` (BASE, ungated!).

Supports BOTH:
  - >= 64 GiB VRAM (G4 / H100 / A100): loads full text backbone in pure BF16 (~47 GiB VRAM).
  - 20-63 GiB VRAM (NVIDIA L4 22 GiB!): loads ALL non-expert weights (2.38B: ALL 30 attention
    layers including all 5 global 75%-NoPE d_h=512 layers, ALL 30 routers, ALL 30 shared MLPs,
    embeddings & lm_head) in 100% EXACT BF16 (4.44 GiB), and packs ONLY the 3,840 MoE expert
    matrices (22.84B) in Asymmetric Group-64 INT4 (12.05 GiB) -> ~16.5 GiB total VRAM!
  - Streams safetensors shards lazily via `safe_open` (mmap) so host RAM stays < 4 GiB,
    and optionally deletes cached shard files after GPU load if disk is tight.

Incorporates EVERY P0 & P1 audit fix from Claude Opus's pre-launch code review:
  - Uses pure text-only `Gemma4ForCausalLM(cfg.get_text_config())` (657/657 exact text keys + tied lm_head).
  - Prepends `<bos>` (`tokenizer.bos_token_id`) to EVERY sequence (passages, needles, SciQ, BoolQ, GSM8K).
  - Runs BOTH exactness checks before any experimental arm:
      (1) Patched Global Attention (zero compression) vs native `Gemma4TextAttention.forward` on 16K!
      (2) Custom `Gemma4TextRouter.forward` (empty mask) vs native `Gemma4TextRouter.forward` (exact equality)!
  - Chunked causal SDPA (`chunk=1024`) on Gemma 4's 5 global `d_h=512` layers (avoids 17 GiB math-SDPA OOM).
  - Closes Opus X1 (P0): `window_only` (k=0), `random_blocks_k4`, AND STRICT ZERO-LEAKAGE NEEDLES
    (entire question starts AT `T_hist`, zero exact prefill attention to the haystack!).
  - Group-wise KIVI (G=64) + outward box rounding (`floor`/`ceil`) + explicit byte accounting.
  - Passage-only truncation in SciQ/BoolQ (NEVER cuts `Question: ... Answer:`!).
  - Right-padded BoolQ (`isfinite` checked) + 300 matched SciQ Closed/Open + 250 BoolQ + GSM8K CE + 30 GSM8K Gen EM.
"""

from __future__ import annotations

import gc
import json
import math
import os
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
from transformers import AutoConfig, AutoTokenizer, Gemma4ForCausalLM
from transformers.models.gemma4 import modeling_gemma4 as mg

MODEL_ID = "google/gemma-4-26B-A4B"
OUT_PATH = Path("/content/gate12_gemma4_26b_scaleup.json")


class Int4Gemma4TextExperts(nn.Module):
    """Drop-in replacement for Gemma4TextExperts storing all 128 experts in Asymmetric Group-64 INT4.
    Unpacks ONLY the active expert matrix (~7.9 MB) on-the-fly during forward, keeping peak VRAM minimal."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: Any, group_size: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size
        # Buffers populated by load_quantized()
        self.register_buffer("gu_q", None, persistent=False)
        self.register_buffer("gu_sc", None, persistent=False)
        self.register_buffer("gu_mn", None, persistent=False)
        self.register_buffer("dn_q", None, persistent=False)
        self.register_buffer("dn_sc", None, persistent=False)
        self.register_buffer("dn_mn", None, persistent=False)

    @staticmethod
    def _pack_tensor_int4_g64(w_bf16: torch.Tensor, device: torch.device, G: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize [E, out_dim, in_dim] -> packed uint8 [E, out_dim, in_dim//2], scale & min bf16 [E, out_dim, in_dim//G]."""
        E, O, I = w_bf16.shape
        assert I % G == 0 and G % 2 == 0
        n_g = I // G
        packed_out = torch.empty((E, O, I // 2), dtype=torch.uint8, device=device)
        sc_out = torch.empty((E, O, n_g), dtype=torch.bfloat16, device=device)
        mn_out = torch.empty((E, O, n_g), dtype=torch.bfloat16, device=device)
        # Process 16 experts at a time on GPU so peak temp VRAM is < 250 MB
        for s in range(0, E, 16):
            e = min(E, s + 16)
            wf = w_bf16[s:e].to(device=device, dtype=torch.float32).reshape(e - s, O, n_g, G)
            wmin = wf.amin(dim=-1, keepdim=True)
            wmax = wf.amax(dim=-1, keepdim=True)
            sc = (wmax - wmin).clamp_min(1e-8) / 15.0
            q = torch.round((wf - wmin) / sc).clamp(0.0, 15.0).to(torch.uint8).reshape(e - s, O, I // 2, 2)
            packed_out[s:e] = (q[..., 0] << 4) | q[..., 1]
            sc_out[s:e] = sc.squeeze(-1).to(torch.bfloat16)
            mn_out[s:e] = wmin.squeeze(-1).to(torch.bfloat16)
        return packed_out, sc_out, mn_out

    def load_expert_weight(self, kind: str, w_cpu: torch.Tensor, device: torch.device) -> None:
        q, sc, mn = self._pack_tensor_int4_g64(w_cpu, device, self.group_size)
        if kind == "gate_up_proj":
            self.gu_q, self.gu_sc, self.gu_mn = q, sc, mn
        elif kind == "down_proj":
            self.dn_q, self.dn_sc, self.dn_mn = q, sc, mn
        else:
            raise ValueError(kind)

    def _unpack_one(self, q_e: torch.Tensor, sc_e: torch.Tensor, mn_e: torch.Tensor, out_dim: int, in_dim: int) -> torch.Tensor:
        G = self.group_size
        hi = (q_e >> 4).to(torch.bfloat16)
        lo = (q_e & 0x0F).to(torch.bfloat16)
        w = torch.stack((hi, lo), dim=-1).reshape(out_dim, in_dim // G, G)
        return (w * sc_e.unsqueeze(-1) + mn_e.unsqueeze(-1)).reshape(out_dim, in_dim)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        N = hidden_states.shape[0]
        # Chunk along tokens (4096) so one_hot mask never exceeds ~33 MB even at 16K prefill!
        chunk_sz = 4096
        for cs in range(0, N, chunk_sz):
            ce = min(N, cs + chunk_sz)
            hs_c = hidden_states[cs:ce]
            ti_c = top_k_index[cs:ce]
            tw_c = top_k_weights[cs:ce]
            out_c = torch.zeros_like(hs_c)
            with torch.no_grad():
                expert_mask = F.one_hot(ti_c, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx_t in expert_hit:
                e_idx = int(expert_idx_t[0].item())
                if e_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                cur = hs_c[token_idx]
                w_gu = self._unpack_one(self.gu_q[e_idx], self.gu_sc[e_idx], self.gu_mn[e_idx], 2 * self.intermediate_dim, self.hidden_dim)
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                w_dn = self._unpack_one(self.dn_q[e_idx], self.dn_sc[e_idx], self.dn_mn[e_idx], self.hidden_dim, self.intermediate_dim)
                cur_out = F.linear(act, w_dn) * tw_c[token_idx, top_k_pos, None]
                out_c.index_add_(0, token_idx, cur_out.to(out_c.dtype))
            final_hidden_states[cs:ce] = out_c
        return final_hidden_states


def load_gemma4_26b_text_only(model_id: str, device: torch.device, int4_experts: bool) -> tuple[Gemma4ForCausalLM, dict[str, Any]]:
    """Loads pure text Gemma4ForCausalLM lazily via mmap safetensors (< 4 GiB CPU RAM!)."""
    t0 = time.time()
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = full_cfg.get_text_config()
    text_cfg._attn_implementation = "sdpa"

    # Instantiate skeleton on meta device (0 bytes RAM/VRAM)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)

    # Replace expert modules with Int4Gemma4TextExperts if in L4 INT4-experts mode
    if int4_experts:
        for layer in model.model.layers:
            orig_exp = layer.experts
            layer.experts = Int4Gemma4TextExperts(
                num_experts=text_cfg.num_experts,
                hidden_dim=text_cfg.hidden_size,
                intermediate_dim=text_cfg.moe_intermediate_size,
                act_fn=orig_exp.act_fn,
                group_size=64,
            )

    # Materialize non-persistent buffers (rotary_emb inv_freq & embed_scale) freshly on GPU
    model.model.rotary_emb = mg.Gemma4TextRotaryEmbedding(text_cfg, device=device)
    model.model.embed_tokens.register_buffer(
        "embed_scale",
        torch.tensor(model.model.embed_tokens.scalar_embed_scale, device=device, dtype=torch.float32),
        persistent=False,
    )

    idx_path = hf_hub_download(model_id, "model.safetensors.index.json")
    idx = json.loads(Path(idx_path).read_text())
    shard_to_keys: dict[str, list[tuple[str, str]]] = {}
    for ckpt_k, shard in idx["weight_map"].items():
        if ckpt_k.startswith("model.language_model."):
            dst_k = ckpt_k.replace("model.language_model.", "model.", 1)
            shard_to_keys.setdefault(shard, []).append((ckpt_k, dst_k))

    total_text_params = 0
    moe_expert_params = 0

    def set_module_param(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
        parts = dotted_name.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        attr = parts[-1]
        if attr in mod._parameters:
            mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
        else:
            mod.register_buffer(attr, tensor)

    for shard_name, pairs in sorted(shard_to_keys.items()):
        ts = time.time()
        print(f"  Streaming {shard_name} ({len(pairs)} text tensors, int4_experts={int4_experts})...", flush=True)
        shard_path = hf_hub_download(model_id, shard_name)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for ckpt_k, dst_k in pairs:
                t_cpu = f.get_tensor(ckpt_k)
                total_text_params += int(t_cpu.numel())
                if ".experts." in dst_k:
                    moe_expert_params += int(t_cpu.numel())
                    if int4_experts:
                        parts = dst_k.split(".")
                        li = int(parts[2])
                        kind = parts[-1]
                        model.model.layers[li].experts.load_expert_weight(kind, t_cpu.to(torch.bfloat16), device)
                        del t_cpu
                        continue
                t_gpu = t_cpu.to(device=device, dtype=torch.bfloat16)
                set_module_param(model, dst_k, t_gpu)
                del t_cpu
        gc.collect()
        torch.cuda.empty_cache()
        print(f"    Loaded {shard_name} in {time.time()-ts:.1f}s | VRAM alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # Tie lm_head.weight to model.embed_tokens.weight!
    model.lm_head._parameters["weight"] = model.model.embed_tokens._parameters["weight"]
    # Verify NO meta parameters or buffers remain anywhere in the text model!
    meta_p = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_b = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    assert not meta_p and not meta_b, f"Unloaded meta tensors remain: params={meta_p[:5]}, buffers={meta_b[:5]}"
    model.eval()
    vram_alloc = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"  Loaded Gemma 4 26B text-only in {time.time()-t0:.1f}s | VRAM={vram_alloc:.2f} GiB | "
        f"text={total_text_params/1e9:.2f}B (MoE experts={moe_expert_params/1e9:.2f}B, mode={'INT4-g64-experts+BF16-attn' if int4_experts else 'full-BF16'})",
        flush=True,
    )
    meta = dict(
        total_text_params_B=round(total_text_params / 1e9, 2),
        moe_expert_params_B=round(moe_expert_params / 1e9, 2),
        weight_mode="bf16_non_expert_plus_int4_g64_experts" if int4_experts else "full_bf16",
        loaded_vram_gib=round(vram_alloc, 2),
    )
    return model, meta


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


def chunked_causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, chunk: int = 1024) -> torch.Tensor:
    """Memory-safe exact causal SDPA for d_h=512 (avoids 17 GiB math-SDPA materialization at 16K!)."""
    T = q.shape[2]
    outs = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        qc = q[:, :, s:e, :]
        kc = k[:, :, :e, :]
        vc = v[:, :, :e, :]
        q_pos = torch.arange(s, e, device=q.device)[:, None]
        k_pos = torch.arange(0, e, device=q.device)[None, :]
        mask = k_pos <= q_pos
        outs.append(F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask, scale=scale))
    return torch.cat(outs, dim=2)


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def compute_gemma4_global_stats(S: int, F_len: int, W: int, d_h: int, arm: dict[str, Any], n_ir: int, B: int = 32, G: int = 64) -> dict[str, float]:
    T_hist = S + F_len + W
    N_b = F_len // B
    native_bytes = T_hist * 2 * d_h * 2
    sw_bytes = (S + W) * 2 * d_h * 2
    kind = arm["kind"]
    if kind == "exact":
        return dict(hot_vram_x=1.0, active_tok_x=1.0, radar_bytes_per_block=0.0)
    if kind == "kivi_full":
        nb = arm["n_bits"]
        cold_bytes = F_len * (d_h * (nb / 8.0) + (2 * d_h * 2) / G + d_h * (nb / 8.0) + 4)
        return dict(hot_vram_x=round(native_bytes / (sw_bytes + cold_bytes), 2), active_tok_x=1.0, radar_bytes_per_block=0.0)
    k_unf = arm["k_unfold"]
    radar = arm["radar"]
    nb = arm.get("cold_bits", 4)
    unf_bytes = k_unf * B * (d_h * (nb / 8.0) + (2 * d_h * 2) / G + d_h * (nb / 8.0) + 4)
    if radar in ("window_only", "random_blocks"):
        r_bytes = 0.0
    elif radar in ("ir_centroid_raw", "ir_centroid_norm"):
        r_bytes = N_b * (n_ir * 0.5 + 4)
    elif radar == "content_ir_only_box":
        r_bytes = N_b * (2 * n_ir * 0.5 + 8)
    else:
        r_bytes = N_b * (2 * d_h * 0.5 + 8)
    return dict(
        hot_vram_x=round(native_bytes / max(sw_bytes + r_bytes + unf_bytes, 1.0), 2),
        active_tok_x=round(T_hist / max(S + W + k_unf * B, 1), 2),
        radar_bytes_per_block=round(r_bytes / N_b, 1),
    )


def make_gemma4_global_radar_fwd(
    arm: dict[str, Any], inv_freq_full: torch.Tensor, S: int, F_len: int, W: int, pos_fold: torch.Tensor,
    B: int = 32, exact_patched: bool = False,
):
    orig_fwd = mg.Gemma4TextAttention.forward
    T_hist = S + F_len + W
    N_b = F_len // B
    is_ir = (inv_freq_full * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)

    pos_blk = pos_fold.reshape(N_b, B)
    pos_bar = pos_blk.mean(dim=1)
    cos_rel, sin_rel = rope_cos_sin(inv_freq_full, pos_blk - pos_bar.unsqueeze(1))
    cos_neg_bar, sin_neg_bar = rope_cos_sin(inv_freq_full, -pos_bar)
    cos_bar, sin_bar = rope_cos_sin(inv_freq_full, pos_bar)

    def fwd(self, hidden_states, position_embeddings, attention_mask, shared_kv_states=None, past_key_values=None, **kwargs):
        if self.sliding_window is not None or hidden_states.shape[1] <= T_hist:
            if shared_kv_states is not None:
                return orig_fwd(self, hidden_states, position_embeddings, attention_mask, shared_kv_states=shared_kv_states, past_key_values=past_key_values, **kwargs)
            return orig_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        q_pre = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
        q_lab = mg.apply_rotary_pos_emb(q_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k_raw = self.k_proj(hidden_states).view(hidden_shape)
        v_raw = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else k_raw
        k_pre = self.k_norm(k_raw)
        k_lab = mg.apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k_pre_t = k_pre.transpose(1, 2)
        v_states = self.v_norm(v_raw).transpose(1, 2)

        n_q, n_kv, d_h = q_lab.shape[1], k_lab.shape[1], self.head_dim
        n_groups = n_q // n_kv

        k_exp = k_lab.repeat_interleave(n_groups, dim=1)
        v_exp = v_states.repeat_interleave(n_groups, dim=1)
        out_prefix = chunked_causal_sdpa(
            q_lab[:, :, : T_hist - 1, :], k_exp[:, :, : T_hist - 1, :], v_exp[:, :, : T_hist - 1, :],
            scale=self.scaling, chunk=1024,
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

        k_sink, v_sink = k_lab[:, :, :S, :], v_states[:, :, :S, :]
        k_win, v_win = k_lab[:, :, S + F_len :, :], v_states[:, :, S + F_len :, :]
        k_f_raw = k_lab[0, :, S : S + F_len]
        k_f_pre = k_pre_t[0, :, S : S + F_len]
        v_f_raw = v_states[0, :, S : S + F_len]

        kind = arm["kind"]
        if kind == "kivi_full":
            kq, vq = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=arm["n_bits"], group_size=64)
            k_cat = torch.cat([k_sink, kq.unsqueeze(0), k_win], dim=2).repeat_interleave(n_groups, dim=1)
            v_cat = torch.cat([v_sink, vq.unsqueeze(0), v_win], dim=2).repeat_interleave(n_groups, dim=1)
            sc = torch.matmul(q_dec.float(), k_cat.float().transpose(-2, -1)) * self.scaling
            dec_s = S + F_len + (W - 1)
            sc[0, :, :, dec_s : dec_s + L_dec] += torch.triu(
                torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
            )
            out_dec = torch.matmul(F.softmax(sc, dim=-1).to(v_cat.dtype), v_cat)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        k_sw = torch.cat([k_sink, k_win], dim=2).repeat_interleave(n_groups, dim=1)
        v_sw = torch.cat([v_sink, v_win], dim=2).repeat_interleave(n_groups, dim=1)
        L_sw = k_sw.shape[2]
        sc_sw = torch.matmul(q_dec.float(), k_sw.float().transpose(-2, -1)) * self.scaling
        dec_start_sw = S + (W - 1)
        sc_sw[0, :, :, dec_start_sw : dec_start_sw + L_dec] += torch.triu(
            torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device), diagonal=1
        )

        k_unf = arm["k_unfold"]
        radar = arm["radar"]
        if radar == "window_only" or k_unf == 0:
            out_dec = torch.matmul(F.softmax(sc_sw, dim=-1).to(v_sw.dtype), v_sw)
            out_all = torch.cat([out_prefix, out_dec], dim=2).transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(out_all), None

        k_cold, v_cold = fake_quant_kivi_groupwise(k_f_raw, v_f_raw, n_bits=arm.get("cold_bits", 4), group_size=64)
        q_dec_g = q_dec[0].reshape(n_kv, n_groups, L_dec, d_h).float()

        if radar == "random_blocks":
            gen = torch.Generator(device=q_dec.device)
            gen.manual_seed(1337 + int(self.layer_idx))
            blk_score = torch.rand((n_kv, L_dec, N_b), device=q_dec.device, generator=gen)
        elif radar == "quest_lab_full_box":
            k_bf = k_f_raw.float().reshape(n_kv, N_b, B, d_h)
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
            for ls in range(0, L_dec, 4):
                le = min(L_dec, ls + 4)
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


def build_prompt_preserve_tail(tokenizer: Any, bos_id: int, prefix: str, passage: str, tail: str, max_len: int) -> list[int]:
    pre_ids = [bos_id] + tokenizer(prefix, add_special_tokens=False)["input_ids"]
    tail_ids = tokenizer(tail, add_special_tokens=False)["input_ids"]
    budget = max(16, max_len - len(pre_ids) - len(tail_ids))
    pas_ids = tokenizer(passage, add_special_tokens=False)["input_ids"][:budget]
    return pre_ids + pas_ids + tail_ids


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    int4_experts = vram_gb < 64.0
    print(
        f"=== GATE 12 (OPUS-HARDENED): 26B MoE Scale-Up on {MODEL_ID} ({gpu_name}, {vram_gb:.1f} GiB, int4_experts={int4_experts}) ===",
        flush=True,
    )
    assert vram_gb >= 20.0, f"Need >= 20 GiB VRAM (L4/A100/H100/G4), got {vram_gb:.1f} GiB"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bos_id = tokenizer.bos_token_id
    assert bos_id is not None
    model, load_meta = load_gemma4_26b_text_only(MODEL_ID, device, int4_experts=int4_experts)
    text_model = model.model
    cfg = model.config

    inv_freq_full = text_model.rotary_emb.full_attention_inv_freq.detach().to(device=device, dtype=torch.float32)
    global_head_dim = next(l.self_attn.head_dim for l in text_model.layers if l.self_attn.sliding_window is None)
    assert inv_freq_full.numel() * 2 == global_head_dim, f"inv_freq={inv_freq_full.shape}, global_head_dim={global_head_dim}"
    n_nope = int((inv_freq_full == 0.0).sum().item()) * 2
    n_ir = int(((inv_freq_full * 31.0) < (math.pi / 2.0)).sum().item()) * 2
    print(
        f"  Arch: L={cfg.num_hidden_layers} (5 global d_h={global_head_dim}, 2 KV) | "
        f"MoE={cfg.num_experts} experts (top-{cfg.top_k_experts}) | Global NoPE={n_nope}/{global_head_dim}, IR(B=32)={n_ir}/{global_head_dim}",
        flush=True,
    )

    # =========================================================================
    # TEST 1: Global Radar + Group-Wise KIVI Unfold on Gemma 4's 5 Global Layers @ 16K!
    # =========================================================================
    S, F_len, W, T_eval = 4, 16128, 256, 64
    T_hist = S + F_len + W  # 16,388
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    raw_wt = "\n".join(t for t in ds_te["text"] if len(t.strip()) > 0)
    ids_wt = tokenizer(raw_wt, add_special_tokens=False)["input_ids"]
    if len(ids_wt) < 8 * (T_hist + T_eval):
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        raw_wt += "\n" + "\n".join(t for t in ds_va["text"] if len(t.strip()) > 0)
        ids_wt = tokenizer(raw_wt, add_special_tokens=False)["input_ids"]
    body_len = (T_hist + T_eval) - 1
    passages = [torch.tensor([bos_id] + ids_wt[i * body_len : (i + 1) * body_len], dtype=torch.long) for i in range(6)]

    # EXACTNESS CHECK #1: Patched Global Attention (zero compression) vs Native on 16K!
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        l_orig = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    assert torch.isfinite(l_orig).all(), "Non-finite native Gemma 4 logits at 16K!"
    exact_fwd = make_gemma4_global_radar_fwd(dict(kind="exact"), inv_freq_full, S, F_len, W, pos_fold, exact_patched=True)
    with patch.object(mg.Gemma4TextAttention, "forward", exact_fwd):
        with torch.inference_mode():
            l_patch = model(input_ids=passages[0].unsqueeze(0).to(device), use_cache=False, logits_to_keep=T_eval + 1).logits[0, :T_eval].float().cpu()
    attn_max_diff = float((l_orig - l_patch).abs().max().item())
    attn_mean_diff = float((l_orig - l_patch).abs().mean().item())
    tgt0 = passages[0][T_hist : T_hist + T_eval].cpu()
    nll_orig0 = float(F.cross_entropy(l_orig, tgt0).item())
    nll_patch0 = float(F.cross_entropy(l_patch, tgt0).item())
    kl_patch0 = float((F.softmax(l_orig, dim=-1) * (F.log_softmax(l_orig, dim=-1) - F.log_softmax(l_patch, dim=-1))).sum(dim=-1).mean().item())
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"  [X2 ATTN EXACTNESS @ 16K] max|Δlogit|={attn_max_diff:.5f}, ΔNLL={nll_patch0-nll_orig0:+.6f}, KL={kl_patch0:.6f}, peak_vram={peak_gb:.2f} GiB", flush=True)
    assert abs(nll_patch0 - nll_orig0) < 0.01 and kl_patch0 < 0.01, f"Gemma 4 attn patch mismatch! ΔNLL={nll_patch0-nll_orig0}, KL={kl_patch0}"

    rng = np.random.default_rng(137)
    strict_1n, quest_1n, strict_3n, strict_decoy = [], [], [], []
    for i in range(10):
        code = str(int(rng.integers(10000, 99999)))
        n_ids = tokenizer(f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer("\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is ", add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(code, add_special_tokens=False)["input_ids"]
        hist = passages[i % len(passages)].tolist()[:T_hist]
        ins = S + int((0.08 + 0.84 * i / 9.0) * (F_len - len(n_ids) - 128))
        hist = hist[:ins] + n_ids + hist[ins + len(n_ids) :]
        strict_1n.append((torch.tensor(hist + q_ids + a_ids, dtype=torch.long), len(a_ids)))
        qh = hist[: T_hist - len(q_ids)] + q_ids
        quest_1n.append((torch.tensor(qh + a_ids, dtype=torch.long), len(a_ids)))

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
    base_wt16k_nll = float(np.mean([x[3] for x in exact_wt]))
    print(f"\n=== TEST 1: GEMMA 4 26B GLOBAL RADAR @ 16K (Base WT-16K PPL={math.exp(base_wt16k_nll):.2f}!) ===", flush=True)

    def eval_probes(plist):
        hits = []
        for tok, al in plist:
            with torch.inference_mode():
                l = model(input_ids=tok.unsqueeze(0).to(device), use_cache=False, logits_to_keep=al + 1).logits[0, :al].float().cpu()
            tgt = tok[-al:].cpu()
            hits.append(1.0 if bool((l.argmax(-1) == tgt).all().item()) else 0.0)
        return float(np.mean(hits))

    radar_arms = [
        dict(name="exact_full_kv", kind="exact"),
        dict(name="window_only_k0", kind="two_tier", radar="window_only", k_unfold=0, cold_bits=4),
        dict(name="random_blocks_k4", kind="two_tier", radar="random_blocks", k_unfold=4, cold_bits=4),
        dict(name="kivi_4bit_full_g64", kind="kivi_full", n_bits=4),
        dict(name="kivi_3bit_full_g64", kind="kivi_full", n_bits=3),
        dict(name="quest_lab_full_box_k4", kind="two_tier", radar="quest_lab_full_box", k_unfold=4, cold_bits=4),
        dict(name="content_ir_only_box_k4", kind="two_tier", radar="content_ir_only_box", k_unfold=4, cold_bits=4),
        dict(name="ir_centroid_norm_k4", kind="two_tier", radar="ir_centroid_norm", k_unfold=4, cold_bits=4),
        dict(name="ir_centroid_raw_k4", kind="two_tier", radar="ir_centroid_raw", k_unfold=4, cold_bits=4),
        dict(name="ir_centroid_norm_k8", kind="two_tier", radar="ir_centroid_norm", k_unfold=8, cold_bits=4),
    ]
    res_radar = {}
    for arm in radar_arms:
        ta = time.time()
        st = compute_gemma4_global_stats(S, F_len, W, global_head_dim, arm, n_ir)
        if arm["kind"] == "exact":
            ctx = patch.object(mg.Gemma4TextAttention, "forward", mg.Gemma4TextAttention.forward)
        else:
            ctx = patch.object(mg.Gemma4TextAttention, "forward", make_gemma4_global_radar_fwd(arm, inv_freq_full, S, F_len, W, pos_fold))
        with ctx:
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
        res_radar[arm["name"]] = dict(
            **st,
            quest_1n=round(aq1, 4), strict_1n=round(as1, 4), strict_3n=round(as3, 4), strict_decoy10=round(asd, 4),
            wt16k_delta_nll=round(float(np.mean(dnlls)), 5), wt16k_kl=round(float(np.mean(kls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  {arm['name']:24s} | hot={st['hot_vram_x']:5.1f}x ({st['radar_bytes_per_block']:5.1f}B/b) | "
            f"Q1N={100*aq1:5.1f}% | S1N={100*as1:5.1f}% | S3N={100*as3:5.1f}% | SDEC={100*asd:5.1f}% | "
            f"WT ΔNLL={np.mean(dnlls):+.4f} KL={np.mean(kls):.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    # =========================================================================
    # TEST 2: Gemma 4 26B MoE "Geometric Reasoning Core" Carving (30% & 50% of 3,840 Experts!)
    # =========================================================================
    print("\n=== TEST 2: GEMMA 4 26B MoE EXPERT CARVING (30% & 50% of 3,840 Experts, ZERO Training!) ===", flush=True)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    sciq_tr = load_dataset("allenai/sciq", split="train")
    sciq_te = load_dataset("allenai/sciq", split="test")
    bq = load_dataset("google/boolq", split="validation")

    def chunk_with_bos(txt: str, n_seq: int, seq_len: int) -> torch.Tensor:
        raw_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        body = seq_len - 1
        assert len(raw_ids) >= n_seq * body
        return torch.tensor([[bos_id] + raw_ids[i * body : (i + 1) * body] for i in range(n_seq)], dtype=torch.long)

    wt_tr_txt = "\n".join(x for x in wt_tr["text"] if len(x.strip()) > 0)
    gsm_tr_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_tr)[:200])
    gsm_te_txt = "\n\n".join(f"Problem: {r['question']}\nSolution: {r['answer']}" for r in list(gsm_te)[:100])
    ob_tr_txt = "\n\n".join(f"Context: {r['support']}\nQuestion: {r['question']}\nAnswer: {r['correct_answer']}" for r in list(sciq_tr)[:200] if r.get("support"))

    cal_wiki = chunk_with_bos(wt_tr_txt, 24, 128)
    cal_reason = torch.cat([chunk_with_bos(ob_tr_txt, 12, 128), chunk_with_bos(gsm_tr_txt, 12, 128)], dim=0)
    eval_gsm = chunk_with_bos(gsm_te_txt, 16, 128)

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
        p_cl = [bos_id] + tokenizer(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
        p_op = build_prompt_preserve_tail(tokenizer, bos_id, "Passage: ", sup, f"\nQuestion: {r['question']}\nAnswer:", max_len=384)
        for p_ids, lst in [(p_cl, sciq_closed), (p_op, sciq_open)]:
            c_seqs = []
            for c in shuf:
                c_ids = tokenizer(" " + c, add_special_tokens=False)["input_ids"] or [1]
                c_seqs.append((p_ids + c_ids, len(p_ids), len(c_ids)))
            lst.append((ai, c_seqs))
        if len(sciq_closed) >= 300:
            break

    yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
    no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
    boolq_items = []
    for r in bq:
        ids = build_prompt_preserve_tail(
            tokenizer, bos_id, "Passage: ", r["passage"], f"\nQuestion: {r['question']}?\nAnswer with Yes or No:", max_len=384,
        )
        boolq_items.append((ids, bool(r["answer"])))
        if len(boolq_items) >= 250:
            break

    def measure_expert_routing(cal_ids: torch.Tensor) -> dict[int, torch.Tensor]:
        layers = list(text_model.layers)
        masses = {li: torch.zeros(cfg.num_experts, dtype=torch.float64) for li in range(len(layers))}
        hs = []
        for li, layer in enumerate(layers):
            def mk(l_i):
                def hk(_m, _inp, out):
                    probs, _, ti = out
                    raw_p = probs.detach().float().gather(-1, ti).double()
                    masses[l_i].scatter_add_(0, ti.reshape(-1).cpu(), raw_p.reshape(-1).cpu())
                return hk
            hs.append(layer.router.register_forward_hook(mk(li)))
        with torch.inference_mode():
            for i in range(0, cal_ids.shape[0], 4):
                model(input_ids=cal_ids[i : i + 4].to(device), use_cache=False, logits_to_keep=1)
        for hk in hs:
            hk.remove()
        return masses

    exp_wiki = measure_expert_routing(cal_wiki)
    exp_reason = measure_expert_routing(cal_reason)

    orig_router_fwd = mg.Gemma4TextRouter.forward

    def make_masked_router_fwd(drop_mask_by_layer: dict[int, torch.Tensor]):
        def r_fwd(self, hidden_states: torch.Tensor):
            hs = self.norm(hidden_states)
            hs = hs * self.scale * self.scalar_root_size
            scores = self.proj(hs)
            li = self._gate12_layer_idx
            if li in drop_mask_by_layer:
                scores = scores.masked_fill(drop_mask_by_layer[li], float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            tw, ti = torch.topk(probs, k=self.config.top_k_experts, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            tw = tw * self.per_expert_scale[ti]
            return probs, tw, ti
        return r_fwd

    for li, layer in enumerate(text_model.layers):
        layer.router._gate12_layer_idx = li

    with torch.inference_mode():
        probe_hs = torch.randn((16, cfg.hidden_size), device=device, dtype=torch.bfloat16)
        p0, tw0, ti0 = orig_router_fwd(text_model.layers[0].router, probe_hs)
        p1, tw1, ti1 = make_masked_router_fwd({})(text_model.layers[0].router, probe_hs)
        r_diff = float(max((p0 - p1).abs().max().item(), (tw0 - tw1).abs().max().item()))
        assert r_diff == 0.0 and torch.equal(ti0, ti1), f"Router exactness check failed! diff={r_diff}"
    print(f"  [X2 ROUTER EXACTNESS CHECK] max_diff={r_diff:.6f}, topk_indices_equal=True", flush=True)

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
                    tgt = b[bi, pl : pl + cl]
                    scores[i + bi] = float(lp_seg.gather(-1, tgt.unsqueeze(-1)).mean().item())
        accs = np.array([1.0 if scores[s:e][ai] > max(scores[s:e][j] for j in range(e - s) if j != ai) else 0.0 for s, e, ai in slices])
        margins = np.array([scores[s:e][ai] - max(scores[s:e][j] for j in range(e - s) if j != ai) for s, e, ai in slices])
        return float(accs.mean()), accs, float(margins.mean()), margins

    def eval_boolq():
        arr = []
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
                    y_val = float(logits[bi, len(ids) - 1, yes_id].float().item())
                    n_val = float(logits[bi, len(ids) - 1, no_id].float().item())
                    assert math.isfinite(y_val) and math.isfinite(n_val)
                    arr.append(1.0 if (y_val > n_val) == ans else 0.0)
        return np.array(arr, dtype=np.float64)

    def eval_gsm_ce():
        tl, tt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, eval_gsm.shape[0], 2):
                b = eval_gsm[i : i + 2].to(device)
                l = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                tl += float(F.cross_entropy(l.reshape(-1, l.size(-1)), b[:, 1:].reshape(-1), reduction="sum").item())
                tt += int(b[:, 1:].numel())
        return tl / max(tt, 1)

    def extract_gsm8k_num(text: str) -> str | None:
        m = re.search(r"####\s*(-?[\d,\.]+)", text)
        if m:
            return m.group(1).replace(",", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return nums[-1] if nums else None

    few_shot_gsm = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees today. After they are done, there will be 21 trees. How many trees did they plant?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees. So 21 - 15 = 6. #### 6\n\n"
        "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        "Answer: Originally, Leah had 32 chocolates and her sister had 42. Total = 32 + 42 = 74. After eating 35, 74 - 35 = 39. #### 39\n\n"
    )
    gsm_gen_probs = []
    for r in gsm_te:
        gold = extract_gsm8k_num(r["answer"])
        if gold is not None:
            gsm_gen_probs.append((few_shot_gsm + f"Question: {r['question']}\nAnswer:", gold))
        if len(gsm_gen_probs) >= 30:
            break

    def eval_gsm8k_gen():
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        arr = []
        with torch.inference_mode():
            for i in range(0, len(gsm_gen_probs), 5):
                ch = gsm_gen_probs[i : i + 5]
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

    moe_arms = {}
    prist_cl_arr = prist_op_arr = prist_cl_m = prist_op_m = prist_bq = prist_gsm = None
    for name, src_masses, prune_frac in [
        ("pristine_26b", None, 0.0),
        ("wiki_experts_30pct_cut", exp_wiki, 0.30),
        ("reason_experts_30pct_cut", exp_reason, 0.30),
        ("reason_experts_50pct_cut", exp_reason, 0.50),
    ]:
        ta = time.time()
        dm = {}
        if prune_frac > 0.0:
            for li in range(len(text_model.layers)):
                k_drop = int(round(prune_frac * cfg.num_experts))
                drop_idx = torch.topk(src_masses[li], k=k_drop, largest=False).indices
                m = torch.zeros(cfg.num_experts, dtype=torch.bool, device=device)
                m[drop_idx.to(device)] = True
                dm[li] = m
        with patch.object(mg.Gemma4TextRouter, "forward", make_masked_router_fwd(dm)):
            cl_a, cl_arr, cl_m, cl_marr = eval_mc(sciq_closed)
            op_a, op_arr, op_m, op_marr = eval_mc(sciq_open)
            bq_arr = eval_boolq()
            gsm_c = eval_gsm_ce()
            gsm_arr = eval_gsm8k_gen()
            n16 = eval_probes(strict_1n)

        if name == "pristine_26b":
            prist_cl_arr, prist_op_arr = cl_arr, op_arr
            prist_cl_m, prist_op_m = cl_marr, op_marr
            prist_bq, prist_gsm = bq_arr, gsm_arr
            diss = diss_m = bq_d = gsm_d = None
        else:
            d_m, d_lo, d_hi = bootstrap_ci((prist_cl_arr - cl_arr) - (prist_op_arr - op_arr))
            diss = dict(edge_pp=round(100 * d_m, 2), ci95_pp=[round(100 * d_lo, 2), round(100 * d_hi, 2)])
            mm, mlo, mhi = bootstrap_ci((prist_cl_m - cl_marr) - (prist_op_m - op_marr))
            diss_m = dict(margin_edge=round(mm, 4), ci95=[round(mlo, 4), round(mhi, 4)])
            bm, blo, bhi = bootstrap_ci(bq_arr - prist_bq)
            bq_d = dict(diff_pp=round(100 * bm, 2), ci95_pp=[round(100 * blo, 2), round(100 * bhi, 2)])
            gm, glo, ghi = bootstrap_ci(gsm_arr - prist_gsm)
            gsm_d = dict(diff_pp=round(100 * gm, 2), ci95_pp=[round(100 * glo, 2), round(100 * ghi, 2)])

        est_b = round(load_meta["total_text_params_B"] - load_meta["moe_expert_params_B"] * prune_frac, 2)
        moe_arms[name] = dict(
            est_total_params_B=est_b, experts_pruned_pct=int(100 * prune_frac),
            sciq_closed_acc=round(cl_a, 4), sciq_open_acc=round(op_a, 4),
            sciq_closed_margin=round(cl_m, 4), sciq_open_margin=round(op_m, 4),
            boolq_250_acc=round(float(bq_arr.mean()), 4), boolq_diff_vs_prist=bq_d,
            gsm_ce=round(gsm_c, 5), gsm8k_30_gen_em=round(float(gsm_arr.mean()), 4), gsm8k_diff_vs_prist=gsm_d,
            strict_16k_needle_acc=round(n16, 4),
            dissociation_acc_bootstrap=diss, dissociation_margin_bootstrap=diss_m,
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"  [{name:26s} | ~{est_b:5.2f}B] CLOSED={100*cl_a:5.1f}% | OPEN={100*op_a:5.1f}% | "
            f"BoolQ={100*bq_arr.mean():5.1f}% | GSM-EM={100*gsm_arr.mean():5.1f}% | S16K-N={100*n16:5.1f}% | "
            f"GSM-CE={gsm_c:.3f} | diss_acc={diss} | diss_m={diss_m}",
            flush=True,
        )

    out = dict(
        model_id=MODEL_ID, gpu=gpu_name, vram_gib=round(vram_gb, 1), bos_id=bos_id,
        **load_meta,
        global_nope_dims=n_nope, global_ir_dims_B32=n_ir,
        exact_checks=dict(
            attn_max_logit_diff=round(attn_max_diff, 5), attn_delta_nll=round(nll_patch0 - nll_orig0, 6),
            attn_kl=round(kl_patch0, 6), router_max_diff=r_diff, peak_16k_vram_gib=round(peak_gb, 2),
        ),
        base_wt16k_nll=round(base_wt16k_nll, 5), base_wt16k_ppl=round(math.exp(base_wt16k_nll), 2),
        test1_global_radar_16k=res_radar,
        test2_moe_reasoning_core=moe_arms,
        elapsed_sec=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 12 (Gemma 4 26B) results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
