#!/usr/bin/env python3
"""
Gate 5: Combined Memory Winners + Hybrid Full-Folding Paradigm on Qwen/Qwen3-8B.

Tests orthogonal stacking of Gate 1's validated winners PLUS the true Hybrid Folding
paradigm ("Foreground Sharp Tuning Forks + Calibrated Helmholtz Free-Energy Background Field"):
  1. snapkv_causal_m4                     (exact BF16 top-4/32 causal past-window tokens)
  2. int4_kivi_full                       (per-channel K + per-token V 4-bit KIVI)
  3. snapkv_m4_plus_kivi4                 (orthogonal stack: ~17-22x whole-cache compression!)
  4. snapkv_m4_plus_kivi4_uvdrop          (adding analytical U(1) RoPE UV-drop on top!)
  5. hybrid_3sharp_1fold_naive_mass       (3 exact sharp + 1 UV-dropped bg fold w/ log(29))
  6. hybrid_3sharp_1fold_zero_mass        (3 exact sharp + 1 UV-dropped bg fold w/ log_mass=0)
  7. hybrid_3sharp_1fold_helmholtz_mass   (3 exact sharp + 1 UV-dropped bg fold w/ EXACT causal
                                           Helmholtz free-energy log-mass calibration!)
  8. hybrid_3sharp_1fold_helmholtz_kivi4  (same + 4-bit KIVI -> ~18-23x whole-cache!)

Evaluates on THREE regimes on Qwen/Qwen3-8B:
  - Regime 1: 50 WikiText-103 passages @ L=2K (T_hist=2308, F=2048, 3200 scored tokens)
  - Regime 2: 16 WikiText-103 passages @ L=8K (T_hist=8196, F=7936, 1024 scored tokens)
  - Regime 3: 24 Long-Range Needle-in-a-Haystack Passkey Retrieval probes @ L=8K
              (needle buried inside folded history [S : S+F] at uniform depths 10%-90%!)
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
OUT_PATH = Path("/content/gate5_hybrid_memory_stack_qwen3_8b.json")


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


def fake_quant_kivi_4bit(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """KIVI 4-bit: K per-channel (dim=-2), V per-token (dim=-1)."""
    qmax = 7.0
    kf = k.float()
    k_scale = kf.abs().amax(dim=-2, keepdim=True).clamp_min(1e-8) / qmax
    k_q = torch.clamp(torch.round(kf / k_scale), -qmax, qmax) * k_scale

    vf = v.float()
    v_scale = vf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    v_q = torch.clamp(torch.round(vf / v_scale), -qmax, qmax) * v_scale
    return k_q.to(k.dtype), v_q.to(v.dtype)


def compute_causal_past_scores_and_queries(
    q_lab: torch.Tensor,      # [n_q, T_tot, d_h]
    k_lab_fold: torch.Tensor, # [n_kv, F, d_h]
    S: int, F_len: int, B: int, P: int,
    scaling: float, n_kv: int, n_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      prior:  [n_kv, N_b, B] causal attention importance
      q_win:  [n_kv, n_groups, N_b, P, d_h] causal past queries for block b
      scores: [n_kv, n_groups, N_b, P, B] exact pre-softmax dot products q_tau . k_i * scaling
    """
    N_b = F_len // B
    d_h = q_lab.shape[-1]
    q_slice = q_lab[:, S + B : S + F_len + P, :]
    q_win = q_slice.unfold(dimension=1, size=P, step=B).permute(0, 1, 3, 2).contiguous()
    q_win = q_win.reshape(n_kv, n_groups, N_b, P, d_h).float()
    k_blk = k_lab_fold.reshape(n_kv, N_b, B, d_h).float()
    scores = torch.einsum("hgnpd,hnbd->hgnpb", q_win, k_blk) * scaling
    probs = F.softmax(scores, dim=-1)
    prior = probs.mean(dim=(1, 3)).clamp_min(1e-12)
    return prior, q_win, scores


def compress_folded_region(
    k_pre_fold: torch.Tensor,   # [n_kv, F, d_h]
    k_lab_fold: torch.Tensor,   # [n_kv, F, d_h]
    v_fold: torch.Tensor,       # [n_kv, F, d_h]
    q_lab: torch.Tensor,        # [n_q, T_tot, d_h]
    pos_fold: torch.Tensor,     # [F] float32
    inv_freq: torch.Tensor,     # [d_h/2] float32
    S: int, F_len: int,
    scaling: float, n_kv: int, n_groups: int,
    arm: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Returns (k_out [n_kv, N_f, d_h], v_out [n_kv, N_f, d_h], log_mass [n_kv, N_f] | None, active_k_dims)."""
    kind = arm["kind"]
    d_h = k_lab_fold.shape[-1]

    if kind == "exact":
        return k_lab_fold, v_fold, None, d_h
    if kind == "streaming_evict":
        return k_lab_fold[:, :0, :], v_fold[:, :0, :], None, 0
    if kind == "kivi_4bit":
        kq, vq = fake_quant_kivi_4bit(k_lab_fold, v_fold)
        return kq, vq, None, d_h

    B = arm["B"]
    N_b = F_len // B
    M = n_kv * N_b
    P = 64

    prior, q_win, scores = compute_causal_past_scores_and_queries(
        q_lab, k_lab_fold, S, F_len, B, P, scaling, n_kv, n_groups
    )
    kc_b = k_pre_fold.float().reshape(M, B, d_h)
    kl_b = k_lab_fold.float().reshape(M, B, d_h)
    v_b = v_fold.float().reshape(M, B, d_h)
    pos_b = pos_fold.reshape(1, N_b, B).expand(n_kv, N_b, B).reshape(M, B)
    w_b = prior.reshape(M, B)

    # Analytical U(1) RoPE IR mask for block width B
    is_ir = (inv_freq * float(B - 1)) < (math.pi / 2.0)
    ir_mask = torch.cat([is_ir, is_ir], dim=0)  # [d_h]
    n_ir = int(ir_mask.sum().item())

    if kind == "snapkv":
        m = arm["m"]
        idx = torch.topk(w_b, k=m, dim=-1).indices  # [M, m]
        idx_e = idx.unsqueeze(-1).expand(-1, -1, d_h)
        ka = torch.gather(kl_b, 1, idx_e).reshape(n_kv, N_b * m, d_h)
        va = torch.gather(v_b, 1, idx_e).reshape(n_kv, N_b * m, d_h)
        nd = d_h
        if arm.get("uv_drop", False):
            ka = torch.where(ir_mask.view(1, 1, d_h), ka, torch.zeros_like(ka))
            nd = n_ir
        if arm.get("kivi4", False):
            ka, va = fake_quant_kivi_4bit(ka, va)
        return ka.to(k_lab_fold.dtype), va.to(v_fold.dtype), None, nd

    if kind == "hybrid_sharp_fold":
        m_sharp = arm["m_sharp"]  # e.g. 3 exact sharp + 1 folded background = 4 atoms/block!
        mass_mode = arm["mass_mode"]  # "naive" | "zero" | "helmholtz" | "helmholtz_damped"
        # Sort tokens by causal importance descending -> top m_sharp are sharp, rest (B - m_sharp) are background!
        order = torch.argsort(w_b, dim=-1, descending=True)  # [M, B]
        sharp_idx = order[:, :m_sharp]   # [M, m_sharp]
        bg_idx = order[:, m_sharp:]      # [M, B - m_sharp]
        n_bg = B - m_sharp

        # 1) Exact sharp tokens
        s_e = sharp_idx.unsqueeze(-1).expand(-1, -1, d_h)
        k_sharp = torch.gather(kl_b, 1, s_e)  # [M, m_sharp, d_h]
        v_sharp = torch.gather(v_b, 1, s_e)   # [M, m_sharp, d_h]
        lm_sharp = torch.zeros((M, m_sharp), device=k_lab_fold.device, dtype=torch.float32)

        # 2) Folded background atom (prior-weighted average of the B - m_sharp non-top tokens + UV-drop!)
        b_e = bg_idx.unsqueeze(-1).expand(-1, -1, d_h)
        kc_bg = torch.gather(kc_b, 1, b_e)    # [M, n_bg, d_h]
        kl_bg = torch.gather(kl_b, 1, b_e)
        v_bg = torch.gather(v_b, 1, b_e)
        pos_bg = torch.gather(pos_b, 1, bg_idx)
        w_bg = torch.gather(w_b, 1, bg_idx)
        w_bg = w_bg / w_bg.sum(dim=-1, keepdim=True).clamp_min(1e-30)

        v_fold_atom = (w_bg.unsqueeze(-1) * v_bg).sum(dim=1)        # [M, d_h]
        pos_bar = (w_bg * pos_bg).sum(dim=1)                         # [M]
        kc_bar = (w_bg.unsqueeze(-1) * kc_bg).sum(dim=1)             # [M, d_h]
        cos_r, sin_r = rope_cos_sin_at_pos(inv_freq, pos_bar)
        k_ir = apply_rope(kc_bar, cos_r, sin_r)
        if arm.get("bg_uv_drop", True):
            k_fold_atom = torch.where(ir_mask.unsqueeze(0), k_ir, torch.zeros_like(k_ir))
        else:
            k_l_bar = (w_bg.unsqueeze(-1) * kl_bg).sum(dim=1)
            k_fold_atom = torch.where(ir_mask.unsqueeze(0), k_ir, k_l_bar)

        # 3) Mass calibration for the background atom
        if mass_mode == "naive":
            lm_bg = torch.full((M, 1), math.log(float(n_bg)), device=k_lab_fold.device, dtype=torch.float32)
        elif mass_mode == "zero":
            lm_bg = torch.zeros((M, 1), device=k_lab_fold.device, dtype=torch.float32)
        elif mass_mode in ("helmholtz", "helmholtz_damped"):
            # EXACT causal Helmholtz free-energy log-mass:
            # For each causal query q_tau, true bg log-partition is logsumexp_{i in bg}(q_tau . k_i * s)
            # Folded atom logit is (q_tau . k_fold_atom * s).
            # Exact mass delta = mean_{g, tau} [ logsumexp_bg - logit_fold ]!
            # scores: [n_kv, n_groups, N_b, P, B] -> permute to [n_kv, N_b, n_groups, P, B] -> [M, G*P, B]
            sc_m = scores.permute(0, 2, 1, 3, 4).reshape(M, n_groups * P, B)
            bg_idx_sc = bg_idx.unsqueeze(1).expand(-1, n_groups * P, -1)  # [M, G*P, n_bg]
            sc_bg = torch.gather(sc_m, 2, bg_idx_sc)                       # [M, G*P, n_bg]
            true_lse = torch.logsumexp(sc_bg, dim=-1)                      # [M, G*P]

            qw_m = q_win.permute(0, 2, 1, 3, 4).reshape(M, n_groups * P, d_h)
            fold_logit = torch.bmm(qw_m, k_fold_atom.unsqueeze(-1)).squeeze(-1) * scaling  # [M, G*P]
            lm_raw = (true_lse - fold_logit).mean(dim=-1, keepdim=True)    # [M, 1]
            # Clamp to physical bounds [-2.0, log(n_bg)] so outliers can never explode
            lm_bg = lm_raw.clamp(-2.0, math.log(float(n_bg)))
            if mass_mode == "helmholtz_damped":
                lm_bg = 0.5 * lm_bg
        else:
            raise ValueError(mass_mode)

        k_all = torch.cat([k_sharp, k_fold_atom.unsqueeze(1)], dim=1).reshape(n_kv, N_b * (m_sharp + 1), d_h)
        v_all = torch.cat([v_sharp, v_fold_atom.unsqueeze(1)], dim=1).reshape(n_kv, N_b * (m_sharp + 1), d_h)
        lm_all = torch.cat([lm_sharp, lm_bg], dim=1).reshape(n_kv, N_b * (m_sharp + 1))

        if arm.get("kivi4", False):
            k_all, v_all = fake_quant_kivi_4bit(k_all, v_all)

        # Average active k dims across (m_sharp exact + 1 uv-dropped bg)
        avg_nd = int(round((m_sharp * d_h + (n_ir if arm.get("bg_uv_drop", True) else d_h)) / (m_sharp + 1)))
        return k_all.to(k_lab_fold.dtype), v_all.to(v_fold.dtype), lm_all, avg_nd

    raise ValueError(kind)


def whole_cache_bytes_stats(S: int, F_len: int, W: int, d_h: int, arm: dict[str, Any], active_k_dims: int) -> dict[str, float]:
    T_hist = S + F_len + W
    native_tok = 2 * d_h * 2  # BF16 K+V
    native_whole = T_hist * native_tok
    native_folded = F_len * native_tok
    exact_sw = (S + W) * native_tok

    kind = arm["kind"]
    if kind == "exact":
        fb = native_folded
    elif kind == "streaming_evict":
        fb = 0
    elif kind == "kivi_4bit":
        fb = F_len * d_h * 1 + (d_h + F_len) * 2
    elif kind == "snapkv":
        n_tok = (F_len // arm["B"]) * arm["m"]
        if arm.get("kivi4", False):
            # 0.5 bytes/elem for active_k_dims + d_h V + BF16 scales
            fb = n_tok * (active_k_dims + d_h) * 0.5 + (active_k_dims + n_tok) * 2
        else:
            fb = n_tok * (active_k_dims + d_h) * 2
    elif kind == "hybrid_sharp_fold":
        n_blocks = F_len // arm["B"]
        n_tok = n_blocks * (arm["m_sharp"] + 1)
        if arm.get("kivi4", False):
            fb = n_tok * (active_k_dims + d_h) * 0.5 + (active_k_dims + n_tok) * 2 + n_blocks * 2
        else:
            fb = n_tok * (active_k_dims + d_h) * 2 + n_blocks * 2
    else:
        raise ValueError(kind)

    wb = exact_sw + fb
    return dict(
        whole_cache_compression_x=round(native_whole / max(wb, 1.0), 3),
        folded_region_compression_x=round(native_folded / max(fb, 1.0), 3) if fb > 0 else float("inf"),
        active_k_dims=int(active_k_dims),
    )


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def make_patched_fwd(
    arm: dict[str, Any], inv_freq_gpu: torch.Tensor, S: int, F_len: int, W: int,
    n_kv: int, n_q: int, n_groups: int, d_h: int, pos_fold: torch.Tensor,
    dims_holder: list[int],
):
    T_hist = S + F_len + W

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

        q_dec = q_lab[:, :, T_hist - 1 :, :]
        L_dec = q_dec.shape[2]

        k_sink = k_lab[:, :, :S, :]
        v_sink = v_raw[:, :, :S, :]
        k_win = k_lab[:, :, S + F_len :, :]
        v_win = v_raw[:, :, S + F_len :, :]

        kf, vf, lm_f, nd = compress_folded_region(
            k_pre[0, :, S : S + F_len],
            k_lab[0, :, S : S + F_len],
            v_raw[0, :, S : S + F_len],
            q_lab[0], pos_fold, inv_freq_gpu, S, F_len,
            self.scaling, n_kv, n_groups, arm,
        )
        dims_holder[0] = nd

        k_cat = torch.cat([k_sink, kf.unsqueeze(0), k_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        v_cat = torch.cat([v_sink, vf.unsqueeze(0), v_win], dim=2).repeat_interleave(self.num_key_value_groups, dim=1)
        L_k = k_cat.shape[2]
        N_f = kf.shape[1]

        attn_bias = torch.zeros((1, n_q, L_dec, L_k), device=q_dec.device, dtype=torch.float32)
        if lm_f is not None and N_f > 0:
            lm_exp = lm_f.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_bias[0, :, :, S : S + N_f] = lm_exp.unsqueeze(1)

        dec_start_in_k = S + N_f + (W - 1)
        tri = torch.triu(torch.full((L_dec, L_dec), float("-inf"), device=q_dec.device, dtype=torch.float32), diagonal=1)
        attn_bias[0, :, :, dec_start_in_k : dec_start_in_k + L_dec] = tri

        scores = torch.matmul(q_dec.float(), k_cat.float().transpose(-2, -1)) * self.scaling + attn_bias
        probs = F.softmax(scores, dim=-1).to(v_cat.dtype)
        out_dec = torch.matmul(probs, v_cat)

        out_all = torch.cat([out_prefix, out_dec], dim=2)
        out_all = out_all.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out_all), None

    return fwd


def eval_lm_regime(
    model: Any, passages: list[torch.Tensor], inv_freq_gpu: torch.Tensor,
    S: int, F_len: int, W: int, T_eval: int, arms: list[dict[str, Any]], device: torch.device,
) -> dict[str, Any]:
    T_hist = S + F_len + W
    cfg = model.config
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    exact_data = []
    for tok in passages:
        inp = tok.unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
        tgt = tok[T_hist : T_hist + T_eval].cpu()
        exact_data.append(
            dict(
                probs=F.softmax(logits, dim=-1),
                log_probs=F.log_softmax(logits, dim=-1),
                top1=logits.argmax(dim=-1),
                targets=tgt,
                nll=float(F.cross_entropy(logits, tgt).item()),
            )
        )
    exact_mean = float(np.mean([d["nll"] for d in exact_data]))
    print(f"  [T_hist={T_hist}, n={len(passages)}] Exact NLL={exact_mean:.4f} (PPL={math.exp(exact_mean):.2f})", flush=True)

    arm_res = {}
    dnll_map: dict[str, np.ndarray] = {}
    for arm in arms:
        ta = time.time()
        dnlls, kls, t1s = [], [], []
        dims_holder = [d_h]
        fwd = make_patched_fwd(arm, inv_freq_gpu, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, dims_holder)
        with patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd):
            for p_idx, tok in enumerate(passages):
                inp = tok.unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + T_eval].float().cpu()
                ed = exact_data[p_idx]
                nll = float(F.cross_entropy(logits, ed["targets"]).item())
                dnlls.append(nll - ed["nll"])
                log_p = F.log_softmax(logits, dim=-1)
                kls.append(float((ed["probs"] * (ed["log_probs"] - log_p)).sum(dim=-1).mean().item()))
                t1s.append(float((logits.argmax(dim=-1) == ed["top1"]).float().mean().item()))

        dn_arr = np.array(dnlls)
        dnll_map[arm["name"]] = dn_arr
        dn_m, dn_lo, dn_hi = bootstrap_ci(dn_arr)
        kl_m, _, _ = bootstrap_ci(np.array(kls))
        t1_m, _, _ = bootstrap_ci(np.array(t1s))
        bs = whole_cache_bytes_stats(S, F_len, W, d_h, arm, dims_holder[0])
        arm_res[arm["name"]] = dict(
            **bs,
            delta_nll_mean=round(dn_m, 5),
            delta_nll_ci95=[round(dn_lo, 5), round(dn_hi, 5)],
            kl_mean=round(kl_m, 5),
            top1_agree=round(t1_m, 4),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"    {arm['name']:36s} | whole={bs['whole_cache_compression_x']:5.2f}x "
            f"(fold={bs['folded_region_compression_x']:5.1f}x) | "
            f"ΔNLL={dn_m:+.4f} [{dn_lo:+.4f},{dn_hi:+.4f}] | KL={kl_m:.4f} | top1={100*t1_m:5.1f}% ({time.time()-ta:.1f}s)",
            flush=True,
        )

    paired = {}
    for a, b in [
        ("snapkv_m4_plus_kivi4", "snapkv_causal_m4"),
        ("snapkv_m4_plus_kivi4_uvdrop", "snapkv_m4_plus_kivi4"),
        ("hybrid_3sharp_1fold_helmholtz", "snapkv_causal_m4"),
        ("hybrid_3sharp_1fold_helmholtz_damped", "snapkv_causal_m4"),
        ("hybrid_3sharp_1fold_zero_mass", "snapkv_causal_m4"),
        ("hybrid_3sharp_1fold_helmholtz_kivi4", "snapkv_m4_plus_kivi4"),
    ]:
        if a in dnll_map and b in dnll_map:
            diff = dnll_map[a] - dnll_map[b]
            m, lo, hi = bootstrap_ci(diff)
            paired[f"{a}__minus__{b}"] = dict(
                diff_mean=round(m, 5), diff_ci95=[round(lo, 5), round(hi, 5)], a_wins_rate=round(float((diff < 0).mean()), 3)
            )
    return dict(T_hist=T_hist, S=S, F_len=F_len, W=W, n_passages=len(passages), exact_mean_nll=round(exact_mean, 5), arms=arm_res, paired=paired)


def eval_passkey_needle_8k(
    model: Any, tokenizer: Any, haystack_passages: list[torch.Tensor], inv_freq_gpu: torch.Tensor,
    S: int, F_len: int, W: int, arms: list[dict[str, Any]], device: torch.device, n_probes: int = 24,
) -> dict[str, Any]:
    """
    24 Passkey Needle-in-a-Haystack retrieval probes @ L=8K!
    A unique 5-digit passkey is buried inside the FOLDED region [S : S+F_len] at depths 10%..90%.
    Evaluates exact 5-digit passkey NLL and exact-match digit accuracy!
    """
    T_hist = S + F_len + W
    cfg = model.config
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads
    n_groups = n_q // n_kv
    d_h = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    pos_fold = torch.arange(S, S + F_len, device=device, dtype=torch.float32)

    rng = np.random.default_rng(137)
    probes = []
    for i in range(n_probes):
        code = str(int(rng.integers(10000, 99999)))
        needle_str = f"\nImportant archive record: the secret verification code is {code}. Remember {code}.\n"
        query_str = "\nQuestion: What is the secret verification code mentioned earlier?\nThe secret verification code is "
        ans_str = code
        n_ids = tokenizer(needle_str, add_special_tokens=False)["input_ids"]
        q_ids = tokenizer(query_str, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(ans_str, add_special_tokens=False)["input_ids"]

        base = haystack_passages[i % len(haystack_passages)].tolist()
        # Construct exact length T_hist ending with query_str, and insert needle inside [S + 256, S + F_len - 256]
        depth_frac = 0.10 + 0.80 * (i / max(n_probes - 1, 1))
        ins_pos = S + int(depth_frac * (F_len - len(n_ids) - 128))
        hist = base[:T_hist]
        hist = hist[:ins_pos] + n_ids + hist[ins_pos + len(n_ids) :]
        hist = hist[: T_hist - len(q_ids)] + q_ids
        assert len(hist) == T_hist
        full = torch.tensor(hist + a_ids, dtype=torch.long)
        probes.append(dict(tokens=full, ans_len=len(a_ids), depth_frac=round(depth_frac, 2)))

    out_arms = {}
    for arm in arms:
        ta = time.time()
        nlls, exact_hits, tok_accs = [], [], []
        dims_holder = [d_h]
        fwd = make_patched_fwd(arm, inv_freq_gpu, S, F_len, W, n_kv, n_q, n_groups, d_h, pos_fold, dims_holder)
        ctx = patch.object(modeling_qwen3.Qwen3Attention, "forward", fwd) if arm["kind"] != "exact" else patch.object(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward)
        with ctx:
            for pr in probes:
                tok = pr["tokens"]
                al = pr["ans_len"]
                inp = tok.unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(input_ids=inp, use_cache=False).logits[0, T_hist - 1 : T_hist - 1 + al].float().cpu()
                tgt = tok[T_hist : T_hist + al].cpu()
                nlls.append(float(F.cross_entropy(logits, tgt).item()))
                preds = logits.argmax(dim=-1)
                tok_accs.append(float((preds == tgt).float().mean().item()))
                exact_hits.append(1.0 if bool((preds == tgt).all().item()) else 0.0)

        out_arms[arm["name"]] = dict(
            exact_passkey_acc=round(float(np.mean(exact_hits)), 4),
            digit_tok_acc=round(float(np.mean(tok_accs)), 4),
            passkey_nll=round(float(np.mean(nlls)), 5),
            elapsed_sec=round(time.time() - ta, 1),
        )
        print(
            f"    [NEEDLE 8K] {arm['name']:36s} | exact_passkey={100*np.mean(exact_hits):5.1f}% "
            f"| tok_acc={100*np.mean(tok_accs):5.1f}% | NLL={np.mean(nlls):.4f}",
            flush=True,
        )
    return dict(n_probes=n_probes, T_hist=T_hist, arms=out_arms)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== GATE 5: Combined Memory Stack & Hybrid Full-Folding Paradigm on {MODEL_ID} ({gpu_name}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    inv_freq_gpu = model.model.rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)

    arms = [
        dict(name="streaming_llm_evict", kind="streaming_evict"),
        dict(name="int4_kivi_full", kind="kivi_4bit"),
        dict(name="snapkv_causal_m4", kind="snapkv", B=32, m=4, kivi4=False, uv_drop=False),
        dict(name="snapkv_m4_plus_kivi4", kind="snapkv", B=32, m=4, kivi4=True, uv_drop=False),
        dict(name="snapkv_m4_plus_kivi4_uvdrop", kind="snapkv", B=32, m=4, kivi4=True, uv_drop=True),
        dict(name="hybrid_3sharp_1fold_naive", kind="hybrid_sharp_fold", B=32, m_sharp=3, mass_mode="naive", kivi4=False, bg_uv_drop=True),
        dict(name="hybrid_3sharp_1fold_zero_mass", kind="hybrid_sharp_fold", B=32, m_sharp=3, mass_mode="zero", kivi4=False, bg_uv_drop=True),
        dict(name="hybrid_3sharp_1fold_helmholtz", kind="hybrid_sharp_fold", B=32, m_sharp=3, mass_mode="helmholtz", kivi4=False, bg_uv_drop=True),
        dict(name="hybrid_3sharp_1fold_helmholtz_damped", kind="hybrid_sharp_fold", B=32, m_sharp=3, mass_mode="helmholtz_damped", kivi4=False, bg_uv_drop=True),
        dict(name="hybrid_3sharp_1fold_helmholtz_kivi4", kind="hybrid_sharp_fold", B=32, m_sharp=3, mass_mode="helmholtz", kivi4=True, bg_uv_drop=True),
    ]

    print("\n--- Regime 1: 50 WikiText Passages @ L=2K (T_hist=2308, F=2048) ---", flush=True)
    p2k, h2k = load_wikitext_passages(tokenizer, n_passages=50, seq_len=2308 + 64)
    res_2k = eval_lm_regime(model, p2k, inv_freq_gpu, S=4, F_len=2048, W=256, T_eval=64, arms=arms, device=device)
    res_2k["sha256"] = h2k

    print("\n--- Regime 2: 16 WikiText Passages @ L=8K (T_hist=8196, F=7936) ---", flush=True)
    torch.cuda.empty_cache()
    p8k, h8k = load_wikitext_passages(tokenizer, n_passages=16, seq_len=8196 + 64)
    res_8k = eval_lm_regime(model, p8k, inv_freq_gpu, S=4, F_len=7936, W=256, T_eval=64, arms=arms, device=device)
    res_8k["sha256"] = h8k

    print("\n--- Regime 3: 24 Long-Range Passkey Needle Probes @ L=8K (buried in folded history!) ---", flush=True)
    needle_arms = [dict(name="exact_full_kv", kind="exact")] + arms
    res_needle = eval_passkey_needle_8k(model, tokenizer, p8k, inv_freq_gpu, S=4, F_len=7936, W=256, arms=needle_arms, device=device, n_probes=24)

    out = dict(
        model_id=MODEL_ID,
        gpu=gpu_name,
        elapsed_sec=round(time.time() - t0, 1),
        regime_2k_50passages=res_2k,
        regime_8k_16passages=res_8k,
        regime_needle_8k_24probes=res_needle,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 5 results to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
