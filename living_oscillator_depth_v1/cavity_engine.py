"""Living Looped Inner-Layer Oscillator Cavity Engine (Phase 0A).

Implements all Astra R1 P0/P1 architectural invariants:
  - Immutable prefix KV_doc + explicit SliceCache overwrite semantics (no append duplication,
    exact RoPE position_ids, exact 14:2 GQA, fresh upper-layer working caches, exact whole-state
    rollback parity with direct stopped execution).
  - Dedicated Q_len >= 1 block-aware attention hook (`oscillator_cavity_sdpa`) with explicit
    rectangular causal mask M_{ij} = 0 iff j <= pre_cut + i, pre-bias radar extraction (both
    `max` and `sum` per block), and block-aware bias application.
  - Literal von Mises CLR transient update (CLR.lean: K_{t+1} = clip(K_t + eta*(c*R0(K_t) - 2*K_t/r)))
    calibrated against a frozen external baseline scale (zero per-prompt max gaming!).
  - Exact full-vocab L_q x L_q Born amplitude Gram G_past(tau) + first-informative-token I_phi(tau)
    + Coherence-Capital-inspired predictive stopping (p in {0, 0.5, 1}) with exact state rollback.
  - Full causal control suite: SinglePass, Reset_CLR, Return_Static, Return_FrozenAfter1,
    Return_ShuffledCLR, Return_CLR across AffineProcrustes, MeanShiftOnly, NormOnly,
    TangentIdentity, AnisoClip, PolarOrthOnly, Naive, and RandOrth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from living_oscillator_depth_v1.calibration import ReturnMapBundle

# Canonical CLR constants from Foundation/Rung0_Substrate/CLR.lean
CLR_K0: float = 2.0 / math.pi          # 0.63661977... (living vacuum seed; avoids K=0 fixed point)
CLR_R: float = 6.92                    # Canonical coordination r* = 6.92 (c_onset = 4/r = 0.5780)
CLR_ETA_DEFAULT: float = 1.0           # Engineering step size (0 < eta < r/2 = 3.46)
CLR_K_MAX: float = 4.0                 # Nonbinding upper clip above c=1 equilibrium K* ≈ 2.7242


# ==============================================================================
# PURE-PYTHON EXACT BESSEL RATIO R0(K) = I1(K)/I0(K) & LITERAL VON MISES CLR
# ==============================================================================

def bessel_i0_i1_ratio(k: float) -> float:
    """Exact float64 von Mises Bessel ratio R0(K) = I1(K) / I0(K) without scipy."""
    if k <= 0.0:
        return 0.0
    if k < 15.0:
        # Rapidly convergent power series (exact to machine eps ~1e-16 for k < 15)
        half_k = 0.5 * k
        hk2 = half_k * half_k
        i0 = 1.0
        t0 = 1.0
        i1 = half_k
        t1 = half_k
        for m in range(1, 50):
            t0 *= hk2 / (m * m)
            i0 += t0
            t1 *= hk2 / (m * (m + 1))
            i1 += t1
            if t0 < 1e-16 * i0 and t1 < 1e-16 * i1:
                break
        return i1 / i0
    # Asymptotic expansion for large k (unused under K_MAX=4.0, included for completeness)
    inv = 1.0 / k
    return max(0.0, min(1.0, 1.0 - 0.5 * inv - 0.125 * inv * inv - 0.125 * inv * inv * inv))


def clr_step(
    K: list[float],
    c: list[float],
    eta: float = CLR_ETA_DEFAULT,
    r: float = CLR_R,
    k_max: float = CLR_K_MAX,
) -> list[float]:
    """One exact discrete Euler step of literal Foundation/Rung0_Substrate/CLR.lean:
       K_b(t+1) = clip(K_b(t) + eta * (c_b * R0(K_b(t)) - 2 * K_b(t) / r), 0, k_max)."""
    out = []
    for kb, cb in zip(K, c):
        kb_cl = max(0.0, float(kb))
        cb_cl = max(0.0, min(1.0, float(cb)))
        drift = cb_cl * bessel_i0_i1_ratio(kb_cl) - (2.0 * kb_cl / r)
        out.append(max(0.0, min(k_max, kb_cl + eta * drift)))
    return out


def clr_couplings_to_bias(
    K: list[float],
    cap_log: float = 8.0,
    eps_rel: float = 0.05,
    eps_abs: float = 0.02,
    bias_scale: float = 2.0,
) -> list[float]:
    """Smooth regularized log-confinement bias delta_b <= 0 matching living_coherence_reasoning_v1.
    At uniform K_b == K_0 (all equal), returns exact 0.0 for all blocks (strictly neutral!)."""
    if not K:
        return []
    M = max(K)
    if M <= 1e-12:
        return [0.0] * len(K)
    eps = eps_rel * M + eps_abs
    denom = M + eps
    out = []
    for k in K:
        dv = bias_scale * math.log((max(0.0, k) + eps) / denom)
        out.append(max(-cap_log, min(0.0, dv)))
    return out


# ==============================================================================
# BLOCK-AWARE ATTENTION HOOK (`Q_len >= 1`, PRE-BIAS RADAR, RECTANGULAR MASK)
# ==============================================================================

@dataclass
class CavityAttnState:
    active: bool = False
    kv_pre_len: int = 0
    num_blocks: int = 0
    tok_to_block: torch.Tensor | None = None    # [1, kv_pre_len] int64 in 0..num_blocks (0 = non-block)
    radar_layers: set[int] = field(default_factory=set)
    bias_layers: set[int] = field(default_factory=set)
    bias_tensor: torch.Tensor | None = None     # [1, 1, 1, kv_pre_len] or [1, 1, Q_len, kv_pre_len]
    # Pre-bias radar observations per layer:
    #   radar_max[l]: [1, H_q, Q_len, num_blocks] (max attention prob per block)
    #   radar_sum[l]: [1, H_q, Q_len, num_blocks] (summed attention prob per block)
    # Post-bias diagnostics per layer:
    #   post_sum[l]:  [1, H_q, Q_len, num_blocks]
    radar_max: dict[int, torch.Tensor] = field(default_factory=dict)
    radar_sum: dict[int, torch.Tensor] = field(default_factory=dict)
    post_sum: dict[int, torch.Tensor] = field(default_factory=dict)
    record_post_bias: bool = False


CAV_ST = CavityAttnState()


def reset_cavity_state() -> None:
    CAV_ST.active = False
    CAV_ST.kv_pre_len = 0
    CAV_ST.num_blocks = 0
    CAV_ST.tok_to_block = None
    CAV_ST.radar_layers = set()
    CAV_ST.bias_layers = set()
    CAV_ST.bias_tensor = None
    CAV_ST.radar_max = {}
    CAV_ST.radar_sum = {}
    CAV_ST.post_sum = {}
    CAV_ST.record_post_bias = False


def _to_additive_mask(mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return torch.where(
            mask.to(device),
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), float("-inf"), dtype=dtype, device=device),
        )
    return mask.to(device=device, dtype=dtype)


def build_rect_causal_mask(pre_len: int, q_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Explicit [1, 1, q_len, pre_len + q_len] additive causal mask:
       M_{ij} = 0 if j <= pre_len + i else -inf (Astra P0-A2)."""
    t_k = pre_len + q_len
    i_idx = torch.arange(q_len, device=device).unsqueeze(1)
    j_idx = torch.arange(t_k, device=device).unsqueeze(0)
    allowed = j_idx <= (pre_len + i_idx)
    m = torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), float("-inf"), dtype=dtype, device=device),
    )
    return m.view(1, 1, q_len, t_k)


def _extract_block_probs(
    aw_logits: torch.Tensor,  # [B, H_q, Q_len, T_k] float32 (already masked with causal mask)
    kv_pre_len: int,
    num_blocks: int,
    tok_to_block: torch.Tensor,  # [B, kv_pre_len]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-block (max_prob, sum_prob) over prefill blocks 1..num_blocks."""
    B, H_q, Q_len, _ = aw_logits.shape
    lse = torch.logsumexp(aw_logits, dim=-1, keepdim=True)
    aw_pre = aw_logits[:, :, :, :kv_pre_len]
    probs_pre = torch.exp(aw_pre - lse)

    idx = tok_to_block.view(B, 1, 1, kv_pre_len).expand(B, H_q, Q_len, kv_pre_len)
    max_buf = torch.zeros((B, H_q, Q_len, num_blocks + 1), dtype=torch.float32, device=aw_logits.device)
    max_buf.scatter_reduce_(3, idx, probs_pre, reduce="amax", include_self=True)
    sum_buf = torch.zeros((B, H_q, Q_len, num_blocks + 1), dtype=torch.float32, device=aw_logits.device)
    sum_buf.scatter_add_(3, idx, probs_pre)
    return max_buf[:, :, :, 1:].detach(), sum_buf[:, :, :, 1:].detach()


def oscillator_cavity_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Block-aware GQA-native SDPA supporting arbitrary Q_len >= 1 (Astra P0-A2).
    - Pre-bias radar sees causal-masked pre-bias logits (strictly BEFORE bias_tensor!).
    - Bias tensor applies only on layers in CAV_ST.bias_layers (or all layers if empty)."""
    lidx = getattr(module, "layer_idx", -1)
    B, H_q, Q_len, D = query.shape
    H_kv = key.shape[1]
    ng = getattr(module, "num_key_value_groups", H_q // H_kv)
    T_k = int(key.shape[2])

    base_mask: torch.Tensor | None = None
    if attention_mask is not None:
        base_mask = _to_additive_mask(attention_mask[:, :, :, :T_k], query.dtype, query.device)

    want_radar = (
        CAV_ST.active
        and lidx in CAV_ST.radar_layers
        and CAV_ST.tok_to_block is not None
        and CAV_ST.num_blocks > 0
        and T_k >= CAV_ST.kv_pre_len
    )
    want_bias = (
        CAV_ST.active
        and CAV_ST.bias_tensor is not None
        and (not CAV_ST.bias_layers or lidx in CAV_ST.bias_layers)
        and T_k >= CAV_ST.kv_pre_len
    )

    aw_pre_bias: torch.Tensor | None = None
    if want_radar or (CAV_ST.record_post_bias and want_bias and CAV_ST.tok_to_block is not None):
        # Exact GQA attention logits [B, H_q, Q_len, T_k]
        k_exp = key.unsqueeze(2).expand(B, H_kv, ng, T_k, D).reshape(B, H_q, T_k, D)
        aw_pre_bias = torch.matmul(query.float(), k_exp.float().transpose(-2, -1)) * scaling
        if base_mask is not None:
            aw_pre_bias = aw_pre_bias + base_mask.float()
        elif Q_len > 1:
            # Fallback strict causal mask if caller passed None
            cm = build_rect_causal_mask(T_k - Q_len, Q_len, torch.float32, query.device)
            aw_pre_bias = aw_pre_bias + cm
        if want_radar:
            mx, sm = _extract_block_probs(
                aw_pre_bias, CAV_ST.kv_pre_len, CAV_ST.num_blocks, CAV_ST.tok_to_block
            )
            CAV_ST.radar_max[lidx] = mx
            CAV_ST.radar_sum[lidx] = sm

    em = base_mask
    if want_bias:
        if em is None:
            if Q_len > 1:
                em = build_rect_causal_mask(T_k - Q_len, Q_len, query.dtype, query.device).expand(B, 1, Q_len, T_k).clone()
            else:
                em = torch.zeros((B, 1, 1, T_k), dtype=query.dtype, device=query.device)
        else:
            em = em.expand(B, 1, Q_len, T_k).clone()
        bt = CAV_ST.bias_tensor.to(device=query.device, dtype=em.dtype)
        em[:, :, :, : CAV_ST.kv_pre_len] = em[:, :, :, : CAV_ST.kv_pre_len] + bt
        if CAV_ST.record_post_bias and aw_pre_bias is not None and CAV_ST.tok_to_block is not None:
            aw_post = aw_pre_bias.clone()
            aw_post[:, :, :, : CAV_ST.kv_pre_len] = aw_post[:, :, :, : CAV_ST.kv_pre_len] + bt.float()
            _, sm_post = _extract_block_probs(
                aw_post, CAV_ST.kv_pre_len, CAV_ST.num_blocks, CAV_ST.tok_to_block
            )
            CAV_ST.post_sum[lidx] = sm_post

    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=em, dropout_p=0.0, scale=scaling,
        is_causal=(em is None and Q_len > 1), enable_gqa=(ng > 1),
    )
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("oscillator_cavity_sdpa", oscillator_cavity_sdpa)
ALL_MASK_ATTENTION_FUNCTIONS.register("oscillator_cavity_sdpa", ALL_MASK_ATTENTION_FUNCTIONS["eager"])


# ==============================================================================
# IMMUTABLE-PREFIX SLICE CACHE (EXPLICIT OVERWRITE SEMANTICS, ZERO APPEND BUG)
# ==============================================================================

class SliceCache:
    """Minimal cache adapter for Qwen2Attention.forward:
       - Holds immutable read-only prefix tensors `doc_k[l]`, `doc_v[l]` of length `pre_len`.
       - Calling `.update(k, v, layer_idx)` overwrites working query slice `q_k[l], q_v[l]`
         and returns `cat([doc_k[l], k], dim=2)` of exact length `pre_len + q_len`.
       - Never mutates `doc_k` or `doc_v`; never appends duplicate entries across cycles!"""

    def __init__(self, doc_k: list[torch.Tensor], doc_v: list[torch.Tensor]):
        self.doc_k = doc_k
        self.doc_v = doc_v
        self.q_k: dict[int, torch.Tensor] = {}
        self.q_v: dict[int, torch.Tensor] = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.q_k[layer_idx] = key_states
        self.q_v[layer_idx] = value_states
        k_full = torch.cat([self.doc_k[layer_idx], key_states], dim=2)
        v_full = torch.cat([self.doc_v[layer_idx], value_states], dim=2)
        return k_full, v_full

    def clone_slices(self, layer_indices: range | list[int]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        return (
            {l: self.q_k[l].clone() for l in layer_indices if l in self.q_k},
            {l: self.q_v[l].clone() for l in layer_indices if l in self.q_v},
        )

    def build_dynamic_cache(
        self,
        n_layers: int,
        early_k: dict[int, torch.Tensor],
        early_v: dict[int, torch.Tensor],
        cav_k: dict[int, torch.Tensor],
        cav_v: dict[int, torch.Tensor],
        upper_k: dict[int, torch.Tensor],
        upper_v: dict[int, torch.Tensor],
    ) -> DynamicCache:
        """Assemble exact standard HF DynamicCache across all layers [0..n_layers-1] for decode."""
        dc = DynamicCache()
        for l in range(n_layers):
            if l in early_k:
                qk, qv = early_k[l], early_v[l]
            elif l in cav_k:
                qk, qv = cav_k[l], cav_v[l]
            elif l in upper_k:
                qk, qv = upper_k[l], upper_v[l]
            else:
                raise KeyError(f"Missing working query KV slice for layer {l}")
            dc.update(
                torch.cat([self.doc_k[l], qk], dim=2).clone(),
                torch.cat([self.doc_v[l], qv], dim=2).clone(),
                l,
            )
        return dc


def get_eos_ids(model: nn.Module, tok: Any) -> set[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    ge = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(ge, int):
        ids.add(ge)
    elif isinstance(ge, (list, tuple)):
        ids.update(int(x) for x in ge)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return ids


# ==============================================================================
# RETURN OPERATORS, BORN GRAM / COHERENCE CAPITAL & FROZEN CLR SCALE
# ==============================================================================

def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def apply_return_operator(
    x_in_prev: torch.Tensor,      # [1, L_q, D]
    x_out_cur: torch.Tensor,      # [1, L_q, D]
    u_anchor: torch.Tensor,       # [1, L_q, D] unit vectors
    r_in: torch.Tensor,           # [1, L_q, 1] native entry shell norms
    return_mode: str,
    bundle: ReturnMapBundle | None,
    alpha: float = 0.70,          # 1 - alpha = 0.30 Wave-30-inspired anchor tether
    beta: float = 0.50,           # spherical blending step size
) -> tuple[torch.Tensor, dict[str, float]]:
    """Map cavity exit `x_out_cur` back to cavity entry for cycle tau + 1."""
    if return_mode == "Reset":
        # Astra P1-A2 decisive control: exact entry restoration every cycle!
        x_next = u_anchor * r_in
        return x_next, {"pre_norm_mean": float(r_in.mean().item()), "step_angle_rad": 0.0}

    if return_mode == "Naive":
        # Raw unaligned unrescaled return (textbook pre-LN failure mode)
        cos = (_unit(x_out_cur) * _unit(x_in_prev)).sum(dim=-1).clamp(-1.0, 1.0)
        return x_out_cur, {
            "pre_norm_mean": float(x_out_cur.norm(dim=-1).mean().item()),
            "step_angle_rad": float(torch.acos(cos).mean().item()),
        }

    u_prev = _unit(x_in_prev)
    u_out = _unit(x_out_cur)

    if return_mode == "TangentIdentity":
        # Project native cavity delta (u_out - u_prev) onto tangent plane at u_prev (no fitted rotation!)
        raw_delta = u_out - u_prev
        d_par = (raw_delta * u_prev).sum(dim=-1, keepdim=True)
        d_tan = raw_delta - d_par * u_prev
        u_step = _unit(u_prev + beta * d_tan)
        u_next = _unit((1.0 - alpha) * u_anchor + alpha * u_step)
        x_next = u_next * r_in
        cos = (u_next * u_prev).sum(dim=-1).clamp(-1.0, 1.0)
        return x_next, {
            "pre_norm_mean": float((u_prev + beta * d_tan).norm(dim=-1).mean().item()),
            "step_angle_rad": float(torch.acos(cos).mean().item()),
        }

    if return_mode == "NormOnly":
        raw_ret = u_out
    else:
        if bundle is None:
            raise ValueError(f"return_mode={return_mode!r} requires a ReturnMapBundle")
        dev = x_out_cur.device
        mu_out = bundle.mu_out.to(dev)
        mu_in = bundle.mu_in.to(dev)
        if return_mode == "MeanShiftOnly":
            raw_ret = (u_out - mu_out) + mu_in
        elif return_mode == "Procrustes":
            raw_ret = u_out @ bundle.q_procrustes.to(dev)
        elif return_mode == "AffineProcrustes":
            raw_ret = (u_out - mu_out) @ bundle.q_affine.to(dev) + mu_in
        elif return_mode == "AnisoClip":
            raw_ret = (u_out - mu_out) @ bundle.a_aniso.to(dev) + mu_in
        elif return_mode == "PolarOrthOnly":
            raw_ret = (u_out - mu_out) @ bundle.u_aniso_orth.to(dev) + mu_in
        elif return_mode == "RandOrth":
            raw_ret = (u_out - mu_out) @ bundle.q_rand.to(dev) + mu_in
        else:
            raise ValueError(f"Unknown return_mode: {return_mode!r}")

    pre_norm = float(raw_ret.norm(dim=-1).mean().item())
    u_ret = _unit(raw_ret)
    u_step = _unit((1.0 - beta) * u_prev + beta * u_ret)
    u_next = _unit((1.0 - alpha) * u_anchor + alpha * u_step)
    x_next = u_next * r_in
    cos = (u_next * u_prev).sum(dim=-1).clamp(-1.0, 1.0)
    return x_next, {
        "pre_norm_mean": pre_norm,
        "step_angle_rad": float(torch.acos(cos).mean().item()),
    }


@torch.no_grad()
def compute_born_capital_metrics(logits: torch.Tensor) -> dict[str, float]:
    """Exact full-vocabulary L_q x L_q Born amplitude Gram G_past and terminal Born purity I_phi.
    Input `logits`: [1, L_q, V] float32.
    Computes exact Tr(rho_past^2) === Tr(rho_fut^2) over the entire 151,936-token vocab!"""
    probs = torch.softmax(logits[0].float(), dim=-1)  # [L_q, V]
    L_q = int(probs.shape[0])
    psi = torch.sqrt(probs.clamp(min=0.0))            # [L_q, V], unit-norm rows on S^{V-1}
    # G_past = (1/L_q) psi @ psi^T has Tr(G_past) = 1 and Tr(G_past^2) = Tr(rho_fut^2)
    G_past = (psi @ psi.T) / float(L_q)               # [L_q, L_q]
    purity_gram = float((G_past * G_past).sum().item())
    pr_amp = 1.0 / max(purity_gram, 1e-12)
    s2_renyi = math.log(max(pr_amp, 1.0))

    # First-informative-token (terminal query position L_q - 1) Born purity & entropy
    p_term = probs[-1]
    i_phi_born = float((p_term * p_term).sum().item())
    ent = float(-(p_term * torch.log(p_term.clamp(min=1e-12))).sum().item())
    top1_p = float(p_term.max().item())
    top1_id = int(p_term.argmax().item())

    return {
        "I_phi_born": i_phi_born,
        "PR_amp": pr_amp,
        "S2_renyi": s2_renyi,
        "C_p00": i_phi_born,
        "C_p05": i_phi_born * math.sqrt(pr_amp),
        "C_p10": i_phi_born * pr_amp,
        "term_entropy": ent,
        "term_top1_p": top1_p,
        "term_top1_id": top1_id,
    }


@torch.no_grad()
def compute_residual_telemetry(x_out: torch.Tensor) -> dict[str, float]:
    """Empirical separation, centered effective rank, and residual norm of query block [1, L_q, D]."""
    X = x_out[0].float()
    U = _unit(X)
    L_q = int(U.shape[0])
    if L_q > 1:
        G = U @ U.T
        mask = ~torch.eye(L_q, dtype=torch.bool, device=U.device)
        mean_off_cos = float(G[mask].mean().item())
        mean_pair_sep = float(torch.sqrt((2.0 - 2.0 * G[mask].clamp(-1.0, 1.0)).clamp(min=0.0)).mean().item())
    else:
        mean_off_cos = 1.0
        mean_pair_sep = 0.0
    Xc = X - X.mean(dim=0, keepdim=True)
    cov = Xc @ Xc.T  # [L_q, L_q] dual Gram shares nonzero eigenvalues with Xc^T Xc
    tr1 = float(torch.trace(cov).item())
    tr2 = float((cov * cov).sum().item())
    eff_rank = (tr1 * tr1) / max(tr2, 1e-12) if tr1 > 1e-12 else 1.0
    return {
        "mean_norm": float(X.norm(dim=-1).mean().item()),
        "mean_off_cos": mean_off_cos,
        "mean_pair_sep": mean_pair_sep,
        "centered_eff_rank": eff_rank,
    }


def extract_cycle_alignment(
    radar_dict: dict[int, torch.Tensor],
    cavity_layers: list[int],
    num_blocks: int,
    c_scale: float,
    query_mode: str = "whole_question",
) -> tuple[list[float], list[float]]:
    """Convert pre-bias cavity radar tensors [1, H_q, L_q, nb] into:
       - raw_ev: baseline-subtracted excess per block
       - c_norm: externally scaled alignment c_b in [0, 1] using frozen `c_scale` (NO per-prompt max!).
    `query_mode='whole_question'` aggregates over all query positions; `'terminal_only'` uses only u = L_q - 1."""
    if not cavity_layers or num_blocks <= 0:
        return [], []
    acc = None
    for l in cavity_layers:
        obs = radar_dict[l][0].float()  # [H_q, L_q, nb]
        if query_mode == "terminal_only":
            per_b = obs[:, -1, :].mean(dim=0)  # [nb]
        else:
            # Mean over heads, max over query tokens so any salient mention/hop in the question registers cleanly
            per_b = obs.mean(dim=0).max(dim=0).values  # [nb]
        acc = per_b if acc is None else (acc + per_b)
    mean_b = (acc / float(len(cavity_layers))).cpu().tolist()
    # Subtract per-prompt median baseline (NOT max!) to remove uniform attention floor without forcing a max=1 winner
    s_sorted = sorted(mean_b)
    med = s_sorted[len(s_sorted) // 2]
    excess = [max(0.0, v - med) for v in mean_b]
    denom = max(float(c_scale), 1e-6)
    c_norm = [max(0.0, min(1.0, v / denom)) for v in excess]
    return excess, c_norm


# ==============================================================================
# MAIN LOOPED INNER-LAYER OSCILLATOR CAVITY FORWARD + DECODE ENGINE
# ==============================================================================

@dataclass
class CavityConfig:
    l_in: int = 6
    l_out: int = 15
    t_max: int = 4
    return_mode: str = "AffineProcrustes"   # SinglePass, Reset, Naive, NormOnly, MeanShiftOnly, Procrustes, AffineProcrustes, AnisoClip, PolarOrthOnly, TangentIdentity, RandOrth
    coupling_mode: str = "CLR"              # None (static K=0), CLR, FrozenAfter1, ShuffledCLR
    radar_reduce: str = "max"               # "max" (matches living_coherence_reasoning_v1) or "sum"
    query_radar_mode: str = "whole_question"  # "whole_question" or "terminal_only"
    halting_mode: str = "fixed"             # "fixed", "C_p05", "C_p00", "C_p10"
    halt_delta_min: float = 1e-4
    alpha: float = 0.70                     # 1 - alpha = Wave-30-inspired anchor tether
    beta: float = 0.50
    clr_eta: float = CLR_ETA_DEFAULT
    clr_r: float = CLR_R
    clr_k0: float = CLR_K0
    clr_c_scale: float = 0.05               # Frozen external calibration scale (fitted on neutral/mismatched data!)
    cap_log: float = 8.0
    shuffle_perm: list[int] | None = None


@torch.no_grad()
def calibrate_clr_external_scale(
    model: nn.Module,
    tok: Any,
    device: str,
    calib_instances: list[dict[str, Any]],
    l_in: int,
    l_out: int,
    radar_reduce: str = "max",
    query_radar_mode: str = "whole_question",
    quantile: float = 0.90,
) -> dict[str, float]:
    """Estimate frozen external CLR alignment scale `c_scale` on mismatched/neutral queries
    (Astra P1-A4: eliminates per-prompt max normalization so pure noise stays below c_onset=0.578!)."""
    cav_layers = list(range(l_in, l_out + 1))
    all_excess: list[float] = []
    max_per_prompt: list[float] = []
    for inst in calib_instances:
        ids = inst["ids"]
        spans = inst["spans"]
        pre_cut = int(inst["pre_cut"])
        nb = len(spans)
        if nb == 0:
            continue
        full_ids = torch.tensor([ids], dtype=torch.long, device=device)
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
        for bi, (s, e) in enumerate(spans):
            t2b[0, s:e] = bi + 1

        reset_cavity_state()
        out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
        past = out_p.past_key_values
        CAV_ST.active = True
        CAV_ST.kv_pre_len = pre_cut
        CAV_ST.num_blocks = nb
        CAV_ST.tok_to_block = t2b
        CAV_ST.radar_layers = set(cav_layers)
        CAV_ST.bias_tensor = None
        q_ids = full_ids[:, pre_cut:]
        q_len = int(q_ids.shape[1])
        pos_ids = torch.arange(pre_cut, pre_cut + q_len, device=device).unsqueeze(0)
        cm = build_rect_causal_mask(pre_cut, q_len, torch.float32, device)
        model(input_ids=q_ids, past_key_values=past, position_ids=pos_ids, attention_mask=cm, use_cache=True)
        rdict = CAV_ST.radar_max if radar_reduce == "max" else CAV_ST.radar_sum
        ex, _ = extract_cycle_alignment(rdict, cav_layers, nb, c_scale=1.0, query_mode=query_radar_mode)
        reset_cavity_state()
        all_excess.extend(ex)
        if ex:
            max_per_prompt.append(max(ex))

    s_all = sorted(all_excess) if all_excess else [0.05]
    s_max = sorted(max_per_prompt) if max_per_prompt else [0.05]
    q_idx = min(len(s_max) - 1, max(0, int(round(quantile * (len(s_max) - 1)))))
    # Choose c_scale so mismatched/null prompt maxima sit around ~0.45 (< c_onset = 0.578!)
    null_q = max(s_max[q_idx], 1e-4)
    c_scale = null_q / 0.45
    return {
        "c_scale": round(float(c_scale), 6),
        "null_max_median": round(float(s_max[len(s_max) // 2]), 6),
        "null_max_q90": round(float(null_q), 6),
        "null_block_median": round(float(s_all[len(s_all) // 2]), 6),
    }


def _make_bias_tensor(
    spans: list[tuple[int, int]],
    pre_cut: int,
    deltas: list[float],
    device: torch.device,
) -> torch.Tensor | None:
    if not deltas or all(abs(d) < 1e-12 for d in deltas):
        return None
    bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=device)
    for (s, e), dv in zip(spans, deltas):
        if dv != 0.0:
            bt[0, 0, 0, s:e] = dv
    return bt


@torch.no_grad()
def run_cavity_instance(
    model: nn.Module,
    tok: Any,
    device: str,
    inst: dict[str, Any],
    cfg: CavityConfig,
    bundle: ReturnMapBundle | None = None,
    max_new: int = 16,
    candidate_ids: list[list[int]] | None = None,
    return_per_cycle_generations: bool = False,
) -> dict[str, Any]:
    """Execute one prompt through the Living Looped Inner-Layer Oscillator Cavity.
    Returns full per-cycle telemetry, exact halted state, generated tokens, and optional
    diagnostic teacher-forced candidate ranking (strictly outside routing/halting)."""
    ids: list[int] = inst["ids"]
    spans: list[tuple[int, int]] = inst["spans"]
    pre_cut = int(inst["pre_cut"])
    T = len(ids)
    L_q = T - pre_cut
    nb = len(spans)
    n_layers = int(model.config.num_hidden_layers)
    eos_ids = get_eos_ids(model, tok)
    dev = torch.device(device)

    full_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    # 1. Immutable prefix pass (0 .. pre_cut - 1) across all 24 layers
    reset_cavity_state()
    out_doc = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
    doc_past = out_doc.past_key_values
    doc_k = [doc_past.layers[l].keys.detach() for l in range(n_layers)]
    doc_v = [doc_past.layers[l].values.detach() for l in range(n_layers)]

    # Prepare explicit RoPE embeddings & rectangular causal mask for query block [pre_cut .. T - 1]
    q_ids = full_ids[:, pre_cut:]
    pos_ids = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
    rect_mask = build_rect_causal_mask(pre_cut, L_q, torch.float32, dev)

    # 2. Early entry pass (layers 0 .. l_in - 1) once
    sc_early = SliceCache(doc_k, doc_v)
    x = model.model.embed_tokens(q_ids)
    pos_emb = model.model.rotary_emb(x, pos_ids)
    for l in range(cfg.l_in):
        x = model.model.layers[l](
            x,
            attention_mask=rect_mask,
            position_ids=pos_ids,
            cache=sc_early,
            use_cache=True,
            position_embeddings=pos_emb,
        )
    early_k, early_v = sc_early.clone_slices(range(cfg.l_in))

    x_anchor = x.clone()
    r_in = x_anchor.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u_anchor = x_anchor / r_in

    # 3. Inner Oscillator Cavity cycles tau = 1 .. t_max
    t_max = 1 if cfg.return_mode == "SinglePass" else int(cfg.t_max)
    cav_layers = list(range(cfg.l_in, cfg.l_out + 1))
    upper_layers = list(range(cfg.l_out + 1, n_layers))

    K_cur = [cfg.clr_k0] * nb if (cfg.coupling_mode != "None" and nb > 0) else [0.0] * nb
    K_frozen_1: list[float] | None = None
    x_in_cur = x_anchor.clone()

    cycle_logs: list[dict[str, Any]] = []
    # Exact whole-state snapshots for certified rollback
    best_tau = 1
    best_score = -1e18
    best_snap: dict[str, Any] | None = None
    halted_tau = t_max
    upper_readouts_used = 0
    per_cycle_texts: dict[int, str] = {}

    for tau in range(1, t_max + 1):
        # Active bias for this cycle (strictly neutral on tau == 1 when K_cur is uniform!)
        if cfg.coupling_mode == "None" or nb == 0:
            deltas = [0.0] * nb
        else:
            K_eff = K_frozen_1 if (cfg.coupling_mode == "FrozenAfter1" and K_frozen_1 is not None) else K_cur
            if cfg.coupling_mode == "ShuffledCLR" and cfg.shuffle_perm is not None and len(cfg.shuffle_perm) == nb:
                K_eff = [K_eff[p] for p in cfg.shuffle_perm]
            deltas = clr_couplings_to_bias(K_eff, cap_log=cfg.cap_log)

        bt = _make_bias_tensor(spans, pre_cut, deltas, dev)
        reset_cavity_state()
        CAV_ST.active = True
        CAV_ST.kv_pre_len = pre_cut
        CAV_ST.num_blocks = nb
        CAV_ST.tok_to_block = t2b
        CAV_ST.radar_layers = set(cav_layers)
        CAV_ST.bias_layers = set(cav_layers)
        CAV_ST.bias_tensor = bt
        CAV_ST.record_post_bias = True

        sc_cav = SliceCache(doc_k, doc_v)
        h = x_in_cur
        for l in cav_layers:
            h = model.model.layers[l](
                h,
                attention_mask=rect_mask,
                position_ids=pos_ids,
                cache=sc_cav,
                use_cache=True,
                position_embeddings=pos_emb,
            )
        x_out_cur = h
        cav_k_tau, cav_v_tau = sc_cav.clone_slices(cav_layers)

        # Read pre-bias radar observations BEFORE clearing state
        rdict = CAV_ST.radar_max if cfg.radar_reduce == "max" else CAV_ST.radar_sum
        ex_vec, c_vec = extract_cycle_alignment(
            rdict, cav_layers, nb, c_scale=cfg.clr_c_scale, query_mode=cfg.query_radar_mode
        )
        post_means = []
        if CAV_ST.post_sum:
            acc_p = None
            for l in cav_layers:
                if l in CAV_ST.post_sum:
                    v = CAV_ST.post_sum[l][0].float().mean(dim=0).max(dim=0).values
                    acc_p = v if acc_p is None else (acc_p + v)
            if acc_p is not None:
                post_means = (acc_p / float(len(CAV_ST.post_sum))).cpu().tolist()
        reset_cavity_state()

        # Upper-layer readout (fresh working cache for this cycle, strictly read-only!)
        sc_up = SliceCache(doc_k, doc_v)
        h_up = x_out_cur
        for l in upper_layers:
            h_up = model.model.layers[l](
                h_up,
                attention_mask=rect_mask,
                position_ids=pos_ids,
                cache=sc_up,
                use_cache=True,
                position_embeddings=pos_emb,
            )
        upper_k_tau, upper_v_tau = sc_up.clone_slices(upper_layers)
        h_norm = model.model.norm(h_up)
        logits_tau = model.lm_head(h_norm)  # [1, L_q, V]
        upper_readouts_used += 1

        born = compute_born_capital_metrics(logits_tau)
        res_tel = compute_residual_telemetry(x_out_cur)

        # Update CLR couplings for next cycle (tau -> tau + 1)
        K_next = list(K_cur)
        if cfg.coupling_mode != "None" and nb > 0:
            K_next = clr_step(K_cur, c_vec, eta=cfg.clr_eta, r=cfg.clr_r)
            if tau == 1 and cfg.coupling_mode == "FrozenAfter1":
                K_frozen_1 = list(K_next)

        top_block_radar = int(max(range(nb), key=lambda i: ex_vec[i])) if nb > 0 else -1
        top_block_K = int(max(range(nb), key=lambda i: K_next[i])) if nb > 0 else -1

        log_row: dict[str, Any] = {
            "tau": tau,
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in born.items()},
            **{f"res_{k}": round(v, 5) for k, v in res_tel.items()},
            "top_block_radar": top_block_radar,
            "top_block_K_after": top_block_K,
            "K_min_after": round(min(K_next), 5) if K_next else 0.0,
            "K_max_after": round(max(K_next), 5) if K_next else 0.0,
            "K_after": [round(x, 4) for x in K_next],
            "c_norm": [round(x, 4) for x in c_vec],
            "bias_min": round(min(deltas), 4) if deltas else 0.0,
            "post_bias_top": round(max(post_means), 5) if post_means else 0.0,
        }

        snap_cur = {
            "tau": tau,
            "logits_last": logits_tau[:, -1, :].detach().clone(),
            "cav_k": cav_k_tau,
            "cav_v": cav_v_tau,
            "upper_k": upper_k_tau,
            "upper_v": upper_v_tau,
            "K_state": list(K_next),
            "deltas_used": list(deltas),
            "x_out": x_out_cur.detach().clone(),
        }

        if return_per_cycle_generations:
            gen_c, _ = _decode_from_snapshot(
                model, sc_early, n_layers, early_k, early_v, snap_cur,
                eos_ids=eos_ids, max_new=max_new,
                spans=spans, pre_cut=pre_cut, cav_layers=cav_layers,
                apply_settled_bias=(cfg.coupling_mode != "None"), device=dev,
            )
            pre_eos_c = []
            for tid in gen_c:
                if tid in eos_ids:
                    break
                pre_eos_c.append(tid)
            per_cycle_texts[tau] = tok.decode(pre_eos_c, skip_special_tokens=True)

        # Halting / exact rollback check
        should_halt = False
        if cfg.halting_mode == "fixed":
            best_tau = tau
            best_snap = snap_cur
        else:
            score_val = float(born[cfg.halting_mode])
            if tau == 1 or score_val > best_score + cfg.halt_delta_min:
                best_score = score_val
                best_tau = tau
                best_snap = snap_cur
                log_row["halt_action"] = "accept"
            else:
                log_row["halt_action"] = "reject_and_rollback"
                halted_tau = best_tau
                should_halt = True

        # Prepare next cycle entry state if continuing
        if not should_halt and tau < t_max:
            x_in_next, ret_info = apply_return_operator(
                x_in_cur, x_out_cur, u_anchor, r_in,
                return_mode=cfg.return_mode,
                bundle=bundle,
                alpha=cfg.alpha,
                beta=cfg.beta,
            )
            log_row["ret_pre_norm_mean"] = round(ret_info["pre_norm_mean"], 5)
            log_row["ret_step_angle_rad"] = round(ret_info["step_angle_rad"], 5)
            x_in_cur = x_in_next
            K_cur = K_next

        cycle_logs.append(log_row)
        if should_halt:
            break

    assert best_snap is not None
    # 4. Exact greedy decode from accepted peak snapshot (whole-state restored!)
    gen_ids, eos_hit = _decode_from_snapshot(
        model, sc_early, n_layers, early_k, early_v, best_snap,
        eos_ids=eos_ids, max_new=max_new,
        spans=spans, pre_cut=pre_cut, cav_layers=cav_layers,
        apply_settled_bias=(cfg.coupling_mode != "None"), device=dev,
    )
    pre_eos = []
    for tid in gen_ids:
        if tid in eos_ids:
            break
        pre_eos.append(tid)
    gen_text = tok.decode(pre_eos, skip_special_tokens=True)

    # Optional strictly diagnostic teacher-forced candidate log-likelihoods (outside routing/halting!)
    cand_logps: list[float] | None = None
    if candidate_ids:
        cand_logps = _score_candidates_from_snapshot(
            model, sc_early, n_layers, early_k, early_v, best_snap, candidate_ids, dev,
            spans=spans, pre_cut=pre_cut, cav_layers=cav_layers,
            apply_settled_bias=(cfg.coupling_mode != "None"),
        )

    return {
        "selected_tau": int(best_snap["tau"]),
        "cycles_executed": len(cycle_logs),
        "upper_readouts_used": upper_readouts_used,
        "halted_early": halted_tau < t_max,
        "gen_ids": gen_ids,
        "eos_hit": eos_hit,
        "text": gen_text,
        "first_token_id": gen_ids[0] if gen_ids else -1,
        "first_token_text": tok.decode([gen_ids[0]], skip_special_tokens=False) if gen_ids else "",
        "cycle_logs": cycle_logs,
        "candidate_logps": cand_logps,
        "per_cycle_texts": per_cycle_texts if return_per_cycle_generations else None,
        "final_logits_last": best_snap["logits_last"].cpu() if cfg.t_max == 1 else None,
    }


@torch.no_grad()
def _decode_from_snapshot(
    model: nn.Module,
    sc_ref: SliceCache,
    n_layers: int,
    early_k: dict[int, torch.Tensor],
    early_v: dict[int, torch.Tensor],
    snap: dict[str, Any],
    eos_ids: set[int],
    max_new: int,
    spans: list[tuple[int, int]],
    pre_cut: int,
    cav_layers: list[int],
    apply_settled_bias: bool,
    device: torch.device,
) -> tuple[list[int], bool]:
    reset_cavity_state()
    next_tok = snap["logits_last"].argmax(dim=-1, keepdim=True)
    gen_ids = [int(next_tok[0, 0].item())]
    eos_hit = gen_ids[0] in eos_ids
    if eos_hit or max_new <= 1:
        return gen_ids, eos_hit
    past = sc_ref.build_dynamic_cache(
        n_layers, early_k, early_v, snap["cav_k"], snap["cav_v"], snap["upper_k"], snap["upper_v"]
    )
    bt = _make_bias_tensor(spans, pre_cut, snap["deltas_used"], device) if apply_settled_bias else None
    if bt is not None:
        CAV_ST.active = True
        CAV_ST.kv_pre_len = pre_cut
        CAV_ST.bias_layers = set(cav_layers)
        CAV_ST.bias_tensor = bt
    for _ in range(max_new - 1):
        out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(next_tok[0, 0].item())
        gen_ids.append(tid)
        if tid in eos_ids:
            eos_hit = True
            break
    reset_cavity_state()
    return gen_ids, eos_hit


@torch.no_grad()
def _score_candidates_from_snapshot(
    model: nn.Module,
    sc_ref: SliceCache,
    n_layers: int,
    early_k: dict[int, torch.Tensor],
    early_v: dict[int, torch.Tensor],
    snap: dict[str, Any],
    candidate_ids: list[list[int]],
    device: torch.device,
    spans: list[tuple[int, int]],
    pre_cut: int,
    cav_layers: list[int],
    apply_settled_bias: bool,
) -> list[float]:
    """Strictly diagnostic teacher-forced log-probability of each candidate token sequence."""
    reset_cavity_state()
    logp0 = torch.log_softmax(snap["logits_last"][0].float(), dim=-1)
    bt = _make_bias_tensor(spans, pre_cut, snap["deltas_used"], device) if apply_settled_bias else None
    scores: list[float] = []
    for cids in candidate_ids:
        if not cids:
            scores.append(-1e9)
            continue
        tot = float(logp0[cids[0]].item())
        if len(cids) > 1:
            past = sc_ref.build_dynamic_cache(
                n_layers, early_k, early_v, snap["cav_k"], snap["cav_v"], snap["upper_k"], snap["upper_v"]
            )
            reset_cavity_state()
            if bt is not None:
                CAV_ST.active = True
                CAV_ST.kv_pre_len = pre_cut
                CAV_ST.bias_layers = set(cav_layers)
                CAV_ST.bias_tensor = bt
            seq = torch.tensor([cids[:-1]], dtype=torch.long, device=device)
            out = model(input_ids=seq, past_key_values=past, use_cache=True)
            lp = torch.log_softmax(out.logits[0].float(), dim=-1)
            for idx_t, target_id in enumerate(cids[1:]):
                tot += float(lp[idx_t, target_id].item())
            reset_cavity_state()
        scores.append(round(tot, 5))
    return scores
