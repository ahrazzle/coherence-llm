"""Stage 3b: Anatomy-guided adiabatic channel pruning.

Death criterion (dual, from published paper):
  1. Local:  conditioned eligibility  |elig_m| < tau_death(m) = 0.96/sqrt(d_eff,m)
  2. Global: backbone score f_bb(m) < tau_bb(l)
  A channel dies only if it fails BOTH.

Anatomy-guided modulation (Turney-inspired role-aware policy):
  - High-elig layers (expansion/output zones) get reduced batch fraction
    and stricter death threshold — their channels are quality-critical
    (write-back errors compound through the residual stream).
  - Low-elig layers (compression zones) get full batch fraction — their
    channels contribute less to coherent information flow.
  - Layers in the top quartile of |elig| are additionally protected.

Adiabatic loop: 4 batches x variable fraction, re-measuring between
batches to track shifting receiver covariance.

Validated: 100% identification precision on GPT-2, SmolLM2, OpenLLaMA-7B.
"""

from __future__ import annotations
import gc
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo
from clr_optimize._utils import participation_ratio_from_rows, spectral_effective_rank
from clr_optimize._constants import (
    CHANNEL_N_BATCHES,
    CHANNEL_BATCH_FRAC,
    CHANNEL_CHAN_CHUNK,
    CHANNEL_N_DEFF_BINS,
    CHANNEL_N_HOPS,
    CHANNEL_HOP_GAMMA,
    CHANNEL_ARCH_BB_LAYERS,
    CHANNEL_N_CAL_BATCHES,
)


@dataclass
class ChannelPruneResult:
    n_dead_channels: int
    n_total_channels: int
    n_backbone_saved: int
    dead_pct: float
    time: float
    batches: int
    per_layer: dict[int, int] = field(default_factory=dict)
    loss: float | None = None
    delta: float | None = None


# ------------------------------------------------------------------
# MLP detection
# ------------------------------------------------------------------

def _detect_mlp_type(mlp):
    """Detect MLP architecture: gated (LLaMA/Qwen/SmolLM) vs dense (GPT-2).

    Returns (mlp_type, gate_mod, up_mod, down_mod) where mlp_type is:
      "gated_separate" - gate_proj + up_proj + down_proj (LLaMA, SmolLM2)
      "gated_fused"    - gate_up_proj + down_proj (some Qwen variants)
      "dense"          - c_fc/fc1 + c_proj/fc2 (GPT-2, OPT)
      None             - detection failed
    """
    if hasattr(mlp, "gate_proj") and hasattr(mlp, "down_proj"):
        up = getattr(mlp, "up_proj", None)
        return "gated_separate", mlp.gate_proj, up, mlp.down_proj
    if hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj"):
        return "gated_fused", mlp.gate_up_proj, None, mlp.down_proj
    for fc_name, proj_name in [("c_fc", "c_proj"), ("fc1", "fc2")]:
        if hasattr(mlp, fc_name) and hasattr(mlp, proj_name):
            return "dense", None, getattr(mlp, fc_name), getattr(mlp, proj_name)
    return None, None, None, None


def _is_moe_layer(layer):
    """Check if a layer uses Mixture of Experts."""
    return hasattr(layer, "mlp") and hasattr(layer.mlp, "experts")


def _get_moe_experts(layer):
    """Get individual expert MLP modules from an MoE layer.

    Returns list of (expert_module, mlp_type, gate_mod, up_mod, down_mod) tuples.
    For fused experts (Qwen3MoeExperts): unfuseable, skip channel pruning.
    For ModuleList experts: each expert is a standard gated/dense MLP.
    """
    if not _is_moe_layer(layer):
        return []
    experts = layer.mlp.experts
    # Fused experts (e.g. Qwen3MoeExperts): gate_up_proj is a Parameter not Module
    if hasattr(experts, "gate_up_proj") and not isinstance(experts.gate_up_proj, nn.Module):
        return []  # Can't do per-channel pruning on fused weight tensors
    # ModuleList of individual experts
    result = []
    if hasattr(experts, "__iter__") and hasattr(experts, "__len__"):
        try:
            for expert in experts:
                mlp_type, gate_mod, up_mod, down_mod = _detect_mlp_type(expert)
                if mlp_type is not None and down_mod is not None:
                    result.append((expert, mlp_type, gate_mod, up_mod, down_mod))
        except TypeError:
            pass
    return result


# ------------------------------------------------------------------
# Backbone helpers
# ------------------------------------------------------------------

def _backbone_threshold_architectural(d_model: int, n_heads: int) -> float:
    """tau_bb for boundary layers: uses r_eff = d_model/sqrt(n_heads)."""
    r_eff = d_model / math.sqrt(n_heads)
    return (r_eff / d_model) * (1.0 + 0.96 * math.sqrt(2.0 / r_eff))


def _backbone_threshold_from_rank(r_eff: float, d_model: int) -> float:
    """tau_bb from actual spectral effective rank of downstream weight matrices."""
    return (r_eff / d_model) * (1.0 + 0.96 * math.sqrt(2.0 / max(r_eff, 1.0)))


def _get_down_proj_cols(down_mod, d_model: int):
    """Return (w_cols, col_axis) where w_cols[d_model, n_channels].

    Handles Conv1D (GPT-2: shape d_ff x d_model) and nn.Linear (LLaMA: shape d_model x d_ff).
    """
    w = down_mod.weight.data.float()
    is_conv1d = down_mod.__class__.__name__ == "Conv1D" or hasattr(down_mod, "nf")
    if is_conv1d:
        return w.t(), 0
    if w.shape[0] == d_model:
        return w, 1
    else:
        return w.t(), 0


def _collect_downstream_weights(info: ModelInfo, layers, l_idx: int,
                                n_hops: int = 2, gamma: float = 0.5):
    """Collect weight matrices that READ from the residual stream in downstream layers."""
    n_layers = len(layers)
    downstream = []
    for hop in range(1, n_hops + 1):
        l_next = l_idx + hop
        if l_next >= n_layers:
            break
        weight_factor = gamma ** (hop - 1)
        next_layer = layers[l_next]

        if hasattr(next_layer, "mlp"):
            next_mlp = next_layer.mlp
            next_type, _, _, _ = _detect_mlp_type(next_mlp)
            if next_type == "gated_separate":
                for proj_name in ("gate_proj", "up_proj"):
                    proj = getattr(next_mlp, proj_name, None)
                    if proj is not None:
                        w = proj.weight.data.float()
                        if w.shape[1] == info.d_model:
                            downstream.append(weight_factor * w)
                        else:
                            downstream.append(weight_factor * w.t())
            elif next_type == "gated_fused":
                proj = getattr(next_mlp, "gate_up_proj", None)
                if proj is not None:
                    w = proj.weight.data.float()
                    if w.shape[1] == info.d_model:
                        downstream.append(weight_factor * w)
                    elif w.shape[0] == info.d_model:
                        downstream.append(weight_factor * w.t())
            elif next_type == "dense":
                for fc_name in ("c_fc", "fc1"):
                    proj = getattr(next_mlp, fc_name, None)
                    if proj is not None:
                        w = proj.weight.data.float()
                        is_conv = proj.__class__.__name__ == "Conv1D" or hasattr(proj, "nf")
                        if is_conv:
                            downstream.append(weight_factor * w.t())
                        elif w.shape[1] == info.d_model:
                            downstream.append(weight_factor * w)
                        else:
                            downstream.append(weight_factor * w.t())
                        break

        attn = info._get_attn(next_layer)
        if attn is not None:
            fused = info.get_fused_qkv_proj(next_layer)
            if fused is not None:
                w = fused.weight.data.float()
                if w.shape[1] == info.d_model:
                    downstream.append(weight_factor * w)
                elif w.shape[0] == info.d_model:
                    downstream.append(weight_factor * w.t())
            elif hasattr(attn, "c_attn"):
                w = attn.c_attn.weight.data.float()
                is_conv = attn.c_attn.__class__.__name__ == "Conv1D" or hasattr(attn.c_attn, "nf")
                if is_conv:
                    downstream.append(weight_factor * w.t())
                elif w.shape[1] == info.d_model:
                    downstream.append(weight_factor * w)
                else:
                    downstream.append(weight_factor * w.t())
            else:
                for proj_name in ("q_proj", "k_proj", "v_proj"):
                    proj = getattr(attn, proj_name, None)
                    if proj is not None:
                        w = proj.weight.data.float()
                        if w.shape[1] == info.d_model:
                            downstream.append(weight_factor * w)
                        else:
                            downstream.append(weight_factor * w.t())

    return downstream


# ------------------------------------------------------------------
# Calibration hooks
# ------------------------------------------------------------------

def _install_calibration_hooks(layers, info, residuals, gate_pres, down_inputs,
                               layer_mlp_info):
    """Install forward hooks on all MLP layers to capture calibration data.

    For MoE layers, installs hooks on each individual expert (keyed as
    (layer_idx, expert_idx) in the data dicts). For standard layers, uses
    layer_idx as key.
    """
    hooks = []
    for l_idx, layer in enumerate(layers):
        if not hasattr(layer, "mlp"):
            continue

        # Check for MoE first
        moe_experts = _get_moe_experts(layer)
        if moe_experts:
            # Per-expert hooks
            for e_idx, (expert, mlp_type, gate_mod, up_mod, down_mod) in enumerate(moe_experts):
                key = (l_idx, e_idx)
                layer_mlp_info[key] = (mlp_type, gate_mod, up_mod, down_mod)

                # Capture input to this expert's MLP
                def _pre_hook(mod, inp, _k=key):
                    if len(inp) > 0 and inp[0].numel() > 0:
                        x = inp[0].detach()
                        residuals[_k].append(x.reshape(-1, x.shape[-1]))
                hooks.append(expert.register_forward_pre_hook(_pre_hook))

                if mlp_type == "gated_separate" and gate_mod is not None:
                    def _gate_hook(mod, inp, out, _k=key):
                        g = out.detach()
                        gate_pres[_k].append(g.reshape(-1, g.shape[-1]))
                    hooks.append(gate_mod.register_forward_hook(_gate_hook))

                def _down_pre_hook(mod, inp, _k=key):
                    if len(inp) > 0 and inp[0].numel() > 0:
                        x = inp[0].detach()
                        down_inputs[_k].append(x.reshape(-1, x.shape[-1]))
                hooks.append(down_mod.register_forward_pre_hook(_down_pre_hook))
            continue

        # Standard (non-MoE) layer
        mlp = layer.mlp
        mlp_type, gate_mod, up_mod, down_mod = _detect_mlp_type(mlp)
        if mlp_type is None or down_mod is None:
            continue
        layer_mlp_info[l_idx] = (mlp_type, gate_mod, up_mod, down_mod)

        def _pre_hook(mod, inp, _l=l_idx):
            x = inp[0].detach()
            residuals[_l].append(x.reshape(-1, x.shape[-1]))
        hooks.append(mlp.register_forward_pre_hook(_pre_hook))

        if mlp_type == "gated_separate" and gate_mod is not None:
            def _gate_hook(mod, inp, out, _l=l_idx):
                g = out.detach()
                gate_pres[_l].append(g.reshape(-1, g.shape[-1]))
            hooks.append(gate_mod.register_forward_hook(_gate_hook))
        elif mlp_type == "gated_fused" and gate_mod is not None:
            def _fused_gate_hook(mod, inp, out, _l=l_idx, _dff=info.d_ff):
                g = out.detach()
                flat = g.reshape(-1, g.shape[-1])
                gate_pres[_l].append(flat[:, :_dff])
            hooks.append(gate_mod.register_forward_hook(_fused_gate_hook))

        def _down_pre_hook(mod, inp, _l=l_idx):
            x = inp[0].detach()
            down_inputs[_l].append(x.reshape(-1, x.shape[-1]))
        hooks.append(down_mod.register_forward_pre_hook(_down_pre_hook))

    return hooks


def _run_calibration(model, batches, device, layers, info, n_cal_batches=4):
    """Run calibration forward passes and return per-layer hook data."""
    residuals = defaultdict(list)
    gate_pres = defaultdict(list)
    down_inputs = defaultdict(list)
    layer_mlp_info = {}

    hooks = _install_calibration_hooks(layers, info, residuals, gate_pres,
                                       down_inputs, layer_mlp_info)
    if not layer_mlp_info:
        for h in hooks:
            h.remove()
        return residuals, gate_pres, down_inputs, layer_mlp_info

    with torch.no_grad():
        for b in batches[:n_cal_batches]:
            model(input_ids=b.to(device), use_cache=False, return_dict=True)
    for h in hooks:
        h.remove()

    return residuals, gate_pres, down_inputs, layer_mlp_info


# ------------------------------------------------------------------
# Per-layer conditioned eligibility + backbone
# ------------------------------------------------------------------

def _compute_conditioned_elig_and_backbone(
    l_idx, layers, info, device, residuals, gate_pres, down_inputs,
    layer_mlp_info, chan_chunk=256, n_deff_bins=8, n_hops=2, hop_gamma=0.5,
    arch_bb_layers=2,
):
    """Compute conditioned eligibility + backbone scores for one layer/expert.

    All analysis runs on CPU to avoid multi-GPU device mismatches when
    model spans multiple CUDA devices via device_map="auto".

    layer_mlp_info should contain exactly one entry: {key: (mlp_type, ...)}
    where key is either an int (layer_idx) or tuple (layer_idx, expert_idx).
    """
    n_layers = len(layers)
    # Extract the single key from the passed-in dict
    key = next(iter(layer_mlp_info))
    mlp_type, gate_mod, up_mod, down_mod = layer_mlp_info[key]

    if key not in residuals or key not in down_inputs:
        return None

    # Force everything to CPU to avoid cross-device issues with device_map="auto"
    analysis_device = "cpu"
    recv = torch.cat(residuals[key], dim=0).float().cpu()
    di = torch.cat(down_inputs[key], dim=0).float().cpu()

    is_gated = mlp_type.startswith("gated")
    if is_gated and key in gate_pres and gate_pres[key]:
        gate_pre = torch.cat(gate_pres[key], dim=0).cpu()
    else:
        gate_pre = None

    w_cols, col_axis = _get_down_proj_cols(down_mod, info.d_model)
    w_cols = w_cols.cpu()
    n_channels = w_cols.shape[1]

    # d_eff per bin of active fraction
    if gate_pre is not None:
        gate_pos = gate_pre > 0
        active_frac_per_chan = gate_pos.float().mean(dim=0)
        bin_edges = torch.linspace(0, 1, n_deff_bins + 1)
        chan_bin_idx = torch.bucketize(active_frac_per_chan, bin_edges[1:-1])

        bin_deff = {}
        recv_cpu = recv.cpu()
        for b_idx in range(n_deff_bins):
            chans_in_bin = (chan_bin_idx == b_idx).nonzero(as_tuple=True)[0]
            if len(chans_in_bin) == 0:
                bin_deff[b_idx] = float(info.d_model)
                continue
            rep_chan = int(chans_in_bin[0])
            active_mask_rep = gate_pos[:, rep_chan]
            n_active = int(active_mask_rep.sum())
            if n_active < 2:
                bin_deff[b_idx] = 1.0
                continue
            if n_active > 2048:
                active_idx = active_mask_rep.cpu().nonzero(as_tuple=True)[0]
                perm = torch.randperm(n_active)[:2048]
                active_rows = recv_cpu[active_idx[perm]]
            else:
                active_rows = recv_cpu[active_mask_rep.cpu()]
            bin_deff[b_idx] = participation_ratio_from_rows(active_rows.float())
        del recv_cpu

        d_eff = torch.zeros(n_channels, dtype=torch.float32)
        for c in range(n_channels):
            d_eff[c] = bin_deff[int(chan_bin_idx[c])]
    else:
        gate_pos = None
        active_frac_per_chan = torch.ones(n_channels)
        d_eff = torch.full((n_channels,), float(info.d_model))

    tau_death = 0.96 / torch.sqrt(d_eff.clamp(min=1.0))
    tau_death_out = tau_death.clone()  # save before potential deletion

    # Conditioned eligibility per channel (all on CPU for multi-GPU safety)
    cond_elig = torch.zeros(n_channels, dtype=torch.float32)
    w_cols_dev = w_cols  # already on CPU
    recv_dev = recv      # already on CPU
    di_dev = di          # already on CPU

    for c0 in range(0, n_channels, chan_chunk):
        c1 = min(c0 + chan_chunk, n_channels)
        chunk_size = c1 - c0

        w_chunk = w_cols_dev[:, c0:c1]
        di_chunk = di_dev[:, c0:c1]

        w_norms = w_chunk.norm(dim=0, keepdim=True).clamp(min=1e-8)
        w_normed = w_chunk / w_norms
        recv_norms = recv_dev.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        recv_normed = recv_dev / recv_norms
        cos_wr = recv_normed @ w_normed
        signed_cos = di_chunk.sign() * cos_wr

        for ci in range(chunk_size):
            c_abs = c0 + ci
            if gate_pos is not None:
                active = gate_pos[:, c_abs]
                n_active = int(active.sum())
                if n_active == 0:
                    cond_elig[c_abs] = 0.0
                    continue
                cond_elig[c_abs] = float(signed_cos[active, ci].mean())
            else:
                cond_elig[c_abs] = float(signed_cos[:, ci].mean())

    local_dead = cond_elig.abs() < tau_death
    if gate_pos is not None:
        never_active = gate_pos.sum(dim=0) == 0
        local_dead = local_dead | never_active.cpu()

    # Tangent rotation specialist protection (from hyperspherical correction):
    # 97% of ambient-dead heads are rotation specialists — low radial alignment
    # but high tangent coupling on S^(d-1). The same applies to MLP channels.
    # A channel's tangent contribution is proportional to |activation| × ||w_col||;
    # in d dimensions, (d-1)/d ≈ 100% of the signal energy is tangent.
    # Channels with high tangent score are doing useful rotation work even though
    # their radial conditioned elig is below τ.
    n_tangent_saved = 0
    if local_dead.any() and di_dev.shape[0] > 0:
        # Tangent score = activation magnitude × weight column norm
        if gate_pos is not None:
            # Conditioned on gate-positive: mean |activation| when active
            act_mag = torch.zeros(n_channels, dtype=torch.float32)
            for c in range(n_channels):
                active_c = gate_pos[:, c] if c < gate_pos.shape[1] else torch.ones(di_dev.shape[0], dtype=torch.bool)
                n_act = int(active_c.sum())
                if n_act > 0:
                    act_mag[c] = di_dev[active_c, c].abs().mean()
        else:
            act_mag = di_dev.abs().mean(dim=0)

        w_col_norms = w_cols_dev.norm(dim=0)  # (n_channels,)
        tangent_score = act_mag * w_col_norms

        # Reference: median tangent score of alive channels
        alive_mask = ~local_dead
        if alive_mask.any():
            alive_scores = tangent_score[alive_mask]
            tangent_threshold = float(alive_scores.median()) * 0.5
        else:
            tangent_threshold = 0.0

        # Protect rotation specialists: ambient-dead but tangent-active
        rotation_specialists = local_dead & (tangent_score > tangent_threshold)
        n_tangent_saved = int(rotation_specialists.sum())
        local_dead = local_dead & ~rotation_specialists

    # Backbone protection
    downstream_ws = _collect_downstream_weights(info, layers, l_idx,
                                                n_hops=n_hops, gamma=hop_gamma)
    n_boundary_last = max(1, math.ceil(n_layers / 12))
    is_boundary = (l_idx < arch_bb_layers) or (l_idx >= n_layers - n_boundary_last)
    V_r = None

    if not downstream_ws or l_idx >= n_layers - 1:
        backbone_score = torch.zeros(n_channels)
        tau_bb = 1.0
    else:
        M = torch.cat([w.cpu().float() for w in downstream_ws], dim=0)
        if min(M.shape) > 512:
            q_rank = min(256, min(M.shape))
            try:
                U_ds, S_ds, V_ds = torch.svd_lowrank(M.float(), q=q_rank)
            except Exception:
                U_ds, S_ds, Vh_ds = torch.linalg.svd(M.float(), full_matrices=False)
                V_ds = Vh_ds.T
        else:
            U_ds, S_ds, Vh_ds = torch.linalg.svd(M.float(), full_matrices=False)
            V_ds = Vh_ds.T

        r_eff_val = spectral_effective_rank(S_ds)
        r_trunc = max(1, int(round(r_eff_val)))
        r_trunc = min(r_trunc, V_ds.shape[1])
        V_r = V_ds[:, :r_trunc]

        proj = V_r.T @ w_cols  # both already on CPU
        proj_norm_sq = (proj ** 2).sum(dim=0)
        w_norm_sq = (w_cols ** 2).sum(dim=0).clamp(min=1e-12)
        backbone_score = proj_norm_sq / w_norm_sq

        if is_boundary:
            tau_bb = _backbone_threshold_architectural(info.d_model, info.n_heads)
        else:
            tau_bb = _backbone_threshold_from_rank(r_eff_val, info.d_model)

        del M, proj, S_ds, V_ds, U_ds

    backbone_alive = backbone_score >= tau_bb
    dead_mask = local_dead & ~backbone_alive
    n_backbone_saved = int((local_dead & backbone_alive).sum())
    n_tangent_saved_final = n_tangent_saved  # from rotation specialist protection above

    gate_tag = mlp_type if is_gated else "dense"
    mean_active = "N/A"
    if gate_pos is not None:
        mean_active = f"{active_frac_per_chan.mean():.2%}"
    d_eff_med = float(d_eff.median()) if n_channels > 0 else 0.0

    del recv, w_cols
    if gate_pos is not None:
        del gate_pre, gate_pos, active_frac_per_chan
    del d_eff, tau_death, backbone_score

    return {
        "cond_elig": cond_elig,
        "dead_mask": dead_mask,
        "_tau_death_tensor": tau_death_out,
        "n_backbone_saved": n_backbone_saved,
        "n_tangent_saved": n_tangent_saved_final,
        "n_channels": n_channels,
        "is_boundary": is_boundary,
        "gate_tag": gate_tag,
        "mean_active": mean_active,
        "d_eff_med": d_eff_med,
        "tau_bb": tau_bb,
        "di": di,
        "V_r": V_r,
    }


# ------------------------------------------------------------------
# Structural pruning
# ------------------------------------------------------------------

def _structural_prune_mlp(mlp, down_mod, gate_mod, up_mod, alive_idx, is_gated,
                          d_model, dead_mask=None, di=None):
    """Mean-compensated structural channel pruning.

    Instead of hard-zeroing dead channels (temperature quench), we:
    1. Compute each dead channel's mean contribution to the residual stream
    2. Fold the sum into down_proj.bias (isothermal removal)
    3. Then structurally delete the dead channels

    This preserves the first-order statistics that downstream layers are
    equilibrated against. The same principle recovers 90.1% of compound
    pruning damage for attention heads (mean-compensated head pruning).
    """
    alive = alive_idx.long()
    dtype = down_mod.weight.dtype

    # --- Mean compensation: fold dead channels' mean output into bias ---
    if dead_mask is not None and di is not None:
        w_down = down_mod.weight.data.float()
        is_conv1d = down_mod.__class__.__name__ == "Conv1D" or hasattr(down_mod, "nf")

        # Get down_proj columns for dead channels: each col is R^d_model
        dead_indices = dead_mask.nonzero(as_tuple=True)[0]
        if len(dead_indices) > 0:
            di_cpu = di.float().cpu()
            w_down_cpu = w_down.cpu()

            # Mean activation per dead channel: scalar
            dead_mean_act = di_cpu[:, dead_indices].mean(dim=0)  # (n_dead,)

            # Dead columns of down_proj: (d_model, n_dead) or transposed for Conv1D
            if is_conv1d:
                dead_cols = w_down_cpu[dead_indices, :].T  # Conv1D: (d_ff, d_model) → cols = (d_model, n_dead)
            elif w_down_cpu.shape[0] == d_model:
                dead_cols = w_down_cpu[:, dead_indices]  # Linear: (d_model, d_ff) → (d_model, n_dead)
            else:
                dead_cols = w_down_cpu[dead_indices, :].T  # Transposed Linear

            # bias_correction = Σ_dead  mean_act_m × down_col_m  →  (d_model,)
            bias_correction = (dead_cols * dead_mean_act.unsqueeze(0)).sum(dim=1)

            # Fold into existing bias or create one
            device = down_mod.weight.device
            if down_mod.bias is not None:
                down_mod.bias.data = (down_mod.bias.data.float().cpu() + bias_correction).to(dtype).to(device)
            else:
                down_mod.bias = nn.Parameter(bias_correction.to(dtype).to(device))
                down_mod.bias.requires_grad = False

            del di_cpu, w_down_cpu, dead_cols, dead_mean_act, bias_correction

    # --- Structural deletion (same as before) ---
    w = down_mod.weight.data
    is_conv1d = down_mod.__class__.__name__ == "Conv1D" or hasattr(down_mod, "nf")
    if is_conv1d:
        down_mod.weight.data = w[alive].to(dtype)
    elif w.shape[0] == d_model:
        down_mod.weight.data = w[:, alive].to(dtype)
        down_mod.in_features = len(alive)
    else:
        down_mod.weight.data = w[alive].to(dtype)
        if down_mod.bias is not None:
            # Bias is d_model-sized (output), NOT d_ff-sized — don't slice it
            pass
        down_mod.out_features = len(alive)

    for proj in [gate_mod, up_mod]:
        if proj is None:
            continue
        w = proj.weight.data
        is_c = proj.__class__.__name__ == "Conv1D" or hasattr(proj, "nf")
        if is_c:
            proj.weight.data = w[:, alive].to(dtype)
        else:
            proj.weight.data = w[alive].to(dtype)
            if proj.bias is not None:
                proj.bias.data = proj.bias.data[alive].to(dtype)
            proj.out_features = len(alive)


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------

def prune_channels(
    model,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    anatomy=None,
    n_batches: int = CHANNEL_N_BATCHES,
    batch_frac: float = CHANNEL_BATCH_FRAC,
) -> ChannelPruneResult:
    """Anatomy-guided adiabatic channel pruning with conditioned elig + backbone dual survival.

    When anatomy is provided, high-elig layers (expansion/output zones) get
    reduced batch fractions and stricter death thresholds. This protects
    quality-critical write-back channels in the same spirit as the tensor-role
    policy for weight quantization.
    """
    print(f"\n{'=' * 70}")
    print("STAGE 3b: ANATOMY-GUIDED ADIABATIC CHANNEL PRUNING")
    print(f"  (conditioned eligibility, iterative re-measurement)")
    print(f"{'=' * 70}")

    layers = list(info.layer_list)
    n_layers = len(layers)

    # Detect MLP types (keys: int for standard layers, (int, int) for MoE experts)
    initial_mlp_info: dict = {}
    for l_idx, layer in enumerate(layers):
        if not hasattr(layer, "mlp"):
            continue
        # Check MoE first
        moe_experts = _get_moe_experts(layer)
        if moe_experts:
            for e_idx, (expert, mlp_type, gate_mod, up_mod, down_mod) in enumerate(moe_experts):
                initial_mlp_info[(l_idx, e_idx)] = (mlp_type, gate_mod, up_mod, down_mod)
            continue
        # Standard layer
        mlp_type, gate_mod, up_mod, down_mod = _detect_mlp_type(layer.mlp)
        if mlp_type is None or down_mod is None:
            continue
        initial_mlp_info[l_idx] = (mlp_type, gate_mod, up_mod, down_mod)

    if not initial_mlp_info:
        print("  WARNING: no MLP layers detected, skipping channel pruning.")
        return ChannelPruneResult(
            n_dead_channels=0, n_total_channels=0, n_backbone_saved=0,
            dead_pct=0.0, time=0.0, batches=0,
        )

    n_gated = sum(1 for v in initial_mlp_info.values() if v[0].startswith("gated"))
    n_dense = sum(1 for v in initial_mlp_info.values() if v[0] == "dense")
    n_moe = sum(1 for k in initial_mlp_info if isinstance(k, tuple))
    n_standard = len(initial_mlp_info) - n_moe
    print(f"  {len(initial_mlp_info)} MLP units ({n_standard} standard, {n_moe} MoE experts, "
          f"{n_gated} gated, {n_dense} dense)")

    original_d_ff: dict = {}
    for key, (mlp_type, gate_mod, up_mod, down_mod) in initial_mlp_info.items():
        w_cols, _ = _get_down_proj_cols(down_mod, info.d_model)
        original_d_ff[key] = w_cols.shape[1]
    n_channels_total_original = sum(original_d_ff.values())

    n_boundary_last = max(1, math.ceil(n_layers / 12))
    protected_layers = set()
    for key in initial_mlp_info:
        l_idx = key[0] if isinstance(key, tuple) else key
        if l_idx < CHANNEL_ARCH_BB_LAYERS or l_idx >= n_layers - n_boundary_last:
            protected_layers.add(l_idx)

    # Anatomy-guided per-layer modulation:
    # High-elig layers are expansion/output zones where channels are
    # quality-critical (same principle as ffn_write protection in weight quant).
    layer_batch_frac: dict[int, float] = {}
    layer_tau_scale: dict[int, float] = {}  # multiplier on tau_death (< 1 = stricter)
    n_elig_protected = 0

    if anatomy and anatomy.profile:
        eligs = [abs(p["elig"]) for p in anatomy.profile]
        max_elig = max(eligs) if eligs else 1.0
        # Top quartile of |elig| gets additional protection
        sorted_eligs = sorted(eligs, reverse=True)
        elig_q75 = sorted_eligs[len(sorted_eligs) // 4] if sorted_eligs else 0.0

        for l_idx in range(n_layers):
            elig_abs = eligs[l_idx] if l_idx < len(eligs) else 0.0
            elig_ratio = elig_abs / max(max_elig, 1e-8)

            # Protect top-quartile elig layers (expansion/output zones)
            if elig_abs >= elig_q75 and l_idx not in protected_layers:
                protected_layers.add(l_idx)
                n_elig_protected += 1

            # Scale batch fraction: high-elig → reduced removal rate
            # batch_frac_l = batch_frac × (1 - 0.8 × elig_ratio)
            # Low elig (compression zone): ~full 5%
            # High elig (expansion zone): ~1%
            scale = max(0.2, 1.0 - 0.8 * elig_ratio)
            layer_batch_frac[l_idx] = batch_frac * scale

            # Scale death threshold: high-elig → stricter (need stronger
            # evidence of death before removing a channel in an active layer)
            # tau_scale < 1 means the effective threshold is lower, requiring
            # the channel's elig to be even closer to zero.
            layer_tau_scale[l_idx] = max(0.5, 1.0 - 0.5 * elig_ratio)
    else:
        for l_idx in range(n_layers):
            layer_batch_frac[l_idx] = batch_frac
            layer_tau_scale[l_idx] = 1.0

    cumulative_dead: dict[int, int] = defaultdict(int)
    n_dead_total = 0
    n_backbone_saved_total = 0
    batch_idx = -1
    t_start = time.time()

    if anatomy and anatomy.profile:
        min_bf = min(layer_batch_frac.values())
        max_bf = max(layer_batch_frac.values())
        print(f"  Anatomy-guided: {n_elig_protected} high-elig layers additionally protected")
        print(f"  Per-layer batch frac: {min_bf*100:.1f}%-{max_bf*100:.1f}% "
              f"(elig-modulated from base {batch_frac*100:.0f}%)")
    print(f"  Adiabatic schedule: {n_batches} batches")
    print(f"  Boundary-protected layers: {sorted(protected_layers)}")

    for batch_idx in range(n_batches):
        print(f"\n  --- Batch {batch_idx + 1}/{n_batches} ---")
        batch_t0 = time.time()

        residuals, gate_pres, down_inputs, layer_mlp_info = _run_calibration(
            model, cal_batches, device, layers, info,
            n_cal_batches=CHANNEL_N_CAL_BATCHES,
        )
        if not layer_mlp_info:
            print("    No hookable layers remaining, stopping.")
            break

        cal_time = time.time() - batch_t0
        batch_dead = 0

        for key in sorted(layer_mlp_info.keys(), key=lambda k: (k if isinstance(k, tuple) else (k, -1))):
            l_idx = key[0] if isinstance(key, tuple) else key
            if l_idx in protected_layers:
                continue

            mlp_type, gate_mod, up_mod, down_mod = layer_mlp_info[key]
            is_gated = mlp_type.startswith("gated")

            # For MoE experts, the "mlp" to structurally prune is the expert itself
            if isinstance(key, tuple):
                l_idx_layer, e_idx = key
                moe_experts = _get_moe_experts(layers[l_idx_layer])
                if e_idx < len(moe_experts):
                    mlp_target = moe_experts[e_idx][0]  # the expert module
                else:
                    continue
            else:
                mlp_target = layers[l_idx].mlp

            result = _compute_conditioned_elig_and_backbone(
                l_idx, layers, info, device, residuals, gate_pres, down_inputs,
                {key: layer_mlp_info[key]},  # pass only this unit's info
                chan_chunk=CHANNEL_CHAN_CHUNK,
                n_deff_bins=CHANNEL_N_DEFF_BINS,
                n_hops=CHANNEL_N_HOPS,
                hop_gamma=CHANNEL_HOP_GAMMA,
                arch_bb_layers=CHANNEL_ARCH_BB_LAYERS,
            )
            if result is None:
                continue

            dead_mask = result["dead_mask"]
            cond_elig = result["cond_elig"]
            n_channels_current = result["n_channels"]
            di = result["di"]
            V_r = result["V_r"]
            n_backbone_saved = result["n_backbone_saved"]
            n_backbone_saved_total += n_backbone_saved

            # Apply anatomy-guided tau scaling (stricter for high-elig layers)
            tau_s = layer_tau_scale.get(l_idx, 1.0)
            if tau_s < 1.0:
                # Re-evaluate dead_mask with stricter threshold
                # Original: |cond_elig| < tau_death
                # Scaled:   |cond_elig| < tau_death * tau_scale (stricter)
                # This means fewer channels are classified as dead in high-elig layers
                scaled_dead = cond_elig.abs() < (result.get("_tau_death_tensor", cond_elig.abs()) * tau_s)
                # But we can only tighten, not loosen — intersect with original
                dead_mask = dead_mask & scaled_dead

            orig_ff = original_d_ff[key]
            # Anatomy-guided batch fraction: high-elig layers remove fewer per batch
            effective_batch_frac = layer_batch_frac.get(l_idx, batch_frac)
            batch_budget = max(1, int(orig_ff * effective_batch_frac))
            n_dead_uncapped = int(dead_mask.sum())
            n_to_remove = min(n_dead_uncapped, batch_budget)

            if n_to_remove == 0:
                del di, V_r, dead_mask, cond_elig
                continue

            if n_dead_uncapped > n_to_remove:
                dead_indices_all = dead_mask.nonzero().squeeze(-1)
                dead_eligs = cond_elig[dead_indices_all].abs()
                _, sort_idx = dead_eligs.sort()
                keep_dead = dead_indices_all[sort_idx[:n_to_remove]]
                dead_mask = torch.zeros(n_channels_current, dtype=torch.bool)
                dead_mask[keep_dead] = True

            n_dead = int(dead_mask.sum())
            if n_dead == 0 or n_dead >= n_channels_current:
                del di, V_r, dead_mask, cond_elig
                continue

            alive_indices = (~dead_mask).nonzero().squeeze(-1)
            alive_cpu = alive_indices.to("cpu")
            _structural_prune_mlp(mlp_target, down_mod, gate_mod, up_mod,
                                  alive_cpu, is_gated, info.d_model,
                                  dead_mask=dead_mask, di=di)

            cumulative_dead[key] += n_dead
            batch_dead += n_dead
            n_dead_total += n_dead

            key_label = f"L{l_idx:2d}" if not isinstance(key, tuple) else f"L{key[0]:2d}E{key[1]}"
            bf_pct = effective_batch_frac * 100
            ts_str = f"ts={tau_s:.2f} " if tau_s < 1.0 else ""
            n_tang = result.get("n_tangent_saved", 0)
            tang_str = f"rot={n_tang} " if n_tang > 0 else ""
            print(f"    {key_label}: -{n_dead:4d} "
                  f"({n_dead / max(orig_ff, 1) * 100:4.1f}% of orig) "
                  f"now {n_channels_current - n_dead}/{orig_ff} "
                  f"bb={n_backbone_saved:3d} {tang_str}"
                  f"bf={bf_pct:.1f}% {ts_str}"
                  f"[{result['gate_tag']}, active={result['mean_active']}]")

            del di, V_r, dead_mask, cond_elig, alive_indices
            gc.collect()

        residuals.clear()
        gate_pres.clear()
        down_inputs.clear()
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        batch_time = time.time() - batch_t0
        print(f"    Batch {batch_idx + 1} total: {batch_dead} channels removed "
              f"({cal_time:.1f}s cal + {batch_time - cal_time:.1f}s prune)")

        if batch_dead == 0:
            print(f"    No channels removed -- stopping early at batch {batch_idx + 1}")
            break

    total_time = time.time() - t_start
    dead_pct = n_dead_total / max(n_channels_total_original, 1) * 100

    print(f"\n  {'=' * 60}")
    print(f"  Adiabatic pruning complete:")
    print(f"    Total removed: {n_dead_total}/{n_channels_total_original} "
          f"({dead_pct:.1f}%)")
    print(f"    Backbone saved: {n_backbone_saved_total} channels")
    print(f"    Time: {total_time:.1f}s")
    if cumulative_dead:
        print(f"    Per-unit removals:")
        for key in sorted(cumulative_dead.keys(), key=lambda k: (k if isinstance(k, tuple) else (k, -1))):
            orig = original_d_ff[key]
            removed = cumulative_dead[key]
            label = f"L{key[0]:2d}E{key[1]}" if isinstance(key, tuple) else f"L{key:2d}"
            print(f"      {label}: {removed}/{orig} ({removed / max(orig, 1) * 100:.1f}%)")
    print(f"  {'=' * 60}")

    return ChannelPruneResult(
        n_dead_channels=n_dead_total,
        n_total_channels=n_channels_total_original,
        n_backbone_saved=n_backbone_saved_total,
        dead_pct=round(dead_pct, 1),
        time=round(total_time, 1),
        batches=min(batch_idx + 1, n_batches),
        per_layer=dict(cumulative_dead),
    )
