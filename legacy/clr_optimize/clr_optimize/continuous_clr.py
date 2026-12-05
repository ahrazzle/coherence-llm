"""Continuous CLR compression.

Interleaved prune + micro-CLR: at each iteration, identify the lowest-
coherence-capital-contribution prunable unit, remove it, re-equilibrate
via a short CLR micro-cycle, verify legality, continue. Avoids the damage-
accumulation pathology of sequential prune-then-recover.

Physics rationale (CONTINUOUS_CLR_COMPRESSION.md):
- Sequential: each prune step pushes state off equilibrium; cumulative
  off-manifold displacement by end of pruning can be large.
- Continuous: state stays inside metastable band at every step; each
  prune operation happens from legal state, next legal state nearby.

Stopping criteria:
- Target param count reached, OR
- Coherence gate rejects `max_consecutive_rejections` candidates in a row
  (physical compression ceiling for this damage profile), OR
- No candidates remain.

v1 scope (2026-04-18): heads only. Channel / expert / mlp_mode rankers
are stubbed for follow-up.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo
from clr_optimize._utils import eval_loss as _canonical_eval_loss
from clr_optimize.casimir_basis import select_stratified_augment_ids
from clr_optimize.prune_recovery_masks import build_recovery_keep_masks
from clr_optimize.shannon_recovery import (
    RecoveryContext,
    _preserve_model_execution_state,
    _recovery_params,
    _select_band_params,
    _snapshot_recovery_context,
    _restore_recovery_context,
    build_recovery_context,
    rebuild_fiedler_and_bases,
    shannon_recovery,
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PrunableUnit:
    """A candidate for removal in the continuous-CLR loop."""
    kind: Literal["head", "channel", "expert", "mlp_mode", "qk_pair", "layer"]
    layer: int
    index: int                      # head/channel/expert/pair idx; 0 for layer
    param_count: int                # params removed if this unit is pruned
    capital_cost: float             # predicted ΔC if removed (higher = worse)
    metadata: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return (self.kind, self.layer, self.index)


@dataclass
class ContinuousCLRResult:
    baseline_loss: float
    pre_compression_loss: float
    post_compression_loss: float
    initial_param_count: int
    final_param_count: int
    compression_ratio: float
    units_pruned: int
    units_rejected: int
    total_iterations: int
    gate_rollbacks: int
    time_sec: float
    units_log: list[PrunableUnit] = field(default_factory=list)
    ce_trajectory: list[float] = field(default_factory=list)
    stopped_reason: str = ""
    knowledge_gate_rollbacks: int = 0
    knowledge_gate_reference: dict = field(default_factory=dict)
    knowledge_gate_post: dict = field(default_factory=dict)
    basis_augment_manifest: dict = field(default_factory=dict)
    recovery_update_precision: str = "parameter"
    mask_recovery_updates: bool = False
    recovery_update_receipts: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Unit ranking — "which prune costs the least coherence capital?"
# ---------------------------------------------------------------------------


def rank_prunable_units(
    model: nn.Module,
    info: ModelInfo,
    context: RecoveryContext,
    *,
    units: tuple[str, ...] = ("head",),
    already_pruned: set[tuple] | None = None,
    already_rejected: set[tuple] | None = None,
    cal: list[torch.Tensor] | None = None,
    channel_power_cache: dict | None = None,
    moe_rates_cache: dict | None = None,
    moe_layers_cache: list | None = None,
    layer_mag_cache: dict | None = None,
    normalize_cross_axis: bool = True,
    verbose: bool = False,
) -> list[PrunableUnit]:
    """Rank prunable units by coherence-capital cost (ascending).

    v2 implements:
    - head ranker: Fiedler × O-proj slice norm / K_bar
    - channel ranker: E[h²] × ||W_down_col|| (requires cal batches)
    - [stubbed] expert ranker (MoE models)
    - [stubbed] mlp_mode ranker (down_proj SVD)

    When multiple axes are active, per-axis percentile normalization +
    per-param weighting makes costs commensurable (lowest normalized cost per
    param wins). See CONTINUOUS_CLR_V2_DESIGN.md "ordering problem" section.

    Parameters
    ----------
    units : axis types to rank ({"head", "channel", "expert", "mlp_mode"})
    already_pruned / already_rejected : (kind, layer, index) tuples to skip
    cal : calibration batches (required when "channel" in units)
    channel_power_cache : reuse prior channel power measurement (cheap but
        nonzero cost — rebase-every=50 is when this should be recomputed)
    normalize_cross_axis : if True, normalize cost within each axis to
        percentile rank ∈ [0, 1] before the global sort, then divide by
        param_count. Makes axes with different natural scales comparable.
        If False, use raw capital_cost (only sensible for single-axis runs).
    """
    already_pruned = already_pruned or set()
    already_rejected = already_rejected or set()
    skip = already_pruned | already_rejected

    axis_lists: dict[str, list[PrunableUnit]] = {}

    if "head" in units:
        axis_lists["head"] = _rank_heads(model, info, context, skip=skip)

    if "channel" in units:
        if cal is None:
            raise ValueError("rank_prunable_units: cal= required when 'channel' in units")
        axis_lists["channel"] = _rank_channels(
            model, info, cal, skip=skip, power_cache=channel_power_cache,
        )

    if "expert" in units:
        if moe_rates_cache is None or moe_layers_cache is None:
            raise ValueError("rank_prunable_units: moe_rates_cache + moe_layers_cache "
                             "required when 'expert' in units")
        axis_lists["expert"] = _rank_experts(
            model, info, moe_layers_cache, moe_rates_cache, skip=skip,
        )

    if "qk_pair" in units:
        axis_lists["qk_pair"] = _rank_qk_pairs(model, info, skip=skip)

    if "layer" in units:
        if layer_mag_cache is None:
            raise ValueError("rank_prunable_units: layer_mag_cache= required when 'layer' in units")
        axis_lists["layer"] = _rank_layers(model, info, skip=skip, layer_mag_cache=layer_mag_cache)

    # TODO v4: "mlp_mode" (SVD-based, requires rank-projection reapply machinery)

    # Merge with cross-axis normalization via round-robin interleaving.
    #
    # Earlier attempts at cross-axis normalization (percentile-rank
    # divided by param_count; z-score times log(param_count); etc.) all
    # introduced implicit axis bias because they force a single-scalar
    # cost function across axes whose raw costs measure coherence-capital
    # damage in incommensurable units, with different distribution shapes
    # and different population sizes. No principled choice of scalar
    # normalization is axis-invariant.
    #
    # Round-robin interleaving treats axes as peers: every axis is
    # guaranteed to see representation at every depth of the global
    # queue. Within each axis, native ranking (ascending raw capital
    # cost) is preserved. The outer continuous-CLR loop picks batches
    # from the top of this queue, so with n_axes active axes, each
    # batch of size K sees roughly K/n_axes candidates per axis.
    #
    # If later experiments show we want axis budgets different from
    # equal (e.g. "spend 40% on channels, 20% on layers"), we can add a
    # weighted-round-robin mode; equal is the v1 default because it's
    # the honest answer when we have no principled reason to prefer one
    # axis over another.
    sorted_per_axis: dict[str, list[PrunableUnit]] = {}
    for axis, candidates in axis_lists.items():
        if not candidates:
            continue
        s = sorted(candidates, key=lambda x: x.capital_cost)
        n = len(s)
        for rank_idx, u in enumerate(s):
            u.metadata["raw_cost"] = u.capital_cost
            u.metadata["pct_rank"] = (rank_idx + 1) / n
            u.metadata["axis"] = axis
        sorted_per_axis[axis] = s

    out: list[PrunableUnit] = []
    if normalize_cross_axis and len(sorted_per_axis) > 1:
        # Round-robin interleave
        axes = list(sorted_per_axis.keys())
        max_depth = max(len(v) for v in sorted_per_axis.values())
        for depth in range(max_depth):
            for axis in axes:
                axis_cands = sorted_per_axis[axis]
                if depth < len(axis_cands):
                    out.append(axis_cands[depth])
        # Reassign capital_cost to match the interleaved ordering so any
        # downstream sort-by-cost consumer gets a consistent view.
        for new_rank, u in enumerate(out):
            u.capital_cost = float(new_rank)
    else:
        # Single axis or normalize_cross_axis=False: native ordering only
        for axis in sorted_per_axis:
            out.extend(sorted_per_axis[axis])
        out.sort(key=lambda u: u.capital_cost)

    if verbose and out:
        kind_counts = {}
        for u in out[:20]:
            kind_counts[u.kind] = kind_counts.get(u.kind, 0) + 1
        print(f"  rank_prunable_units: {len(out)} candidates across "
              f"{list(axis_lists.keys())}, top-20 kind-dist: {kind_counts}, "
              f"cost range [{out[0].capital_cost:.3e}, {out[-1].capital_cost:.3e}]")

    return out


def _rank_heads(
    model: nn.Module,
    info: ModelInfo,
    context: RecoveryContext,
    *,
    skip: set[tuple],
) -> list[PrunableUnit]:
    """Rank attention heads by (Fiedler sensitivity × O-proj slice norm).

    Low Fiedler + low norm = already-dead or near-dead = cheap.
    High Fiedler = structural bridge = expensive.
    High norm = carrying signal = expensive.

    Returns one PrunableUnit per non-skipped live head.
    """
    out: list[PrunableUnit] = []
    layers = list(info.layer_list)

    for l_idx, layer in enumerate(layers):
        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue
        hd = info.get_head_dim(layer)
        n_h = info.get_num_heads(layer)
        W = o_proj.weight.data  # shape [d_model, n_heads * hd] after training

        for h in range(n_h):
            key = ("head", l_idx, h)
            if key in skip:
                continue

            # O-proj head slice: columns [h*hd:(h+1)*hd]
            s, e = h * hd, (h + 1) * hd
            if e > W.shape[1]:
                continue
            slice_norm = float(W[:, s:e].float().norm().item())

            # Near-zero norm => head already dead (maybe pruned earlier)
            if slice_norm < 1e-6:
                continue

            fiedler_sens = float(context.fiedler_per_head.get((l_idx, h), 0.0))

            # Capital cost: Fiedler (structural) × norm (magnitude)
            # Normalize by K_bar so different models are comparable
            cost = fiedler_sens * slice_norm / max(context.k_bar, 1e-6)

            # Persisted removal is exactly one O-proj column slice. Q/K/V are
            # deliberately left intact for GQA safety, so they must not be
            # charged to the compression ledger.
            d_model = W.shape[0]
            param_count = d_model * hd

            out.append(PrunableUnit(
                kind="head",
                layer=l_idx,
                index=h,
                param_count=param_count,
                capital_cost=cost,
                metadata={"norm": slice_norm, "fiedler": fiedler_sens},
            ))

    return out


# ---------------------------------------------------------------------------
# Channel ranker (MLP down_proj columns)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _measure_channel_stats(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    max_batches: int = 4,
    *,
    return_mean: bool = False,
) -> dict[tuple[int, int], float] | tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Measure E[h²] (and optionally E[h]) per (layer, channel) on cal tokens.

    Single hook pass; E[h] is needed for mean-compensated pruning (bias
    absorption into down_proj.bias, recovers ~90% of compound pruning damage
    vs zero-ablation; see channels.py::_structural_prune_mlp).
    """
    device = next(model.parameters()).device
    d_ff = info.d_ff

    h_sum_sq: dict[int, torch.Tensor] = {}
    h_sum: dict[int, torch.Tensor] = {}
    n_tokens: dict[int, int] = {}
    hooks = []
    layer_capture: dict[int, torch.Tensor] = {}

    for l_idx, layer in enumerate(info.layer_list):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None:
            continue

        h_sum_sq[l_idx] = torch.zeros(d_ff)
        if return_mean:
            h_sum[l_idx] = torch.zeros(d_ff)
        n_tokens[l_idx] = 0

        def make_hook(idx):
            def _hook(_mod, inp):
                h = inp[0] if isinstance(inp, tuple) else inp
                layer_capture[idx] = h.detach().float().cpu().reshape(-1, d_ff)
            return _hook

        hooks.append(down_proj.register_forward_pre_hook(make_hook(l_idx)))

    for batch in cal[:max_batches]:
        layer_capture.clear()
        model(input_ids=batch.to(device))
        for l_idx, h in layer_capture.items():
            h_sum_sq[l_idx] += (h ** 2).sum(dim=0)
            if return_mean:
                h_sum[l_idx] += h.sum(dim=0)
            n_tokens[l_idx] += h.shape[0]

    for handle in hooks:
        handle.remove()

    power_dict: dict[tuple[int, int], float] = {}
    for l_idx, hss in h_sum_sq.items():
        n = max(n_tokens[l_idx], 1)
        power = (hss / n).numpy()
        for c_idx, p in enumerate(power):
            power_dict[(l_idx, c_idx)] = float(p)

    if not return_mean:
        return power_dict

    mean_dict: dict[tuple[int, int], float] = {}
    for l_idx, hs in h_sum.items():
        n = max(n_tokens[l_idx], 1)
        mean = (hs / n).numpy()
        for c_idx, m in enumerate(mean):
            mean_dict[(l_idx, c_idx)] = float(m)

    return power_dict, mean_dict


def _measure_channel_power(
    model: nn.Module, info: ModelInfo, cal: list[torch.Tensor], max_batches: int = 4,
) -> dict[tuple[int, int], float]:
    """Backward-compat wrapper — E[h²] only."""
    return _measure_channel_stats(model, info, cal, max_batches, return_mean=False)


def _rank_channels(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    *,
    skip: set[tuple],
    power_cache: dict | None = None,
) -> list[PrunableUnit]:
    """Rank MLP channels by E[h²] × ||W_down_col||.

    Low E[h²] + small column norm = channel rarely activated, low residual
    contribution → cheap to prune. Validated at 2-16× less damage than
    eligibility across model families (see `2026-04-14-power-metric-universal.md`).

    power_cache: pass a dict to reuse prior measurement. If None, measured from scratch.
    """
    if power_cache is None:
        power_cache = _measure_channel_power(model, info, cal)

    out: list[PrunableUnit] = []
    layers = list(info.layer_list)
    d_model = info.d_model

    for (l_idx, c_idx), power in power_cache.items():
        key = ("channel", l_idx, c_idx)
        if key in skip:
            continue

        layer = layers[l_idx]
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None:
            continue

        col = down_proj.weight.data[:, c_idx].float()
        col_norm = float(col.norm().item())
        if col_norm < 1e-6:
            continue  # already-pruned channel

        cost = power * col_norm

        # Params removed: one row in gate_proj + one row in up_proj + one col in down_proj
        # Approx: 3 * d_model (each is d_model * 1 slice)
        param_count = 3 * d_model

        out.append(PrunableUnit(
            kind="channel",
            layer=l_idx,
            index=c_idx,
            param_count=param_count,
            capital_cost=cost,
            metadata={"power": power, "col_norm": col_norm},
        ))

    return out


# ---------------------------------------------------------------------------
# Expert ranker (MoE whole-expert pruning)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _measure_selection_rates_for_clr(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
) -> dict:
    """Thin wrapper around moe.measure_selection_rates for continuous-CLR.

    Returns {layer_idx: np.array[n_exp]} of per-expert selection rates,
    normalized so uniform routing → 1.0. Lower rate = less-used expert.
    Also returns the moe_layers list for downstream pruning ops.

    Empty dict if no MoE layers.
    """
    try:
        from clr_optimize.moe import (
            find_fused_moe_layers as _find_moe,
            measure_selection_rates as _measure,
        )
    except Exception:
        return {}, []

    moe_layers = _find_moe(info)
    if not moe_layers:
        return {}, []

    device = next(model.parameters()).device
    rates = _measure(model, info, cal, device, moe_layers)
    return rates, moe_layers


def _rank_experts(
    model: nn.Module,
    info: ModelInfo,
    moe_layers: list,
    rates: dict,
    *,
    skip: set[tuple],
) -> list[PrunableUnit]:
    """Rank MoE experts by selection-rate-weighted expert norm.

    Low-rate experts are rarely selected by the router, so pruning them costs
    little capital. Validated by moe.py's sequential pipeline: 20% expert
    prune = Δ +0.04 on OLMoE, 5× less damage than channel-only per param.
    """
    out: list[PrunableUnit] = []
    for l_idx, _hh, experts, _router, n_exp, d_ff in moe_layers:
        rate_arr = rates.get(l_idx)
        if rate_arr is None:
            continue
        gup = experts.gate_up_proj.data  # [n_exp, 2*d_ff, d_model]
        dpn = experts.down_proj.data     # [n_exp, d_model, d_ff]
        d_model = gup.shape[-1]

        for e in range(n_exp):
            key = ("expert", l_idx, e)
            if key in skip:
                continue
            rate = float(rate_arr[e])
            # Norm of the whole expert (gate_up + down)
            norm_gup = float(gup[e].float().norm().item())
            norm_dpn = float(dpn[e].float().norm().item())
            total_norm = (norm_gup ** 2 + norm_dpn ** 2) ** 0.5
            if total_norm < 1e-6:
                continue  # already-pruned expert

            # Normalized rate is non-negative and has mean one. Multiplication
            # keeps under-used experts cheap and makes over-used experts
            # expensive. The former (1-rate) sign put over-used experts first
            # in an ascending queue.
            cost = rate * total_norm

            # Expert-level param count: gate_up (2*d_ff*d_model) + down (d_model*d_ff)
            param_count = 2 * d_ff * d_model + d_model * d_ff

            out.append(PrunableUnit(
                kind="expert",
                layer=l_idx,
                index=e,
                param_count=param_count,
                capital_cost=cost,
                metadata={"rate": rate, "norm": total_norm},
            ))
    return out


# ---------------------------------------------------------------------------
# QK pair ranker (RoPE-safe pair pruning on Q-projection only)
# ---------------------------------------------------------------------------


def _rank_qk_pairs(
    model: nn.Module,
    info: ModelInfo,
    *,
    skip: set[tuple],
) -> list[PrunableUnit]:
    """Rank Q-projection RoPE pairs by column-norm product.

    RoPE's gauge group is SO(2)^(d_h/2) — rotation within paired columns
    (2i, 2i+1). Pruning a full pair (not a single column) preserves the
    rotational structure. Low pair-norm = pair rarely contributes to
    attention scores.

    v2 limitation: Q-projection only (not K-projection). K is shared across
    GQA groups and pruning K columns is more delicate. Q-only still gives
    5-15% attention compression safely.

    Pair index encoding: index = head * (hd/2) + pair_within_head
    """
    out: list[PrunableUnit] = []
    layers = list(info.layer_list)

    for l_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is None:
            continue
        q_proj = getattr(attn, "q_proj", None)
        if q_proj is None:
            continue

        hd = info.get_head_dim(layer)
        n_h = info.get_num_heads(layer)
        if hd % 2 != 0:
            continue  # RoPE requires even head_dim

        W_q = q_proj.weight.data  # [n_heads*hd, d_model] — rows per head
        d_model = W_q.shape[1]
        pairs_per_head = hd // 2

        for h in range(n_h):
            base = h * hd
            for pi in range(pairs_per_head):
                key = ("qk_pair", l_idx, h * pairs_per_head + pi)
                if key in skip:
                    continue
                # Pair rows in Q: (2*pi, 2*pi+1) offset within head
                r0 = base + 2 * pi
                r1 = base + 2 * pi + 1
                if r1 >= W_q.shape[0]:
                    continue
                # Norm of the pair's 2 rows in Q-proj
                pair_rows = W_q[r0:r1 + 1, :].float()
                pair_norm = float(pair_rows.norm().item())
                if pair_norm < 1e-6:
                    continue  # already pruned

                # Params removed: 2 * d_model (just Q; K left alone for GQA safety)
                param_count = 2 * d_model

                out.append(PrunableUnit(
                    kind="qk_pair",
                    layer=l_idx,
                    index=h * pairs_per_head + pi,
                    param_count=param_count,
                    capital_cost=pair_norm,  # Low-norm pairs = cheap to prune
                    metadata={"head": h, "pair": pi, "norm": pair_norm},
                ))
    return out


# ---------------------------------------------------------------------------
# Layer ranker (whole-layer residual-stream identity collapse)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _measure_layer_contributions(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    max_batches: int = 2,
) -> dict[int, float]:
    """Mean ||Δr||_2 per decoder layer on cal tokens.

    Hooks each layer's forward to capture Δr = residual_after - residual_before
    per token, returns the mean magnitude per layer. This is the layer-level
    analog of channel power: layers with small Δr contribute little to the
    residual stream, so they're cheap to ablate.

    Maps to the paradigm's joint-layer d_eff measurement (fiber_bundle
    paper): if d_eff across layers is much less than n_layers, many layers
    should have small ||Δr|| relative to the strong ones, and the gate will
    accept their ablation.
    """
    device = next(model.parameters()).device
    layers = list(info.layer_list)
    captures: dict[int, float] = {}
    counts: dict[int, int] = {}

    def make_hook(l_idx):
        def _hook(_mod, inputs, output):
            x_in = inputs[0] if isinstance(inputs, tuple) else inputs
            x_out = output[0] if isinstance(output, tuple) else output
            delta = (x_out - x_in).detach().float()
            mag = float(delta.norm(dim=-1).mean().item())
            n = int(delta.numel() // delta.shape[-1])
            # running mean
            prev_n = counts.get(l_idx, 0)
            prev_m = captures.get(l_idx, 0.0)
            captures[l_idx] = (prev_m * prev_n + mag * n) / (prev_n + n)
            counts[l_idx] = prev_n + n
        return _hook

    hooks = [l.register_forward_hook(make_hook(i)) for i, l in enumerate(layers)]
    for batch in cal[:max_batches]:
        model(input_ids=batch.to(device))
    for h in hooks:
        h.remove()

    return captures


def _rank_layers(
    model: nn.Module,
    info: ModelInfo,
    *,
    skip: set[tuple],
    layer_mag_cache: dict[int, float],
) -> list[PrunableUnit]:
    """Rank decoder layers by residual-stream contribution magnitude.

    Lower ||Δr|| = layer contributes less signal to the residual = cheaper
    to collapse to residual-stream identity. The gate handles the quality
    check; the ranker just orders candidates by "how dispensable does the
    forward-pass say this layer looks."

    Only emits one PrunableUnit per non-pruned layer (unit.index = 0 is a
    convention since there's only one kind of whole-layer ablation).
    """
    out: list[PrunableUnit] = []
    layers = list(info.layer_list)

    for l_idx, layer in enumerate(layers):
        key = ("layer", l_idx, 0)
        if key in skip:
            continue

        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        mlp = getattr(layer, "mlp", None)
        if attn is None or mlp is None:
            continue

        o_proj = info.get_o_proj(layer)
        down_proj = getattr(mlp, "down_proj", None)
        if o_proj is None or down_proj is None:
            continue

        # Skip already-ablated layers (both writes zeroed)
        o_norm = float(o_proj.weight.data.abs().max().item())
        d_norm = float(down_proj.weight.data.abs().max().item())
        if o_norm < 1e-6 and d_norm < 1e-6:
            continue

        mag = layer_mag_cache.get(l_idx, 0.0)
        if mag < 1e-6:
            # Forward pass gave zero — either already dead or numerically tiny
            continue

        # Param count: both full write-back projections of this layer
        # (o_proj column count × d_model + down_proj column count × d_model)
        param_count = int(o_proj.weight.numel() + down_proj.weight.numel())

        out.append(PrunableUnit(
            kind="layer",
            layer=l_idx,
            index=0,
            param_count=param_count,
            capital_cost=mag,
            metadata={"mag": mag},
        ))

    # Ascending: smallest Δr first (cheapest to ablate)
    out.sort(key=lambda u: u.capital_cost)
    return out


# ---------------------------------------------------------------------------
# Pruning + snapshot / restore (dispatcher + per-kind implementations)
# ---------------------------------------------------------------------------


def _prune_unit(
    model: nn.Module, info: ModelInfo, unit: PrunableUnit,
    *, prune_op: str = "zero", channel_mean_cache: dict | None = None,
) -> dict:
    """Prune one unit in-place; return snapshot dict for rollback.

    prune_op="zero": ablate the unit (current default, all axes).
    prune_op="mean_replace": for channel axis, additionally absorb the unit's
        mean contribution into down_proj.bias (recovers first-order statistics
        that downstream layers are equilibrated against). Other axes fall back
        to zero — see CLR_DYNAMICS_ON_MODELS.md for head-axis bias-absorption
        design that's v2-deferred.
    """
    if unit.kind == "head":
        return _prune_head(model, info, unit)
    if unit.kind == "channel":
        mean_act = None
        if prune_op == "mean_replace" and channel_mean_cache is not None:
            mean_act = channel_mean_cache.get((unit.layer, unit.index))
        return _prune_channel(model, info, unit, mean_activation=mean_act)
    if unit.kind == "expert":
        return _prune_expert(model, info, unit)
    if unit.kind == "qk_pair":
        return _prune_qk_pair(model, info, unit)
    if unit.kind == "layer":
        return _prune_layer(model, info, unit)
    raise NotImplementedError(f"prune_unit: kind={unit.kind} not yet supported")


def _restore_unit(model: nn.Module, info: ModelInfo, unit: PrunableUnit, snap: dict) -> None:
    """Restore a previously pruned unit from snapshot."""
    if unit.kind == "head":
        return _restore_head(model, info, unit, snap)
    if unit.kind == "channel":
        return _restore_channel(model, info, unit, snap)
    if unit.kind == "expert":
        return _restore_expert(model, info, unit, snap)
    if unit.kind == "qk_pair":
        return _restore_qk_pair(model, info, unit, snap)
    if unit.kind == "layer":
        return _restore_layer(model, info, unit, snap)
    raise NotImplementedError(f"restore_unit: kind={unit.kind} not yet supported")


def _prune_head(model: nn.Module, info: ModelInfo, unit: PrunableUnit) -> dict:
    """Zero the head's o_proj column slice.

    This ablates the head's contribution to the residual stream exactly,
    regardless of what Q/K/V compute. Q/K/V weights are left untouched so
    we don't disturb shared GQA KV heads.
    """
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    o_proj = info.get_o_proj(layer)
    hd = info.get_head_dim(layer)
    h = unit.index
    s, e = h * hd, (h + 1) * hd

    W = o_proj.weight.data
    snap = W[:, s:e].detach().clone().cpu()

    with torch.no_grad():
        W[:, s:e] = 0.0

    return {"kind": "head", "layer": unit.layer, "index": unit.index, "o_slice": snap}


def _restore_head(model: nn.Module, info: ModelInfo, unit: PrunableUnit, snap: dict) -> None:
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    o_proj = info.get_o_proj(layer)
    hd = info.get_head_dim(layer)
    h = unit.index
    s, e = h * hd, (h + 1) * hd

    with torch.no_grad():
        o_proj.weight.data[:, s:e] = snap["o_slice"].to(o_proj.weight.device).to(o_proj.weight.dtype)


def _prune_channel(
    model: nn.Module, info: ModelInfo, unit: PrunableUnit,
    *, mean_activation: float | None = None,
) -> dict:
    """Zero gate_proj row + up_proj row + down_proj column for this MLP channel.

    If mean_activation is provided, ALSO absorb mean_act × W_down[:, c] into
    down_proj.bias so downstream layers keep their equilibrium first moment.
    Matches `channels.py::_structural_prune_mlp` mechanism. Bias is
    requires_grad=False so micro-CLR cannot drift it.
    """
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    mlp = layer.mlp
    c = unit.index

    snap = {
        "kind": "channel",
        "layer": unit.layer,
        "index": c,
        "gate_row": mlp.gate_proj.weight.data[c, :].detach().clone().cpu(),
        "up_row": mlp.up_proj.weight.data[c, :].detach().clone().cpu(),
        "down_col": mlp.down_proj.weight.data[:, c].detach().clone().cpu(),
        "bias_delta": None,           # filled if mean_replace absorbs
        "bias_was_none": False,       # True if we created the bias parameter
        "bias_before": (
            None
            if mlp.down_proj.bias is None
            else mlp.down_proj.bias.data.detach().clone().cpu()
        ),
        "bias_after": None,
    }

    with torch.no_grad():
        if mean_activation is not None and mean_activation != 0.0:
            down_proj = mlp.down_proj
            dtype = down_proj.weight.dtype
            dev = down_proj.weight.device
            bias_delta = (snap["down_col"].float() * float(mean_activation)).to(dev).to(dtype)
            if down_proj.bias is None:
                down_proj.bias = nn.Parameter(bias_delta.clone(), requires_grad=False)
                snap["bias_was_none"] = True
            else:
                down_proj.bias.data.add_(bias_delta)
            snap["bias_delta"] = bias_delta.detach().clone().cpu()
            snap["bias_after"] = (
                down_proj.bias.data.detach().clone().cpu()
            )

        mlp.gate_proj.weight.data[c, :] = 0.0
        mlp.up_proj.weight.data[c, :] = 0.0
        mlp.down_proj.weight.data[:, c] = 0.0

    return snap


def _restore_channel(model: nn.Module, info: ModelInfo, unit: PrunableUnit, snap: dict) -> None:
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    mlp = layer.mlp
    c = unit.index

    with torch.no_grad():
        dtype = mlp.gate_proj.weight.dtype
        dev = mlp.gate_proj.weight.device
        mlp.gate_proj.weight.data[c, :] = snap["gate_row"].to(dev).to(dtype)
        mlp.up_proj.weight.data[c, :] = snap["up_row"].to(dev).to(dtype)
        mlp.down_proj.weight.data[:, c] = snap["down_col"].to(dev).to(dtype)

        if snap.get("bias_delta") is not None:
            if snap.get("bias_was_none"):
                mlp.down_proj.bias = None
            elif mlp.down_proj.bias is not None:
                # Subtracting a rounded delta is not the inverse of adding it.
                mlp.down_proj.bias.data.copy_(snap["bias_before"].to(
                    device=mlp.down_proj.bias.device, dtype=mlp.down_proj.bias.dtype))


def _prune_expert(model: nn.Module, info: ModelInfo, unit: PrunableUnit) -> dict:
    """Zero whole MoE expert: gate_up_proj[e] + down_proj[e].

    Router selection rate will naturally drop for a zeroed expert because its
    contribution to the residual stream becomes zero — router's softmax still
    assigns some probability mass but the output is null.
    """
    layers = list(info.layer_list)
    layer = layers[unit.layer]

    # Find experts module via the moe component helper
    from clr_optimize.moe import _get_moe_components
    comp = _get_moe_components(layer)
    if comp is None:
        raise ValueError(f"Layer {unit.layer} has no MoE experts")
    experts, _router, _hook_holder = comp
    e = unit.index

    snap = {
        "kind": "expert",
        "layer": unit.layer,
        "index": e,
        "gate_up": experts.gate_up_proj.data[e].detach().clone().cpu(),
        "down": experts.down_proj.data[e].detach().clone().cpu(),
    }

    with torch.no_grad():
        experts.gate_up_proj.data[e].zero_()
        experts.down_proj.data[e].zero_()

    return snap


def _restore_expert(model: nn.Module, info: ModelInfo, unit: PrunableUnit, snap: dict) -> None:
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    from clr_optimize.moe import _get_moe_components
    comp = _get_moe_components(layer)
    if comp is None:
        return
    experts, _, _ = comp
    e = unit.index
    with torch.no_grad():
        dtype = experts.gate_up_proj.dtype
        dev = experts.gate_up_proj.device
        experts.gate_up_proj.data[e] = snap["gate_up"].to(dev).to(dtype)
        experts.down_proj.data[e] = snap["down"].to(dev).to(dtype)


def _prune_qk_pair(model: nn.Module, info: ModelInfo, unit: PrunableUnit) -> dict:
    """Zero Q-projection rows for one RoPE pair (h, pi).

    pair_idx encoding: unit.index = head * (hd/2) + pair_within_head.
    Pair rows in Q-proj: (head*hd + 2*pi, head*hd + 2*pi + 1). K-projection
    is left alone for GQA safety (shared across multiple Q heads).
    """
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
    q_proj = attn.q_proj
    hd = info.get_head_dim(layer)
    pairs_per_head = hd // 2

    h = unit.index // pairs_per_head
    pi = unit.index % pairs_per_head
    r0 = h * hd + 2 * pi
    r1 = r0 + 1

    W_q = q_proj.weight.data
    snap = {
        "kind": "qk_pair",
        "layer": unit.layer,
        "index": unit.index,
        "q_rows": W_q[r0:r1 + 1, :].detach().clone().cpu(),
    }

    with torch.no_grad():
        W_q[r0:r1 + 1, :] = 0.0

    return snap


def _restore_qk_pair(model: nn.Module, info: ModelInfo, unit: PrunableUnit, snap: dict) -> None:
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
    q_proj = attn.q_proj
    hd = info.get_head_dim(layer)
    pairs_per_head = hd // 2

    h = unit.index // pairs_per_head
    pi = unit.index % pairs_per_head
    r0 = h * hd + 2 * pi
    r1 = r0 + 1

    with torch.no_grad():
        dtype = q_proj.weight.dtype
        dev = q_proj.weight.device
        q_proj.weight.data[r0:r1 + 1, :] = snap["q_rows"].to(dev).to(dtype)


def _prune_layer(model: nn.Module, info: ModelInfo, unit: PrunableUnit) -> dict:
    """Zero o_proj.weight and mlp.down_proj.weight → layer becomes residual identity.

    x = x + attn(ln(x)) @ W_o + mlp(ln(x)) @ W_down
    with W_o=0 and W_down=0, the layer's net contribution is zero regardless of
    what attn and mlp produce internally. x_out = x_in. The layer has
    effectively been removed from the residual path.

    Compute cost stays (layer still runs its matmuls) unless a compaction step
    physically removes the layer; that's an export-time concern, not a
    recovery-time one.
    """
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    o_proj = info.get_o_proj(layer)
    down_proj = layer.mlp.down_proj

    snap = {
        "kind": "layer",
        "layer": unit.layer,
        "index": 0,
        "o_weight": o_proj.weight.data.detach().clone().cpu(),
        "down_weight": down_proj.weight.data.detach().clone().cpu(),
    }

    with torch.no_grad():
        o_proj.weight.data.zero_()
        down_proj.weight.data.zero_()

    return snap


def _restore_layer(model: nn.Module, info: ModelInfo, unit: PrunableUnit, snap: dict) -> None:
    layers = list(info.layer_list)
    layer = layers[unit.layer]
    o_proj = info.get_o_proj(layer)
    down_proj = layer.mlp.down_proj

    with torch.no_grad():
        o_proj.weight.data.copy_(snap["o_weight"].to(o_proj.weight.device).to(o_proj.weight.dtype))
        down_proj.weight.data.copy_(snap["down_weight"].to(down_proj.weight.device).to(down_proj.weight.dtype))


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


@_preserve_model_execution_state
def continuous_clr_compress(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    ev: list[torch.Tensor],
    baseline: float,
    *,
    target_param_count: int | None = None,
    max_iterations: int = 100_000,           # effectively unbounded — real stop is the physical ceiling
    wall_clock_timeout_sec: float | None = None,  # cloud cost safeguard (None = no timeout)
    prune_units: tuple[str, ...] = ("head",),
    micro_cycle_steps: int = 10,
    micro_cycle_eta: float = 3e-6,
    rebase_every: int = 50,
    min_iphase_drop_from_baseline: float = -0.015,
    max_consecutive_rejections: int = 10,    # bumped from 5 — let the gate explore more before declaring ceiling
    gate_ce_overrun: float = 0.20,
    recovery_targets: list[str] | None = None,
    max_batch_size: int = 8,
    micro_eval_batches: int = 2,
    prune_op: Literal["zero", "mean_replace"] = "zero",
    recovery_band_size: int | None = None,       # rotating-bands: K layers per recovery call (None = whole model)
    recovery_optimizer: Literal["adam", "sgd_momentum"] = "adam",
    recovery_update_precision: Literal["parameter", "fp32_master"] = "parameter",
    mask_recovery_updates: bool = False,
    record_recovery_updates: bool = False,
    seed: int = 42,
    protective_cache: dict | None = None,
    protective_lambda: float = 0.0,
    protective_micro_batch: int = 2,
    protective_basis_rank: int = 0,
    protective_basis_batches: int = 2,
    protective_basis_sequences: list[torch.Tensor] | None = None,
    knowledge_gate_batches: list[dict[str, torch.Tensor]] | None = None,
    knowledge_gate_baseline: dict | None = None,
    knowledge_gate_max_nll_increase: float = 0.0,
    knowledge_gate_max_margin_drop: float = 0.0,
    knowledge_gate_check_every: int = 10,
    verbose: bool = True,
) -> ContinuousCLRResult:
    """Interleaved prune + micro-CLR compression loop.

    Main loop per CONTINUOUS_CLR_COMPRESSION.md:
      1. Rank prunable units by coherence-capital cost
      2. Prune lowest-cost candidate
      3. Micro-CLR re-equilibration (short recovery)
      4. Check legality — if gate fired or CE overran, restore & mark rejected
      5. Periodic rebase of Fiedler + bases
      6. Stop when target reached OR N consecutive gate rejections

    Parameters
    ----------
    target_param_count : stop once we reach this many params. If None, keep
                         going until gate rejects.
    max_iterations : safety cap on outer loop iterations.
    prune_units : which unit kinds to consider ("head", "channel", ...).
    micro_cycle_steps : steps per micro-CLR recovery (much shorter than
                        sequential-recovery steps_per_cycle=140).
    micro_cycle_eta : LR for micro-CLR. Smaller than sequential because
                      we're nudging inside the manifold, not recovering
                      from accumulated damage.
    rebase_every : refresh Fiedler + Casimir every N accepted prunes.
    min_iphase_drop_from_baseline : tighter than sequential (-0.03) because
                                     each step is smaller.
    max_consecutive_rejections : after this many gate rejections in a row,
                                  declare physical ceiling reached.
    gate_ce_overrun : reject unit if post-micro-CLR CE is this much above baseline.
    recovery_targets : weight patterns to update (default: o_proj + q_proj).
    recovery_update_precision : opt-in FP32 parameter accumulation. Automatically
        enables explicit pruning masks; masters remain local to each micro-cycle.
    mask_recovery_updates : explicit gradient/moment/publication masks also for
        the legacy parameter-precision control. CPU mask inventory costs one byte
        per full target parameter; active-band masks are copied to the model device.
    record_recovery_updates : retain per-micro-cycle attempted-update diagnostics,
        inner and outer acceptance status. Adds storage and synchronization cost.

    Each tentative prune/repair batch also retains one active-band CPU parameter
    snapshot until outer acceptance, so an outer rejection cannot leak repair edits.
    """
    t0 = time.time()
    device = next(model.parameters()).device

    if not cal or not ev:
        raise ValueError("calibration and evaluation batches must be non-empty")
    if max_iterations <= 0 or micro_cycle_steps <= 0:
        raise ValueError(
            "max_iterations and micro_cycle_steps must both be positive"
        )
    if micro_cycle_eta <= 0.0:
        raise ValueError("micro_cycle_eta must be positive")
    if rebase_every <= 0 or max_consecutive_rejections <= 0:
        raise ValueError(
            "rebase_every and max_consecutive_rejections must be positive"
        )
    if max_batch_size <= 0 or micro_eval_batches < 0:
        raise ValueError(
            "max_batch_size must be positive and micro_eval_batches "
            "must be non-negative"
        )
    if gate_ce_overrun < 0.0:
        raise ValueError("gate_ce_overrun must be non-negative")
    if recovery_band_size is not None and recovery_band_size <= 0:
        raise ValueError("recovery_band_size must be positive when provided")
    if recovery_optimizer not in {"adam", "sgd_momentum"}:
        raise ValueError(
            f"unsupported recovery optimizer {recovery_optimizer!r}"
        )
    if recovery_update_precision not in {"parameter", "fp32_master"}:
        raise ValueError("unsupported recovery update precision")
    if type(mask_recovery_updates) is not bool or type(record_recovery_updates) is not bool:
        raise TypeError("recovery mask/record options must be booleans")
    explicit_masks = mask_recovery_updates or recovery_update_precision == "fp32_master"
    if prune_op not in {"zero", "mean_replace"}:
        raise ValueError(f"unsupported prune operation {prune_op!r}")
    allowed_units = {"head", "qk_pair", "channel", "expert", "layer"}
    unknown_units = set(prune_units) - allowed_units
    if not prune_units or unknown_units:
        raise ValueError(
            "prune_units must be a non-empty subset of "
            f"{sorted(allowed_units)}; got {list(prune_units)!r}"
        )
    if protective_lambda < 0.0 or protective_basis_rank < 0:
        raise ValueError(
            "protective_lambda and protective_basis_rank must be non-negative"
        )
    if protective_lambda > 0.0 and protective_cache is None:
        raise ValueError(
            "protective_lambda > 0 requires a protective_cache"
        )
    if (
        protective_basis_rank > 0
        and protective_cache is None
        and not protective_basis_sequences
    ):
        raise ValueError(
            "protective_basis_rank requires repair-visible basis sequences "
            "or a protective_cache"
        )
    if protective_micro_batch <= 0 or protective_basis_batches <= 0:
        raise ValueError(
            "protective micro-batch and basis-batch counts must be positive"
        )
    if knowledge_gate_check_every <= 0:
        raise ValueError("knowledge_gate_check_every must be positive")
    if (
        knowledge_gate_max_nll_increase < 0.0
        or knowledge_gate_max_margin_drop < 0.0
    ):
        raise ValueError("knowledge-gate tolerances must be non-negative")
    if knowledge_gate_baseline is not None and not knowledge_gate_batches:
        raise ValueError(
            "knowledge_gate_baseline requires knowledge_gate_batches"
        )
    unsupported_factored = sorted(
        {
            type(module).__name__
            for module in model.modules()
            if type(module).__name__ in {
                "ClusterSharedLinear",
                "ClusterSharedLinearO",
                "BilinearFactoredMLP",
                "FactoredLinear",
            }
        }
    )
    if unsupported_factored:
        raise ValueError(
            "continuous CLR does not yet support persistent pruning/accounting "
            "on factored modules "
            f"{unsupported_factored}; use sequential Shannon recovery"
        )

    target_patterns = recovery_targets or ["o_proj.weight", "q_proj.weight"]
    all_recovery_targets = _recovery_params(model, target_patterns)
    if not all_recovery_targets:
        raise ValueError("no matching 2-D continuous recovery targets")
    if recovery_update_precision == "fp32_master" and any(
            p.dtype not in (torch.float16, torch.bfloat16, torch.float32) for _, p in all_recovery_targets):
        raise ValueError("FP32 master mode requires FP16, BF16, or FP32 targets")

    # ---- Setup ----
    if verbose:
        print("continuous_clr_compress: setup")
    if protective_basis_rank > 0:
        from clr_optimize.shannon_recovery import protective_cache_basis_ids
        basis_augment_ids, basis_augment_manifest = (
            select_stratified_augment_ids(
                {
                    "knowledge_sentinel": list(
                        protective_basis_sequences or []
                    ),
                    "protective_cache": (
                        protective_cache_basis_ids(protective_cache)
                        if protective_cache is not None else []
                    ),
                },
                n_batches=protective_basis_batches,
            )
        )
    else:
        basis_augment_ids = None
        basis_augment_manifest = {}
    context = build_recovery_context(
        model,
        info,
        cal,
        seed=seed,
        basis_augment_ids=basis_augment_ids,
        basis_augment_manifest=basis_augment_manifest,
        casimir_tail_k=protective_basis_rank,
        n_batches_basis_augment=protective_basis_batches,
        verbose=verbose,
    )
    knowledge_gate_reference: dict = {}
    if knowledge_gate_batches:
        from clr_optimize.shannon_calibration import evaluate_knowledge_gate
        knowledge_gate_current = evaluate_knowledge_gate(
            model,
            knowledge_gate_batches,
        )
        knowledge_gate_reference = dict(
            knowledge_gate_baseline
            if knowledge_gate_baseline is not None
            else knowledge_gate_current
        )
        for provenance_key in ("batch_sha256", "answer_tokens"):
            if (
                knowledge_gate_reference.get(provenance_key)
                != knowledge_gate_current.get(provenance_key)
            ):
                raise ValueError(
                    "knowledge-gate baseline does not match current held-out "
                    f"batches ({provenance_key})"
                )
    pre_loss = float(_canonical_eval_loss(model, ev, device))
    ev_inner = (
        ev
        if micro_eval_batches == 0
        else ev[:micro_eval_batches]
    )
    inner_baseline = float(
        _canonical_eval_loss(model, ev_inner, device)
    )
    initial_params = _count_active_params(model, info)
    current_params = initial_params

    # Channel power cache (only needed if channel axis active)
    channel_power_cache: dict | None = None
    channel_mean_cache: dict | None = None
    if "channel" in prune_units:
        if prune_op == "mean_replace":
            if verbose:
                print("  pre-computing channel E[h²] + E[h] (mean_replace enabled)")
            channel_power_cache, channel_mean_cache = _measure_channel_stats(
                model, info, cal, return_mean=True,
            )
        else:
            if verbose:
                print("  pre-computing channel power E[h²] (cached, refreshed on rebase)")
            channel_power_cache = _measure_channel_power(model, info, cal)

    # MoE selection-rates cache (only needed if expert axis active)
    moe_rates_cache: dict | None = None
    moe_layers_cache: list | None = None
    if "expert" in prune_units:
        if verbose:
            print("  pre-computing MoE selection rates (cached, refreshed on rebase)")
        moe_rates_cache, moe_layers_cache = _measure_selection_rates_for_clr(
            model, info, cal,
        )
        if not moe_layers_cache:
            if verbose:
                print("  WARN: no MoE layers detected — expert axis will be empty")

    # Layer contribution cache (only needed if layer axis active)
    layer_mag_cache: dict | None = None
    if "layer" in prune_units:
        if verbose:
            print("  pre-computing per-layer ||Δr|| (cached, refreshed on rebase)")
        layer_mag_cache = _measure_layer_contributions(model, info, cal)

    if verbose:
        print(f"  baseline_ce={baseline:.4f}  pre_ce={pre_loss:.4f}  "
              f"gap={pre_loss - baseline:+.4f}")
        print(f"  initial active params: {initial_params/1e9:.3f}B")
        if target_param_count is not None:
            pct = 100.0 * target_param_count / initial_params
            print(f"  target: {target_param_count/1e9:.3f}B ({pct:.1f}% of initial)")
        print(f"  micro_cycle: {micro_cycle_steps} steps @ eta={micro_cycle_eta:.1e}")

    # ---- Main loop ----
    pruned: list[PrunableUnit] = []
    pruned_keys: set[tuple] = set()
    rejected_keys: set[tuple] = set()
    consecutive_rejections = 0
    total_rollbacks = 0
    total_knowledge_rollbacks = 0
    ce_traj = [pre_loss]
    stopped = "max_iterations reached"
    iteration = -1
    recovery_update_receipts = []

    # Adaptive batching: start at max, halve on failure, grow on success.
    # Each iteration prunes a batch of N candidates and runs ONE shared micro-CLR.
    # Accept all or restore all based on collective gate/CE check. Single-unit
    # path preserved (when batch_size=1 rejects → unit goes into rejected_keys).
    batch_size = max_batch_size
    rebase_milestone = rebase_every  # next total-pruned count that triggers rebase

    for iteration in range(max_iterations):
        # Stopping criteria — primary signals are physical (gate ceiling,
        # target reached, or candidate exhaustion). max_iterations is a
        # safety backstop only; wall_clock_timeout is the cloud-cost fuse.
        if target_param_count is not None and current_params <= target_param_count:
            stopped = "target param count reached"
            break
        if consecutive_rejections >= max_consecutive_rejections:
            stopped = (f"{max_consecutive_rejections} consecutive gate rejections "
                       f"— physical compression ceiling for this damage profile")
            break
        if wall_clock_timeout_sec is not None:
            elapsed_so_far = time.time() - t0
            if elapsed_so_far > wall_clock_timeout_sec:
                stopped = (f"wall-clock timeout ({wall_clock_timeout_sec:.0f}s) — "
                           f"ran for {elapsed_so_far:.0f}s; {len(pruned)} units pruned")
                break

        # Rank + pick top-batch_size lowest-cost candidates
        candidates = rank_prunable_units(
            model, info, context,
            units=prune_units,
            already_pruned=pruned_keys,
            already_rejected=rejected_keys,
            cal=cal,
            channel_power_cache=channel_power_cache,
            moe_rates_cache=moe_rates_cache,
            moe_layers_cache=moe_layers_cache,
            layer_mag_cache=layer_mag_cache,
            verbose=False,
        )
        if not candidates:
            stopped = "no candidates remain"
            break

        # Band-sync: when rotating-bands recovery is active, restrict this
        # iteration's prune candidates to the same band shannon_recovery will
        # update. Keeps prune-and-recovery spatially aligned: a prune in
        # layer L gets recovery on layer L. Without this filter, a prune on
        # layer 15 with recovery band [6, 11] leaves layer 15 unrepaired
        # until rotation eventually reaches it — by which point cumulative
        # cross-band damage pushes CE over the gate threshold.
        #
        # The band index we read here is the band shannon_recovery will USE
        # (before it advances the counter for next iteration). Matches
        # _select_band_params arithmetic in shannon_recovery.
        if recovery_band_size is not None and recovery_band_size > 0:
            band_idx = context.current_band_idx
            n_bands = max(1, (info.n_layers + recovery_band_size - 1) // recovery_band_size)
            band_lo = (band_idx % n_bands) * recovery_band_size
            band_hi = min(band_lo + recovery_band_size, info.n_layers)
            candidates_before = len(candidates)
            candidates = [u for u in candidates if band_lo <= u.layer < band_hi]
            if verbose and iteration < 5:
                print(f"  iter {iteration}: band [{band_lo}, {band_hi}) — "
                      f"filtered {candidates_before} → {len(candidates)} candidates")
            if not candidates:
                # No candidates in current band — advance band counter and
                # try next iteration. This can happen if a band's layers
                # are already exhausted (e.g., fully pruned or gate-rejected).
                context.current_band_idx = (band_idx + 1) % n_bands
                if verbose and iteration < 20:
                    print(f"  iter {iteration}: band [{band_lo}, {band_hi}) empty, "
                          f"advancing to band {context.current_band_idx}")
                continue

        batch = candidates[:batch_size]
        actual_batch_size = len(batch)
        transaction_units = [*pruned, *batch]
        # Resolve every mask destination before any tentative pruning occurs.
        update_masks = (build_recovery_keep_masks(model, info, transaction_units, all_recovery_targets)
                        if explicit_masks else None)
        outer_targets = all_recovery_targets
        if recovery_band_size is not None:
            outer_targets, _ = _select_band_params(
                all_recovery_targets, context.current_band_idx, recovery_band_size, info.n_layers)
        if not outer_targets:
            raise ValueError("prune band contains no recovery parameters")
        outer_context = _snapshot_recovery_context(context)
        outer_weights = {name: parameter.detach().to(device="cpu", copy=True) for name, parameter in outer_targets}

        def restore_outer_batch():
            _restore_recovery_context(context, outer_context)
            with torch.no_grad():
                for name, parameter in outer_targets:
                    parameter.copy_(outer_weights[name].to(parameter.device))
            for unit, snap in zip(reversed(batch[:len(snaps)]), reversed(snaps)):
                _restore_unit(model, info, unit, snap)
            if pruned:
                _reapply_prune_masks(model, info, pruned)

        # Prune all in batch; save snaps for potential restore
        snaps = []
        batch_param_count = 0
        try:
            for unit in batch:
                snap = _prune_unit(
                    model, info, unit,
                    prune_op=prune_op,
                    channel_mean_cache=channel_mean_cache,
                )
                snaps.append(snap)
                removed_active = _snapshot_removed_active_count(snap)
                unit.param_count = removed_active
                unit.metadata["removed_active_params"] = removed_active
                batch_param_count += removed_active
        except Exception:
            restore_outer_batch()
            raise
        current_params -= batch_param_count

        # Single micro-CLR for the whole batch (the key speedup — same amortized
        # recovery cost per N prunes instead of per 1).
        # Use ev_inner (smaller subset) for shannon_recovery's internal CE gate
        # checks; full ev is only needed at start/end + rebase boundaries.
        def enforce_transaction_masks() -> None:
            _reapply_prune_masks(model, info, transaction_units)

        try:
            rec = shannon_recovery(
                model, info, cal, ev_inner, inner_baseline,
                mode="clr-a9",
                n_cycles=1,
                steps_per_cycle=micro_cycle_steps,
                eta=micro_cycle_eta,
                recovery_targets=target_patterns,
                legality_gate=True,
                min_iphase_drop_from_baseline=min_iphase_drop_from_baseline,
                context=context,
                recovery_band_size=recovery_band_size,
                optimizer=recovery_optimizer,
                update_precision=recovery_update_precision,
                parameter_update_masks=update_masks,
                record_effective_updates=record_recovery_updates,
                seed=seed,
                protective_cache=protective_cache,
                protective_lambda=protective_lambda,
                protective_micro_batch=protective_micro_batch,
                protective_basis_rank=protective_basis_rank,
                protective_basis_batches=protective_basis_batches,
                protective_basis_sequences=protective_basis_sequences,
                knowledge_gate_batches=knowledge_gate_batches,
                knowledge_gate_baseline=knowledge_gate_reference if knowledge_gate_batches else None,
                knowledge_gate_max_nll_increase=knowledge_gate_max_nll_increase,
                knowledge_gate_max_margin_drop=knowledge_gate_max_margin_drop,
                knowledge_gate_check_every=knowledge_gate_check_every,
                parameter_mask_enforcer=enforce_transaction_masks,
                transactional_rollback=True,
                acceptance_ce_overrun=gate_ce_overrun,
                acceptance_ev=ev,
                acceptance_baseline=baseline,
                verbose=False,
            )
        except Exception:
            # The repair call is an all-or-nothing transaction. Undo the
            # tentative prune before surfacing the failure to the caller.
            restore_outer_batch()
            raise

        pre_micro_ce = rec.pre_recovery_loss
        post_micro_ce = rec.post_recovery_loss

        # Decide collectively: accept all or reject all
        gate_fired = rec.gate_rollbacks > 0
        total_knowledge_rollbacks += rec.knowledge_gate_rollbacks
        ce_overran = (
            post_micro_ce - inner_baseline
        ) > gate_ce_overrun
        reject = gate_fired or ce_overran
        update_record = None
        if record_recovery_updates:
            update_record = {
                "iteration": iteration, "units": [list(u.key) for u in batch],
                "band_before": outer_context["current_band_idx"],
                "band_after": context.current_band_idx,
                "accepted_by_outer_loop": not reject,
                "recovery_gate_rollbacks": rec.gate_rollbacks,
                "inner_publication": getattr(rec, "effective_update_diagnostics", {}),
                "outer_snapshot_bytes": sum(t.numel() * t.element_size() for t in outer_weights.values()),
                "mask_inventory_cpu_bytes": sum(t.numel() for t in (update_masks or {}).values()),
            }
            recovery_update_receipts.append(update_record)

        if reject:
            # Reverse order is required when head/channel/layer snapshots overlap.
            restore_outer_batch()
            if update_record is not None:
                update_record["band_after"] = context.current_band_idx
            current_params += batch_param_count
            # An outer CE-only rejection is a rollback even without an inner gate.
            total_rollbacks += max(1, rec.gate_rollbacks)
            reason = (
                "gate"
                if gate_fired
                else f"CE+{post_micro_ce - inner_baseline:.3f}"
            )

            if actual_batch_size == 1:
                # True single-unit rejection — the one candidate cannot be pruned
                rejected_keys.add(batch[0].key)
                consecutive_rejections += 1
                if verbose:
                    u = batch[0]
                    print(f"  iter {iteration:4d}: REJECT  {u.kind[0]}L{u.layer}#{u.index} "
                          f"({reason}; consec={consecutive_rejections})")
                # Reset batch_size to explore more next iter
                batch_size = max_batch_size
            else:
                # Batch-level rejection — shrink and retry (same iter, same ranking)
                old_bs = actual_batch_size
                batch_size = max(1, actual_batch_size // 2)
                if verbose:
                    print(f"  iter {iteration:4d}: batch {old_bs} failed ({reason}); "
                          f"shrinking to batch_size={batch_size}")
            continue

        # Accept: commit all units in batch
        for unit in batch:
            pruned.append(unit)
            pruned_keys.add(unit.key)
        consecutive_rejections = 0
        ce_traj.append(post_micro_ce)

        # Re-apply masks for ALL pruned units (cumulative) — micro-CLR can rewrite
        # any previously-zero'd slice, not just the current batch's
        _reapply_prune_masks(model, info, pruned)

        # Grow batch on success (up to max)
        if batch_size < max_batch_size:
            batch_size = min(max_batch_size, batch_size * 2)

        # Log condensed batch line
        if verbose and (len(pruned) <= 20 or (len(pruned) // actual_batch_size) % 3 == 0):
            units_repr = ",".join(
                f"{u.kind[0]}L{u.layer}#{u.index}" for u in batch[:4]
            )
            if actual_batch_size > 4:
                units_repr += f",...(+{actual_batch_size - 4})"
            frac = current_params / initial_params
            print(f"  iter {iteration:4d}: ACCEPT batch={actual_batch_size} [{units_repr}] "
                  f"(pre={pre_micro_ce:.4f} → post={post_micro_ce:.4f}, "
                  f"Δinner={post_micro_ce - inner_baseline:+.4f}, "
                  f"params={current_params/1e9:.3f}B/{frac*100:.1f}%, "
                  f"n_pruned={len(pruned)})")

        # Periodic rebase — count by cumulative accepts, so batching doesn't
        # under-fire rebases (each batch of N counts as N toward the milestone).
        # Use >= milestone comparison so variable batch sizes still cross it.
        if len(pruned) >= rebase_milestone:
            if verbose:
                print(f"  iter {iteration}: REBASE Fiedler + bases "
                      f"(after {len(pruned)} accepts, milestone={rebase_milestone})")
            rebuild_fiedler_and_bases(
                context, model, info, cal,
                rebuild_bases=True, rebuild_hc=False,
                seed=seed,
                basis_augment_ids=basis_augment_ids,
                casimir_tail_k=protective_basis_rank,
                n_batches_basis_augment=protective_basis_batches,
                verbose=False,
            )
            if channel_power_cache is not None:
                if channel_mean_cache is not None:
                    channel_power_cache, channel_mean_cache = _measure_channel_stats(
                        model, info, cal, return_mean=True,
                    )
                else:
                    channel_power_cache = _measure_channel_power(model, info, cal)
            if moe_layers_cache is not None:
                moe_rates_cache, moe_layers_cache = _measure_selection_rates_for_clr(
                    model, info, cal,
                )
            if layer_mag_cache is not None:
                layer_mag_cache = _measure_layer_contributions(model, info, cal)
            # Advance to next milestone (always exactly one rebase_every step ahead)
            while rebase_milestone <= len(pruned):
                rebase_milestone += rebase_every

    # ---- Finalize ----
    post_loss = float(_canonical_eval_loss(model, ev, device))
    if post_loss - baseline > gate_ce_overrun:
        raise RuntimeError(
            "continuous CLR finished outside its full-eval CE envelope: "
            f"{post_loss:.6f} > {baseline:.6f} + {gate_ce_overrun:.6f}"
        )
    final_params = _count_active_params(model, info)
    if final_params != current_params:
        raise RuntimeError(
            "continuous CLR active-parameter ledger drifted from observed "
            f"model state ({current_params} tracked != {final_params} observed)"
        )
    compression_ratio = initial_params / max(final_params, 1)
    elapsed = time.time() - t0
    knowledge_gate_post = {}
    if knowledge_gate_batches:
        from clr_optimize.shannon_calibration import evaluate_knowledge_gate
        from clr_optimize.shannon_recovery import _knowledge_gate_passes
        knowledge_gate_post = evaluate_knowledge_gate(
            model,
            knowledge_gate_batches,
        )
        if not _knowledge_gate_passes(
            knowledge_gate_post,
            knowledge_gate_reference,
            max_nll_increase=knowledge_gate_max_nll_increase,
            max_margin_drop=knowledge_gate_max_margin_drop,
        ):
            raise RuntimeError(
                "continuous CLR finished outside its held-out knowledge "
                "acceptance envelope; refusing to return an exportable model"
            )

    if verbose:
        print()
        print(f"continuous_clr_compress DONE ({elapsed:.0f}s):")
        print(f"  stopped: {stopped}")
        print(f"  pruned: {len(pruned)}  rejected: {len(rejected_keys)}  "
              f"rollbacks: {total_rollbacks}")
        print(f"  params: {initial_params/1e9:.3f}B → "
              f"{final_params/1e9:.3f}B ({compression_ratio:.2f}× compression)")
        print(f"  CE: {pre_loss:.4f} → {post_loss:.4f} "
              f"(Δ from baseline {baseline:.4f}: {post_loss - baseline:+.4f})")

    return ContinuousCLRResult(
        baseline_loss=baseline,
        pre_compression_loss=pre_loss,
        post_compression_loss=post_loss,
        initial_param_count=initial_params,
        final_param_count=final_params,
        compression_ratio=compression_ratio,
        units_pruned=len(pruned),
        units_rejected=len(rejected_keys),
        total_iterations=iteration + 1,
        gate_rollbacks=total_rollbacks,
        time_sec=elapsed,
        units_log=pruned,
        ce_trajectory=ce_traj,
        stopped_reason=stopped,
        knowledge_gate_rollbacks=total_knowledge_rollbacks,
        knowledge_gate_reference=knowledge_gate_reference,
        knowledge_gate_post=knowledge_gate_post,
        basis_augment_manifest=context.basis_augment_manifest,
        recovery_update_precision=recovery_update_precision,
        mask_recovery_updates=explicit_masks,
        recovery_update_receipts=recovery_update_receipts,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reapply_prune_masks(
    model: nn.Module, info: ModelInfo, pruned: list[PrunableUnit],
) -> None:
    """Re-zero all previously pruned unit slices.

    Required after micro-CLR because gradient updates can repopulate zeroed
    weight regions. Hard mask enforcement keeps pruned heads/channels/etc
    truly dead.

    v2: head + channel. (expert, mlp_mode pending.)
    """
    layers = list(info.layer_list)
    with torch.no_grad():
        for unit in pruned:
            layer = layers[unit.layer]
            if unit.kind == "head":
                o_proj = info.get_o_proj(layer)
                if o_proj is None:
                    continue
                hd = info.get_head_dim(layer)
                s, e = unit.index * hd, (unit.index + 1) * hd
                W = o_proj.weight.data
                if e <= W.shape[1]:
                    W[:, s:e] = 0.0
            elif unit.kind == "channel":
                mlp = getattr(layer, "mlp", None)
                if mlp is None:
                    continue
                c = unit.index
                if c < mlp.gate_proj.weight.shape[0]:
                    mlp.gate_proj.weight.data[c, :] = 0.0
                    mlp.up_proj.weight.data[c, :] = 0.0
                    mlp.down_proj.weight.data[:, c] = 0.0
            elif unit.kind == "expert":
                from clr_optimize.moe import _get_moe_components
                comp = _get_moe_components(layer)
                if comp is None:
                    continue
                experts, _, _ = comp
                e = unit.index
                if e < experts.gate_up_proj.shape[0]:
                    experts.gate_up_proj.data[e].zero_()
                    experts.down_proj.data[e].zero_()
            elif unit.kind == "qk_pair":
                attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
                if attn is None or not hasattr(attn, "q_proj"):
                    continue
                hd = info.get_head_dim(layer)
                pairs_per_head = hd // 2
                h = unit.index // pairs_per_head
                pi = unit.index % pairs_per_head
                r0 = h * hd + 2 * pi
                r1 = r0 + 1
                W = attn.q_proj.weight.data
                if r1 < W.shape[0]:
                    W[r0:r1 + 1, :] = 0.0
            elif unit.kind == "layer":
                o_proj = info.get_o_proj(layer)
                mlp = getattr(layer, "mlp", None)
                if o_proj is None or mlp is None:
                    continue
                down_proj = getattr(mlp, "down_proj", None)
                if down_proj is None:
                    continue
                o_proj.weight.data.zero_()
                down_proj.weight.data.zero_()


def _count_active_params(model: nn.Module, info: ModelInfo) -> int:
    """Count observed non-zero parameters across every tensor rank."""
    del info
    return sum(
        int(torch.count_nonzero(parameter.detach()).item())
        for parameter in model.parameters()
    )


def _snapshot_removed_active_count(snapshot: dict) -> int:
    """Exact net active-count delta represented by one sequential snapshot."""

    tensor_keys = {
        "head": ("o_slice",),
        "channel": ("gate_row", "up_row", "down_col"),
        "expert": ("gate_up", "down"),
        "qk_pair": ("q_rows",),
        "layer": ("o_weight", "down_weight"),
    }
    kind = snapshot.get("kind")
    if kind not in tensor_keys:
        raise ValueError(f"unknown prune snapshot kind {kind!r}")
    removed = sum(
        int(torch.count_nonzero(snapshot[key]).item())
        for key in tensor_keys[kind]
    )
    if kind == "channel" and snapshot.get("bias_delta") is not None:
        before = snapshot.get("bias_before")
        after = snapshot.get("bias_after")
        before_count = (
            0 if before is None
            else int(torch.count_nonzero(before).item())
        )
        after_count = (
            0 if after is None
            else int(torch.count_nonzero(after).item())
        )
        removed -= after_count - before_count
    return removed
