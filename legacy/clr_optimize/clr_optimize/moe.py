"""Native CLR Mixture-of-Experts compression.

Handles FUSED-expert MoE layouts (OLMoE, Qwen3MoE, Gemma4MoE) where
experts are packed into 3-D tensors:

    gate_up_proj : [n_experts, 2*d_ff, d_model]   (rows [0..d_ff)=gate, [d_ff..2*d_ff)=up)
    down_proj    : [n_experts, d_model, d_ff]

Two compression levers:

Stage 1 — Expert pruning (selection metric)
  Rank experts per layer by router selection rate (empirical frequency in top-k).
  Zero the K% lowest-rate experts. Validated: 20% on OLMoE gives Δ=+0.04 vs baseline.

Stage 2 — Per-expert channel pruning (power metric)
  Within each surviving expert, compute E[h^2] per channel on the tokens routed
  to that expert. Zero the lowest-power channels by rewriting three slots:
  gate row, up row, down column. Inherits the same `power` metric that won on
  dense MLPs (2-75× better than conditioned eligibility).

This module is self-contained; wire into pipeline via
``from clr_optimize.moe import run_moe_stages``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# ---------- layer discovery ----------

def _find_router(holder):
    """Find the gating module on a MoE block holder (either layer.mlp or layer)."""
    for name in ("gate", "router", "router_gate"):
        m = getattr(holder, name, None)
        if m is not None:
            return m, name
    return None, None


def _get_moe_components(layer):
    """Locate (experts, router, hook_holder) across MoE architecture variants.

    Returns None if this layer is not MoE in a recognized fused pattern.

    - OLMoE / Mixtral / Qwen3MoE: experts live on layer.mlp.experts
    - Gemma 4: experts live on layer.experts (with sibling dense layer.mlp)
    """
    # Variant 1: layer.mlp.experts (mlp is the MoE block)
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "experts"):
        experts = mlp.experts
        router, _ = _find_router(mlp)
        return experts, router, mlp
    # Variant 2: layer.experts directly (parallel to dense mlp)
    if hasattr(layer, "experts"):
        experts = layer.experts
        router, _ = _find_router(layer)
        return experts, router, layer
    return None


def has_fused_moe(info) -> bool:
    """True if any layer has the fused-expert MoE pattern."""
    if info.layer_list is None:
        return False
    for layer in info.layer_list:
        comp = _get_moe_components(layer)
        if comp is None:
            continue
        experts, router, _ = comp
        if router is None:
            continue
        if not (hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")):
            continue
        gup = experts.gate_up_proj
        dpn = experts.down_proj
        if gup.dim() == 3 and dpn.dim() == 3:
            return True
    return False


def find_fused_moe_layers(info):
    """Returns [(layer_idx, hook_holder, experts, router, n_experts, d_ff), ...].

    hook_holder is the module to register forward_pre_hook on to capture the
    residual input flowing toward the MoE experts (either layer.mlp for
    MLP-nested MoE, or the layer itself for layer-level MoE).
    """
    layers = []
    if info.layer_list is None:
        return layers
    for l_idx, layer in enumerate(info.layer_list):
        comp = _get_moe_components(layer)
        if comp is None:
            continue
        experts, router, hook_holder = comp
        if router is None:
            continue
        if not (hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")):
            continue
        gup = experts.gate_up_proj
        dpn = experts.down_proj
        if gup.dim() != 3 or dpn.dim() != 3:
            continue
        n_exp = gup.shape[0]
        d_ff = dpn.shape[2] if not getattr(experts, "is_transposed", False) else dpn.shape[1]
        layers.append((l_idx, hook_holder, experts, router, n_exp, d_ff))
    return layers


# ---------- measurement ----------

def measure_selection_rates(model, info, cal_batches, device, moe_layers, top_k=None):
    """Hook routers and tally per-expert top-k selection frequencies.

    Returns {layer_idx: np.array[n_exp]} normalized so uniform→1.0.
    """
    if top_k is None:
        top_k = getattr(model.config, "num_experts_per_tok", 8)

    rates = {l_idx: np.zeros(n_exp, dtype=np.float64)
             for l_idx, _, _, _, n_exp, _ in moe_layers}
    totals = {l_idx: 0 for l_idx, _, _, _, _, _ in moe_layers}
    captured = {}

    def make_hook(l_idx):
        def _hook(_m, _inp, out):
            if isinstance(out, tuple):
                if len(out) >= 3:
                    captured[l_idx] = ("topk_idx", out[-1].detach().cpu())
                else:
                    captured[l_idx] = ("logits", out[0].detach().float().cpu())
            else:
                captured[l_idx] = ("logits", out.detach().float().cpu())
        return _hook

    hooks = []
    for l_idx, _, _, router, _, _ in moe_layers:
        hooks.append(router.register_forward_hook(make_hook(l_idx)))

    try:
        for batch in cal_batches:
            captured.clear()
            with torch.no_grad():
                model(input_ids=batch.to(device))
            for l_idx, _, _, _, n_exp, _ in moe_layers:
                cap = captured.get(l_idx)
                if cap is None:
                    continue
                kind, payload = cap
                if kind == "topk_idx":
                    topi = payload.reshape(-1, payload.shape[-1]).long()
                    counts = np.zeros(n_exp, dtype=np.int64)
                    for k in range(topi.shape[-1]):
                        np.add.at(counts, topi[:, k].numpy(), 1)
                    rates[l_idx] += counts
                    totals[l_idx] += topi.shape[0]
                else:
                    logits = payload
                    if logits.dim() == 3 and logits.shape[-1] == n_exp:
                        flat = logits.reshape(-1, n_exp)
                        probs = F.softmax(flat, dim=-1)
                        _, topi = probs.topk(top_k, dim=-1)
                        counts = np.zeros(n_exp, dtype=np.int64)
                        for k in range(top_k):
                            np.add.at(counts, topi[:, k].numpy(), 1)
                        rates[l_idx] += counts
                        totals[l_idx] += flat.shape[0]
    finally:
        for h in hooks:
            h.remove()

    out = {}
    for l_idx, n_exp in [(ll, ne) for ll, _, _, _, ne, _ in moe_layers]:
        total = totals[l_idx]
        if total == 0:
            out[l_idx] = np.ones(n_exp) / n_exp
        else:
            out[l_idx] = (rates[l_idx] / total) * (n_exp / top_k)
    return out


def capture_moe_inputs_and_topk(model, info, cal_batches, device, moe_layers):
    """Capture residual input to each MoE experts module and top-k routing decisions.

    Hooks `experts.forward_pre` to get the actual tensor fed to the experts
    (post-norm if applicable). This works uniformly for both MLP-nested MoE
    (OLMoE) and layer-level MoE (Gemma 4).
    """
    cap_input, cap_topk = {}, {}

    def ih(l_idx):
        def _h(_m, inp):
            # inp is a tuple; first positional is hidden_states going into experts
            x = inp[0] if isinstance(inp, tuple) else inp
            cap_input.setdefault(l_idx, []).append(x.detach().float().cpu())
        return _h

    def gh(l_idx):
        def _h(_m, _inp, out):
            if isinstance(out, tuple) and len(out) >= 3:
                cap_topk.setdefault(l_idx, []).append(out[-1].detach().cpu())
        return _h

    hooks = []
    for l_idx, _hook_holder, experts, router, _, _ in moe_layers:
        hooks.append(experts.register_forward_pre_hook(ih(l_idx)))
        hooks.append(router.register_forward_hook(gh(l_idx)))
    try:
        for batch in cal_batches:
            with torch.no_grad():
                model(input_ids=batch.to(device))
    finally:
        for h in hooks:
            h.remove()

    inputs = {l: torch.cat([x.reshape(-1, x.shape[-1]) for x in lst], dim=0)
              for l, lst in cap_input.items()}
    topks = {l: torch.cat([t.reshape(-1, t.shape[-1]) for t in lst], dim=0)
             for l, lst in cap_topk.items()}
    return inputs, topks


def compute_per_expert_channel_power(inputs, topks, moe_layers):
    """For each (layer, expert, channel): E[h^2] on the tokens routed there.

    h = SiLU(x @ W_gate_e) * (x @ W_up_e)

    Returns {layer_idx: np.array[n_exp, d_ff]}.
    """
    power = {}
    for l_idx, _, experts, _, n_exp, d_ff in moe_layers:
        x = inputs[l_idx]
        topk = topks[l_idx].long()
        gup = experts.gate_up_proj.data.float().cpu()
        layer_power = np.zeros((n_exp, d_ff), dtype=np.float64)
        count = np.zeros(n_exp, dtype=np.int64)
        for e in range(n_exp):
            mask = (topk == e).any(dim=-1)
            n_sel = int(mask.sum().item())
            if n_sel == 0:
                continue
            x_e = x[mask]
            W_gate = gup[e, :d_ff, :]
            W_up = gup[e, d_ff:2*d_ff, :]
            h = F.silu(x_e @ W_gate.T) * (x_e @ W_up.T)
            layer_power[e] = (h ** 2).sum(dim=0).numpy()
            count[e] = n_sel
        # E[h^2]
        for e in range(n_exp):
            if count[e] > 0:
                layer_power[e] /= count[e]
        power[l_idx] = layer_power
    return power


# ---------- pruning ----------

def prune_experts_by_selection(moe_layers, rates, fraction):
    """Zero lowest-rate experts per layer. Returns total experts removed."""
    total = 0
    for l_idx, _, experts, _, n_exp, _ in moe_layers:
        n_prune = int(n_exp * fraction)
        if n_prune <= 0:
            continue
        prune_idx = np.argsort(rates[l_idx])[:n_prune]
        for e in prune_idx:
            experts.gate_up_proj.data[e].zero_()
            experts.down_proj.data[e].zero_()
        total += n_prune
    return total


def prune_channels_per_expert(moe_layers, power, fraction):
    """Per surviving expert, zero the lowest-power fraction of channels.

    For each channel c of expert e:
      gate_up_proj[e, c, :]         = 0   (gate row)
      gate_up_proj[e, d_ff + c, :]  = 0   (up row)
      down_proj[e, :, c]            = 0   (down column)

    Returns total (expert, channel) pairs zeroed.
    """
    total = 0
    for l_idx, _, experts, _, n_exp, d_ff in moe_layers:
        n_prune = int(d_ff * fraction)
        if n_prune <= 0:
            continue
        p = power[l_idx]
        for e in range(n_exp):
            # Skip experts already fully zeroed (from stage 1)
            if p[e].max() == 0:
                continue
            prune_ch = np.argsort(p[e])[:n_prune]
            experts.gate_up_proj.data[e, prune_ch, :] = 0
            experts.gate_up_proj.data[e, d_ff + prune_ch, :] = 0
            experts.down_proj.data[e, :, prune_ch] = 0
            total += len(prune_ch)
    return total


# ---------- compaction ----------

def _is_expert_zero(experts_mod, e):
    """Check if expert e has been zeroed out entirely."""
    return experts_mod.gate_up_proj.data[e].abs().sum().item() == 0


def compact_moe_experts(model, info, *, verbose=True):
    """Physically remove zeroed experts from fused MoE tensors.

    Identifies experts where gate_up_proj[e] and down_proj[e] are all zero,
    then slices them out of the fused tensors. Also updates the router weight
    (removes corresponding output rows/columns) and config.num_experts.

    Requires uniform survivor count across all layers (enforced by
    prune_experts_by_selection). Returns summary dict.
    """
    moe_layers = find_fused_moe_layers(info)
    if not moe_layers:
        return {"skipped": True, "reason": "no fused MoE"}

    # Find surviving expert indices per layer
    survivors_per_layer = {}
    for l_idx, _, experts, _, n_exp, _ in moe_layers:
        survivors = [e for e in range(n_exp) if not _is_expert_zero(experts, e)]
        survivors_per_layer[l_idx] = survivors

    # For uniform fused layout, all layers must end with same survivor count.
    counts = {l: len(s) for l, s in survivors_per_layer.items()}
    unique_counts = set(counts.values())
    if len(unique_counts) > 1:
        # Equalize by padding the lower-survivor layers with extra (keep more)
        max_c = max(counts.values())
        if verbose:
            print(f"  WARN: uneven survivors per layer {dict(counts)} — padding to {max_c}")
        for l_idx, _, experts, _, n_exp, _ in moe_layers:
            if counts[l_idx] < max_c:
                # pick highest-norm zeroed experts to restore (unlikely for uniform prune)
                # Simplest: just take first `max_c` indices of original that are non-zero,
                # then fill with zero indices until reaching max_c
                survivors = survivors_per_layer[l_idx]
                needed = max_c - len(survivors)
                for e in range(n_exp):
                    if e not in survivors and needed > 0:
                        survivors.append(e)
                        needed -= 1
                survivors_per_layer[l_idx] = sorted(survivors)

    n_survivors = max(counts.values())
    if verbose:
        n_removed = moe_layers[0][4] - n_survivors
        print(f"  compaction: {moe_layers[0][4]} → {n_survivors} experts/layer "
              f"({n_removed} removed uniformly, {len(moe_layers)} layers affected)")

    # Physically slice tensors
    for l_idx, _, experts, router, n_exp, d_ff in moe_layers:
        keep = torch.tensor(survivors_per_layer[l_idx], dtype=torch.long,
                             device=experts.gate_up_proj.device)

        # gate_up_proj: [n_exp, 2*d_ff, d_model] → [n_survivors, 2*d_ff, d_model]
        gup_new = experts.gate_up_proj.data[keep].clone()
        # down_proj: [n_exp, d_model, d_ff] → [n_survivors, d_model, d_ff]
        dpn_new = experts.down_proj.data[keep].clone()

        # Re-register as new Parameters so shape change propagates
        import torch.nn as nn
        experts.gate_up_proj = nn.Parameter(gup_new)
        experts.down_proj = nn.Parameter(dpn_new)
        if hasattr(experts, "num_experts"):
            experts.num_experts = n_survivors

        # Router weight update — architecture variants:
        #   OLMoE: router.weight [n_exp, d_model]
        #   Gemma 4: router.proj.weight [n_exp, d_model], router.per_expert_scale [n_exp]
        #   Mixtral: router.weight [n_exp, d_model]
        # Try each pattern.
        def _maybe_slice_weight(mod, attr="weight"):
            w = getattr(mod, attr, None)
            if w is None or not isinstance(w, nn.Parameter): return False
            if w.shape[0] != n_exp: return False
            setattr(mod, attr, nn.Parameter(w.data[keep].clone()))
            return True

        # Direct weight
        _maybe_slice_weight(router, "weight")
        _maybe_slice_weight(router, "bias")
        # proj.weight (Gemma 4)
        if hasattr(router, "proj"):
            _maybe_slice_weight(router.proj, "weight")
            _maybe_slice_weight(router.proj, "bias")
        # linear.weight (wrapper)
        if hasattr(router, "linear"):
            _maybe_slice_weight(router.linear, "weight")
            _maybe_slice_weight(router.linear, "bias")
        # per-expert scalars (Gemma 4)
        _maybe_slice_weight(router, "per_expert_scale")
        # update router config
        if hasattr(router, "config") and hasattr(router.config, "num_experts"):
            router.config.num_experts = n_survivors
        if hasattr(router, "num_experts"):
            router.num_experts = n_survivors

    # Update config if accessible
    text_cfg = info.text_config if hasattr(info, "text_config") else model.config
    if hasattr(text_cfg, "num_experts"):
        text_cfg.num_experts = n_survivors
    if hasattr(text_cfg, "num_local_experts"):
        text_cfg.num_local_experts = n_survivors

    return {
        "n_experts_before": moe_layers[0][4],
        "n_experts_after": n_survivors,
        "n_experts_removed": moe_layers[0][4] - n_survivors,
        "layers": len(moe_layers),
    }


# ---------- top-level orchestrator ----------

def run_moe_stages(model, info, cal_batches, eval_batches, device,
                   *, expert_fraction=0.20, channel_fraction=0.20,
                   baseline_loss=None, eval_fn=None):
    """Run MoE expert + channel pruning end-to-end.

    Parameters
    ----------
    model : nn.Module
    info : ModelInfo
    cal_batches, eval_batches : list[Tensor]
    device : str
    expert_fraction : float
        Fraction of lowest-selection experts to prune per layer (Stage 1).
    channel_fraction : float
        Fraction of lowest-power channels to prune within each surviving
        expert (Stage 2).
    baseline_loss : float or None
        Pre-pruning CE; if provided, returns per-stage Δ.
    eval_fn : callable(model, eval_batches, device) → float
        Evaluation function for CE. If None, tries clr_optimize._utils.eval_loss.

    Returns
    -------
    dict with keys: experts_pruned, channels_pruned, post_expert_ce, post_channel_ce,
    expert_delta, channel_delta.
    """
    if eval_fn is None:
        from clr_optimize._utils import eval_loss as eval_fn

    moe_layers = find_fused_moe_layers(info)
    if not moe_layers:
        return {"skipped": True, "reason": "no fused MoE layers"}

    n_layers = len(moe_layers)
    n_exp = moe_layers[0][4]
    d_ff = moe_layers[0][5]
    print(f"  MoE: {n_layers} layers × {n_exp} experts × d_ff={d_ff}")

    rates = measure_selection_rates(model, info, cal_batches, device, moe_layers)
    all_rates = np.concatenate(list(rates.values()))
    print(f"  selection rates: min={all_rates.min():.2f} max={all_rates.max():.2f} "
          f"mean={all_rates.mean():.2f}  underused(<0.5)={(all_rates<0.5).mean():.1%}")

    out = {"n_moe_layers": n_layers, "n_experts_per_layer": n_exp}

    # Stage 1: expert prune
    if expert_fraction > 0:
        n_experts_pruned = prune_experts_by_selection(moe_layers, rates, expert_fraction)
        out["experts_pruned"] = n_experts_pruned
        post = eval_fn(model, eval_batches, device)
        out["post_expert_ce"] = round(post, 4)
        if baseline_loss is not None:
            out["expert_delta"] = round(post - baseline_loss, 4)
        print(f"  stage 1: pruned {n_experts_pruned} experts ({expert_fraction:.0%}), "
              f"Δ={out.get('expert_delta', 'n/a')}")

    # Stage 2: per-expert channel prune
    if channel_fraction > 0:
        inputs, topks = capture_moe_inputs_and_topk(model, info, cal_batches, device, moe_layers)
        power = compute_per_expert_channel_power(inputs, topks, moe_layers)
        n_channels_pruned = prune_channels_per_expert(moe_layers, power, channel_fraction)
        out["channels_pruned"] = n_channels_pruned
        post = eval_fn(model, eval_batches, device)
        out["post_channel_ce"] = round(post, 4)
        if baseline_loss is not None:
            out["channel_delta"] = round(post - baseline_loss, 4)
        print(f"  stage 2: pruned {n_channels_pruned} channel-in-expert slots "
              f"({channel_fraction:.0%} of each surviving expert), "
              f"Δ={out.get('channel_delta', 'n/a')}")

    return out
