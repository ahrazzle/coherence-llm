"""Explicit keep masks for the existing continuous-CLR prune operations.

Resolve actual registered parameters and Linear orientation; never infer a
pruning mask from incidental zero values. The qk_pair operation here deliberately
means the incumbent adjacent Q rows, NOT a proof of a model's RoPE pairing.
"""
from __future__ import annotations

import torch
from torch import nn


def recovery_prune_regions(model, info, units):
    """Resolve all destinations before mutation; reject partial/unknown layouts."""
    registered = {id(p) for p in model.parameters()}
    layers = list(info.layer_list)
    regions = []

    def tensor(parameter, rank):
        if not isinstance(parameter, nn.Parameter) or id(parameter) not in registered or parameter.ndim != rank:
            raise ValueError("Prune masks require actual registered parameters of the expected rank")
        return parameter

    def linear(module):
        if not isinstance(module, nn.Linear):
            raise ValueError("Explicit recovery masks support nn.Linear orientation, not computed or Conv1D weights")
        return tensor(module.weight, 2)

    def index(value, length, what):
        if type(value) is not int or not 0 <= value < length:
            raise ValueError("Invalid prune " + what)
        return value

    for unit in units:
        layer = layers[index(unit.layer, len(layers), "layer")]
        i = unit.index
        if unit.kind == "head":
            weight = linear(info.get_o_proj(layer))
            hd = info.get_head_dim(layer)
            if type(hd) is not int or hd <= 0 or weight.shape[1] % hd:
                raise ValueError("Invalid head-column geometry")
            index(i, weight.shape[1] // hd, "head")
            regions.append((weight, (slice(None), slice(i * hd, (i + 1) * hd))))
        elif unit.kind == "channel":
            mlp = getattr(layer, "mlp", None)
            gate = linear(getattr(mlp, "gate_proj", None))
            up = linear(getattr(mlp, "up_proj", None))
            down = linear(getattr(mlp, "down_proj", None))
            if gate.shape[0] != up.shape[0] or gate.shape[0] != down.shape[1]:
                raise ValueError("Mismatched channel geometry")
            index(i, gate.shape[0], "channel")
            regions.extend([(gate, (i, slice(None))), (up, (i, slice(None))), (down, (slice(None), i))])
        elif unit.kind == "qk_pair":
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            weight = linear(getattr(attn, "q_proj", None))
            hd = info.get_head_dim(layer)
            if type(hd) is not int or hd <= 0 or hd % 2 or weight.shape[0] % hd:
                raise ValueError("Invalid adjacent-Q-row geometry")
            index(i, weight.shape[0] // 2, "adjacent Q pair")
            regions.append((weight, (slice(2 * i, 2 * i + 2), slice(None))))
        elif unit.kind == "layer":
            index(i, 1, "whole-layer index")
            down = getattr(getattr(layer, "mlp", None), "down_proj", None)
            regions.extend([(linear(info.get_o_proj(layer)), (slice(None), slice(None))),
                            (linear(down), (slice(None), slice(None)))])
        elif unit.kind == "expert":
            from clr_optimize.moe import _get_moe_components
            components = _get_moe_components(layer)
            if components is None:
                raise ValueError("Missing fused expert layout")
            experts = components[0]
            gate = tensor(getattr(experts, "gate_up_proj", None), 3)
            down = tensor(getattr(experts, "down_proj", None), 3)
            if gate.shape[0] != down.shape[0]:
                raise ValueError("Mismatched expert counts")
            index(i, gate.shape[0], "expert")
            regions.extend([(gate, (i, slice(None), slice(None))),
                            (down, (i, slice(None), slice(None)))])
        else:
            raise ValueError("Unsupported explicit prune-mask kind: " + str(unit.kind))
    return regions


def build_recovery_keep_masks(model, info, units, named_targets):
    """Complete CPU mask inventory; only active-band masks move to the model device."""
    targets = dict(named_targets)
    actual = dict(model.named_parameters())
    if not targets or any(name not in actual or actual[name] is not p or p.ndim != 2
                          for name, p in targets.items()):
        raise ValueError("Explicit recovery masks require nonempty actual 2-D recovery targets")
    by_id = {id(p): name for name, p in targets.items()}
    regions = recovery_prune_regions(model, info, units)
    masks = {name: torch.ones(p.shape, dtype=torch.bool, device="cpu") for name, p in targets.items()}
    for parameter, selection in regions:
        name = by_id.get(id(parameter))
        if name is not None:
            masks[name][selection] = False
    return masks
