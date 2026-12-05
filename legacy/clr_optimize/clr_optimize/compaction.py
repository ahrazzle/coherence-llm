"""Physical compaction of continuous-CLR pruned units.

continuous-CLR's prune ops zero weight slices but leave tensor shapes intact,
so compute is unchanged at inference time (still matmuls the zeroed rows/cols).
This module walks the pruned_units list and physically removes the dead
dimensions — which is what translates the sparsification ratio into decode
speedup.

Per-axis treatment:
  channel   remove rows from gate/up_proj, columns from down_proj;
            preserves down_proj.bias (which is d_model-sized, not d_ff-sized
            — the mean_replace bias absorption stays intact automatically)
  expert    delegates to moe.compact_moe_experts (existing)
  head      remove o_proj columns + Q rows for dead heads; K/V compacted
            only when all Q heads in a GQA group are dead (conservative)
  qk_pair   v1: skipped — pair-within-head compaction would break RoPE
            structure of surviving pairs in the same head
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo


@dataclass
class CompactionResult:
    channels_removed_per_layer: dict     # {layer_idx: n_removed}
    heads_removed_per_layer: dict        # {layer_idx: n_removed}
    layers_removed: list                 # [original_layer_idx, ...]
    experts_removed: int
    qk_pairs_skipped: int
    params_before: int
    params_after: int
    compression_ratio: float


# ---------------------------------------------------------------------------
# Channel compaction
# ---------------------------------------------------------------------------


def _compact_channels(
    model: nn.Module, info: ModelInfo, pruned_units: list, *, verbose: bool = True,
) -> dict:
    """Physically remove pruned MLP channels from all affected layers.

    For each (layer, channel) in pruned_units with kind="channel":
      mlp.gate_proj.weight[c, :] → removed (row slice)
      mlp.up_proj.weight[c, :]   → removed
      mlp.down_proj.weight[:, c] → removed (col slice)
      mlp.down_proj.bias         → unchanged (d_model-sized; preserves
                                   any mean_replace bias absorption)
      Linear in/out_features     → updated to survivor count

    Non-uniform d_ff per layer is permitted (HF save_pretrained handles it;
    llama.cpp conversion patches support heterogeneous layer shapes).
    """
    per_layer = defaultdict(list)
    for u in pruned_units:
        if u.kind == "channel":
            per_layer[u.layer].append(u.index)

    removed_per_layer = {}
    layers = list(info.layer_list)

    for l_idx, dead_channels in per_layer.items():
        layer = layers[l_idx]
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gate = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        down = getattr(mlp, "down_proj", None)
        if gate is None or up is None or down is None:
            continue  # MoE or non-standard MLP — skip (expert path handles it)

        d_ff = gate.weight.shape[0]
        dead_set = set(dead_channels)
        alive_idx = torch.tensor(
            [i for i in range(d_ff) if i not in dead_set],
            dtype=torch.long, device=gate.weight.device,
        )
        if alive_idx.numel() == d_ff:
            continue
        if alive_idx.numel() == 0:
            # Whole MLP dead — leave as zeros rather than produce empty tensors
            # (downstream code can't handle 0-dim Linear layers)
            continue

        with torch.no_grad():
            gate.weight.data = gate.weight.data[alive_idx].clone()
            if gate.bias is not None:
                gate.bias.data = gate.bias.data[alive_idx].clone()
            gate.out_features = alive_idx.numel()

            up.weight.data = up.weight.data[alive_idx].clone()
            if up.bias is not None:
                up.bias.data = up.bias.data[alive_idx].clone()
            up.out_features = alive_idx.numel()

            down.weight.data = down.weight.data[:, alive_idx].clone()
            down.in_features = alive_idx.numel()
            # down.bias is d_model — do NOT slice (preserves mean_replace absorption)

        removed_per_layer[l_idx] = d_ff - alive_idx.numel()
        if verbose:
            print(f"  channel compact L{l_idx:>2}: {d_ff} → {alive_idx.numel()} "
                  f"({d_ff - alive_idx.numel()} removed)")

    return removed_per_layer


# ---------------------------------------------------------------------------
# Head compaction (GQA-aware)
# ---------------------------------------------------------------------------


def _compact_heads(
    model: nn.Module, info: ModelInfo, pruned_units: list, *, verbose: bool = True,
) -> dict:
    """Physically remove pruned attention heads from Q/K/V/O projections.

    GQA correctness: attention kernels require `n_q_heads % n_kv_heads == 0`.
    We preserve this invariant by compacting in whole-KV-group increments:
    a KV-group (and all its Q heads + the shared KV head) is removed only
    when every Q head in the group was pruned. Partially-pruned groups stay
    intact (zeroed Q heads still matmul — acceptable; the compute waste is
    bounded by KV-group size).

    Updates attn.num_attention_heads, attn.num_key_value_heads.
    Skips layers with non-standard GQA shapes (conservative).
    """
    per_layer = defaultdict(list)
    for u in pruned_units:
        if u.kind == "head":
            per_layer[u.layer].append(u.index)

    removed_per_layer = {}
    layers = list(info.layer_list)

    for l_idx, dead_heads in per_layer.items():
        layer = layers[l_idx]
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is None:
            continue
        q_proj = getattr(attn, "q_proj", None)
        k_proj = getattr(attn, "k_proj", None)
        v_proj = getattr(attn, "v_proj", None)
        o_proj = info.get_o_proj(layer)
        if q_proj is None or k_proj is None or v_proj is None or o_proj is None:
            continue

        hd = info.get_head_dim(layer)
        n_q_heads = info.get_num_heads(layer)
        n_kv_heads = k_proj.weight.shape[0] // hd
        if n_kv_heads <= 0 or n_q_heads % n_kv_heads != 0:
            continue
        group_size = n_q_heads // n_kv_heads

        dead_set = set(dead_heads)
        # KV group k is fully-dead iff every Q head k*group_size..(k+1)*group_size-1 is dead
        fully_dead_groups = [
            k for k in range(n_kv_heads)
            if all((k * group_size + j) in dead_set for j in range(group_size))
        ]
        if not fully_dead_groups:
            continue  # no complete groups dead → cannot compact this layer safely

        alive_kv = [k for k in range(n_kv_heads) if k not in set(fully_dead_groups)]
        # Alive Q heads come from alive KV groups only (preserves divisibility)
        alive_q = [k * group_size + j for k in alive_kv for j in range(group_size)]

        device = q_proj.weight.device
        q_alive_rows = torch.tensor(
            [h * hd + i for h in alive_q for i in range(hd)],
            dtype=torch.long, device=device,
        )
        kv_alive_rows = torch.tensor(
            [k * hd + i for k in alive_kv for i in range(hd)],
            dtype=torch.long, device=device,
        )
        o_alive_cols = q_alive_rows

        with torch.no_grad():
            q_proj.weight.data = q_proj.weight.data[q_alive_rows].clone()
            if q_proj.bias is not None:
                q_proj.bias.data = q_proj.bias.data[q_alive_rows].clone()
            q_proj.out_features = q_alive_rows.numel()

            k_proj.weight.data = k_proj.weight.data[kv_alive_rows].clone()
            if k_proj.bias is not None:
                k_proj.bias.data = k_proj.bias.data[kv_alive_rows].clone()
            k_proj.out_features = kv_alive_rows.numel()

            v_proj.weight.data = v_proj.weight.data[kv_alive_rows].clone()
            if v_proj.bias is not None:
                v_proj.bias.data = v_proj.bias.data[kv_alive_rows].clone()
            v_proj.out_features = kv_alive_rows.numel()

            o_proj.weight.data = o_proj.weight.data[:, o_alive_cols].clone()
            o_proj.in_features = o_alive_cols.numel()

            if hasattr(attn, "num_attention_heads"):
                attn.num_attention_heads = len(alive_q)
            if hasattr(attn, "num_heads"):
                attn.num_heads = len(alive_q)
            if hasattr(attn, "num_key_value_heads"):
                attn.num_key_value_heads = len(alive_kv)
            # Llama-family attention also caches `head_dim` and `num_key_value_groups`
            if hasattr(attn, "num_key_value_groups"):
                attn.num_key_value_groups = len(alive_q) // max(len(alive_kv), 1)

        removed_per_layer[l_idx] = n_q_heads - len(alive_q)
        if verbose:
            print(f"  head compact L{l_idx:>2}: Q {n_q_heads}→{len(alive_q)}, "
                  f"KV {n_kv_heads}→{len(alive_kv)} "
                  f"({len(fully_dead_groups)} whole KV-groups removed)")

    return removed_per_layer


# ---------------------------------------------------------------------------
# Layer compaction — physically pop residual-identity layers from the stack
# ---------------------------------------------------------------------------
#
# Unlike channel compaction (which creates per-layer variable intermediate_size
# and breaks upstream llama.cpp), layer compaction is GGUF-SAFE: n_layers is
# a scalar in every model config, so popping whole layers just shortens the
# decoder stack. Every surviving layer keeps its original shape.


def _find_decoder_layer_module_list(model: nn.Module, info: ModelInfo) -> tuple:
    """Locate the ModuleList that owns info.layer_list, plus its parent.

    HF conventions:
      LLaMA/Qwen/Mistral/SmolLM:  model.model.layers
      GPT-2:                       model.transformer.h
      some MoE: same as LLaMA plus a router

    Returns (parent_module, attr_name) such that
    getattr(parent, attr_name) is the ModuleList of decoder layers, or
    (None, None) if we can't find it.
    """
    current_layers = list(info.layer_list)
    if not current_layers:
        return None, None
    first_layer = current_layers[0]

    def _find(module, path=""):
        for name, child in module.named_children():
            full = f"{path}.{name}" if path else name
            if isinstance(child, nn.ModuleList) and len(child) > 0 and child[0] is first_layer:
                return module, name
            result = _find(child, full)
            if result[0] is not None:
                return result
        return None, None

    return _find(model)


def _compact_layers(
    model: nn.Module, info: ModelInfo, pruned_units: list, *, verbose: bool = True,
) -> dict:
    """Physically remove decoder layers marked as residual-identity.

    A layer counts as ablated when its o_proj.weight AND mlp.down_proj.weight
    are both zero — its net contribution to the residual stream is already
    zero, so removing it is mathematically equivalent to leaving it in.

    Uses the pruned_units list first (authoritative), falls back to direct
    detection for any other zero-write layers.
    """
    layers_marked_by_log = {u.layer for u in pruned_units if u.kind == "layer"}

    layers = list(info.layer_list)
    ablated = []
    for l_idx, layer in enumerate(layers):
        if l_idx in layers_marked_by_log:
            ablated.append(l_idx)
            continue
        o_proj = info.get_o_proj(layer)
        mlp = getattr(layer, "mlp", None)
        if o_proj is None or mlp is None:
            continue
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None:
            continue
        o_norm = float(o_proj.weight.data.abs().max().item())
        d_norm = float(down_proj.weight.data.abs().max().item())
        if o_norm < 1e-6 and d_norm < 1e-6:
            ablated.append(l_idx)

    if not ablated:
        return {"removed": 0}

    parent, attr_name = _find_decoder_layer_module_list(model, info)
    if parent is None or attr_name is None:
        if verbose:
            print(f"  layer compact: could not locate decoder ModuleList "
                  f"({len(ablated)} layers would have been removed)")
        return {"removed": 0, "reason": "ModuleList not found"}

    module_list = getattr(parent, attr_name)
    n_before = len(module_list)
    ablated_set = set(ablated)
    survivors = [m for i, m in enumerate(module_list) if i not in ablated_set]

    new_list = nn.ModuleList(survivors)
    setattr(parent, attr_name, new_list)

    # Update model config so HF save_pretrained writes the new layer count.
    # Most archs expose this as `num_hidden_layers`; some as `n_layer`.
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("num_hidden_layers", "n_layer", "n_layers"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, len(survivors))

        # Per-layer config lists must also be trimmed to match the new
        # layer count. Qwen3 uses `layer_types` (e.g. ["full_attention",
        # ...]) for sliding-window / full-attention markers; Gemma-3 uses
        # `sliding_window_pattern` as an int rather than a list, but some
        # future variants may add per-layer lists.
        #
        # Generic fix: any config attribute whose value is a list/tuple of
        # length n_before is treated as per-layer and trimmed to survivors.
        # Explicit known keys are also handled (defensive against
        # config classes that use non-list containers).
        known_per_layer_attrs = ("layer_types",)
        for attr_name_cfg in list(vars(cfg).keys()):
            if attr_name_cfg.startswith("_"):
                continue
            value = getattr(cfg, attr_name_cfg, None)
            if not isinstance(value, (list, tuple)):
                continue
            if len(value) != n_before:
                continue
            trimmed = [v for i, v in enumerate(value) if i not in ablated_set]
            if isinstance(value, tuple):
                trimmed = tuple(trimmed)
            setattr(cfg, attr_name_cfg, trimmed)
            if verbose:
                print(
                    f"  layer compact: trimmed config.{attr_name_cfg} "
                    f"({n_before} → {len(trimmed)})"
                )
        # Fall-back: explicitly trim any known per-layer attribute that
        # the generic pass missed (e.g. stored under a non-vars path).
        for attr_name_cfg in known_per_layer_attrs:
            value = getattr(cfg, attr_name_cfg, None)
            if (
                isinstance(value, (list, tuple))
                and len(value) == n_before
            ):
                trimmed = [v for i, v in enumerate(value) if i not in ablated_set]
                if isinstance(value, tuple):
                    trimmed = tuple(trimmed)
                setattr(cfg, attr_name_cfg, trimmed)
                if verbose:
                    print(
                        f"  layer compact: trimmed config.{attr_name_cfg} "
                        f"(fallback, {n_before} → {len(trimmed)})"
                    )

    # Reindex surviving layers' layer_idx attribute (attention kernels that
    # cache based on layer index need the new indexing; harmless for kernels
    # that don't).
    for new_idx, layer in enumerate(survivors):
        for loc in (layer, getattr(layer, "self_attn", None),
                    getattr(layer, "attention", None)):
            if loc is not None and hasattr(loc, "layer_idx"):
                try:
                    loc.layer_idx = new_idx
                except Exception:
                    pass

    if verbose:
        print(f"  layer compact: {n_before} → {len(survivors)} layers "
              f"({len(ablated)} removed: {ablated})")

    return {"removed": len(ablated), "kept": len(survivors),
            "removed_indices": ablated}


# ---------------------------------------------------------------------------
# Expert compaction (delegates to existing moe module)
# ---------------------------------------------------------------------------


def _compact_experts(
    model: nn.Module, info: ModelInfo, pruned_units: list, *, verbose: bool = True,
) -> int:
    try:
        from clr_optimize.moe import compact_moe_experts
    except Exception:
        return 0
    has_expert_prunes = any(u.kind == "expert" for u in pruned_units)
    if not has_expert_prunes:
        return 0
    result = compact_moe_experts(model, info, verbose=verbose)
    if not isinstance(result, dict) or result.get("skipped"):
        return 0
    return result.get("n_removed", 0) if "n_removed" in result else 0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def compact_continuous_clr_pruned_units(
    model: nn.Module,
    info: ModelInfo,
    pruned_units: list,
    *,
    verbose: bool = True,
) -> CompactionResult:
    """Physically remove zeroed dimensions from model weights.

    Walks the continuous-CLR result's units_log and compacts each kind:
      channel  → physical row/column removal in MLP
      head     → physical row/column removal in attention (GQA-aware)
      expert   → delegates to compact_moe_experts
      qk_pair  → skipped (breaks RoPE in surviving pairs)

    Must be called on a model whose pruned units are already zeroed (i.e.,
    after continuous_clr_compress returns). Mutates the model in place.

    Returns CompactionResult with per-kind counts and param delta.
    """
    params_before = _count_params(model)

    if verbose:
        print("=" * 70)
        print("COMPACTION: physical removal of zeroed dimensions")
        print("=" * 70)

    qk_pair_count = sum(1 for u in pruned_units if u.kind == "qk_pair")

    # Do non-layer compactions first (they work on per-layer data that would
    # break if we renumbered layers first), then compact layers.
    channels_removed = _compact_channels(model, info, pruned_units, verbose=verbose)
    heads_removed = _compact_heads(model, info, pruned_units, verbose=verbose)
    experts_removed = _compact_experts(model, info, pruned_units, verbose=verbose)
    layers_info = _compact_layers(model, info, pruned_units, verbose=verbose)
    layers_removed = layers_info.get("removed_indices", [])

    params_after = _count_params(model)
    ratio = params_before / max(params_after, 1)

    if verbose:
        tot_ch = sum(channels_removed.values())
        tot_hd = sum(heads_removed.values())
        print()
        print(f"  Channels removed: {tot_ch} across {len(channels_removed)} layers")
        print(f"  Heads removed:    {tot_hd} across {len(heads_removed)} layers")
        print(f"  Layers removed:   {len(layers_removed)} (indices {layers_removed})")
        print(f"  Experts removed:  {experts_removed}")
        print(f"  QK pairs skipped: {qk_pair_count} (no physical compaction)")
        print(f"  Params: {params_before/1e9:.3f}B → {params_after/1e9:.3f}B "
              f"(compaction ratio {ratio:.2f}×)")

    return CompactionResult(
        channels_removed_per_layer=channels_removed,
        heads_removed_per_layer=heads_removed,
        layers_removed=layers_removed,
        experts_removed=experts_removed,
        qk_pairs_skipped=qk_pair_count,
        params_before=params_before,
        params_after=params_after,
        compression_ratio=ratio,
    )
