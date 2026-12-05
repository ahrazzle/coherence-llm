"""Residual Stream Reduction via Fiber-Bundle-Guided Weight Absorption.

Implements SliceGPT-style dimension reduction but with fiber-bundle-derived
target dimensions instead of PCA variance thresholds.

The key insight: d_total = exp(H_Shannon) from the activation spectrum gives
the safe dimension that preserves both the coupling manifold (base space)
and the routing paths through nonlinear operations (fiber).

The absorption trick: instead of runtime projection hooks, bake the projection
matrices into the adjacent weight matrices. The result is a model that
natively operates at reduced dimension d_total < d_model with zero runtime
overhead from the projection itself.

Weight transformations:
  Given projection P [d_total, d_model] (rows = kept directions):
  - W_Q_new = W_Q @ P^T           [head_dim, d_total]
  - W_K_new = W_K @ P^T           [head_dim, d_total]
  - W_V_new = W_V @ P^T           [head_dim, d_total]
  - W_O_new = P @ W_O             [d_total, head_dim]
  - W_up_new = W_up @ P^T         [d_ff, d_total]
  - W_gate_new = W_gate @ P^T     [d_ff, d_total]
  - W_down_new = P @ W_down       [d_total, d_ff]
  - LN_gamma_new = P @ diag(gamma) @ P^T  → simplified to gamma[kept_dims]
  - embed_new = embed @ P^T       [vocab, d_total]
  - unembed_new = P @ unembed     [d_total, vocab]

The residual connection x_{l+1} = x_l + f(x_l) works at any dimension.
LayerNorm at reduced dimension is just mean/std over d_total features.

Reference: SliceGPT (Ashkboos et al., 2024) for the absorption technique.
Our contribution: fiber-bundle-derived d_total instead of PCA variance.
"""

from __future__ import annotations
import time
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import numpy as np

from clr_optimize.model_info import ModelInfo
from clr_optimize.wilson import measure_manifold_fiber, d_total_from_spectrum


@dataclass
class SliceResult:
    """Results from residual stream reduction."""
    d_model_original: int
    d_total: int
    compression_ratio: float
    per_layer_dtotal: dict[int, int] = field(default_factory=dict)
    n_weights_before: int = 0
    n_weights_after: int = 0
    slice_time: float = 0.0


def compute_global_projection(
    fiber_results: dict[int, dict],
    d_model: int,
    strategy: str = "uniform",
) -> tuple[torch.Tensor, int]:
    """Compute the global projection matrix P from fiber bundle analysis.

    Args:
        fiber_results: per-layer fiber bundle measurements from measure_manifold_fiber
        d_model: original model dimension
        strategy:
            "uniform" — use the max d_total across all layers (safest)
            "average" — use the mean d_total
            "conservative" — use the 75th percentile d_total

    Returns:
        P: projection matrix [d_total, d_model]
        d_total: chosen dimension
    """
    dtotals = [f["d_total_int"] for f in fiber_results.values()]

    if strategy == "uniform":
        d_total = max(dtotals)
    elif strategy == "average":
        d_total = int(np.ceil(np.mean(dtotals)))
    elif strategy == "conservative":
        d_total = int(np.ceil(np.percentile(dtotals, 75)))
    else:
        d_total = int(strategy)  # allow explicit integer

    d_total = min(d_total, d_model)

    # Build the global projection from the layer with the richest spectrum
    # (gives the most representative basis)
    best_layer = max(fiber_results.keys(),
                     key=lambda l: fiber_results[l]["d_total_int"])
    Vh = fiber_results[best_layer]["Vh"]  # [max_k, d_model]

    P = Vh[:d_total].float()  # [d_total, d_model]

    return P, d_total


def absorb_projection_into_layer(
    layer: nn.Module,
    info: ModelInfo,
    P: torch.Tensor,
    layer_idx: int,
) -> dict:
    """Absorb projection P into all weight matrices of a single layer.

    After absorption, the layer operates at d_total instead of d_model.
    P has shape [d_total, d_model].

    Returns dict with transformation stats.
    """
    d_total = P.shape[0]
    d_model = P.shape[1]
    Pt = P.T  # [d_model, d_total]
    stats = {"layer": layer_idx, "transforms": []}

    # --- Attention projections ---
    attn = info._get_attn(layer)
    if attn is not None:
        # Q, K, V: read from residual → transform input side
        for proj_name in ["q_proj", "k_proj", "v_proj"]:
            if hasattr(attn, proj_name):
                proj = getattr(attn, proj_name)
                W = proj.weight.data  # [out_dim, d_model]
                # New: [out_dim, d_total] = [out_dim, d_model] @ [d_model, d_total]
                W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
                proj.weight = nn.Parameter(W_new, requires_grad=False)
                if proj.bias is not None:
                    pass  # bias doesn't change dimension
                stats["transforms"].append(
                    f"{proj_name}: [{W.shape[0]},{W.shape[1]}] → [{W_new.shape[0]},{W_new.shape[1]}]")

        # Fused QKV (GPT-2 c_attn)
        if hasattr(attn, "c_attn"):
            W = attn.c_attn.weight.data
            # GPT-2 Conv1D: [d_model, 3*d_model] → [d_total, 3*d_model]
            # or Linear: [3*d_model, d_model] → [3*d_model, d_total]
            if W.shape[0] == d_model:
                # Conv1D format: input dim is rows
                W_new = (P.to(W.device).float() @ W.float()).to(W.dtype)
                attn.c_attn.weight = nn.Parameter(W_new, requires_grad=False)
                if attn.c_attn.bias is not None:
                    pass  # bias is in output space, unchanged
            else:
                # Linear format: input dim is columns
                W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
                attn.c_attn.weight = nn.Parameter(W_new, requires_grad=False)
            stats["transforms"].append(f"c_attn: [{W.shape[0]},{W.shape[1]}] → [{W_new.shape[0]},{W_new.shape[1]}]")

        # O-proj: writes to residual → transform output side
        o_proj = info.get_o_proj(layer)
        if o_proj is not None:
            W = o_proj.weight.data  # [d_model, head_dim*n_heads]
            # New: [d_total, head_dim*n_heads] = P @ W
            if W.shape[0] == d_model:
                W_new = (P.to(W.device).float() @ W.float()).to(W.dtype)
            else:
                # Transposed convention
                W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
            o_proj.weight = nn.Parameter(W_new, requires_grad=False)
            if o_proj.bias is not None:
                b = o_proj.bias.data  # [d_model]
                b_new = (P.to(b.device).float() @ b.float()).to(b.dtype)
                o_proj.bias = nn.Parameter(b_new, requires_grad=False)
            stats["transforms"].append(f"o_proj: → [{W_new.shape[0]},{W_new.shape[1]}]")

            # GPT-2 c_proj (same as o_proj)
            if hasattr(attn, "c_proj") and o_proj is attn.c_proj:
                pass  # already handled

    # --- MLP projections ---
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        # up/gate: read from residual
        for proj_name in ["up_proj", "gate_proj"]:
            if hasattr(mlp, proj_name):
                proj = getattr(mlp, proj_name)
                W = proj.weight.data  # [d_ff, d_model]
                W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
                proj.weight = nn.Parameter(W_new, requires_grad=False)
                stats["transforms"].append(f"mlp.{proj_name}: → [{W_new.shape[0]},{W_new.shape[1]}]")

        # GPT-2 c_fc
        if hasattr(mlp, "c_fc"):
            W = mlp.c_fc.weight.data
            if W.shape[0] == d_model:
                W_new = (P.to(W.device).float() @ W.float()).to(W.dtype)
            else:
                W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
            mlp.c_fc.weight = nn.Parameter(W_new, requires_grad=False)
            stats["transforms"].append(f"mlp.c_fc: → [{W_new.shape[0]},{W_new.shape[1]}]")

        # down: writes to residual
        if hasattr(mlp, "down_proj"):
            W = mlp.down_proj.weight.data  # [d_model, d_ff]
            W_new = (P.to(W.device).float() @ W.float()).to(W.dtype)
            mlp.down_proj.weight = nn.Parameter(W_new, requires_grad=False)
            if mlp.down_proj.bias is not None:
                b = mlp.down_proj.bias.data
                b_new = (P.to(b.device).float() @ b.float()).to(b.dtype)
                mlp.down_proj.bias = nn.Parameter(b_new, requires_grad=False)
            stats["transforms"].append(f"mlp.down_proj: → [{W_new.shape[0]},{W_new.shape[1]}]")

        # GPT-2 c_proj (MLP)
        if hasattr(mlp, "c_proj"):
            W = mlp.c_proj.weight.data
            if W.shape[0] == d_model:
                W_new = (P.to(W.device).float() @ W.float()).to(W.dtype)
            else:
                W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
            mlp.c_proj.weight = nn.Parameter(W_new, requires_grad=False)
            if mlp.c_proj.bias is not None:
                b = mlp.c_proj.bias.data
                if len(b) == d_model:
                    b_new = (P.to(b.device).float() @ b.float()).to(b.dtype)
                    mlp.c_proj.bias = nn.Parameter(b_new, requires_grad=False)
            stats["transforms"].append(f"mlp.c_proj: → [{W_new.shape[0]},{W_new.shape[1]}]")

    # --- LayerNorm ---
    for ln_name in ["input_layernorm", "post_attention_layernorm",
                     "ln_1", "ln_2", "ln_f", "norm"]:
        ln = getattr(layer, ln_name, None)
        if ln is None:
            continue
        if hasattr(ln, "weight") and ln.weight is not None and len(ln.weight) == d_model:
            # Project LN parameters: keep only the d_total directions
            # This is approximate — LN at reduced dim has different statistics
            # but empirically works (SliceGPT validates this)
            gamma = ln.weight.data  # [d_model]
            gamma_new = (P.to(gamma.device).float() @ gamma.float()).to(gamma.dtype)
            ln.weight = nn.Parameter(gamma_new, requires_grad=False)
            if hasattr(ln, "bias") and ln.bias is not None and len(ln.bias) == d_model:
                beta = ln.bias.data
                beta_new = (P.to(beta.device).float() @ beta.float()).to(beta.dtype)
                ln.bias = nn.Parameter(beta_new, requires_grad=False)
            # Update normalized_shape
            if hasattr(ln, "normalized_shape"):
                ln.normalized_shape = (d_total,)
            stats["transforms"].append(f"{ln_name}: [{d_model}] → [{d_total}]")

    return stats


def slice_model(
    model: nn.Module,
    info: ModelInfo,
    fiber_results: dict[int, dict],
    strategy: str = "uniform",
) -> SliceResult:
    """Reduce the residual stream dimension of the entire model.

    This is the main entry point. It:
    1. Computes the global projection matrix P from fiber bundle analysis
    2. Absorbs P into all layer weights
    3. Transforms embeddings and final LayerNorm
    4. Updates model config

    After this, the model natively operates at d_total.
    """
    t0 = time.time()
    d_model = info.d_model

    P, d_total = compute_global_projection(fiber_results, d_model, strategy)
    Pt = P.T

    print(f"\n{'='*70}")
    print(f"RESIDUAL STREAM REDUCTION: {d_model} → {d_total} "
          f"({d_model/d_total:.1f}× compression)")
    print(f"{'='*70}")
    print(f"  Strategy: {strategy}")

    # Count weights before
    n_before = sum(p.numel() for p in model.parameters())

    # Transform each layer
    layers = list(info.layer_list)
    for l_idx, layer in enumerate(layers):
        stats = absorb_projection_into_layer(layer, info, P, l_idx)
        if stats["transforms"]:
            print(f"  L{l_idx:>2}: {len(stats['transforms'])} transforms")

    # Transform embeddings
    # Word embeddings: [vocab, d_model] → [vocab, d_total]
    embed = None
    for name in ["embed_tokens", "wte"]:
        if hasattr(model, "model") and hasattr(model.model, name):
            embed = getattr(model.model, name)
        elif hasattr(model, "transformer") and hasattr(model.transformer, name):
            embed = getattr(model.transformer, name)
        elif hasattr(model, name):
            embed = getattr(model, name)
        if embed is not None:
            break

    if embed is not None and hasattr(embed, "weight"):
        W = embed.weight.data  # [vocab, d_model]
        W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
        embed.weight = nn.Parameter(W_new, requires_grad=False)
        print(f"  Embedding: [{W.shape[0]},{W.shape[1]}] → [{W_new.shape[0]},{W_new.shape[1]}]")

    # Final LayerNorm
    for path in [
        ("model", "norm"),
        ("transformer", "ln_f"),
    ]:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "weight") and obj.weight is not None:
            if len(obj.weight) == d_model:
                gamma = obj.weight.data
                gamma_new = (P.to(gamma.device).float() @ gamma.float()).to(gamma.dtype)
                obj.weight = nn.Parameter(gamma_new, requires_grad=False)
                if hasattr(obj, "bias") and obj.bias is not None and len(obj.bias) == d_model:
                    beta = obj.bias.data
                    beta_new = (P.to(beta.device).float() @ beta.float()).to(beta.dtype)
                    obj.bias = nn.Parameter(beta_new, requires_grad=False)
                if hasattr(obj, "normalized_shape"):
                    obj.normalized_shape = (d_total,)
                print(f"  Final LN: [{d_model}] → [{d_total}]")

    # LM head (unembedding): [vocab, d_model] → [vocab, d_total]
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight"):
        W = lm_head.weight.data
        if W.shape[1] == d_model:
            W_new = (W.float() @ Pt.to(W.device).float()).to(W.dtype)
            lm_head.weight = nn.Parameter(W_new, requires_grad=False)
            print(f"  LM head: [{W.shape[0]},{W.shape[1]}] → [{W_new.shape[0]},{W_new.shape[1]}]")

    n_after = sum(p.numel() for p in model.parameters())
    slice_time = time.time() - t0

    print(f"\n  Parameters: {n_before:,} → {n_after:,} "
          f"({n_after/n_before*100:.1f}%, {n_before/n_after:.1f}× reduction)")
    print(f"  Slice time: {slice_time:.2f}s")

    return SliceResult(
        d_model_original=d_model,
        d_total=d_total,
        compression_ratio=d_model / d_total,
        per_layer_dtotal={l: fiber_results[l]["d_total_int"]
                          for l in fiber_results},
        n_weights_before=n_before,
        n_weights_after=n_after,
        slice_time=slice_time,
    )
