"""Coupling graph construction — inter-head adjacency + Fiedler sensitivity.

Replaces the broken _build_coupling_graph in clr_repair.py. The original had
two bugs that compound on Qwen3-8B:

  1. When d_model == n_heads * head_dim (Qwen3-8B 4096 = 32*128), BOTH axes of
     each proj pass the `shape >= n_heads*head_dim` test. The original code
     picked whichever branch came first, which silently slices the wrong axis
     on `nn.Linear`-convention models.

  2. sparse eigsh with which="SM" on a small-to-medium Laplacian is
     numerically unstable — it routinely fails to converge on smallest-
     magnitude eigenvalues near the null space, raising an exception that
     silently defaulted to λ₂=0 and uniform Fiedler (i.e. zero structural
     weighting for the entire recovery).

This module fixes both: canonical per-head slicing that respects
nn.Linear convention (weight [out, in]), and dense numpy.linalg.eigh which
is rock-solid for N up to ~5000 (our graphs have N = n_layers * n_heads ≤
1500 for typical architectures).

The adjacency rule (corrected):

    A_{(l,h1), (l+1,h2)} = || W_Q[l+1, h2_out_slice] @ W_O[l, :, h1_in_slice] ||_F

  meaning: "strength of the linear path from head h1 at layer l, written
  into the residual via W_O's h1 input-columns, then read by head h2 at
  layer l+1 via W_Q's h2 output-rows." This is the exact gauge-transport
  chain from LT-174 §1, on a per-head coarsening.

Same-layer edge (weaker, kept for graph connectivity):

    A_{(l,h1), (l,h2)} = || W_O[l, :, h1_in_slice]^T @ W_O[l, :, h2_in_slice] ||_F

  measuring overlap in what the two heads write to the residual.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo


def _head_slice_output(W: torch.Tensor, h: int, head_dim: int, n_heads: int) -> torch.Tensor | None:
    """Slice weight matrix W [out, in] by head along the OUTPUT axis.

    Used for q_proj: per-head output rows live on axis 0.
    Returns None if W's output axis doesn't have n_heads*head_dim dims.
    """
    hs, he = h * head_dim, (h + 1) * head_dim
    if W.shape[0] != n_heads * head_dim:
        return None
    return W[hs:he, :]                              # [head_dim, d_in]


def _head_slice_input(W: torch.Tensor, h: int, head_dim: int, n_heads: int) -> torch.Tensor | None:
    """Slice weight matrix W [out, in] by head along the INPUT axis.

    Used for o_proj: per-head input columns live on axis 1.
    Returns None if W's input axis doesn't have n_heads*head_dim dims.
    """
    hs, he = h * head_dim, (h + 1) * head_dim
    if W.shape[1] != n_heads * head_dim:
        return None
    return W[:, hs:he]                              # [d_out, head_dim]


def _extract_slices(
    model: nn.Module, info: ModelInfo
) -> tuple[dict, dict, dict]:
    """Extract per-(layer, head) weight slices for o/q/k projections.

    Returns (o_in_slices, q_out_slices, k_out_slices):
      o_in_slices[(l, h)] = W_O[l][:, h_input_slice]  shape [d_model, head_dim]
      q_out_slices[(l, h)] = W_Q[l][h_output_slice, :] shape [head_dim, d_model]
      k_out_slices[(l, h)] = W_K[l][h_output_slice, :] shape [head_dim_kv, d_model]

    k slices use GQA head-count (n_kv_heads) — None for heads beyond that.
    """
    n_heads = info.n_heads
    head_dim = info.head_dim
    n_kv_heads = info.n_kv_heads
    kv_repeat = n_heads // n_kv_heads            # GQA grouping factor

    o_in_slices = {}
    q_out_slices = {}
    k_out_slices = {}

    for l_idx, layer in enumerate(info.layer_list):
        # O-projection: [d_model, n_heads*head_dim]
        o_proj = info.get_o_proj(layer)
        if o_proj is not None:
            W_O = o_proj.weight.data.detach().float().cpu()
            for h in range(n_heads):
                s = _head_slice_input(W_O, h, head_dim, n_heads)
                if s is not None:
                    o_in_slices[(l_idx, h)] = s

        # Q/K projections via attn_projs (ordered q, k, v, o by get_attn_projs)
        attn = info._get_attn(layer) if hasattr(info, "_get_attn") else getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn is None:
            continue
        q_proj = getattr(attn, "q_proj", None) or getattr(attn, "query", None)
        k_proj = getattr(attn, "k_proj", None) or getattr(attn, "key", None)

        if q_proj is not None and hasattr(q_proj, "weight"):
            W_Q = q_proj.weight.data.detach().float().cpu()
            for h in range(n_heads):
                s = _head_slice_output(W_Q, h, head_dim, n_heads)
                if s is not None:
                    q_out_slices[(l_idx, h)] = s

        if k_proj is not None and hasattr(k_proj, "weight"):
            W_K = k_proj.weight.data.detach().float().cpu()
            # For GQA: K has n_kv_heads output slices, each fed by kv_repeat query heads.
            # We map each query head h → the KV head it reads from: h // kv_repeat.
            for h in range(n_heads):
                kv_h = h // kv_repeat
                s = _head_slice_output(W_K, kv_h, head_dim, n_kv_heads)
                if s is not None:
                    k_out_slices[(l_idx, h)] = s

    return o_in_slices, q_out_slices, k_out_slices


def build_coupling_graph(
    model: nn.Module,
    info: ModelInfo,
    *,
    include_same_layer: bool = True,
    verbose: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Build the inter-head coupling graph and compute Fiedler sensitivity.

    Returns (fiedler_per_head, lambda_2, adj_dense):
      fiedler_per_head: np.ndarray of shape (n_layers * n_heads,) giving
        the Fiedler-sensitivity weighted degree for each head node (sum of
        (v2[i]-v2[j])^2 * A[i,j] over neighbors). Large values = bridge.
      lambda_2: second smallest eigenvalue of the graph Laplacian (first
        non-zero for a connected graph). Measures algebraic connectivity.
      adj_dense: the dense adjacency matrix (for diagnostics).
    """
    n_heads = info.n_heads
    head_dim = info.head_dim
    n_layers = info.n_layers
    N = n_layers * n_heads

    o_in, q_out, _ = _extract_slices(model, info)
    if verbose:
        print(f"  [coupling_graph] slices: o_in={len(o_in)} q_out={len(q_out)} "
              f"expected {n_layers * n_heads} each")

    # Dense adjacency — N is small enough (~1000-1500), dense is fine
    adj = np.zeros((N, N), dtype=np.float64)

    # Cross-layer edges: path from head h1 at layer l to head h2 at layer l+1
    # via o_in[(l,h1)] (d_model × head_dim) and q_out[(l+1,h2)] (head_dim × d_model).
    # The linear transfer matrix is q_out @ o_in = [head_dim, head_dim],
    # its Frobenius norm = coupling strength.
    for l in range(n_layers - 1):
        for h1 in range(n_heads):
            oin = o_in.get((l, h1))
            if oin is None:
                continue
            for h2 in range(n_heads):
                qout = q_out.get((l + 1, h2))
                if qout is None:
                    continue
                # qout [head_dim, d_model] @ oin [d_model, head_dim] -> [head_dim, head_dim]
                transfer = qout @ oin
                w = float(transfer.norm().item())
                i, j = l * n_heads + h1, (l + 1) * n_heads + h2
                adj[i, j] += w
                adj[j, i] += w

    # Same-layer edges: overlap in head write-backs
    if include_same_layer:
        for l in range(n_layers):
            for h1 in range(n_heads):
                oin1 = o_in.get((l, h1))
                if oin1 is None:
                    continue
                for h2 in range(h1 + 1, n_heads):
                    oin2 = o_in.get((l, h2))
                    if oin2 is None:
                        continue
                    # oin1.T @ oin2 -> [head_dim, head_dim]
                    overlap = oin1.t() @ oin2
                    w = float(overlap.norm().item())
                    i, j = l * n_heads + h1, l * n_heads + h2
                    adj[i, j] += w
                    adj[j, i] += w

    # Graph Laplacian L = D - A
    deg = adj.sum(axis=1)
    L = np.diag(deg) - adj

    # Dense eigendecomposition — rock solid for N ≤ ~5000.
    # eigvalsh returns sorted ascending. λ₀ = 0 (always), λ₁ = Fiedler value.
    try:
        evals, evecs = np.linalg.eigh(L)
        # Guard: eigvals can have tiny negative values due to float error
        evals = np.clip(evals, 0.0, None)
        lambda_2 = float(evals[1]) if len(evals) > 1 else 0.0
        v2 = evecs[:, 1] if evecs.shape[1] > 1 else np.ones(N) / np.sqrt(N)
    except Exception as e:
        if verbose:
            print(f"  [coupling_graph] eigh failed: {e}")
        lambda_2 = 0.0
        v2 = np.ones(N) / np.sqrt(N)

    # Fiedler-sensitivity-weighted degree per node
    # fiedler[i] = sum_j (v2[i] - v2[j])^2 * adj[i,j]
    # Vectorized: (v2[:, None] - v2[None, :])^2 * adj, then sum over columns
    diff_sq = (v2[:, None] - v2[None, :]) ** 2
    fiedler = (diff_sq * adj).sum(axis=1)

    if verbose:
        nnz = int((adj > 0).sum())
        n_connected_components = 0
        if lambda_2 > 1e-10:
            n_connected_components = 1
        else:
            # Count zero eigenvalues to count components
            n_connected_components = int((evals < 1e-10).sum())
        print(f"  [coupling_graph] adj nnz={nnz} / {N*N}  "
              f"λ₂={lambda_2:.4e}  components={n_connected_components}  "
              f"fiedler range [{fiedler.min():.3e}, {fiedler.max():.3e}]")

    return fiedler, lambda_2, adj


def fiedler_per_head_dict(
    fiedler_vec: np.ndarray, n_layers: int, n_heads: int
) -> dict[tuple[int, int], float]:
    """Normalize Fiedler sensitivity to [0, 1] and return per (layer, head)."""
    per = {}
    for l in range(n_layers):
        for h in range(n_heads):
            idx = l * n_heads + h
            if idx < len(fiedler_vec):
                per[(l, h)] = float(fiedler_vec[idx])
    if not per:
        return per
    vals = np.array(list(per.values()))
    lo, hi = vals.min(), vals.max()
    rng = max(hi - lo, 1e-8)
    return {k: (v - lo) / rng for k, v in per.items()}
