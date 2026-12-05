"""Uncentered activation-basis projection — the empirical low-l Casimir basis.

Per the fiber bundle paradigm shift (papers/publication/fiber_bundle_compression/
PARADIGM_SHIFT.md §"Casimir modes on the empirical gauge manifold"):

  Trained transformers break SO(d) symmetry. The natural orthogonal basis is
  no longer spherical harmonics; it is the eigenbasis of the empirical
  second-moment matrix of activations — the Laplace-Beltrami operator of the
  data-adapted manifold. Truncating to the top-k principal components is
  precisely Casimir-mode truncation on the broken-gauge slow manifold,
  with the empirical singular values replacing the analytic eigenvalues.

  Key result from PARADIGM_SHIFT §"A small but real bias-handling discovery":
  UNCENTERED (keep the mean direction, it's the l=0 Casimir mode) beats
  centered (factoring out the mean into a bias) by 2-3× on delta at matched
  rank for W_O. The mean direction IS the l=0 mode; taking it out of the
  basis wastes a rank direction.

  For recovery, projecting gradient updates onto the top-k uncentered basis:
    (1) restricts updates to the manifold the model actually uses, so random-
        direction divergence is structurally impossible
    (2) acts as an implicit regularizer (LoRA-like rank constraint) without
        the parameter overhead of adapters
    (3) is the correct gauge-CLR torque direction per the gauge-dressed
        coherence-capital theorem (§7.1 Theorem 7.1)

This module captures those bases per-layer and provides the projection
helper. Capture is one forward pass over a small cal set (~2 batches),
cost negligible relative to recovery iterations.

Mapping per weight-role:
  W_O input basis: captured at o_proj.forward hook input → head-space
    principal directions. Used to project W_O gradient.
  Q/K/V input basis: captured at q_proj.forward hook input → residual-space
    principal directions. Shared by Q, K, V (they all read the same input).
"""
from __future__ import annotations

import gc
import hashlib
from collections import defaultdict
from typing import Literal, Mapping

import numpy as np
import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo
from clr_optimize.shannon_calibration import (
    augment_basis_with_protective_residual,
    derive_sample_seed,
    isolated_rng,
)


BasisRole = Literal["o_in", "qkv_in", "mlp_in"]


def select_stratified_augment_ids(
    sources: Mapping[str, list[torch.Tensor]],
    *,
    n_batches: int,
) -> tuple[list[torch.Tensor], dict]:
    """Round-robin repair-visible basis rows across named sources.

    A flat concatenation followed by ``[:n_batches]`` starves every source
    after the first one. With the default two batches, this selector gives one
    sentinel row and one protective-cache row when both are present. The
    returned manifest records exact source counts and sequence bytes.
    """

    if n_batches <= 0:
        raise ValueError("n_batches must be positive")
    normalized = {
        str(name): list(rows)
        for name, rows in sources.items()
        if rows
    }
    selected: list[torch.Tensor] = []
    selected_records: list[dict] = []
    cursors = {name: 0 for name in normalized}
    while len(selected) < n_batches:
        advanced = False
        for name, rows in normalized.items():
            cursor = cursors[name]
            if cursor >= len(rows):
                continue
            tensor = rows[cursor].detach().cpu().contiguous()
            hasher = hashlib.sha256()
            hasher.update(str(tuple(tensor.shape)).encode("ascii"))
            hasher.update(str(tensor.dtype).encode("ascii"))
            hasher.update(tensor.numpy().tobytes())
            selected.append(rows[cursor])
            selected_records.append(
                {
                    "source": name,
                    "source_index": cursor,
                    "sequence_sha256": hasher.hexdigest(),
                }
            )
            cursors[name] += 1
            advanced = True
            if len(selected) >= n_batches:
                break
        if not advanced:
            break

    selected_by_source = {
        name: sum(
            record["source"] == name
            for record in selected_records
        )
        for name in normalized
    }
    return selected, {
        "selection_spec": "stable-source-round-robin-v1",
        "requested_batches": int(n_batches),
        "available_by_source": {
            name: len(rows) for name, rows in normalized.items()
        },
        "selected_by_source": selected_by_source,
        "selected": selected_records,
    }


@torch.no_grad()
def capture_uncentered_bases(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    *,
    k: int = 64,
    n_batches: int = 2,
    seed: int = 42,
    augment_ids: list[torch.Tensor] | None = None,
    augment_k: int = 0,
    n_batches_augment: int = 2,
    device: torch.device | str | None = None,
    verbose: bool = False,
) -> dict[tuple[int, BasisRole], torch.Tensor]:
    """Capture uncentered second-moment SVD basis for each (layer, role).

    Returns {(layer_idx, role): V}  where V has shape [d_in, k_eff] with
    orthonormal columns spanning the top-k principal subspace of the
    uncentered activation matrix X_l_role. k_eff = min(k, d_in, n_samples).

    Uses the uncentered second-moment SVD (X^T X eigenvectors, equivalently
    right singular vectors of X) so the mean direction (l=0 Casimir mode)
    stays IN the basis.

    ``seed`` controls a local row-subsampling stream per layer/role, so basis
    capture is independent of ambient Torch RNG history.

    If ``augment_ids`` and ``augment_k > 0`` are supplied, the generic basis is
    augmented with up to ``augment_k`` dominant activation modes from the
    repair-visible corpus after removing the generic projection. This is the
    opt-in Shannon knowledge-tail path; held-out gate examples must never be
    passed here.

    Roles captured:
      "o_in"   — o_proj input (head-space, n_heads*head_dim dims)
      "qkv_in" — q_proj input (residual-space, d_model dims);
                 k_proj and v_proj share this basis since they read the
                 same residual stream.
    """
    if device is None:
        device = next(model.parameters()).device

    o_in_captures: dict[int, list[torch.Tensor]] = defaultdict(list)
    qkv_in_captures: dict[int, list[torch.Tensor]] = defaultdict(list)
    mlp_in_captures: dict[int, list[torch.Tensor]] = defaultdict(list)
    def make_hook(store, l, stream_seed):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(stream_seed) & ((1 << 63) - 1))

        def _h(mod, inp, out):
            x = inp[0] if isinstance(inp, tuple) else inp
            x = x.detach().float().cpu()
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            # Subsample for memory — keep up to 512 tokens per layer per batch
            if x.shape[0] > 512:
                idx = torch.randperm(x.shape[0], generator=generator)[:512]
                x = x[idx]
            store[l].append(x)
        return _h

    def register_hooks(
        o_store,
        qkv_store,
        mlp_store,
        *,
        stream_offset: int,
    ):
        hooks = []
        for l_idx, layer in enumerate(info.layer_list):
            o_proj = info.get_o_proj(layer)
            if o_proj is not None:
                hooks.append(o_proj.register_forward_hook(
                    make_hook(
                        o_store,
                        l_idx,
                        seed + stream_offset + 1009 * l_idx + 11,
                    )
                ))
            attn = (getattr(layer, "self_attn", None)
                    or getattr(layer, "attn", None))
            if attn is not None:
                q_proj = getattr(attn, "q_proj", None) or getattr(attn, "query", None)
                if q_proj is not None:
                    hooks.append(q_proj.register_forward_hook(
                        make_hook(
                            qkv_store,
                            l_idx,
                            seed + stream_offset + 1009 * l_idx + 23,
                        )
                    ))
            # MLP input substrate (post-MLP-RMSNorm in models with separate
            # norms like Qwen3 / Llama / Mistral). Captured at gate_proj input.
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                gate_proj = getattr(mlp, "gate_proj", None)
                if gate_proj is not None:
                    hooks.append(gate_proj.register_forward_hook(
                        make_hook(
                            mlp_store,
                            l_idx,
                            seed + stream_offset + 1009 * l_idx + 37,
                        )
                    ))
        return hooks

    o_in_augment: dict[int, list[torch.Tensor]] = defaultdict(list)
    qkv_in_augment: dict[int, list[torch.Tensor]] = defaultdict(list)
    mlp_in_augment: dict[int, list[torch.Tensor]] = defaultdict(list)

    def capture_batches(
        ids,
        n_capture,
        o_store,
        qkv_store,
        mlp_store,
        *,
        stream_offset,
        stream_name,
    ):
        hooks = register_hooks(
            o_store,
            qkv_store,
            mlp_store,
            stream_offset=stream_offset,
        )
        try:
            for batch_index, batch in enumerate(ids[:n_capture]):
                sample_seed = derive_sample_seed(
                    seed + stream_offset,
                    batch_index,
                    stream_name,
                )
                with isolated_rng(sample_seed):
                    _ = model(input_ids=batch.to(device))
        finally:
            for hook in hooks:
                hook.remove()

    was_training = model.training
    model.eval()
    try:
        capture_batches(
            cal_ids,
            n_batches,
            o_in_captures,
            qkv_in_captures,
            mlp_in_captures,
            stream_offset=0,
            stream_name="generic-casimir",
        )
        if augment_ids and augment_k > 0:
            capture_batches(
                augment_ids,
                n_batches_augment,
                o_in_augment,
                qkv_in_augment,
                mlp_in_augment,
                stream_offset=1_000_003,
                stream_name="protective-casimir",
            )
    finally:
        model.train(was_training)

    bases: dict[tuple[int, BasisRole], torch.Tensor] = {}

    def _svd_basis(chunks: list[torch.Tensor], k_req: int) -> torch.Tensor | None:
        if not chunks:
            return None
        X = torch.cat(chunks, dim=0)                # [N, d]
        if X.shape[0] < 2:
            return None
        # Uncentered second moment: M = X^T @ X / N
        # Equivalently: right singular vectors of X
        try:
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
            # Vh shape: [min(N, d), d]. Columns of V (rows of Vh) are
            # the right singular vectors we want.
            k_eff = min(k_req, Vh.shape[0])
            return Vh[:k_eff].t().contiguous()       # [d, k_eff]
        except Exception:
            return None

    def finalize_role(
        role: BasisRole,
        captures: dict[int, list[torch.Tensor]],
        augment: dict[int, list[torch.Tensor]],
    ) -> None:
        for l, chunks in captures.items():
            V = _svd_basis(chunks, k)
            if V is None:
                continue
            added_rank = 0
            if augment_k > 0 and augment.get(l):
                X_tail = torch.cat(augment[l], dim=0)
                augmented = augment_basis_with_protective_residual(
                    V,
                    X_tail,
                    max_extra_rank=augment_k,
                )
                V = augmented.basis
                added_rank = augmented.added_rank
            bases[(l, role)] = V
            if verbose:
                suffix = f" (+{added_rank} protective)" if added_rank else ""
                print(
                    f"  [basis] L{l} {role}: "
                    f"[{V.shape[0]}, {V.shape[1]}]{suffix}"
                )

    finalize_role("o_in", o_in_captures, o_in_augment)
    finalize_role("qkv_in", qkv_in_captures, qkv_in_augment)
    finalize_role("mlp_in", mlp_in_captures, mlp_in_augment)

    # Clear capture tensors to free memory
    o_in_captures.clear()
    qkv_in_captures.clear()
    mlp_in_captures.clear()
    o_in_augment.clear()
    qkv_in_augment.clear()
    mlp_in_augment.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return bases


def param_role(name: str) -> BasisRole | None:
    """Map a parameter name to the basis role of its INPUT space.

    o_proj reads head-space   -> "o_in"
    q/k/v_proj read residual  -> "qkv_in"
    anything else             -> None (no projection, raw gradient)
    """
    if "o_proj" in name:
        return "o_in"
    if any(x in name for x in ("q_proj", "k_proj", "v_proj")):
        return "qkv_in"
    return None


def project_gradient_through_basis(
    grad: torch.Tensor,
    V: torch.Tensor,
) -> torch.Tensor:
    """Project a gradient onto the top-k principal subspace of its input.

    For a weight W of shape [d_out, d_in], the gradient has shape [d_out, d_in].
    We want to restrict W's updates to directions the activations actually
    excite. That's achieved by projecting the input-axis (columns) onto the
    span of V, where V is [d_in, k] with orthonormal columns.

    Projection formula:
      grad_proj = grad @ (V @ V.T)     -- but we never materialize VV^T

    Implementation:
      grad_proj = (grad @ V) @ V.T     -- O(d_out * d_in * k) flops

    Returns the projected gradient in the same dtype/device as `grad`.
    If shapes are incompatible, returns the gradient unchanged.
    """
    if V is None:
        return grad
    d_in = grad.shape[1]
    if V.shape[0] != d_in:
        return grad                                  # shape mismatch, skip
    V_dev = V.to(device=grad.device, dtype=grad.dtype)
    temp = grad @ V_dev                              # [d_out, k]
    return temp @ V_dev.t()                          # [d_out, d_in]


def project_gradient_through_basis_axis(
    grad: torch.Tensor,
    V: torch.Tensor,
    axis: int,
) -> torch.Tensor:
    """Project the gradient on the specified axis through Casimir basis V.

    Generalizes `project_gradient_through_basis` (cols-only) to factored
    shapes where the d_model substrate axis can be rows. Used by Option B
    on `BilinearFactoredMLP.U`, `ClusterSharedLinear.cluster_U` (Q-side,
    rows are d_model), and `ClusterSharedLinearO.cluster_U` (O-side,
    cols are d_model).

    axis = 1: project columns (existing behavior).
        grad_proj = (grad @ V) @ V^T,  where V is [grad.shape[1], k]
    axis = 0: project rows.
        grad_proj = V @ (V^T @ grad),  where V is [grad.shape[0], k]

    Returns the projected gradient. Falls back to identity on shape
    mismatch (preserves original gradient direction in that case so
    no surprise damage from misconfiguration).
    """
    if V is None:
        return grad
    if axis == 1:
        if V.shape[0] != grad.shape[1]:
            return grad
        V_dev = V.to(device=grad.device, dtype=grad.dtype)
        return (grad @ V_dev) @ V_dev.t()
    if axis == 0:
        if V.shape[0] != grad.shape[0]:
            return grad
        V_dev = V.to(device=grad.device, dtype=grad.dtype)
        return V_dev @ (V_dev.t() @ grad)
    return grad
