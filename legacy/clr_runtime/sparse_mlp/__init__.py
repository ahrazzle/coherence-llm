"""Activation-sparse SwiGLU decode prototype (CLR runtime).

Exact-threshold sparse gated-MLP: given the gate pre-activations for a single
decode token, select the active channel subset and compute only those
columns/rows of the gate/up/down projections.

See docs/analysis/SPARSE_MLP_M1_BENCH_2026-07-08.md for the honest M1 numbers.
"""

from .kernels import (
    dense_swiglu,
    sparse_swiglu_indexed,
    sparse_swiglu_blocked,
    active_mask,
)
from .patch import patch_qwen3_mlp, SparseMLPConfig

__all__ = [
    "dense_swiglu",
    "sparse_swiglu_indexed",
    "sparse_swiglu_blocked",
    "active_mask",
    "patch_qwen3_mlp",
    "SparseMLPConfig",
]
