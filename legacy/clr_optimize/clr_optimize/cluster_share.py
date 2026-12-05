"""Cluster-aware head-group sharing — hybrid ASVD improvement #3.

Implements the paradigm-direct compression lever from
DIMENSIONAL_REDUCTION_ROADMAP Phase 5, improvement #3: heads in the
same PLM cluster (measured by `plm_analysis.measure_head_iphase_local`)
share their Q/K/V read basis. Per-cluster shared U; per-head residual
V. Savings scale with cluster size — heavier clusters get more compact
factoring "for free."

Parameter accounting
====================
A Q projection W_Q: [d_model, n_heads × d_head] has nominal parameter
count n_heads × d_model × d_head. With cluster-shared factoring:
- Cluster c has n_c heads, shared rank r_c.
- Original params (cluster subset): n_c × d_model × d_head
- Factored params: d_model × r_c + n_c × r_c × d_head
  = r_c × (d_model + n_c × d_head)
- Factoring SAVES when r_c < (n_c × d_model × d_head) / (d_model + n_c × d_head).

Example (Qwen3-8B, d_model=4096, d_head=128):
  n_c=4:  r_c < 455
  n_c=8:  r_c < 819
  n_c=16: r_c < 1365
So savings require either tight clusters (r_c small) or large cluster
sizes (n_c > 3-4).

Forward-pass structure
======================
The `ClusterSharedLinear` module is a drop-in replacement for an
`nn.Linear(d_model, n_heads × d_head)` used in Q/K/V projections. It
exposes `.weight` as a computed property (cluster-reassembled dense
matrix) so downstream code reading `weight` for anatomy scans,
quantization, or introspection sees a standard dense tensor. The
forward pass iterates over clusters (Python loop) and applies
per-cluster shared U then per-cluster stacked V, placing results into
the correct head slots.

Calibration entry point
=======================
`materialize_cluster_shared_qkv` takes a model, cluster labels (from
`plm_analysis.measure_head_iphase_local`), per-cluster ranks, and
calibration data; replaces the designated attention projection (q_proj
or k_proj or v_proj, per target argument) with a
`ClusterSharedLinear`. The factoring is activation-weighted — same
eigendecomposition-of-Σ approach as `asvd._asvd_factor_weight`.

Integration notes
=================
Orthogonal to Phase A's `asvd.py::materialize_attn_qo`. Can be stacked
(first cluster-share Q/K/V, then Phase A ASVD on O and any remaining
Q heads), but not yet wired into a combined stage. MVP here: isolated
module + materialization entry point + test harness.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch
from torch import nn

from clr_optimize.model_info import ModelInfo


# ---------------------------------------------------------------------------
# ClusterSharedLinear — shared-U across cluster, per-head V
# ---------------------------------------------------------------------------

class ClusterSharedLinear(nn.Module):
    """Drop-in replacement for Linear(d_model, n_heads × d_head) when
    heads have been clustered into PLM groups.

    Math per cluster c (heads h ∈ c, shared rank r_c):
        U_c : [d_model, r_c]                    — shared across cluster
        V_c : [r_c, n_c · d_head]               — stacked per-head slices
        y_heads_c(x) = x @ U_c @ V_c            — [..., n_c · d_head]

    Stitched back into the full [..., n_heads · d_head] output so
    the module replaces an nn.Linear transparently.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        cluster_labels: Iterable[int],
        cluster_ranks: dict[int, int],
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = int(d_model)
        self.d_head = int(d_head)
        self.n_heads = int(n_heads)
        self.out_features = self.n_heads * self.d_head

        labels = np.asarray(list(cluster_labels), dtype=np.int64)
        if len(labels) != self.n_heads:
            raise ValueError(
                f"cluster_labels length {len(labels)} != n_heads {n_heads}"
            )

        # Group heads by cluster id, preserving stable iteration order.
        self._cluster_heads: dict[int, list[int]] = {}
        for h, c in enumerate(labels.tolist()):
            self._cluster_heads.setdefault(int(c), []).append(int(h))

        kw = {"device": device, "dtype": dtype}

        # Parameters per cluster.
        self.cluster_U = nn.ParameterDict()
        self.cluster_V = nn.ParameterDict()
        self._cluster_ranks: dict[int, int] = {}
        for c, heads in self._cluster_heads.items():
            r_c = int(cluster_ranks[c])
            self._cluster_ranks[c] = r_c
            self.cluster_U[str(c)] = nn.Parameter(
                torch.zeros(self.in_features, r_c, **kw)
            )
            self.cluster_V[str(c)] = nn.Parameter(
                torch.zeros(r_c, len(heads) * self.d_head, **kw)
            )

        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, **kw))
        else:
            self.register_parameter("bias", None)

    # ------------------------------------------------------------------
    # Interface for drop-in Linear replacement
    # ------------------------------------------------------------------

    @property
    def weight(self) -> torch.Tensor:
        """Effective [out_features, in_features] dense view (computed).

        Not an nn.Parameter — downstream code that reads `.weight` for
        anatomy scans or wquant should treat as read-only.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        W = torch.zeros(
            self.out_features, self.in_features, device=device, dtype=dtype
        )
        for c, heads in self._cluster_heads.items():
            U = self.cluster_U[str(c)]  # [d_model, r_c]
            V = self.cluster_V[str(c)]  # [r_c, n_c · d_head]
            block = (V.T @ U.T)         # [n_c · d_head, d_model]
            for i, h in enumerate(heads):
                src_s = i * self.d_head
                src_e = src_s + self.d_head
                dst_s = h * self.d_head
                dst_e = dst_s + self.d_head
                W[dst_s:dst_e, :] = block[src_s:src_e, :]
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *lead, d_in = x.shape
        if d_in != self.in_features:
            raise RuntimeError(
                f"ClusterSharedLinear: expected input dim {self.in_features}, "
                f"got {d_in}"
            )

        # Build output in the canonical [..., n_heads · d_head] shape,
        # then scatter per-cluster block outputs into head slots.
        out = x.new_zeros(*lead, self.out_features)
        for c, heads in self._cluster_heads.items():
            U = self.cluster_U[str(c)]                 # [d_model, r_c]
            V = self.cluster_V[str(c)]                 # [r_c, n_c · d_head]
            latent = x @ U                             # [..., r_c]
            projected = latent @ V                     # [..., n_c · d_head]
            for i, h in enumerate(heads):
                src_s = i * self.d_head
                src_e = src_s + self.d_head
                dst_s = h * self.d_head
                dst_e = dst_s + self.d_head
                out[..., dst_s:dst_e] = projected[..., src_s:src_e]

        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        cluster_summary = ", ".join(
            f"c{c}:n{len(h)}×r{self._cluster_ranks[c]}"
            for c, h in sorted(self._cluster_heads.items())
        )
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"n_heads={self.n_heads}, d_head={self.d_head}, "
            f"bias={self.bias is not None}; clusters=[{cluster_summary}]"
        )

    # ------------------------------------------------------------------
    # Parameter accounting
    # ------------------------------------------------------------------

    def param_count(self) -> int:
        total = 0
        for c, heads in self._cluster_heads.items():
            r_c = self._cluster_ranks[c]
            total += self.in_features * r_c + r_c * len(heads) * self.d_head
        if self.bias is not None:
            total += self.out_features
        return total


# ---------------------------------------------------------------------------
# Activation-weighted cluster factoring
# ---------------------------------------------------------------------------

def _cluster_factor(
    W: torch.Tensor,            # [out, in] full Linear weight
    X: torch.Tensor,            # [N, in] calibration input activations
    cluster_heads: dict[int, list[int]],
    cluster_ranks: dict[int, int],
    d_head: int,
    eps: float = 1e-5,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Activation-weighted shared-U factoring per PLM cluster.

    For each cluster c:
      - Collect head-row slices W_c = W[cluster rows, :] — [n_c·d_head, d_model]
      - Min over rank r_c of  ||X W_c^T − X (U_c @ V_c)^T||_F
      - Returns (U_c [d_model, r_c], V_c [r_c, n_c·d_head])
    """
    out_dim, in_dim = W.shape
    device = "cpu"  # CPU eigh + SVD — matches asvd.py convention
    N = X.shape[0]

    X_f = X.to(torch.float32).to(device)
    Sigma = (X_f.T @ X_f) / max(N, 1)
    Sigma = 0.5 * (Sigma + Sigma.T)
    try:
        eigvals, eigvecs = torch.linalg.eigh(Sigma)
    except torch._C._LinAlgError:
        # Fallback: unweighted SVD.
        eigvals = None
        eigvecs = None

    if eigvals is not None:
        eigvals = torch.flip(eigvals, dims=[0])
        eigvecs = torch.flip(eigvecs, dims=[1])
        max_eig = eigvals[0].abs().clamp(min=1e-30)
        eig_floor = (eps * max_eig).item()
        eigvals_c = eigvals.clamp(min=eig_floor)
        sqrt_D = eigvals_c.sqrt()
        inv_sqrt_D = 1.0 / sqrt_D
        L = eigvecs * sqrt_D.unsqueeze(0)            # [in, in]
        L_inv = inv_sqrt_D.unsqueeze(-1) * eigvecs.T  # [in, in]
    else:
        L = None
        L_inv = None

    W_f = W.to(torch.float32).to(device)

    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for c, heads in cluster_heads.items():
        # Build block W_c by stacking head-row slices.
        n_c = len(heads)
        W_c_rows = torch.zeros(n_c * d_head, in_dim, dtype=torch.float32, device=device)
        for i, h in enumerate(heads):
            s = h * d_head
            W_c_rows[i * d_head:(i + 1) * d_head, :] = W_f[s:s + d_head, :]

        if L is not None:
            W_L = W_c_rows @ L                    # [n_c*d_head, in]
            try:
                U, S, Vh = torch.linalg.svd(W_L, full_matrices=False)
            except torch._C._LinAlgError:
                U, S, Vh = torch.linalg.svd(W_c_rows, full_matrices=False)
                inv_used = False
            else:
                inv_used = True
        else:
            U, S, Vh = torch.linalg.svd(W_c_rows, full_matrices=False)
            inv_used = False

        r_c = min(cluster_ranks[c], len(S))
        U_k = U[:, :r_c]                          # [n_c*d_head, r_c]
        S_k = S[:r_c]
        Vh_k = Vh[:r_c, :]                        # [r_c, in]

        sqrt_S = S_k.sqrt()
        # B (= "V_c" for head stack) : [r_c, n_c*d_head]
        V_c = (U_k * sqrt_S.unsqueeze(0)).T       # [r_c, n_c*d_head]
        # A (= "U_c" shared basis) : [in, r_c]
        if inv_used:
            U_c = (sqrt_S.unsqueeze(1) * (Vh_k @ L_inv)).T   # [in, r_c]
        else:
            U_c = (sqrt_S.unsqueeze(1) * Vh_k).T             # [in, r_c]

        # Sanity on shapes.
        assert U_c.shape == (in_dim, r_c), (U_c.shape, in_dim, r_c)
        assert V_c.shape == (r_c, n_c * d_head), (V_c.shape, r_c, n_c, d_head)

        results[c] = (U_c, V_c)

    return results


# ---------------------------------------------------------------------------
# Materialization entry point
# ---------------------------------------------------------------------------

@dataclass
class ClusterShareResult:
    layer: int
    target: str                    # "q_proj" / "k_proj" / "v_proj"
    n_clusters: int
    cluster_sizes: dict[int, int]
    cluster_ranks: dict[int, int]
    total_orig_params: int
    total_factored_params: int
    param_savings_frac: float
    saves: bool


def materialize_cluster_shared_attn_linear(
    parent: nn.Module,
    attr_name: str,
    X: torch.Tensor,
    cluster_labels: Iterable[int],
    cluster_ranks: dict[int, int],
    n_heads: int,
    d_head: int,
) -> ClusterShareResult:
    """Replace parent.<attr_name> (an nn.Linear) with a ClusterSharedLinear.

    Parameters
    ----------
    parent
        The attention module whose q_proj/k_proj/v_proj is being replaced.
    attr_name
        Attribute name on ``parent`` (e.g., ``"q_proj"``). Must be an
        ``nn.Linear`` of shape ``[n_heads × d_head, d_model]``.
    X
        Calibration input activations, shape ``[N, d_model]``.
    cluster_labels
        Iterable of length ``n_heads`` assigning each head to a cluster id.
    cluster_ranks
        Dict mapping ``cluster id → rank_c``. Missing clusters default
        to the full head-row dimension.
    n_heads, d_head
        Architecture dims.
    """
    linear: nn.Linear = getattr(parent, attr_name)
    device = linear.weight.device
    dtype = linear.weight.dtype
    out_dim, in_dim = linear.weight.shape

    expected_out = n_heads * d_head
    if out_dim != expected_out:
        raise RuntimeError(
            f"{attr_name}: weight out_dim {out_dim} != n_heads×d_head {expected_out}"
        )

    labels = list(cluster_labels)
    cluster_heads: dict[int, list[int]] = {}
    for h, c in enumerate(labels):
        cluster_heads.setdefault(int(c), []).append(int(h))
    # Guarantee every cluster has a rank; default to max-rank (no save).
    for c, heads in cluster_heads.items():
        if c not in cluster_ranks:
            cluster_ranks[c] = min(in_dim, len(heads) * d_head)

    factored = _cluster_factor(
        linear.weight.data, X,
        cluster_heads, cluster_ranks, d_head,
    )

    mod = ClusterSharedLinear(
        d_model=in_dim,
        n_heads=n_heads,
        d_head=d_head,
        cluster_labels=labels,
        cluster_ranks=cluster_ranks,
        bias=linear.bias is not None,
        device=device,
        dtype=dtype,
    )
    with torch.no_grad():
        for c, (U_c, V_c) in factored.items():
            mod.cluster_U[str(c)].data = U_c.to(device=device, dtype=dtype)
            mod.cluster_V[str(c)].data = V_c.to(device=device, dtype=dtype)
        if linear.bias is not None:
            mod.bias.data = linear.bias.data.to(device=device, dtype=dtype)

    setattr(parent, attr_name, mod)

    # Accounting.
    orig_params = out_dim * in_dim + (out_dim if linear.bias is not None else 0)
    factored_params = mod.param_count()
    cluster_sizes = {c: len(h) for c, h in cluster_heads.items()}

    return ClusterShareResult(
        layer=-1,   # filled by caller
        target=attr_name,
        n_clusters=len(cluster_heads),
        cluster_sizes=cluster_sizes,
        cluster_ranks=dict(cluster_ranks),
        total_orig_params=int(orig_params),
        total_factored_params=int(factored_params),
        param_savings_frac=float(
            1.0 - factored_params / max(orig_params, 1)
        ),
        saves=factored_params < orig_params,
    )


# ---------------------------------------------------------------------------
# ClusterSharedLinearO — dual geometry for o_proj (head axis on INPUT)
# ---------------------------------------------------------------------------

class ClusterSharedLinearO(nn.Module):
    """Cluster-shared replacement for Linear(n_heads × d_head, d_model), i.e.
    the o_proj that writes from head-space into residual.

    Dual to ClusterSharedLinear: the shared basis (U) lives on the d_model
    OUTPUT side; per-head basis (V) lives on the head-dim INPUT side.

    Math per cluster c (heads h ∈ c, shared rank r_c):
        V_c : [r_c, n_c · d_head]  (per-head stacked; acts on input)
        U_c : [r_c, d_model]       (shared; acts to output)

    Forward pass:
        latent_c = gather_head_slices(x, heads_c) @ V_c.T   # [..., r_c]
        out += latent_c @ U_c                                # [..., d_model]

    Param savings condition (symmetric to Q case):
        r_c × (d_model + n_c × d_head) < n_c × d_head × d_model
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        cluster_labels: Iterable[int],
        cluster_ranks: dict[int, int],
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.out_features = int(d_model)
        self.d_head = int(d_head)
        self.n_heads = int(n_heads)
        self.in_features = self.n_heads * self.d_head

        labels = np.asarray(list(cluster_labels), dtype=np.int64)
        if len(labels) != self.n_heads:
            raise ValueError(
                f"cluster_labels length {len(labels)} != n_heads {n_heads}"
            )

        self._cluster_heads: dict[int, list[int]] = {}
        for h, c in enumerate(labels.tolist()):
            self._cluster_heads.setdefault(int(c), []).append(int(h))

        kw = {"device": device, "dtype": dtype}

        self.cluster_V = nn.ParameterDict()   # [r_c, n_c · d_head]
        self.cluster_U = nn.ParameterDict()   # [r_c, d_model]
        self._cluster_ranks: dict[int, int] = {}
        for c, heads in self._cluster_heads.items():
            r_c = int(cluster_ranks[c])
            self._cluster_ranks[c] = r_c
            self.cluster_V[str(c)] = nn.Parameter(
                torch.zeros(r_c, len(heads) * self.d_head, **kw)
            )
            self.cluster_U[str(c)] = nn.Parameter(
                torch.zeros(r_c, self.out_features, **kw)
            )

        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, **kw))
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> torch.Tensor:
        """Effective [out_features=d_model, in_features=n_heads·d_head] view."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        W = torch.zeros(
            self.out_features, self.in_features, device=device, dtype=dtype
        )
        for c, heads in self._cluster_heads.items():
            V = self.cluster_V[str(c)]          # [r_c, n_c·d_head]
            U = self.cluster_U[str(c)]          # [r_c, d_model]
            block = U.T @ V                      # [d_model, n_c·d_head]
            for i, h in enumerate(heads):
                src_s = i * self.d_head
                src_e = src_s + self.d_head
                dst_s = h * self.d_head
                dst_e = dst_s + self.d_head
                W[:, dst_s:dst_e] = block[:, src_s:src_e]
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *lead, d_in = x.shape
        if d_in != self.in_features:
            raise RuntimeError(
                f"ClusterSharedLinearO: expected input dim {self.in_features}, "
                f"got {d_in}"
            )

        out = x.new_zeros(*lead, self.out_features)
        for c, heads in self._cluster_heads.items():
            V = self.cluster_V[str(c)]          # [r_c, n_c·d_head]
            U = self.cluster_U[str(c)]          # [r_c, d_model]
            # Gather per-head input slices for this cluster.
            x_cluster = x.new_empty(*lead, len(heads) * self.d_head)
            for i, h in enumerate(heads):
                dst_s = i * self.d_head
                dst_e = dst_s + self.d_head
                src_s = h * self.d_head
                src_e = src_s + self.d_head
                x_cluster[..., dst_s:dst_e] = x[..., src_s:src_e]
            latent = x_cluster @ V.T             # [..., r_c]
            out = out + latent @ U               # [..., d_model]

        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        cluster_summary = ", ".join(
            f"c{c}:n{len(h)}×r{self._cluster_ranks[c]}"
            for c, h in sorted(self._cluster_heads.items())
        )
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"n_heads={self.n_heads}, d_head={self.d_head}, "
            f"bias={self.bias is not None}; clusters=[{cluster_summary}]"
        )

    def param_count(self) -> int:
        total = 0
        for c, heads in self._cluster_heads.items():
            r_c = self._cluster_ranks[c]
            total += r_c * len(heads) * self.d_head + r_c * self.out_features
        if self.bias is not None:
            total += self.out_features
        return total


def _cluster_factor_o(
    W: torch.Tensor,            # [d_model, n_heads·d_head] — o_proj full weight
    X: torch.Tensor,            # [N, n_heads·d_head] — o_proj input activations
    cluster_heads: dict[int, list[int]],
    cluster_ranks: dict[int, int],
    d_head: int,
    eps: float = 1e-5,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Activation-weighted shared-U factoring for o_proj per cluster.

    For each cluster c:
      - Collect cluster's input columns of W:  W_c = W[:, cluster cols] — [d_model, n_c·d_head]
      - Collect cluster's input activations:    X_c = X[:, cluster cols] — [N, n_c·d_head]
      - Min over rank r_c of  ||X_c W_c^T − X_c (V_c^T U_c)^T||_F
      - Returns (V_c [r_c, n_c·d_head], U_c [r_c, d_model])
    """
    out_dim, in_dim = W.shape
    device = "cpu"
    N = X.shape[0]

    W_f = W.to(torch.float32).to(device)
    X_f = X.to(torch.float32).to(device)

    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for c, heads in cluster_heads.items():
        n_c = len(heads)
        # Gather cluster's column-block of W (input head slices) and corresponding X slice.
        cols = []
        for h in heads:
            cols.extend(range(h * d_head, (h + 1) * d_head))
        cols_t = torch.tensor(cols, dtype=torch.long, device=device)

        W_c_cols = W_f[:, cols_t]                  # [d_model, n_c·d_head]
        X_c = X_f[:, cols_t]                       # [N, n_c·d_head]

        # Activation-weighted SVD on W_c_cols with Σ = X_c^T X_c / N
        Sigma_c = (X_c.T @ X_c) / max(N, 1)
        Sigma_c = 0.5 * (Sigma_c + Sigma_c.T)
        try:
            eigvals, eigvecs = torch.linalg.eigh(Sigma_c)
            eigvals = torch.flip(eigvals, dims=[0])
            eigvecs = torch.flip(eigvecs, dims=[1])
            max_eig = eigvals[0].abs().clamp(min=1e-30)
            eig_floor = (eps * max_eig).item()
            eigvals_c = eigvals.clamp(min=eig_floor)
            sqrt_D = eigvals_c.sqrt()
            inv_sqrt_D = 1.0 / sqrt_D
            L = eigvecs * sqrt_D.unsqueeze(0)                  # [n_c·d_head, n_c·d_head]
            L_inv = inv_sqrt_D.unsqueeze(-1) * eigvecs.T       # [n_c·d_head, n_c·d_head]
            W_L = W_c_cols @ L                                 # [d_model, n_c·d_head]
            U_svd, S_svd, Vh_svd = torch.linalg.svd(W_L, full_matrices=False)
            inv_used = True
        except torch._C._LinAlgError:
            U_svd, S_svd, Vh_svd = torch.linalg.svd(W_c_cols, full_matrices=False)
            inv_used = False
            L_inv = None

        r_c = min(cluster_ranks[c], len(S_svd))
        U_k = U_svd[:, :r_c]                      # [d_model, r_c]
        S_k = S_svd[:r_c]
        Vh_k = Vh_svd[:r_c, :]                    # [r_c, n_c·d_head]

        sqrt_S = S_k.sqrt()
        # U_c: shared basis on d_model side.  W_c ≈ U_c^T @ V_c  with U_c:[r_c, d_model]
        U_c = (U_k * sqrt_S.unsqueeze(0)).T        # [r_c, d_model]
        if inv_used:
            V_c = (sqrt_S.unsqueeze(1) * (Vh_k @ L_inv))      # [r_c, n_c·d_head]
        else:
            V_c = (sqrt_S.unsqueeze(1) * Vh_k)                 # [r_c, n_c·d_head]

        assert U_c.shape == (r_c, out_dim), (U_c.shape, r_c, out_dim)
        assert V_c.shape == (r_c, n_c * d_head), (V_c.shape, r_c, n_c, d_head)

        results[c] = (V_c, U_c)

    return results


def materialize_cluster_shared_o_linear(
    parent: nn.Module,
    attr_name: str,
    X: torch.Tensor,
    cluster_labels: Iterable[int],
    cluster_ranks: dict[int, int],
    n_heads: int,
    d_head: int,
) -> ClusterShareResult:
    """Replace parent.<attr_name> (the o_proj nn.Linear) with a ClusterSharedLinearO.

    Parameters
    ----------
    parent
        The attention module whose o_proj is being replaced.
    attr_name
        Attribute name on ``parent`` (e.g., ``"o_proj"``). Must be an
        ``nn.Linear`` of shape ``[d_model, n_heads × d_head]``.
    X
        Calibration input activations to o_proj, shape ``[N, n_heads·d_head]``.
    cluster_labels, cluster_ranks, n_heads, d_head
        Same as materialize_cluster_shared_attn_linear.
    """
    linear: nn.Linear = getattr(parent, attr_name)
    device = linear.weight.device
    dtype = linear.weight.dtype
    out_dim, in_dim = linear.weight.shape

    expected_in = n_heads * d_head
    if in_dim != expected_in:
        raise RuntimeError(
            f"{attr_name}: weight in_dim {in_dim} != n_heads·d_head {expected_in}"
        )

    labels = list(cluster_labels)
    cluster_heads: dict[int, list[int]] = {}
    for h, c in enumerate(labels):
        cluster_heads.setdefault(int(c), []).append(int(h))
    for c, heads in cluster_heads.items():
        if c not in cluster_ranks:
            cluster_ranks[c] = min(out_dim, len(heads) * d_head)

    factored = _cluster_factor_o(
        linear.weight.data, X,
        cluster_heads, cluster_ranks, d_head,
    )

    mod = ClusterSharedLinearO(
        d_model=out_dim,
        n_heads=n_heads,
        d_head=d_head,
        cluster_labels=labels,
        cluster_ranks=cluster_ranks,
        bias=linear.bias is not None,
        device=device,
        dtype=dtype,
    )
    with torch.no_grad():
        for c, (V_c, U_c) in factored.items():
            mod.cluster_V[str(c)].data = V_c.to(device=device, dtype=dtype)
            mod.cluster_U[str(c)].data = U_c.to(device=device, dtype=dtype)
        if linear.bias is not None:
            mod.bias.data = linear.bias.data.to(device=device, dtype=dtype)

    setattr(parent, attr_name, mod)

    orig_params = out_dim * in_dim + (out_dim if linear.bias is not None else 0)
    factored_params = mod.param_count()
    cluster_sizes = {c: len(h) for c, h in cluster_heads.items()}

    return ClusterShareResult(
        layer=-1,
        target=attr_name,
        n_clusters=len(cluster_heads),
        cluster_sizes=cluster_sizes,
        cluster_ranks=dict(cluster_ranks),
        total_orig_params=int(orig_params),
        total_factored_params=int(factored_params),
        param_savings_frac=float(
            1.0 - factored_params / max(orig_params, 1)
        ),
        saves=factored_params < orig_params,
    )


# ---------------------------------------------------------------------------
# MLP cluster-share — channels as oscillators (Phase 2, 2026-04-24)
# ---------------------------------------------------------------------------

def materialize_cluster_shared_mlp(
    mlp_module: nn.Module,
    attr_name: str,
    X: torch.Tensor,
    channel_labels: Iterable[int],
    cluster_ranks: dict[int, int],
    d_ff: int,
) -> ClusterShareResult:
    """Replace an MLP Linear (gate_proj, up_proj, or down_proj) with a
    cluster-shared factoring using the channel-PLM clustering.

    Trick: reuse ClusterSharedLinear / ClusterSharedLinearO by treating
    each channel as a "head" with d_head=1. Then cluster-share grouping
    channels into d_ff "heads" × 1-dim "head space" gives the right
    layout:

    - gate_proj / up_proj [d_ff, d_model]:
        treat as Q with n_heads=d_ff, d_head=1 → ClusterSharedLinear
    - down_proj [d_model, d_ff]:
        treat as O with n_heads=d_ff, d_head=1 → ClusterSharedLinearO

    Shared U per cluster gives basis-sharing across channels with
    correlated write direction. Per-channel residual V adds the
    channel-specific variation.

    Savings condition (same as Q):
        r_c · (d_model + n_c · 1) < n_c · 1 · d_model
    Reduces to r_c < n_c · d_model / (d_model + n_c). For d_ff with a
    cluster of ~1000 channels on d_model=4096: r_c < ~800. Very cheap
    to save given d_ff channels can cluster into large groups.

    Parameters
    ----------
    mlp_module
        The MLP module containing the Linear. For Qwen3: ``layer.mlp``.
    attr_name
        "gate_proj", "up_proj", or "down_proj".
    X
        Calibration activations for the Linear's INPUT space.
        For gate_proj/up_proj: [N, d_model] (residual stream).
        For down_proj: [N, d_ff] (MLP hidden).
    channel_labels
        Length-d_ff iterable assigning each channel to a cluster id.
    cluster_ranks
        {cluster_id: rank_c}. Missing clusters default to max-rank.
    d_ff
        Architecture dim (same as "n_heads" in the reused machinery).
    """
    labels = list(channel_labels)
    if len(labels) != d_ff:
        raise ValueError(
            f"channel_labels length {len(labels)} != d_ff {d_ff}"
        )

    if attr_name in ("gate_proj", "up_proj"):
        # Row-structured: d_ff rows, d_model cols. ClusterSharedLinear.
        return materialize_cluster_shared_attn_linear(
            mlp_module, attr_name,
            X=X,
            cluster_labels=labels,
            cluster_ranks=cluster_ranks,
            n_heads=d_ff,
            d_head=1,
        )
    elif attr_name == "down_proj":
        # Col-structured: d_model rows, d_ff cols. ClusterSharedLinearO.
        return materialize_cluster_shared_o_linear(
            mlp_module, attr_name,
            X=X,
            cluster_labels=labels,
            cluster_ranks=cluster_ranks,
            n_heads=d_ff,
            d_head=1,
        )
    else:
        raise ValueError(f"Unknown MLP attr_name {attr_name!r}; "
                         f"expected gate_proj / up_proj / down_proj")
