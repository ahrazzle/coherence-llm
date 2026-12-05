"""Bilinear MLP factoring — paradigm-correct MLP compression.

In a SwiGLU-style MLP (Llama, Qwen, Mistral family):

    h(x) = SiLU(W_gate @ x) * (W_up @ x)    # elementwise product
    y(x) = W_down @ h(x)

Naive per-projection factoring (ASVD on W_gate, ASVD on W_up independently)
BREAKS the coupling: SiLU acts per-channel, so reconstructing gate and up
from separate low-rank decompositions loses the nonlinear structure.

This module implements the paradigm-correct approach: share the INPUT
basis between W_gate and W_up. With shared U ∈ R^{d_model × r}:

    W_gate = V_gate @ U^T       (V_gate ∈ R^{d_ff × r})
    W_up   = V_up   @ U^T       (V_up   ∈ R^{d_ff × r})

Forward pass:

    z = U^T @ x                 # d_model → r  (shared latent)
    gate = V_gate @ z           # per-channel scalar from r-dim z
    up   = V_up   @ z           # per-channel scalar from r-dim z
    h = SiLU(gate) * up         # nonlinear product PRESERVED per-channel
    y = W_down @ h

Because SiLU and the elementwise product are applied to scalars that are
exact linear functions of the shared latent z, the nonlinear structure
is preserved exactly (up to the rank-r truncation error in z ≈ U^T x).

Parameter accounting (per layer):
- Original gate+up: 2 · d_ff · d_model
- Factored: r · (d_model + 2·d_ff)
- Saves when r < 2·d_ff·d_model / (d_model + 2·d_ff)

Qwen3-8B (d_model=4096, d_ff=12288):
- Threshold r < 3508; r=1024 saves 71%; r=512 saves 86%

W_down is NOT factored here — use standard ASVD for it separately.
This module focuses on the nonlinearity-aware gate+up factoring.

Joint activation-aware SVD derivation:
Stack W = [W_gate; W_up] ∈ R^{2·d_ff × d_model}. Activation-weighted
joint factoring minimizes ||X W^T − X (V U^T)^T||_F = ||X W^T − X U V^T||_F
over rank-r (V, U). The solution is an SVD of X-whitened W, split into
upper/lower halves to recover V_gate and V_up.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# BilinearFactoredMLP — drop-in replacement for SwiGLU MLP (gate + up only)
# ---------------------------------------------------------------------------

class BilinearFactoredMLP(nn.Module):
    """Drop-in replacement for a SwiGLU MLP's gate and up projections.

    Represents W_gate and W_up jointly through a shared low-rank input
    basis U. W_down is kept external (user-provided nn.Module).

    The module exposes .gate_proj and .up_proj attributes as computed-
    weight views (FactoredLinear-like ducks) so downstream code that
    reads `.gate_proj.weight` or does substring-based recovery target
    matching continues to work.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        rank: int,
        bias_gate: bool = False,
        bias_up: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.rank = int(rank)

        kw = {"device": device, "dtype": dtype}
        # Shared input basis
        self.U = nn.Parameter(torch.zeros(self.d_model, self.rank, **kw))
        # Per-channel projections in r-dim latent
        self.V_gate = nn.Parameter(torch.zeros(self.d_ff, self.rank, **kw))
        self.V_up = nn.Parameter(torch.zeros(self.d_ff, self.rank, **kw))

        if bias_gate:
            self.bias_gate = nn.Parameter(torch.zeros(self.d_ff, **kw))
        else:
            self.register_parameter("bias_gate", None)
        if bias_up:
            self.bias_up = nn.Parameter(torch.zeros(self.d_ff, **kw))
        else:
            self.register_parameter("bias_up", None)

        # FactoredLinear-style duck views for gate/up
        self.gate_proj = _FactoredView(self, "gate")
        self.up_proj = _FactoredView(self, "up")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns SiLU(gate(x)) * up(x). NOT followed by W_down.

        This module REPLACES the gate_proj and up_proj Linears in a
        SwiGLU MLP. Downstream code should apply down_proj to the
        output of this module:

            h_pre = BilinearFactoredMLP(x)      # [..., d_ff]
            h = F.silu(h_pre['gate']) * h_pre['up']
            y = down_proj(h)

        For Llama/Qwen-style MLP, the cleanest integration is to use
        ``materialize_bilinear_mlp()`` which monkey-patches the gate_proj
        and up_proj attributes on the module in place. The MLP.forward
        then calls both and gets the right values transparently.
        """
        # This is NOT called directly by HF MLP.forward. The factored
        # gate_proj and up_proj FactoredView objects are called instead.
        raise RuntimeError(
            "BilinearFactoredMLP.forward should not be called directly; "
            "use .gate_proj(x) and .up_proj(x) via the FactoredView ducks."
        )

    def param_count(self) -> int:
        total = self.U.numel() + self.V_gate.numel() + self.V_up.numel()
        if self.bias_gate is not None:
            total += self.bias_gate.numel()
        if self.bias_up is not None:
            total += self.bias_up.numel()
        return total

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, d_ff={self.d_ff}, rank={self.rank}, "
            f"params={self.param_count()}"
        )


class _FactoredView(nn.Module):
    """FactoredLinear-like view that gate_proj/up_proj presents to callers.

    When the HF MLP calls `self.gate_proj(x)` or `self.up_proj(x)`, it
    runs through this view which routes to the parent BilinearFactoredMLP's
    shared U and the appropriate V. This lets us monkey-patch gate_proj /
    up_proj on an existing MLP module in place.
    """
    def __init__(self, parent: BilinearFactoredMLP, which: str):
        super().__init__()
        self._parent = [parent]           # held in list to avoid nn.Module registration
        assert which in ("gate", "up")
        self.which = which

    @property
    def weight(self) -> torch.Tensor:
        """[d_ff, d_model] view: V_which @ U^T."""
        parent = self._parent[0]
        V = parent.V_gate if self.which == "gate" else parent.V_up
        # W = V @ U^T : [d_ff, d_model]
        return V @ parent.U.t()

    @property
    def bias(self):
        parent = self._parent[0]
        return parent.bias_gate if self.which == "gate" else parent.bias_up

    @property
    def in_features(self) -> int:
        return self._parent[0].d_model

    @property
    def out_features(self) -> int:
        return self._parent[0].d_ff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """y = (x @ U) @ V^T  + bias"""
        parent = self._parent[0]
        # z = x @ U : [..., r]
        z = x @ parent.U
        # y = z @ V^T : [..., d_ff]
        V = parent.V_gate if self.which == "gate" else parent.V_up
        y = z @ V.t()
        b = self.bias
        if b is not None:
            y = y + b
        return y

    def extra_repr(self) -> str:
        return (
            f"which={self.which}, in_features={self.in_features}, "
            f"out_features={self.out_features}, rank={self._parent[0].rank}, "
            f"bias={self.bias is not None}"
        )


# ---------------------------------------------------------------------------
# Joint activation-aware SVD factoring of W_gate and W_up
# ---------------------------------------------------------------------------

def _bilinear_factor_gate_up(
    W_gate: torch.Tensor,               # [d_ff, d_model]
    W_up: torch.Tensor,                 # [d_ff, d_model]
    X: torch.Tensor,                    # [N, d_model] calibration input to MLP
    rank: int,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint activation-aware factoring with shared input basis.

    Minimizes ||X @ [W_gate; W_up]^T − X @ U @ [V_gate; V_up]^T||_F
    over rank-r (U, V_gate, V_up). Stack gate and up, whiten by
    Σ^{1/2} with Σ = X^T X / N, SVD, truncate to rank r, split.

    Returns (U, V_gate, V_up):
        U ∈ R^{d_model × r}    shared input basis
        V_gate ∈ R^{d_ff × r}
        V_up ∈ R^{d_ff × r}

    Such that W_gate ≈ V_gate @ U^T and W_up ≈ V_up @ U^T.
    """
    d_ff, d_model = W_gate.shape
    assert W_up.shape == W_gate.shape, "gate and up must have same shape"

    device = "cpu"
    N = X.shape[0]

    X_f = X.to(torch.float32).to(device)
    Sigma = (X_f.T @ X_f) / max(N, 1)
    Sigma = 0.5 * (Sigma + Sigma.T)

    try:
        eigvals, eigvecs = torch.linalg.eigh(Sigma)
    except torch._C._LinAlgError:
        # Fallback to unwhitened SVD
        return _bilinear_factor_unwhitened(W_gate, W_up, rank)

    eigvals = torch.flip(eigvals, dims=[0])
    eigvecs = torch.flip(eigvecs, dims=[1])

    max_eig = eigvals[0].abs().clamp(min=1e-30)
    eig_floor = (eps * max_eig).item()
    eigvals_c = eigvals.clamp(min=eig_floor)

    sqrt_D = eigvals_c.sqrt()
    inv_sqrt_D = 1.0 / sqrt_D
    L = eigvecs * sqrt_D.unsqueeze(0)       # [d_model, d_model], L L^T ≈ Σ
    L_inv = inv_sqrt_D.unsqueeze(-1) * eigvecs.T  # [d_model, d_model]

    W_gate_f = W_gate.float().to(device)
    W_up_f = W_up.float().to(device)

    # Stack and whiten
    W_stacked = torch.cat([W_gate_f, W_up_f], dim=0)       # [2*d_ff, d_model]
    W_L = W_stacked @ L                                    # [2*d_ff, d_model]

    if not torch.isfinite(W_L).all():
        return _bilinear_factor_unwhitened(W_gate, W_up, rank)

    try:
        U_svd, S_svd, Vh_svd = torch.linalg.svd(W_L, full_matrices=False)
    except torch._C._LinAlgError:
        return _bilinear_factor_unwhitened(W_gate, W_up, rank)

    rank = min(rank, len(S_svd))
    U_k = U_svd[:, :rank]            # [2*d_ff, rank]
    S_k = S_svd[:rank]
    Vh_k = Vh_svd[:rank, :]          # [rank, d_model]

    # Balanced sqrt split (matches asvd.py convention)
    sqrt_S = S_k.sqrt()
    # V (the [d_ff, rank] blocks for gate and up) absorbs sqrt_S
    V_combined = U_k * sqrt_S.unsqueeze(0)       # [2*d_ff, rank]
    V_gate = V_combined[:d_ff, :]                # [d_ff, rank]
    V_up = V_combined[d_ff:, :]                  # [d_ff, rank]
    # U (shared input basis) is the unwhitened right singular vectors, sqrt_S-scaled
    # W ≈ V_combined @ (sqrt_S · Vh_k @ L_inv) = V_combined @ U^T means
    # U^T = sqrt_S · Vh_k @ L_inv, so U = (sqrt_S · Vh_k @ L_inv)^T
    U_shared = (sqrt_S.unsqueeze(1) * (Vh_k @ L_inv)).T   # [d_model, rank]

    return U_shared, V_gate, V_up


def _bilinear_factor_unwhitened(
    W_gate: torch.Tensor, W_up: torch.Tensor, rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fallback: joint SVD without activation whitening."""
    d_ff, d_model = W_gate.shape
    W_stacked = torch.cat([W_gate.float().cpu(), W_up.float().cpu()], dim=0)
    U_svd, S_svd, Vh_svd = torch.linalg.svd(W_stacked, full_matrices=False)
    rank = min(rank, len(S_svd))
    sqrt_S = S_svd[:rank].sqrt()
    V_combined = U_svd[:, :rank] * sqrt_S.unsqueeze(0)
    V_gate = V_combined[:d_ff, :]
    V_up = V_combined[d_ff:, :]
    U_shared = (sqrt_S.unsqueeze(1) * Vh_svd[:rank, :]).T
    return U_shared, V_gate, V_up


# ---------------------------------------------------------------------------
# Materialization entry point
# ---------------------------------------------------------------------------

@dataclass
class BilinearMLPResult:
    layer: int
    d_model: int
    d_ff: int
    rank: int
    orig_gate_params: int
    orig_up_params: int
    factored_params: int
    param_savings_frac: float
    saves: bool


def materialize_bilinear_mlp(
    mlp_module: nn.Module,
    X: torch.Tensor,
    rank: int,
) -> BilinearMLPResult:
    """Monkey-patch mlp_module.gate_proj and .up_proj with a shared-basis
    bilinear factored module.

    After this call:
        mlp_module.gate_proj is a _FactoredView (Linear-compatible)
        mlp_module.up_proj is a _FactoredView (Linear-compatible)
        Both are backed by a single BilinearFactoredMLP instance stored at
        mlp_module._bilinear

    down_proj is UNCHANGED. Apply ASVD to it separately if desired.

    Args:
        mlp_module: SwiGLU-style MLP module with .gate_proj, .up_proj, .down_proj
            (all nn.Linear), e.g., Qwen3 / Llama / Mistral MLP.
        X: [N, d_model] calibration input to the MLP (residual stream).
        rank: shared rank r. Use r < 2·d_ff·d_model/(d_model + 2·d_ff) to save.
    """
    gate = getattr(mlp_module, "gate_proj", None)
    up = getattr(mlp_module, "up_proj", None)
    if gate is None or up is None:
        raise RuntimeError("MLP module missing gate_proj or up_proj")

    W_gate = gate.weight.data                      # [d_ff, d_model]
    W_up = up.weight.data                          # [d_ff, d_model]
    d_ff, d_model = W_gate.shape
    assert W_up.shape == W_gate.shape

    device = W_gate.device
    dtype = W_gate.dtype

    U_shared, V_gate, V_up = _bilinear_factor_gate_up(
        W_gate, W_up, X, rank,
    )

    mod = BilinearFactoredMLP(
        d_model=d_model,
        d_ff=d_ff,
        rank=rank,
        bias_gate=gate.bias is not None,
        bias_up=up.bias is not None,
        device=device,
        dtype=dtype,
    )
    with torch.no_grad():
        mod.U.data = U_shared.to(device=device, dtype=dtype)
        mod.V_gate.data = V_gate.to(device=device, dtype=dtype)
        mod.V_up.data = V_up.to(device=device, dtype=dtype)
        if gate.bias is not None:
            mod.bias_gate.data = gate.bias.data.to(device=device, dtype=dtype)
        if up.bias is not None:
            mod.bias_up.data = up.bias.data.to(device=device, dtype=dtype)

    # Monkey-patch: replace gate_proj and up_proj with FactoredView attached
    # to this BilinearFactoredMLP. Register the shared module so
    # parameters() / state_dict() see it.
    mlp_module._bilinear = mod
    mlp_module.gate_proj = mod.gate_proj
    mlp_module.up_proj = mod.up_proj

    orig_gate = W_gate.numel() + (gate.bias.numel() if gate.bias is not None else 0)
    orig_up = W_up.numel() + (up.bias.numel() if up.bias is not None else 0)
    factored = mod.param_count()

    return BilinearMLPResult(
        layer=-1,
        d_model=d_model,
        d_ff=d_ff,
        rank=rank,
        orig_gate_params=int(orig_gate),
        orig_up_params=int(orig_up),
        factored_params=int(factored),
        param_savings_frac=float(1.0 - factored / max(orig_gate + orig_up, 1)),
        saves=factored < orig_gate + orig_up,
    )
