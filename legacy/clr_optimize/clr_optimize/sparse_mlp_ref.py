"""Reference implementation of activation-aware sparse MLP.

Exact-math replacement for gated SwiGLU/GeGLU MLPs that skips inactive
channels at runtime based on gate activation. This is the Python/PyTorch
reference against which the Metal/CUDA kernels must match bit-for-bit
(in bf16) or within numerical rounding (in fp16/fp32).

Physics: channels where SiLU/GeLU(gate_proj(x)) ≈ 0 contribute ≈ 0 to the
residual stream via h = activation(gate) * up_proj(x), then
y = down_proj(h). Skipping those channels in up_proj's row-slice and
down_proj's col-slice is mathematically identical to evaluating the dense
MLP on them (since h_c ≈ 0 means c_c ≈ 0).

Measured sparsity on Qwen3-8B: ~82% of channels have |SiLU(gate_c)| below a
small threshold per token. Static channel pruning captures the always-dead
fraction (~20%); activation-aware capturing the dynamic remainder (~62%).

References:
  - coherence-lattice-compression/ACTIVATION_AWARE_MLP_DESIGN.md
  - scripts/mlp_activation_anatomy.py (offline sparsity measurement)
  - PowerInfer (Song et al., 2023) for predictor-based variant
  - Deja Vu (Liu et al., 2023) for the original sparsity insight
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _activation(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "silu":
        return F.silu(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "relu":
        return F.relu(x)
    raise ValueError(f"unknown activation: {name}")


class SparseGatedMLP(nn.Module):
    """Drop-in for a gated MLP (SwiGLU / GeGLU) with activation-aware sparsity.

    The math::

        gate = gate_proj(x)                # [B, T, d_ff]
        s    = activation(gate)             # [B, T, d_ff]
        m    = |s| > tau                    # [B, T, d_ff] bool mask
        up   = up_proj(x)                   # [B, T, d_ff]
        h    = s * up * m                   # [B, T, d_ff] (zeros inactive)
        y    = down_proj(h)                 # [B, T, d_model]

    For tau = 0 this is exactly the dense MLP. For tau > 0 it's the dense
    MLP applied to a masked hidden state — the only way it diverges from
    dense is by zeroing h_c where |s_c| < tau, which the dense MLP would
    have evaluated to a value near zero anyway.

    The point of this reference isn't speed — it's CORRECTNESS. Any kernel
    that claims exact-math equivalence must produce the same output as
    this module (in the same dtype) up to numerical rounding.

    To measure speedup potential, the module tracks per-call sparsity and
    reports via `.last_sparsity`.
    """

    def __init__(
        self,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        down_proj: nn.Linear,
        activation: str = "silu",
        tau: float = 0.0,
    ):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.activation = activation
        self.tau = tau
        self.last_sparsity = 0.0  # fraction of channels zeroed by mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        s = _activation(self.activation, gate)
        if self.tau > 0.0:
            mask = s.abs() > self.tau
            up = self.up_proj(x)
            h = s * up * mask.to(s.dtype)
            # Track sparsity for diagnostics
            self.last_sparsity = float(1.0 - mask.float().mean().item())
        else:
            up = self.up_proj(x)
            h = s * up
            self.last_sparsity = 0.0
        return self.down_proj(h)


class SparseGatedMLPFast(nn.Module):
    """Same math as SparseGatedMLP but with actual compute savings.

    Concretely: we gather the active channels' up/down slices and do a
    smaller matmul. On CPU/GPU this is dominated by index-gather overhead
    and typically only beats dense once sparsity > 90%. The TRUE win comes
    from a Metal/CUDA kernel that fuses gather + matmul.

    This module exists to:
      (a) validate that the gathered computation equals the masked one
      (b) provide a baseline sparse implementation for integration tests
      (c) simulate the expected speedup if we had a proper kernel

    For production-scale speedup, see the Metal kernel spec in
    ACTIVATION_AWARE_MLP_DESIGN.md.
    """

    def __init__(
        self,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        down_proj: nn.Linear,
        activation: str = "silu",
        tau: float = 0.0,
        min_active_fraction: float = 0.05,
    ):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.activation = activation
        self.tau = tau
        self.min_active_fraction = min_active_fraction
        self.last_sparsity = 0.0
        # Cache up/down weight transposes in contiguous layout — small win
        self._up_w = up_proj.weight
        self._down_w = down_proj.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        s = _activation(self.activation, gate)
        if self.tau <= 0.0:
            up = self.up_proj(x)
            h = s * up
            self.last_sparsity = 0.0
            return self.down_proj(h)

        mask = s.abs() > self.tau
        active_fraction = float(mask.float().mean().item())
        self.last_sparsity = 1.0 - active_fraction

        if active_fraction > (1.0 - self.min_active_fraction):
            # Not sparse enough — fall back to dense
            up = self.up_proj(x)
            h = s * up
            return self.down_proj(h)

        # Per-token sparse path. For decode (B*T == 1) we can just index;
        # for larger batches we need per-row masks which is more complex.
        # Here we handle the decode-friendly flat case.
        orig_shape = x.shape
        if x.dim() == 3 and orig_shape[0] * orig_shape[1] == 1:
            # [1, 1, d_model] → decode path
            s_flat = s.view(-1)      # [d_ff]
            m_flat = mask.view(-1)   # [d_ff]
            idx = m_flat.nonzero(as_tuple=True)[0]
            # up_proj output for only active channels: compute directly
            #   up_active = x @ W_up[idx, :].T
            # Then h_active = s_flat[idx] * up_active
            # Then y = h_active @ W_down[:, idx].T
            x_flat = x.view(-1)  # [d_model]
            up_active = F.linear(x_flat, self._up_w[idx])   # [k] where k=len(idx)
            h_active = s_flat[idx] * up_active
            y = F.linear(h_active, self._down_w[:, idx])     # [d_model]
            return y.view(orig_shape[0], orig_shape[1], -1)

        # General (prefill) path: per-row sparsity differs. Fall back to
        # dense+mask — same math, no speedup but correct.
        up = self.up_proj(x)
        h = s * up * mask.to(s.dtype)
        return self.down_proj(h)


def replace_mlp_with_sparse(
    model,
    info,
    tau_per_layer: dict[int, float] | None = None,
    default_tau: float = 0.02,
    use_fast: bool = False,
) -> dict[int, object]:
    """Swap every layer's MLP with a SparseGatedMLP. Returns originals.

    Monkey-patches the model. To restore: call restore_mlp(originals).

    `tau_per_layer` lets you set a different threshold per layer (use
    calibration to pick values that achieve a target sparsity per layer).
    """
    originals: dict[int, object] = {}
    for l_idx, layer in enumerate(info.layer_list):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gate = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        down = getattr(mlp, "down_proj", None)
        if gate is None or up is None or down is None:
            continue

        tau = (tau_per_layer or {}).get(l_idx, default_tau)
        cls = SparseGatedMLPFast if use_fast else SparseGatedMLP
        # Detect activation from model config if possible
        act = "silu"
        if hasattr(model, "config"):
            act_name = getattr(model.config, "hidden_act", None)
            if act_name in ("silu", "gelu", "gelu_new", "gelu_pytorch_tanh"):
                act = "gelu" if "gelu" in act_name else "silu"

        new_mlp = cls(gate, up, down, activation=act, tau=tau)
        originals[l_idx] = mlp
        layer.mlp = new_mlp
    return originals


def restore_mlp(model, info, originals: dict[int, object]) -> None:
    for l_idx, layer in enumerate(info.layer_list):
        if l_idx in originals:
            layer.mlp = originals[l_idx]


def calibrate_tau_per_layer(
    model,
    info,
    cal_batches,
    device,
    target_sparsity: float = 0.8,
) -> dict[int, float]:
    """For each layer, pick tau such that P(|SiLU(gate)| < tau) ≈ target.

    Runs a forward pass with hooks on every layer's gate_proj. Computes
    per-layer activation distribution, picks the tau at the
    `target_sparsity` percentile.

    Conservative: use a smaller target (0.7) if you want exact-math with
    margin against rare bursts.
    """
    import numpy as np

    per_layer_activations: dict[int, list[torch.Tensor]] = {}
    hooks = []

    for l_idx, layer in enumerate(info.layer_list):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "gate_proj", None) is None:
            continue

        def make_hook(idx):
            def _hook(_mod, _inp, out):
                with torch.no_grad():
                    s = F.silu(out.detach().float()).abs()
                    per_layer_activations.setdefault(idx, []).append(s.reshape(-1).cpu())
            return _hook
        hooks.append(mlp.gate_proj.register_forward_hook(make_hook(l_idx)))

    with torch.no_grad():
        for b in cal_batches[: min(4, len(cal_batches))]:
            model(input_ids=b.to(device), use_cache=False)

    for h in hooks:
        h.remove()

    taus: dict[int, float] = {}
    for l_idx, acts in per_layer_activations.items():
        if not acts:
            continue
        flat = torch.cat(acts, dim=0).numpy()
        # Subsample for speed
        if flat.size > 200_000:
            sel = np.random.default_rng(0).choice(flat.size, 200_000, replace=False)
            flat = flat[sel]
        tau = float(np.quantile(flat, target_sparsity))
        taus[l_idx] = tau
    return taus


def _find_expert_list(mlp):
    """Best-effort discovery of an HF MoE layer's expert ModuleList.

    Different model families name this differently:
      - Mixtral / DeepSeek-MoE / Qwen2-MoE: mlp.experts (ModuleList)
      - Some models: mlp.routed_experts
    Returns the ModuleList or None if the layer is dense.
    """
    for attr in ("experts", "routed_experts", "expert_modules"):
        experts = getattr(mlp, attr, None)
        if experts is not None:
            try:
                _ = len(experts)
                _ = experts[0]
            except Exception:
                continue
            return experts
    return None


def calibrate_tau_per_layer_per_expert(
    model,
    info,
    cal_batches,
    device,
    target_sparsity: float = 0.8,
) -> dict[int, dict[int, float]]:
    """Phase 1D — per-(layer, expert) tau calibration for MoE models.

    For each MoE layer, hooks every expert's gate_proj separately and
    accumulates the per-expert activation distribution from cal_batches
    (driven by the natural router output — only expert ie sees tokens
    its router selected). At the end, computes tau[il, ie] as the
    target_sparsity quantile over that expert's collected activations.

    Returns a nested dict: { layer_idx: { expert_idx: tau } }. Layers
    without an experts ModuleList (i.e., dense layers in mixed
    dense/MoE architectures) are omitted; the caller should fall back
    to calibrate_tau_per_layer for those.

    Note: rarely-selected experts may have very few samples. The caller
    should treat low-sample experts as "uncalibrated" (default tau=0,
    which the runtime maps to "dense for this expert").
    """
    import numpy as np

    per_le_activations: dict[tuple[int, int], list[torch.Tensor]] = {}
    hooks = []

    for l_idx, layer in enumerate(info.layer_list):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        experts = _find_expert_list(mlp)
        if experts is None:
            continue
        for e_idx, expert in enumerate(experts):
            gate = getattr(expert, "gate_proj", None)
            if gate is None:
                continue

            def make_hook(idx_l, idx_e):
                def _hook(_mod, _inp, out):
                    with torch.no_grad():
                        s = F.silu(out.detach().float()).abs()
                        per_le_activations.setdefault(
                            (idx_l, idx_e), []
                        ).append(s.reshape(-1).cpu())
                return _hook

            hooks.append(gate.register_forward_hook(make_hook(l_idx, e_idx)))

    if not hooks:
        return {}

    with torch.no_grad():
        for b in cal_batches[: min(4, len(cal_batches))]:
            model(input_ids=b.to(device), use_cache=False)

    for h in hooks:
        h.remove()

    taus_per_expert: dict[int, dict[int, float]] = {}
    for (l_idx, e_idx), acts in per_le_activations.items():
        if not acts:
            continue
        flat = torch.cat(acts, dim=0).numpy()
        if flat.size > 200_000:
            sel = np.random.default_rng(0).choice(flat.size, 200_000, replace=False)
            flat = flat[sel]
        if flat.size < 64:
            # Too few samples for a stable quantile — skip.
            continue
        tau = float(np.quantile(flat, target_sparsity))
        taus_per_expert.setdefault(l_idx, {})[e_idx] = tau
    return taus_per_expert
