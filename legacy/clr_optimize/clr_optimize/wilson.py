"""Wilson Loop Layer Scoring + Fiber Bundle Dimension Theory.

Computes the Wilson loop product W_O^(l) @ W_Q^(l+1) for attention and
W_down^(l) @ W_up^(l+1) for MLP, measuring the effective dimensionality
of inter-layer transport in each sector.

From LT-63 (Gauge CLR Phase Diagram):
  - Wilson loop W(C) = product of gauge links around a closed path
  - String tension σ = -log(R₀(β)/3) measures confinement
  - d_eff of the loop measures the transport bottleneck width

Key finding: attention and MLP d_eff are ANTI-CORRELATED — when one sector
uses a wide channel, the other uses a narrow one. This gives per-layer
compression budgets: be aggressive on the narrow sector, gentle on the wide.

Fiber Bundle Dimension Theory (from LT-68, spectral entropy):
  - d_eff = exp(H₂) counts dominant modes (base space / shadow)
  - d_total = exp(H₁) counts ALL contributing modes (base + fiber)
  - routing_multiplier = exp(H₁ - H₂) is the fiber overhead
  - From LT-68 asymptotics: d_total ≈ √(2πeK) at large coupling
  - The fiber carries routing paths and error-correction for nonlinear ops
  - Compressing to d_eff kills the fiber → catastrophic
  - Compressing to d_total preserves the fiber → safe

Zero forward passes required for Wilson loops. One forward pass for manifold
spectrum (needed for d_total derivation).
"""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
import torch

from clr_optimize.model_info import ModelInfo


@dataclass
class WilsonResult:
    """Per-layer Wilson loop analysis results."""
    # Attention sector: W_O^(l) @ W_Q^(l+1)
    attn_deff: dict[int, float] = field(default_factory=dict)
    # MLP sector: W_down^(l) @ W_up^(l+1)
    mlp_deff: dict[int, float] = field(default_factory=dict)
    # Per-layer importance score (combined)
    layer_importance: dict[int, float] = field(default_factory=dict)
    # Scan time
    scan_time: float = 0.0


def _extract_q_weight(layer, info: ModelInfo) -> torch.Tensor | None:
    """Extract Q-projection weight as [nh*hd, d_model]."""
    attn = info._get_attn(layer)
    if attn is None:
        return None
    if hasattr(attn, "q_proj"):
        return attn.q_proj.weight.data.float().cpu()
    if hasattr(attn, "c_attn"):
        W = attn.c_attn.weight.data.float().cpu()
        d = info.d_model
        nh_hd = info.n_heads * info.head_dim
        if W.shape[0] == d and W.shape[1] >= 3 * nh_hd:
            return W[:, :nh_hd].T
        if W.shape[0] >= 3 * nh_hd and W.shape[1] == d:
            return W[:nh_hd, :]
    return None


def _extract_o_weight(layer, info: ModelInfo) -> torch.Tensor | None:
    """Extract O-projection weight as [d_model, nh*hd]."""
    o_proj = info.get_o_proj(layer)
    if o_proj is None:
        return None
    return o_proj.weight.data.float().cpu()


def _extract_mlp_down_up(layer, info: ModelInfo):
    """Extract MLP (W_up, W_down) weights.

    Returns (W_up [d_ff, d], W_down [d, d_ff]) or (None, None).
    """
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return None, None

    W_up = W_down = None
    if hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
        W_up = mlp.up_proj.weight.data.float().cpu()
        W_down = mlp.down_proj.weight.data.float().cpu()
    elif hasattr(mlp, "c_fc") and hasattr(mlp, "c_proj"):
        w_fc = mlp.c_fc.weight.data.float().cpu()
        w_proj = mlp.c_proj.weight.data.float().cpu()
        d = info.d_model
        W_up = w_fc.T if w_fc.shape[0] == d else w_fc
        W_down = w_proj if w_proj.shape[0] == d else w_proj.T
    elif hasattr(mlp, "fc1") and hasattr(mlp, "fc2"):
        W_up = mlp.fc1.weight.data.float().cpu()
        W_down = mlp.fc2.weight.data.float().cpu()

    return W_up, W_down


def _participation_ratio(S: torch.Tensor) -> float:
    """d_eff = (Σ σ²)² / Σ σ⁴ from singular values."""
    s2 = S ** 2
    total = s2.sum()
    if total < 1e-12:
        return 1.0
    return float((total ** 2) / (s2 ** 2).sum())


def compute_wilson_loops(model, info: ModelInfo) -> WilsonResult:
    """Compute Wilson loop d_eff for attention and MLP sectors.

    Attention: W_O^(l) @ W_Q^(l+1) in [d_model, d_model]
    MLP:       W_down^(l) @ W_up^(l+1) in [d_model, d_model]

    Returns WilsonResult with per-layer d_eff and combined importance.
    """
    import time
    t0 = time.time()

    layers = list(info.layer_list)
    n_layers = len(layers)
    d = info.d_model

    # Extract all weights
    q_weights, o_weights = {}, {}
    up_weights, down_weights = {}, {}
    for l_idx, layer in enumerate(layers):
        W_Q = _extract_q_weight(layer, info)
        W_O = _extract_o_weight(layer, info)
        if W_Q is not None:
            q_weights[l_idx] = W_Q
        if W_O is not None:
            o_weights[l_idx] = W_O

        W_up, W_down = _extract_mlp_down_up(layer, info)
        if W_up is not None:
            up_weights[l_idx] = W_up
        if W_down is not None:
            down_weights[l_idx] = W_down

    result = WilsonResult()

    # Attention Wilson loops
    for l in range(n_layers - 1):
        if l not in o_weights or (l + 1) not in q_weights:
            continue
        W_O = o_weights[l]
        W_Q = q_weights[l + 1]
        if W_O.shape[0] != d:
            W_O = W_O.T
        if W_Q.shape[1] != d:
            W_Q = W_Q.T
        S = torch.linalg.svdvals(W_O @ W_Q)
        result.attn_deff[l] = _participation_ratio(S)

    # MLP Wilson loops
    for l in range(n_layers - 1):
        if l not in down_weights or (l + 1) not in up_weights:
            continue
        W_down = down_weights[l]
        W_up_next = up_weights[l + 1]
        if W_down.shape[0] != d:
            W_down = W_down.T
        if W_up_next.shape[1] != d:
            W_up_next = W_up_next.T
        S = torch.linalg.svdvals(W_down @ W_up_next)
        result.mlp_deff[l] = _participation_ratio(S)

    # Combined layer importance score
    # Higher = more important. Uses both sectors.
    for l in range(n_layers):
        attn_d = result.attn_deff.get(l, result.attn_deff.get(l - 1, d / 2))
        mlp_d = result.mlp_deff.get(l, result.mlp_deff.get(l - 1, d / 2))
        # Importance = max of the two sectors (can't compress both when one is wide)
        result.layer_importance[l] = max(attn_d, mlp_d) / d

    result.scan_time = time.time() - t0
    return result


# ---------------------------------------------------------------------------
# Fiber Bundle Dimension Theory
# ---------------------------------------------------------------------------

def d_total_from_spectrum(S: torch.Tensor) -> dict:
    """Derive the safe residual stream dimension from the activation spectrum.

    Given singular values S from the SVD of layer activations, computes:
      - d_eff = exp(H₂) = participation ratio (base space / shadow)
      - d_total = exp(H₁) = Shannon effective dimension (base + fiber)
      - routing_multiplier = d_total / d_eff (fiber overhead)

    The fiber dimensions carry routing paths and error-correction needed
    for nonlinear operations (LayerNorm, softmax, GELU). Compressing to
    d_eff kills the fiber (catastrophic). Compressing to d_total is safe.

    From LT-68: H₁ → (1/2)log(2πK) + 1/2 at large coupling.
    So d_total ≈ √(2πeK) purely from coupling strength.
    """
    s2 = S.float() ** 2
    total = s2.sum()
    if total < 1e-12:
        return {"d_eff": 1.0, "d_total": 1.0, "routing_multiplier": 1.0,
                "H1": 0.0, "H2": 0.0}

    # Normalized spectral weights
    p = s2 / total  # p_i = σ_i² / Σσ_j²

    # Rényi-2 entropy → d_eff (participation ratio)
    H2 = -torch.log(torch.sum(p ** 2)).item()
    d_eff = np.exp(H2)

    # Shannon entropy → d_total
    p_safe = p.clamp(min=1e-30)
    H1 = -torch.sum(p * torch.log(p_safe)).item()
    d_total_raw = np.exp(H1)

    # Clamp d_total to [d_eff, len(S)]
    d_total = max(d_eff, min(d_total_raw, len(S)))

    routing_multiplier = d_total / max(d_eff, 1e-6)

    return {
        "d_eff": d_eff,
        "d_total": d_total,
        "d_total_int": int(np.ceil(d_total)),
        "routing_multiplier": routing_multiplier,
        "H1_shannon": H1,
        "H2_renyi": H2,
        "fiber_dims": d_total - d_eff,
    }


def d_total_from_coupling(K: float) -> float:
    """Derive safe dimension from BKT coupling strength alone (LT-68 asymptotic).

    At large K: H₁ → (1/2)log(2πK) + 1/2
    So: d_total = exp(H₁) = √(2πeK)

    This is a zero-measurement prediction — just needs the coupling K.
    """
    return np.sqrt(2 * np.pi * np.e * K)


def measure_manifold_fiber(
    model,
    info: ModelInfo,
    cal_ids: list,
    max_k: int = 256,
) -> dict[int, dict]:
    """Measure the fiber bundle dimensions per layer from activation SVD.

    For each layer, hooks the attention output, computes SVD, and derives:
      - d_eff (base space)
      - d_total (base + fiber)
      - routing_multiplier
      - The projection basis Vh for potential residual stream reduction

    Returns dict[layer_idx, {d_eff, d_total, routing_multiplier, Vh, S, ...}]
    """
    from collections import defaultdict
    import time

    t0 = time.time()
    layers = list(info.layer_list)
    device = next(model.parameters()).device
    attn_outputs = defaultdict(list)
    hooks = []

    for l_idx, layer in enumerate(layers):
        attn = info._get_attn(layer)
        if attn is None:
            continue

        def make_hook(l=l_idx):
            def _hook(mod, inp, out):
                x = out[0] if isinstance(out, tuple) else out
                x = x.detach().float().cpu()
                if x.dim() == 3:
                    x = x.reshape(-1, x.shape[-1])
                    if x.shape[0] > 2048:
                        x = x[:2048]
                    attn_outputs[l].append(x)
            return _hook
        hooks.append(attn.register_forward_hook(make_hook()))

    with torch.no_grad():
        for b in cal_ids[:4]:
            model(input_ids=b.to(device))
    for h in hooks:
        h.remove()

    results = {}
    for l in sorted(attn_outputs.keys()):
        data = torch.cat(attn_outputs[l], dim=0)
        mu = data.mean(0)
        centered = data - mu.unsqueeze(0)

        try:
            _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        except torch._C._LinAlgError:
            # Fallback: use svdvals + random projection for Vh
            S = torch.linalg.svdvals(centered)
            Vh = torch.eye(centered.shape[1])[:min(max_k, centered.shape[1])]
        S = S[:max_k]
        Vh = Vh[:max_k]

        fiber = d_total_from_spectrum(S)
        fiber["Vh"] = Vh
        fiber["S"] = S
        fiber["mu"] = mu

        # Also compute cumulative energy at key ranks
        s2 = S ** 2
        cumsum = s2.cumsum(0) / s2.sum()
        fiber["energy_at_deff"] = float(cumsum[min(int(fiber["d_eff"]), len(cumsum)-1)])
        fiber["energy_at_dtotal"] = float(cumsum[min(fiber["d_total_int"]-1, len(cumsum)-1)])

        results[l] = fiber

    scan_time = time.time() - t0
    return results, scan_time


def wilson_compression_budget(
    wilson: WilsonResult,
    info: ModelInfo,
    anatomy_profile: list[dict] | None = None,
) -> dict[int, dict]:
    """Derive per-layer compression budgets from Wilson loop + anatomy.

    Returns dict[layer_idx, {
        "attn_aggression": float,  # 0-1, higher = compress more
        "mlp_aggression": float,
        "wquant_bits": int,        # suggested quantization bits
        "importance": float,       # combined importance score
    }]
    """
    d = info.d_model
    n_layers = info.n_layers
    budgets = {}

    # Get anatomy elig if available
    layer_elig = {}
    layer_rate = {}
    if anatomy_profile:
        for entry in anatomy_profile:
            layer_elig[entry["layer"]] = abs(entry["elig"])
            layer_rate[entry["layer"]] = entry.get("rate", 0.3)

    for l in range(n_layers):
        attn_d = wilson.attn_deff.get(l, wilson.attn_deff.get(l - 1, d * 0.15))
        mlp_d = wilson.mlp_deff.get(l, wilson.mlp_deff.get(l - 1, d * 0.15))
        elig = layer_elig.get(l, 0.3)
        rate = layer_rate.get(l, 0.3)

        # Bottleneck ratio (0 = narrow, 1 = uses full dimension)
        attn_bn = attn_d / d
        mlp_bn = mlp_d / d

        # Aggression: inverse of bottleneck (narrow channel → more compressible)
        # But clamp: never go below 0.1 or above 0.9
        attn_aggression = max(0.1, min(0.9, 1.0 - attn_bn * 5))
        mlp_aggression = max(0.1, min(0.9, 1.0 - mlp_bn * 5))

        # Combined importance from all three sectors
        importance = (attn_bn + mlp_bn) * elig * rate
        norm_importance = wilson.layer_importance.get(l, 0.5)

        # Quantization bits: 4 for low-importance, 6-8 for high-importance
        if norm_importance < 0.10:
            wquant_bits = 4
        elif norm_importance < 0.15:
            wquant_bits = 4  # still 4-bit but with better codebook
        elif norm_importance < 0.20:
            wquant_bits = 5
        else:
            wquant_bits = 6

        # Boundary protection: first 2 and last 2 layers always get 8-bit
        if l < 2 or l >= n_layers - 2:
            wquant_bits = max(wquant_bits, 8)
            attn_aggression = min(attn_aggression, 0.3)
            mlp_aggression = min(mlp_aggression, 0.3)

        budgets[l] = {
            "attn_aggression": round(attn_aggression, 3),
            "mlp_aggression": round(mlp_aggression, 3),
            "wquant_bits": wquant_bits,
            "importance": round(importance, 6),
            "attn_deff": round(attn_d, 1),
            "mlp_deff": round(mlp_d, 1),
        }

    return budgets
