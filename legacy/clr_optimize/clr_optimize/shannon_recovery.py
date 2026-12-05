"""Shannon-weighted autodiff recovery with A9' cycling.

Post-compression recovery that treats the transformer as the coupled oscillator
system the physics says it is:

- Attention heads = K_ij coupling strengths (Shannon-CLR, LT-174)
- W_O head-slices = V_ij gauge transport links (gauge-dressed CLR)
- Pre-compression uncentered activation SVD = empirical low-l Casimir basis
  on the broken-gauge slow manifold (fiber bundle paper)
- A9' CONSOLIDATE/NOISE/ANNEAL cycling = metastable band scheduler (EXP-103)
- Coherence capital C = I_phase * rho = Lyapunov / stopping criterion (LT-01)
- Fiedler sensitivity (v_{2,i} - v_{2,j})^2 = automatic bridge protection
- Budget conservation via mean-subtracted structural push (LT-174 Thm 4.1)
- Legality gates (dI_H > 0) prevent memorization basins LoRA couldn't escape

Scales to Gemma 4 26B via autodiff (1 fwd + 1 bwd per step) instead of
finite-difference (2 * n_heads * n_layers fwd per step -> ~55 hr on 26B).

References:
- shannon_sensitive_clr_theorem.md (LT-174)
- coherence_capital_product_theorem.md (LT-01)
- gauge_dressed_coherence_capital.md (four-channel product rule)
- fiber_bundle_compression/PARADIGM_SHIFT.md (uncentered activation basis)
- exp103_living_mind/sparse_diamond_attention.py::a9_cycle_step
- journal/theory/2026-04-17-v11-overfit-trap-discovered.md (why we need this)

Usage:
    from clr_optimize.shannon_recovery import shannon_recovery
    result = shannon_recovery(
        model, info, cal, ev, baseline,
        mode="clr-a9",
        n_cycles=3,
        eta=1e-4,
    )
"""
from __future__ import annotations

import hashlib
import copy
import functools
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

import random

import numpy as np
import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo
from clr_optimize.recovery_precision import RecoveryParameterUpdates, validate_update_masks
from clr_optimize.clr_repair import _find_o_proj_params
from clr_optimize._utils import eval_loss as _canonical_eval_loss
from clr_optimize.coupling_graph import (
    build_coupling_graph as _build_coupling_graph_fixed,
    fiedler_per_head_dict,
)
from clr_optimize.casimir_basis import (
    capture_uncentered_bases,
    param_role,
    project_gradient_through_basis,
    project_gradient_through_basis_axis,
    select_stratified_augment_ids,
)
from clr_optimize.plm_analysis import (
    measure_iphase_local,
    full_plm_snapshot,
    compute_hc,
    capture_head_write_directions,
    measure_head_iphase_local,
)


# ---------------------------------------------------------------------------
# A9' spectral noise bounds (from coherence_lattice/spectral_constants.py)
# ---------------------------------------------------------------------------

_TAU_PLM = 0.3                      # PLM coherence threshold (canon)
_ARCCOS_TAU_SQ = float(np.arccos(_TAU_PLM) ** 2)
_DMAX_DIAMOND = 4                   # z=4 diamond coordination


def _d_low(K: float, lambda_1: float, N: int) -> float:
    """Lower noise bound: Boltzmann weight of Fiedler perturbation. Below this
    the system fully synchronizes (frozen sync); no multi-cluster dynamics."""
    if N < 2 or lambda_1 <= 0:
        return 0.0
    return K * lambda_1 * _ARCCOS_TAU_SQ / (4.0 * float(np.log(N)))


def _d_high(K: float) -> float:
    """Upper noise bound: above this, noise destroys all PLM structure.
    Uses z=4 diamond (canon topology)."""
    return K * _DMAX_DIAMOND * (1.0 - _TAU_PLM) / _TAU_PLM


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RecoveryResult:
    baseline_loss: float
    pre_recovery_loss: float
    post_recovery_loss: float
    recovery_pct: float
    n_cycles: int
    n_steps: int
    skipped: bool = False
    loss_trajectory: list[float] = field(default_factory=list)
    coherence_capital_trajectory: list[float] = field(default_factory=list)
    phase_trajectory: list[str] = field(default_factory=list)
    lambda2_trajectory: list[float] = field(default_factory=list)
    gate_rollbacks: int = 0
    knowledge_gate_rollbacks: int = 0
    knowledge_gate_pre: dict = field(default_factory=dict)
    knowledge_gate_post: dict = field(default_factory=dict)
    knowledge_gate_reference: dict = field(default_factory=dict)
    acceptance_loss: float | None = None
    time_sec: float = 0.0
    projection_bypass: bool = False
    update_precision: str = "parameter"
    effective_update_diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Coherence capital measurement
# ---------------------------------------------------------------------------

@torch.no_grad()
def _measure_iphase(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    n: int = 2,
    *,
    return_local: bool = False,
    k_clusters: int | None = None,
) -> float | tuple[float, float, int]:
    """Kuramoto order parameter on post-LayerNorm residual states.

    I_phase_global = ||mean(x̂_i)|| over all token positions. Averaged across
    layers and cal batches.

    If return_local=True, ALSO computes I_phase_local via cluster detection
    on the residual states — the correct LT-01 coherence metric for
    multi-cluster states per a9_internal_degree_generation §"Metric Correction":
      I_phase_local = Σ_m (|C_m|/N) × PAS(C_m)
    Under healthy A9' multi-cluster formation, global drops to 0.3-0.5 while
    local stays ~0.99. Gating on local is the physics-faithful metric.

    Returns I_phase_global (float) by default, or (local, global, k_detected)
    if return_local=True.
    """
    device = next(model.parameters()).device

    captures: list[torch.Tensor] = []
    hooks = []

    def _hook(mod, inp, out):
        y = out[0] if isinstance(out, tuple) else out
        captures.append(y.detach().float())

    for layer in info.layer_list:
        ln = (getattr(layer, "input_layernorm", None)
              or getattr(layer, "ln_1", None)
              or getattr(layer, "norm_1", None))
        if ln is None:
            continue
        hooks.append(ln.register_forward_hook(_hook))

    if not hooks:
        return (0.5, 0.5, 1) if return_local else 0.5

    all_states = []
    r_sum, count = 0.0, 0
    for ids in cal_ids[:n]:
        captures.clear()
        model(ids.to(device))
        for h in captures:
            h_flat = h.reshape(-1, h.shape[-1])
            norms = h_flat.norm(dim=-1).clamp(min=1e-6)
            units = h_flat / norms.unsqueeze(-1)
            R = units.mean(0).norm().item()
            r_sum += float(R)
            count += 1
            if return_local:
                all_states.append(h_flat)

    for h in hooks:
        h.remove()

    if count == 0:
        return (0.5, 0.5, 1) if return_local else 0.5

    i_phase_global = float(max(0.0, min(1.0, r_sum / count)))

    if not return_local:
        return i_phase_global

    if all_states:
        X = torch.cat(all_states, dim=0)
        if X.shape[0] > 2048:
            idx = torch.randperm(X.shape[0])[:2048]
            X = X[idx]
        local, _g, k_det = measure_iphase_local(X, k=k_clusters)
        return (float(local), i_phase_global, int(k_det))
    return (i_phase_global, i_phase_global, 1)


def _coherence_capital(
    i_phase: float, lambda_2: float, n_active: int, k_bar: float,
    *,
    lambda_max_hint: float | None = None,
) -> float:
    """Coherence capital C = I_phase × ρ  (LT-01 Product Theorem).

    ρ = N_active × K̄ × B_fb       — structural richness
    B_fb = normalized spectral gap ∈ [0, 1]

    B_fb formulation (LT-174 Def 1.9): the feedback bandwidth is 1 − μ₂
    where μ₂ is the second-largest eigenvalue of the normalized random-walk
    matrix. For our purposes the Fiedler value λ₂ of the graph Laplacian
    is an affine proxy: normalize λ₂ by its maximum possible value (which
    scales with max degree d_max and is bounded by λ_max, the largest
    Laplacian eigenvalue) to get B_fb ∈ [0, 1].

    If λ_max is not provided we use a crude proxy B_fb = min(1, λ₂ / k_bar),
    which scales sensibly for connected graphs where λ_max ~ d_max ~ k_bar.

    This formulation gives a *real* (non-zero, bounded) capital value as
    long as λ₂ > 0 (graph connected), letting us use ΔC / C as a diagnostic
    signal for recovery quality.
    """
    if lambda_2 <= 0.0:
        return 0.0
    if lambda_max_hint is None or lambda_max_hint <= 0.0:
        b_fb = min(1.0, lambda_2 / max(k_bar, 1e-8))
    else:
        b_fb = min(1.0, lambda_2 / lambda_max_hint)
    rho = max(0.0, float(n_active)) * max(0.0, k_bar) * max(0.0, b_fb)
    return float(i_phase * rho)


# ---------------------------------------------------------------------------
# Uncentered activation basis (empirical low-l Casimir basis)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _capture_uncentered_basis(
    model: nn.Module,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    k: int = 32,
    n_batches: int = 2,
) -> dict[int, torch.Tensor]:
    """Uncentered second-moment SVD of W_O inputs, per layer.

    Returns {layer_idx: Vh[:k]} where Vh rows are the top-k right singular
    vectors of the uncentered activation matrix. This is the empirical low-l
    Casimir basis on the broken-gauge slow manifold (PARADIGM_SHIFT.md).

    Unlike clr_repair._get_manifold_basis which mean-centers, we keep the mean
    inside the basis because the mean IS the l=0 Casimir mode (factor 2-3x
    better post-recovery delta per PARADIGM_SHIFT §Casimir-modes section).
    """
    device = next(model.parameters()).device
    from collections import defaultdict
    captures = defaultdict(list)
    hooks = []

    for l_idx, layer in enumerate(info.layer_list):
        o_proj = info.get_o_proj(layer)
        if o_proj is None:
            continue

        def make_hook(l=l_idx):
            def _hook(mod, inp, out):
                x = inp[0].detach().float().cpu()
                if x.dim() == 3:
                    x = x.reshape(-1, x.shape[-1])
                    if x.shape[0] > 512:
                        x = x[:512]
                captures[l].append(x)
            return _hook
        hooks.append(o_proj.register_forward_hook(make_hook()))

    for b in cal_ids[:n_batches]:
        model(input_ids=b.to(device))
    for h in hooks:
        h.remove()

    bases = {}
    for l, chunks in captures.items():
        data = torch.cat(chunks, dim=0)
        # Uncentered second moment: M = X.T @ X / N
        # Top-k eigenvectors = top-k right singular vectors of X
        try:
            _, _, Vh = torch.linalg.svd(data, full_matrices=False)
            bases[l] = Vh[:min(k, Vh.shape[0])]
        except Exception:
            bases[l] = torch.eye(data.shape[1])[:min(k, data.shape[1])]

    return bases


# ---------------------------------------------------------------------------
# A9' state machine (per-layer, simplified from sparse_diamond_attention)
# ---------------------------------------------------------------------------

@dataclass
class A9State:
    phase: str = "CONSOLIDATE"              # CONSOLIDATE | NOISE | ANNEAL
    steps_in_phase: int = 0
    dI_hist: list[float] = field(default_factory=list)
    prev_iphase: float | None = None


def _a9_advance(
    state: A9State,
    i_phase: float,
    lambda_2: float,
    k_bar: float,
    seq_len: int,
    *,
    t_consolidate: int = 80,
    t_noise: int = 40,
    t_anneal: int = 20,
    noise_frac_consolidate: float = 0.0,
    noise_frac_noise: float = 0.05,     # 5% of gradient RMS during NOISE
    noise_frac_min: float = 0.002,      # floor to ensure micro-exploration
    epsilon_sat: float = 0.005,
    sat_window: int = 100,
) -> float:
    """Advance A9' state machine, return noise amplitude as a FRACTION of g_rms.

    State transitions (per LT-08 A9' formal closure):
      CONSOLIDATE: noise = noise_frac_consolidate (≈0, pure gradient ascent)
      NOISE:       noise = noise_frac_noise (moderate exploration)
      ANNEAL:      noise interpolates NOISE -> CONSOLIDATE over T_anneal

    Returns a dimensionless fraction. Caller multiplies by the step's gradient
    RMS to get the actual noise magnitude. This guarantees noise scales with
    gradient signal, unlike the physics-calibrated D formulas (LT-08 eq 7.2)
    which require K_bar in Kuramoto coupling units O(1). Transformer weight
    Frobenius norms land in O(10-100) on 8B+ models, which breaks that
    calibration. The phase STRUCTURE (consolidate/noise/anneal) is what
    matters for memorization-basin escape — the absolute D value is
    downstream calibration.

    lambda_2 and k_bar are accepted for interface compatibility with future
    physics-native calibration (when we've solved how to map weight norms to
    K_Kuramoto).
    """
    del lambda_2, k_bar, seq_len                      # reserved for future use

    # Track |dI_H| for saturation (state machine exit)
    if state.prev_iphase is not None:
        state.dI_hist.append(abs(i_phase - state.prev_iphase))
        if len(state.dI_hist) > sat_window:
            state.dI_hist.pop(0)
    state.prev_iphase = i_phase

    saturated = (
        len(state.dI_hist) >= sat_window
        and np.mean(state.dI_hist) < epsilon_sat
    )
    frozen = i_phase > 0.95

    if state.phase == "CONSOLIDATE":
        noise_frac = noise_frac_consolidate
        state.steps_in_phase += 1
        if saturated or frozen or state.steps_in_phase >= t_consolidate:
            state.phase = "NOISE"
            state.steps_in_phase = 0
            state.dI_hist.clear()
    elif state.phase == "NOISE":
        noise_frac = noise_frac_noise
        state.steps_in_phase += 1
        if state.steps_in_phase >= t_noise:
            state.phase = "ANNEAL"
            state.steps_in_phase = 0
    elif state.phase == "ANNEAL":
        p = min(1.0, state.steps_in_phase / max(t_anneal, 1))
        noise_frac = (1.0 - p) * noise_frac_noise + p * noise_frac_consolidate
        state.steps_in_phase += 1
        if state.steps_in_phase >= t_anneal:
            state.phase = "CONSOLIDATE"
            state.steps_in_phase = 0
            state.dI_hist.clear()
    else:
        noise_frac = noise_frac_consolidate
        state.phase = "CONSOLIDATE"

    return max(noise_frac, noise_frac_min)


def _a9_noise_fractions_for_step(
    states: dict[int, A9State],
    layer_indices: list[int],
    *,
    i_phase: float,
    lambda_2: float,
    k_bar: float,
    seq_len: int,
    noise_frac_noise: float,
    noise_frac_min: float,
) -> dict[int, float]:
    """Advance each active layer exactly once for one optimizer step.

    The old call site lived inside the parameter loop, making the A9 clock run
    two or more times faster when q_proj and o_proj (or wider target sets) were
    both trainable. The phase scheduler is a layer process, not a parameter
    process.
    """

    return {
        layer: _a9_advance(
            states[layer],
            i_phase=i_phase,
            lambda_2=lambda_2,
            k_bar=k_bar,
            seq_len=seq_len,
            noise_frac_noise=noise_frac_noise,
            noise_frac_min=noise_frac_min,
        )
        for layer in sorted(set(layer_indices))
        if layer in states
    }


def _deterministic_noise_like(
    reference: torch.Tensor,
    *,
    seed: int,
    step: int,
    parameter_name: str,
    state: A9State,
) -> torch.Tensor:
    """Content-address one A9 noise tensor instead of consuming ambient RNG."""

    payload = (
        f"{int(seed)}|{int(step)}|{parameter_name}|"
        f"{state.phase}|{state.steps_in_phase}"
    ).encode("utf-8")
    sample_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    sample_seed &= (1 << 63) - 1
    try:
        generator = torch.Generator(device=reference.device)
        generator.manual_seed(sample_seed)
        return torch.randn(
            reference.shape,
            dtype=reference.dtype,
            device=reference.device,
            generator=generator,
        )
    except (RuntimeError, TypeError):
        # Some accelerator backends (notably older MPS builds) do not expose a
        # device-local Generator. The CPU fallback is deterministic and only
        # used by this experimental repair path.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(sample_seed)
        return torch.randn(
            reference.shape,
            dtype=reference.dtype,
            device="cpu",
            generator=generator,
        ).to(reference.device)


def _knowledge_gate_passes(
    current: dict,
    baseline: dict,
    *,
    max_nll_increase: float,
    max_margin_drop: float,
) -> bool:
    """Frozen two-axis acceptance predicate for a held-out knowledge gate."""

    aggregate_pass = (
        float(current["answer_nll"])
        <= float(baseline["answer_nll"]) + float(max_nll_increase)
        and float(current["mean_correct_margin"])
        >= float(baseline["mean_correct_margin"]) - float(max_margin_drop)
    )
    if not aggregate_pass:
        return False

    current_examples = current.get("per_example")
    baseline_examples = baseline.get("per_example")
    if current_examples is None and baseline_examples is None:
        return True
    if not isinstance(current_examples, dict) or not isinstance(
        baseline_examples,
        dict,
    ):
        return False
    if set(current_examples) != set(baseline_examples):
        return False
    return all(
        float(current_examples[example_id]["answer_nll"])
        <= float(baseline_examples[example_id]["answer_nll"])
        + float(max_nll_increase)
        and float(current_examples[example_id]["mean_correct_margin"])
        >= float(baseline_examples[example_id]["mean_correct_margin"])
        - float(max_margin_drop)
        for example_id in baseline_examples
    )


def _recovery_can_skip(
    pre_loss: float,
    baseline: float,
    *,
    knowledge_passes: bool,
    acceptance_passes: bool,
) -> bool:
    """Skip only when every frozen ruler says there is no damage to repair."""

    return (
        pre_loss <= baseline
        and knowledge_passes
        and acceptance_passes
    )


def _recovery_step_budget(
    mode: str,
    n_cycles: int,
    steps_per_cycle: int,
) -> tuple[int, int]:
    """Return (reported cycles, optimizer steps) for one recovery mode."""

    if mode == "shannon-weighted":
        return 1, 1
    return n_cycles, n_cycles * steps_per_cycle


def protective_cache_basis_ids(
    protective_cache: dict | None,
) -> list[torch.Tensor]:
    """Extract unpadded repair-visible sequences for protective basis capture."""

    if not protective_cache:
        return []
    ids = protective_cache["input_ids"]
    answer_mask = protective_cache["attn"]
    out: list[torch.Tensor] = []
    for row, mask in zip(ids, answer_mask):
        nz = torch.nonzero(mask, as_tuple=False).flatten()
        length = int(nz[-1]) + 1 if nz.numel() else int(row.numel())
        out.append(row[:length].unsqueeze(0).detach().cpu())
    return out


# ---------------------------------------------------------------------------
# Gradient helpers
# ---------------------------------------------------------------------------

def _forward_kwargs(model: nn.Module, ids: torch.Tensor) -> dict:
    """Gemma 4 multimodal needs mm_token_type_ids=zeros on text-only input."""
    kw = {"input_ids": ids, "labels": ids}
    cls_name = type(model).__name__
    if "Gemma4ForConditionalGeneration" in cls_name:
        kw["mm_token_type_ids"] = torch.zeros_like(ids)
    return kw


def _recovery_params(
    model: nn.Module, targets: list[str]
) -> list[tuple[str, nn.Parameter]]:
    """Collect dense or factored parameters matching target substrings.

    Excludes MLP params unless caller requested them explicitly.
    A target such as ``q_proj.weight`` also matches every real 2-D parameter
    below that module (``q_proj.down.weight`` / ``up.weight`` for
    FactoredLinear and ``q_proj.cluster_U.*`` / ``cluster_V.*`` for
    ClusterSharedLinear). Computed dense ``weight`` views are not parameters
    and must never turn a requested repair into a silent no-op.
    """
    out = []
    for name, param in model.named_parameters():
        if param.dim() != 2:
            continue
        # Skip embedding / lm_head / norms
        if any(x in name for x in ["embed_tokens", "lm_head", "norm"]):
            continue
        for t in targets:
            factored_module = (
                t[: -len(".weight")]
                if t.endswith(".weight") else None
            )
            if (
                t in name
                or (
                    factored_module is not None
                    and f"{factored_module}." in name
                )
            ):
                out.append((name, param))
                break
    return out


def _head_idx_from_name(name: str) -> int | None:
    """Extract layer index from parameter name like 'model.layers.15.self_attn.o_proj.weight'."""
    for part in name.split("."):
        if part.isdigit():
            return int(part)
    return None


def _select_band_params(
    target_params: list[tuple[str, nn.Parameter]],
    band_idx: int,
    band_size: int,
    n_layers: int,
) -> tuple[list[tuple[str, nn.Parameter]], tuple[int, int]]:
    """Return target params restricted to a layer band.

    Band `band_idx` covers layers [band_idx*band_size, (band_idx+1)*band_size),
    clamped to n_layers. Rotation is expected to be modulo n_bands by the
    caller; this function just slices.

    Returns (band_params, (layer_start, layer_end)).
    """
    n_bands = max(1, (n_layers + band_size - 1) // band_size)
    band_idx = band_idx % n_bands
    layer_start = band_idx * band_size
    layer_end = min(layer_start + band_size, n_layers)

    band = []
    for name, p in target_params:
        l_idx = _head_idx_from_name(name)
        if l_idx is None:
            # Non-layer params (norms, embeddings) — skip; never in a band
            continue
        if layer_start <= l_idx < layer_end:
            band.append((name, p))
    return band, (layer_start, layer_end)


def _validate_protective_basis_coverage(
    target_params: list[tuple[str, nn.Parameter]],
    casimir_bases: dict,
    info: ModelInfo,
    *,
    option_b: bool,
) -> None:
    """Fail closed when the Casimir basis cannot cover a supported substrate."""

    covered = 0
    missing: list[str] = []
    o_input_dim = info.n_heads * info.head_dim
    for name, parameter in target_params:
        layer = _head_idx_from_name(name)
        if layer is None:
            continue
        shape = tuple(parameter.shape)
        structured_factor = (
            "cluster_U" in name
            or "cluster_V" in name
            or "_bilinear." in name
        )
        factored = (
            _detect_factored_dmodel_axis(name, shape, info.d_model)
            if option_b else None
        )
        if factored is not None:
            axis, basis_role = factored
            basis = casimir_bases.get((layer, basis_role))
            if basis is None or basis.shape[0] != shape[axis]:
                missing.append(
                    f"{name}: expected {(layer, basis_role)} basis on "
                    f"axis {axis} with dim {shape[axis]}"
                )
            else:
                covered += 1
            continue
        # The remaining cluster/bilinear factors live in learned rank/head
        # coordinates, not directly on a captured activation substrate.
        if structured_factor:
            continue

        role = param_role(name)
        direct_expected = (
            role == "qkv_in" and shape[1] == info.d_model
        ) or (
            role == "o_in" and shape[1] == o_input_dim
        )
        if direct_expected:
            basis = casimir_bases.get((layer, role))
            if basis is None or basis.shape[0] != shape[1]:
                missing.append(
                    f"{name}: expected {(layer, role)} basis with "
                    f"input dim {shape[1]}"
                )
            else:
                covered += 1
            continue

    if missing:
        raise RuntimeError(
            "requested Casimir basis is absent or incompatible "
            "for repair-visible substrates:\n  " + "\n  ".join(missing)
        )
    if covered == 0:
        raise RuntimeError(
            "none of the selected recovery parameters exposes a supported "
            "Casimir activation substrate"
        )


def _project_recovery_gradient(
    gradient: torch.Tensor,
    *,
    parameter_name: str,
    layer_index: int | None,
    casimir_bases: dict,
    d_model: int,
    option_b: bool,
    projection_bypass: bool,
) -> torch.Tensor:
    """Apply the incumbent Casimir projection unless explicitly bypassed.

    ``projection_bypass=True`` is the full-gradient counterfactual: the exact
    autodiff gradient is handed to the unchanged Shannon/Fiedler shaping,
    A9-noise, optimizer, mask-enforcement, legality, and knowledge-gate logic.
    In particular, neither a generic basis nor its protective residual modes
    may touch the gradient in this branch.
    """

    if projection_bypass or layer_index is None:
        return gradient

    basis_projected = False
    structured_factor = (
        "cluster_U" in parameter_name
        or "cluster_V" in parameter_name
        or "_bilinear." in parameter_name
    )
    if option_b:
        # Option B: factored-shape d_model substrate projection. Bilinear MLP
        # and cluster-share factors expose a residual-stream axis directly.
        factored = _detect_factored_dmodel_axis(
            parameter_name,
            tuple(gradient.shape),
            d_model,
        )
        if factored is not None:
            axis, basis_role = factored
            basis = casimir_bases.get((layer_index, basis_role))
            if basis is not None:
                gradient = project_gradient_through_basis_axis(
                    gradient,
                    basis,
                    axis,
                )
                basis_projected = True

    role = param_role(parameter_name)
    if (
        role is not None
        and not basis_projected
        and not structured_factor
    ):
        basis = casimir_bases.get((layer_index, role))
        if basis is not None and basis.shape[0] == gradient.shape[1]:
            gradient = project_gradient_through_basis(gradient, basis)

    return gradient


def _fiedler_per_head(
    fiedler_vec: np.ndarray, n_layers: int, n_heads: int
) -> dict[tuple[int, int], float]:
    """Fiedler sensitivity normalized to [0, 1] across all (layer, head) pairs."""
    per_head = {}
    for l in range(n_layers):
        for h in range(n_heads):
            idx = l * n_heads + h
            if idx < len(fiedler_vec):
                per_head[(l, h)] = float(fiedler_vec[idx])

    if not per_head:
        return per_head
    vals = np.array(list(per_head.values()))
    lo, hi = vals.min(), vals.max()
    rng = max(hi - lo, 1e-8)
    return {k: (v - lo) / rng for k, v in per_head.items()}


# ---------------------------------------------------------------------------
# Recovery context (shared state for continuous-CLR reuse)
# ---------------------------------------------------------------------------

@dataclass
class RecoveryContext:
    """Shared state between shannon_recovery() calls for continuous-CLR reuse.

    Holds the expensive one-time setup (coupling graph, Casimir bases, HC(G),
    head clusters, A9' state, drift baseline) so interleaved prune+recovery
    micro-cycles can reuse it across iterations instead of recomputing each
    call. Created once via build_recovery_context(), mutated in-place by
    repeated shannon_recovery() calls.

    Critical invariant: baseline_iphase_local is the drift anchor against the
    ORIGINAL pre-recovery state, set once at build time and never overwritten
    by individual shannon_recovery() calls. This lets continuous-CLR measure
    cumulative manifold drift across many micro-cycles.
    """
    # Physical substrate
    fiedler_vec: "np.ndarray"
    lambda_2: float
    adj: "np.ndarray"
    fiedler_per_head: dict
    casimir_bases: dict
    k_bar: float

    # Clustering state (stable across calls for gate consistency)
    head_labels: "np.ndarray | None"

    # Per-head unit write-directions on S^(d_model-1). Populated by
    # build_recovery_context and refreshed alongside head_labels on gate
    # checks. Used by additive_cluster structural push to compute cluster
    # centroids (canonical Kuramoto attraction direction).
    head_dirs: "dict[tuple[int, int], torch.Tensor] | None"

    # A9' state machine (persists cycling clock across micro-recoveries)
    a9_states: dict

    # Drift baseline (anchor for legality gate — never reset)
    baseline_iphase_local: float
    baseline_iphase_global: float

    # Anatomy (predictive, computed once)
    hc_G: int
    hc_levels: list
    baseline_eigvals: "np.ndarray | None"

    # Model dimensions (shortcut)
    n_layers: int
    n_heads: int

    # Reproducibility / basis provenance.
    seed: int = 42
    casimir_tail_k: int = 0
    basis_augment_manifest: dict = field(default_factory=dict)
    recovery_call_index: int = 0
    recovery_step_index: int = 0

    # Rotating-bands recovery state: which band is active on the next
    # shannon_recovery() call. Advances by 1 after each call, modulo
    # n_bands. Only consulted when shannon_recovery(recovery_band_size=K)
    # is requested. Default 0 for backward compat with whole-model recovery.
    current_band_idx: int = 0


def build_recovery_context(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    *,
    casimir_k: int = 64,
    n_batches_basis: int = 2,
    seed: int = 42,
    basis_augment_ids: list[torch.Tensor] | None = None,
    basis_augment_manifest: dict | None = None,
    casimir_tail_k: int = 0,
    n_batches_basis_augment: int = 2,
    verbose: bool = False,
) -> RecoveryContext:
    """Build the expensive one-time setup for shannon_recovery.

    Used by continuous_clr_compress() to compute setup once and reuse across
    many short recovery calls. Also usable directly for anatomy inspection
    before running any recovery.
    """
    n_heads = info.n_heads
    n_layers = info.n_layers

    if verbose:
        print("  build_recovery_context: coupling graph + Casimir bases + HC(G)")

    fiedler_vec, lambda_2, adj = _build_coupling_graph_fixed(
        model, info, verbose=verbose,
    )
    fiedler_per_head = fiedler_per_head_dict(fiedler_vec, n_layers, n_heads)

    casimir_bases = capture_uncentered_bases(
        model,
        info,
        cal,
        k=casimir_k,
        n_batches=n_batches_basis,
        seed=seed,
        augment_ids=basis_augment_ids,
        augment_k=casimir_tail_k,
        n_batches_augment=n_batches_basis_augment,
        verbose=verbose,
    )

    k_bar = _compute_k_bar(model, info)

    head_dirs = capture_head_write_directions(
        model,
        info,
        cal,
        n_batches=1,
        seed=seed,
    )
    i_phase_local, i_phase_global, _k, head_labels = \
        measure_head_iphase_local(head_dirs, adj, n_layers, n_heads)

    try:
        hc_G, hc_levels = compute_hc(adj, verbose=False)
    except Exception:
        hc_G, hc_levels = 0, []

    baseline_eigvals = (
        np.linalg.eigvalsh(np.diag(adj.sum(axis=1)) - adj)
        if adj.shape[0] < 5000 else None
    )

    a9_states = {l: A9State() for l in range(n_layers)}

    if verbose:
        print(f"    lambda_2={lambda_2:.4e} K_bar={k_bar:.4f} HC(G)={hc_G}")
        print(f"    I_phase_local={i_phase_local:.4f} I_phase_global={i_phase_global:.4f}")
        print(f"    Casimir bases={len(casimir_bases)}")

    return RecoveryContext(
        fiedler_vec=fiedler_vec,
        lambda_2=lambda_2,
        adj=adj,
        fiedler_per_head=fiedler_per_head,
        casimir_bases=casimir_bases,
        k_bar=k_bar,
        head_labels=head_labels,
        head_dirs=head_dirs,
        a9_states=a9_states,
        baseline_iphase_local=float(i_phase_local),
        baseline_iphase_global=float(i_phase_global),
        hc_G=hc_G,
        hc_levels=hc_levels,
        baseline_eigvals=baseline_eigvals,
        n_layers=n_layers,
        n_heads=n_heads,
        seed=seed,
        casimir_tail_k=casimir_tail_k,
        basis_augment_manifest=dict(basis_augment_manifest or {}),
    )


def rebuild_fiedler_and_bases(
    context: RecoveryContext,
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    *,
    rebuild_bases: bool = False,
    rebuild_hc: bool = False,
    seed: int | None = None,
    basis_augment_ids: list[torch.Tensor] | None = None,
    casimir_tail_k: int | None = None,
    n_batches_basis_augment: int = 2,
    verbose: bool = False,
) -> None:
    """In-place: refresh Fiedler subsystem (and optionally Casimir + HC).

    Call periodically from continuous_clr_compress() when the graph has
    changed materially. Does NOT reset a9_states or baseline_iphase_local
    (those persist: a9_states is the cycling clock, baseline_iphase_local
    is the drift anchor against the original manifold).
    """
    fiedler_vec, lambda_2, adj = _build_coupling_graph_fixed(
        model, info, verbose=verbose,
    )
    context.fiedler_vec = fiedler_vec
    context.lambda_2 = lambda_2
    context.adj = adj
    context.fiedler_per_head = fiedler_per_head_dict(
        fiedler_vec, context.n_layers, context.n_heads,
    )
    context.k_bar = _compute_k_bar(model, info)
    context.head_labels = None  # force re-cluster on next gate check
    context.head_dirs = None    # force re-capture on next gate check

    if rebuild_bases:
        basis_seed = context.seed if seed is None else int(seed)
        tail_k = context.casimir_tail_k if casimir_tail_k is None else int(casimir_tail_k)
        context.casimir_bases = capture_uncentered_bases(
            model,
            info,
            cal,
            k=64,
            n_batches=2,
            seed=basis_seed,
            augment_ids=basis_augment_ids,
            augment_k=tail_k,
            n_batches_augment=n_batches_basis_augment,
            verbose=verbose,
        )
        context.seed = basis_seed
        context.casimir_tail_k = tail_k

    if rebuild_hc:
        try:
            context.hc_G, context.hc_levels = compute_hc(adj, verbose=False)
        except Exception:
            pass
        context.baseline_eigvals = (
            np.linalg.eigvalsh(np.diag(adj.sum(axis=1)) - adj)
            if adj.shape[0] < 5000 else None
        )


# ---------------------------------------------------------------------------
# Main recovery loop
# ---------------------------------------------------------------------------

def _snapshot_recovery_context(context: RecoveryContext | None) -> dict:
    if context is None:
        return {}
    return {
        "fiedler_vec": context.fiedler_vec,
        "lambda_2": context.lambda_2,
        "adj": context.adj,
        "fiedler_per_head": context.fiedler_per_head,
        "k_bar": context.k_bar,
        "head_labels": context.head_labels,
        "head_dirs": context.head_dirs,
        "a9_states": copy.deepcopy(context.a9_states),
        "recovery_call_index": context.recovery_call_index,
        "recovery_step_index": context.recovery_step_index,
        "current_band_idx": context.current_band_idx,
    }


def _restore_recovery_context(
    context: RecoveryContext | None,
    snapshot: dict,
) -> None:
    if context is None or not snapshot:
        return
    for name, value in snapshot.items():
        setattr(context, name, value)


def _preserve_model_execution_state(function):
    """Restore execution state and make opt-in recovery transactions atomic."""

    @functools.wraps(function)
    def wrapped(model: nn.Module, *args, **kwargs):
        parameters = list(model.parameters())
        requires_grad = {
            id(parameter): parameter.requires_grad
            for parameter in parameters
        }
        gradients = {
            id(parameter): parameter.grad
            for parameter in parameters
        }
        training_modes = [(module, module.training) for module in model.modules()]
        transactional = bool(kwargs.get("transactional_rollback", False))
        context = kwargs.get("context")
        context_snapshot = (
            _snapshot_recovery_context(context)
            if transactional else {}
        )
        transaction_snapshot: dict[str, torch.Tensor] = {}
        if transactional:
            recovery_targets = kwargs.get("recovery_targets") or [
                "o_proj.weight",
                "q_proj.weight",
            ]
            targets = _recovery_params(model, recovery_targets)
            recovery_band_size = kwargs.get("recovery_band_size")
            if (
                recovery_band_size is not None
                and recovery_band_size > 0
                and context is not None
            ):
                info = args[0] if args else kwargs.get("info")
                if info is None:
                    raise ValueError(
                        "transactional rotating-band recovery requires info"
                    )
                targets, _ = _select_band_params(
                    targets,
                    context.current_band_idx,
                    recovery_band_size,
                    info.n_layers,
                )
            transaction_snapshot = {
                name: parameter.data.detach().clone().cpu()
                for name, parameter in targets
            }
            kwargs["_transaction_entry_snapshot"] = transaction_snapshot

        def restore_transaction(
            *,
            suppress_enforcer_error: bool = False,
        ) -> None:
            if not transactional:
                return
            # Clocks and graph state must be restored even if mask
            # reenforcement itself is the operation that raised.
            _restore_recovery_context(context, context_snapshot)
            named_parameters = dict(model.named_parameters())
            for name, tensor in transaction_snapshot.items():
                parameter = named_parameters.get(name)
                if parameter is not None:
                    parameter.data.copy_(tensor.to(parameter.device))
            enforcer = kwargs.get("parameter_mask_enforcer")
            if enforcer is not None:
                try:
                    enforcer()
                except Exception:
                    if not suppress_enforcer_error:
                        raise

        try:
            result = function(model, *args, **kwargs)
            if transactional and getattr(result, "gate_rollbacks", 0) > 0:
                restore_transaction()
            return result
        except Exception:
            restore_transaction(suppress_enforcer_error=True)
            raise
        finally:
            for parameter in parameters:
                parameter.grad = gradients[id(parameter)]
                parameter.requires_grad_(requires_grad[id(parameter)])
            for module, training in training_modes:
                module.training = training

    return wrapped


@_preserve_model_execution_state
def shannon_recovery(
    model: nn.Module,
    info: ModelInfo,
    cal: list[torch.Tensor],
    ev: list[torch.Tensor],
    baseline: float,
    *,
    mode: Literal["clr", "clr-a9", "shannon-weighted"] = "clr-a9",
    n_cycles: int = 3,
    steps_per_cycle: int = 140,
    eta: float = 1e-5,                   # reduced from 3e-5: effective-param count (Casimir rank × n_projs) is ~2.5× LoRA, so LR should scale down
    recovery_targets: list[str] | None = None,
    bridge_protection_strength: float = 0.5,
    structural_push_mode: Literal["multiplicative", "additive", "additive_cluster"] = "multiplicative",
    structural_push_lambda: float = 0.3,  # scalar weight on the additive push term
    structural_push_dim_correction: bool = True,  # √d scaling on S^(d-1) for additive mode
    legality_gate: bool = True,
    min_iphase_drop_from_baseline: float = -0.03,  # cumulative ΔI_phase vs baseline (not per-checkpoint) — fires when coherence degrades meaningfully
    max_ce_increase: float = 0.05,       # emergency CE-gate: rollback if CE jumps > this
    ce_check_every: int = 10,            # how often to check emergency CE gate
    rebuild_fiedler_every: int = 40,
    v2_ema_alpha: float = 0.0,           # LT-174 §8.3 EMA smoothing on rebuilt v₂; 0 = no smoothing, canon recommends 0.1
    a9_noise_frac_noise: float = 0.05,   # back to A9' canonical: local-gate won't false-fire on healthy reorganization
    a9_noise_frac_min: float = 0.002,    # legacy micro-exploration floor; explicit because it also injects noise outside NOISE phase
    seed: int = 42,                      # basis capture, protective schedule, and content-addressed A9 noise
    context: RecoveryContext | None = None,  # reuse across calls (continuous-CLR)
    recovery_band_size: int | None = None,   # rotating bands: K consecutive layers per call (None = whole model)
    optimizer: Literal["adam", "sgd_momentum"] = "adam",  # "sgd_momentum" halves optimizer state (no v_state)
    update_precision: Literal["parameter", "fp32_master"] = "parameter",
    parameter_update_masks: dict[str, torch.Tensor] | None = None,
    record_effective_updates: bool = False,
    option_b: bool = True,  # Casimir row/col projection on factored shapes (Bilinear MLP, ClusterShared*)
    # Exact full-gradient counterfactual: skip every generic/protective basis
    # projection while leaving all subsequent recovery machinery active.
    projection_bypass: bool = False,
    protective_cache: dict | None = None,  # TARGETED-CLR knowledge-protective KL anchor (see protective.py)
    protective_lambda: float = 0.0,        # weight on lambda*KL(base_topk||repaired); 0 = off
    protective_micro_batch: int = 2,       # protective seqs forwarded per step
    protective_basis_rank: int = 0,        # opt-in protective-only activation residual modes
    protective_basis_batches: int = 2,
    protective_basis_sequences: list[torch.Tensor] | None = None,
    knowledge_gate_batches: list[dict[str, torch.Tensor]] | None = None,
    knowledge_gate_baseline: dict | None = None,
    knowledge_gate_max_nll_increase: float = 0.0,
    knowledge_gate_max_margin_drop: float = 0.0,
    knowledge_gate_check_every: int = 10,
    parameter_mask_enforcer: Callable[[], None] | None = None,
    transactional_rollback: bool = False,
    acceptance_ce_overrun: float | None = None,
    acceptance_ev: list[torch.Tensor] | None = None,
    acceptance_baseline: float | None = None,
    _transaction_entry_snapshot: dict[str, torch.Tensor] | None = None,
    verbose: bool = True,
) -> RecoveryResult:
    """Shannon-weighted gradient recovery with A9' cycling.

    Parameters
    ----------
    model, info : compressed model and its ModelInfo
    cal, ev : calibration and eval batches
    baseline : pre-compression CE on ev (budget reference)
    mode :
        "shannon-weighted": one-pass autodiff w/ Fiedler weighting, no cycling
        "clr": Shannon-weighted autodiff without A9' noise
        "clr-a9": full organic recovery — Shannon-weighted + A9' cycling
    n_cycles : A9' macro-cycles (each = CONSOLIDATE + NOISE + ANNEAL = 140 steps)
    steps_per_cycle : steps per cycle (140 = 80+40+20 canonical)
    eta : learning rate (Adam-style will be auto-scaled by Fiedler weighting)
    recovery_targets : parameter name substrings to update
        default: ["o_proj", "q_proj"] — W_O (gauge transport) + W_Q (coupling read)
    bridge_protection_strength : how strongly Fiedler weights reduce bulk updates
        (0 = no protection, 1 = bridges frozen); canon uses 0.5.
        Only active in structural_push_mode="multiplicative".
    structural_push_mode :
        "multiplicative" (legacy, default): multiplicatively gate gradient
            per-head by (1 − strength·f_norm). Bridges are FROZEN via update
            suppression. Not canonical but battle-tested (v12 Gemma 4 IT).
        "additive" (LT-174 canonical magnitude, v8): additively push weight
            slices along their own direction, scaled by mean-subtracted
            Fiedler sensitivity. Bridges are actively STRENGTHENED by
            self-scaling. Matches K̇_ij = canon_CLR + η·I_φ·S_ij with
            S_ij = ∂ρ/∂K_ij − ⟨∂ρ/∂K⟩. Canonical magnitude, ad-hoc
            direction (ŵ_h self-scaling).
        "additive_cluster" (canonical direction, v9): replaces ŵ_h with
            the Kuramoto tangent attraction toward the PLM cluster
            centroid on S^(d_model−1). Requires head_labels + head_dirs
            in the RecoveryContext (auto-populated by build_recovery_context).
            Paradigm-direct: heads in the same cluster pull each other
            toward a shared write direction, bulk heads diverge slightly
            (budget conservation), bridges are synced more strongly.
    structural_push_lambda : scalar weight on the additive structural push.
        Controls how aggressively bridges are strengthened. Canon default 0.3.
    legality_gate : if True, reject steps that drop I_phase too much
    min_delta_i_phase : if ΔI_phase < this in a step, roll back
    rebuild_fiedler_every : recompute coupling graph every N steps
    v2_ema_alpha : LT-174 §8.3 EMA smoothing when the Fiedler rebuild fires.
        On rebuild, v₂_new is sign-aligned against v₂_prev and blended
        (1−α)·v₂_prev + α·v₂_new. α=0 disables (hard swap, legacy behavior).
        Canon recommends 0.1 per session 5's L1 spectral fix.
    seed : declared recovery seed. A9 noise is derived from seed, step/state,
        and parameter name rather than ambient RNG history.
    protective_basis_rank : if positive, augment the generic Casimir basis
        with this many repair-visible protective activation residual modes.
        Default 0 preserves the incumbent basis.
    projection_bypass : if True, apply no generic Casimir or protective
        residual projection to recovery gradients. All downstream
        Shannon/Fiedler shaping, A9 noise, masks, legality checks, and
        rollback gates remain active. Default False preserves prior behavior.
    update_precision : "parameter" preserves legacy cast-before-add arithmetic.
        "fp32_master" accumulates the same FP32 optimizer updates in separate
        FP32 weights before publishing to model dtype; adds four bytes per
        active parameter. State is local to this call, not continuous across
        rotating bands. Opt-in: not pretrained-knowledge validation.
    parameter_update_masks : explicit boolean keep-masks keyed by full target
        parameter name. They constrain gradients, moments, masters, and stored
        weights. Master mode with a legacy mask callback additionally requires
        a complete target mask inventory; undeclared active-target callback
        changes fail, including at initialization.
    record_effective_updates : opt-in per-step attempted stored-weight deltas
        and final net change. Adds copying/reduction/synchronization overhead.
    knowledge_gate_batches : optional held-out answer-labelled batches. They
        are evaluated only as an acceptance/rollback gate and must never have
        participated in calibration, basis capture, or protective gradients.

    Returns
    -------
    RecoveryResult with trajectories and recovery_pct.
    """
    t0 = time.time()
    device = next(model.parameters()).device
    n_heads = info.n_heads
    head_dim = info.head_dim
    n_layers = info.n_layers
    d_model = info.d_model

    if type(projection_bypass) is not bool:
        raise TypeError("projection_bypass must be a boolean")
    if mode not in {"clr", "clr-a9", "shannon-weighted"}:
        raise ValueError(f"unsupported Shannon recovery mode {mode!r}")
    if n_cycles <= 0 or steps_per_cycle <= 0:
        raise ValueError("n_cycles and steps_per_cycle must both be positive")
    if not cal or not ev:
        raise ValueError("calibration and evaluation batches must be non-empty")
    if eta <= 0.0:
        raise ValueError("eta must be positive")
    if optimizer not in {"adam", "sgd_momentum"}:
        raise ValueError(f"unsupported recovery optimizer {optimizer!r}")
    if update_precision not in {"parameter", "fp32_master"}:
        raise ValueError(f"unsupported recovery update precision {update_precision!r}")
    if type(record_effective_updates) is not bool:
        raise TypeError("record_effective_updates must be a boolean")
    if recovery_band_size is not None and recovery_band_size <= 0:
        raise ValueError("recovery_band_size must be positive when provided")
    if structural_push_mode not in {
        "multiplicative",
        "additive",
        "additive_cluster",
    }:
        raise ValueError(
            f"unsupported structural_push_mode {structural_push_mode!r}"
        )
    if ce_check_every <= 0 or rebuild_fiedler_every <= 0:
        raise ValueError(
            "ce_check_every and rebuild_fiedler_every must be positive"
        )
    if max_ce_increase < 0.0:
        raise ValueError("max_ce_increase must be non-negative")
    if acceptance_ce_overrun is not None and acceptance_ce_overrun < 0.0:
        raise ValueError("acceptance_ce_overrun must be non-negative")
    if (acceptance_ev is None) != (acceptance_baseline is None):
        raise ValueError(
            "acceptance_ev and acceptance_baseline must be provided together"
        )
    if protective_lambda < 0.0:
        raise ValueError("protective_lambda must be non-negative")
    if protective_lambda > 0.0 and protective_cache is None:
        raise ValueError(
            "protective_lambda > 0 requires a protective_cache"
        )
    if protective_micro_batch <= 0 or protective_basis_batches <= 0:
        raise ValueError(
            "protective micro-batch and basis-batch counts must be positive"
        )
    if knowledge_gate_max_nll_increase < 0.0:
        raise ValueError(
            "knowledge_gate_max_nll_increase must be non-negative"
        )
    if knowledge_gate_max_margin_drop < 0.0:
        raise ValueError(
            "knowledge_gate_max_margin_drop must be non-negative"
        )
    if knowledge_gate_baseline is not None and not knowledge_gate_batches:
        raise ValueError(
            "knowledge_gate_baseline requires knowledge_gate_batches"
        )
    if recovery_targets is None:
        recovery_targets = ["o_proj.weight", "q_proj.weight"]
    all_target_params = _recovery_params(model, recovery_targets)
    if not all_target_params:
        raise ValueError(
            "no trainable 2-D parameters matched recovery targets "
            f"{recovery_targets!r}"
        )
    validate_update_masks(all_target_params, parameter_update_masks)
    if update_precision == "fp32_master":
        if any(p.dtype not in (torch.float16, torch.bfloat16, torch.float32) for _, p in all_target_params):
            raise ValueError("FP32 master mode requires FP16, BF16, or FP32 targets")
        if parameter_mask_enforcer is not None and set(parameter_update_masks or {}) != {n for n, _ in all_target_params}:
            raise ValueError("FP32 master mode with a mask callback requires explicit masks for every recovery target")
    # Explicit masks describe already-pruned state; applying them here must
    # not silently change the pre-recovery baseline or an untouched band.
    for name, parameter in all_target_params:
        mask = (parameter_update_masks or {}).get(name)
        if mask is not None and bool(torch.count_nonzero(parameter.detach()[~mask.to(parameter.device)])):
            raise ValueError("Explicit update masks must already be enforced on entry: " + name)

    use_a9 = mode == "clr-a9"

    protective_on = protective_cache is not None and protective_lambda > 0.0
    protective_rng = None
    protective_kl_last = 0.0
    if protective_on:
        from clr_optimize.protective import protective_kl_backward
        if verbose:
            print(f"    PROTECTIVE anchor ON: lambda={protective_lambda:.3f} "
                  f"prompts={protective_cache['input_ids'].shape[0]} "
                  f"K={protective_cache['topk']} micro_batch={protective_micro_batch}")

    if protective_basis_rank < 0:
        raise ValueError("protective_basis_rank must be non-negative")
    basis_augment_ids: list[torch.Tensor] = []
    basis_augment_manifest: dict = {}
    if protective_basis_rank > 0:
        basis_sources = {
            "knowledge_sentinel": list(protective_basis_sequences or []),
            "protective_cache": (
                protective_cache_basis_ids(protective_cache)
                if protective_cache is not None else []
            ),
        }
        basis_augment_ids, basis_augment_manifest = (
            select_stratified_augment_ids(
                basis_sources,
                n_batches=protective_basis_batches,
            )
        )
    if protective_basis_rank > 0 and not basis_augment_ids:
        raise ValueError(
            "protective_basis_rank requires repair-visible basis sequences "
            "or a non-empty protective_cache"
        )

    knowledge_gate_on = bool(knowledge_gate_batches)
    if knowledge_gate_check_every <= 0:
        raise ValueError("knowledge_gate_check_every must be positive")
    knowledge_pre: dict = {}
    knowledge_reference: dict = {}
    if knowledge_gate_on:
        from clr_optimize.shannon_calibration import evaluate_knowledge_gate
        knowledge_pre = evaluate_knowledge_gate(model, knowledge_gate_batches)
        knowledge_reference = dict(
            knowledge_gate_baseline
            if knowledge_gate_baseline is not None
            else knowledge_pre
        )
        for provenance_key in ("batch_sha256", "answer_tokens"):
            if (
                provenance_key not in knowledge_reference
                or knowledge_reference[provenance_key]
                != knowledge_pre[provenance_key]
            ):
                raise ValueError(
                    "knowledge-gate baseline does not match current held-out "
                    f"batches ({provenance_key}: "
                    f"{knowledge_reference.get(provenance_key)!r} != "
                    f"{knowledge_pre[provenance_key]!r})"
                )
        if verbose:
            print(
                "    HELD-OUT knowledge gate ON: "
                f"NLL={knowledge_pre['answer_nll']:.4f} "
                f"margin={knowledge_pre['mean_correct_margin']:+.4f} "
                f"reference_NLL={knowledge_reference['answer_nll']:.4f} "
                "reference_margin="
                f"{knowledge_reference['mean_correct_margin']:+.4f}"
            )
    knowledge_initial_pass = (
        not knowledge_gate_on
        or _knowledge_gate_passes(
            knowledge_pre,
            knowledge_reference,
            max_nll_increase=knowledge_gate_max_nll_increase,
            max_margin_drop=knowledge_gate_max_margin_drop,
        )
    )
    acceptance_batches = acceptance_ev if acceptance_ev is not None else ev
    acceptance_reference = (
        float(acceptance_baseline)
        if acceptance_baseline is not None else float(baseline)
    )

    # -------- Pre-recovery state --------
    pre_loss = _eval_ce(model, ev, device)
    acceptance_pre = (
        _eval_ce(model, acceptance_batches, device)
        if acceptance_ev is not None else pre_loss
    )
    acceptance_initial_pass = (
        acceptance_ce_overrun is None
        or acceptance_pre - acceptance_reference
        <= acceptance_ce_overrun
    )
    if verbose:
        print(f"  shannon_recovery ({mode}): pre_loss={pre_loss:.4f} baseline={baseline:.4f}")
        print(f"    targets={recovery_targets}")
        print(f"    n_cycles={n_cycles} steps/cycle={steps_per_cycle} eta={eta:.1e}")

    # Skip if already at/below baseline (pruning already improved the model).
    # Advance the rotating-band counter even on SKIP so rotation cadence is
    # deterministic across many continuous-CLR calls regardless of whether
    # any particular call had real damage to recover from.
    if _recovery_can_skip(
        pre_loss,
        baseline,
        knowledge_passes=knowledge_initial_pass,
        acceptance_passes=acceptance_initial_pass,
    ):
        if verbose:
            print(f"  SKIP: pruning improved model ({pre_loss:.4f} <= {baseline:.4f})")
        if recovery_band_size is not None and recovery_band_size > 0 and context is not None:
            n_bands = max(1, (n_layers + recovery_band_size - 1) // recovery_band_size)
            context.current_band_idx = (context.current_band_idx + 1) % n_bands
        return RecoveryResult(
            baseline_loss=baseline,
            pre_recovery_loss=pre_loss,
            post_recovery_loss=pre_loss,
            recovery_pct=100.0,
            n_cycles=0,
            n_steps=0,
            skipped=True,
            loss_trajectory=[pre_loss],
            gate_rollbacks=0,
            knowledge_gate_rollbacks=0,
            knowledge_gate_pre=knowledge_pre,
            knowledge_gate_post=knowledge_pre,
            knowledge_gate_reference=knowledge_reference,
            acceptance_loss=acceptance_pre,
            time_sec=time.time() - t0,
            projection_bypass=projection_bypass,
            update_precision=update_precision,
            effective_update_diagnostics={"skipped": True, "precision": update_precision, "steps": []},
        )

    # -------- Setup: build or reuse shared context --------
    # When called standalone (context=None), build fresh setup. When called
    # from continuous_clr_compress(), context is prebuilt and reused across
    # many micro-cycles (avoids recomputing coupling graph / bases / HC each
    # call). The baseline_iphase_local in context is the drift anchor against
    # the ORIGINAL pre-pipeline state, preserved across micro-cycles.
    if context is None:
        if verbose:
            print("  Building recovery context (no context provided)...")
        context = build_recovery_context(
            model,
            info,
            cal,
            seed=seed,
            basis_augment_ids=basis_augment_ids,
            basis_augment_manifest=basis_augment_manifest,
            casimir_tail_k=protective_basis_rank,
            n_batches_basis_augment=protective_basis_batches,
            verbose=verbose,
        )
    elif protective_basis_rank > context.casimir_tail_k:
        raise ValueError(
            "provided RecoveryContext lacks the requested protective basis "
            f"rank ({context.casimir_tail_k} < {protective_basis_rank}); "
            "build it with basis_augment_ids and casimir_tail_k first"
        )

    recovery_call_index = context.recovery_call_index
    context.recovery_call_index += 1
    if protective_on:
        protective_rng = random.Random(
            int(seed) ^ 0x5348414E ^ (recovery_call_index * 0x9E3779B1)
        )

    fiedler_vec = context.fiedler_vec
    lambda_2 = context.lambda_2
    _adj = context.adj
    fiedler_per_head = context.fiedler_per_head
    casimir_bases = context.casimir_bases
    k_bar = context.k_bar
    head_labels = context.head_labels
    head_dirs = context.head_dirs
    a9_states = context.a9_states
    baseline_eigvals = context.baseline_eigvals
    baseline_iphase_local = context.baseline_iphase_local
    baseline_iphase_global = context.baseline_iphase_global
    hc_G = context.hc_G

    # Measure CURRENT I_phase_local (weights may have moved since context built)
    if legality_gate:
        head_dirs = capture_head_write_directions(
            model,
            info,
            cal,
            n_batches=1,
            seed=seed,
        )
        i_phase_local, i_phase_global, k_clusters_detected, head_labels_new = \
            measure_head_iphase_local(
                head_dirs, _adj, n_layers, n_heads,
                head_labels=head_labels,
            )
        if head_labels is None:
            head_labels = head_labels_new
            context.head_labels = head_labels
        context.head_dirs = head_dirs  # cache freshly-captured directions
    else:
        i_phase_local = baseline_iphase_local
        i_phase_global = baseline_iphase_global
        k_clusters_detected = 1
        head_labels = None
        if head_dirs is None:
            # additive_cluster push needs head_dirs even when legality gate is off
            head_dirs = capture_head_write_directions(
                model,
                info,
                cal,
                n_batches=1,
                seed=seed,
            )
            context.head_dirs = head_dirs

    i_phase = i_phase_local
    n_alive = sum(1 for v in fiedler_per_head.values() if v > 0.01)
    C_init = _coherence_capital(i_phase, lambda_2, n_alive, k_bar)

    if verbose:
        print(f"    current I_phase_local(head)={i_phase_local:.4f} "
              f"I_phase_global(head)={i_phase_global:.4f} "
              f"k_clusters={k_clusters_detected}")
        print(f"    HC(G)={hc_G}  (predicted max NPD reachable under plasticity)")
        print(f"    C_init={C_init:.4e}")

    # -------- Recovery targets --------
    # Rotating bands: if recovery_band_size is set, restrict this call to a
    # single band of K consecutive layers. State rotation is via
    # context.current_band_idx, which is advanced after this call. Memory
    # win: optimizer state scales as K/n_layers of whole-model recovery.
    # Used on large models (8B+) where full 5-way recovery Adam state
    # (~50 GiB on Qwen3-8B) doesn't fit on A100-40GB.
    if recovery_band_size is not None and recovery_band_size > 0:
        band_idx = context.current_band_idx
        target_params, (band_lo, band_hi) = _select_band_params(
            all_target_params, band_idx, recovery_band_size, n_layers,
        )
        n_bands = max(1, (n_layers + recovery_band_size - 1) // recovery_band_size)
        if verbose:
            print(f"    rotating band {band_idx % n_bands}/{n_bands}: "
                  f"layers [{band_lo}, {band_hi}), "
                  f"{len(target_params)}/{len(all_target_params)} targets")
        # Advance band counter for next call (even if this call gates-out)
        context.current_band_idx = (band_idx + 1) % n_bands
        if not target_params:
            raise ValueError(
                "rotating recovery band contains no matching parameters: "
                f"layers [{band_lo}, {band_hi}), "
                f"targets={recovery_targets!r}"
            )
    else:
        target_params = all_target_params

    if not projection_bypass:
        _validate_protective_basis_coverage(
            target_params,
            casimir_bases,
            info,
            option_b=option_b,
        )

    active_names = {name for name, _ in target_params}
    parameter_updates = RecoveryParameterUpdates(
        target_params, precision=update_precision,
        masks={name: mask for name, mask in (parameter_update_masks or {}).items()
               if name in active_names},
        record=record_effective_updates,
    )
    if parameter_mask_enforcer is not None:
        parameter_mask_enforcer()
        parameter_updates.check_publication()

    # Freeze everything except our targets (rotating bands: only the active
    # band's params are trainable; previous band's gradients won't accumulate)
    for name, param in model.named_parameters():
        param.requires_grad = False
    for _, p in target_params:
        p.requires_grad = True
    if verbose and recovery_band_size is None:
        print(f"    recovery params: {len(target_params)}")

    # Optimizer state allocation. Adam keeps m + v in fp32; SGD-momentum
    # keeps only m (halves memory — on Qwen3-8B with 5-way targets, 50 GiB
    # Adam drops to 25 GiB). The update formula below switches on `optimizer`.
    m_state = {id(p): torch.zeros_like(p, dtype=torch.float32) for _, p in target_params}
    v_state = (
        {id(p): torch.zeros_like(p, dtype=torch.float32) for _, p in target_params}
        if optimizer == "adam"
        else {}
    )
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    if verbose and optimizer != "adam":
        n_target_elem = sum(p.numel() for _, p in target_params)
        state_bytes = n_target_elem * 4 * (2 if optimizer == "adam" else 1)
        print(f"    optimizer={optimizer}  target_elements={n_target_elem/1e6:.1f}M  "
              f"optimizer_state={state_bytes/1024**3:.3f} GiB")

    # A9' per-layer state comes from context (persists across continuous-CLR calls)

    # -------- Trajectories --------
    loss_traj = [pre_loss]
    cc_traj = [C_init]
    phase_traj: list[str] = []
    lam_traj = [lambda_2]
    rollbacks = 0
    emergency_rollbacks = 0
    knowledge_rollbacks = 0

    # Best-state tracking (LoRA-pattern): keep best-ever CE + weight snapshot,
    # restore at end. Prevents the "noise phase blew up the model" outcome.
    best_ce = pre_loss if knowledge_initial_pass else float("inf")
    best_snap = {name: p.data.detach().clone().cpu()
                 for name, p in target_params}
    entry_snap = (
        _transaction_entry_snapshot
        if transactional_rollback
        and _transaction_entry_snapshot is not None
        else {
            name: tensor.clone()
            for name, tensor in best_snap.items()
        }
        if transactional_rollback
        else {}
    )
    last_checkpoint = {name: p.data.detach().clone().cpu()
                       for name, p in target_params}
    last_checkpoint_ce = pre_loss
    last_checkpoint_knowledge = dict(knowledge_pre)
    # Soft gate: I_phase_LOCAL (multi-cluster-correct metric) at last checkpoint.
    # Drift baseline comes from context (preserved across continuous-CLR calls).
    # Global drops under healthy A9' reorganization are expected and NOT gated.
    checkpoint_iphase = i_phase_local

    reported_cycles, total_steps = _recovery_step_budget(
        mode,
        n_cycles,
        steps_per_cycle,
    )
    seq_len = int(cal[0].shape[-1]) if len(cal) > 0 else 128
    cal_cycle = 0

    for step in range(total_steps):
        parameter_updates.begin_step(step + 1)
        global_recovery_step = context.recovery_step_index
        context.recovery_step_index += 1
        # Current batch
        batch = cal[step % max(len(cal), 1)]
        batch = batch.to(device)

        # ---- 1. Forward + autodiff backward ----
        # Recovery gradients must be a function of the pinned corpus and
        # weights, not an ambient dropout stream. Eval mode still permits
        # autograd while disabling stochastic training-time layers.
        model.eval()
        for _, p in target_params:
            if p.grad is not None:
                p.grad = None

        out = model(**_forward_kwargs(model, batch))
        loss = out.loss
        loss.backward()

        # ---- 1b. Knowledge-protective KL anchor (TARGETED-CLR) ----
        # Second backward accumulates lambda*KL(base||repaired) grad into the
        # same param.grad the Shannon-weighted update reads below. One graph at
        # a time (main graph already freed) keeps peak memory bounded.
        if protective_on:
            try:
                protective_kl_last = protective_kl_backward(
                    model, protective_cache, protective_lambda,
                    device=device, rng=protective_rng,
                    micro_batch=protective_micro_batch,
                )
            except Exception as exc:
                raise RuntimeError(
                    "requested protective KL anchor failed; refusing to "
                    "continue with an unprotected repair"
                ) from exc

        # ---- 2. Apply Shannon-weighted update per parameter ----
        mean_grad_norm = _compute_mean_grad_norm(target_params, n_heads, head_dim)

        # Precompute mean Fiedler sensitivity for canonical additive push.
        if structural_push_mode in ("additive", "additive_cluster") and fiedler_per_head:
            fiedler_values = [float(v) for v in fiedler_per_head.values()]
            mean_fiedler = float(np.mean(fiedler_values)) if fiedler_values else 0.0
        else:
            mean_fiedler = 0.0

        # Precompute cluster centroids for v9 cluster-centroid push.
        # Rebuild every step using current head_dirs + head_labels from context;
        # cheap (~9 clusters × ~128 member tensors on Qwen3-8B).
        cluster_centroids = None
        if (structural_push_mode == "additive_cluster"
                and head_labels is not None and head_dirs is not None):
            cluster_centroids = _compute_cluster_centroids(
                head_labels, head_dirs, n_heads,
            )

        active_layers = [
            layer
            for name, param in target_params
            if param.grad is not None
            for layer in [_head_idx_from_name(name)]
            if layer is not None
        ]
        a9_noise_by_layer = (
            _a9_noise_fractions_for_step(
                a9_states,
                active_layers,
                i_phase=i_phase,
                lambda_2=lambda_2,
                k_bar=k_bar,
                seq_len=seq_len,
                noise_frac_noise=a9_noise_frac_noise,
                noise_frac_min=a9_noise_frac_min,
            )
            if use_a9 else {}
        )

        for name, param in target_params:
            l_idx = _head_idx_from_name(name)
            g = param.grad
            if g is None:
                continue
            g_f = g.detach().float()

            # Casimir/protective residual projection is the sole operation
            # removed by the full-gradient counterfactual. Structural shaping
            # and every acceptance/rollback mechanism below remain unchanged.
            g_f = _project_recovery_gradient(
                g_f,
                parameter_name=name,
                layer_index=l_idx,
                casimir_bases=casimir_bases,
                d_model=d_model,
                option_b=option_b,
                projection_bypass=projection_bypass,
            )

            # Per-head Shannon-CLR structural correction.
            if structural_push_mode == "additive_cluster":
                # v9 canonical Kuramoto attraction: pushes head write
                # directions toward their PLM cluster centroid on
                # S^(d_model−1). Replaces v8's ŵ_h self-scaling (direction
                # orthogonal to task-CE gradient) with the canonical
                # cluster-sync direction. Only fires on unfactored
                # attention weights where head-axis is unambiguously
                # identifiable (see _apply_structural_push_additive_cluster).
                g_weighted = _apply_structural_push_additive_cluster(
                    g_f, param.detach(), l_idx, name, n_heads, head_dim,
                    fiedler_per_head, mean_fiedler,
                    head_labels=head_labels,
                    head_dirs=head_dirs,
                    cluster_centroids=cluster_centroids,
                    i_phase=i_phase,
                    lambda_struct=structural_push_lambda,
                    d_model=info.d_model,
                    apply_dim_correction=structural_push_dim_correction,
                )
            elif structural_push_mode == "additive":
                # v8: LT-174 canonical magnitude with ŵ_h self-scaling
                # direction + √d_model dimensional correction. Preserved
                # for A/B comparison; v9 canonical direction is in the
                # additive_cluster branch above.
                g_weighted = _apply_structural_push_additive(
                    g_f, param.detach(), l_idx, name, n_heads, head_dim,
                    fiedler_per_head, mean_fiedler,
                    i_phase=i_phase,
                    lambda_struct=structural_push_lambda,
                    d_model=info.d_model,
                    apply_dim_correction=structural_push_dim_correction,
                )
            else:
                # Legacy multiplicative bridge-protection gate.
                g_weighted = _fiedler_weight_gradient(
                    g_f, l_idx, name, n_heads, head_dim,
                    fiedler_per_head, bridge_protection_strength,
                    mean_grad_norm,
                )

            # ---- 3. A9' noise injection ----
            # Noise is a FRACTION of gradient RMS (not a physics-D scale),
            # ensuring commensurate perturbation regardless of weight-norm
            # units. The legacy nonzero floor is explicit in
            # ``a9_noise_frac_min``; set it to zero for phase-only noise.
            noise_frac = a9_noise_by_layer.get(l_idx, 0.0)
            if noise_frac > 0 and l_idx is not None:
                state = a9_states[l_idx]
                noise = _deterministic_noise_like(
                    g_weighted,
                    seed=seed,
                    step=global_recovery_step,
                    parameter_name=name,
                    state=state,
                )
                g_rms = float(
                    g_weighted.float().norm().item()
                    / max(g_weighted.numel() ** 0.5, 1.0)
                )
                g_weighted = g_weighted + noise_frac * g_rms * noise

            # Optimizer update on Fiedler-weighted + A9'-perturbed gradient.
            # Adam: per-parameter adaptive step via m_hat / (v_hat.sqrt() + eps)
            # SGD-momentum: first-moment-only update, half the memory of Adam
            g_weighted = parameter_updates.mask_gradient(name, g_weighted)
            mid = id(param)
            m_state[mid] = beta1 * m_state[mid] + (1 - beta1) * g_weighted
            bc1 = 1 - beta1 ** (step + 1)
            m_hat = m_state[mid] / bc1
            if optimizer == "adam":
                v_state[mid] = beta2 * v_state[mid] + (1 - beta2) * g_weighted ** 2
                bc2 = 1 - beta2 ** (step + 1)
                v_hat = v_state[mid] / bc2
                update = eta * m_hat / (v_hat.sqrt() + eps)
            else:  # sgd_momentum
                update = eta * m_hat
            parameter_updates.apply(name, update)

        parameter_updates.enforce_masks((m_state, v_state))
        if parameter_mask_enforcer is not None:
            parameter_mask_enforcer()
            parameter_updates.check_publication()
        model.eval()

        # ---- 5. Soft legality gate on HEAD-LEVEL I_phase_LOCAL ----
        # Oscillators are attention heads (coupling_manifold paper). Per v3
        # experiment (a9 §Metric Correction), local PAS stays ~0.99 during
        # healthy multi-cluster reorganization while global drops. Gating on
        # head-level local catches only TRUE decoherence (cluster structure
        # itself breaking down).
        gate_passed = True
        if legality_gate and (step % 5 == 0 or step == total_steps - 1):
            head_dirs_now = capture_head_write_directions(
                model,
                info,
                cal,
                n_batches=1,
                seed=seed,
            )
            i_local_now, i_global_now, k_now, head_labels = \
                measure_head_iphase_local(
                    head_dirs_now, _adj, n_layers, n_heads,
                    head_labels=head_labels,            # reuse clustering for stability
                )
            dI_local = i_local_now - baseline_iphase_local
            if dI_local < min_iphase_drop_from_baseline:
                # Head-level local coherence collapsing — true decoherence.
                for name, p in target_params:
                    p.data.copy_(last_checkpoint[name].to(p.device))
                if parameter_mask_enforcer is not None:
                    parameter_mask_enforcer()
                parameter_updates.reset_from_stored("soft-gate", moments=(m_state, v_state))
                rollbacks += 1
                gate_passed = False
                if verbose and rollbacks % 3 == 1:
                    print(f"    step {step}: SOFT-GATE rollback "
                          f"(I_loc_head={i_local_now:.4f} vs baseline={baseline_iphase_local:.4f}, "
                          f"drop={dI_local:+.4f} < {min_iphase_drop_from_baseline:+.4f}; "
                          f"I_glob_head={i_global_now:.4f} k={k_now})")
                i_phase = checkpoint_iphase
            else:
                i_phase = i_local_now
                # Log healthy reorganization signature (local > global at head level)
                if verbose and step > 0 and (step % 40 == 0):
                    spread = i_local_now - i_global_now
                    if spread > 0.05:
                        print(f"    step {step}: A9' HEAD REORGANIZATION (v3 signature) "
                              f"I_loc={i_local_now:.3f} > I_glob={i_global_now:.3f} "
                              f"spread={spread:+.3f} k={k_now}")

        # ---- 6. CE + held-out knowledge acceptance gates ----
        # Knowledge examples are evaluation-only: they never supply gradients
        # or basis vectors. A failed gate restores the last jointly accepted
        # checkpoint and clears optimizer momentum.
        do_ce_check = (
            step == total_steps - 1
            or (legality_gate and (step + 1) % ce_check_every == 0)
            or (
                knowledge_gate_on
                and (step + 1) % knowledge_gate_check_every == 0
            )
        )

        if do_ce_check:
            ce_now = _eval_ce(model, ev, device)
            knowledge_now = (
                evaluate_knowledge_gate(model, knowledge_gate_batches)
                if knowledge_gate_on else {}
            )
            ce_failed = (
                legality_gate
                and ce_now > last_checkpoint_ce + max_ce_increase
            )
            knowledge_failed = (
                knowledge_gate_on
                and not _knowledge_gate_passes(
                    knowledge_now,
                    knowledge_reference,
                    max_nll_increase=knowledge_gate_max_nll_increase,
                    max_margin_drop=knowledge_gate_max_margin_drop,
                )
            )

            if ce_failed or knowledge_failed:
                if verbose:
                    reasons = []
                    if ce_failed:
                        reasons.append(
                            f"CE {ce_now:.4f} > {last_checkpoint_ce:.4f}"
                            f"+{max_ce_increase:.3f}"
                        )
                    if knowledge_failed:
                        reasons.append(
                            "knowledge "
                            f"NLL={knowledge_now['answer_nll']:.4f}, "
                            f"margin={knowledge_now['mean_correct_margin']:+.4f}"
                        )
                    print(
                        f"    step {step+1}: CHECKPOINT rollback "
                        f"({'; '.join(reasons)})"
                    )
                # Restore last good checkpoint
                for name, p in target_params:
                    p.data.copy_(last_checkpoint[name].to(p.device))
                # Reset optimizer state to prevent repeated blowup in same direction
                if parameter_mask_enforcer is not None:
                    parameter_mask_enforcer()
                parameter_updates.reset_from_stored("checkpoint-gate", moments=(m_state, v_state))
                if ce_failed:
                    emergency_rollbacks += 1
                if knowledge_failed:
                    knowledge_rollbacks += 1
                ce_now = last_checkpoint_ce
                knowledge_now = dict(last_checkpoint_knowledge)
            else:
                # Jointly acceptable — update best CE and advance checkpoint.
                if ce_now < best_ce:
                    best_ce = ce_now
                    for name, p in target_params:
                        best_snap[name].copy_(p.data.detach().cpu())
                for name, p in target_params:
                    last_checkpoint[name].copy_(p.data.detach().cpu())
                last_checkpoint_ce = ce_now
                last_checkpoint_knowledge = dict(knowledge_now)
                checkpoint_iphase = i_phase

        parameter_updates.end_step()

        # ---- 7. Periodic Fiedler rebuild on the accepted/restored weights ----
        # Rebuilding before the checkpoint gate let a failed step restore old
        # weights while retaining a graph measured on the rejected weights.
        if (step + 1) % rebuild_fiedler_every == 0:
            fiedler_vec_new, lambda_2, _adj = _build_coupling_graph_fixed(
                model,
                info,
            )
            if (
                v2_ema_alpha > 0.0
                and fiedler_vec is not None
                and fiedler_vec.shape == fiedler_vec_new.shape
            ):
                dot = float(np.dot(fiedler_vec, fiedler_vec_new))
                sign = 1.0 if dot >= 0.0 else -1.0
                fiedler_vec = (
                    (1.0 - v2_ema_alpha) * fiedler_vec
                    + v2_ema_alpha * sign * fiedler_vec_new
                )
                if (
                    verbose
                    and (step + 1) % (rebuild_fiedler_every * 4) == 0
                ):
                    print(
                        f"    step {step+1}: v₂ EMA blend "
                        f"α={v2_ema_alpha:.2f} "
                        f"sign={'+' if sign > 0 else '-'} "
                        f"λ₂={lambda_2:.3e}"
                    )
            else:
                fiedler_vec = fiedler_vec_new
            fiedler_per_head = fiedler_per_head_dict(
                fiedler_vec,
                n_layers,
                n_heads,
            )
            k_bar = _compute_k_bar(model, info)
            if legality_gate:
                head_labels = None
            context.fiedler_vec = fiedler_vec
            context.lambda_2 = lambda_2
            context.adj = _adj
            context.fiedler_per_head = fiedler_per_head
            context.k_bar = k_bar
            context.head_labels = head_labels

        # Log trajectory
        if (step + 1) % 20 == 0 or step == total_steps - 1:
            ce = locals().get("ce_now") if do_ce_check else _eval_ce(model, ev, device)
            C = _coherence_capital(i_phase, lambda_2, n_alive, k_bar)
            loss_traj.append(ce)
            cc_traj.append(C)
            lam_traj.append(lambda_2)
            pc = {"C": 0, "N": 0, "A": 0}
            for s in a9_states.values():
                pc[s.phase[0]] = pc.get(s.phase[0], 0) + 1
            phase_traj.append(f"C:{pc['C']}/N:{pc['N']}/A:{pc['A']}")
            # NPD diagnostic at sparse intervals (expensive: full eigh on ~1500 nodes)
            npd_info = ""
            if (step + 1) % 80 == 0 or step == total_steps - 1:
                try:
                    snap = full_plm_snapshot(_adj, baseline_eigvals=baseline_eigvals)
                    npd_info = f" NPD_spec={snap['npd_spec']} NPD_rec={snap['npd_rec']}"
                except Exception:
                    pass
            prot_info = f" protKL={protective_kl_last:.3f}" if protective_on else ""
            kg_info = ""
            if knowledge_gate_on:
                kg = locals().get("knowledge_now", last_checkpoint_knowledge)
                kg_info = (
                    f" kgNLL={kg.get('answer_nll', float('nan')):.3f}"
                    f" kgMargin={kg.get('mean_correct_margin', float('nan')):+.3f}"
                )
            if verbose:
                print(f"    step {step+1:4d}: CE={ce:.4f} (d={ce - baseline:+.4f}) "
                      f"I_loc={i_phase:.3f} lam2={lambda_2:.2e} C={C:.2e} "
                      f"phase[{phase_traj[-1]}] "
                      f"rb={rollbacks}/{emergency_rollbacks}/{knowledge_rollbacks}"
                      f"{prot_info}{kg_info}{npd_info}")

    # -------- Final eval + restore best state (LoRA-pattern) --------
    final_ce = _eval_ce(model, ev, device)
    if best_ce < final_ce - 1e-4:
        if verbose:
            print(f"  Restoring best state (CE {best_ce:.4f} vs final {final_ce:.4f})")
        for name, p in target_params:
            p.data.copy_(best_snap[name].to(p.device))
        if parameter_mask_enforcer is not None:
            parameter_mask_enforcer()
        parameter_updates.reset_from_stored("best-state-restore", moments=(m_state, v_state))
        # The returned shared context must describe the returned weights, not
        # the later trajectory that the best-state restore just discarded.
        rebuild_fiedler_and_bases(
            context,
            model,
            info,
            cal,
            rebuild_bases=False,
            seed=seed,
            verbose=False,
        )
        fiedler_vec = context.fiedler_vec
        lambda_2 = context.lambda_2
        _adj = context.adj
        fiedler_per_head = context.fiedler_per_head
        k_bar = context.k_bar
        head_labels = context.head_labels
        head_dirs = context.head_dirs
        post_loss = best_ce
    else:
        post_loss = final_ce
    knowledge_post = (
        evaluate_knowledge_gate(model, knowledge_gate_batches)
        if knowledge_gate_on else {}
    )
    final_knowledge_failed = (
        knowledge_gate_on
        and not _knowledge_gate_passes(
            knowledge_post,
            knowledge_reference,
            max_nll_increase=knowledge_gate_max_nll_increase,
            max_margin_drop=knowledge_gate_max_margin_drop,
        )
    )
    acceptance_loss = (
        _eval_ce(model, acceptance_batches, device)
        if acceptance_ev is not None else post_loss
    )
    final_ce_failed = (
        acceptance_ce_overrun is not None
        and acceptance_loss - acceptance_reference
        > acceptance_ce_overrun
    )
    transaction_failed = (
        rollbacks > 0
        or emergency_rollbacks > 0
        or knowledge_rollbacks > 0
        or final_knowledge_failed
        or final_ce_failed
    )
    if transactional_rollback and transaction_failed:
        for name, parameter in target_params:
            parameter.data.copy_(entry_snap[name].to(parameter.device))
        if parameter_mask_enforcer is not None:
            parameter_mask_enforcer()
        parameter_updates.reset_from_stored("transaction-reject", moments=(m_state, v_state))
        post_loss = _eval_ce(model, ev, device)
        acceptance_loss = (
            _eval_ce(model, acceptance_batches, device)
            if acceptance_ev is not None else post_loss
        )
        knowledge_post = (
            evaluate_knowledge_gate(model, knowledge_gate_batches)
            if knowledge_gate_on else {}
        )
        if final_ce_failed and emergency_rollbacks == 0:
            emergency_rollbacks += 1
        if final_knowledge_failed and knowledge_rollbacks == 0:
            knowledge_rollbacks += 1
    loss_traj.append(post_loss)

    damage = pre_loss - baseline
    recovery = (pre_loss - post_loss) / damage * 100 if abs(damage) > 1e-8 else 0.0

    if verbose:
        print(f"  shannon_recovery DONE: pre={pre_loss:.4f} post={post_loss:.4f} "
              f"Δ={post_loss - baseline:+.4f} recovery={recovery:+.2f}% "
              f"soft_gate={rollbacks} emergency={emergency_rollbacks} "
              f"knowledge={knowledge_rollbacks}")

    return RecoveryResult(
        baseline_loss=baseline,
        pre_recovery_loss=pre_loss,
        post_recovery_loss=post_loss,
        recovery_pct=recovery,
        n_cycles=reported_cycles,
        n_steps=total_steps,
        loss_trajectory=loss_traj,
        coherence_capital_trajectory=cc_traj,
        phase_trajectory=phase_traj,
        lambda2_trajectory=lam_traj,
        gate_rollbacks=rollbacks + emergency_rollbacks + knowledge_rollbacks,
        knowledge_gate_rollbacks=knowledge_rollbacks,
        knowledge_gate_pre=knowledge_pre,
        knowledge_gate_post=knowledge_post,
        knowledge_gate_reference=knowledge_reference,
        acceptance_loss=acceptance_loss,
        time_sec=time.time() - t0,
        projection_bypass=projection_bypass,
        update_precision=update_precision,
        effective_update_diagnostics=parameter_updates.receipt(),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_ce(model: nn.Module, ev: list[torch.Tensor], device, n: int | None = None) -> float:
    """Evaluate mean CE over eval batches.

    Delegates to _utils.eval_loss for consistency with the rest of the pipeline
    (NaN fallback, mm_token_type_ids handling, full-batch sweep). Uses the
    FULL eval set by default so skip-guard comparisons against `baseline`
    stay on the same eval basis.
    """
    batches = ev if n is None else ev[:n]
    return float(_canonical_eval_loss(model, batches, device))


@torch.no_grad()
def _compute_k_bar(model: nn.Module, info: ModelInfo) -> float:
    """Mean Frobenius norm of O-proj head slices — proxy for K_bar."""
    o_params = _find_o_proj_params(model)
    norms = []
    for l_idx, (name, param) in o_params.items():
        W = param.data.float()
        for h in range(info.n_heads):
            hs, he = h * info.head_dim, (h + 1) * info.head_dim
            if W.shape[0] >= info.n_heads * info.head_dim and he <= W.shape[0]:
                norms.append(float(W[hs:he, :].norm().item()))
            elif W.shape[1] >= info.n_heads * info.head_dim and he <= W.shape[1]:
                norms.append(float(W[:, hs:he].norm().item()))
    return float(np.mean(norms)) if norms else 0.0


def _compute_mean_grad_norm(
    target_params: list[tuple[str, nn.Parameter]], n_heads: int, head_dim: int
) -> float:
    """Mean per-head gradient norm across all target params (for budget conservation).

    Uses role-based head-axis detection so q/k/v and o are sliced on the correct
    axis even when d_model == n_heads·head_dim (no tiebreak bug).
    """
    norms = []
    for name, p in target_params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        head_axis, _ = _detect_head_axis(name, tuple(g.shape), n_heads, head_dim)
        if head_axis is None:
            continue
        for h in range(n_heads):
            hs, he = h * head_dim, (h + 1) * head_dim
            if head_axis == 0 and he <= g.shape[0]:
                norms.append(float(g[hs:he, :].norm().item()))
            elif head_axis == 1 and he <= g.shape[1]:
                norms.append(float(g[:, hs:he].norm().item()))
    return float(np.mean(norms)) if norms else 0.0


def _detect_factored_dmodel_axis(
    name: str,
    shape: tuple[int, int],
    d_model: int,
) -> "tuple[int, str] | None":
    """Detect d_model substrate axis on factored shapes (Option B).

    Returns (axis, basis_role) for factored params whose d_model substrate
    axis can be Casimir-projected through the residual-stream basis. Used
    by `BilinearFactoredMLP.U`, `ClusterSharedLinear.cluster_U` (Q-side),
    and `ClusterSharedLinearO.cluster_U` (O-side). Returns None for any
    param without a d_model substrate axis (V_gate, V_up, cluster_V, etc.).

    axis: 0 if d_model is rows, 1 if cols.
    basis_role: "qkv_in" (residual-stream Casimir basis at the layer).

    The d_model substrate is the residual stream (the same substrate
    q/k/v_proj read from). The `qkv_in` Casimir basis captured at the
    layer is the empirical low-l basis on this substrate. Projecting
    the d_model axis of a factored param's gradient restricts updates
    to directions the residual-stream activations excite — same gauge
    regularization as v12 Gemma 4 IT recipe applied to factored shapes.
    """
    is_dmodel_rows = shape[0] == d_model
    is_dmodel_cols = shape[1] == d_model

    # Bilinear MLP shared input basis: U [d_model, r]. Bilinear's U reads
    # from gate_proj/up_proj input — that's POST-MLP-RMSNorm in Qwen3/
    # Llama/Mistral, distinct from the post-attn-RMSNorm seen by q_proj.
    # Use the dedicated mlp_in basis captured at gate_proj input.
    if "_bilinear.U" in name and is_dmodel_rows:
        return (0, "mlp_in")

    # Cluster-share Q-side (ClusterSharedLinear): cluster_U registered as
    # nn.ParameterDict — names like "...cluster_U.0", "...cluster_U.1", ...
    # Q-side U has d_model as ROWS [d_model, r_c]. Reads attention input
    # (post-attn-RMSNorm), same substrate as q_proj → qkv_in basis.
    if (
        "cluster_U" in name
        and "q_proj" in name
        and is_dmodel_rows
    ):
        return (0, "qkv_in")

    # Cluster-share O-side (ClusterSharedLinearO): cluster_U has d_model
    # as COLS [r_c, d_model]. Same `qkv_in` Casimir basis applies (it's
    # the residual-stream substrate basis at the layer; whether read or
    # written, the empirical low-l directions are the same set).
    if (
        "cluster_U" in name
        and "o_proj" in name
        and is_dmodel_cols
    ):
        return (1, "qkv_in")

    # Conservative fallback for compatible cluster implementations whose
    # parameter path omits q_proj/o_proj.
    if "cluster_U" in name and is_dmodel_rows and not is_dmodel_cols:
        return (0, "qkv_in")
    if "cluster_U" in name and is_dmodel_cols and not is_dmodel_rows:
        return (1, "qkv_in")

    return None


def _detect_head_axis(
    name: str,
    shape: tuple[int, int],
    n_heads: int,
    head_dim: int,
) -> "tuple[int | None, int]":
    """Role-based head-axis detection with per-weight d_eff.

    Returns (head_axis, d_eff):
    - head_axis = 0 if rows are head-structured, 1 if cols, None to skip
    - d_eff = size of the OTHER axis (the substrate the cluster centroid
      lives on for this weight: d_model for unfactored, rank for factored
      sub-weights that preserve the head axis).

    Uses `param_role` from casimir_basis to disambiguate when both axes
    happen to equal n_heads·head_dim (common on models where d_model ==
    n_heads·head_dim — Qwen3-8B, SmolLM2, etc.).

    Shape expectations (role "o_in", o_proj reads head-space INPUT):
        unfactored:   [d_model,             n_heads·head_dim]  → axis 1, d_eff = d_model
        .down.weight: [rank,                n_heads·head_dim]  → axis 1, d_eff = rank
        .up.weight:   [d_model,             rank]              → None (no head axis)

    Shape expectations (role "qkv_in", q/k/v_proj OUTPUT is head-space):
        unfactored:   [n_heads·head_dim,    d_model]           → axis 0, d_eff = d_model
        .down.weight: [rank,                d_model]           → None (no head axis)
        .up.weight:   [n_heads·head_dim,    rank]              → axis 0, d_eff = rank

    GQA K/V with n_kv_heads ≠ n_heads: rows_match/cols_match use n_heads·head_dim
    so K/V get skipped here. Handled by separate machinery if needed.
    """
    role = param_role(name)
    if role is None:
        return None, 0
    target_len = n_heads * head_dim
    rows_match = shape[0] == target_len
    cols_match = shape[1] == target_len

    if role == "o_in":
        if cols_match:
            return 1, shape[0]
        return None, 0
    if role == "qkv_in":
        if rows_match:
            return 0, shape[1]
        return None, 0
    return None, 0


def _apply_structural_push_additive(
    g: torch.Tensor,
    param: torch.Tensor,
    l_idx: int | None,
    name: str,
    n_heads: int,
    head_dim: int,
    fiedler_per_head: dict[tuple[int, int], float],
    mean_fiedler: float,
    i_phase: float,
    lambda_struct: float,
    d_model: int | None = None,
    apply_dim_correction: bool = True,
) -> torch.Tensor:
    """Canonical LT-174 additive structural push on S^(d-1):
        Δg = −η · λ · √d_eff · I_φ · (S_h) · ŵ_h · |g_h|

    Dimensional generalization from S¹ (canon) to S^(d−1) (transformers):
    On S¹, I_φ saturates near 1 when oscillators align and the bare push
    η·I_φ·S is O(η). On S^(d−1), I_φ is concentration-of-measure-diluted
    — a cluster of unit vectors on S^4095 has mean-norm baseline 1/√d,
    so even well-aligned clusters show I_φ ≈ 0.1–0.3 instead of 0.7–0.95.
    The structural push becomes dimensionally suppressed by √d_eff,
    paralleling the BKT death-threshold generalization τ(d) = 0.96/√d
    (coherence_guided_transformer_pruning/paper.tex).

    Correction: multiply push magnitude by √d_eff where d_eff = d_model
    (for write-back / read-side weights on S^(d_model−1)) or head_dim
    (for per-head intrinsic subspace). Use d_model as the outer dim
    since the residual-stream state itself is the S^(d_model−1)
    substrate that cluster PAS measures alignment on.

    Mathematical motivation (unchanged). For Kuramoto coupling
    K_ij = |W_h^i · W_h^j|_F between heads, increasing K_ij at bridges
    means pushing W_h along its OWN direction — self-scaling that grows
    |W_h|_F. Mean-subtracted sensitivity S_h = f_h − ⟨f⟩ is positive
    at bridges, negative at bulk, budget-neutral per LT-174 Thm 4.1.

    Sign convention (unchanged). Optimizer does w -= η·g. To add push
    along ŵ_h we subtract it from the gradient.
    """
    if l_idx is None or not fiedler_per_head:
        return g

    # Role-based head-axis detection (fixed 2026-04-23 session 2).
    # Previously used shape.size >= n_heads*head_dim with rows-first tiebreak,
    # which on models where d_model == n_heads·head_dim incorrectly slices
    # o_proj along rows (wrong axis). Role-based resolution disambiguates AND
    # extends coverage to factored sub-weights that preserve the head axis
    # (e.g., o_proj.down.weight cols, q_proj.up.weight rows).
    head_axis, d_eff = _detect_head_axis(name, tuple(g.shape), n_heads, head_dim)
    if head_axis is None:
        return g

    # Dimensional correction uses the NON-head axis size (per-weight d_eff).
    # For unfactored: d_eff = d_model (residual substrate). For factored
    # sub-weights: d_eff = rank (rank-space substrate). Matches the canon
    # BKT-transfer τ(d) = 0.96/√d applied to whichever substrate the cluster
    # centroid projects through at this weight.
    if apply_dim_correction:
        dim_correction = float(d_eff) ** 0.5
    else:
        dim_correction = 1.0

    g_out = g.clone()
    w = param.detach()
    for h in range(n_heads):
        hs, he = h * head_dim, (h + 1) * head_dim
        f_h = fiedler_per_head.get((l_idx, h), 0.0)
        s_h = f_h - mean_fiedler  # mean-subtracted LT-174 push
        if abs(s_h) < 1e-12:
            continue

        if head_axis == 0:
            if he > g.shape[0]:
                continue
            g_slice = g_out[hs:he, :]
            w_slice = w[hs:he, :]
        else:
            if he > g.shape[1]:
                continue
            g_slice = g_out[:, hs:he]
            w_slice = w[:, hs:he]

        w_norm = w_slice.norm()
        g_norm = g_slice.norm()
        if w_norm < 1e-10 or g_norm < 1e-10:
            continue
        push = (lambda_struct * dim_correction * i_phase * s_h
                * (w_slice / w_norm) * g_norm)
        g_slice_new = g_slice - push
        if head_axis == 0:
            g_out[hs:he, :] = g_slice_new
        else:
            g_out[:, hs:he] = g_slice_new

    return g_out


def _apply_structural_push_additive_cluster(
    g: torch.Tensor,
    param: torch.Tensor,
    l_idx: int | None,
    name: str,
    n_heads: int,
    head_dim: int,
    fiedler_per_head: dict[tuple[int, int], float],
    mean_fiedler: float,
    head_labels: "np.ndarray | None",
    head_dirs: "dict[tuple[int, int], torch.Tensor] | None",
    cluster_centroids: "dict[int, torch.Tensor] | None",
    i_phase: float,
    lambda_struct: float,
    d_model: int,
    apply_dim_correction: bool = True,
) -> torch.Tensor:
    """Canonical Kuramoto-attraction cluster-centroid push (v9).

    Replaces v8's self-scaling ŵ_h direction with the canonical Kuramoto
    attraction toward the cluster centroid on S^(d_model−1). Heads in the
    same PLM cluster (from measure_head_iphase_local) pull each other
    toward a shared write direction — the paradigm-direct coherence
    ascent for multi-head attention as a coupled-oscillator network.

        Δg = −η · λ · √d_model · I_φ · S_h · T(ŵ_h → centroid_c) · |g_h|

    where
        S_h = f_h − ⟨f⟩                     mean-subtracted Fiedler (LT-174)
        ŵ_h = head_dirs[(l, h)]              current unit write direction
        c(h) = head_labels[l · n_heads + h]  PLM cluster assignment
        centroid_c = ⟨ŵ_j⟩_{j ∈ c}           normalized cluster mean (unit)
        T(u, v) = v − (u·v) u                tangent of v at u ∈ S^(d_model−1)

    T is the canonical attraction direction on the sphere: tangent to
    S^(d_model−1) at ŵ_h, pointing toward centroid_c, with ‖T‖ vanishing
    at sync (ŵ_h ≈ centroid) and maximal at antipode. The budget-neutral
    mean-subtracted S_h preserves LT-174 Thm 4.1 conservation.

    Head-axis detection (v9 conservative):
    Fires only on unfactored attention weights where one axis is exactly
    n_heads·head_dim and the other is d_model. Skips:
    - FactoredLinear sub-weights (.down, .up): non-head axis is rank, not
      the d_model substrate the centroid lives on. Pushing through the
      factored decomposition requires additional machinery.
    - GQA K/V (n_kv_heads ≠ n_heads) until future per-KV-head clustering.
    - MLP weights (no head structure).

    Sign convention: optimizer does w ← w − η·g. We subtract push from g
    so w gains +push offset. At bridges (s_h > 0) this pushes w toward
    centroid direction (sync). At bulk (s_h < 0) it pushes away (budget
    conservation via LT-174).
    """
    if l_idx is None or head_labels is None or head_dirs is None:
        return g
    if not fiedler_per_head or not cluster_centroids:
        return g

    # Role-based head-axis detection (fixed 2026-04-23 session 2).
    # Previously used exact-match on axis sizes + rows-first priority, which
    # on models where d_model == n_heads·head_dim incorrectly slices o_proj
    # along rows (wrong axis).
    head_axis, d_eff = _detect_head_axis(name, tuple(g.shape), n_heads, head_dim)
    if head_axis is None:
        return g

    # v9 cluster push requires the centroid's ambient dim (d_model) to match
    # the weight's non-head axis. On factored sub-weights the non-head axis
    # is rank-space, and the d_model-space centroid can't be broadcast
    # directly. Skip in that case — v9.1 will add rank-space centroid
    # projection via the up-weight.
    if d_eff != d_model:
        return g

    dim_correction = float(d_eff) ** 0.5 if apply_dim_correction else 1.0

    g_out = g.clone()

    for h in range(n_heads):
        hs, he = h * head_dim, (h + 1) * head_dim
        f_h = fiedler_per_head.get((l_idx, h), 0.0)
        s_h = f_h - mean_fiedler
        if abs(s_h) < 1e-12:
            continue

        flat_idx = l_idx * n_heads + h
        if flat_idx >= head_labels.shape[0]:
            continue
        c = int(head_labels[flat_idx])
        centroid = cluster_centroids.get(c)
        if centroid is None:
            continue

        h_dir = head_dirs.get((l_idx, h))
        if h_dir is None:
            continue
        h_dir_t = h_dir.to(device=g.device, dtype=g.dtype)
        centroid_t = centroid.to(device=g.device, dtype=g.dtype)

        # Kuramoto tangent attraction: T = centroid − (ŵ·centroid) ŵ ∈ T_{ŵ}S^(d-1)
        cos_h_c = float((h_dir_t * centroid_t).sum().item())
        tangent = centroid_t - cos_h_c * h_dir_t    # [d_model]
        tangent_norm = tangent.norm()
        if tangent_norm < 1e-8:
            continue  # already at sync with centroid — no push needed

        if head_axis == 0:
            g_slice = g_out[hs:he, :]   # [head_dim, d_model]
            # Broadcast tangent across head_dim rows; /√head_dim keeps Frobenius
            # norm of push_dir equal to ‖tangent‖ (so push bound is natural T).
            push_dir = tangent.unsqueeze(0).expand(head_dim, -1) / (head_dim ** 0.5)
        else:
            g_slice = g_out[:, hs:he]   # [d_model, head_dim]
            push_dir = tangent.unsqueeze(1).expand(-1, head_dim) / (head_dim ** 0.5)

        g_norm = g_slice.norm()
        if g_norm < 1e-10:
            continue

        push = lambda_struct * dim_correction * i_phase * s_h * push_dir * g_norm
        g_slice_new = g_slice - push

        if head_axis == 0:
            g_out[hs:he, :] = g_slice_new
        else:
            g_out[:, hs:he] = g_slice_new

    return g_out


def _compute_cluster_centroids(
    head_labels: "np.ndarray",
    head_dirs: dict,
    n_heads: int,
) -> "dict[int, torch.Tensor]":
    """Build {cluster_id: unit_centroid} from flat head_labels + head_dirs.

    For each cluster, average the unit write directions of all its member
    heads (across all layers) and renormalize. The resulting centroid is
    a unit vector on S^(d_model−1) representing the cluster's shared
    write direction — the attractor for Kuramoto sync within the cluster.
    """
    if head_dirs is None or head_labels is None:
        return {}
    members: dict[int, list] = {}
    for (l, h), vec in head_dirs.items():
        flat_idx = l * n_heads + h
        if flat_idx >= head_labels.shape[0]:
            continue
        c = int(head_labels[flat_idx])
        members.setdefault(c, []).append(vec)
    centroids: dict[int, torch.Tensor] = {}
    for c, vecs in members.items():
        if not vecs:
            continue
        stacked = torch.stack(vecs)        # [n_members, d_model] on CPU
        mean_v = stacked.mean(dim=0)
        nrm = mean_v.norm().clamp(min=1e-6)
        centroids[c] = mean_v / nrm
    return centroids


def _fiedler_weight_gradient(
    g: torch.Tensor,
    l_idx: int | None,
    name: str,
    n_heads: int,
    head_dim: int,
    fiedler_per_head: dict[tuple[int, int], float],
    strength: float,
    mean_grad_norm: float,
) -> torch.Tensor:
    """Apply Shannon-CLR Fiedler weighting to gradient per head slice.

    bridge_protection = 1 - strength * f_norm
    Budget conservation: subtract mean per-head gradient so sum is preserved.

    For bonds at bridges (high Fiedler sensitivity), updates are scaled down
    (protection). For bulk bonds (low Fiedler), updates proceed normally.
    Net effect: K flow is redistributed from bulk to bridges, not added.
    """
    if l_idx is None or not fiedler_per_head:
        return g

    g_out = g.clone()
    # Slice direction depends on weight shape (n_heads*hd × d or d × n_heads*hd)
    cols_heads = g.shape[1] >= n_heads * head_dim
    rows_heads = g.shape[0] >= n_heads * head_dim

    if not (cols_heads or rows_heads):
        return g_out

    for h in range(n_heads):
        hs, he = h * head_dim, (h + 1) * head_dim
        f_norm = fiedler_per_head.get((l_idx, h), 0.0)
        bridge_protection = 1.0 - strength * f_norm     # in [1-strength, 1]

        if rows_heads and he <= g.shape[0]:
            # Subtract mean → budget conservation, then scale by protection
            g_slice = g_out[hs:he, :]
            slice_norm = g_slice.norm()
            if mean_grad_norm > 0 and slice_norm > 0:
                # Mean-subtract in the norm sense (LT-174 budget conservation)
                excess = (slice_norm.item() - mean_grad_norm) / max(slice_norm.item(), 1e-8)
                g_out[hs:he, :] = g_slice * bridge_protection * (1.0 - excess)
            else:
                g_out[hs:he, :] = g_slice * bridge_protection
        elif cols_heads and he <= g.shape[1]:
            g_slice = g_out[:, hs:he]
            slice_norm = g_slice.norm()
            if mean_grad_norm > 0 and slice_norm > 0:
                excess = (slice_norm.item() - mean_grad_norm) / max(slice_norm.item(), 1e-8)
                g_out[:, hs:he] = g_slice * bridge_protection * (1.0 - excess)
            else:
                g_out[:, hs:he] = g_slice * bridge_protection

    return g_out
