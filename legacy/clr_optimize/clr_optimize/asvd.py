"""Stage 3c: Activation-aware SVD materialization on Q and O projections.

This stage replaces Q and W_O (attention-output) weights with physical
rank-factored FactoredLinear modules, producing a ~10% parameter reduction
on SmolLM2-360M at Δ ≤ 0.1 on WikiText-2 cross-entropy, zero training.

Pipeline position
=================
Runs AFTER dampen (so we factor dampened weights — dampen cannot operate on
computed-property weights) and BEFORE wquant (so the quantizer sees the
factored sub-matrices and routes them correctly through the hybrid dispatch
added in clr_optimize.weights). The ordering is:
    anatomy → prune → channels → kv → dampen → ASVD → wquant → mixmlp → evaluate

Contributions in this module
============================
- FactoredLinear: physical rank-factored replacement for nn.Linear, exposing
  .weight as a computed property (A @ B) so downstream code (anatomy scanner,
  weight quantizer, etc.) sees a normal weight matrix without needing to know
  about the factoring.
- asvd_factor_weight: activation-aware low-rank factoring with the balanced
  sqrt(S) split that makes the factors quant-friendly (fiber_bundle_compression
  paper §8).
- materialize_asvd_into_linear: replaces an nn.Linear attribute in place with
  a FactoredLinear using the above factoring.
- materialize_attn_qo: the stage entry point — captures attention-layer inputs
  on calibration data and materializes q_proj and o_proj (or architecture
  equivalents) on every layer.
- load_phase3_profile / apply_rank_ceiling: paradigm-informed per-layer
  ceiling on per-weight rank derived from a Phase 3 per-boundary
  sufficient-rank scan (DIMENSIONAL_REDUCTION_ROADMAP Phase 3). A weight
  that writes into / reads from a residual boundary with capacity
  sufficient_rank(l) cannot usefully carry more than (scale ·
  sufficient_rank(l)) directions, so the rank used at that layer is
  min(user-requested, scale · sufficient_rank(l)). No-op if no profile
  is supplied.

Uses the balanced sqrt split (A = U√S, B = √S V^T L^{-1}) by default so that
downstream quantization (clr_optimize.weights.quantize_weights) can operate
on the factored sub-matrices without the per-row quantization bins being
dominated by the top singular value.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from clr_optimize.model_info import ModelInfo


# ---------------------------------------------------------------------------
# Phase 3 rank profile (paradigm-informed per-layer ceiling)
# ---------------------------------------------------------------------------

def load_phase3_profile(
    path: str | Path,
    field: str = "sufficient_rank",
) -> dict[int, int]:
    """Load a per-boundary rank profile from a Phase 3 JSON artifact.

    Phase 3 (DIMENSIONAL_REDUCTION_ROADMAP §Phase 3) is the per-boundary
    sufficient-rank scan on a pristine model: for each residual boundary
    ``l``, the minimum rank at which SVD truncation keeps Δ_CE ≤ τ_gate
    (τ=0.1 on Qwen3-8B). On Qwen3-8B the profile is U-shaped, with
    L1=298 at the tightest and L34=2044 at the widest.

    The loader accepts the canonical artifact shape produced by
    ``scripts/experiment_per_boundary_svd_sweep.py``::

        {
          "model": ...,
          "d_model": ...,
          "boundaries": {"0": {"sufficient_rank": 750, ...}, ...}
        }

    Parameters
    ----------
    path
        JSON path (string or pathlib.Path).
    field
        Which entry to read per boundary. Defaults to ``"sufficient_rank"``
        (Phase 3 τ=0.1 bound). Also accepts ``"d_95"`` or ``"d_99"`` if
        the caller wants the looser spectral-energy ceilings; in that
        case the value is read from ``boundaries[l]["spectrum"]``.

    Returns
    -------
    dict[int, int]
        ``{layer_index: rank}``. Only entries with positive integer rank
        are included. Raises ``ValueError`` if no entries survive.
    """
    p = Path(path)
    with p.open() as f:
        data = json.load(f)

    boundaries = data.get("boundaries")
    if not isinstance(boundaries, dict):
        raise ValueError(
            f"Phase 3 profile {p} missing 'boundaries' dict"
        )

    profile: dict[int, int] = {}
    for key, entry in boundaries.items():
        try:
            l_idx = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        if field in entry:
            raw = entry.get(field)
        else:
            spectrum = entry.get("spectrum", {})
            raw = spectrum.get(field) if isinstance(spectrum, dict) else None
        if isinstance(raw, (int, float)) and raw > 0:
            profile[l_idx] = int(raw)

    if not profile:
        raise ValueError(
            f"No valid '{field}' entries found in Phase 3 profile {p}"
        )
    return profile


def apply_rank_ceiling(
    requested: int,
    layer_idx: int,
    profile: dict[int, int] | None,
    scale: float,
    min_rank: int = 1,
) -> tuple[int, bool]:
    """Apply a paradigm-informed per-layer rank ceiling.

    Returns the (possibly reduced) rank and a flag indicating whether the
    ceiling actually bound the request (``requested > ceiling``). If no
    profile is supplied or the layer is absent from the profile, the
    request passes through unchanged.

    Parameters
    ----------
    requested
        Rank the caller wants to use at this layer.
    layer_idx
        Decoder-block index, matching the Phase 3 boundary convention
        (boundary ``l`` is the residual entering layer ``l``).
    profile
        Result of :func:`load_phase3_profile`, or ``None`` to disable.
    scale
        Multiplier applied to the profile rank before capping. ``1.0``
        is the tightest paradigm-direct reading; ``2.0`` corresponds to
        the ``2·d_total`` fiber-preserving bound from the fiber-bundle
        paper when the profile is a ``d_total`` estimate.
    min_rank
        Lower clamp to avoid degenerate rank-0 factorings when a profile
        entry is unexpectedly small.
    """
    if profile is None or layer_idx not in profile:
        return int(max(min_rank, requested)), False
    ceiling = int(round(float(scale) * float(profile[layer_idx])))
    ceiling = max(min_rank, ceiling)
    if requested <= ceiling:
        return int(requested), False
    return int(ceiling), True


# ---------------------------------------------------------------------------
# FactoredLinear (physical rank-factored Linear replacement)
# ---------------------------------------------------------------------------

class FactoredLinear(nn.Module):
    """Drop-in rank-k factored replacement for nn.Linear.

    Computes y = up(down(x)) via two smaller matmuls instead of one large one.
    Parameter count drops from (d_out * d_in) to rank * (d_out + d_in), and
    forward-pass FLOPs drop similarly.

    Exposes `.weight` as a computed @property (A @ B) so downstream code that
    reads mod.weight — anatomy scanners, dampen, and the quantizer — sees a
    normal dense matrix.  The quantizer is aware of the factoring via a
    duck-typing check on `.down` / `.up` attributes and routes factored
    sub-matrices through an appropriate per-row-per-group absmax path
    (see clr_optimize.weights._is_factored_linear_sub).
    """

    def __init__(
        self,
        in_features: int,
        rank: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        kw = {"device": device, "dtype": dtype}
        self.down = nn.Linear(in_features, rank, bias=False, **kw)
        self.up = nn.Linear(rank, out_features, bias=bias, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, rank={self.rank}, "
            f"out_features={self.out_features}, "
            f"bias={self.up.bias is not None}"
        )

    @property
    def weight(self) -> torch.Tensor:
        """Effective rank-k weight matrix A @ B.

        This is a COMPUTED VIEW, not a stored Parameter.  It is not an
        nn.Parameter, so get_all_weight_modules in ModelInfo now filters
        FactoredLinear out of the quantization iteration and surfaces the
        real sub-Linears (self.down, self.up) instead.
        """
        return self.up.weight @ self.down.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.up.bias

    @classmethod
    def from_factors(
        cls,
        A: torch.Tensor,  # [out, rank]
        B: torch.Tensor,  # [rank, in]
        bias: torch.Tensor | None,
        device,
        dtype,
    ) -> "FactoredLinear":
        """Build a FactoredLinear from pre-computed A, B factors."""
        out_features, rank = A.shape
        rank_b, in_features = B.shape
        assert rank == rank_b, f"rank mismatch: A={A.shape}, B={B.shape}"

        mod = cls(
            in_features=in_features,
            rank=rank,
            out_features=out_features,
            bias=(bias is not None),
            device=device,
            dtype=dtype,
        )
        # Linear weight layout: [out_features, in_features]
        # self.down (in=in_features, out=rank) → weight = [rank, in] = B
        # self.up   (in=rank,        out=out)   → weight = [out, rank] = A
        mod.down.weight.data = B.to(device=device, dtype=dtype)
        mod.up.weight.data = A.to(device=device, dtype=dtype)
        if bias is not None:
            mod.up.bias.data = bias.to(device=device, dtype=dtype)
        return mod


# ---------------------------------------------------------------------------
# Factoring with balanced sqrt(S) split (the quant-friendly default)
# ---------------------------------------------------------------------------

def _asvd_factor_weight(
    weight: torch.Tensor,
    X: torch.Tensor,
    rank: int,
    eps: float = 1e-5,
    balance_sqrt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Activation-aware rank-k factoring of `weight` based on calibration `X`.

    Minimizes ||X W^T − X W_k^T||_F over rank-k approximations.  Uses
    eigendecomposition of the input second moment (more robust to
    rank-deficient Σ than Cholesky).

    balance_sqrt=True (default): A = U_k √S_k, B = √S_k V_k^T L^{-1}.  The
    singular-value mass is split symmetrically between A and B, giving both
    sub-matrices balanced column/row magnitudes.  This is a MANDATORY
    prerequisite for composing with per-row or per-block quantization; the
    legacy split (A = U_k S_k, B = V_k^T L^{-1}) concentrates mass in A's
    first columns and makes per-row max_abs dominated by the top singular
    value, breaking the Gaussian assumption of RHT+Lloyd-Max.

    Returns (A, B) with A: [out, rank], B: [rank, in], and W ≈ A @ B.
    """
    out_dim, in_dim = weight.shape

    # DEVICE CONSISTENCY: entire operation happens on CPU.
    # Previously mixed: Sigma/L computed on X's device, W on CPU → multi-GPU fail.
    # CPU is the only device guaranteed to have full torch.linalg support (MPS
    # lacks SVD for some shapes, multi-GPU models have per-layer device scatter).
    N = X.shape[0]
    X_f = X.to(torch.float32).cpu()
    Sigma = (X_f.T @ X_f) / max(N, 1)
    Sigma = 0.5 * (Sigma + Sigma.T)

    # Eigendecomposition of Sigma with eigenvalue clamping
    try:
        eigvals, eigvecs = torch.linalg.eigh(Sigma)
    except torch._C._LinAlgError:
        return _asvd_factor_naive(weight, rank, balance_sqrt=balance_sqrt)

    eigvals = torch.flip(eigvals, dims=[0])
    eigvecs = torch.flip(eigvecs, dims=[1])

    max_eig = eigvals[0].abs().clamp(min=1e-30)
    eig_floor = (eps * max_eig).item()
    eigvals_clamped = eigvals.clamp(min=eig_floor)

    sqrt_D = eigvals_clamped.sqrt()
    inv_sqrt_D = 1.0 / sqrt_D

    # L, L_inv on CPU (matches Sigma's device)
    L = eigvecs * sqrt_D.unsqueeze(0)       # [in, in], L L^T ≈ Σ
    L_inv = inv_sqrt_D.unsqueeze(-1) * eigvecs.T  # [in, in]

    # W also on CPU — consistency with L
    W_f = weight.float().cpu()
    W_L = W_f @ L

    if not torch.isfinite(W_L).all():
        return _asvd_factor_naive(weight, rank, balance_sqrt=balance_sqrt)

    try:
        U, S, Vh = torch.linalg.svd(W_L, full_matrices=False)
    except torch._C._LinAlgError:
        return _asvd_factor_naive(weight, rank, balance_sqrt=balance_sqrt)

    rank = min(rank, len(S))
    U_k = U[:, :rank]
    S_k = S[:rank]
    Vh_k = Vh[:rank, :]

    if balance_sqrt:
        sqrt_S = S_k.sqrt()
        A = U_k * sqrt_S.unsqueeze(0)                    # [out, rank]
        B = sqrt_S.unsqueeze(1) * (Vh_k @ L_inv)         # [rank, in]
    else:
        A = U_k * S_k.unsqueeze(0)
        B = Vh_k @ L_inv

    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        return _asvd_factor_naive(weight, rank, balance_sqrt=balance_sqrt)

    return A, B


def _asvd_factor_naive(
    weight: torch.Tensor,
    rank: int,
    balance_sqrt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Naive SVD factoring (no activation weighting).  Used as a fallback when
    the weighted path fails due to numerical issues."""
    W_f = weight.to(torch.float32)
    U, S, Vh = torch.linalg.svd(W_f, full_matrices=False)
    rank = min(rank, len(S))
    if balance_sqrt:
        sqrt_S = S[:rank].sqrt()
        A = U[:, :rank] * sqrt_S.unsqueeze(0)
        B = sqrt_S.unsqueeze(1) * Vh[:rank, :]
    else:
        A = U[:, :rank] * S[:rank].unsqueeze(0)
        B = Vh[:rank, :]
    return A, B


def materialize_asvd_into_linear(
    parent: nn.Module,
    attr_name: str,
    X: torch.Tensor,
    rank: int,
    balance_sqrt: bool = True,
) -> dict:
    """Replace parent.<attr_name> (an nn.Linear) with a FactoredLinear.

    Returns info dict with param / FLOPs accounting.
    """
    linear: nn.Linear = getattr(parent, attr_name)
    device = linear.weight.device
    dtype = linear.weight.dtype

    out_dim, in_dim = linear.weight.shape
    A, B = _asvd_factor_weight(linear.weight.data, X, rank,
                                balance_sqrt=balance_sqrt)
    A = A.to(device=device, dtype=dtype)
    B = B.to(device=device, dtype=dtype)

    bias_tensor = linear.bias.data if linear.bias is not None else None
    factored = FactoredLinear.from_factors(
        A=A, B=B, bias=bias_tensor, device=device, dtype=dtype,
    )
    setattr(parent, attr_name, factored)

    orig_params = out_dim * in_dim + (out_dim if bias_tensor is not None else 0)
    new_params = (
        rank * in_dim + rank * out_dim
        + (out_dim if bias_tensor is not None else 0)
    )
    orig_flops = out_dim * in_dim
    new_flops = rank * in_dim + rank * out_dim

    return {
        "rank": rank,
        "orig_params": int(orig_params),
        "factored_params": int(new_params),
        "param_savings_frac": float(1 - new_params / max(orig_params, 1)),
        "orig_flops": int(orig_flops),
        "new_flops": int(new_flops),
        "flops_speedup": float(orig_flops / max(new_flops, 1)),
        "saves_when_factored": new_params < orig_params,
        "rel_reconstruction_error": 0.0,  # filled by the stage wrapper if desired
    }


# ---------------------------------------------------------------------------
# Calibration input capture (q_proj and o_proj inputs are distinct)
# ---------------------------------------------------------------------------

def _find_attn(layer) -> nn.Module | None:
    for name in ("self_attn", "attention", "attn"):
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


def _capture_inputs(
    model,
    info: ModelInfo,
    cal_ids: list[torch.Tensor],
    device,
    module_finder,
    max_tokens: int = 8192,
) -> dict:
    """Capture input activations to module_finder(attn) for each layer.

    module_finder is a callable that takes an attention module and returns
    either the target nn.Linear (to hook its pre-hook) or None.
    """
    X: dict = {}
    counts: dict = {}

    def make_hook(l_idx):
        def _pre(_mod, inp):
            if counts.get(l_idx, 0) >= max_tokens:
                return
            x = inp[0] if isinstance(inp, tuple) else inp
            if x.dim() == 3:
                xf = x.reshape(-1, x.shape[-1]).float().cpu()
            else:
                xf = x.float().cpu()
            room = max_tokens - counts.get(l_idx, 0)
            if xf.shape[0] > room:
                xf = xf[:room]
            if l_idx in X:
                X[l_idx] = torch.cat([X[l_idx], xf], dim=0)
            else:
                X[l_idx] = xf
            counts[l_idx] = counts.get(l_idx, 0) + xf.shape[0]
        return _pre

    hooks = []
    for l_idx, layer in enumerate(info.layer_list):
        attn = _find_attn(layer)
        if attn is None:
            continue
        target = module_finder(attn)
        if target is None:
            continue
        hooks.append(target.register_forward_pre_hook(make_hook(l_idx)))

    # For device_map='auto', inputs should go to the device holding the embedding.
    # When device is passed as 'cuda' or 'cuda:0', HF routes correctly.
    # For cross-device models, use first parameter's device.
    try:
        input_device = str(next(model.parameters()).device)
    except StopIteration:
        input_device = device

    with torch.no_grad():
        for b in cal_ids:
            if all(counts.get(l_idx, 0) >= max_tokens
                    for l_idx in range(len(info.layer_list))):
                break
            model(input_ids=b.to(input_device))

    for h in hooks:
        h.remove()
    return X


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------

@dataclass
class AsvdResult:
    n_q_materialized: int
    n_o_materialized: int
    q_rank: int
    o_rank: int
    total_orig_params: int
    total_factored_params: int
    params_saved: int
    param_savings_frac: float
    flops_saved: int
    flops_speedup: float
    time: float
    loss: float | None = None
    delta: float | None = None
    # Paradigm-informed per-layer ranks (Phase 3 ceiling). Populated when
    # materialize_attn_qo is called with rank_profile; otherwise empty.
    q_rank_per_layer: dict[int, int] = field(default_factory=dict)
    o_rank_per_layer: dict[int, int] = field(default_factory=dict)
    rank_profile_used: bool = False
    rank_profile_scale: float | None = None
    rank_profile_q_bound_count: int = 0
    rank_profile_o_bound_count: int = 0


def materialize_attn_qo(
    model,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device,
    *,
    q_rank: int | None = None,
    o_rank: int | None = None,
    rank_scale: float = 2.0,
    max_cal_tokens: int = 8192,
    rank_profile: dict[int, int] | None = None,
    rank_profile_scale: float = 1.0,
    layers: list[int] | None = None,
) -> AsvdResult:
    """Materialize Q and O projections as FactoredLinear via activation-aware
    SVD with balanced sqrt(S) split.

    q_rank / o_rank: explicit ranks, or None for automatic selection based on
        the per-layer write-side fiber dimension (uses rank_scale * d_total
        if available, or a conservative default).  When None, we pick:
            q_rank ≈ 1.2 * d_total  (sub-2× because Q-input space is narrower)
            o_rank ≈ 2.0 * d_total
        This matches the paper's empirical results on SmolLM2-360M (Q@140,
        O@232 for d_total≈116).

    rank_profile: optional ``{layer_idx: rank}`` from Phase 3 per-boundary
        scan (see :func:`load_phase3_profile`). When present, the per-layer
        rank used is ``min(requested, rank_profile_scale · profile[l])``.
        A weight that interacts with a residual boundary of capacity
        ``sufficient_rank(l)`` cannot usefully carry more than that many
        directions (paradigm constraint from DIMENSIONAL_REDUCTION_ROADMAP
        Phase 5 hybrid ASVD improvements queue).
    rank_profile_scale: multiplier on the profile entry before capping.
        ``1.0`` uses the Phase 3 rank directly; ``2.0`` corresponds to
        the ``2·d_total`` fiber-preserving bound if the profile is a
        ``d_total`` estimate rather than ``sufficient_rank``.

    layers: optional list of layer indices to restrict factoring to.
        When provided, only those layers' q_proj / o_proj are replaced;
        the rest of the model is untouched. This enables progressive
        batched ASVD: repeatedly call this function on disjoint layer
        subsets, with clr_repair between calls, to preserve coherence
        capital through the compression process. When None (default),
        all layers with q_proj / o_proj are processed.
    """
    layer_filter = set(layers) if layers is not None else None
    t0 = time.time()
    print(f"\n{'='*70}")
    print("STAGE 3c: ASVD MATERIALIZATION (Q, W_O)")
    print(f"{'='*70}")

    # Automatic rank selection if not provided
    if q_rank is None or o_rank is None:
        # Rough default: use d_model/8 and d_model/4 as conservative guesses.
        # The pipeline's measure_manifold_fiber would give better values but
        # we don't have direct access here; callers can pass explicit ranks.
        default_q = max(16, info.d_model // 7)   # ~137 for d=960
        default_o = max(16, info.d_model // 4)   # ~240 for d=960
        if q_rank is None:
            q_rank = default_q
        if o_rank is None:
            o_rank = default_o
        print(f"  auto-selected q_rank={q_rank}, o_rank={o_rank}")
    else:
        print(f"  q_rank={q_rank}, o_rank={o_rank}")

    if rank_profile is not None:
        n_layers_total = len(info.layer_list)
        n_covered = sum(1 for l in range(n_layers_total) if l in rank_profile)
        sample_floor = min(rank_profile.values()) if rank_profile else 0
        sample_ceiling = max(rank_profile.values()) if rank_profile else 0
        print(
            f"  Phase 3 rank profile active: {n_covered}/{n_layers_total} layers "
            f"covered, profile range [{sample_floor}, {sample_ceiling}], "
            f"scale={rank_profile_scale}"
        )

    # Capture Q-input activations (input to q_proj / c_attn)
    def q_finder(attn):
        if hasattr(attn, "q_proj"):
            return attn.q_proj
        if hasattr(attn, "c_attn"):
            return attn.c_attn
        return None

    print("  capturing q_proj input activations...")
    t_cap = time.time()
    q_X = _capture_inputs(model, info, cal_batches, device, q_finder,
                           max_tokens=max_cal_tokens)
    print(f"    captured in {time.time()-t_cap:.1f}s, {len(q_X)} layers")

    # Capture O-input activations (input to o_proj = attention output ∈ [n_heads × head_dim])
    def o_finder(attn):
        for name in ("o_proj", "out_proj"):
            if hasattr(attn, name):
                return getattr(attn, name)
        return None

    print("  capturing o_proj input activations...")
    t_cap = time.time()
    o_X = _capture_inputs(model, info, cal_batches, device, o_finder,
                           max_tokens=max_cal_tokens)
    print(f"    captured in {time.time()-t_cap:.1f}s, {len(o_X)} layers")

    # Materialize
    n_q = 0
    n_o = 0
    total_orig_params = 0
    total_factored_params = 0
    total_orig_flops = 0
    total_new_flops = 0

    # Per-layer rank tracking (populated when profile active, else empty).
    q_rank_per_layer: dict[int, int] = {}
    o_rank_per_layer: dict[int, int] = {}
    profile_q_bound = 0
    profile_o_bound = 0

    for l_idx, layer in enumerate(info.layer_list):
        if layer_filter is not None and l_idx not in layer_filter:
            continue
        attn = _find_attn(layer)
        if attn is None:
            continue

        # Per-layer ceilings from the Phase 3 profile (no-op if profile=None).
        q_rank_l, q_ceiling_bound = apply_rank_ceiling(
            q_rank, l_idx, rank_profile, rank_profile_scale,
        )
        o_rank_l, o_ceiling_bound = apply_rank_ceiling(
            o_rank, l_idx, rank_profile, rank_profile_scale,
        )
        if q_ceiling_bound:
            profile_q_bound += 1
        if o_ceiling_bound:
            profile_o_bound += 1

        # Q side
        if hasattr(attn, "q_proj") and l_idx in q_X:
            try:
                r_eff = min(q_rank_l, attn.q_proj.weight.shape[0],
                            attn.q_proj.weight.shape[1])
                info_dict = materialize_asvd_into_linear(
                    attn, "q_proj",
                    q_X[l_idx], r_eff,  # _asvd_factor_weight moves to CPU internally
                    balance_sqrt=True,
                )
                q_rank_per_layer[l_idx] = int(r_eff)
                if info_dict["saves_when_factored"]:
                    n_q += 1
                    total_orig_params += info_dict["orig_params"]
                    total_factored_params += info_dict["factored_params"]
                    total_orig_flops += info_dict["orig_flops"]
                    total_new_flops += info_dict["new_flops"]
            except Exception as e:
                print(f"  Q L{l_idx} failed: {e}")
        # c_attn (GPT-2 fused Q/K/V) is not supported for factoring in this
        # stage — the interlocking nature makes clean factoring awkward.

        # O side
        if l_idx in o_X:
            for name in ("o_proj", "out_proj"):
                if hasattr(attn, name):
                    try:
                        target = getattr(attn, name)
                        r_eff = min(o_rank_l, target.weight.shape[0],
                                    target.weight.shape[1])
                        info_dict = materialize_asvd_into_linear(
                            attn, name,
                            o_X[l_idx], r_eff,  # _asvd_factor_weight moves to CPU internally
                            balance_sqrt=True,
                        )
                        o_rank_per_layer[l_idx] = int(r_eff)
                        if info_dict["saves_when_factored"]:
                            n_o += 1
                            total_orig_params += info_dict["orig_params"]
                            total_factored_params += info_dict["factored_params"]
                            total_orig_flops += info_dict["orig_flops"]
                            total_new_flops += info_dict["new_flops"]
                    except Exception as e:
                        print(f"  O L{l_idx} failed: {e}")
                    break

    params_saved = total_orig_params - total_factored_params
    param_savings_frac = (
        params_saved / max(total_orig_params, 1)
    )
    flops_saved = total_orig_flops - total_new_flops
    flops_speedup = total_orig_flops / max(total_new_flops, 1)
    elapsed = time.time() - t0

    print(f"  materialized: Q={n_q}, O={n_o}")
    print(f"  params touched: {total_orig_params:,} → {total_factored_params:,}")
    print(f"    savings: {params_saved:,} ({param_savings_frac*100:.1f}% of touched)")
    print(f"  FLOPs on touched: {total_orig_flops/1e6:.1f}M → {total_new_flops/1e6:.1f}M "
          f"({flops_speedup:.2f}× speedup)")
    if rank_profile is not None:
        print(
            f"  Phase 3 ceiling bound rank at: Q={profile_q_bound} layers, "
            f"O={profile_o_bound} layers"
        )
    print(f"  stage time: {elapsed:.1f}s")

    return AsvdResult(
        n_q_materialized=n_q,
        n_o_materialized=n_o,
        q_rank=q_rank,
        o_rank=o_rank,
        total_orig_params=total_orig_params,
        total_factored_params=total_factored_params,
        params_saved=params_saved,
        param_savings_frac=round(param_savings_frac, 4),
        flops_saved=flops_saved,
        flops_speedup=round(flops_speedup, 2),
        time=round(elapsed, 1),
        q_rank_per_layer=q_rank_per_layer,
        o_rank_per_layer=o_rank_per_layer,
        rank_profile_used=rank_profile is not None,
        rank_profile_scale=(
            float(rank_profile_scale) if rank_profile is not None else None
        ),
        rank_profile_q_bound_count=profile_q_bound,
        rank_profile_o_bound_count=profile_o_bound,
    )
