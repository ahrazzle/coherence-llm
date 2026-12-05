"""Per-chart phase estimator: the measurement half of the phase-aware compression law.

Paradigm (COMPRESSION_PLAY_DISTILLED_2026-07-06, Part I/III C3): a transformer at
inference is a *frozen coupled-oscillator system*. Compressibility is not a ratio but a
**phase diagram**. This module classifies a chart / span of KV rows into one of three
phases so the compression law downstream can choose its primitive:

- ``ORDERED``     — one deep attractor basin, finite correlation length, true long-range
                    order (repeated / structured content). The mean field carries
                    everything; merge hard.
- ``CRITICAL``    — QLRO / scale-free edge (diverse text). Correlations decay as a *power
                    law*: no finite correlation length ⇒ no O(1) sparse closure exists.
                    Spend rank; preserve distributed structure.
- ``DISORDERED``  — phase-scrambled cloud (uniform / random directions). Order parameter
                    sits at the incoherent random-walk floor; correlations vanish beyond
                    a short range.

The discriminant that the one-point observables (mean field, medoid, free energy, mass
ranking) structurally lack is the **scale-dependence of correlations**: ORDERED and
DISORDERED both have a finite correlation length (exponential / short-range decay of the
connected part), while CRITICAL / QLRO decays as a *power law* — scale-free. We estimate
this by fitting the directional autocorrelation C(r) = <u_i · u_{i+r}> against both an
exponential and a power-law model across separations r and comparing fit quality. This is
the single observable one-point instruments cannot see (they give AUC ~= 0.5 on the hard
samples precisely because phase is a two-point / scale-dependent quantity).

Canon anchors (thresholds are exposed as parameters with these defaults; do NOT bury folk
numbers — every non-canon default is flagged as uncalibrated in ``ChartPhaseConfig`` and in
the emitted ``ChartPhaseReport.notes``):

- ``K_BKT = 2/pi ~= 0.63661977`` — the Berezinskii-Kosterlitz-Thouless coupling anchor
  (the coupling at which quasi-long-range order sets in on the oscillator side).
- ``R0(K_BKT) = 0.30320246`` — the *calibrated coherence scale*: the Kuramoto order
  parameter R at the BKT coupling. This is the principled replacement for hand-picked
  order-parameter cutoffs. Note the engine's ``TAU_PLM`` was de-calibrated from the folk
  value ``0.3`` to exactly ``R0(K_BKT) = 0.30320246`` (commit 1b46c82b, ``spectral.rs``);
  we adopt the same calibrated value here so the compression law and the engine share one
  coherence scale. R comfortably above this scale ⇒ macroscopic order is present.

Explicitly *rejected* folk constants (flagged if a caller re-introduces them): the harness
heuristics ``key_spread = 0.025`` and ``tau = 0.96/sqrt(dim)`` (``BKT_PREFAC = 0.96`` in
``validate_geometric_kv_logits.py``) are uncalibrated. They are not used to set any default
threshold in this module. Where a purely structural heuristic is unavoidable (persistence
band, power-law-preference margin) it is named, defaulted conservatively, and reported in
``notes`` as UNCALIBRATED so it never masquerades as a canon quantity.

CPU-cheap, torch+numpy only, model-agnostic. The validation harness may adopt these
observables later; this module does not import or edit the harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch


# --- Canon constants (calibrated coherence scale) ---------------------------------------

K_BKT: float = 2.0 / math.pi                 # ~= 0.63661977, BKT coupling anchor
R0_K_BKT: float = 0.30320246                 # calibrated order-parameter coherence scale
#: alias kept explicit so callers grepping for the de-calibrated TAU_PLM value find it here.
TAU_PLM_CALIBRATED: float = R0_K_BKT


PHASE_ORDERED = "ORDERED"
PHASE_CRITICAL = "CRITICAL"
PHASE_DISORDERED = "DISORDERED"


# --- Configuration ----------------------------------------------------------------------


@dataclass(frozen=True)
class ChartPhaseConfig:
    """Thresholds for the phase estimator.

    Canon-anchored defaults are called out; every other default is an UNCALIBRATED
    structural heuristic (flagged at runtime in ``ChartPhaseReport.notes``). None of the
    harness folk numbers (0.025, 0.96/sqrt(dim)) are used.
    """

    # --- canon-anchored ---
    #: Order-parameter coherence scale. R (relative to its random floor) above this scale
    #: signals macroscopic order. Default = R0(K_BKT), the calibrated coherence scale.
    order_coherence_scale: float = R0_K_BKT

    # --- structural heuristics (UNCALIBRATED — flagged in notes) ---
    #: Fraction of the lag-1 correlation retained at long range above which correlations
    #: are treated as non-decaying (true long-range order ⇒ ORDERED). UNCALIBRATED.
    ordered_persistence_min: float = 0.55
    #: Normalized lag-1 correlation strength above the random noise scale below which the
    #: span is treated as sequentially uncorrelated (⇒ DISORDERED). UNCALIBRATED.
    correlation_strength_min: float = 0.10
    #: Power-law-preference margin (power_law_r2 - exp_r2) that maps to full scale-free
    #: confidence. UNCALIBRATED.
    power_law_margin: float = 0.05
    #: Upper bound on the fitted power-law exponent eta for a decay to count as slow /
    #: scale-free (QLRO). Larger eta ⇒ effectively short-range. UNCALIBRATED.
    critical_eta_max: float = 2.0

    # --- probe geometry ---
    #: Sigma multiple of the per-lag random-correlation noise scale above which a
    #: correlation is considered detectable (used to pick the fit range).
    detect_sigma: float = 4.0
    #: Maximum separation used in the autocorrelation probe (also capped at n // 2).
    max_lag_cap: int = 128
    #: Minimum number of detectable lags required to attempt a decay fit.
    min_fit_points: int = 3
    #: Below this row count the scale-dependence probe is unreliable; fall back to an
    #: order-parameter-only classification and flag it.
    min_rows_for_probe: int = 8
    #: Which feature drives the classification. Keys carry the attention *coupling*
    #: geometry (the phase-coupled memory sites), so they are the physical carrier of the
    #: synchronization phase; values are reported but auxiliary.
    feature: str = "key"  # one of {"key", "value", "concat"}

    eps: float = 1e-8


# --- Report -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ChartPhaseReport:
    """Result of :func:`classify_chart`."""

    phase: str
    confidence: float

    n_rows: int
    random_floor: float

    # order parameters
    order_parameter_key: float
    order_parameter_value: float
    order_excess: float  # (R_feature - floor) / (1 - floor), clamped to [0, 1]

    # correlation scale-dependence (the two-point discriminant)
    correlation_strength: float  # normalized lag-1 correlation above noise, [0, 1]
    persistence: float           # C_tail / C_1, [0, 1]; ~1 = non-decaying (long-range)
    decay_exponent: float        # power-law eta (nan if no fit)
    decay_length: float          # exponential xi in lags (inf if non-decaying, nan if no fit)
    power_law_r2: float
    exp_r2: float
    fit_quality: float           # max(power_law_r2, exp_r2)
    scale_free_preference: float  # power_law_r2 - exp_r2

    # dimensionality profile
    participation_ratio_key: float
    participation_ratio_value: float
    participation_profile: tuple[tuple[int, float], ...]  # (window_size, mean PR)

    scores: dict[str, float]
    notes: tuple[str, ...] = field(default_factory=tuple)


# --- Observables (clean reimplementations of the harness patterns) ----------------------


def order_parameter(matrix: torch.Tensor, *, eps: float = 1e-8) -> float:
    """Kuramoto-style order parameter for row vectors on the unit sphere.

    R = 1 ⇒ all rows point one way (mean field preserves phase). R ~= 1/sqrt(n) is the
    incoherent random-walk floor where the mean field cancels. Reimplemented from
    ``validate_geometric_kv_logits.vector_order_parameter``.
    """

    n = int(matrix.shape[0])
    if n <= 0:
        return 0.0
    if n == 1:
        return 1.0
    unit = torch.nn.functional.normalize(matrix.float(), dim=-1, eps=eps)
    return float(unit.mean(dim=0).norm().clamp(0.0, 1.0).item())


def random_floor(n: int) -> float:
    """The 1/sqrt(n) incoherent random-walk floor of the order parameter."""

    return 1.0 / math.sqrt(max(int(n), 1))


def participation_ratio(matrix: torch.Tensor, *, eps: float = 1e-8) -> float:
    """Covariance participation-ratio (effective-rank) dimension of a token cloud.

    Reimplemented from ``validate_geometric_kv_logits.participation_ratio``.
    """

    if matrix.shape[0] <= 1:
        return 1.0
    centered = matrix.float() - matrix.float().mean(dim=0, keepdim=True)
    trace = centered.pow(2).sum()
    if float(trace.item()) <= eps:
        return 0.0
    gram = centered @ centered.transpose(0, 1)
    denom = gram.pow(2).sum().clamp_min(eps)
    return float((trace.pow(2) / denom).item())


def participation_profile(
    matrix: torch.Tensor, *, eps: float = 1e-8
) -> tuple[tuple[int, float], ...]:
    """Effective-rank vs window-size profile.

    For each dyadic window size w <= n, average the participation ratio over
    non-overlapping length-w windows. ORDERED clouds stay low-rank at every scale;
    DISORDERED clouds saturate to the ambient rank; CRITICAL clouds grow with scale.
    """

    n = int(matrix.shape[0])
    if n <= 1:
        return ((n, participation_ratio(matrix, eps=eps)),)
    out: list[tuple[int, float]] = []
    w = 2
    while w <= n:
        prs: list[float] = []
        n_full = n // w
        for j in range(n_full):
            prs.append(participation_ratio(matrix[j * w : (j + 1) * w], eps=eps))
        if prs:
            out.append((w, float(sum(prs) / len(prs))))
        w *= 2
    out.append((n, participation_ratio(matrix, eps=eps)))
    return tuple(out)


def direction_autocorrelation(
    matrix: torch.Tensor, *, max_lag: int, eps: float = 1e-8
) -> torch.Tensor:
    """Sequence-ordered directional autocorrelation C(r) = mean_i <u_i . u_{i+r}>.

    ``matrix`` rows are L2-normalized to unit directions first. Returns a length-``max_lag``
    tensor indexed by separation r = 1..max_lag. C(0) = 1 by construction and is omitted.
    The *scale dependence* of this function is the phase discriminant: exponential /
    short-range decay ⇒ finite correlation length (ORDERED or DISORDERED); power-law slow
    decay ⇒ scale-free (CRITICAL / QLRO).
    """

    n = int(matrix.shape[0])
    max_lag = int(min(max_lag, n - 1))
    if max_lag < 1:
        return matrix.new_zeros(0)
    unit = torch.nn.functional.normalize(matrix.float(), dim=-1, eps=eps)
    cs = unit.new_zeros(max_lag)
    for r in range(1, max_lag + 1):
        a = unit[: n - r]
        b = unit[r:]
        cs[r - 1] = (a * b).sum(dim=-1).mean()
    return cs


def _linfit(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    """Ordinary least-squares slope, intercept, and R^2. Returns (0, mean, 0) if degenerate."""

    n = int(x.shape[0])
    if n < 2:
        return 0.0, (float(y.mean().item()) if n else 0.0), 0.0
    x = x.float()
    y = y.float()
    xm = x.mean()
    ym = y.mean()
    xd = x - xm
    yd = y - ym
    sxx = (xd * xd).sum()
    if float(sxx.item()) <= 1e-12:
        return 0.0, float(ym.item()), 0.0
    slope = (xd * yd).sum() / sxx
    intercept = ym - slope * xm
    ss_tot = (yd * yd).sum()
    resid = y - (slope * x + intercept)
    ss_res = (resid * resid).sum()
    if float(ss_tot.item()) <= 1e-12:
        r2 = 0.0
    else:
        r2 = float((1.0 - ss_res / ss_tot).clamp(0.0, 1.0).item())
    return float(slope.item()), float(intercept.item()), r2


# --- Classification ---------------------------------------------------------------------


def _select_feature(
    k_content: torch.Tensor, v: torch.Tensor, feature: str
) -> torch.Tensor:
    if feature == "key":
        return k_content
    if feature == "value":
        return v
    if feature == "concat":
        # unit-normalize each side before concatenation so neither dominates by scale.
        ku = torch.nn.functional.normalize(k_content.float(), dim=-1)
        vu = torch.nn.functional.normalize(v.float(), dim=-1)
        return torch.cat([ku, vu], dim=-1)
    raise ValueError(f"unknown feature {feature!r}; expected key|value|concat")


def classify_chart(
    k_content: torch.Tensor,
    v: torch.Tensor,
    config: ChartPhaseConfig | None = None,
) -> ChartPhaseReport:
    """Classify a chart / span of KV rows into ORDERED / CRITICAL / DISORDERED.

    Parameters
    ----------
    k_content:
        ``[n, d]`` key rows *in the content frame* (inverse-RoPE'd). These carry the
        attention coupling geometry and drive the classification by default.
    v:
        ``[n, d2]`` value rows for the same span. Reported (auxiliary order parameter,
        participation ratio) and available as the classification feature via
        ``config.feature``.
    config:
        Thresholds; see :class:`ChartPhaseConfig`.

    Returns
    -------
    ChartPhaseReport
    """

    cfg = config or ChartPhaseConfig()
    eps = cfg.eps
    notes: list[str] = []

    if k_content.ndim != 2 or v.ndim != 2:
        raise ValueError("k_content and v must be 2-D [n, d] tensors")
    n = int(k_content.shape[0])
    if int(v.shape[0]) != n:
        raise ValueError(f"row-count mismatch: k has {n}, v has {int(v.shape[0])}")
    if n == 0:
        raise ValueError("empty span: n == 0 rows")

    # Flag any structural (uncalibrated) threshold that is actually load-bearing so it can
    # never masquerade as a canon quantity.
    notes.append(
        "UNCALIBRATED heuristics in use: ordered_persistence_min="
        f"{cfg.ordered_persistence_min}, correlation_strength_min="
        f"{cfg.correlation_strength_min}, power_law_margin={cfg.power_law_margin}, "
        f"critical_eta_max={cfg.critical_eta_max}"
    )
    notes.append(
        f"canon anchor: order_coherence_scale={cfg.order_coherence_scale} "
        f"(=R0(K_BKT), K_BKT={K_BKT:.8f})"
    )

    feat = _select_feature(k_content, v, cfg.feature)

    r_key = order_parameter(k_content, eps=eps)
    r_value = order_parameter(v, eps=eps)
    r_feat = order_parameter(feat, eps=eps)
    floor = random_floor(n)
    order_excess = float(
        min(max((r_feat - floor) / max(1.0 - floor, eps), 0.0), 1.0)
    )

    pr_key = participation_ratio(k_content, eps=eps)
    pr_value = participation_ratio(v, eps=eps)
    pr_profile = participation_profile(feat, eps=eps)

    # --- degenerate / small-n fallbacks -------------------------------------------------
    if n < cfg.min_rows_for_probe:
        notes.append(
            f"n={n} < min_rows_for_probe={cfg.min_rows_for_probe}: scale probe skipped, "
            "order-parameter-only classification (low confidence)"
        )
        # Order-parameter-only: coherent vs at-floor. Anchored on the canon coherence scale
        # applied to the excess-over-floor.
        if n == 1:
            phase = PHASE_ORDERED
            conf = 0.0
            notes.append("single row: trivially coherent")
        elif order_excess >= cfg.order_coherence_scale:
            phase = PHASE_ORDERED
            conf = float(min(order_excess, 1.0)) * 0.5
        else:
            phase = PHASE_DISORDERED
            conf = float(min(1.0 - order_excess, 1.0)) * 0.5
        return ChartPhaseReport(
            phase=phase,
            confidence=conf,
            n_rows=n,
            random_floor=floor,
            order_parameter_key=r_key,
            order_parameter_value=r_value,
            order_excess=order_excess,
            correlation_strength=float("nan"),
            persistence=float("nan"),
            decay_exponent=float("nan"),
            decay_length=float("nan"),
            power_law_r2=float("nan"),
            exp_r2=float("nan"),
            fit_quality=float("nan"),
            scale_free_preference=float("nan"),
            participation_ratio_key=pr_key,
            participation_ratio_value=pr_value,
            participation_profile=pr_profile,
            scores={PHASE_ORDERED: 0.0, PHASE_CRITICAL: 0.0, PHASE_DISORDERED: 0.0},
            notes=tuple(notes),
        )

    # --- scale-dependence probe ---------------------------------------------------------
    max_lag = min(cfg.max_lag_cap, n // 2)
    cs = direction_autocorrelation(feat, max_lag=max_lag, eps=eps)
    lags = torch.arange(1, cs.shape[0] + 1, dtype=torch.float32)

    d_eff = max(participation_ratio(feat, eps=eps), 1.0)
    # per-lag random-correlation noise scale: mean of (n-r) dot products of independent
    # unit vectors in ~d_eff effective dims has std ~ 1/sqrt(d_eff * (n-r)).
    n_pairs = (n - lags).clamp_min(1.0)
    noise = 1.0 / torch.sqrt(d_eff * n_pairs)
    detect = noise * float(cfg.detect_sigma)

    c1 = float(cs[0].item()) if cs.numel() else 0.0
    noise1 = float(detect[0].item()) if detect.numel() else 0.0
    correlation_strength = float(
        min(max((c1 - noise1) / max(1.0 - noise1, eps), 0.0), 1.0)
    )

    # Contiguous detectable, positive range starting at lag 1, used for both fits.
    detectable = (cs > detect) & (cs > 0)
    # take the leading contiguous run
    run_len = 0
    for i in range(detectable.numel()):
        if bool(detectable[i]):
            run_len += 1
        else:
            break

    decay_exponent = float("nan")
    decay_length = float("nan")
    power_r2 = float("nan")
    exp_r2 = float("nan")
    persistence = float("nan")

    if run_len >= cfg.min_fit_points:
        sel = slice(0, run_len)
        c_sel = cs[sel]
        lag_sel = lags[sel]
        log_c = torch.log(c_sel.clamp_min(eps))

        # power law: log C vs log r  (slope = -eta)
        pslope, _, power_r2 = _linfit(torch.log(lag_sel), log_c)
        decay_exponent = -pslope
        # exponential: log C vs r     (slope = -1/xi)
        eslope, _, exp_r2 = _linfit(lag_sel, log_c)
        if eslope < -1e-9:
            decay_length = -1.0 / eslope
        else:
            decay_length = float("inf")  # non-decaying within the detectable range

        # persistence: correlation retained at the tail of the detectable range vs lag-1.
        tail_start = max(run_len - max(run_len // 3, 1), 0)
        c_tail = float(c_sel[tail_start:].mean().item())
        persistence = float(min(max(c_tail / max(c1, eps), 0.0), 1.0))
    else:
        notes.append(
            f"only {run_len} detectable correlation lags (< min_fit_points="
            f"{cfg.min_fit_points}): decay unresolved, treating span as short-range"
        )
        persistence = 0.0

    scale_free_preference = (
        float(power_r2 - exp_r2)
        if not (math.isnan(power_r2) or math.isnan(exp_r2))
        else 0.0
    )
    fit_quality = (
        float(max(power_r2, exp_r2))
        if not (math.isnan(power_r2) or math.isnan(exp_r2))
        else 0.0
    )

    # --- scoring ------------------------------------------------------------------------
    p = persistence if not math.isnan(persistence) else 0.0

    # ORDERED: macroscopic order (R above floor) AND correlations that do not decay.
    ordered_score = order_excess * (0.4 + 0.6 * p)

    # DISORDERED: near the random floor AND no sequential correlation.
    disordered_score = (1.0 - order_excess) * (1.0 - correlation_strength)

    # CRITICAL: real correlation that decays as a power law (scale-free), not to a plateau.
    eta_ok = 1.0
    if not math.isnan(decay_exponent):
        if decay_exponent <= 0.0 or decay_exponent > cfg.critical_eta_max:
            eta_ok = 0.0
    power_law_indicator = min(
        max(scale_free_preference / max(cfg.power_law_margin, eps), 0.0), 1.0
    )
    power_law_indicator *= max(power_r2, 0.0) if not math.isnan(power_r2) else 0.0
    power_law_indicator *= eta_ok
    critical_score = correlation_strength * (1.0 - p) * power_law_indicator

    scores = {
        PHASE_ORDERED: float(ordered_score),
        PHASE_CRITICAL: float(critical_score),
        PHASE_DISORDERED: float(disordered_score),
    }

    # Hard gates that keep the argmax honest at the boundaries:
    # a span with no detectable correlation and R at the floor is DISORDERED regardless of
    # any fit noise; a span with strong non-decaying correlation is ORDERED.
    if correlation_strength < cfg.correlation_strength_min and order_excess < cfg.order_coherence_scale:
        phase = PHASE_DISORDERED
        gate = "gate: correlation below strength floor and R below coherence scale"
    elif correlation_strength >= cfg.correlation_strength_min and p >= cfg.ordered_persistence_min:
        phase = PHASE_ORDERED
        gate = "gate: strong non-decaying (long-range) correlation"
    else:
        phase = max(scores, key=scores.__getitem__)
        gate = "argmax over phase scores"
    notes.append(gate)

    total = sum(scores.values())
    if total <= eps:
        confidence = 0.0
    else:
        confidence = float(scores[phase] / total)

    return ChartPhaseReport(
        phase=phase,
        confidence=confidence,
        n_rows=n,
        random_floor=floor,
        order_parameter_key=r_key,
        order_parameter_value=r_value,
        order_excess=order_excess,
        correlation_strength=correlation_strength,
        persistence=persistence,
        decay_exponent=decay_exponent,
        decay_length=decay_length,
        power_law_r2=power_r2,
        exp_r2=exp_r2,
        fit_quality=fit_quality,
        scale_free_preference=scale_free_preference,
        participation_ratio_key=pr_key,
        participation_ratio_value=pr_value,
        participation_profile=pr_profile,
        scores=scores,
        notes=tuple(notes),
    )


__all__ = [
    "K_BKT",
    "R0_K_BKT",
    "TAU_PLM_CALIBRATED",
    "PHASE_ORDERED",
    "PHASE_CRITICAL",
    "PHASE_DISORDERED",
    "ChartPhaseConfig",
    "ChartPhaseReport",
    "order_parameter",
    "random_floor",
    "participation_ratio",
    "participation_profile",
    "direction_autocorrelation",
    "classify_chart",
]
