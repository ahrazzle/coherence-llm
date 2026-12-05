"""Tests for the per-chart phase estimator (chart_phase.py).

Synthetic ensembles exercise the three phases the compression law must distinguish:

- ORDERED    : a tight direction cluster + small noise (deep single basin).
- DISORDERED : uniform random directions (order parameter at the 1/sqrt(n) floor).
- CRITICAL   : a power-law-correlated (fractional-Gaussian-noise) row sequence — scale-free
               correlations that must be told apart from BOTH of the above.

Plus API / shape / edge cases (n=1, n=2, mismatched rows, empty span).

torch + numpy only; no model downloads.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from clr_optimize.chart_phase import (
    K_BKT,
    R0_K_BKT,
    PHASE_ORDERED,
    PHASE_CRITICAL,
    PHASE_DISORDERED,
    ChartPhaseConfig,
    ChartPhaseReport,
    classify_chart,
    direction_autocorrelation,
    order_parameter,
    participation_ratio,
    participation_profile,
    random_floor,
)


# --- synthetic ensemble generators ------------------------------------------------------


def _ordered(n: int, d: int, noise: float, seed: int) -> torch.Tensor:
    """Tight cluster: one shared direction + small isotropic noise."""

    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(d, generator=g)
    mu = mu / mu.norm()
    rows = mu[None, :] + noise * torch.randn(n, d, generator=g)
    return rows


def _disordered(n: int, d: int, seed: int) -> torch.Tensor:
    """Uniform random directions (independent Gaussian rows)."""

    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g)


def _fgn_covariance_chol(n: int, hurst: float) -> np.ndarray:
    """Cholesky factor of the exact fractional-Gaussian-noise covariance.

    fGn (increments of fractional Brownian motion, unit variance) has autocovariance
    gamma(k) = 1/2 (|k+1|^{2H} - 2|k|^{2H} + |k-1|^{2H}). For H in (0.5, 1) this is a
    *power law* gamma(k) ~ H(2H-1) k^{2H-2} — long memory / scale-free correlations (the
    QLRO signature). Cholesky-synthesizing from the exact covariance reproduces that
    power law faithfully (spectral shortcuts lose the low-frequency long-memory tail).
    """

    k = np.arange(n)
    twoH = 2.0 * hurst
    g = 0.5 * (np.abs(k + 1) ** twoH - 2.0 * np.abs(k) ** twoH + np.abs(k - 1) ** twoH)
    cov = g[np.abs(np.subtract.outer(k, k))]
    cov = cov + 1e-9 * np.eye(n)  # numerical PD guard
    return np.linalg.cholesky(cov)


def _critical(n: int, d: int, hurst: float, seed: int) -> torch.Tensor:
    """Rows whose every coordinate is an independent long-memory fGn sequence.

    Each coordinate shares the same power-law autocorrelation, so the directional
    autocorrelation C(r) = <u_i . u_{i+r}> inherits it: power-law, slow, scale-free.
    """

    rng = np.random.default_rng(seed)
    chol = _fgn_covariance_chol(n, hurst)  # [n, n]
    white = rng.standard_normal((n, d))
    arr = chol @ white  # [n, d]; each column an exact-covariance fGn draw
    return torch.from_numpy(arr).float()


# --- observable unit tests --------------------------------------------------------------


def test_canon_constants():
    assert abs(K_BKT - 2.0 / math.pi) < 1e-12
    assert abs(R0_K_BKT - 0.30320246) < 1e-12


def test_order_parameter_aligned_is_one():
    rows = torch.ones(16, 8)
    assert order_parameter(rows) > 0.999


def test_order_parameter_random_near_floor():
    rows = _disordered(512, 64, seed=0)
    r = order_parameter(rows)
    floor = random_floor(512)
    # random directions sit within a few floors of 1/sqrt(n)
    assert r < 6.0 * floor


def test_participation_ratio_bounds():
    # rank-1 spread: all variation along a single direction -> PR ~= 1.
    g = torch.Generator().manual_seed(1)
    mu = torch.randn(8, generator=g)
    scales = torch.randn(32, 1, generator=g)
    low_rank = scales * mu[None, :] + 1e-3 * torch.randn(32, 8, generator=g)
    rand = _disordered(256, 32, seed=1)
    pr_low = participation_ratio(low_rank)
    pr_rand = participation_ratio(rand)
    assert pr_low < 3.0
    assert pr_rand > 8.0


def test_participation_profile_shape():
    rows = _disordered(64, 16, seed=2)
    prof = participation_profile(rows)
    assert prof[-1][0] == 64
    assert all(pr >= 0.0 for _, pr in prof)


def test_direction_autocorrelation_lag_count():
    rows = _disordered(40, 8, seed=3)
    cs = direction_autocorrelation(rows, max_lag=10)
    assert cs.shape[0] == 10


# --- phase classification: the three ensembles ------------------------------------------


def test_ordered_ensemble_classifies_ordered():
    rows = _ordered(256, 64, noise=0.05, seed=10)
    v = _ordered(256, 48, noise=0.05, seed=11)
    rep = classify_chart(rows, v)
    assert rep.phase == PHASE_ORDERED, rep
    assert rep.order_parameter_key > 0.8
    assert rep.persistence > 0.55
    assert rep.confidence > 0.5


def test_disordered_ensemble_classifies_disordered():
    rows = _disordered(512, 64, seed=20)
    v = _disordered(512, 48, seed=21)
    rep = classify_chart(rows, v)
    assert rep.phase == PHASE_DISORDERED, rep
    # order parameter near the random floor
    assert rep.order_parameter_key < 6.0 * rep.random_floor
    assert rep.correlation_strength < 0.10
    assert rep.confidence > 0.5


def test_critical_ensemble_classifies_critical():
    rows = _critical(512, 64, hurst=0.9, seed=30)
    v = _critical(512, 48, hurst=0.9, seed=31)
    rep = classify_chart(rows, v)
    assert rep.phase == PHASE_CRITICAL, rep
    # scale-free signature: power-law fits the correlation decay better than exponential
    assert rep.scale_free_preference > 0.0
    assert rep.correlation_strength > 0.10
    # decays (not long-range order) but slowly (not short-range disorder)
    assert rep.persistence < 0.55
    assert 0.0 < rep.decay_exponent <= 2.0


def test_three_phases_are_mutually_distinguishable():
    """The critical ensemble must be told apart from BOTH ordered and disordered."""

    ordered = classify_chart(
        _ordered(512, 64, noise=0.05, seed=40), _ordered(512, 48, noise=0.05, seed=41)
    )
    disordered = classify_chart(_disordered(512, 64, seed=42), _disordered(512, 48, seed=43))
    critical = classify_chart(
        _critical(512, 64, hurst=0.9, seed=44), _critical(512, 48, hurst=0.9, seed=45)
    )
    labels = {ordered.phase, disordered.phase, critical.phase}
    assert labels == {PHASE_ORDERED, PHASE_DISORDERED, PHASE_CRITICAL}, (
        ordered.phase,
        disordered.phase,
        critical.phase,
    )


def test_critical_multi_seed_stability():
    """Power-law ensemble is CRITICAL across several seeds (not a single lucky draw)."""

    hits = 0
    for s in range(5):
        rep = classify_chart(
            _critical(512, 64, hurst=0.88, seed=100 + s),
            _critical(512, 48, hurst=0.88, seed=200 + s),
        )
        if rep.phase == PHASE_CRITICAL:
            hits += 1
    assert hits >= 4, f"critical detected in only {hits}/5 seeds"


# --- API / shape / edge cases -----------------------------------------------------------


def test_report_is_dataclass_with_expected_fields():
    rep = classify_chart(_disordered(64, 16, seed=50), _disordered(64, 12, seed=51))
    assert isinstance(rep, ChartPhaseReport)
    for f in (
        "phase",
        "confidence",
        "order_parameter_key",
        "order_parameter_value",
        "correlation_strength",
        "persistence",
        "decay_exponent",
        "power_law_r2",
        "exp_r2",
        "participation_ratio_key",
        "participation_profile",
        "scores",
        "notes",
    ):
        assert hasattr(rep, f)
    assert set(rep.scores) == {PHASE_ORDERED, PHASE_CRITICAL, PHASE_DISORDERED}
    assert any("UNCALIBRATED" in note for note in rep.notes)
    assert any("R0(K_BKT)" in note for note in rep.notes)


def test_single_row_edge_case():
    rep = classify_chart(torch.randn(1, 8), torch.randn(1, 6))
    assert rep.n_rows == 1
    assert rep.phase == PHASE_ORDERED
    assert rep.order_parameter_key == 1.0
    assert math.isfinite(rep.confidence)


def test_two_row_edge_cases():
    # two aligned rows -> coherent
    aligned_k = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    rep = classify_chart(aligned_k, aligned_k.clone())
    assert rep.phase == PHASE_ORDERED
    assert any("min_rows_for_probe" in n for n in rep.notes)

    # two opposed rows -> not coherent
    opposed = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    rep2 = classify_chart(opposed, opposed.clone())
    assert rep2.phase == PHASE_DISORDERED


def test_small_n_below_probe_threshold_falls_back():
    rep = classify_chart(_disordered(5, 16, seed=60), _disordered(5, 12, seed=61))
    assert rep.n_rows == 5
    assert math.isnan(rep.correlation_strength)  # probe skipped
    assert any("scale probe skipped" in n for n in rep.notes)


def test_row_count_mismatch_raises():
    try:
        classify_chart(torch.randn(8, 4), torch.randn(6, 4))
    except ValueError as e:
        assert "mismatch" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError on row-count mismatch")


def test_empty_span_raises():
    try:
        classify_chart(torch.randn(0, 4), torch.randn(0, 4))
    except ValueError as e:
        assert "empty" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError on empty span")


def test_non_2d_raises():
    try:
        classify_chart(torch.randn(8), torch.randn(8))
    except ValueError as e:
        assert "2-D" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError on non-2D input")


def test_feature_selection_value_and_concat():
    k = _ordered(256, 32, noise=0.05, seed=70)
    v = _ordered(256, 24, noise=0.05, seed=71)
    rep_v = classify_chart(k, v, ChartPhaseConfig(feature="value"))
    rep_c = classify_chart(k, v, ChartPhaseConfig(feature="concat"))
    assert rep_v.phase == PHASE_ORDERED
    assert rep_c.phase == PHASE_ORDERED
