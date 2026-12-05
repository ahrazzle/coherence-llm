"""Second-order query charts for exact-attention replay.

This module is deliberately orthogonal to the C3-L correction in
``fold_cache.py``.  C3-L expands *within a folded key bin* at the current
query.  A query chart keeps every K/V row exact and expands the complete
attention map as a function of the query around an exact anchor.  It is a
replay instrument for asking whether nearby queries can amortize a KV read;
it is not a causal-cache replacement.

For fixed keys ``K_i``, values ``V_i``, scale ``s``, and optional log-bias
``b_i``::

    F(q) = log sum_i exp(s q.K_i + b_i)
    A(q) = sum_i softmax(s q.K_i + b_i) V_i

The chart stores the exact second-order Taylor coefficients of both ``F``
and ``A``.  A constant-shift-invariant logit-span certificate bounds the
Taylor remainder.  Queries outside the configured trust region are evaluated
exactly and become a new anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch


@dataclass(frozen=True)
class QueryChartConfig:
    """Trust and audit policy for deterministic chart replay.

    Any threshold may be ``math.inf`` to disable that individual gate.  At
    least the logit-span gate should remain finite in real experiments.
    Exact audits do not silently bless a failed approximation: if either
    exact-error threshold is exceeded, the exact result is returned and the
    chart is refreshed at that query.
    """

    max_logit_span: float = 0.35
    max_free_energy_remainder: float = 0.01
    max_value_remainder: float = 0.05
    audit_interval: int = 0
    max_audit_free_energy_error: float = math.inf
    max_audit_value_error: float = math.inf
    moment_chunk_size: int = 256
    span_certificate: str = "radius"

    def __post_init__(self) -> None:
        nonnegative = {
            "max_logit_span": self.max_logit_span,
            "max_free_energy_remainder": self.max_free_energy_remainder,
            "max_value_remainder": self.max_value_remainder,
            "max_audit_free_energy_error": self.max_audit_free_energy_error,
            "max_audit_value_error": self.max_audit_value_error,
        }
        for name, value in nonnegative.items():
            if math.isnan(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        if self.audit_interval < 0:
            raise ValueError("audit_interval must be nonnegative")
        if self.moment_chunk_size <= 0:
            raise ValueError("moment_chunk_size must be positive")
        if self.span_certificate not in {"radius", "exact"}:
            raise ValueError("span_certificate must be 'radius' or 'exact'")


@dataclass(frozen=True)
class ExactAttentionResult:
    free_energy: torch.Tensor
    value: torch.Tensor
    probabilities: torch.Tensor


@dataclass(frozen=True)
class QueryChartApproximation:
    free_energy: torch.Tensor
    value: torch.Tensor
    logit_span: float
    free_energy_remainder_bound: float
    value_remainder_bound: float
    trusted: bool


@dataclass(frozen=True)
class ReplayStep:
    index: int
    free_energy: torch.Tensor
    value: torch.Tensor
    used_exact: bool
    refreshed: bool
    audited: bool
    trusted: bool
    logit_span: float
    free_energy_remainder_bound: float
    value_remainder_bound: float
    audit_free_energy_error: float | None = None
    audit_value_error: float | None = None


@dataclass(frozen=True)
class ReplaySummary:
    steps: tuple[ReplayStep, ...]
    exact_evaluations: int
    approximate_evaluations: int
    refreshes: int
    audits: int
    audit_failures: int


def _validate_matrix(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must have rank 2, got shape {tuple(tensor.shape)}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype")
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} contains non-finite values")


def _validate_attention_inputs(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    log_bias: torch.Tensor | None,
    scale: float,
) -> None:
    _validate_matrix("keys", keys)
    _validate_matrix("values", values)
    if query.ndim != 1 or not query.is_floating_point():
        raise ValueError("query must be a rank-1 floating tensor")
    if not torch.isfinite(query).all().item():
        raise ValueError("query contains non-finite values")
    if keys.shape[0] == 0:
        raise ValueError("keys and values must contain at least one row")
    if keys.shape[0] != values.shape[0]:
        raise ValueError("keys and values must have the same number of rows")
    if query.shape[0] != keys.shape[1]:
        raise ValueError("query width must equal key width")
    if query.device != keys.device or values.device != keys.device:
        raise ValueError("query, keys, and values must be on the same device")
    if query.dtype != keys.dtype or values.dtype != keys.dtype:
        raise ValueError("query, keys, and values must have the same dtype")
    if log_bias is not None:
        if log_bias.ndim != 1 or log_bias.shape[0] != keys.shape[0]:
            raise ValueError("log_bias must have one entry per key row")
        if log_bias.device != keys.device or log_bias.dtype != keys.dtype:
            raise ValueError("log_bias must share the keys' device and dtype")
        if not torch.isfinite(log_bias).all().item():
            raise ValueError("log_bias contains non-finite values")
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")


def exact_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    scale: float,
    log_bias: torch.Tensor | None = None,
) -> ExactAttentionResult:
    """Evaluate stable exact attention for one query over fixed K/V rows."""

    _validate_attention_inputs(query, keys, values, log_bias, scale)
    logits = float(scale) * torch.mv(keys, query)
    if log_bias is not None:
        logits = logits + log_bias
    free_energy = torch.logsumexp(logits, dim=0)
    probabilities = torch.softmax(logits, dim=0)
    value = torch.mv(values.transpose(0, 1), probabilities)
    return ExactAttentionResult(free_energy, value, probabilities)


class QueryChart:
    """Exact second-order local chart of attention as a function of query.

    ``keys``, ``values``, and ``log_bias`` are treated as immutable after
    construction.  They are fully validated once by :meth:`build`; replay
    validates only the incoming query so the safety checks do not themselves
    reread the KV cache.
    """

    def __init__(
        self,
        *,
        anchor_query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        scale: float,
        log_bias: torch.Tensor | None,
        anchor_free_energy: torch.Tensor,
        mean_key: torch.Tensor,
        mean_value: torch.Tensor,
        key_covariance: torch.Tensor,
        value_key_cross_moment: torch.Tensor,
        value_key_key_moment: torch.Tensor,
        key_radius: float,
        value_diameter_upper_bound: float,
        config: QueryChartConfig,
    ) -> None:
        self.anchor_query = anchor_query
        self.keys = keys
        self.values = values
        self.scale = float(scale)
        self.log_bias = log_bias
        self.anchor_free_energy = anchor_free_energy
        self.mean_key = mean_key
        self.mean_value = mean_value
        self.key_covariance = key_covariance
        self.value_key_cross_moment = value_key_cross_moment
        self.value_key_key_moment = value_key_key_moment
        self.key_radius = float(key_radius)
        self.value_diameter_upper_bound = float(value_diameter_upper_bound)
        self.config = config

    @classmethod
    def build(
        cls,
        anchor_query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        scale: float,
        log_bias: torch.Tensor | None = None,
        config: QueryChartConfig | None = None,
        _exact: ExactAttentionResult | None = None,
    ) -> "QueryChart":
        """Build a chart from an exact anchor evaluation.

        The dense value Hessian is accumulated in chunks so construction does
        not materialize an ``[N, value_dim, key_dim, key_dim]`` tensor.
        """

        cfg = config or QueryChartConfig()
        exact = _exact or exact_attention(
            anchor_query, keys, values, scale=scale, log_bias=log_bias
        )
        probabilities = exact.probabilities
        mean_key = torch.mv(keys.transpose(0, 1), probabilities)
        mean_value = exact.value
        centered_keys = keys - mean_key
        centered_values = values - mean_value
        weighted_keys = centered_keys * probabilities[:, None]
        key_covariance = centered_keys.transpose(0, 1) @ weighted_keys
        value_key_cross_moment = centered_values.transpose(0, 1) @ weighted_keys
        key_radius = float(
            torch.linalg.vector_norm(centered_keys, dim=1).max().item()
        )

        value_dim = values.shape[1]
        key_dim = keys.shape[1]
        value_key_key_moment = torch.zeros(
            (value_dim, key_dim, key_dim), dtype=keys.dtype, device=keys.device
        )
        for start in range(0, keys.shape[0], cfg.moment_chunk_size):
            stop = min(start + cfg.moment_chunk_size, keys.shape[0])
            value_key_key_moment += torch.einsum(
                "n,np,ni,nj->pij",
                probabilities[start:stop],
                centered_values[start:stop],
                centered_keys[start:stop],
                centered_keys[start:stop],
            )

        if values.shape[0] == 1:
            value_diameter_upper_bound = 0.0
        else:
            # For any rows i,j, ||V_i - V_j|| <= ||V_i - V_0|| +
            # ||V_j - V_0|| <= 2 max_k ||V_k - V_0||.
            radius = torch.linalg.vector_norm(values - values[0], dim=1).max()
            value_diameter_upper_bound = 2.0 * float(radius.item())

        return cls(
            anchor_query=anchor_query.detach().clone(),
            keys=keys,
            values=values,
            scale=scale,
            log_bias=log_bias,
            anchor_free_energy=exact.free_energy,
            mean_key=mean_key,
            mean_value=mean_value,
            key_covariance=key_covariance,
            value_key_cross_moment=value_key_cross_moment,
            value_key_key_moment=value_key_key_moment,
            key_radius=key_radius,
            value_diameter_upper_bound=value_diameter_upper_bound,
            config=cfg,
        )

    def approximate(self, query: torch.Tensor) -> QueryChartApproximation:
        """Evaluate the Taylor chart and its conservative trust certificate."""

        if query.ndim != 1 or not query.is_floating_point():
            raise ValueError("query must be a rank-1 floating tensor")
        if query.shape != self.anchor_query.shape:
            raise ValueError("query shape must match the chart anchor")
        if query.device != self.anchor_query.device:
            raise ValueError("query device must match the chart anchor")
        if query.dtype != self.anchor_query.dtype:
            raise ValueError("query dtype must match the chart anchor")
        if not torch.isfinite(query).all().item():
            raise ValueError("query contains non-finite values")
        delta = query - self.anchor_query
        linear_free_energy = self.scale * torch.dot(self.mean_key, delta)
        quadratic_free_energy = 0.5 * self.scale**2 * torch.einsum(
            "i,ij,j->", delta, self.key_covariance, delta
        )
        free_energy = (
            self.anchor_free_energy + linear_free_energy + quadratic_free_energy
        )

        linear_value = self.scale * torch.mv(
            self.value_key_cross_moment, delta
        )
        quadratic_value = 0.5 * self.scale**2 * torch.einsum(
            "pij,i,j->p", self.value_key_key_moment, delta, delta
        )
        value = self.mean_value + linear_value + quadratic_value

        if self.config.span_certificate == "exact":
            logit_displacement = self.scale * torch.mv(self.keys, delta)
            logit_span = float(
                (logit_displacement.max() - logit_displacement.min()).item()
            )
        else:
            # max_i x_i - min_i x_i <= 2 max_i ||K_i-mu|| ||s delta||.
            # Unlike exact-span mode this certificate does not reread K.
            logit_span = (
                2.0
                * abs(self.scale)
                * self.key_radius
                * float(torch.linalg.vector_norm(delta).item())
            )
        free_energy_bound = logit_span**3 / 6.0
        value_bound = (
            (2.0 / 3.0)
            * self.value_diameter_upper_bound
            * logit_span**3
        )
        trusted = (
            logit_span <= self.config.max_logit_span
            and free_energy_bound <= self.config.max_free_energy_remainder
            and value_bound <= self.config.max_value_remainder
        )
        return QueryChartApproximation(
            free_energy=free_energy,
            value=value,
            logit_span=logit_span,
            free_energy_remainder_bound=free_energy_bound,
            value_remainder_bound=value_bound,
            trusted=trusted,
        )


def replay_query_trace(
    queries: torch.Tensor | Iterable[torch.Tensor],
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    scale: float,
    log_bias: torch.Tensor | None = None,
    config: QueryChartConfig | None = None,
) -> ReplaySummary:
    """Replay a query trace, refreshing exactly when its chart is untrusted."""

    cfg = config or QueryChartConfig()
    if isinstance(queries, torch.Tensor):
        if queries.ndim != 2:
            raise ValueError("queries must have shape [steps, key_dim]")
        query_rows = tuple(queries.unbind(0))
    else:
        query_rows = tuple(queries)
    if not query_rows:
        raise ValueError("queries must contain at least one query")

    chart: QueryChart | None = None
    steps: list[ReplayStep] = []
    exact_evaluations = 0
    approximate_evaluations = 0
    refreshes = 0
    audits = 0
    audit_failures = 0
    accepted_since_audit = 0

    for index, query in enumerate(query_rows):
        if chart is None:
            exact = exact_attention(
                query, keys, values, scale=scale, log_bias=log_bias
            )
            exact_evaluations += 1
            chart = QueryChart.build(
                query,
                keys,
                values,
                scale=scale,
                log_bias=log_bias,
                config=cfg,
                _exact=exact,
            )
            refreshes += 1
            steps.append(
                ReplayStep(
                    index=index,
                    free_energy=exact.free_energy,
                    value=exact.value,
                    used_exact=True,
                    refreshed=True,
                    audited=False,
                    trusted=True,
                    logit_span=0.0,
                    free_energy_remainder_bound=0.0,
                    value_remainder_bound=0.0,
                )
            )
            continue

        approximation = chart.approximate(query)
        if not approximation.trusted:
            exact = exact_attention(
                query, keys, values, scale=scale, log_bias=log_bias
            )
            exact_evaluations += 1
            chart = QueryChart.build(
                query,
                keys,
                values,
                scale=scale,
                log_bias=log_bias,
                config=cfg,
                _exact=exact,
            )
            refreshes += 1
            accepted_since_audit = 0
            steps.append(
                ReplayStep(
                    index=index,
                    free_energy=exact.free_energy,
                    value=exact.value,
                    used_exact=True,
                    refreshed=True,
                    audited=False,
                    trusted=False,
                    logit_span=approximation.logit_span,
                    free_energy_remainder_bound=(
                        approximation.free_energy_remainder_bound
                    ),
                    value_remainder_bound=approximation.value_remainder_bound,
                )
            )
            continue

        accepted_since_audit += 1
        should_audit = (
            cfg.audit_interval > 0
            and accepted_since_audit >= cfg.audit_interval
        )
        if should_audit:
            audits += 1
            accepted_since_audit = 0
            exact = exact_attention(
                query, keys, values, scale=scale, log_bias=log_bias
            )
            exact_evaluations += 1
            free_energy_error = float(
                torch.abs(exact.free_energy - approximation.free_energy).item()
            )
            value_error = float(
                torch.linalg.vector_norm(exact.value - approximation.value).item()
            )
            audit_failed = (
                free_energy_error > cfg.max_audit_free_energy_error
                or value_error > cfg.max_audit_value_error
            )
            if audit_failed:
                audit_failures += 1
                refreshes += 1
                chart = QueryChart.build(
                    query,
                    keys,
                    values,
                    scale=scale,
                    log_bias=log_bias,
                    config=cfg,
                    _exact=exact,
                )
                steps.append(
                    ReplayStep(
                        index=index,
                        free_energy=exact.free_energy,
                        value=exact.value,
                        used_exact=True,
                        refreshed=True,
                        audited=True,
                        trusted=True,
                        logit_span=approximation.logit_span,
                        free_energy_remainder_bound=(
                            approximation.free_energy_remainder_bound
                        ),
                        value_remainder_bound=(
                            approximation.value_remainder_bound
                        ),
                        audit_free_energy_error=free_energy_error,
                        audit_value_error=value_error,
                    )
                )
                continue
            steps.append(
                ReplayStep(
                    index=index,
                    free_energy=approximation.free_energy,
                    value=approximation.value,
                    used_exact=False,
                    refreshed=False,
                    audited=True,
                    trusted=True,
                    logit_span=approximation.logit_span,
                    free_energy_remainder_bound=(
                        approximation.free_energy_remainder_bound
                    ),
                    value_remainder_bound=approximation.value_remainder_bound,
                    audit_free_energy_error=free_energy_error,
                    audit_value_error=value_error,
                )
            )
            approximate_evaluations += 1
            continue

        steps.append(
            ReplayStep(
                index=index,
                free_energy=approximation.free_energy,
                value=approximation.value,
                used_exact=False,
                refreshed=False,
                audited=False,
                trusted=True,
                logit_span=approximation.logit_span,
                free_energy_remainder_bound=(
                    approximation.free_energy_remainder_bound
                ),
                value_remainder_bound=approximation.value_remainder_bound,
            )
        )
        approximate_evaluations += 1

    return ReplaySummary(
        steps=tuple(steps),
        exact_evaluations=exact_evaluations,
        approximate_evaluations=approximate_evaluations,
        refreshes=refreshes,
        audits=audits,
        audit_failures=audit_failures,
    )


__all__ = [
    "ExactAttentionResult",
    "QueryChart",
    "QueryChartApproximation",
    "QueryChartConfig",
    "ReplayStep",
    "ReplaySummary",
    "exact_attention",
    "replay_query_trace",
]
