"""Low-rank query charts over immutable old memory plus an exact recent ring.

The old K/V rows are fixed.  A chart Taylor-expands their attention response
only along an orthonormal query carrier and uses deterministic radius bounds
for both carrier and off-carrier displacement.  Recent K/V rows are always
attended exactly; old and recent partitions are recombined by exact log-mass
mixing.

This is not C3-L.  C3-L repairs dispersion inside folded key bins at one
query.  This module leaves its input rows untouched and approximates how the
old-region response changes over a reduced query coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import torch

from .query_chart_integrator import ExactAttentionResult, exact_attention


@dataclass(frozen=True)
class LowRankCarrierConfig:
    """Trust policy for frozen-old/recent-ring replay."""

    max_carrier_logit_span: float = 0.5
    max_off_carrier_logit_radius: float = 0.1
    max_old_free_energy_bound: float = 0.02
    max_combined_value_bound: float = 0.1
    audit_interval: int = 0
    max_audit_free_energy_error: float = math.inf
    max_audit_value_error: float = math.inf
    moment_chunk_size: int = 256

    def __post_init__(self) -> None:
        thresholds = {
            "max_carrier_logit_span": self.max_carrier_logit_span,
            "max_off_carrier_logit_radius": self.max_off_carrier_logit_radius,
            "max_old_free_energy_bound": self.max_old_free_energy_bound,
            "max_combined_value_bound": self.max_combined_value_bound,
            "max_audit_free_energy_error": self.max_audit_free_energy_error,
            "max_audit_value_error": self.max_audit_value_error,
        }
        for name, value in thresholds.items():
            if math.isnan(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        if self.audit_interval < 0:
            raise ValueError("audit_interval must be nonnegative")
        if self.moment_chunk_size <= 0:
            raise ValueError("moment_chunk_size must be positive")


@dataclass(frozen=True)
class LowRankOldApproximation:
    free_energy: torch.Tensor
    value: torch.Tensor
    carrier_coordinates: torch.Tensor
    off_carrier_residual: torch.Tensor
    carrier_logit_span_bound: float
    off_carrier_logit_radius_bound: float
    old_free_energy_error_bound: float
    old_value_error_bound: float
    carrier_trusted: bool


@dataclass(frozen=True)
class PartitionedAttentionResult:
    free_energy: torch.Tensor
    value: torch.Tensor
    old_mass: torch.Tensor


@dataclass(frozen=True)
class LowRankReplayStep:
    index: int
    free_energy: torch.Tensor
    value: torch.Tensor
    returned_approximation: bool
    refreshed: bool
    audited: bool
    trusted: bool
    recent_rows: int
    carrier_logit_span_bound: float
    off_carrier_logit_radius_bound: float
    old_free_energy_error_bound: float
    old_value_error_bound: float
    combined_value_error_bound: float
    audit_free_energy_error: float | None = None
    audit_value_error: float | None = None


@dataclass(frozen=True)
class LowRankReplaySummary:
    steps: tuple[LowRankReplayStep, ...]
    exact_old_evaluations: int
    exact_recent_evaluations: int
    approximate_old_evaluations: int
    refreshes: int
    audits: int
    audit_failures: int


def _validate_basis(
    basis: torch.Tensor,
    *,
    key_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not isinstance(basis, torch.Tensor):
        raise TypeError("basis must be a torch.Tensor")
    if basis.ndim != 2 or basis.shape[0] != key_dim:
        raise ValueError("basis must have shape [key_dim, rank]")
    if basis.shape[1] <= 0 or basis.shape[1] > key_dim:
        raise ValueError("basis rank must be inside [1, key_dim]")
    if basis.dtype != dtype or basis.device != device:
        raise ValueError("basis must share old keys' dtype and device")
    if not torch.isfinite(basis).all().item():
        raise ValueError("basis contains non-finite values")
    gram = basis.transpose(0, 1) @ basis
    identity = torch.eye(basis.shape[1], dtype=dtype, device=device)
    tolerance = 2e-5 if dtype in {torch.float16, torch.bfloat16, torch.float32} else 1e-10
    if not torch.allclose(gram, identity, atol=tolerance, rtol=tolerance):
        raise ValueError("basis columns must be orthonormal")


def _validate_recent(
    query: torch.Tensor,
    old_values: torch.Tensor,
    recent_keys: torch.Tensor,
    recent_values: torch.Tensor,
) -> None:
    if recent_keys.ndim != 2 or recent_values.ndim != 2:
        raise ValueError("recent keys and values must have rank 2")
    if recent_keys.shape[0] != recent_values.shape[0]:
        raise ValueError("recent keys and values must have equal row counts")
    if recent_keys.shape[1] != query.shape[0]:
        raise ValueError("recent key width must equal query width")
    if recent_values.shape[1] != old_values.shape[1]:
        raise ValueError("recent and old value widths must match")
    if recent_keys.dtype != query.dtype or recent_values.dtype != query.dtype:
        raise ValueError("recent tensors must share the query dtype")
    if recent_keys.device != query.device or recent_values.device != query.device:
        raise ValueError("recent tensors must share the query device")
    if not torch.isfinite(recent_keys).all().item():
        raise ValueError("recent keys contain non-finite values")
    if not torch.isfinite(recent_values).all().item():
        raise ValueError("recent values contain non-finite values")


def combine_attention_partitions(
    old_free_energy: torch.Tensor,
    old_value: torch.Tensor,
    recent_free_energy: torch.Tensor | None,
    recent_value: torch.Tensor | None,
) -> PartitionedAttentionResult:
    """Combine old and recent attention responses by exact partition mass."""

    if recent_free_energy is None:
        if recent_value is not None:
            raise ValueError("recent free energy and value must be supplied together")
        return PartitionedAttentionResult(
            free_energy=old_free_energy,
            value=old_value,
            old_mass=torch.ones_like(old_free_energy),
        )
    if recent_value is None:
        raise ValueError("recent free energy and value must be supplied together")
    free_energy = torch.logaddexp(old_free_energy, recent_free_energy)
    old_mass = torch.exp(old_free_energy - free_energy)
    value = old_mass * old_value + (1.0 - old_mass) * recent_value
    return PartitionedAttentionResult(free_energy, value, old_mass)


def exact_partitioned_attention(
    query: torch.Tensor,
    old_keys: torch.Tensor,
    old_values: torch.Tensor,
    recent_keys: torch.Tensor,
    recent_values: torch.Tensor,
    *,
    scale: float,
) -> PartitionedAttentionResult:
    """Evaluate old and recent partitions exactly, then recombine them."""

    old = exact_attention(query, old_keys, old_values, scale=scale)
    _validate_recent(query, old_values, recent_keys, recent_values)
    if recent_keys.shape[0] == 0:
        return combine_attention_partitions(old.free_energy, old.value, None, None)
    recent = exact_attention(query, recent_keys, recent_values, scale=scale)
    return combine_attention_partitions(
        old.free_energy, old.value, recent.free_energy, recent.value
    )


class LowRankOldMemoryChart:
    """Second-order carrier chart over immutable old K/V rows."""

    def __init__(
        self,
        *,
        anchor_query: torch.Tensor,
        old_keys: torch.Tensor,
        old_values: torch.Tensor,
        basis: torch.Tensor,
        scale: float,
        anchor_free_energy: torch.Tensor,
        mean_key: torch.Tensor,
        mean_value: torch.Tensor,
        carrier_key_covariance: torch.Tensor,
        value_carrier_cross_moment: torch.Tensor,
        value_carrier_carrier_moment: torch.Tensor,
        carrier_key_radius: float,
        off_carrier_key_radius: float,
        value_reference: torch.Tensor,
        value_reference_radius: float,
        old_value_diameter_upper_bound: float,
        config: LowRankCarrierConfig,
    ) -> None:
        self.anchor_query = anchor_query
        self.old_keys = old_keys
        self.old_values = old_values
        self.basis = basis
        self.scale = float(scale)
        self.anchor_free_energy = anchor_free_energy
        self.mean_key = mean_key
        self.mean_value = mean_value
        self.carrier_key_covariance = carrier_key_covariance
        self.value_carrier_cross_moment = value_carrier_cross_moment
        self.value_carrier_carrier_moment = value_carrier_carrier_moment
        self.carrier_key_radius = float(carrier_key_radius)
        self.off_carrier_key_radius = float(off_carrier_key_radius)
        self.value_reference = value_reference
        self.value_reference_radius = float(value_reference_radius)
        self.old_value_diameter_upper_bound = float(old_value_diameter_upper_bound)
        self.config = config

    @classmethod
    def build(
        cls,
        anchor_query: torch.Tensor,
        old_keys: torch.Tensor,
        old_values: torch.Tensor,
        basis: torch.Tensor,
        *,
        scale: float,
        config: LowRankCarrierConfig | None = None,
        _exact: ExactAttentionResult | None = None,
    ) -> "LowRankOldMemoryChart":
        cfg = config or LowRankCarrierConfig()
        exact = _exact or exact_attention(
            anchor_query, old_keys, old_values, scale=scale
        )
        _validate_basis(
            basis,
            key_dim=old_keys.shape[1],
            dtype=old_keys.dtype,
            device=old_keys.device,
        )
        probabilities = exact.probabilities
        mean_key = torch.mv(old_keys.transpose(0, 1), probabilities)
        mean_value = exact.value
        centered_keys = old_keys - mean_key
        centered_values = old_values - mean_value
        carrier_keys = centered_keys @ basis
        weighted_carrier_keys = carrier_keys * probabilities[:, None]
        carrier_key_covariance = (
            carrier_keys.transpose(0, 1) @ weighted_carrier_keys
        )
        value_carrier_cross_moment = (
            centered_values.transpose(0, 1) @ weighted_carrier_keys
        )

        value_dim = old_values.shape[1]
        rank = basis.shape[1]
        value_carrier_carrier_moment = torch.zeros(
            (value_dim, rank, rank),
            dtype=old_keys.dtype,
            device=old_keys.device,
        )
        for start in range(0, old_keys.shape[0], cfg.moment_chunk_size):
            stop = min(start + cfg.moment_chunk_size, old_keys.shape[0])
            value_carrier_carrier_moment += torch.einsum(
                "n,np,ni,nj->pij",
                probabilities[start:stop],
                centered_values[start:stop],
                carrier_keys[start:stop],
                carrier_keys[start:stop],
            )

        carrier_key_radius = float(
            torch.linalg.vector_norm(carrier_keys, dim=1).max().item()
        )
        off_carrier_keys = centered_keys - carrier_keys @ basis.transpose(0, 1)
        off_carrier_key_radius = float(
            torch.linalg.vector_norm(off_carrier_keys, dim=1).max().item()
        )
        value_reference = old_values[0].detach().clone()
        value_reference_radius = float(
            torch.linalg.vector_norm(
                old_values - value_reference, dim=1
            ).max().item()
        )

        return cls(
            anchor_query=anchor_query.detach().clone(),
            old_keys=old_keys,
            old_values=old_values,
            basis=basis.detach().clone(),
            scale=scale,
            anchor_free_energy=exact.free_energy,
            mean_key=mean_key,
            mean_value=mean_value,
            carrier_key_covariance=carrier_key_covariance,
            value_carrier_cross_moment=value_carrier_cross_moment,
            value_carrier_carrier_moment=value_carrier_carrier_moment,
            carrier_key_radius=carrier_key_radius,
            off_carrier_key_radius=off_carrier_key_radius,
            value_reference=value_reference,
            value_reference_radius=value_reference_radius,
            old_value_diameter_upper_bound=2.0 * value_reference_radius,
            config=cfg,
        )

    def approximate_old(self, query: torch.Tensor) -> LowRankOldApproximation:
        if query.ndim != 1 or query.shape != self.anchor_query.shape:
            raise ValueError("query shape must match the rank-1 chart anchor")
        if query.dtype != self.anchor_query.dtype or query.device != self.anchor_query.device:
            raise ValueError("query dtype/device must match the chart anchor")
        if not torch.isfinite(query).all().item():
            raise ValueError("query contains non-finite values")

        delta = query - self.anchor_query
        coordinates = torch.mv(self.basis.transpose(0, 1), delta)
        carrier_delta = torch.mv(self.basis, coordinates)
        residual = delta - carrier_delta
        free_energy = (
            self.anchor_free_energy
            + self.scale * torch.dot(self.mean_key, delta)
            + 0.5
            * self.scale**2
            * torch.einsum(
                "i,ij,j->",
                coordinates,
                self.carrier_key_covariance,
                coordinates,
            )
        )
        value = (
            self.mean_value
            + self.scale
            * torch.mv(self.value_carrier_cross_moment, coordinates)
            + 0.5
            * self.scale**2
            * torch.einsum(
                "pij,i,j->p",
                self.value_carrier_carrier_moment,
                coordinates,
                coordinates,
            )
        )

        carrier_span = (
            2.0
            * abs(self.scale)
            * self.carrier_key_radius
            * float(torch.linalg.vector_norm(coordinates).item())
        )
        off_radius = (
            abs(self.scale)
            * self.off_carrier_key_radius
            * float(torch.linalg.vector_norm(residual).item())
        )
        free_energy_bound = carrier_span**3 / 6.0 + off_radius
        carrier_value_bound = (
            (2.0 / 3.0)
            * self.old_value_diameter_upper_bound
            * carrier_span**3
        )
        off_value_bound = min(
            self.old_value_diameter_upper_bound,
            0.5 * self.old_value_diameter_upper_bound * off_radius,
        )
        value_bound = carrier_value_bound + off_value_bound
        carrier_trusted = (
            carrier_span <= self.config.max_carrier_logit_span
            and off_radius <= self.config.max_off_carrier_logit_radius
            and free_energy_bound <= self.config.max_old_free_energy_bound
        )
        return LowRankOldApproximation(
            free_energy=free_energy,
            value=value,
            carrier_coordinates=coordinates,
            off_carrier_residual=residual,
            carrier_logit_span_bound=carrier_span,
            off_carrier_logit_radius_bound=off_radius,
            old_free_energy_error_bound=free_energy_bound,
            old_value_error_bound=value_bound,
            carrier_trusted=carrier_trusted,
        )

    def combined_value_error_bound(
        self,
        approximation: LowRankOldApproximation,
        recent_values: torch.Tensor,
    ) -> float:
        """Propagate old-region error through exact old/recent mass mixing."""

        if recent_values.ndim != 2 or recent_values.shape[1] != self.old_values.shape[1]:
            raise ValueError("recent values have the wrong shape")
        if recent_values.shape[0] == 0:
            diameter = self.old_value_diameter_upper_bound
        else:
            recent_radius = float(
                torch.linalg.vector_norm(
                    recent_values - self.value_reference, dim=1
                ).max().item()
            )
            diameter = 2.0 * max(self.value_reference_radius, recent_radius)
        return (
            approximation.old_value_error_bound
            + 0.25 * approximation.old_free_energy_error_bound * diameter
        )


def replay_low_rank_query_carrier(
    queries: torch.Tensor | Iterable[torch.Tensor],
    old_keys: torch.Tensor,
    old_values: torch.Tensor,
    recent_keys_by_step: Sequence[torch.Tensor],
    recent_values_by_step: Sequence[torch.Tensor],
    basis: torch.Tensor,
    *,
    scale: float,
    config: LowRankCarrierConfig | None = None,
) -> LowRankReplaySummary:
    """Replay variable exact rings beside a refreshable frozen-old chart."""

    cfg = config or LowRankCarrierConfig()
    if isinstance(queries, torch.Tensor):
        if queries.ndim != 2:
            raise ValueError("queries must have shape [steps, key_dim]")
        query_rows = tuple(queries.unbind(0))
    else:
        query_rows = tuple(queries)
    if not query_rows:
        raise ValueError("queries must contain at least one row")
    if len(recent_keys_by_step) != len(query_rows):
        raise ValueError("one recent-key tensor is required per query")
    if len(recent_values_by_step) != len(query_rows):
        raise ValueError("one recent-value tensor is required per query")

    chart: LowRankOldMemoryChart | None = None
    steps: list[LowRankReplayStep] = []
    exact_old_evaluations = 0
    exact_recent_evaluations = 0
    approximate_old_evaluations = 0
    refreshes = 0
    audits = 0
    audit_failures = 0
    accepted_since_audit = 0

    for index, (query, recent_keys, recent_values) in enumerate(
        zip(query_rows, recent_keys_by_step, recent_values_by_step)
    ):
        _validate_recent(query, old_values, recent_keys, recent_values)
        if recent_keys.shape[0] > 0:
            recent_exact = exact_attention(
                query, recent_keys, recent_values, scale=scale
            )
            exact_recent_evaluations += 1
        else:
            recent_exact = None

        if chart is None:
            old_exact = exact_attention(query, old_keys, old_values, scale=scale)
            exact_old_evaluations += 1
            chart = LowRankOldMemoryChart.build(
                query,
                old_keys,
                old_values,
                basis,
                scale=scale,
                config=cfg,
                _exact=old_exact,
            )
            combined = combine_attention_partitions(
                old_exact.free_energy,
                old_exact.value,
                recent_exact.free_energy if recent_exact is not None else None,
                recent_exact.value if recent_exact is not None else None,
            )
            refreshes += 1
            steps.append(
                LowRankReplayStep(
                    index=index,
                    free_energy=combined.free_energy,
                    value=combined.value,
                    returned_approximation=False,
                    refreshed=True,
                    audited=False,
                    trusted=True,
                    recent_rows=int(recent_keys.shape[0]),
                    carrier_logit_span_bound=0.0,
                    off_carrier_logit_radius_bound=0.0,
                    old_free_energy_error_bound=0.0,
                    old_value_error_bound=0.0,
                    combined_value_error_bound=0.0,
                )
            )
            continue

        approximation = chart.approximate_old(query)
        combined_value_bound = chart.combined_value_error_bound(
            approximation, recent_values
        )
        trusted = (
            approximation.carrier_trusted
            and combined_value_bound <= cfg.max_combined_value_bound
        )
        approximate_combined = combine_attention_partitions(
            approximation.free_energy,
            approximation.value,
            recent_exact.free_energy if recent_exact is not None else None,
            recent_exact.value if recent_exact is not None else None,
        )

        if not trusted:
            old_exact = exact_attention(query, old_keys, old_values, scale=scale)
            exact_old_evaluations += 1
            exact_combined = combine_attention_partitions(
                old_exact.free_energy,
                old_exact.value,
                recent_exact.free_energy if recent_exact is not None else None,
                recent_exact.value if recent_exact is not None else None,
            )
            chart = LowRankOldMemoryChart.build(
                query,
                old_keys,
                old_values,
                basis,
                scale=scale,
                config=cfg,
                _exact=old_exact,
            )
            refreshes += 1
            accepted_since_audit = 0
            steps.append(
                LowRankReplayStep(
                    index=index,
                    free_energy=exact_combined.free_energy,
                    value=exact_combined.value,
                    returned_approximation=False,
                    refreshed=True,
                    audited=False,
                    trusted=False,
                    recent_rows=int(recent_keys.shape[0]),
                    carrier_logit_span_bound=(
                        approximation.carrier_logit_span_bound
                    ),
                    off_carrier_logit_radius_bound=(
                        approximation.off_carrier_logit_radius_bound
                    ),
                    old_free_energy_error_bound=(
                        approximation.old_free_energy_error_bound
                    ),
                    old_value_error_bound=approximation.old_value_error_bound,
                    combined_value_error_bound=combined_value_bound,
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
            old_exact = exact_attention(query, old_keys, old_values, scale=scale)
            exact_old_evaluations += 1
            exact_combined = combine_attention_partitions(
                old_exact.free_energy,
                old_exact.value,
                recent_exact.free_energy if recent_exact is not None else None,
                recent_exact.value if recent_exact is not None else None,
            )
            free_error = float(
                torch.abs(
                    exact_combined.free_energy - approximate_combined.free_energy
                ).item()
            )
            value_error = float(
                torch.linalg.vector_norm(
                    exact_combined.value - approximate_combined.value
                ).item()
            )
            audit_failed = (
                free_error > cfg.max_audit_free_energy_error
                or value_error > cfg.max_audit_value_error
            )
            if audit_failed:
                audit_failures += 1
                refreshes += 1
                chart = LowRankOldMemoryChart.build(
                    query,
                    old_keys,
                    old_values,
                    basis,
                    scale=scale,
                    config=cfg,
                    _exact=old_exact,
                )
                steps.append(
                    LowRankReplayStep(
                        index=index,
                        free_energy=exact_combined.free_energy,
                        value=exact_combined.value,
                        returned_approximation=False,
                        refreshed=True,
                        audited=True,
                        trusted=True,
                        recent_rows=int(recent_keys.shape[0]),
                        carrier_logit_span_bound=(
                            approximation.carrier_logit_span_bound
                        ),
                        off_carrier_logit_radius_bound=(
                            approximation.off_carrier_logit_radius_bound
                        ),
                        old_free_energy_error_bound=(
                            approximation.old_free_energy_error_bound
                        ),
                        old_value_error_bound=(
                            approximation.old_value_error_bound
                        ),
                        combined_value_error_bound=combined_value_bound,
                        audit_free_energy_error=free_error,
                        audit_value_error=value_error,
                    )
                )
                continue
            approximate_old_evaluations += 1
            steps.append(
                LowRankReplayStep(
                    index=index,
                    free_energy=approximate_combined.free_energy,
                    value=approximate_combined.value,
                    returned_approximation=True,
                    refreshed=False,
                    audited=True,
                    trusted=True,
                    recent_rows=int(recent_keys.shape[0]),
                    carrier_logit_span_bound=(
                        approximation.carrier_logit_span_bound
                    ),
                    off_carrier_logit_radius_bound=(
                        approximation.off_carrier_logit_radius_bound
                    ),
                    old_free_energy_error_bound=(
                        approximation.old_free_energy_error_bound
                    ),
                    old_value_error_bound=approximation.old_value_error_bound,
                    combined_value_error_bound=combined_value_bound,
                    audit_free_energy_error=free_error,
                    audit_value_error=value_error,
                )
            )
            continue

        approximate_old_evaluations += 1
        steps.append(
            LowRankReplayStep(
                index=index,
                free_energy=approximate_combined.free_energy,
                value=approximate_combined.value,
                returned_approximation=True,
                refreshed=False,
                audited=False,
                trusted=True,
                recent_rows=int(recent_keys.shape[0]),
                carrier_logit_span_bound=approximation.carrier_logit_span_bound,
                off_carrier_logit_radius_bound=(
                    approximation.off_carrier_logit_radius_bound
                ),
                old_free_energy_error_bound=(
                    approximation.old_free_energy_error_bound
                ),
                old_value_error_bound=approximation.old_value_error_bound,
                combined_value_error_bound=combined_value_bound,
            )
        )

    return LowRankReplaySummary(
        steps=tuple(steps),
        exact_old_evaluations=exact_old_evaluations,
        exact_recent_evaluations=exact_recent_evaluations,
        approximate_old_evaluations=approximate_old_evaluations,
        refreshes=refreshes,
        audits=audits,
        audit_failures=audit_failures,
    )


__all__ = [
    "LowRankCarrierConfig",
    "LowRankOldApproximation",
    "LowRankOldMemoryChart",
    "LowRankReplayStep",
    "LowRankReplaySummary",
    "PartitionedAttentionResult",
    "combine_attention_partitions",
    "exact_partitioned_attention",
    "replay_low_rank_query_carrier",
]
