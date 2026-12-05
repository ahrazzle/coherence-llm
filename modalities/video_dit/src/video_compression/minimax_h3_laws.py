"""Pure H3 correlational nomination laws with no pruning authority.

The H3 stream packs several modalities.  This module refuses to average those
partitions together: every modality/noise cell must remain visible, so opposed
writes cannot counterfeit a dead head.  Causal roles live in later runners.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable


H3_TRANSFER_TAU = 0.96 / math.sqrt(5_376)
H3_MODALITIES = ("video", "text", "audio")


class H3LawError(ValueError):
    """H3 anatomy evidence is incomplete or internally inconsistent."""


class H3NoiseWindow(str, Enum):
    HIGH = "high"
    MIDDLE = "middle"
    LOW = "low"


class H3Nomination(str, Enum):
    DEAD_LIKE = "dead_like"
    OSCILLATOR_LIKE = "oscillator_like"
    ACTIVE_OR_MIXED = "active_or_mixed"


@dataclass(frozen=True)
class H3EligibilityCell:
    site_id: str
    head_index: int
    modality: str
    noise_window: H3NoiseWindow
    step_index: int
    signed_eligibility: float
    absolute_eligibility: float
    phase_cos: float
    phase_sin: float

    def __post_init__(self) -> None:
        if not self.site_id or type(self.head_index) is not int or not 0 <= self.head_index < 56:
            raise H3LawError("invalid H3 head address")
        if self.modality not in H3_MODALITIES:
            raise H3LawError("unknown H3 modality")
        if type(self.step_index) is not int or self.step_index < 0:
            raise H3LawError("invalid H3 step index")
        values = (
            self.signed_eligibility,
            self.absolute_eligibility,
            self.phase_cos,
            self.phase_sin,
        )
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise H3LawError("nonfinite H3 eligibility cell")
        if self.absolute_eligibility < abs(self.signed_eligibility) - 1e-12:
            raise H3LawError("H3 absolute eligibility lost its cancellation bound")
        phase_norm = math.hypot(self.phase_cos, self.phase_sin)
        if not 1.0 - 1e-6 <= phase_norm <= 1.0 + 1e-6:
            raise H3LawError("H3 phase direction is not unit length")


@dataclass(frozen=True)
class H3PartitionSummary:
    modality: str
    noise_window: H3NoiseWindow
    signed_mean_magnitude: float
    absolute_mean: float
    first_signed: float
    last_signed: float
    minimum_endpoint_magnitude: float
    normalized_coherence: float
    observations: int

    @property
    def dead_like(self) -> bool:
        return (
            self.signed_mean_magnitude < H3_TRANSFER_TAU
            and self.absolute_mean < H3_TRANSFER_TAU
        )

    @property
    def oscillator_like(self) -> bool:
        return (
            self.signed_mean_magnitude < H3_TRANSFER_TAU
            and self.absolute_mean >= 2.0 * H3_TRANSFER_TAU
            and self.first_signed * self.last_signed < 0.0
            and self.minimum_endpoint_magnitude >= H3_TRANSFER_TAU
        )


@dataclass(frozen=True)
class H3HeadNomination:
    site_id: str
    head_index: int
    partitions: tuple[H3PartitionSummary, ...]
    nomination: H3Nomination
    tau: float = H3_TRANSFER_TAU
    correlational_only: bool = True
    may_authorize_pruning: bool = False


def _mean(values: tuple[float, ...]) -> float:
    return math.fsum(values) / len(values)


def _summarize_partition(rows: tuple[H3EligibilityCell, ...]) -> H3PartitionSummary:
    if len(rows) < 2:
        raise H3LawError("H3 nomination lacks exact modality/noise coverage")
    ordered = tuple(sorted(rows, key=lambda row: row.step_index))
    if len({row.step_index for row in ordered}) != len(ordered):
        raise H3LawError("duplicate H3 step in modality/noise partition")
    signed = tuple(row.signed_eligibility for row in ordered)
    absolute = tuple(row.absolute_eligibility for row in ordered)
    sum_cos = math.fsum(row.phase_cos for row in ordered)
    sum_sin = math.fsum(row.phase_sin for row in ordered)
    coherence = (sum_cos * sum_cos + sum_sin * sum_sin) / (len(ordered) ** 2)
    return H3PartitionSummary(
        modality=ordered[0].modality,
        noise_window=ordered[0].noise_window,
        signed_mean_magnitude=abs(_mean(signed)),
        absolute_mean=_mean(absolute),
        first_signed=signed[0],
        last_signed=signed[-1],
        minimum_endpoint_magnitude=min(abs(signed[0]), abs(signed[-1])),
        normalized_coherence=coherence,
        observations=len(ordered),
    )


def nominate_h3_head(
    cells: Iterable[H3EligibilityCell], *, present_modalities: tuple[str, ...]
) -> H3HeadNomination:
    """Create a conservative, correlational whole-head nomination."""

    rows = tuple(cells)
    if not rows:
        raise H3LawError("H3 head nomination requires observations")
    if (
        not present_modalities
        or len(set(present_modalities)) != len(present_modalities)
        or any(modality not in H3_MODALITIES for modality in present_modalities)
    ):
        raise H3LawError("invalid H3 present-modality roster")
    addresses = {(row.site_id, row.head_index) for row in rows}
    if len(addresses) != 1:
        raise H3LawError("H3 nomination mixed head addresses")
    required = {
        (modality, window)
        for modality in present_modalities
        for window in H3NoiseWindow
    }
    observed = {(row.modality, row.noise_window) for row in rows}
    if observed != required:
        raise H3LawError("H3 nomination lacks exact modality/noise coverage")

    partitions = tuple(
        _summarize_partition(
            tuple(
                row
                for row in rows
                if row.modality == modality and row.noise_window == window
            )
        )
        for modality in present_modalities
        for window in H3NoiseWindow
    )
    if all(row.dead_like for row in partitions):
        role = H3Nomination.DEAD_LIKE
    elif any(row.oscillator_like for row in partitions) and all(
        row.dead_like or row.oscillator_like for row in partitions
    ):
        role = H3Nomination.OSCILLATOR_LIKE
    else:
        role = H3Nomination.ACTIVE_OR_MIXED
    site_id, head_index = addresses.pop()
    return H3HeadNomination(
        site_id=site_id,
        head_index=head_index,
        partitions=partitions,
        nomination=role,
    )


__all__ = [
    "H3EligibilityCell",
    "H3HeadNomination",
    "H3LawError",
    "H3NoiseWindow",
    "H3Nomination",
    "H3PartitionSummary",
    "H3_TRANSFER_TAU",
    "nominate_h3_head",
]
