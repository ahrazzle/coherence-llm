"""Frozen score-shape selection for Fold R5.

R4 showed that a strict maximum on the mean of the four largest
hub-debiased cell scores was safe but badly under-covered factual queries.
R5 keeps the same fixed 128-slot resident bank and the same per-slot hub
baseline, but gates on two query-independent score-shape statistics:

``C``
    ``mean(top_4 cell winners) - mean(top_8 cell winners)``.

``H``
    Pearson correlation between the eligible native score vector and the
    frozen hub-baseline vector.

For each of the six frozen placements, the two strict thresholds below are
the exact maxima observed on the 32 R4 *calibration* controls.  They were
frozen before any R5 query was authored or scored.  R5 activates exactly
eight payloads iff ``C > C_max OR H > H_max``; otherwise it executes an
explicit zero-row transaction.

This component is transductive.  Its constants are valid only for the
descriptor-bound model, 64-fact bank, and six placements named here.  It is
not an online calibration rule and must fail closed on another placement or
hub baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from . import hub_debiased_unfold_r4 as r4


SCHEMA_VERSION = "fold-score-shape-unfold-r5/v1"
GATE_SCHEMA_VERSION = "fold-score-shape-unfold-r5/frozen-gate-v1"
SELECTION_LAW = (
    "active iff concentration > frozen placement concentration maximum OR "
    "hub correlation > frozen placement hub-correlation maximum; both "
    "comparisons are strict; return exactly 0 or 8 payloads"
)
CORRELATION_LAW = (
    "numpy.corrcoef over float64 vectors of eligible native-query-contrast "
    "scores and matching frozen hub slot means, in canonical slot order"
)
CONCENTRATION_LAW = (
    "one maximum residual winner per each of 64 resident cells; sort by "
    "(-residual,payload_digest); mean(top4)-mean(top8) using math.fsum"
)
THRESHOLD_SOURCE = (
    "development-only R4 neutral-calibration fields; exact maximum of 32 "
    "controls independently for each frozen placement and statistic"
)
THRESHOLD_SOURCE_R4_CONTRACT_SHA256 = (
    "58fb33f24c86f14849f4d47decc8f24e2a405c1f39b51dade2dfe3dccb202bcd"
)
THRESHOLD_SOURCE_R4_CALIBRATION_SEAL_SHA256 = (
    "03cef11481ce5f06728d717fdea123c39139a8d3e9ff5a4e356c138b3de95f04"
)
THRESHOLD_SOURCE_R4_PREREQUISITE_SEAL_SHA256 = (
    "7c3c5197023c467d639d76ff2c5335fdeebdb553a42c6fdfbcb14fb1776d2526"
)

OWNER_LAYERS = r4.OWNER_LAYERS
WINDOW_ROWS = r4.WINDOW_ROWS
CELL_SLOTS = r4.CELL_SLOTS
PAYLOADS_PER_CELL = r4.PAYLOADS_PER_CELL
ALLOCATED_PAYLOAD_SLOTS = r4.ALLOCATED_PAYLOAD_SLOTS
TOP_B = r4.TOP_B
UNFOLD_ROW_CAP = r4.UNFOLD_ROW_CAP
RANDOM_SEED = r4.RANDOM_SEED

SelectionMode = Literal["score-shape", "stable-random"]


_THRESHOLD_ROWS = {
    "canonical": {
        "concentration_max": 0.26374433247110574,
        "hub_correlation_max": 0.8199902527172603,
    },
    "permute-890730": {
        "concentration_max": 0.19599894070415758,
        "hub_correlation_max": 0.89850813704599,
    },
    "permute-890731": {
        "concentration_max": 0.27201672741512084,
        "hub_correlation_max": 0.8838913352974774,
    },
    "rotate-16": {
        "concentration_max": 0.21375018323305994,
        "hub_correlation_max": 0.8534667143006116,
    },
    "rotate-32": {
        "concentration_max": 0.19567922174974228,
        "hub_correlation_max": 0.8863641557771326,
    },
    "rotate-48": {
        "concentration_max": 0.2598100951909146,
        "hub_correlation_max": 0.8803925652600162,
    },
}
FROZEN_THRESHOLDS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        placement: MappingProxyType(dict(values))
        for placement, values in _THRESHOLD_ROWS.items()
    }
)
PLACEMENT_IDS = tuple(FROZEN_THRESHOLDS)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return r4.canonical_json_bytes(_jsonable(value))


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _require_sha256(value: str, name: str) -> str:
    value = str(value)
    if len(value) != 64:
        raise ValueError(f"{name} must contain 64 lowercase hex characters")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{name} is not hexadecimal") from error
    if decoded.hex() != value:
        raise ValueError(f"{name} must be lowercase hexadecimal")
    return value


def _target_span(
    span: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if span is None:
        return None
    if len(span) != 2:
        raise ValueError("target span must contain exactly two integers")
    lo, hi = span
    if type(lo) is not int or type(hi) is not int or lo < 0 or hi <= lo:
        raise ValueError("target span must satisfy canonical 0 <= lo < hi")
    return lo, hi


def threshold_projection() -> dict[str, Any]:
    """Return the immutable, source-bound threshold table."""

    return {
        "schema_version": GATE_SCHEMA_VERSION,
        "selection_law": SELECTION_LAW,
        "correlation_law": CORRELATION_LAW,
        "concentration_law": CONCENTRATION_LAW,
        "threshold_source": THRESHOLD_SOURCE,
        "threshold_source_r4_contract_sha256":
            THRESHOLD_SOURCE_R4_CONTRACT_SHA256,
        "threshold_source_r4_calibration_seal_sha256":
            THRESHOLD_SOURCE_R4_CALIBRATION_SEAL_SHA256,
        "threshold_source_r4_prerequisite_seal_sha256":
            THRESHOLD_SOURCE_R4_PREREQUISITE_SEAL_SHA256,
        "placements": {
            placement: dict(FROZEN_THRESHOLDS[placement])
            for placement in PLACEMENT_IDS
        },
    }


FROZEN_THRESHOLD_TABLE_SHA256 = canonical_sha256(threshold_projection())


@dataclass(frozen=True)
class ScoreShapeGate:
    """One placement's immutable thresholds bound to one hub baseline."""

    placement_id: str
    baseline_sha256: str
    concentration_max: float
    hub_correlation_max: float
    threshold_table_sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        self.validate()

    def _projection(self) -> dict[str, Any]:
        return {
            "schema_version": GATE_SCHEMA_VERSION,
            "placement_id": self.placement_id,
            "baseline_sha256": self.baseline_sha256,
            "concentration_max": self.concentration_max,
            "hub_correlation_max": self.hub_correlation_max,
            "threshold_table_sha256": self.threshold_table_sha256,
        }

    def validate(self) -> ScoreShapeGate:
        if self.placement_id not in FROZEN_THRESHOLDS:
            raise ValueError("R5 gate placement is outside the frozen six")
        _require_sha256(self.baseline_sha256, "hub baseline hash")
        _require_sha256(
            self.threshold_table_sha256, "threshold table hash"
        )
        if self.threshold_table_sha256 != FROZEN_THRESHOLD_TABLE_SHA256:
            raise ValueError("R5 threshold table receipt drifted")
        expected = FROZEN_THRESHOLDS[self.placement_id]
        if (
            type(self.concentration_max) is not float
            or type(self.hub_correlation_max) is not float
            or not math.isfinite(self.concentration_max)
            or not math.isfinite(self.hub_correlation_max)
            or self.concentration_max != expected["concentration_max"]
            or self.hub_correlation_max
            != expected["hub_correlation_max"]
        ):
            raise ValueError("R5 placement thresholds drifted")
        if (
            _require_sha256(self.receipt_sha256, "R5 gate receipt")
            != canonical_sha256(self._projection())
        ):
            raise ValueError("R5 gate self-hash mismatch")
        return self


def frozen_gate(baseline: r4.HubBaseline) -> ScoreShapeGate:
    baseline.validate()
    if baseline.placement_id not in FROZEN_THRESHOLDS:
        raise ValueError("hub baseline is outside the frozen R5 placements")
    row = FROZEN_THRESHOLDS[baseline.placement_id]
    values = {
        "placement_id": baseline.placement_id,
        "baseline_sha256": baseline.baseline_sha256,
        "concentration_max": float(row["concentration_max"]),
        "hub_correlation_max": float(row["hub_correlation_max"]),
        "threshold_table_sha256": FROZEN_THRESHOLD_TABLE_SHA256,
    }
    return ScoreShapeGate(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": GATE_SCHEMA_VERSION, **values}
        ),
    )


@dataclass(frozen=True)
class _Winner:
    score: float
    digest: str
    slot: r4.R4SlotScore


@dataclass(frozen=True)
class _MeasuredShape:
    evidence: ScoreShapeEvidence
    residuals: tuple[float, ...]
    winners: tuple[_Winner, ...]
    allocated_slot_visits: int
    residual_subtractions: int
    cell_reductions: int
    correlation_terms: int


def _same_layout(
    field: r4.R4ScoreField,
    baseline: r4.HubBaseline,
    gate: ScoreShapeGate,
) -> None:
    field.validate()
    baseline.validate()
    gate.validate()
    if field.placement_id != baseline.placement_id:
        raise ValueError("score field and baseline placements differ")
    if gate.placement_id != field.placement_id:
        raise ValueError("score field and R5 gate placements differ")
    if gate.baseline_sha256 != baseline.baseline_sha256:
        raise ValueError("R5 gate belongs to another hub baseline")
    if (
        field.bank_signature != baseline.bank_signature
        or field.owner_layers != baseline.owner_layers
        or field.descriptor_sha256 != baseline.descriptor_sha256
    ):
        raise ValueError("score field crossed the sealed baseline layout")


def _residuals(
    field: r4.R4ScoreField,
    baseline: r4.HubBaseline,
) -> tuple[float, ...]:
    values = []
    for slot, mean in zip(field.slots, baseline.slot_means, strict=True):
        score = (
            0.0
            if slot.native_query_contrast is None
            else float(slot.native_query_contrast)
        )
        hub = 0.0 if mean is None else float(mean)
        values.append(score - hub)
    return tuple(values)


def _overlaps_target(
    slot: r4.R4SlotScore,
    target: tuple[int, int] | None,
) -> tuple[bool, int]:
    if target is None:
        return False, 0
    lo, hi = target
    overlap = False
    checks = 0
    for position in slot.positions:
        checks += 1
        if lo <= position < hi:
            overlap = True
    return overlap, checks


def _rank_shape(
    field: r4.R4ScoreField,
    residuals: Sequence[float],
    *,
    target: tuple[int, int] | None,
) -> tuple[tuple[_Winner, ...], int, int]:
    winners = []
    checks = 0
    masked = 0
    for cell in range(CELL_SLOTS):
        candidates = []
        for index in (cell * PAYLOADS_PER_CELL, cell * PAYLOADS_PER_CELL + 1):
            slot = field.slots[index]
            if not slot.eligible:
                continue
            overlaps, count = _overlaps_target(slot, target)
            checks += count
            if overlaps:
                masked += 1
                continue
            candidates.append(
                _Winner(
                    score=float(residuals[index]),
                    digest=str(slot.payload_digest),
                    slot=slot,
                )
            )
        if candidates:
            winners.append(
                min(candidates, key=lambda row: (-row.score, row.digest))
            )
    winners.sort(key=lambda row: (-row.score, row.digest))
    return tuple(winners), checks, masked


def _stable_digest(value: Any) -> str:
    return canonical_sha256(value)


def _rank_random(
    field: r4.R4ScoreField,
    *,
    target: tuple[int, int] | None,
) -> tuple[tuple[_Winner, ...], int, int, int, int]:
    namespace = (field.placement_id, field.query_id)
    per_cell: dict[int, list[tuple[str, str, r4.R4SlotScore]]] = {
        cell: [] for cell in range(CELL_SLOTS)
    }
    checks = 0
    masked = 0
    payload_hashes = 0
    for slot in field.slots:
        key = _stable_digest(
            (namespace, "payload", slot.cell_index, slot.payload_digest)
        )
        payload_hashes += 1
        if not slot.eligible:
            continue
        overlaps, count = _overlaps_target(slot, target)
        checks += count
        if overlaps:
            masked += 1
            continue
        per_cell[slot.cell_index].append(
            (key, str(slot.payload_digest), slot)
        )
    winners = []
    cell_hashes = 0
    for cell in range(CELL_SLOTS):
        cell_key = _stable_digest((namespace, "cell", cell))
        cell_hashes += 1
        if not per_cell[cell]:
            continue
        _, digest, slot = min(per_cell[cell])
        winners.append(
            (cell_key, cell, _Winner(0.0, digest, slot))
        )
    winners.sort(key=lambda row: (row[0], row[1]))
    return (
        tuple(row[2] for row in winners),
        checks,
        masked,
        payload_hashes,
        cell_hashes,
    )


@dataclass(frozen=True)
class ScoreShapeEvidence:
    placement_id: str
    query_id: str
    score_field_sha256: str
    baseline_sha256: str
    gate_sha256: str
    concentration: float
    hub_correlation: float
    concentration_max: float
    hub_correlation_max: float
    concentration_passed: bool
    hub_correlation_passed: bool
    active: bool
    receipt_sha256: str

    def __post_init__(self) -> None:
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": SCHEMA_VERSION, **values}

    def validate(self) -> ScoreShapeEvidence:
        if not self.placement_id or not self.query_id:
            raise ValueError("R5 evidence ids must be non-empty")
        for value, name in (
            (self.score_field_sha256, "score field hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.gate_sha256, "gate hash"),
        ):
            _require_sha256(value, name)
        for value in (
            self.concentration,
            self.hub_correlation,
            self.concentration_max,
            self.hub_correlation_max,
        ):
            if type(value) is not float or not math.isfinite(value):
                raise ValueError("R5 evidence statistics must be finite floats")
        if not -1.0 <= self.hub_correlation <= 1.0:
            raise ValueError("R5 hub correlation is outside [-1, 1]")
        expected_c = self.concentration > self.concentration_max
        expected_h = self.hub_correlation > self.hub_correlation_max
        if (
            type(self.concentration_passed) is not bool
            or type(self.hub_correlation_passed) is not bool
            or self.concentration_passed != expected_c
            or self.hub_correlation_passed != expected_h
        ):
            raise ValueError("R5 evidence branch flags are inconsistent")
        if type(self.active) is not bool or self.active != (
            expected_c or expected_h
        ):
            raise ValueError("R5 evidence does not obey the frozen OR gate")
        if (
            _require_sha256(self.receipt_sha256, "evidence receipt")
            != canonical_sha256(self._projection())
        ):
            raise ValueError("R5 evidence self-hash mismatch")
        return self


def _measure_score_shape(
    field: r4.R4ScoreField,
    baseline: r4.HubBaseline,
    gate: ScoreShapeGate,
) -> _MeasuredShape:
    """Measure once and retain the fixed-pass intermediates for selection."""

    _same_layout(field, baseline, gate)
    residual_values: list[float] = []
    eligible_scores_values: list[float] = []
    eligible_hub_values: list[float] = []
    per_cell: list[list[_Winner]] = [[] for _ in range(CELL_SLOTS)]
    allocated_slot_visits = 0
    residual_subtractions = 0
    for slot, mean in zip(field.slots, baseline.slot_means, strict=True):
        allocated_slot_visits += 1
        score = (
            0.0
            if slot.native_query_contrast is None
            else float(slot.native_query_contrast)
        )
        hub = 0.0 if mean is None else float(mean)
        residual = score - hub
        residual_subtractions += 1
        residual_values.append(residual)
        if slot.eligible:
            eligible_scores_values.append(score)
            eligible_hub_values.append(hub)
            per_cell[slot.cell_index].append(
                _Winner(
                    score=residual,
                    digest=str(slot.payload_digest),
                    slot=slot,
                )
            )
    winners_values: list[_Winner] = []
    cell_reductions = 0
    for candidates in per_cell:
        cell_reductions += 1
        if candidates:
            winners_values.append(
                min(candidates, key=lambda row: (-row.score, row.digest))
            )
    winners_values.sort(key=lambda row: (-row.score, row.digest))
    residuals = tuple(residual_values)
    winners = tuple(winners_values)
    if (
        allocated_slot_visits != ALLOCATED_PAYLOAD_SLOTS
        or residual_subtractions != ALLOCATED_PAYLOAD_SLOTS
        or cell_reductions != CELL_SLOTS
        or len(winners) != CELL_SLOTS
    ):
        raise AssertionError("unmasked score-shape fixed pass drifted")
    concentration = (
        math.fsum(row.score for row in winners[:4]) / 4
        - math.fsum(row.score for row in winners[:8]) / 8
    )
    eligible_scores = np.asarray(
        eligible_scores_values,
        dtype=np.float64,
    )
    eligible_hub = np.asarray(
        eligible_hub_values,
        dtype=np.float64,
    )
    if (
        eligible_scores.shape != eligible_hub.shape
        or eligible_scores.size < CELL_SLOTS
        or float(np.var(eligible_scores)) <= 0.0
        or float(np.var(eligible_hub)) <= 0.0
    ):
        raise ValueError("R5 correlation requires two nonconstant vectors")
    correlation = float(np.corrcoef(eligible_scores, eligible_hub)[0, 1])
    if not math.isfinite(concentration) or not math.isfinite(correlation):
        raise ValueError("R5 score-shape evidence is non-finite")
    values = {
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "score_field_sha256": field.score_sha256,
        "baseline_sha256": baseline.baseline_sha256,
        "gate_sha256": gate.receipt_sha256,
        "concentration": float(concentration),
        "hub_correlation": correlation,
        "concentration_max": gate.concentration_max,
        "hub_correlation_max": gate.hub_correlation_max,
        "concentration_passed": concentration > gate.concentration_max,
        "hub_correlation_passed": correlation > gate.hub_correlation_max,
        "active": (
            concentration > gate.concentration_max
            or correlation > gate.hub_correlation_max
        ),
    }
    evidence = ScoreShapeEvidence(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": SCHEMA_VERSION, **values}
        ),
    )
    return _MeasuredShape(
        evidence=evidence,
        residuals=residuals,
        winners=winners,
        allocated_slot_visits=allocated_slot_visits,
        residual_subtractions=residual_subtractions,
        cell_reductions=cell_reductions,
        correlation_terms=len(eligible_scores_values),
    )


def measure_score_shape(
    field: r4.R4ScoreField,
    baseline: r4.HubBaseline,
    gate: ScoreShapeGate,
) -> ScoreShapeEvidence:
    """Measure the two frozen R5 statistics without outcome labels."""

    return _measure_score_shape(field, baseline, gate).evidence


@dataclass(frozen=True)
class FlatWorkReceipt:
    allocated_slot_visits: int
    eligible_payloads: int
    residual_subtractions: int
    cell_reductions: int
    concentration_terms: int
    correlation_terms: int
    gate_comparisons: int
    selection_cell_reductions: int
    random_payload_hashes: int
    random_cell_hashes: int
    target_position_checks: int
    maximum_returned_payloads: int
    returned_payloads: int
    unique_rows_per_owner: int
    flat_capacity_passed: bool

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> FlatWorkReceipt:
        fields = (
            self.allocated_slot_visits,
            self.eligible_payloads,
            self.residual_subtractions,
            self.cell_reductions,
            self.concentration_terms,
            self.correlation_terms,
            self.gate_comparisons,
            self.selection_cell_reductions,
            self.random_payload_hashes,
            self.random_cell_hashes,
            self.target_position_checks,
            self.maximum_returned_payloads,
            self.returned_payloads,
            self.unique_rows_per_owner,
        )
        if any(type(value) is not int or value < 0 for value in fields):
            raise ValueError("R5 work counters must be non-negative ints")
        if (
            self.allocated_slot_visits != ALLOCATED_PAYLOAD_SLOTS
            or self.residual_subtractions != ALLOCATED_PAYLOAD_SLOTS
            or self.cell_reductions != CELL_SLOTS
            or self.concentration_terms != 8
            or not CELL_SLOTS <= self.correlation_terms
            <= ALLOCATED_PAYLOAD_SLOTS
            or self.gate_comparisons != 2
            or self.maximum_returned_payloads != TOP_B
            or self.returned_payloads not in {0, TOP_B}
            or self.unique_rows_per_owner
            != self.returned_payloads * WINDOW_ROWS
            or type(self.flat_capacity_passed) is not bool
            or not self.flat_capacity_passed
        ):
            raise ValueError("R5 work receipt violated fixed capacity")
        return self


@dataclass(frozen=True)
class R5Selection:
    placement_id: str
    query_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    score_field_sha256: str
    mode: SelectionMode
    target_masked: bool
    target_span: tuple[int, int] | None
    target_receipt_sha256: str | None
    masked_payloads: int
    evidence: ScoreShapeEvidence
    active: bool
    budget: int
    selected_slot_indices: tuple[int, ...]
    selected_payload_digests: tuple[str, ...]
    selected_positions: tuple[tuple[int, ...], ...]
    selected_scores: tuple[float, ...]
    baseline_sha256: str
    score_shape_gate_sha256: str
    work: FlatWorkReceipt
    receipt_sha256: str

    def __post_init__(self) -> None:
        if self.target_span is not None:
            object.__setattr__(
                self,
                "target_span",
                tuple(int(value) for value in self.target_span),
            )
        object.__setattr__(self, "owner_layers", tuple(self.owner_layers))
        object.__setattr__(
            self, "selected_slot_indices", tuple(self.selected_slot_indices)
        )
        object.__setattr__(
            self,
            "selected_payload_digests",
            tuple(self.selected_payload_digests),
        )
        object.__setattr__(
            self,
            "selected_positions",
            tuple(tuple(row) for row in self.selected_positions),
        )
        object.__setattr__(
            self, "selected_scores", tuple(self.selected_scores)
        )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": SCHEMA_VERSION, **values}

    @property
    def selection_sha256(self) -> str:
        self.validate()
        return self.receipt_sha256

    def validate(self) -> R5Selection:
        if (
            self.placement_id not in PLACEMENT_IDS
            or not self.query_id
            or self.owner_layers != OWNER_LAYERS
        ):
            raise ValueError("R5 selection ids/owners drifted")
        for value, name in (
            (self.bank_signature, "bank signature"),
            (self.score_field_sha256, "score field hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.score_shape_gate_sha256, "score-shape gate hash"),
        ):
            _require_sha256(value, name)
        if self.mode not in {"score-shape", "stable-random"}:
            raise ValueError("unknown R5 selection mode")
        target = _target_span(self.target_span)
        if (
            type(self.target_masked) is not bool
            or self.target_masked != (target is not None)
        ):
            raise ValueError("R5 target-mask flag disagrees with target span")
        if target is None and self.target_receipt_sha256 is not None:
            raise ValueError("unmasked R5 selection carries target receipt")
        if target is not None:
            if self.target_receipt_sha256 is None:
                raise ValueError("masked R5 selection lacks target receipt")
            _require_sha256(self.target_receipt_sha256, "target receipt")
        self.evidence.validate()
        if (
            self.evidence.placement_id != self.placement_id
            or self.evidence.query_id != self.query_id
            or self.evidence.score_field_sha256
            != self.score_field_sha256
            or self.evidence.baseline_sha256 != self.baseline_sha256
            or self.evidence.gate_sha256 != self.score_shape_gate_sha256
            or type(self.active) is not bool
            or self.active != self.evidence.active
        ):
            raise ValueError("R5 selection crossed its score-shape evidence")
        expected = TOP_B if self.active else 0
        if type(self.budget) is not int or self.budget != expected:
            raise ValueError("R5 active flag and budget disagree")
        lengths = {
            len(self.selected_slot_indices),
            len(self.selected_payload_digests),
            len(self.selected_positions),
            len(self.selected_scores),
        }
        if lengths != {expected}:
            raise ValueError("R5 selected arrays do not match its budget")
        if (
            len(set(self.selected_slot_indices)) != expected
            or len({index // PAYLOADS_PER_CELL
                    for index in self.selected_slot_indices}) != expected
            or len(set(self.selected_payload_digests)) != expected
        ):
            raise ValueError("R5 selections must be distinct cells/payloads")
        for digest in self.selected_payload_digests:
            _require_sha256(digest, "selected digest")
        positions = {
            position
            for row in self.selected_positions
            for position in row
        }
        if any(
            len(row) != WINDOW_ROWS
            or tuple(sorted(set(row))) != row
            for row in self.selected_positions
        ) or len(positions) != expected * WINDOW_ROWS:
            raise ValueError("R5 selected positions overlap or are incomplete")
        if any(not math.isfinite(score) for score in self.selected_scores):
            raise ValueError("R5 selected scores must be finite")
        self.work.validate()
        if (
            self.work.returned_payloads != expected
            or self.work.unique_rows_per_owner != len(positions)
            or self.masked_payloads < 0
            or (not self.target_masked and self.masked_payloads != 0)
            or (not self.active and self.masked_payloads != 0)
        ):
            raise ValueError("R5 selection/work mask receipts disagree")
        second_reduction = self.active and (
            self.target_masked or self.mode == "stable-random"
        )
        if self.work.selection_cell_reductions != (
            CELL_SLOTS if second_reduction else 0
        ):
            raise ValueError("R5 selection-reduction receipt drifted")
        random_active = self.active and self.mode == "stable-random"
        if (
            self.work.random_payload_hashes
            != (ALLOCATED_PAYLOAD_SLOTS if random_active else 0)
            or self.work.random_cell_hashes
            != (CELL_SLOTS if random_active else 0)
        ):
            raise ValueError("R5 random work receipt drifted")
        target_checks = (
            self.work.eligible_payloads * WINDOW_ROWS
            if self.active and self.target_masked
            else 0
        )
        if self.work.target_position_checks != target_checks:
            raise ValueError("R5 target-check receipt drifted")
        if (
            _require_sha256(self.receipt_sha256, "selection receipt")
            != canonical_sha256(self._projection())
        ):
            raise ValueError("R5 selection self-hash mismatch")
        return self


def select_payloads(
    field: r4.R4ScoreField,
    baseline: r4.HubBaseline,
    gate: ScoreShapeGate,
    *,
    mode: SelectionMode = "score-shape",
    target_span: tuple[int, int] | None = None,
    target_receipt_sha256: str | None = None,
) -> R5Selection:
    """Return exactly zero or eight payloads under the frozen R5 OR gate."""

    if mode not in {"score-shape", "stable-random"}:
        raise ValueError("unknown R5 mode")
    target = _target_span(target_span)
    if target is None:
        if target_receipt_sha256 is not None:
            raise ValueError("unmasked R5 selection has a target receipt")
    elif target_receipt_sha256 is None:
        raise ValueError("masked R5 selection requires a target receipt")
    else:
        _require_sha256(target_receipt_sha256, "target receipt")
    _same_layout(field, baseline, gate)
    measured = _measure_score_shape(field, baseline, gate)
    evidence = measured.evidence
    residuals = measured.residuals
    unmasked = measured.winners

    selected: tuple[_Winner, ...] = ()
    selection_reductions = 0
    random_payload_hashes = 0
    random_cell_hashes = 0
    target_checks = 0
    masked_payloads = 0
    if evidence.active:
        if mode == "score-shape" and target is None:
            ranked = unmasked
        elif mode == "score-shape":
            selection_reductions = CELL_SLOTS
            ranked, target_checks, masked_payloads = _rank_shape(
                field, residuals, target=target
            )
        else:
            selection_reductions = CELL_SLOTS
            (
                ranked,
                target_checks,
                masked_payloads,
                random_payload_hashes,
                random_cell_hashes,
            ) = _rank_random(field, target=target)
        if len(ranked) < TOP_B:
            raise ValueError("R5 mask leaves fewer than eight live cells")
        selected = tuple(ranked[:TOP_B])

    selected_positions = tuple(row.slot.positions for row in selected)
    unique_positions = {
        position
        for positions in selected_positions
        for position in positions
    }
    budget = TOP_B if evidence.active else 0
    eligible = sum(slot.eligible for slot in field.slots)
    work = FlatWorkReceipt(
        allocated_slot_visits=measured.allocated_slot_visits,
        eligible_payloads=eligible,
        residual_subtractions=measured.residual_subtractions,
        cell_reductions=measured.cell_reductions,
        concentration_terms=8,
        correlation_terms=measured.correlation_terms,
        gate_comparisons=2,
        selection_cell_reductions=selection_reductions,
        random_payload_hashes=random_payload_hashes,
        random_cell_hashes=random_cell_hashes,
        target_position_checks=target_checks,
        maximum_returned_payloads=TOP_B,
        returned_payloads=len(selected),
        unique_rows_per_owner=len(unique_positions),
        flat_capacity_passed=(
            len(field.slots) == ALLOCATED_PAYLOAD_SLOTS
            and field.slot_visits == ALLOCATED_PAYLOAD_SLOTS
            and len(selected) in {0, TOP_B}
            and len(unique_positions) <= UNFOLD_ROW_CAP
        ),
    )
    values = {
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "bank_signature": field.bank_signature,
        "owner_layers": field.owner_layers,
        "score_field_sha256": field.score_sha256,
        "mode": mode,
        "target_masked": target is not None,
        "target_span": target,
        "target_receipt_sha256": target_receipt_sha256,
        "masked_payloads": masked_payloads,
        "evidence": evidence,
        "active": evidence.active,
        "budget": budget,
        "selected_slot_indices": tuple(
            row.slot.slot_index for row in selected
        ),
        "selected_payload_digests": tuple(row.digest for row in selected),
        "selected_positions": selected_positions,
        "selected_scores": tuple(row.score for row in selected),
        "baseline_sha256": baseline.baseline_sha256,
        "score_shape_gate_sha256": gate.receipt_sha256,
        "work": work,
    }
    return R5Selection(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": SCHEMA_VERSION, **_jsonable(values)}
        ),
    )


def make_state_receipt(
    selection: R5Selection,
    *,
    transaction_report: Any,
) -> r4.ExactStateReceipt:
    """Reuse R4's audited explicit-R3 transaction adapter with an R5 hash."""

    return r4.make_state_receipt(
        selection, transaction_report=transaction_report
    )


def make_abstention_receipt(
    selection: R5Selection,
    *,
    transaction_report: Any,
    fold_floor_output_hash: str,
    abstained_output_hash: str,
) -> r4.ExactAbstentionReceipt:
    """Reuse R4's audited zero-row adapter with an R5 selection hash."""

    return r4.make_abstention_receipt(
        selection,
        transaction_report=transaction_report,
        fold_floor_output_hash=fold_floor_output_hash,
        abstained_output_hash=abstained_output_hash,
    )


__all__ = [
    "ALLOCATED_PAYLOAD_SLOTS",
    "CELL_SLOTS",
    "CONCENTRATION_LAW",
    "CORRELATION_LAW",
    "FROZEN_THRESHOLDS",
    "FROZEN_THRESHOLD_TABLE_SHA256",
    "FlatWorkReceipt",
    "GATE_SCHEMA_VERSION",
    "OWNER_LAYERS",
    "PAYLOADS_PER_CELL",
    "PLACEMENT_IDS",
    "R5Selection",
    "SCHEMA_VERSION",
    "SELECTION_LAW",
    "ScoreShapeEvidence",
    "ScoreShapeGate",
    "TOP_B",
    "UNFOLD_ROW_CAP",
    "WINDOW_ROWS",
    "frozen_gate",
    "make_abstention_receipt",
    "make_state_receipt",
    "measure_score_shape",
    "select_payloads",
    "threshold_projection",
]
