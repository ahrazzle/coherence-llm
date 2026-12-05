"""Fixed-capacity retrieval and owner-consensus authorization for Fold R6.

The native semantic bank already measures one raw maximum cosine for each of
the three frozen owners and each of 128 allocated payload slots.  Earlier
public adapters collapsed those three values before persistence.  R6 keeps
them, fits owner-specific hub baselines on the frozen development partition,
always constructs an unconditional eight-payload proposal list, and only then
authorizes a bounded ``0..8`` selection.

This module is model-independent.  It consumes score records and emits payload
digests.  The existing strict semantic transaction remains responsible for K/V
mutation and restoration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import random
from typing import Any, Literal, Mapping, Sequence


SCHEMA_VERSION = "fold-retrieval-authorization-unfold-r6/v1"
BASELINE_SCHEMA = "fold-retrieval-authorization-unfold-r6/owner-baseline-v1"
THRESHOLD_SCHEMA = "fold-retrieval-authorization-unfold-r6/rank-thresholds-v1"
SELECTION_SCHEMA = "fold-retrieval-authorization-unfold-r6/selection-v1"

OWNER_LAYERS = (4, 9, 14)
WINDOW_ROWS = 32
CELL_SLOTS = 64
PAYLOADS_PER_CELL = 2
ALLOCATED_PAYLOAD_SLOTS = CELL_SLOTS * PAYLOADS_PER_CELL
TOP_B = 8
UNFOLD_ROW_CAP = TOP_B * WINDOW_ROWS
SEED = 890735

SelectionMode = Literal[
    "r6-primary-consensus-prefix-2of3",
    "r6-ablation-aggregate-prefix",
    "r6-ablation-owner-subset-2of3",
    "r6-ablation-owner-subset-3of3",
    "forced-retrieval-8",
    "r4-law-refit-max4",
    "r5-law-refit-or",
    "matched-random",
]


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            _jsonable(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _require_sha256(value: str, name: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 digest")
    try:
        decoded = bytes.fromhex(text)
    except ValueError as error:
        raise ValueError(f"{name} is not hexadecimal") from error
    if decoded.hex() != text:
        raise ValueError(f"{name} must be lowercase hexadecimal")
    return text


def _finite_float(value: Any, name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite canonical float")
    return value


@dataclass(frozen=True)
class R6SlotScore:
    slot_index: int
    cell_index: int
    payload_index: int
    payload_digest: str | None
    positions: tuple[int, ...]
    eligible: bool
    owner_raw_scores: tuple[float | None, ...]

    def descriptor(self) -> tuple[Any, ...]:
        return (
            self.slot_index,
            self.cell_index,
            self.payload_index,
            self.payload_digest,
            self.positions,
            self.eligible,
        )


@dataclass(frozen=True)
class R6ScoreField:
    placement_id: str
    query_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    slots: tuple[R6SlotScore, ...]
    slot_visits: int = ALLOCATED_PAYLOAD_SLOTS

    def __post_init__(self) -> None:
        object.__setattr__(self, "placement_id", str(self.placement_id))
        object.__setattr__(self, "query_id", str(self.query_id))
        object.__setattr__(self, "owner_layers", tuple(self.owner_layers))
        object.__setattr__(self, "slots", tuple(self.slots))
        self.validate()

    def validate(self) -> "R6ScoreField":
        if not self.placement_id or not self.query_id:
            raise ValueError("R6 placement and query ids must be non-empty")
        _require_sha256(self.bank_signature, "bank signature")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError(f"R6 owners must be exactly {OWNER_LAYERS}")
        if type(self.slot_visits) is not int or self.slot_visits != 128:
            raise ValueError("R6 requires exactly 128 slot visits")
        if len(self.slots) != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError("R6 requires exactly 128 slot records")

        live_cells: set[int] = set()
        digests: set[str] = set()
        for expected, slot in enumerate(self.slots):
            cell, payload = divmod(expected, PAYLOADS_PER_CELL)
            if (
                type(slot.slot_index) is not int
                or type(slot.cell_index) is not int
                or type(slot.payload_index) is not int
                or slot.slot_index != expected
                or slot.cell_index != cell
                or slot.payload_index != payload
            ):
                raise ValueError("R6 slots must use canonical cell-major order")
            if type(slot.eligible) is not bool:
                raise ValueError("R6 slot eligibility must be boolean")
            if len(slot.owner_raw_scores) != len(OWNER_LAYERS):
                raise ValueError("R6 slots require exactly three owner scores")
            if slot.eligible:
                if slot.payload_digest is None:
                    raise ValueError("eligible R6 slots require a digest")
                _require_sha256(slot.payload_digest, "payload digest")
                if slot.payload_digest in digests:
                    raise ValueError("eligible R6 payload digests must be unique")
                digests.add(slot.payload_digest)
                if (
                    len(slot.positions) != WINDOW_ROWS
                    or tuple(sorted(set(slot.positions))) != slot.positions
                    or any(type(position) is not int or position < 0
                           for position in slot.positions)
                ):
                    raise ValueError(
                        "eligible R6 payloads require 32 sorted unique positions"
                    )
                for score in slot.owner_raw_scores:
                    _finite_float(score, "owner raw score")
                live_cells.add(cell)
            elif (
                slot.payload_digest is not None
                or slot.positions
                or any(score is not None for score in slot.owner_raw_scores)
            ):
                raise ValueError("empty R6 slots require null scores and digest")
        if live_cells != set(range(CELL_SLOTS)):
            raise ValueError("every R6 cell requires a resident payload")
        return self

    @property
    def descriptor_sha256(self) -> str:
        return canonical_sha256([slot.descriptor() for slot in self.slots])

    @property
    def raw_score_sha256(self) -> str:
        return canonical_sha256(
            {
                "placement_id": self.placement_id,
                "query_id": self.query_id,
                "bank_signature": self.bank_signature,
                "owner_layers": self.owner_layers,
                "descriptor_sha256": self.descriptor_sha256,
                "owner_raw_scores": [
                    slot.owner_raw_scores for slot in self.slots
                ],
                "slot_visits": self.slot_visits,
            }
        )

    def owner_contrasts(self) -> tuple[tuple[float | None, ...], ...]:
        """Replay the contract's owner-wise population-z contrast."""

        columns: list[list[float | None]] = [
            [None] * ALLOCATED_PAYLOAD_SLOTS for _ in OWNER_LAYERS
        ]
        for owner_index, _ in enumerate(OWNER_LAYERS):
            values = [
                float(slot.owner_raw_scores[owner_index])
                for slot in self.slots
                if slot.eligible
            ]
            mean = math.fsum(values) / len(values)
            variance = math.fsum((value - mean) ** 2 for value in values) / len(
                values
            )
            denominator = max(math.sqrt(max(variance, 0.0)), 1e-6)
            for slot in self.slots:
                if slot.eligible:
                    columns[owner_index][slot.slot_index] = (
                        float(slot.owner_raw_scores[owner_index]) - mean
                    ) / denominator
        return tuple(
            tuple(columns[owner][slot] for owner in range(len(OWNER_LAYERS)))
            for slot in range(ALLOCATED_PAYLOAD_SLOTS)
        )

    @property
    def contrast_sha256(self) -> str:
        return canonical_sha256(self.owner_contrasts())


def from_runtime_score_field(
    *,
    placement_id: str,
    query_id: str,
    score_field: Any,
) -> R6ScoreField:
    """Retain all owner cosines from the public semantic runtime field."""

    slots: list[R6SlotScore] = []
    for slot_index, record in enumerate(score_field.slots):
        owner_scores = tuple(record.owner_scores)
        slots.append(
            R6SlotScore(
                slot_index=slot_index,
                cell_index=int(record.cell_slot),
                payload_index=int(record.payload_slot),
                payload_digest=(
                    None
                    if record.payload_digest is None
                    else str(record.payload_digest)
                ),
                positions=tuple(int(value) for value in record.positions),
                eligible=bool(record.eligible),
                owner_raw_scores=tuple(
                    None if value is None else float(value)
                    for value in owner_scores
                ),
            )
        )
    return R6ScoreField(
        placement_id=placement_id,
        query_id=query_id,
        bank_signature=str(score_field.bank_signature),
        owner_layers=tuple(int(owner) for owner in score_field.owner_layers),
        slots=tuple(slots),
        slot_visits=int(score_field.slot_visits),
    )


@dataclass(frozen=True)
class OwnerHubBaseline:
    placement_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    descriptor_sha256: str
    development_query_ids: tuple[str, ...]
    source_score_sha256: tuple[tuple[str, str, str], ...]
    slot_owner_means: tuple[tuple[float | None, ...], ...]
    baseline_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "owner_layers", tuple(self.owner_layers))
        object.__setattr__(
            self, "development_query_ids", tuple(self.development_query_ids)
        )
        object.__setattr__(self, "source_score_sha256", tuple(
            tuple(row) for row in self.source_score_sha256
        ))
        object.__setattr__(self, "slot_owner_means", tuple(
            tuple(row) for row in self.slot_owner_means
        ))
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("baseline_sha256")
        return {"schema_version": BASELINE_SCHEMA, **values}

    def validate(self) -> "OwnerHubBaseline":
        if not self.placement_id:
            raise ValueError("R6 baseline placement must be non-empty")
        _require_sha256(self.bank_signature, "bank signature")
        _require_sha256(self.descriptor_sha256, "descriptor hash")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError("R6 baseline owners drifted")
        if not self.development_query_ids or len(set(
            self.development_query_ids
        )) != len(self.development_query_ids):
            raise ValueError("R6 development query ids must be unique")
        if tuple(row[0] for row in self.source_score_sha256) != (
            self.development_query_ids
        ):
            raise ValueError("R6 baseline score receipts crossed query order")
        for _, raw_sha, contrast_sha in self.source_score_sha256:
            _require_sha256(raw_sha, "raw score receipt")
            _require_sha256(contrast_sha, "contrast receipt")
        if len(self.slot_owner_means) != 128:
            raise ValueError("R6 baseline requires 128 slot rows")
        for row in self.slot_owner_means:
            if len(row) != 3:
                raise ValueError("R6 baseline requires three owner means")
            for value in row:
                if value is not None:
                    _finite_float(value, "baseline owner mean")
        if canonical_sha256(self._projection()) != self.baseline_sha256:
            raise ValueError("R6 owner baseline self-hash mismatch")
        return self


def fit_owner_hub_baseline(
    fields: Sequence[R6ScoreField],
    *,
    development_query_ids: Sequence[str],
) -> OwnerHubBaseline:
    query_ids = tuple(str(value) for value in development_query_ids)
    by_id = {field.query_id: field for field in fields}
    if len(by_id) != len(fields) or set(by_id) != set(query_ids):
        raise ValueError("R6 baseline requires exactly the development queries")
    ordered = [by_id[query_id] for query_id in query_ids]
    first = ordered[0]
    for field in ordered:
        field.validate()
        if (
            field.placement_id != first.placement_id
            or field.bank_signature != first.bank_signature
            or field.descriptor_sha256 != first.descriptor_sha256
        ):
            raise ValueError("R6 baseline fields do not share one layout")
    contrasts = [field.owner_contrasts() for field in ordered]
    means: list[tuple[float | None, ...]] = []
    for slot_index, slot in enumerate(first.slots):
        if not slot.eligible:
            means.append((None, None, None))
            continue
        means.append(tuple(
            math.fsum(float(rows[slot_index][owner]) for rows in contrasts)
            / len(contrasts)
            for owner in range(3)
        ))
    values = {
        "placement_id": first.placement_id,
        "bank_signature": first.bank_signature,
        "owner_layers": OWNER_LAYERS,
        "descriptor_sha256": first.descriptor_sha256,
        "development_query_ids": query_ids,
        "source_score_sha256": tuple(
            (
                field.query_id,
                field.raw_score_sha256,
                field.contrast_sha256,
            )
            for field in ordered
        ),
        "slot_owner_means": tuple(means),
    }
    return OwnerHubBaseline(
        **values,
        baseline_sha256=canonical_sha256(
            {"schema_version": BASELINE_SCHEMA, **values}
        ),
    )


@dataclass(frozen=True)
class Proposal:
    rank: int
    slot_index: int
    cell_index: int
    payload_digest: str
    positions: tuple[int, ...]
    aggregate_residual: float
    owner_residuals: tuple[float, ...]


def _same_layout(field: R6ScoreField, baseline: OwnerHubBaseline) -> None:
    field.validate()
    baseline.validate()
    if (
        field.placement_id != baseline.placement_id
        or field.bank_signature != baseline.bank_signature
        or field.owner_layers != baseline.owner_layers
        or field.descriptor_sha256 != baseline.descriptor_sha256
    ):
        raise ValueError("R6 score field crossed its owner baseline")


def residual_rows(
    field: R6ScoreField,
    baseline: OwnerHubBaseline,
) -> tuple[tuple[float | None, ...], ...]:
    _same_layout(field, baseline)
    contrasts = field.owner_contrasts()
    rows: list[tuple[float | None, ...]] = []
    for slot, contrast, means in zip(
        field.slots,
        contrasts,
        baseline.slot_owner_means,
        strict=True,
    ):
        if not slot.eligible:
            rows.append((None, None, None))
            continue
        rows.append(tuple(
            float(contrast[owner]) - float(means[owner])
            for owner in range(3)
        ))
    return tuple(rows)


def proposal_list(
    field: R6ScoreField,
    baseline: OwnerHubBaseline,
) -> tuple[Proposal, ...]:
    residuals = residual_rows(field, baseline)
    candidates: list[tuple[float, str, R6SlotScore, tuple[float, ...]]] = []
    for cell_index in range(CELL_SLOTS):
        cell_rows = []
        for slot in field.slots[
            cell_index * PAYLOADS_PER_CELL:(cell_index + 1) * PAYLOADS_PER_CELL
        ]:
            if not slot.eligible:
                continue
            owner_values = tuple(
                float(value) for value in residuals[slot.slot_index]
            )
            aggregate = math.fsum(owner_values) / len(owner_values)
            cell_rows.append((
                aggregate,
                str(slot.payload_digest),
                slot,
                owner_values,
            ))
        if not cell_rows:
            raise ValueError("R6 proposal scan found an empty live cell")
        candidates.append(min(cell_rows, key=lambda row: (-row[0], row[1])))
    candidates.sort(key=lambda row: (-row[0], row[1]))
    return tuple(
        Proposal(
            rank=rank,
            slot_index=slot.slot_index,
            cell_index=slot.cell_index,
            payload_digest=digest,
            positions=slot.positions,
            aggregate_residual=float(aggregate),
            owner_residuals=owner_values,
        )
        for rank, (aggregate, digest, slot, owner_values) in enumerate(
            candidates[:TOP_B], start=1
        )
    )


def _aggregate_contrast_and_hub(
    field: R6ScoreField,
    baseline: OwnerHubBaseline,
) -> tuple[list[float], list[float]]:
    _same_layout(field, baseline)
    contrasts = field.owner_contrasts()
    scores: list[float] = []
    hubs: list[float] = []
    for slot, contrast, means in zip(
        field.slots, contrasts, baseline.slot_owner_means, strict=True
    ):
        if not slot.eligible:
            continue
        scores.append(math.fsum(float(value) for value in contrast) / 3)
        hubs.append(math.fsum(float(value) for value in means) / 3)
    return scores, hubs


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("R6 correlation vectors do not align")
    left_mean = math.fsum(left) / len(left)
    right_mean = math.fsum(right) / len(right)
    numerator = math.fsum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left, right, strict=True)
    )
    left_ss = math.fsum((value - left_mean) ** 2 for value in left)
    right_ss = math.fsum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_ss * right_ss)
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


@dataclass(frozen=True)
class RankThresholds:
    placement_id: str
    baseline_sha256: str
    neutral_manifest_sha256: str
    calibration_query_ids: tuple[str, ...]
    source_score_sha256: tuple[tuple[str, str, str], ...]
    aggregate_rank_max: tuple[float, ...]
    owner_rank_max: tuple[tuple[float, ...], ...]
    r4_max4_threshold: float
    r5_concentration_threshold: float
    r5_hub_correlation_threshold: float
    thresholds_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "calibration_query_ids", tuple(self.calibration_query_ids)
        )
        object.__setattr__(self, "source_score_sha256", tuple(
            tuple(row) for row in self.source_score_sha256
        ))
        object.__setattr__(self, "aggregate_rank_max", tuple(
            self.aggregate_rank_max
        ))
        object.__setattr__(self, "owner_rank_max", tuple(
            tuple(row) for row in self.owner_rank_max
        ))
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("thresholds_sha256")
        return {"schema_version": THRESHOLD_SCHEMA, **values}

    def validate(self) -> "RankThresholds":
        if not self.placement_id:
            raise ValueError("R6 thresholds require a placement")
        _require_sha256(self.baseline_sha256, "baseline hash")
        _require_sha256(self.neutral_manifest_sha256, "neutral manifest hash")
        if not self.calibration_query_ids or len(set(
            self.calibration_query_ids
        )) != len(self.calibration_query_ids):
            raise ValueError("R6 calibration control ids must be unique")
        if tuple(row[0] for row in self.source_score_sha256) != (
            self.calibration_query_ids
        ):
            raise ValueError("R6 threshold receipts crossed control order")
        for _, raw_sha, contrast_sha in self.source_score_sha256:
            _require_sha256(raw_sha, "raw score receipt")
            _require_sha256(contrast_sha, "contrast receipt")
        if len(self.aggregate_rank_max) != TOP_B:
            raise ValueError("R6 requires eight aggregate rank maxima")
        if len(self.owner_rank_max) != TOP_B or any(
            len(row) != 3 for row in self.owner_rank_max
        ):
            raise ValueError("R6 requires eight by three owner rank maxima")
        for value in (
            *self.aggregate_rank_max,
            *(item for row in self.owner_rank_max for item in row),
            self.r4_max4_threshold,
            self.r5_concentration_threshold,
            self.r5_hub_correlation_threshold,
        ):
            _finite_float(value, "R6 threshold")
        if canonical_sha256(self._projection()) != self.thresholds_sha256:
            raise ValueError("R6 threshold self-hash mismatch")
        return self


def fit_rank_thresholds(
    baseline: OwnerHubBaseline,
    neutral_fields: Sequence[R6ScoreField],
    *,
    calibration_query_ids: Sequence[str],
    neutral_manifest_sha256: str,
) -> RankThresholds:
    baseline.validate()
    query_ids = tuple(str(value) for value in calibration_query_ids)
    by_id = {field.query_id: field for field in neutral_fields}
    if len(by_id) != len(neutral_fields) or set(by_id) != set(query_ids):
        raise ValueError("R6 thresholds require exactly calibration controls")
    ordered = [by_id[query_id] for query_id in query_ids]
    proposal_rows = [proposal_list(field, baseline) for field in ordered]
    aggregate_max = tuple(
        max(rows[rank].aggregate_residual for rows in proposal_rows)
        for rank in range(TOP_B)
    )
    owner_max = tuple(
        tuple(
            max(rows[rank].owner_residuals[owner] for rows in proposal_rows)
            for owner in range(3)
        )
        for rank in range(TOP_B)
    )
    r4_evidence = [
        math.fsum(row.aggregate_residual for row in rows[:4]) / 4
        for rows in proposal_rows
    ]
    concentrations = [
        math.fsum(row.aggregate_residual for row in rows[:4]) / 4
        - math.fsum(row.aggregate_residual for row in rows[:8]) / 8
        for rows in proposal_rows
    ]
    correlations = []
    for field in ordered:
        scores, hubs = _aggregate_contrast_and_hub(field, baseline)
        correlations.append(_pearson(scores, hubs))
    values = {
        "placement_id": baseline.placement_id,
        "baseline_sha256": baseline.baseline_sha256,
        "neutral_manifest_sha256": _require_sha256(
            neutral_manifest_sha256, "neutral manifest hash"
        ),
        "calibration_query_ids": query_ids,
        "source_score_sha256": tuple(
            (
                field.query_id,
                field.raw_score_sha256,
                field.contrast_sha256,
            )
            for field in ordered
        ),
        "aggregate_rank_max": aggregate_max,
        "owner_rank_max": owner_max,
        "r4_max4_threshold": max(r4_evidence),
        "r5_concentration_threshold": max(concentrations),
        "r5_hub_correlation_threshold": max(correlations),
    }
    return RankThresholds(
        **values,
        thresholds_sha256=canonical_sha256(
            {"schema_version": THRESHOLD_SCHEMA, **values}
        ),
    )


@dataclass(frozen=True)
class FlatWorkReceipt:
    allocated_slot_visits: int
    owner_score_values: int
    owner_contrast_values: int
    owner_residual_values: int
    cell_reductions: int
    proposal_count: int
    aggregate_gate_comparisons: int
    owner_gate_comparisons: int
    maximum_returned_payloads: int
    returned_payloads: int
    unique_rows_per_owner: int
    flat_capacity_passed: bool


@dataclass(frozen=True)
class R6Selection:
    placement_id: str
    query_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    raw_score_sha256: str
    contrast_sha256: str
    baseline_sha256: str
    thresholds_sha256: str
    mode: SelectionMode
    proposal_sha256: str
    proposal_slot_indices: tuple[int, ...]
    proposal_payload_digests: tuple[str, ...]
    aggregate_passed: tuple[bool, ...]
    owner_pass_counts: tuple[int, ...]
    selected_slot_indices: tuple[int, ...]
    selected_payload_digests: tuple[str, ...]
    selected_positions: tuple[tuple[int, ...], ...]
    selected_scores: tuple[float, ...]
    budget: int
    active: bool
    work: FlatWorkReceipt
    receipt_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "owner_layers", "proposal_slot_indices",
            "proposal_payload_digests", "aggregate_passed",
            "owner_pass_counts", "selected_slot_indices",
            "selected_payload_digests", "selected_positions",
            "selected_scores",
        ):
            value = getattr(self, name)
            object.__setattr__(
                self,
                name,
                tuple(tuple(row) if isinstance(row, list) else row for row in value),
            )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": SELECTION_SCHEMA, **values}

    def validate(self) -> "R6Selection":
        if not self.placement_id or not self.query_id:
            raise ValueError("R6 selection ids must be non-empty")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError("R6 selection owners drifted")
        for value, name in (
            (self.bank_signature, "bank signature"),
            (self.raw_score_sha256, "raw score hash"),
            (self.contrast_sha256, "contrast hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.thresholds_sha256, "threshold hash"),
            (self.proposal_sha256, "proposal hash"),
        ):
            _require_sha256(value, name)
        if self.mode not in SelectionMode.__args__:
            raise ValueError("unknown R6 selection mode")
        if (
            len(self.proposal_slot_indices) != TOP_B
            or len(self.proposal_payload_digests) != TOP_B
            or len(self.aggregate_passed) != TOP_B
            or len(self.owner_pass_counts) != TOP_B
        ):
            raise ValueError("R6 selection requires eight proposal receipts")
        if any(type(value) is not bool for value in self.aggregate_passed):
            raise ValueError("R6 aggregate flags must be booleans")
        if any(type(value) is not int or value not in range(4)
               for value in self.owner_pass_counts):
            raise ValueError("R6 owner pass counts must be in 0..3")
        if type(self.budget) is not int or self.budget not in range(9):
            raise ValueError("R6 budget must be in 0..8")
        lengths = {
            len(self.selected_slot_indices),
            len(self.selected_payload_digests),
            len(self.selected_positions),
            len(self.selected_scores),
        }
        if lengths != {self.budget}:
            raise ValueError("R6 selected arrays do not match budget")
        if type(self.active) is not bool or self.active != (self.budget > 0):
            raise ValueError("R6 active flag disagrees with budget")
        if (
            len(set(self.selected_slot_indices)) != self.budget
            or len({value // 2 for value in self.selected_slot_indices})
            != self.budget
            or len(set(self.selected_payload_digests)) != self.budget
        ):
            raise ValueError("R6 selected payloads must occupy distinct cells")
        if (
            self.work.allocated_slot_visits != 128
            or self.work.owner_score_values != 384
            or self.work.owner_contrast_values != 384
            or self.work.owner_residual_values != 384
            or self.work.cell_reductions != 64
            or self.work.proposal_count != 8
            or self.work.maximum_returned_payloads != 8
            or self.work.returned_payloads != self.budget
            or self.work.unique_rows_per_owner != self.budget * 32
            or self.work.flat_capacity_passed is not True
        ):
            raise ValueError("R6 selection violated fixed work capacity")
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R6 selection self-hash mismatch")
        return self


def _selection_from_indices(
    field: R6ScoreField,
    baseline: OwnerHubBaseline,
    thresholds: RankThresholds,
    *,
    mode: SelectionMode,
    proposals: Sequence[Proposal],
    selected_indices: Sequence[int],
    aggregate_passed: Sequence[bool],
    owner_pass_counts: Sequence[int],
) -> R6Selection:
    if (
        len(proposals) != TOP_B
        or tuple(row.rank for row in proposals) != tuple(range(1, TOP_B + 1))
        or len({row.cell_index for row in proposals}) != TOP_B
    ):
        raise ValueError("R6 selection proposals must be canonical ranks 1..8")
    selected = [proposals[index] for index in selected_indices]
    proposal_projection = [asdict(row) for row in proposals]
    values = {
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "bank_signature": field.bank_signature,
        "owner_layers": OWNER_LAYERS,
        "raw_score_sha256": field.raw_score_sha256,
        "contrast_sha256": field.contrast_sha256,
        "baseline_sha256": baseline.baseline_sha256,
        "thresholds_sha256": thresholds.thresholds_sha256,
        "mode": mode,
        "proposal_sha256": canonical_sha256(proposal_projection),
        "proposal_slot_indices": tuple(row.slot_index for row in proposals),
        "proposal_payload_digests": tuple(
            row.payload_digest for row in proposals
        ),
        "aggregate_passed": tuple(bool(value) for value in aggregate_passed),
        "owner_pass_counts": tuple(int(value) for value in owner_pass_counts),
        "selected_slot_indices": tuple(row.slot_index for row in selected),
        "selected_payload_digests": tuple(
            row.payload_digest for row in selected
        ),
        "selected_positions": tuple(row.positions for row in selected),
        "selected_scores": tuple(row.aggregate_residual for row in selected),
        "budget": len(selected),
        "active": bool(selected),
        "work": FlatWorkReceipt(
            allocated_slot_visits=128,
            owner_score_values=384,
            owner_contrast_values=384,
            owner_residual_values=384,
            cell_reductions=64,
            proposal_count=8,
            aggregate_gate_comparisons=8,
            owner_gate_comparisons=24,
            maximum_returned_payloads=8,
            returned_payloads=len(selected),
            unique_rows_per_owner=len(selected) * 32,
            flat_capacity_passed=True,
        ),
    }
    return R6Selection(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": SELECTION_SCHEMA, **values}
        ),
    )


def select_payloads(
    field: R6ScoreField,
    baseline: OwnerHubBaseline,
    thresholds: RankThresholds,
    *,
    mode: SelectionMode = "r6-primary-consensus-prefix-2of3",
    matched_budget: int | None = None,
) -> R6Selection:
    _same_layout(field, baseline)
    thresholds.validate()
    if (
        thresholds.placement_id != field.placement_id
        or thresholds.baseline_sha256 != baseline.baseline_sha256
    ):
        raise ValueError("R6 thresholds crossed field/baseline")
    proposals = proposal_list(field, baseline)
    aggregate_flags = tuple(
        row.aggregate_residual > thresholds.aggregate_rank_max[index]
        for index, row in enumerate(proposals)
    )
    owner_counts = tuple(
        sum(
            value > thresholds.owner_rank_max[index][owner]
            for owner, value in enumerate(row.owner_residuals)
        )
        for index, row in enumerate(proposals)
    )

    indices: list[int]
    if mode == "r6-primary-consensus-prefix-2of3":
        indices = []
        for index in range(TOP_B):
            if not aggregate_flags[index] or owner_counts[index] < 2:
                break
            indices.append(index)
    elif mode == "r6-ablation-aggregate-prefix":
        indices = []
        for index in range(TOP_B):
            if not aggregate_flags[index]:
                break
            indices.append(index)
    elif mode == "r6-ablation-owner-subset-2of3":
        indices = [index for index, count in enumerate(owner_counts) if count >= 2]
    elif mode == "r6-ablation-owner-subset-3of3":
        indices = [index for index, count in enumerate(owner_counts) if count == 3]
    elif mode == "forced-retrieval-8":
        indices = list(range(TOP_B))
    elif mode == "r4-law-refit-max4":
        evidence = math.fsum(
            row.aggregate_residual for row in proposals[:4]
        ) / 4
        indices = list(range(TOP_B)) if (
            evidence > thresholds.r4_max4_threshold
        ) else []
    elif mode == "r5-law-refit-or":
        concentration = (
            math.fsum(row.aggregate_residual for row in proposals[:4]) / 4
            - math.fsum(row.aggregate_residual for row in proposals[:8]) / 8
        )
        scores, hubs = _aggregate_contrast_and_hub(field, baseline)
        correlation = _pearson(scores, hubs)
        indices = list(range(TOP_B)) if (
            concentration > thresholds.r5_concentration_threshold
            or correlation > thresholds.r5_hub_correlation_threshold
        ) else []
    elif mode == "matched-random":
        if type(matched_budget) is not int or matched_budget not in range(9):
            raise ValueError("matched random requires an exact budget in 0..8")
        random_proposals = _matched_random_proposals(
            field, baseline, matched_budget
        )
        combined = random_proposals + tuple(
            row for row in proposal_list(field, baseline)
            if row.cell_index not in {item.cell_index for item in random_proposals}
        )[:TOP_B - len(random_proposals)]
        proposals = tuple(
            replace(row, rank=index)
            for index, row in enumerate(combined, start=1)
        )
        indices = list(range(matched_budget))
        # Diagnostics in the receipt must describe the reordered random rows,
        # never the score-ranked proposals they replaced.
        aggregate_flags = tuple(
            row.aggregate_residual > thresholds.aggregate_rank_max[index]
            for index, row in enumerate(proposals)
        )
        owner_counts = tuple(
            sum(
                value > thresholds.owner_rank_max[index][owner]
                for owner, value in enumerate(row.owner_residuals)
            )
            for index, row in enumerate(proposals)
        )
    else:
        raise ValueError(f"unknown R6 selection mode: {mode}")

    return _selection_from_indices(
        field,
        baseline,
        thresholds,
        mode=mode,
        proposals=proposals,
        selected_indices=indices,
        aggregate_passed=aggregate_flags,
        owner_pass_counts=owner_counts,
    )


def _matched_random_proposals(
    field: R6ScoreField,
    baseline: OwnerHubBaseline,
    budget: int,
) -> tuple[Proposal, ...]:
    residuals = residual_rows(field, baseline)
    namespace = {
        "seed": SEED,
        "placement_id": field.placement_id,
        "query_id": field.query_id,
    }
    rows: list[tuple[str, int, R6SlotScore]] = []
    for cell in range(CELL_SLOTS):
        eligible = [
            slot for slot in field.slots[cell * 2:(cell + 1) * 2]
            if slot.eligible
        ]
        chosen = min(
            eligible,
            key=lambda slot: canonical_sha256(
                {**namespace, "kind": "payload", "digest": slot.payload_digest}
            ),
        )
        cell_key = canonical_sha256(
            {**namespace, "kind": "cell", "cell": cell}
        )
        rows.append((cell_key, cell, chosen))
    rows.sort(key=lambda row: (row[0], row[1]))
    return tuple(
        Proposal(
            rank=rank,
            slot_index=slot.slot_index,
            cell_index=slot.cell_index,
            payload_digest=str(slot.payload_digest),
            positions=slot.positions,
            aggregate_residual=math.fsum(
                float(value) for value in residuals[slot.slot_index]
            ) / 3,
            owner_residuals=tuple(
                float(value) for value in residuals[slot.slot_index]
            ),
        )
        for rank, (_, _, slot) in enumerate(rows[:budget], start=1)
    )


def make_transaction_receipt(
    selection: R6Selection,
    *,
    transaction_report: Any,
    fold_floor_output_sha256: str | None = None,
    selected_output_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind an R6 digest selection to the strict semantic transaction."""

    selection.validate()
    selected_digests = tuple(transaction_report.selected_payload_digests)
    selected_positions = tuple(
        tuple(row) for row in transaction_report.selected_positions
    )
    if (
        selected_digests != selection.selected_payload_digests
        or selected_positions != selection.selected_positions
        or int(transaction_report.returned_payloads) != selection.budget
        or int(transaction_report.unique_rows_per_owner)
        != selection.budget * WINDOW_ROWS
        or transaction_report.state_restored is not True
        or transaction_report.pre_state_hash
        != transaction_report.post_refold_state_hash
    ):
        raise ValueError("R6 strict transaction crossed its selection")
    if selection.budget == 0:
        _require_sha256(str(fold_floor_output_sha256), "Fold floor output")
        _require_sha256(str(selected_output_sha256), "selected output")
        if fold_floor_output_sha256 != selected_output_sha256:
            raise ValueError("R6 budget-zero output differs from Fold floor")
    projection = {
        "schema_version": "fold-retrieval-authorization-unfold-r6/transaction-v1",
        "selection_sha256": selection.receipt_sha256,
        "budget": selection.budget,
        "selected_payload_digests": selection.selected_payload_digests,
        "selected_positions": selection.selected_positions,
        "unique_rows_per_owner": selection.budget * WINDOW_ROWS,
        "pre_state_hash": transaction_report.pre_state_hash,
        "post_refold_state_hash": transaction_report.post_refold_state_hash,
        "state_restored": True,
        "fold_floor_output_sha256": fold_floor_output_sha256,
        "selected_output_sha256": selected_output_sha256,
    }
    return {
        "projection": projection,
        "sha256": canonical_sha256(projection),
    }
