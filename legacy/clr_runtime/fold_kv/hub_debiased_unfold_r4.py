"""Fixed-capacity hub-debiased semantic selection for Fold R4.

R3 established broad-semantic ranking enrichment, but its within-query
standardisation always produces winners: it has no representation of "there
is no supported memory here."  This model-independent R4 component adds two
operations without changing Fold's resident-history bound:

* subtract a fixed, per-slot hub baseline learned from the exact 16-query
  development split that produced the R4 hub diagnostic;
* use a separately frozen neutral-calibration maximum to choose exactly zero
  or eight payloads.

The module only selects resident payload digests.  Existing Fold transaction
code remains responsible for native K/V mutation.  ``make_state_receipt``
strictly verifies the resulting full-state receipt and binds it to the R4
selection.

No outcome label or answer text enters the selector.  Sixteen of the 47 R3
evaluation questions fit the hub baseline; the other 31 produced the
development diagnostic.  All 47 questions and all eight R3 neutral controls
remain development-only and cannot produce an R4 scientific verdict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Literal, Mapping, Sequence


SCHEMA_VERSION = "fold-hub-debiased-unfold-r4/v1"
RANDOM_LAW = "r4-hierarchical-cell-random-v1"
RANDOM_SEED = 890732

OWNER_LAYERS = (4, 9, 14)
WINDOW_ROWS = 32
CELL_SLOTS = 64
PAYLOADS_PER_CELL = 2
ALLOCATED_PAYLOAD_SLOTS = CELL_SLOTS * PAYLOADS_PER_CELL
TOP_B = 8
EVIDENCE_TOP_M = 4
UNFOLD_ROW_CAP = TOP_B * WINDOW_ROWS

# These are the exact first 16 R3 development-evaluation ids under the frozen
# R3 stable-hash law.  They are the queries that produced the 16/31
# hub-debiasing diagnostic; all 47 R3 evaluation queries are development-only
# for R4.
HUB_CALIBRATION_QUERY_IDS = (
    "meiji",
    "mpemba",
    "riemann",
    "hubble",
    "cantor",
    "crispr",
    "penicillin",
    "cambrian",
    "dyson",
    "antikythera",
    "doppler",
    "ligo",
    "navier",
    "krebs",
    "pangaea",
    "landauer",
)
NEUTRAL_CALIBRATION_IDS = tuple(
    f"r4-neutral-cal-{index:03d}" for index in range(1, 33)
)
NEUTRAL_HELDOUT_IDS = tuple(
    f"r4-neutral-hold-{index:03d}" for index in range(1, 33)
)
NEUTRAL_MANIFEST_CANONICAL_SHA256 = (
    "74e6dfc58f1b5bcf0ee2167a7bfdd20fec5088942cabd7cfd030136b1b0a5cd3"
)
R3_DEVELOPMENT_NEUTRAL_IDS = (
    "neutral-ledger",
    "neutral-schedule",
    "neutral-envelope",
    "neutral-lamp",
    "neutral-key",
    "neutral-paper",
    "neutral-clock",
    "neutral-window",
)
R3_DEVELOPMENT_EVALUATION_QUERY_COUNT = 47

SelectionMode = Literal["hub-debiased", "stable-random"]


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
    """Return the newline-terminated canonical bytes used by every receipt."""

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


def _stable_digest(value: Any) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            {
                "law": RANDOM_LAW,
                "seed": RANDOM_SEED,
                "value": value,
            }
        )
    ).hexdigest()


def _require_sha256(value: str, name: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 digest")
    try:
        bytes.fromhex(text)
    except ValueError as error:
        raise ValueError(f"{name} is not hexadecimal") from error
    return text.lower()


def _require_target_span(
    target_span: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if target_span is None:
        return None
    if len(target_span) != 2:
        raise ValueError("target span must contain exactly (lo, hi)")
    lo, hi = (int(target_span[0]), int(target_span[1]))
    if lo < 0 or hi <= lo:
        raise ValueError("target span must satisfy 0 <= lo < hi")
    return lo, hi


@dataclass(frozen=True)
class R4SlotScore:
    """One allocated resident slot and its frozen R3 contrast score."""

    slot_index: int
    cell_index: int
    payload_index: int
    payload_digest: str | None
    positions: tuple[int, ...]
    eligible: bool
    native_query_contrast: float | None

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
class R4ScoreField:
    """A complete, fixed-shape score field for one bank and one query."""

    placement_id: str
    query_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    slots: tuple[R4SlotScore, ...]
    slot_visits: int = ALLOCATED_PAYLOAD_SLOTS

    def __post_init__(self) -> None:
        object.__setattr__(self, "placement_id", str(self.placement_id))
        object.__setattr__(self, "query_id", str(self.query_id))
        object.__setattr__(
            self,
            "bank_signature",
            _require_sha256(self.bank_signature, "bank signature"),
        )
        object.__setattr__(
            self,
            "owner_layers",
            tuple(int(owner) for owner in self.owner_layers),
        )
        object.__setattr__(self, "slots", tuple(self.slots))
        self.validate()

    def validate(self) -> R4ScoreField:
        """Revalidate a possibly deserialised or adversarial score artifact."""

        if not self.placement_id or not self.query_id:
            raise ValueError("placement and query ids must be non-empty")
        _require_sha256(self.bank_signature, "bank signature")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError(f"R4 owner layers must be exactly {OWNER_LAYERS}")
        if int(self.slot_visits) != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError(
                f"R4 requires exactly {ALLOCATED_PAYLOAD_SLOTS} slot visits"
            )
        if len(self.slots) != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError(
                f"R4 requires exactly {ALLOCATED_PAYLOAD_SLOTS} slot records"
            )

        eligible_cells: set[int] = set()
        digests: set[str] = set()
        for expected_index, slot in enumerate(self.slots):
            if (
                type(slot.slot_index) is not int
                or type(slot.cell_index) is not int
                or type(slot.payload_index) is not int
            ):
                raise ValueError("slot and cell indices must be canonical ints")
            if type(slot.eligible) is not bool:
                raise ValueError("slot eligibility must be boolean")
            expected_cell, expected_payload = divmod(
                expected_index, PAYLOADS_PER_CELL
            )
            if (
                int(slot.slot_index) != expected_index
                or int(slot.cell_index) != expected_cell
                or int(slot.payload_index) != expected_payload
            ):
                raise ValueError(
                    "slot records must use canonical cell-major 128-slot order"
                )
            if any(type(position) is not int for position in slot.positions):
                raise ValueError("slot positions must already be canonical ints")
            positions = tuple(slot.positions)
            if any(position < 0 for position in positions):
                raise ValueError("slot positions cannot be negative")
            if slot.eligible:
                if not slot.payload_digest:
                    raise ValueError("eligible slots require a payload digest")
                if type(slot.payload_digest) is not str:
                    raise ValueError("payload digest must be a string")
                if (
                    _require_sha256(slot.payload_digest, "payload digest")
                    != slot.payload_digest
                ):
                    raise ValueError("payload digest must be lowercase hexadecimal")
                if slot.payload_digest in digests:
                    raise ValueError("eligible payload digests must be unique")
                digests.add(slot.payload_digest)
                if len(positions) != WINDOW_ROWS:
                    raise ValueError(
                        f"eligible payloads require exactly {WINDOW_ROWS} rows"
                    )
                if tuple(sorted(set(positions))) != positions:
                    raise ValueError(
                        "eligible payload positions must be sorted and unique"
                    )
                score = slot.native_query_contrast
                if score is None or not math.isfinite(float(score)):
                    raise ValueError("eligible slots require a finite score")
                eligible_cells.add(expected_cell)
            elif (
                slot.payload_digest is not None
                or positions
                or slot.native_query_contrast is not None
            ):
                raise ValueError(
                    "empty slots require null digest/score and no positions"
                )
        if eligible_cells != set(range(CELL_SLOTS)):
            raise ValueError("every one of the 64 cells needs a resident payload")
        return self

    @property
    def descriptor_sha256(self) -> str:
        self.validate()
        return canonical_sha256([slot.descriptor() for slot in self.slots])

    @property
    def score_sha256(self) -> str:
        self.validate()
        return canonical_sha256(
            {
                "bank_signature": self.bank_signature,
                "descriptor_sha256": self.descriptor_sha256,
                "owner_layers": self.owner_layers,
                "placement_id": self.placement_id,
                "query_id": self.query_id,
                "scores": [
                    slot.native_query_contrast for slot in self.slots
                ],
                "slot_visits": self.slot_visits,
            }
        )


def from_runtime_score_field(
    *,
    placement_id: str,
    query_id: str,
    score_field: Any,
) -> R4ScoreField:
    """Adapt the public R3 ``SemanticScoreField`` without importing Torch."""

    slots = []
    for slot_index, record in enumerate(score_field.slots):
        slots.append(
            R4SlotScore(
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
                native_query_contrast=(
                    None
                    if record.native_query_contrast is None
                    else float(record.native_query_contrast)
                ),
            )
        )
    return R4ScoreField(
        placement_id=placement_id,
        query_id=query_id,
        bank_signature=str(score_field.bank_signature),
        owner_layers=tuple(int(owner) for owner in score_field.owner_layers),
        slots=tuple(slots),
        slot_visits=int(score_field.slot_visits),
    )


@dataclass(frozen=True)
class HubBaseline:
    """Per-slot query-independent affinity from the frozen development split."""

    placement_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    descriptor_sha256: str
    calibration_query_ids: tuple[str, ...]
    calibration_score_receipts: tuple[tuple[str, str], ...]
    calibration_score_sha256: str
    slot_means: tuple[float | None, ...]
    baseline_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "placement_id", str(self.placement_id))
        object.__setattr__(
            self,
            "bank_signature",
            _require_sha256(self.bank_signature, "bank signature"),
        )
        object.__setattr__(
            self,
            "owner_layers",
            tuple(int(owner) for owner in self.owner_layers),
        )
        object.__setattr__(
            self,
            "descriptor_sha256",
            _require_sha256(self.descriptor_sha256, "descriptor hash"),
        )
        object.__setattr__(
            self,
            "calibration_query_ids",
            tuple(str(query_id) for query_id in self.calibration_query_ids),
        )
        object.__setattr__(
            self,
            "calibration_score_receipts",
            tuple(
                (str(query_id), str(score_sha))
                for query_id, score_sha in self.calibration_score_receipts
            ),
        )
        object.__setattr__(self, "slot_means", tuple(self.slot_means))
        self.validate()

    def _projection(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "placement_id": self.placement_id,
            "bank_signature": self.bank_signature,
            "owner_layers": self.owner_layers,
            "descriptor_sha256": self.descriptor_sha256,
            "calibration_query_ids": self.calibration_query_ids,
            "calibration_score_receipts": self.calibration_score_receipts,
            "calibration_score_sha256": self.calibration_score_sha256,
            "slot_means": self.slot_means,
        }

    def validate(self) -> HubBaseline:
        """Fail closed if any stored source receipt or derived value changed."""

        if not self.placement_id:
            raise ValueError("hub baseline placement id must be non-empty")
        _require_sha256(self.bank_signature, "bank signature")
        _require_sha256(self.descriptor_sha256, "descriptor hash")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError(f"hub owner layers must be exactly {OWNER_LAYERS}")
        if self.calibration_query_ids != HUB_CALIBRATION_QUERY_IDS:
            raise ValueError("hub baseline calibration ids changed")
        if len(self.calibration_score_receipts) != len(
            HUB_CALIBRATION_QUERY_IDS
        ):
            raise ValueError("hub baseline requires 16 score receipts")
        receipt_ids = tuple(
            query_id for query_id, _ in self.calibration_score_receipts
        )
        if receipt_ids != HUB_CALIBRATION_QUERY_IDS:
            raise ValueError("hub score receipts are not in frozen query order")
        for _, score_sha in self.calibration_score_receipts:
            _require_sha256(score_sha, "calibration score hash")
        expected_score_sha = canonical_sha256(
            self.calibration_score_receipts
        )
        if (
            _require_sha256(
                self.calibration_score_sha256,
                "calibration score aggregate hash",
            )
            != expected_score_sha
        ):
            raise ValueError("hub calibration score aggregate hash mismatch")
        if len(self.slot_means) != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError("hub baseline requires exactly 128 slot means")
        finite_means = 0
        for mean in self.slot_means:
            if mean is None:
                continue
            if not math.isfinite(float(mean)):
                raise ValueError("hub baseline means must be finite")
            finite_means += 1
        if finite_means < CELL_SLOTS:
            raise ValueError("hub baseline has fewer than 64 resident means")
        expected_baseline_sha = canonical_sha256(self._projection())
        if (
            _require_sha256(self.baseline_sha256, "hub baseline hash")
            != expected_baseline_sha
        ):
            raise ValueError("hub baseline self-hash mismatch")
        return self


def _same_layout(field: R4ScoreField, baseline: HubBaseline) -> None:
    field.validate()
    baseline.validate()
    if field.placement_id != baseline.placement_id:
        raise ValueError("score field belongs to another placement")
    if field.bank_signature != baseline.bank_signature:
        raise ValueError("score field belongs to another bank")
    if field.owner_layers != baseline.owner_layers:
        raise ValueError("score field belongs to another owner layout")
    if field.descriptor_sha256 != baseline.descriptor_sha256:
        raise ValueError("score-field slot descriptors changed after calibration")


def fit_hub_baseline(
    calibration_fields: Sequence[R4ScoreField],
) -> HubBaseline:
    """Fit the exact evidenced 16-query hub mean without outcome labels."""

    for field in calibration_fields:
        field.validate()
    fields_by_id = {field.query_id: field for field in calibration_fields}
    if len(fields_by_id) != len(calibration_fields):
        raise ValueError("hub calibration query ids must be unique")
    if set(fields_by_id) != set(HUB_CALIBRATION_QUERY_IDS):
        raise ValueError(
            "hub baseline requires exactly the 16 frozen development ids"
        )
    ordered = tuple(fields_by_id[query_id] for query_id in HUB_CALIBRATION_QUERY_IDS)
    reference = ordered[0]
    for field in ordered[1:]:
        if (
            field.placement_id != reference.placement_id
            or field.bank_signature != reference.bank_signature
            or field.owner_layers != reference.owner_layers
            or field.descriptor_sha256 != reference.descriptor_sha256
        ):
            raise ValueError("hub calibration fields do not share one bank layout")

    means: list[float | None] = []
    for slot_index, reference_slot in enumerate(reference.slots):
        if not reference_slot.eligible:
            means.append(None)
            continue
        values = [
            float(field.slots[slot_index].native_query_contrast)
            for field in ordered
        ]
        means.append(math.fsum(values) / len(values))

    calibration_score_receipts = tuple(
        (field.query_id, field.score_sha256) for field in ordered
    )
    calibration_score_sha256 = canonical_sha256(
        calibration_score_receipts
    )
    values = {
        "placement_id": reference.placement_id,
        "bank_signature": reference.bank_signature,
        "owner_layers": reference.owner_layers,
        "descriptor_sha256": reference.descriptor_sha256,
        "calibration_query_ids": HUB_CALIBRATION_QUERY_IDS,
        "calibration_score_receipts": calibration_score_receipts,
        "calibration_score_sha256": calibration_score_sha256,
        "slot_means": tuple(means),
    }
    projection = {
        "schema_version": SCHEMA_VERSION,
        **values,
    }
    return HubBaseline(
        **values,
        baseline_sha256=canonical_sha256(projection),
    )


@dataclass(frozen=True)
class _Winner:
    score: float
    digest: str
    slot: R4SlotScore


def _residuals(
    field: R4ScoreField,
    baseline: HubBaseline,
) -> tuple[float, ...]:
    _same_layout(field, baseline)
    residuals: list[float] = []
    for slot, mean in zip(field.slots, baseline.slot_means):
        # Empty slots deliberately execute the same subtraction.  Eligibility
        # is a separate mask, so the receipt remains exactly 128 subtractions.
        score_value = (
            0.0
            if slot.native_query_contrast is None
            else float(slot.native_query_contrast)
        )
        mean_value = 0.0 if mean is None else float(mean)
        residuals.append(score_value - mean_value)
    return tuple(residuals)


def _overlaps_target(
    slot: R4SlotScore,
    target_span: tuple[int, int] | None,
) -> tuple[bool, int]:
    if target_span is None:
        return False, 0
    lo, hi = target_span
    overlap = False
    checks = 0
    # Deliberately do not short-circuit.  The work receipt counts actual
    # comparisons, and target location must not change the amount of work
    # performed for a given fixed resident layout.
    for position in slot.positions:
        checks += 1
        if lo <= position < hi:
            overlap = True
    return overlap, checks


def _rank_hub(
    field: R4ScoreField,
    residuals: Sequence[float],
    *,
    target_span: tuple[int, int] | None,
) -> tuple[tuple[_Winner, ...], int, int]:
    winners: list[_Winner] = []
    target_checks = 0
    masked_payloads = 0
    for cell_index in range(CELL_SLOTS):
        start = cell_index * PAYLOADS_PER_CELL
        candidates = []
        for slot_index in range(start, start + PAYLOADS_PER_CELL):
            slot = field.slots[slot_index]
            if not slot.eligible:
                continue
            overlaps, checks = _overlaps_target(slot, target_span)
            target_checks += checks
            if overlaps:
                masked_payloads += 1
                continue
            candidates.append(
                _Winner(
                    score=float(residuals[slot_index]),
                    digest=str(slot.payload_digest),
                    slot=slot,
                )
            )
        if candidates:
            winners.append(
                min(candidates, key=lambda row: (-row.score, row.digest))
            )
    winners.sort(key=lambda row: (-row.score, row.digest))
    return tuple(winners), target_checks, masked_payloads


def _rank_random(
    field: R4ScoreField,
    *,
    target_span: tuple[int, int] | None,
) -> tuple[tuple[_Winner, ...], int, int, int, int]:
    namespace = (field.placement_id, field.query_id)
    per_cell: dict[int, list[tuple[str, str, R4SlotScore]]] = {
        cell_index: [] for cell_index in range(CELL_SLOTS)
    }
    # Hash all allocated slots, including masked/empty records, so the work
    # receipt is independent of occupancy and the target-mask result.
    payload_hashes = 0
    target_checks = 0
    masked_payloads = 0
    for slot in field.slots:
        payload_key = _stable_digest(
            (
                namespace,
                "payload",
                slot.cell_index,
                slot.payload_digest,
            )
        )
        payload_hashes += 1
        if not slot.eligible:
            continue
        overlaps, checks = _overlaps_target(slot, target_span)
        target_checks += checks
        if overlaps:
            masked_payloads += 1
            continue
        per_cell[slot.cell_index].append(
            (payload_key, str(slot.payload_digest), slot)
        )

    winners = []
    cell_hashes = 0
    for cell_index in range(CELL_SLOTS):
        cell_key = _stable_digest((namespace, "cell", cell_index))
        cell_hashes += 1
        candidates = per_cell[cell_index]
        if not candidates:
            continue
        _, digest, slot = min(candidates)
        winners.append(
            (
                cell_key,
                cell_index,
                _Winner(score=0.0, digest=digest, slot=slot),
            )
        )
    winners.sort(key=lambda row: (row[0], row[1]))
    return (
        tuple(row[2] for row in winners),
        target_checks,
        masked_payloads,
        payload_hashes,
        cell_hashes,
    )


def query_evidence(
    field: R4ScoreField,
    baseline: HubBaseline,
) -> float:
    """Mean residual of the four best unmasked cell winners."""

    residuals = _residuals(field, baseline)
    winners, target_checks, masked_payloads = _rank_hub(
        field,
        residuals,
        target_span=None,
    )
    if target_checks != 0 or masked_payloads != 0:
        raise AssertionError("unmasked evidence performed target checks")
    if len(winners) < EVIDENCE_TOP_M:
        raise ValueError("fewer than four resident cells cannot support R4")
    evidence = math.fsum(
        winner.score for winner in winners[:EVIDENCE_TOP_M]
    ) / EVIDENCE_TOP_M
    if not math.isfinite(evidence):
        raise ValueError("query evidence is not finite")
    return evidence


@dataclass(frozen=True)
class AbstentionCalibration:
    """Strict-max threshold fit only from the new R4 neutral calibration set."""

    placement_id: str
    baseline_sha256: str
    neutral_manifest_sha256: str
    calibration_query_ids: tuple[str, ...]
    heldout_query_ids_sha256: str
    neutral_score_receipts: tuple[tuple[str, str], ...]
    neutral_evidence_rows: tuple[tuple[str, float], ...]
    neutral_evidence_sha256: str
    threshold: float
    calibration_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "placement_id", str(self.placement_id))
        object.__setattr__(
            self,
            "calibration_query_ids",
            tuple(str(query_id) for query_id in self.calibration_query_ids),
        )
        object.__setattr__(
            self,
            "neutral_score_receipts",
            tuple(
                (str(query_id), str(score_sha))
                for query_id, score_sha in self.neutral_score_receipts
            ),
        )
        object.__setattr__(
            self,
            "neutral_evidence_rows",
            tuple(
                (str(query_id), float(value))
                for query_id, value in self.neutral_evidence_rows
            ),
        )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "placement_id": self.placement_id,
            "baseline_sha256": self.baseline_sha256,
            "neutral_manifest_sha256": self.neutral_manifest_sha256,
            "calibration_query_ids": self.calibration_query_ids,
            "heldout_query_ids_sha256": self.heldout_query_ids_sha256,
            "neutral_score_receipts": self.neutral_score_receipts,
            "neutral_evidence_rows": self.neutral_evidence_rows,
            "neutral_evidence_sha256": self.neutral_evidence_sha256,
            "threshold_law":
                "strictly-greater-than-calibration-maximum-v1",
            "threshold": self.threshold,
        }

    def validate(self) -> AbstentionCalibration:
        """Recompute the threshold law and every transitive source receipt."""

        if not self.placement_id:
            raise ValueError("abstention placement id must be non-empty")
        _require_sha256(self.baseline_sha256, "hub baseline hash")
        manifest_sha = _require_sha256(
            self.neutral_manifest_sha256,
            "neutral manifest hash",
        )
        if manifest_sha != NEUTRAL_MANIFEST_CANONICAL_SHA256:
            raise ValueError("abstention neutral manifest hash changed")
        if self.calibration_query_ids != NEUTRAL_CALIBRATION_IDS:
            raise ValueError("abstention calibration ids changed")
        heldout_sha = _require_sha256(
            self.heldout_query_ids_sha256,
            "held-out id hash",
        )
        if heldout_sha != canonical_sha256(NEUTRAL_HELDOUT_IDS):
            raise ValueError("held-out neutral id receipt changed")
        score_receipt_ids = tuple(
            query_id for query_id, _ in self.neutral_score_receipts
        )
        if score_receipt_ids != NEUTRAL_CALIBRATION_IDS:
            raise ValueError(
                "neutral score receipts are not in frozen calibration order"
            )
        for _, score_sha in self.neutral_score_receipts:
            if _require_sha256(score_sha, "neutral score-field hash") != score_sha:
                raise ValueError(
                    "neutral score-field hashes must be lowercase hexadecimal"
                )
        evidence_ids = tuple(
            query_id for query_id, _ in self.neutral_evidence_rows
        )
        if evidence_ids != NEUTRAL_CALIBRATION_IDS:
            raise ValueError(
                "neutral evidence rows are not in frozen calibration order"
            )
        evidence_values = tuple(
            float(value) for _, value in self.neutral_evidence_rows
        )
        if not evidence_values or any(
            not math.isfinite(value) for value in evidence_values
        ):
            raise ValueError("neutral evidence values must all be finite")
        evidence_sha = canonical_sha256(self.neutral_evidence_rows)
        if (
            _require_sha256(
                self.neutral_evidence_sha256,
                "neutral evidence hash",
            )
            != evidence_sha
        ):
            raise ValueError("neutral evidence self-hash mismatch")
        if not math.isfinite(float(self.threshold)):
            raise ValueError("abstention threshold must be finite")
        if float(self.threshold) != max(evidence_values):
            raise ValueError(
                "abstention threshold is not the neutral evidence maximum"
            )
        expected_sha = canonical_sha256(self._projection())
        if (
            _require_sha256(
                self.calibration_sha256,
                "abstention calibration hash",
            )
            != expected_sha
        ):
            raise ValueError("abstention calibration self-hash mismatch")
        return self


def calibrate_abstention(
    baseline: HubBaseline,
    neutral_fields: Sequence[R4ScoreField],
    *,
    neutral_manifest_sha256: str = NEUTRAL_MANIFEST_CANONICAL_SHA256,
) -> AbstentionCalibration:
    """Freeze ``max(calibration neutral evidence)`` without held-out access."""

    baseline.validate()
    manifest_sha = _require_sha256(
        neutral_manifest_sha256, "neutral manifest hash"
    )
    if manifest_sha != NEUTRAL_MANIFEST_CANONICAL_SHA256:
        raise ValueError("neutral manifest hash differs from the frozen R4 file")
    fields_by_id = {field.query_id: field for field in neutral_fields}
    if len(fields_by_id) != len(neutral_fields):
        raise ValueError("neutral calibration query ids must be unique")
    observed = set(fields_by_id)
    if observed.intersection(NEUTRAL_HELDOUT_IDS):
        raise ValueError("held-out neutral controls cannot calibrate abstention")
    if observed.intersection(R3_DEVELOPMENT_NEUTRAL_IDS):
        raise ValueError("R3 neutral controls are development-only")
    if observed != set(NEUTRAL_CALIBRATION_IDS):
        raise ValueError(
            "abstention requires exactly the 32 new R4 calibration controls"
        )

    score_receipts: list[tuple[str, str]] = []
    evidence_rows: list[tuple[str, float]] = []
    for query_id in NEUTRAL_CALIBRATION_IDS:
        field = fields_by_id[query_id]
        _same_layout(field, baseline)
        score_receipts.append((query_id, field.score_sha256))
        evidence_rows.append((query_id, query_evidence(field, baseline)))
    threshold = max(value for _, value in evidence_rows)
    evidence_receipts = tuple(evidence_rows)
    score_field_receipts = tuple(score_receipts)
    neutral_evidence_sha256 = canonical_sha256(evidence_receipts)
    heldout_sha256 = canonical_sha256(NEUTRAL_HELDOUT_IDS)
    values = {
        "placement_id": baseline.placement_id,
        "baseline_sha256": baseline.baseline_sha256,
        "neutral_manifest_sha256": manifest_sha,
        "calibration_query_ids": NEUTRAL_CALIBRATION_IDS,
        "heldout_query_ids_sha256": heldout_sha256,
        "neutral_score_receipts": score_field_receipts,
        "neutral_evidence_rows": evidence_receipts,
        "neutral_evidence_sha256": neutral_evidence_sha256,
        "threshold": threshold,
    }
    projection = {
        "schema_version": SCHEMA_VERSION,
        **values,
        "threshold_law": "strictly-greater-than-calibration-maximum-v1",
    }
    return AbstentionCalibration(
        **values,
        calibration_sha256=canonical_sha256(projection),
    )


@dataclass(frozen=True)
class FlatWorkReceipt:
    """Exact fixed-capacity selector work, separate from model decode work."""

    allocated_slot_visits: int
    eligible_payloads: int
    residual_subtractions: int
    evidence_cell_reductions: int
    selection_cell_reductions: int
    random_payload_hashes: int
    random_cell_hashes: int
    target_position_checks: int
    evidence_terms: int
    maximum_returned_payloads: int
    returned_payloads: int
    unique_rows_per_owner: int
    flat_capacity_passed: bool

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> FlatWorkReceipt:
        """Validate the mode-independent portion of an exact work receipt."""

        integer_fields = (
            self.allocated_slot_visits,
            self.eligible_payloads,
            self.residual_subtractions,
            self.evidence_cell_reductions,
            self.selection_cell_reductions,
            self.random_payload_hashes,
            self.random_cell_hashes,
            self.target_position_checks,
            self.evidence_terms,
            self.maximum_returned_payloads,
            self.returned_payloads,
            self.unique_rows_per_owner,
        )
        if any(type(value) is not int or value < 0 for value in integer_fields):
            raise ValueError("R4 work counters must be non-negative integers")
        if self.allocated_slot_visits != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError("R4 work receipt requires 128 slot visits")
        if not CELL_SLOTS <= self.eligible_payloads <= ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError("R4 eligible payload count is outside [64, 128]")
        if self.residual_subtractions != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError("R4 work receipt requires 128 subtractions")
        if self.evidence_cell_reductions != CELL_SLOTS:
            raise ValueError("R4 evidence requires 64 cell reductions")
        if self.evidence_terms != EVIDENCE_TOP_M:
            raise ValueError("R4 evidence requires exactly four terms")
        if self.maximum_returned_payloads != TOP_B:
            raise ValueError("R4 maximum return capacity must be eight")
        if self.returned_payloads not in {0, TOP_B}:
            raise ValueError("R4 work receipt must return zero or eight")
        if self.unique_rows_per_owner != self.returned_payloads * WINDOW_ROWS:
            raise ValueError("R4 work row count does not match returned payloads")
        if type(self.flat_capacity_passed) is not bool:
            raise ValueError("R4 flat-capacity flag must be boolean")
        if not self.flat_capacity_passed:
            raise ValueError("R4 work receipt cannot encode a failed capacity")
        return self


@dataclass(frozen=True)
class R4Selection:
    """One frozen 0/8 selection and its complete fixed-work receipt."""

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
    evidence: float
    threshold: float
    active: bool
    budget: int
    selected_slot_indices: tuple[int, ...]
    selected_payload_digests: tuple[str, ...]
    selected_positions: tuple[tuple[int, ...], ...]
    selected_scores: tuple[float, ...]
    baseline_sha256: str
    abstention_calibration_sha256: str
    work: FlatWorkReceipt
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "placement_id", str(self.placement_id))
        object.__setattr__(self, "query_id", str(self.query_id))
        object.__setattr__(
            self,
            "bank_signature",
            _require_sha256(self.bank_signature, "bank signature"),
        )
        object.__setattr__(
            self,
            "owner_layers",
            tuple(int(owner) for owner in self.owner_layers),
        )
        object.__setattr__(
            self,
            "score_field_sha256",
            _require_sha256(self.score_field_sha256, "score field hash"),
        )
        object.__setattr__(
            self,
            "target_span",
            _require_target_span(self.target_span),
        )
        if self.target_receipt_sha256 is not None:
            object.__setattr__(
                self,
                "target_receipt_sha256",
                _require_sha256(
                    self.target_receipt_sha256,
                    "target receipt hash",
                ),
            )
        object.__setattr__(
            self,
            "selected_slot_indices",
            tuple(int(index) for index in self.selected_slot_indices),
        )
        object.__setattr__(
            self,
            "selected_payload_digests",
            tuple(str(digest) for digest in self.selected_payload_digests),
        )
        object.__setattr__(
            self,
            "selected_positions",
            tuple(
                tuple(int(position) for position in positions)
                for positions in self.selected_positions
            ),
        )
        object.__setattr__(
            self,
            "selected_scores",
            tuple(float(score) for score in self.selected_scores),
        )
        self.validate()

    def validate(self) -> R4Selection:
        """Validate every binary-budget, target, and work invariant."""

        if not self.placement_id or not self.query_id:
            raise ValueError("selection placement and query ids must be non-empty")
        _require_sha256(self.bank_signature, "bank signature")
        _require_sha256(self.score_field_sha256, "score field hash")
        _require_sha256(self.baseline_sha256, "hub baseline hash")
        _require_sha256(
            self.abstention_calibration_sha256,
            "abstention calibration hash",
        )
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError(f"selection owner layers must be {OWNER_LAYERS}")
        if self.mode not in {"hub-debiased", "stable-random"}:
            raise ValueError(f"unknown R4 selection mode: {self.mode!r}")
        if type(self.target_masked) is not bool:
            raise ValueError("target-masked flag must be boolean")
        expected_masked = self.target_span is not None
        if self.target_masked != expected_masked:
            raise ValueError("target-masked flag and exact target span disagree")
        if expected_masked:
            if self.target_receipt_sha256 is None:
                raise ValueError(
                    "target-masked selection requires a frozen target receipt"
                )
            _require_sha256(
                self.target_receipt_sha256,
                "target receipt hash",
            )
        elif self.target_receipt_sha256 is not None:
            raise ValueError("unmasked selection cannot carry a target receipt")
        if type(self.masked_payloads) is not int or self.masked_payloads < 0:
            raise ValueError("masked payload count must be a non-negative int")
        if not expected_masked and self.masked_payloads != 0:
            raise ValueError("unmasked selection cannot report masked payloads")
        if not math.isfinite(float(self.evidence)):
            raise ValueError("selection evidence must be finite")
        if not math.isfinite(float(self.threshold)):
            raise ValueError("selection threshold must be finite")
        if type(self.active) is not bool:
            raise ValueError("selection active flag must be boolean")
        if self.active != (float(self.evidence) > float(self.threshold)):
            raise ValueError(
                "selection active flag does not match the strict evidence gate"
            )
        expected_budget = TOP_B if self.active else 0
        if type(self.budget) is not int or self.budget != expected_budget:
            raise ValueError("selection active flag and binary budget disagree")

        lengths = {
            len(self.selected_slot_indices),
            len(self.selected_payload_digests),
            len(self.selected_positions),
            len(self.selected_scores),
        }
        if lengths != {expected_budget}:
            raise ValueError(
                "selection slots, digests, positions, and scores must match budget"
            )
        if len(set(self.selected_slot_indices)) != expected_budget:
            raise ValueError("selected slot indices must be distinct")
        if any(
            index < 0 or index >= ALLOCATED_PAYLOAD_SLOTS
            for index in self.selected_slot_indices
        ):
            raise ValueError("selected slot index is outside fixed capacity")
        selected_cells = {
            index // PAYLOADS_PER_CELL for index in self.selected_slot_indices
        }
        if len(selected_cells) != expected_budget:
            raise ValueError("active payloads must come from distinct cells")
        for digest in self.selected_payload_digests:
            _require_sha256(digest, "selected payload digest")
        if len(set(self.selected_payload_digests)) != expected_budget:
            raise ValueError("selected payload digests must be distinct")
        unique_positions: set[int] = set()
        for positions in self.selected_positions:
            if len(positions) != WINDOW_ROWS:
                raise ValueError("selected payload requires exactly 32 positions")
            if tuple(sorted(set(positions))) != positions:
                raise ValueError(
                    "selected payload positions must be sorted and unique"
                )
            unique_positions.update(positions)
        if len(unique_positions) != expected_budget * WINDOW_ROWS:
            raise ValueError("selected payload positions overlap or are incomplete")
        if any(not math.isfinite(score) for score in self.selected_scores):
            raise ValueError("selected scores must be finite")

        self.work.validate()
        if self.work.returned_payloads != expected_budget:
            raise ValueError("work receipt return count differs from selection")
        if self.work.unique_rows_per_owner != len(unique_positions):
            raise ValueError("work receipt row count differs from selection")
        if self.masked_payloads > self.work.eligible_payloads:
            raise ValueError("masked payload count exceeds eligible payloads")
        needs_second_reduction = self.active and (
            self.target_masked or self.mode == "stable-random"
        )
        if self.work.selection_cell_reductions != (
            CELL_SLOTS if needs_second_reduction else 0
        ):
            raise ValueError("selection cell-reduction receipt is inconsistent")
        random_active = self.active and self.mode == "stable-random"
        if self.work.random_payload_hashes != (
            ALLOCATED_PAYLOAD_SLOTS if random_active else 0
        ):
            raise ValueError("random payload-hash receipt is inconsistent")
        if self.work.random_cell_hashes != (
            CELL_SLOTS if random_active else 0
        ):
            raise ValueError("random cell-hash receipt is inconsistent")
        expected_target_checks = (
            self.work.eligible_payloads * WINDOW_ROWS
            if self.active and self.target_masked
            else 0
        )
        if self.work.target_position_checks != expected_target_checks:
            raise ValueError("target-position work receipt is inconsistent")
        if not self.active and self.masked_payloads != 0:
            raise ValueError("abstention cannot claim a selection-mask scan")
        if (
            _require_sha256(self.receipt_sha256, "selection receipt hash")
            != canonical_sha256(self._projection())
        ):
            raise ValueError("selection self-hash mismatch")
        return self

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {
            "schema_version": SCHEMA_VERSION,
            **values,
        }

    @property
    def unique_rows_per_owner(self) -> int:
        return len(
            {
                position
                for payload_positions in self.selected_positions
                for position in payload_positions
            }
        )

    @property
    def selection_sha256(self) -> str:
        self.validate()
        return self.receipt_sha256


def select_payloads(
    field: R4ScoreField,
    baseline: HubBaseline,
    abstention: AbstentionCalibration,
    *,
    mode: SelectionMode = "hub-debiased",
    target_span: tuple[int, int] | None = None,
    target_receipt_sha256: str | None = None,
) -> R4Selection:
    """Return exactly zero or eight payloads under the frozen R4 law."""

    if mode not in {"hub-debiased", "stable-random"}:
        raise ValueError(f"unknown R4 selection mode: {mode!r}")
    target_span = _require_target_span(target_span)
    if target_span is None:
        if target_receipt_sha256 is not None:
            raise ValueError("unmasked selection cannot carry a target receipt")
    elif target_receipt_sha256 is None:
        raise ValueError(
            "target-masked selection requires a frozen target receipt"
        )
    else:
        target_receipt_sha256 = _require_sha256(
            target_receipt_sha256,
            "target receipt hash",
        )
    _same_layout(field, baseline)
    abstention.validate()
    if abstention.placement_id != field.placement_id:
        raise ValueError("abstention threshold belongs to another placement")
    if abstention.baseline_sha256 != baseline.baseline_sha256:
        raise ValueError("abstention threshold belongs to another hub baseline")

    residuals = _residuals(field, baseline)
    evidence_winners, evidence_target_checks, evidence_masked = _rank_hub(
        field,
        residuals,
        target_span=None,
    )
    if evidence_target_checks != 0 or evidence_masked != 0:
        raise AssertionError("unmasked evidence performed target masking")
    evidence = math.fsum(
        winner.score for winner in evidence_winners[:EVIDENCE_TOP_M]
    ) / EVIDENCE_TOP_M
    if not math.isfinite(evidence):
        raise ValueError("selection evidence is not finite")
    active = evidence > abstention.threshold
    budget = TOP_B if active else 0

    selection_reductions = 0
    random_payload_hashes = 0
    random_cell_hashes = 0
    target_position_checks = 0
    masked_payloads = 0
    selected: tuple[_Winner, ...] = ()
    if active:
        if mode == "hub-debiased" and target_span is None:
            ranked = evidence_winners
        elif mode == "hub-debiased":
            selection_reductions = CELL_SLOTS
            (
                ranked,
                target_position_checks,
                masked_payloads,
            ) = _rank_hub(
                field,
                residuals,
                target_span=target_span,
            )
        else:
            selection_reductions = CELL_SLOTS
            (
                ranked,
                target_position_checks,
                masked_payloads,
                random_payload_hashes,
                random_cell_hashes,
            ) = _rank_random(field, target_span=target_span)
        if len(ranked) < TOP_B:
            raise ValueError("control mask leaves fewer than eight resident cells")
        selected = tuple(ranked[:TOP_B])

    selected_positions = tuple(winner.slot.positions for winner in selected)
    unique_positions = {
        position
        for payload_positions in selected_positions
        for position in payload_positions
    }
    if len(unique_positions) != budget * WINDOW_ROWS:
        raise ValueError("selected payload positions overlap or are incomplete")
    eligible_payloads = sum(slot.eligible for slot in field.slots)
    work = FlatWorkReceipt(
        allocated_slot_visits=ALLOCATED_PAYLOAD_SLOTS,
        eligible_payloads=eligible_payloads,
        residual_subtractions=ALLOCATED_PAYLOAD_SLOTS,
        evidence_cell_reductions=CELL_SLOTS,
        selection_cell_reductions=selection_reductions,
        random_payload_hashes=random_payload_hashes,
        random_cell_hashes=random_cell_hashes,
        target_position_checks=target_position_checks,
        evidence_terms=EVIDENCE_TOP_M,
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
    if not work.flat_capacity_passed:
        raise RuntimeError("R4 selector violated its fixed-capacity contract")
    values = {
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "bank_signature": field.bank_signature,
        "owner_layers": field.owner_layers,
        "score_field_sha256": field.score_sha256,
        "mode": mode,
        "target_masked": target_span is not None,
        "target_span": target_span,
        "target_receipt_sha256": target_receipt_sha256,
        "masked_payloads": masked_payloads,
        "evidence": evidence,
        "threshold": abstention.threshold,
        "active": active,
        "budget": budget,
        "selected_slot_indices": tuple(
            winner.slot.slot_index for winner in selected
        ),
        "selected_payload_digests": tuple(
            winner.digest for winner in selected
        ),
        "selected_positions": selected_positions,
        "selected_scores": tuple(winner.score for winner in selected),
        "baseline_sha256": baseline.baseline_sha256,
        "abstention_calibration_sha256": abstention.calibration_sha256,
        "work": work,
    }
    projection = {
        "schema_version": SCHEMA_VERSION,
        **_jsonable(values),
    }
    return R4Selection(
        **values,
        receipt_sha256=canonical_sha256(projection),
    )


@dataclass(frozen=True)
class ExactStateReceipt:
    """Exact active transaction receipt bound to the actual R3 report."""

    selection_sha256: str
    score_field_sha256: str
    transaction_report_sha256: str
    pre_state_hash: str
    post_refold_state_hash: str
    owner_new_rows: tuple[tuple[int, int], ...]
    returned_payloads: int
    unique_rows_per_owner: int
    state_restored: bool
    passed: bool
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "owner_new_rows",
            tuple(
                (int(owner), int(rows))
                for owner, rows in self.owner_new_rows
            ),
        )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "active-r3-semantic-transaction",
            "selection_sha256": self.selection_sha256,
            "score_field_sha256": self.score_field_sha256,
            "transaction_report_sha256": self.transaction_report_sha256,
            "pre_state_hash": self.pre_state_hash,
            "post_refold_state_hash": self.post_refold_state_hash,
            "owner_new_rows": self.owner_new_rows,
            "returned_payloads": self.returned_payloads,
            "unique_rows_per_owner": self.unique_rows_per_owner,
            "state_restored": self.state_restored,
            "passed": self.passed,
        }

    def validate(self) -> ExactStateReceipt:
        for value, name in (
            (self.selection_sha256, "selection hash"),
            (self.score_field_sha256, "score field hash"),
            (self.transaction_report_sha256, "transaction report hash"),
            (self.pre_state_hash, "pre-state hash"),
            (self.post_refold_state_hash, "post-refold state hash"),
        ):
            _require_sha256(value, name)
        if self.owner_new_rows != tuple(
            (owner, UNFOLD_ROW_CAP) for owner in OWNER_LAYERS
        ):
            raise ValueError("active receipt requires 256 rows at every owner")
        if self.returned_payloads != TOP_B:
            raise ValueError("active receipt requires exactly eight payloads")
        if self.unique_rows_per_owner != UNFOLD_ROW_CAP:
            raise ValueError("active receipt requires exactly 256 unique rows")
        if type(self.state_restored) is not bool or not self.state_restored:
            raise ValueError("active transaction did not restore state")
        if self.pre_state_hash != self.post_refold_state_hash:
            raise ValueError("active transaction state hashes differ")
        if type(self.passed) is not bool or not self.passed:
            raise ValueError("active transaction receipt cannot encode failure")
        if (
            _require_sha256(self.receipt_sha256, "active receipt hash")
            != canonical_sha256(self._projection())
        ):
            raise ValueError("active transaction receipt self-hash mismatch")
        return self


@dataclass(frozen=True)
class ExactAbstentionReceipt:
    """Exact receipt for an observed explicit zero-row R3 transaction."""

    selection_sha256: str
    score_field_sha256: str
    transaction_report_sha256: str
    pre_state_hash: str
    post_refold_state_hash: str
    fold_floor_output_hash: str
    abstained_output_hash: str
    owner_new_rows: tuple[tuple[int, int], ...]
    zero_row_transaction: bool
    no_mutation: bool
    state_restored: bool
    output_identical: bool
    passed: bool
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "owner_new_rows",
            tuple(
                (int(owner), int(rows))
                for owner, rows in self.owner_new_rows
            ),
        )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "explicit-zero-row-r3-semantic-transaction",
            "selection_sha256": self.selection_sha256,
            "score_field_sha256": self.score_field_sha256,
            "transaction_report_sha256": self.transaction_report_sha256,
            "pre_state_hash": self.pre_state_hash,
            "post_refold_state_hash": self.post_refold_state_hash,
            "fold_floor_output_hash": self.fold_floor_output_hash,
            "abstained_output_hash": self.abstained_output_hash,
            "owner_new_rows": self.owner_new_rows,
            "zero_row_transaction": self.zero_row_transaction,
            "no_mutation": self.no_mutation,
            "state_restored": self.state_restored,
            "output_identical": self.output_identical,
            "passed": self.passed,
        }

    def validate(self) -> ExactAbstentionReceipt:
        for value, name in (
            (self.selection_sha256, "selection hash"),
            (self.score_field_sha256, "score field hash"),
            (self.transaction_report_sha256, "transaction report hash"),
            (self.pre_state_hash, "pre-state hash"),
            (self.post_refold_state_hash, "post-refold state hash"),
            (self.fold_floor_output_hash, "Fold-floor output hash"),
            (self.abstained_output_hash, "abstained output hash"),
        ):
            _require_sha256(value, name)
        if self.owner_new_rows != tuple((owner, 0) for owner in OWNER_LAYERS):
            raise ValueError("abstention receipt requires zero owner rows")
        if (
            type(self.zero_row_transaction) is not bool
            or not self.zero_row_transaction
        ):
            raise ValueError("abstention was not an explicit zero-row transaction")
        if type(self.no_mutation) is not bool or not self.no_mutation:
            raise ValueError("abstention transaction reported a mutation")
        if (
            type(self.state_restored) is not bool
            or not self.state_restored
            or self.pre_state_hash != self.post_refold_state_hash
        ):
            raise ValueError("abstention transaction did not restore Fold state")
        if (
            type(self.output_identical) is not bool
            or not self.output_identical
            or self.fold_floor_output_hash != self.abstained_output_hash
        ):
            raise ValueError("abstention output differs from Fold floor")
        if type(self.passed) is not bool or not self.passed:
            raise ValueError("abstention receipt cannot encode failure")
        if (
            _require_sha256(self.receipt_sha256, "abstention receipt hash")
            != canonical_sha256(self._projection())
        ):
            raise ValueError("abstention receipt self-hash mismatch")
        return self


def _require_runtime_score_field(score_field: Any) -> None:
    """Require the actual public R3 score-field type at receipt boundaries."""

    from .semantic_unfold import SemanticScoreField

    if not isinstance(score_field, SemanticScoreField):
        raise TypeError("receipt requires an actual R3 SemanticScoreField")


def make_state_receipt(
    selection: R4Selection,
    *,
    transaction_report: Any,
) -> ExactStateReceipt:
    """Bind an active R4 choice to an actual completed R3 transaction."""

    from .semantic_unfold import SemanticSelection, SemanticUnfoldReport

    selection.validate()
    if not selection.active:
        raise ValueError(
            "abstention requires the explicit zero-row receipt factory"
        )
    if not isinstance(transaction_report, SemanticUnfoldReport):
        raise TypeError("active receipt requires an R3 SemanticUnfoldReport")
    if not isinstance(transaction_report.selection, SemanticSelection):
        raise TypeError("transaction report does not contain SemanticSelection")
    _require_runtime_score_field(transaction_report.score_field)
    if transaction_report.selection.score_field is not transaction_report.score_field:
        raise ValueError("transaction selection and report score fields differ")
    if (
        transaction_report.score_mode != "explicit"
        or transaction_report.selection.score_mode != "explicit"
    ):
        raise ValueError("R4 transaction must use the explicit-selection seam")

    adapted = from_runtime_score_field(
        placement_id=selection.placement_id,
        query_id=selection.query_id,
        score_field=transaction_report.score_field,
    )
    if adapted.bank_signature != selection.bank_signature:
        raise ValueError("transaction bank signature differs from selection")
    if adapted.owner_layers != selection.owner_layers:
        raise ValueError("transaction owner layout differs from selection")
    if adapted.score_sha256 != selection.score_field_sha256:
        raise ValueError("transaction score field differs from selection")
    if sum(slot.eligible for slot in adapted.slots) != (
        selection.work.eligible_payloads
    ):
        raise ValueError("transaction eligible-slot count differs from selection")

    actual_digests = tuple(transaction_report.selected_payload_digests)
    actual_positions = tuple(
        tuple(int(position) for position in positions)
        for positions in transaction_report.selected_positions
    )
    if actual_digests != selection.selected_payload_digests:
        raise ValueError("transaction payload digests differ from selection")
    if actual_positions != selection.selected_positions:
        raise ValueError("transaction payload positions differ from selection")
    actual_slot_indices = tuple(
        int(index)
        for index in transaction_report.selection.selected_slot_indices
    )
    if actual_slot_indices != selection.selected_slot_indices:
        raise ValueError("transaction slot indices differ from selection")

    rows = tuple(
        (int(owner), int(count))
        for owner, count in transaction_report.owner_new_rows
    )
    if rows != tuple((owner, UNFOLD_ROW_CAP) for owner in OWNER_LAYERS):
        raise ValueError("transaction owner row receipt is not exact")
    if int(transaction_report.unique_rows_per_owner) != UNFOLD_ROW_CAP:
        raise ValueError("transaction unique-row count is not 256")
    if int(transaction_report.returned_payloads) != TOP_B:
        raise ValueError("transaction did not return exactly eight payloads")
    if int(transaction_report.live_cells) != CELL_SLOTS:
        raise ValueError("transaction bank is not saturated at 64 cells")
    if (
        int(transaction_report.allocated_payload_slots)
        != ALLOCATED_PAYLOAD_SLOTS
    ):
        raise ValueError("transaction bank does not expose 128 slots")
    if transaction_report.state_restored is not True:
        raise ValueError("transaction report does not prove restored state")
    pre_hash = _require_sha256(
        transaction_report.pre_state_hash,
        "pre-state hash",
    )
    post_hash = _require_sha256(
        transaction_report.post_refold_state_hash,
        "post-refold state hash",
    )
    if pre_hash != post_hash:
        raise ValueError("transaction pre/post state hashes differ")

    transaction_projection = {
        "schema_version": SCHEMA_VERSION,
        "kind": "r3-semantic-unfold-report-adapter",
        "placement_id": selection.placement_id,
        "query_id": selection.query_id,
        "bank_signature": adapted.bank_signature,
        "owner_layers": adapted.owner_layers,
        "score_field_sha256": adapted.score_sha256,
        "selected_payload_digests": actual_digests,
        "selected_positions": actual_positions,
        "selected_slot_indices": actual_slot_indices,
        "owner_new_rows": rows,
        "unique_rows_per_owner": int(
            transaction_report.unique_rows_per_owner
        ),
        "pre_state_hash": pre_hash,
        "post_refold_state_hash": post_hash,
        "state_restored": True,
    }
    transaction_sha = canonical_sha256(transaction_projection)
    values = {
        "selection_sha256": selection.selection_sha256,
        "score_field_sha256": adapted.score_sha256,
        "transaction_report_sha256": transaction_sha,
        "pre_state_hash": pre_hash,
        "post_refold_state_hash": post_hash,
        "owner_new_rows": rows,
        "returned_payloads": TOP_B,
        "unique_rows_per_owner": UNFOLD_ROW_CAP,
        "state_restored": True,
        "passed": True,
    }
    projection = {
        "schema_version": SCHEMA_VERSION,
        "kind": "active-r3-semantic-transaction",
        **values,
    }
    return ExactStateReceipt(
        **values,
        receipt_sha256=canonical_sha256(projection),
    )


def make_abstention_receipt(
    selection: R4Selection,
    *,
    transaction_report: Any,
    fold_floor_output_hash: str,
    abstained_output_hash: str,
) -> ExactAbstentionReceipt:
    """Bind abstention to an observed, refolded, explicit zero-row report."""

    from .semantic_unfold import SemanticSelection, SemanticUnfoldReport

    selection.validate()
    if selection.active:
        raise ValueError("active selection requires an R3 transaction receipt")
    if not isinstance(transaction_report, SemanticUnfoldReport):
        raise TypeError(
            "abstention receipt requires an R3 SemanticUnfoldReport"
        )
    if not isinstance(transaction_report.selection, SemanticSelection):
        raise TypeError("abstention report does not contain SemanticSelection")
    _require_runtime_score_field(transaction_report.score_field)
    if transaction_report.selection.score_field is not transaction_report.score_field:
        raise ValueError(
            "abstention selection and report score fields differ"
        )
    if (
        transaction_report.score_mode != "explicit"
        or transaction_report.selection.score_mode != "explicit"
    ):
        raise ValueError(
            "abstention must use the explicit-selection transaction seam"
        )

    adapted = from_runtime_score_field(
        placement_id=selection.placement_id,
        query_id=selection.query_id,
        score_field=transaction_report.score_field,
    )
    if adapted.bank_signature != selection.bank_signature:
        raise ValueError("abstention bank signature differs from selection")
    if adapted.owner_layers != selection.owner_layers:
        raise ValueError("abstention owner layout differs from selection")
    if adapted.score_sha256 != selection.score_field_sha256:
        raise ValueError("abstention score field differs from selection")
    if sum(slot.eligible for slot in adapted.slots) != (
        selection.work.eligible_payloads
    ):
        raise ValueError("abstention eligible-slot count differs from selection")

    actual_digests = tuple(transaction_report.selected_payload_digests)
    actual_positions = tuple(
        tuple(int(position) for position in positions)
        for positions in transaction_report.selected_positions
    )
    actual_slots = tuple(
        int(index)
        for index in transaction_report.selection.selected_slot_indices
    )
    actual_scores = tuple(
        float(score)
        for score in transaction_report.selection.selected_scores
    )
    if (
        transaction_report.selection.payloads
        or actual_digests
        or actual_positions
        or actual_slots
        or actual_scores
    ):
        raise ValueError(
            "abstention report must contain an explicit empty selection"
        )

    rows = tuple(
        (int(owner), int(count))
        for owner, count in transaction_report.owner_new_rows
    )
    if rows != tuple((owner, 0) for owner in OWNER_LAYERS):
        raise ValueError("abstention report must have zero rows at every owner")
    if int(transaction_report.unique_rows_per_owner) != 0:
        raise ValueError("abstention report unique-row count must be zero")
    if int(transaction_report.returned_payloads) != 0:
        raise ValueError("abstention report returned payload count must be zero")
    if int(transaction_report.live_cells) != CELL_SLOTS:
        raise ValueError("abstention bank is not saturated at 64 cells")
    if (
        int(transaction_report.allocated_payload_slots)
        != ALLOCATED_PAYLOAD_SLOTS
    ):
        raise ValueError("abstention bank does not expose 128 slots")
    if transaction_report.state_restored is not True:
        raise ValueError(
            "abstention report is not a completed refolded transaction"
        )

    pre_hash = _require_sha256(
        transaction_report.pre_state_hash,
        "pre-state hash",
    )
    post_hash = _require_sha256(
        transaction_report.post_refold_state_hash,
        "post-refold state hash",
    )
    floor_hash = _require_sha256(
        fold_floor_output_hash,
        "Fold-floor output hash",
    )
    output_hash = _require_sha256(
        abstained_output_hash,
        "abstained output hash",
    )
    if pre_hash != post_hash:
        raise ValueError("abstention transaction pre/post state hashes differ")
    if floor_hash != output_hash:
        raise ValueError("abstention output differs from Fold floor")

    transaction_projection = {
        "schema_version": SCHEMA_VERSION,
        "kind": "r3-explicit-zero-row-report-adapter",
        "placement_id": selection.placement_id,
        "query_id": selection.query_id,
        "bank_signature": adapted.bank_signature,
        "owner_layers": adapted.owner_layers,
        "score_field_sha256": adapted.score_sha256,
        "selected_payload_digests": actual_digests,
        "selected_positions": actual_positions,
        "selected_slot_indices": actual_slots,
        "selected_scores": actual_scores,
        "owner_new_rows": rows,
        "unique_rows_per_owner": 0,
        "returned_payloads": 0,
        "pre_state_hash": pre_hash,
        "post_refold_state_hash": post_hash,
        "state_restored": True,
    }
    transaction_sha = canonical_sha256(transaction_projection)
    values = {
        "selection_sha256": selection.selection_sha256,
        "score_field_sha256": adapted.score_sha256,
        "transaction_report_sha256": transaction_sha,
        "pre_state_hash": pre_hash,
        "post_refold_state_hash": post_hash,
        "fold_floor_output_hash": floor_hash,
        "abstained_output_hash": output_hash,
        "owner_new_rows": rows,
        "zero_row_transaction": True,
        "no_mutation": True,
        "state_restored": True,
        "output_identical": True,
        "passed": True,
    }
    projection = {
        "schema_version": SCHEMA_VERSION,
        "kind": "explicit-zero-row-r3-semantic-transaction",
        **values,
    }
    return ExactAbstentionReceipt(
        **values,
        receipt_sha256=canonical_sha256(projection),
    )


__all__ = [
    "ALLOCATED_PAYLOAD_SLOTS",
    "AbstentionCalibration",
    "CELL_SLOTS",
    "EVIDENCE_TOP_M",
    "ExactAbstentionReceipt",
    "ExactStateReceipt",
    "FlatWorkReceipt",
    "HUB_CALIBRATION_QUERY_IDS",
    "HubBaseline",
    "NEUTRAL_CALIBRATION_IDS",
    "NEUTRAL_HELDOUT_IDS",
    "NEUTRAL_MANIFEST_CANONICAL_SHA256",
    "OWNER_LAYERS",
    "PAYLOADS_PER_CELL",
    "R3_DEVELOPMENT_EVALUATION_QUERY_COUNT",
    "R3_DEVELOPMENT_NEUTRAL_IDS",
    "R4ScoreField",
    "R4Selection",
    "R4SlotScore",
    "RANDOM_LAW",
    "SCHEMA_VERSION",
    "TOP_B",
    "UNFOLD_ROW_CAP",
    "WINDOW_ROWS",
    "calibrate_abstention",
    "canonical_json_bytes",
    "canonical_sha256",
    "fit_hub_baseline",
    "from_runtime_score_field",
    "make_abstention_receipt",
    "make_state_receipt",
    "query_evidence",
    "select_payloads",
]
