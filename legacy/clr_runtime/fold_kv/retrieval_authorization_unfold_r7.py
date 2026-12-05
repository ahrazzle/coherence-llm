"""Exact model-free conformal authorization over frozen Fold R6 proposals.

R7 changes one thing only: whether the unconditional R6 top-eight proposal is
authorized.  R6 remains the source of score fields, owner-hub baselines,
full-precision proposal ordering, matched-random controls, and strict semantic
transaction semantics.  Authorization uses integer pico-unit score evidence,
an A-only leave-one-out global-depth seal, and a disjoint B calibration.

The production law is deliberately binary.  A query returns the exact frozen
R6 top eight or returns nothing; R7 never reranks, truncates, or substitutes a
proposal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from . import retrieval_authorization_unfold_r6 as r6


SCHEMA_VERSION = "fold-retrieval-authorization-unfold-r7/v1"
SCORE_EVIDENCE_SCHEMA = f"{SCHEMA_VERSION}/score-evidence"
NULL_CALIBRATION_SCHEMA = f"{SCHEMA_VERSION}/null-calibration"
DEVELOPMENT_SEAL_SCHEMA = f"{SCHEMA_VERSION}/development-seal"
MECHANICS_FIREWALL_SCHEMA = f"{SCHEMA_VERSION}/mechanics-firewall"
GLOBAL_DEPTH_SCHEMA = f"{SCHEMA_VERSION}/global-depth"
FINAL_CALIBRATION_SCHEMA = f"{SCHEMA_VERSION}/final-calibration"
SELECTION_SCHEMA = f"{SCHEMA_VERSION}/selection"
TRANSACTION_SCHEMA = f"{SCHEMA_VERSION}/transaction"

R6_SOURCE_SHA256 = (
    "16a1cbade839cd572afd069b879412219fc844525e4055c01c2b313f25679a07"
)
PICO_SCALE = 1_000_000_000_000
CANDIDATE_DEPTHS = (1, 4, 8)

# Public aliases make the inheritance explicit without copying R6 mechanics.
ScoreField = r6.R6ScoreField
SlotScore = r6.R6SlotScore
OwnerHubBaseline = r6.OwnerHubBaseline
Proposal = r6.Proposal
RankThresholds = r6.RankThresholds
OWNER_LAYERS = r6.OWNER_LAYERS
TOP_B = r6.TOP_B
WINDOW_ROWS = r6.WINDOW_ROWS

CalibrationRole = Literal["A", "B"]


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


def r6_source_sha256() -> str:
    """Return and verify the byte-for-byte R6 implementation binding."""

    path = Path(str(r6.__file__)).resolve()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != R6_SOURCE_SHA256:
        raise RuntimeError(
            "Fold R6 source binding drifted: "
            f"expected {R6_SOURCE_SHA256}, observed {actual}"
        )
    return actual


def r6_source_receipt() -> dict[str, str]:
    return {
        "module": "clr_runtime.fold_kv.retrieval_authorization_unfold_r6",
        "sha256": r6_source_sha256(),
    }


def aggregate_to_pico(value: float) -> int:
    """Canonicalize one R6 aggregate to signed integer pico-units.

    ``Decimal.from_float`` preserves the exact binary64 input before
    round-half-even integerization.  No decimal string rendering participates
    in the evidence law.
    """

    if type(value) is not float or not math.isfinite(value):
        raise ValueError("R7 aggregate evidence must be a finite canonical float")
    with localcontext() as context:
        context.prec = 50
        scaled = Decimal.from_float(value) * Decimal(PICO_SCALE)
        return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def fit_owner_hub_baseline(
    fields: Sequence[ScoreField], *, development_query_ids: Sequence[str]
) -> OwnerHubBaseline:
    r6_source_sha256()
    return r6.fit_owner_hub_baseline(
        fields, development_query_ids=development_query_ids
    )


def proposal_list(
    field: ScoreField, baseline: OwnerHubBaseline
) -> tuple[Proposal, ...]:
    """Delegate the ordering, including full-precision tie breaking, to R6."""

    r6_source_sha256()
    return r6.proposal_list(field, baseline)


def matched_random_selection(
    field: ScoreField,
    baseline: OwnerHubBaseline,
    thresholds: RankThresholds,
    *,
    budget: int,
) -> r6.R6Selection:
    """Delegate the frozen R6 matched-random control unchanged."""

    r6_source_sha256()
    return r6.select_payloads(
        field,
        baseline,
        thresholds,
        mode="matched-random",
        matched_budget=budget,
    )


make_r6_transaction_receipt = r6.make_transaction_receipt


@dataclass(frozen=True)
class ScoreEvidence:
    placement_id: str
    query_id: str
    bank_signature: str
    descriptor_sha256: str
    owner_layers: tuple[int, ...]
    raw_score_sha256: str
    contrast_sha256: str
    baseline_sha256: str
    proposal_sha256: str
    r6_proposal_sha256: str
    proposal_slot_indices: tuple[int, ...]
    proposal_cell_indices: tuple[int, ...]
    proposal_payload_digests: tuple[str, ...]
    proposal_positions: tuple[tuple[int, ...], ...]
    aggregate_units: tuple[int, ...]
    r6_source_sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "owner_layers",
            "proposal_slot_indices",
            "proposal_cell_indices",
            "proposal_payload_digests",
            "proposal_positions",
            "aggregate_units",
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
        return {"schema_version": SCORE_EVIDENCE_SCHEMA, **values}

    def validate(self) -> "ScoreEvidence":
        if not self.placement_id or not self.query_id:
            raise ValueError("R7 score evidence ids must be non-empty")
        for value, name in (
            (self.bank_signature, "bank signature"),
            (self.descriptor_sha256, "descriptor hash"),
            (self.raw_score_sha256, "raw score hash"),
            (self.contrast_sha256, "contrast hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.proposal_sha256, "proposal hash"),
            (self.r6_proposal_sha256, "opaque R6 proposal hash"),
            (self.r6_source_sha256, "R6 source hash"),
        ):
            _require_sha256(value, name)
        if self.r6_source_sha256 != R6_SOURCE_SHA256:
            raise ValueError("R7 score evidence crossed its frozen R6 source")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError("R7 score evidence owners drifted")
        if any(
            len(values) != TOP_B
            for values in (
                self.proposal_slot_indices,
                self.proposal_cell_indices,
                self.proposal_payload_digests,
                self.proposal_positions,
                self.aggregate_units,
            )
        ):
            raise ValueError("R7 score evidence requires exactly eight proposals")
        if (
            len(set(self.proposal_slot_indices)) != TOP_B
            or len(set(self.proposal_cell_indices)) != TOP_B
            or tuple(slot // 2 for slot in self.proposal_slot_indices)
            != self.proposal_cell_indices
            or len(set(self.proposal_payload_digests)) != TOP_B
        ):
            raise ValueError("R7 proposal evidence must occupy eight distinct cells")
        for digest in self.proposal_payload_digests:
            _require_sha256(digest, "proposal payload digest")
        if any(type(value) is not int for value in self.aggregate_units):
            raise ValueError("R7 aggregate evidence must be signed integers")
        if any(
            len(row) != WINDOW_ROWS
            or tuple(sorted(set(row))) != row
            or any(type(value) is not int or value < 0 for value in row)
            for row in self.proposal_positions
        ):
            raise ValueError("R7 proposal evidence requires canonical positions")
        integer_projection = tuple(
            {
                "rank": index + 1,
                "slot_index": self.proposal_slot_indices[index],
                "cell_index": self.proposal_cell_indices[index],
                "payload_digest": self.proposal_payload_digests[index],
                "positions": self.proposal_positions[index],
                "aggregate_units": self.aggregate_units[index],
            }
            for index in range(TOP_B)
        )
        if canonical_sha256(integer_projection) != self.proposal_sha256:
            raise ValueError("R7 integer proposal receipt mismatch")
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 score evidence self-hash mismatch")
        return self


def _canonical_score_evidence_from_proposals(
    field: ScoreField,
    baseline: OwnerHubBaseline,
    proposals: Sequence[Proposal],
) -> ScoreEvidence:
    source_sha = r6_source_sha256()
    proposals = tuple(proposals)
    if (
        len(proposals) != TOP_B
        or tuple(row.rank for row in proposals) != tuple(range(1, TOP_B + 1))
    ):
        raise ValueError("R7 requires the canonical R6 ranks 1..8")
    units = tuple(
        aggregate_to_pico(row.aggregate_residual) for row in proposals
    )
    # The authorization receipt is float-free.  The legacy R6 float-bearing
    # proposal hash remains only as an opaque source-mechanics receipt.
    integer_proposal_projection = tuple(
        {
            "rank": row.rank,
            "slot_index": row.slot_index,
            "cell_index": row.cell_index,
            "payload_digest": row.payload_digest,
            "positions": row.positions,
            "aggregate_units": units[index],
        }
        for index, row in enumerate(proposals)
    )
    values = {
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "bank_signature": field.bank_signature,
        "descriptor_sha256": field.descriptor_sha256,
        "owner_layers": field.owner_layers,
        "raw_score_sha256": field.raw_score_sha256,
        "contrast_sha256": field.contrast_sha256,
        "baseline_sha256": baseline.baseline_sha256,
        "proposal_sha256": canonical_sha256(integer_proposal_projection),
        "r6_proposal_sha256": r6.canonical_sha256(
            [asdict(row) for row in proposals]
        ),
        "proposal_slot_indices": tuple(row.slot_index for row in proposals),
        "proposal_cell_indices": tuple(row.cell_index for row in proposals),
        "proposal_payload_digests": tuple(
            row.payload_digest for row in proposals
        ),
        "proposal_positions": tuple(row.positions for row in proposals),
        "aggregate_units": units,
        "r6_source_sha256": source_sha,
    }
    return ScoreEvidence(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": SCORE_EVIDENCE_SCHEMA, **values}
        ),
    )


def canonical_score_evidence(
    field: ScoreField, baseline: OwnerHubBaseline
) -> ScoreEvidence:
    """Freeze integer evidence while preserving the R6 proposal ordering."""

    return _canonical_score_evidence_from_proposals(
        field, baseline, r6.proposal_list(field, baseline)
    )


# Short alias used by materializers that already call their records evidence.
score_evidence = canonical_score_evidence


@dataclass(frozen=True)
class NullCalibration:
    role: CalibrationRole
    placement_id: str
    bank_signature: str
    descriptor_sha256: str
    baseline_sha256: str
    control_ids: tuple[str, ...]
    control_score_receipts: tuple[str, ...]
    control_aggregate_units: tuple[tuple[int, ...], ...]
    r6_source_sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "control_ids", tuple(self.control_ids))
        object.__setattr__(
            self, "control_score_receipts", tuple(self.control_score_receipts)
        )
        object.__setattr__(
            self,
            "control_aggregate_units",
            tuple(tuple(row) for row in self.control_aggregate_units),
        )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": NULL_CALIBRATION_SCHEMA, **values}

    def validate(self) -> "NullCalibration":
        if self.role not in ("A", "B"):
            raise ValueError("R7 null calibration role must be A or B")
        if not self.placement_id:
            raise ValueError("R7 null calibration placement must be non-empty")
        for value, name in (
            (self.bank_signature, "bank signature"),
            (self.descriptor_sha256, "descriptor hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.r6_source_sha256, "R6 source hash"),
        ):
            _require_sha256(value, name)
        if self.r6_source_sha256 != R6_SOURCE_SHA256:
            raise ValueError("R7 null calibration crossed its frozen R6 source")
        size = len(self.control_ids)
        if size == 0 or len(set(self.control_ids)) != size:
            raise ValueError("R7 null calibration ids must be non-empty and unique")
        if (
            len(self.control_score_receipts) != size
            or len(set(self.control_score_receipts)) != size
            or len(self.control_aggregate_units) != size
        ):
            raise ValueError("R7 null calibration rows crossed their controls")
        for receipt in self.control_score_receipts:
            _require_sha256(receipt, "control score receipt")
        if any(
            len(row) != TOP_B or any(type(value) is not int for value in row)
            for row in self.control_aggregate_units
        ):
            raise ValueError("R7 null calibration requires integer top-eight rows")
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 null calibration self-hash mismatch")
        return self


def fit_null_calibration(
    role: CalibrationRole, evidence: Sequence[ScoreEvidence]
) -> NullCalibration:
    source_sha = r6_source_sha256()
    rows = tuple(evidence)
    if not rows:
        raise ValueError("R7 null calibration requires at least one control")
    for row in rows:
        row.validate()
    first = rows[0]
    if any(
        (
            row.placement_id,
            row.bank_signature,
            row.descriptor_sha256,
            row.baseline_sha256,
        )
        != (
            first.placement_id,
            first.bank_signature,
            first.descriptor_sha256,
            first.baseline_sha256,
        )
        for row in rows
    ):
        raise ValueError("R7 null controls crossed placement or frozen layout")
    values = {
        "role": role,
        "placement_id": first.placement_id,
        "bank_signature": first.bank_signature,
        "descriptor_sha256": first.descriptor_sha256,
        "baseline_sha256": first.baseline_sha256,
        "control_ids": tuple(row.query_id for row in rows),
        "control_score_receipts": tuple(row.receipt_sha256 for row in rows),
        "control_aggregate_units": tuple(row.aggregate_units for row in rows),
        "r6_source_sha256": source_sha,
    }
    return NullCalibration(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": NULL_CALIBRATION_SCHEMA, **values}
        ),
    )


def assert_disjoint_calibrations(
    a_calibration: NullCalibration, b_calibration: NullCalibration
) -> None:
    a_calibration.validate()
    b_calibration.validate()
    if a_calibration.role != "A" or b_calibration.role != "B":
        raise ValueError("R7 requires A null-fit and B final-calibration roles")
    if (
        a_calibration.placement_id,
        a_calibration.bank_signature,
        a_calibration.descriptor_sha256,
        a_calibration.baseline_sha256,
    ) != (
        b_calibration.placement_id,
        b_calibration.bank_signature,
        b_calibration.descriptor_sha256,
        b_calibration.baseline_sha256,
    ):
        raise ValueError("R7 A and B calibrations crossed placement or layout")
    if set(a_calibration.control_ids) & set(b_calibration.control_ids):
        raise ValueError("R7 A and B control ids must be disjoint")
    if set(a_calibration.control_score_receipts) & set(
        b_calibration.control_score_receipts
    ):
        raise ValueError("R7 A and B score evidence must be disjoint")


def _require_depth(k: int) -> int:
    if type(k) is not int or k not in CANDIDATE_DEPTHS:
        raise ValueError(f"R7 depth must be one of {CANDIDATE_DEPTHS}")
    return k


def _same_calibration_layout(
    calibration: NullCalibration, evidence: ScoreEvidence
) -> None:
    calibration.validate()
    evidence.validate()
    if (
        calibration.placement_id,
        calibration.bank_signature,
        calibration.descriptor_sha256,
        calibration.baseline_sha256,
    ) != (
        evidence.placement_id,
        evidence.bank_signature,
        evidence.descriptor_sha256,
        evidence.baseline_sha256,
    ):
        raise ValueError("R7 score evidence crossed its null calibration")


def e_value(
    calibration: NullCalibration, aggregate_units: Sequence[int], k: int
) -> int:
    """Return ``product_r (1 + # calibration[r] >= query[r])``."""

    return _e_value_from_rows(
        calibration.control_aggregate_units, aggregate_units, k
    )


def _e_value_from_rows(
    control_rows: Sequence[Sequence[int]],
    aggregate_units: Sequence[int],
    k: int,
) -> int:
    _require_depth(k)
    query = tuple(aggregate_units)
    if len(query) != TOP_B or any(type(value) is not int for value in query):
        raise ValueError("R7 E evidence requires eight signed integers")
    product = 1
    for rank in range(k):
        product *= 1 + sum(
            row[rank] >= query[rank]
            for row in control_rows
        )
    return product


@dataclass(frozen=True)
class ProvisionalAuthorization:
    candidate_k: int
    e_query: int
    numerator: int
    denominator: int
    active: bool
    loo_rank_comparisons: int


def a_only_loo_authorization(
    a_calibration: NullCalibration, query: ScoreEvidence, k: int
) -> ProvisionalAuthorization:
    """Apply the exact A-only leave-one-out selector for one candidate depth."""

    r6_source_sha256()
    _require_depth(k)
    if a_calibration.role != "A":
        raise ValueError("R7 depth fitting may consume only role-A controls")
    _same_calibration_layout(a_calibration, query)
    controls = a_calibration.control_aggregate_units
    n = len(controls)
    e_query = e_value(a_calibration, query.aggregate_units, k)
    qualifying = 0
    for held_index, held in enumerate(controls):
        e_minus = 1
        for rank in range(k):
            e_minus *= 1 + sum(
                other[rank] >= held[rank]
                for index, other in enumerate(controls)
                if index != held_index
            )
        # Integer cross multiplication is the law; no float p-values occur.
        if e_minus * (n + 1) ** k <= e_query * n**k:
            qualifying += 1
    numerator = 1 + qualifying
    denominator = n + 1
    return ProvisionalAuthorization(
        candidate_k=k,
        e_query=e_query,
        numerator=numerator,
        denominator=denominator,
        active=10 * numerator <= denominator,
        loo_rank_comparisons=n * (n - 1) * k + n,
    )


@dataclass(frozen=True)
class DevelopmentDecisionRow:
    placement_id: str
    query_id: str
    score_evidence_sha256: str
    candidate_k: int
    e_query: int
    numerator: int
    denominator: int
    provisional_active: bool


@dataclass(frozen=True)
class MechanicsFirewallSeal:
    exact_candidate_grid: bool
    full_precision_r6_order: bool
    a_only_depth_fit: bool
    b_post_depth_only: bool
    final_label_free: bool
    receipt_sha256: str

    @property
    def intact(self) -> bool:
        return all((
            self.exact_candidate_grid,
            self.full_precision_r6_order,
            self.a_only_depth_fit,
            self.b_post_depth_only,
            self.final_label_free,
        ))

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": MECHANICS_FIREWALL_SCHEMA, **values}

    def validate(self) -> "MechanicsFirewallSeal":
        for value in (
            self.exact_candidate_grid,
            self.full_precision_r6_order,
            self.a_only_depth_fit,
            self.b_post_depth_only,
            self.final_label_free,
        ):
            if type(value) is not bool:
                raise ValueError("R7 mechanics firewall checks must be booleans")
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 mechanics firewall self-hash mismatch")
        return self


def seal_mechanics_firewall(
    *,
    exact_candidate_grid: bool,
    full_precision_r6_order: bool,
    a_only_depth_fit: bool,
    b_post_depth_only: bool,
    final_label_free: bool,
) -> MechanicsFirewallSeal:
    values = {
        "exact_candidate_grid": exact_candidate_grid,
        "full_precision_r6_order": full_precision_r6_order,
        "a_only_depth_fit": a_only_depth_fit,
        "b_post_depth_only": b_post_depth_only,
        "final_label_free": final_label_free,
    }
    return MechanicsFirewallSeal(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": MECHANICS_FIREWALL_SCHEMA, **values}
        ),
    )


@dataclass(frozen=True)
class DevelopmentEvidenceSeal:
    candidate_depths: tuple[int, ...]
    mechanics_firewall_sha256: str
    mechanics_firewall_intact: bool
    a_calibration_sha256: tuple[tuple[str, str], ...]
    query_score_sha256: tuple[tuple[str, str, str], ...]
    rows: tuple[DevelopmentDecisionRow, ...]
    r6_source_sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_depths", tuple(self.candidate_depths))
        object.__setattr__(
            self,
            "a_calibration_sha256",
            tuple(tuple(row) for row in self.a_calibration_sha256),
        )
        object.__setattr__(
            self,
            "query_score_sha256",
            tuple(tuple(row) for row in self.query_score_sha256),
        )
        object.__setattr__(self, "rows", tuple(self.rows))
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": DEVELOPMENT_SEAL_SCHEMA, **values}

    def validate(self) -> "DevelopmentEvidenceSeal":
        if self.candidate_depths != CANDIDATE_DEPTHS:
            raise ValueError("R7 development candidate depths drifted")
        _require_sha256(
            self.mechanics_firewall_sha256, "mechanics firewall hash"
        )
        if type(self.mechanics_firewall_intact) is not bool:
            raise ValueError("R7 mechanics firewall state must be boolean")
        if not self.a_calibration_sha256 or not self.query_score_sha256:
            raise ValueError("R7 development seal requires A and query evidence")
        if len({row[0] for row in self.a_calibration_sha256}) != len(
            self.a_calibration_sha256
        ):
            raise ValueError("R7 development seal repeated a placement")
        for _, receipt in self.a_calibration_sha256:
            _require_sha256(receipt, "A calibration receipt")
        query_keys = tuple((row[0], row[1]) for row in self.query_score_sha256)
        if len(set(query_keys)) != len(query_keys):
            raise ValueError("R7 development query evidence must be unique")
        for _, _, receipt in self.query_score_sha256:
            _require_sha256(receipt, "query score receipt")
        expected = tuple(
            (placement, query_id, k)
            for placement, query_id, _ in self.query_score_sha256
            for k in CANDIDATE_DEPTHS
        )
        observed = tuple(
            (row.placement_id, row.query_id, row.candidate_k)
            for row in self.rows
        )
        if observed != expected:
            raise ValueError("R7 development decisions crossed sealed query order")
        receipts = {
            (placement, query_id): receipt
            for placement, query_id, receipt in self.query_score_sha256
        }
        for row in self.rows:
            if row.score_evidence_sha256 != receipts[
                (row.placement_id, row.query_id)
            ]:
                raise ValueError("R7 development row crossed score evidence")
            if (
                type(row.e_query) is not int
                or row.e_query < 1
                or type(row.numerator) is not int
                or row.numerator < 1
                or type(row.denominator) is not int
                or row.denominator < 2
                or type(row.provisional_active) is not bool
                or row.provisional_active
                != (10 * row.numerator <= row.denominator)
            ):
                raise ValueError("R7 development decision law drifted")
        _require_sha256(self.r6_source_sha256, "R6 source hash")
        if self.r6_source_sha256 != R6_SOURCE_SHA256:
            raise ValueError("R7 development seal crossed its frozen R6 source")
        _assert_selector_label_free(self._projection())
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 development evidence self-hash mismatch")
        return self


def seal_development_evidence(
    a_calibrations: Sequence[NullCalibration],
    development_queries: Sequence[ScoreEvidence],
    *,
    mechanics_firewall: MechanicsFirewallSeal,
) -> DevelopmentEvidenceSeal:
    """Seal all label-free A-only decisions before outcomes are visible."""

    source_sha = r6_source_sha256()
    mechanics_firewall.validate()
    calibrations = tuple(a_calibrations)
    queries = tuple(development_queries)
    if not calibrations or not queries:
        raise ValueError("R7 development sealing requires calibrations and queries")
    by_placement: dict[str, NullCalibration] = {}
    for calibration in calibrations:
        calibration.validate()
        if calibration.role != "A":
            raise ValueError("R7 development sealing may consume only A controls")
        if calibration.placement_id in by_placement:
            raise ValueError("R7 development sealing requires one A per placement")
        by_placement[calibration.placement_id] = calibration
    if {row.placement_id for row in queries} != set(by_placement):
        raise ValueError("R7 development queries must cover exactly sealed placements")
    if len({(row.placement_id, row.query_id) for row in queries}) != len(queries):
        raise ValueError("R7 development query ids must be unique per placement")
    rows: list[DevelopmentDecisionRow] = []
    for query in queries:
        query.validate()
        calibration = by_placement[query.placement_id]
        for k in CANDIDATE_DEPTHS:
            decision = a_only_loo_authorization(calibration, query, k)
            rows.append(DevelopmentDecisionRow(
                placement_id=query.placement_id,
                query_id=query.query_id,
                score_evidence_sha256=query.receipt_sha256,
                candidate_k=k,
                e_query=decision.e_query,
                numerator=decision.numerator,
                denominator=decision.denominator,
                provisional_active=decision.active,
            ))
    values = {
        "candidate_depths": CANDIDATE_DEPTHS,
        "mechanics_firewall_sha256": mechanics_firewall.receipt_sha256,
        "mechanics_firewall_intact": mechanics_firewall.intact,
        "a_calibration_sha256": tuple(
            (row.placement_id, row.receipt_sha256) for row in calibrations
        ),
        "query_score_sha256": tuple(
            (row.placement_id, row.query_id, row.receipt_sha256)
            for row in queries
        ),
        "rows": tuple(rows),
        "r6_source_sha256": source_sha,
    }
    return DevelopmentEvidenceSeal(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": DEVELOPMENT_SEAL_SCHEMA, **values}
        ),
    )


@dataclass(frozen=True)
class BroadCountOutcome:
    """Post-seal evaluation outcome; never an input to production selection."""

    placement_id: str
    query_id: str
    target_cluster_id: str
    relevant_payload_count: int
    development_evidence_sha256: str

    def validate(self) -> "BroadCountOutcome":
        if not self.placement_id or not self.query_id or not self.target_cluster_id:
            raise ValueError("R7 broad-count outcome ids must be non-empty")
        if (
            type(self.relevant_payload_count) is not int
            or self.relevant_payload_count not in range(TOP_B + 1)
        ):
            raise ValueError("R7 broad-count outcome must be an integer in 0..8")
        _require_sha256(
            self.development_evidence_sha256, "development evidence hash"
        )
        return self


@dataclass(frozen=True)
class DepthCandidateMetrics:
    candidate_k: int
    useful_active_rows: int
    active_rows: int
    development_rows: int
    covered_target_clusters: int
    target_clusters: int
    total_relevant_payloads: int

    @property
    def useful_row_coverage(self) -> float:
        return self.useful_active_rows / self.development_rows

    @property
    def target_coverage(self) -> float:
        return self.covered_target_clusters / self.target_clusters

    @property
    def conditional_hit_at_8(self) -> float:
        if self.active_rows == 0:
            return 0.0
        return self.useful_active_rows / self.active_rows

    @property
    def objective(self) -> tuple[int, int, int, int]:
        return (
            self.useful_active_rows,
            self.covered_target_clusters,
            self.total_relevant_payloads,
            -self.candidate_k,
        )


@dataclass(frozen=True)
class GlobalDepthSeal:
    """The only depth object accepted by production selection.

    It carries hashes and the single global choice, never development labels or
    answer-bearing counts.
    """

    global_k: int
    status: Literal["PASS", "NO-GO"]
    authorization_enabled: bool
    firewall_intact: bool
    development_evidence_sha256: str
    broad_count_sha256: str
    a_calibration_sha256: tuple[tuple[str, str], ...]
    r6_source_sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "a_calibration_sha256",
            tuple(tuple(row) for row in self.a_calibration_sha256),
        )
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": GLOBAL_DEPTH_SCHEMA, **values}

    def validate(self) -> "GlobalDepthSeal":
        _require_depth(self.global_k)
        if self.status not in ("PASS", "NO-GO"):
            raise ValueError("R7 global depth status drifted")
        if type(self.authorization_enabled) is not bool or (
            self.authorization_enabled != (self.status == "PASS")
        ):
            raise ValueError("R7 global depth enable flag disagrees with status")
        if type(self.firewall_intact) is not bool:
            raise ValueError("R7 firewall flag must be boolean")
        if self.authorization_enabled and not self.firewall_intact:
            raise ValueError("R7 cannot authorize through a broken firewall")
        for value, name in (
            (self.development_evidence_sha256, "development evidence hash"),
            (self.broad_count_sha256, "broad count hash"),
            (self.r6_source_sha256, "R6 source hash"),
        ):
            _require_sha256(value, name)
        for _, value in self.a_calibration_sha256:
            _require_sha256(value, "A calibration receipt")
        if self.r6_source_sha256 != R6_SOURCE_SHA256:
            raise ValueError("R7 global depth crossed its frozen R6 source")
        _assert_selector_label_free(self._projection())
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 global depth self-hash mismatch")
        return self


@dataclass(frozen=True)
class DepthSelectionReport:
    """Evaluation-only report; production consumes ``depth_seal`` alone."""

    metrics: tuple[DepthCandidateMetrics, ...]
    selected_objective: tuple[int, int, int, int]
    depth_seal: GlobalDepthSeal


def select_global_depth(
    development_seal: DevelopmentEvidenceSeal,
    post_seal_outcomes: Sequence[BroadCountOutcome],
) -> DepthSelectionReport:
    """Choose one global ``k`` from A-only evidence and post-seal outcomes.

    There is intentionally no B-calibration argument.  The callable boundary
    makes B unavailable while depth is selected.
    """

    source_sha = r6_source_sha256()
    development_seal.validate()
    outcomes = tuple(post_seal_outcomes)
    if not outcomes:
        raise ValueError("R7 depth selection requires post-seal outcomes")
    for row in outcomes:
        row.validate()
        if row.development_evidence_sha256 != development_seal.receipt_sha256:
            raise ValueError("R7 outcome predates or crossed the development seal")
    expected_keys = tuple(
        (placement, query_id)
        for placement, query_id, _ in development_seal.query_score_sha256
    )
    observed_keys = tuple((row.placement_id, row.query_id) for row in outcomes)
    if len(set(observed_keys)) != len(observed_keys) or set(observed_keys) != set(
        expected_keys
    ):
        raise ValueError("R7 outcomes must cover each sealed query exactly once")
    by_key = {(row.placement_id, row.query_id): row for row in outcomes}
    target_clusters = {row.target_cluster_id for row in outcomes}
    metrics: list[DepthCandidateMetrics] = []
    for k in CANDIDATE_DEPTHS:
        active_keys = [
            (row.placement_id, row.query_id)
            for row in development_seal.rows
            if row.candidate_k == k and row.provisional_active
        ]
        useful_keys = [
            key for key in active_keys if by_key[key].relevant_payload_count > 0
        ]
        covered = {by_key[key].target_cluster_id for key in useful_keys}
        metrics.append(DepthCandidateMetrics(
            candidate_k=k,
            useful_active_rows=len(useful_keys),
            active_rows=len(active_keys),
            development_rows=len(outcomes),
            covered_target_clusters=len(covered),
            target_clusters=len(target_clusters),
            total_relevant_payloads=sum(
                by_key[key].relevant_payload_count for key in active_keys
            ),
        ))
    selected = max(metrics, key=lambda row: row.objective)
    # Exact rational threshold comparisons avoid boundary drift.
    coverage_passed = 100 * selected.useful_active_rows >= 35 * len(outcomes)
    target_passed = (
        100 * selected.covered_target_clusters >= 75 * len(target_clusters)
    )
    hit_passed = (
        selected.active_rows > 0
        and 100 * selected.useful_active_rows >= 90 * selected.active_rows
    )
    firewall_intact = development_seal.mechanics_firewall_intact
    passed = coverage_passed and target_passed and hit_passed and firewall_intact
    outcome_projection = {
        "schema_version": f"{SCHEMA_VERSION}/post-seal-broad-count",
        "development_evidence_sha256": development_seal.receipt_sha256,
        "rows": [asdict(by_key[key]) for key in expected_keys],
    }
    values = {
        "global_k": selected.candidate_k,
        "status": "PASS" if passed else "NO-GO",
        "authorization_enabled": passed,
        "firewall_intact": firewall_intact,
        "development_evidence_sha256": development_seal.receipt_sha256,
        "broad_count_sha256": canonical_sha256(outcome_projection),
        "a_calibration_sha256": development_seal.a_calibration_sha256,
        "r6_source_sha256": source_sha,
    }
    seal = GlobalDepthSeal(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": GLOBAL_DEPTH_SCHEMA, **values}
        ),
    )
    return DepthSelectionReport(
        metrics=tuple(metrics),
        selected_objective=selected.objective,
        depth_seal=seal,
    )


_FORBIDDEN_SELECTOR_FRAGMENTS = (
    "target",
    "relevance",
    "relevant",
    "answer",
    "nll",
    "output",
)


def _assert_selector_label_free(value: Any, path: str = "selector") -> None:
    """Reject answer-bearing names anywhere in production selector inputs."""

    if hasattr(value, "__dataclass_fields__"):
        value = asdict(value)
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            if any(fragment in normalized for fragment in _FORBIDDEN_SELECTOR_FRAGMENTS):
                raise ValueError(f"R7 selector firewall rejected {path}.{key}")
            _assert_selector_label_free(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _assert_selector_label_free(item, f"{path}[{index}]")


@dataclass(frozen=True)
class FinalConformalCalibration:
    """Post-PASS, post-depth immutable production calibration.

    B's E values are computed once against A at the globally sealed depth.
    Production inference therefore scans only A for ``E_query`` and compares
    that integer with the already sealed B E distribution.
    """

    placement_id: str
    bank_signature: str
    descriptor_sha256: str
    baseline_sha256: str
    a_calibration_sha256: str
    b_calibration_sha256: str
    global_depth_sha256: str
    global_k: int
    a_control_aggregate_units: tuple[tuple[int, ...], ...]
    b_control_ids: tuple[str, ...]
    b_e_values: tuple[int, ...]
    seal_rank_comparisons: int
    seal_product_terms: int
    r6_source_sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "a_control_aggregate_units",
            tuple(tuple(row) for row in self.a_control_aggregate_units),
        )
        object.__setattr__(self, "b_control_ids", tuple(self.b_control_ids))
        object.__setattr__(self, "b_e_values", tuple(self.b_e_values))
        self.validate()

    def _projection(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("receipt_sha256")
        return {"schema_version": FINAL_CALIBRATION_SCHEMA, **values}

    def validate(self) -> "FinalConformalCalibration":
        if not self.placement_id:
            raise ValueError("R7 final calibration placement must be non-empty")
        for value, name in (
            (self.bank_signature, "bank signature"),
            (self.descriptor_sha256, "descriptor hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.a_calibration_sha256, "A calibration hash"),
            (self.b_calibration_sha256, "B calibration hash"),
            (self.global_depth_sha256, "global depth hash"),
            (self.r6_source_sha256, "R6 source hash"),
        ):
            _require_sha256(value, name)
        if self.r6_source_sha256 != R6_SOURCE_SHA256:
            raise ValueError("R7 final calibration crossed its frozen R6 source")
        _require_depth(self.global_k)
        n = len(self.a_control_aggregate_units)
        m = len(self.b_e_values)
        if n == 0 or any(
            len(row) != TOP_B or any(type(value) is not int for value in row)
            for row in self.a_control_aggregate_units
        ):
            raise ValueError("R7 final calibration requires integer A rows")
        if (
            m == 0
            or len(self.b_control_ids) != m
            or len(set(self.b_control_ids)) != m
            or any(type(value) is not int or value < 1 for value in self.b_e_values)
        ):
            raise ValueError("R7 final calibration requires unique B E rows")
        if (
            self.seal_rank_comparisons != m * n * self.global_k
            or self.seal_product_terms != m * self.global_k
        ):
            raise ValueError("R7 final calibration work receipt drifted")
        _assert_selector_label_free(self._projection())
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 final calibration self-hash mismatch")
        return self


def seal_final_calibration(
    a_calibration: NullCalibration,
    b_calibration: NullCalibration,
    global_depth_seal: GlobalDepthSeal,
) -> FinalConformalCalibration:
    """Open B only after a PASS and precompute its A-referenced E values."""

    source_sha = r6_source_sha256()
    global_depth_seal.validate()
    if not global_depth_seal.authorization_enabled:
        # This branch deliberately precedes every access to either calibration,
        # and especially B.  A development NO-GO ends the pipeline here.
        raise RuntimeError("R7 development status is NO-GO; B remains sealed")
    a_calibration.validate()
    expected_a = dict(global_depth_seal.a_calibration_sha256).get(
        a_calibration.placement_id
    )
    if expected_a != a_calibration.receipt_sha256:
        raise ValueError("R7 A calibration crossed the global depth seal")
    assert_disjoint_calibrations(a_calibration, b_calibration)
    k = global_depth_seal.global_k
    b_values = _calibration_e_values(a_calibration, b_calibration, k)
    n = len(a_calibration.control_aggregate_units)
    m = len(b_values)
    values = {
        "placement_id": a_calibration.placement_id,
        "bank_signature": a_calibration.bank_signature,
        "descriptor_sha256": a_calibration.descriptor_sha256,
        "baseline_sha256": a_calibration.baseline_sha256,
        "a_calibration_sha256": a_calibration.receipt_sha256,
        "b_calibration_sha256": b_calibration.receipt_sha256,
        "global_depth_sha256": global_depth_seal.receipt_sha256,
        "global_k": k,
        "a_control_aggregate_units": a_calibration.control_aggregate_units,
        "b_control_ids": b_calibration.control_ids,
        "b_e_values": b_values,
        "seal_rank_comparisons": m * n * k,
        "seal_product_terms": m * k,
        "r6_source_sha256": source_sha,
    }
    return FinalConformalCalibration(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": FINAL_CALIBRATION_SCHEMA, **values}
        ),
    )


@dataclass(frozen=True)
class R7FlatWorkReceipt:
    allocated_slot_visits: int
    owner_score_values: int
    owner_contrast_values: int
    owner_residual_values: int
    cell_reductions: int
    proposal_count: int
    pico_conversions: int
    query_null_comparisons: int
    presealed_calibration_rows: int
    integer_product_terms: int
    final_p_comparisons: int
    maximum_returned_payloads: int
    returned_payloads: int
    unique_rows_per_owner: int
    flat_capacity_passed: bool


@dataclass(frozen=True)
class R7Selection:
    placement_id: str
    query_id: str
    bank_signature: str
    owner_layers: tuple[int, ...]
    raw_score_sha256: str
    contrast_sha256: str
    baseline_sha256: str
    score_evidence_sha256: str
    a_calibration_sha256: str
    b_calibration_sha256: str
    global_depth_sha256: str
    final_calibration_sha256: str
    r6_source_sha256: str
    global_k: int
    e_query: int
    calibration_e_sha256: str
    p_numerator: int
    p_denominator: int
    proposal_sha256: str
    r6_proposal_sha256: str
    proposal_slot_indices: tuple[int, ...]
    proposal_cell_indices: tuple[int, ...]
    proposal_payload_digests: tuple[str, ...]
    proposal_positions: tuple[tuple[int, ...], ...]
    proposal_aggregate_units: tuple[int, ...]
    selected_slot_indices: tuple[int, ...]
    selected_payload_digests: tuple[str, ...]
    selected_positions: tuple[tuple[int, ...], ...]
    budget: int
    active: bool
    disposition: Literal["AUTHORIZED", "INACTIVE"]
    work: R7FlatWorkReceipt
    receipt_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "owner_layers",
            "proposal_slot_indices",
            "proposal_cell_indices",
            "proposal_payload_digests",
            "proposal_positions",
            "proposal_aggregate_units",
            "selected_slot_indices",
            "selected_payload_digests",
            "selected_positions",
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

    def validate(self) -> "R7Selection":
        if not self.placement_id or not self.query_id:
            raise ValueError("R7 selection ids must be non-empty")
        if self.owner_layers != OWNER_LAYERS:
            raise ValueError("R7 selection owners drifted")
        for value, name in (
            (self.bank_signature, "bank signature"),
            (self.raw_score_sha256, "raw score hash"),
            (self.contrast_sha256, "contrast hash"),
            (self.baseline_sha256, "baseline hash"),
            (self.score_evidence_sha256, "score evidence hash"),
            (self.a_calibration_sha256, "A calibration hash"),
            (self.b_calibration_sha256, "B calibration hash"),
            (self.global_depth_sha256, "global depth hash"),
            (self.final_calibration_sha256, "final calibration hash"),
            (self.r6_source_sha256, "R6 source hash"),
            (self.calibration_e_sha256, "calibration E hash"),
            (self.proposal_sha256, "proposal hash"),
            (self.r6_proposal_sha256, "opaque R6 proposal hash"),
        ):
            _require_sha256(value, name)
        if self.r6_source_sha256 != R6_SOURCE_SHA256:
            raise ValueError("R7 selection crossed its frozen R6 source")
        _require_depth(self.global_k)
        if (
            type(self.e_query) is not int
            or self.e_query < 1
            or type(self.p_numerator) is not int
            or self.p_numerator < 1
            or type(self.p_denominator) is not int
            or self.p_denominator < 2
        ):
            raise ValueError("R7 selection p evidence must be positive integers")
        if (
            len(self.proposal_slot_indices) != TOP_B
            or len(self.proposal_cell_indices) != TOP_B
            or len(self.proposal_payload_digests) != TOP_B
            or len(self.proposal_positions) != TOP_B
            or len(self.proposal_aggregate_units) != TOP_B
        ):
            raise ValueError("R7 selection requires the full R6 proposal receipt")
        if (
            len(set(self.proposal_slot_indices)) != TOP_B
            or tuple(slot // 2 for slot in self.proposal_slot_indices)
            != self.proposal_cell_indices
            or len(set(self.proposal_cell_indices)) != TOP_B
            or any(type(value) is not int for value in self.proposal_aggregate_units)
        ):
            raise ValueError("R7 selection integer proposal geometry drifted")
        integer_projection = tuple(
            {
                "rank": index + 1,
                "slot_index": self.proposal_slot_indices[index],
                "cell_index": self.proposal_cell_indices[index],
                "payload_digest": self.proposal_payload_digests[index],
                "positions": self.proposal_positions[index],
                "aggregate_units": self.proposal_aggregate_units[index],
            }
            for index in range(TOP_B)
        )
        if canonical_sha256(integer_projection) != self.proposal_sha256:
            raise ValueError("R7 selection integer proposal receipt mismatch")
        if self.budget not in (0, TOP_B):
            raise ValueError("R7 selection budget must be top-eight or zero")
        lengths = {
            len(self.selected_slot_indices),
            len(self.selected_payload_digests),
            len(self.selected_positions),
        }
        if lengths != {self.budget}:
            raise ValueError("R7 selected arrays do not match budget")
        if self.budget == TOP_B and (
            self.selected_slot_indices != self.proposal_slot_indices
            or self.selected_payload_digests != self.proposal_payload_digests
            or self.selected_positions != self.proposal_positions
        ):
            raise ValueError("R7 active selection must equal frozen R6 top eight")
        if type(self.active) is not bool or self.active != (self.budget == TOP_B):
            raise ValueError("R7 active flag disagrees with binary budget")
        if self.p_numerator > self.p_denominator or self.active != (
            10 * self.p_numerator <= self.p_denominator
        ):
            raise ValueError("R7 selection disagrees with exact final p law")
        if self.disposition not in ("AUTHORIZED", "INACTIVE"):
            raise ValueError("R7 selection disposition drifted")
        if (self.disposition == "AUTHORIZED") != self.active:
            raise ValueError("R7 disposition disagrees with active flag")
        work = self.work
        if (
            work.allocated_slot_visits != 128
            or work.owner_score_values != 384
            or work.owner_contrast_values != 384
            or work.owner_residual_values != 384
            or work.cell_reductions != 64
            or work.proposal_count != TOP_B
            or work.pico_conversions != TOP_B
            or work.query_null_comparisons % self.global_k != 0
            or work.presealed_calibration_rows != self.p_denominator - 1
            or work.integer_product_terms != self.global_k
            or work.final_p_comparisons != self.p_denominator - 1
            or work.maximum_returned_payloads != TOP_B
            or work.returned_payloads != self.budget
            or work.unique_rows_per_owner != self.budget * WINDOW_ROWS
            or work.flat_capacity_passed is not True
        ):
            raise ValueError("R7 selection violated fixed work capacity")
        if canonical_sha256(self._projection()) != self.receipt_sha256:
            raise ValueError("R7 selection self-hash mismatch")
        return self


def _calibration_e_values(
    a_calibration: NullCalibration,
    b_calibration: NullCalibration,
    k: int,
) -> tuple[int, ...]:
    """Evaluate every held-out B row against the frozen A null fit."""

    return tuple(
        e_value(a_calibration, row, k)
        for row in b_calibration.control_aggregate_units
    )


def select_payloads(
    field: ScoreField,
    baseline: OwnerHubBaseline,
    final_calibration: FinalConformalCalibration,
) -> R7Selection:
    """Return the exact R6 top eight or zero under the sealed R7 law."""

    source_sha = r6_source_sha256()
    _assert_selector_label_free(field)
    _assert_selector_label_free(baseline)
    proposals = r6.proposal_list(field, baseline)
    evidence = _canonical_score_evidence_from_proposals(
        field, baseline, proposals
    )
    final_calibration.validate()
    _assert_selector_label_free(final_calibration)
    if (
        final_calibration.placement_id,
        final_calibration.bank_signature,
        final_calibration.descriptor_sha256,
        final_calibration.baseline_sha256,
    ) != (
        evidence.placement_id,
        evidence.bank_signature,
        evidence.descriptor_sha256,
        evidence.baseline_sha256,
    ):
        raise ValueError("R7 query crossed its sealed final calibration")

    k = final_calibration.global_k
    e_query_value = _e_value_from_rows(
        final_calibration.a_control_aggregate_units,
        evidence.aggregate_units,
        k,
    )
    calibration_values = final_calibration.b_e_values
    # Equality is included deliberately: ties increase p and are conservative.
    numerator = 1 + sum(value <= e_query_value for value in calibration_values)
    denominator = len(calibration_values) + 1
    active = 10 * numerator <= denominator
    selected = tuple(proposals) if active else ()
    if active:
        disposition: Literal["AUTHORIZED", "INACTIVE"] = "AUTHORIZED"
    else:
        disposition = "INACTIVE"
    n = len(final_calibration.a_control_aggregate_units)
    m = len(calibration_values)
    work = R7FlatWorkReceipt(
        allocated_slot_visits=128,
        owner_score_values=384,
        owner_contrast_values=384,
        owner_residual_values=384,
        cell_reductions=64,
        proposal_count=TOP_B,
        pico_conversions=TOP_B,
        query_null_comparisons=n * k,
        presealed_calibration_rows=m,
        integer_product_terms=k,
        final_p_comparisons=m,
        maximum_returned_payloads=TOP_B,
        returned_payloads=len(selected),
        unique_rows_per_owner=len(selected) * WINDOW_ROWS,
        flat_capacity_passed=True,
    )
    values = {
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "bank_signature": field.bank_signature,
        "owner_layers": field.owner_layers,
        "raw_score_sha256": field.raw_score_sha256,
        "contrast_sha256": field.contrast_sha256,
        "baseline_sha256": baseline.baseline_sha256,
        "score_evidence_sha256": evidence.receipt_sha256,
        "a_calibration_sha256": final_calibration.a_calibration_sha256,
        "b_calibration_sha256": final_calibration.b_calibration_sha256,
        "global_depth_sha256": final_calibration.global_depth_sha256,
        "final_calibration_sha256": final_calibration.receipt_sha256,
        "r6_source_sha256": source_sha,
        "global_k": k,
        "e_query": e_query_value,
        "calibration_e_sha256": canonical_sha256(calibration_values),
        "p_numerator": numerator,
        "p_denominator": denominator,
        "proposal_sha256": evidence.proposal_sha256,
        "r6_proposal_sha256": evidence.r6_proposal_sha256,
        "proposal_slot_indices": tuple(row.slot_index for row in proposals),
        "proposal_cell_indices": tuple(row.cell_index for row in proposals),
        "proposal_payload_digests": tuple(
            row.payload_digest for row in proposals
        ),
        "proposal_positions": tuple(row.positions for row in proposals),
        "proposal_aggregate_units": evidence.aggregate_units,
        "selected_slot_indices": tuple(row.slot_index for row in selected),
        "selected_payload_digests": tuple(
            row.payload_digest for row in selected
        ),
        "selected_positions": tuple(row.positions for row in selected),
        "budget": len(selected),
        "active": active,
        "disposition": disposition,
        "work": work,
    }
    return R7Selection(
        **values,
        receipt_sha256=canonical_sha256(
            {"schema_version": SELECTION_SCHEMA, **values}
        ),
    )


def make_transaction_receipt(
    selection: R7Selection,
    *,
    transaction_report: Any,
    fold_floor_output_sha256: str | None = None,
    selected_output_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind an R7 selection to the frozen strict R6 transaction mechanics."""

    r6_source_sha256()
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
        raise ValueError("R7 strict transaction crossed its R6 proposal selection")
    if selection.budget == 0:
        _require_sha256(str(fold_floor_output_sha256), "Fold floor output")
        _require_sha256(str(selected_output_sha256), "selected output")
        if fold_floor_output_sha256 != selected_output_sha256:
            raise ValueError("R7 budget-zero output differs from Fold floor")
    projection = {
        "schema_version": TRANSACTION_SCHEMA,
        "r6_source_sha256": R6_SOURCE_SHA256,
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
    return {"projection": projection, "sha256": canonical_sha256(projection)}


__all__ = [
    "BroadCountOutcome",
    "CANDIDATE_DEPTHS",
    "DepthCandidateMetrics",
    "DepthSelectionReport",
    "DevelopmentDecisionRow",
    "DevelopmentEvidenceSeal",
    "FinalConformalCalibration",
    "GlobalDepthSeal",
    "MechanicsFirewallSeal",
    "NullCalibration",
    "OwnerHubBaseline",
    "PICO_SCALE",
    "Proposal",
    "ProvisionalAuthorization",
    "R6_SOURCE_SHA256",
    "R7FlatWorkReceipt",
    "R7Selection",
    "RankThresholds",
    "ScoreEvidence",
    "ScoreField",
    "SlotScore",
    "a_only_loo_authorization",
    "aggregate_to_pico",
    "assert_disjoint_calibrations",
    "canonical_score_evidence",
    "e_value",
    "fit_null_calibration",
    "fit_owner_hub_baseline",
    "make_r6_transaction_receipt",
    "make_transaction_receipt",
    "matched_random_selection",
    "proposal_list",
    "r6_source_receipt",
    "r6_source_sha256",
    "score_evidence",
    "seal_development_evidence",
    "seal_final_calibration",
    "seal_mechanics_firewall",
    "select_global_depth",
    "select_payloads",
]
