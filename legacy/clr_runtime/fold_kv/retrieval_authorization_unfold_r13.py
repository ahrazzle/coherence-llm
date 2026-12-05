"""Exploratory coherence evidence over frozen Fold R6 score fields.

R13 does not alter R6 retrieval.  It expands the evidence surface that R7/R12
collapsed to eight aggregate amplitudes: all 64 cell winners, their three
owner residuals, independent owner councils, and the rank-eight boundary.
Every floating-point value is sealed as a signed integer pico-unit so the
feature record can be replayed without a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

from . import retrieval_authorization_unfold_r6 as r6
from . import retrieval_authorization_unfold_r7 as r7


SCHEMA_VERSION = "fold-retrieval-authorization-unfold-r13/exploratory-v1"
FIELD_EVIDENCE_SCHEMA = f"{SCHEMA_VERSION}/field-evidence"
CELL_COUNT = 64
OWNER_COUNT = 3


@dataclass(frozen=True)
class CellWinner:
    aggregate_rank: int
    slot_index: int
    cell_index: int
    payload_digest: str
    positions: tuple[int, ...]
    aggregate_units: int
    owner_units: tuple[int, ...]
    owner_ranks: tuple[int, ...]


def _winner_rows(
    field: r6.R6ScoreField,
    baseline: r6.OwnerHubBaseline,
) -> tuple[tuple[float, str, r6.R6SlotScore, tuple[float, ...]], ...]:
    """Return the exact R6 winner from every cell in aggregate order."""

    residuals = r6.residual_rows(field, baseline)
    candidates: list[tuple[float, str, r6.R6SlotScore, tuple[float, ...]]] = []
    for cell_index in range(CELL_COUNT):
        cell_rows: list[
            tuple[float, str, r6.R6SlotScore, tuple[float, ...]]
        ] = []
        for slot in field.slots[cell_index * 2:(cell_index + 1) * 2]:
            if not slot.eligible:
                continue
            owner_values = tuple(
                float(value) for value in residuals[slot.slot_index]
            )
            aggregate = math.fsum(owner_values) / len(owner_values)
            cell_rows.append((aggregate, slot.payload_digest, slot, owner_values))
        if not cell_rows:
            raise ValueError("R13 found an empty live cell")
        candidates.append(min(cell_rows, key=lambda row: (-row[0], row[1])))
    candidates.sort(key=lambda row: (-row[0], row[1]))
    return tuple(candidates)


def all_cell_winners(
    field: r6.R6ScoreField,
    baseline: r6.OwnerHubBaseline,
) -> tuple[CellWinner, ...]:
    """Expand the frozen R6 top-eight ordering to all 64 cell winners."""

    rows = _winner_rows(field, baseline)
    owner_rank_maps: list[dict[str, int]] = []
    for owner in range(OWNER_COUNT):
        ordered = sorted(rows, key=lambda row: (-row[3][owner], row[1]))
        owner_rank_maps.append(
            {digest: rank for rank, (_, digest, _, _) in enumerate(ordered, 1)}
        )
    winners = tuple(
        CellWinner(
            aggregate_rank=rank,
            slot_index=slot.slot_index,
            cell_index=slot.cell_index,
            payload_digest=digest,
            positions=slot.positions,
            aggregate_units=r7.aggregate_to_pico(float(aggregate)),
            owner_units=tuple(r7.aggregate_to_pico(value) for value in owners),
            owner_ranks=tuple(index[digest] for index in owner_rank_maps),
        )
        for rank, (aggregate, digest, slot, owners) in enumerate(rows, 1)
    )
    frozen = r6.proposal_list(field, baseline)
    if tuple(row.payload_digest for row in winners[:r6.TOP_B]) != tuple(
        row.payload_digest for row in frozen
    ):
        raise RuntimeError("R13 expansion changed the frozen R6 top eight")
    return winners


def _mean_round(values: Sequence[int]) -> int:
    if not values:
        raise ValueError("cannot average an empty integer sequence")
    total = sum(values)
    sign = -1 if total < 0 else 1
    magnitude = abs(total)
    quotient, remainder = divmod(magnitude, len(values))
    if 2 * remainder > len(values) or (
        2 * remainder == len(values) and quotient % 2 == 1
    ):
        quotient += 1
    return sign * quotient


def field_features(winners: Sequence[CellWinner]) -> dict[str, Any]:
    """Derive exact fixed-work council features from one 64-winner field."""

    if len(winners) != CELL_COUNT or tuple(
        row.aggregate_rank for row in winners
    ) != tuple(range(1, CELL_COUNT + 1)):
        raise ValueError("R13 features require 64 aggregate-ordered winners")
    council = tuple(winners[:r6.TOP_B])
    field = tuple(winners[r6.TOP_B:])
    owner_top_sets = [
        {
            row.payload_digest
            for row in winners
            if row.owner_ranks[owner] <= r6.TOP_B
        }
        for owner in range(OWNER_COUNT)
    ]
    overlaps = tuple(
        len(owner_top_sets[left] & owner_top_sets[right])
        for left, right in ((0, 1), (0, 2), (1, 2))
    )
    return {
        "aggregate_rank8_rank9_margin_units": (
            council[-1].aggregate_units - field[0].aggregate_units
        ),
        "aggregate_council_mean_units": _mean_round(
            [row.aggregate_units for row in council]
        ),
        "aggregate_field_mean_units": _mean_round(
            [row.aggregate_units for row in field]
        ),
        "aggregate_council_field_margin_units": _mean_round(
            [row.aggregate_units for row in council]
        ) - _mean_round([row.aggregate_units for row in field]),
        "owner_top8_pair_overlaps": overlaps,
        "owner_top8_overlap_sum": sum(overlaps),
        "council_soft_quorum_counts": tuple(
            sum(value > 0 for value in row.owner_units) for row in council
        ),
        "council_soft_quorum_sum": sum(
            sum(value > 0 for value in row.owner_units) for row in council
        ),
        "council_owner_rank_sums": tuple(
            sum(row.owner_ranks[owner] for row in council)
            for owner in range(OWNER_COUNT)
        ),
        "council_owner_dispersion_units": tuple(
            max(row.owner_units) - min(row.owner_units) for row in council
        ),
        "owner_rank8_rank9_margin_units": tuple(
            sorted(
                (row.owner_units[owner], row.payload_digest) for row in winners
            )[-8][0]
            - sorted(
                (row.owner_units[owner], row.payload_digest) for row in winners
            )[-9][0]
            for owner in range(OWNER_COUNT)
        ),
    }


def canonical_field_evidence(
    field: r6.R6ScoreField,
    baseline: r6.OwnerHubBaseline,
) -> dict[str, Any]:
    winners = all_cell_winners(field, baseline)
    projection: dict[str, Any] = {
        "schema_version": FIELD_EVIDENCE_SCHEMA,
        "placement_id": field.placement_id,
        "query_id": field.query_id,
        "bank_signature": field.bank_signature,
        "descriptor_sha256": field.descriptor_sha256,
        "raw_score_sha256": field.raw_score_sha256,
        "contrast_sha256": field.contrast_sha256,
        "baseline_sha256": baseline.baseline_sha256,
        "owner_layers": list(field.owner_layers),
        "owner_raw_score_units": [
            [None if value is None else r7.aggregate_to_pico(float(value)) for value in slot.owner_raw_scores]
            for slot in field.slots
        ],
        "cell_winners": [asdict(row) for row in winners],
        "features": field_features(winners),
        "frozen_r6_top8_sha256": r7.canonical_sha256(
            [asdict(row) for row in r6.proposal_list(field, baseline)]
        ),
        "r6_source_sha256": r7.r6_source_sha256(),
    }
    return {**projection, "receipt_sha256": r7.canonical_sha256(projection)}


def verify_field_evidence(value: Mapping[str, Any]) -> None:
    projection = dict(value)
    receipt = projection.pop("receipt_sha256", None)
    if projection.get("schema_version") != FIELD_EVIDENCE_SCHEMA:
        raise ValueError("R13 field evidence schema drifted")
    if receipt != r7.canonical_sha256(projection):
        raise ValueError("R13 field evidence receipt drifted")
    if len(projection.get("owner_raw_score_units", ())) != 128:
        raise ValueError("R13 raw owner field count drifted")
    if len(projection.get("cell_winners", ())) != CELL_COUNT:
        raise ValueError("R13 cell winner count drifted")
