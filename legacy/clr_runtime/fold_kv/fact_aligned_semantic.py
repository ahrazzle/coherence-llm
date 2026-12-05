"""Fact-aligned fixed-capacity carriers for broad semantic unfolding.

The original semantic bank chunks the folded prefix chronologically and then
retains a two-payload coreset.  That is flat, but a resident fact can disappear
from the candidate surface when none of its chronological windows survives.

This controller installs one deterministic 32-row carrier for every fact that
intersects the folded prefix.  Remaining cells receive unattributed filler
windows.  The query still scans exactly 128 allocated slots, while candidate
identity is carried explicitly instead of inferred from a dominant overlap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

import torch

from . import semantic_unfold as semantic


SCHEMA = "fold-fact-aligned-semantic-carriers/v1"


def _canonical_sha256(value: Any) -> str:
    payload = (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False,
            sort_keys=True, separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class FactCarrierPlanRow:
    cell_index: int
    kind: str
    fact_id: str | None
    fact_index: int | None
    fact_lo: int | None
    fact_hi: int | None
    window_start: int
    window_stop: int


def build_fact_carrier_plan(
    spans: Sequence[Mapping[str, Any]],
    *,
    folded_start: int,
    folded_stop: int,
) -> tuple[FactCarrierPlanRow, ...]:
    """Return exactly 64 deterministic cells over the folded prefix."""

    start, stop = int(folded_start), int(folded_stop)
    if start < 0 or stop - start < semantic.WINDOW_ROWS:
        raise ValueError("fact carriers require at least one folded 32-row window")
    normalized = []
    for raw in spans:
        if set(raw) != {"fact_index", "fact_id", "lo", "hi"}:
            raise ValueError("fact carrier span schema drifted")
        fact_index = int(raw["fact_index"])
        fact_id = str(raw["fact_id"])
        lo, hi = int(raw["lo"]), int(raw["hi"])
        if fact_index < 0 or not fact_id or lo < 0 or hi <= lo:
            raise ValueError("fact carrier span is invalid")
        normalized.append((fact_index, fact_id, lo, hi))
    if (
        len({row[0] for row in normalized}) != len(normalized)
        or len({row[1] for row in normalized}) != len(normalized)
    ):
        raise ValueError("fact carrier spans repeat identity")

    carriers = []
    maximum_start = stop - semantic.WINDOW_ROWS
    for fact_index, fact_id, lo, hi in sorted(normalized):
        clipped_lo, clipped_hi = max(lo, start), min(hi, stop)
        if clipped_hi <= clipped_lo:
            continue
        midpoint_start = (
            clipped_lo + clipped_hi - semantic.WINDOW_ROWS
        ) // 2
        window_start = min(max(midpoint_start, start), maximum_start)
        carriers.append(FactCarrierPlanRow(
            cell_index=len(carriers), kind="fact", fact_id=fact_id,
            fact_index=fact_index, fact_lo=lo, fact_hi=hi,
            window_start=window_start,
            window_stop=window_start + semantic.WINDOW_ROWS,
        ))
    if not carriers or len(carriers) > semantic.CELL_SLOTS:
        raise ValueError("folded fact count left the fixed 64-cell carrier budget")
    if len({row.window_start for row in carriers}) != len(carriers):
        raise ValueError("fact carrier windows collide")

    used_starts = {row.window_start for row in carriers}
    for candidate_start in range(start, maximum_start + 1):
        if len(carriers) == semantic.CELL_SLOTS:
            break
        if candidate_start in used_starts:
            continue
        carriers.append(FactCarrierPlanRow(
            cell_index=len(carriers), kind="filler", fact_id=None,
            fact_index=None, fact_lo=None, fact_hi=None,
            window_start=candidate_start,
            window_stop=candidate_start + semantic.WINDOW_ROWS,
        ))
        used_starts.add(candidate_start)
    if len(carriers) != semantic.CELL_SLOTS:
        raise ValueError("fact carrier plan could not fill all 64 cells")
    return tuple(carriers)


class FactAlignedSemanticUnfoldController(semantic.SemanticUnfoldController):
    """Semantic controller whose prefill bank has explicit fact carriers."""

    def __init__(
        self,
        *,
        spans: Sequence[Mapping[str, Any]],
        owner_layers: Sequence[int] = semantic.OWNER_LAYERS,
    ) -> None:
        super().__init__(owner_layers=owner_layers)
        self._carrier_spans = tuple(dict(row) for row in spans)
        self._carrier_manifest: tuple[dict[str, Any], ...] = ()

    @property
    def carrier_manifest(self) -> tuple[dict[str, Any], ...]:
        return self._carrier_manifest

    @property
    def carrier_manifest_sha256(self) -> str:
        return _canonical_sha256(list(self._carrier_manifest))

    def ingest_prefill(
        self,
        keys_by_owner: Mapping[int, torch.Tensor],
        values_by_owner: Mapping[int, torch.Tensor],
        positions_by_owner: Mapping[int, torch.Tensor],
    ) -> int:
        if self.bank.total_mass != 0 or self._carrier_manifest:
            raise RuntimeError("fact-aligned prefill cannot append twice")
        required = set(self.owner_layers)
        for name, values in (
            ("keys", keys_by_owner),
            ("values", values_by_owner),
            ("positions", positions_by_owner),
        ):
            if set(values) != required:
                raise ValueError(f"{name} owners must be exactly {self.owner_layers}")

        canonical_positions = {
            owner: semantic._canonical_positions(positions_by_owner[owner])
            for owner in self.owner_layers
        }
        reference = canonical_positions[self.owner_layers[0]]
        if reference.numel() < semantic.WINDOW_ROWS:
            raise ValueError("fact-aligned prefill is shorter than one payload")
        if any(
            not torch.equal(canonical_positions[owner], reference)
            for owner in self.owner_layers[1:]
        ):
            raise ValueError("fact-aligned prefill positions crossed owners")
        if not torch.equal(
            reference[1:] - reference[:-1],
            torch.ones(reference.numel() - 1, dtype=torch.int64),
        ):
            raise ValueError("fact-aligned prefill positions must be contiguous")

        keys, values = {}, {}
        for owner in self.owner_layers:
            key = semantic._cpu_float32(keys_by_owner[owner])
            value = semantic._cpu_float32(values_by_owner[owner])
            if key.ndim != 3 or value.shape != key.shape:
                raise ValueError("fact-aligned owner K/V must match [n_kv, rows, d]")
            if key.shape[1] != reference.numel():
                raise ValueError("fact-aligned K/V rows crossed positions")
            keys[owner], values[owner] = key, value

        folded_start = int(reference[0])
        folded_stop = int(reference[-1]) + 1
        plan = build_fact_carrier_plan(
            self._carrier_spans,
            folded_start=folded_start,
            folded_stop=folded_stop,
        )
        manifest = []
        for row in plan:
            lo = row.window_start - folded_start
            hi = row.window_stop - folded_start
            positions = reference[lo:hi]
            payload = semantic.SemanticPayload.from_owner_rows(
                {owner: keys[owner][:, lo:hi, :] for owner in self.owner_layers},
                {owner: values[owner][:, lo:hi, :] for owner in self.owner_layers},
                {owner: positions for owner in self.owner_layers},
                owner_layers=self.owner_layers,
            )
            self.bank.append(payload)
            manifest.append({
                **asdict(row),
                "payload_digest": payload.digest,
            })
        if (
            self.bank.live_cells != semantic.CELL_SLOTS
            or self.bank.live_payloads != semantic.CELL_SLOTS
            or self.bank.total_mass != semantic.CELL_SLOTS
        ):
            raise RuntimeError("fact-aligned bank left the fixed 64-cell surface")
        self._carrier_manifest = tuple(manifest)
        self._last_ingested_position = int(reference[-1])
        return len(manifest)


__all__ = [
    "FactAlignedSemanticUnfoldController",
    "FactCarrierPlanRow",
    "SCHEMA",
    "build_fact_carrier_plan",
]
