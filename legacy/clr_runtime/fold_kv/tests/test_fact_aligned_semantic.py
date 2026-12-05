from __future__ import annotations

import pytest
import torch

from clr_runtime.fold_kv import semantic_unfold as semantic
from clr_runtime.fold_kv.fact_aligned_semantic import (
    FactAlignedSemanticUnfoldController,
    build_fact_carrier_plan,
)


def _spans() -> list[dict[str, int | str]]:
    return [
        {
            "fact_index": index,
            "fact_id": f"fact-{index:02d}",
            "lo": index * 64 + 8,
            "hi": index * 64 + 24,
        }
        for index in range(64)
    ]


def test_plan_assigns_every_folded_fact_once_and_fills_fixed_cells():
    folded_stop = 61 * 64
    plan = build_fact_carrier_plan(
        _spans(), folded_start=0, folded_stop=folded_stop
    )
    facts = [row for row in plan if row.kind == "fact"]
    fillers = [row for row in plan if row.kind == "filler"]
    assert len(plan) == semantic.CELL_SLOTS == 64
    assert len(facts) == 61 and len(fillers) == 3
    assert {row.fact_id for row in facts} == {
        f"fact-{index:02d}" for index in range(61)
    }
    assert [row.cell_index for row in plan] == list(range(64))
    assert len({row.window_start for row in plan}) == 64
    assert all(
        row.window_stop - row.window_start == semantic.WINDOW_ROWS
        and 0 <= row.window_start < row.window_stop <= folded_stop
        for row in plan
    )


def test_controller_builds_one_payload_per_cell_and_keeps_128_visit_scan():
    folded_stop = 61 * 64
    controller = FactAlignedSemanticUnfoldController(spans=_spans())
    positions = torch.arange(folded_stop, dtype=torch.int64)
    keys = {}
    values = {}
    for offset, owner in enumerate(semantic.OWNER_LAYERS):
        base = torch.arange(folded_stop * 4, dtype=torch.float32).view(
            1, folded_stop, 4
        )
        keys[owner] = torch.sin((base + offset * 17) * 0.001)
        values[owner] = torch.cos((base + offset * 29) * 0.001)
    appended = controller.ingest_prefill(
        keys, values,
        {owner: positions for owner in semantic.OWNER_LAYERS},
    )
    manifest = controller.carrier_manifest
    assert appended == 64
    assert controller.bank.live_cells == 64
    assert controller.bank.live_payloads == 64
    assert len(manifest) == 64
    assert len({row["payload_digest"] for row in manifest}) == 64
    assert sum(row["kind"] == "fact" for row in manifest) == 61
    assert len(controller.carrier_manifest_sha256) == 64
    assert int(controller.carrier_manifest_sha256, 16) >= 0

    query = {
        owner: torch.ones(semantic.QUERY_TAIL_ROWS, 1, 4)
        for owner in semantic.OWNER_LAYERS
    }
    field = controller.bank.scan(
        query, {owner: 1 for owner in semantic.OWNER_LAYERS}
    )
    assert field.slot_visits == semantic.ALLOCATED_PAYLOAD_SLOTS == 128
    assert len(field.slots) == 128
    assert sum(slot.eligible for slot in field.slots) == 64
    assert {slot.cell_slot for slot in field.slots if slot.eligible} == set(
        range(64)
    )


def test_plan_rejects_repeated_identity_and_capacity_overflow():
    repeated = _spans()
    repeated[1]["fact_id"] = repeated[0]["fact_id"]
    with pytest.raises(ValueError, match="repeat identity"):
        build_fact_carrier_plan(
            repeated, folded_start=0, folded_stop=61 * 64
        )
    overflow = _spans() + [{
        "fact_index": 64, "fact_id": "fact-64", "lo": 4096, "hi": 4112,
    }]
    with pytest.raises(ValueError, match="64-cell"):
        build_fact_carrier_plan(
            overflow, folded_start=0, folded_stop=64 * 64 + 32
        )
