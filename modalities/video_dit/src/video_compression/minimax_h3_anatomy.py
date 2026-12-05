"""Deterministic aggregation for bounded MiniMax-H3 A1 anatomy scalars."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Iterable, Mapping

from .adapters.minimax_h3 import H3_HEADS_PER_SITE
from .minimax_h3_a1 import H3_A1_TIMESTEPS, H3_A1_WINDOWS
from .minimax_h3_laws import H3EligibilityCell, H3NoiseWindow, nominate_h3_head
from .minimax_h3_runtime import H3_POST_SDPA_SITE_CONTRACTS


class H3AnatomyError(ValueError):
    """A1 scalar evidence is incomplete, duplicated, or nonfinite."""


_METRICS = (
    "signed_sum",
    "absolute_sum",
    "projected_sq_sum",
    "head_sq_sum",
    "phase_x_sum",
    "phase_y_sum",
)


def _finite(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise H3AnatomyError("H3 A1 scalar is nonfinite")
    return float(value)


def build_h3_a1_atlas(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    values = tuple(dict(row) for row in rows)
    site_laws = {row.site.name: row.stack for row in H3_POST_SDPA_SITE_CONTRACTS}
    expected_count = 204_288
    if len(values) != expected_count:
        raise H3AnatomyError("H3 A1 raw rank cell count drifted")
    keyed: dict[tuple[str, int, str, int, int], dict[str, object]] = {}
    for row in values:
        required = {
            "site_id", "stack", "head_index", "modality", "step_index",
            "timestep", "rank", "row_count", *_METRICS,
        }
        if set(row) != required:
            raise H3AnatomyError("H3 A1 row schema drifted")
        site = row["site_id"]
        stack = row["stack"]
        head = row["head_index"]
        modality = row["modality"]
        step = row["step_index"]
        rank = row["rank"]
        count = row["row_count"]
        if (
            type(site) is not str or site_laws.get(site) != stack
            or type(head) is not int or not 0 <= head < H3_HEADS_PER_SITE
            or type(step) is not int or not 0 <= step < len(H3_A1_TIMESTEPS)
            or type(rank) is not int or rank not in range(4)
            or row["timestep"] != H3_A1_TIMESTEPS[step]
        ):
            raise H3AnatomyError("H3 A1 address or trajectory drifted")
        allowed_modalities = ("text",) if stack == "text_refiner" else ("video", "text", "audio")
        expected_rows = 16 if stack == "text_refiner" else {"video": 8, "text": 4, "audio": 4}.get(modality)
        if modality not in allowed_modalities or count != expected_rows:
            raise H3AnatomyError("H3 A1 modality row geometry drifted")
        for metric in _METRICS:
            row[metric] = _finite(row[metric])
        if row["absolute_sum"] + 1e-9 < abs(row["signed_sum"]):
            raise H3AnatomyError("H3 A1 cancellation bound crossed")
        key = (site, head, modality, step, rank)
        if key in keyed:
            raise H3AnatomyError("H3 A1 duplicate raw rank cell")
        keyed[key] = row

    aggregate_cells: dict[tuple[str, int], list[H3EligibilityCell]] = {}
    aggregate_metrics: list[dict[str, object]] = []
    for contract in H3_POST_SDPA_SITE_CONTRACTS:
        site = contract.site.name
        modalities = ("text",) if contract.stack == "text_refiner" else ("video", "text", "audio")
        for head in range(H3_HEADS_PER_SITE):
            for modality in modalities:
                for step, timestep in enumerate(H3_A1_TIMESTEPS):
                    rank_rows = [keyed[(site, head, modality, step, rank)] for rank in range(4)]
                    if contract.stack == "text_refiner":
                        reference = tuple(rank_rows[0][metric] for metric in _METRICS)
                        if any(tuple(row[metric] for metric in _METRICS) != reference for row in rank_rows[1:]):
                            raise H3AnatomyError("replicated H3 text-refiner scalars diverged across ranks")
                        selected = rank_rows[:1]
                    else:
                        selected = rank_rows
                    row_count = sum(int(row["row_count"]) for row in selected)
                    sums = {metric: math.fsum(float(row[metric]) for row in selected) for metric in _METRICS}
                    signed = sums["signed_sum"] / row_count
                    absolute = sums["absolute_sum"] / row_count
                    phase_norm = math.hypot(sums["phase_x_sum"], sums["phase_y_sum"])
                    phase_defined = phase_norm >= 1e-12
                    phase_cos = sums["phase_x_sum"] / phase_norm if phase_defined else 1.0
                    phase_sin = sums["phase_y_sum"] / phase_norm if phase_defined else 0.0
                    cell = H3EligibilityCell(
                        site_id=site,
                        head_index=head,
                        modality=modality,
                        noise_window=H3NoiseWindow(H3_A1_WINDOWS[step]),
                        step_index=step,
                        signed_eligibility=signed,
                        absolute_eligibility=absolute,
                        phase_cos=phase_cos,
                        phase_sin=phase_sin,
                    )
                    aggregate_cells.setdefault((site, head), []).append(cell)
                    aggregate_metrics.append({
                        "absolute_eligibility": absolute,
                        "head_index": head,
                        "head_rms": math.sqrt(sums["head_sq_sum"] / (row_count * 128)),
                        "modality": modality,
                        "noise_window": H3_A1_WINDOWS[step],
                        "phase_cos": phase_cos,
                        "phase_defined": phase_defined,
                        "phase_sin": phase_sin,
                        "projected_signal_rms": math.sqrt(sums["projected_sq_sum"] / (row_count * 5376)),
                        "row_count": row_count,
                        "signed_eligibility": signed,
                        "site_id": site,
                        "step_index": step,
                        "timestep": timestep,
                    })

    heads = []
    counts = {"dead_like": 0, "oscillator_like": 0, "active_or_mixed": 0}
    for contract in H3_POST_SDPA_SITE_CONTRACTS:
        modalities = ("text",) if contract.stack == "text_refiner" else ("video", "text", "audio")
        for head in range(H3_HEADS_PER_SITE):
            result = nominate_h3_head(
                aggregate_cells[(contract.site.name, head)], present_modalities=modalities
            )
            role = result.nomination.value
            counts[role] += 1
            heads.append({
                "correlational_only": True,
                "head_index": head,
                "may_authorize_pruning": False,
                "nomination": role,
                "partitions": [asdict(partition) for partition in result.partitions],
                "site_id": contract.site.name,
                "stack": contract.stack,
                "tau": result.tau,
            })
    if len(heads) != 2912 or len(aggregate_metrics) != 51_072 or sum(counts.values()) != 2912:
        raise H3AnatomyError("H3 A1 aggregate roster drifted")
    return {
        "authority": {"causal_anatomy": False, "pruning": False, "speed": False},
        "cell_count": len(aggregate_metrics),
        "cells": aggregate_metrics,
        "head_count": len(heads),
        "heads": heads,
        "nomination_counts": counts,
        "raw_rank_cell_count": len(values),
        "schema_version": "video-compression/minimax-h3-a1-atlas/v1",
        "status": "CORRELATIONAL_ANATOMY_COMPLETE_NO_REMOVAL_AUTHORITY",
    }


__all__ = ["H3AnatomyError", "build_h3_a1_atlas"]
