"""Measured compression anatomy with a fail-closed, versioned scan contract.

The production absolute-cosine heuristic is NOT the published EXP-98 signed,
persistent, bridge-protected detector. Candidate labels do not certify ablation
safety. Two calibration passes collect layer and individual head measurements.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from clr_optimize.model_info import ModelInfo


PRODUCTION_POLICY = "absolute-mean-write-residual-cosine/tier-protected/v2"


class AnatomyMeasurementError(ValueError):
    """Incomplete or incompatible measurements may not authorize pruning."""


@dataclass
class AnatomyResult:
    profile: list[dict]
    dead_heads: list[dict]
    tiers: dict[str, list[tuple[int, int]]]
    scan_time: float
    layer_data: dict[int, dict] = field(default_factory=dict)
    head_measurements: list[dict] = field(default_factory=list)
    measurement_contract: dict = field(default_factory=dict)


def _weight_out_in(module):
    """Normalize supported layouts; never infer layout from a square shape."""
    if isinstance(module, torch.nn.Linear):
        return module.weight.detach().float()
    if isinstance(module, Conv1D):
        return module.weight.detach().float().T
    raise AnatomyMeasurementError(
        f"Unsupported output projection layout: {type(module).__name__}; "
        "supply an audited head-write adapter before pruning"
    )


def _calibrate(model, batches, device, handles, before_batch=None, after_batch=None):
    """Restore hooks and each module's original training flag even on failure."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                if before_batch is not None:
                    before_batch()
                model(input_ids=batch.to(device), use_cache=False, return_dict=True)
                if after_batch is not None:
                    after_batch()
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training


def _require_coverage(samples, expected, batches, label):
    bad = [key for key in expected if len(samples.get(key, ())) != batches]
    if bad:
        raise AnatomyMeasurementError(
            f"Incomplete {label} coverage: {len(bad)}/{len(expected)} entries do not have "
            f"exactly {batches} observations; first entries: {bad[:8]}. "
            "Missing measurements are unknown, not dead."
        )


def _batch_coverage_check(samples, expected, label):
    """Reject a missing/duplicate call now; totals cannot compensate across batches."""
    completed = 0

    def check():
        nonlocal completed
        completed += 1
        _require_coverage(samples, expected, completed, label)

    return check


def scan(
    model,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    phase_a_path: str | Path | None = None,
    n_scan_batches: int = 8,
) -> AnatomyResult:
    """Collect finite, complete calibration measurements before classifying heads.

    Both layer and head statistics are equal-batch means over the selected
    calibration batches. The existing absolute-cosine policy and tier boundaries
    remain unchanged; the version changes because measurement semantics are fixed.
    Cached Phase A labels are explicitly marked as an external policy and require
    complete unique head coverage and finite observed cosines.
    """
    if n_scan_batches <= 0 or not cal_batches:
        raise AnatomyMeasurementError("Nonempty calibration and positive n_scan_batches required")
    batches = list(cal_batches[:n_scan_batches])
    layers = list(info.layer_list)
    n_layers = info.n_layers
    if not layers or len(layers) != n_layers:
        raise AnatomyMeasurementError("Model layer inventory is empty or inconsistent")
    layer_n_heads = {i: info.get_num_heads(layer) for i, layer in enumerate(layers)}
    layer_head_dims = {i: info.get_head_dim(layer) for i, layer in enumerate(layers)}
    if any(v <= 0 for v in (*layer_n_heads.values(), *layer_head_dims.values())):
        raise AnatomyMeasurementError("Head counts and dimensions must be positive")
    if not math.isfinite(info.tau) or info.tau <= 0:
        raise AnatomyMeasurementError("Finite positive death threshold required")
    expected_heads = {(i, h) for i in range(n_layers) for h in range(layer_n_heads[i])}
    print("\nSTAGE 1: ANATOMY SCAN (complete finite measurements required)")
    started = time.perf_counter()

    layer_samples = defaultdict(list)
    cache = {}
    handles = []
    for idx, layer in enumerate(layers):
        def _pre(mod, inp, idx=idx):
            cache[idx] = inp[0].detach().clone()

        def _post(mod, inp, out, idx=idx):
            hidden = out[0] if isinstance(out, tuple) else out
            hidden = hidden.detach().float()
            residual = cache[idx].to(hidden.device).float()
            if hidden.shape != residual.shape:
                raise AnatomyMeasurementError(f"Layer {idx} residual shape mismatch")
            delta = hidden - residual
            cosine = F.cosine_similarity(delta, residual, dim=-1, eps=1e-8)
            rate = delta.norm(dim=-1) / residual.norm(dim=-1).clamp(min=1e-8)
            observation = {"elig": float(cosine.mean()), "rate": float(rate.mean())}
            if not all(math.isfinite(value) for value in observation.values()):
                raise AnatomyMeasurementError(f"Nonfinite layer measurement at {idx}")
            layer_samples[idx].append(observation)

        handles.append(layer.register_forward_pre_hook(_pre))
        handles.append(layer.register_forward_hook(_post))
    _calibrate(model, batches, device, handles, cache.clear,
               _batch_coverage_check(layer_samples, list(range(n_layers)), "layer"))
    _require_coverage(layer_samples, list(range(n_layers)), len(batches), "layer")
    layer_data = {
        i: {"elig": statistics.fmean(r["elig"] for r in layer_samples[i]),
            "rate": statistics.fmean(r["rate"] for r in layer_samples[i]),
            "batches": len(layer_samples[i])}
        for i in range(n_layers)
    }

    head_measurements = []
    cached_sha = None
    if phase_a_path is not None:
        raw = Path(phase_a_path).read_bytes()
        cached_sha = hashlib.sha256(raw).hexdigest()
        cached = json.loads(raw)["head_couplings"]
        seen = set()
        for row in cached:
            key = (row["layer"], row["head"])
            if key not in expected_heads or key in seen:
                raise AnatomyMeasurementError(f"Unexpected/duplicate cached head {key}")
            seen.add(key)
            cosine = row.get("mean_cosine")
            if (not isinstance(cosine, (float, int)) or not math.isfinite(cosine)
                    or not -1.000001 <= cosine <= 1.000001 or "regime" not in row):
                raise AnatomyMeasurementError(f"Missing/nonfinite/invalid cached measurement {key}")
            head_measurements.append({
                "layer": key[0], "head": key[1], "mean_cosine": float(cosine),
                "dead_candidate": row["regime"] == "dead", "source": "external-phase-a",
            })
        if seen != expected_heads:
            raise AnatomyMeasurementError("Incomplete cached head coverage; missing is not dead")
        policy = "external-phase-a-regime/unverified-policy/v1"
    else:
        # Resolve all adapters before attaching hooks, preventing setup hook leaks.
        projections = {}
        for idx, layer in enumerate(layers):
            projection = info.get_o_proj(layer)
            if projection is None:
                raise AnatomyMeasurementError(f"No output projection for layer {idx}")
            weight = _weight_out_in(projection)
            if weight.ndim != 2 or weight.shape[1] != layer_n_heads[idx] * layer_head_dims[idx]:
                raise AnatomyMeasurementError(f"Head/projection dimension mismatch at layer {idx}")
            projections[idx] = projection
        del weight

        head_samples = defaultdict(list)
        pre_residuals = {}
        handles = []
        for idx, layer in enumerate(layers):
            def _capture_pre(mod, inp, idx=idx):
                pre_residuals[idx] = inp[0].detach().clone()

            def _capture_oproj(mod, inp, out, idx=idx, hd=layer_head_dims[idx]):
                if not inp or idx not in pre_residuals:
                    raise AnatomyMeasurementError(f"Missing head input/receiver at layer {idx}")
                attention = inp[0].detach().float()
                residual = pre_residuals[idx].to(attention.device).float()
                weight = _weight_out_in(mod)
                if (attention.shape[:-1] != residual.shape[:-1]
                        or attention.shape[-1] != weight.shape[1]
                        or residual.shape[-1] != weight.shape[0]):
                    raise AnatomyMeasurementError(f"Head/receiver shape mismatch at layer {idx}")
                for head in range(layer_n_heads[idx]):
                    start, end = head * hd, (head + 1) * hd
                    signal = attention[..., start:end] @ weight[:, start:end].T
                    cosine = float(F.cosine_similarity(signal, residual, dim=-1, eps=1e-8).mean())
                    if not math.isfinite(cosine):
                        raise AnatomyMeasurementError(f"Nonfinite head cosine at {(idx, head)}")
                    head_samples[idx, head].append(cosine)

            handles.append(layer.register_forward_pre_hook(_capture_pre))
            handles.append(projections[idx].register_forward_hook(_capture_oproj))
        _calibrate(model, batches, device, handles, pre_residuals.clear,
                   _batch_coverage_check(head_samples, sorted(expected_heads), "head"))
        _require_coverage(head_samples, sorted(expected_heads), len(batches), "head")
        for (idx, head), samples in sorted(head_samples.items()):
            cosine = statistics.fmean(samples)
            head_measurements.append({
                "layer": idx, "head": head, "mean_cosine": cosine,
                "min_batch_cosine": min(samples), "max_batch_cosine": max(samples),
                "batches": len(samples), "dead_candidate": abs(cosine) < info.tau,
            })
        policy = PRODUCTION_POLICY

    dead_heads = [{"layer": r["layer"], "head": r["head"], "elig": r["mean_cosine"]}
                  for r in head_measurements if r["dead_candidate"]]
    dead_per_layer = defaultdict(int)
    for row in dead_heads:
        dead_per_layer[row["layer"]] += 1
    protected_layers = {0, 1, n_layers - 2, n_layers - 1}
    tiers = {}
    for name, fraction, extra_edge in (
        ("ultra_safe", 0.75, True), ("conservative", 0.50, False), ("aggressive", 0.0, False),
    ):
        protected = protected_layers | ({2, n_layers - 3} if extra_edge else set())
        tiers[name] = [
            (r["layer"], r["head"]) for r in dead_heads
            if r["layer"] not in protected and
            (fraction == 0 or dead_per_layer[r["layer"]] / layer_n_heads[r["layer"]] > fraction)
        ]
    profile = []
    for idx in range(n_layers):
        eligibility, rate = layer_data[idx]["elig"], layer_data[idx]["rate"]
        profile.append({
            "layer": idx, "elig": round(eligibility, 5), "rate": round(rate, 5),
            "elig_rate": round(eligibility / max(rate, 1e-6), 4),
            "I_reason": round(eligibility * rate, 6), "n_dead": dead_per_layer[idx],
            "dead_frac": round(dead_per_layer[idx] / layer_n_heads[idx], 2),
        })
    contract = {
        "schema_version": "compression-anatomy-measurement/v2", "detector_policy": policy,
        "published_exp98_equivalence_claimed": False, "ablation_safety_certified": False,
        "aggregation": "equal-batch-mean", "calibration_batches": len(batches),
        "head_counts": layer_n_heads, "head_dimensions": layer_head_dims,
        "expected_heads": len(expected_heads), "measured_heads": len(head_measurements),
        "coverage_complete": True, "missing_policy": "raise-before-classification",
        "coverage_unit": "exactly-one-observation-per-head-per-batch",
        "threshold": info.tau, "cached_phase_a_sha256": cached_sha,
        "measurement_mode": "eval-with-original-module-modes-restored",
    }
    elapsed = time.perf_counter() - started
    print(f"  Complete head measurements: {len(head_measurements)}/{len(expected_heads)}")
    print(f"  Dead candidates: {len(dead_heads)}; policy={policy}; scan={elapsed:.1f}s")
    for name, heads in tiers.items():
        print(f"  {name}: {len(heads)} candidates (not an ablation-safety certificate)")
    return AnatomyResult(profile, dead_heads, tiers, round(elapsed, 1), layer_data,
                         head_measurements, contract)
