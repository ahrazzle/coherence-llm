#!/usr/bin/env python3
"""Read-only, post-hoc A5 output autopsy. No model loading or provider operations.

Run from any directory; stdout is canonical JSON. All scientific inputs remain
unchanged. Statistics describe one synthetic packed input at three noise probes,
not independent samples, confidence intervals, or a deployment certificate.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from run_minimax_h3_m0_gcp import validate_archive
from video_compression.custody import canonical_json_bytes, canonical_sha256
from video_compression.minimax_h3_a5 import checked_json

RUN = ROOT / "custody/runs/minimax_h3_a5_singapore_20260903_run02"
ARCHIVE_SHA256 = "e5526c35cdc04dd597b75fa5c5d92e752cfd9d594df268d04b58d072d7af088c"
MODALITIES = ("video", "audio")


def vectors(*values):
    arrays = [np.asarray(value, dtype=np.float64) for value in values]
    if (any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in arrays)
            or len({a.shape for a in arrays}) != 1):
        raise ValueError("Autopsy requires finite, equal-length vectors")
    return arrays


def loss_terms(native, floor, output):
    """Exact finite-displacement error identity, not a Taylor approximation.

    T = native-floor, R = output-floor, E = ||T||^2.
    Gain = 2<T,R>/E - ||R_parallel||^2/E - ||R_orthogonal||^2/E.
    Orthogonality here is to the OUTPUT REPAIR TARGET, not to a hidden receiver.
    """
    n, f, o = vectors(native, floor, output)
    target, response = n - f, o - f
    energy = float(target @ target)
    if energy <= 0:
        raise ValueError("Zero fold damage has no normalized repair target")
    alignment = float(target @ response / energy)
    response_energy = float(response @ response / energy)
    parallel = alignment * alignment
    orthogonal = response_energy - parallel
    if orthogonal < -1e-10 * max(1., response_energy):
        raise ValueError("Orthogonal output energy cannot be negative")
    orthogonal = max(0., orthogonal)
    gain = float(1. - ((o - n) @ (o - n)) / energy)
    reconstructed = 2 * alignment - parallel - orthogonal
    if not np.isclose(gain, reconstructed, rtol=1e-10, atol=1e-12):
        raise ValueError("Output loss identity did not close")
    return {
        "linear_gain": 2 * alignment,
        "parallel_cost": parallel,
        "target_orthogonal_cost": orthogonal,
        "actual_gain": gain,
        "target_orthogonal_response_fraction": orthogonal / response_energy if response_energy else 0.,
        "response_to_target_norm": float(np.sqrt(response_energy)),
        "relative_l2_to_native": float(np.linalg.norm(o - n) / max(np.linalg.norm(n), 1e-30)),
        "identity_absolute_error": abs(gain - reconstructed),
    }


def pair_terms(native, floor, first, second, combined):
    """Separate ordinary overlap from nonlinear interaction, in output space."""
    n, f, a, b, ab = vectors(native, floor, first, second, combined)
    target, ra, rb, rab = n-f, a-f, b-f, ab-f
    energy = float(target @ target)
    if energy <= 0:
        raise ValueError("Zero fold damage has no pair normalization")
    additive = ra + rb
    interaction = rab - additive
    ga = loss_terms(n, f, a)["actual_gain"]
    gb = loss_terms(n, f, b)["actual_gain"]
    predicted = loss_terms(n, f, f + additive)["actual_gain"]
    actual = loss_terms(n, f, ab)["actual_gain"]
    overlap_cost = float(2 * (ra @ rb) / energy)
    nonlinear_gain = float((2 * (target-additive) @ interaction - interaction @ interaction) / energy)
    if not np.isclose(actual, ga + gb - overlap_cost + nonlinear_gain, rtol=1e-10, atol=1e-12):
        raise ValueError("Pair loss identity did not close")
    return {"first_gain": ga, "second_gain": gb, "overlap_cost": overlap_cost,
            "additive_predicted_gain": predicted, "nonlinear_gain": nonlinear_gain,
            "actual_gain": actual,
            "relative_interaction_norm": float(np.linalg.norm(interaction) / max(np.linalg.norm(rab), 1e-30)),
            "additive_sign_wrong": bool(predicted * actual < 0)}


def quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Empty or invalid descriptive sample")
    return dict(zip(("minimum", "q25", "median", "q75", "maximum"),
                    map(float, np.quantile(values, (0., .25, .5, .75, 1.))), strict=True))


def file_receipt(path):
    raw = path.read_bytes()
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def load_evidence():
    archive = RUN / "h3-a5-receipts.tar"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Not the frozen A5 run-02 archive")
    manifest = validate_archive(archive, "a5")
    if manifest != json.loads((RUN / "evidence-manifest.json").read_bytes()):
        raise ValueError("A5 archive/manifest mismatch")
    receipt = checked_json((RUN / "run-receipt.json").read_bytes())
    if receipt["status"] != "H3_A5_COMPLETE" or receipt["cleanup_status"] != "EXACT_NAME_ABSENCE_OBSERVED_TWICE":
        raise ValueError("A5 completion or cleanup not confirmed")
    with tarfile.open(archive, "r:") as stream:
        ranks = [checked_json(gzip.decompress(stream.extractfile(f"rank-{i}.json.gz").read()))
                 for i in range(4)]
    return ranks


def analyze(ranks):
    rank = ranks[0]  # The four ranks share identical output vectors: never pool as replicates.
    single_rows, response_motion, steps = [], [], []
    for step in rank["steps"]:
        lead_index = step["summary"]["lead"]["index"]
        lead = step["probes"][lead_index]
        native, floor = step["native"], step["floor"]
        probes = []
        for probe in step["probes"]:
            arms = []
            for arm in probe["arms"]:
                metrics = {m: loss_terms(native[m], floor[m], arm["output"][m]) for m in MODALITIES}
                for m in MODALITIES:
                    if not np.isclose(metrics[m]["actual_gain"], arm["damage"][m]["squared_damage_recovery_fraction"], rtol=1e-10, atol=1e-12):
                        raise ValueError("Autopsy/retained gain mismatch")
                    single_rows.append({"alpha": arm["alpha"], **metrics[m]})
                arms.append({"alpha": arm["alpha"], "metrics": metrics,
                             "minimum_gain": min(metrics[m]["actual_gain"] for m in MODALITIES)})
            probes.append({"cell": probe["cell"], "arms": arms})
            for m in MODALITIES:
                f = np.asarray(floor[m])
                a, b, c = [np.asarray(arm["output"][m])-f for arm in probe["arms"]]
                norms = [np.linalg.norm(x) for x in (a, b, c)]
                if min(norms) <= 0:
                    raise ValueError("Zero response needs a separately specified motion analysis")
                response_motion.append({"double_dose_norm_ratio": float(norms[1]/norms[0]),
                                        "quadruple_dose_norm_ratio": float(norms[2]/norms[1]),
                                        "double_dose_response_cosine": float((a @ b)/(norms[0]*norms[1]))})
        doses, observed_selectors = [], []
        for i, alpha in enumerate((.125, .25, 1.)):
            best = max(range(12), key=lambda j: probes[j]["arms"][i]["minimum_gain"])
            gains = [p["arms"][i]["minimum_gain"] for p in probes]
            doses.append({"alpha": alpha, "both_outputs_improve_count": sum(g > 0 for g in gains),
                          "candidate_count": 12, "best_observed_cell": probes[best]["cell"],
                          "best_observed_minimum_gain": gains[best]})
            if i < 2:
                observed_selectors.append({"select_using_alpha": alpha, "cell": probes[best]["cell"],
                                           "minimum_gain_at_three_doses": [a["minimum_gain"] for a in probes[best]["arms"]]})
        pairs = []
        for pair in step["pairs"]:
            second = next(p for p in step["probes"] if p["cell"] == pair["cell"])
            metrics = {m: pair_terms(native[m], floor[m], lead["arms"][2]["output"][m],
                                    second["arms"][2]["output"][m], pair["output"][m]) for m in MODALITIES}
            pairs.append({"companion": pair["cell"], "metrics": metrics,
                          "original_conditional_choice": pair["cell"] == step["summary"]["conditional_greedy"],
                          "worst_native_relative_l2": max(pair["damage"][m]["relative_l2"] for m in MODALITIES),
                          "both_outputs_improve_over_floor": all(metrics[m]["actual_gain"] > 0 for m in MODALITIES),
                          "both_outputs_improve_over_lead": all(metrics[m]["actual_gain"] > metrics[m]["first_gain"] for m in MODALITIES)})
        controls = [{"direction": c["direction"],
                     "gain": {m: c["damage"][m]["squared_damage_recovery_fraction"] for m in MODALITIES},
                     "beats_full_lead_in_both_outputs": all(c["damage"][m]["relative_l2"] < lead["arms"][2]["damage"][m]["relative_l2"] for m in MODALITIES)}
                    for c in step["controls"]]
        decision = step["summary"]["lead"]
        steps.append({"step_index": step["step_index"], "timestep": step["timestep"],
                      "lead": lead["cell"], "lead_loss_decomposition": probes[lead_index]["arms"],
                      "floor_relative_l2": {m: loss_terms(native[m], floor[m], floor[m])["relative_l2_to_native"] for m in MODALITIES},
                      "original_gate": {**decision, "required_gap_above": 2*decision["empirical_uncertainty"],
                                        "selected_max_secant_disagreement": max(lead["secant"][m]["relative_secant_discrepancy"] for m in MODALITIES),
                                        "candidate_count_passing_two_output_10pct_agreement": sum(all(p["secant"][m]["relative_secant_discrepancy"] <= .1 for m in MODALITIES) for p in step["probes"])},
                      "dose_counts": doses, "posthoc_observed_gain_selectors": observed_selectors,
                      "pairs": pairs, "controls": controls,
                      "native_all_restore_byte_match": step["all_restore_output_sha256"] == step["native_output_sha256"]})
    aggregate = []
    for alpha in (.125, .25, 1.):
        rows = [r for r in single_rows if r["alpha"] == alpha]
        aggregate.append({"alpha": alpha, "cell_output_combinations": len(rows),
                          "positive_directional_term": sum(r["linear_gain"] > 0 for r in rows),
                          "positive_directional_term_but_actual_harm": sum(r["linear_gain"] > 0 and r["actual_gain"] < 0 for r in rows),
                          "target_orthogonal_response_fraction": quantiles([r["target_orthogonal_response_fraction"] for r in rows]),
                          "actual_gain": quantiles([r["actual_gain"] for r in rows])})
    geometry = []
    for modality in ("video", "text", "audio"):
        for component in ("attention_write", "ffn_write"):
            rows = [g["metrics"] for r in ranks for g in r["geometry"] if g["modality"] == modality and g["component"] == component]
            geometry.append({"modality": modality, "component": component, "row_count": len(rows),
                             **{k: quantiles([g[k] for g in rows]) for k in ("tangent_energy_fraction", "phase_resultant", "amplitude_weighted_resultant")}})
    zero_sites = sorted({(g["layer_index"], g["modality"], g["component"]) for r in ranks for g in r["geometry"] if g["metrics"]["write_norm"] == 0})
    native_times = rank["forward_seconds"][6:12] + [rank["forward_seconds"][12+52*i+51] for i in range(3)]
    folded_times = [rank["forward_seconds"][12+52*i+j] for i in range(3) for j in range(51)]
    return {"schema_version": "video-compression/h3-a5-posthoc-autopsy/v1",
            "status": "POSTHOC_DESCRIPTION_NOT_PREREGISTERED_CONFIRMATION",
            "authority": {"may_launch": False, "safe_folding": False, "decoded_quality": False, "speedup": False, "oscillator_realization": False},
            "sample_boundary": {"synthetic_packed_input_templates": 1, "causal_noise_probes": 3,
                                "cells_per_probe": 12, "single_cell_arms": 108, "pair_arms": 33,
                                "direction_control_arms": 6, "independent_rank_replicates": 0,
                                "fresh_heldout": False},
            "single_cell_aggregate": aggregate, "steps": steps,
            "dose_motion": {k: quantiles([r[k] for r in response_motion]) for k in response_motion[0]},
            "pair_output_sign_errors_under_additivity": sum(p["metrics"][m]["additive_sign_wrong"] for s in steps for p in s["pairs"] for m in MODALITIES),
            "pair_output_combinations": 66,
            "maximum_single_loss_identity_absolute_error": max(r["identity_absolute_error"] for r in single_rows),
            "native_hidden_write_geometry": geometry,
            "zero_sampled_write_sites_not_new_dead_head_certificates": [list(s) for s in zero_sites],
            "runtime_not_generation_benchmark": {"model_loop_seconds": rank["elapsed_model_seconds"],
                                                "uninstrumented_native_forwards": len(native_times),
                                                "native_median_seconds": float(np.median(native_times)),
                                                "instrumented_fold_forwards": len(folded_times),
                                                "instrumented_fold_median_seconds": float(np.median(folded_times)),
                                                "peak_reserved_gib_per_rank": rank["peak_reserved_bytes"]/2**30}}


def main():
    result = analyze(load_evidence())
    result["inputs"] = [file_receipt(p) for p in (RUN/"h3-a5-receipts.tar", RUN/"run-receipt.json",
                                                   RUN/"evidence-manifest.json", ROOT/"custody/minimax_h3_a5_contract.json")]
    result["analysis_source"] = file_receipt(Path(__file__).resolve())
    result["receipt_sha256"] = canonical_sha256(result)
    print(canonical_json_bytes(result).decode(), end="")


if __name__ == "__main__":
    main()
