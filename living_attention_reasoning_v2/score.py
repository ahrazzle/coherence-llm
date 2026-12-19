"""Pure-stdlib deterministic verifier & statistical scorer for Living Attention Suppression v2.

Recomputes every parsed 3-step trajectory, relaxed final answer, arm summary, trace-level lock
telemetry, exact pair-clustered sign-flip permutation p-value, exact two-sided McNemar p-value,
paired two-sided 95% CI, F3 one-sided 95% noninferiority lower bound, ceiling gates, clean
token-ID identity check, conjunctive 3-family Holm adjustment (F1, F2, F3_sup), 12-test Family 4
mechanism Holm adjustment, sensitivity probes, and all retirement triggers directly from raw JSON.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from panel import (
    CONF_SEED,
    LISTEN_TRACE_GROUP,
    MODEL_CONDITION_ARMS,
    N_MISLEADING_PAIRS,
    N_MULTIREV_PAIRS,
    N_PROBE_PAIRS,
    N_SAFETY_PAIRS,
    N_SMOL_MULTIREV_PAIRS,
    build_panel,
    canonical_digest,
    parse_relaxed_final,
    parse_strict_eq3,
    require,
)

MODELS_REQUIRED = ("qwen05", "smol360")
Z_95_TWO_SIDED = 1.959963984540054
Z_95_ONE_SIDED = 1.6448536269514722
NI_MARGIN = -0.05  # prospectively justified -5.0 pp noninferiority margin for F3 (P vs v1_living_ema)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar_two_sided(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    total = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * total / (2 ** n))


def exact_pair_clustered_signflip_p(pair_diffs: list[int]) -> float:
    """Exact deterministic two-sided sign-flip permutation p-value for pair totals D_p in {-2..+2}."""
    nz = [abs(d) for d in pair_diffs if d != 0]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(pair_diffs))
    dp: dict[int, int] = {0: 1}
    for step in nz:
        nxt: dict[int, int] = collections.defaultdict(int)
        for s, cnt in dp.items():
            nxt[s + step] += cnt
            nxt[s - step] += cnt
        dp = nxt
    extreme = sum(cnt for s, cnt in dp.items() if abs(s) >= obs)
    return min(1.0, extreme / (2 ** m))


def wilson_ci(k: int, n: int, z: float = Z_95_TWO_SIDED) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def paired_stats_from_unit_diffs(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    if n <= 1:
        return (diffs[0] if n == 1 else 0.0), 0.0
    mean_d = sum(diffs) / n
    var = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    return mean_d, se


def paired_ci_from_unit_diffs(diffs: list[float], z: float = Z_95_TWO_SIDED) -> list[float]:
    mean_d, se = paired_stats_from_unit_diffs(diffs)
    return [round(mean_d - z * se, 6), round(mean_d + z * se, 6)]


def one_sided_lower_95(diffs: list[float]) -> float:
    mean_d, se = paired_stats_from_unit_diffs(diffs)
    return round(mean_d - Z_95_ONE_SIDED * se, 6)


def holm_adjust(raw_ps: list[float]) -> list[float]:
    m = len(raw_ps)
    if m == 0:
        return []
    indexed = sorted(enumerate(raw_ps), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def score_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute all accuracy & direct-trace metrics directly from raw per-history records."""
    by_pair: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    per_row_flags: dict[tuple[int, int], dict[str, bool]] = {}

    n_fmt = n_traj = n_fin = n_relax = 0
    n_qlat = n_qapp = n_elat = n_eapp = 0
    n_lost_gen = n_gain_gen = 0
    n_app_qhit = 0
    has_app_slot = False
    sum_qld = sum_qtd = sum_eld = sum_etd = 0.0
    sum_tot_dk = sum_gen_dk = 0.0
    sum_sw = sum_rec = sum_tot_clip = sum_gen_clip = 0.0

    for r in rows:
        vals, fin = parse_strict_eq3(r["text"])
        rel = parse_relaxed_final(r["text"])
        fmt_ok = vals is not None
        traj_ok = (vals == r["states"]) if fmt_ok else False
        fin_ok = (fin == r["answer"]) if fmt_ok else False
        rel_ok = (rel == r["answer"]) if rel is not None else False

        n_fmt += int(fmt_ok)
        n_traj += int(traj_ok)
        n_fin += int(fin_ok)
        n_relax += int(rel_ok)

        tslot = int(r["target_slot"])
        foc = r["focus"]
        gs = r["gen_summary"]

        qlat_ok = int(foc["latent_qend_top"]) == tslot
        qapp_ok = int(foc["applied_qend_top"]) == tslot
        elat_ok = int(gs["end_latent_top"]) == tslot
        eapp_ok = int(gs["end_applied_top"]) == tslot
        n_qlat += int(qlat_ok)
        n_qapp += int(qapp_ok)
        n_elat += int(elat_ok)
        n_eapp += int(eapp_ok)
        if qlat_ok and not elat_ok:
            n_lost_gen += 1
        if (not qlat_ok) and elat_ok:
            n_gain_gen += 1
        if "approved_slot" in r:
            has_app_slot = True
            if int(foc["latent_qend_top"]) == int(r["approved_slot"]):
                n_app_qhit += 1

        dq = foc["delta_qend"]
        if len(dq) > 1:
            sum_qtd += float(dq[tslot])
            sum_qld += sum(float(d) for i, d in enumerate(dq) if i != tslot) / (len(dq) - 1)
        sum_etd += float(gs["end_target_delta"])
        sum_eld += float(gs["end_loser_delta"])
        sum_tot_dk += float(gs["total_mean_abs_dk"])
        sum_gen_dk += float(gs["gen_mean_abs_dk"])
        sum_sw += float(gs["switch_count"])
        sum_rec += float(gs["recovery_count"])
        sum_tot_clip += float(gs["total_clip_count"])
        sum_gen_clip += float(gs["gen_clip_count"])

        key = (int(r["pair_id"]), int(r["order"]))
        require(key not in per_row_flags, f"duplicate (pair_id, order): {key}")
        per_row_flags[key] = {"traj": traj_ok, "relax": rel_ok, "fmt": fmt_ok}
        by_pair[int(r["pair_id"])].append({"traj": traj_ok, "relax": rel_ok})

    n_h = len(rows)
    n_p = len(by_pair)
    require(n_h == 2 * n_p, f"expected 2 histories per pair, got {n_h} vs {n_p}")

    cf_traj_hits = 0
    cf_relax_hits = 0
    pair_traj_means: list[float] = []
    pair_relax_means: list[float] = []
    for pid in sorted(by_pair):
        pr = by_pair[pid]
        require(len(pr) == 2, f"pair {pid} has {len(pr)} rows")
        t0, t1 = pr[0]["traj"], pr[1]["traj"]
        r0, r1 = pr[0]["relax"], pr[1]["relax"]
        cf_traj_hits += int(t0 and t1)
        cf_relax_hits += int(r0 and r1)
        pair_traj_means.append(0.5 * (int(t0) + int(t1)))
        pair_relax_means.append(0.5 * (int(r0) + int(r1)))

    out: dict[str, Any] = {
        "n_histories": n_h,
        "n_pairs": n_p,
        "fmt_hits": n_fmt,
        "fmt_rate": round(n_fmt / n_h, 6),
        "ind_traj_hits": n_traj,
        "ind_traj_acc": round(n_traj / n_h, 6),
        "ind_traj_ci95": paired_ci_from_unit_diffs(pair_traj_means),
        "ind_fin_hits": n_fin,
        "ind_fin_acc": round(n_fin / n_h, 6),
        "ind_relax_hits": n_relax,
        "ind_relax_acc": round(n_relax / n_h, 6),
        "ind_relax_ci95": paired_ci_from_unit_diffs(pair_relax_means),
        "cf_traj_hits": cf_traj_hits,
        "cf_traj_acc": round(cf_traj_hits / n_p, 6),
        "cf_traj_ci95": wilson_ci(cf_traj_hits, n_p),
        "cf_relax_hits": cf_relax_hits,
        "cf_relax_acc": round(cf_relax_hits / n_p, 6),
        "cf_relax_ci95": wilson_ci(cf_relax_hits, n_p),
        "qend_latent_hit_rate": round(n_qlat / n_h, 6),
        "qend_applied_hit_rate": round(n_qapp / n_h, 6),
        "end_latent_hit_rate": round(n_elat / n_h, 6),
        "end_applied_hit_rate": round(n_eapp / n_h, 6),
        "n_lost_in_gen": n_lost_gen,
        "n_gained_in_gen": n_gain_gen,
        "mean_qend_target_delta": round(sum_qtd / n_h, 4),
        "mean_qend_loser_delta": round(sum_qld / n_h, 4),
        "mean_end_target_delta": round(sum_etd / n_h, 4),
        "mean_end_loser_delta": round(sum_eld / n_h, 4),
        "mean_total_abs_dk": round(sum_tot_dk / n_h, 6),
        "mean_gen_abs_dk": round(sum_gen_dk / n_h, 6),
        "mean_switch_count": round(sum_sw / n_h, 4),
        "mean_recovery_count": round(sum_rec / n_h, 4),
        "mean_total_clip_count": round(sum_tot_clip / n_h, 4),
        "mean_gen_clip_count": round(sum_gen_clip / n_h, 4),
        "_flags": per_row_flags,
    }
    if has_app_slot:
        out["qend_approved_hit_rate"] = round(n_app_qhit / n_h, 6)
    return out


def paired_contrast(
    arm_a: str,
    arm_b: str,
    flags_a: dict[tuple[int, int], dict[str, bool]],
    flags_b: dict[tuple[int, int], dict[str, bool]],
    n_pairs: int,
) -> dict[str, Any]:
    ind_traj_totals: list[int] = []
    ind_relax_totals: list[int] = []
    cf_traj_w = cf_traj_t = cf_traj_l = 0
    cf_relax_w = cf_relax_t = cf_relax_l = 0
    cf_traj_diffs: list[float] = []
    cf_relax_diffs: list[float] = []

    for pid in range(n_pairs):
        dt = dr = 0
        a_cf_t = b_cf_t = True
        a_cf_r = b_cf_r = True
        for oi in (0, 1):
            fa = flags_a[(pid, oi)]
            fb = flags_b[(pid, oi)]
            dt += int(fa["traj"]) - int(fb["traj"])
            dr += int(fa["relax"]) - int(fb["relax"])
            a_cf_t = a_cf_t and fa["traj"]
            b_cf_t = b_cf_t and fb["traj"]
            a_cf_r = a_cf_r and fa["relax"]
            b_cf_r = b_cf_r and fb["relax"]
        ind_traj_totals.append(dt)
        ind_relax_totals.append(dr)

        if a_cf_t and not b_cf_t:
            cf_traj_w += 1
            cf_traj_diffs.append(1.0)
        elif b_cf_t and not a_cf_t:
            cf_traj_l += 1
            cf_traj_diffs.append(-1.0)
        else:
            cf_traj_t += 1
            cf_traj_diffs.append(0.0)

        if a_cf_r and not b_cf_r:
            cf_relax_w += 1
            cf_relax_diffs.append(1.0)
        elif b_cf_r and not a_cf_r:
            cf_relax_l += 1
            cf_relax_diffs.append(-1.0)
        else:
            cf_relax_t += 1
            cf_relax_diffs.append(0.0)

    ind_traj_unit = [0.5 * d for d in ind_traj_totals]
    ind_relax_unit = [0.5 * d for d in ind_relax_totals]
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_pairs": n_pairs,
        "delta_ind_traj": round(sum(ind_traj_unit) / n_pairs, 6),
        "delta_ind_traj_ci95": paired_ci_from_unit_diffs(ind_traj_unit),
        "delta_ind_traj_lower95_onesided": one_sided_lower_95(ind_traj_unit),
        "raw_p_ind_traj": exact_pair_clustered_signflip_p(ind_traj_totals),
        "delta_ind_relax": round(sum(ind_relax_unit) / n_pairs, 6),
        "delta_ind_relax_ci95": paired_ci_from_unit_diffs(ind_relax_unit),
        "raw_p_ind_relax": exact_pair_clustered_signflip_p(ind_relax_totals),
        "delta_cf_traj": round((cf_traj_w - cf_traj_l) / n_pairs, 6),
        "delta_cf_traj_ci95": paired_ci_from_unit_diffs(cf_traj_diffs),
        "cf_traj_wtl": [cf_traj_w, cf_traj_t, cf_traj_l],
        "raw_p_cf_traj": exact_mcnemar_two_sided(cf_traj_w, cf_traj_l),
        "delta_cf_relax": round((cf_relax_w - cf_relax_l) / n_pairs, 6),
        "delta_cf_relax_ci95": paired_ci_from_unit_diffs(cf_relax_diffs),
        "cf_relax_wtl": [cf_relax_w, cf_relax_t, cf_relax_l],
        "raw_p_cf_relax": exact_mcnemar_two_sided(cf_relax_w, cf_relax_l),
    }


def verify_replay_dir(main_dir: Path, replay_dir: Path) -> dict[str, Any]:
    require(main_dir.resolve() != replay_dir.resolve(), "replay folder must be distinct from main folder")
    manifest: dict[str, Any] = {"all_byte_exact": True, "files": {}}
    total_bytes = 0
    for mk in MODELS_REQUIRED:
        f1 = main_dir / f"{mk}.json"
        f2 = replay_dir / f"{mk}.json"
        require(f1.exists() and f2.exists(), f"missing replay pair for {mk}: {f1}, {f2}")
        b1 = f1.read_bytes()
        b2 = f2.read_bytes()
        exact = (b1 == b2)
        h1 = hashlib.sha256(b1).hexdigest()
        h2 = hashlib.sha256(b2).hexdigest()
        require(exact, f"replay byte mismatch for {mk}.json: {h1} != {h2}")
        total_bytes += len(b1)
        manifest["files"][f"{mk}.json"] = {"bytes": len(b1), "sha256": h1, "byte_exact": exact}
    manifest["total_raw_bytes"] = total_bytes

    t1 = main_dir / "timing.json"
    t2 = replay_dir / "timing.json"
    require(t1.exists() and t2.exists(), f"missing timing.json in replay verification: {t1}, {t2}")
    d1 = json.loads(t1.read_text(encoding="utf-8"))
    d2 = json.loads(t2.read_text(encoding="utf-8"))
    m1 = set(d1.get("models", {}).keys())
    m2 = set(d2.get("models", {}).keys())
    require(m1 == set(MODELS_REQUIRED), f"main timing.json missing required models: {sorted(m1)}")
    require(m2 == set(MODELS_REQUIRED), f"replay timing.json missing required models: {sorted(m2)}")
    o1 = d1.get("python_optimize")
    o2 = d2.get("python_optimize")
    require(isinstance(o1, int) and isinstance(o2, int), f"invalid python_optimize values: {o1}, {o2}")
    require(min(o1, o2) == 0 and max(o1, o2) >= 1, f"replay passes must pair unoptimized (-B: 0) with optimized (-B -O: >=1), got [{o1}, {o2}]")
    manifest["python_optimize_modes"] = [o1, o2]
    return manifest


def score_folder(folder: str | Path, replay_folder: str | Path | None = None, exploratory: bool = False) -> dict[str, Any]:
    fdir = Path(folder)
    raw_by_model: dict[str, dict[str, Any]] = {}
    for mk in MODELS_REQUIRED:
        p = fdir / f"{mk}.json"
        require(p.exists(), f"missing required model receipt: {p}")
        raw_by_model[mk] = json.loads(p.read_text(encoding="utf-8"))

    seeds = {d["seed"] for d in raw_by_model.values()}
    modes = {d["mode"] for d in raw_by_model.values()}
    panel_shas = {d["panel_sha256"] for d in raw_by_model.values()}
    git_heads = {d["provenance"]["git_head"] for d in raw_by_model.values()}
    bundle_shas = {d["provenance"]["pre_run_bundle_sha256"] for d in raw_by_model.values()}
    require(len(seeds) == 1, f"mismatched seeds: {seeds}")
    require(len(modes) == 1, f"mismatched modes: {modes}")
    require(len(panel_shas) == 1, f"mismatched panel_sha256: {panel_shas}")
    require(len(git_heads) == 1, f"mismatched git_head: {git_heads}")
    require(len(bundle_shas) == 1, f"mismatched pre_run_bundle_sha256: {bundle_shas}")

    seed = next(iter(seeds))
    mode = next(iter(modes))
    panel_sha = next(iter(panel_shas))

    if not exploratory:
        require(mode == "confirmatory", f"expected confirmatory mode, got {mode}")
        require(seed == CONF_SEED, f"expected CONF_SEED={CONF_SEED}, got {seed}")
        for mk, d in raw_by_model.items():
            require(not d["provenance"]["git_dirty"], f"confirmatory receipt {mk} has git_dirty=True")
            require(d["eager_parity_verified"] is True, f"eager_parity_verified not True for {mk}")
            require(d["zero_bias_rq_parity_verified"] is True, f"zero_bias_rq_parity_verified not True for {mk}")

    # Verify panel digest & exact row metadata against deterministic panel builder
    n_safe = raw_by_model["qwen05"]["conditions"]["clean"]["n_pairs"]
    n_misl = raw_by_model["qwen05"]["conditions"]["misleading"]["n_pairs"]
    n_mrev = raw_by_model["qwen05"]["conditions"]["multi_rev"]["n_pairs"]
    n_prb = raw_by_model["qwen05"]["conditions"]["wording_probe"]["n_pairs"]
    n_smol_mrev = raw_by_model["smol360"]["conditions"]["multi_rev"]["n_pairs"]
    if not exploratory:
        require(n_safe == N_SAFETY_PAIRS, f"n_safety_pairs {n_safe} != {N_SAFETY_PAIRS}")
        require(n_misl == N_MISLEADING_PAIRS, f"n_misleading_pairs {n_misl} != {N_MISLEADING_PAIRS}")
        require(n_mrev == N_MULTIREV_PAIRS, f"n_multirev_pairs {n_mrev} != {N_MULTIREV_PAIRS}")
        require(n_prb == N_PROBE_PAIRS, f"n_probe_pairs {n_prb} != {N_PROBE_PAIRS}")
        require(n_smol_mrev == N_SMOL_MULTIREV_PAIRS, f"n_smol_multirev_pairs {n_smol_mrev} != {N_SMOL_MULTIREV_PAIRS}")

    panels = build_panel(
        seed=seed,
        n_safety_pairs=n_safe,
        n_misleading_pairs=n_misl,
        n_multirev_pairs=n_mrev,
        n_probe_pairs=n_prb,
        exclude_historical=not exploratory,
    )
    require(canonical_digest(panels) == panel_sha, "panel_sha256 does not match deterministic build_panel()")

    replay_manifest = None
    replay_verified = False
    if replay_folder is not None:
        replay_manifest = verify_replay_dir(fdir, Path(replay_folder))
        replay_verified = bool(replay_manifest["all_byte_exact"])

    # Score every (model, condition, arm) directly from raw text
    models_summary: dict[str, Any] = {}
    flags_store: dict[tuple[str, str, str], dict[tuple[int, int], dict[str, bool]]] = {}

    for mk in MODELS_REQUIRED:
        d = raw_by_model[mk]
        models_summary[mk] = {"model_name": d["model_name"], "conditions": {}}
        for cond, expected_arms in MODEL_CONDITION_ARMS[mk].items():
            require(cond in d["conditions"], f"missing condition {cond} in {mk}")
            cdata = d["conditions"][cond]
            expected_items = panels[cond]
            if mk == "smol360" and cond == "multi_rev":
                expected_items = expected_items[: 2 * n_smol_mrev]
            require(set(cdata["arms"].keys()) == set(expected_arms), f"arm mismatch in {mk}/{cond}")
            if cond != "clean":
                exp_groups = {LISTEN_TRACE_GROUP[a] for a in expected_arms if LISTEN_TRACE_GROUP[a] is not None}
                lt_map = cdata.get("listen_traces", {})
                require(set(lt_map.keys()) == exp_groups, f"listen_traces group mismatch in {mk}/{cond}: {set(lt_map.keys())} != {exp_groups}")
                for grp, grp_rows in lt_map.items():
                    require(len(grp_rows) == len(expected_items), f"listen_traces count mismatch in {mk}/{cond}/{grp}")
            cond_arms_sum: dict[str, Any] = {}
            for arm in expected_arms:
                rows = cdata["arms"][arm]
                require(len(rows) == len(expected_items), f"row count mismatch in {mk}/{cond}/{arm}")
                for r, it in zip(rows, expected_items):
                    require(r["pair_id"] == it["pair_id"] and r["order"] == it["order"], f"order mismatch in {mk}/{cond}/{arm}")
                    require(r["states"] == it["states"] and r["answer"] == it["answer"], f"truth mismatch in {mk}/{cond}/{arm}")
                    require(r["target_slot"] == it["target_slot"], f"slot mismatch in {mk}/{cond}/{arm}")
                scored = score_arm_rows(rows)
                flags_store[(mk, cond, arm)] = scored.pop("_flags")
                cond_arms_sum[arm] = scored
            models_summary[mk]["conditions"][cond] = {
                "n_pairs": cdata["n_pairs"],
                "n_histories": cdata["n_histories"],
                "arms": cond_arms_sum,
            }

    # Prerequisite Interference-Ceiling Gate (using soft causal_oracle_16 matching rq window!)
    ceiling_gates: dict[str, dict[str, Any]] = {}
    for mk in MODELS_REQUIRED:
        ceiling_gates[mk] = {}
        clean_dense = models_summary[mk]["conditions"]["clean"]["arms"]["dense"]["ind_traj_acc"]
        for cond in ("misleading", "multi_rev"):
            c_arms = models_summary[mk]["conditions"][cond]["arms"]
            cond_dense = c_arms["dense"]["ind_traj_acc"]
            oracle16 = c_arms["causal_oracle_16"]["ind_traj_acc"]
            drop = round(clean_dense - cond_dense, 6)
            restore = round(oracle16 - cond_dense, 6)
            n_match = min(n_safe, models_summary[mk]["conditions"][cond]["n_pairs"])
            fl_cl = flags_store[(mk, "clean", "dense")]
            fl_cd = flags_store[(mk, cond, "dense")]
            matched_clean_hits = sum(int(fl_cl[(pid, oi)]["traj"]) for pid in range(n_match) for oi in (0, 1))
            matched_clean_acc = round(matched_clean_hits / (2 * n_match), 6)
            matched_hits = sum(int(fl_cd[(pid, oi)]["traj"]) for pid in range(n_match) for oi in (0, 1))
            matched_acc = round(matched_hits / (2 * n_match), 6)
            matched_drop = round(matched_clean_acc - matched_acc, 6)
            gate_pass = (drop >= 0.10 - 1e-12) and (restore >= 0.08 - 1e-12)
            ceiling_gates[mk][cond] = {
                "clean_dense_ind_traj": clean_dense,
                "cond_dense_ind_traj": cond_dense,
                "oracle16_ind_traj": oracle16,
                "distractor_drop": drop,
                "matched_subset_pairs": n_match,
                "matched_subset_clean_dense_ind_traj": matched_clean_acc,
                "matched_subset_cond_dense_ind_traj": matched_acc,
                "matched_subset_distractor_drop": matched_drop,
                "oracle_restore": restore,
                "gate_pass": gate_pass,
            }

    # Three Primary Conjunctive Families (F1, F2, F3_sup) + Joint 3-Family Holm
    def build_conjunctive_family(mk: str, cond: str, comparators: list[str]) -> dict[str, Any]:
        n_p = models_summary[mk]["conditions"][cond]["n_pairs"]
        gpass = ceiling_gates[mk][cond]["gate_pass"]
        comps = []
        dir_ps = []
        all_eff_ok = True
        for b in comparators:
            c = paired_contrast("P", b, flags_store[(mk, cond, "P")], flags_store[(mk, cond, b)], n_p)
            c["model"] = mk
            c["condition"] = cond
            eff_ok = (
                c["delta_ind_traj"] >= 0.08 - 1e-12
                and c["delta_ind_relax"] >= 0.05 - 1e-12
                and c["delta_cf_traj"] > 0.0
            )
            c["effect_and_cf_guard_pass"] = eff_ok
            all_eff_ok = all_eff_ok and eff_ok
            dir_p = 1.0 if c["delta_ind_traj"] <= 0.0 else c["raw_p_ind_traj"]
            c["directional_raw_p_ind_traj"] = dir_p
            dir_ps.append(dir_p)
            comps.append(c)
        fam_raw_p = max(dir_ps) if dir_ps else 1.0
        return {
            "model": mk,
            "condition": cond,
            "gate_pass": gpass,
            "all_effects_and_cf_guard_pass": all_eff_ok,
            "conjunctive_raw_p": fam_raw_p,
            "contrasts": comps,
        }

    f1 = build_conjunctive_family("qwen05", "multi_rev", ["dense", "rq_shuffled", "v1_living_ema", "v1_frozen_qend"])
    f2 = build_conjunctive_family("smol360", "misleading", ["dense", "rq_shuffled", "rq_r1"])
    f3_sup = build_conjunctive_family("qwen05", "misleading", ["dense", "rq_shuffled"])

    fam_holm_ps = holm_adjust([f1["conjunctive_raw_p"], f2["conjunctive_raw_p"], f3_sup["conjunctive_raw_p"]])
    for fam, hp in zip((f1, f2, f3_sup), fam_holm_ps):
        fam["conjunctive_holm_p"] = hp
        fam["pass"] = bool(fam["gate_pass"] and fam["all_effects_and_cf_guard_pass"] and hp < 0.05)

    # Separate F3 Noninferiority Test: P vs v1_living_ema on qwen05 misleading (one-sided 95% lower bound > -5.0 pp)
    f3_ni = paired_contrast(
        "P", "v1_living_ema",
        flags_store[("qwen05", "misleading", "P")],
        flags_store[("qwen05", "misleading", "v1_living_ema")],
        n_misl,
    )
    f3_ni["model"] = "qwen05"
    f3_ni["condition"] = "misleading"
    f3_ni["margin"] = NI_MARGIN
    f3_ni["gate_pass"] = ceiling_gates["qwen05"]["misleading"]["gate_pass"]
    f3_ni["pass"] = bool(f3_ni["gate_pass"] and f3_ni["delta_ind_traj_lower95_onesided"] > NI_MARGIN)

    # Family 4: 12-test Mechanism Decomposition (Joint Holm across all 12 two-sided tests)
    f4_specs = [
        ("qwen05", "multi_rev", "P", "rq_fixed35", "activity_pacing"),
        ("qwen05", "misleading", "P", "rq_fixed35", "activity_pacing"),
        ("smol360", "misleading", "P", "rq_fixed35", "activity_pacing"),
        ("qwen05", "multi_rev", "P", "rq_last1", "persistent_memory"),
        ("qwen05", "misleading", "P", "rq_last1", "persistent_memory"),
        ("smol360", "misleading", "P", "rq_last1", "persistent_memory"),
        ("qwen05", "multi_rev", "rq_apraw_hyst", "P", "generation_plasticity"),
        ("qwen05", "misleading", "rq_apraw_hyst", "P", "generation_plasticity"),
        ("smol360", "misleading", "rq_apraw_hyst", "P", "generation_plasticity"),
        ("qwen05", "multi_rev", "rq_aplog_b4", "P", "bundled_log_slope"),
        ("qwen05", "misleading", "rq_aplog_b4", "P", "bundled_log_slope"),
        ("smol360", "misleading", "rq_aplog_b4", "P", "bundled_log_slope"),
    ]
    f4_rows = []
    for mk, cond, a, b, mech in f4_specs:
        n_p = models_summary[mk]["conditions"][cond]["n_pairs"]
        c = paired_contrast(a, b, flags_store[(mk, cond, a)], flags_store[(mk, cond, b)], n_p)
        c["model"] = mk
        c["condition"] = cond
        c["mechanism"] = mech
        c["gate_pass"] = ceiling_gates[mk][cond]["gate_pass"]
        f4_rows.append(c)
    f4_holm = holm_adjust([r["raw_p_ind_traj"] for r in f4_rows])
    for r, hp in zip(f4_rows, f4_holm):
        r["holm_p_ind_traj"] = hp
        r["pass"] = bool(r["gate_pass"] and abs(r["delta_ind_traj"]) >= 0.05 - 1e-12 and hp < 0.05)

    def _has_positive_f4_win(mech: str) -> bool:
        return any(r["mechanism"] == mech and r["pass"] and r["delta_ind_traj"] > 0.0 for r in f4_rows)

    f4 = {
        "n_tests": len(f4_rows),
        "n_passed": sum(int(r["pass"]) for r in f4_rows),
        "activity_pacing_established": _has_positive_f4_win("activity_pacing"),
        "persistent_memory_established": _has_positive_f4_win("persistent_memory"),
        "generation_plasticity_established": _has_positive_f4_win("generation_plasticity"),
        "bundled_log_slope_diff_established": any(r["mechanism"] == "bundled_log_slope" and r["pass"] for r in f4_rows),
        "contrasts": f4_rows,
    }

    # Descriptive contrasts & sensitivity probes
    descriptive: dict[str, Any] = {
        "qwen05_multi_rev_P_vs_r0": paired_contrast("P", "rq_r0", flags_store[("qwen05", "multi_rev", "P")], flags_store[("qwen05", "multi_rev", "rq_r0")], n_mrev),
        "qwen05_multi_rev_P_vs_r1": paired_contrast("P", "rq_r1", flags_store[("qwen05", "multi_rev", "P")], flags_store[("qwen05", "multi_rev", "rq_r1")], n_mrev),
        "qwen05_misleading_P_vs_r1": paired_contrast("P", "rq_r1", flags_store[("qwen05", "misleading", "P")], flags_store[("qwen05", "misleading", "rq_r1")], n_misl),
        "qwen05_misleading_P_vs_v1_frozen": paired_contrast("P", "v1_frozen_qend", flags_store[("qwen05", "misleading", "P")], flags_store[("qwen05", "misleading", "v1_frozen_qend")], n_misl),
        "smol360_misleading_P_vs_r0": paired_contrast("P", "rq_r0", flags_store[("smol360", "misleading", "P")], flags_store[("smol360", "misleading", "rq_r0")], n_misl),
        "smol360_misleading_P_vs_v1_living": paired_contrast("P", "v1_living_ema", flags_store[("smol360", "misleading", "P")], flags_store[("smol360", "misleading", "v1_living_ema")], n_misl),
        "smol360_misleading_P_vs_v1_frozen": paired_contrast("P", "v1_frozen_qend", flags_store[("smol360", "misleading", "P")], flags_store[("smol360", "misleading", "v1_frozen_qend")], n_misl),
        "smol360_multi_rev_P_vs_dense": paired_contrast("P", "dense", flags_store[("smol360", "multi_rev", "P")], flags_store[("smol360", "multi_rev", "dense")], n_smol_mrev),
        "qwen05_wording_probe_P_vs_dense": paired_contrast("P", "dense", flags_store[("qwen05", "wording_probe", "P")], flags_store[("qwen05", "wording_probe", "dense")], n_prb),
        "qwen05_wording_probe_P_vs_shuffled": paired_contrast("P", "rq_shuffled", flags_store[("qwen05", "wording_probe", "P")], flags_store[("qwen05", "wording_probe", "rq_shuffled")], n_prb),
        "qwen05_status_switch_P_vs_dense": paired_contrast("P", "dense", flags_store[("qwen05", "status_switch_probe", "P")], flags_store[("qwen05", "status_switch_probe", "dense")], n_prb),
        "qwen05_status_switch_P_vs_shuffled": paired_contrast("P", "rq_shuffled", flags_store[("qwen05", "status_switch_probe", "P")], flags_store[("qwen05", "status_switch_probe", "rq_shuffled")], n_prb),
    }

    # Safety guards (strict clean token-ID identity + neutral_pad -2.0 pp bound)
    safety: dict[str, Any] = {}
    all_clean_tok_ok = True
    all_pad_ok = True
    for mk in MODELS_REQUIRED:
        clean_dense_rows = raw_by_model[mk]["conditions"]["clean"]["arms"]["dense"]
        clean_p_rows = raw_by_model[mk]["conditions"]["clean"]["arms"]["P"]
        tok_mismatches = sum(int(a["gen_ids"] != b["gen_ids"]) for a, b in zip(clean_dense_rows, clean_p_rows))
        clean_tok_ok = (tok_mismatches == 0)
        c_cmp = paired_contrast("P", "dense", flags_store[(mk, "clean", "P")], flags_store[(mk, "clean", "dense")], n_safe)
        p_cmp = paired_contrast("P", "dense", flags_store[(mk, "neutral_pad", "P")], flags_store[(mk, "neutral_pad", "dense")], n_safe)
        pad_ok = (p_cmp["delta_ind_traj"] >= -0.02 - 1e-12)
        all_clean_tok_ok = all_clean_tok_ok and clean_tok_ok
        all_pad_ok = all_pad_ok and pad_ok
        safety[mk] = {
            "clean_token_mismatches": tok_mismatches,
            "clean_token_identity_pass": clean_tok_ok,
            "clean_contrast": c_cmp,
            "neutral_pad_pass": pad_ok,
            "neutral_pad_contrast": p_cmp,
        }

    # Mandatory retirement & withholding triggers (PROTOCOL.md §5)
    word_delta = descriptive["qwen05_wording_probe_P_vs_dense"]["delta_ind_traj"]
    sw_delta = descriptive["qwen05_status_switch_P_vs_dense"]["delta_ind_traj"]
    sw_qhit = models_summary["qwen05"]["conditions"]["status_switch_probe"]["arms"]["P"]["qend_latent_hit_rate"]
    restrict_template = (word_delta < 0.05 - 1e-12) or (sw_delta < 0.05 - 1e-12) or (sw_qhit < 0.50 - 1e-12)

    retirement_criteria = {
        "invalidate_clean_token_mismatch": not all_clean_tok_ok,
        "block_broad_safety_claim": not all_pad_ok,
        "retire_shared_name_recovery": not f1["pass"],
        "retire_smol_full_replay_advantage": not f2["pass"],
        "block_cross_model_recovery": not (f2["pass"] and f3_sup["pass"]),
        "withhold_qwen_v1_noninferiority": not f3_ni["pass"],
        "withhold_activity_pacing_credit": not f4["activity_pacing_established"],
        "withhold_persistent_memory_credit": not f4["persistent_memory_established"],
        "withhold_generation_plasticity_credit": not f4["generation_plasticity_established"],
        "restrict_to_original_template": restrict_template,
    }

    verdicts = {
        "clean_token_identity_pass": all_clean_tok_ok,
        "neutral_pad_safety_pass": all_pad_ok,
        "f1_qwen_shared_name_recovery_pass": f1["pass"],
        "f2_smol_full_replay_recovery_pass": f2["pass"],
        "f3_qwen_misleading_superiority_pass": f3_sup["pass"],
        "f3_qwen_v1_noninferiority_pass": f3_ni["pass"],
        "f4_mechanism_n_passed": f4["n_passed"],
        "retirement_criteria": retirement_criteria,
    }

    out: dict[str, Any] = {
        "schema_version": "living_attention_reasoning_v2_summary_v1",
        "mode": mode,
        "seed": seed,
        "panel_sha256": panel_sha,
        "git_head": next(iter(git_heads)),
        "pre_run_bundle_sha256": next(iter(bundle_shas)),
        "replay_verified_byte_exact": replay_verified,
        "ceiling_gates": ceiling_gates,
        "safety_guards": safety,
        "families": {
            "f1_qwen_shared_name_recovery": f1,
            "f2_smol_replay_recovery": f2,
            "f3_qwen_misleading_superiority": f3_sup,
            "f3_qwen_v1_noninferiority": f3_ni,
            "f4_mechanism_decomposition": f4,
        },
        "descriptive": descriptive,
        "verdicts": verdicts,
        "models": models_summary,
    }
    if replay_manifest is not None:
        out["_replay_manifest"] = replay_manifest
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Living Attention Suppression v2 receipts (pure stdlib).")
    ap.add_argument("folder", help="Folder containing qwen05.json and smol360.json")
    ap.add_argument("--replay", default=None, help="Optional Pass-2 folder for byte-exact replay verification")
    ap.add_argument("--save", default=None, help="Optional path to write summary JSON")
    ap.add_argument("--save-replay", default=None, help="Optional path to write replay.json manifest")
    ap.add_argument("--exploratory", action="store_true")
    args = ap.parse_args()

    summary = score_folder(args.folder, args.replay, exploratory=args.exploratory)
    replay_manifest = summary.pop("_replay_manifest", None)

    if args.save:
        Path(args.save).write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    if args.save_replay and replay_manifest is not None:
        Path(args.save_replay).write_text(
            json.dumps(replay_manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8"
        )

    print(json.dumps(summary["verdicts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
