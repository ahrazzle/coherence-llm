"""Pure-stdlib deterministic verifier & statistical scorer for Living Attention Suppression v3.

Zero torch / transformers dependency. Recomputes every strict 3-step trajectory, operand/operator
correctness audit, relaxed final answer, direct-trace telemetry, full-precision pair-clustered
sign-flip p-value, McNemar p-value, exact finite-sample mixture e-value NI p-value & lower 95%
bound, ceiling gates, clean token-ID identity, joint 3-family conjunctive Holm (F1, F2, F3),
9-test Family 4 mechanism Holm, descriptive factorial interaction I, probe & adversarial
failure-boundary metrics, replay verification, and all 11 mandatory retirement triggers directly
from raw JSON receipts.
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

from audit_vocab import audit_vocabularies
from panel import (
    CONF_SEED,
    MODEL_CONDITION_ARMS,
    N_ADV_PAIRS,
    N_MISLEADING_PAIRS,
    N_MULTIREV_PAIRS,
    N_PROBE_PAIRS,
    N_SAFETY_PAIRS,
    Q2_LISTEN_GROUP,
    Q3_LISTEN_GROUP,
    audit_strict_eq3_operands,
    build_panel,
    canonical_digest,
    parse_relaxed_final,
    parse_strict_eq3,
    require,
)

MODELS_REQUIRED = ("qwen05", "smol360")
Z_95_TWO_SIDED = 1.959963984540054
NI_MARGIN = -0.05  # -5.0 pp noninferiority margin for F3 vs both v1 controllers
NI_EVALUE_GRID_N = 100
NI_EVALUE_GRID = tuple(k / float(NI_EVALUE_GRID_N) for k in range(1, NI_EVALUE_GRID_N + 1))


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
    if all(x == diffs[0] for x in diffs):
        return diffs[0], 0.0
    mean_d = math.fsum(diffs) / n
    var = math.fsum((x - mean_d) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    return mean_d, se


def paired_ci_from_unit_diffs(diffs: list[float], z: float = Z_95_TWO_SIDED) -> list[float]:
    mean_d, se = paired_stats_from_unit_diffs(diffs)
    return [round(mean_d - z * se, 6), round(mean_d + z * se, 6)]


def log_e_mix_ni(diffs: list[float], margin: float) -> float:
    """Log of exact finite-sample permutation-invariant mixture e-value for bounded X_p in [-1, 1].

    For any fixed u in (0, 1] and m in (-1, 1], F_p(u; m) = (1 - u) + u * (X_p + 1) / (1 + m) >= 0
    satisfies E_P[F_p(u; m)] <= 1 for EVERY distribution P on [-1, 1] with E_P[X_p] <= m.
    Averaging the independent pair products over the fixed uniform grid u_k = k / 100 (k = 1..100)
    yields E_NI(m) >= 0 with E_P[E_NI(m)] <= 1, hence P_P(1 / E_NI(m) <= alpha) <= alpha for ALL
    n >= 1, ALL alpha in (0, 1), and ALL P in H0 (no asymptotics, zero variance assumptions).
    """
    require(-1.0 < margin <= 1.0, f"invalid NI margin: {margin}")
    denom = 1.0 + margin
    log_prods: list[float] = []
    for u in NI_EVALUE_GRID:
        s = 0.0
        zero = False
        for x in diffs:
            require(-1.0 <= x <= 1.0, f"paired unit difference out of [-1, 1]: {x}")
            fac = (1.0 - u) + u * ((x + 1.0) / denom)
            if fac <= 0.0:
                zero = True
                break
            s += math.log(fac)
        if not zero:
            log_prods.append(s)
    mx = max(log_prods)
    return mx + math.log(math.fsum(math.exp(lp - mx) for lp in log_prods)) - math.log(NI_EVALUE_GRID_N)


def one_sided_ni_stats(
    diffs: list[float],
    margin: float = NI_MARGIN,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Return full-precision (mean_d, lower_onesided, p_ni, log_e_ni) via exact mixture e-value.

    p_ni = min(1, 1 / E_NI(margin)) is finite-sample super-uniform under every distribution on
    [-1, 1] with E[X] <= margin. Because every factor F_p(u; m) is non-increasing in m (strictly
    decreasing whenever X_p > -1), inverting log E_NI(m) = -log(alpha) gives an exact finite-sample
    one-sided (1 - alpha) lower confidence bound satisfying lower_onesided > margin iff p_ni < alpha.
    """
    if not diffs:
        return 0.0, -1.0, 1.0, 0.0
    mean_d = diffs[0] if all(x == diffs[0] for x in diffs) else (math.fsum(diffs) / len(diffs))
    le = log_e_mix_ni(diffs, margin)
    p_ni = 1.0 if le <= 0.0 else min(1.0, max(0.0, math.exp(-le)))
    log_target = -math.log(alpha)
    if all(x <= -1.0 for x in diffs):
        lower = -1.0
    else:
        lo, hi = -1.0 + 1e-12, 1.0
        if log_e_mix_ni(diffs, lo) <= log_target:
            lower = -1.0
        elif log_e_mix_ni(diffs, hi) >= log_target:
            lower = 1.0
        else:
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if log_e_mix_ni(diffs, mid) > log_target:
                    lo = mid
                else:
                    hi = mid
            lower = lo
    return mean_d, lower, p_ni, le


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


def score_arm_rows(rows: list[dict[str, Any]], expected_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute all accuracy, operand-audit, and direct-trace metrics directly from raw records."""
    by_pair: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    per_row_flags: dict[tuple[int, int], dict[str, bool]] = {}

    n_fmt = n_traj = n_fin = n_relax = 0
    n_operand_audit_fail = n_credited_extra_lines = 0
    n_q3lat = n_qlat = n_qapp = n_elat = n_eapp = 0
    n_lost_gen = n_gain_gen = n_fclip = 0
    n_app_qhit = n_can_qhit = 0
    has_app_slot = has_can_slot = False
    sum_qld = sum_qtd = sum_eld = sum_etd = 0.0
    sum_tot_dk = sum_gen_dk = 0.0
    sum_sw = sum_rec = sum_tot_clip = sum_gen_clip = 0.0

    for r, it in zip(rows, expected_items):
        vals, fin = parse_strict_eq3(r["text"])
        rel = parse_relaxed_final(r["text"])
        fmt_ok = vals is not None
        traj_ok = (vals == r["states"]) if fmt_ok else False
        fin_ok = (fin == r["answer"]) if fmt_ok else False
        rel_ok = (rel == r["answer"]) if rel is not None else False

        if traj_ok:
            op_ok, extra_ln = audit_strict_eq3_operands(
                r["text"], it["x"], it["a"], it["b"], it["k"], it["target_order"]
            )
            if not op_ok:
                n_operand_audit_fail += 1
            if extra_ln:
                n_credited_extra_lines += 1

        n_fmt += int(fmt_ok)
        n_traj += int(traj_ok)
        n_fin += int(fin_ok)
        n_relax += int(rel_ok)

        tslot = int(r["target_slot"])
        foc = r["focus"]
        gs = r["gen_summary"]

        q3lat_ok = int(foc["q3_qend_top"]) == tslot
        qlat_ok = int(foc["latent_qend_top"]) == tslot
        qapp_ok = int(foc["applied_qend_top"]) == tslot
        elat_ok = int(gs["end_latent_top"]) == tslot
        eapp_ok = int(gs["end_applied_top"]) == tslot
        n_q3lat += int(q3lat_ok)
        n_qlat += int(qlat_ok)
        n_qapp += int(qapp_ok)
        n_elat += int(elat_ok)
        n_eapp += int(eapp_ok)
        n_fclip += int(bool(foc.get("fusion_clipped", False)))
        if qlat_ok and not elat_ok:
            n_lost_gen += 1
        if (not qlat_ok) and elat_ok:
            n_gain_gen += 1
        if "approved_slot" in r:
            has_app_slot = True
            if int(foc["latent_qend_top"]) == int(r["approved_slot"]):
                n_app_qhit += 1
        if "cancelled_slot" in r:
            has_can_slot = True
            if int(foc["latent_qend_top"]) == int(r["cancelled_slot"]):
                n_can_qhit += 1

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
        "strict_operand_audit_mismatches": n_operand_audit_fail,
        "strict_credited_extra_lines": n_credited_extra_lines,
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
        "qend_q3_hit_rate": round(n_q3lat / n_h, 6),
        "qend_latent_hit_rate": round(n_qlat / n_h, 6),
        "qend_applied_hit_rate": round(n_qapp / n_h, 6),
        "end_latent_hit_rate": round(n_elat / n_h, 6),
        "end_applied_hit_rate": round(n_eapp / n_h, 6),
        "n_fusion_clipped": n_fclip,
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
        "_exact_ind_traj": n_traj / n_h,
    }
    if has_app_slot:
        out["qend_approved_hit_rate"] = round(n_app_qhit / n_h, 6)
    if has_can_slot:
        out["qend_cancelled_hit_rate"] = round(n_can_qhit / n_h, 6)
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
            cf_traj_w += 1; cf_traj_diffs.append(1.0)
        elif b_cf_t and not a_cf_t:
            cf_traj_l += 1; cf_traj_diffs.append(-1.0)
        else:
            cf_traj_t += 1; cf_traj_diffs.append(0.0)

        if a_cf_r and not b_cf_r:
            cf_relax_w += 1; cf_relax_diffs.append(1.0)
        elif b_cf_r and not a_cf_r:
            cf_relax_l += 1; cf_relax_diffs.append(-1.0)
        else:
            cf_relax_t += 1; cf_relax_diffs.append(0.0)

    ind_traj_unit = [0.5 * d for d in ind_traj_totals]
    ind_relax_unit = [0.5 * d for d in ind_relax_totals]
    exact_d_ind = sum(ind_traj_unit) / n_pairs
    exact_d_rel = sum(ind_relax_unit) / n_pairs
    exact_d_cf = (cf_traj_w - cf_traj_l) / n_pairs
    _, exact_lower95_1s, exact_p_ni, exact_log_e_ni = one_sided_ni_stats(ind_traj_unit, NI_MARGIN)

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_pairs": n_pairs,
        "delta_ind_traj": round(exact_d_ind, 6),
        "delta_ind_traj_ci95": paired_ci_from_unit_diffs(ind_traj_unit),
        "delta_ind_traj_lower95_onesided": round(exact_lower95_1s, 6),
        "raw_p_ind_traj": exact_pair_clustered_signflip_p(ind_traj_totals),
        "ni_p_ind_traj": exact_p_ni,
        "ni_log_e_value": round(exact_log_e_ni, 6),
        "delta_ind_relax": round(exact_d_rel, 6),
        "delta_ind_relax_ci95": paired_ci_from_unit_diffs(ind_relax_unit),
        "raw_p_ind_relax": exact_pair_clustered_signflip_p(ind_relax_totals),
        "delta_cf_traj": round(exact_d_cf, 6),
        "delta_cf_traj_ci95": paired_ci_from_unit_diffs(cf_traj_diffs),
        "cf_traj_wtl": [cf_traj_w, cf_traj_t, cf_traj_l],
        "raw_p_cf_traj": exact_mcnemar_two_sided(cf_traj_w, cf_traj_l),
        "delta_cf_relax": round((cf_relax_w - cf_relax_l) / n_pairs, 6),
        "delta_cf_relax_ci95": paired_ci_from_unit_diffs(cf_relax_diffs),
        "cf_relax_wtl": [cf_relax_w, cf_relax_t, cf_relax_l],
        "raw_p_cf_relax": exact_mcnemar_two_sided(cf_relax_w, cf_relax_l),
        "_exact": {
            "d_ind": exact_d_ind,
            "d_rel": exact_d_rel,
            "d_cf": exact_d_cf,
            "lower95_1s": exact_lower95_1s,
            "p_ni": exact_p_ni,
        },
    }


def strip_exact(c: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in c.items() if k != "_exact"}


def factorial_interaction_contrast(
    f_p3: dict[tuple[int, int], dict[str, bool]],
    f_df: dict[tuple[int, int], dict[str, bool]],
    f_qh: dict[tuple[int, int], dict[str, bool]],
    f_qf: dict[tuple[int, int], dict[str, bool]],
    n_pairs: int,
) -> dict[str, Any]:
    """Descriptive paired factorial interaction I = (P3 - dual_frozen) - (q3_hyst - q3_frozen)."""
    pair_totals: list[int] = []
    for pid in range(n_pairs):
        tot = 0
        for oi in (0, 1):
            y = (
                (int(f_p3[(pid, oi)]["traj"]) - int(f_df[(pid, oi)]["traj"]))
                - (int(f_qh[(pid, oi)]["traj"]) - int(f_qf[(pid, oi)]["traj"]))
            )
            tot += y
        pair_totals.append(tot)
    unit = [0.5 * d for d in pair_totals]
    return {
        "n_pairs": n_pairs,
        "interaction_ind_traj": round(sum(unit) / n_pairs, 6),
        "interaction_ci95": paired_ci_from_unit_diffs(unit),
        "raw_p_interaction": exact_pair_clustered_signflip_p(pair_totals),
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
    require(set(d1.get("models", {}).keys()) == set(MODELS_REQUIRED), f"main timing.json missing required models")
    require(set(d2.get("models", {}).keys()) == set(MODELS_REQUIRED), f"replay timing.json missing required models")
    o1 = d1.get("python_optimize")
    o2 = d2.get("python_optimize")
    require(isinstance(o1, int) and isinstance(o2, int), f"invalid python_optimize values: {o1}, {o2}")
    require(min(o1, o2) == 0 and max(o1, o2) >= 1, f"replay passes must pair -B (0) with -B -O (>=1), got [{o1}, {o2}]")
    b1 = d1.get("dont_write_bytecode")
    b2 = d2.get("dont_write_bytecode")
    require(isinstance(b1, int) and isinstance(b2, int), f"invalid dont_write_bytecode values: {b1}, {b2}")
    require(b1 >= 1 and b2 >= 1, f"both replay passes must run with -B / PYTHONDONTWRITEBYTECODE=1, got [{b1}, {b2}]")
    manifest["python_optimize_modes"] = [o1, o2]
    manifest["dont_write_bytecode_modes"] = [b1, b2]
    return manifest


def score_folder(folder: str | Path, replay_folder: str | Path | None = None, exploratory: bool = False) -> dict[str, Any]:
    vocab_audit = audit_vocabularies()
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
            require(d.get("vocab_set") == "CONF_V3", f"expected vocab_set=CONF_V3 for {mk}")
            require(not d["provenance"]["git_dirty"], f"confirmatory receipt {mk} has git_dirty=True")
            require(d["eager_parity_verified"] is True, f"eager_parity_verified not True for {mk}")
            require(d["zero_bias_rq_parity_verified"] is True, f"zero_bias_rq_parity_verified not True for {mk}")

    n_safe = raw_by_model["qwen05"]["conditions"]["clean"]["n_pairs"]
    n_misl = raw_by_model["qwen05"]["conditions"]["misleading"]["n_pairs"]
    n_mrev = raw_by_model["qwen05"]["conditions"]["multi_rev"]["n_pairs"]
    n_prb = raw_by_model["qwen05"]["conditions"]["wording_probe"]["n_pairs"]
    n_adv = raw_by_model["qwen05"]["conditions"]["adv_negation_probe"]["n_pairs"]
    if not exploratory:
        require(n_safe == N_SAFETY_PAIRS, f"n_safety_pairs {n_safe} != {N_SAFETY_PAIRS}")
        require(n_misl == N_MISLEADING_PAIRS, f"n_misleading_pairs {n_misl} != {N_MISLEADING_PAIRS}")
        require(n_mrev == N_MULTIREV_PAIRS, f"n_multirev_pairs {n_mrev} != {N_MULTIREV_PAIRS}")
        require(n_prb == N_PROBE_PAIRS, f"n_probe_pairs {n_prb} != {N_PROBE_PAIRS}")
        require(n_adv == N_ADV_PAIRS, f"n_adv_pairs {n_adv} != {N_ADV_PAIRS}")

    panel_mode = "dev" if exploratory else "confirmatory"
    panels = build_panel(
        seed=seed,
        mode=panel_mode,
        n_safety_pairs=n_safe,
        n_misleading_pairs=n_misl,
        n_multirev_pairs=n_mrev,
        n_probe_pairs=n_prb,
        n_adv_pairs=n_adv,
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
    exact_acc: dict[tuple[str, str, str], float] = {}
    total_operand_audit_mismatches = 0
    total_credited_extra_lines = 0

    for mk in MODELS_REQUIRED:
        d = raw_by_model[mk]
        models_summary[mk] = {"model_name": d["model_name"], "conditions": {}}
        for cond, expected_arms in MODEL_CONDITION_ARMS[mk].items():
            require(cond in d["conditions"], f"missing condition {cond} in {mk}")
            cdata = d["conditions"][cond]
            expected_items = panels[cond]
            require(set(cdata["arms"].keys()) == set(expected_arms), f"arm mismatch in {mk}/{cond}")
            if cond != "clean":
                exp_groups = {
                    g for a in expected_arms for g in (Q3_LISTEN_GROUP[a], Q2_LISTEN_GROUP[a]) if g is not None
                }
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
                    require(r["target_order"] == it["target_order"], f"target_order mismatch in {mk}/{cond}/{arm}")
                    require(r["states"] == it["states"] and r["answer"] == it["answer"], f"truth mismatch in {mk}/{cond}/{arm}")
                    require(r["target_slot"] == it["target_slot"], f"slot mismatch in {mk}/{cond}/{arm}")
                scored = score_arm_rows(rows, expected_items)
                flags_store[(mk, cond, arm)] = scored.pop("_flags")
                exact_acc[(mk, cond, arm)] = scored.pop("_exact_ind_traj")
                total_operand_audit_mismatches += scored["strict_operand_audit_mismatches"]
                total_credited_extra_lines += scored["strict_credited_extra_lines"]
                cond_arms_sum[arm] = scored
            models_summary[mk]["conditions"][cond] = {
                "n_pairs": cdata["n_pairs"],
                "n_histories": cdata["n_histories"],
                "arms": cond_arms_sum,
            }

    # Prerequisite Interference-Ceiling Gates (full precision!)
    ceiling_gates: dict[str, dict[str, Any]] = {}
    primary_cells_by_model = {"qwen05": ("misleading", "multi_rev"), "smol360": ("misleading",)}
    for mk, conds in primary_cells_by_model.items():
        ceiling_gates[mk] = {}
        clean_dense_ex = exact_acc[(mk, "clean", "dense")]
        for cond in conds:
            cond_dense_ex = exact_acc[(mk, cond, "dense")]
            oracle16_ex = exact_acc[(mk, cond, "causal_oracle_16")]
            drop_ex = clean_dense_ex - cond_dense_ex
            restore_ex = oracle16_ex - cond_dense_ex
            n_match = min(n_safe, models_summary[mk]["conditions"][cond]["n_pairs"])
            fl_cl = flags_store[(mk, "clean", "dense")]
            fl_cd = flags_store[(mk, cond, "dense")]
            m_cl = sum(int(fl_cl[(pid, oi)]["traj"]) for pid in range(n_match) for oi in (0, 1)) / (2 * n_match)
            m_cd = sum(int(fl_cd[(pid, oi)]["traj"]) for pid in range(n_match) for oi in (0, 1)) / (2 * n_match)
            matched_drop_ex = m_cl - m_cd
            gate_pass = (matched_drop_ex >= 0.10) and (restore_ex >= 0.08)
            ceiling_gates[mk][cond] = {
                "clean_dense_ind_traj": round(clean_dense_ex, 6),
                "cond_dense_ind_traj": round(cond_dense_ex, 6),
                "oracle16_ind_traj": round(oracle16_ex, 6),
                "full_panel_distractor_drop": round(drop_ex, 6),
                "matched_subset_pairs": n_match,
                "matched_subset_clean_dense_ind_traj": round(m_cl, 6),
                "matched_subset_cond_dense_ind_traj": round(m_cd, 6),
                "matched_subset_distractor_drop": round(matched_drop_ex, 6),
                "oracle_restore": round(restore_ex, 6),
                "gate_pass": gate_pass,
            }

    # Three Primary Conjunctive Families (F1, F2, F3) — Joint 3-Family Holm at alpha = 0.05 (full precision!)
    def build_sup_family(mk: str, cond: str, sup_comparators: list[str], ni_comparators: list[str] | None = None) -> dict[str, Any]:
        n_p = models_summary[mk]["conditions"][cond]["n_pairs"]
        gpass = ceiling_gates[mk][cond]["gate_pass"]
        sup_comps = []
        ni_comps = []
        comp_ps: list[float] = []
        all_sup_ok = True
        all_ni_ok = True

        for b in sup_comparators:
            c = paired_contrast("P3", b, flags_store[(mk, cond, "P3")], flags_store[(mk, cond, b)], n_p)
            ex = c["_exact"]
            eff_ok = (ex["d_ind"] >= 0.08) and (ex["d_rel"] >= 0.05) and (ex["d_cf"] > 0.0)
            dir_p = 1.0 if ex["d_ind"] <= 0.0 else c["raw_p_ind_traj"]
            out_c = strip_exact(c)
            out_c["model"] = mk
            out_c["condition"] = cond
            out_c["component_type"] = "superiority"
            out_c["effect_and_cf_guard_pass"] = eff_ok
            out_c["directional_raw_p_ind_traj"] = dir_p
            all_sup_ok = all_sup_ok and eff_ok
            comp_ps.append(dir_p)
            sup_comps.append(out_c)

        for b in (ni_comparators or []):
            c = paired_contrast("P3", b, flags_store[(mk, cond, "P3")], flags_store[(mk, cond, b)], n_p)
            ex = c["_exact"]
            ni_ok = (ex["lower95_1s"] > NI_MARGIN) and (ex["p_ni"] < 0.05)
            out_c = strip_exact(c)
            out_c["model"] = mk
            out_c["condition"] = cond
            out_c["component_type"] = "noninferiority"
            out_c["margin"] = NI_MARGIN
            out_c["ni_bound_pass"] = ni_ok
            all_ni_ok = all_ni_ok and ni_ok
            comp_ps.append(ex["p_ni"])
            ni_comps.append(out_c)

        fam_raw_p = max(comp_ps) if comp_ps else 1.0
        res: dict[str, Any] = {
            "model": mk,
            "condition": cond,
            "gate_pass": gpass,
            "all_superiority_guards_pass": all_sup_ok,
            "conjunctive_raw_p": fam_raw_p,
            "superiority_contrasts": sup_comps,
        }
        if ni_comparators:
            res["all_ni_bounds_pass"] = all_ni_ok
            res["ni_contrasts"] = ni_comps
            sup_only_p = max(c["directional_raw_p_ind_traj"] for c in sup_comps)
            res["superiority_only_unadjusted_raw_p"] = sup_only_p
            res["superiority_only_unadjusted_descriptive_pass"] = bool(gpass and all_sup_ok and sup_only_p < 0.05)
        return res

    f1 = build_sup_family("qwen05", "multi_rev", ["dense", "dual_shuffled", "v1_living_ema", "v1_frozen_qend"])
    f2 = build_sup_family("smol360", "misleading", ["dense", "dual_shuffled", "dual_r1"])
    f3 = build_sup_family("qwen05", "misleading", ["dense", "dual_shuffled"], ["v1_living_ema", "v1_frozen_qend"])

    fam_holm_ps = holm_adjust([f1["conjunctive_raw_p"], f2["conjunctive_raw_p"], f3["conjunctive_raw_p"]])
    for fam, hp in zip((f1, f2, f3), fam_holm_ps):
        fam["conjunctive_holm_p"] = hp
        guards_ok = fam["all_superiority_guards_pass"] and fam.get("all_ni_bounds_pass", True)
        fam["pass"] = bool(fam["gate_pass"] and guards_ok and hp < 0.05)

    # Family 4: 9-test Mechanism Decomposition (Separate Joint Holm at alpha = 0.05, full precision!)
    f4_specs = [
        ("qwen05", "multi_rev", "P3", "q3_hyst", "q2_lexical_channel"),
        ("qwen05", "misleading", "P3", "q3_hyst", "q2_lexical_channel"),
        ("smol360", "misleading", "P3", "q3_hyst", "q2_lexical_channel"),
        ("qwen05", "multi_rev", "P3", "dual_frozen", "generation_plasticity"),
        ("qwen05", "misleading", "P3", "dual_frozen", "generation_plasticity"),
        ("smol360", "misleading", "P3", "dual_frozen", "generation_plasticity"),
        ("qwen05", "multi_rev", "P3", "dual_r1", "full_question_replay"),
        ("qwen05", "misleading", "P3", "dual_r1", "full_question_replay"),
        ("smol360", "misleading", "P3", "dual_r1", "full_question_replay"),
    ]
    f4_rows = []
    f4_exact_ds = []
    for mk, cond, a, b, mech in f4_specs:
        n_p = models_summary[mk]["conditions"][cond]["n_pairs"]
        c = paired_contrast(a, b, flags_store[(mk, cond, a)], flags_store[(mk, cond, b)], n_p)
        f4_exact_ds.append(c["_exact"]["d_ind"])
        out_c = strip_exact(c)
        out_c["model"] = mk
        out_c["condition"] = cond
        out_c["mechanism"] = mech
        out_c["gate_pass"] = ceiling_gates[mk][cond]["gate_pass"]
        f4_rows.append(out_c)

    f4_holm = holm_adjust([r["raw_p_ind_traj"] for r in f4_rows])
    for r, d_ex, hp in zip(f4_rows, f4_exact_ds, f4_holm):
        r["holm_p_ind_traj"] = hp
        r["pass"] = bool(r["gate_pass"] and abs(d_ex) >= 0.05 and hp < 0.05)
        r["direction"] = "positive" if d_ex > 0.0 else ("negative" if d_ex < 0.0 else "zero")

    f4_interactions = {}
    for mk, cond in (("qwen05", "multi_rev"), ("qwen05", "misleading"), ("smol360", "misleading")):
        n_p = models_summary[mk]["conditions"][cond]["n_pairs"]
        f4_interactions[f"{mk}_{cond}"] = factorial_interaction_contrast(
            flags_store[(mk, cond, "P3")],
            flags_store[(mk, cond, "dual_frozen")],
            flags_store[(mk, cond, "q3_hyst")],
            flags_store[(mk, cond, "q3_frozen")],
            n_p,
        )

    def _f4_cell_pos(mk: str, cond: str, mech: str) -> bool:
        return any(r["model"] == mk and r["condition"] == cond and r["mechanism"] == mech and r["pass"] and r["direction"] == "positive" for r in f4_rows)

    any_neg_f4 = any(r["pass"] and r["direction"] == "negative" for r in f4_rows)
    f4 = {
        "n_tests": len(f4_rows),
        "n_passed": sum(int(r["pass"]) for r in f4_rows),
        "q2_qwen_misleading_win": _f4_cell_pos("qwen05", "misleading", "q2_lexical_channel"),
        "hyst_qwen_multirev_win": _f4_cell_pos("qwen05", "multi_rev", "generation_plasticity"),
        "any_negative_mechanism_harm": any_neg_f4,
        "contrasts": f4_rows,
        "descriptive_factorial_interactions": f4_interactions,
    }

    # Descriptive & probe contrasts
    def _desc(mk: str, cond: str, a: str, b: str) -> dict[str, Any]:
        n_p = models_summary[mk]["conditions"][cond]["n_pairs"]
        return strip_exact(paired_contrast(a, b, flags_store[(mk, cond, a)], flags_store[(mk, cond, b)], n_p))

    p3_vs_q3h_mrev_raw = paired_contrast(
        "P3", "q3_hyst",
        flags_store[("qwen05", "multi_rev", "P3")],
        flags_store[("qwen05", "multi_rev", "q3_hyst")],
        n_mrev,
    )
    q2_mrev_harm_guard_triggered = (
        p3_vs_q3h_mrev_raw["_exact"]["d_ind"] <= -0.05
        or p3_vs_q3h_mrev_raw["_exact"]["d_cf"] < 0.0
    )

    word_vs_dense_raw = paired_contrast("P3", "dense", flags_store[("qwen05", "wording_probe", "P3")], flags_store[("qwen05", "wording_probe", "dense")], n_prb)
    sw_vs_dense_raw = paired_contrast("P3", "dense", flags_store[("qwen05", "status_switch_probe", "P3")], flags_store[("qwen05", "status_switch_probe", "dense")], n_prb)

    descriptive: dict[str, Any] = {
        "qwen05_multi_rev_P3_vs_q3_frozen": _desc("qwen05", "multi_rev", "P3", "q3_frozen"),
        "qwen05_multi_rev_P3_vs_causal_oracle_16": _desc("qwen05", "multi_rev", "P3", "causal_oracle_16"),
        "qwen05_misleading_P3_vs_v1_living": _desc("qwen05", "misleading", "P3", "v1_living_ema"),
        "qwen05_misleading_P3_vs_v1_frozen": _desc("qwen05", "misleading", "P3", "v1_frozen_qend"),
        "qwen05_misleading_P3_vs_q3_frozen": _desc("qwen05", "misleading", "P3", "q3_frozen"),
        "smol360_misleading_P3_vs_v1_living": _desc("smol360", "misleading", "P3", "v1_living_ema"),
        "smol360_misleading_P3_vs_v1_frozen": _desc("smol360", "misleading", "P3", "v1_frozen_qend"),
        "smol360_misleading_P3_vs_q3_frozen": _desc("smol360", "misleading", "P3", "q3_frozen"),
        "qwen05_wording_probe_P3_vs_dense": strip_exact(word_vs_dense_raw),
        "qwen05_wording_probe_P3_vs_q3_hyst": _desc("qwen05", "wording_probe", "P3", "q3_hyst"),
        "qwen05_status_switch_P3_vs_dense": strip_exact(sw_vs_dense_raw),
        "qwen05_status_switch_P3_vs_q3_hyst": _desc("qwen05", "status_switch_probe", "P3", "q3_hyst"),
        "qwen05_adv_negation_P3_vs_dense": _desc("qwen05", "adv_negation_probe", "P3", "dense"),
        "qwen05_adv_negation_P3_vs_q3_hyst": _desc("qwen05", "adv_negation_probe", "P3", "q3_hyst"),
        "qwen05_adv_negation_q3_hyst_vs_dense": _desc("qwen05", "adv_negation_probe", "q3_hyst", "dense"),
    }

    # Safety guards (full precision!)
    safety: dict[str, Any] = {}
    all_clean_tok_ok = True
    all_pad_ok = True
    for mk in MODELS_REQUIRED:
        clean_dense_rows = raw_by_model[mk]["conditions"]["clean"]["arms"]["dense"]
        clean_p3_rows = raw_by_model[mk]["conditions"]["clean"]["arms"]["P3"]
        tok_mismatches = sum(int(a["gen_ids"] != b["gen_ids"]) for a, b in zip(clean_dense_rows, clean_p3_rows))
        clean_tok_ok = (tok_mismatches == 0)
        c_cmp = paired_contrast("P3", "dense", flags_store[(mk, "clean", "P3")], flags_store[(mk, "clean", "dense")], n_safe)
        p_cmp = paired_contrast("P3", "dense", flags_store[(mk, "neutral_pad", "P3")], flags_store[(mk, "neutral_pad", "dense")], n_safe)
        pad_ok = (p_cmp["_exact"]["d_ind"] >= -0.02)
        all_clean_tok_ok = all_clean_tok_ok and clean_tok_ok
        all_pad_ok = all_pad_ok and pad_ok
        safety[mk] = {
            "clean_token_mismatches": tok_mismatches,
            "clean_token_identity_pass": clean_tok_ok,
            "clean_contrast": strip_exact(c_cmp),
            "neutral_pad_pass": pad_ok,
            "neutral_pad_contrast": strip_exact(p_cmp),
        }

    # Exact template sensitivity check (full precision)
    sw_p3_rows = raw_by_model["qwen05"]["conditions"]["status_switch_probe"]["arms"]["P3"]
    sw_qhit_ex = sum(int(r["focus"]["latent_qend_top"]) == int(r["target_slot"]) for r in sw_p3_rows) / len(sw_p3_rows)
    restrict_template = (
        word_vs_dense_raw["_exact"]["d_ind"] < 0.05
        or sw_vs_dense_raw["_exact"]["d_ind"] < 0.05
        or sw_qhit_ex < 0.50
    )

    retirement_criteria = {
        "invalidate_clean_token_mismatch": not all_clean_tok_ok,
        "block_broad_safety_claim": not all_pad_ok,
        "retire_shared_name_recovery": not f1["pass"],
        "retire_smol_full_replay_advantage": not f2["pass"],
        "withhold_qwen_full_retention": not f3["pass"],
        "block_cross_model_recovery": not (f2["pass"] and f3["pass"]),
        "withhold_q2_entity_rescue_credit": not f4["q2_qwen_misleading_win"],
        "withhold_generation_plasticity_replication": not f4["hyst_qwen_multirev_win"],
        "report_mechanism_specific_harm": any_neg_f4,
        "withhold_q2_preserves_multirev_claim": q2_mrev_harm_guard_triggered,
        "restrict_to_original_template": restrict_template,
    }

    verdicts = {
        "clean_token_identity_pass": all_clean_tok_ok,
        "neutral_pad_safety_pass": all_pad_ok,
        "f1_qwen_shared_name_recovery_pass": f1["pass"],
        "f2_smol_full_replay_recovery_pass": f2["pass"],
        "f3_qwen_full_retention_pass": f3["pass"],
        "descriptive_f3_qwen_superiority_only_unadjusted_pass": f3["superiority_only_unadjusted_descriptive_pass"],
        "f4_mechanism_n_passed": f4["n_passed"],
        "strict_operand_audit_mismatches": total_operand_audit_mismatches,
        "strict_credited_extra_lines": total_credited_extra_lines,
        "retirement_criteria": retirement_criteria,
    }

    out: dict[str, Any] = {
        "schema_version": "living_attention_reasoning_v3_summary_v1",
        "mode": mode,
        "vocab_set": "DEV_V3" if exploratory else "CONF_V3",
        "vocab_audit": vocab_audit,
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
            "f3_qwen_full_retention": f3,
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
    ap = argparse.ArgumentParser(description="Score Living Attention Suppression v3 receipts (pure stdlib).")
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
