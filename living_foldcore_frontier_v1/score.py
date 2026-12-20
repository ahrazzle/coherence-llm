"""Pure-stdlib statistical verifier & scorer for Living FoldCore Working Memory Frontier Suite v1.

Zero external dependencies (no torch, numpy, or scipy). Recomputes every outcome directly from
raw generated text against deterministically reconstructed panel ground truth, independently
reconstructs causal downstream routing from stored applied hot-page transitions and answer-bearing
page spans, verifies SHA-256 sidecars and distinct Pass 1 (-B) vs Pass 2 (-B -O) byte-exact replay,
and evaluates all preregistered Stage 1 hypotheses:
  - Stage 1 Primary Conjunctive 3-Family Holm-Bonferroni (F1, F2, F3) at alpha = 0.05.
  - Predeclared 8-Contrast Diagnostic Holm Set (separate from primary credit).
  - Cross-Architecture Hybrid Radar Localization Diagnostic (LFM2-350M).
  - Independent Systems Telemetry & Post-Prefill Physical Timing Exact Sign Test (F2 B=1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from . import audit_vocab as AV
from . import panel as P

SUITE_DIR = Path(__file__).resolve().parent
ALPHA = 0.05
MIN_SUP_GAIN = 0.05
NI_MARGIN = -0.05
MIN_CLEAN_CLUTTER_DROP = 0.10
MIN_ORACLE_RESTORE = 0.08
MIN_R_ACTIVE = 0.75
MAX_NEUTRAL_LOSS = 0.02

LOCKED_BUNDLE_FILES: list[str] = [
    "__init__.py",
    "PROTOCOL.md",
    "audit_vocab.py",
    "conf_vocab.json",
    "engine.py",
    "historical_exclusions.json",
    "panel.py",
    "run.py",
    "score.py",
    "test_suite.py",
]


# ==============================================================================
# PURE-STDLIB EXACT FINITE-SAMPLE STATISTICS
# ==============================================================================

def exact_mcnemar(a_vals: list[int], b_vals: list[int], directional_positive: bool = True) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on independent binary pairs (A - B)."""
    if len(a_vals) != len(b_vals) or not a_vals:
        raise ValueError("exact_mcnemar requires equal non-empty binary vectors")
    n = len(a_vals)
    w = sum(1 for a, b in zip(a_vals, b_vals) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_vals, b_vals) if a == 0 and b == 1)
    m = w + l
    diff = (w - l) / n
    if m == 0:
        p = 1.0
    else:
        tail = sum(math.comb(m, j) for j in range(min(w, l) + 1))
        p_two = min(1.0, 2.0 * tail / (2 ** m))
        p = 1.0 if (directional_positive and w <= l) else p_two
    return {
        "n": n, "a_ok": sum(a_vals), "b_ok": sum(b_vals),
        "a_rate": round(sum(a_vals) / n, 6), "b_rate": round(sum(b_vals) / n, 6),
        "diff": round(diff, 6), "wins": w, "losses": l, "discordant": m, "p_value": p,
    }


def exact_sign_flip_dp(diffs: list[int]) -> dict[str, Any]:
    """Exact two-sided sign-flip test over integer paired-world totals D_i in {-2, -1, 0, 1, 2}.
    Exact under the stronger paired sign-symmetry null on exchangeable world differences."""
    n = len(diffs)
    nz = [abs(int(d)) for d in diffs if d != 0]
    obs = sum(diffs)
    m = len(nz)
    if m == 0:
        return {"n_worlds": n, "nonzero": 0, "sum_diff": obs, "mean_per_history": 0.0, "p_two_sided": 1.0}
    dp: dict[int, int] = {0: 1}
    for v in nz:
        nxt: dict[int, int] = {}
        for s, c in dp.items():
            nxt[s + v] = nxt.get(s + v, 0) + c
            nxt[s - v] = nxt.get(s - v, 0) + c
        dp = nxt
    total = 2 ** m
    extreme = sum(c for s, c in dp.items() if abs(s) >= abs(obs))
    return {
        "n_worlds": n, "nonzero": m, "sum_diff": obs,
        "mean_per_history": round(obs / (2.0 * n), 6),
        "p_two_sided": min(1.0, extreme / total),
    }


def exact_ni_mixture_evalue(xs: list[float], margin: float = NI_MARGIN) -> dict[str, Any]:
    """Exact permutation-invariant finite-sample bounded-mean mixture e-value NI test.
    Tests H0: E[X] <= margin for independent X_i in [-1, 1] over uniform grid u_k = k/100."""
    n = len(xs)
    if n == 0:
        raise ValueError("empty xs for NI test")
    for x in xs:
        if not math.isfinite(x) or x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
            raise ValueError(f"NI input out of [-1, 1]: {x}")

    def log_e_at(m: float) -> float:
        denom = 1.0 + m
        if denom <= 0.0:
            return -math.inf
        log_terms: list[float] = []
        for k in range(1, 101):
            u = k / 100.0
            s = 0.0
            dead = False
            for x in xs:
                f = (1.0 - u) + u * (1.0 + x) / denom
                if f <= 0.0:
                    dead = True
                    break
                s += math.log(f)
            if not dead:
                log_terms.append(s)
        if not log_terms:
            return -math.inf
        mx = max(log_terms)
        return mx + math.log(sum(math.exp(t - mx) for t in log_terms) / 100.0)

    le = log_e_at(margin)
    p_ni = 1.0 if le <= 0.0 else min(1.0, math.exp(-le))

    target = math.log(20.0)
    lo, hi = -0.999, 1.0
    if log_e_at(lo) < target:
        lcb = -1.0
    else:
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if log_e_at(mid) >= target:
                lo = mid
            else:
                hi = mid
        lcb = lo

    mean_x = sum(xs) / n
    return {
        "n_worlds": n, "mean_diff": round(mean_x, 6), "margin": margin,
        "log_e_value": (round(le, 6) if math.isfinite(le) else None),
        "p_value": p_ni, "lcb_95": round(lcb, 6),
    }


def exact_one_sided_sign_test(wins: int, losses: int) -> float:
    m = wins + losses
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, j) for j in range(wins, m + 1))
    return min(1.0, tail / (2 ** m))


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, max(running_max, p * (m - rank)))
        running_max = val
        adj[name] = val
    return adj


# ==============================================================================
# PROVENANCE, SIDECAR & DISTINCT TWO-PASS REPLAY VERIFICATION
# ==============================================================================

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sidecar(path: Path) -> str:
    sc = path.with_name(path.name + ".sha256")
    if not sc.exists():
        raise RuntimeError(f"missing .sha256 sidecar for {path.name}")
    line = sc.read_text(encoding="utf-8").strip()
    parts = line.split()
    if len(parts) < 2 or parts[1] != path.name:
        raise RuntimeError(f"malformed sidecar {sc.name}: {line!r}")
    actual = sha256_file(path)
    if actual != parts[0]:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}: expected {parts[0]}, got {actual}")
    return actual


def compute_bundle_sha256() -> str:
    h = hashlib.sha256()
    for rel in LOCKED_BUNDLE_FILES:
        fp = SUITE_DIR / rel
        h.update(rel.encode("utf-8") + b"\0" + fp.read_bytes() + b"\0")
    return h.hexdigest()


def verify_replay_dir(p1_dir: Path, p2_dir: Path, shard_names: list[str], require_distinct_opt: bool = True) -> dict[str, Any]:
    if p1_dir.resolve() == p2_dir.resolve():
        raise RuntimeError("Pass 1 and Pass 2 directories must be distinct!")
    out: dict[str, Any] = {"shards": {}}
    for sn in shard_names:
        f1 = p1_dir / sn; f2 = p2_dir / sn
        if not f1.exists() or not f2.exists():
            raise RuntimeError(f"missing shard {sn} in pass1 or pass2 dir")
        d1 = verify_sidecar(f1); d2 = verify_sidecar(f2)
        b1 = f1.read_bytes(); b2 = f2.read_bytes()
        if b1 != b2 or d1 != d2:
            raise RuntimeError(f"REPLAY MISMATCH on {sn}: pass1={d1} vs pass2={d2}")
        out["shards"][sn] = {"sha256": d1, "bytes": len(b1), "byte_exact": True}

    # Verify non-deterministic execution metadata sidecars prove distinct -B vs -B -O passes!
    m1_p = p1_dir / "run_meta.json"; m2_p = p2_dir / "run_meta.json"
    if m1_p.exists() and m2_p.exists():
        verify_sidecar(m1_p); verify_sidecar(m2_p)
        m1 = json.loads(m1_p.read_text(encoding="utf-8"))
        m2 = json.loads(m2_p.read_text(encoding="utf-8"))
        opt1 = int(m1.get("sys_flags_optimize", -1))
        opt2 = int(m2.get("sys_flags_optimize", -1))
        if require_distinct_opt and not (opt1 == 0 and opt2 >= 1):
            raise RuntimeError(f"distinct -B (opt=0) vs -B -O (opt>=1) passes required; got opt1={opt1}, opt2={opt2}")
        out["pass1_meta"] = {"optimize": opt1, "pid": m1.get("pid"), "device": m1.get("device")}
        out["pass2_meta"] = {"optimize": opt2, "pid": m2.get("pid"), "device": m2.get("device")}
    elif require_distinct_opt:
        raise RuntimeError("missing run_meta.json sidecar in pass1 or pass2 dir")
    return out


# ==============================================================================
# INDEPENDENT CAUSAL ROUTING RECONSTRUCTION (P1.2 FIX!)
# ==============================================================================

def reconstruct_genuine_downstream_wake(rec: dict[str, Any]) -> bool:
    """Independently reconstruct causal downstream routing strictly from raw applied transitions,
    answer-bearing required page spans, and field delimiter steps (NEVER trusts stored boolean!)."""
    ans_req = rec["answer_required_pages"]
    trans = rec["hot_transitions"]
    pipe_steps = rec["hop_field_pipe_step"]
    n_hops = len(ans_req)
    if int(rec["dense_fallbacks"]) > 0 or not trans:
        return False
    first_step: list[int | None] = [None] * n_hops
    for step_idx, hot_pages in trans:
        hs = set(hot_pages)
        for hi in range(n_hops):
            req_s = set(ans_req[hi])
            if first_step[hi] is None and req_s and req_s.issubset(hs):
                first_step[hi] = int(step_idx)
    if first_step[0] != 0 or any(x is None for x in first_step):
        return False
    # Must genuinely wake at least one downstream hop AFTER step 0 (excludes simultaneous static exposure!)
    if not any(x is not None and x > 0 for x in first_step[1:]):
        return False
    if not all(first_step[i] <= first_step[i + 1] for i in range(n_hops - 1)):  # type: ignore[operator]
        return False
    # Explicit causal field deadline: missing delimiter FAILS!
    for hi in range(1, n_hops):
        fs = pipe_steps[hi]
        if fs is None or first_step[hi] > int(fs) + 2:  # type: ignore[operator]
            return False
    return True


# ==============================================================================
# FAMILY SCORERS (RECOMPUTE EVERYTHING DIRECTLY FROM RAW TEXT + PANEL GROUND TRUTH)
# ==============================================================================

def _index_by_wt(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    idx: dict[tuple[int, int], dict[str, Any]] = {}
    for r in rows:
        key = (int(r["world_id"]), int(r.get("twin_id", 0)))
        if key in idx:
            raise RuntimeError(f"duplicate (world_id, twin_id) row: {key}")
        idx[key] = r
    return idx


def _yoked_matching_report(lp_rows: list[dict[str, Any]], yk_rows: list[dict[str, Any]]) -> dict[str, Any]:
    lp_kv = sum(int(r["hot_kv_toks"]) for r in lp_rows)
    yk_kv = sum(int(r["hot_kv_toks"]) for r in yk_rows)
    rel_err = abs(lp_kv - yk_kv) / max(1, lp_kv)
    lp_f = sum(int(r["faults"]) for r in lp_rows)
    yk_f = sum(int(r["faults"]) for r in yk_rows)
    lp_len = sum(len(r["gen_ids"]) for r in lp_rows) / max(1, len(lp_rows))
    yk_len = sum(len(r["gen_ids"]) for r in yk_rows) / max(1, len(yk_rows))
    return {
        "intervention_label": "mechanistic_yoked_cursor_intervention",
        "living_hot_kv_toks": lp_kv, "yoked_hot_kv_toks": yk_kv,
        "relative_kv_token_diff": round(rel_err, 6),
        "living_faults": lp_f, "yoked_faults": yk_f,
        "living_mean_gen_len": round(lp_len, 3), "yoked_mean_gen_len": round(yk_len, 3),
    }


def score_f1(shard: dict[str, Any]) -> dict[str, Any]:
    mode = shard["mode"]; seed = int(shard["seed"]); nw = int(shard["n_worlds"])
    panel = P.build_f1_symbolic_panel(mode, seed, n_worlds=nw)
    if panel["panel_sha256"] != shard["panel_sha256"]:
        raise RuntimeError("F1 panel_sha256 mismatch!")

    arms = shard["arms"]
    req_primary = ["living_phys", "dense", "frozen2", "random_cursor_yoked"]
    req_diag = ["clean_dense", "frozen1", "shuffled_live", "oracle_all"]
    by_arm = {a: _index_by_wt(arms[a]) for a in req_primary + req_diag}

    strict: dict[str, list[int]] = {a: [] for a in req_primary + req_diag}
    relaxed: dict[str, list[int]] = {a: [] for a in req_primary}
    both_cf: dict[str, list[int]] = {a: [] for a in req_primary}
    cf_totals: dict[str, list[int]] = {a: [] for a in req_primary}
    wake_rout: dict[str, list[int]] = {a: [] for a in req_primary}

    for wi, w in enumerate(panel["worlds"]):
        it0 = w["twins"][0]; it1 = w["twins"][1]
        for a in req_primary + req_diag:
            r0 = by_arm[a][(wi, 0)]
            _, ok0 = P.parse_sym_strict(r0["text"], it0)
            strict[a].append(int(ok0))
        for a in req_primary:
            r0 = by_arm[a][(wi, 0)]; r1 = by_arm[a][(wi, 1)]
            _, ok0 = P.parse_sym_strict(r0["text"], it0)
            _, ok1 = P.parse_sym_strict(r1["text"], it1)
            relaxed[a].append(int(P.parse_sym_relaxed(r0["text"], it0)))
            both_cf[a].append(int(ok0 and ok1))
            cf_totals[a].append(int(ok0) + int(ok1))
            wake_rout[a].append(int(reconstruct_genuine_downstream_wake(r0)))

    clean_rate = sum(strict["clean_dense"]) / nw
    dense_rate = sum(strict["dense"]) / nw
    oracle_rate = sum(strict["oracle_all"]) / nw
    prereq_ok = (clean_rate - dense_rate) >= MIN_CLEAN_CLUTTER_DROP and (oracle_rate - dense_rate) >= MIN_ORACLE_RESTORE

    comps = {}
    guards_ok = True
    for comp in ("dense", "frozen2", "random_cursor_yoked"):
        mc = exact_mcnemar(strict["living_phys"], strict[comp], directional_positive=True)
        rel_diff = (sum(relaxed["living_phys"]) - sum(relaxed[comp])) / nw
        cf_mc = exact_mcnemar(both_cf["living_phys"], both_cf[comp], directional_positive=True)
        sf = exact_sign_flip_dp([a - b for a, b in zip(cf_totals["living_phys"], cf_totals[comp])])
        rout_diff = (sum(wake_rout["living_phys"]) - sum(wake_rout[comp])) / nw
        g_ok = (mc["diff"] >= MIN_SUP_GAIN) and (rel_diff > 0.0) and (cf_mc["diff"] > 0.0)
        if comp == "random_cursor_yoked":
            g_ok = g_ok and (rout_diff > 0.0)
        if not g_ok:
            guards_ok = False
        comps[comp] = {
            "primary_mcnemar": mc,
            "relaxed_diff": round(rel_diff, 6),
            "cf_both_correct_mcnemar": cf_mc,
            "cf_clustered_sign_flip": sf,
            "reconstructed_downstream_wake_diff": round(rout_diff, 6),
            "guards_passed": g_ok,
        }

    lp0 = [by_arm["living_phys"][(wi, 0)] for wi in range(nw)]
    yk0 = [by_arm["random_cursor_yoked"][(wi, 0)] for wi in range(nw)]
    r_act = 1.0 - (sum(r["hot_kv_toks"] for r in lp0) / max(1, sum(r["full_kv_toks"] for r in lp0)))
    fb_tot = sum(int(r["dense_fallbacks"]) for r in lp0)

    p_raw = max(c["primary_mcnemar"]["p_value"] for c in comps.values()) if prereq_ok else 1.0
    diags = {
        "F1_living_vs_frozen1": exact_mcnemar(strict["living_phys"], strict["frozen1"], directional_positive=False),
        "F1_living_vs_shuffled": exact_mcnemar(strict["living_phys"], strict["shuffled_live"], directional_positive=False),
    }

    return {
        "n_worlds": nw,
        "arm_primary_rates": {a: round(sum(strict[a]) / nw, 6) for a in req_primary + req_diag},
        "arm_primary_counts": {a: sum(strict[a]) for a in req_primary + req_diag},
        "reconstructed_wake_rates": {a: round(sum(wake_rout[a]) / nw, 6) for a in req_primary},
        "prerequisites": {
            "clean_minus_dense": round(clean_rate - dense_rate, 6),
            "oracle_minus_dense": round(oracle_rate - dense_rate, 6),
            "passed": prereq_ok,
        },
        "comparisons": comps,
        "guards_passed": guards_ok,
        "family_p_raw": p_raw,
        "systems": {
            "r_active": round(r_act, 6),
            "total_faults": sum(int(r["faults"]) for r in lp0),
            "dense_fallbacks": fb_tot,
            "unconditional_k2_bound_held": (fb_tot == 0),
            "yoked_budget_match": _yoked_matching_report(lp0, yk0),
        },
        "diagnostics": diags,
    }


def score_f2(shard: dict[str, Any], timing_shard: dict[str, Any] | None = None) -> dict[str, Any]:
    mode = shard["mode"]; seed = int(shard["seed"]); nw = int(shard["n_worlds"]); nf = int(shard["n_fillers"])
    panel = P.build_f2_prose_panel(mode, seed, n_worlds=nw, n_fillers=nf)
    if panel["panel_sha256"] != shard["panel_sha256"]:
        raise RuntimeError("F2 panel_sha256 mismatch!")

    arms = shard["arms"]
    req_primary = ["living_phys", "dense", "frozen2", "random_cursor_yoked"]
    req_diag = ["clean_dense", "frozen1", "shuffled_live", "oracle_all", "oracle_k2"]
    req_abl = ["living_ref0", "living_ord_sharp"]
    by_arm = {a: _index_by_wt(arms[a]) for a in req_primary + req_diag + req_abl}

    strict: dict[str, list[int]] = {a: [] for a in req_primary + req_diag}
    relaxed: dict[str, list[int]] = {a: [] for a in req_primary}
    both_cf: dict[str, list[int]] = {a: [] for a in req_primary}
    cf_totals: dict[str, list[int]] = {a: [] for a in req_primary}
    wake_rout: dict[str, list[int]] = {a: [] for a in req_primary}

    for wi, w in enumerate(panel["worlds"]):
        it0 = w["twins"][0]; it1 = w["twins"][1]
        for a in req_primary + req_diag:
            r0 = by_arm[a][(wi, 0)]
            _, _, ok0 = P.parse_prose3_strict(r0["text"], it0)
            strict[a].append(int(ok0))
        for a in req_primary:
            r0 = by_arm[a][(wi, 0)]; r1 = by_arm[a][(wi, 1)]
            _, _, ok0 = P.parse_prose3_strict(r0["text"], it0)
            _, _, ok1 = P.parse_prose3_strict(r1["text"], it1)
            relaxed[a].append(int(P.parse_prose3_relaxed(r0["text"], it0)))
            both_cf[a].append(int(ok0 and ok1))
            cf_totals[a].append(int(ok0) + int(ok1))
            wake_rout[a].append(int(reconstruct_genuine_downstream_wake(r0)))

    n_abl = int(shard["n_ablation_worlds"])
    abl_ref0, abl_ord, abl_base = [], [], []
    for wi in range(n_abl):
        it0 = panel["worlds"][wi]["twins"][0]
        abl_base.append(strict["living_phys"][wi])
        abl_ref0.append(int(P.parse_prose3_strict(by_arm["living_ref0"][(wi, 0)]["text"], it0)[2]))
        abl_ord.append(int(P.parse_prose3_strict(by_arm["living_ord_sharp"][(wi, 0)]["text"], it0)[2]))

    clean_rate = sum(strict["clean_dense"]) / nw
    dense_rate = sum(strict["dense"]) / nw
    oracle_all_rate = sum(strict["oracle_all"]) / nw
    oracle_k2_rate = sum(strict["oracle_k2"]) / nw
    best_oracle = max(oracle_all_rate, oracle_k2_rate)
    prereq_ok = (clean_rate - dense_rate) >= MIN_CLEAN_CLUTTER_DROP and (best_oracle - dense_rate) >= MIN_ORACLE_RESTORE

    lp0 = [by_arm["living_phys"][(wi, 0)] for wi in range(nw)]
    yk0 = [by_arm["random_cursor_yoked"][(wi, 0)] for wi in range(nw)]
    tot_hot = sum(int(r["hot_kv_toks"]) for r in lp0)
    tot_full = sum(int(r["full_kv_toks"]) for r in lp0)
    r_act = 1.0 - (tot_hot / max(1, tot_full))
    fb_tot = sum(int(r["dense_fallbacks"]) for r in lp0)
    res_guard_ok = r_act >= MIN_R_ACTIVE

    comps = {}
    guards_ok = res_guard_ok
    for comp in ("dense", "frozen2", "random_cursor_yoked"):
        mc = exact_mcnemar(strict["living_phys"], strict[comp], directional_positive=True)
        rel_diff = (sum(relaxed["living_phys"]) - sum(relaxed[comp])) / nw
        cf_mc = exact_mcnemar(both_cf["living_phys"], both_cf[comp], directional_positive=True)
        sf = exact_sign_flip_dp([a - b for a, b in zip(cf_totals["living_phys"], cf_totals[comp])])
        rout_diff = (sum(wake_rout["living_phys"]) - sum(wake_rout[comp])) / nw
        g_ok = (mc["diff"] >= MIN_SUP_GAIN) and (rel_diff > 0.0) and (cf_mc["diff"] > 0.0)
        if comp == "random_cursor_yoked":
            g_ok = g_ok and (rout_diff > 0.0)
        if not g_ok:
            guards_ok = False
        comps[comp] = {
            "primary_mcnemar": mc,
            "relaxed_diff": round(rel_diff, 6),
            "cf_both_correct_mcnemar": cf_mc,
            "cf_clustered_sign_flip": sf,
            "reconstructed_downstream_wake_diff": round(rout_diff, 6),
            "guards_passed": g_ok,
        }

    p_raw = max(c["primary_mcnemar"]["p_value"] for c in comps.values()) if (prereq_ok and res_guard_ok) else 1.0
    diags = {
        "F2_living_vs_frozen1": exact_mcnemar(strict["living_phys"], strict["frozen1"], directional_positive=False),
        "F2_living_vs_shuffled": exact_mcnemar(strict["living_phys"], strict["shuffled_live"], directional_positive=False),
        "F2_ref6_vs_ref0": exact_mcnemar(abl_base, abl_ref0, directional_positive=False),
        "F2_spatial_vs_ordinary_sharp": exact_mcnemar(abl_base, abl_ord, directional_positive=False),
    }

    # Physical post-prefill timing sub-protocol using statistics.median (P1.6 fix!)
    timing_summary = None
    if timing_shard is not None:
        e2e_ratios, dec_ratios = [], []
        e2e_wins = e2e_losses = dec_wins = dec_losses = 0
        for row in timing_shard["rows"]:
            d_e2e = statistics.median(x["post_prefill_e2e_ms"] for x in row["dense"])
            p_e2e = statistics.median(x["post_prefill_e2e_ms"] for x in row["living_phys"])
            d_dec = statistics.median(x["decode_ms"] for x in row["dense"])
            p_dec = statistics.median(x["decode_ms"] for x in row["living_phys"])
            er = d_e2e / max(p_e2e, 1e-6); dr = d_dec / max(p_dec, 1e-6)
            e2e_ratios.append(er); dec_ratios.append(dr)
            if er > 1.0: e2e_wins += 1
            elif er < 1.0: e2e_losses += 1
            if dr > 1.0: dec_wins += 1
            elif dr < 1.0: dec_losses += 1
        m_e2e = float(statistics.median(e2e_ratios))
        m_dec = float(statistics.median(dec_ratios))
        p_e2e_sign = exact_one_sided_sign_test(e2e_wins, e2e_losses)
        p_dec_sign = exact_one_sided_sign_test(dec_wins, dec_losses)
        timing_summary = {
            "n_worlds": len(timing_shard["rows"]),
            "interval_scope": "post_prefill_request_latency_and_decode_only",
            "median_post_prefill_e2e_speed_ratio": round(m_e2e, 4),
            "median_decode_speed_ratio": round(m_dec, 4),
            "e2e_faster_worlds": e2e_wins, "e2e_slower_worlds": e2e_losses,
            "e2e_sign_test_p": p_e2e_sign,
            "dec_faster_worlds": dec_wins, "dec_slower_worlds": dec_losses,
            "dec_sign_test_p": p_dec_sign,
            "post_prefill_speed_claim_passed": (m_e2e > 1.05 and p_e2e_sign < ALPHA),
        }

    return {
        "n_worlds": nw,
        "leakage_audit": panel["leakage_audit"],
        "arm_primary_rates": {a: round(sum(strict[a]) / nw, 6) for a in req_primary + req_diag},
        "arm_primary_counts": {a: sum(strict[a]) for a in req_primary + req_diag},
        "reconstructed_wake_rates": {a: round(sum(wake_rout[a]) / nw, 6) for a in req_primary},
        "prerequisites": {
            "clean_minus_dense": round(clean_rate - dense_rate, 6),
            "oracle_all_minus_dense": round(oracle_all_rate - dense_rate, 6),
            "oracle_k2_minus_dense": round(oracle_k2_rate - dense_rate, 6),
            "passed": prereq_ok,
        },
        "comparisons": comps,
        "guards_passed": guards_ok,
        "family_p_raw": p_raw,
        "systems": {
            "r_active": round(r_act, 6),
            "resource_guard_75pct_passed": res_guard_ok,
            "total_faults": sum(int(r["faults"]) for r in lp0),
            "total_demotions": sum(int(r["demotions"]) for r in lp0),
            "total_refractory_exclusions": sum(int(r["refractory_exclusions"]) for r in lp0),
            "dense_fallbacks": fb_tot,
            "unconditional_k2_bound_held": (fb_tot == 0),
            "avg_backing_kv_mb": round(sum(r["backing_kv_bytes"] for r in lp0) / max(1, nw) / (1024 * 1024), 3),
            "avg_hot_buf_mb": round(sum(r["hot_buf_bytes"] for r in lp0) / max(1, nw) / (1024 * 1024), 3),
            "yoked_budget_match": _yoked_matching_report(lp0, yk0),
            "timing": timing_summary,
        },
        "diagnostics": diags,
    }


def score_f3(shard: dict[str, Any]) -> dict[str, Any]:
    mode = shard["mode"]; seed = int(shard["seed"]); nm = int(shard["n_main_worlds"])
    panel = P.build_f3_panel(mode, seed, n_main=nm)
    if panel["panel_sha256"] != shard["panel_sha256"]:
        raise RuntimeError("F3 panel_sha256 mismatch!")

    conds = shard["conditions"]

    def score_cond_arm(cname: str, arm: str) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], list[int]], int]:
        items_map = {(it["world_id"], it["order"]): it for it in panel["conditions"][cname]}
        ok_map: dict[tuple[int, int], int] = {}
        gen_map: dict[tuple[int, int], list[int]] = {}
        trunc_cnt = 0
        for r in conds[cname][arm]:
            key = (int(r["world_id"]), int(r["order"]))
            eos_hit = bool(r.get("eos_hit", True))
            if not eos_hit:
                trunc_cnt += 1
            # Preregistered truncation policy: truncated outputs ALWAYS count as failure!
            ok_map[key] = int(eos_hit and P.parse_f3_strict(r["text"], items_map[key]))
            gen_map[key] = list(r["gen_ids"])
        if len(ok_map) != len(items_map):
            raise RuntimeError(f"incomplete F3 rows for {cname}/{arm}: {len(ok_map)} != {len(items_map)}")
        return ok_map, gen_map, trunc_cnt

    def paired_world_means(a_map: dict[tuple[int, int], int], b_map: dict[tuple[int, int], int], n_w: int) -> list[float]:
        return [((a_map[(wi, 0)] - b_map[(wi, 0)]) + (a_map[(wi, 1)] - b_map[(wi, 1)])) / 2.0 for wi in range(n_w)]

    scores: dict[str, dict[str, dict[tuple[int, int], int]]] = {}
    gens: dict[str, dict[str, dict[tuple[int, int], list[int]]]] = {}
    rates: dict[str, dict[str, float]] = {}
    truncs: dict[str, dict[str, int]] = {}
    for cname, arm_dict in conds.items():
        scores[cname] = {}; gens[cname] = {}; rates[cname] = {}; truncs[cname] = {}
        for arm in arm_dict:
            sm, gm, tc = score_cond_arm(cname, arm)
            scores[cname][arm] = sm; gens[cname][arm] = gm; truncs[cname][arm] = tc
            rates[cname][arm] = round(sum(sm.values()) / len(sm), 6)

    clean_keys = sorted(gens["clean"]["dense"].keys())
    clean_exact_id = all(gens["clean"]["coupled_raw6"][k] == gens["clean"]["dense"][k] for k in clean_keys)
    np_diff = rates["neutral_pad"]["coupled_raw6"] - rates["neutral_pad"]["dense"]
    np_ok = (np_diff >= -MAX_NEUTRAL_LOSS - 1e-12)
    ss_diff_vs_p3 = rates["status_switch"]["coupled_raw6"] - rates["status_switch"]["P3_add"]
    safety_ok = clean_exact_id and np_ok

    an_c0 = [scores["adv_negation"]["coupled_raw6"][(wi, 0)] for wi in range(nm)]
    an_p0 = [scores["adv_negation"]["P3_add"][(wi, 0)] for wi in range(nm)]
    an_d0 = [scores["adv_negation"]["dense"][(wi, 0)] for wi in range(nm)]
    an_sup = exact_mcnemar(an_c0, an_p0, directional_positive=True)
    an_xs_p3 = paired_world_means(scores["adv_negation"]["coupled_raw6"], scores["adv_negation"]["P3_add"], nm)
    an_sup_ok = (an_sup["diff"] >= MIN_SUP_GAIN) and (sum(an_xs_p3) / nm >= MIN_SUP_GAIN)

    ni_an_q3 = exact_ni_mixture_evalue(paired_world_means(scores["adv_negation"]["coupled_raw6"], scores["adv_negation"]["Q3_hyst"], nm))
    ni_mr_q3 = exact_ni_mixture_evalue(paired_world_means(scores["multi_rev"]["coupled_raw6"], scores["multi_rev"]["Q3_hyst"], nm))
    ni_ms_p3 = exact_ni_mixture_evalue(paired_world_means(scores["misleading"]["coupled_raw6"], scores["misleading"]["P3_add"], nm))
    ni_lc_p3 = exact_ni_mixture_evalue(paired_world_means(scores["long_clean"]["coupled_raw6"], scores["long_clean"]["P3_add"], nm))
    ni_lcl_p3 = exact_ni_mixture_evalue(paired_world_means(scores["long_clutter"]["coupled_raw6"], scores["long_clutter"]["P3_add"], nm))

    primary_ps = [
        an_sup["p_value"], ni_an_q3["p_value"], ni_mr_q3["p_value"],
        ni_ms_p3["p_value"], ni_lc_p3["p_value"], ni_lcl_p3["p_value"],
    ]
    guards_ok = safety_ok and an_sup_ok
    p_raw = max(primary_ps) if safety_ok else 1.0

    mr_c0 = [scores["multi_rev"]["coupled_raw6"][(wi, 0)] for wi in range(nm)]
    mr_p0 = [scores["multi_rev"]["P3_add"][(wi, 0)] for wi in range(nm)]
    diags = {
        "F3_coupled_vs_dense_adv_negation": exact_mcnemar(an_c0, an_d0, directional_positive=False),
        "F3_coupled_vs_P3_multi_rev": exact_mcnemar(mr_c0, mr_p0, directional_positive=False),
    }

    beats_dense_an = rates["adv_negation"]["coupled_raw6"] > rates["adv_negation"]["dense"]
    return {
        "n_main_worlds": nm,
        "max_new_tokens": int(shard.get("max_new_tokens", P.F3_MAX_NEW_TOKENS)),
        "condition_arm_rates": rates,
        "truncation_counts": truncs,
        "safety_guards": {
            "clean_exact_token_identity": clean_exact_id,
            "neutral_pad_diff_vs_dense": round(np_diff, 6),
            "neutral_pad_guard_passed": np_ok,
            "status_switch_diff_vs_P3": round(ss_diff_vs_p3, 6),
            "passed": safety_ok,
        },
        "primary_components": {
            "adv_negation_sup_vs_P3": an_sup,
            "adv_negation_2order_mean_vs_P3": round(sum(an_xs_p3) / nm, 6),
            "adv_negation_ni_vs_Q3": ni_an_q3,
            "multi_rev_ni_vs_Q3": ni_mr_q3,
            "misleading_ni_vs_P3": ni_ms_p3,
            "long_clean_ni_vs_P3": ni_lc_p3,
            "long_clutter_ni_vs_P3": ni_lcl_p3,
        },
        "guards_passed": guards_ok,
        "family_p_raw": p_raw,
        "beats_dense_on_adv_negation": beats_dense_an,
        "diagnostics": diags,
    }


def score_lfm2_radar(shard: dict[str, Any]) -> dict[str, Any]:
    rows = shard["rows"]; n = len(rows)
    radar_hits = [int(int(r["radar_slot"]) == int(r["hop1_slot"])) for r in rows]
    first_hits = [int(r["first_pos_hit"]) for r in rows]
    lex_hits = [int(r["lexical_hit"]) for r in rows]
    mc_first = exact_mcnemar(radar_hits, first_hits, directional_positive=True)
    k = sum(radar_hits)
    p_chance = sum(math.comb(n, j) * ((1 / 16) ** j) * ((15 / 16) ** (n - j)) for j in range(k, n + 1))
    return {
        "n_worlds": n,
        "radar_acc": round(k / n, 6), "radar_hits": k,
        "first_pos_acc": round(sum(first_hits) / n, 6),
        "lexical_oracle_acc": round(sum(lex_hits) / n, 6),
        "uniform_chance": 0.0625,
        "p_vs_chance": min(1.0, p_chance),
        "vs_first_pos_mcnemar": mc_first,
        "scope": "cross-architecture radar observability only (not adaptive routing)",
    }


def score_stage1(evidence_dir: Path, replay_dir: Path | None = None, verify_bundle: bool = True) -> dict[str, Any]:
    shards = ["f1_qwen05.json", "f2_qwen05.json", "f3_qwen05.json", "lfm2_radar.json", "manifest.json"]
    digests = {sn: verify_sidecar(evidence_dir / sn) for sn in shards}

    f1_d = json.loads((evidence_dir / "f1_qwen05.json").read_text(encoding="utf-8"))
    f2_d = json.loads((evidence_dir / "f2_qwen05.json").read_text(encoding="utf-8"))
    f3_d = json.loads((evidence_dir / "f3_qwen05.json").read_text(encoding="utf-8"))
    lfm_d = json.loads((evidence_dir / "lfm2_radar.json").read_text(encoding="utf-8"))
    mode = str(f1_d["mode"])

    # P1.7 fix: confirmatory verdicts REQUIRE a verified distinct Pass 2 (-B -O) replay directory!
    if mode == "conf" and replay_dir is None:
        raise RuntimeError("confirmatory scoring requires --replay-dir (distinct Pass 2 -B -O directory)")
    replay_check = (
        verify_replay_dir(evidence_dir, replay_dir, shards, require_distinct_opt=(mode == "conf"))
        if replay_dir is not None else None
    )

    tim_p = evidence_dir / "timing_f2_qwen05.json"
    tim_d = json.loads(tim_p.read_text(encoding="utf-8")) if tim_p.exists() else None
    if tim_p.exists():
        verify_sidecar(tim_p)

    bundle_now = compute_bundle_sha256()
    prov_heads = {d["provenance"]["git_head"] for d in (f1_d, f2_d, f3_d, lfm_d)}
    prov_bundles = {d["provenance"]["pre_run_bundle_sha256"] for d in (f1_d, f2_d, f3_d, lfm_d)}
    if len(prov_heads) != 1 or len(prov_bundles) != 1:
        raise RuntimeError(f"inconsistent provenance across shards: heads={prov_heads}, bundles={prov_bundles}")
    if mode == "conf":
        for d in (f1_d, f2_d, f3_d, lfm_d):
            if d["provenance"].get("git_dirty"):
                raise RuntimeError("confirmatory shard recorded dirty Git provenance!")
    if verify_bundle and next(iter(prov_bundles)) != bundle_now:
        raise RuntimeError(f"bundle hash drift: shard={next(iter(prov_bundles))} vs current={bundle_now}")

    vocab_audit = AV.audit_vocabularies()
    s1 = score_f1(f1_d)
    s2 = score_f2(f2_d, timing_shard=tim_d)
    s3 = score_f3(f3_d)
    slfm = score_lfm2_radar(lfm_d)

    raw_fam_p = {"F1": s1["family_p_raw"], "F2": s2["family_p_raw"], "F3": s3["family_p_raw"]}
    holm_fam_p = holm_bonferroni(raw_fam_p)

    fam_pass = {
        "F1": bool(s1["prerequisites"]["passed"] and s1["guards_passed"] and holm_fam_p["F1"] < ALPHA),
        "F2": bool(s2["prerequisites"]["passed"] and s2["guards_passed"] and holm_fam_p["F2"] < ALPHA),
        "F3": bool(s3["guards_passed"] and holm_fam_p["F3"] < ALPHA),
    }

    diag_all: dict[str, dict[str, Any]] = {}
    diag_all.update(s1["diagnostics"])
    diag_all.update(s2["diagnostics"])
    diag_all.update(s3["diagnostics"])
    diag_holm = holm_bonferroni({k: v["p_value"] for k, v in diag_all.items()})
    diag_verdicts = {
        k: {
            **v, "p_holm": diag_holm[k],
            "passed_signed_5pp": bool(abs(v["diff"]) >= MIN_SUP_GAIN and diag_holm[k] < ALPHA),
            "direction": ("gain" if v["diff"] > 0 else ("harm" if v["diff"] < 0 else "tie")),
        }
        for k, v in diag_all.items()
    }

    return {
        "schema_version": "living_foldcore_frontier_v1_verdict",
        "mode": mode, "seed": f1_d["seed"],
        "confirmatory_credit_eligible": bool(mode == "conf" and replay_check is not None),
        "provenance": f1_d["provenance"],
        "shard_sha256": digests,
        "byte_exact_replay": replay_check,
        "vocab_audit": vocab_audit,
        "stage1_primary_holm": {
            "alpha": ALPHA,
            "raw_p": raw_fam_p,
            "holm_p": holm_fam_p,
            "passed": fam_pass,
            "all_three_passed": all(fam_pass.values()),
        },
        "F1": s1,
        "F2": s2,
        "F3": s3,
        "diagnostic_8contrast_holm": diag_verdicts,
        "lfm2_hybrid_radar": slfm,
        "stage2_gpu_replication": {
            "status": "DEFERRED_TO_SEPARATE_LOCKED_SUITE",
            "interim_credit": 0,
            "note": "Stage 2 cloud GPU cross-scale replication (Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct) is deferred to a separately locked follow-on suite with zero interim credit here.",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-stdlib verifier & scorer for Living FoldCore Frontier v1")
    ap.add_argument("--dir", type=str, required=True, help="Pass 1 evidence directory")
    ap.add_argument("--replay-dir", type=str, default="", help="Pass 2 (-B -O) directory (REQUIRED for confirmatory mode)")
    ap.add_argument("--no-bundle-check", action="store_true", help="Skip bundle hash equality check (for post-doc commits)")
    ap.add_argument("--out", type=str, default="", help="Optional output verdict JSON path")
    args = ap.parse_args()

    res = score_stage1(
        Path(args.dir),
        replay_dir=(Path(args.replay_dir) if args.replay_dir else None),
        verify_bundle=(not args.no_bundle_check),
    )
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
        print(f"[VERDICT WRITTEN] {args.out}", flush=True)
    print(f"[STAGE 1 SUMMARY] mode={res['mode']} credit={res['confirmatory_credit_eligible']} "
          f"all_three={res['stage1_primary_holm']['all_three_passed']} | "
          f"passed={res['stage1_primary_holm']['passed']} | "
          f"holm_p={ {k: round(v, 8) for k, v in res['stage1_primary_holm']['holm_p'].items()} }", flush=True)


if __name__ == "__main__":
    main()
