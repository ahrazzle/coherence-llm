"""Pure-stdlib statistical verifier & scorer for Living Coherence Reasoning Suite v1.

Zero external dependencies (no torch, numpy, or scipy). Recomputes every metric, failure
category, stratification, paired causal decomposition, and exact finite-sample test directly
from raw generated text/token-IDs against deterministically reconstructed panel ground truth.

Primary confirmatory architecture (Astra Co-Design §§2-6):
  - Two independent primary families jointly Holm-Bonferroni adjusted at alpha = 0.05:
    1. F1_UnicityHandoff (Track 2 — Single-Pass Living Attention Bias `U`):
       Superiority (`m=0` bounded-mean mixture e-value + observed >= +5 pp) over P3_add,
       Q3_hyst, and dense on adv_negation (N=384); NI (`m=-0.05`) vs Q3_hyst on multi_rev
       (N=512) and vs P3_add on misleading (N=512), long_clean (N=192), long_clutter (N=224);
       clean (N=64) exact token-ID identity with dense; neutral_pad (N=192) loss <= 2 pp.
    2. F2_PrefillDecontam (Track 1 — Causal Prefill Contamination Law `C - U = (S - U) + (F - S) + (C - F)`):
       Shared N=384 worlds across adv_negation and status_switch: C > U on adv_negation
       (`m=0` + >= +5 pp), C > U on status_switch (`m=0` + >= +5 pp), decisive causal
       centerpiece F > S on equally weighted within-world mixture (`m=0` + >= +5 pp),
       C clean exact identity & neutral_pad loss <= 2 pp, shared top_qend(U) selector integrity,
       and 100% first-block negative-control identity (`b* == 0 => S.gen_ids == F.gen_ids`).
  - Preregistered secondary studies (zero primary rescue credit):
    F3_BlindProseDecontam (64 worlds), Paired Opposite-Instruction Unseen Wording (48 worlds),
    Matched Structural Competition Probe (k_match in {1,2,3,6}), 64-world Ablations & Selector
    Controls, Generation-Time Plasticity Telemetry, Failure Taxonomy & Stratification, and
    Descriptive Balanced B=1 Timing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from . import audit_vocab as AV
from . import panel as P

SUITE_DIR = Path(__file__).resolve().parent
ALPHA = 0.05
MIN_SUP_GAIN = 0.05
NI_MARGIN = -0.05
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

DETERMINISTIC_SHARDS: list[str] = [
    "arith_primary.json",
    "arith_secondary.json",
    "prose_decontam.json",
    "manifest.json",
]


# ==============================================================================
# PURE-STDLIB EXACT FINITE-SAMPLE STATISTICS
# ==============================================================================

def exact_mcnemar(a_vals: list[int], b_vals: list[int], directional_positive: bool = True) -> dict[str, Any]:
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


def exact_bounded_mean_mixture_evalue(xs: list[float], margin: float) -> dict[str, Any]:
    """Exact permutation-invariant finite-sample bounded-mean mixture e-value test (Astra §6).
    Tests H0: E[D] <= margin for independent bounded world outcomes D_i in [-1, 1] over
    uniform grid u_k = k/100 (k=1..100):
      E(m) = (1/100) * sum_{k=1}^{100} prod_i [1 + (k/100) * (D_i - m) / (1 + m)],
      p = min(1, 1 / E(m)).
    Used identically for superiority (m = 0.0) and non-inferiority (m = -0.05)."""
    n = len(xs)
    if n == 0:
        raise ValueError("empty xs for bounded-mean mixture e-value test")
    if margin <= -1.0 or margin >= 1.0:
        raise ValueError(f"margin must lie in (-1, 1), got {margin}")
    for x in xs:
        if not math.isfinite(x) or x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
            raise ValueError(f"input out of [-1, 1]: {x}")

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
                f = 1.0 + u * (x - m) / denom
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
    p_val = 1.0 if (not math.isfinite(le) or le <= 0.0) else min(1.0, math.exp(-le))

    target = math.log(20.0)
    lo, hi = -0.999, 0.999
    if log_e_at(lo) < target:
        lcb = -1.0
    else:
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            if log_e_at(mid) >= target:
                lo = mid
            else:
                hi = mid
        lcb = lo

    mean_x = sum(xs) / n
    pos_w = sum(1 for x in xs if x > 1e-12)
    neg_w = sum(1 for x in xs if x < -1e-12)
    tie_w = n - pos_w - neg_w
    return {
        "n_worlds": n, "mean_diff": round(mean_x, 6), "margin": margin,
        "world_wins": pos_w, "world_losses": neg_w, "world_ties": tie_w,
        "log_e_value": (round(le, 6) if math.isfinite(le) else None),
        "p_value": p_val, "lcb_95": round(lcb, 6),
    }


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
# PROVENANCE, SIDECAR & TWO-PASS BYTE-EXACT REPLAY VERIFICATION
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

    m1_p = p1_dir / "run_meta.json"; m2_p = p2_dir / "run_meta.json"
    if m1_p.exists() and m2_p.exists():
        verify_sidecar(m1_p); verify_sidecar(m2_p)
        m1 = json.loads(m1_p.read_text(encoding="utf-8"))
        m2 = json.loads(m2_p.read_text(encoding="utf-8"))
        opt1 = int(m1.get("sys_flags_optimize", -1))
        opt2 = int(m2.get("sys_flags_optimize", -1))
        dwb1 = int(m1.get("sys_flags_dont_write_bytecode", -1))
        dwb2 = int(m2.get("sys_flags_dont_write_bytecode", -1))
        if require_distinct_opt:
            if not (opt1 == 0 and opt2 >= 1):
                raise RuntimeError(f"distinct -B (opt=0) vs -B -O (opt>=1) passes required; got opt1={opt1}, opt2={opt2}")
            if not (dwb1 == 1 and dwb2 == 1):
                raise RuntimeError(f"both passes require -B (dont_write_bytecode=1); got dwb1={dwb1}, dwb2={dwb2}")
        out["pass1_meta"] = {"optimize": opt1, "dont_write_bytecode": dwb1, "pid": m1.get("pid"), "device": m1.get("device")}
        out["pass2_meta"] = {"optimize": opt2, "dont_write_bytecode": dwb2, "pid": m2.get("pid"), "device": m2.get("device")}
    elif require_distinct_opt:
        raise RuntimeError("missing run_meta.json sidecar in pass1 or pass2 dir")
    return out


# ==============================================================================
# ARITHMETIC PRIMARY SCORING (F1_UnicityHandoff + F2_PrefillDecontam)
# ==============================================================================

def _score_arith_rows(
    rows: list[dict[str, Any]], items_map: dict[tuple[int, int], dict[str, Any]], label: str,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], dict[str, Any]], dict[str, int]]:
    ok_map: dict[tuple[int, int], int] = {}
    rec_map: dict[tuple[int, int], dict[str, Any]] = {}
    tax: Counter[str] = Counter()
    for r in rows:
        key = (int(r["world_id"]), int(r["order"]))
        if key in ok_map:
            raise RuntimeError(f"duplicate row {key} in {label}")
        it = items_map[key]
        eos_hit = bool(r.get("eos_hit", False))
        cat = P.classify_arith_outcome(r["text"], eos_hit, it)
        tax[cat] += 1
        ok_map[key] = int(cat == "correct")
        rec_map[key] = r
    if len(ok_map) != len(items_map):
        raise RuntimeError(f"incomplete rows in {label}: {len(ok_map)} != {len(items_map)}")
    return ok_map, rec_map, dict(sorted(tax.items()))


def _world_diffs(a_map: dict[tuple[int, int], int], b_map: dict[tuple[int, int], int], n_w: int) -> list[float]:
    return [0.5 * ((a_map[(wi, 0)] - b_map[(wi, 0)]) + (a_map[(wi, 1)] - b_map[(wi, 1)])) for wi in range(n_w)]


def _order_mcnemars(a_map: dict[tuple[int, int], int], b_map: dict[tuple[int, int], int], n_w: int) -> dict[str, Any]:
    return {
        "order0": exact_mcnemar([a_map[(w, 0)] for w in range(n_w)], [b_map[(w, 0)] for w in range(n_w)], directional_positive=False),
        "order1": exact_mcnemar([a_map[(w, 1)] for w in range(n_w)], [b_map[(w, 1)] for w in range(n_w)], directional_positive=False),
    }


def _stratify_records(
    ok_map: dict[tuple[int, int], int], rec_map: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    by_slot: dict[str, list[int]] = {}
    by_name_toks: dict[str, list[int]] = {}
    by_dist_bin: dict[str, list[int]] = {}
    for k, ok in ok_map.items():
        r = rec_map[k]
        by_slot.setdefault(str(r["tgt"]), []).append(ok)
        st = r.get("strat", {})
        if st:
            by_name_toks.setdefault(str(st.get("tname_tok_len", 0)), []).append(ok)
            d = int(st.get("tgt_dist_to_handoff", 0))
            dbin = "near(<70)" if d < 70 else ("mid(70-139)" if d < 140 else "far(>=140)")
            by_dist_bin.setdefault(dbin, []).append(ok)
    def agg(d: dict[str, list[int]]) -> dict[str, Any]:
        return {k: {"n": len(v), "rate": round(sum(v) / len(v), 6)} for k, v in sorted(d.items())}
    return {"by_tgt_slot": agg(by_slot), "by_tname_tok_len": agg(by_name_toks), "by_dist_to_handoff": agg(by_dist_bin)}


def score_arith_primary(shard: dict[str, Any]) -> dict[str, Any]:
    mode = shard["mode"]; seed = int(shard["seed"])
    n_ov = None if mode == "conf" else int(shard["condition_world_counts"]["multi_rev"])
    panel = P.build_arith_panel(mode, seed, n_override=n_ov)
    if panel["panel_sha256"] != shard["panel_sha256"]:
        raise RuntimeError("arith_primary panel_sha256 mismatch!")

    counts = panel["condition_world_counts"]
    conds = shard["conditions"]
    scores: dict[str, dict[str, dict[tuple[int, int], int]]] = {}
    recs: dict[str, dict[str, dict[tuple[int, int], dict[str, Any]]]] = {}
    rates: dict[str, dict[str, float]] = {}
    taxonomies: dict[str, dict[str, dict[str, int]]] = {}

    for cname, arm_dict in conds.items():
        items_map = {(it["world_id"], it["order"]): it for it in panel["conditions"][cname]}
        scores[cname] = {}; recs[cname] = {}; rates[cname] = {}; taxonomies[cname] = {}
        for arm, rows in arm_dict.items():
            sm, rm, tx = _score_arith_rows(rows, items_map, f"{cname}/{arm}")
            scores[cname][arm] = sm; recs[cname][arm] = rm; taxonomies[cname][arm] = tx
            rates[cname][arm] = round(sum(sm.values()) / len(sm), 6)

    # --- FAMILY 1: F1_UnicityHandoff (Single-Pass U) ---
    n_an = counts["adv_negation"]; n_mr = counts["multi_rev"]; n_ms = counts["misleading"]
    n_lc = counts["long_clean"]; n_lcl = counts["long_clutter"]; n_np = counts["neutral_pad"]
    n_cl = counts["clean"]; n_ss = counts["status_switch"]

    f1_clean_keys = sorted(recs["clean"]["dense"].keys())
    u_clean_exact_id = all(recs["clean"]["U"][k]["gen_ids"] == recs["clean"]["dense"][k]["gen_ids"] for k in f1_clean_keys)
    u_np_diff = rates["neutral_pad"]["U"] - rates["neutral_pad"]["dense"]
    u_np_ok = (u_np_diff >= -MAX_NEUTRAL_LOSS - 1e-12)
    f1_safety_ok = u_clean_exact_id and u_np_ok

    sup_an_p3 = exact_bounded_mean_mixture_evalue(_world_diffs(scores["adv_negation"]["U"], scores["adv_negation"]["P3_add"], n_an), margin=0.0)
    sup_an_q3 = exact_bounded_mean_mixture_evalue(_world_diffs(scores["adv_negation"]["U"], scores["adv_negation"]["Q3_hyst"], n_an), margin=0.0)
    sup_an_dn = exact_bounded_mean_mixture_evalue(_world_diffs(scores["adv_negation"]["U"], scores["adv_negation"]["dense"], n_an), margin=0.0)
    f1_sup_floors_ok = (
        sup_an_p3["mean_diff"] >= MIN_SUP_GAIN - 1e-12
        and sup_an_q3["mean_diff"] >= MIN_SUP_GAIN - 1e-12
        and sup_an_dn["mean_diff"] >= MIN_SUP_GAIN - 1e-12
    )

    ni_mr_q3 = exact_bounded_mean_mixture_evalue(_world_diffs(scores["multi_rev"]["U"], scores["multi_rev"]["Q3_hyst"], n_mr), margin=NI_MARGIN)
    ni_ms_p3 = exact_bounded_mean_mixture_evalue(_world_diffs(scores["misleading"]["U"], scores["misleading"]["P3_add"], n_ms), margin=NI_MARGIN)
    ni_lc_p3 = exact_bounded_mean_mixture_evalue(_world_diffs(scores["long_clean"]["U"], scores["long_clean"]["P3_add"], n_lc), margin=NI_MARGIN)
    ni_lcl_p3 = exact_bounded_mean_mixture_evalue(_world_diffs(scores["long_clutter"]["U"], scores["long_clutter"]["P3_add"], n_lcl), margin=NI_MARGIN)

    f1_guards_ok = f1_safety_ok and f1_sup_floors_ok
    f1_comp_ps = [
        sup_an_p3["p_value"], sup_an_q3["p_value"], sup_an_dn["p_value"],
        ni_mr_q3["p_value"], ni_ms_p3["p_value"], ni_lc_p3["p_value"], ni_lcl_p3["p_value"],
    ]
    f1_p_raw = max(f1_comp_ps) if f1_guards_ok else 1.0

    # F1 status_switch diagnostic + generation-time plasticity aggregate across all U conditions!
    ss_diag_u = {}
    for comp in ("dense", "P3_add", "Q3_hyst"):
        if comp in scores["status_switch"]:
            ss_diag_u[f"U_vs_{comp}"] = exact_bounded_mean_mixture_evalue(
                _world_diffs(scores["status_switch"]["U"], scores["status_switch"][comp], n_ss), margin=0.0,
            )

    u_plast_by_cond = {}
    for cname in ("adv_negation", "status_switch", "multi_rev", "misleading", "long_clean", "long_clutter"):
        rs = list(recs[cname]["U"].values())
        u_plast_by_cond[cname] = {
            "n_histories": len(rs),
            "total_nonzero_updates": sum(int(r["gen_nonzero_updates"]) for r in rs),
            "histories_with_update": sum(int(r["gen_nonzero_updates"] > 0) for r in rs),
            "mean_total_disp": round(sum(float(r["gen_total_disp"]) for r in rs) / len(rs), 4),
            "winner_flips": sum(int(bool(r["gen_winner_flipped"])) for r in rs),
            "top_qend_route_acc": round(sum(int(r["top_qend"] == r["tgt"]) for r in rs) / len(rs), 6),
            "top_k2_route_acc": round(sum(int(r["top_k2_qend"] == r["tgt"]) for r in rs) / len(rs), 6),
            "top_ho3_route_acc": round(sum(int(r["top_ho3_qend"] == r["tgt"]) for r in rs) / len(rs), 6),
            "median_u2": round(statistics.median(float(r["u2"]) for r in rs), 6),
            "median_w2": round(statistics.median(float(r["w2"]) for r in rs), 6),
        }

    f1_res = {
        "n_worlds": counts,
        "safety_guards": {
            "clean_exact_token_identity": u_clean_exact_id,
            "neutral_pad_diff_vs_dense": round(u_np_diff, 6),
            "neutral_pad_guard_passed": u_np_ok,
            "passed": f1_safety_ok,
        },
        "primary_components": {
            "adv_negation_sup_vs_P3": {**sup_an_p3, "order_mcnemar": _order_mcnemars(scores["adv_negation"]["U"], scores["adv_negation"]["P3_add"], n_an)},
            "adv_negation_sup_vs_Q3": {**sup_an_q3, "order_mcnemar": _order_mcnemars(scores["adv_negation"]["U"], scores["adv_negation"]["Q3_hyst"], n_an)},
            "adv_negation_sup_vs_dense": {**sup_an_dn, "order_mcnemar": _order_mcnemars(scores["adv_negation"]["U"], scores["adv_negation"]["dense"], n_an)},
            "multi_rev_ni_vs_Q3": {**ni_mr_q3, "order_mcnemar": _order_mcnemars(scores["multi_rev"]["U"], scores["multi_rev"]["Q3_hyst"], n_mr)},
            "misleading_ni_vs_P3": {**ni_ms_p3, "order_mcnemar": _order_mcnemars(scores["misleading"]["U"], scores["misleading"]["P3_add"], n_ms)},
            "long_clean_ni_vs_P3": {**ni_lc_p3, "order_mcnemar": _order_mcnemars(scores["long_clean"]["U"], scores["long_clean"]["P3_add"], n_lc)},
            "long_clutter_ni_vs_P3": {**ni_lcl_p3, "order_mcnemar": _order_mcnemars(scores["long_clutter"]["U"], scores["long_clutter"]["P3_add"], n_lcl)},
        },
        "sup_5pp_floors_passed": f1_sup_floors_ok,
        "guards_passed": f1_guards_ok,
        "family_p_raw": f1_p_raw,
        "status_switch_diagnostic": ss_diag_u,
        "plasticity_and_band_telemetry": u_plast_by_cond,
        "stratification": {
            "adv_negation_U": _stratify_records(scores["adv_negation"]["U"], recs["adv_negation"]["U"]),
            "misleading_U": _stratify_records(scores["misleading"]["U"], recs["misleading"]["U"]),
        },
    }

    # --- FAMILY 2: F2_PrefillDecontam (Matched 4-Arm Causal Prefill Contamination Law) ---
    if n_an != n_ss:
        raise RuntimeError(f"F2 requires matched shared worlds across adv_negation ({n_an}) and status_switch ({n_ss})")
    n_f2 = n_an

    c_clean_exact_id = all(recs["clean"]["C"][k]["gen_ids"] == recs["clean"]["dense"][k]["gen_ids"] for k in f1_clean_keys)
    c_np_diff = rates["neutral_pad"]["C"] - rates["neutral_pad"]["dense"]
    c_np_ok = (c_np_diff >= -MAX_NEUTRAL_LOSS - 1e-12)

    # Shared pre-treatment selector integrity & first-block negative control (b* == 0 => S == F!)
    sel_integrity_mismatches = 0
    b0_total = 0; b0_sf_exact = 0
    per_cond_decomp: dict[str, Any] = {}
    per_cond_subgroups: dict[str, Any] = {}

    for cname in ("adv_negation", "status_switch"):
        d_cu = _world_diffs(scores[cname]["C"], scores[cname]["U"], n_f2)
        d_su = _world_diffs(scores[cname]["S"], scores[cname]["U"], n_f2)
        d_fs = _world_diffs(scores[cname]["F"], scores[cname]["S"], n_f2)
        d_cf = _world_diffs(scores[cname]["C"], scores[cname]["F"], n_f2)
        max_alg_res = max(abs(cu - (su + fs + cf)) for cu, su, fs, cf in zip(d_cu, d_su, d_fs, d_cf))
        if max_alg_res > 1e-12:
            raise RuntimeError(f"algebraic decomposition residual > 1e-12 on {cname}: {max_alg_res}")

        c_b0_n = 0; c_b0_eq = 0
        sub_right_all = []; sub_right_b0 = []; sub_right_gt0 = []
        for wi in range(n_f2):
            for o in (0, 1):
                k = (wi, o)
                ru, rs, rf, rc = recs[cname]["U"][k], recs[cname]["S"][k], recs[cname]["F"][k], recs[cname]["C"][k]
                u_sel = int(ru["top_qend"])
                if not (int(rs["selected_slot"]) == u_sel and int(rf["selected_slot"]) == u_sel and int(rc["selected_slot"]) == u_sel):
                    sel_integrity_mismatches += 1
                if u_sel == 0:
                    c_b0_n += 1; b0_total += 1
                    if rs["gen_ids"] == rf["gen_ids"]:
                        c_b0_eq += 1; b0_sf_exact += 1
                if u_sel == int(ru["tgt"]):
                    sub_right_all.append(k)
                    if u_sel == 0:
                        sub_right_b0.append(k)
                    else:
                        sub_right_gt0.append(k)

        def _sub_rates(keys: list[tuple[int, int]]) -> dict[str, Any]:
            if not keys:
                return {"n": 0}
            return {
                "n": len(keys),
                **{a: round(sum(scores[cname][a][k] for k in keys) / len(keys), 6) for a in ("U", "S", "F", "C")},
            }

        per_cond_decomp[cname] = {
            "rates": {a: rates[cname][a] for a in ("U", "S", "F", "C")},
            "C_minus_U": {**exact_bounded_mean_mixture_evalue(d_cu, margin=0.0), "order_mcnemar": _order_mcnemars(scores[cname]["C"], scores[cname]["U"], n_f2)},
            "S_minus_U": exact_bounded_mean_mixture_evalue(d_su, margin=0.0),
            "F_minus_S": {**exact_bounded_mean_mixture_evalue(d_fs, margin=0.0), "order_mcnemar": _order_mcnemars(scores[cname]["F"], scores[cname]["S"], n_f2)},
            "C_minus_F": exact_bounded_mean_mixture_evalue(d_cf, margin=0.0),
            "algebraic_identity_max_residual": max_alg_res,
            "first_block_b0_sf_exact": f"{c_b0_eq}/{c_b0_n}",
        }
        per_cond_subgroups[cname] = {
            "pre_treatment_top_qend_correct_all": _sub_rates(sub_right_all),
            "pre_treatment_top_qend_correct_b0": _sub_rates(sub_right_b0),
            "pre_treatment_top_qend_correct_b_gt_0": _sub_rates(sub_right_gt0),
        }

    # Equally weighted within-world mixture F - S across adv_negation & status_switch!
    d_fs_adv = _world_diffs(scores["adv_negation"]["F"], scores["adv_negation"]["S"], n_f2)
    d_fs_ss = _world_diffs(scores["status_switch"]["F"], scores["status_switch"]["S"], n_f2)
    d_fs_mix = [0.5 * (a + b) for a, b in zip(d_fs_adv, d_fs_ss)]
    fs_mix_test = exact_bounded_mean_mixture_evalue(d_fs_mix, margin=0.0)

    c_gt_u_adv = per_cond_decomp["adv_negation"]["C_minus_U"]
    c_gt_u_ss = per_cond_decomp["status_switch"]["C_minus_U"]

    f2_b0_ok = (b0_sf_exact == b0_total)
    f2_sel_ok = (sel_integrity_mismatches == 0)
    f2_safety_ok = c_clean_exact_id and c_np_ok and f2_b0_ok and f2_sel_ok
    f2_floors_ok = (
        c_gt_u_adv["mean_diff"] >= MIN_SUP_GAIN - 1e-12
        and c_gt_u_ss["mean_diff"] >= MIN_SUP_GAIN - 1e-12
        and fs_mix_test["mean_diff"] >= MIN_SUP_GAIN - 1e-12
    )
    f2_guards_ok = f2_safety_ok and f2_floors_ok
    f2_p_raw = max(c_gt_u_adv["p_value"], c_gt_u_ss["p_value"], fs_mix_test["p_value"]) if f2_guards_ok else 1.0

    f2_res = {
        "n_shared_worlds": n_f2,
        "safety_and_causal_guards": {
            "clean_exact_token_identity": c_clean_exact_id,
            "neutral_pad_diff_vs_dense": round(c_np_diff, 6),
            "neutral_pad_guard_passed": c_np_ok,
            "shared_selector_integrity_mismatches": sel_integrity_mismatches,
            "first_block_b0_sf_exact": f"{b0_sf_exact}/{b0_total}",
            "first_block_negative_control_passed": f2_b0_ok,
            "passed": f2_safety_ok,
        },
        "primary_components": {
            "C_gt_U_adv_negation": c_gt_u_adv,
            "C_gt_U_status_switch": c_gt_u_ss,
            "F_gt_S_pooled_mixture": fs_mix_test,
        },
        "paired_decomposition": per_cond_decomp,
        "pre_treatment_subgroups": per_cond_subgroups,
        "sup_5pp_floors_passed": f2_floors_ok,
        "guards_passed": f2_guards_ok,
        "family_p_raw": f2_p_raw,
        "mechanistic_interpretation": "PENDING_HOLM_EVALUATION",
    }

    return {
        "condition_arm_rates": rates,
        "failure_taxonomies": taxonomies,
        "F1_UnicityHandoff": f1_res,
        "F2_PrefillDecontam": f2_res,
    }


# ==============================================================================
# SECONDARY ARITHMETIC SCORER (ABLATIONS, SELECTOR CONTROLS, WORDING, PROBE)
# ==============================================================================

def score_arith_secondary(sec_shard: dict[str, Any], pri_shard: dict[str, Any]) -> dict[str, Any]:
    mode = sec_shard["mode"]; seed = int(sec_shard["seed"])
    n_ov = None if mode == "conf" else int(pri_shard["condition_world_counts"]["multi_rev"])
    arith_panel = P.build_arith_panel(mode, seed, n_override=n_ov)

    # 1. 64-world Ablations & Selector Controls (adv_negation, misleading) + 64-world C transfer checks
    n_abl = int(sec_shard["n_ablation_worlds"])
    abl_out: dict[str, Any] = {}
    sel_out: dict[str, Any] = {}
    for cname in ("adv_negation", "misleading"):
        sub_items = {(it["world_id"], it["order"]): it for it in arith_panel["conditions"][cname] if it["world_id"] < n_abl}
        # Base U & C from primary shard restricted to worlds 0..n_abl-1
        u_rows = [r for r in pri_shard["conditions"][cname]["U"] if int(r["world_id"]) < n_abl]
        u_sm, u_rm, _ = _score_arith_rows(u_rows, sub_items, f"abl_base_{cname}/U")
        u_rate = round(sum(u_sm.values()) / len(u_sm), 6)

        abl_arms = sec_shard["ablations"][cname]
        abl_summary: dict[str, Any] = {"U_base_rate": u_rate, "n_worlds": n_abl, "arms": {}}
        for arm, rows in abl_arms.items():
            sm, rm, tx = _score_arith_rows(rows, sub_items, f"abl_{cname}/{arm}")
            diff_test = exact_bounded_mean_mixture_evalue(_world_diffs(u_sm, sm, n_abl), margin=0.0)
            extra = {}
            if arm == "U_frozen":
                gen_diffs = sum(int(u_rm[k]["gen_ids"] != rm[k]["gen_ids"]) for k in sub_items)
                extra["gen_token_diffs_U_vs_U_frozen"] = f"{gen_diffs}/{len(sub_items)}"
            abl_summary["arms"][arm] = {
                "rate": round(sum(sm.values()) / len(sm), 6),
                "U_minus_arm_mean": diff_test["mean_diff"],
                "U_minus_arm_p": diff_test["p_value"],
                "taxonomy": tx,
                **extra,
            }
        abl_out[cname] = abl_summary

        # Selector controls (C from U vs C_from_P3, C_from_Q3, C_from_rand)
        sel_arms = sec_shard["selector_controls"][cname]
        if cname == "adv_negation":
            cu_rows = [r for r in pri_shard["conditions"][cname]["C"] if int(r["world_id"]) < n_abl]
        else:
            cu_rows = sel_arms["C"]
        cu_sm, cu_rm, _ = _score_arith_rows(cu_rows, sub_items, f"sel_{cname}/C")
        sel_summary: dict[str, Any] = {"C_from_U_rate": round(sum(cu_sm.values()) / len(cu_sm), 6), "n_worlds": n_abl, "arms": {}}
        for arm in ("C_from_P3", "C_from_Q3", "C_from_rand"):
            sm, rm, tx = _score_arith_rows(sel_arms[arm], sub_items, f"sel_{cname}/{arm}")
            coinc = [k for k in sub_items if int(cu_rm[k]["selected_slot"]) == int(rm[k]["selected_slot"])]
            coinc_eq = sum(int(cu_rm[k]["gen_ids"] == rm[k]["gen_ids"]) for k in coinc)
            if coinc_eq != len(coinc):
                raise RuntimeError(f"selector control coincident-selection mismatch on {cname}/{arm}: {coinc_eq}/{len(coinc)}")
            dt = exact_bounded_mean_mixture_evalue(_world_diffs(cu_sm, sm, n_abl), margin=0.0)
            sel_summary["arms"][arm] = {
                "rate": round(sum(sm.values()) / len(sm), 6),
                "C_from_U_minus_arm": dt["mean_diff"],
                "p_value": dt["p_value"],
                "coincident_selections": f"{coinc_eq}/{len(coinc)}",
                "taxonomy": tx,
            }
        sel_out[cname] = sel_summary

    # Descriptive 64-world C transfer checks on multi_rev, long_clean, long_clutter
    transfer_out: dict[str, Any] = {}
    for cname in ("multi_rev", "long_clean", "long_clutter"):
        sub_items = {(it["world_id"], it["order"]): it for it in arith_panel["conditions"][cname] if it["world_id"] < n_abl}
        u_rows = [r for r in pri_shard["conditions"][cname]["U"] if int(r["world_id"]) < n_abl]
        u_sm, _, _ = _score_arith_rows(u_rows, sub_items, f"xfer_{cname}/U")
        c_sm, _, c_tx = _score_arith_rows(sec_shard["transfer_C"][cname], sub_items, f"xfer_{cname}/C")
        dt = exact_bounded_mean_mixture_evalue(_world_diffs(c_sm, u_sm, n_abl), margin=0.0)
        transfer_out[cname] = {
            "n_worlds": n_abl,
            "U_rate": round(sum(u_sm.values()) / len(u_sm), 6),
            "C_rate": round(sum(c_sm.values()) / len(c_sm), 6),
            "C_minus_U": dt["mean_diff"], "p_value": dt["p_value"],
            "C_taxonomy": c_tx,
        }

    # 2. Paired Opposite-Instruction Unseen Wording Probe (48 worlds x 2 directions x 2 orders)
    w_shard = sec_shard["unseen_wording"]
    w_panel = P.build_wording_panel(mode, seed, n_worlds=int(w_shard["n_worlds"]))
    if w_panel["panel_sha256"] != w_shard["panel_sha256"]:
        raise RuntimeError("unseen_wording panel_sha256 mismatch!")
    w_items = {(it["world_id"], it["order"], it["direction"]): it for it in w_panel["items"]}
    nw_w = int(w_shard["n_worlds"])
    wording_out: dict[str, Any] = {"n_worlds": nw_w, "arms": {}}
    for arm, rows in w_shard["arms"].items():
        ok_m: dict[tuple[int, int, str], int] = {}
        by_fam: dict[str, list[int]] = {}
        by_cl: dict[str, list[int]] = {}
        for r in rows:
            key = (int(r["world_id"]), int(r["order"]), str(r["direction"]))
            it = w_items[key]
            ok = int(bool(r.get("eos_hit", False)) and P.parse_arith_strict(r["text"], it))
            ok_m[key] = ok
            by_fam.setdefault(it["wording_family"], []).append(ok)
            by_cl.setdefault(it["clause_order"], []).append(ok)
        if len(ok_m) != len(w_items):
            raise RuntimeError(f"incomplete unseen_wording rows for {arm}")
        app_ok = [ok_m[(w, o, "approved")] for w in range(nw_w) for o in (0, 1)]
        can_ok = [ok_m[(w, o, "cancelled")] for w in range(nw_w) for o in (0, 1)]
        both_dir_pair = [int(ok_m[(w, o, "approved")] and ok_m[(w, o, "cancelled")]) for w in range(nw_w) for o in (0, 1)]
        both_dir_all4 = [int(all(ok_m[(w, o, d)] for o in (0, 1) for d in ("approved", "cancelled"))) for w in range(nw_w)]
        wording_out["arms"][arm] = {
            "overall_rate": round(sum(ok_m.values()) / len(ok_m), 6),
            "approved_rate": round(sum(app_ok) / len(app_ok), 6),
            "cancelled_rate": round(sum(can_ok) / len(can_ok), 6),
            "both_directions_correct_per_order": round(sum(both_dir_pair) / len(both_dir_pair), 6),
            "all_4_variants_correct_per_world": round(sum(both_dir_all4) / len(both_dir_all4), 6),
            "by_family": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_fam.items())},
            "by_clause_order": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_cl.items())},
        }

    # 3. Matched Structural Competition Probe (k_match in {1, 2, 3, 6} x 2 question modes)
    cp_shard = sec_shard["competition_probe"]
    cp_panel = P.build_competition_probe_panel(mode, seed, n_worlds=int(cp_shard["n_worlds"]))
    if cp_panel["panel_sha256"] != cp_shard["panel_sha256"]:
        raise RuntimeError("competition_probe panel_sha256 mismatch!")
    probe_out: dict[str, Any] = {
        "n_worlds": int(cp_shard["n_worlds"]),
        "length_qualification_note": "Entity-name replacement preserves block count, tags, operands, and slot index, but distinct entity names may differ in BPE token length; exact prompt_len/tgt_start/tgt_dist shift counts vs k_match=1 are reported below.",
        "by_qmode": {},
    }
    for qmode, by_k in sorted(cp_shard["by_qmode"].items()):
        probe_out["by_qmode"][qmode] = {}
        k1_rows = by_k.get("1", [])
        k1_by_wo = {(int(r["world_id"]), int(r["order"])): r for r in k1_rows}
        for k_str, rows in sorted(by_k.items(), key=lambda kv: int(kv[0])):
            n_r = len(rows)
            u2s = [float(r["u2"]) for r in rows]
            w2s = [float(r["w2"]) for r in rows]
            plen_shift = sum(int(r.get("prompt_len") != k1_by_wo[(int(r["world_id"]), int(r["order"]))].get("prompt_len")) for r in rows if (int(r["world_id"]), int(r["order"])) in k1_by_wo)
            tstart_shift = sum(int(r.get("tgt_tok_start") != k1_by_wo[(int(r["world_id"]), int(r["order"]))].get("tgt_tok_start")) for r in rows if (int(r["world_id"]), int(r["order"])) in k1_by_wo)
            tdist_shift = sum(int(r.get("tgt_dist_to_handoff") != k1_by_wo[(int(r["world_id"]), int(r["order"]))].get("tgt_dist_to_handoff")) for r in rows if (int(r["world_id"]), int(r["order"])) in k1_by_wo)
            probe_out["by_qmode"][qmode][k_str] = {
                "n_histories": n_r,
                "u2_median": round(statistics.median(u2s), 6),
                "u2_mean": round(sum(u2s) / n_r, 6),
                "w2_median": round(statistics.median(w2s), 6),
                "w2_mean": round(sum(w2s) / n_r, 6),
                "band_disagree_rate": round(sum(int(bool(r["band_disagree"])) for r in rows) / n_r, 6),
                "route_U": round(sum(int(r["top_u"] == r["tgt"]) for r in rows) / n_r, 6),
                "route_K2": round(sum(int(r["top_k2"] == r["tgt"]) for r in rows) / n_r, 6),
                "route_H3": round(sum(int(r["top_ho3"] == r["tgt"]) for r in rows) / n_r, 6),
                "prompt_len_changed_vs_k1": plen_shift,
                "tgt_start_shifted_vs_k1": tstart_shift,
                "tgt_dist_shifted_vs_k1": tdist_shift,
            }

    return {
        "ablations_64w": abl_out,
        "selector_controls_64w": sel_out,
        "transfer_C_64w": transfer_out,
        "unseen_wording_paired": wording_out,
        "structural_competition_probe": probe_out,
    }


# ==============================================================================
# SECONDARY F3_BlindProseDecontam SCORER (64 WORLDS)
# ==============================================================================

def score_prose_decontam(shard: dict[str, Any]) -> dict[str, Any]:
    mode = shard["mode"]; seed = int(shard["seed"]); nw = int(shard["n_worlds"]); nf = int(shard["n_fillers"])
    panel = P.build_prose_panel(mode, seed, n_worlds=nw, n_fillers=nf)
    if panel["panel_sha256"] != shard["panel_sha256"]:
        raise RuntimeError("prose_decontam panel_sha256 mismatch!")

    t0_arms = ["dense", "living_phys", "stale_union_original", "fresh_union_original", "fresh_union_compact", "yoked_random_union_compact"]
    t1_arms = ["dense", "living_phys", "fresh_union_compact"]
    by_arm = {a: {(int(r["world_id"]), int(r["twin_id"])): r for r in shard["arms"][a]} for a in t0_arms}

    strict0: dict[str, list[int]] = {a: [] for a in t0_arms}
    hop1_0: dict[str, list[int]] = {a: [] for a in t0_arms}
    hop2_0: dict[str, list[int]] = {a: [] for a in t0_arms}
    rel0: dict[str, list[int]] = {a: [] for a in t0_arms}
    eos0: dict[str, list[int]] = {a: [] for a in t0_arms}
    both_cf: dict[str, list[int]] = {a: [] for a in t1_arms}

    union_sizes: list[int] = []
    union_cov_all = 0
    fuc_toks = 0; yrk_toks = 0
    for wi, w in enumerate(panel["worlds"]):
        it0, it1 = w["twins"][0], w["twins"][1]
        for a in t0_arms:
            r0 = by_arm[a][(wi, 0)]
            eos_ok0 = bool(r0.get("eos_hit", False))
            d_ok, p_ok, c_ok = P.parse_prose3_strict(r0["text"], it0)
            # P2.3 fix: require eos_hit == True for strict prose accuracy!
            hop1_0[a].append(int(eos_ok0 and d_ok))
            hop2_0[a].append(int(eos_ok0 and p_ok))
            strict0[a].append(int(eos_ok0 and c_ok))
            rel0[a].append(int(P.parse_prose3_relaxed(r0["text"], it0)))
            eos0[a].append(int(eos_ok0))
        for a in t1_arms:
            r0 = by_arm[a][(wi, 0)]; r1 = by_arm[a][(wi, 1)]
            eos_ok0 = bool(r0.get("eos_hit", False))
            eos_ok1 = bool(r1.get("eos_hit", False))
            _, _, c0 = P.parse_prose3_strict(r0["text"], it0)
            _, _, c1 = P.parse_prose3_strict(r1["text"], it1)
            both_cf[a].append(int(eos_ok0 and eos_ok1 and c0 and c1))

        rf = by_arm["fresh_union_compact"][(wi, 0)]
        ry = by_arm["yoked_random_union_compact"][(wi, 0)]
        rl = by_arm["living_phys"][(wi, 0)]
        # Verify Stage-2 union matches living_phys applied hot_transitions union!
        lp_union = sorted(set().union(*(set(p) for _, p in rl["hot_transitions"])))
        if list(rf["union_pages"]) != lp_union:
            raise RuntimeError(f"prose world {wi} Stage-2 union != living_phys hot_transitions union!")
        union_sizes.append(len(lp_union))
        union_cov_all += int(bool(rf["union_covers_all_hops"]))
        fuc_toks += int(rf["union_retained_tok_count"])
        yrk_toks += int(ry["union_retained_tok_count"])

    return {
        "status": "PREREGISTERED_SECONDARY_NO_PRIMARY_RESCUE_CREDIT",
        "n_worlds": nw,
        "leakage_audit": panel["leakage_audit"],
        "twin0_strict_3field_rates": {a: round(sum(strict0[a]) / nw, 6) for a in t0_arms},
        "twin0_strict_3field_counts": {a: sum(strict0[a]) for a in t0_arms},
        "twin0_hop1_director_rates": {a: round(sum(hop1_0[a]) / nw, 6) for a in t0_arms},
        "twin0_hop2_port_rates": {a: round(sum(hop2_0[a]) / nw, 6) for a in t0_arms},
        "twin0_relaxed_code_rates": {a: round(sum(rel0[a]) / nw, 6) for a in t0_arms},
        "twin0_eos_rates": {a: round(sum(eos0[a]) / nw, 6) for a in t0_arms},
        "counterfactual_both_correct": {a: {"count": sum(both_cf[a]), "rate": round(sum(both_cf[a]) / nw, 6)} for a in t1_arms},
        "paired_contrasts_mcnemar": {
            "fresh_compact_vs_living_phys": exact_mcnemar(strict0["fresh_union_compact"], strict0["living_phys"], directional_positive=False),
            "fresh_compact_vs_dense": exact_mcnemar(strict0["fresh_union_compact"], strict0["dense"], directional_positive=False),
            "fresh_compact_vs_yoked_random": exact_mcnemar(strict0["fresh_union_compact"], strict0["yoked_random_union_compact"], directional_positive=False),
            "fresh_orig_vs_stale_orig": exact_mcnemar(strict0["fresh_union_original"], strict0["stale_union_original"], directional_positive=False),
            "fresh_compact_vs_fresh_orig": exact_mcnemar(strict0["fresh_union_compact"], strict0["fresh_union_original"], directional_positive=False),
        },
        "union_geometry": {
            "min_pages": min(union_sizes),
            "median_pages": float(statistics.median(union_sizes)),
            "max_pages": max(union_sizes),
            "all_3_hops_covered_rate": round(union_cov_all / nw, 6),
            "yoked_retained_tok_rel_err": round(abs(fuc_toks - yrk_toks) / max(1, fuc_toks), 6),
            "note": "Offline two-pass union read over scout applied pages; no unconditional k=2 memory claim.",
        },
    }


# ==============================================================================
# DESCRIPTIVE BALANCED B=1 TIMING SCORER
# ==============================================================================

def score_timing(tim_shard: dict[str, Any] | None) -> dict[str, Any] | None:
    if tim_shard is None:
        return None
    out: dict[str, Any] = {"status": "DESCRIPTIVE_ONLY"}
    for domain, arm_list, sel_key in (
        ("arithmetic", ("dense", "U", "C"), "selection_ms"),
        ("prose", ("dense", "living_phys", "fresh_union_compact"), "scout_ms"),
    ):
        rows = tim_shard.get(domain, [])
        if not rows:
            continue
        fields = ("e2e_ms", "orig_prefill_ms", sel_key, "retained_construct_ms", "second_prefill_ms", "final_decode_ms", "ttft_final_ms", "gen_tokens", "logical_kv_toks")
        per_arm: dict[str, dict[str, list[float]]] = {f: {a: [] for a in arm_list} for f in fields}
        for row in rows:
            for a in arm_list:
                reps = row[a]
                for f in fields:
                    per_arm[f][a].append(float(statistics.median(x[f] for x in reps)))
        ratios = {}
        for a in arm_list[1:]:
            rs = [x / max(d, 1e-6) for x, d in zip(per_arm["e2e_ms"][a], per_arm["e2e_ms"]["dense"])]
            ratios[f"{a}_over_dense_e2e_median_ratio"] = round(float(statistics.median(rs)), 4)
        if len(arm_list) >= 3:
            rs_21 = [x / max(d, 1e-6) for x, d in zip(per_arm["e2e_ms"][arm_list[2]], per_arm["e2e_ms"][arm_list[1]])]
            ratios[f"{arm_list[2]}_over_{arm_list[1]}_e2e_median_ratio"] = round(float(statistics.median(rs_21)), 4)
        out[domain] = {
            "n_items": len(rows),
            **{f"median_{f}": {a: round(float(statistics.median(per_arm[f][a])), 3) for a in arm_list} for f in fields},
            "paired_ratios": ratios,
        }
    return out


# ==============================================================================
# MASTER VERIFIER ENTRYPOINT
# ==============================================================================

def classify_f2_mechanistic_interpretation(
    f2_res: dict[str, Any], f2_family_passed: bool,
) -> str:
    """P1.2 fix: reserve confirmation language strictly for the final guarded, Holm-adjusted
    family decision (`f2_family_passed == True`). Component-only patterns when the family fails
    are explicitly labeled exploratory and unconfirmed."""
    if f2_family_passed:
        return "CONFIRMED_PRIMARY: practical_improvement_AND_causal_prior_prefix_exposure"
    pc = f2_res["primary_components"]
    c_adv = pc["C_gt_U_adv_negation"]
    c_ss = pc["C_gt_U_status_switch"]
    fs = pc["F_gt_S_pooled_mixture"]
    guards_ok = bool(f2_res["safety_and_causal_guards"]["passed"])
    cu_exp = (c_adv["mean_diff"] >= MIN_SUP_GAIN and c_adv["p_value"] < ALPHA and c_ss["mean_diff"] >= MIN_SUP_GAIN and c_ss["p_value"] < ALPHA)
    fs_exp = (fs["mean_diff"] >= MIN_SUP_GAIN and fs["p_value"] < ALPHA)
    if not guards_ok:
        return "UNCONFIRMED_FAMILY_FAILED_GUARD_BREACH"
    if cu_exp and fs_exp:
        return "UNCONFIRMED_FAMILY_FAILED_HOLM_EXPLORATORY_ONLY: practical_and_prefix_exposure_signals"
    if cu_exp and not fs_exp:
        return "UNCONFIRMED_FAMILY_FAILED_EXPLORATORY_ONLY: practical_improvement_without_prefix_exposure_confirmation"
    if fs_exp and not cu_exp:
        return "UNCONFIRMED_FAMILY_FAILED_EXPLORATORY_ONLY: prefix_exposure_signal_without_full_end_to_end_gain"
    return "UNCONFIRMED_FAMILY_FAILED_EXPLORATORY_ONLY: no_significant_mechanistic_or_end_to_end_gain"


def score_suite(evidence_dir: Path, replay_dir: Path | None = None, verify_bundle: bool = True) -> dict[str, Any]:
    digests = {sn: verify_sidecar(evidence_dir / sn) for sn in DETERMINISTIC_SHARDS}

    pri_d = json.loads((evidence_dir / "arith_primary.json").read_text(encoding="utf-8"))
    sec_d = json.loads((evidence_dir / "arith_secondary.json").read_text(encoding="utf-8"))
    prs_d = json.loads((evidence_dir / "prose_decontam.json").read_text(encoding="utf-8"))
    mode = str(pri_d["mode"])

    if mode == "conf" and replay_dir is None:
        raise RuntimeError("confirmatory scoring requires --replay-dir (distinct Pass 2 -B -O directory)")
    replay_check = (
        verify_replay_dir(evidence_dir, replay_dir, DETERMINISTIC_SHARDS, require_distinct_opt=(mode == "conf"))
        if replay_dir is not None else None
    )

    tim_p = evidence_dir / "timing.json"
    tim_d = json.loads(tim_p.read_text(encoding="utf-8")) if tim_p.exists() else None
    if tim_p.exists():
        verify_sidecar(tim_p)

    bundle_now = compute_bundle_sha256()
    prov_heads = {d["provenance"]["git_head"] for d in (pri_d, sec_d, prs_d)}
    prov_bundles = {d["provenance"]["pre_run_bundle_sha256"] for d in (pri_d, sec_d, prs_d)}
    if len(prov_heads) != 1 or len(prov_bundles) != 1:
        raise RuntimeError(f"inconsistent provenance across shards: heads={prov_heads}, bundles={prov_bundles}")
    if mode == "conf":
        for d in (pri_d, sec_d, prs_d):
            if d["provenance"].get("git_dirty"):
                raise RuntimeError("confirmatory shard recorded dirty Git provenance!")
    if verify_bundle and next(iter(prov_bundles)) != bundle_now:
        raise RuntimeError(f"bundle hash drift: shard={next(iter(prov_bundles))} vs current={bundle_now}")

    vocab_audit = AV.audit_vocabularies()
    pri_res = score_arith_primary(pri_d)
    sec_res = score_arith_secondary(sec_d, pri_d)
    prs_res = score_prose_decontam(prs_d)
    tim_res = score_timing(tim_d)

    raw_fam_p = {
        "F1_UnicityHandoff": pri_res["F1_UnicityHandoff"]["family_p_raw"],
        "F2_PrefillDecontam": pri_res["F2_PrefillDecontam"]["family_p_raw"],
    }
    holm_fam_p = holm_bonferroni(raw_fam_p)
    fam_pass = {
        "F1_UnicityHandoff": bool(pri_res["F1_UnicityHandoff"]["guards_passed"] and holm_fam_p["F1_UnicityHandoff"] < ALPHA),
        "F2_PrefillDecontam": bool(pri_res["F2_PrefillDecontam"]["guards_passed"] and holm_fam_p["F2_PrefillDecontam"] < ALPHA),
    }
    pri_res["F2_PrefillDecontam"]["mechanistic_interpretation"] = classify_f2_mechanistic_interpretation(
        pri_res["F2_PrefillDecontam"], fam_pass["F2_PrefillDecontam"],
    )

    return {
        "schema_version": "living_coherence_reasoning_v1_verdict",
        "mode": mode, "seed": pri_d["seed"],
        "confirmatory_credit_eligible": bool(mode == "conf" and replay_check is not None),
        "provenance": pri_d["provenance"],
        "shard_sha256": digests,
        "byte_exact_replay": replay_check,
        "vocab_audit": vocab_audit,
        "primary_2family_holm": {
            "alpha": ALPHA,
            "raw_p": raw_fam_p,
            "holm_p": holm_fam_p,
            "passed": fam_pass,
            "both_primary_passed": all(fam_pass.values()),
        },
        "condition_arm_rates": pri_res["condition_arm_rates"],
        "failure_taxonomies": pri_res["failure_taxonomies"],
        "F1_UnicityHandoff": pri_res["F1_UnicityHandoff"],
        "F2_PrefillDecontam": pri_res["F2_PrefillDecontam"],
        "secondary_arith": sec_res,
        "F3_BlindProseDecontam_secondary": prs_res,
        "timing_descriptive": tim_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-stdlib verifier & scorer for Living Coherence Reasoning Suite v1")
    ap.add_argument("--dir", type=str, required=True, help="Pass 1 evidence directory")
    ap.add_argument("--replay-dir", type=str, default="", help="Pass 2 (-B -O) directory (REQUIRED for conf mode)")
    ap.add_argument("--no-bundle-check", action="store_true", help="Skip bundle hash equality check")
    ap.add_argument("--out", type=str, default="", help="Optional output verdict JSON path")
    args = ap.parse_args()

    res = score_suite(
        Path(args.dir),
        replay_dir=(Path(args.replay_dir) if args.replay_dir else None),
        verify_bundle=(not args.no_bundle_check),
    )
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
        print(f"[VERDICT WRITTEN] {args.out}", flush=True)
    ph = res["primary_2family_holm"]
    print(f"[SUMMARY] mode={res['mode']} credit={res['confirmatory_credit_eligible']} "
          f"both_primary={ph['both_primary_passed']} | passed={ph['passed']} | "
          f"holm_p={ {k: round(v, 8) for k, v in ph['holm_p'].items()} }", flush=True)


if __name__ == "__main__":
    main()
