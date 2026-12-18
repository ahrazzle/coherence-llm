"""Deterministic verifier & statistical scorer for Living Attention Suppression.

Recomputes every parsed 3-step trajectory, relaxed final answer, arm summary, pair-clustered
exact sign-flip permutation p-value, exact two-sided McNemar p-value, paired-difference 95% CI,
prerequisite interference-ceiling gate (including matched-64-pair drop), all 4 Holm-adjusted
families, safety guards, and separate full-family vs. retirement-trigger verdicts directly from
raw per-history JSON receipts.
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

from controller import CONDITION_ARMS
from panel import (
    CONF_SEED,
    N_SAFETY_PAIRS,
    N_STRESS_PAIRS,
    build_panel,
    canonical_digest,
    parse_relaxed_final,
    parse_strict_eq3,
    require,
)

MODELS_REQUIRED = ("qwen05", "smol360")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar_two_sided(w: int, l: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (w, l)."""
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    total = 0
    for i in range(k + 1):
        total += math.comb(n, i)
    p = 2.0 * total / (2 ** n)
    return min(1.0, p)


def exact_pair_clustered_signflip_p(pair_diffs: list[int]) -> float:
    """Exact deterministic two-sided sign-flip permutation p-value for pair totals D_p in {-2,-1,0,1,2}.

    Uses exact integer dynamic programming (zero Monte Carlo noise, exact pair-level clustering).
    """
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def paired_ci_from_unit_diffs(diffs: list[float], z: float = 1.959963984540054) -> list[float]:
    """Paired normal/Wald 95% confidence interval on unit-level (pair-level) differences."""
    n = len(diffs)
    if n <= 1:
        m = diffs[0] if n == 1 else 0.0
        return [round(m, 6), round(m, 6)]
    mean_d = sum(diffs) / n
    var = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    return [round(mean_d - z * se, 6), round(mean_d + z * se, 6)]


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
    """Recompute all metrics directly from raw generated text (never trusting pre-scored flags)."""
    by_pair: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    per_row_flags: dict[tuple[int, int], dict[str, bool]] = {}

    n_fmt = n_traj = n_fin = n_relax = n_qhit = n_ehit = 0
    sum_qld = sum_qtd = sum_eld = sum_etd = sum_dk = 0.0

    for r in rows:
        txt = r["text"]
        st, fin = parse_strict_eq3(txt)
        rel = parse_relaxed_final(txt)
        fmt_ok = st is not None
        traj_ok = (st == r["states"])
        fin_ok = (fin == r["answer"])
        relax_ok = (rel == r["answer"])

        n_fmt += int(fmt_ok)
        n_traj += int(traj_ok)
        n_fin += int(fin_ok)
        n_relax += int(relax_ok)
        n_qhit += int(bool(r["qend_hit"]))
        n_ehit += int(bool(r["end_hit"]))
        sum_qld += float(r["qend_loser_delta"])
        sum_qtd += float(r["qend_target_delta"])
        sum_eld += float(r["end_loser_delta"])
        sum_etd += float(r["end_target_delta"])
        sum_dk += float(r["mean_abs_dk"])

        key = (int(r["pair_id"]), int(r["order"]))
        require(key not in per_row_flags, f"duplicate (pair_id, order): {key}")
        flags = {"fmt": fmt_ok, "traj": traj_ok, "fin": fin_ok, "relax": relax_ok}
        per_row_flags[key] = flags
        by_pair[int(r["pair_id"])].append(flags)

    n_h = len(rows)
    n_p = len(by_pair)
    require(n_h == 2 * n_p, f"incomplete counterfactual pairs: {n_h} histories vs {n_p} pairs")

    cf_traj_hits = cf_relax_hits = 0
    pair_traj_means: list[float] = []
    pair_relax_means: list[float] = []
    for pid in sorted(by_pair):
        ms = by_pair[pid]
        require(len(ms) == 2, f"pair {pid} has {len(ms)} members")
        cf_traj_hits += int(all(x["traj"] for x in ms))
        cf_relax_hits += int(all(x["relax"] for x in ms))
        pair_traj_means.append(0.5 * sum(int(x["traj"]) for x in ms))
        pair_relax_means.append(0.5 * sum(int(x["relax"]) for x in ms))

    return {
        "n_pairs": n_p,
        "n_histories": n_h,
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
        "qend_hit_rate": round(n_qhit / n_h, 6),
        "end_hit_rate": round(n_ehit / n_h, 6),
        "mean_qend_loser_delta": round(sum_qld / n_h, 4),
        "mean_qend_target_delta": round(sum_qtd / n_h, 4),
        "mean_end_loser_delta": round(sum_eld / n_h, 4),
        "mean_end_target_delta": round(sum_etd / n_h, 4),
        "mean_abs_dk": round(sum_dk / n_h, 6),
        "_flags": per_row_flags,
    }


def paired_contrast(
    arm_a: str,
    arm_b: str,
    flags_a: dict[tuple[int, int], dict[str, bool]],
    flags_b: dict[tuple[int, int], dict[str, bool]],
    n_pairs: int,
) -> dict[str, Any]:
    """Compute exact pair-clustered individual and counterfactual contrasts for (arm_a - arm_b)."""
    ind_traj_pair_totals: list[int] = []
    ind_relax_pair_totals: list[int] = []
    cf_traj_w = cf_traj_t = cf_traj_l = 0
    cf_relax_w = cf_relax_t = cf_relax_l = 0
    cf_traj_diffs: list[float] = []
    cf_relax_diffs: list[float] = []

    for pid in range(n_pairs):
        dt = 0
        dr = 0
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
        ind_traj_pair_totals.append(dt)
        ind_relax_pair_totals.append(dr)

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

    d_ind_traj = sum(ind_traj_pair_totals) / (2.0 * n_pairs)
    d_ind_relax = sum(ind_relax_pair_totals) / (2.0 * n_pairs)
    d_cf_traj = (cf_traj_w - cf_traj_l) / n_pairs
    d_cf_relax = (cf_relax_w - cf_relax_l) / n_pairs

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_pairs": n_pairs,
        "delta_ind_traj": round(d_ind_traj, 6),
        "delta_ind_traj_ci95": paired_ci_from_unit_diffs([0.5 * d for d in ind_traj_pair_totals]),
        "raw_p_ind_traj": exact_pair_clustered_signflip_p(ind_traj_pair_totals),
        "delta_ind_relax": round(d_ind_relax, 6),
        "delta_ind_relax_ci95": paired_ci_from_unit_diffs([0.5 * d for d in ind_relax_pair_totals]),
        "raw_p_ind_relax": exact_pair_clustered_signflip_p(ind_relax_pair_totals),
        "delta_cf_traj": round(d_cf_traj, 6),
        "delta_cf_traj_ci95": paired_ci_from_unit_diffs(cf_traj_diffs),
        "cf_traj_wtl": [cf_traj_w, cf_traj_t, cf_traj_l],
        "raw_p_cf_traj": exact_mcnemar_two_sided(cf_traj_w, cf_traj_l),
        "delta_cf_relax": round(d_cf_relax, 6),
        "delta_cf_relax_ci95": paired_ci_from_unit_diffs(cf_relax_diffs),
        "cf_relax_wtl": [cf_relax_w, cf_relax_t, cf_relax_l],
        "raw_p_cf_relax": exact_mcnemar_two_sided(cf_relax_w, cf_relax_l),
    }


def score_folder(folder: str | Path, replay_dir: str | Path | None = None, exploratory: bool = False) -> dict[str, Any]:
    folder = Path(folder)
    raw_models: dict[str, dict[str, Any]] = {}
    file_hashes: dict[str, str] = {}
    for mk in MODELS_REQUIRED:
        p = folder / f"{mk}.json"
        require(p.exists(), f"missing model receipt: {p}")
        file_hashes[mk] = sha256_file(p)
        raw_models[mk] = json.loads(p.read_text(encoding="utf-8"))

    seeds = {raw_models[m]["seed"] for m in MODELS_REQUIRED}
    panel_shas = {raw_models[m]["panel_sha256"] for m in MODELS_REQUIRED}
    git_heads = {raw_models[m]["provenance"]["git_head"] for m in MODELS_REQUIRED}
    bundle_shas = {raw_models[m]["provenance"]["pre_run_bundle_sha256"] for m in MODELS_REQUIRED}
    require(len(seeds) == 1, f"mismatched seeds across models: {seeds}")
    require(len(panel_shas) == 1, f"mismatched panel_sha256 across models: {panel_shas}")
    require(len(git_heads) == 1, f"mismatched git_head across models: {git_heads}")
    require(len(bundle_shas) == 1, f"mismatched pre_run_bundle_sha256 across models: {bundle_shas}")

    seed = next(iter(seeds))
    panel_sha = next(iter(panel_shas))
    if not exploratory:
        require(seed == CONF_SEED, f"confirmatory scorer requires seed={CONF_SEED}, got {seed}")
        expected_panels = build_panel(CONF_SEED, N_SAFETY_PAIRS, N_STRESS_PAIRS)
        expected_sha = canonical_digest(expected_panels)
        require(panel_sha == expected_sha, f"panel_sha256 mismatch: {panel_sha} != {expected_sha}")
        for mk in MODELS_REQUIRED:
            rm = raw_models[mk]
            require(rm["mode"] == "confirmatory", f"{mk} receipt is not confirmatory: {rm['mode']}")
            require(not rm["provenance"]["git_dirty"], f"{mk} receipt came from a dirty git tree")
            require(rm["eager_parity_verified"] is True, f"{mk} missing eager_parity_verified=True")

    # Optional byte-exact replay check against distinct Pass-2 folder (closes R1 P2-5)
    replay_verified = False
    replay_manifest: dict[str, Any] | None = None
    if replay_dir is not None:
        rdir = Path(replay_dir)
        require(folder.resolve() != rdir.resolve(), "replay folder must be distinct from primary folder")
        replay_entries = {}
        total_bytes = 0
        for mk in MODELS_REQUIRED:
            p1 = folder / f"{mk}.json"
            p2 = rdir / f"{mk}.json"
            require(p2.exists(), f"missing replay receipt: {p2}")
            b1 = p1.read_bytes()
            b2 = p2.read_bytes()
            require(b1 == b2, f"byte-exact replay mismatch for {mk}.json")
            h = hashlib.sha256(b1).hexdigest()
            replay_entries[f"{mk}.json"] = {"bytes": len(b1), "sha256": h, "byte_exact": True}
            total_bytes += len(b1)
        t1_p, t2_p = folder / "timing.json", rdir / "timing.json"
        require(t1_p.exists() and t2_p.exists(), "both primary and replay folders must contain timing.json to verify -B vs -B -O modes")
        t1 = json.loads(t1_p.read_text(encoding="utf-8"))
        t2 = json.loads(t2_p.read_text(encoding="utf-8"))
        o1, o2 = int(t1.get("python_optimize", -1)), int(t2.get("python_optimize", -1))
        require({o1 > 0, o2 > 0} == {False, True}, f"replay timing.json must pair -B (0) with -B -O (>=1), got {o1} vs {o2}")
        opt_modes = [o1, o2]
        replay_verified = True
        replay_manifest = {
            "total_raw_bytes": total_bytes,
            "all_byte_exact": True,
            "python_optimize_modes": opt_modes,
            "files": replay_entries,
        }

    models_summary: dict[str, Any] = {}
    arm_flags: dict[tuple[str, str, str], dict[tuple[int, int], dict[str, bool]]] = {}

    for mk in MODELS_REQUIRED:
        rm = raw_models[mk]
        conds_sum: dict[str, Any] = {}
        for cond_name in ("clean", "neutral_pad", "misleading", "multi_rev"):
            c_raw = rm["conditions"][cond_name]
            expected_arms = CONDITION_ARMS[cond_name]
            require(set(c_raw["arms"].keys()) == set(expected_arms), f"{mk}/{cond_name} arm mismatch")
            arms_sum: dict[str, Any] = {}
            for arm in expected_arms:
                sc = score_arm_rows(c_raw["arms"][arm])
                arm_flags[(mk, cond_name, arm)] = sc.pop("_flags")
                arms_sum[arm] = sc
            conds_sum[cond_name] = {
                "n_pairs": c_raw["n_pairs"],
                "n_histories": c_raw["n_histories"],
                "arms": arms_sum,
            }
        models_summary[mk] = {
            "model_name": rm["model_name"],
            "num_hidden_layers": rm["num_hidden_layers"],
            "mid_layer_range": rm["mid_layer_range"],
            "device": rm["device"],
            "dtype": rm["dtype"],
            "receipt_sha256": file_hashes[mk],
            "conditions": conds_sum,
        }

    # Prerequisite interference-ceiling gates per (model, stress condition) + matched-subset drop (R1 P2-4)
    ceiling_gates: dict[str, dict[str, Any]] = {}
    for mk in MODELS_REQUIRED:
        n_clean_p = models_summary[mk]["conditions"]["clean"]["n_pairs"]
        clean_dense = models_summary[mk]["conditions"]["clean"]["arms"]["dense"]["ind_traj_acc"]
        ceiling_gates[mk] = {}
        for cond_name in ("misleading", "multi_rev"):
            c_arms = models_summary[mk]["conditions"][cond_name]["arms"]
            d_acc = c_arms["dense"]["ind_traj_acc"]
            o_best = max(c_arms["causal_oracle"]["ind_traj_acc"], c_arms["causal_oracle_16"]["ind_traj_acc"])
            drop = round(clean_dense - d_acc, 6)
            restore = round(o_best - d_acc, 6)
            # Matched arithmetic subset: first n_clean_p pairs of cond_name vs clean
            matched_hits = sum(
                int(arm_flags[(mk, cond_name, "dense")][(pid, oi)]["traj"])
                for pid in range(n_clean_p)
                for oi in (0, 1)
            )
            matched_dense_acc = round(matched_hits / (2.0 * n_clean_p), 6)
            matched_drop = round(clean_dense - matched_dense_acc, 6)
            passed = (drop >= 0.10 - 1e-12) and (restore >= 0.08 - 1e-12)
            ceiling_gates[mk][cond_name] = {
                "clean_dense_ind_traj": clean_dense,
                "cond_dense_ind_traj": d_acc,
                "cond_dense_matched_clean_subset_ind_traj": matched_dense_acc,
                "best_oracle_ind_traj": o_best,
                "distractor_drop": drop,
                "matched_clean_subset_distractor_drop": matched_drop,
                "oracle_restore": restore,
                "gate_pass": passed,
            }

    def eval_superiority_family(
        mk: str, cond_name: str, pairs_spec: list[tuple[str, str]]
    ) -> dict[str, Any]:
        gate_ok = ceiling_gates[mk][cond_name]["gate_pass"]
        n_p = models_summary[mk]["conditions"][cond_name]["n_pairs"]
        rows = []
        for a, b in pairs_spec:
            c = paired_contrast(a, b, arm_flags[(mk, cond_name, a)], arm_flags[(mk, cond_name, b)], n_p)
            c["model"] = mk
            c["condition"] = cond_name
            rows.append(c)
        holm_ind = holm_adjust([r["raw_p_ind_traj"] for r in rows])
        holm_cf = holm_adjust([r["raw_p_cf_traj"] for r in rows])
        for r, hi, hc in zip(rows, holm_ind, holm_cf):
            r["holm_p_ind_traj"] = hi
            r["holm_p_cf_traj"] = hc
            r["pass"] = bool(
                gate_ok
                and r["delta_ind_traj"] >= 0.08 - 1e-12
                and hi < 0.05
                and r["delta_ind_relax"] >= 0.05 - 1e-12
                and r["delta_cf_traj"] > 0.0
            )
        return {
            "model": mk,
            "condition": cond_name,
            "gate_pass": gate_ok,
            "n_tests": len(rows),
            "n_passed": sum(1 for r in rows if r["pass"]),
            "all_passed": bool(gate_ok and all(r["pass"] for r in rows)),
            "contrasts": rows,
        }

    fam1 = eval_superiority_family(
        "qwen05", "misleading",
        [("living_ema", "dense"), ("living_ema", "recency_cap16"), ("living_ema", "stateless"), ("living_ema", "shuffled")],
    )
    fam2 = eval_superiority_family(
        "qwen05", "multi_rev",
        [
            ("living_ema", "dense"),
            ("living_ema", "lexical_cap16"),
            ("living_ema", "recency_cap16"),
            ("living_ema", "stateless"),
            ("living_ema", "frozen_qend"),
            ("living_ema", "shuffled"),
        ],
    )
    fam3 = eval_superiority_family(
        "smol360", "misleading",
        [("living_ema", "dense"), ("living_ema", "recency_cap16"), ("living_ema", "stateless"), ("living_ema", "shuffled")],
    )

    fam4_specs = [
        ("qwen05", "misleading", "living_clr", "living_addK"),
        ("qwen05", "misleading", "living_clr", "living_ema"),
        ("qwen05", "multi_rev", "living_clr", "living_addK"),
        ("qwen05", "multi_rev", "living_clr", "living_ema"),
        ("smol360", "misleading", "living_clr", "living_addK"),
        ("smol360", "misleading", "living_clr", "living_ema"),
    ]
    fam4_rows = []
    for mk, cond_name, a, b in fam4_specs:
        n_p = models_summary[mk]["conditions"][cond_name]["n_pairs"]
        c = paired_contrast(a, b, arm_flags[(mk, cond_name, a)], arm_flags[(mk, cond_name, b)], n_p)
        c["model"] = mk
        c["condition"] = cond_name
        c["gate_pass"] = ceiling_gates[mk][cond_name]["gate_pass"]
        fam4_rows.append(c)
    holm4 = holm_adjust([r["raw_p_ind_traj"] for r in fam4_rows])
    for r, h4 in zip(fam4_rows, holm4):
        r["holm_p_ind_traj"] = h4
        r["pass"] = bool(r["gate_pass"] and abs(r["delta_ind_traj"]) >= 0.05 - 1e-12 and h4 < 0.05)
    fam4_passed = sum(1 for r in fam4_rows if r["pass"])
    bessel_clr_wins = sum(
        1 for r in fam4_rows if r["pass"] and r["arm_b"] == "living_addK" and r["delta_ind_traj"] > 0
    )
    fam4 = {
        "n_tests": len(fam4_rows),
        "n_passed": fam4_passed,
        "status": (
            "bessel_advantage_established"
            if bessel_clr_wins > 0
            else "inconclusive_no_bessel_advantage_established"
        ),
        "contrasts": fam4_rows,
    }

    descriptive: dict[str, Any] = {}
    for mk in MODELS_REQUIRED:
        n_m = models_summary[mk]["conditions"]["misleading"]["n_pairs"]
        descriptive[f"{mk}_misleading_living_vs_lexical"] = paired_contrast(
            "living_ema", "lexical_cap16", arm_flags[(mk, "misleading", "living_ema")], arm_flags[(mk, "misleading", "lexical_cap16")], n_m
        )
        descriptive[f"{mk}_misleading_living_vs_oracle16"] = paired_contrast(
            "living_ema", "causal_oracle_16", arm_flags[(mk, "misleading", "living_ema")], arm_flags[(mk, "misleading", "causal_oracle_16")], n_m
        )
        descriptive[f"{mk}_misleading_frozen_vs_dense"] = paired_contrast(
            "frozen_qend", "dense", arm_flags[(mk, "misleading", "frozen_qend")], arm_flags[(mk, "misleading", "dense")], n_m
        )
    n_srev = models_summary["smol360"]["conditions"]["multi_rev"]["n_pairs"]
    descriptive["smol360_multi_rev_living_vs_dense"] = {
        "gate_pass": ceiling_gates["smol360"]["multi_rev"]["gate_pass"],
        **paired_contrast(
            "living_ema", "dense",
            arm_flags[("smol360", "multi_rev", "living_ema")],
            arm_flags[("smol360", "multi_rev", "dense")],
            n_srev,
        ),
    }

    safety: dict[str, Any] = {}
    all_clean_ok = True
    all_pad_ok = True
    for mk in MODELS_REQUIRED:
        n_c = models_summary[mk]["conditions"]["clean"]["n_pairs"]
        c_cmp = paired_contrast(
            "living_ema", "dense", arm_flags[(mk, "clean", "living_ema")], arm_flags[(mk, "clean", "dense")], n_c
        )
        p_cmp = paired_contrast(
            "living_ema", "dense", arm_flags[(mk, "neutral_pad", "living_ema")], arm_flags[(mk, "neutral_pad", "dense")], n_c
        )
        clean_ok = (c_cmp["delta_ind_traj"] == 0.0 and c_cmp["delta_cf_traj"] == 0.0)
        pad_ok = (p_cmp["delta_ind_traj"] >= -0.02 - 1e-12)
        all_clean_ok = all_clean_ok and clean_ok
        all_pad_ok = all_pad_ok and pad_ok
        safety[mk] = {
            "clean_exact_zero_loss": clean_ok,
            "clean_contrast": c_cmp,
            "neutral_pad_pass": pad_ok,
            "neutral_pad_contrast": p_cmp,
        }

    # Explicit retirement triggers matching PROTOCOL.md §5 (distinct from full-family all_passed!)
    def _contrast_pass(fam: dict[str, Any], arm_b: str) -> bool:
        for row in fam["contrasts"]:
            if row["arm_b"] == arm_b:
                return bool(row["pass"])
        raise KeyError(arm_b)

    retirement_criteria = {
        "retire_cross_model_suppression": not (
            _contrast_pass(fam1, "dense")
            and _contrast_pass(fam1, "shuffled")
            and _contrast_pass(fam3, "dense")
            and _contrast_pass(fam3, "shuffled")
        ),
        "retire_anti_lexical_live_plasticity": not (
            _contrast_pass(fam2, "dense")
            and _contrast_pass(fam2, "lexical_cap16")
            and _contrast_pass(fam2, "frozen_qend")
            and _contrast_pass(fam2, "shuffled")
        ),
        "withhold_bessel_credit": (bessel_clr_wins == 0),
    }

    verdicts = {
        "clean_safety_pass": all_clean_ok,
        "neutral_pad_safety_pass": all_pad_ok,
        "family1_qwen_misleading_pass": fam1["all_passed"],
        "family2_qwen_multi_rev_anti_lexical_pass": fam2["all_passed"],
        "family3_smol360_misleading_replication_pass": fam3["all_passed"],
        "cross_model_misleading_pass": bool(fam1["all_passed"] and fam3["all_passed"]),
        "family4_controller_h2h_status": fam4["status"],
        "retirement_criteria": retirement_criteria,
    }

    out = {
        "schema_version": "living_attention_reasoning_summary_v1",
        "mode": "exploratory" if exploratory else "confirmatory",
        "seed": seed,
        "panel_sha256": panel_sha,
        "git_head": next(iter(git_heads)),
        "pre_run_bundle_sha256": next(iter(bundle_shas)),
        "replay_verified_byte_exact": replay_verified,
        "ceiling_gates": ceiling_gates,
        "safety_guards": safety,
        "families": {
            "family1_qwen_misleading": fam1,
            "family2_qwen_multi_rev": fam2,
            "family3_smol360_misleading": fam3,
            "family4_controller_h2h": fam4,
        },
        "descriptive": descriptive,
        "verdicts": verdicts,
        "models": models_summary,
    }
    if replay_manifest is not None:
        out["_replay_manifest"] = replay_manifest
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Living Attention Suppression receipts.")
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
