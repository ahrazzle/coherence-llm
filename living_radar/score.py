"""Standalone independent statistical scorer & verifier (stdlib only; zero torch)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from panel import CONF_SEED, N_CONF_PAIRS, build_pairs, canonical_digest, require

REGISTERED_MODELS = ("smol135", "smol360", "qwen05")

ARMS = (
    "dense",
    "forced_span",
    "centroid",
    "box",
    "random",
    "newest2",
    "static_oracle",
    "static_oracle_z",
    "shuffled_clr",
    "nohab_clr",
    "living_ema",
    "living_clr",
)

FAMILY1_CONTROLS = (
    "centroid",
    "box",
    "random",
    "newest2",
    "static_oracle",
    "static_oracle_z",
    "shuffled_clr",
    "nohab_clr",
)

FAMILY3_CONTROLS = (
    "centroid",
    "box",
    "static_oracle",
    "static_oracle_z",
    "shuffled_clr",
    "nohab_clr",
)

# Exact registered delimiter set from PROTOCOL.md: '.', ',', ';', ':', whitespace/newline, or EOS.
DELIM_RE = re.compile(r"^\s*([A-Za-z]+)(?:$|[\s.,;:])")
ARTICLE_RE = re.compile(r"^\s*(?:a|an|the)\s+([A-Za-z]+)(?:$|[\s.,;:])", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_and_load_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    require(sidecar.exists(), f"missing sha256 sidecar: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
    require(digest == expected, f"sha256 mismatch for {path.name}")
    return json.loads(raw.decode("utf-8")), digest


def score_complete_reply(gen_text: str, target_item: str) -> dict[str, bool]:
    """Primary: exact target item word followed immediately by registered delimiter/EOS.
    Secondary: allows one leading English article ('a', 'an', 'the').
    """
    t = target_item.lower()
    m = DELIM_RE.match(gen_text)
    exact = bool(m is not None and m.group(1).lower() == t)
    if exact:
        article_ok = True
    else:
        ma = ARTICLE_RE.match(gen_text)
        article_ok = bool(ma is not None and ma.group(1).lower() == t)
    return {"exact": exact, "article_tolerant": article_ok}


def exact_two_sided_sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test P(|K - n/2| >= |wins - n/2|) for p=0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def holm_adjust(raw_pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error control."""
    m = len(raw_pvals)
    order = sorted(range(m), key=lambda i: raw_pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, raw_pvals[idx] * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def pair_clustered_ci95(pair_sums: list[int], denom_per_pair: int = 2) -> tuple[float, float]:
    """Cluster-robust 95% CI on independent pair proportions y_i in [0, 1]."""
    n = len(pair_sums)
    if n == 0:
        return (0.0, 1.0)
    ys = [v / float(denom_per_pair) for v in pair_sums]
    mean = sum(ys) / float(n)
    if n == 1:
        return (max(0.0, mean), min(1.0, mean))
    var = sum((y - mean) ** 2 for y in ys) / float(n - 1)
    se = math.sqrt(var / float(n))
    half = 1.959963984540054 * se
    return (max(0.0, mean - half), min(1.0, mean + half))


def summarize_model(data: dict[str, Any]) -> dict[str, Any]:
    require(data.get("schema") == "living-foldkv-radar-v1", "unexpected schema")
    split = data["split"]
    n_pairs = int(data["n_pairs"])
    seed = int(data["seed"])

    # Rebuild panel independently and check exact digest + row-by-row ground truth!
    pairs = build_pairs(n_pairs=n_pairs, seed=seed, split=split)
    require(canonical_digest(pairs) == data["panel_sha256"], "panel_sha256 mismatch")
    records = data["records"]
    require(len(records) == 2 * n_pairs, "record count mismatch")

    by_pair: dict[int, dict[str, dict[str, Any]]] = {}
    for rec in records:
        pid = int(rec["pair_id"])
        var = rec["variant"]
        require(var in ("orig", "swap"), f"bad variant: {var}")
        pair_truth = pairs[pid][var]
        require(rec["history_id"] == pair_truth["history_id"], "history_id mismatch")
        require(rec["target_item"] == pair_truth["target_item"], "target_item mismatch")
        require(rec["counterfactual_item"] == pair_truth["counterfactual_item"], "cf_item mismatch")
        require(rec["val_blk"] != rec["swap_val_blk"], "target and swap in same block")
        require(rec["val_blk"] < rec["n_archived_blocks"] - 2, "target inside newest-2 window")
        by_pair.setdefault(pid, {})[var] = rec

    require(len(by_pair) == n_pairs, "missing pairs")
    for pid in range(n_pairs):
        require(set(by_pair[pid].keys()) == {"orig", "swap"}, f"incomplete pair {pid}")

    arm_stats: dict[str, Any] = {}
    pair_ind_scores: dict[str, list[int]] = {}
    pair_cf_scores: dict[str, list[int]] = {}

    for arm in ARMS:
        ind_list: list[int] = []
        cf_list: list[int] = []
        ind_art = 0
        cf_art = 0
        nlls: list[float] = []
        val_hits: list[float] = []
        name_hits: list[float] = []
        val_masses: list[float] = []
        lock_name = 0
        lock_val = 0
        lock_top2 = 0
        dk_means: list[float] = []
        pr_finals: list[float] = []
        by_template: dict[str, dict[str, int]] = {
            "entry": {"ind": 0, "cf": 0, "n_pairs": 0},
            "key": {"ind": 0, "cf": 0, "n_pairs": 0},
        }
        by_straddle: dict[str, dict[str, int]] = {
            "same_blk": {"ind": 0, "n": 0},
            "straddled": {"ind": 0, "n": 0},
        }

        for pid in range(n_pairs):
            p_orig = by_pair[pid]["orig"]
            p_swap = by_pair[pid]["swap"]
            tmpl = p_orig["template"]
            by_template[tmpl]["n_pairs"] += 1

            s_orig = score_complete_reply(p_orig["arms"][arm]["gen_text"], p_orig["target_item"])
            s_swap = score_complete_reply(p_swap["arms"][arm]["gen_text"], p_swap["target_item"])

            ind_sum = int(s_orig["exact"]) + int(s_swap["exact"])
            cf_ok = int(s_orig["exact"] and s_swap["exact"])
            ind_list.append(ind_sum)
            cf_list.append(cf_ok)
            ind_art += int(s_orig["article_tolerant"]) + int(s_swap["article_tolerant"])
            cf_art += int(s_orig["article_tolerant"] and s_swap["article_tolerant"])
            by_template[tmpl]["ind"] += ind_sum
            by_template[tmpl]["cf"] += cf_ok

            for rec, sc in ((p_orig, s_orig), (p_swap, s_swap)):
                a = rec["arms"][arm]
                require(math.isfinite(float(a["target_nll"])), "non-finite NLL")
                require(math.isfinite(float(a["val_attn_mass"])), "non-finite attn mass")
                nlls.append(float(a["target_nll"]))
                val_hits.append(float(a["target_blk_hit_rate"]))
                name_hits.append(float(a["name_blk_hit_rate"]))
                val_masses.append(float(a["val_attn_mass"]))
                skey = "straddled" if rec["straddled"] else "same_blk"
                by_straddle[skey]["ind"] += int(sc["exact"])
                by_straddle[skey]["n"] += 1
                lt = a.get("living_telemetry")
                if lt is not None:
                    lock_name += int(bool(lt["top1_matches_name_blk"]))
                    lock_val += int(bool(lt["top1_matches_val_blk"]))
                    lock_top2 += int(bool(lt["top2_contains_val_blk"]))
                    dk_means.append(float(lt["mean_abs_dk"]))
                    pr_finals.append(float(lt["final_pr_k"]))

        n_hist = 2 * n_pairs
        ind_total = sum(ind_list)
        cf_total = sum(cf_list)
        pair_ind_scores[arm] = ind_list
        pair_cf_scores[arm] = cf_list

        arm_stats[arm] = {
            "ind_correct": ind_total,
            "ind_total": n_hist,
            "ind_acc": ind_total / float(n_hist),
            "ind_pair_clustered_ci95": list(pair_clustered_ci95(ind_list, denom_per_pair=2)),
            "cf_correct": cf_total,
            "cf_total": n_pairs,
            "cf_acc": cf_total / float(n_pairs),
            "cf_ci95": list(wilson_ci95(cf_total, n_pairs)),
            "ind_article_tolerant": ind_art,
            "cf_article_tolerant": cf_art,
            "mean_target_nll": sum(nlls) / float(n_hist),
            "mean_val_blk_hit_rate": sum(val_hits) / float(n_hist),
            "mean_name_blk_hit_rate": sum(name_hits) / float(n_hist),
            "mean_val_attn_mass": sum(val_masses) / float(n_hist),
            "by_template": by_template,
            "by_straddle": by_straddle,
            "living_summary": (
                {
                    "lock_name_top1": lock_name,
                    "lock_val_top1": lock_val,
                    "lock_val_top2": lock_top2,
                    "mean_abs_dk": sum(dk_means) / float(len(dk_means)),
                    "mean_final_pr_k": sum(pr_finals) / float(len(pr_finals)),
                }
                if dk_means
                else None
            ),
        }

    cache_keys = sorted(records[0]["cache_bytes"].keys())
    mean_cache = {
        k: round(sum(r["cache_bytes"][k] for r in records) / float(len(records)), 1)
        for k in cache_keys
    }
    straddled_count = sum(1 for r in records if r["straddled"])

    return {
        "model_key": data["model_key"],
        "model_name": data["model_name"],
        "split": split,
        "seed": seed,
        "panel_sha256": data["panel_sha256"],
        "n_pairs": n_pairs,
        "n_histories": 2 * n_pairs,
        "straddled_histories": straddled_count,
        "mean_cache_bytes": mean_cache,
        "arms": arm_stats,
        "_pair_ind": pair_ind_scores,
        "_pair_cf": pair_cf_scores,
    }


def paired_contrast(
    left_vals: list[int],
    right_vals: list[int],
    denom_per_pair: int,
) -> dict[str, Any]:
    require(len(left_vals) == len(right_vals), "paired length mismatch")
    n_pairs = len(left_vals)
    wins = sum(1 for a, b in zip(left_vals, right_vals) if a > b)
    losses = sum(1 for a, b in zip(left_vals, right_vals) if a < b)
    ties = n_pairs - wins - losses
    net = sum(a - b for a, b in zip(left_vals, right_vals))
    delta_pp = 100.0 * net / float(n_pairs * denom_per_pair)
    raw_p = exact_two_sided_sign_test(wins, losses)
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "net": net,
        "delta_pp": delta_pp,
        "raw_p": raw_p,
    }


def evaluate_families(models_summary: dict[str, dict[str, Any]], *, confirmatory: bool) -> dict[str, Any]:
    families: dict[str, list[dict[str, Any]]] = {}

    if "smol135" in models_summary:
        f1 = []
        ms = models_summary["smol135"]
        for ctrl in FAMILY1_CONTROLS:
            for outcome, key, denom in (("ind", "_pair_ind", 2), ("cf", "_pair_cf", 1)):
                c = paired_contrast(ms[key]["living_clr"], ms[key][ctrl], denom)
                f1.append({"model": "smol135", "left": "living_clr", "right": ctrl, "outcome": outcome, **c})
        adj = holm_adjust([x["raw_p"] for x in f1])
        for row, ap in zip(f1, adj):
            row["holm_p"] = ap
            row["pass"] = bool(row["delta_pp"] >= 10.0 and ap < 0.05) if confirmatory else None
        if confirmatory:
            require(len(f1) == 16, f"expected 16 contrasts in family 1, got {len(f1)}")
        families["family1_primary_living_135m"] = f1

    f2 = []
    for mk in REGISTERED_MODELS:
        if mk not in models_summary:
            continue
        ms = models_summary[mk]
        for outcome, key, denom in (("ind", "_pair_ind", 2), ("cf", "_pair_cf", 1)):
            c = paired_contrast(ms[key]["living_clr"], ms[key]["living_ema"], denom)
            f2.append({"model": mk, "left": "living_clr", "right": "living_ema", "outcome": outcome, **c})
    if f2:
        adj = holm_adjust([x["raw_p"] for x in f2])
        for row, ap in zip(f2, adj):
            row["holm_p"] = ap
            row["pass"] = bool(row["delta_pp"] >= 5.0 and ap < 0.05) if confirmatory else None
        if confirmatory:
            require(len(f2) == 6, f"expected 6 contrasts in family 2, got {len(f2)}")
        families["family2_clr_vs_ema"] = f2

    f3 = []
    for mk in ("smol360", "qwen05"):
        if mk not in models_summary:
            continue
        ms = models_summary[mk]
        for ctrl in FAMILY3_CONTROLS:
            for outcome, key, denom in (("ind", "_pair_ind", 2), ("cf", "_pair_cf", 1)):
                c = paired_contrast(ms[key]["living_clr"], ms[key][ctrl], denom)
                f3.append({"model": mk, "left": "living_clr", "right": ctrl, "outcome": outcome, **c})
    if f3:
        adj = holm_adjust([x["raw_p"] for x in f3])
        for row, ap in zip(f3, adj):
            row["holm_p"] = ap
            row["pass"] = bool(row["delta_pp"] >= 10.0 and ap < 0.05) if confirmatory else None
        if confirmatory:
            require(len(f3) == 24, f"expected 24 contrasts in family 3, got {len(f3)}")
        families["family3_cross_model_generalization"] = f3

    return families


def evaluate_verdicts(models_summary: dict[str, dict[str, Any]], families: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Evaluate preregistered numerical kill conditions and decision precedence."""
    readout_gate: dict[str, Any] = {}
    accessibility_only: dict[str, bool] = {}

    f1_by_key = {(r["right"], r["outcome"]): r for r in families["family1_primary_living_135m"]}
    f3_by_key = {(r["model"], r["right"], r["outcome"]): r for r in families["family3_cross_model_generalization"]}

    for mk in REGISTERED_MODELS:
        arms = models_summary[mk]["arms"]
        f_acc = 100.0 * arms["forced_span"]["ind_acc"]
        c_acc = 100.0 * arms["centroid"]["ind_acc"]
        b_acc = 100.0 * arms["box"]["ind_acc"]
        gap_c = f_acc - c_acc
        gap_b = f_acc - b_acc
        passed_readout = bool(gap_c >= 15.0 and gap_b >= 15.0)
        readout_gate[mk] = {
            "pass": passed_readout,
            "forced_minus_centroid_pp": round(gap_c, 2),
            "forced_minus_box_pp": round(gap_b, 2),
        }
        hit_gain = 100.0 * (arms["living_clr"]["mean_val_blk_hit_rate"] - arms["static_oracle"]["mean_val_blk_hit_rate"])
        cf_row = f1_by_key[("static_oracle", "cf")] if mk == "smol135" else f3_by_key[(mk, "static_oracle", "cf")]
        accessibility_only[mk] = bool(hit_gain >= 10.0 and not cf_row["pass"])

    r135 = bool(readout_gate["smol135"]["pass"])
    r_all = all(bool(readout_gate[mk]["pass"]) for mk in REGISTERED_MODELS)

    causal_identity_pass = bool(r135 and f1_by_key[("shuffled_clr", "ind")]["pass"] and f1_by_key[("shuffled_clr", "cf")]["pass"])
    homeostasis_pass = bool(r135 and f1_by_key[("nohab_clr", "ind")]["pass"] and f1_by_key[("nohab_clr", "cf")]["pass"])

    f1_all = all(bool(r["pass"]) for r in families["family1_primary_living_135m"])
    f2_per_model = {
        mk: bool(
            readout_gate[mk]["pass"]
            and all(bool(r["pass"]) for r in families["family2_clr_vs_ema"] if r["model"] == mk)
        )
        for mk in REGISTERED_MODELS
    }
    f2_all = bool(r_all and all(bool(r["pass"]) for r in families["family2_clr_vs_ema"]))
    f3_all = all(bool(r["pass"]) for r in families["family3_cross_model_generalization"])
    f3_per_model = {
        mk: all(bool(r["pass"]) for r in families["family3_cross_model_generalization"] if r["model"] == mk)
        for mk in ("smol360", "qwen05")
    }

    return {
        "readout_gate": readout_gate,
        "accessibility_only_flags": accessibility_only,
        "causal_identity_135m_pass": causal_identity_pass,
        "homeostasis_135m_pass": homeostasis_pass,
        "family1_primary_135m_pass": bool(r135 and f1_all),
        "family2_clr_vs_ema_pass": f2_all,
        "family2_per_model_pass": f2_per_model,
        "family2_status": "clr_controller_superior" if f2_all else "inconclusive_no_clr_advantage_established",
        "family3_cross_model_pass": bool(readout_gate["smol360"]["pass"] and readout_gate["qwen05"]["pass"] and f3_all),
        "family3_per_model_pass": {mk: bool(readout_gate[mk]["pass"] and f3_per_model[mk]) for mk in ("smol360", "qwen05")},
    }


def score_folder(folder: Path, replay_folder: Path | None = None, *, exploratory: bool = False) -> dict[str, Any]:
    models_summary: dict[str, dict[str, Any]] = {}
    file_digests: dict[str, str] = {}
    locks: dict[str, Any] = {}

    for mk in REGISTERED_MODELS:
        p = folder / f"{mk}.json"
        if not p.exists():
            continue
        data, digest = verify_and_load_json(p)
        file_digests[f"{mk}.json"] = digest
        locks[mk] = data["lock"]
        models_summary[mk] = summarize_model(data)

        if replay_folder is not None:
            rp = replay_folder / f"{mk}.json"
            require(rp.exists(), f"missing replay file: {rp}")
            _, rdigest = verify_and_load_json(rp)
            require(rdigest == digest, f"replay byte mismatch on {mk}.json: {rdigest} != {digest}")
            require(p.read_bytes() == rp.read_bytes(), f"raw bytes differ on {mk}.json")

    require(bool(models_summary), f"no model json files found in {folder}")

    confirmatory = not exploratory
    if confirmatory:
        require(set(models_summary.keys()) == set(REGISTERED_MODELS),
                f"confirmatory mode requires all 3 models {REGISTERED_MODELS}; got {sorted(models_summary.keys())} (use --exploratory for partial runs)")
        ref_lock = locks["smol135"]
        ref_panel = models_summary["smol135"]["panel_sha256"]
        for mk in REGISTERED_MODELS:
            ms = models_summary[mk]
            require(locks[mk] == ref_lock, f"mismatched git lock across models: {mk}")
            require(ms["panel_sha256"] == ref_panel, f"mismatched panel_sha256 across models: {mk}")
            require(ms["split"] == "confirmatory", f"expected confirmatory split, got {ms['split']} on {mk}")
            require(ms["seed"] == CONF_SEED, f"expected registered seed {CONF_SEED}, got {ms['seed']} on {mk}")
            require(ms["n_pairs"] == N_CONF_PAIRS, f"expected {N_CONF_PAIRS} pairs, got {ms['n_pairs']} on {mk}")

    families = evaluate_families(models_summary, confirmatory=confirmatory)
    verdicts = evaluate_verdicts(models_summary, families) if confirmatory else None

    clean_models = {
        mk: {k: v for k, v in ms.items() if not k.startswith("_")}
        for mk, ms in models_summary.items()
    }
    return {
        "schema": "living-foldkv-summary-v1",
        "mode": "confirmatory" if confirmatory else "exploratory",
        "locks": locks,
        "input_sha256": file_digests,
        "replay_verified_byte_exact": replay_folder is not None,
        "models": clean_models,
        "families": families,
        "confirmatory_verdicts": verdicts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="Evidence directory containing <model>.json files")
    ap.add_argument("--replay", type=Path, default=None, help="Optional replay directory for byte-exact check")
    ap.add_argument("--save", type=Path, default=None, help="Optional path to write summary.json (+ .sha256)")
    ap.add_argument("--exploratory", action="store_true", help="Allow partial/dev folders without issuing confirmatory verdicts")
    args = ap.parse_args()

    summary = score_folder(args.folder, args.replay, exploratory=args.exploratory)
    if args.save is not None:
        raw = (json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        args.save.write_bytes(raw)
        args.save.with_suffix(args.save.suffix + ".sha256").write_text(
            f"{sha256_bytes(raw)}  {args.save.name}\n", encoding="utf-8"
        )

    for mk, ms in summary["models"].items():
        print(f"\n=== {mk} ({ms['model_name']}, pairs={ms['n_pairs']}, straddled={ms['straddled_histories']}/{ms['n_histories']}) ===")
        for arm in ARMS:
            a = ms["arms"][arm]
            print(
                f"  {arm:16s}: ind={a['ind_correct']:3d}/{a['ind_total']} ({100*a['ind_acc']:5.1f}%) | "
                f"cf={a['cf_correct']:2d}/{a['cf_total']} ({100*a['cf_acc']:5.1f}%) | "
                f"nll={a['mean_target_nll']:.3f} | vhit={100*a['mean_val_blk_hit_rate']:5.1f}% | "
                f"vmass={a['mean_val_attn_mass']:.4f}"
            )
    for fname, rows in summary["families"].items():
        passed = sum(1 for r in rows if r["pass"] is True)
        print(f"\n--- {fname}: {passed}/{len(rows)} passed (mode={summary['mode']}) ---")
        for r in rows:
            print(
                f"  {r['model']:7s} {r['left']} vs {r['right']:15s} [{r['outcome']:3s}]: "
                f"delta={r['delta_pp']:+6.2f}pp (W/T/L={r['wins']}/{r['ties']}/{r['losses']}) "
                f"raw_p={r['raw_p']:.4g} holm_p={r['holm_p']:.4g} pass={r['pass']}"
            )
    if summary["confirmatory_verdicts"] is not None:
        print("\n=== CONFIRMATORY VERDICTS ===")
        print(json.dumps(summary["confirmatory_verdicts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
