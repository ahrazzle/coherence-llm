"""Deterministic offline verifier and statistical scorer for Living Radar v2A."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel import CONF_SEED, N_CONF_PAIRS, build_pairs, canonical_digest, require

REGISTERED_MODELS = ("smol135", "smol360", "qwen05")
ARMS = (
    "dense",
    "forced_all",
    "forced_L0",
    "forced_L3",
    "forced_L10",
    "forced_tlast",
    "static_oracle",
    "static_oracle_z",
    "clr_end",
    "ema_end",
    "anytime_clr",
    "anytime_ema",
    "anytime_clr_shuf",
    "anytime_skip_name",
)
LIVING_ARMS = frozenset({
    "clr_end", "ema_end", "anytime_clr", "anytime_ema", "anytime_clr_shuf", "anytime_skip_name",
})


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_and_load_json(path: Path) -> tuple[dict[str, Any], str]:
    require(path.exists(), f"missing evidence file: {path}")
    sidecar = path.with_suffix(path.suffix + ".sha256")
    require(sidecar.exists(), f"missing sha256 sidecar: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(path)
    require(actual == expected, f"sha256 mismatch for {path}: expected {expected}, got {actual}")
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data.get("schema") == "living_radar_v2a.evidence.v1", f"unexpected schema: {data.get('schema')}")
    return data, actual


def score_complete_reply(gen_text: str, target_item: str) -> dict[str, bool]:
    """Exact pre-EOS boundary-delimited match (strictly registered delimiter set [\\s.,;:])."""
    cleaned = gen_text.lstrip()
    pat = re.compile(rf"^{re.escape(target_item)}(?:$|[\s.,;:])", re.IGNORECASE)
    exact = bool(pat.match(cleaned))
    art = exact
    if not art:
        m = re.match(r"^(?:the|a|an)\s+(.+)$", cleaned, re.IGNORECASE | re.DOTALL)
        if m:
            art = bool(pat.match(m.group(1)))
    return {"exact": exact, "article_tolerant": art}


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def pair_clustered_ci95(pair_means: list[float]) -> tuple[float, float]:
    n = len(pair_means)
    if n <= 1:
        m = pair_means[0] if n == 1 else 0.0
        return (m, m)
    mean = sum(pair_means) / float(n)
    var = sum((x - mean) ** 2 for x in pair_means) / float(n - 1)
    se = math.sqrt(var / float(n))
    half = 1.959963984540054 * se
    return (max(0.0, mean - half), min(1.0, mean + half))


def exact_two_sided_sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    out = [0.0] * m
    running = 0.0
    for rank, (idx, pv) in enumerate(indexed):
        adj = min(1.0, (m - rank) * pv)
        running = max(running, adj)
        out[idx] = running
    return out


def _pair_outcomes(records: list[dict[str, Any]], arm: str) -> dict[int, dict[str, int]]:
    by_pair: dict[int, dict[str, int]] = {}
    for rec in records:
        pid = int(rec["pair_id"])
        res = score_complete_reply(rec["arms"][arm]["gen_text"], rec["target_item"])
        d = by_pair.setdefault(pid, {"ind": 0, "ind_art": 0, "n": 0})
        d["ind"] += int(res["exact"])
        d["ind_art"] += int(res["article_tolerant"])
        d["n"] += 1
    for pid, d in by_pair.items():
        require(d["n"] == 2, f"incomplete pair {pid}: n={d['n']}")
        d["cf"] = int(d["ind"] == 2)
        d["cf_art"] = int(d["ind_art"] == 2)
    return by_pair


def paired_diff_ci95_pp(diffs: list[float]) -> tuple[float, float]:
    """95% normal-approximation confidence interval for mean paired difference (in percentage points)."""
    n = len(diffs)
    if n <= 1:
        m = (diffs[0] * 100.0) if n == 1 else 0.0
        return (m, m)
    mean = sum(diffs) / float(n)
    var = sum((x - mean) ** 2 for x in diffs) / float(n - 1)
    se = math.sqrt(var / float(n))
    half = 1.959963984540054 * se
    return (max(-100.0, (mean - half) * 100.0), min(100.0, (mean + half) * 100.0))


def _compare_arms(
    records: list[dict[str, Any]],
    left: str,
    right: str,
    model_key: str,
    min_cf_pp: float,
    min_ind_pp: float,
    strict_ind_positive: bool = False,
) -> dict[str, Any]:
    po_l = _pair_outcomes(records, left)
    po_r = _pair_outcomes(records, right)
    pids = sorted(po_l.keys())
    n_pairs = len(pids)
    cf_w = cf_t = cf_l = 0
    ind_w = ind_t = ind_l = 0
    cf_net = ind_net = 0
    cf_diffs: list[float] = []
    ind_diffs: list[float] = []
    for pid in pids:
        dl_cf = po_l[pid]["cf"] - po_r[pid]["cf"]
        cf_net += dl_cf
        cf_diffs.append(float(dl_cf))
        if dl_cf > 0:
            cf_w += 1
        elif dl_cf < 0:
            cf_l += 1
        else:
            cf_t += 1

        dl_ind = po_l[pid]["ind"] - po_r[pid]["ind"]
        ind_net += dl_ind
        ind_diffs.append(float(dl_ind) / 2.0)
        if dl_ind > 0:
            ind_w += 1
        elif dl_ind < 0:
            ind_l += 1
        else:
            ind_t += 1

    delta_cf_pp = 100.0 * cf_net / float(n_pairs)
    delta_ind_pp = 100.0 * ind_net / float(2 * n_pairs)
    raw_p_cf = exact_two_sided_sign_test(cf_w, cf_l)
    raw_p_ind = exact_two_sided_sign_test(ind_w, ind_l)
    return {
        "model": model_key,
        "left": left,
        "right": right,
        "min_cf_pp": min_cf_pp,
        "min_ind_pp": min_ind_pp,
        "strict_ind_positive": strict_ind_positive,
        "cf_wins": cf_w,
        "cf_ties": cf_t,
        "cf_losses": cf_l,
        "cf_net": cf_net,
        "delta_cf_pp": delta_cf_pp,
        "delta_cf_pp_ci95": list(paired_diff_ci95_pp(cf_diffs)),
        "raw_p_cf": raw_p_cf,
        "ind_wins": ind_w,
        "ind_ties": ind_t,
        "ind_losses": ind_l,
        "ind_net": ind_net,
        "delta_ind_pp": delta_ind_pp,
        "delta_ind_pp_ci95": list(paired_diff_ci95_pp(ind_diffs)),
        "raw_p_ind": raw_p_ind,
    }


def _apply_holm_and_flags(contrasts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    holm_cf = holm_adjust([c["raw_p_cf"] for c in contrasts])
    holm_ind = holm_adjust([c["raw_p_ind"] for c in contrasts])
    out = []
    for c, hc, hi in zip(contrasts, holm_cf, holm_ind):
        c2 = dict(c)
        c2["holm_p_cf"] = hc
        c2["holm_p_ind"] = hi
        ind_ok = (c2["delta_ind_pp"] > 0.0) if c2["strict_ind_positive"] else (c2["delta_ind_pp"] >= c2["min_ind_pp"])
        c2["pass"] = bool(c2["delta_cf_pp"] >= c2["min_cf_pp"] and hc < 0.05 and ind_ok)
        out.append(c2)
    return out


def summarize_model(data: dict[str, Any]) -> dict[str, Any]:
    records = data["records"]
    n_pairs = int(data["n_pairs"])
    require(len(records) == 2 * n_pairs, f"record count mismatch: {len(records)} vs {2 * n_pairs}")

    # Independently reconstruct canonical panel digest
    rebuilt_pairs = build_pairs(n_pairs=n_pairs, seed=int(data["seed"]), split=str(data["split"]))
    require(canonical_digest(rebuilt_pairs) == data["panel_sha256"], "panel_sha256 mismatch on reconstruction")

    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        po = _pair_outcomes(records, arm)
        ind_c = sum(v["ind"] for v in po.values())
        ind_art = sum(v["ind_art"] for v in po.values())
        cf_c = sum(v["cf"] for v in po.values())
        cf_art = sum(v["cf_art"] for v in po.values())
        pair_means = [v["ind"] / 2.0 for _, v in sorted(po.items())]

        by_tmpl: dict[str, dict[str, int]] = {"entry": {"ind": 0, "cf": 0, "n_pairs": 0}, "key": {"ind": 0, "cf": 0, "n_pairs": 0}}
        by_strad = {"straddled": {"ind": 0, "n": 0}, "same_blk": {"ind": 0, "n": 0}}
        seen_pair_tmpl: set[int] = set()
        nll_sum = vmass_sum = tlast_vhit_sum = tlast_nhit_sum = tname_l69_sum = tname_ge3_sum = 0.0

        lock_v1 = lock_v1_strict = lock_v2 = woke_cnt = any_prev_cnt = 0
        wake_layers: list[int] = []
        abs_dk_sum = 0.0

        for rec in records:
            pid = int(rec["pair_id"])
            a = rec["arms"][arm]
            ok = int(score_complete_reply(a["gen_text"], rec["target_item"])["exact"])
            t = rec["template"]
            by_tmpl[t]["ind"] += ok
            if pid not in seen_pair_tmpl:
                seen_pair_tmpl.add(pid)
                by_tmpl[t]["n_pairs"] += 1
                by_tmpl[t]["cf"] += po[pid]["cf"]
            sk = "straddled" if rec["straddled"] else "same_blk"
            by_strad[sk]["ind"] += ok
            by_strad[sk]["n"] += 1

            nll_sum += float(a["target_nll"])
            vmass_sum += float(a["val_attn_mass"])
            tlast_vhit_sum += float(a["tlast_val_blk_hit_rate"])
            tlast_nhit_sum += float(a["tlast_name_blk_hit_rate"])
            tname_l69_sum += float(a["tname_l6_9_val_blk_hit_rate"])
            tname_ge3_sum += float(a["tname_ge3_val_blk_hit_rate"])

            lt = a.get("living_telemetry")
            if lt is not None:
                lock_v1 += int(bool(lt["top1_matches_val_blk"]))
                lock_v1_strict += int(bool(lt["top1_strict_matches_val_blk"]))
                lock_v2 += int(bool(lt["top2_contains_val_blk"]))
                abs_dk_sum += float(lt["mean_abs_dk"])
                any_prev_cnt += int(bool(lt["any_preview_fired_on_name"]))
                if lt["first_wake_layer_on_name"] is not None:
                    woke_cnt += 1
                    wake_layers.append(int(lt["first_wake_layer_on_name"]))

        n_h = len(records)
        living_summary = None
        if arm in LIVING_ARMS:
            wake_layers.sort()
            med_wake = wake_layers[len(wake_layers) // 2] if wake_layers else None
            living_summary = {
                "lock_val_top1": lock_v1,
                "lock_val_top1_strict": lock_v1_strict,
                "lock_val_top2": lock_v2,
                "mean_abs_dk": abs_dk_sum / float(n_h),
                "any_preview_fired_on_name_count": any_prev_cnt,
                "target_woke_on_name_count": woke_cnt,
                "median_first_wake_layer_on_name": med_wake,
            }

        arm_summary[arm] = {
            "ind_correct": ind_c,
            "ind_total": n_h,
            "ind_acc": ind_c / float(n_h),
            "ind_pair_clustered_ci95": list(pair_clustered_ci95(pair_means)),
            "ind_article_tolerant": ind_art,
            "cf_correct": cf_c,
            "cf_total": n_pairs,
            "cf_acc": cf_c / float(n_pairs),
            "cf_ci95": list(wilson_ci95(cf_c, n_pairs)),
            "cf_article_tolerant": cf_art,
            "mean_target_nll": nll_sum / float(n_h),
            "mean_val_attn_mass": vmass_sum / float(n_h),
            "mean_tlast_val_blk_hit_rate": tlast_vhit_sum / float(n_h),
            "mean_tlast_name_blk_hit_rate": tlast_nhit_sum / float(n_h),
            "mean_tname_l6_9_val_blk_hit_rate": tname_l69_sum / float(n_h),
            "mean_tname_ge3_val_blk_hit_rate": tname_ge3_sum / float(n_h),
            "by_template": by_tmpl,
            "by_straddle": by_strad,
            "living_summary": living_summary,
        }

    # Mean cache bytes across histories
    cb_keys = sorted(records[0]["cache_bytes"].keys())
    mean_cb = {
        k: round(sum(float(r["cache_bytes"][k]) for r in records) / float(len(records)), 1)
        for k in cb_keys
    }

    return {
        "model_key": data["model_key"],
        "model_name": data["model_name"],
        "num_layers": int(data["num_layers"]),
        "split": data["split"],
        "seed": int(data["seed"]),
        "n_pairs": n_pairs,
        "n_histories": len(records),
        "panel_sha256": data["panel_sha256"],
        "straddled_histories": sum(1 for r in records if r["straddled"]),
        "mean_cache_bytes": mean_cb,
        "arms": arm_summary,
    }


def evaluate_verdicts(
    models_out: dict[str, Any],
    families: dict[str, list[dict[str, Any]]],
    portability: dict[str, Any],
) -> dict[str, Any]:
    readout_gate: dict[str, Any] = {}
    for mk in REGISTERED_MODELS:
        fa = models_out[mk]["arms"]["forced_all"]["ind_acc"] * 100.0
        sz = models_out[mk]["arms"]["static_oracle_z"]["ind_acc"] * 100.0
        diff = round(fa - sz, 2)
        readout_gate[mk] = {
            "forced_all_minus_static_oracle_z_pp": diff,
            "pass": bool(diff >= 15.0),
            "readout_bottleneck": bool(diff < 15.0),
        }

    f1 = {(c["left"], c["right"]): c for c in families["family1_primary_anytime_135m"]}
    f2 = {(c["model"], c["left"], c["right"]): c for c in families["family2_ema_mirror_and_h2h"]}
    f3 = {(c["left"], c["right"]): c for c in families["family3_replication_360m"]}

    rg135 = readout_gate["smol135"]["pass"]
    rg360 = readout_gate["smol360"]["pass"]
    rgq = readout_gate["qwen05"]["pass"]

    def passed_f1(l: str, r: str) -> bool:
        return bool(rg135 and f1[(l, r)]["pass"])

    def passed_f3(l: str, r: str) -> bool:
        return bool(rg360 and f3[(l, r)]["pass"])

    timing_causality_135m = bool(
        passed_f1("forced_L3", "forced_tlast")
        and passed_f1("anytime_clr", "clr_end")
        and passed_f1("anytime_clr", "anytime_skip_name")
    )
    blind_id_135m = bool(timing_causality_135m and passed_f1("anytime_clr", "anytime_clr_shuf"))
    f1_full = bool(
        blind_id_135m
        and passed_f1("anytime_clr", "static_oracle")
        and passed_f1("anytime_clr", "static_oracle_z")
    )

    timing_causality_360m = bool(
        passed_f3("forced_L3", "forced_tlast")
        and passed_f3("anytime_clr", "clr_end")
        and passed_f3("anytime_clr", "anytime_skip_name")
    )
    blind_id_360m = bool(timing_causality_360m and passed_f3("anytime_clr", "anytime_clr_shuf"))
    f3_full = bool(
        blind_id_360m
        and passed_f3("anytime_clr", "static_oracle")
        and passed_f3("anytime_clr", "static_oracle_z")
    )

    ema_135m_mirror = bool(
        rg135
        and f2[("smol135", "anytime_ema", "ema_end")]["pass"]
        and f2[("smol135", "anytime_ema", "static_oracle")]["pass"]
        and f2[("smol135", "anytime_ema", "static_oracle_z")]["pass"]
    )
    ema_360m_mirror = bool(
        rg360
        and f2[("smol360", "anytime_ema", "ema_end")]["pass"]
        and f2[("smol360", "anytime_ema", "static_oracle_z")]["pass"]
    )
    h2h_per_model = {
        "smol135": bool(rg135 and f2[("smol135", "anytime_clr", "anytime_ema")]["pass"]),
        "smol360": bool(rg360 and f2[("smol360", "anytime_clr", "anytime_ema")]["pass"]),
        "qwen05": bool(rgq and f2[("qwen05", "anytime_clr", "anytime_ema")]["pass"]),
    }

    # Preview accessibility-only flags strictly from CF outcome (decoupled from ind guard & readout gate)
    acc_only = {}
    for mk, f_map in (("smol135", f1), ("smol360", f3)):
        l69_gain = (
            models_out[mk]["arms"]["anytime_clr"]["mean_tname_l6_9_val_blk_hit_rate"]
            - models_out[mk]["arms"]["clr_end"]["mean_tname_l6_9_val_blk_hit_rate"]
        ) * 100.0
        c_row = f_map[("anytime_clr", "clr_end")]
        cf_only_ok = bool(c_row["delta_cf_pp"] >= c_row["min_cf_pp"] and c_row["holm_p_cf"] < 0.05)
        acc_only[mk] = bool(l69_gain >= 10.0 and not cf_only_ok)
    q_l69_gain = (
        models_out["qwen05"]["arms"]["anytime_clr"]["mean_tname_l6_9_val_blk_hit_rate"]
        - models_out["qwen05"]["arms"]["clr_end"]["mean_tname_l6_9_val_blk_hit_rate"]
    ) * 100.0
    q_clr = portability["clr"]
    q_cf_ok = bool(q_clr["delta_cf_pp"] >= 8.0 and q_clr["raw_p_cf"] < 0.05)
    acc_only["qwen05"] = bool(q_l69_gain >= 10.0 and not q_cf_ok)

    return {
        "readout_gate": readout_gate,
        "timing_causality_135m_pass": timing_causality_135m,
        "blind_identity_timing_135m_pass": blind_id_135m,
        "family1_full_pass": f1_full,
        "timing_causality_360m_pass": timing_causality_360m,
        "blind_identity_timing_360m_pass": blind_id_360m,
        "family3_full_pass": f3_full,
        "ema_135m_mirror_pass": ema_135m_mirror,
        "ema_360m_mirror_pass": ema_360m_mirror,
        "clr_vs_ema_h2h_per_model_pass": h2h_per_model,
        "clr_vs_ema_h2h_status": (
            "clr_advantage_established_on_some_model"
            if any(h2h_per_model.values())
            else "inconclusive_no_clr_advantage_established"
        ),
        "preview_accessibility_only_flags": acc_only,
        "qwen05_portability_warning_clr": bool(portability["clr"]["portability_warning"]),
        "qwen05_portability_warning_ema": bool(portability["ema"]["portability_warning"]),
    }


def score_folder(folder: Path, replay_folder: Path | None = None, exploratory: bool = False) -> dict[str, Any]:
    loaded: dict[str, dict[str, Any]] = {}
    input_sha256: dict[str, str] = {}
    locks: dict[str, Any] = {}
    for mk in REGISTERED_MODELS:
        p = folder / f"{mk}.json"
        if p.exists():
            data, digest = verify_and_load_json(p)
            loaded[mk] = data
            input_sha256[f"{mk}.json"] = digest
            locks[mk] = data["lock"]

    require(len(loaded) >= 1, f"no evidence files found in {folder}")

    # Strict confirmatory guard
    if not exploratory:
        require(set(loaded.keys()) == set(REGISTERED_MODELS), f"confirmatory mode requires all 3 models {REGISTERED_MODELS}, found {sorted(loaded.keys())}")
        ref = loaded["smol135"]
        for mk in REGISTERED_MODELS:
            d = loaded[mk]
            require(d["split"] == "confirmatory", f"{mk}: split must be confirmatory, got {d['split']}")
            require(int(d["seed"]) == CONF_SEED, f"{mk}: seed must be {CONF_SEED}, got {d['seed']}")
            require(int(d["n_pairs"]) == N_CONF_PAIRS, f"{mk}: n_pairs must be {N_CONF_PAIRS}, got {d['n_pairs']}")
            require(d["lock"] == ref["lock"], f"{mk}: git lock mismatch against smol135")
            require(d["panel_sha256"] == ref["panel_sha256"], f"{mk}: panel_sha256 mismatch against smol135")

    replay_verified = False
    if replay_folder is not None:
        for mk in loaded:
            p1 = folder / f"{mk}.json"
            p2 = replay_folder / f"{mk}.json"
            require(p2.exists(), f"missing replay file: {p2}")
            b1 = p1.read_bytes()
            b2 = p2.read_bytes()
            require(b1 == b2, f"byte-exact replay mismatch for {mk}: {len(b1)} vs {len(b2)} bytes")
        replay_verified = True

    models_out = {mk: summarize_model(loaded[mk]) for mk in sorted(loaded.keys())}

    families: dict[str, list[dict[str, Any]]] = {}
    if "smol135" in loaded:
        r135 = loaded["smol135"]["records"]
        f1_raw = [
            _compare_arms(r135, "forced_L3", "forced_tlast", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_clr", "clr_end", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_clr", "anytime_skip_name", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_clr", "anytime_clr_shuf", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_clr", "static_oracle", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_clr", "static_oracle_z", "smol135", 8.0, 5.0),
        ]
        families["family1_primary_anytime_135m"] = _apply_holm_and_flags(f1_raw)

    f2_raw: list[dict[str, Any]] = []
    if "smol135" in loaded:
        r135 = loaded["smol135"]["records"]
        f2_raw.extend([
            _compare_arms(r135, "anytime_ema", "ema_end", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_ema", "static_oracle", "smol135", 8.0, 5.0),
            _compare_arms(r135, "anytime_ema", "static_oracle_z", "smol135", 8.0, 5.0),
        ])
    if "smol360" in loaded:
        r360 = loaded["smol360"]["records"]
        f2_raw.extend([
            _compare_arms(r360, "anytime_ema", "ema_end", "smol360", 8.0, 5.0),
            _compare_arms(r360, "anytime_ema", "static_oracle_z", "smol360", 8.0, 5.0),
        ])
    for mk in REGISTERED_MODELS:
        if mk in loaded:
            f2_raw.append(_compare_arms(loaded[mk]["records"], "anytime_clr", "anytime_ema", mk, 5.0, 0.0, strict_ind_positive=True))
    if f2_raw:
        families["family2_ema_mirror_and_h2h"] = _apply_holm_and_flags(f2_raw)

    if "smol360" in loaded:
        r360 = loaded["smol360"]["records"]
        f3_raw = [
            _compare_arms(r360, "forced_L3", "forced_tlast", "smol360", 8.0, 5.0),
            _compare_arms(r360, "anytime_clr", "clr_end", "smol360", 8.0, 5.0),
            _compare_arms(r360, "anytime_clr", "anytime_skip_name", "smol360", 8.0, 5.0),
            _compare_arms(r360, "anytime_clr", "anytime_clr_shuf", "smol360", 8.0, 5.0),
            _compare_arms(r360, "anytime_clr", "static_oracle", "smol360", 8.0, 5.0),
            _compare_arms(r360, "anytime_clr", "static_oracle_z", "smol360", 8.0, 5.0),
        ]
        families["family3_replication_360m"] = _apply_holm_and_flags(f3_raw)

    # Preregistered cliff diagnostic (forced_L3 vs forced_L10) and Qwen portability sentinel
    cliff_diag = {
        mk: _compare_arms(loaded[mk]["records"], "forced_L3", "forced_L10", mk, 8.0, 5.0)
        for mk in sorted(loaded.keys())
    }
    portability: dict[str, Any] = {}
    if "qwen05" in loaded:
        rq = loaded["qwen05"]["records"]
        p_clr = _compare_arms(rq, "anytime_clr", "clr_end", "qwen05", 0.0, 0.0)
        p_clr["portability_warning"] = bool(p_clr["delta_cf_pp"] < -5.0 or p_clr["delta_ind_pp"] < -5.0)
        p_ema = _compare_arms(rq, "anytime_ema", "ema_end", "qwen05", 0.0, 0.0)
        p_ema["portability_warning"] = bool(p_ema["delta_cf_pp"] < -5.0 or p_ema["delta_ind_pp"] < -5.0)
        portability = {"clr": p_clr, "ema": p_ema}

    verdicts = None
    if not exploratory:
        require(len(families["family1_primary_anytime_135m"]) == 6, "family 1 size must be 6")
        require(len(families["family2_ema_mirror_and_h2h"]) == 8, "family 2 size must be 8")
        require(len(families["family3_replication_360m"]) == 6, "family 3 size must be 6")
        verdicts = evaluate_verdicts(models_out, families, portability)

    return {
        "schema": "living_radar_v2a.summary.v1",
        "mode": "exploratory" if exploratory else "confirmatory",
        "replay_verified_byte_exact": replay_verified,
        "input_sha256": input_sha256,
        "locks": locks,
        "models": models_out,
        "families": families,
        "cliff_diagnostic_L3_vs_L10": cliff_diag,
        "portability_sentinel_qwen05": portability,
        "confirmatory_verdicts": verdicts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--replay", type=Path, default=None)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--exploratory", action="store_true")
    args = ap.parse_args()

    summary = score_folder(args.folder, args.replay, exploratory=args.exploratory)
    if args.save is not None:
        args.save.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for mk, m in summary["models"].items():
        print(f"\n=== {mk} ({m['model_name']}, pairs={m['n_pairs']}, straddled={m['straddled_histories']}/{m['n_histories']}) ===")
        for arm in ARMS:
            a = m["arms"][arm]
            ls = a.get("living_summary")
            wstr = f" | wake={ls['target_woke_on_name_count']}/{m['n_histories']}(medL={ls['median_first_wake_layer_on_name']})" if ls else ""
            print(
                f"  {arm:18s}: ind={a['ind_correct']:3d}/{a['ind_total']} ({a['ind_acc']*100:5.1f}%) | "
                f"cf={a['cf_correct']:3d}/{a['cf_total']} ({a['cf_acc']*100:5.1f}%) | "
                f"nll={a['mean_target_nll']:5.2f} | L6-9={a['mean_tname_l6_9_val_blk_hit_rate']*100:5.1f}% | "
                f"vHit={a['mean_tlast_val_blk_hit_rate']*100:5.1f}% | vMass={a['mean_val_attn_mass']:.4f}{wstr}"
            )
    for fn, rows in summary["families"].items():
        np = sum(1 for r in rows if r["pass"])
        print(f"\n--- {fn}: {np}/{len(rows)} passed (mode={summary['mode']}) ---")
        for r in rows:
            print(
                f"  {r['model']:7s} {r['left']:14s} vs {r['right']:18s}: "
                f"cf={r['delta_cf_pp']:+6.2f}pp (W/T/L={r['cf_wins']}/{r['cf_ties']}/{r['cf_losses']} raw={r['raw_p_cf']:.4g} holm={r['holm_p_cf']:.4g}) | "
                f"ind={r['delta_ind_pp']:+6.2f}pp pass={r['pass']}"
            )
    if summary["confirmatory_verdicts"] is not None:
        print("\n=== CONFIRMATORY VERDICTS ===")
        print(json.dumps(summary["confirmatory_verdicts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
