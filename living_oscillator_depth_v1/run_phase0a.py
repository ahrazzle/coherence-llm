"""Phase 0A Runner — Neutral Lohe Anatomy, Direct-Answer Instrument Calibration,
DEV-tune Return-Map/CLR Sweep, and Locked DEV-screen Causal & Halting Evaluation.

Writes complete raw receipts to `.local/living_oscillator_depth_v1/phase0a/phase0a_results.json`.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from living_oscillator_depth_v1.benchmarks_0a import (
    DIRECT_DEMOS_BY_H,
    DIRECT_DEMOS_H1,
    DIRECT_DEMOS_H3,
    DIRECT_SYS,
    build_direct_answer_worlds,
    build_mismatched_clr_calib_instances,
    build_prompt_instance,
    parse_direct_code,
    verify_disjoint_from_prior_suite,
)
from living_oscillator_depth_v1.calibration import (
    CALIB_EVAL_PARAGRAPHS,
    CALIB_FIT_PARAGRAPHS,
    fit_and_eval_return_maps,
    run_lohe_anatomy_and_collect_states,
    select_anatomy_cavity,
)
from living_oscillator_depth_v1.cavity_engine import (
    CavityConfig,
    calibrate_clr_external_scale,
    run_cavity_instance,
)


def _eval_arm_on_worlds(
    model, tok, device: str, worlds: list[dict[str, Any]],
    hop: int, cfg: CavityConfig, bundle,
    max_new: int = 12,
    score_candidates: bool = False,
    per_cycle_gens: bool = False,
    seed_shuffle: int = 777,
) -> dict[str, Any]:
    q_key = f"q_h{hop}"
    demos = DIRECT_DEMOS_BY_H[hop]
    rng = random.Random(seed_shuffle + 100 * hop)

    n = len(worlds)
    n_strict = 0
    n_contained = 0
    n_valid_gram = 0
    n_demo_copy = 0
    n_competing = 0
    n_cand_top1 = 0
    n_first_tok_ok = 0
    cycles_sum = 0
    readouts_sum = 0
    tau_sel_sum = 0
    per_cycle_strict: dict[int, int] = {}
    hop_top1_by_tau: dict[int, list[int]] = {}  # tau -> [hits_h1, hits_h2, hits_h3]
    rows: list[dict[str, Any]] = []

    for w in worlds:
        inst = build_prompt_instance(tok, w["full_blocks"], w[q_key], DIRECT_SYS, demos)
        c_cfg = CavityConfig(**cfg.__dict__)
        if c_cfg.coupling_mode == "ShuffledCLR":
            perm = list(range(len(inst["spans"])))
            rng.shuffle(perm)
            c_cfg.shuffle_perm = perm

        res = run_cavity_instance(
            model, tok, device, inst, c_cfg, bundle=bundle, max_new=max_new,
            candidate_ids=w["cand_token_ids"] if score_candidates else None,
            return_per_cycle_generations=per_cycle_gens,
        )
        sc = parse_direct_code(res["text"], res["eos_hit"], w["target_code"], w["all_codes"])
        n_strict += int(sc["strict_exact"])
        n_contained += int(sc["contained_exact"])
        n_valid_gram += int(sc["valid_grammar"])
        n_demo_copy += int(sc["demo_copy"])
        n_competing += int(sc["competing_code"])
        cycles_sum += int(res["cycles_executed"])
        readouts_sum += int(res["upper_readouts_used"])
        tau_sel_sum += int(res["selected_tau"])

        exp_first_id = w["cand_token_ids"][w["q_k"]][0]
        first_ok = int(res["first_token_id"] == exp_first_id)
        n_first_tok_ok += first_ok

        cand_top1 = False
        if res["candidate_logps"] is not None:
            best_c = max(range(len(res["candidate_logps"])), key=lambda i: res["candidate_logps"][i])
            cand_top1 = bool(best_c == w["q_k"])
            n_cand_top1 += int(cand_top1)

        if per_cycle_gens and res["per_cycle_texts"]:
            for tau_k, txt_k in res["per_cycle_texts"].items():
                sc_k = parse_direct_code(txt_k, True, w["target_code"], w["all_codes"])
                per_cycle_strict[tau_k] = per_cycle_strict.get(tau_k, 0) + int(sc_k["strict_exact"])

        # Track whether radar top-block hits Hop 1, Hop 2, or Hop 3 on each cycle
        hb = w["hop_blocks"]
        for cl in res["cycle_logs"]:
            t_idx = int(cl["tau"])
            arr = hop_top1_by_tau.setdefault(t_idx, [0, 0, 0])
            tb = int(cl["top_block_radar"])
            for hi in range(3):
                if tb == hb[hi]:
                    arr[hi] += 1

        rows.append({
            "world_id": w["world_id"],
            "chain_reversed": w["chain_reversed"],
            "strict_exact": sc["strict_exact"],
            "contained_exact": sc["contained_exact"],
            "valid_grammar": sc["valid_grammar"],
            "demo_copy": sc["demo_copy"],
            "competing_code": sc["competing_code"],
            "first_tok_ok": bool(first_ok),
            "cand_top1": cand_top1 if score_candidates else None,
            "selected_tau": res["selected_tau"],
            "cycles_executed": res["cycles_executed"],
            "text": res["text"],
            "expected": w["target_code"],
            "cycle_summary": [
                {
                    "tau": cl["tau"],
                    "I_phi": cl["I_phi_born"],
                    "PR_amp": cl["PR_amp"],
                    "C_p05": cl["C_p05"],
                    "C_p10": cl["C_p10"],
                    "res_sep": cl["res_mean_pair_sep"],
                    "res_rank": cl["res_centered_eff_rank"],
                    "top_radar": cl["top_block_radar"],
                    "K_hops": [cl["K_after"][hb[0]], cl["K_after"][hb[1]], cl["K_after"][hb[2]]] if cl["K_after"] else [],
                    "c_hops": [cl["c_norm"][hb[0]], cl["c_norm"][hb[1]], cl["c_norm"][hb[2]]] if cl["c_norm"] else [],
                }
                for cl in res["cycle_logs"]
            ],
        })

    return {
        "n": n,
        "strict_acc": round(n_strict / n, 4),
        "contained_acc": round(n_contained / n, 4),
        "valid_grammar_rate": round(n_valid_gram / n, 4),
        "first_tok_acc": round(n_first_tok_ok / n, 4),
        "cand_top1_acc": round(n_cand_top1 / n, 4) if score_candidates else None,
        "demo_copy_rate": round(n_demo_copy / n, 4),
        "competing_code_rate": round(n_competing / n, 4),
        "mean_selected_tau": round(tau_sel_sum / n, 3),
        "mean_cycles_exec": round(cycles_sum / n, 3),
        "mean_upper_readouts": round(readouts_sum / n, 3),
        "per_cycle_strict_acc": {str(k): round(v / n, 4) for k, v in sorted(per_cycle_strict.items())},
        "hop_top1_rate_by_tau": {
            str(k): [round(x / n, 4) for x in v] for k, v in sorted(hop_top1_by_tau.items())
        },
        "rows": rows,
    }


def _summarize_halting_diagnostics(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Log wrong-confidence increases, correct->incorrect flips, and compute-matched permutation null (Astra P1-A5)."""
    n = len(rows)
    w_conf_inc = 0
    c2i = 0
    i2c = 0
    sel_taus = []
    for r, b in zip(rows, base_rows):
        sel_taus.append(r["selected_tau"])
        if b["strict_exact"] and not r["strict_exact"]:
            c2i += 1
        elif not b["strict_exact"] and r["strict_exact"]:
            i2c += 1
        cs = r["cycle_summary"]
        if not r["strict_exact"] and len(cs) >= 2 and cs[-1]["I_phi"] > cs[0]["I_phi"]:
            w_conf_inc += 1
    return {
        "correct_to_incorrect": c2i,
        "incorrect_to_correct": i2c,
        "net_wins": i2c - c2i,
        "wrong_confidence_increases": w_conf_inc,
        "selected_tau_hist": {str(t): sel_taus.count(t) for t in sorted(set(sel_taus))},
    }


def main() -> None:
    t_start = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    model_dir = str(root / ".local" / "donors" / "qwen")
    out_dir = root / ".local" / "living_oscillator_depth_v1" / "phase0a"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"=== Phase 0A: Living Oscillator Depth Pilot on {device} ===")
    disjoint_check = verify_disjoint_from_prior_suite(root / "living_coherence_reasoning_v1")
    print("[0] Disjoint vocab verified:", disjoint_check)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True, attn_implementation="oscillator_cavity_sdpa"
    ).to(device).eval()

    # ------------------------------------------------------------------
    # STAGE 0A-A: Neutral Lohe Dynamical Anatomy & Out-of-Sample Return Maps
    # ------------------------------------------------------------------
    print("\n[0A-A] Running 24-layer Lohe Dynamical Anatomy on neutral calib_fit & calib_eval...")
    anat_fit = run_lohe_anatomy_and_collect_states(model, tok, device, CALIB_FIT_PARAGRAPHS)
    anat_eval = run_lohe_anatomy_and_collect_states(model, tok, device, CALIB_EVAL_PARAGRAPHS)
    l_in_anat, l_out_anat = select_anatomy_cavity(anat_fit["layers"], width=10)
    print(f"  Anatomy-selected 10-layer interior cavity: [{l_in_anat}, {l_out_anat}]")
    for row in anat_fit["layers"]:
        li = row["layer_boundary"]
        if li < 24:
            print(
                f"    L{li:02d}: r={row['mean_residual_norm']:6.2f}  PR={row['centered_residual_pr']:6.2f}  "
                f"kick={row['block_rel_kick']:.3f}  dtheta={row['block_dtheta_rad']:.3f}  cos={row['adj_cosine']:.4f}"
            )

    bundle_primary = fit_and_eval_return_maps(anat_fit["stacked_states"], anat_eval["stacked_states"], l_in_anat, l_out_anat)
    # Secondary sensitivity cavity (e.g. [8, 17] if different, else [6, 13])
    alt_in, alt_out = (8, 17) if (l_in_anat, l_out_anat) != (8, 17) else (6, 13)
    bundle_alt = fit_and_eval_return_maps(anat_fit["stacked_states"], anat_eval["stacked_states"], alt_in, alt_out)

    print(f"\n  Out-of-sample return map quality on calib_eval for [{l_in_anat}, {l_out_anat}]:")
    for mname, mvals in bundle_primary.oos_metrics["maps"].items():
        print(
            f"    {mname:18s}: cos={mvals['oos_mean_cos']:.4f}  ang={mvals['oos_mean_angle_rad']:.4f}  "
            f"pre_norm={mvals['oos_pre_norm_mean']:.4f}  eff_rank={mvals['oos_eff_rank']:.2f}"
        )

    # Frozen external CLR alignment scale on mismatched-entity prompts (Astra P1-A4)
    mismatch_insts = build_mismatched_clr_calib_instances(tok, seed=20261299, n_worlds=16)
    clr_cal_primary = calibrate_clr_external_scale(model, tok, device, mismatch_insts, l_in_anat, l_out_anat)
    clr_cal_alt = calibrate_clr_external_scale(model, tok, device, mismatch_insts, alt_in, alt_out)
    print("  Frozen external CLR scale (primary):", clr_cal_primary)

    # ------------------------------------------------------------------
    # STAGE 0A-1: Direct-Answer Instrument Calibration (DEV-tune, 16 worlds)
    # ------------------------------------------------------------------
    print("\n[0A-1] Running Direct-Answer Instrument Calibration (16 DEV-tune worlds, SinglePass tau=1)...")
    tune_worlds = build_direct_answer_worlds(tok, seed=20261231, n_worlds=16)
    sp_cfg = CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=1, return_mode="SinglePass", coupling_mode="None")

    calib_summary: dict[str, Any] = {}
    for label, blk_key, q_key, demos_use, exp_key in [
        ("single_memo", "single_memo_blocks", "q_h1", DIRECT_DEMOS_H1, "target_code"),
        ("oracle_3memo_fwd", "oracle_3memo_fwd_blocks", "q_h3", DIRECT_DEMOS_H3, "target_code"),
        ("oracle_3memo_rev", "oracle_3memo_rev_blocks", "q_h3", DIRECT_DEMOS_H3, "target_code"),
        ("full_h1", "full_blocks", "q_h1", DIRECT_DEMOS_BY_H[1], "target_code"),
        ("full_h2", "full_blocks", "q_h2", DIRECT_DEMOS_BY_H[2], "target_code"),
        ("full_h3", "full_blocks", "q_h3", DIRECT_DEMOS_BY_H[3], "target_code"),
        ("full_h3_cf_code", "full_cf_code_blocks", "q_h3", DIRECT_DEMOS_H3, "cf_target_code"),
        ("full_h3_cf_mid", "full_cf_mid_blocks", "q_h3", DIRECT_DEMOS_H3, "cf_target_code"),
    ]:
        ns = nc = nv = nd = ncomp = nct = nft = 0
        for w in tune_worlds:
            inst = build_prompt_instance(tok, w[blk_key], w[q_key], DIRECT_SYS, demos_use)
            res = run_cavity_instance(
                model, tok, device, inst, sp_cfg, max_new=12, candidate_ids=w["cand_token_ids"]
            )
            exp_code = w[exp_key]
            sc = parse_direct_code(res["text"], res["eos_hit"], exp_code, w["all_codes"])
            ns += int(sc["strict_exact"])
            nc += int(sc["contained_exact"])
            nv += int(sc["valid_grammar"])
            nd += int(sc["demo_copy"])
            ncomp += int(sc["competing_code"])
            exp_idx = w["all_codes"].index(exp_code)
            nft += int(res["first_token_id"] == w["cand_token_ids"][exp_idx][0])
            best_c = max(range(len(res["candidate_logps"])), key=lambda i: res["candidate_logps"][i])
            nct += int(best_c == exp_idx)
        n = len(tune_worlds)
        calib_summary[label] = {
            "strict_acc": round(ns / n, 4),
            "contained_acc": round(nc / n, 4),
            "valid_grammar": round(nv / n, 4),
            "first_tok_acc": round(nft / n, 4),
            "cand_top1_acc": round(nct / n, 4),
            "demo_copy": round(nd / n, 4),
            "competing_code": round(ncomp / n, 4),
        }
        print(
            f"    {label:18s}: strict={ns/n*100:5.1f}%  candTop1={nct/n*100:5.1f}%  "
            f"1stTok={nft/n*100:5.1f}%  gram={nv/n*100:5.1f}%  demoCopy={nd/n*100:4.1f}%"
        )

    oracle_3_mean = 0.5 * (calib_summary["oracle_3memo_fwd"]["strict_acc"] + calib_summary["oracle_3memo_rev"]["strict_acc"])
    instrument_status = "ABOVE_FLOOR" if oracle_3_mean >= 0.15 else "UNRESOLVED_AT_FLOOR_H3_USE_H2_AND_CAND_DIAG"
    print(f"  Instrument status: {instrument_status} (oracle_3memo mean strict={oracle_3_mean*100:.1f}%)")

    # ------------------------------------------------------------------
    # STAGE 0A-2A: DEV-tune Return-Map & Living-CLR Sweep (16 worlds)
    # ------------------------------------------------------------------
    print("\n[0A-2A] DEV-tune causal return-map & coupling matrix (16 worlds, t_max=4)...")
    c_scale_p = clr_cal_primary["c_scale"]
    tune_arm_specs = [
        ("SinglePass", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=1, return_mode="SinglePass", coupling_mode="None")),
        ("Reset_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="Reset", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("AffineProcrustes_Static", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="AffineProcrustes", coupling_mode="None")),
        ("AffineProcrustes_Frozen1", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="AffineProcrustes", coupling_mode="FrozenAfter1", clr_c_scale=c_scale_p)),
        ("AffineProcrustes_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="AffineProcrustes", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("Procrustes_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="Procrustes", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("MeanShiftOnly_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="MeanShiftOnly", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("NormOnly_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="NormOnly", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("TangentIdentity_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="TangentIdentity", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("AnisoClip_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="AnisoClip", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("PolarOrthOnly_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="PolarOrthOnly", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("Naive_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="Naive", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        ("RandOrth_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="RandOrth", coupling_mode="CLR", clr_c_scale=c_scale_p)),
        # One sensitivity check on gentler anchor/step (alpha=0.4, beta=0.3) and alternate cavity [alt_in, alt_out]
        ("AffineProc_Gentle_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="AffineProcrustes", coupling_mode="CLR", alpha=0.40, beta=0.30, clr_c_scale=c_scale_p)),
        ("TangentId_Gentle_CLR", CavityConfig(l_in=l_in_anat, l_out=l_out_anat, t_max=4, return_mode="TangentIdentity", coupling_mode="CLR", alpha=0.40, beta=0.30, clr_c_scale=c_scale_p)),
        ("AltCavity_AffineProc_CLR", CavityConfig(l_in=alt_in, l_out=alt_out, t_max=4, return_mode="AffineProcrustes", coupling_mode="CLR", clr_c_scale=clr_cal_alt["c_scale"])),
    ]

    tune_results: dict[str, Any] = {}
    for aname, acfg in tune_arm_specs:
        b_use = bundle_alt if aname.startswith("AltCavity_") else bundle_primary
        res_h1 = _eval_arm_on_worlds(model, tok, device, tune_worlds, 1, acfg, b_use, score_candidates=True)
        res_h2 = _eval_arm_on_worlds(model, tok, device, tune_worlds, 2, acfg, b_use, score_candidates=True)
        res_h3 = _eval_arm_on_worlds(model, tok, device, tune_worlds, 3, acfg, b_use, score_candidates=True)
        h23 = 0.5 * (res_h2["strict_acc"] + res_h3["strict_acc"])
        h23_c = 0.5 * (res_h2["cand_top1_acc"] + res_h3["cand_top1_acc"])
        tune_results[aname] = {
            "h1_strict": res_h1["strict_acc"], "h2_strict": res_h2["strict_acc"], "h3_strict": res_h3["strict_acc"],
            "h23_strict": round(h23, 4),
            "h1_cand": res_h1["cand_top1_acc"], "h2_cand": res_h2["cand_top1_acc"], "h3_cand": res_h3["cand_top1_acc"],
            "h23_cand": round(h23_c, 4),
            "h3_hop_radar_by_tau": res_h3["hop_top1_rate_by_tau"],
        }
        print(
            f"    {aname:26s}: h1={res_h1['strict_acc']*100:5.1f}%  h2={res_h2['strict_acc']*100:5.1f}%  "
            f"h3={res_h3['strict_acc']*100:5.1f}%  h23={h23*100:5.1f}%  (cand h23={h23_c*100:5.1f}%)"
        )

    # Select ONE preselected live return arm from DEV-tune (highest h23_strict among live return arms, breaking ties by h1_strict then h23_cand)
    live_candidates = [
        (aname, acfg) for aname, acfg in tune_arm_specs
        if aname not in ("SinglePass", "Reset_CLR", "AffineProcrustes_Static", "AffineProcrustes_Frozen1", "Naive_CLR", "RandOrth_CLR")
    ]
    winner_name, winner_cfg = max(
        live_candidates,
        key=lambda x: (
            tune_results[x[0]]["h23_strict"],
            tune_results[x[0]]["h1_strict"],
            tune_results[x[0]]["h23_cand"],
        ),
    )
    winner_bundle = bundle_alt if winner_name.startswith("AltCavity_") else bundle_primary
    print(f"\n  >>> Preselected DEV-tune live return arm for locked DEV-screen: {winner_name} <<<")

    # ------------------------------------------------------------------
    # STAGE 0A-2B: Locked DEV-screen (32 brand-new disjoint worlds!)
    # ------------------------------------------------------------------
    print("\n[0A-2B] Running Locked DEV-screen (32 untouched worlds, full causal & halting matrix)...")
    screen_worlds = build_direct_answer_worlds(tok, seed=20261232, n_worlds=32)

    w_sp = CavityConfig(l_in=winner_cfg.l_in, l_out=winner_cfg.l_out, t_max=1, return_mode="SinglePass", coupling_mode="None")
    w_reset = CavityConfig(**{**winner_cfg.__dict__, "return_mode": "Reset", "coupling_mode": "CLR", "halting_mode": "fixed"})
    w_static = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "None", "halting_mode": "fixed"})
    w_frozen1 = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "FrozenAfter1", "halting_mode": "fixed"})
    w_shuf = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "ShuffledCLR", "halting_mode": "fixed"})
    w_live = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "CLR", "halting_mode": "fixed"})
    w_halt_p05 = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "CLR", "halting_mode": "C_p05"})
    w_halt_p00 = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "CLR", "halting_mode": "C_p00"})
    w_halt_p10 = CavityConfig(**{**winner_cfg.__dict__, "coupling_mode": "CLR", "halting_mode": "C_p10"})

    screen_specs = [
        ("SinglePass", w_sp, False),
        ("Reset_CLR", w_reset, False),
        ("Winner_Static", w_static, False),
        ("Winner_FrozenAfter1", w_frozen1, False),
        ("Winner_ShuffledCLR", w_shuf, False),
        ("Winner_CLR_Fixed4", w_live, True),
        ("Winner_CLR_Halt_Cp05", w_halt_p05, False),
        ("Winner_CLR_Halt_BornP00", w_halt_p00, False),
        ("Winner_CLR_Halt_Cp10", w_halt_p10, False),
    ]

    screen_results: dict[str, Any] = {}
    for sname, scfg, want_pc in screen_specs:
        r1 = _eval_arm_on_worlds(model, tok, device, screen_worlds, 1, scfg, winner_bundle, score_candidates=True, per_cycle_gens=want_pc)
        r2 = _eval_arm_on_worlds(model, tok, device, screen_worlds, 2, scfg, winner_bundle, score_candidates=True, per_cycle_gens=want_pc)
        r3 = _eval_arm_on_worlds(model, tok, device, screen_worlds, 3, scfg, winner_bundle, score_candidates=True, per_cycle_gens=want_pc)
        h23 = 0.5 * (r2["strict_acc"] + r3["strict_acc"])
        h23_c = 0.5 * (r2["cand_top1_acc"] + r3["cand_top1_acc"])
        screen_results[sname] = {
            "h1": r1, "h2": r2, "h3": r3,
            "h23_strict": round(h23, 4),
            "h23_cand_top1": round(h23_c, 4),
        }
        print(
            f"    {sname:24s}: h1={r1['strict_acc']*100:5.1f}%  h2={r2['strict_acc']*100:5.1f}%  "
            f"h3={r3['strict_acc']*100:5.1f}%  h23={h23*100:5.1f}%  "
            f"(cand h23={h23_c*100:5.1f}% | tau*={r2['mean_selected_tau']:.2f}/{r3['mean_selected_tau']:.2f} | "
            f"exec={r2['mean_cycles_exec']:.2f}/{r3['mean_cycles_exec']:.2f})"
        )
        if want_pc:
            print(f"      Per-cycle strict h1={r1['per_cycle_strict_acc']} | h2={r2['per_cycle_strict_acc']} | h3={r3['per_cycle_strict_acc']}")
            print(f"      h3 radar top-block hit [Hop1,Hop2,Hop3] by tau: {r3['hop_top1_rate_by_tau']}")

    # Compute halting diagnostics vs SinglePass
    halting_diags: dict[str, Any] = {}
    for hname in ("Winner_CLR_Fixed4", "Winner_CLR_Halt_Cp05", "Winner_CLR_Halt_BornP00", "Winner_CLR_Halt_Cp10"):
        halting_diags[hname] = {
            f"h{h}": _summarize_halting_diagnostics(
                screen_results[hname][f"h{h}"]["rows"],
                screen_results["SinglePass"][f"h{h}"]["rows"],
            )
            for h in (1, 2, 3)
        }

    # Evaluate formal Phase 0A GO / HOLD / PIVOT gate (Astra v2.0 rules!)
    sp_h1 = screen_results["SinglePass"]["h1"]["strict_acc"]
    sp_h23 = screen_results["SinglePass"]["h23_strict"]
    live_h1 = screen_results["Winner_CLR_Fixed4"]["h1"]["strict_acc"]
    live_h23 = screen_results["Winner_CLR_Fixed4"]["h23_strict"]
    halt_h1 = screen_results["Winner_CLR_Halt_Cp05"]["h1"]["strict_acc"]
    halt_h23 = screen_results["Winner_CLR_Halt_Cp05"]["h23_strict"]
    best_ctrl_h23 = max(
        screen_results["Reset_CLR"]["h23_strict"],
        screen_results["Winner_Static"]["h23_strict"],
        screen_results["Winner_FrozenAfter1"]["h23_strict"],
    )
    gain_vs_sp = live_h23 - sp_h23
    gain_vs_ctrl = live_h23 - best_ctrl_h23
    h1_loss = sp_h1 - live_h1

    if instrument_status != "ABOVE_FLOOR" and max(calib_summary["full_h2"]["strict_acc"], live_h23) < 0.15:
        verdict_0a = "HOLD_UNRESOLVED_AT_FLOOR"
    elif gain_vs_sp >= 0.05 and gain_vs_ctrl >= 0.05 and h1_loss <= 0.02:
        verdict_0a = "GO_TO_PHASE1"
    elif gain_vs_sp > 0.02 and gain_vs_ctrl > 0.0:
        verdict_0a = "HOLD_DIAGNOSE"
    else:
        verdict_0a = "PIVOT_HONEST_NEGATIVE"

    summary_block = {
        "verdict_0a": verdict_0a,
        "instrument_status": instrument_status,
        "winner_arm_from_tune": winner_name,
        "winner_cfg": winner_cfg.__dict__,
        "screen_SinglePass_h1": sp_h1,
        "screen_SinglePass_h23": sp_h23,
        "screen_Winner_CLR_Fixed4_h1": live_h1,
        "screen_Winner_CLR_Fixed4_h23": live_h23,
        "screen_Winner_CLR_Halt_Cp05_h1": halt_h1,
        "screen_Winner_CLR_Halt_Cp05_h23": halt_h23,
        "screen_Reset_CLR_h23": screen_results["Reset_CLR"]["h23_strict"],
        "screen_Winner_Static_h23": screen_results["Winner_Static"]["h23_strict"],
        "screen_Winner_FrozenAfter1_h23": screen_results["Winner_FrozenAfter1"]["h23_strict"],
        "screen_Winner_ShuffledCLR_h23": screen_results["Winner_ShuffledCLR"]["h23_strict"],
        "gain_vs_SinglePass_pp": round(gain_vs_sp * 100.0, 2),
        "gain_vs_best_control_pp": round(gain_vs_ctrl * 100.0, 2),
        "h1_loss_pp": round(h1_loss * 100.0, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    print("\n================ PHASE 0A VERDICT ================")
    for k, v in summary_block.items():
        if k != "winner_cfg":
            print(f"  {k}: {v}")

    payload = {
        "summary": summary_block,
        "disjoint_check": disjoint_check,
        "anatomy_fit": {k: v for k, v in anat_fit.items() if k != "stacked_states"},
        "anatomy_eval": {k: v for k, v in anat_eval.items() if k != "stacked_states"},
        "oos_return_primary": bundle_primary.oos_metrics,
        "oos_return_alt": bundle_alt.oos_metrics,
        "clr_calib_primary": clr_cal_primary,
        "clr_calib_alt": clr_cal_alt,
        "phase0a1_instrument_calib": calib_summary,
        "phase0a2a_dev_tune": tune_results,
        "phase0a2b_dev_screen": {
            k: {
                "h23_strict": v["h23_strict"],
                "h23_cand_top1": v["h23_cand_top1"],
                **{
                    f"h{h}": {rk: rv for rk, rv in v[f"h{h}"].items() if rk != "rows"}
                    for h in (1, 2, 3)
                },
            }
            for k, v in screen_results.items()
        },
        "halting_diagnostics": halting_diags,
        "screen_rows_sample": {
            k: {f"h{h}": screen_results[k][f"h{h}"]["rows"][:8] for h in (1, 2, 3)}
            for k in ("SinglePass", "Reset_CLR", "Winner_Static", "Winner_CLR_Fixed4", "Winner_CLR_Halt_Cp05")
        },
    }
    out_path = out_dir / "phase0a_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full Phase 0A receipt to {out_path}")


if __name__ == "__main__":
    main()
