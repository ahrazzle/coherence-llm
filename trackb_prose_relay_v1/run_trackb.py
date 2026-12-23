"""Deterministic Runner for Track B:
  1. Phase 0B-Mech: Controlled 7-contrast oracle-3-memo isolation panel (M1..M7, zero scout!)
  2. Phase 0B-E2E:  Zero-text offline boundary detectors (`Seg_HSDist`, `Seg_HiddenHS`,
                    `Seg_BornAdj`, `Seg_Surprisal`, `Seg_Fixed64`, `Seg_Shift32`, `Seg_LocalJitter`)
                    + Pure-Physics `sharpness^4` Clean-Desk Multi-Hop Wavefront Relay across ALL THREE
                    paired renderings (`OrigDelim_Headers`, `SpaceJoin_Headers`, `HeaderFree_Prose`)
                    on BOTH counterfactual twins (`twin 0` & `twin 1`)!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trackb_prose_relay_v1.boundaries import (
    build_all_segmentations,
    compute_zero_text_boundary_signals,
    evaluate_boundary_quality,
)
from trackb_prose_relay_v1.mech_and_relay import (
    attach_trackb_sdpa,
    get_eos_ids,
    run_clean_desk_wavefront_relay,
    run_mech_arms_for_twin,
    run_yoked_random_clean_desk,
    _decode_from_logits,
    TB_ST,
)
from trackb_prose_relay_v1.worlds import (
    DEMO_PROSE_STD,
    SYS_PROSE,
    build_trackb_worlds,
    parse_prose3_strict,
    prepare_rendered_prompt,
    verify_disjoint_from_conf,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=".local/donors/qwen")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--n-worlds", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--hs-window", type=int, default=8)
    ap.add_argument("--out-dir", default="trackb_prose_relay_v1/evidence_dev")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    disj = verify_disjoint_from_conf(repo_root / "living_coherence_reasoning_v1")
    print(f"[VOCAB] Disjointness audit vs conf_vocab.json: {disj}", flush=True)

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16}
    mpath = Path(args.model_path)
    if not mpath.is_absolute():
        mpath = repo_root / mpath
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=mpath.exists())
    model = AutoModelForCausalLM.from_pretrained(
        str(mpath), dtype=dtype_map[args.dtype], local_files_only=mpath.exists()
    ).to(args.device)
    model.eval()

    L = int(model.config.num_hidden_layers)
    q2_layers = list(range(L // 4, L // 2))
    eos_ids = get_eos_ids(model, tok)
    dev = torch.device(args.device)

    worlds = build_trackb_worlds(tok, seed=args.seed, n_worlds=args.n_worlds)
    t_start = time.perf_counter()

    # ==========================================================================
    # PART 1: PHASE 0B-MECH (7-Contrast Controlled Oracle-3-Memo Panel)
    # ==========================================================================
    print(f"\n=== PART 1: Phase 0B-Mech ({args.n_worlds} worlds x 2 twins = {args.n_worlds * 2} instances) ===", flush=True)
    mech_rows: list[dict[str, Any]] = []
    with attach_trackb_sdpa(model):
        for w in worlds:
            for twin in w["twins"]:
                res = run_mech_arms_for_twin(model, tok, twin, max_new=26)
                mech_rows.append({"world_id": w["world_id"], "twin_id": twin["twin_id"], "arms": res})

    mech_arm_names = list(mech_rows[0]["arms"].keys())
    mech_summary: dict[str, Any] = {}
    for arm in mech_arm_names:
        n = len(mech_rows)
        ex = sum(int(r["arms"][arm]["strict_exact"]) for r in mech_rows)
        rl = sum(int(r["arms"][arm]["relaxed_code_ok"]) for r in mech_rows)
        gr = sum(int(r["arms"][arm]["valid_grammar"]) for r in mech_rows)
        dc = sum(int(r["arms"][arm]["demo_copy"]) for r in mech_rows)
        cc = sum(int(r["arms"][arm]["competing_code"]) for r in mech_rows)
        mech_summary[arm] = {
            "strict_exact": f"{ex}/{n}",
            "strict_pct": round(100.0 * ex / n, 2),
            "relaxed_pct": round(100.0 * rl / n, 2),
            "grammar_pct": round(100.0 * gr / n, 2),
            "demo_copy": dc,
            "competing_code": cc,
        }
    print(json.dumps(mech_summary, indent=2), flush=True)

    # ==========================================================================
    # PART 2: PHASE 0B-E2E (3 Paired Renderings x Zero-Text Boundaries x Wavefront Relay)
    # ==========================================================================
    renderings = [
        ("OrigDelim_Headers", "blocks_headers", "\n\n"),
        ("SpaceJoin_Headers", "blocks_headers", " "),
        ("HeaderFree_Prose", "blocks_headerfree", " "),
    ]
    seg_methods = [
        "Seg_Fixed64",
        "Seg_FixedMatched",
        "Seg_ShiftMatched",
        "Seg_LocalJitter",
        "Seg_Surprisal",
        "Seg_BornAdj",
        "Seg_HiddenAdj",
        "Seg_HiddenHS",
        "Seg_HSDist",
        "Seg_MemoOracle",
    ]
    e2e_rows: dict[str, list[dict[str, Any]]] = {rname: [] for rname, _, _ in renderings}
    e2e_summary: dict[str, Any] = {}

    with attach_trackb_sdpa(model):
        for rname, bkey, sep in renderings:
            print(f"\n=== PART 2: Phase 0B-E2E Rendering `{rname}` ({args.n_worlds} worlds x 2 twins) ===", flush=True)
            for w in worlds:
                for twin in w["twins"]:
                    prep = prepare_rendered_prompt(
                        tok, twin[bkey], twin["question"], sep=sep, sys_p=SYS_PROSE, demos=DEMO_PROSE_STD
                    )
                    full_ids = torch.tensor([prep["ids"]], dtype=torch.long, device=dev)

                    # 1. Single untouched prefix forward pass -> reusable `past_doc` + ALL zero-text boundary signals!
                    TB_ST.reset()
                    past_doc, signals = compute_zero_text_boundary_signals(
                        model, full_ids, prep["doc_start"], prep["pre_cut"], hs_window=args.hs_window
                    )
                    all_segs = build_all_segmentations(
                        signals, prep["doc_start"], prep["pre_cut"], prep["memo_spans"],
                        page_size=64, min_gap=16, natural_z=0.5,
                        seed=args.seed + w["world_id"] * 17 + twin["twin_id"],
                    )

                    # 2. Dense full-doc baseline (reuses `past_doc` then crops back!)
                    pre_cut = prep["pre_cut"]
                    T = len(prep["ids"])
                    q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
                    out_dq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past_doc, position_ids=q_pos, use_cache=True)
                    txt_d, gen_d, fin_d = _decode_from_logits(
                        model, tok, eos_ids, out_dq.logits, out_dq.past_key_values, 26, next_pos=T
                    )
                    # Crop `past_doc` cleanly back to exact `pre_cut` after dense decode!
                    cur_cache_len = int(past_doc.layers[0].keys.shape[2])
                    if cur_cache_len > pre_cut:
                        past_doc.crop(-(cur_cache_len - pre_cut))
                    dense_res = {**parse_prose3_strict(txt_d, twin), "text": txt_d, "eos_hit": fin_d}

                    # 3. Evaluate boundary geometry AND Pure-Physics Wavefront Relay on EVERY segmentation!
                    seg_results: dict[str, Any] = {}
                    for sm in seg_methods:
                        spans = all_segs[sm]
                        bqual = evaluate_boundary_quality(spans, prep["memo_spans"], twin["hops"], tol=3)
                        # Test BOTH clean 0-pad (exact 3 segments) and 1-pad (for fixed grids that may split memos)
                        # Keep pad=0 primary so matched budget & boundary crispness are tested cleanly!
                        r_pad0 = run_clean_desk_wavefront_relay(
                            model, tok, prep, twin, spans, past_doc, q2_layers,
                            n_hops=3, neighbor_pad=0, wave_branch=1, max_new=26,
                        )
                        seg_results[sm] = {"boundary": bqual, "relay_pad0": r_pad0}
                        if sm in ("Seg_Fixed64", "Seg_FixedMatched", "Seg_Surprisal", "Seg_BornAdj", "Seg_HSDist", "Seg_HiddenHS"):
                            r_beam2 = run_clean_desk_wavefront_relay(
                                model, tok, prep, twin, spans, past_doc, q2_layers,
                                n_hops=3, neighbor_pad=0, wave_branch=2, max_new=26,
                            )
                            seg_results[sm]["relay_beam2"] = r_beam2

                    # 4. Matched-budget Variable-Length Yoked Random Control (yoked to Seg_HiddenHS beam2!)
                    hs_r = seg_results["Seg_HiddenHS"]["relay_beam2"]
                    yoked_res = run_yoked_random_clean_desk(
                        model, tok, prep, twin, all_segs["Seg_HiddenHS"],
                        target_n_segs=len(hs_r["kept_segments"]),
                        target_doc_toks=int(hs_r["retained_doc_tokens"]),
                        seed=args.seed + 9000 + w["world_id"] * 31 + twin["twin_id"],
                        max_new=26,
                    )

                    e2e_rows[rname].append(
                        {
                            "world_id": w["world_id"],
                            "twin_id": twin["twin_id"],
                            "dense": dense_res,
                            "yoked_random_hs": yoked_res,
                            "segmentations": seg_results,
                        }
                    )

            # Aggregate summary for this rendering
            rows = e2e_rows[rname]
            n = len(rows)
            rs: dict[str, Any] = {
                "n_instances": n,
                "dense_strict_pct": round(100.0 * sum(int(r["dense"]["strict_exact"]) for r in rows) / n, 2),
                "dense_relaxed_pct": round(100.0 * sum(int(r["dense"]["relaxed_code_ok"]) for r in rows) / n, 2),
                "yoked_random_strict_pct": round(100.0 * sum(int(r["yoked_random_hs"]["strict_exact"]) for r in rows) / n, 2),
                "segmentations": {},
            }
            for sm in seg_methods:
                bf1 = sum(r["segmentations"][sm]["boundary"]["boundary_f1_tol3"] for r in rows) / n
                intact = sum(r["segmentations"][sm]["boundary"]["all3_intact_exact"] for r in rows) / n
                intact90 = sum(r["segmentations"][sm]["boundary"]["all3_intact_90"] for r in rows) / n
                cov80 = sum(int(r["segmentations"][sm]["relay_pad0"]["all3_hops_covered_80"]) for r in rows) / n
                ex0 = sum(int(r["segmentations"][sm]["relay_pad0"]["strict_exact"]) for r in rows) / n
                rl0 = sum(int(r["segmentations"][sm]["relay_pad0"]["relaxed_code_ok"]) for r in rows) / n
                tok0 = sum(r["segmentations"][sm]["relay_pad0"]["retained_doc_tokens"] for r in rows) / n
                entry: dict[str, Any] = {
                    "boundary_f1_tol3": round(bf1, 4),
                    "all3_memos_intact_exact_pct": round(100.0 * intact, 2),
                    "all3_memos_intact_90_pct": round(100.0 * intact90, 2),
                    "relay_pad0_cov80_pct": round(100.0 * cov80, 2),
                    "relay_pad0_strict_pct": round(100.0 * ex0, 2),
                    "relay_pad0_relaxed_pct": round(100.0 * rl0, 2),
                    "relay_pad0_mean_doc_toks": round(tok0, 1),
                }
                if "relay_beam2" in rows[0]["segmentations"][sm]:
                    ex1 = sum(int(r["segmentations"][sm]["relay_beam2"]["strict_exact"]) for r in rows) / n
                    cov1 = sum(int(r["segmentations"][sm]["relay_beam2"]["all3_hops_covered_80"]) for r in rows) / n
                    tok1 = sum(r["segmentations"][sm]["relay_beam2"]["retained_doc_tokens"] for r in rows) / n
                    entry["relay_beam2_cov80_pct"] = round(100.0 * cov1, 2)
                    entry["relay_beam2_strict_pct"] = round(100.0 * ex1, 2)
                    entry["relay_beam2_mean_doc_toks"] = round(tok1, 1)
                rs["segmentations"][sm] = entry
            e2e_summary[rname] = rs
            print(json.dumps(rs, indent=2), flush=True)

    elapsed = round(time.perf_counter() - t_start, 2)
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "trackb_prose_relay_v1",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "n_worlds": args.n_worlds,
        "hs_window": args.hs_window,
        "elapsed_sec": elapsed,
        "vocab_disjointness": disj,
        "mech_summary": mech_summary,
        "e2e_summary": e2e_summary,
        "mech_rows": mech_rows,
        "e2e_rows": e2e_rows,
    }
    (out_dir / "trackb_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "trackb_summary.json").write_text(
        json.dumps(
            {
                "elapsed_sec": elapsed,
                "mech_summary": mech_summary,
                "e2e_summary": e2e_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Track B completed in {elapsed}s -> {out_dir / 'trackb_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
