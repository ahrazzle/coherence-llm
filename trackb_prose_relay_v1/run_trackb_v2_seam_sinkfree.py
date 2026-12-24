"""Track B v2: Task-Disjoint Auto-Anatomy + Temporal-q75 Sink-Free Wavefront Relay
+ Clean-Desk-Only Geometric Seam Overlap (seam in {0, 5} tokens on final retention ONLY).

Strict experimental controls:
  - Wave-2 & Wave-3 radar probes stay STRICTLY inside unpadded `[s0:e0]` segments
    (preventing neighbor-memo leakage into wavefront routing!).
  - Clean-desk geometric seam overlap (`±seam` tokens around each retained segment, clamped to
    `[doc_start, pre_cut]` and deduplicated in original document order) is applied identically
    to `Seg_HiddenHS`, `Seg_HiddenAdj`, `Seg_HSDist`, `Seg_Surprisal`, `Seg_FixedMatched`, and
    matched-budget `Yoked_Random`.
  - Directly compares Old Fixed-Quartile EMA Relay vs New Auto-Anatomy Sink-Free Relay (`top2` heads)
    on the exact same `N = 24` counterfactual twin-instances (`seed = 20261231`) across
    `OrigDelim_Headers`, `SpaceJoin_Headers`, and `HeaderFree_Prose`.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trackb_prose_relay_v1.boundaries import (
    build_all_segmentations,
    compute_zero_text_boundary_signals,
    evaluate_boundary_quality,
)
from trackb_prose_relay_v1.mech_and_relay import (
    EVICT_HARD,
    TB_ST,
    _decode_from_logits,
    attach_trackb_sdpa,
    build_retained_indices,
    get_eos_ids,
    run_clean_desk_wavefront_relay,
)
from trackb_prose_relay_v1.worlds import (
    DEMO_PROSE_STD,
    SYS_PROSE,
    build_trackb_worlds,
    parse_prose3_strict,
    prepare_rendered_prompt,
)

# 100% task-disjoint synthetic nonsense words (zero shared prefixes, zero eval overlap)
SYN_A = [
    "Quorix", "Veltan", "Mordek", "Solvir", "Draxen", "Peltor", "Nivara", "Cestum",
    "Brolin", "Tarkis", "Fendel", "Grovik", "Haldor", "Jexima", "Korven", "Lustra",
]
SYN_B = [
    "Zyntha", "Obrex", "Plinor", "Raskel", "Tuvik", "Wexler", "Yorvan", "Kaldus",
    "Mirex", "Nolvik", "Sardex", "Vornak", "Bexil", "Crovat", "Drelin", "Fostik",
]


def _sharpness_np(vec: np.ndarray, pad: int = 0) -> float:
    n = len(vec)
    if n <= 1:
        return 0.0
    top = float(vec.max())
    if top <= 1e-12:
        return 0.0
    p_star = int(np.argmax(vec))
    if pad == 0:
        tmp = vec.copy()
        tmp[p_star] = -1.0
        second = float(tmp.max())
    else:
        mask = np.abs(np.arange(n) - p_star) > pad
        second = float(vec[mask].max()) if mask.any() else 0.0
    return max(0.0, min(1.0, (top - second) / (top + 1e-12)))


def layer_sinkfree_energy(
    obs_l: np.ndarray,
    excluded: set[int] | None = None,
    *,
    head_agg: str = "top2",
    pad: int = 0,
) -> np.ndarray:
    """Temporal-q75 background subtraction + sparse top-2 head aggregation + sharpness^4 energy."""
    obs_l = np.nan_to_num(obs_l, nan=0.0, posinf=0.0, neginf=0.0)
    H, Lp, nb = obs_l.shape
    excluded = excluded or set()
    if Lp >= 4:
        bg = np.percentile(obs_l, 75.0, axis=1, keepdims=True)
    else:
        bg = obs_l[:, :1, :]
    delta = np.maximum(0.0, obs_l - bg)
    if head_agg == "max":
        ev_u = delta.max(axis=0)
    elif head_agg == "top2":
        k = min(2, H)
        ev_u = np.partition(delta, H - k, axis=0)[H - k :].mean(axis=0)
    else:
        ev_u = delta.mean(axis=0)

    energy = np.zeros(nb, dtype=np.float64)
    avail = np.ones(nb, dtype=bool)
    for ex in excluded:
        if 0 <= ex < nb:
            avail[ex] = False
    if not avail.any():
        return energy

    for u in range(Lp):
        v = ev_u[u]
        mn = float(v[avail].min())
        c = np.where(avail, np.maximum(0.0, v - mn), 0.0)
        mc = float(c.max())
        if mc <= 1e-12:
            continue
        sh = _sharpness_np(c, pad=pad)
        g = sh ** 4
        eff = mc * g
        act = (eff * eff) / (eff * eff + 0.015 ** 2) if eff > 0.0 else 0.0
        if act > 0.0:
            energy += act * g * c
    return energy


@torch.no_grad()
def discover_q2_structural_layers(
    model, tok, dev: torch.device, *, k_q2: int = 4, head_agg: str = "top2"
) -> dict[str, Any]:
    """100% task-disjoint interior structural Q2 discovery inside [max(1, L//12) .. 3*L//5)."""
    t0 = time.perf_counter()
    L = int(model.config.num_hidden_layers)
    entries = [
        f"During the spring survey, curator {SYN_A[i]} cataloged relic {SYN_B[i]} inside vault wing {10 + i} for routine archival verification and safekeeping."
        for i in range(16)
    ]
    probes = [
        (3, f"\nQuestion: Which relic was cataloged by curator {SYN_A[3]}?"),
        (11, f"\nQuestion: Which relic was cataloged by curator {SYN_A[11]}?"),
        (5, f"\nSummary note: Inspectors verified that relic {SYN_B[5]} remained sealed inside the annex during the afternoon check."),
        (13, f"\nSummary note: Inspectors verified that relic {SYN_B[13]} remained sealed inside the annex during the afternoon check."),
    ]
    scores = np.zeros(L, dtype=np.float64)
    hits = np.zeros(L, dtype=np.int32)
    for tgt, q_txt in probes:
        prep = prepare_rendered_prompt(tok, entries, q_txt, sep=" ", sys_p="Answer briefly.", demos=[])
        spans = prep["memo_spans"]
        pre_cut = prep["pre_cut"]
        nb = len(spans)
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
        for bi, (s, e) in enumerate(spans):
            t2b[0, s:e] = bi + 1
        TB_ST.reset()
        TB_ST.active = True
        TB_ST.kv_pre_len = pre_cut
        TB_ST.num_blocks = nb
        TB_ST.tok_to_block = t2b
        TB_ST.radar_q_offset = pre_cut
        TB_ST.radar_layers = set(range(L))
        model(input_ids=torch.tensor([prep["ids"]], dtype=torch.long, device=dev), use_cache=False)
        for l in range(L):
            e = layer_sinkfree_energy(TB_ST.radar_obs[l][0].cpu().numpy(), head_agg=head_agg)
            tv = float(e[tgt])
            mo = float(np.delete(e, tgt).max()) if nb > 1 else 0.0
            nm = (tv - mo) / (max(tv, mo) + 1e-9)
            if nm > 0.0:
                scores[l] += nm
                hits[l] += 1
        TB_ST.reset()

    lo = max(1, L // 12)
    hi = max(lo + k_q2, (3 * L) // 5)
    cands = list(range(lo, min(L, hi)))
    cands.sort(key=lambda l: (hits[l], scores[l]), reverse=True)
    mx = float(scores[cands[0]]) if cands else 0.0
    picked = [l for l in cands[:k_q2] if scores[l] >= 0.30 * mx and scores[l] > 0.0]
    if len(picked) < 2:
        picked = cands[:2]
    picked = sorted(picked)
    return {
        "q2_layers": picked,
        "hits": [int(hits[l]) for l in picked],
        "scores": [round(float(scores[l]), 3) for l in picked],
        "discover_sec": round(time.perf_counter() - t0, 2),
    }


def build_retained_indices_with_seam(
    spans: list[tuple[int, int]],
    doc_start: int,
    pre_cut: int,
    keep_set: set[int],
    seam_overlap: int = 0,
) -> list[int]:
    """Keep all prefix tokens `< doc_start`, plus each kept segment expanded by `±seam_overlap`
    tokens clamped to `[doc_start, pre_cut]`, deduplicated in original document order!"""
    keep_mask = [False] * pre_cut
    for t in range(min(doc_start, pre_cut)):
        keep_mask[t] = True
    for bi in keep_set:
        s, e = spans[bi]
        lo = max(doc_start, s - seam_overlap)
        hi = min(pre_cut, e + seam_overlap)
        for t in range(lo, hi):
            keep_mask[t] = True
    return [t for t in range(pre_cut) if keep_mask[t]]


@torch.no_grad()
def select_wavefront_sinkfree(
    model,
    past_doc,
    prep: dict[str, Any],
    spans: list[tuple[int, int]],
    q2_layers: list[int],
    dev: torch.device,
    *,
    n_hops: int = 3,
    head_agg: str = "top2",
) -> list[int]:
    """Select `n_hops` segments via sink-free temporal-q75 top2-head Wavefront Relay.
    IMPORTANT: Wave-2/3 probes use STRICTLY unpadded `[s0:e0]` segments (zero seam leakage!)."""
    ids = prep["ids"]
    pre_cut = prep["pre_cut"]
    nb = len(spans)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    def _step(probe_list: list[int], excl: set[int]) -> int:
        Lp = len(probe_list)
        probe_t = torch.tensor([probe_list], dtype=torch.long, device=dev)
        TB_ST.reset()
        TB_ST.active = True
        TB_ST.kv_pre_len = pre_cut
        TB_ST.num_blocks = nb
        TB_ST.tok_to_block = t2b
        TB_ST.radar_q_offset = 0
        TB_ST.radar_layers = set(q2_layers)
        if excl:
            bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
            for bi in excl:
                s, e = spans[bi]
                bt[0, 0, 0, s:e] = EVICT_HARD
            TB_ST.bias_tensor = bt
        pos = torch.arange(pre_cut, pre_cut + Lp, dtype=torch.long, device=dev).unsqueeze(0)
        model(input_ids=probe_t, past_key_values=past_doc, position_ids=pos, use_cache=True)
        total_e = np.zeros(nb, dtype=np.float64)
        for l in q2_layers:
            el = layer_sinkfree_energy(TB_ST.radar_obs[l][0].cpu().numpy(), excluded=excl, head_agg=head_agg)
            mx = float(el.max())
            if mx > 1e-12:
                total_e += el / mx
        TB_ST.reset()
        past_doc.crop(-Lp)
        cands = [i for i in range(nb) if i not in excl]
        cands.sort(key=lambda i: (total_e[i], -i), reverse=True)
        return cands[0]

    sel: list[int] = []
    excl: set[int] = set()
    w1 = _step(ids[pre_cut:], excl)
    sel.append(w1)
    excl.add(w1)
    for _ in range(1, n_hops):
        if len(excl) >= nb:
            break
        s, e = spans[sel[-1]]  # STRICTLY unpadded segment probe!
        wn = _step(ids[s:e], excl)
        sel.append(wn)
        excl.add(wn)
    return sel


@torch.no_grad()
def solve_clean_desk(
    model,
    tok,
    eos_ids: set[int],
    prep: dict[str, Any],
    item: dict[str, Any],
    spans: list[tuple[int, int]],
    keep_set: set[int],
    dev: torch.device,
    *,
    seam_overlap: int = 0,
    max_new: int = 26,
) -> dict[str, Any]:
    ids = prep["ids"]
    doc_start = prep["doc_start"]
    pre_cut = prep["pre_cut"]
    ret_idxs = build_retained_indices_with_seam(spans, doc_start, pre_cut, keep_set, seam_overlap=seam_overlap)
    compact_ids = [ids[i] for i in ret_idxs] + ids[pre_cut:]
    c_t = torch.tensor([compact_ids], dtype=torch.long, device=dev)
    TB_ST.reset()
    out_c = model(input_ids=c_t, use_cache=True)
    txt, _, fin = _decode_from_logits(model, tok, eos_ids, out_c.logits, out_c.past_key_values, max_new)
    parsed = parse_prose3_strict(txt, item)
    ret_set = set(ret_idxs)
    hop_covs = [
        round(
            sum(1 for t in range(prep["memo_spans"][hi][0], prep["memo_spans"][hi][1]) if t in ret_set)
            / max(1, prep["memo_spans"][hi][1] - prep["memo_spans"][hi][0]),
            4,
        )
        for hi in item["hops"]
    ]
    return {
        **parsed,
        "text": txt,
        "eos_hit": fin,
        "kept_segments": sorted(keep_set),
        "retained_doc_tokens": len(ret_idxs) - doc_start,
        "hop_token_coverages": hop_covs,
        "all3_hops_covered_80": bool(all(c >= 0.80 for c in hop_covs)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=".local/donors/qwen")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--n-worlds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--hs-window", type=int, default=8)
    ap.add_argument("--out-file", default="trackb_prose_relay_v1/evidence_dev/trackb_v2_seam_sinkfree.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    mpath = Path(args.model_path)
    if not mpath.is_absolute():
        mpath = repo_root / mpath
    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=mpath.exists())
    model = AutoModelForCausalLM.from_pretrained(
        str(mpath), dtype=dtype_map[args.dtype], local_files_only=mpath.exists()
    ).to(dev)
    model.eval()
    eos_ids = get_eos_ids(model, tok)
    L = int(model.config.num_hidden_layers)
    old_q2 = list(range(L // 4, L // 2))

    worlds = build_trackb_worlds(tok, seed=args.seed, n_worlds=args.n_worlds)
    t_start = time.perf_counter()

    with attach_trackb_sdpa(model):
        disc = discover_q2_structural_layers(model, tok, dev, k_q2=4, head_agg="top2")
        auto_q2 = disc["q2_layers"]
        print(f"[DISCOVER] Qwen2.5-0.5B L={L}: old_q2={old_q2}  auto_q2={auto_q2} (hits={disc['hits']}, {disc['discover_sec']}s)", flush=True)

        renderings = [
            ("OrigDelim_Headers", "blocks_headers", "\n\n"),
            ("SpaceJoin_Headers", "blocks_headers", " "),
            ("HeaderFree_Prose", "blocks_headerfree", " "),
        ]
        seg_methods = [
            "Seg_FixedMatched",
            "Seg_Surprisal",
            "Seg_HiddenAdj",
            "Seg_HiddenHS",
            "Seg_HSDist",
            "Seg_MemoOracle",
        ]
        summary: dict[str, Any] = {}

        for rname, bkey, sep in renderings:
            print(f"\n=== Track B v2 `{rname}` ({args.n_worlds * 2} twin-instances) ===", flush=True)
            rows = []
            for w in worlds:
                for twin in w["twins"]:
                    prep = prepare_rendered_prompt(
                        tok, twin[bkey], twin["question"], sep=sep, sys_p=SYS_PROSE, demos=DEMO_PROSE_STD
                    )
                    full_ids = torch.tensor([prep["ids"]], dtype=torch.long, device=dev)
                    TB_ST.reset()
                    past_doc, signals = compute_zero_text_boundary_signals(
                        model, full_ids, prep["doc_start"], prep["pre_cut"], hs_window=args.hs_window
                    )
                    all_segs = build_all_segmentations(
                        signals, prep["doc_start"], prep["pre_cut"], prep["memo_spans"],
                        page_size=64, min_gap=16, natural_z=0.5,
                        seed=args.seed + w["world_id"] * 17 + twin["twin_id"],
                    )
                    seg_res: dict[str, Any] = {}
                    for sm in seg_methods:
                        spans = all_segs[sm]
                        bqual = evaluate_boundary_quality(spans, prep["memo_spans"], twin["hops"], tol=3)
                        # Baseline: Old quartile EMA relay (seam=0)
                        old_r = run_clean_desk_wavefront_relay(
                            model, tok, prep, twin, spans, past_doc, old_q2,
                            n_hops=3, neighbor_pad=0, wave_branch=1, max_new=26,
                        )
                        # Upgraded: Auto-anatomy sink-free wavefront relay (tight probe!) + clean-desk seam in {0, 5, 8}
                        sel_sf = select_wavefront_sinkfree(model, past_doc, prep, spans, auto_q2, dev, n_hops=3, head_agg="top2")
                        sf_s0 = solve_clean_desk(model, tok, eos_ids, prep, twin, spans, set(sel_sf), dev, seam_overlap=0)
                        sf_s5 = solve_clean_desk(model, tok, eos_ids, prep, twin, spans, set(sel_sf), dev, seam_overlap=5)
                        sf_s8 = solve_clean_desk(model, tok, eos_ids, prep, twin, spans, set(sel_sf), dev, seam_overlap=8)
                        seg_res[sm] = {
                            "boundary_f1_tol3": bqual["boundary_f1_tol3"],
                            "old_ema_s0": old_r,
                            "sf_auto_s0": sf_s0,
                            "sf_auto_s5": sf_s5,
                            "sf_auto_s8": sf_s8,
                        }
                    # Matched-budget Yoked Random controls (with seam=5 and seam=8 identically!)
                    hs_spans = all_segs["Seg_HiddenHS"]
                    rr = random.Random(args.seed + 9100 + w["world_id"] * 31 + twin["twin_id"])
                    rand_segs = set(rr.sample(range(len(hs_spans)), min(3, len(hs_spans))))
                    yoked_s5 = solve_clean_desk(model, tok, eos_ids, prep, twin, hs_spans, rand_segs, dev, seam_overlap=5)
                    yoked_s8 = solve_clean_desk(model, tok, eos_ids, prep, twin, hs_spans, rand_segs, dev, seam_overlap=8)
                    rows.append({"world_id": w["world_id"], "twin_id": twin["twin_id"], "segs": seg_res, "yoked_s5": yoked_s5, "yoked_s8": yoked_s8})
                    del past_doc

            n = len(rows)
            rs: dict[str, Any] = {
                "n_instances": n,
                "yoked_random_s5_strict_pct": round(100.0 * sum(int(r["yoked_s5"]["strict_exact"]) for r in rows) / n, 2),
                "yoked_random_s8_strict_pct": round(100.0 * sum(int(r["yoked_s8"]["strict_exact"]) for r in rows) / n, 2),
                "segmentations": {},
            }
            for sm in seg_methods:
                def _agg(key: str) -> dict[str, float]:
                    return {
                        "strict_pct": round(100.0 * sum(int(r["segs"][sm][key]["strict_exact"]) for r in rows) / n, 2),
                        "relaxed_pct": round(100.0 * sum(int(r["segs"][sm][key]["relaxed_code_ok"]) for r in rows) / n, 2),
                        "cov80_pct": round(100.0 * sum(int(r["segs"][sm][key]["all3_hops_covered_80"]) for r in rows) / n, 2),
                        "mean_doc_toks": round(sum(r["segs"][sm][key]["retained_doc_tokens"] for r in rows) / n, 1),
                    }
                rs["segmentations"][sm] = {
                    "boundary_f1_tol3": round(sum(r["segs"][sm]["boundary_f1_tol3"] for r in rows) / n, 4),
                    "old_ema_s0": _agg("old_ema_s0"),
                    "sf_auto_s0": _agg("sf_auto_s0"),
                    "sf_auto_s5": _agg("sf_auto_s5"),
                    "sf_auto_s8": _agg("sf_auto_s8"),
                }
            summary[rname] = rs
            print(json.dumps(rs, indent=2), flush=True)

    elapsed = round(time.perf_counter() - t_start, 2)
    out_path = repo_root / args.out_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "trackb_v2_seam_sinkfree",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "n_worlds": args.n_worlds,
        "n_instances": args.n_worlds * 2,
        "old_q2_layers": old_q2,
        "auto_q2_discovery": disc,
        "elapsed_sec": elapsed,
        "summary": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Track B v2 completed in {elapsed}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
