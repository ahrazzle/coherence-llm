"""Upgraded Cross-Scale & Cross-Family Validation (v2):
  1. Task-Disjoint Auto-Anatomy Band Discovery (`discover_living_bands`):
     - Q2 (Structural Entity-Lock / Induction): interior `[max(1, L//12), (3*L)//5)`,
       16 distinct synthetic prose pairs (zero shared prefixes, zero eval overlap!),
       temporal-q75 sink subtraction + top-2 head aggregation + sharpness^4 margin,
       score-filtered (`>= 0.30 * max_score`, up to 4 sparse layers).
     - Q3 (Order-Balanced Semantic Disambiguation): `[L//2, L)`,
       3 order-balanced identical-entity synthetic pairs (direct + reversed + negation)
       scored by order-invariant `min(margin_fwd, margin_rev)_+` (cancels recency hacks!),
       score-filtered (`>= 0.20 * max_score`, up to 6 sparse layers).
  2. Per-Layer Temporal-Quantile (`q75`) Sink-Free `top2`-Head Wavefront Relay
     with STRICTLY unpadded `[s0:e0]` Wave-2/3 radar probes (zero neighbor leakage!).
  3. Clean-Desk-Only Geometric Seam Overlap (`±5` tokens applied ONLY during final
     clean-desk token assembly, matched 1-to-1 across `Relay_FixedMatched`,
     `Relay_HiddenHS`, and `Yoked_Random`).

Evaluates the exact same seed (`20261240`) and benchmarks as `run_scale_validation.py`
across the full 5-model scale & architecture ladder:
  - Qwen/Qwen2.5-0.5B-Instruct       (24L, GQA 14:2)
  - HuggingFaceTB/SmolLM2-1.7B-Instruct (24L, GQA 32:8)
  - Qwen/Qwen2.5-3B-Instruct         (36L, GQA 16:2)
  - Qwen/Qwen2.5-7B-Instruct         (28L, GQA 28:4)
  - allenai/OLMo-2-1124-7B-Instruct  (32L, MHA 32:32 + QK-Norm)
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from living_scale_validation_v1.run_scale_validation import (
    CAP_LOG_DEEP,
    DEMO_ARITH,
    DEMO_PROSE,
    EVICT_HARD,
    ST,
    SYS_ARITH,
    SYS_PROSE,
    _decode_str,
    _empty_dev_cache,
    _greedy_decode,
    _hs_dist_from_hidden,
    _load_native,
    _pick_nms,
    _sync_dev,
    attach_sdpa,
    build_arith_panel,
    build_headerfree_prose_worlds,
    build_retained_indices,
    delta_of_coupling,
    get_eos_ids,
    parse_arith_relaxed,
    parse_arith_strict,
    parse_prose3,
    phase1_scan,
    prepare_blocked,
    run_arith_item_5arms,
)

# 100% task-disjoint distinct synthetic nonsense pairs (zero shared prefixes, zero eval overlap)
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
    """Temporal-q75 background subtraction + top-2 head aggregation + Hill-gated sharpness^4 energy."""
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
def _capture_all_layers(
    model: nn.Module, ids: list[int], spans: list[tuple[int, int]], pre_cut: int, dev: torch.device
) -> dict[int, np.ndarray]:
    L = int(model.config.num_hidden_layers)
    nb = len(spans)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1
    ST.reset()
    ST.active = True
    ST.kv_pre_len = pre_cut
    ST.num_blocks = nb
    ST.tok_to_block = t2b
    ST.radar_q_offset = pre_cut
    ST.radar_layers = set(range(L))
    ST.bias_tensor = None
    model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    out = {
        l: np.nan_to_num(ST.radar_obs[l][0].cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        for l in range(L)
    }
    ST.reset()
    return out


@torch.no_grad()
def discover_living_bands(
    model: nn.Module,
    tok: Any,
    dev: torch.device,
    *,
    k_q2: int = 4,
    k_q3: int = 6,
    head_agg: str = "top2",
) -> dict[str, Any]:
    """100% task-disjoint geometric anatomy discovery (Q2 interior structural + Q3 order-balanced semantic)."""
    t0 = time.perf_counter()
    L = int(model.config.num_hidden_layers)

    # 1. Q2 Discovery: Interior structural entity-lock & raw-prose echo inside [max(1, L//12), 3*L//5)
    entries_q2 = [
        f"During the spring survey, curator {SYN_A[i]} cataloged relic {SYN_B[i]} inside vault wing {10 + i} for routine archival verification and safekeeping."
        for i in range(16)
    ]
    q2_probes = [
        (3, f"\nQuestion: Which relic was cataloged by curator {SYN_A[3]}?"),
        (11, f"\nQuestion: Which relic was cataloged by curator {SYN_A[11]}?"),
        (5, f"\nSummary note: Inspectors verified that relic {SYN_B[5]} remained sealed inside the annex during the afternoon check."),
        (13, f"\nSummary note: Inspectors verified that relic {SYN_B[13]} remained sealed inside the annex during the afternoon check."),
    ]
    q2_scores = np.zeros(L, dtype=np.float64)
    q2_hits = np.zeros(L, dtype=np.int32)
    for tgt, q_txt in q2_probes:
        prep = prepare_blocked(tok, entries_q2, q_txt, sys_p="Answer briefly.", demos=[], sep=" ")
        obs_all = _capture_all_layers(model, prep["ids"], prep["spans"], prep["pre_cut"], dev)
        for l in range(L):
            e = layer_sinkfree_energy(obs_all[l], head_agg=head_agg)
            tv = float(e[tgt])
            mo = float(np.delete(e, tgt).max()) if len(e) > 1 else 0.0
            nm = (tv - mo) / (max(tv, mo) + 1e-9)
            if nm > 0.0:
                q2_scores[l] += nm
                q2_hits[l] += 1

    lo_q2 = max(1, L // 12)
    hi_q2 = max(lo_q2 + k_q2, (3 * L) // 5)
    q2_cands = list(range(lo_q2, min(L, hi_q2)))
    q2_cands.sort(key=lambda l: (q2_hits[l], q2_scores[l]), reverse=True)
    mx2 = float(q2_scores[q2_cands[0]]) if q2_cands else 0.0
    q2_picked = [l for l in q2_cands[:k_q2] if q2_scores[l] >= 0.30 * mx2 and q2_scores[l] > 0.0]
    if len(q2_picked) < 2:
        q2_picked = q2_cands[:2]
    q2_layers = sorted(q2_picked)

    # 2. Q3 Discovery: Order-balanced identical-entity disambiguation inside [L//2, L)
    fillers = [
        f"Record {i+1}: unit {SYN_A[i]} has mode standard and index {700+i}."
        for i in range(6)
    ]
    e_former = "Record A: unit Zortak has mode former and index 319."
    e_current = "Record B: unit Zortak has mode current and index 842."
    b_fwd = fillers[:2] + [e_former] + fillers[2:4] + [e_current] + fillers[4:]
    b_rev = fillers[:2] + [e_current] + fillers[2:4] + [e_former] + fillers[4:]
    q3_pairs = [
        ((b_fwd, 5, 2, "\nQuestion: Give the index of unit Zortak with mode current."),
         (b_rev, 2, 5, "\nQuestion: Give the index of unit Zortak with mode current.")),
        ((b_fwd, 2, 5, "\nQuestion: Give the index of unit Zortak with mode former."),
         (b_rev, 5, 2, "\nQuestion: Give the index of unit Zortak with mode former.")),
        ((b_fwd, 5, 2, "\nQuestion: Give the index of unit Zortak, excluding the former one."),
         (b_rev, 2, 5, "\nQuestion: Give the index of unit Zortak, excluding the former one.")),
    ]
    q3_scores = np.zeros(L, dtype=np.float64)
    for p1, p2 in q3_pairs:
        mlist = []
        for blocks, tgt, lure, q_txt in (p1, p2):
            prep = prepare_blocked(tok, blocks, q_txt, sys_p="Answer with the index only.", demos=[], sep="\n")
            obs_all = _capture_all_layers(model, prep["ids"], prep["spans"], prep["pre_cut"], dev)
            mm = np.zeros(L, dtype=np.float64)
            for l in range(L):
                arr = obs_all[l]
                b = arr[:, 0, :].copy()
                last_diff = np.zeros_like(b)
                for u in range(1, arr.shape[1]):
                    m = arr[:, u, :]
                    last_diff = np.maximum(0.0, m - b)
                    b = 0.98 * b + 0.02 * m
                ev = last_diff.mean(axis=0)
                mm[l] = (ev[tgt] - ev[lure]) / (max(ev[tgt], ev[lure]) + 1e-6)
            mlist.append(mm)
        q3_scores += np.maximum(0.0, np.minimum(mlist[0], mlist[1]))

    q3_cands = list(range(L // 2, L))
    q3_cands.sort(key=lambda l: q3_scores[l], reverse=True)
    mx3 = float(q3_scores[q3_cands[0]]) if q3_cands else 0.0
    q3_picked = [l for l in q3_cands[:k_q3] if q3_scores[l] >= 0.20 * mx3 and q3_scores[l] > 0.0]
    if len(q3_picked) < 2:
        q3_picked = list(range(L // 2, (3 * L) // 4))
    q3_layers = sorted(q3_picked)

    return {
        "q2_layers": q2_layers,
        "q3_layers": q3_layers,
        "q2_hits": [int(q2_hits[l]) for l in q2_layers],
        "q2_scores": [round(float(q2_scores[l]), 3) for l in q2_layers],
        "q3_scores": [round(float(q3_scores[l]), 3) for l in q3_layers],
        "discover_sec": round(time.perf_counter() - t0, 2),
    }


def build_retained_indices_seam(
    spans: list[tuple[int, int]], doc_start: int, pre_cut: int, hot_set: set[int], seam_overlap: int = 0
) -> list[int]:
    """Clean-desk-only geometric seam overlap: keep `< doc_start` + `[s-seam, e+seam]` clamped to `[doc_start, pre_cut]`."""
    keep = [False] * pre_cut
    for t in range(min(doc_start, pre_cut)):
        keep[t] = True
    for bi in hot_set:
        s, e = spans[bi]
        lo = max(doc_start, s - seam_overlap)
        hi = min(pre_cut, e + seam_overlap)
        for t in range(lo, hi):
            keep[t] = True
    return [t for t in range(pre_cut) if keep[t]]


@torch.no_grad()
def _wavefront_step_sinkfree(
    model: nn.Module,
    past_doc: Any,
    probe_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    pre_cut: int,
    q2_layers: list[int],
    excluded: set[int],
    *,
    head_agg: str = "top2",
) -> list[int]:
    """Single vectorized sink-free temporal-q75 top2-head sharpness^4 wavefront step."""
    dev = probe_ids.device
    nb = len(spans)
    L_p = int(probe_ids.shape[1])
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1
    ST.reset()
    ST.active = True
    ST.kv_pre_len = pre_cut
    ST.num_blocks = nb
    ST.tok_to_block = t2b
    ST.radar_q_offset = 0
    ST.radar_layers = set(q2_layers)
    if excluded:
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for bi in excluded:
            s, e = spans[bi]
            bt[0, 0, 0, s:e] = EVICT_HARD
        ST.bias_tensor = bt
    else:
        ST.bias_tensor = None
    pos_ids = torch.arange(pre_cut, pre_cut + L_p, dtype=torch.long, device=dev).unsqueeze(0)
    model(input_ids=probe_ids, past_key_values=past_doc, position_ids=pos_ids, use_cache=True)
    total_e = np.zeros(nb, dtype=np.float64)
    for l in q2_layers:
        el = layer_sinkfree_energy(ST.radar_obs[l][0].cpu().numpy(), excluded=excluded, head_agg=head_agg)
        mx = float(el.max())
        if mx > 1e-12:
            total_e += el / mx
    ST.reset()
    past_doc.crop(-L_p)
    cands = [i for i in range(nb) if i not in excluded]
    cands.sort(key=lambda i: (total_e[i], -i), reverse=True)
    return cands[:2]


@torch.no_grad()
def run_model_v2(
    model_id: str,
    n_arith: int,
    n_prose: int,
    seed: int,
    device: str = "mps",
    local_override: str | None = None,
) -> dict[str, Any]:
    print(f"\n==================== V2 MODEL: {model_id} ({device}) ====================", flush=True)
    t0 = time.perf_counter()
    load_src = local_override if local_override else model_id
    tok = AutoTokenizer.from_pretrained(load_src, local_files_only=True)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(load_src, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(load_src, dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    eos_ids = get_eos_ids(model, tok)
    dev = next(model.parameters()).device

    arith_panel = build_arith_panel(seed, n_worlds=n_arith)
    arith_summary: dict[str, Any] = {}
    b0_exact = 0
    b0_total = 0

    with attach_sdpa(model):
        disc = discover_living_bands(model, tok, dev, k_q2=4, k_q3=6, head_agg="top2")
        q2_l = disc["q2_layers"]
        q3_l = disc["q3_layers"]
        print(
            f"  [DISCOVER {disc['discover_sec']}s] L={L}  Auto Q2={q2_l} (hits={disc['q2_hits']})  Auto Q3={q3_l}",
            flush=True,
        )

        # 1. Arithmetic F1 + F2 panel (exact same seed/worlds as Pillar 3!)
        for cname, items in arith_panel.items():
            arm_hits = {a: 0 for a in ("dense", "U", "S", "F", "C")}
            arm_rel = {a: 0 for a in ("dense", "U", "S", "F", "C")}
            route_hits = 0
            u_nz = 0
            for idx_i, it in enumerate(items):
                prep = prepare_blocked(tok, it["blocks"], it["question"], SYS_ARITH, DEMO_ARITH, sep="\n")
                out_5 = run_arith_item_5arms(model, tok, eos_ids, prep, q2_l, q3_l, max_new=44)
                for a in arm_hits:
                    arm_hits[a] += int(parse_arith_strict(out_5[a]["text"], it["spec"]))
                    arm_rel[a] += int(parse_arith_relaxed(out_5[a]["text"], it["spec"]))
                if out_5["U"]["top_qend"] == it["tgt"]:
                    route_hits += 1
                if out_5["U"].get("nz_updates", 0) > 0:
                    u_nz += 1
                if cname == "adv_negation_6" and idx_i < 8:
                    out_b0 = run_arith_item_5arms(model, tok, eos_ids, prep, q2_l, q3_l, max_new=44, force_slot=0)
                    b0_total += 1
                    b0_exact += int(out_b0["S"]["gen_ids"] == out_b0["F"]["gen_ids"])
            n = len(items)
            arith_summary[cname] = {
                "n_histories": n,
                "route_top1_pct": round(100.0 * route_hits / n, 2),
                "u_live_plasticity_pct": round(100.0 * u_nz / n, 2),
                "strict_pct": {a: round(100.0 * arm_hits[a] / n, 2) for a in arm_hits},
                "relaxed_pct": {a: round(100.0 * arm_rel[a] / n, 2) for a in arm_rel},
                "F_minus_S_pp": round(100.0 * (arm_hits["F"] - arm_hits["S"]) / n, 2),
                "C_minus_dense_pp": round(100.0 * (arm_hits["C"] - arm_hits["dense"]) / n, 2),
                "U_minus_dense_pp": round(100.0 * (arm_hits["U"] - arm_hits["dense"]) / n, 2),
            }
            print(
                f"  [ARITH {cname:16s}] dense={arith_summary[cname]['strict_pct']['dense']:5.1f}% "
                f"U={arith_summary[cname]['strict_pct']['U']:5.1f}% "
                f"S={arith_summary[cname]['strict_pct']['S']:5.1f}% "
                f"F={arith_summary[cname]['strict_pct']['F']:5.1f}% "
                f"C={arith_summary[cname]['strict_pct']['C']:5.1f}% "
                f"(route={arith_summary[cname]['route_top1_pct']:5.1f}%)",
                flush=True,
            )

        # 2. Upgraded 56-memo HeaderFree_Prose (~2,300 tokens): Sink-Free Auto-Q2 + Clean-Desk-Only Seam Overlap!
        prose_worlds = build_headerfree_prose_worlds(seed + 500, n_worlds=n_prose)
        p_keys = [
            "dense",
            "Relay_FixedMatched_s0", "Relay_FixedMatched_s5",
            "Relay_HiddenHS_s0", "Relay_HiddenHS_s5",
            "Relay_MemoOracle_s0",
            "Yoked_Random_s5",
        ]
        p_hits = {k: 0 for k in p_keys}
        p_cov = {k: 0 for k in p_keys if k != "dense"}
        t_dense_ms: list[float] = []
        t_relay_ms: list[float] = []

        for wi, w in enumerate(prose_worlds):
            prep = prepare_blocked(tok, w["blocks"], w["question"], SYS_PROSE, DEMO_PROSE, sep=" ")
            ids = prep["ids"]
            pre_cut = prep["pre_cut"]
            doc_start = prep["doc_start"]
            T = len(ids)
            full_ids = torch.tensor([ids], dtype=torch.long, device=dev)

            _sync_dev(device); td0 = time.perf_counter()
            ST.reset()
            out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True, output_hidden_states=True)
            past_doc = out_p.past_key_values
            H_mid = out_p.hidden_states[L // 2 + 1][0, doc_start:pre_cut, :]
            hs_curve = _hs_dist_from_hidden(H_mid, W=8)

            q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
            out_dq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past_doc, position_ids=q_pos, use_cache=True)
            gen_d, _ = _greedy_decode(model, eos_ids, out_dq.logits, out_dq.past_key_values, 28, next_pos=T)
            _sync_dev(device); td1 = time.perf_counter()
            t_dense_ms.append((td1 - td0) * 1000.0)
            cur_len = int(past_doc.layers[0].keys.shape[2])
            if cur_len > pre_cut:
                past_doc.crop(-(cur_len - pre_cut))
            p_hits["dense"] += int(parse_prose3(_decode_str(tok, eos_ids, gen_d), w))

            N_doc = pre_cut - doc_start
            thr = float(np.mean(hs_curve) + 0.5 * np.std(hs_curve))
            nat: list[int] = []
            for idx_p in np.argsort(-hs_curve, kind="mergesort"):
                ii = int(idx_p)
                if ii < 16 or ii > N_doc - 16 or hs_curve[ii] < thr:
                    continue
                if all(abs(ii - c) >= 16 for c in nat):
                    nat.append(ii)
            n_cuts = max(1, len(nat))
            step_m = N_doc / float(n_cuts + 1)
            f_cuts = [doc_start] + [doc_start + int(round((k + 1) * step_m)) for k in range(n_cuts)] + [pre_cut]
            fixed_matched = [(f_cuts[k], f_cuts[k + 1]) for k in range(len(f_cuts) - 1)]
            hidden_hs_segs = _pick_nms(hs_curve, doc_start, pre_cut, n_cuts=n_cuts, min_gap=16)

            for base_lbl, segs, seams in (
                ("Relay_FixedMatched", fixed_matched, (0, 5)),
                ("Relay_HiddenHS", hidden_hs_segs, (0, 5)),
                ("Relay_MemoOracle", prep["spans"], (0,)),
            ):
                _sync_dev(device); tr0 = time.perf_counter()
                cores: list[int] = []
                excl: set[int] = set()
                w1 = _wavefront_step_sinkfree(model, past_doc, full_ids[:, pre_cut:], segs, pre_cut, q2_l, excl)
                if w1:
                    cores.append(w1[0]); excl.add(w1[0])
                wave2: list[int] = []
                if cores:
                    s0, e0 = segs[cores[0]]  # STRICTLY unpadded probe!
                    w2 = _wavefront_step_sinkfree(model, past_doc, full_ids[:, s0:e0], segs, pre_cut, q2_l, excl)
                    for c2 in w2[:2]:
                        if c2 not in excl:
                            cores.append(c2); excl.add(c2); wave2.append(c2)
                for src2 in wave2:
                    s0, e0 = segs[src2]  # STRICTLY unpadded probe!
                    w3 = _wavefront_step_sinkfree(model, past_doc, full_ids[:, s0:e0], segs, pre_cut, q2_l, excl)
                    if w3 and w3[0] not in excl:
                        cores.append(w3[0]); excl.add(w3[0])
                _sync_dev(device); t_sel_end = time.perf_counter()

                for seam in seams:
                    lbl = f"{base_lbl}_s{seam}"
                    ts0 = time.perf_counter()
                    ret = build_retained_indices_seam(segs, doc_start, pre_cut, set(cores), seam_overlap=seam)
                    c_ids = torch.tensor([[ids[i] for i in ret] + ids[pre_cut:]], dtype=torch.long, device=dev)
                    out_c = model(input_ids=c_ids, use_cache=True)
                    gen_c, _ = _greedy_decode(model, eos_ids, out_c.logits, out_c.past_key_values, 28)
                    _sync_dev(device); ts1 = time.perf_counter()
                    if lbl == "Relay_HiddenHS_s5":
                        t_relay_ms.append(((t_sel_end - tr0) + (ts1 - ts0)) * 1000.0)
                    p_hits[lbl] += int(parse_prose3(_decode_str(tok, eos_ids, gen_c), w))
                    rset = set(ret)
                    cov_all = all(
                        sum(1 for t in range(prep["spans"][hi][0], prep["spans"][hi][1]) if t in rset)
                        / max(1, prep["spans"][hi][1] - prep["spans"][hi][0]) >= 0.80
                        for hi in w["hops"]
                    )
                    p_cov[lbl] += int(cov_all)
                    del out_c

            # Matched-budget Yoked Random (5 random HiddenHS segments WITH identical ±5 seam overlap!)
            rr = random.Random(seed + 777 + wi)
            rcores = set(rr.sample(range(len(hidden_hs_segs)), min(5, len(hidden_hs_segs))))
            rret = build_retained_indices_seam(hidden_hs_segs, doc_start, pre_cut, rcores, seam_overlap=5)
            out_r = model(input_ids=torch.tensor([[ids[i] for i in rret] + ids[pre_cut:]], dtype=torch.long, device=dev), use_cache=True)
            gen_r, _ = _greedy_decode(model, eos_ids, out_r.logits, out_r.past_key_values, 28)
            p_hits["Yoked_Random_s5"] += int(parse_prose3(_decode_str(tok, eos_ids, gen_r), w))
            rset = set(rret)
            p_cov["Yoked_Random_s5"] += int(all(
                sum(1 for t in range(prep["spans"][hi][0], prep["spans"][hi][1]) if t in rset)
                / max(1, prep["spans"][hi][1] - prep["spans"][hi][0]) >= 0.80
                for hi in w["hops"]
            ))
            del past_doc, out_p, out_dq, out_r

        prose_summary = {
            "n_worlds": n_prose,
            "strict_pct": {k: round(100.0 * v / n_prose, 2) for k, v in p_hits.items()},
            "all3_hop_cov80_pct": {k: round(100.0 * v / n_prose, 2) for k, v in p_cov.items()},
            "median_dense_ms": round(statistics.median(t_dense_ms), 2),
            "median_relay_s5_post_prefill_ms": round(statistics.median(t_relay_ms), 2),
        }
        print(f"  [PROSE v2 56-memo] {json.dumps(prose_summary)}", flush=True)

        # 3. Balanced B=1 GPU Latency on adv_negation_18 (6 histories)
        lat: dict[str, list[float]] = {"dense": [], "U": [], "C": []}
        for it in arith_panel["adv_negation_18"][:6]:
            prep = prepare_blocked(tok, it["blocks"], it["question"], SYS_ARITH, DEMO_ARITH, sep="\n")
            ids = prep["ids"]; spans = prep["spans"]; pre_cut = prep["pre_cut"]; T = len(ids); nb = len(spans)
            full_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
            for bi, (s, e) in enumerate(spans):
                t2b[0, s:e] = bi + 1

            _sync_dev(device); t_a = time.perf_counter()
            ST.reset(); out = model(input_ids=full_ids, use_cache=True)
            _greedy_decode(model, eos_ids, out.logits, out.past_key_values, 44)
            _sync_dev(device); lat["dense"].append((time.perf_counter() - t_a) * 1000.0)
            del out

            _sync_dev(device); t_a = time.perf_counter()
            ST.reset(); ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_q_offset = pre_cut; ST.radar_layers = set(q2_l) | set(q3_l)
            out1 = model(input_ids=full_ids, use_cache=True)
            robs = dict(ST.radar_obs); ST.reset()
            sc = phase1_scan(
                torch.stack([robs[l] for l in q2_l], dim=0).cpu().numpy(),
                torch.stack([robs[l] for l in q3_l], dim=0).cpu().numpy(),
            )
            tq = int(max(range(nb), key=lambda i: (sc["k_fused"][0][i], -i)))
            del out1
            ret = build_retained_indices(spans, pre_cut, {tq})
            out2 = model(input_ids=torch.tensor([[ids[i] for i in ret] + ids[pre_cut:]], dtype=torch.long, device=dev), use_cache=True)
            _greedy_decode(model, eos_ids, out2.logits, out2.past_key_values, 44)
            _sync_dev(device); lat["C"].append((time.perf_counter() - t_a) * 1000.0)
            del out2

            _sync_dev(device); t_a = time.perf_counter()
            ST.reset(); ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_q_offset = pre_cut; ST.radar_layers = set(q2_l) | set(q3_l)
            out1 = model(input_ids=full_ids, use_cache=True)
            past1 = out1.past_key_values; robs = dict(ST.radar_obs); ST.reset()
            sc = phase1_scan(
                torch.stack([robs[l] for l in q2_l], dim=0).cpu().numpy(),
                torch.stack([robs[l] for l in q3_l], dim=0).cpu().numpy(),
            )
            past1.crop(-(T - pre_cut))
            K_cur = list(sc["k_fused"][0])
            bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
            for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
                if dv != 0.0: bt[0, 0, 0, s:e] = dv
            ST.active = True; ST.kv_pre_len = pre_cut; ST.bias_tensor = bt
            q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
            ouq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past1, position_ids=q_pos, use_cache=True)
            _greedy_decode(model, eos_ids, ouq.logits, ouq.past_key_values, 44, next_pos=T, bias_t=bt, pre_cut=pre_cut)
            _sync_dev(device); lat["U"].append((time.perf_counter() - t_a) * 1000.0)
            del past1, out1, ouq

    lat_summary = {k: round(statistics.median(v), 2) for k, v in lat.items()}
    print(f"  [LATENCY adv18 median ms] {lat_summary}", flush=True)

    del model
    _empty_dev_cache(device)

    return {
        "model_id": model_id,
        "device": device,
        "num_layers": L,
        "discovery": disc,
        "native_cpp_kernel": _load_native() is not None,
        "b0_neg_control_S_eq_F": f"{b0_exact}/{b0_total}",
        "arith_summary": arith_summary,
        "prose_summary": prose_summary,
        "gpu_latency_adv18_median_ms": lat_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "allenai/OLMo-2-1124-7B-Instruct",
        ],
    )
    ap.add_argument("--n-arith", type=int, default=6)
    ap.add_argument("--n-prose", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261240)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--out", default="living_scale_validation_v1/evidence/scale_v2_auto_anatomy_sinkfree.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    local_05b = repo_root / ".local" / "donors" / "qwen"

    results = []
    for mid in args.models:
        ov = str(local_05b) if ("0.5B" in mid and local_05b.exists()) else None
        results.append(run_model_v2(mid, args.n_arith, args.n_prose, args.seed, device=args.device, local_override=ov))
        # Incremental checkpoint after every model so zero work is ever lost!
        out_p = repo_root / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "living_scale_validation_v2",
            "device": "Apple Silicon (mps)" if args.device == "mps" else args.device,
            "torch_version": torch.__version__,
            "seed": args.seed,
            "n_arith_worlds": args.n_arith,
            "n_prose_worlds": args.n_prose,
            "models": results,
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n[DONE] Scale v2 validation complete -> {repo_root / args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
