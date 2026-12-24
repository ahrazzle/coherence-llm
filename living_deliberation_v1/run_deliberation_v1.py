"""Path 2: Silent Inner-Layer Deliberation (Zero-Token Geometric Thinking Before Speaking).

Directly attacks the exact remaining single-pass reasoning walls observed in v2
(`adv_negation_18` at 16.7% on 7B models, `status_switch_18` at 0% on SmolLM2-1.7B,
plus a brand-new 36-revision stress test `adv_negation_36` / `status_switch_36`)
with ZERO neural networks, ZERO training, ZERO text/regex routing, and ZERO emitted
tokens during deliberation!

Compares 5 strictly matched arms on the exact same frozen models & discovered Q2/Q3 bands:
  1. `Dense`: Static full-prompt baseline (`dK/dt = 0`).
  2. `SinglePass_C`: Current v2 single-pass Auto-Anatomy Q2/Q3 -> Clean-Desk `C`.
  3. `Delib_IterPrune`: Silent coarse-to-fine iterative decontamination (halves candidate
     pool on clean re-prefills until Q3 coherence margin locks above `tau_halt` or |S|=1).
  4. `Delib_Bracket`: Silent Clean-Desk Geometric Tournament (partitions N competing blocks
     into clean mini-desks of size <= `bracket_size` so N-block interference never poisons
     inner Q3 layers; advances local winners silently until a single championship desk locks!).
     Also tests a `Random_Bracket` null control (advances random blocks per mini-desk).
  5. `Latent_MidLoop`: True continuous silent mid-layer hidden-state recurrence (cycles the
     residual stream silently through the discovered `[Q2..Q3]` block band `R=2` times with
     damped coupling before readout & Q3 scoring) to test honestly whether raw continuous
     mid-layer looping helps or hurts on frozen transformers vs clean-desk bracketing!

Also measures **certainty calibration (`AUROC` of final Q3 coherence margin predicting exact
correctness)** — the exact physical write-gate needed for Path 1 (Living Read/Write FoldCore)!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from living_scale_validation_v1.run_scale_validation import (
    DEMO_ARITH,
    EXTRA_BAD_TAGS,
    SCALE_NAMES,
    ST,
    SYS_ARITH,
    _decode_str,
    _empty_dev_cache,
    _eval_arith,
    _fmt_case,
    _greedy_decode,
    _sync_dev,
    attach_sdpa,
    build_arith_panel,
    build_retained_indices,
    get_eos_ids,
    margin_of,
    parse_arith_relaxed,
    parse_arith_strict,
    phase1_scan,
    prepare_blocked,
)
from living_scale_validation_v1.run_scale_validation_v2 import discover_living_bands

# Extra status tags for 36-block stress test (all distinct revision labels)
EXTRA_BAD_TAGS_36 = EXTRA_BAD_TAGS + [
    " (revoked)", " (suspended)", " (archived copy)", " (defunct)", " (nullified)",
    " (annulled)", " (inactive)", " (closed draft)", " (prior memo)", " (abandoned)",
    " (discontinued)", " (rescinded)", " (terminated)", " (invalid draft)", " (unapproved)",
    " (unverified)", " (paused)", " (stalled)",
]


def build_stress_36_panel(seed: int, n_worlds: int = 6) -> dict[str, list[dict[str, Any]]]:
    """36-block same-name revision trails (~2x harder than 18-block!) with disjoint tuples."""
    rng = random.Random(seed + 3600)
    conds: dict[str, list[dict[str, Any]]] = {"adv_negation_36": [], "status_switch_36": []}
    for wi in range(n_worlds):
        tname = SCALE_NAMES[(wi + 12) % len(SCALE_NAMES)]
        tuples: list[tuple[int, int, int, int]] = []
        used_ans: set[int] = set()
        while len(tuples) < 36:
            t = (rng.randint(20, 58), rng.randint(3, 21), rng.choice([2, 3, 4]), rng.randint(4, 28))
            a0 = _eval_arith(*t, 0)[2]
            a1 = _eval_arith(*t, 1)[2]
            if a0 < 40 or a1 < 40 or a0 == a1 or a0 in used_ans or a1 in used_ans or t in tuples:
                continue
            used_ans.add(a0)
            used_ans.add(a1)
            tuples.append(t)
        p36 = list(range(36))
        rng.shuffle(p36)
        for order in (0, 1):
            x0, a, k, b = tuples[0]
            s1, s2, s3 = _eval_arith(x0, a, k, b, order)
            spec0 = [x0, a, k, b, s1, s2, s3, order]
            raw = [(_fmt_case(tname, " (approved)", x0, a, k, b, order), "app", spec0)]
            for j in range(1, 36):
                dx, da, dk, db = tuples[j]
                ds1, ds2, ds3 = _eval_arith(dx, da, dk, db, order)
                tg = EXTRA_BAD_TAGS_36[j - 1]
                raw.append((
                    _fmt_case(tname, tg, dx, da, dk, db, order),
                    "can" if tg == " (cancelled)" else "d",
                    [dx, da, dk, db, ds1, ds2, ds3, order],
                ))
            sh = [raw[p] for p in p36]
            blks = [t for t, _, _ in sh]
            app_s = next(i for i, (_, r, _) in enumerate(sh) if r == "app")
            can_s = next(i for i, (_, r, _) in enumerate(sh) if r == "can")
            can_spec = sh[can_s][2]
            conds["adv_negation_36"].append({
                "world_id": wi, "order": order, "spec": spec0, "tgt": app_s,
                "blocks": blks, "question": f"\nCompute the valid Case {tname}, ignoring the cancelled one.",
            })
            conds["status_switch_36"].append({
                "world_id": wi, "order": order, "spec": can_spec, "tgt": can_s,
                "blocks": blks, "question": f"\nCompute the cancelled Case {tname}.",
            })
    return conds


def _extract_sub_prompt(
    prep: dict[str, Any], active_indices: list[int]
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Assemble exact compact token IDs & local block spans for a subset of `active_indices`
    in original document order (zero retokenization, zero text inspection!)."""
    ids = prep["ids"]
    spans = prep["spans"]
    doc_start = prep["doc_start"]
    pre_cut = prep["pre_cut"]

    out_ids: list[int] = list(ids[:doc_start])
    new_spans: list[tuple[int, int]] = []
    # Preserve inter-block separator (`\n`) if present immediately after each kept span
    for k, bi in enumerate(active_indices):
        s, e = spans[bi]
        # Grab trailing newline separator token(s) up to next block start (if any) for clean syntax
        next_s = spans[bi + 1][0] if bi + 1 < len(spans) else pre_cut
        sep_toks = ids[e:next_s] if k + 1 < len(active_indices) else []
        ns = len(out_ids)
        out_ids.extend(ids[s:e])
        ne = len(out_ids)
        new_spans.append((ns, ne))
        if sep_toks:
            out_ids.extend(sep_toks)
    new_pre_cut = len(out_ids)
    out_ids.extend(ids[pre_cut:])
    return out_ids, new_spans, new_pre_cut


@torch.no_grad()
def _score_clean_subdesk(
    model: nn.Module,
    ids: list[int],
    spans: list[tuple[int, int]],
    pre_cut: int,
    q2_l: list[int],
    q3_l: list[int],
    dev: torch.device,
) -> dict[str, Any]:
    """Run ONE silent Phase-1 radar pass (`Q_len == T`, zero generated tokens!) on a clean sub-desk.
    Returns `k_fused`, `ho3_norm`, `u2`, `w2`, `q3_margin`, `ranked` (descending indices)."""
    nb = len(spans)
    if nb <= 1:
        return {
            "k_fused": [100.0] * nb,
            "ho3_norm": [100.0] * nb,
            "u2": 1.0,
            "w2": 1.0,
            "margin": 1.0,
            "ranked": list(range(nb)),
        }
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1
    ST.reset()
    ST.active = True
    ST.kv_pre_len = pre_cut
    ST.num_blocks = nb
    ST.tok_to_block = t2b
    ST.radar_q_offset = pre_cut
    ST.radar_layers = set(q2_l) | set(q3_l)
    ST.bias_tensor = None
    full_t = torch.tensor([ids], dtype=torch.long, device=dev)
    model(input_ids=full_t, use_cache=False)
    obs_q2 = torch.stack([ST.radar_obs[l] for l in q2_l], dim=0).cpu().numpy()
    obs_q3 = torch.stack([ST.radar_obs[l] for l in q3_l], dim=0).cpu().numpy()
    ST.reset()
    sc = phase1_scan(obs_q2, obs_q3)
    kf = list(sc["k_fused"][0])
    ranked = sorted(range(nb), key=lambda i: (kf[i], -i), reverse=True)
    # Physical coherence margin between #1 and #2 on the clean desk
    vals_sorted = sorted(kf, reverse=True)
    m_kf = (vals_sorted[0] - vals_sorted[1]) / (vals_sorted[0] + 1e-6) if vals_sorted[0] > 0.05 else 0.0
    return {
        "k_fused": kf,
        "u2": float(sc["u2"][0]),
        "w2": float(sc["w2"][0]),
        "margin": float(max(0.0, min(1.0, m_kf))),
        "ranked": ranked,
    }


@torch.no_grad()
def _solve_selected_clean_desk(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    prep: dict[str, Any],
    selected_idx: int,
    dev: torch.device,
    max_new: int = 44,
) -> str:
    """Final clean-desk decode on the single settled winner `selected_idx`."""
    ret = build_retained_indices(prep["spans"], prep["pre_cut"], {selected_idx})
    c_ids = torch.tensor([[prep["ids"][i] for i in ret] + prep["ids"][prep["pre_cut"] :]], dtype=torch.long, device=dev)
    ST.reset()
    out = model(input_ids=c_ids, use_cache=True)
    gen, _ = _greedy_decode(model, eos_ids, out.logits, out.past_key_values, max_new)
    return _decode_str(tok, eos_ids, gen)


@torch.no_grad()
def deliberate_iterative_prune(
    model: nn.Module,
    prep: dict[str, Any],
    q2_l: list[int],
    q3_l: list[int],
    dev: torch.device,
    *,
    tau_halt: float = 0.55,
    max_rounds: int = 5,
) -> dict[str, Any]:
    """Silent coarse-to-fine iterative decontamination: starts with all blocks, sheds bottom half
    each round on clean re-prefills, halts immediately once coherence margin >= `tau_halt`."""
    active = list(range(len(prep["spans"])))
    rounds = 0
    passes = 0
    last_margin = 0.0
    history: list[dict[str, Any]] = []

    while len(active) > 1 and rounds < max_rounds:
        rounds += 1
        sub_ids, sub_spans, sub_pre = _extract_sub_prompt(prep, active)
        sc = _score_clean_subdesk(model, sub_ids, sub_spans, sub_pre, q2_l, q3_l, dev)
        passes += 1
        last_margin = sc["margin"]
        ranked_global = [active[i] for i in sc["ranked"]]
        history.append({"round": rounds, "n_active": len(active), "top1": ranked_global[0], "margin": round(last_margin, 4)})
        if last_margin >= tau_halt or len(active) <= 2:
            active = [ranked_global[0]]
            break
        # Shed bottom half cleanly while preserving original document order!
        keep_n = max(2, math.ceil(len(active) / 2))
        kept = set(ranked_global[:keep_n])
        active = [idx for idx in active if idx in kept]

    return {
        "winner": active[0],
        "final_margin": round(last_margin, 4),
        "rounds": rounds,
        "silent_passes": passes,
        "history": history,
    }


@torch.no_grad()
def deliberate_clean_desk_bracket(
    model: nn.Module,
    prep: dict[str, Any],
    q2_l: list[int],
    q3_l: list[int],
    dev: torch.device,
    *,
    bracket_size: int = 4,
    advance_k: int = 1,
    tau_halt: float = 0.55,
    random_null_seed: int | None = None,
) -> dict[str, Any]:
    """Silent Clean-Desk Geometric Tournament (Zero emitted tokens during deliberation!).

    Partitions N competing blocks into clean mini-desks of size <= `bracket_size` so N-block
    interference never contaminates inner Q3 layers. Each mini-desk advances its top-`advance_k`
    pure-geometry winner(s) silently into the next round until a single championship desk locks!
    If `random_null_seed` is provided, advances random blocks per mini-desk as a matched control.
    """
    active = list(range(len(prep["spans"])))
    rr = random.Random(random_null_seed) if random_null_seed is not None else None
    rounds = 0
    passes = 0
    last_margin = 0.0
    history: list[dict[str, Any]] = []

    while len(active) > 1:
        rounds += 1
        if len(active) <= bracket_size + 2:
            # Championship clean desk!
            if rr is not None:
                winner = rr.choice(active)
                last_margin = 0.0
                passes += 1
            else:
                sub_ids, sub_spans, sub_pre = _extract_sub_prompt(prep, active)
                sc = _score_clean_subdesk(model, sub_ids, sub_spans, sub_pre, q2_l, q3_l, dev)
                passes += 1
                winner = active[sc["ranked"][0]]
                last_margin = sc["margin"]
            history.append({"round": rounds, "n_groups": 1, "n_active": len(active), "top1": winner, "margin": round(last_margin, 4)})
            active = [winner]
            break

        # Partition cleanly into roughly balanced mini-desks of size <= `bracket_size`
        n_groups = math.ceil(len(active) / bracket_size)
        groups: list[list[int]] = [[] for _ in range(n_groups)]
        # Strided grouping spreads neighboring positions evenly across brackets (kills positional clustering!)
        for idx_pos, blk_id in enumerate(active):
            groups[idx_pos % n_groups].append(blk_id)

        next_active: list[int] = []
        round_margins: list[float] = []
        for grp in groups:
            if len(grp) <= advance_k:
                next_active.extend(grp)
                continue
            if rr is not None:
                picks = rr.sample(grp, advance_k)
                next_active.extend(picks)
                passes += 1
            else:
                sub_ids, sub_spans, sub_pre = _extract_sub_prompt(prep, grp)
                sc = _score_clean_subdesk(model, sub_ids, sub_spans, sub_pre, q2_l, q3_l, dev)
                passes += 1
                round_margins.append(sc["margin"])
                # Adaptive advancement: if a mini-desk is genuinely uncertain (margin < 0.25)
                # and advance_k == 1, let the top-2 rivals BOTH advance to face off cleanly!
                k_here = 2 if (advance_k == 1 and sc["margin"] < 0.25 and len(grp) >= 3) else advance_k
                for r_idx in sc["ranked"][:k_here]:
                    next_active.append(grp[r_idx])

        # Preserve original document order & deduplicate
        keep_set = set(next_active)
        new_active = [idx for idx in active if idx in keep_set]
        # Safety guard to guarantee strict shrinkage every round
        if len(new_active) >= len(active):
            new_active = next_active[: max(1, len(active) // 2)]
        active = sorted(new_active)
        last_margin = float(np.mean(round_margins)) if round_margins else 0.0
        history.append({"round": rounds, "n_groups": n_groups, "survivors": len(active), "mean_margin": round(last_margin, 4)})
        if rounds >= 6:
            break

    return {
        "winner": active[0],
        "final_margin": round(last_margin, 4),
        "rounds": rounds,
        "silent_passes": passes,
        "history": history,
    }


@torch.no_grad()
def run_latent_mid_layer_loop(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    prep: dict[str, Any],
    q2_l: list[int],
    q3_l: list[int],
    dev: torch.device,
    *,
    n_loops: int = 2,
    alpha: float = 0.25,
    max_new: int = 44,
) -> dict[str, Any]:
    """Arm 5 (Mechanistic Control): True Continuous Silent Mid-Layer Hidden-State Recurrence.

    During the full-prompt prefill, runs the backbone layers `0 .. l_hi`, then silently cycles
    the residual stream `n_loops` extra times through the discovered `[l_lo .. l_hi]` reasoning
    band with damped coupling `h <- (1 - alpha) * h_saved + alpha * h_cycled` (preserving exact
    RMS residual norm so frozen LayerNorms don't explode!), capturing the looped `Q3` radar on
    the final silent loop to pick the block, then solving cleanly!
    """
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if layers is None or not hasattr(backbone, "embed_tokens") or not hasattr(backbone, "rotary_emb"):
        return {"supported": False, "winner": 0, "final_margin": 0.0, "text": ""}

    ids = prep["ids"]
    spans = prep["spans"]
    pre_cut = prep["pre_cut"]
    nb = len(spans)
    L = len(layers)
    l_lo = min(q2_l)
    l_hi = max(q3_l)

    full_t = torch.tensor([ids], dtype=torch.long, device=dev)
    T = full_t.shape[1]
    pos_ids = torch.arange(T, dtype=torch.long, device=dev).unsqueeze(0)

    h = backbone.embed_tokens(full_t)
    pos_emb = backbone.rotary_emb(h, pos_ids)
    # Causal 4D mask for explicit layer calls
    causal = torch.triu(
        torch.full((1, 1, T, T), float("-inf"), dtype=h.dtype, device=dev), diagonal=1
    )

    def _call_layer(layer_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        out = layer_mod(
            x,
            attention_mask=causal,
            position_ids=pos_ids,
            position_embeddings=pos_emb,
            use_cache=False,
        )
        return out[0] if isinstance(out, tuple) else out

    # Pass 0..l_lo-1
    ST.reset()
    for li in range(l_lo):
        h = _call_layer(layers[li], h)
    h_entry = h

    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    # Silent continuous recurrence across [l_lo .. l_hi] (`n_loops` cycles!)
    obs_q2_last: dict[int, torch.Tensor] = {}
    obs_q3_last: dict[int, torch.Tensor] = {}
    for cyc in range(n_loops):
        is_last = cyc == (n_loops - 1)
        if is_last:
            ST.reset()
            ST.active = True
            ST.kv_pre_len = pre_cut
            ST.num_blocks = nb
            ST.tok_to_block = t2b
            ST.radar_q_offset = pre_cut
            ST.radar_layers = set(q2_l) | set(q3_l)
            ST.bias_tensor = None
        else:
            ST.reset()

        h_cur = h_entry if cyc == 0 else ((1.0 - alpha) * h_entry + alpha * h_loop_out)
        # Preserve exact per-token RMS norm of h_entry so downstream frozen layers stay on manifold
        if cyc > 0:
            rms_ref = h_entry.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            rms_cur = h_cur.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            h_cur = (h_cur.float() * (rms_ref / rms_cur)).to(h_entry.dtype)

        for li in range(l_lo, l_hi + 1):
            h_cur = _call_layer(layers[li], h_cur)
        h_loop_out = h_cur
        if is_last:
            for l in q2_l:
                obs_q2_last[l] = ST.radar_obs[l]
            for l in q3_l:
                obs_q3_last[l] = ST.radar_obs[l]
            ST.reset()

    obs_q2 = torch.stack([obs_q2_last[l] for l in q2_l], dim=0).cpu().numpy()
    obs_q3 = torch.stack([obs_q3_last[l] for l in q3_l], dim=0).cpu().numpy()
    sc = phase1_scan(obs_q2, obs_q3)
    kf = list(sc["k_fused"][0])
    ranked = sorted(range(nb), key=lambda i: (kf[i], -i), reverse=True)
    vals = sorted(kf, reverse=True)
    m_kf = (vals[0] - vals[1]) / (vals[0] + 1e-6) if vals[0] > 0.05 else 0.0
    winner = ranked[0]
    txt = _solve_selected_clean_desk(model, tok, eos_ids, prep, winner, dev, max_new=max_new)
    return {
        "supported": True,
        "winner": winner,
        "final_margin": round(float(max(0.0, min(1.0, m_kf))), 4),
        "text": txt,
    }


def _auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 4)


@torch.no_grad()
def run_deliberation_model(
    model_id: str,
    n_worlds: int,
    seed: int,
    device: str,
    *,
    include_36: bool = True,
    local_override: str | None = None,
) -> dict[str, Any]:
    print(f"\n==================== PATH 2 DELIBERATION: {model_id} ====================", flush=True)
    t0 = time.perf_counter()
    load_src = local_override if local_override else model_id
    tok = AutoTokenizer.from_pretrained(load_src, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        load_src, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    eos_ids = get_eos_ids(model, tok)
    dev = next(model.parameters()).device

    panel18 = build_arith_panel(seed, n_worlds=n_worlds)
    cond_items: dict[str, list[dict[str, Any]]] = {
        "adv_negation_18": panel18["adv_negation_18"],
        "status_switch_18": panel18["status_switch_18"],
    }
    if include_36:
        panel36 = build_stress_36_panel(seed, n_worlds=n_worlds)
        cond_items["adv_negation_36"] = panel36["adv_negation_36"]
        cond_items["status_switch_36"] = panel36["status_switch_36"]

    summary: dict[str, Any] = {}
    all_bracket_margins: list[float] = []
    all_bracket_correct: list[int] = []

    with attach_sdpa(model):
        disc = discover_living_bands(model, tok, dev, k_q2=4, k_q3=6, head_agg="top2")
        q2_l = disc["q2_layers"]
        q3_l = disc["q3_layers"]
        print(f"  [DISCOVER {disc['discover_sec']}s] L={L} Auto Q2={q2_l} Auto Q3={q3_l}", flush=True)

        for cname, items in cond_items.items():
            arm_names = ("Dense", "SinglePass_C", "Delib_IterPrune", "Delib_Bracket", "Random_Bracket", "Latent_MidLoop")
            exact = {a: 0 for a in arm_names}
            route = {a: 0 for a in arm_names if a != "Dense"}
            times_ms = {a: [] for a in arm_names}
            passes_acc = {"Delib_IterPrune": [], "Delib_Bracket": []}
            margins_c: list[float] = []
            labels_c: list[int] = []

            for idx_i, it in enumerate(items):
                prep = prepare_blocked(tok, it["blocks"], it["question"], SYS_ARITH, DEMO_ARITH, sep="\n")
                tgt = it["tgt"]

                # 1. Dense
                _sync_dev(device); ta = time.perf_counter()
                ST.reset()
                out_d = model(input_ids=torch.tensor([prep["ids"]], dtype=torch.long, device=dev), use_cache=True)
                gen_d, _ = _greedy_decode(model, eos_ids, out_d.logits, out_d.past_key_values, 44)
                _sync_dev(device); times_ms["Dense"].append((time.perf_counter() - ta) * 1000.0)
                exact["Dense"] += int(parse_arith_strict(_decode_str(tok, eos_ids, gen_d), it["spec"]))
                del out_d

                # 2. SinglePass_C
                _sync_dev(device); ta = time.perf_counter()
                sc1 = _score_clean_subdesk(model, prep["ids"], prep["spans"], prep["pre_cut"], q2_l, q3_l, dev)
                w1 = sc1["ranked"][0]
                t1 = _solve_selected_clean_desk(model, tok, eos_ids, prep, w1, dev)
                _sync_dev(device); times_ms["SinglePass_C"].append((time.perf_counter() - ta) * 1000.0)
                route["SinglePass_C"] += int(w1 == tgt)
                exact["SinglePass_C"] += int(parse_arith_strict(t1, it["spec"]))

                # 3. Delib_IterPrune (Silent Coarse-to-Fine Iterative Decontamination)
                _sync_dev(device); ta = time.perf_counter()
                r_ip = deliberate_iterative_prune(model, prep, q2_l, q3_l, dev, tau_halt=0.55)
                t_ip = _solve_selected_clean_desk(model, tok, eos_ids, prep, r_ip["winner"], dev)
                _sync_dev(device); times_ms["Delib_IterPrune"].append((time.perf_counter() - ta) * 1000.0)
                route["Delib_IterPrune"] += int(r_ip["winner"] == tgt)
                exact["Delib_IterPrune"] += int(parse_arith_strict(t_ip, it["spec"]))
                passes_acc["Delib_IterPrune"].append(r_ip["silent_passes"])

                # 4. Delib_Bracket (Silent Clean-Desk Geometric Tournament)
                _sync_dev(device); ta = time.perf_counter()
                r_br = deliberate_clean_desk_bracket(model, prep, q2_l, q3_l, dev, bracket_size=4, advance_k=1)
                t_br = _solve_selected_clean_desk(model, tok, eos_ids, prep, r_br["winner"], dev)
                _sync_dev(device); times_ms["Delib_Bracket"].append((time.perf_counter() - ta) * 1000.0)
                ok_br = int(parse_arith_strict(t_br, it["spec"]))
                route["Delib_Bracket"] += int(r_br["winner"] == tgt)
                exact["Delib_Bracket"] += ok_br
                passes_acc["Delib_Bracket"].append(r_br["silent_passes"])
                margins_c.append(r_br["final_margin"])
                labels_c.append(ok_br)
                all_bracket_margins.append(r_br["final_margin"])
                all_bracket_correct.append(ok_br)

                # 5. Random_Bracket (matched null control)
                _sync_dev(device); ta = time.perf_counter()
                r_rn = deliberate_clean_desk_bracket(
                    model, prep, q2_l, q3_l, dev, bracket_size=4, advance_k=1,
                    random_null_seed=seed + 5000 + idx_i,
                )
                t_rn = _solve_selected_clean_desk(model, tok, eos_ids, prep, r_rn["winner"], dev)
                _sync_dev(device); times_ms["Random_Bracket"].append((time.perf_counter() - ta) * 1000.0)
                route["Random_Bracket"] += int(r_rn["winner"] == tgt)
                exact["Random_Bracket"] += int(parse_arith_strict(t_rn, it["spec"]))

                # 6. Latent_MidLoop (True continuous mid-layer hidden-state recurrence control!)
                _sync_dev(device); ta = time.perf_counter()
                r_ml = run_latent_mid_layer_loop(model, tok, eos_ids, prep, q2_l, q3_l, dev, n_loops=2, alpha=0.25)
                _sync_dev(device); times_ms["Latent_MidLoop"].append((time.perf_counter() - ta) * 1000.0)
                route["Latent_MidLoop"] += int(r_ml["winner"] == tgt)
                exact["Latent_MidLoop"] += int(parse_arith_strict(r_ml["text"], it["spec"]))

            n = len(items)
            summary[cname] = {
                "n_histories": n,
                "strict_pct": {a: round(100.0 * exact[a] / n, 2) for a in arm_names},
                "route_pct": {a: round(100.0 * route[a] / n, 2) for a in route},
                "median_ms": {a: round(statistics.median(times_ms[a]), 1) for a in arm_names},
                "mean_silent_passes": {k: round(float(np.mean(v)), 2) for k, v in passes_acc.items()},
                "bracket_certainty_auroc": _auroc(margins_c, labels_c),
            }
            sp = summary[cname]["strict_pct"]
            rt = summary[cname]["route_pct"]
            print(
                f"  [{cname:16s}] Dense={sp['Dense']:5.1f}%  1Pass={sp['SinglePass_C']:5.1f}%  "
                f"IterPrune={sp['Delib_IterPrune']:5.1f}%  Bracket={sp['Delib_Bracket']:5.1f}% (rt={rt['Delib_Bracket']:5.1f}%)  "
                f"RandBr={sp['Random_Bracket']:5.1f}%  MidLoop={sp['Latent_MidLoop']:5.1f}%  "
                f"AUROC={summary[cname]['bracket_certainty_auroc']}",
                flush=True,
            )

    del model
    _empty_dev_cache(device)

    return {
        "model_id": model_id,
        "num_layers": L,
        "discovery": disc,
        "overall_bracket_certainty_auroc": _auroc(all_bracket_margins, all_bracket_correct),
        "conditions": summary,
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
    ap.add_argument("--n-worlds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261240)
    ap.add_argument("--no-36", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="living_deliberation_v1/evidence/deliberation_v1_results.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    local_05b = repo_root / ".local" / "donors" / "qwen"
    results = []
    for mid in args.models:
        ov = str(local_05b) if ("0.5B" in mid and local_05b.exists()) else None
        results.append(
            run_deliberation_model(
                mid, args.n_worlds, args.seed, args.device,
                include_36=(not args.no_36), local_override=ov,
            )
        )
        out_p = repo_root / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "schema_version": "living_deliberation_v1",
                    "device": "Apple Silicon (mps)" if args.device == "mps" else args.device,
                    "torch_version": torch.__version__,
                    "seed": args.seed,
                    "n_worlds": args.n_worlds,
                    "models": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"\n[DONE] Path 2 deliberation suite saved -> {repo_root / args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
