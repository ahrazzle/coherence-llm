"""Path 2 (v2): Mirror-Symmetric Silent Clean-Desk Deliberation (Zero-Token Geometric Thinking).

Core Physical Discovery from Pilot (`delib_pilot_05_3b` + `Q3` rank inspection):
  1. Single-pass `Q3` fails on 18- and 36-revision trails due to TWO geometric artifacts:
     - **Attention-sink primacy/recency bias** (`block 0` steals #1 on `4/4` `Qwen2.5-7B`
       `adv_negation_18` trails even when the true target is #2!).
     - **Lexical Q2 false-unicity hijack** (on `"ignoring the cancelled one"`, `Q2` fires on
       the negated word `"cancelled"` inside small brackets and overrides `Q3`).
  2. **Pure-Physics Cure — Mirror-Symmetric Clean-Desk Tournament (`Delib_MirrorBracket`):**
     - Partition `N` competing blocks into clean mini-desks of size `<= 4` (zero `N`-block
       interference contaminating `Q3` layers!).
     - Score each mini-desk in pure semantic `Q3` (`h3_raw` at the pre-generation query token)
       under BOTH forward order `[b_1..b_m]` and reversed mirror order `[b_m..b_1]`, combining
       via the **order-invariant geometric mean** `sqrt(h3_fwd(b) * h3_rev(b))`.
     - Any primacy sink (slot 0) or recency sink (last slot) flips to the opposite end under
       reversal and collapses; only the true order-invariant semantic winner stays bright in
       BOTH orientations!
     - Advance winners silently (`0` emitted tokens during deliberation!) to a final
       mirror-symmetric championship desk, compute its physical **coherence certainty margin**
       (the write-gate for Path 1 Living Read/Write FoldCore!), and solve cleanly on the single
       decontaminated winner!

Benchmarks 5 strictly matched arms across ALL 5 cached local models (`0.5B -> 1.7B -> 3B -> 7B Qwen -> 7B OLMo-2`)
on `adv_negation_18`, `status_switch_18`, `adv_negation_36`, and `status_switch_36`:
  1. `Dense` (static `dK/dt = 0`)
  2. `SinglePass_C` (v2 Auto-Anatomy single-pass `k_fused`)
  3. `SinglePass_MirrorQ3` (full-prompt mirror-symmetric `Q3` ablation — separates mirror symmetry from bracketing!)
  4. `Delib_MirrorBracket` (full Mirror-Symmetric Clean-Desk Tournament!)
  5. `Random_Bracket` (matched null control)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
    DEMO_ARITH,
    ST,
    SYS_ARITH,
    _decode_str,
    _empty_dev_cache,
    _greedy_decode,
    _sync_dev,
    attach_sdpa,
    build_arith_panel,
    build_retained_indices,
    get_eos_ids,
    parse_arith_strict,
    phase1_scan,
    prepare_blocked,
)
from living_scale_validation_v1.run_scale_validation_v2 import discover_living_bands
from living_deliberation_v1.run_deliberation_v1 import (
    _auroc,
    _extract_sub_prompt,
    _solve_selected_clean_desk,
    build_stress_36_panel,
)


@torch.no_grad()
def _q3_raw_scores(
    model: nn.Module,
    ids: list[int],
    spans: list[tuple[int, int]],
    pre_cut: int,
    q3_l: list[int],
    dev: torch.device,
) -> np.ndarray:
    """Single silent forward pass (`use_cache=False`, 0 generated tokens) returning final-token
    raw attention probability per block averaged across discovered `Q3` layers and heads."""
    nb = len(spans)
    if nb <= 1:
        return np.ones(max(nb, 1), dtype=np.float64)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1
    ST.reset()
    ST.active = True
    ST.kv_pre_len = pre_cut
    ST.num_blocks = nb
    ST.tok_to_block = t2b
    ST.radar_q_offset = len(ids) - 1  # ONLY the final pre-generation query token! Ultra-fast O(1) Q_len!
    ST.radar_layers = set(q3_l)
    ST.bias_tensor = None
    model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    arr = torch.stack([ST.radar_obs[l][0, :, 0, :] for l in q3_l], dim=0).cpu().numpy()  # [n_q3, H_q, nb]
    ST.reset()
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.mean(axis=(0, 1), dtype=np.float64)


@torch.no_grad()
def _score_mirror_symmetric_q3(
    model: nn.Module,
    prep: dict[str, Any],
    active: list[int],
    q3_l: list[int],
    dev: torch.device,
) -> tuple[list[int], np.ndarray, float]:
    """Order-invariant Mirror-Symmetric Q3 scoring on `active` blocks:
    scores `[b_1..b_m]` and reversed `[b_m..b_1]` silently, combining via geometric mean
    `sqrt(s_fwd(b) * s_rev(b))` to cancel primacy (slot-0) & recency (slot-last) sinks!"""
    m = len(active)
    if m <= 1:
        return list(active), np.ones(m, dtype=np.float64), 1.0

    # Forward order
    ids_f, sp_f, pc_f = _extract_sub_prompt(prep, active)
    s_fwd = _q3_raw_scores(model, ids_f, sp_f, pc_f, q3_l, dev)

    # Reversed mirror order
    rev_active = list(reversed(active))
    ids_r, sp_r, pc_r = _extract_sub_prompt(prep, rev_active)
    s_rev_raw = _q3_raw_scores(model, ids_r, sp_r, pc_r, q3_l, dev)
    s_rev = s_rev_raw[::-1]

    # Geometric mean suppresses any block that only wins at slot 0 or slot -1!
    g = np.sqrt(np.maximum(0.0, s_fwd) * np.maximum(0.0, s_rev))
    # Subtract group floor so margin measures genuine semantic separation above baseline
    g_rel = np.maximum(0.0, g - float(g.min()))
    order = sorted(range(m), key=lambda i: (g[i], -active[i]), reverse=True)
    ranked_global = [active[i] for i in order]
    top1 = float(g_rel[order[0]])
    top2 = float(g_rel[order[1]]) if m > 1 else 0.0
    margin = (top1 - top2) / (top1 + 1e-9) if top1 > 1e-9 else 0.0
    return ranked_global, g, float(max(0.0, min(1.0, margin)))


@torch.no_grad()
def deliberate_mirror_bracket(
    model: nn.Module,
    prep: dict[str, Any],
    q3_l: list[int],
    dev: torch.device,
    *,
    bracket_size: int = 4,
    random_null_seed: int | None = None,
) -> dict[str, Any]:
    """Mirror-Symmetric Silent Clean-Desk Tournament (`0` emitted tokens during deliberation!)."""
    active = list(range(len(prep["spans"])))
    rr = random.Random(random_null_seed) if random_null_seed is not None else None
    rounds = 0
    silent_passes = 0
    final_margin = 0.0

    while len(active) > 1:
        rounds += 1
        if len(active) <= bracket_size + 2:
            if rr is not None:
                winner = rr.choice(active)
                final_margin = 0.0
                silent_passes += 1
            else:
                ranked, _, margin = _score_mirror_symmetric_q3(model, prep, active, q3_l, dev)
                winner = ranked[0]
                final_margin = margin
                silent_passes += 2
            active = [winner]
            break

        n_groups = math.ceil(len(active) / bracket_size)
        groups: list[list[int]] = [[] for _ in range(n_groups)]
        for idx_p, bi in enumerate(active):
            groups[idx_p % n_groups].append(bi)

        next_active: list[int] = []
        for grp in groups:
            if len(grp) <= 1:
                next_active.extend(grp)
                continue
            if rr is not None:
                next_active.append(rr.choice(grp))
                silent_passes += 1
            else:
                ranked, _, margin = _score_mirror_symmetric_q3(model, prep, grp, q3_l, dev)
                silent_passes += 2
                # Advance top-1 (or top-2 if genuinely tight margin < 0.15 on a 4-block group!)
                k_adv = 2 if (margin < 0.15 and len(grp) >= 4) else 1
                next_active.extend(ranked[:k_adv])

        keep_set = set(next_active)
        new_active = [idx for idx in active if idx in keep_set]
        if len(new_active) >= len(active):
            new_active = next_active[: max(1, len(active) // 2)]
        active = sorted(new_active)
        if rounds >= 6:
            break

    return {
        "winner": active[0],
        "final_margin": round(final_margin, 4),
        "rounds": rounds,
        "silent_passes": silent_passes,
    }


@torch.no_grad()
def _single_pass_kf(
    model: nn.Module, prep: dict[str, Any], q2_l: list[int], q3_l: list[int], dev: torch.device
) -> tuple[int, float]:
    ids, spans, pre_cut = prep["ids"], prep["spans"], prep["pre_cut"]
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
    ST.radar_layers = set(q2_l) | set(q3_l)
    ST.bias_tensor = None
    model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    oq2 = torch.stack([ST.radar_obs[l] for l in q2_l], dim=0).cpu().numpy()
    oq3 = torch.stack([ST.radar_obs[l] for l in q3_l], dim=0).cpu().numpy()
    ST.reset()
    sc = phase1_scan(oq2, oq3)
    kf = list(sc["k_fused"][0])
    top_i = max(range(nb), key=lambda i: (kf[i], -i))
    vals = sorted(kf, reverse=True)
    m = (vals[0] - vals[1]) / (vals[0] + 1e-6) if vals[0] > 0.05 else 0.0
    return top_i, float(max(0.0, min(1.0, m)))


@torch.no_grad()
def run_model(
    model_id: str,
    n_worlds: int,
    seed: int,
    device: str,
    local_override: str | None = None,
) -> dict[str, Any]:
    print(f"\n==================== MIRROR DELIBERATION: {model_id} ====================", flush=True)
    t0 = time.perf_counter()
    src = local_override if local_override else model_id
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    eos_ids = get_eos_ids(model, tok)
    dev = next(model.parameters()).device

    p18 = build_arith_panel(seed, n_worlds=n_worlds)
    p36 = build_stress_36_panel(seed, n_worlds=n_worlds)
    conds = {
        "adv_negation_18": p18["adv_negation_18"],
        "status_switch_18": p18["status_switch_18"],
        "adv_negation_36": p36["adv_negation_36"],
        "status_switch_36": p36["status_switch_36"],
    }

    summary: dict[str, Any] = {}
    all_br_margins: list[float] = []
    all_br_ok: list[int] = []

    with attach_sdpa(model):
        disc = discover_living_bands(model, tok, dev, k_q2=4, k_q3=6, head_agg="top2")
        q2_l, q3_l = disc["q2_layers"], disc["q3_layers"]
        print(f"  [DISCOVER {disc['discover_sec']}s] L={L} Auto Q2={q2_l} Auto Q3={q3_l}", flush=True)

        arm_names = ("Dense", "SinglePass_C", "SinglePass_MirrorQ3", "Delib_MirrorBracket", "Random_Bracket")
        for cname, items in conds.items():
            exact = {a: 0 for a in arm_names}
            route = {a: 0 for a in arm_names if a != "Dense"}
            times_ms = {a: [] for a in arm_names}
            m_br: list[float] = []
            y_br: list[int] = []
            passes_br: list[int] = []

            for idx_i, it in enumerate(items):
                prep = prepare_blocked(tok, it["blocks"], it["question"], SYS_ARITH, DEMO_ARITH, sep="\n")
                tgt = it["tgt"]

                # 1. Dense (dK/dt = 0)
                _sync_dev(device); ta = time.perf_counter()
                ST.reset()
                od = model(input_ids=torch.tensor([prep["ids"]], dtype=torch.long, device=dev), use_cache=True)
                gd, _ = _greedy_decode(model, eos_ids, od.logits, od.past_key_values, 44)
                _sync_dev(device); times_ms["Dense"].append((time.perf_counter() - ta) * 1000.0)
                exact["Dense"] += int(parse_arith_strict(_decode_str(tok, eos_ids, gd), it["spec"]))
                del od

                # 2. SinglePass_C (v2 Auto-Anatomy baseline)
                _sync_dev(device); ta = time.perf_counter()
                w1, _ = _single_pass_kf(model, prep, q2_l, q3_l, dev)
                t1 = _solve_selected_clean_desk(model, tok, eos_ids, prep, w1, dev)
                _sync_dev(device); times_ms["SinglePass_C"].append((time.perf_counter() - ta) * 1000.0)
                route["SinglePass_C"] += int(w1 == tgt)
                exact["SinglePass_C"] += int(parse_arith_strict(t1, it["spec"]))

                # 3. SinglePass_MirrorQ3 (ablation: mirror symmetry WITHOUT clean-desk bracketing!)
                _sync_dev(device); ta = time.perf_counter()
                r_m, _, _ = _score_mirror_symmetric_q3(model, prep, list(range(len(prep["spans"]))), q3_l, dev)
                wm = r_m[0]
                tm = _solve_selected_clean_desk(model, tok, eos_ids, prep, wm, dev)
                _sync_dev(device); times_ms["SinglePass_MirrorQ3"].append((time.perf_counter() - ta) * 1000.0)
                route["SinglePass_MirrorQ3"] += int(wm == tgt)
                exact["SinglePass_MirrorQ3"] += int(parse_arith_strict(tm, it["spec"]))

                # 4. Delib_MirrorBracket (Full Mirror-Symmetric Silent Clean-Desk Tournament!)
                _sync_dev(device); ta = time.perf_counter()
                res_b = deliberate_mirror_bracket(model, prep, q3_l, dev, bracket_size=4)
                tb = _solve_selected_clean_desk(model, tok, eos_ids, prep, res_b["winner"], dev)
                _sync_dev(device); times_ms["Delib_MirrorBracket"].append((time.perf_counter() - ta) * 1000.0)
                ok_b = int(parse_arith_strict(tb, it["spec"]))
                route["Delib_MirrorBracket"] += int(res_b["winner"] == tgt)
                exact["Delib_MirrorBracket"] += ok_b
                passes_br.append(res_b["silent_passes"])
                m_br.append(res_b["final_margin"])
                y_br.append(ok_b)
                all_br_margins.append(res_b["final_margin"])
                all_br_ok.append(ok_b)

                # 5. Random_Bracket (matched null control)
                _sync_dev(device); ta = time.perf_counter()
                res_r = deliberate_mirror_bracket(
                    model, prep, q3_l, dev, bracket_size=4, random_null_seed=seed + 9000 + idx_i
                )
                tr = _solve_selected_clean_desk(model, tok, eos_ids, prep, res_r["winner"], dev)
                _sync_dev(device); times_ms["Random_Bracket"].append((time.perf_counter() - ta) * 1000.0)
                route["Random_Bracket"] += int(res_r["winner"] == tgt)
                exact["Random_Bracket"] += int(parse_arith_strict(tr, it["spec"]))

            n = len(items)
            summary[cname] = {
                "n_histories": n,
                "strict_pct": {a: round(100.0 * exact[a] / n, 2) for a in arm_names},
                "route_pct": {a: round(100.0 * route[a] / n, 2) for a in route},
                "median_ms": {a: round(statistics.median(times_ms[a]), 1) for a in arm_names},
                "mean_silent_passes": round(float(np.mean(passes_br)), 2),
                "bracket_certainty_auroc": _auroc(m_br, y_br),
            }
            sp = summary[cname]["strict_pct"]
            rt = summary[cname]["route_pct"]
            ms = summary[cname]["median_ms"]
            print(
                f"  [{cname:16s}] Dense={sp['Dense']:5.1f}%  1Pass={sp['SinglePass_C']:5.1f}%  "
                f"1P_MirQ3={sp['SinglePass_MirrorQ3']:5.1f}%  MirBr={sp['Delib_MirrorBracket']:5.1f}% (rt={rt['Delib_MirrorBracket']:5.1f}%)  "
                f"RandBr={sp['Random_Bracket']:5.1f}%  ms(D/MB)={ms['Dense']:.0f}/{ms['Delib_MirrorBracket']:.0f}  AUROC={summary[cname]['bracket_certainty_auroc']}",
                flush=True,
            )

    del model
    _empty_dev_cache(device)

    return {
        "model_id": model_id,
        "num_layers": L,
        "discovery": disc,
        "overall_bracket_certainty_auroc": _auroc(all_br_margins, all_br_ok),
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
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="living_deliberation_v1/evidence/deliberation_mirror_v2_5models.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    local_05b = repo_root / ".local" / "donors" / "qwen"
    results = []
    for mid in args.models:
        ov = str(local_05b) if ("0.5B" in mid and local_05b.exists()) else None
        results.append(run_model(mid, args.n_worlds, args.seed, args.device, local_override=ov))
        out_p = repo_root / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "schema_version": "living_deliberation_mirror_v2",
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
    print(f"\n[DONE] Mirror Deliberation v2 complete -> {repo_root / args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
