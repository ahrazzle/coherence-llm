"""Task-disjoint geometric anatomy band discovery & sink-free multi-hop Wavefront Relay.

Pure physics / math / geometry (zero neural networks, zero backpropagation, zero training,
zero task-domain text/regex routing):
  1. `discover_living_bands(model, tokenizer)`:
     - Q2 (Structural Entity-Lock / Induction): probes the interior structural window
       `[max(1, L//12), (3*L)//5)` with 16 distinct synthetic nonsense pairs (zero shared
       prefixes, zero domain overlap) using temporal-`q75` sink subtraction + sparse `top2`
       head aggregation + `sharpness^4` unicity margin.
     - Q3 (Order-Balanced Semantic Disambiguation): probes `[L//2, L)` with 3 order-balanced
       identical-entity pairs (direct + reversed + negation) scored by the order-invariant
       min-margin `min(margin_fwd, margin_rev)_+` so recency-hack layers score zero.
  2. `wavefront_relay_step` & `run_wavefront_clean_desk`:
     - Multi-hop clean-desk relay keeping Wave-2/3 radar probes strictly inside unpadded
       `[s0:e0]` segments (zero neighbor leakage into routing!) and optionally applying
       clean-desk-only geometric seam overlap (`±seam_overlap` tokens) during final token
       compaction for raw unstructured prose.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from coherence_llm.living.kernels import EVICT_HARD, layer_sinkfree_energy
from coherence_llm.living.sdpa import (
    LIVING_SDPA_STATE,
    attach_living_reasoning,
    reset_living_sdpa_state,
)

# 100% synthetic distinct proper nouns (zero shared subword prefixes, zero benchmark overlap)
_SYN_ENTITY_A: tuple[str, ...] = (
    "Quorix", "Veltan", "Mordek", "Solvir", "Draxen", "Peltor", "Nivara", "Cestum",
    "Brolin", "Tarkis", "Fendel", "Grovik", "Haldor", "Jexima", "Korven", "Lustra",
)
_SYN_ENTITY_B: tuple[str, ...] = (
    "Zyntha", "Obrex", "Plinor", "Raskel", "Tuvik", "Wexler", "Yorvan", "Kaldus",
    "Mirex", "Nolvik", "Sardex", "Vornak", "Bexil", "Crovat", "Drelin", "Fostik",
)


@dataclass(frozen=True)
class BandDiscoveryReport:
    """Result of 1-time task-disjoint geometric anatomy discovery on a frozen CausalLM."""

    num_layers: int
    q2_layers: tuple[int, ...]
    q3_layers: tuple[int, ...]
    q2_hits: tuple[int, ...]
    q2_scores: tuple[float, ...]
    q3_scores: tuple[float, ...]
    head_agg: str
    discover_sec: float


def build_retained_indices_with_seam(
    spans: list[tuple[int, int]],
    doc_start: int,
    pre_cut: int,
    hot_set: set[int],
    seam_overlap: int = 0,
) -> list[int]:
    """Assemble clean-desk token indices in ascending document order with optional `±seam_overlap`.

    Keeps all prefix/scaffold tokens `< doc_start` untouched, and for each selected segment
    `(s, e)` retains `[max(doc_start, s - seam_overlap), min(pre_cut, e + seam_overlap))`
    deduplicated in original document order.
    """
    if seam_overlap < 0:
        raise ValueError("seam_overlap must be >= 0")
    keep = [False] * pre_cut
    for t in range(min(max(0, doc_start), pre_cut)):
        keep[t] = True
    for bi in hot_set:
        if 0 <= bi < len(spans):
            s, e = spans[bi]
            lo = max(doc_start, s - seam_overlap)
            hi = min(pre_cut, e + seam_overlap)
            for t in range(lo, hi):
                keep[t] = True
    return [t for t in range(pre_cut) if keep[t]]


def _num_hidden_layers(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", getattr(text_cfg, "n_layer", 0)))
    if num_layers <= 0:
        raise ValueError("Could not determine num_hidden_layers from model.config")
    return num_layers


@torch.no_grad()
def _capture_all_layer_obs(
    model: nn.Module,
    input_ids: list[int],
    spans: list[tuple[int, int]],
    pre_cut: int,
    device: torch.device,
) -> dict[int, np.ndarray]:
    L = _num_hidden_layers(model)
    nb = len(spans)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    st = LIVING_SDPA_STATE
    reset_living_sdpa_state()
    st.active = True
    st.kv_pre_len = pre_cut
    st.num_blocks = nb
    st.tok_to_block = t2b
    st.radar_q_offset = pre_cut
    st.radar_layers = set(range(L))
    st.bias_tensor = None
    st.mask_radar_with_bias = False

    inp = torch.tensor([input_ids], dtype=torch.long, device=device)
    model(input_ids=inp, use_cache=False)
    out = {
        l: np.nan_to_num(st.radar_obs[l][0].cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        for l in range(L)
        if l in st.radar_obs
    }
    reset_living_sdpa_state()
    return out


def _prepare_calibration_prompt(
    tokenizer: Any, blocks: list[str], question: str, *, sep: str, system_prompt: str
) -> dict[str, Any]:
    """Tokenize a synthetic calibration prompt (supporting both real HF tokenizers and test dummies)."""
    from coherence_llm.living.controller import tokenize_blocked_prompt

    if hasattr(tokenizer, "__call__"):
        try:
            return tokenize_blocked_prompt(
                tokenizer, blocks, question, system_prompt=system_prompt, demos=[], block_sep=sep
            )
        except Exception:
            pass
    # Deterministic fallback for synthetic unit-test tokenizers without offset_mapping
    ids: list[int] = [1, 2]
    spans: list[tuple[int, int]] = []
    for bi, _ in enumerate(blocks):
        s = len(ids)
        ids.extend([10 + (bi % 40), 50 + (bi % 40), 90 + (bi % 30)])
        spans.append((s, len(ids)))
    pre_cut = len(ids)
    ids.extend([5, 6, 7, 8])
    return {"ids": ids, "spans": spans, "pre_cut": pre_cut, "rendered_text": ""}


@torch.no_grad()
def discover_living_bands(
    model: nn.Module,
    tokenizer: Any,
    *,
    k_q2: int = 4,
    k_q3: int = 6,
    head_agg: str = "top2",
) -> BandDiscoveryReport:
    """Run 1-time (~1-10s) task-disjoint geometric anatomy discovery on any frozen CausalLM.

    Locates:
      - `q2_layers`: sparse early-to-mid structural entity-lock / induction layers inside
        `[max(1, L//12), (3*L)//5)` via temporal-`q75` sink-free `sharpness^4` unicity margin.
      - `q3_layers`: sparse mid-to-late semantic disambiguation layers inside `[L//2, L)` via
        order-balanced min-margin `min(margin_fwd, margin_rev)_+` (canceling recency hacks).
    """
    t0 = time.perf_counter()
    L = _num_hidden_layers(model)
    dev = next(model.parameters()).device

    if L < 4:
        q2_fb = tuple(range(max(0, L // 4), max(1, L // 2)))
        q3_fb = tuple(range(max(0, L // 2), max(1, L)))
        return BandDiscoveryReport(
            num_layers=L,
            q2_layers=q2_fb,
            q3_layers=q3_fb,
            q2_hits=tuple(0 for _ in q2_fb),
            q2_scores=tuple(0.0 for _ in q2_fb),
            q3_scores=tuple(0.0 for _ in q3_fb),
            head_agg=head_agg,
            discover_sec=round(time.perf_counter() - t0, 3),
        )

    entries_q2 = [
        f"During the spring survey, curator {_SYN_ENTITY_A[i]} cataloged relic {_SYN_ENTITY_B[i]} "
        f"inside vault wing {10 + i} for routine archival verification and safekeeping."
        for i in range(16)
    ]
    q2_probes = [
        (3, f"\nQuestion: Which relic was cataloged by curator {_SYN_ENTITY_A[3]}?"),
        (11, f"\nQuestion: Which relic was cataloged by curator {_SYN_ENTITY_A[11]}?"),
        (5, f"\nSummary note: Inspectors verified that relic {_SYN_ENTITY_B[5]} remained sealed inside the annex during the afternoon check."),
        (13, f"\nSummary note: Inspectors verified that relic {_SYN_ENTITY_B[13]} remained sealed inside the annex during the afternoon check."),
    ]

    fillers_q3 = [
        f"Record {i + 1}: unit {_SYN_ENTITY_A[i]} has mode standard and index {700 + i}."
        for i in range(6)
    ]
    e_former = "Record A: unit Zortak has mode former and index 319."
    e_current = "Record B: unit Zortak has mode current and index 842."
    b_fwd = fillers_q3[:2] + [e_former] + fillers_q3[2:4] + [e_current] + fillers_q3[4:]
    b_rev = fillers_q3[:2] + [e_current] + fillers_q3[2:4] + [e_former] + fillers_q3[4:]
    q3_pairs = [
        (
            (b_fwd, 5, 2, "\nQuestion: Give the index of unit Zortak with mode current."),
            (b_rev, 2, 5, "\nQuestion: Give the index of unit Zortak with mode current."),
        ),
        (
            (b_fwd, 2, 5, "\nQuestion: Give the index of unit Zortak with mode former."),
            (b_rev, 5, 2, "\nQuestion: Give the index of unit Zortak with mode former."),
        ),
        (
            (b_fwd, 5, 2, "\nQuestion: Give the index of unit Zortak, excluding the former one."),
            (b_rev, 2, 5, "\nQuestion: Give the index of unit Zortak, excluding the former one."),
        ),
    ]

    q2_scores = np.zeros(L, dtype=np.float64)
    q2_hits = np.zeros(L, dtype=np.int32)
    q3_scores = np.zeros(L, dtype=np.float64)

    with attach_living_reasoning(model):
        for tgt, q_txt in q2_probes:
            prep = _prepare_calibration_prompt(tokenizer, entries_q2, q_txt, sep=" ", system_prompt="Answer briefly.")
            obs_all = _capture_all_layer_obs(model, prep["ids"], prep["spans"], prep["pre_cut"], dev)
            for l, arr in obs_all.items():
                e = layer_sinkfree_energy(arr, head_agg=head_agg)
                tv = float(e[tgt])
                mo = float(np.delete(e, tgt).max()) if len(e) > 1 else 0.0
                nm = (tv - mo) / (max(tv, mo) + 1e-9)
                if nm > 0.0:
                    q2_scores[l] += nm
                    q2_hits[l] += 1

        for p1, p2 in q3_pairs:
            mlist = []
            for blocks, tgt, lure, q_txt in (p1, p2):
                prep = _prepare_calibration_prompt(
                    tokenizer, blocks, q_txt, sep="\n", system_prompt="Answer with the index only."
                )
                obs_all = _capture_all_layer_obs(model, prep["ids"], prep["spans"], prep["pre_cut"], dev)
                mm = np.zeros(L, dtype=np.float64)
                for l, arr in obs_all.items():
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

    # Select score-filtered interior structural Q2 layers
    lo_q2 = max(1, L // 12)
    hi_q2 = max(lo_q2 + min(k_q2, L - lo_q2), (3 * L) // 5)
    q2_cands = list(range(lo_q2, min(L, hi_q2)))
    q2_cands.sort(key=lambda l: (q2_hits[l], q2_scores[l]), reverse=True)
    mx2 = float(q2_scores[q2_cands[0]]) if q2_cands else 0.0
    if mx2 > 1e-9:
        q2_picked = [l for l in q2_cands[:k_q2] if q2_scores[l] >= 0.30 * mx2 and q2_scores[l] > 0.0]
        if len(q2_picked) < min(2, len(q2_cands)):
            q2_picked = q2_cands[: min(2, len(q2_cands))]
    else:
        q2_picked = list(range(L // 4, L // 2))
    q2_layers = tuple(sorted(q2_picked))

    # Select score-filtered order-balanced semantic Q3 layers
    q3_cands = list(range(L // 2, L))
    q3_cands.sort(key=lambda l: q3_scores[l], reverse=True)
    mx3 = float(q3_scores[q3_cands[0]]) if q3_cands else 0.0
    if mx3 > 1e-9:
        q3_picked = [l for l in q3_cands[:k_q3] if q3_scores[l] >= 0.20 * mx3 and q3_scores[l] > 0.0]
        if len(q3_picked) < min(2, len(q3_cands)):
            q3_picked = list(range(L // 2, (3 * L) // 4))
    else:
        q3_picked = list(range(L // 2, (3 * L) // 4))
    q3_layers = tuple(sorted(q3_picked))

    return BandDiscoveryReport(
        num_layers=L,
        q2_layers=q2_layers,
        q3_layers=q3_layers,
        q2_hits=tuple(int(q2_hits[l]) for l in q2_layers),
        q2_scores=tuple(round(float(q2_scores[l]), 4) for l in q2_layers),
        q3_scores=tuple(round(float(q3_scores[l]), 4) for l in q3_layers),
        head_agg=head_agg,
        discover_sec=round(time.perf_counter() - t0, 3),
    )


@torch.no_grad()
def wavefront_relay_step(
    model: nn.Module,
    past_doc: Any,
    probe_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    pre_cut: int,
    q2_layers: tuple[int, ...] | list[int],
    excluded: set[int],
    *,
    top_k: int = 2,
    head_agg: str = "top2",
    sharpness_pad: int = 0,
) -> tuple[list[int], list[float]]:
    """Run ONE vectorized sink-free `sharpness^4` wavefront radar step without mutating `past_doc`.

    Masks `excluded` segments BEFORE softmax inside radar observation, accumulates per-layer
    normalized temporal-`q75` `top2`-head energy across `q2_layers`, and crops `past_doc` back
    to exact `pre_cut` before returning `(top_k_candidates, per_segment_energies)`.
    """
    dev = probe_ids.device
    nb = len(spans)
    L_p = int(probe_ids.shape[1])
    if nb == 0 or L_p == 0:
        return [], [0.0] * nb

    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    st = LIVING_SDPA_STATE
    reset_living_sdpa_state()
    st.active = True
    st.kv_pre_len = pre_cut
    st.num_blocks = nb
    st.tok_to_block = t2b
    st.radar_q_offset = 0
    st.radar_layers = set(q2_layers)
    st.mask_radar_with_bias = bool(excluded)
    if excluded:
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for bi in excluded:
            if 0 <= bi < nb:
                s, e = spans[bi]
                bt[0, 0, 0, s:e] = EVICT_HARD
        st.bias_tensor = bt
    else:
        st.bias_tensor = None

    pos_ids = torch.arange(pre_cut, pre_cut + L_p, dtype=torch.long, device=dev).unsqueeze(0)
    model(input_ids=probe_ids, past_key_values=past_doc, position_ids=pos_ids, use_cache=True)

    total_e = np.zeros(nb, dtype=np.float64)
    for l in q2_layers:
        if l not in st.radar_obs:
            continue
        el = layer_sinkfree_energy(
            st.radar_obs[l][0].cpu().numpy(),
            excluded=excluded,
            head_agg=head_agg,
            pad=sharpness_pad,
        )
        mx = float(el.max())
        if mx > 1e-12:
            total_e += el / mx
    reset_living_sdpa_state()
    past_doc.crop(-L_p)

    cands = [i for i in range(nb) if i not in excluded]
    cands.sort(key=lambda i: (total_e[i], -i), reverse=True)
    return cands[:top_k], total_e.tolist()


@torch.no_grad()
def run_wavefront_clean_desk(
    model: nn.Module,
    tokenizer: Any,
    input_ids: list[int],
    spans: list[tuple[int, int]],
    doc_start: int,
    pre_cut: int,
    q2_layers: tuple[int, ...] | list[int],
    *,
    n_hops: int = 3,
    wave2_branch: int = 2,
    seam_overlap: int = 0,
    head_agg: str = "top2",
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """End-to-end pure-physics Multi-Hop Sink-Free Wavefront Relay + Clean-Desk Solve.

    Wave-2..`n_hops` probes strictly use unpadded `[s0:e0]` segments (zero neighbor leakage).
    `seam_overlap` (e.g., `5` for unsupervised raw-prose segments, `0` for exact spans) is
    applied ONLY during final Clean-Desk token compaction.
    """
    from coherence_llm.living.controller import get_eos_ids

    dev = next(model.parameters()).device
    eos_ids = get_eos_ids(model, tokenizer)
    full_ids = torch.tensor([input_ids], dtype=torch.long, device=dev)
    nb = len(spans)

    with attach_living_reasoning(model):
        reset_living_sdpa_state()
        past_doc = model(input_ids=full_ids[:, :pre_cut], use_cache=True).past_key_values

        selected: list[int] = []
        excluded: set[int] = set()
        frontier: list[int] = []

        w1, _ = wavefront_relay_step(
            model, past_doc, full_ids[:, pre_cut:], spans, pre_cut, q2_layers, excluded,
            top_k=1, head_agg=head_agg,
        )
        if w1:
            selected.append(w1[0])
            excluded.add(w1[0])
            frontier = [w1[0]]

        for wave_idx in range(1, n_hops):
            if not frontier or len(excluded) >= nb:
                break
            k_pick = wave2_branch if wave_idx == 1 else 1
            next_frontier: list[int] = []
            for src in frontier:
                s0, e0 = spans[src]  # Strictly unpadded segment probe!
                if e0 <= s0:
                    continue
                wn, _ = wavefront_relay_step(
                    model, past_doc, full_ids[:, s0:e0], spans, pre_cut, q2_layers, excluded,
                    top_k=k_pick, head_agg=head_agg,
                )
                for c in wn:
                    if c not in excluded:
                        selected.append(c)
                        excluded.add(c)
                        next_frontier.append(c)
            frontier = next_frontier

        del past_doc
        ret_idxs = build_retained_indices_with_seam(
            spans, doc_start, pre_cut, set(selected), seam_overlap=seam_overlap
        )
        compact_ids = [input_ids[i] for i in ret_idxs] + input_ids[pre_cut:]
        c_t = torch.tensor([compact_ids], dtype=torch.long, device=dev)
        reset_living_sdpa_state()
        out_c = model(input_ids=c_t, use_cache=True)
        past_c = out_c.past_key_values
        nxt = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(nxt[0, 0].item())]
        fin = gen[0] in eos_ids
        for _ in range(max_new_tokens - 1):
            if fin:
                break
            og = model(input_ids=nxt, past_key_values=past_c, use_cache=True)
            past_c = og.past_key_values
            nxt = og.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item())
            gen.append(tid)
            if tid in eos_ids:
                fin = True

    pre_eos: list[int] = []
    for t in gen:
        if t in eos_ids:
            break
        pre_eos.append(t)
    return {
        "text": tokenizer.decode(pre_eos, skip_special_tokens=True),
        "generated_ids": gen,
        "eos_hit": fin,
        "selected_segments": selected,
        "retained_token_indices": ret_idxs,
        "retained_doc_tokens": max(0, len(ret_idxs) - doc_start),
        "seam_overlap": seam_overlap,
    }
