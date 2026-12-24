"""Mirror-Symmetric Silent Inner-Layer Deliberation (Zero-Token Geometric Thinking).

Cancels primacy (slot-0) and recency (slot-last) attention sinks in discovered `Q3`
semantic layers via pure permutation-symmetry physics:
  1. `score_mirror_symmetric_q3`: scores a candidate set of blocks in BOTH forward order
     `[b_1 .. b_m]` and reversed mirror order `[b_m .. b_1]` silently (`use_cache=False`,
     `radar_q_offset = len(ids) - 1`, `0` emitted tokens) and combines them with the
     order-invariant geometric mean `sqrt(s_fwd(b) * s_rev(b))`.
  2. `deliberate_mirror_clean_desk`: runs a fast 2-pass mirror check and, when coherence
     margin is unsettled (`< tau_fast`) or `force_bracket=True`, silently partitions
     competing blocks into clean mini-desks of size `<= bracket_size` (eliminating `N`-block
     interference) until a championship clean desk locks onto a single settled winner with
     a calibrated physical certainty margin (`final_margin`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from coherence_llm.living.sdpa import (
    LIVING_SDPA_STATE,
    attach_living_reasoning,
    reset_living_sdpa_state,
)


@dataclass(frozen=True)
class MirrorDeliberationResult:
    """Outcome of silent mirror-symmetric inner-layer deliberation."""

    winner: int
    final_margin: float
    rounds: int
    silent_passes: int
    escalated_to_bracket: bool
    ranked_final: tuple[int, ...]


def combine_mirror_scores(
    s_fwd: np.ndarray | list[float], s_rev_aligned: np.ndarray | list[float]
) -> tuple[np.ndarray, float]:
    """Order-invariant geometric mean `sqrt(fwd * rev)` + floor-subtracted coherence margin.

    Any primacy sink (high only at slot 0) or recency sink (high only at slot -1) flips to the
    opposite end in `s_rev_aligned` and collapses; only the order-invariant semantic winner
    stays bright in both orientations.
    """
    f = np.maximum(0.0, np.nan_to_num(np.asarray(s_fwd, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    r = np.maximum(0.0, np.nan_to_num(np.asarray(s_rev_aligned, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    if f.shape != r.shape:
        raise ValueError(f"Shape mismatch: {f.shape} vs {r.shape}")
    g = np.sqrt(f * r)
    m = len(g)
    if m <= 1:
        return g, 1.0
    g_rel = np.maximum(0.0, g - float(g.min()))
    order = np.argsort(-g_rel, kind="mergesort")
    top1 = float(g_rel[order[0]])
    top2 = float(g_rel[order[1]])
    margin = (top1 - top2) / (top1 + 1e-9) if top1 > 1e-9 else 0.0
    return g, float(max(0.0, min(1.0, margin)))


def extract_subdesk_prompt(
    input_ids: list[int],
    spans: list[tuple[int, int]],
    doc_start: int,
    pre_cut: int,
    active_indices: list[int],
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Assemble exact compact token IDs and local spans for `active_indices` in the given order,
    preserving inter-block separator tokens with zero retokenization and zero text inspection."""
    out_ids: list[int] = list(input_ids[:doc_start])
    new_spans: list[tuple[int, int]] = []
    for k, bi in enumerate(active_indices):
        s, e = spans[bi]
        next_s = spans[bi + 1][0] if bi + 1 < len(spans) else pre_cut
        sep_toks = input_ids[e:next_s] if k + 1 < len(active_indices) else []
        ns = len(out_ids)
        out_ids.extend(input_ids[s:e])
        ne = len(out_ids)
        new_spans.append((ns, ne))
        if sep_toks:
            out_ids.extend(sep_toks)
    new_pre_cut = len(out_ids)
    out_ids.extend(input_ids[pre_cut:])
    return out_ids, new_spans, new_pre_cut


@torch.no_grad()
def _q3_final_token_scores(
    model: nn.Module,
    ids: list[int],
    spans: list[tuple[int, int]],
    pre_cut: int,
    q3_layers: tuple[int, ...] | list[int],
    device: torch.device,
) -> np.ndarray:
    nb = len(spans)
    if nb <= 1:
        return np.ones(max(nb, 1), dtype=np.float64)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    st = LIVING_SDPA_STATE
    reset_living_sdpa_state()
    st.active = True
    st.kv_pre_len = pre_cut
    st.num_blocks = nb
    st.tok_to_block = t2b
    st.radar_q_offset = len(ids) - 1
    st.radar_layers = set(q3_layers)
    st.bias_tensor = None
    st.mask_radar_with_bias = False

    model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)
    arr = torch.stack([st.radar_obs[l][0, :, 0, :] for l in q3_layers if l in st.radar_obs], dim=0)
    reset_living_sdpa_state()
    arr_np = np.nan_to_num(arr.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    return arr_np.mean(axis=(0, 1), dtype=np.float64)


@torch.no_grad()
def score_mirror_symmetric_q3(
    model: nn.Module,
    input_ids: list[int],
    spans: list[tuple[int, int]],
    doc_start: int,
    pre_cut: int,
    active_indices: list[int],
    q3_layers: tuple[int, ...] | list[int],
) -> tuple[list[int], list[float], float]:
    """Run forward + reversed mirror-symmetric silent `Q3` scoring on `active_indices`.

    Returns `(ranked_global_indices, scores_in_active_order, coherence_margin)`.
    """
    m = len(active_indices)
    if m <= 1:
        return list(active_indices), [1.0] * m, 1.0
    dev = next(model.parameters()).device

    ids_f, sp_f, pc_f = extract_subdesk_prompt(input_ids, spans, doc_start, pre_cut, active_indices)
    s_fwd = _q3_final_token_scores(model, ids_f, sp_f, pc_f, q3_layers, dev)

    rev_active = list(reversed(active_indices))
    ids_r, sp_r, pc_r = extract_subdesk_prompt(input_ids, spans, doc_start, pre_cut, rev_active)
    s_rev_raw = _q3_final_token_scores(model, ids_r, sp_r, pc_r, q3_layers, dev)
    s_rev = s_rev_raw[::-1]

    g, margin = combine_mirror_scores(s_fwd, s_rev)
    order = sorted(range(m), key=lambda i: (float(g[i]), -active_indices[i]), reverse=True)
    ranked_global = [active_indices[i] for i in order]
    return ranked_global, g.tolist(), margin


@torch.no_grad()
def deliberate_mirror_clean_desk(
    model: nn.Module,
    input_ids: list[int],
    spans: list[tuple[int, int]],
    doc_start: int,
    pre_cut: int,
    q3_layers: tuple[int, ...] | list[int],
    *,
    bracket_size: int = 4,
    tau_fast: float = 0.35,
    force_bracket: bool = False,
    tie_advance_margin: float = 0.15,
    max_rounds: int = 6,
) -> MirrorDeliberationResult:
    """Silent Mirror-Symmetric Clean-Desk Deliberation (0 emitted tokens during thinking).

    - When `not force_bracket` and `len(spans) > bracket_size + 2`, performs a fast 2-pass
      full mirror-symmetric `Q3` probe first and halts immediately if coherence margin
      `>= tau_fast`.
    - Otherwise (or when `force_bracket=True`), partitions candidates into strided clean
      mini-desks of size `<= bracket_size` to eliminate `N`-block interference, advancing
      mirror-symmetric local winners until a championship clean desk settles.
    """
    nb = len(spans)
    if nb <= 1:
        return MirrorDeliberationResult(
            winner=0,
            final_margin=1.0,
            rounds=0,
            silent_passes=0,
            escalated_to_bracket=False,
            ranked_final=(0,) if nb == 1 else (),
        )

    with attach_living_reasoning(model):
        active = list(range(nb))
        silent_passes = 0
        rounds = 0

        if (not force_bracket) or (nb <= bracket_size + 2):
            ranked, _, margin = score_mirror_symmetric_q3(
                model, input_ids, spans, doc_start, pre_cut, active, q3_layers
            )
            silent_passes += 2
            rounds += 1
            if (nb <= bracket_size + 2) or (margin >= tau_fast):
                return MirrorDeliberationResult(
                    winner=ranked[0],
                    final_margin=round(margin, 4),
                    rounds=rounds,
                    silent_passes=silent_passes,
                    escalated_to_bracket=False,
                    ranked_final=tuple(ranked),
                )

        # Escalate to clean-desk mirror bracket tournament!
        final_margin = 0.0
        ranked_final: list[int] = list(active)
        while len(active) > 1 and rounds < max_rounds:
            rounds += 1
            if len(active) <= bracket_size + 2:
                ranked, _, margin = score_mirror_symmetric_q3(
                    model, input_ids, spans, doc_start, pre_cut, active, q3_layers
                )
                silent_passes += 2
                final_margin = margin
                ranked_final = ranked
                active = [ranked[0]]
                break

            n_groups = math.ceil(len(active) / max(2, bracket_size))
            groups: list[list[int]] = [[] for _ in range(n_groups)]
            for idx_p, bi in enumerate(active):
                groups[idx_p % n_groups].append(bi)

            next_active: list[int] = []
            for grp in groups:
                if len(grp) <= 1:
                    next_active.extend(grp)
                    continue
                ranked, _, margin = score_mirror_symmetric_q3(
                    model, input_ids, spans, doc_start, pre_cut, grp, q3_layers
                )
                silent_passes += 2
                k_adv = 2 if (margin < tie_advance_margin and len(grp) >= 4) else 1
                next_active.extend(ranked[:k_adv])

            keep_set = set(next_active)
            new_active = [idx for idx in active if idx in keep_set]
            if len(new_active) >= len(active):
                new_active = next_active[: max(1, len(active) // 2)]
            active = sorted(new_active)
            ranked_final = list(active)

        return MirrorDeliberationResult(
            winner=active[0],
            final_margin=round(final_margin, 4),
            rounds=rounds,
            silent_passes=silent_passes,
            escalated_to_bracket=True,
            ranked_final=tuple(ranked_final),
        )
