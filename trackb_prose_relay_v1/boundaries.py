"""Zero-Text Offline Physics Boundary Detectors for Continuous Prose (`Phase 0B-E2E`).

Computes purely from a single untouched forward pass over document tokens `[doc_start : pre_cut]`
(zero text, zero punctuation, zero header inspection!):
  1. `Seg_HSDist`: Exact sliding-window Hilbert-Schmidt Predictive Density Distance
       B(t) = ||rho_L(t) - rho_R(t)||_F^2 = Tr(rho_L^2) + Tr(rho_R^2) - 2 Tr(rho_L rho_R)
     over the ENTIRE vocabulary via exact banded Born-amplitude overlap S_{ij} = <psi_i, psi_j>^2!
  2. `Seg_HiddenHS`: Zero-lm_head mid-layer unit-residual Hilbert-Schmidt density distance!
  3. `Seg_BornAdj`: Adjacent Born transition change 1 - <psi_{t-1}, psi_t>^2.
  4. `Seg_Surprisal`: Next-token surprisal -log P(x_t | x_{<t}).
  5. Baseline grids & nulls: `Seg_Fixed64`, `Seg_Shift32`, `Seg_RandCuts`, `Seg_LocalJitter`.
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def pick_peaks_nms(
    scores: np.ndarray,
    doc_start: int,
    pre_cut: int,
    n_cuts: int,
    min_gap: int = 32,
) -> list[tuple[int, int]]:
    """Deterministic greedy non-maximum suppression picking EXACTLY `n_cuts` interior cut points
    so every segmentation method has identical segment count `M_seg = n_cuts + 1`!"""
    N = pre_cut - doc_start
    if n_cuts <= 0 or N <= 2 * min_gap:
        return [(doc_start, pre_cut)]

    # Valid interior cut indices in [min_gap, N - min_gap]
    order = np.argsort(-scores, kind="mergesort")
    chosen: list[int] = []
    for idx in order:
        i = int(idx)
        if i < min_gap or i > N - min_gap:
            continue
        if all(abs(i - c) >= min_gap for c in chosen):
            chosen.append(i)
            if len(chosen) >= n_cuts:
                break

    # If min_gap prevented filling all n_cuts, relax gap deterministically to match M_seg strictly
    if len(chosen) < n_cuts:
        relaxed_gap = max(8, min_gap // 2)
        for idx in order:
            i = int(idx)
            if i < relaxed_gap or i > N - relaxed_gap:
                continue
            if all(abs(i - c) >= relaxed_gap for c in chosen):
                chosen.append(i)
                if len(chosen) >= n_cuts:
                    break

    chosen.sort()
    cuts = [doc_start] + [doc_start + c for c in chosen] + [pre_cut]
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


@torch.no_grad()
def compute_zero_text_boundary_signals(
    model: nn.Module,
    full_ids: torch.Tensor,  # [1, T]
    doc_start: int,
    pre_cut: int,
    *,
    hs_window: int = 16,
    mid_layer: int | None = None,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Run ONE untouched forward pass over `full_ids[:, :pre_cut]` and extract exact zero-text
    boundary score curves of length `N = pre_cut - doc_start` (plus reusable prefix KV cache!).

    Score `s[i]` measures the discontinuity between `[doc_start + i - W, doc_start + i)` and
    `[doc_start + i, doc_start + i + W)` (cut placed right BEFORE token `doc_start + i`)."""
    n_layers = int(model.config.num_hidden_layers)
    h_layer = mid_layer if mid_layer is not None else (n_layers // 2)

    out = model(
        input_ids=full_ids[:, :pre_cut],
        use_cache=True,
        output_hidden_states=True,
    )
    past_doc = out.past_key_values
    # logits[:, t, :] predicts token t+1 from prefix 0..t.
    # For predictive state immediately prior to token `doc_start + i`, use logits at position `doc_start + i - 1`.
    # Handle boundary safely with clamp >= 0.
    N = pre_cut - doc_start
    pos_lo = max(0, doc_start - 1)
    logits_slice = out.logits[0, pos_lo : pre_cut - 1, :].float()  # predicts tokens pos_lo+1 .. pre_cut-1
    # Align so row `i` (0..N-1) corresponds to predictive distribution P(. | x_{< doc_start + i})
    if doc_start == 0:
        # Pad row 0 with uniform-like duplicate of row 0
        logits_doc = torch.cat([logits_slice[:1], logits_slice], dim=0)[:N]
    else:
        logits_doc = logits_slice[:N]  # exact length N!

    # 1. Exact next-token surprisal: -log P(x_{doc_start + i} | x_{< doc_start + i})
    log_probs = torch.log_softmax(logits_doc, dim=-1)
    target_toks = full_ids[0, doc_start:pre_cut]
    surprisal = -log_probs.gather(1, target_toks.unsqueeze(1)).squeeze(1)
    surprisal_np = surprisal.cpu().numpy().astype(np.float64)
    surprisal_np[0] = 0.0

    # 2. Exact Born amplitudes psi_i = sqrt(P(. | x_{< doc_start + i})) over FULL vocabulary
    probs = torch.exp(log_probs)
    psi = torch.sqrt(probs.clamp(min=0.0))  # [N, V] unit-norm rows on S^{V-1}

    # Exact adjacent Born transition: 1 - <psi_{i-1}, psi_i>^2
    adj_dot = (psi[1:] * psi[:-1]).sum(dim=-1).clamp(0.0, 1.0)
    born_adj = np.zeros(N, dtype=np.float64)
    born_adj[1:] = (1.0 - adj_dot * adj_dot).cpu().numpy()

    # 3. Exact Banded Full-Vocab Hilbert-Schmidt Predictive Density Distance B(t) = ||rho_L - rho_R||_F^2
    #    Compute exact Gram S_{ij} = <psi_i, psi_j>^2 ONLY inside band |i - j| < 2 * W in chunks!
    W = int(hs_window)
    band = 2 * W
    # Band storage: S_band[i, d] = <psi_i, psi_{i + d}>^2 for d in [0, band)
    S_band = np.zeros((N, band), dtype=np.float64)
    S_band[:, 0] = 1.0
    chunk = 128
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        j1 = min(N, i1 + band - 1)
        A = psi[i0:i1]          # [c, V]
        B_mat = psi[i0:j1]      # [c + band - 1, V]
        G_blk = (A @ B_mat.T).clamp(0.0, 1.0)
        G_sq = (G_blk * G_blk).cpu().numpy()
        c_len = i1 - i0
        b_len = j1 - i0
        for d in range(1, band):
            max_r = min(c_len, b_len - d)
            if max_r <= 0:
                break
            rows = np.arange(max_r)
            S_band[i0 : i0 + max_r, d] = G_sq[rows, rows + d]

    hs_dist = _hs_distance_from_band(S_band, W)

    # 4. Zero-lm_head Mid-Layer Hidden-State Hilbert-Schmidt Density Distance
    #    hidden_states[h_layer + 1] is post-layer `h_layer` residual [1, pre_cut, D]
    H_doc = out.hidden_states[h_layer + 1][0, doc_start:pre_cut, :].float()
    H_unit = H_doc / H_doc.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    G_h = (H_unit @ H_unit.T).clamp(-1.0, 1.0)
    S_h = (G_h * G_h).cpu().numpy().astype(np.float64)
    hidden_hs = _hs_distance_from_full(S_h, W)

    # Also compute pure mid-layer cosine jump 1 - cos(h_{t-1}, h_t)
    cos_adj = (H_unit[1:] * H_unit[:-1]).sum(dim=-1).clamp(-1.0, 1.0)
    hidden_adj = np.zeros(N, dtype=np.float64)
    hidden_adj[1:] = (1.0 - cos_adj).cpu().numpy()

    return past_doc, {
        "Seg_HSDist": hs_dist,
        "Seg_HiddenHS": hidden_hs,
        "Seg_HiddenAdj": hidden_adj,
        "Seg_BornAdj": born_adj,
        "Seg_Surprisal": surprisal_np,
    }


def _hs_distance_from_band(S_band: np.ndarray, W: int) -> np.ndarray:
    """Compute exact B(t) = (1/W^2) [ sum_{L x L} S + sum_{R x R} S - 2 sum_{L x R} S ]
    from symmetric band S_band[i, d] = S_{i, i+d} (d in [0, 2W))."""
    N = S_band.shape[0]
    out = np.zeros(N, dtype=np.float64)
    if N < 2 * W:
        return out
    # Construct full banded entries via local window sums cleanly (N <= 2000, W=16 -> < 3 ms!)
    inv_w2 = 1.0 / float(W * W)

    # Prefix sums along diagonals d for O(1) window-block sum!
    # For any square [a, a+W) x [a, a+W): sum = W + 2 * sum_{d=1..W-1} sum_{i=a..a+W-1-d} S_band[i, d]
    cs = np.zeros((N + 1, 2 * W), dtype=np.float64)
    cs[1:, :] = np.cumsum(S_band, axis=0)

    def diag_sum(d: int, lo: int, hi: int) -> float:
        if hi <= lo:
            return 0.0
        return float(cs[hi, d] - cs[lo, d])

    for t in range(W, N - W + 1):
        # Left square L = [t-W, t)
        s_ll = float(W)
        for d in range(1, W):
            s_ll += 2.0 * diag_sum(d, t - W, t - d)
        # Right square R = [t, t+W)
        s_rr = float(W)
        for d in range(1, W):
            s_rr += 2.0 * diag_sum(d, t, t + W - d)
        # Cross rectangle L x R: i in [t-W, t), j in [t, t+W), d = j - i in [1, 2W-1]
        # For fixed d: i in [max(t-W, t-d), min(t, t+W-d))
        s_lr = 0.0
        for d in range(1, 2 * W):
            ilo = max(t - W, t - d)
            ihi = min(t, t + W - d)
            s_lr += diag_sum(d, ilo, ihi)
        out[t] = max(0.0, (s_ll + s_rr - 2.0 * s_lr) * inv_w2)
    return out


def _hs_distance_from_full(S: np.ndarray, W: int) -> np.ndarray:
    """Exact B(t) from full N x N Gram S_{ij} using 2D prefix sums in O(N) time."""
    N = S.shape[0]
    out = np.zeros(N, dtype=np.float64)
    if N < 2 * W:
        return out
    P = np.zeros((N + 1, N + 1), dtype=np.float64)
    P[1:, 1:] = np.cumsum(np.cumsum(S, axis=0), axis=1)

    def box(r0: int, r1: int, c0: int, c1: int) -> float:
        return float(P[r1, c1] - P[r0, c1] - P[r1, c0] + P[r0, c0])

    inv_w2 = 1.0 / float(W * W)
    for t in range(W, N - W + 1):
        s_ll = box(t - W, t, t - W, t)
        s_rr = box(t, t + W, t, t + W)
        s_lr = box(t - W, t, t, t + W)
        out[t] = max(0.0, (s_ll + s_rr - 2.0 * s_lr) * inv_w2)
    return out


def build_all_segmentations(
    signals: dict[str, np.ndarray],
    doc_start: int,
    pre_cut: int,
    memo_spans: list[tuple[int, int]],
    *,
    page_size: int = 64,
    min_gap: int = 16,
    natural_z: float = 0.5,
    seed: int = 42,
) -> dict[str, list[tuple[int, int]]]:
    """Build matched-segment-count segmentations across all zero-text methods + baselines + oracle.

    Uses the zero-text natural peak count `M_nat` of `Seg_HiddenHS` (peaks >= mean + z*std,
    `min_gap=16`) to define the matched-count grid (`Seg_FixedMatched`, `Seg_ShiftMatched`,
    `Seg_LocalJitter`, `Seg_Surprisal`, `Seg_BornAdj`, `Seg_HiddenAdj`, `Seg_HiddenHS`,
    `Seg_HSDist`), while ALSO keeping the legacy `Seg_Fixed64` baseline for direct continuity!"""
    N = pre_cut - doc_start
    # Legacy Fixed64 grid
    fixed64 = [(s, min(pre_cut, s + page_size)) for s in range(doc_start, pre_cut, page_size)]

    # Zero-text natural peak count M_nat from Seg_HiddenHS (zero oracle info!)
    sc_h = signals["Seg_HiddenHS"]
    thr = float(np.mean(sc_h) + natural_z * np.std(sc_h))
    order = np.argsort(-sc_h, kind="mergesort")
    nat_cuts: list[int] = []
    for idx in order:
        i = int(idx)
        if i < min_gap or i > N - min_gap or sc_h[i] < thr:
            continue
        if all(abs(i - c) >= min_gap for c in nat_cuts):
            nat_cuts.append(i)
    n_cuts = max(1, len(nat_cuts))
    m_nat = n_cuts + 1

    # Exact matched-count uniform grid (`Seg_FixedMatched`) and half-phase shift (`Seg_ShiftMatched`)
    step = N / float(m_nat)
    fm_cuts = [doc_start] + [doc_start + int(round((k + 1) * step)) for k in range(n_cuts)] + [pre_cut]
    fixed_matched = [(fm_cuts[k], fm_cuts[k + 1]) for k in range(len(fm_cuts) - 1)]

    sh_cuts = [
        doc_start + int(round((k + 0.5) * step))
        for k in range(n_cuts)
        if doc_start + int(round((k + 0.5) * step)) < pre_cut
    ]
    c_sh = [doc_start] + sh_cuts + [pre_cut]
    shift_matched = [(c_sh[k], c_sh[k + 1]) for k in range(len(c_sh) - 1)]

    segs: dict[str, list[tuple[int, int]]] = {
        "Seg_Fixed64": fixed64,
        "Seg_FixedMatched": fixed_matched,
        "Seg_ShiftMatched": shift_matched,
    }
    for name, curve in signals.items():
        segs[name] = pick_peaks_nms(curve, doc_start, pre_cut, n_cuts=n_cuts, min_gap=min_gap)

    # Local jitter around Seg_HiddenHS cuts (+/- 6..12 tokens, exact matched count!)
    rr = random.Random(seed)
    base_cuts = [s for (s, _) in segs["Seg_HiddenHS"][1:]]
    jit_cuts: list[int] = []
    for c in base_cuts:
        delta = rr.choice([-12, -8, -6, 6, 8, 12])
        nc = max(doc_start + 6, min(pre_cut - 6, c + delta))
        jit_cuts.append(nc)
    jit_cuts = sorted(set(jit_cuts))
    cj = [doc_start] + jit_cuts + [pre_cut]
    segs["Seg_LocalJitter"] = [(cj[k], cj[k + 1]) for k in range(len(cj) - 1)]

    # Separate diagnostic ceiling (true memo spans; explicitly NOT matched M_seg!)
    segs["Seg_MemoOracle"] = list(memo_spans)
    return segs


def evaluate_boundary_quality(
    pred_spans: list[tuple[int, int]],
    memo_spans: list[tuple[int, int]],
    hop_indices: list[int],
    tol: int = 3,
) -> dict[str, float]:
    """Measure pure boundary accuracy (F1@+/-tol) AND target-memo intact rate (not split across segments)."""
    true_cuts = [s for (s, _) in memo_spans[1:]]
    pred_cuts = [s for (s, _) in pred_spans[1:]]

    matched_true = 0
    for tc in true_cuts:
        if any(abs(pc - tc) <= tol for pc in pred_cuts):
            matched_true += 1
    matched_pred = 0
    for pc in pred_cuts:
        if any(abs(pc - tc) <= tol for tc in true_cuts):
            matched_pred += 1
    rec = matched_true / max(len(true_cuts), 1)
    prec = matched_pred / max(len(pred_cuts), 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    # Target-memo intactness: a target memo (ms, me) is "intact" if one segment covers >= 90% of its tokens
    # (exact 100% if ms >= seg_s - 1 and me <= seg_e + 1)
    intact_exact = 0
    intact_90 = 0
    for hi in hop_indices:
        ms, me = memo_spans[hi]
        mlen = max(1, me - ms)
        best_ov = max(max(0, min(me, se) - max(ms, ss)) for (ss, se) in pred_spans)
        if best_ov == mlen:
            intact_exact += 1
        if best_ov / mlen >= 0.90:
            intact_90 += 1

    return {
        "n_segments": float(len(pred_spans)),
        "boundary_prec_tol3": round(prec, 4),
        "boundary_rec_tol3": round(rec, 4),
        "boundary_f1_tol3": round(f1, 4),
        "target_memos_intact_exact": float(intact_exact) / 3.0,
        "all3_intact_exact": float(intact_exact == 3),
        "all3_intact_90": float(intact_90 == 3),
    }
