"""Phase 0B-Mech (7-Contrast Oracle Isolation Panel) + Clean-Desk Multi-Hop Wavefront Relay.

Implements:
  1. Dedicated vectorized GQA-native SDPA hook (`trackb_sdpa`) supporting:
     - 4D causal prefill isolation (`Fresh_Orig`)
     - Hard block masking (`Stale_Orig`)
     - Exact physical gather with ORIGINAL RoPE `position_ids` INCLUDING continuation tokens (`M2`!)
     - Single-pass Q2/Q3 suffix radar (`Q_len >= 1`) for fast multi-hop wavefront relay
  2. Full 7-contrast oracle-3-memo isolation panel (`M1..M7`) independent of any scout.
  3. Pure-Physics `sharpness^4` Multi-Hop Wavefront Relay (`Relay_CleanDesk`):
     - Zero text inspection, zero regex, zero neural networks, zero training!
     - Wave 1: Question suffix -> Q2+Q3 radar -> Hop 1 segment `s_1`
     - Wave 2: Exact token IDs of `s_1` echoed against cached `past_doc` (excluding `{s_1}`)
       -> `sharpness^4` unicity coupling kills boilerplate words & locks onto unique Director -> Hop 2 segment `s_2`
     - Wave 3: Exact token IDs of `s_2` echoed against cached `past_doc` (excluding `{s_1, s_2}`)
       -> `sharpness^4` locks onto unique Port -> Hop 3 segment `s_3`
     - Clean-Desk Solve: Compact ONLY `{s_1, s_2, s_3}` in original document order + question -> decode!
"""
from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from trackb_prose_relay_v1.worlds import (
    DEMO_PROSE_REPL,
    DEMO_PROSE_STD,
    SYS_PROSE,
    parse_prose3_strict,
    prepare_rendered_prompt,
)

EVICT_HARD = -1e4


@dataclass
class TrackBSDPAState:
    active: bool = False
    radar_layers: set[int] = field(default_factory=set)
    kv_pre_len: int = 0
    num_blocks: int = 0
    tok_to_block: torch.Tensor | None = None
    radar_q_offset: int = 0
    bias_tensor: torch.Tensor | None = None
    prefill_4d_mask: torch.Tensor | None = None
    radar_obs: dict[int, torch.Tensor] = field(default_factory=dict)

    def reset(self) -> None:
        self.active = False
        self.radar_layers = set()
        self.kv_pre_len = 0
        self.num_blocks = 0
        self.tok_to_block = None
        self.radar_q_offset = 0
        self.bias_tensor = None
        self.prefill_4d_mask = None
        self.radar_obs = {}


TB_ST = TrackBSDPAState()
TB_ATTN_NAME = "trackb_prose_sdpa"


def _to_additive(mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return torch.where(
            mask.to(device),
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), float("-inf"), dtype=dtype, device=device),
        )
    return mask.to(device=device, dtype=dtype)


def _rect_causal_mask(pre_len: int, q_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t_k = pre_len + q_len
    i_idx = torch.arange(q_len, device=device).unsqueeze(1)
    j_idx = torch.arange(t_k, device=device).unsqueeze(0)
    return torch.where(
        j_idx <= (pre_len + i_idx),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), float("-inf"), dtype=dtype, device=device),
    ).view(1, 1, q_len, t_k)


def trackb_prose_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    st = TB_ST
    lidx = getattr(module, "layer_idx", -1)
    B, H_q, Q_len, D = query.shape
    H_kv = key.shape[1]
    ng = getattr(module, "num_key_value_groups", max(1, H_q // max(H_kv, 1)))
    T_k = int(key.shape[2])

    if (
        st.active
        and lidx in st.radar_layers
        and st.tok_to_block is not None
        and st.num_blocks > 0
        and T_k >= st.kv_pre_len
    ):
        q_off = int(st.radar_q_offset)
        if 0 <= q_off < Q_len:
            q_sub = query[:, :, q_off:, :]
            L_r = int(q_sub.shape[2])
            aw = torch.bmm(
                q_sub.reshape(B * H_kv, ng * L_r, D),
                key.reshape(B * H_kv, T_k, D).transpose(1, 2),
            ).reshape(B, H_q, L_r, T_k) * scaling
            if attention_mask is not None:
                aw = aw + _to_additive(attention_mask[:, :, q_off : q_off + L_r, :T_k], aw.dtype, aw.device)
            elif L_r > 1:
                aw = aw + _rect_causal_mask(T_k - L_r, L_r, aw.dtype, aw.device)
            aw_f = aw.float()
            if st.bias_tensor is not None:
                aw_f = aw_f.clone()
                aw_f[:, :, :, : st.kv_pre_len] = aw_f[:, :, :, : st.kv_pre_len] + st.bias_tensor.to(
                    device=aw_f.device, dtype=torch.float32
                )
            lse = torch.logsumexp(aw_f, dim=-1, keepdim=True)
            aw_pre = aw_f[:, :, :, : st.kv_pre_len]
            obs_full = torch.full((B, H_q, L_r, st.num_blocks + 1), -1e9, dtype=torch.float32, device=aw.device)
            idx = st.tok_to_block.view(B, 1, 1, st.kv_pre_len).expand(B, H_q, L_r, st.kv_pre_len)
            obs_full.scatter_reduce_(3, idx, aw_pre, reduce="amax", include_self=True)
            st.radar_obs[lidx] = torch.exp(obs_full[:, :, :, 1:] - lse).detach()

    em = attention_mask[:, :, :, :T_k] if attention_mask is not None else None
    if st.active and Q_len > 1 and st.prefill_4d_mask is not None:
        if em is None:
            causal = torch.triu(
                torch.full((1, 1, Q_len, T_k), float("-inf"), dtype=query.dtype, device=query.device),
                diagonal=1,
            )
            em = causal.expand(B, 1, Q_len, T_k) + st.prefill_4d_mask.to(device=query.device, dtype=query.dtype)
        else:
            em = _to_additive(em, query.dtype, query.device) + st.prefill_4d_mask.to(device=query.device, dtype=query.dtype)
    elif st.active and st.bias_tensor is not None and T_k >= st.kv_pre_len:
        if em is None:
            if Q_len > 1:
                em = _rect_causal_mask(T_k - Q_len, Q_len, query.dtype, query.device).expand(B, 1, Q_len, T_k).clone()
            else:
                em = torch.zeros((B, 1, 1, T_k), dtype=query.dtype, device=query.device)
        else:
            em = _to_additive(em, query.dtype, query.device).clone()
        em[:, :, :, : st.kv_pre_len] = em[:, :, :, : st.kv_pre_len] + st.bias_tensor.to(device=query.device, dtype=em.dtype)

    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=em, dropout_p=0.0, scale=scaling,
        is_causal=(em is None and Q_len > 1), enable_gqa=(ng > 1),
    )
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def attach_trackb_sdpa(model: nn.Module) -> Iterator[None]:
    if TB_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(TB_ATTN_NAME, trackb_prose_sdpa)
    if TB_ATTN_NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(TB_ATTN_NAME, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    prev = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = TB_ATTN_NAME
    TB_ST.reset()
    try:
        yield
    finally:
        TB_ST.reset()
        if prev is not None:
            model.config._attn_implementation = prev


def get_eos_ids(model: nn.Module, tok: Any) -> set[int]:
    eos = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    for src in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        ce = getattr(src, "eos_token_id", None) if src is not None else None
        if ce is not None:
            eos |= ({ce} if isinstance(ce, int) else set(ce))
    return {int(x) for x in eos if x is not None}


def build_4d_iso_mask(spans: list[tuple[int, int]], keep_set: set[int], pre_cut: int, device: torch.device) -> torch.Tensor:
    p4 = torch.zeros((1, 1, pre_cut, pre_cut), dtype=torch.float32, device=device)
    q_idx = torch.arange(pre_cut, device=device).unsqueeze(1)
    k_idx = torch.arange(pre_cut, device=device).unsqueeze(0)
    ev = torch.zeros(pre_cut, dtype=torch.bool, device=device)
    for bi, (s, e) in enumerate(spans):
        if bi not in keep_set:
            ev[s:e] = True
    ret = ~ev
    p4[0, 0][ret.unsqueeze(1) & ev.unsqueeze(0) & (k_idx < q_idx)] = float("-inf")
    return p4


def build_retained_indices(spans: list[tuple[int, int]], pre_cut: int, keep_set: set[int]) -> list[int]:
    ev = [False] * pre_cut
    for bi, (s, e) in enumerate(spans):
        if bi not in keep_set:
            for t in range(max(0, s), min(pre_cut, e)):
                ev[t] = True
    return [t for t in range(pre_cut) if not ev[t]]


def _decode_from_logits(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    first_logits: torch.Tensor,
    past: DynamicCache,
    max_new: int,
    *,
    next_pos: int | None = None,
    bias_tensor: torch.Tensor | None = None,
    pre_cut: int = 0,
) -> tuple[str, list[int], bool]:
    dev = first_logits.device
    nxt = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt[0, 0].item())]
    fin = gen[0] in eos_ids
    cur_pos = next_pos
    for _ in range(max_new - 1):
        if fin:
            break
        kwargs: dict[str, Any] = {"input_ids": nxt, "past_key_values": past, "use_cache": True}
        if cur_pos is not None:
            kwargs["position_ids"] = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
            cur_pos += 1
        if bias_tensor is not None:
            TB_ST.active = True
            TB_ST.kv_pre_len = pre_cut
            TB_ST.bias_tensor = bias_tensor
        out = model(**kwargs)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt[0, 0].item())
        gen.append(tid)
        if tid in eos_ids:
            fin = True
    TB_ST.reset()
    pre_eos = []
    for t in gen:
        if t in eos_ids:
            break
        pre_eos.append(t)
    return tok.decode(pre_eos, skip_special_tokens=True), gen, fin


# ==============================================================================
# PART 1: PHASE 0B-MECH — CONTROLLED 7-CONTRAST ORACLE-3-MEMO ISOLATION PANEL
# ==============================================================================


@torch.no_grad()
def run_mech_arms_for_twin(
    model: nn.Module,
    tok: Any,
    item: dict[str, Any],
    *,
    max_new: int = 26,
) -> dict[str, dict[str, Any]]:
    """Run all M1..M7 controlled oracle-3-memo arms on one counterfactual twin (zero scout!)."""
    dev = next(model.parameters()).device
    eos_ids = get_eos_ids(model, tok)
    blocks = item["blocks_headers"]
    hops = set(item["hops"])
    q = item["question"]

    prep_std = prepare_rendered_prompt(tok, blocks, q, sep="\n\n", sys_p=SYS_PROSE, demos=DEMO_PROSE_STD)
    prep_repl = prepare_rendered_prompt(tok, blocks, q, sep="\n\n", sys_p=SYS_PROSE, demos=DEMO_PROSE_REPL)

    results: dict[str, dict[str, Any]] = {}

    def _run_stale_or_fresh_orig(prep: dict[str, Any], isolated: bool) -> dict[str, Any]:
        ids = prep["ids"]
        spans = prep["memo_spans"]
        pre_cut = prep["pre_cut"]
        T = len(ids)
        full_ids = torch.tensor([ids], dtype=torch.long, device=dev)

        TB_ST.reset()
        if isolated:
            TB_ST.active = True
            TB_ST.prefill_4d_mask = build_4d_iso_mask(spans, hops, pre_cut, dev)
        out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
        past = out_p.past_key_values
        TB_ST.reset()

        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for bi, (s, e) in enumerate(spans):
            if bi not in hops:
                bt[0, 0, 0, s:e] = EVICT_HARD
        TB_ST.active = True
        TB_ST.kv_pre_len = pre_cut
        TB_ST.bias_tensor = bt
        q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
        out_q = model(input_ids=full_ids[:, pre_cut:], past_key_values=past, position_ids=q_pos, use_cache=True)
        txt, gen, fin = _decode_from_logits(
            model, tok, eos_ids, out_q.logits, out_q.past_key_values, max_new,
            next_pos=T, bias_tensor=bt, pre_cut=pre_cut,
        )
        p = parse_prose3_strict(txt, item)
        p["text"] = txt
        p["eos_hit"] = fin
        return p

    def _run_gathered(prep: dict[str, Any], orig_positions: bool, extra_indices: list[int] | None = None, sep_ids: list[int] | None = None) -> dict[str, Any]:
        ids = prep["ids"]
        spans = prep["memo_spans"]
        pre_cut = prep["pre_cut"]
        T = len(ids)

        if extra_indices is not None:
            keep_pos = sorted(set(build_retained_indices(spans, pre_cut, hops)) | set(extra_indices))
        else:
            keep_pos = build_retained_indices(spans, pre_cut, hops)

        if sep_ids is not None:
            # Build scaffold + kept blocks separated by explicit `sep_ids` (M4)
            doc_start = prep["doc_start"]
            toks_out = list(ids[:doc_start])
            for idx_k, hi in enumerate(sorted(hops)):
                if idx_k > 0:
                    toks_out.extend(sep_ids)
                s, e = spans[hi]
                toks_out.extend(ids[s:e])
            toks_out.extend(ids[pre_cut:])
            g_ids = torch.tensor([toks_out], dtype=torch.long, device=dev)
            pos_t = None
            next_pos = None
        else:
            all_pos = keep_pos + list(range(pre_cut, T))
            toks_out = [ids[i] for i in all_pos]
            g_ids = torch.tensor([toks_out], dtype=torch.long, device=dev)
            if orig_positions:
                pos_t = torch.tensor([all_pos], dtype=torch.long, device=dev)
                next_pos = T  # Exact original continuation RoPE position_ids! (Astra M2)
            else:
                pos_t = None
                next_pos = None

        TB_ST.reset()
        kwargs: dict[str, Any] = {"input_ids": g_ids, "use_cache": True}
        if pos_t is not None:
            kwargs["position_ids"] = pos_t
        out = model(**kwargs)
        txt, gen, fin = _decode_from_logits(
            model, tok, eos_ids, out.logits, out.past_key_values, max_new, next_pos=next_pos
        )
        p = parse_prose3_strict(txt, item)
        p["text"] = txt
        p["eos_hit"] = fin
        p["input_len"] = len(toks_out)
        return p

    # Dense full document baseline
    TB_ST.reset()
    full_t = torch.tensor([prep_std["ids"]], dtype=torch.long, device=dev)
    out_d = model(input_ids=full_t, use_cache=True)
    txt_d, _, fin_d = _decode_from_logits(model, tok, eos_ids, out_d.logits, out_d.past_key_values, max_new)
    pd = parse_prose3_strict(txt_d, item)
    pd["text"] = txt_d; pd["eos_hit"] = fin_d
    results["Dense_Full"] = pd

    # M1: Stale_Orig vs Fresh_Orig (Standard Demos)
    results["M1_Stale_Orig"] = _run_stale_or_fresh_orig(prep_std, isolated=False)
    results["M1_Fresh_Orig"] = _run_stale_or_fresh_orig(prep_std, isolated=True)

    # M2: Fresh_Orig (4D mask) vs Gathered_Fresh_OrigPos (exact original RoPE IDs incl. continuation!)
    results["M2_Gathered_OrigPos"] = _run_gathered(prep_std, orig_positions=True)

    # M3: Gathered_Fresh_OrigPos vs Gathered_Fresh_Compact (exact same tokens, compacted positions)
    results["M3_Gathered_Compact"] = _run_gathered(prep_std, orig_positions=False)

    # M4: Compact_InvisibleGapSlots (compact raw tokens without restoring "\n\n" between separated memos)
    #     vs Compact_VisibleSep (explicit "\n\n" between the 3 memos at matched positions)
    sep_nn = tok.encode("\n\n", add_special_tokens=False)
    # Strip the inter-memo separator tokens between the 3 memos vs keep explicit "\n\n"
    results["M4_Compact_NoSep"] = _run_gathered(prep_std, orig_positions=False, sep_ids=[])
    results["M4_Compact_VisibleSep"] = _run_gathered(prep_std, orig_positions=False, sep_ids=sep_nn)

    # M5 & M6: Complete Oracle Memos vs + Dangling Filler Fragments (10-tok truncated mid-clause)
    #          vs + Matched-Length Coherent Complete Filler Sentences!
    non_hops = [i for i in range(len(blocks)) if i not in hops]
    dangling_idxs: list[int] = []
    coherent_idxs: list[int] = []
    # Pick 3 filler blocks: take mid-block broken 14-token slices for dangling; take 1 complete filler of matched total token count for coherent
    for nh in non_hops[:3]:
        s, e = prep_std["memo_spans"][nh]
        mid = s + max(2, (e - s) // 3)
        dangling_idxs.extend(range(mid, min(e, mid + 14)))
    target_extra_len = len(dangling_idxs)
    for nh in non_hops[3:]:
        s, e = prep_std["memo_spans"][nh]
        if len(coherent_idxs) < target_extra_len:
            coherent_idxs.extend(range(s, min(e, s + (target_extra_len - len(coherent_idxs)))))
        if len(coherent_idxs) >= target_extra_len:
            break
    results["M5_Oracle_Plus_DanglingFrag"] = _run_gathered(prep_std, orig_positions=False, extra_indices=dangling_idxs)
    results["M6_Oracle_Plus_CoherentFiller"] = _run_gathered(prep_std, orig_positions=False, extra_indices=coherent_idxs)

    # M7: Replacement Demos crossed with Stale_Orig & Fresh_Orig & Compact
    results["M7_ReplDemo_Stale_Orig"] = _run_stale_or_fresh_orig(prep_repl, isolated=False)
    results["M7_ReplDemo_Fresh_Orig"] = _run_stale_or_fresh_orig(prep_repl, isolated=True)
    results["M7_ReplDemo_Compact"] = _run_gathered(prep_repl, orig_positions=False)

    return results


# ==============================================================================
# PART 2: PURE-PHYSICS SHARPNESS^4 MULTI-HOP WAVEFRONT RELAY + CLEAN DESK
# ==============================================================================


def _sharpness(vec: list[float], pad: int = 0) -> float:
    n = len(vec)
    if n <= 1:
        return 0.0
    top = max(vec)
    if top <= 1e-12:
        return 0.0
    p_star = next(i for i, v in enumerate(vec) if top - v <= 1e-12)
    second = max((v for j, v in enumerate(vec) if abs(j - p_star) > pad), default=0.0)
    return max(0.0, min(1.0, (top - second) / (top + 1e-12)))


@torch.no_grad()
def _wavefront_radar_step(
    model: nn.Module,
    past_doc: DynamicCache,
    probe_ids: torch.Tensor,          # [1, L_p]
    spans: list[tuple[int, int]],
    pre_cut: int,
    q2_layers: list[int],
    excluded_segments: set[int],
    *,
    sharpness_pad: int = 0,
    top_k_select: int = 1,
) -> tuple[list[int], list[float]]:
    """Run ONE vectorized `Q_len = L_p` pure-geometry radar probe against cached `past_doc`
    (without mutating `past_doc`!). Applies exact baseline-centered `sharpness^4` unicity coupling
    so boilerplate tokens hitting many segments cancel to ~0 while unique linking entities lock cleanly."""
    dev = probe_ids.device
    nb = len(spans)
    L_p = int(probe_ids.shape[1])

    # Clone lightweight views of `past_doc` so `past_doc` stays 100% immutable across waves!
    # Wait: DynamicCache.update concatenates into layers, so copy only layer tensors (or crop after!).
    # Cropping after the single forward pass is O(1) zero-copy!
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    TB_ST.reset()
    TB_ST.active = True
    TB_ST.kv_pre_len = pre_cut
    TB_ST.num_blocks = nb
    TB_ST.tok_to_block = t2b
    TB_ST.radar_q_offset = 0
    TB_ST.radar_layers = set(q2_layers)
    # Mask already-visited segments BEFORE softmax so Wave 2/3 probes cannot self-copy!
    if excluded_segments:
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for bi in excluded_segments:
            s, e = spans[bi]
            bt[0, 0, 0, s:e] = EVICT_HARD
        TB_ST.bias_tensor = bt
    else:
        TB_ST.bias_tensor = None

    pos_ids = torch.arange(pre_cut, pre_cut + L_p, dtype=torch.long, device=dev).unsqueeze(0)
    model(input_ids=probe_ids, past_key_values=past_doc, position_ids=pos_ids, use_cache=True)
    # Single CPU transfer for all layers & probe tokens (zero per-token sync overhead!)
    obs_np = torch.stack([TB_ST.radar_obs[l][0] for l in q2_layers], dim=0).cpu().numpy()  # [n_q2, H_q, L_p, nb]
    TB_ST.reset()
    # Immediately crop `past_doc` back to exact `pre_cut` (O(1), zero clone overhead!)
    past_doc.crop(-L_p)

    # Pure-physics vectorized EMA + Hill-gated `sharpness^4` resonance energy integration!
    # Zero text, zero regex!
    # - Boilerplate words matching multiple segments get sharpness ≈ 0 -> g = sh^4 ≈ 0.
    # - Noise-floor tokens get Hill activation a = (m*g)^2 / ((m*g)^2 + c0^2) ≈ 0.
    # - Integrating E_b = sum_u a(u)*g(u)*c_b(u) is position-invariant across the probe segment
    #   and immune to late punctuation/recency tokens decaying an earlier entity lock!
    import numpy as np

    b2 = obs_np[:, :, 0, :].copy()
    energy = [0.0] * nb
    peak_c = [0.0] * nb
    for u in range(1, L_p):
        m = obs_np[:, :, u, :]
        ev = np.maximum(0.0, m - b2).mean(axis=1, dtype=np.float64).mean(axis=0).tolist()
        b2 = 0.98 * b2 + 0.02 * m
        avail = [ev[i] for i in range(nb) if i not in excluded_segments]
        if not avail:
            continue
        mn = min(avail)
        c = [0.0 if i in excluded_segments else max(0.0, ev[i] - mn) for i in range(nb)]
        mc = max(c)
        sh = _sharpness(c, pad=sharpness_pad)
        g = sh**4
        eff = mc * g
        act = (eff * eff) / (eff * eff + 0.015**2) if eff > 0.0 else 0.0
        if act > 0.0:
            for bi in range(nb):
                if bi not in excluded_segments:
                    energy[bi] += act * g * c[bi]
                    if c[bi] > peak_c[bi]:
                        peak_c[bi] = c[bi]

    cands = [i for i in range(nb) if i not in excluded_segments]
    cands.sort(key=lambda i: (energy[i], peak_c[i], -i), reverse=True)
    return cands[:top_k_select], energy


@torch.no_grad()
def run_clean_desk_wavefront_relay(
    model: nn.Module,
    tok: Any,
    prep: dict[str, Any],
    item: dict[str, Any],
    spans: list[tuple[int, int]],
    past_doc: DynamicCache,
    q2_layers: list[int],
    *,
    n_hops: int = 3,
    neighbor_pad: int = 0,
    wave_branch: int = 1,
    max_new: int = 26,
) -> dict[str, Any]:
    """Execute Pure-Physics `sharpness^4` 3-Hop Wavefront Relay + Clean-Desk Prefill Solve.
    `wave_branch=1`: strict 3-segment chain (1 -> 1 -> 1).
    `wave_branch=2`: 2-branch pure-physics wavefront (1 -> 2 -> 2, total <= 5 segments)."""
    dev = next(model.parameters()).device
    eos_ids = get_eos_ids(model, tok)
    ids = prep["ids"]
    pre_cut = prep["pre_cut"]
    nb = len(spans)

    selected_cores: list[int] = []
    frontier: list[int] = []
    excluded: set[int] = set()

    # Wave 1: Question suffix -> Hop 1 segment (top-1)
    q_ids = torch.tensor([ids[pre_cut:]], dtype=torch.long, device=dev)
    w1, _ = _wavefront_radar_step(
        model, past_doc, q_ids, spans, pre_cut, q2_layers, excluded,
        sharpness_pad=neighbor_pad, top_k_select=1,
    )
    if w1:
        selected_cores.append(w1[0])
        frontier = [w1[0]]
        excluded.add(w1[0])

    # Waves 2 .. n_hops: Exact token IDs of frontier segment(s) -> next linked segment(s)!
    for wave_idx in range(1, n_hops):
        if not frontier or len(excluded) >= nb:
            break
        next_frontier: list[int] = []
        k_pick = wave_branch if wave_idx == 1 else 1
        for src_seg in frontier:
            s_lo = spans[max(0, src_seg - neighbor_pad)][0]
            s_hi = spans[min(nb - 1, src_seg + neighbor_pad)][1]
            probe_toks = ids[s_lo:s_hi]
            if not probe_toks:
                continue
            probe_t = torch.tensor([probe_toks], dtype=torch.long, device=dev)
            excl_wave = set()
            for c in selected_cores:
                for dp in range(-neighbor_pad, neighbor_pad + 1):
                    if 0 <= c + dp < nb:
                        excl_wave.add(c + dp)
            wn, _ = _wavefront_radar_step(
                model, past_doc, probe_t, spans, pre_cut, q2_layers, excl_wave,
                sharpness_pad=neighbor_pad, top_k_select=k_pick,
            )
            for cand in wn:
                if cand not in excluded:
                    selected_cores.append(cand)
                    excluded.add(cand)
                    next_frontier.append(cand)
        frontier = next_frontier

    # Expand kept segments by neighbor_pad (0 for clean boundary segments, 1 for blind fixed grids if configured)
    kept_segs: set[int] = set()
    for c in selected_cores:
        for dp in range(-neighbor_pad, neighbor_pad + 1):
            if 0 <= c + dp < nb:
                kept_segs.add(c + dp)

    # Clean-Desk Solve: exact token compaction in original document order (zero retokenization!)
    ret_idxs = build_retained_indices(spans, pre_cut, kept_segs)
    compact_ids = [ids[i] for i in ret_idxs] + ids[pre_cut:]
    c_t = torch.tensor([compact_ids], dtype=torch.long, device=dev)
    TB_ST.reset()
    out_c = model(input_ids=c_t, use_cache=True)
    txt, gen, fin = _decode_from_logits(model, tok, eos_ids, out_c.logits, out_c.past_key_values, max_new)
    parsed = parse_prose3_strict(txt, item)

    # Measure true 3-hop coverage of retained token indices against oracle memo spans!
    ret_set = set(ret_idxs)
    hop_covs = []
    for hi in item["hops"]:
        ms, me = prep["memo_spans"][hi]
        mlen = max(1, me - ms)
        cov = sum(1 for t in range(ms, me) if t in ret_set) / mlen
        hop_covs.append(round(cov, 4))

    return {
        **parsed,
        "text": txt,
        "eos_hit": fin,
        "selected_cores": selected_cores,
        "kept_segments": sorted(kept_segs),
        "retained_doc_tokens": len(ret_idxs) - prep["doc_start"],
        "total_doc_tokens": pre_cut - prep["doc_start"],
        "hop_token_coverages": hop_covs,
        "all3_hops_covered_80": bool(all(c >= 0.80 for c in hop_covs)),
        "all3_hops_covered_100": bool(all(c >= 0.999 for c in hop_covs)),
    }


@torch.no_grad()
def run_yoked_random_clean_desk(
    model: nn.Module,
    tok: Any,
    prep: dict[str, Any],
    item: dict[str, Any],
    spans: list[tuple[int, int]],
    target_n_segs: int,
    target_doc_toks: int,
    seed: int,
    *,
    max_new: int = 26,
) -> dict[str, Any]:
    """Variable-length matched-budget random segment subset control (Astra §3.2)."""
    dev = next(model.parameters()).device
    eos_ids = get_eos_ids(model, tok)
    ids = prep["ids"]
    pre_cut = prep["pre_cut"]
    nb = len(spans)
    k = min(nb, max(1, target_n_segs))
    rr = random.Random(seed)
    cands = [sorted(rr.sample(range(nb), k)) for _ in range(32)]
    best = min(
        cands,
        key=lambda cs: abs((len(build_retained_indices(spans, pre_cut, set(cs))) - prep["doc_start"]) - target_doc_toks),
    )
    ret_idxs = build_retained_indices(spans, pre_cut, set(best))
    compact_ids = [ids[i] for i in ret_idxs] + ids[pre_cut:]
    c_t = torch.tensor([compact_ids], dtype=torch.long, device=dev)
    TB_ST.reset()
    out_c = model(input_ids=c_t, use_cache=True)
    txt, _, fin = _decode_from_logits(model, tok, eos_ids, out_c.logits, out_c.past_key_values, max_new)
    parsed = parse_prose3_strict(txt, item)
    return {
        **parsed,
        "text": txt,
        "eos_hit": fin,
        "kept_segments": best,
        "retained_doc_tokens": len(ret_idxs) - prep["doc_start"],
    }
