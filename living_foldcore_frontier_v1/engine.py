"""Unified Living FoldCore Working Memory Engine (Physical Persistent Hot-Slot KV Gather,
Zero-Loop 3D-BMM GQA-Native Q2/Q3 K-Only Radar, Refractory Cold-Challenger Cursor,
Hierarchical Coupled Cross-Band Resonance, and Startup Dev Parity Matrix).

All deterministic physics constants are fixed prior to confirmatory lock and exported in
CONTROLLER_CONSTANTS for provenance verification.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

CONTROLLER_CONSTANTS: dict[str, Any] = {
    "cap_log": math.log(16.0),
    "evict_bias": -1e4,
    "base_ema_keep": 0.98,
    "base_ema_new": 0.02,
    "active_thresh": 0.05,
    "eps_rel": 0.05,
    "eps_abs": 0.02,
    # Anchor (Q2 listen)
    "q2_c0": 0.015,
    "q2_sh_pow": 4,
    "q2_rho_max": 0.50,
    "q2_inj_anchor": 2500.0,
    "q2_inj_f3": 1500.0,
    # Living Cursor (Q2 mid-generation, dK/dt != 0)
    "cursor_wake_ratio": 0.30,
    "cursor_c0": 0.015,
    "cursor_sh_pow": 4,
    "cursor_rho_max": 0.85,
    "cursor_inj": 4000.0,
    "cursor_refractory_steps": 6,
    # Semantic Band (Q3, exact v2/v3 law) & Hierarchical Coupled Resonance
    "q3_c0": 0.005,
    "q3_rho_max": 0.70,
    "q3_inj": 2000.0,
    "q3_gen_rho_max": 0.05,
    "q3_gen_inj": 300.0,
    "q3_hyst_pow": 3,
    "coupled_q2_pow": 6,
    # Logical radar KV read fraction: |Q2| / (2 * L) = 1/8 = 12.5% (K-only on L/4 layers)
    "logical_q2_radar_kv_fraction": 0.125,
}

CAP_LOG = float(CONTROLLER_CONSTANTS["cap_log"])
EVICT = float(CONTROLLER_CONSTANTS["evict_bias"])


# ==============================================================================
# PURE-PYTHON DETERMINISTIC CONTROLLER KERNELS (UNIT-TESTABLE WITHOUT TORCH)
# ==============================================================================

def sharpness(vec: list[float], pad: int = 0) -> float:
    """Spatial peak-to-sidelobe sharpness outside correlation radius `pad`."""
    n = len(vec)
    if n <= 1:
        return 0.0
    top = max(vec)
    if top <= 1e-12:
        return 0.0
    # Check all indices achieving top (within 1e-12): if any two non-adjacent achieve top, sharpness = 0!
    top_idxs = [i for i, v in enumerate(vec) if top - v <= 1e-12]
    p_star = top_idxs[0]
    second = max((v for j, v in enumerate(vec) if abs(j - p_star) > pad), default=0.0)
    return max(0.0, min(1.0, (top - second) / (top + 1e-12)))


def margin_of(vec: list[float]) -> float:
    if len(vec) <= 1:
        return 0.0
    s = sorted(vec, reverse=True)
    if s[0] < 0.05:
        return 0.0
    return max(0.0, min(1.0, (s[0] - s[1]) / (s[0] + 1e-6)))


def deterministic_argmax(vec: list[float], tie_order: list[int] | None = None) -> tuple[int, bool]:
    """Deterministic argmax avoiding first-slot positional bias on exact ties."""
    mx = max(vec)
    tied = [i for i, v in enumerate(vec) if abs(v - mx) <= 1e-12]
    if len(tied) == 1:
        return tied[0], False
    if tie_order is not None:
        rank = {idx: r for r, idx in enumerate(tie_order)}
        best = min(tied, key=lambda i: rank.get(i, i))
        return best, True
    return tied[0], True


def expand_pad(cores: set[int], nb: int, pad: int) -> set[int]:
    if pad <= 0:
        return set(cores)
    out: set[int] = set()
    for p in cores:
        for dp in range(-pad, pad + 1):
            if 0 <= p + dp < nb:
                out.add(p + dp)
    return out


@dataclass
class LivingCursorState:
    nb: int
    page_neighbor_pad: int = 0
    sharpness_pad: int = 0
    refractory_steps: int = 6
    wake_ratio: float = 0.30
    tie_order: list[int] | None = None
    K_anchor: list[float] = field(init=False)
    K_cursor: list[float] = field(init=False)
    ref_cd: list[int] = field(init=False)
    prev_cur: int | None = None
    anc_q: int | None = None
    ru_q: int | None = None
    demotions: int = 0
    refractory_exclusions: int = 0
    tie_events: int = 0

    def __post_init__(self) -> None:
        self.K_anchor = [0.0] * self.nb
        self.K_cursor = [0.0] * self.nb
        self.ref_cd = [0] * self.nb

    def update_anchor(self, ev: list[float]) -> None:
        mn = min(ev)
        c = [max(0.0, x - mn) for x in ev]
        mc = max(c)
        sh = sharpness(c, self.sharpness_pad)
        g = sh ** 4
        eff = mc * g
        c0 = 0.015
        act = (eff * eff) / (eff * eff + c0 * c0) if eff > 0.0 else 0.0
        rho = 0.50 * act
        self.K_anchor = [
            max(0.0, min(100.0, (1.0 - rho) * k + 2500.0 * act * g * cv))
            for k, cv in zip(self.K_anchor, c)
        ]

    def lock_question_end(self) -> None:
        if max(self.K_anchor) < 0.05:
            self.anc_q = None
            self.ru_q = None
            return
        anc, tie = deterministic_argmax(self.K_anchor, self.tie_order)
        self.anc_q = anc
        if tie:
            self.tie_events += 1
        excl = expand_pad({anc}, self.nb, self.page_neighbor_pad)
        cands = [i for i in range(self.nb) if i not in excl]
        if cands:
            sub_vals = [self.K_anchor[i] for i in cands]
            if self.tie_order is not None:
                cpos = {c: idx for idx, c in enumerate(cands)}
                sub_tie = [cpos[c] for c in self.tie_order if c in cpos]
            else:
                sub_tie = None
            ru_local, tie2 = deterministic_argmax(sub_vals, sub_tie)
            self.ru_q = cands[ru_local]
            if tie2:
                self.tie_events += 1
        else:
            self.ru_q = None

    def current_cursor_core(self) -> int | None:
        if self.anc_q is None:
            return None
        ka_mx = max(self.K_anchor)
        kc_mx = max(self.K_cursor)
        if ka_mx < 0.05 or kc_mx < self.wake_ratio * ka_mx:
            return None
        top, tie = deterministic_argmax(self.K_cursor, self.tie_order)
        if tie:
            self.tie_events += 1
        return top

    def active_cores(self) -> set[int]:
        if self.anc_q is None:
            return set(range(self.nb))
        cores = {self.anc_q}
        cur = self.current_cursor_core()
        if cur is not None:
            cores.add(cur)
        return cores

    def update_cursor(self, ev: list[float]) -> None:
        if self.anc_q is None or max(self.K_anchor) < 0.05:
            return
        mn = min(ev)
        c = [max(0.0, x - mn) for x in ev]
        cur_top = self.current_cursor_core()
        if self.prev_cur is not None and cur_top != self.prev_cur:
            if self.refractory_steps > 0:
                self.ref_cd[self.prev_cur] = self.refractory_steps
            self.demotions += 1
        self.prev_cur = cur_top

        excl_cores = {self.anc_q}
        if cur_top is not None:
            excl_cores.add(cur_top)
        for idx_r in range(self.nb):
            if self.ref_cd[idx_r] > 0:
                excl_cores.add(idx_r)
                self.ref_cd[idx_r] -= 1
                self.refractory_exclusions += 1

        excl = expand_pad(excl_cores, self.nb, self.page_neighbor_pad)
        chal = [c[i] if i not in excl else 0.0 for i in range(self.nb)]
        ch_max = max(chal)
        if ch_max <= 1e-12:
            return
        ch_sh = sharpness(chal, self.sharpness_pad)
        sh_g = ch_sh ** 4
        eff = ch_max * sh_g
        c0 = 0.015
        act = (eff * eff) / (eff * eff + c0 * c0) if eff > 0.0 else 0.0
        rho = 0.85 * act
        self.K_cursor = [
            max(0.0, min(100.0, (1.0 - rho) * self.K_cursor[i] + 4000.0 * act * sh_g * chal[i]))
            for i in range(self.nb)
        ]


def fuse_coupled_bands(k2: list[float], k3: list[float], arm: str) -> tuple[list[float], float]:
    """Cross-band question-end fusion law for F3."""
    if arm == "P3_add":
        return [min(100.0, a + b) for a, b in zip(k2, k3)], 1.0
    if arm == "Q3_hyst":
        return list(k3), 0.0
    if arm == "coupled_raw6":
        m3 = margin_of(k3)
        w2 = (1.0 - m3) ** 6
        return [min(100.0, b + w2 * a) for a, b in zip(k2, k3)], w2
    raise ValueError(f"unknown F3 arm: {arm!r}")


# ==============================================================================
# SHARED ATTENTION KERNEL & PERSISTENT HOT-SLOT PHYSICAL KV BUFFER
# ==============================================================================

class EngineState:
    active: bool = False
    radar_layers: set[int] = set()
    kv_pre_len: int = 0
    num_blocks: int = 0
    tok_to_block: torch.Tensor | None = None
    bias_tensor: torch.Tensor | None = None
    radar_obs: dict[int, torch.Tensor] = {}
    physical_gather: bool = False
    hot_indices: torch.Tensor | None = None
    hot_version: int = 0
    hot_kv: dict[int, list[Any]] = {}
    step_hot_kv_tokens: int = 0
    step_full_kv_tokens: int = 0
    max_hot_buf_bytes: int = 0
    max_backing_kv_bytes: int = 0
    _cur_hot_buf_bytes: int = 0
    _cur_backing_kv_bytes: int = 0
    _hot_cap_headroom: int = 96


ST = EngineState()


def sync_device(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def frontier_unified_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    lidx = getattr(module, "layer_idx", -1)
    B, H_q, Q_len, D = query.shape
    H_kv = key.shape[1]
    ng = getattr(module, "num_key_value_groups", H_q // H_kv)
    T_k = int(key.shape[2])

    # 1. Exact 3D-BMM GQA-Native Cold Radar (K-only on radar_layers; exact exp(max - lse) identity!)
    if ST.active and Q_len == 1 and lidx in ST.radar_layers and ST.tok_to_block is not None:
        aw = torch.bmm(
            query.reshape(B * H_kv, ng, D),
            key.reshape(B * H_kv, T_k, D).transpose(1, 2),
        ).reshape(B, H_q, T_k) * scaling
        if attention_mask is not None:
            aw = aw + attention_mask[:, :, 0, :T_k].to(aw.dtype)
        lse = torch.logsumexp(aw.float(), dim=-1, keepdim=True)
        aw_pre = aw[:, :, : ST.kv_pre_len].float()
        obs_full = torch.full((B, H_q, ST.num_blocks + 1), -1e9, dtype=torch.float32, device=aw.device)
        idx = ST.tok_to_block.unsqueeze(1).expand(B, H_q, ST.kv_pre_len)
        obs_full.scatter_reduce_(2, idx, aw_pre, reduce="amax", include_self=True)
        ST.radar_obs[lidx] = torch.exp(obs_full[:, :, 1:] - lse).detach()

    # 2. TRUE PERSISTENT HOT-SLOT PHYSICAL COLD-BLOCK KV GATHER (unpadded B == 1)
    if ST.active and Q_len == 1 and ST.physical_gather and ST.hot_indices is not None:
        if B != 1:
            raise RuntimeError("Physical hot-slot gather requires unpadded B == 1")
        slot = ST.hot_kv.get(lidx)
        if slot is None or slot[3] != ST.hot_version:
            k_init = torch.cat([key.index_select(2, ST.hot_indices), key[:, :, ST.kv_pre_len:, :]], dim=2)
            v_init = torch.cat([value.index_select(2, ST.hot_indices), value[:, :, ST.kv_pre_len:, :]], dim=2)
            cur_len = int(k_init.shape[2])
            cap = cur_len + ST._hot_cap_headroom
            k_buf = torch.empty((1, H_kv, cap, D), dtype=key.dtype, device=key.device)
            v_buf = torch.empty((1, H_kv, cap, D), dtype=value.dtype, device=value.device)
            k_buf[:, :, :cur_len, :] = k_init
            v_buf[:, :, :cur_len, :] = v_init
            ST.hot_kv[lidx] = [k_buf, v_buf, cur_len, ST.hot_version]
            k_hot = k_buf[:, :, :cur_len, :]
            v_hot = v_buf[:, :, :cur_len, :]
        else:
            k_buf, v_buf, cur_len, _ = slot
            if cur_len >= k_buf.shape[2]:
                k_new = torch.empty((1, H_kv, cur_len + ST._hot_cap_headroom, D), dtype=key.dtype, device=key.device)
                v_new = torch.empty((1, H_kv, cur_len + ST._hot_cap_headroom, D), dtype=value.dtype, device=value.device)
                k_new[:, :, :cur_len, :] = k_buf[:, :, :cur_len, :]
                v_new[:, :, :cur_len, :] = v_buf[:, :, :cur_len, :]
                k_buf, v_buf = k_new, v_new
                slot[0], slot[1] = k_buf, v_buf
            k_buf[:, :, cur_len : cur_len + 1, :] = key[:, :, -1:, :]
            v_buf[:, :, cur_len : cur_len + 1, :] = value[:, :, -1:, :]
            cur_len += 1
            slot[2] = cur_len
            k_hot = k_buf[:, :, :cur_len, :]
            v_hot = v_buf[:, :, :cur_len, :]
        ST.step_hot_kv_tokens += int(k_hot.shape[2])
        ST.step_full_kv_tokens += T_k
        ST._cur_hot_buf_bytes += int(ST.hot_kv[lidx][0].numel() * ST.hot_kv[lidx][0].element_size() * 2)
        ST._cur_backing_kv_bytes += int(key.numel() * key.element_size() * 2)
        out = nn.functional.scaled_dot_product_attention(
            query, k_hot, v_hot, attn_mask=None, dropout_p=0.0, scale=scaling,
            is_causal=False, enable_gqa=(ng > 1),
        )
        return out.transpose(1, 2).contiguous(), None

    # 3. MASKED / DENSE GQA-NATIVE SDPA PATH
    if Q_len == 1:
        ST.step_hot_kv_tokens += T_k
        ST.step_full_kv_tokens += T_k
        ST._cur_backing_kv_bytes += int(key.numel() * key.element_size() * 2)
    em = attention_mask[:, :, :, :T_k] if attention_mask is not None else None
    if ST.active and Q_len == 1 and ST.bias_tensor is not None:
        if em is None:
            em = torch.zeros((B, 1, 1, T_k), dtype=query.dtype, device=query.device)
        else:
            em = em.clone()
        em[:, :, :, : ST.kv_pre_len] = em[:, :, :, : ST.kv_pre_len] + ST.bias_tensor.to(em.dtype)
    out = nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=em, dropout_p=0.0, scale=scaling,
        is_causal=(em is None and Q_len > 1), enable_gqa=(ng > 1),
    )
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("frontier_unified_sdpa", frontier_unified_sdpa)
ALL_MASK_ATTENTION_FUNCTIONS.register("frontier_unified_sdpa", ALL_MASK_ATTENTION_FUNCTIONS["eager"])


# ==============================================================================
# TOKENIZATION & RETAINED-INDEX COMPLEMENT HELPER
# ==============================================================================

def prepare_instance(
    tok, blocks: list[str], question: str, sys_p: str, demos: list[tuple[str, str]],
    blind_page_size: int | None = None,
    hop_indices: list[int] | None = None,
    answer_substrings: list[str] | None = None,
) -> dict[str, Any]:
    sep = "\n\n" if blind_page_size is not None else "\n"
    prefix_text = sep.join(blocks)
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "system", "content": sys_p}]
        for du, da in demos:
            msgs.append({"role": "user", "content": du})
            msgs.append({"role": "assistant", "content": da})
        msgs.append({"role": "user", "content": prefix_text + question})
        full_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        demo_s = "\n\n".join(f"{du}\n{da}" for du, da in demos)
        full_str = f"{sys_p}\n\n{demo_s}\n\n{prefix_text}{question}\n"
    p_start = full_str.rfind(prefix_text)
    if p_start < 0:
        raise RuntimeError("prefix_text not found inside rendered prompt")
    enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    note_spans: list[tuple[int, int]] = []
    note_char_spans: list[tuple[int, int]] = []
    cur = p_start
    for btxt in blocks:
        bs = full_str.find(btxt, cur)
        if bs < 0:
            raise RuntimeError(f"block text not found inside prompt: {btxt[:40]!r}")
        be = bs + len(btxt)
        cur = be
        t0 = next(i for i, (a, b) in enumerate(offs) if b > bs)
        t1 = next((i for i, (a, b) in enumerate(offs) if a >= be), len(ids))
        note_spans.append((t0, t1))
        note_char_spans.append((bs, be))
    pre_cut = note_spans[-1][1]
    if blind_page_size is None:
        spans = note_spans
    else:
        p0 = note_spans[0][0]
        spans = [(s, min(pre_cut, s + blind_page_size)) for s in range(p0, pre_cut, blind_page_size)]

    # Exact answer-bearing token spans & required covering pages (P1.2 fix!)
    ans_tok_spans: list[tuple[int, int]] = []
    ans_req_pages: list[list[int]] = []
    if answer_substrings is not None:
        eff_hops = list(range(len(answer_substrings))) if len(blocks) == len(answer_substrings) else list(hop_indices or [])
        for h_idx, sub in zip(eff_hops, answer_substrings):
            bs, be = note_char_spans[h_idx]
            a_pos = full_str.find(sub, bs, be)
            if a_pos < 0:
                raise RuntimeError(f"answer substring {sub!r} not found in hop block {h_idx}")
            ae = a_pos + len(sub)
            at0 = next(i for i, (a, b) in enumerate(offs) if b > a_pos)
            at1 = next((i for i, (a, b) in enumerate(offs) if a >= ae), len(ids))
            ans_tok_spans.append((at0, at1))
            req_p = [bi for bi, (ps, pe) in enumerate(spans) if min(at1, pe) > max(at0, ps)]
            ans_req_pages.append(req_p)

    ids_digest = hashlib.sha256(",".join(str(x) for x in ids).encode("utf-8")).hexdigest()[:16]
    return {
        "ids": ids, "spans": spans, "note_spans": note_spans, "pre_cut": pre_cut,
        "answer_token_spans": ans_tok_spans,
        "answer_required_pages": ans_req_pages,
        "input_ids_sha256_16": ids_digest,
    }


def build_retained_indices(spans: list[tuple[int, int]], pre_cut: int, hot_set: set[int]) -> list[int]:
    """Exact retained token indices in [0, pre_cut): EVERY non-block token (system, demos, separators!)
    PLUS tokens belonging to pages in hot_set."""
    evicted = [False] * pre_cut
    for bi, (s, e) in enumerate(spans):
        if bi not in hot_set:
            for t in range(s, e):
                evicted[t] = True
    return [t for t in range(pre_cut) if not evicted[t]]


def get_eos_ids(model, tok) -> set[int]:
    eos = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    for src in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        ce = getattr(src, "eos_token_id", None) if src is not None else None
        if ce is not None:
            eos |= ({ce} if isinstance(ce, int) else set(ce))
    return {int(x) for x in eos if x is not None}


def make_yoked_schedule(
    anc_q: int | None, cores_trace: list[list[int]], spans: list[tuple[int, int]],
    pre_cut: int, pad: int, seed: int, refractory_steps: int = 6,
) -> list[list[int]]:
    """Construct budget-matched & geometry-matched yoked random-cursor schedule (mechanistic intervention).
    Mirrors LivingCursorState refractory eligibility exactly: excludes demoted random cores AND their
    pad-neighborhood across all `refractory_steps` subsequent updates, matches exact expanded page count
    when feasible, and randomizes strictly among exact minimum retained-token error candidates."""
    nb = len(spans)
    rr = random.Random(seed)
    cores_out: list[list[int]] = []
    cur_rand: int | None = None
    last_living_cur: int | None = None
    ref_cd = [0] * nb

    def retained_tok_count(cores: set[int]) -> int:
        hs = expand_pad(cores, nb, pad)
        return len(build_retained_indices(spans, pre_cut, hs))

    for cs in cores_trace:
        # Active refractory cores for THIS update (excluded across all 6 subsequent updates!)
        active_ref = {i for i in range(nb) if ref_cd[i] > 0}
        if anc_q is None or len(cs) == nb:
            for i in active_ref:
                ref_cd[i] -= 1
            cores_out.append(list(cs))
            continue
        others = [c for c in cs if c != anc_q]
        if not others:
            demoted = cur_rand
            cur_rand = None
            last_living_cur = None
            for i in active_ref:
                ref_cd[i] -= 1
            if demoted is not None and refractory_steps > 0:
                ref_cd[demoted] = refractory_steps
            cores_out.append([anc_q])
        else:
            lc = others[0]
            if lc != last_living_cur:
                demoted = cur_rand
                excl_cores = {anc_q} | active_ref
                if demoted is not None:
                    excl_cores.add(demoted)
                # Expand refractory + active core exclusions by exact neighborhood radius `pad`!
                excl_set = expand_pad(excl_cores, nb, pad)
                target_hot_n = len(expand_pad({anc_q, lc}, nb, pad))
                target_toks = retained_tok_count({anc_q, lc})
                base_cands = [p for p in range(nb) if p not in excl_set]
                if not base_cands:
                    base_cands = [p for p in range(nb) if p not in expand_pad({anc_q}, nb, pad) and p != demoted]
                if not base_cands:
                    base_cands = [p for p in range(nb) if p != anc_q]
                same_sz = [p for p in base_cands if len(expand_pad({anc_q, p}, nb, pad)) == target_hot_n]
                pool = same_sz if same_sz else base_cands
                min_tok_err = min(abs(retained_tok_count({anc_q, p}) - target_toks) for p in pool)
                best_pool = [p for p in pool if abs(retained_tok_count({anc_q, p}) - target_toks) == min_tok_err]
                cur_rand = rr.choice(best_pool)
                last_living_cur = lc
                for i in active_ref:
                    ref_cd[i] -= 1
                if demoted is not None and refractory_steps > 0:
                    ref_cd[demoted] = refractory_steps
            else:
                for i in active_ref:
                    ref_cd[i] -= 1
            cores_out.append(sorted({anc_q, cur_rand}))
    return cores_out


def make_derangement(nb: int, seed: int) -> list[int]:
    rr = random.Random(seed)
    if nb <= 1:
        return [0]
    shift = rr.randint(1, nb - 1)
    return [(i + shift) % nb for i in range(nb)]


# ==============================================================================
# UNIFIED B=1 PHYSICAL & MASKED MULTI-HOP ENGINE
# ==============================================================================

@torch.no_grad()
def run_multihop_b1(
    model, tok, device: str, inst: dict[str, Any], item: dict[str, Any],
    arm: str, q2_layers: list[int], max_new: int,
    page_neighbor_pad: int = 0, use_physical: bool = True,
    yoked_schedule: list[list[int]] | None = None,
    shuffle_perm: list[int] | None = None,
    tie_order: list[int] | None = None,
    record_timing: bool = False,
) -> tuple[dict[str, Any], dict[str, float] | None]:
    """Execute one trajectory on the single unified B=1 engine.
    Returns (deterministic_record, optional_timing_dict)."""
    ids = inst["ids"]; spans = inst["spans"]; nb = len(spans); pre_cut = inst["pre_cut"]; T = len(ids)
    eos_ids = get_eos_ids(model, tok)
    is_blind = arm not in ("dense", "oracle_all", "oracle_k2")
    is_living = arm in ("living_phys", "living_masked", "shuffled_live", "living_ref0", "living_ord_sharp")
    ref_steps = 0 if arm == "living_ref0" else int(CONTROLLER_CONSTANTS["cursor_refractory_steps"])
    sh_pad = 0 if arm == "living_ord_sharp" else page_neighbor_pad

    def find_covering_pages(note_idx: int) -> set[int]:
        ns, ne = inst["note_spans"][note_idx]
        return {bi for bi, (bs, be) in enumerate(spans) if min(ne, be) > max(ns, bs)}

    def find_primary_page(note_idx: int) -> int:
        ns, ne = inst["note_spans"][note_idx]
        return max(range(nb), key=lambda bi: max(0, min(ne, spans[bi][1]) - max(ns, spans[bi][0])))

    n_hops = len(item["hops"])
    is_clean_item = len(inst["note_spans"]) <= n_hops
    eff_hops = list(range(n_hops)) if is_clean_item else list(item["hops"])
    hop_cover = [{h} if is_clean_item else find_covering_pages(h) for h in eff_hops]
    hop_prim = [h if is_clean_item else find_primary_page(h) for h in eff_hops]
    ans_req_pages: list[list[int]] = inst.get("answer_required_pages") or [sorted(c) for c in hop_cover]

    full_ids = torch.tensor([ids], dtype=torch.long, device=device)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    # 1. Untouched Prefill (identical across all arms)
    ST.active = False; ST.radar_layers = set(); ST.bias_tensor = None
    ST.physical_gather = False; ST.hot_kv.clear()
    out = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
    past = out.past_key_values; last_logits = out.logits

    t_e2e_start = 0.0
    if record_timing:
        sync_device(device)
        t_e2e_start = time.perf_counter()

    ctrl = LivingCursorState(
        nb=nb, page_neighbor_pad=page_neighbor_pad, sharpness_pad=sh_pad,
        refractory_steps=ref_steps, wake_ratio=float(CONTROLLER_CONSTANTS["cursor_wake_ratio"]),
        tie_order=tie_order,
    )
    bases: dict[int, torch.Tensor] = {}

    def apply_hot(hot_set: set[int], last_hot: frozenset[int] | None) -> tuple[frozenset[int], bool]:
        fs = frozenset(hot_set)
        fault = (last_hot is None) or (fs != last_hot)
        if arm == "dense" or len(hot_set) == nb:
            ST.physical_gather = False; ST.bias_tensor = None; ST.hot_indices = None
            return fs, False
        if use_physical and arm != "living_masked":
            ST.physical_gather = True; ST.bias_tensor = None
            if fault:
                ST.hot_indices = torch.tensor(build_retained_indices(spans, pre_cut, hot_set), dtype=torch.long, device=device)
                ST.hot_version += 1
        else:
            ST.physical_gather = False; ST.hot_indices = None
            bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=device)
            for bi, (s, e) in enumerate(spans):
                if bi not in hot_set:
                    bt[0, 0, 0, s:e] = EVICT
            ST.bias_tensor = bt
        return fs, fault

    # 2. Phase 1: Question Listen (untouched for blind arms; causal oracle_all/oracle_k2 pre-scoped)
    ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
    ST.radar_layers = set(q2_layers) if is_blind else set()
    ST.physical_gather = False; ST.bias_tensor = None
    last_hot: frozenset[int] | None = None

    if arm == "oracle_all":
        last_hot, _ = apply_hot(set().union(*hop_cover), None)
    elif arm == "oracle_k2":
        last_hot, _ = apply_hot(expand_pad({hop_prim[0]}, nb, page_neighbor_pad), None)

    for col in range(pre_cut, T):
        ST.radar_obs = {}
        out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values; last_logits = out.logits
        if ST.radar_obs:
            ev_acc = torch.zeros((1, nb), dtype=torch.float32, device=device)
            for l in q2_layers:
                m = ST.radar_obs[l]
                if l not in bases:
                    bases[l] = m.clone()
                ev_acc += (m - bases[l]).clamp(min=0).mean(dim=1)
                bases[l] = 0.98 * bases[l] + 0.02 * m
            ctrl.update_anchor((ev_acc / len(q2_layers))[0].cpu().tolist())

    ctrl.lock_question_end()

    # Pipe-delimiter counter for causal-stage oracle_k2!
    pipe_count = 0

    def cores_for_step(step_i: int) -> set[int]:
        if arm == "dense":
            return set(range(nb))
        if arm == "oracle_all":
            return set().union(*hop_cover)
        if arm == "oracle_k2":
            if n_hops == 2:
                return {hop_prim[0]} if pipe_count == 0 else {hop_prim[0], hop_prim[1]}
            if pipe_count == 0:
                return {hop_prim[0]}
            if pipe_count == 1:
                return {hop_prim[0], hop_prim[1]}
            return {hop_prim[0], hop_prim[2]}
        if arm == "random_cursor_yoked":
            assert yoked_schedule is not None
            return set(yoked_schedule[min(step_i, len(yoked_schedule) - 1)])
        if ctrl.anc_q is None:
            return set(range(nb))
        if arm == "frozen1":
            return {ctrl.anc_q}
        if arm == "frozen2":
            return {ctrl.anc_q, ctrl.ru_q} if ctrl.ru_q is not None else {ctrl.anc_q}
        raw_cores = ctrl.active_cores()
        if arm == "shuffled_live":
            assert shuffle_perm is not None
            return {shuffle_perm[c] for c in raw_cores}
        return raw_cores

    # 3. Phase 2a: Full Question-Suffix Replay (blind arms only)
    if is_blind:
        past.crop(-(T - pre_cut))
        ST.radar_layers = set()
        ST.hot_kv.clear()
        init_cores = cores_for_step(0)
        init_hot = expand_pad(init_cores, nb, page_neighbor_pad) if len(init_cores) < nb else set(range(nb))
        last_hot, _ = apply_hot(init_hot, None)
        for col in range(pre_cut, T):
            out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values; last_logits = out.logits
        ST.radar_layers = set(q2_layers) if is_living else set()

    # 4. Phase 2b: Generation Decode with Causal Per-Step Tracking
    t_dec_start = 0.0
    if record_timing:
        sync_device(device)
        t_dec_start = time.perf_counter()

    ST.step_hot_kv_tokens = 0; ST.step_full_kv_tokens = 0
    ST.max_hot_buf_bytes = 0; ST.max_backing_kv_bytes = 0

    next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_ids: list[int] = [int(next_tok[0, 0].item())]
    eos_hit = gen_ids[0] in eos_ids
    if "|" in tok.decode([gen_ids[0]], skip_special_tokens=False):
        pipe_count += 1

    cores_trace: list[list[int]] = [sorted(cores_for_step(0))]
    hot_transitions: list[list[Any]] = []
    hop_first_hot_step: list[int | None] = [None] * n_hops
    hop_cover_mode: list[str] = ["never"] * n_hops
    hop_field_pipe_step: list[int | None] = [0] + [None] * (n_hops - 1)
    if pipe_count >= 1 and n_hops >= 2:
        hop_field_pipe_step[1] = 0

    fault_steps: list[int] = []
    dense_fallbacks = 0

    # Record initial step-0 applied hot set (used during question replay -> produced gen_ids[0])
    # P1.2 fix: a hop is covered ONLY when ALL pages containing its answer-bearing token span are hot!
    c0_cores = cores_for_step(0)
    h0_set = set().union(*hop_cover) if arm == "oracle_all" else (expand_pad(c0_cores, nb, page_neighbor_pad) if len(c0_cores) < nb else set(range(nb)))
    hot_transitions.append([0, sorted(h0_set)])
    for hi in range(n_hops):
        req_s = set(ans_req_pages[hi])
        if req_s and req_s.issubset(h0_set):
            hop_first_hot_step[hi] = 0
            if len(c0_cores) == nb and arm != "dense":
                hop_cover_mode[hi] = "dense_fallback"
            elif req_s & c0_cores:
                hop_cover_mode[hi] = "anchor"
            else:
                hop_cover_mode[hi] = "neighbor_pad"

    for step_i in range(max_new - 1):
        if eos_hit:
            break
        ST._cur_hot_buf_bytes = 0; ST._cur_backing_kv_bytes = 0
        cores_now = cores_for_step(step_i)
        if len(cores_now) == nb and arm != "dense":
            dense_fallbacks += 1
        hot_now = set().union(*hop_cover) if arm == "oracle_all" else (
            expand_pad(cores_now, nb, page_neighbor_pad) if len(cores_now) < nb else set(range(nb))
        )
        if not hot_transitions or hot_transitions[-1][1] != sorted(hot_now):
            hot_transitions.append([step_i + 1, sorted(hot_now)])
        # Causal coverage timestamp: hot_now applied on step_i feeds logits for gen_ids[step_i + 1]!
        for hi in range(n_hops):
            req_s = set(ans_req_pages[hi])
            if hop_first_hot_step[hi] is None and req_s and req_s.issubset(hot_now):
                hop_first_hot_step[hi] = step_i + 1
                if len(cores_now) == nb and arm != "dense":
                    hop_cover_mode[hi] = "dense_fallback"
                elif req_s & cores_now:
                    hop_cover_mode[hi] = "cursor"
                else:
                    hop_cover_mode[hi] = "neighbor_pad"

        last_hot, faulted = apply_hot(hot_now, last_hot)
        if faulted and step_i > 0:
            fault_steps.append(step_i + 1)

        ST.radar_obs = {}
        out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        ST.max_hot_buf_bytes = max(ST.max_hot_buf_bytes, ST._cur_hot_buf_bytes)
        ST.max_backing_kv_bytes = max(ST.max_backing_kv_bytes, ST._cur_backing_kv_bytes)

        # Controller update consumes radar from token step_i -> can first alter step_i + 1!
        if ST.radar_obs and is_living:
            ev_acc = torch.zeros((1, nb), dtype=torch.float32, device=device)
            for l in q2_layers:
                m = ST.radar_obs[l]
                ev_acc += (m - bases[l]).clamp(min=0).mean(dim=1)
                bases[l] = 0.98 * bases[l] + 0.02 * m
            ctrl.update_cursor((ev_acc / len(q2_layers))[0].cpu().tolist())

        cores_trace.append(sorted(cores_for_step(step_i + 1)))
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(next_tok[0, 0].item())
        gen_ids.append(tid)
        if tid in eos_ids:
            eos_hit = True
        else:
            tok_s = tok.decode([tid], skip_special_tokens=False)
            if "|" in tok_s:
                pipe_count += 1
                if pipe_count < n_hops and hop_field_pipe_step[pipe_count] is None:
                    hop_field_pipe_step[pipe_count] = step_i + 1

    timing_out: dict[str, float] | None = None
    if record_timing:
        sync_device(device)
        t_end = time.perf_counter()
        timing_out = {
            "decode_ms": round((t_end - t_dec_start) * 1000.0, 3),
            "post_prefill_e2e_ms": round((t_end - t_e2e_start) * 1000.0, 3),
            "gen_tokens": len(gen_ids),
        }

    pre_eos = []
    for t in gen_ids:
        if t in eos_ids:
            break
        pre_eos.append(t)
    text = tok.decode(pre_eos, skip_special_tokens=True)

    # Strict causal routing summary (also independently reconstructed by score.py from hot_transitions!):
    # Missing delimiter -> FAILED deadline (never auto-pass); downstream waking requires genuine step > 0 & no dense fallback!
    hop_before_field = []
    for hi in range(n_hops):
        hs = hop_first_hot_step[hi]
        fs = hop_field_pipe_step[hi]
        if hi == 0:
            hop_before_field.append(bool(hs == 0))
        else:
            hop_before_field.append(bool(hs is not None and fs is not None and hs <= fs + 2))
    genuine_downstream_wake = bool(
        dense_fallbacks == 0
        and hop_first_hot_step[0] == 0
        and all(x is not None for x in hop_first_hot_step)
        and any(x > 0 for x in hop_first_hot_step[1:])
        and all(hop_first_hot_step[i] <= hop_first_hot_step[i + 1] for i in range(n_hops - 1))
        and all(hop_before_field)
    )

    ST.active = False; ST.physical_gather = False; ST.bias_tensor = None; ST.hot_kv.clear()

    det_rec: dict[str, Any] = {
        "world_id": item["world_id"],
        "twin_id": item.get("twin_id", 0),
        "arm": arm,
        "input_ids_sha256_16": inst["input_ids_sha256_16"],
        "num_pages": nb,
        "pre_cut": pre_cut,
        "prompt_len": T,
        "hop_primary_pages": hop_prim,
        "answer_required_pages": ans_req_pages,
        "hop_field_pipe_step": hop_field_pipe_step,
        "anc_q": ctrl.anc_q,
        "ru_q": ctrl.ru_q,
        "gen_ids": gen_ids,
        "eos_hit": eos_hit,
        "text": text,
        "hot_transitions": hot_transitions,
        "cores_trace": cores_trace if arm == "living_phys" else [],
        "hop_first_hot_step": hop_first_hot_step,
        "hop_cover_mode": hop_cover_mode,
        "hop_before_field": hop_before_field,
        "genuine_downstream_wake": genuine_downstream_wake,
        "fault_steps": fault_steps,
        "faults": len(fault_steps),
        "demotions": ctrl.demotions,
        "refractory_exclusions": ctrl.refractory_exclusions,
        "tie_events": ctrl.tie_events,
        "dense_fallbacks": dense_fallbacks,
        "hot_kv_toks": ST.step_hot_kv_tokens,
        "full_kv_toks": ST.step_full_kv_tokens,
        "backing_kv_bytes": ST.max_backing_kv_bytes,
        "hot_buf_bytes": ST.max_hot_buf_bytes,
    }
    return det_rec, timing_out


# ==============================================================================
# BATCHED F3 COUPLED CROSS-BAND RESONANCE ENGINE
# ==============================================================================

@torch.no_grad()
def run_f3_condition_batched(
    model, tok, device: str, items: list[dict[str, Any]], insts: list[dict[str, Any]],
    arm: str, q2_layers: list[int], q3_layers: list[int],
    batch_size: int = 16, max_new: int = 48,
    batch_stats_out: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Run one F3 condition/arm in deterministic left-padded batches (exact parity verified at startup!)."""
    obs_all = set(q2_layers + q3_layers)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = get_eos_ids(model, tok)

    groups: dict[tuple[int, int], list[int]] = {}
    for idx, inst in enumerate(insts):
        groups.setdefault((len(inst["ids"]) - inst["pre_cut"], len(inst["spans"])), []).append(idx)

    records: list[dict[str, Any] | None] = [None] * len(items)
    max_b_seen = 0

    for (qlen, nb), idxs in sorted(groups.items()):
        for st in range(0, len(idxs), batch_size):
            sub = idxs[st : st + batch_size]
            B = len(sub)
            max_b_seen = max(max_b_seen, B)
            max_in = max(len(insts[i]["ids"]) for i in sub)
            offs = [max_in - len(insts[i]["ids"]) for i in sub]
            pre_cut = max_in - qlen

            full_ids = torch.full((B, max_in), pad_id, dtype=torch.long, device=device)
            full_mask = torch.zeros((B, max_in), dtype=torch.long, device=device)
            full_pos = torch.zeros((B, max_in), dtype=torch.long, device=device)
            shifted_spans: list[list[tuple[int, int]]] = []
            for b, oi in enumerate(sub):
                L = len(insts[oi]["ids"]); off = offs[b]
                full_ids[b, off:] = torch.tensor(insts[oi]["ids"], dtype=torch.long, device=device)
                full_mask[b, off:] = 1
                full_pos[b, off:] = torch.arange(L, dtype=torch.long, device=device)
                shifted_spans.append([(s + off, e + off) for (s, e) in insts[oi]["spans"]])

            t2b = torch.zeros((B, pre_cut), dtype=torch.long, device=device)
            for b in range(B):
                for bi, (s, e) in enumerate(shifted_spans[b]):
                    t2b[b, s:e] = bi + 1

            ST.active = False; ST.radar_layers = set(); ST.bias_tensor = None; ST.physical_gather = False; ST.hot_kv.clear()
            out = model(input_ids=full_ids[:, :pre_cut], attention_mask=full_mask[:, :pre_cut], position_ids=full_pos[:, :pre_cut], use_cache=True)
            past = out.past_key_values; last_logits = out.logits

            K2 = [[0.0] * nb for _ in range(B)]
            K3 = [[0.0] * nb for _ in range(B)]
            K = [[0.0] * nb for _ in range(B)]
            w2_list = [0.0] * B
            b2: dict[int, torch.Tensor] = {}
            b3: dict[int, torch.Tensor] = {}

            def delta_of(kv: list[float]) -> list[float]:
                mx = max(kv)
                if mx < 0.05 or nb <= 1:
                    return [0.0] * nb
                eps = 0.05 * mx + 0.02
                return [max(-CAP_LOG, min(0.0, 2.0 * math.log((k + eps) / (mx + eps)))) for k in kv]

            def make_bt() -> torch.Tensor | None:
                if arm == "dense" or nb <= 1:
                    return None
                bt = torch.zeros((B, 1, 1, pre_cut), dtype=torch.float32, device=device)
                any_nz = False
                for b in range(B):
                    for (s, e), dv in zip(shifted_spans[b], delta_of(K[b])):
                        if dv != 0.0:
                            bt[b, 0, 0, s:e] = dv; any_nz = True
                return bt if any_nz else None

            # Phase 1: Untouched Question Listen
            ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_layers = set() if (arm == "dense" or nb <= 1) else obs_all
            for col in range(pre_cut, max_in):
                ST.radar_obs = {}; ST.bias_tensor = None
                out = model(
                    input_ids=full_ids[:, col : col + 1],
                    attention_mask=full_mask[:, : col + 1],
                    position_ids=full_pos[:, col : col + 1],
                    past_key_values=past, use_cache=True,
                )
                past = out.past_key_values; last_logits = out.logits
                if ST.radar_obs:
                    e2_acc = torch.zeros((B, nb), dtype=torch.float32, device=device)
                    for l in q2_layers:
                        m = ST.radar_obs[l]
                        if l not in b2: b2[l] = m.clone()
                        e2_acc += (m - b2[l]).clamp(min=0).mean(dim=1)
                        b2[l] = 0.98 * b2[l] + 0.02 * m
                    e3_acc = torch.zeros((B, nb), dtype=torch.float32, device=device)
                    for l in q3_layers:
                        m = ST.radar_obs[l]
                        if l not in b3: b3[l] = m.clone()
                        e3_acc += (m - b3[l]).clamp(min=0).mean(dim=1)
                        b3[l] = 0.98 * b3[l] + 0.02 * m
                    r2 = (e2_acc / len(q2_layers)).cpu().tolist()
                    r3 = (e3_acc / len(q3_layers)).cpu().tolist()
                    for b in range(B):
                        ev2 = r2[b]; mn2 = min(ev2); c2 = [max(0.0, x - mn2) for x in ev2]
                        m2 = max(c2); sh2 = sharpness(c2); g2 = sh2 ** 4; ef2 = m2 * g2
                        a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015 ** 2) if ef2 > 0 else 0.0
                        K2[b] = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2[b], c2)]
                        ev3 = r3[b]; mn3 = min(ev3); c3 = [max(0.0, x - mn3) for x in ev3]
                        m3 = max(c3); a3 = (m3 * m3) / (m3 * m3 + 0.005 ** 2) if m3 > 0 else 0.0
                        K3[b] = [max(0.0, min(100.0, (1.0 - 0.70 * a3) * k + 2000.0 * cv)) for k, cv in zip(K3[b], c3)]

            if arm != "dense" and nb > 1:
                for b in range(B):
                    K[b], w2_list[b] = fuse_coupled_bands(K2[b], K3[b], arm)

                # Phase 2a: Full Question-Suffix Replay
                past.crop(-(max_in - pre_cut))
                ST.radar_layers = set()
                bt_q = make_bt()
                for col in range(pre_cut, max_in):
                    ST.bias_tensor = bt_q
                    out = model(
                        input_ids=full_ids[:, col : col + 1],
                        attention_mask=full_mask[:, : col + 1],
                        position_ids=full_pos[:, col : col + 1],
                        past_key_values=past, use_cache=True,
                    )
                    past = out.past_key_values; last_logits = out.logits
                ST.radar_layers = set(q3_layers)

            k_fused_qend = [list(K[b]) for b in range(B)]

            # Phase 2b: Decode with live Q3 hysteresis
            next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gens = [[int(next_tok[b, 0].item())] for b in range(B)]
            fin = [gens[b][0] in eos_ids for b in range(B)]
            cur_mask = full_mask; next_pos = full_pos[:, -1:] + 1

            for _ in range(max_new - 1):
                if all(fin):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                ST.radar_obs = {}; ST.bias_tensor = make_bt()
                out = model(input_ids=next_tok, attention_mask=cur_mask, position_ids=next_pos, past_key_values=past, use_cache=True)
                past = out.past_key_values
                if ST.radar_obs and arm != "dense" and nb > 1:
                    e3_acc = torch.zeros((B, nb), dtype=torch.float32, device=device)
                    for l in q3_layers:
                        m = ST.radar_obs[l]
                        e3_acc += (m - b3[l]).clamp(min=0).mean(dim=1)
                        b3[l] = 0.98 * b3[l] + 0.02 * m
                    r3 = (e3_acc / len(q3_layers)).cpu().tolist()
                    for b in range(B):
                        if fin[b]:
                            continue
                        ev3 = r3[b]; mn3 = min(ev3); c3 = [max(0.0, x - mn3) for x in ev3]
                        m3 = max(c3); a3 = (m3 * m3) / (m3 * m3 + 0.005 ** 2) if m3 > 0 else 0.0
                        om = (1.0 - margin_of(K[b])) ** 3
                        K[b] = [max(0.0, min(100.0, (1.0 - 0.05 * om * a3) * k + 300.0 * om * cv)) for k, cv in zip(K[b], c3)]
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for b in range(B):
                    tid = int(next_tok[b, 0].item())
                    if not fin[b]:
                        gens[b].append(tid)
                        if tid in eos_ids:
                            fin[b] = True
                next_pos = next_pos + 1

            ST.active = False; ST.bias_tensor = None
            for b, oi in enumerate(sub):
                pre_eos = []
                for t in gens[b]:
                    if t in eos_ids:
                        break
                    pre_eos.append(t)
                top_q = -1
                if arm != "dense" and nb > 1 and max(k_fused_qend[b]) >= 0.05:
                    top_q, _ = deterministic_argmax(k_fused_qend[b])
                records[oi] = {
                    "world_id": items[oi]["world_id"],
                    "order": items[oi]["order"],
                    "arm": arm,
                    "tgt": items[oi]["tgt"],
                    "can": items[oi]["can"],
                    "spec": items[oi]["spec"],
                    "input_ids_sha256_16": insts[oi]["input_ids_sha256_16"],
                    "gen_ids": gens[b],
                    "eos_hit": fin[b],
                    "text": tok.decode(pre_eos, skip_special_tokens=True),
                    "k2_qend": [round(x, 4) for x in K2[b]],
                    "k3_qend": [round(x, 4) for x in K3[b]],
                    "k_fused_qend": [round(x, 4) for x in k_fused_qend[b]],
                    "w_q2": round(w2_list[b], 6),
                    "top_qend": top_q,
                }

    if batch_stats_out is not None:
        batch_stats_out["max_batch_exercised"] = max_b_seen
    return [r for r in records if r is not None]


# ==============================================================================
# HYBRID CONV+ATTENTION UNTOUCHED RADAR CHECK (LFM2-350M)
# ==============================================================================

@torch.no_grad()
def run_lfm2_radar_only(
    model, tok, device: str, items: list[dict[str, Any]], sys_p: str, demos: list[tuple[str, str]],
    mid_attn_layers: list[int],
) -> list[dict[str, Any]]:
    """Strictly untouched listening (zero bias, zero replay) radar-only localization on hybrid LFM2."""
    rows: list[dict[str, Any]] = []
    for it in items:
        inst = prepare_instance(tok, it["blocks"], it["question"], sys_p, demos)
        ids = inst["ids"]; spans = inst["spans"]; nb = len(spans); pre_cut = inst["pre_cut"]; T = len(ids)
        full_ids = torch.tensor([ids], dtype=torch.long, device=device)
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
        for bi, (s, e) in enumerate(spans):
            t2b[0, s:e] = bi + 1
        ST.active = False; ST.radar_layers = set(); ST.bias_tensor = None; ST.physical_gather = False; ST.hot_kv.clear()
        out = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
        past = out.past_key_values
        ctrl = LivingCursorState(nb=nb, page_neighbor_pad=0, sharpness_pad=0)
        bases: dict[int, torch.Tensor] = {}
        ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
        ST.radar_layers = set(mid_attn_layers)
        for col in range(pre_cut, T):
            ST.radar_obs = {}
            out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            if ST.radar_obs:
                ev_acc = torch.zeros((1, nb), dtype=torch.float32, device=device)
                for l in mid_attn_layers:
                    m = ST.radar_obs[l]
                    if l not in bases: bases[l] = m.clone()
                    ev_acc += (m - bases[l]).clamp(min=0).mean(dim=1)
                    bases[l] = 0.98 * bases[l] + 0.02 * m
                ctrl.update_anchor((ev_acc / len(mid_attn_layers))[0].cpu().tolist())
        ST.active = False
        ctrl.lock_question_end()
        lex_hits = [i for i, b in enumerate(it["blocks"]) if it["tc"] in b]
        rows.append({
            "world_id": it["world_id"],
            "input_ids_sha256_16": inst["input_ids_sha256_16"],
            "hop1_slot": it["hops"][0],
            "radar_slot": -1 if ctrl.anc_q is None else ctrl.anc_q,
            "first_pos_hit": int(0 == it["hops"][0]),
            "lexical_hit": int(len(lex_hits) == 1 and lex_hits[0] == it["hops"][0]),
            "k_anchor_qend": [round(x, 4) for x in ctrl.K_anchor],
        })
    return rows


# ==============================================================================
# STARTUP DEV-ONLY 5-WAY PARITY MATRIX (ZERO CONFIRMATORY DATA!)
# ==============================================================================

@torch.no_grad()
def verify_dev_parity(model, tok, device: str, q2_layers: list[int], q3_layers: list[int]) -> dict[str, Any]:
    """Run Astra's 5-way dev-only parity verification before any confirmatory inference."""
    from . import panel as P

    # 1. B=1 physical persistent gather vs B=1 masked on F1 (pad=0) and F2 (pad=1)
    # Checks BOTH exact generated IDs AND full step-by-step hot_transitions!
    f1 = P.build_f1_symbolic_panel("dev", P.DEV_PARITY_SEED, n_worlds=4)
    f2 = P.build_f2_prose_panel("dev", P.DEV_PARITY_SEED, n_worlds=4, n_fillers=24)

    f1_exact = 0
    for w in f1["worlds"]:
        it = w["twins"][0]
        inst = prepare_instance(tok, it["blocks"], it["question"], P.SYS_F1_SYM, P.DEMO_F1_SYM,
                                hop_indices=it["hops"], answer_substrings=it["answer_substrings"])
        rp, _ = run_multihop_b1(model, tok, device, inst, it, "living_phys", q2_layers, 18, 0, use_physical=True)
        rm, _ = run_multihop_b1(model, tok, device, inst, it, "living_masked", q2_layers, 18, 0, use_physical=False)
        if rp["gen_ids"] == rm["gen_ids"] and rp["hot_transitions"] == rm["hot_transitions"] and rp["anc_q"] == rm["anc_q"]:
            f1_exact += 1

    f2_exact = 0
    for w in f2["worlds"]:
        it = w["twins"][0]
        inst = prepare_instance(tok, it["blocks"], it["question"], P.SYS_F2_PROSE, P.DEMO_F2_PROSE,
                                blind_page_size=64, hop_indices=it["hops"], answer_substrings=it["answer_substrings"])
        rp, _ = run_multihop_b1(model, tok, device, inst, it, "living_phys", q2_layers, 24, 1, use_physical=True)
        rm, _ = run_multihop_b1(model, tok, device, inst, it, "living_masked", q2_layers, 24, 1, use_physical=False)
        if rp["gen_ids"] == rm["gen_ids"] and rp["hot_transitions"] == rm["hot_transitions"] and rp["anc_q"] == rm["anc_q"]:
            f2_exact += 1

    # 2. Persistent hot-slot KV buffer vs fresh index_select across TWO genuine rebuilds
    # (including boundary page 0 and partial final page nb-1) AND forced buffer capacity growth!
    it0 = f2["worlds"][0]["twins"][0]
    inst0 = prepare_instance(tok, it0["blocks"], it0["question"], P.SYS_F2_PROSE, P.DEMO_F2_PROSE, blind_page_size=64)
    ids0 = torch.tensor([inst0["ids"]], dtype=torch.long, device=device)
    pre_cut = inst0["pre_cut"]; spans = inst0["spans"]; nb0 = len(spans)
    ST.active = False; ST.physical_gather = False; ST.hot_kv.clear()
    out = model(input_ids=ids0[:, :pre_cut], use_cache=True)
    past = out.past_key_values
    old_headroom = ST._hot_cap_headroom
    ST._hot_cap_headroom = 2  # Forces genuine buffer reallocation/growth on append step 3!
    max_buf_err = 0.0
    L = int(model.config.num_hidden_layers)
    try:
        # Rebuild 1: boundary page 0 + interior page 10
        hot_idx1 = torch.tensor(build_retained_indices(spans, pre_cut, {0, 1, 9, 10, 11}), dtype=torch.long, device=device)
        ST.active = True; ST.physical_gather = True; ST.kv_pre_len = pre_cut; ST.hot_indices = hot_idx1
        ST.hot_version += 1; ST.radar_layers = set()
        for step_i in range(4):  # triggers build + 2 appends + 1 growth reallocation!
            out = model(input_ids=ids0[:, pre_cut + step_i : pre_cut + step_i + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
        for li in (0, L // 2, L - 1):
            kf = past.layers[li].keys; vf = past.layers[li].values
            k_fresh = torch.cat([kf.index_select(2, hot_idx1), kf[:, :, pre_cut:, :]], dim=2)
            v_fresh = torch.cat([vf.index_select(2, hot_idx1), vf[:, :, pre_cut:, :]], dim=2)
            kb, vb, clen, _ = ST.hot_kv[li]
            max_buf_err = max(max_buf_err, float((kb[:, :, :clen, :] - k_fresh).abs().max().item()), float((vb[:, :, :clen, :] - v_fresh).abs().max().item()))
        # Rebuild 2: swap to partial final page nb0-1 + interior page 5!
        hot_idx2 = torch.tensor(build_retained_indices(spans, pre_cut, {4, 5, 6, nb0 - 2, nb0 - 1}), dtype=torch.long, device=device)
        ST.hot_indices = hot_idx2; ST.hot_version += 1
        for step_i in range(4, min(8, len(inst0["ids"]) - pre_cut)):
            out = model(input_ids=ids0[:, pre_cut + step_i : pre_cut + step_i + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
        for li in (0, L // 2, L - 1):
            kf = past.layers[li].keys; vf = past.layers[li].values
            k_fresh = torch.cat([kf.index_select(2, hot_idx2), kf[:, :, pre_cut:, :]], dim=2)
            v_fresh = torch.cat([vf.index_select(2, hot_idx2), vf[:, :, pre_cut:, :]], dim=2)
            kb, vb, clen, _ = ST.hot_kv[li]
            max_buf_err = max(max_buf_err, float((kb[:, :, :clen, :] - k_fresh).abs().max().item()), float((vb[:, :, :clen, :] - v_fresh).abs().max().item()))
    finally:
        ST._hot_cap_headroom = old_headroom
        ST.active = False; ST.physical_gather = False; ST.hot_kv.clear()

    # 3. F3 batched (GENUINE batch_size=16 in one single group!) vs B=1 parity at max_new=48!
    f3_pool = P.build_f3_panel("dev", P.DEV_PARITY_SEED, n_main=32)["conditions"]["adv_negation"]
    f3_pool_insts = [prepare_instance(tok, it["blocks"], it["question"], P.SYS_F3_ARITH, P.DEMO_F3_ARITH) for it in f3_pool]
    by_qlen: dict[tuple[int, int], list[int]] = {}
    for idx, ins in enumerate(f3_pool_insts):
        by_qlen.setdefault((len(ins["ids"]) - ins["pre_cut"], len(ins["spans"])), []).append(idx)
    big_grp = max(by_qlen.values(), key=len)
    if len(big_grp) < 16:
        raise RuntimeError(f"DEV F3 parity could not form genuine B=16 group (max={len(big_grp)})")
    sel16 = big_grp[:16]
    f3_items = [f3_pool[i] for i in sel16]
    f3_insts = [f3_pool_insts[i] for i in sel16]
    bstats: dict[str, int] = {}
    r_b16 = run_f3_condition_batched(model, tok, device, f3_items, f3_insts, "coupled_raw6", q2_layers, q3_layers, batch_size=16, max_new=P.F3_MAX_NEW_TOKENS, batch_stats_out=bstats)
    r_b1 = run_f3_condition_batched(model, tok, device, f3_items, f3_insts, "coupled_raw6", q2_layers, q3_layers, batch_size=1, max_new=P.F3_MAX_NEW_TOKENS)
    f3_batch_exact = sum(int(a["gen_ids"] == b["gen_ids"]) for a, b in zip(r_b16, r_b1))
    f3_max_b = int(bstats.get("max_batch_exercised", 0))

    # 4. Suffix crop-replay vs untouched prefix identity
    ST.active = False; ST.radar_layers = set(); ST.bias_tensor = None; ST.physical_gather = False
    out_p = model(input_ids=ids0[:, :pre_cut], use_cache=True)
    past_p = out_p.past_key_values
    k_before = past_p.layers[0].keys.clone()
    for col in range(pre_cut, len(inst0["ids"])):
        out_p = model(input_ids=ids0[:, col : col + 1], past_key_values=past_p, use_cache=True)
        past_p = out_p.past_key_values
    past_p.crop(-(len(inst0["ids"]) - pre_cut))
    k_after = past_p.layers[0].keys
    replay_prefix_err = float((k_before - k_after).abs().max().item())

    tol = 0.0 if device != "cuda" else 1e-4
    ok = (
        f1_exact == 4 and f2_exact == 4 and max_buf_err <= tol
        and f3_batch_exact == 16 and f3_max_b == 16 and replay_prefix_err == 0.0
    )
    res = {
        "parity_seed": P.DEV_PARITY_SEED,
        "parity_vocab_set": "DEV_FRONTIER",
        "f1_b1_phys_vs_masked_gen_and_transitions": f"{f1_exact}/4",
        "f2_b1_phys_vs_masked_gen_and_transitions": f"{f2_exact}/4",
        "persistent_2rebuilds_plus_growth_max_err": max_buf_err,
        "f3_b16_vs_b1_exact": f"{f3_batch_exact}/16",
        "f3_max_batch_exercised": f3_max_b,
        "f3_max_new_tokens": P.F3_MAX_NEW_TOKENS,
        "replay_prefix_max_err": replay_prefix_err,
        "all_passed": ok,
    }
    if not ok:
        raise RuntimeError(f"DEV PARITY FAILED: {res}")
    return res
