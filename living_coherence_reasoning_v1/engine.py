"""Unified Living Coherence Reasoning Engine v1:
  - Track 2 (`F1_UnicityHandoff`): Structural Q2 unicity (`u2 = margin(sum_t c2(t))`,
    Hill gate `w2 = u2^6 / (u2^6 + 0.55^6)`) + post-grammar turn-handoff Q3 semantic resonance
    (`H_3 = norm100(e3(t_end))`) + deep living confinement (`cap_log = 8.0`, effective floor
    `-6.08144` under `eps = 0.05*M + 0.02`) with live generation-time Q3 plasticity (`dK/dt != 0`).
  - Track 1 (`F2_PrefillDecontam`): Matched 4-arm causal prefill-decontamination engine
    (`U`, `S` stale original pos, `F` 4D-isolated fresh original pos, `C` exact token-index
    compact re-prefill) from identical Phase-1 listening winner `top_qend(U)`.
  - Secondary (`F3_BlindProseDecontam`): B=1 persistent hot-slot physical gather scout
    (`living_phys`) + boundary-free 2-pass union decontamination (`stale_union_original`,
    `fresh_union_original`, `fresh_union_compact`, `yoked_random_union_compact`).
  - Balanced B=1 full-component timing helpers & strict DEV-only startup parity matrix.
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
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

CONTROLLER_CONSTANTS: dict[str, Any] = {
    # Unicity-Handoff (Track 2, U = unicity_ho_ev_deep)
    "unicity_tau": 0.55,
    "unicity_p": 6.0,
    "cap_log_deep": 8.0,
    "effective_deep_bias_floor": round(2.0 * math.log(5.02 / 105.02), 6),  # -6.08144 (nonbinding cap=8.0)
    "cap_log_frontier": math.log(16.0),
    "handoff_token_id": 198,
    "handoff_suffix_ids": [151645, 198, 151644, 77091, 198],
    # Shared radar & coupling regularization
    "evict_bias_hard": -1e4,
    "prefill_isolation_mask_value": "-inf",
    "base_ema_keep": 0.98,
    "base_ema_new": 0.02,
    "active_thresh": 0.05,
    "eps_rel": 0.05,
    "eps_abs": 0.02,
    # Q2 listen band
    "q2_c0": 0.015,
    "q2_sh_pow": 4,
    "q2_rho_max": 0.50,
    "q2_inj_arith": 1500.0,
    "q2_inj_anchor": 2500.0,
    # Q3 listen band (exact Frontier v1 comparators P3_add / Q3_hyst)
    "q3_c0": 0.005,
    "q3_rho_max": 0.70,
    "q3_inj": 2000.0,
    # Generation-time Q3 plasticity (U DEV candidate vs Frontier comparator law)
    "q3_gen_rho_max": 0.05,
    "q3_gen_inj": 300.0,
    "q3_gen_margin_pow": 3,
    # Blind-64 prose living cursor (exact Frontier v1 F2 constants)
    "prose_blind_page_size": 64,
    "prose_page_neighbor_pad": 1,
    "prose_sharpness_pad": 1,
    "cursor_wake_ratio": 0.30,
    "cursor_c0": 0.015,
    "cursor_sh_pow": 4,
    "cursor_rho_max": 0.85,
    "cursor_inj": 4000.0,
    "cursor_refractory_steps": 6,
    "logical_q2_radar_kv_fraction": 0.125,
}

CAP_LOG_DEEP = float(CONTROLLER_CONSTANTS["cap_log_deep"])
CAP_LOG_FRONTIER = float(CONTROLLER_CONSTANTS["cap_log_frontier"])
EVICT_HARD = float(CONTROLLER_CONSTANTS["evict_bias_hard"])


# ==============================================================================
# PURE-PYTHON DETERMINISTIC CONTROLLER KERNELS (UNIT-TESTABLE WITHOUT TORCH)
# ==============================================================================

def sharpness(vec: list[float], pad: int = 0) -> float:
    n = len(vec)
    if n <= 1:
        return 0.0
    top = max(vec)
    if top <= 1e-12:
        return 0.0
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


def hill_gate(x: float, tau: float = 0.55, p: float = 6.0) -> float:
    if x <= 0.0:
        return 0.0
    xp = x ** p
    tp = tau ** p
    return xp / (xp + tp)


def norm100(vec: list[float]) -> list[float]:
    if not vec:
        return []
    mn = min(vec)
    c = [max(0.0, x - mn) for x in vec]
    mx = max(c)
    return [100.0 * x / mx for x in c] if mx > 1e-12 else [0.0] * len(vec)


def deterministic_argmax(vec: list[float], tie_order: list[int] | None = None) -> tuple[int, bool]:
    mx = max(vec)
    tied = [i for i, v in enumerate(vec) if abs(v - mx) <= 1e-12]
    if len(tied) == 1:
        return tied[0], False
    if tie_order is not None:
        rank = {idx: r for r, idx in enumerate(tie_order)}
        return min(tied, key=lambda i: rank.get(i, i)), True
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


def compute_unicity_fusion(
    k2: list[float], k3: list[float], q2_acc: list[float], ho3_ev: list[float], arm: str,
) -> tuple[list[float], float, float, list[float]]:
    """Pure-Python deterministic question-end coupling fusion for all Track 2 arms & ablations.
    Returns (K_qend, u2, w2, ho3_norm)."""
    u2 = margin_of(q2_acc)
    ho3_norm = norm100(ho3_ev)
    if arm == "P3_add":
        return [min(100.0, a + b) for a, b in zip(k2, k3)], u2, 1.0, ho3_norm
    if arm == "Q3_hyst":
        return list(k3), u2, 0.0, ho3_norm
    if arm in ("U", "U_cap_log16", "U_frozen", "U_orig_gen", "S", "F", "C"):
        w2 = hill_gate(u2, float(CONTROLLER_CONSTANTS["unicity_tau"]), float(CONTROLLER_CONSTANTS["unicity_p"]))
        return [min(100.0, (1.0 - w2) * h + w2 * a) for a, h in zip(k2, ho3_norm)], u2, w2, ho3_norm
    if arm == "U_w2_half":
        w2 = 0.5
        return [min(100.0, (1.0 - w2) * h + w2 * a) for a, h in zip(k2, ho3_norm)], u2, w2, ho3_norm
    if arm == "U_k3_norm":
        w2 = hill_gate(u2, float(CONTROLLER_CONSTANTS["unicity_tau"]), float(CONTROLLER_CONSTANTS["unicity_p"]))
        k3n = norm100(k3)
        return [min(100.0, (1.0 - w2) * h + w2 * a) for a, h in zip(k2, k3n)], u2, w2, ho3_norm
    raise ValueError(f"unknown arithmetic fusion arm: {arm!r}")


def delta_of_coupling(kv: list[float], cap_log: float) -> list[float]:
    nb = len(kv)
    if nb <= 1:
        return [0.0] * nb
    mx = max(kv)
    if mx < 0.05:
        return [0.0] * nb
    eps = 0.05 * mx + 0.02
    return [max(-cap_log, min(0.0, 2.0 * math.log((k + eps) / (mx + eps)))) for k in kv]


def gen_update_u_candidate(k_cur: list[float], ev3: list[float]) -> tuple[list[float], float]:
    """Exact DEV Track 2 generation-time Q3 plasticity update (returns new_K, L1 displacement)."""
    mn3 = min(ev3)
    c3 = [max(0.0, x - mn3) for x in ev3]
    m3 = max(c3)
    g3 = margin_of(c3) ** 3
    ef3 = m3 * g3
    a3 = (ef3 * ef3) / (ef3 * ef3 + 0.005 ** 2) if ef3 > 0.0 else 0.0
    if a3 <= 0.0:
        return list(k_cur), 0.0
    new_k = [max(0.0, min(100.0, (1.0 - 0.05 * a3) * k + 300.0 * a3 * g3 * cv)) for k, cv in zip(k_cur, c3)]
    disp = sum(abs(x - y) for x, y in zip(k_cur, new_k))
    return new_k, disp


def gen_update_frontier_hyst(k_cur: list[float], ev3: list[float]) -> tuple[list[float], float]:
    """Exact published Frontier v1 generation-time Q3 hysteresis update (for P3_add, Q3_hyst, U_orig_gen)."""
    mn3 = min(ev3)
    c3 = [max(0.0, x - mn3) for x in ev3]
    m3 = max(c3)
    a3 = (m3 * m3) / (m3 * m3 + 0.005 ** 2) if m3 > 0.0 else 0.0
    om = (1.0 - margin_of(k_cur)) ** 3
    new_k = [max(0.0, min(100.0, (1.0 - 0.05 * om * a3) * k + 300.0 * om * cv)) for k, cv in zip(k_cur, c3)]
    disp = sum(abs(x - y) for x, y in zip(k_cur, new_k))
    return new_k, disp


@dataclass
class LivingCursorState:
    nb: int
    page_neighbor_pad: int = 1
    sharpness_pad: int = 1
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
        act = (eff * eff) / (eff * eff + 0.015 ** 2) if eff > 0.0 else 0.0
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
        act = (eff * eff) / (eff * eff + 0.015 ** 2) if eff > 0.0 else 0.0
        rho = 0.85 * act
        self.K_cursor = [
            max(0.0, min(100.0, (1.0 - rho) * self.K_cursor[i] + 4000.0 * act * sh_g * chal[i]))
            for i in range(self.nb)
        ]


# ==============================================================================
# UNIFIED ATTENTION KERNEL (RADAR + 4D ISOLATED PREFILL + PHYSICAL HOT GATHER)
# ==============================================================================

class ReasoningEngineState:
    active: bool = False
    radar_layers: set[int] = set()
    kv_pre_len: int = 0
    num_blocks: int = 0
    tok_to_block: torch.Tensor | None = None
    bias_tensor: torch.Tensor | None = None       # [B, 1, 1, kv_pre_len] for Q_len == 1
    prefill_4d_mask: torch.Tensor | None = None   # [B, 1, Q_len, Q_len] for isolated prefill F
    radar_obs: dict[int, torch.Tensor] = {}
    # Persistent hot-slot physical gather (B == 1)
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


ST = ReasoningEngineState()


def reset_state() -> None:
    ST.active = False
    ST.radar_layers = set()
    ST.tok_to_block = None
    ST.bias_tensor = None
    ST.prefill_4d_mask = None
    ST.radar_obs = {}
    ST.physical_gather = False
    ST.hot_indices = None
    ST.hot_kv.clear()


def sync_device(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _to_additive_mask(mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return torch.where(
            mask,
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), float("-inf"), dtype=dtype, device=device),
        )
    return mask.to(dtype)


def reasoning_unified_sdpa(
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

    # 1. Exact 3D-BMM GQA-Native Cold Radar (K-only on radar_layers; bool-safe & additive-safe!)
    if ST.active and Q_len == 1 and lidx in ST.radar_layers and ST.tok_to_block is not None:
        aw = torch.bmm(
            query.reshape(B * H_kv, ng, D),
            key.reshape(B * H_kv, T_k, D).transpose(1, 2),
        ).reshape(B, H_q, T_k) * scaling
        if attention_mask is not None:
            aw = aw + _to_additive_mask(attention_mask[:, :, 0, :T_k], aw.dtype, aw.device)
        lse = torch.logsumexp(aw.float(), dim=-1, keepdim=True)
        aw_pre = aw[:, :, : ST.kv_pre_len].float()
        obs_full = torch.full((B, H_q, ST.num_blocks + 1), -1e9, dtype=torch.float32, device=aw.device)
        idx = ST.tok_to_block.unsqueeze(1).expand(B, H_q, ST.kv_pre_len)
        obs_full.scatter_reduce_(2, idx, aw_pre, reduce="amax", include_self=True)
        ST.radar_obs[lidx] = torch.exp(obs_full[:, :, 1:] - lse).detach()

    # 2. Persistent Hot-Slot Physical KV Gather (unpadded B == 1 for blind-64 prose scout)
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
            k_hot, v_hot = k_buf[:, :, :cur_len, :], v_buf[:, :, :cur_len, :]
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
            k_hot, v_hot = k_buf[:, :, :cur_len, :], v_buf[:, :, :cur_len, :]
        ST.step_hot_kv_tokens += int(k_hot.shape[2])
        ST.step_full_kv_tokens += T_k
        ST._cur_hot_buf_bytes += int(ST.hot_kv[lidx][0].numel() * ST.hot_kv[lidx][0].element_size() * 2)
        ST._cur_backing_kv_bytes += int(key.numel() * key.element_size() * 2)
        out = F.scaled_dot_product_attention(
            query, k_hot, v_hot, attn_mask=None, dropout_p=0.0, scale=scaling,
            is_causal=False, enable_gqa=(ng > 1),
        )
        return out.transpose(1, 2).contiguous(), None

    # 3. 4D Causal Prefill Isolation Mask OR Q_len == 1 Bias/Eviction OR Dense SDPA
    if Q_len == 1:
        ST.step_hot_kv_tokens += T_k
        ST.step_full_kv_tokens += T_k
        ST._cur_backing_kv_bytes += int(key.numel() * key.element_size() * 2)

    em = attention_mask[:, :, :, :T_k] if attention_mask is not None else None
    if ST.active and Q_len > 1 and ST.prefill_4d_mask is not None:
        if em is None:
            causal = torch.triu(
                torch.full((1, 1, Q_len, T_k), float("-inf"), dtype=query.dtype, device=query.device),
                diagonal=1,
            )
            em = causal.expand(B, 1, Q_len, T_k) + ST.prefill_4d_mask.to(query.dtype)
        else:
            em = _to_additive_mask(em, query.dtype, query.device) + ST.prefill_4d_mask.to(query.dtype)
    elif ST.active and Q_len == 1 and ST.bias_tensor is not None:
        if em is None:
            em = torch.zeros((B, 1, 1, T_k), dtype=query.dtype, device=query.device)
        else:
            em = _to_additive_mask(em, query.dtype, query.device).clone()
        em[:, :, :, : ST.kv_pre_len] = em[:, :, :, : ST.kv_pre_len] + ST.bias_tensor.to(em.dtype)

    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=em, dropout_p=0.0, scale=scaling,
        is_causal=(em is None and Q_len > 1), enable_gqa=(ng > 1),
    )
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("reasoning_unified_sdpa", reasoning_unified_sdpa)
ALL_MASK_ATTENTION_FUNCTIONS.register("reasoning_unified_sdpa", ALL_MASK_ATTENTION_FUNCTIONS["eager"])


# ==============================================================================
# TOKENIZATION, RETAINED INDICES, CACHE CLONING & EOS HELPERS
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
        "answer_token_spans": ans_tok_spans, "answer_required_pages": ans_req_pages,
        "input_ids_sha256_16": ids_digest,
        "handoff_token_id": int(ids[-1]),
        "handoff_suffix_ids": [int(x) for x in ids[-5:]],
    }


def build_retained_indices(spans: list[tuple[int, int]], pre_cut: int, hot_set: set[int]) -> list[int]:
    evicted = [False] * pre_cut
    for bi, (s, e) in enumerate(spans):
        if bi not in hot_set:
            for t in range(s, e):
                evicted[t] = True
    return [t for t in range(pre_cut) if not evicted[t]]


def compact_token_ids(inst: dict[str, Any], hot_set: set[int]) -> tuple[list[int], list[int]]:
    ret = build_retained_indices(inst["spans"], inst["pre_cut"], hot_set)
    ids = inst["ids"]
    return [ids[i] for i in ret] + ids[inst["pre_cut"]:], ret


def indices_digest_16(idxs: list[int]) -> str:
    return hashlib.sha256(",".join(str(x) for x in idxs).encode("utf-8")).hexdigest()[:16]


def get_eos_ids(model, tok) -> set[int]:
    eos = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    for src in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        ce = getattr(src, "eos_token_id", None) if src is not None else None
        if ce is not None:
            eos |= ({ce} if isinstance(ce, int) else set(ce))
    return {int(x) for x in eos if x is not None}


def clone_prefix_cache(past: DynamicCache) -> DynamicCache:
    """Create an exact detached copy of a DynamicCache so multiple arms can branch
    from identical untouched prefix KV without recomputing or mutating shared buffers."""
    nc = DynamicCache()
    for li, layer in enumerate(past.layers):
        nc.update(layer.keys.clone(), layer.values.clone(), li)
    return nc


def build_prefill_isolation_4d_mask(
    shifted_spans_batch: list[list[tuple[int, int]]],
    retained_blocks_batch: list[set[int]],
    pre_cut: int,
    device: str,
) -> torch.Tensor:
    """Build exact [B, 1, pre_cut, pre_cut] additive 4D isolation mask:
    float('-inf') strictly where query is retained, key is evicted, and key < query."""
    B = len(shifted_spans_batch)
    p4 = torch.zeros((B, 1, pre_cut, pre_cut), dtype=torch.float32, device=device)
    q_idx = torch.arange(pre_cut, device=device).unsqueeze(1)
    k_idx = torch.arange(pre_cut, device=device).unsqueeze(0)
    strict_causal = k_idx < q_idx
    for b in range(B):
        hot = retained_blocks_batch[b]
        ev_mask = torch.zeros(pre_cut, dtype=torch.bool, device=device)
        for bi, (s, e) in enumerate(shifted_spans_batch[b]):
            if bi not in hot:
                ev_mask[s:e] = True
        ret_mask = ~ev_mask
        p4[b, 0][ret_mask.unsqueeze(1) & ev_mask.unsqueeze(0) & strict_causal] = float("-inf")
    return p4


# ==============================================================================
# ARITHMETIC MULTI-ARM BATCHED ENGINE (F1_UnicityHandoff + F2_PrefillDecontam)
# ==============================================================================

def _build_strat_meta(tok, item: dict[str, Any], inst: dict[str, Any]) -> dict[str, int]:
    tgt = int(item["tgt"])
    ts, te = inst["spans"][tgt]
    return {
        "tname_tok_len": len(tok.encode(" " + item["tname"], add_special_tokens=False)),
        "tgt_block_tok_len": int(te - ts),
        "tgt_dist_to_handoff": int(len(inst["ids"]) - 1 - te),
    }


@torch.no_grad()
def run_arith_arms_batched(
    model, tok, device: str, items: list[dict[str, Any]], insts: list[dict[str, Any]],
    arms: list[str], q2_layers: list[int], q3_layers: list[int],
    batch_size: int = 16, max_new: int = 48,
    rand_slots: list[int] | None = None,
    tie_orders: list[list[int]] | None = None,
    force_slot_override: int | None = None,
    batch_stats_out: dict[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Execute any set of arithmetic arms over the exact same items in deterministic left-padded batches.
    Phase 1 untouched listening is shared across all non-dense arms in the call so U, S, F, C
    and all ablations/selector controls see identical Phase-1 listening vectors and `top_qend`!"""
    obs_all = set(q2_layers) | set(q3_layers)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = get_eos_ids(model, tok)

    groups: dict[tuple[int, int], list[int]] = {}
    for idx, inst in enumerate(insts):
        groups.setdefault((len(inst["ids"]) - inst["pre_cut"], len(inst["spans"])), []).append(idx)

    out_recs: dict[str, list[dict[str, Any] | None]] = {a: [None] * len(items) for a in arms}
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
                L_i = len(insts[oi]["ids"]); off = offs[b]
                full_ids[b, off:] = torch.tensor(insts[oi]["ids"], dtype=torch.long, device=device)
                full_mask[b, off:] = 1
                full_pos[b, off:] = torch.arange(L_i, dtype=torch.long, device=device)
                shifted_spans.append([(s + off, e + off) for (s, e) in insts[oi]["spans"]])

            t2b = torch.zeros((B, pre_cut), dtype=torch.long, device=device)
            for b in range(B):
                for bi, (s, e) in enumerate(shifted_spans[b]):
                    t2b[b, s:e] = bi + 1

            # 1. Shared untouched prefix prefill
            reset_state()
            out_pre = model(
                input_ids=full_ids[:, :pre_cut],
                attention_mask=full_mask[:, :pre_cut],
                position_ids=full_pos[:, :pre_cut],
                use_cache=True,
            )
            past_pre_base = out_pre.past_key_values

            # 2. Shared Phase-1 Untouched Question Listen (produces exact dense logits & radar vectors!)
            need_listen = any(a != "dense" for a in arms) and nb > 1
            past_listen = clone_prefix_cache(past_pre_base)
            K2 = [[0.0] * nb for _ in range(B)]
            K3 = [[0.0] * nb for _ in range(B)]
            q2_acc = [[0.0] * nb for _ in range(B)]
            ho3_ev = [[0.0] * nb for _ in range(B)]
            b2: dict[int, torch.Tensor] = {}
            b3: dict[int, torch.Tensor] = {}

            ST.active = True
            ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_layers = obs_all if need_listen else set()
            ST.bias_tensor = None
            last_logits_dense = None
            for col in range(pre_cut, max_in):
                ST.radar_obs = {}
                out = model(
                    input_ids=full_ids[:, col : col + 1],
                    attention_mask=full_mask[:, : col + 1],
                    position_ids=full_pos[:, col : col + 1],
                    past_key_values=past_listen, use_cache=True,
                )
                past_listen = out.past_key_values
                last_logits_dense = out.logits
                if ST.radar_obs:
                    e2_acc = torch.zeros((B, nb), dtype=torch.float32, device=device)
                    for l in q2_layers:
                        m = ST.radar_obs[l]
                        if l not in b2:
                            b2[l] = m.clone()
                        e2_acc += (m - b2[l]).clamp(min=0).mean(dim=1)
                        b2[l] = 0.98 * b2[l] + 0.02 * m
                    e3_acc = torch.zeros((B, nb), dtype=torch.float32, device=device)
                    for l in q3_layers:
                        m = ST.radar_obs[l]
                        if l not in b3:
                            b3[l] = m.clone()
                        e3_acc += (m - b3[l]).clamp(min=0).mean(dim=1)
                        b3[l] = 0.98 * b3[l] + 0.02 * m
                    r2 = (e2_acc / len(q2_layers)).cpu().tolist()
                    r3 = (e3_acc / len(q3_layers)).cpu().tolist()
                    for b in range(B):
                        ev2 = r2[b]; mn2 = min(ev2); c2 = [max(0.0, x - mn2) for x in ev2]
                        m2 = max(c2); sh2 = sharpness(c2); g2 = sh2 ** 4; ef2 = m2 * g2
                        a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015 ** 2) if ef2 > 0.0 else 0.0
                        K2[b] = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2[b], c2)]
                        for bi in range(nb):
                            q2_acc[b][bi] += c2[bi]
                        ev3 = r3[b]; mn3 = min(ev3); c3 = [max(0.0, x - mn3) for x in ev3]
                        m3 = max(c3); a3 = (m3 * m3) / (m3 * m3 + 0.005 ** 2) if m3 > 0.0 else 0.0
                        K3[b] = [max(0.0, min(100.0, (1.0 - 0.70 * a3) * k + 2000.0 * cv)) for k, cv in zip(K3[b], c3)]
                        ho3_ev[b] = r3[b]
            reset_state()

            # Precompute canonical question-end selector vectors for U, P3_add, Q3_hyst
            u_info = [compute_unicity_fusion(K2[b], K3[b], q2_acc[b], ho3_ev[b], "U") if nb > 1 else ([100.0], 0.0, 1.0, [100.0]) for b in range(B)]
            p3_info = [compute_unicity_fusion(K2[b], K3[b], q2_acc[b], ho3_ev[b], "P3_add") if nb > 1 else ([100.0], 0.0, 1.0, [100.0]) for b in range(B)]
            q3_info = [compute_unicity_fusion(K2[b], K3[b], q2_acc[b], ho3_ev[b], "Q3_hyst") if nb > 1 else ([100.0], 0.0, 0.0, [100.0]) for b in range(B)]

            def _top_of(vec: list[float], oi_idx: int) -> int:
                if nb <= 1:
                    return 0
                if max(vec) < 0.05:
                    return -1
                to = tie_orders[oi_idx] if tie_orders is not None else None
                return deterministic_argmax(vec, to)[0]

            top_u = [0 if nb <= 1 else (force_slot_override if force_slot_override is not None else deterministic_argmax(u_info[b][0], tie_orders[sub[b]] if tie_orders is not None else None)[0]) for b in range(B)]
            top_p3 = [0 if nb <= 1 else deterministic_argmax(p3_info[b][0], tie_orders[sub[b]] if tie_orders is not None else None)[0] for b in range(B)]
            top_q3 = [0 if nb <= 1 else deterministic_argmax(q3_info[b][0], tie_orders[sub[b]] if tie_orders is not None else None)[0] for b in range(B)]

            # Helper to decode dense / single-block bypass (exact identical path for nb == 1!)
            dense_cache_gens: tuple[list[list[int]], list[bool]] | None = None

            def get_dense_decode() -> tuple[list[list[int]], list[bool]]:
                nonlocal dense_cache_gens
                if dense_cache_gens is not None:
                    return dense_cache_gens
                reset_state()
                past_d = clone_prefix_cache(past_listen)
                nxt = last_logits_dense[:, -1, :].argmax(dim=-1, keepdim=True)
                gens = [[int(nxt[b, 0].item())] for b in range(B)]
                fin = [gens[b][0] in eos_ids for b in range(B)]
                cm = full_mask; npos = full_pos[:, -1:] + 1
                for _ in range(max_new - 1):
                    if all(fin):
                        break
                    cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    out_d = model(input_ids=nxt, attention_mask=cm, position_ids=npos, past_key_values=past_d, use_cache=True)
                    past_d = out_d.past_key_values
                    nxt = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    for b in range(B):
                        tid = int(nxt[b, 0].item())
                        if not fin[b]:
                            gens[b].append(tid)
                            if tid in eos_ids:
                                fin[b] = True
                    npos = npos + 1
                dense_cache_gens = (gens, fin)
                return gens, fin

            def _pack_record(
                arm_name: str, b: int, oi: int, gens_b: list[int], fin_b: bool,
                k_qend_b: list[float], k_fin_b: list[float], u2_b: float, w2_b: float, ho3_n_b: list[float],
                top_q_b: int, top_f_b: int, sel_slot: int, ret_idxs: list[int] | None,
                nz_upd: int, tot_disp: float,
            ) -> dict[str, Any]:
                pre_eos = []
                for t in gens_b:
                    if t in eos_ids:
                        break
                    pre_eos.append(t)
                it = items[oi]; ins = insts[oi]
                rec: dict[str, Any] = {
                    "world_id": it["world_id"],
                    "order": it["order"],
                    "arm": arm_name,
                    "tgt": it["tgt"],
                    "can": it["can"],
                    "spec": it["spec"],
                    "input_ids_sha256_16": ins["input_ids_sha256_16"],
                    "prompt_len": len(ins["ids"]),
                    "pre_cut": ins["pre_cut"],
                    "num_blocks": nb,
                    "handoff_token_id": ins["handoff_token_id"],
                    "k2_qend": [round(x, 4) for x in K2[b]],
                    "k3_qend": [round(x, 4) for x in K3[b]],
                    "q2_acc_qend": [round(x, 5) for x in q2_acc[b]],
                    "ho3_norm_qend": [round(x, 4) for x in ho3_n_b],
                    "k_fused_qend": [round(x, 4) for x in k_qend_b],
                    "k_final": [round(x, 4) for x in k_fin_b],
                    "u2": round(u2_b, 6),
                    "w2": round(w2_b, 6),
                    "top_qend": int(top_q_b),
                    "top_final": int(top_f_b),
                    "top_k2_qend": int(_top_of(K2[b], oi)) if nb > 1 else 0,
                    "top_ho3_qend": int(_top_of(ho3_n_b, oi)) if nb > 1 else 0,
                    "selected_slot": int(sel_slot),
                    "retained_token_count": int(len(ret_idxs)) if ret_idxs is not None else int(ins["pre_cut"]),
                    "retained_indices_sha256_16": indices_digest_16(ret_idxs) if ret_idxs is not None else "",
                    "gen_nonzero_updates": int(nz_upd),
                    "gen_total_disp": round(tot_disp, 6),
                    "gen_winner_flipped": bool(nb > 1 and top_q_b >= 0 and top_f_b >= 0 and top_f_b != top_q_b),
                    "gen_ids": gens_b,
                    "eos_hit": bool(fin_b),
                    "text": tok.decode(pre_eos, skip_special_tokens=True),
                    "strat": _build_strat_meta(tok, it, ins),
                }
                if "direction" in it:
                    rec["direction"] = it["direction"]
                    rec["wording_family"] = it["wording_family"]
                    rec["clause_order"] = it["clause_order"]
                return rec

            # Execute each requested arm cleanly!
            for arm_name in arms:
                # 1. Exact clean bypass (`nb <= 1`) OR `dense`
                if arm_name == "dense" or nb <= 1:
                    gens, fin = get_dense_decode()
                    for b, oi in enumerate(sub):
                        kq, u2_b, w2_b, ho_n = u_info[b]
                        out_recs[arm_name][oi] = _pack_record(
                            arm_name, b, oi, gens[b], fin[b],
                            kq if nb > 1 else [100.0], kq if nb > 1 else [100.0],
                            u2_b, w2_b, ho_n,
                            -1 if arm_name == "dense" else 0, -1 if arm_name == "dense" else 0,
                            -1 if arm_name == "dense" else 0, None, 0, 0.0,
                        )
                    continue

                # 2. Compact token-index re-prefill arms (`C`, `C_from_P3`, `C_from_Q3`, `C_from_rand`)
                if arm_name in ("C", "C_from_P3", "C_from_Q3", "C_from_rand"):
                    reset_state()
                    if arm_name == "C":
                        sel_slots = list(top_u)
                    elif arm_name == "C_from_P3":
                        sel_slots = list(top_p3)
                    elif arm_name == "C_from_Q3":
                        sel_slots = list(top_q3)
                    else:
                        if rand_slots is None:
                            raise RuntimeError("C_from_rand requires explicit deterministic rand_slots")
                        sel_slots = [int(rand_slots[oi]) for oi in sub]

                    seq_c: list[list[int]] = []
                    ret_list: list[list[int]] = []
                    for b, oi in enumerate(sub):
                        cids, ridx = compact_token_ids(insts[oi], {sel_slots[b]})
                        seq_c.append(cids); ret_list.append(ridx)
                    mx_c = max(len(x) for x in seq_c)
                    c_ids = torch.full((B, mx_c), pad_id, dtype=torch.long, device=device)
                    c_mask = torch.zeros((B, mx_c), dtype=torch.long, device=device)
                    c_pos = torch.zeros((B, mx_c), dtype=torch.long, device=device)
                    for b, s in enumerate(seq_c):
                        off = mx_c - len(s)
                        c_ids[b, off:] = torch.tensor(s, dtype=torch.long, device=device)
                        c_mask[b, off:] = 1
                        c_pos[b, off:] = torch.arange(len(s), dtype=torch.long, device=device)

                    out_c = model(input_ids=c_ids, attention_mask=c_mask, position_ids=c_pos, use_cache=True)
                    past_c = out_c.past_key_values
                    nxt_c = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gens_c = [[int(nxt_c[b, 0].item())] for b in range(B)]
                    fin_c = [gens_c[b][0] in eos_ids for b in range(B)]
                    cm_c = c_mask; npos_c = c_pos[:, -1:] + 1
                    for _ in range(max_new - 1):
                        if all(fin_c):
                            break
                        cm_c = torch.cat([cm_c, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                        out_c = model(input_ids=nxt_c, attention_mask=cm_c, position_ids=npos_c, past_key_values=past_c, use_cache=True)
                        past_c = out_c.past_key_values
                        nxt_c = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        for b in range(B):
                            tid = int(nxt_c[b, 0].item())
                            if not fin_c[b]:
                                gens_c[b].append(tid)
                                if tid in eos_ids:
                                    fin_c[b] = True
                        npos_c = npos_c + 1

                    for b, oi in enumerate(sub):
                        src_inf = u_info[b] if arm_name in ("C", "C_from_rand") else (p3_info[b] if arm_name == "C_from_P3" else q3_info[b])
                        kq, u2_b, w2_b, ho_n = src_inf
                        out_recs[arm_name][oi] = _pack_record(
                            arm_name, b, oi, gens_c[b], fin_c[b],
                            kq, kq, u2_b, w2_b, ho_n,
                            sel_slots[b], sel_slots[b], sel_slots[b], ret_list[b], 0, 0.0,
                        )
                    continue

                # 3. Original-position arms (`U`, `U_w2_half`, `U_k3_norm`, `U_cap_log16`, `U_frozen`,
                #    `U_orig_gen`, `P3_add`, `Q3_hyst`, `S` stale, `F` isolated fresh!)
                is_hard = arm_name in ("S", "F")
                is_isolated = (arm_name == "F")
                cap_log = CAP_LOG_FRONTIER if arm_name in ("P3_add", "Q3_hyst", "U_cap_log16") else CAP_LOG_DEEP
                gen_mode = (
                    "none" if arm_name in ("S", "F", "U_frozen")
                    else ("frontier" if arm_name in ("P3_add", "Q3_hyst", "U_orig_gen") else "u_candidate")
                )

                arm_fusions = [compute_unicity_fusion(K2[b], K3[b], q2_acc[b], ho3_ev[b], arm_name) for b in range(B)]
                K_qend_arm = [list(x[0]) for x in arm_fusions]
                K_cur = [list(x[0]) for x in arm_fusions]
                top_q_arm = [
                    top_u[b] if is_hard else _top_of(K_qend_arm[b], sub[b])
                    for b in range(B)
                ]
                b3_loc = {l: t.clone() for l, t in b3.items()}

                reset_state()
                if is_isolated:
                    p4 = build_prefill_isolation_4d_mask(shifted_spans, [{top_u[b]} for b in range(B)], pre_cut, device)
                    ST.active = True
                    ST.prefill_4d_mask = p4
                    out_p = model(
                        input_ids=full_ids[:, :pre_cut],
                        attention_mask=full_mask[:, :pre_cut],
                        position_ids=full_pos[:, :pre_cut],
                        use_cache=True,
                    )
                    ST.prefill_4d_mask = None
                    past = out_p.past_key_values
                else:
                    past = clone_prefix_cache(past_pre_base)

                def make_bt_arm(k_mat: list[list[float]]) -> torch.Tensor | None:
                    bt = torch.zeros((B, 1, 1, pre_cut), dtype=torch.float32, device=device)
                    any_nz = False
                    if is_hard:
                        for b in range(B):
                            w = top_u[b]
                            for bi, (s, e) in enumerate(shifted_spans[b]):
                                if bi != w:
                                    bt[b, 0, 0, s:e] = EVICT_HARD; any_nz = True
                    else:
                        for b in range(B):
                            for (s, e), dv in zip(shifted_spans[b], delta_of_coupling(k_mat[b], cap_log)):
                                if dv != 0.0:
                                    bt[b, 0, 0, s:e] = dv; any_nz = True
                    return bt if any_nz else None

                # Phase 2a: Question Suffix Replay under arm's mask/bias
                ST.active = True
                ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
                ST.radar_layers = set()
                bt_q = make_bt_arm(K_cur)
                last_logits = None
                for col in range(pre_cut, max_in):
                    ST.bias_tensor = bt_q
                    out_r = model(
                        input_ids=full_ids[:, col : col + 1],
                        attention_mask=full_mask[:, : col + 1],
                        position_ids=full_pos[:, col : col + 1],
                        past_key_values=past, use_cache=True,
                    )
                    past = out_r.past_key_values
                    last_logits = out_r.logits

                # Phase 2b: Decode (with exact plasticity telemetry!)
                nxt = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gens = [[int(nxt[b, 0].item())] for b in range(B)]
                fin = [gens[b][0] in eos_ids for b in range(B)]
                cm = full_mask; npos = full_pos[:, -1:] + 1
                nz_upds = [0] * B
                tot_disps = [0.0] * B
                ST.radar_layers = set(q3_layers) if gen_mode != "none" else set()

                for _ in range(max_new - 1):
                    if all(fin):
                        break
                    cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    ST.radar_obs = {}; ST.bias_tensor = make_bt_arm(K_cur)
                    out_g = model(input_ids=nxt, attention_mask=cm, position_ids=npos, past_key_values=past, use_cache=True)
                    past = out_g.past_key_values
                    if ST.radar_obs and gen_mode != "none":
                        e3_acc = torch.zeros((B, nb), dtype=torch.float32, device=device)
                        for l in q3_layers:
                            m = ST.radar_obs[l]
                            e3_acc += (m - b3_loc[l]).clamp(min=0).mean(dim=1)
                            b3_loc[l] = 0.98 * b3_loc[l] + 0.02 * m
                        r3 = (e3_acc / len(q3_layers)).cpu().tolist()
                        for b in range(B):
                            if fin[b]:
                                continue
                            if gen_mode == "u_candidate":
                                nk, disp = gen_update_u_candidate(K_cur[b], r3[b])
                            else:
                                nk, disp = gen_update_frontier_hyst(K_cur[b], r3[b])
                            if disp > 1e-9:
                                nz_upds[b] += 1
                                tot_disps[b] += disp
                            K_cur[b] = nk
                    nxt = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    for b in range(B):
                        tid = int(nxt[b, 0].item())
                        if not fin[b]:
                            gens[b].append(tid)
                            if tid in eos_ids:
                                fin[b] = True
                    npos = npos + 1

                reset_state()
                for b, oi in enumerate(sub):
                    _, u2_b, w2_b, ho_n = arm_fusions[b]
                    top_f = top_u[b] if is_hard else _top_of(K_cur[b], oi)
                    ret_idxs = build_retained_indices(insts[oi]["spans"], insts[oi]["pre_cut"], {top_u[b]}) if is_hard else None
                    out_recs[arm_name][oi] = _pack_record(
                        arm_name, b, oi, gens[b], fin[b],
                        K_qend_arm[b], K_cur[b], u2_b, w2_b, ho_n,
                        top_q_arm[b], top_f, (top_u[b] if is_hard else -1), ret_idxs,
                        nz_upds[b], tot_disps[b],
                    )

    if batch_stats_out is not None:
        batch_stats_out["max_batch_exercised"] = max_b_seen
    return {a: [r for r in rows if r is not None] for a, rows in out_recs.items()}


# ==============================================================================
# LISTENING-ONLY STRUCTURAL COMPETITION PROBE (k_match in {1, 2, 3, 6})
# ==============================================================================

@torch.no_grad()
def run_competition_probe_batched(
    model, tok, device: str, items: list[dict[str, Any]], insts: list[dict[str, Any]],
    q2_layers: list[int], q3_layers: list[int], batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Untouched Phase-1 listening only: records u2, w2, band disagreement, and routing for k_match."""
    obs_all = set(q2_layers) | set(q3_layers)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    groups: dict[tuple[int, int], list[int]] = {}
    for idx, inst in enumerate(insts):
        groups.setdefault((len(inst["ids"]) - inst["pre_cut"], len(inst["spans"])), []).append(idx)

    out_rows: list[dict[str, Any] | None] = [None] * len(items)
    for (qlen, nb), idxs in sorted(groups.items()):
        for st in range(0, len(idxs), batch_size):
            sub = idxs[st : st + batch_size]; B = len(sub)
            max_in = max(len(insts[i]["ids"]) for i in sub)
            offs = [max_in - len(insts[i]["ids"]) for i in sub]
            pre_cut = max_in - qlen
            full_ids = torch.full((B, max_in), pad_id, dtype=torch.long, device=device)
            full_mask = torch.zeros((B, max_in), dtype=torch.long, device=device)
            full_pos = torch.zeros((B, max_in), dtype=torch.long, device=device)
            t2b = torch.zeros((B, pre_cut), dtype=torch.long, device=device)
            for b, oi in enumerate(sub):
                L_i = len(insts[oi]["ids"]); off = offs[b]
                full_ids[b, off:] = torch.tensor(insts[oi]["ids"], dtype=torch.long, device=device)
                full_mask[b, off:] = 1
                full_pos[b, off:] = torch.arange(L_i, dtype=torch.long, device=device)
                for bi, (s, e) in enumerate(insts[oi]["spans"]):
                    t2b[b, s + off : e + off] = bi + 1

            reset_state()
            out_pre = model(input_ids=full_ids[:, :pre_cut], attention_mask=full_mask[:, :pre_cut], position_ids=full_pos[:, :pre_cut], use_cache=True)
            past = out_pre.past_key_values
            K2 = [[0.0] * nb for _ in range(B)]
            K3 = [[0.0] * nb for _ in range(B)]
            q2_acc = [[0.0] * nb for _ in range(B)]
            ho3_ev = [[0.0] * nb for _ in range(B)]
            b2: dict[int, torch.Tensor] = {}
            b3: dict[int, torch.Tensor] = {}

            ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_layers = obs_all; ST.bias_tensor = None
            for col in range(pre_cut, max_in):
                ST.radar_obs = {}
                out = model(
                    input_ids=full_ids[:, col : col + 1],
                    attention_mask=full_mask[:, : col + 1],
                    position_ids=full_pos[:, col : col + 1],
                    past_key_values=past, use_cache=True,
                )
                past = out.past_key_values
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
                    a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015 ** 2) if ef2 > 0.0 else 0.0
                    K2[b] = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2[b], c2)]
                    for bi in range(nb): q2_acc[b][bi] += c2[bi]
                    ev3 = r3[b]; mn3 = min(ev3); c3 = [max(0.0, x - mn3) for x in ev3]
                    m3 = max(c3); a3 = (m3 * m3) / (m3 * m3 + 0.005 ** 2) if m3 > 0.0 else 0.0
                    K3[b] = [max(0.0, min(100.0, (1.0 - 0.70 * a3) * k + 2000.0 * cv)) for k, cv in zip(K3[b], c3)]
                    ho3_ev[b] = r3[b]
            reset_state()

            for b, oi in enumerate(sub):
                it = items[oi]; ins = insts[oi]
                kb, u2_b, w2_b, ho_n = compute_unicity_fusion(K2[b], K3[b], q2_acc[b], ho3_ev[b], "U")
                t_u = deterministic_argmax(kb)[0]
                t_k2 = deterministic_argmax(K2[b])[0]
                t_ho3 = deterministic_argmax(ho_n)[0]
                ts, te = ins["spans"][int(it["tgt"])]
                out_rows[oi] = {
                    "world_id": it["world_id"], "order": it["order"], "k_match": it["k_match"],
                    "tgt": it["tgt"], "can": it["can"],
                    "input_ids_sha256_16": ins["input_ids_sha256_16"],
                    "prompt_len": len(ins["ids"]),
                    "tgt_tok_start": int(ts),
                    "tgt_dist_to_handoff": int(len(ins["ids"]) - 1 - te),
                    "u2": round(u2_b, 6), "w2": round(w2_b, 6),
                    "top_u": t_u, "top_k2": t_k2, "top_ho3": t_ho3,
                    "band_disagree": bool(t_k2 != t_ho3),
                    "k2_qend": [round(x, 4) for x in K2[b]],
                    "ho3_norm_qend": [round(x, 4) for x in ho_n],
                    "k_fused_qend": [round(x, 4) for x in kb],
                }
    return [r for r in out_rows if r is not None]


# ==============================================================================
# F3_BlindProseDecontam: BOUNDARY-FREE 3-HOP PROSE SCOUT + UNION DECONTAMINATION
# ==============================================================================

def make_yoked_random_union(
    spans: list[tuple[int, int]], pre_cut: int, target_pages: list[int], seed: int,
) -> list[int]:
    """Budget-matched deterministic random page subset matching EXACT page count
    and minimizing retained token count delta (including partial final-page handling; Astra §5)."""
    nb = len(spans)
    k = len(target_pages)
    if k >= nb:
        return list(range(nb))
    if k <= 0:
        return []
    target_toks = len(build_retained_indices(spans, pre_cut, set(target_pages)))
    page_lens = [e - s for (s, e) in spans]
    last_is_partial = (page_lens[-1] != page_lens[0])
    target_has_last = ((nb - 1) in target_pages)

    rr = random.Random(seed)
    if last_is_partial and target_has_last and k >= 1:
        # Include partial last page with exact same length so retained_toks matches EXACTLY!
        others = rr.sample(list(range(nb - 1)), k - 1)
        return sorted(others + [nb - 1])
    if last_is_partial and not target_has_last and (nb - 1) >= k:
        return sorted(rr.sample(list(range(nb - 1)), k))
    # Fallback: pick among 32 random k-subsets minimizing exact token error
    cands = [sorted(rr.sample(list(range(nb)), k)) for _ in range(32)]
    best_err = min(abs(len(build_retained_indices(spans, pre_cut, set(c))) - target_toks) for c in cands)
    best = [c for c in cands if abs(len(build_retained_indices(spans, pre_cut, set(c))) - target_toks) == best_err]
    return best[0]


@torch.no_grad()
def run_prose_scout_b1(
    model, tok, device: str, inst: dict[str, Any], item: dict[str, Any],
    arm: str, q2_layers: list[int], max_new: int = 26,
    use_physical: bool = True, tie_order: list[int] | None = None,
    phase_times_out: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run B=1 blind-64 prose `dense`, `living_phys`, or `living_masked` (exact Frontier v1 F2 law!)."""
    ids = inst["ids"]; spans = inst["spans"]; nb = len(spans); pre_cut = inst["pre_cut"]; T = len(ids)
    eos_ids = get_eos_ids(model, tok)
    pad_n = int(CONTROLLER_CONSTANTS["prose_page_neighbor_pad"])
    is_living = arm in ("living_phys", "living_masked")

    full_ids = torch.tensor([ids], dtype=torch.long, device=device)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    reset_state()
    if phase_times_out is not None:
        sync_device(device)
        t_p0 = time.perf_counter()
    out = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
    past = out.past_key_values; last_logits = out.logits
    if phase_times_out is not None:
        sync_device(device)
        phase_times_out["orig_prefill_ms"] = round((time.perf_counter() - t_p0) * 1000.0, 3)
        t_s0 = time.perf_counter()

    ctrl = LivingCursorState(
        nb=nb, page_neighbor_pad=pad_n, sharpness_pad=pad_n,
        refractory_steps=int(CONTROLLER_CONSTANTS["cursor_refractory_steps"]),
        wake_ratio=float(CONTROLLER_CONSTANTS["cursor_wake_ratio"]),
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
                    bt[0, 0, 0, s:e] = EVICT_HARD
            ST.bias_tensor = bt
        return fs, fault

    ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
    ST.radar_layers = set(q2_layers) if is_living else set()
    ST.physical_gather = False; ST.bias_tensor = None
    last_hot: frozenset[int] | None = None

    for col in range(pre_cut, T):
        ST.radar_obs = {}
        out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values; last_logits = out.logits
        if ST.radar_obs:
            ev_acc = torch.zeros((1, nb), dtype=torch.float32, device=device)
            for l in q2_layers:
                m = ST.radar_obs[l]
                if l not in bases: bases[l] = m.clone()
                ev_acc += (m - bases[l]).clamp(min=0).mean(dim=1)
                bases[l] = 0.98 * bases[l] + 0.02 * m
            ctrl.update_anchor((ev_acc / len(q2_layers))[0].cpu().tolist())

    ctrl.lock_question_end()

    def cur_hot_set() -> set[int]:
        if arm == "dense" or ctrl.anc_q is None:
            return set(range(nb))
        cs = ctrl.active_cores()
        return expand_pad(cs, nb, pad_n) if len(cs) < nb else set(range(nb))

    if is_living:
        past.crop(-(T - pre_cut))
        ST.radar_layers = set(); ST.hot_kv.clear()
        last_hot, _ = apply_hot(cur_hot_set(), None)
        for col in range(pre_cut, T):
            out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values; last_logits = out.logits
        ST.radar_layers = set(q2_layers)

    ST.step_hot_kv_tokens = 0; ST.step_full_kv_tokens = 0
    ST.max_hot_buf_bytes = 0; ST.max_backing_kv_bytes = 0

    next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if phase_times_out is not None:
        sync_device(device)
        phase_times_out["ttft_scout_ms"] = round((time.perf_counter() - t_p0) * 1000.0, 3)
        t_d0 = time.perf_counter()
    gen_ids: list[int] = [int(next_tok[0, 0].item())]
    eos_hit = gen_ids[0] in eos_ids
    hot_transitions: list[list[Any]] = [[0, sorted(cur_hot_set())]]
    dense_fallbacks = 0
    faults = 0

    for step_i in range(max_new - 1):
        if eos_hit:
            break
        ST._cur_hot_buf_bytes = 0; ST._cur_backing_kv_bytes = 0
        hs = cur_hot_set()
        if len(hs) == nb and arm != "dense":
            dense_fallbacks += 1
        if hot_transitions[-1][1] != sorted(hs):
            hot_transitions.append([step_i + 1, sorted(hs)])
        last_hot, faulted = apply_hot(hs, last_hot)
        if faulted and step_i > 0:
            faults += 1

        ST.radar_obs = {}
        out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        ST.max_hot_buf_bytes = max(ST.max_hot_buf_bytes, ST._cur_hot_buf_bytes)
        ST.max_backing_kv_bytes = max(ST.max_backing_kv_bytes, ST._cur_backing_kv_bytes)

        if ST.radar_obs and is_living:
            ev_acc = torch.zeros((1, nb), dtype=torch.float32, device=device)
            for l in q2_layers:
                m = ST.radar_obs[l]
                ev_acc += (m - bases[l]).clamp(min=0).mean(dim=1)
                bases[l] = 0.98 * bases[l] + 0.02 * m
            ctrl.update_cursor((ev_acc / len(q2_layers))[0].cpu().tolist())

        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(next_tok[0, 0].item())
        gen_ids.append(tid)
        if tid in eos_ids:
            eos_hit = True

    pre_eos = []
    for t in gen_ids:
        if t in eos_ids:
            break
        pre_eos.append(t)
    reset_state()
    if phase_times_out is not None:
        sync_device(device)
        t_fin = time.perf_counter()
        phase_times_out["scout_post_prefill_ms"] = round((t_fin - t_s0) * 1000.0, 3)
        phase_times_out["scout_decode_ms"] = round((t_fin - t_d0) * 1000.0, 3)

    union_pages = sorted(set().union(*(set(p) for _, p in hot_transitions)))
    ans_req = inst.get("answer_required_pages", [])
    union_cov_hops = [bool(req and set(req).issubset(union_pages)) for req in ans_req]

    return {
        "world_id": item["world_id"], "twin_id": item.get("twin_id", 0), "arm": arm,
        "input_ids_sha256_16": inst["input_ids_sha256_16"],
        "num_pages": nb, "pre_cut": pre_cut, "prompt_len": T,
        "answer_required_pages": ans_req,
        "anc_q": ctrl.anc_q, "hot_transitions": hot_transitions,
        "union_pages": union_pages, "union_page_count": len(union_pages),
        "union_retained_tok_count": len(build_retained_indices(spans, pre_cut, set(union_pages))),
        "union_covers_hops": union_cov_hops,
        "union_covers_all_hops": bool(union_cov_hops and all(union_cov_hops)),
        "faults": faults, "dense_fallbacks": dense_fallbacks,
        "hot_kv_toks": ST.step_hot_kv_tokens, "full_kv_toks": ST.step_full_kv_tokens,
        "gen_ids": gen_ids, "eos_hit": eos_hit,
        "text": tok.decode(pre_eos, skip_special_tokens=True),
    }


@torch.no_grad()
def run_prose_union_stage2_b1(
    model, tok, device: str, inst: dict[str, Any], item: dict[str, Any],
    arm: str, union_pages: list[int], max_new: int = 26,
) -> dict[str, Any]:
    """Run Stage-2 blind-64 union arm from scout's applied pages ONLY (scout answer & KV discarded!):
      - `stale_union_original`: untouched full prefill -> hard-evict pages not in union_pages
      - `fresh_union_original`: 4D isolated prefill at IDENTICAL original positions -> same hard-evict
      - `fresh_union_compact` / `yoked_random_union_compact`: exact token-index compaction & fresh decode."""
    ids = inst["ids"]; spans = inst["spans"]; nb = len(spans); pre_cut = inst["pre_cut"]; T = len(ids)
    eos_ids = get_eos_ids(model, tok)
    hot_set = set(union_pages)
    ret_idxs = build_retained_indices(spans, pre_cut, hot_set)
    reset_state()

    if arm in ("fresh_union_compact", "yoked_random_union_compact"):
        c_ids_list, _ = compact_token_ids(inst, hot_set)
        c_ids = torch.tensor([c_ids_list], dtype=torch.long, device=device)
        out = model(input_ids=c_ids, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids = [int(next_tok[0, 0].item())]
        eos_hit = gen_ids[0] in eos_ids
        for _ in range(max_new - 1):
            if eos_hit:
                break
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(next_tok[0, 0].item())
            gen_ids.append(tid)
            if tid in eos_ids:
                eos_hit = True
    elif arm in ("stale_union_original", "fresh_union_original"):
        full_ids = torch.tensor([ids], dtype=torch.long, device=device)
        if arm == "fresh_union_original":
            p4 = build_prefill_isolation_4d_mask([spans], [hot_set], pre_cut, device)
            ST.active = True; ST.prefill_4d_mask = p4
            out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
            ST.prefill_4d_mask = None
        else:
            out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
        past = out_p.past_key_values

        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=device)
        for bi, (s, e) in enumerate(spans):
            if bi not in hot_set:
                bt[0, 0, 0, s:e] = EVICT_HARD
        ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.radar_layers = set(); ST.bias_tensor = bt
        last_logits = None
        for col in range(pre_cut, T):
            out_q = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out_q.past_key_values; last_logits = out_q.logits
        next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids = [int(next_tok[0, 0].item())]
        eos_hit = gen_ids[0] in eos_ids
        for _ in range(max_new - 1):
            if eos_hit:
                break
            ST.bias_tensor = bt
            out_g = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out_g.past_key_values
            next_tok = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(next_tok[0, 0].item())
            gen_ids.append(tid)
            if tid in eos_ids:
                eos_hit = True
        reset_state()
    else:
        raise ValueError(f"unknown prose stage-2 arm: {arm!r}")

    pre_eos = []
    for t in gen_ids:
        if t in eos_ids:
            break
        pre_eos.append(t)
    ans_req = inst.get("answer_required_pages", [])
    union_cov_hops = [bool(req and set(req).issubset(hot_set)) for req in ans_req]

    return {
        "world_id": item["world_id"], "twin_id": item.get("twin_id", 0), "arm": arm,
        "input_ids_sha256_16": inst["input_ids_sha256_16"],
        "num_pages": nb, "pre_cut": pre_cut, "prompt_len": T,
        "answer_required_pages": ans_req,
        "union_pages": sorted(hot_set), "union_page_count": len(hot_set),
        "union_retained_tok_count": len(ret_idxs),
        "retained_indices_sha256_16": indices_digest_16(ret_idxs),
        "union_covers_hops": union_cov_hops,
        "union_covers_all_hops": bool(union_cov_hops and all(union_cov_hops)),
        "gen_ids": gen_ids, "eos_hit": eos_hit,
        "text": tok.decode(pre_eos, skip_special_tokens=True),
    }


# ==============================================================================
# BALANCED B=1 TIMING SUB-PROTOCOL (ZERO SHARED PREFILL BETWEEN ARMS; ASTRA §8)
# ==============================================================================

@torch.no_grad()
def time_arith_b1(
    model, tok, device: str, inst: dict[str, Any], arm: str,
    q2_layers: list[int], q3_layers: list[int], max_new: int = 48,
) -> dict[str, float]:
    """Full end-to-end B=1 timing from fresh original prompt (arms: dense, U, C)."""
    ids = inst["ids"]; spans = inst["spans"]; nb = len(spans); pre_cut = inst["pre_cut"]; T = len(ids)
    eos_ids = get_eos_ids(model, tok)
    full_ids = torch.tensor([ids], dtype=torch.long, device=device)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=device)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    reset_state()
    sync_device(device)
    t0 = time.perf_counter()

    if arm == "dense":
        out = model(input_ids=full_ids, use_cache=True)
        past = out.past_key_values
        sync_device(device); t_pre = time.perf_counter()
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        t_first = time.perf_counter()
        gen = [int(nxt[0, 0].item())]; fin = gen[0] in eos_ids
        for _ in range(max_new - 1):
            if fin: break
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item()); gen.append(tid)
            if tid in eos_ids: fin = True
        sync_device(device); t_end = time.perf_counter()
        return {
            "e2e_ms": round((t_end - t0) * 1000.0, 3),
            "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
            "selection_ms": 0.0, "retained_construct_ms": 0.0, "second_prefill_ms": 0.0,
            "final_decode_ms": round((t_end - t_pre) * 1000.0, 3),
            "ttft_final_ms": round((t_first - t0) * 1000.0, 3),
            "gen_tokens": float(len(gen)),
            "logical_kv_toks": float(T + sum(T + s for s in range(len(gen)))),
        }

    # U and C both start from fresh original prefill + Phase-1 listen
    out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
    past = out_p.past_key_values
    sync_device(device); t_pre = time.perf_counter()

    K2 = [0.0] * nb; q2_acc = [0.0] * nb; ho3_ev = [0.0] * nb
    b2: dict[int, torch.Tensor] = {}; b3: dict[int, torch.Tensor] = {}
    ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
    ST.radar_layers = set(q2_layers) | set(q3_layers); ST.bias_tensor = None
    for col in range(pre_cut, T):
        ST.radar_obs = {}
        out = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
        e2 = torch.zeros((1, nb), dtype=torch.float32, device=device)
        for l in q2_layers:
            m = ST.radar_obs[l]
            if l not in b2: b2[l] = m.clone()
            e2 += (m - b2[l]).clamp(min=0).mean(dim=1); b2[l] = 0.98 * b2[l] + 0.02 * m
        e3 = torch.zeros((1, nb), dtype=torch.float32, device=device)
        for l in q3_layers:
            m = ST.radar_obs[l]
            if l not in b3: b3[l] = m.clone()
            e3 += (m - b3[l]).clamp(min=0).mean(dim=1); b3[l] = 0.98 * b3[l] + 0.02 * m
        ev2 = (e2[0] / len(q2_layers)).cpu().tolist()
        mn2 = min(ev2); c2 = [max(0.0, x - mn2) for x in ev2]
        m2 = max(c2); sh2 = sharpness(c2); g2 = sh2 ** 4; ef2 = m2 * g2
        a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015 ** 2) if ef2 > 0.0 else 0.0
        K2 = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2, c2)]
        for bi in range(nb): q2_acc[bi] += c2[bi]
        ho3_ev = (e3[0] / len(q3_layers)).cpu().tolist()

    K_cur, _, _, _ = compute_unicity_fusion(K2, [0.0] * nb, q2_acc, ho3_ev, "U")
    top_q = deterministic_argmax(K_cur)[0]
    sync_device(device); t_sel = time.perf_counter()

    if arm == "C":
        reset_state()
        c_ids_list, _ = compact_token_ids(inst, {top_q})
        c_ids = torch.tensor([c_ids_list], dtype=torch.long, device=device)
        sync_device(device); t_ret = time.perf_counter()
        out_c = model(input_ids=c_ids, use_cache=True)
        past_c = out_c.past_key_values
        sync_device(device); t_p2 = time.perf_counter()
        nxt = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        t_first = time.perf_counter()
        gen = [int(nxt[0, 0].item())]; fin = gen[0] in eos_ids
        for _ in range(max_new - 1):
            if fin: break
            out_c = model(input_ids=nxt, past_key_values=past_c, use_cache=True)
            past_c = out_c.past_key_values
            nxt = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item()); gen.append(tid)
            if tid in eos_ids: fin = True
        sync_device(device); t_end = time.perf_counter()
        Lc = len(c_ids_list)
        return {
            "e2e_ms": round((t_end - t0) * 1000.0, 3),
            "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
            "selection_ms": round((t_sel - t_pre) * 1000.0, 3),
            "retained_construct_ms": round((t_ret - t_sel) * 1000.0, 3),
            "second_prefill_ms": round((t_p2 - t_ret) * 1000.0, 3),
            "final_decode_ms": round((t_end - t_p2) * 1000.0, 3),
            "ttft_final_ms": round((t_first - t0) * 1000.0, 3),
            "gen_tokens": float(len(gen)),
            "logical_kv_toks": float(T + Lc + sum(Lc + s for s in range(len(gen)))),
        }

    # arm == "U": crop-replay + live Q3 decode
    past.crop(-(T - pre_cut))
    ST.radar_layers = set()
    bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=device)
    for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
        if dv != 0.0: bt[0, 0, 0, s:e] = dv
    last_logits = None
    for col in range(pre_cut, T):
        ST.bias_tensor = bt
        out_r = model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
        past = out_r.past_key_values; last_logits = out_r.logits
    sync_device(device); t_p2 = time.perf_counter()
    nxt = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    t_first = time.perf_counter()
    gen = [int(nxt[0, 0].item())]; fin = gen[0] in eos_ids
    ST.radar_layers = set(q3_layers)
    for _ in range(max_new - 1):
        if fin: break
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=device)
        for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
            if dv != 0.0: bt[0, 0, 0, s:e] = dv
        ST.radar_obs = {}; ST.bias_tensor = bt
        out_g = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out_g.past_key_values
        e3 = torch.zeros((1, nb), dtype=torch.float32, device=device)
        for l in q3_layers:
            m = ST.radar_obs[l]
            e3 += (m - b3[l]).clamp(min=0).mean(dim=1); b3[l] = 0.98 * b3[l] + 0.02 * m
        K_cur, _ = gen_update_u_candidate(K_cur, (e3[0] / len(q3_layers)).cpu().tolist())
        nxt = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt[0, 0].item()); gen.append(tid)
        if tid in eos_ids: fin = True
    reset_state()
    sync_device(device); t_end = time.perf_counter()
    return {
        "e2e_ms": round((t_end - t0) * 1000.0, 3),
        "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
        "selection_ms": round((t_sel - t_pre) * 1000.0, 3),
        "retained_construct_ms": 0.0,
        "second_prefill_ms": round((t_p2 - t_sel) * 1000.0, 3),
        "final_decode_ms": round((t_end - t_p2) * 1000.0, 3),
        "ttft_final_ms": round((t_first - t0) * 1000.0, 3),
        "gen_tokens": float(len(gen)),
        "logical_kv_toks": float(T + (T - pre_cut) + sum(T + s for s in range(len(gen)))),
    }


@torch.no_grad()
def time_prose_b1(
    model, tok, device: str, inst: dict[str, Any], item: dict[str, Any], arm: str,
    q2_layers: list[int], tie_order: list[int], max_new: int = 26,
) -> dict[str, float]:
    """Full end-to-end B=1 timing from fresh original prompt (arms: dense, living_phys, fresh_union_compact)."""
    ids = inst["ids"]; spans = inst["spans"]; pre_cut = inst["pre_cut"]; T = len(ids)
    eos_ids = get_eos_ids(model, tok)
    reset_state()
    sync_device(device)
    t0 = time.perf_counter()

    if arm == "dense":
        full_ids = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=full_ids, use_cache=True)
        past = out.past_key_values
        sync_device(device); t_pre = time.perf_counter()
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        t_first = time.perf_counter()
        gen = [int(nxt[0, 0].item())]; fin = gen[0] in eos_ids
        for _ in range(max_new - 1):
            if fin: break
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item()); gen.append(tid)
            if tid in eos_ids: fin = True
        sync_device(device); t_end = time.perf_counter()
        return {
            "e2e_ms": round((t_end - t0) * 1000.0, 3),
            "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
            "scout_ms": 0.0, "retained_construct_ms": 0.0, "second_prefill_ms": 0.0,
            "final_decode_ms": round((t_end - t_pre) * 1000.0, 3),
            "ttft_final_ms": round((t_first - t0) * 1000.0, 3),
            "gen_tokens": float(len(gen)),
            "logical_kv_toks": float(T + sum(T + s for s in range(len(gen)))),
        }

    # Scout pass (used standalone for living_phys AND as Stage 1 for fresh_union_compact!)
    pt: dict[str, float] = {}
    scout_rec = run_prose_scout_b1(model, tok, device, inst, item, "living_phys", q2_layers, max_new=max_new, use_physical=True, tie_order=tie_order, phase_times_out=pt)
    sync_device(device); t_scout = time.perf_counter()
    if arm == "living_phys":
        # P2.4 fix: partition e2e_ms cleanly without double-counting scout_decode_ms!
        e2e_ms = round((t_scout - t0) * 1000.0, 3)
        op_ms = pt.get("orig_prefill_ms", 0.0)
        dec_ms = pt.get("scout_decode_ms", 0.0)
        return {
            "e2e_ms": e2e_ms,
            "orig_prefill_ms": op_ms,
            "scout_ms": round(max(0.0, e2e_ms - op_ms - dec_ms), 3),
            "retained_construct_ms": 0.0, "second_prefill_ms": 0.0,
            "final_decode_ms": dec_ms,
            "ttft_final_ms": pt.get("ttft_scout_ms", e2e_ms),
            "gen_tokens": float(len(scout_rec["gen_ids"])),
            "logical_kv_toks": float(T + scout_rec["hot_kv_toks"] / max(1, int(model.config.num_hidden_layers))),
        }

    # fresh_union_compact: Stage 2 compact re-prefill + final decode!
    c_ids_list, _ = compact_token_ids(inst, set(scout_rec["union_pages"]))
    c_ids = torch.tensor([c_ids_list], dtype=torch.long, device=device)
    sync_device(device); t_ret = time.perf_counter()
    out_c = model(input_ids=c_ids, use_cache=True)
    past_c = out_c.past_key_values
    sync_device(device); t_p2 = time.perf_counter()
    nxt = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    t_first = time.perf_counter()
    gen = [int(nxt[0, 0].item())]; fin = gen[0] in eos_ids
    for _ in range(max_new - 1):
        if fin: break
        out_c = model(input_ids=nxt, past_key_values=past_c, use_cache=True)
        past_c = out_c.past_key_values
        nxt = out_c.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt[0, 0].item()); gen.append(tid)
        if tid in eos_ids: fin = True
    sync_device(device); t_end = time.perf_counter()
    Lc = len(c_ids_list)
    scout_toks = T + scout_rec["hot_kv_toks"] / max(1, int(model.config.num_hidden_layers))
    return {
        "e2e_ms": round((t_end - t0) * 1000.0, 3),
        "orig_prefill_ms": pt.get("orig_prefill_ms", 0.0),
        "scout_ms": round((t_scout - t0) * 1000.0 - pt.get("orig_prefill_ms", 0.0), 3),
        "retained_construct_ms": round((t_ret - t_scout) * 1000.0, 3),
        "second_prefill_ms": round((t_p2 - t_ret) * 1000.0, 3),
        "final_decode_ms": round((t_end - t_p2) * 1000.0, 3),
        "ttft_final_ms": round((t_first - t0) * 1000.0, 3),
        "gen_tokens": float(len(gen)),
        "scout_gen_tokens": float(len(scout_rec["gen_ids"])),
        "logical_kv_toks": float(scout_toks + Lc + sum(Lc + s for s in range(len(gen)))),
    }


# ==============================================================================
# STARTUP DEV-ONLY PARITY & NEGATIVE-CONTROL MATRIX (ZERO CONF DATA!)
# ==============================================================================

@torch.no_grad()
def verify_dev_parity(model, tok, device: str, q2_layers: list[int], q3_layers: list[int]) -> dict[str, Any]:
    """Verify all 6 essential mechanical invariants strictly on DEV_PARITY_SEED=202 before conf inference."""
    from . import panel as P

    dev_arith = P.build_arith_panel("dev", P.DEV_PARITY_SEED, n_override=32)["conditions"]

    # 1. Handoff token ID (198) & suffix verification + Token-index vs String reconstruction equivalence!
    handoff_bad = 0
    slice_mismatches = 0
    slice_total = 0
    for cname in ("adv_negation", "status_switch", "multi_rev", "misleading"):
        for it in dev_arith[cname][:16]:
            ins = prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH)
            if ins["handoff_token_id"] != CONTROLLER_CONSTANTS["handoff_token_id"] or ins["handoff_suffix_ids"] != CONTROLLER_CONSTANTS["handoff_suffix_ids"]:
                handoff_bad += 1
            for bi in range(len(it["blocks"])):
                cids, _ = compact_token_ids(ins, {bi})
                s_ins = prepare_instance(tok, [it["blocks"][bi]], it["question"], P.SYS_ARITH, P.DEMO_ARITH)
                if cids != s_ins["ids"]:
                    slice_mismatches += 1
                slice_total += 1

    # 2. Forced First-Block Negative Control (b* == 0): S == F MUST be 100% exact token-ID identical!
    an_items = dev_arith["adv_negation"][:16]
    an_insts = [prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in an_items]
    fc_recs = run_arith_arms_batched(model, tok, device, an_items, an_insts, ["S", "F"], q2_layers, q3_layers, batch_size=16, max_new=P.ARITH_MAX_NEW_TOKENS, force_slot_override=0)
    forced_b0_sf_exact = sum(int(a["gen_ids"] == b["gen_ids"]) for a, b in zip(fc_recs["S"], fc_recs["F"]))

    # 3. Genuine B=16 Shared-Listen vs Standalone B=1 Parity across ALL 5 core arms (U, U_frozen, S, F, C)!
    pool_an = dev_arith["adv_negation"]
    pool_insts = [prepare_instance(tok, it["blocks"], it["question"], P.SYS_ARITH, P.DEMO_ARITH) for it in pool_an]
    by_qlen: dict[tuple[int, int], list[int]] = {}
    for idx, ins in enumerate(pool_insts):
        by_qlen.setdefault((len(ins["ids"]) - ins["pre_cut"], len(ins["spans"])), []).append(idx)
    big_grp = max(by_qlen.values(), key=len)
    if len(big_grp) < 16:
        raise RuntimeError(f"DEV parity could not form genuine B=16 group (max={len(big_grp)})")
    sel16 = big_grp[:16]
    p_items = [pool_an[i] for i in sel16]
    p_insts = [pool_insts[i] for i in sel16]
    bstats: dict[str, int] = {}
    par_arms = ["U", "U_frozen", "P3_add", "Q3_hyst", "S", "F", "C"]
    r_b16 = run_arith_arms_batched(model, tok, device, p_items, p_insts, par_arms, q2_layers, q3_layers, batch_size=16, max_new=P.ARITH_MAX_NEW_TOKENS, batch_stats_out=bstats)
    # Compare first 8 items standalone at B=1 (one arm at a time — proves shared-listen + cache cloning == fresh B=1!)
    b16_vs_b1: dict[str, str] = {}
    b16_ok = True
    for a in par_arms:
        r_b1 = run_arith_arms_batched(model, tok, device, p_items[:8], p_insts[:8], [a], q2_layers, q3_layers, batch_size=1, max_new=P.ARITH_MAX_NEW_TOKENS)[a]
        eq = sum(int(x["gen_ids"] == y["gen_ids"] and x["top_qend"] == y["top_qend"]) for x, y in zip(r_b16[a][:8], r_b1))
        b16_vs_b1[a] = f"{eq}/8"
        if eq != 8:
            b16_ok = False

    # 4. Blind-64 Prose Physical vs Masked Parity + Forced Prefix-0 Negative Control (stale == fresh on {0,1,2})!
    dev_prose = P.build_prose_panel("dev", P.DEV_PARITY_SEED, n_worlds=4, n_fillers=24)
    prose_phys_exact = 0
    prose_p0_exact = 0
    for w in dev_prose["worlds"]:
        it = w["twins"][0]
        ins = prepare_instance(tok, it["blocks"], it["question"], P.SYS_PROSE, P.DEMO_PROSE, blind_page_size=64, hop_indices=it["hops"], answer_substrings=it["answer_substrings"])
        rp = run_prose_scout_b1(model, tok, device, ins, it, "living_phys", q2_layers, max_new=24, use_physical=True)
        rm = run_prose_scout_b1(model, tok, device, ins, it, "living_masked", q2_layers, max_new=24, use_physical=False)
        if rp["gen_ids"] == rm["gen_ids"] and rp["hot_transitions"] == rm["hot_transitions"]:
            prose_phys_exact += 1
        rs0 = run_prose_union_stage2_b1(model, tok, device, ins, it, "stale_union_original", [0, 1, 2], max_new=24)
        rf0 = run_prose_union_stage2_b1(model, tok, device, ins, it, "fresh_union_original", [0, 1, 2], max_new=24)
        if rs0["gen_ids"] == rf0["gen_ids"]:
            prose_p0_exact += 1

    # 5. Persistent hot-slot KV buffer 2-rebuild + growth check (max_abs_err == 0.0)
    it0 = dev_prose["worlds"][0]["twins"][0]
    ins0 = prepare_instance(tok, it0["blocks"], it0["question"], P.SYS_PROSE, P.DEMO_PROSE, blind_page_size=64)
    ids0 = torch.tensor([ins0["ids"]], dtype=torch.long, device=device)
    pc0 = ins0["pre_cut"]; sp0 = ins0["spans"]; nb0 = len(sp0)
    reset_state()
    out0 = model(input_ids=ids0[:, :pc0], use_cache=True)
    past0 = out0.past_key_values
    old_hr = ST._hot_cap_headroom; ST._hot_cap_headroom = 2
    max_buf_err = 0.0
    L = int(model.config.num_hidden_layers)
    try:
        hi1 = torch.tensor(build_retained_indices(sp0, pc0, {0, 1, 8, 9, 10}), dtype=torch.long, device=device)
        ST.active = True; ST.physical_gather = True; ST.kv_pre_len = pc0; ST.hot_indices = hi1; ST.hot_version += 1
        for si in range(4):
            out0 = model(input_ids=ids0[:, pc0 + si : pc0 + si + 1], past_key_values=past0, use_cache=True)
            past0 = out0.past_key_values
        for li in (0, L // 2, L - 1):
            kf, vf = past0.layers[li].keys, past0.layers[li].values
            k_fr = torch.cat([kf.index_select(2, hi1), kf[:, :, pc0:, :]], dim=2)
            v_fr = torch.cat([vf.index_select(2, hi1), vf[:, :, pc0:, :]], dim=2)
            kb, vb, cl, _ = ST.hot_kv[li]
            max_buf_err = max(max_buf_err, float((kb[:, :, :cl, :] - k_fr).abs().max().item()), float((vb[:, :, :cl, :] - v_fr).abs().max().item()))
        hi2 = torch.tensor(build_retained_indices(sp0, pc0, {3, 4, 5, nb0 - 2, nb0 - 1}), dtype=torch.long, device=device)
        ST.hot_indices = hi2; ST.hot_version += 1
        for si in range(4, min(8, len(ins0["ids"]) - pc0)):
            out0 = model(input_ids=ids0[:, pc0 + si : pc0 + si + 1], past_key_values=past0, use_cache=True)
            past0 = out0.past_key_values
        for li in (0, L // 2, L - 1):
            kf, vf = past0.layers[li].keys, past0.layers[li].values
            k_fr = torch.cat([kf.index_select(2, hi2), kf[:, :, pc0:, :]], dim=2)
            v_fr = torch.cat([vf.index_select(2, hi2), vf[:, :, pc0:, :]], dim=2)
            kb, vb, cl, _ = ST.hot_kv[li]
            max_buf_err = max(max_buf_err, float((kb[:, :, :cl, :] - k_fr).abs().max().item()), float((vb[:, :, :cl, :] - v_fr).abs().max().item()))
    finally:
        ST._hot_cap_headroom = old_hr
        reset_state()

    tol = 0.0 if device != "cuda" else 1e-4
    ok = (
        handoff_bad == 0 and slice_mismatches == 0 and forced_b0_sf_exact == 16
        and b16_ok and int(bstats.get("max_batch_exercised", 0)) == 16
        and prose_phys_exact == 4 and prose_p0_exact == 4 and max_buf_err <= tol
    )
    res = {
        "parity_seed": P.DEV_PARITY_SEED,
        "parity_vocab_set": "DEV_REASONING",
        "handoff_suffix_mismatches": handoff_bad,
        "token_slice_vs_string_mismatches": f"{slice_mismatches}/{slice_total}",
        "forced_b0_stale_vs_fresh_exact": f"{forced_b0_sf_exact}/16",
        "arith_b16_shared_vs_b1_standalone": b16_vs_b1,
        "arith_max_batch_exercised": int(bstats.get("max_batch_exercised", 0)),
        "prose_b1_phys_vs_masked_exact": f"{prose_phys_exact}/4",
        "prose_prefix0_stale_vs_fresh_exact": f"{prose_p0_exact}/4",
        "persistent_2rebuilds_growth_max_err": max_buf_err,
        "all_passed": ok,
    }
    if not ok:
        raise RuntimeError(f"DEV PARITY FAILED: {res}")
    return res
