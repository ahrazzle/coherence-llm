"""Blind causal mid-layer living attention suppression engine (zero neural networks, zero weight edits).

Strict causal & reproducibility guarantees:
  1. Untouched full-precision dense prefill KV cache up to question start (CTRL inactive).
  2. Explicit unchanged RoPE position_ids across all arms.
  3. True PRE-CONTROLLER middle-half-layer softmax probabilities computed strictly BEFORE
     adding the already-committed suppression bias delta_{t,b} (zero post-bias positive feedback).
  4. Single end-of-token coupling commit: delta_{t,b} depends strictly on tokens < t.
  5. Exact parity with stock HF 'eager' attention when delta == 0 (asserted in run.py & test_suite.py).
"""
from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# Locked global controller constants (identical across all models & conditions)
CAP_LOG = math.log(16.0)       # max lateral suppression = -log(16) ~= -2.7726 nats
BETA_SUPPRESS = 2.0            # logarithmic suppression slope
GAIN = 400.0                   # attention-excess coupling gain
RHO_BASE = 0.03                # base homeostatic relaxation rate for living_ema
R_COORD = 66.0                 # matched coordination radius (2/66 ~= 0.0303) for living_clr / living_addK
BASE_EMA_KEEP = 0.98           # slow causal RoPE/block baseline persistence
ENTROPY_MIN_TOT = 0.25         # excess floor below which normalized entropy = 1.0
GATE_MIN = 0.01                # refractory plasticity floor
ACTIVE_MAX_THRESH = 0.05       # minimum winning excess before applying non-zero suppression
EPS_REL = 0.05                 # relative smoothing denominator in excess ratio
EPS_ABS = 0.02                 # absolute smoothing denominator in excess ratio
GEN_TOKENS = 44                # fixed greedy decode horizon

ALL_ARMS = [
    "dense",
    "causal_oracle",
    "causal_oracle_16",
    "lexical_cap16",
    "recency_cap16",
    "living_ema",
    "living_clr",
    "living_addK",
    "frozen_qend",
    "stateless",
    "shuffled",
]

CONDITION_ARMS: dict[str, list[str]] = {
    "clean": ["dense", "living_ema"],
    "neutral_pad": ["dense", "causal_oracle", "causal_oracle_16", "living_ema", "living_clr", "living_addK"],
    "misleading": list(ALL_ARMS),
    "multi_rev": list(ALL_ARMS),
}


class _BatchedMidAttnContext:
    def __init__(self) -> None:
        self.active: bool = False
        self.layer_lo: int = 0
        self.layer_hi: int = 0
        self.block_mask_zero: torch.Tensor | None = None  # (B, n_blocks, pre_cut) float32
        self.kv_pre_len: int = 0
        self.bias_tensor: torch.Tensor | None = None      # (B, 1, 1, pre_cut) model dtype
        self.mid_max_mass: list[torch.Tensor] = []        # list of (B, H, n_blocks) float32

    def reset_step(self) -> None:
        self.mid_max_mass = []


CTRL = _BatchedMidAttnContext()


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def living_mid_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)

    # 1. Exact native PRE-CONTROLLER attention logits
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # 2. On single-token active step (q_len == 1):
    #    (a) Record TRUE PRE-CONTROLLER middle-layer max-token softmax mass per block.
    #    (b) Apply ALREADY-COMMITTED additive suppression bias strictly to premise blocks.
    if CTRL.active and query.shape[2] == 1 and CTRL.block_mask_zero is not None:
        l_idx = getattr(module, "layer_idx", -1)
        if CTRL.layer_lo <= l_idx < CTRL.layer_hi:
            pre_prob = nn.functional.softmax(attn_weights.float(), dim=-1)[:, :, 0, : CTRL.kv_pre_len]
            blk_max = (pre_prob.unsqueeze(2) * CTRL.block_mask_zero.unsqueeze(1)).amax(dim=-1)
            CTRL.mid_max_mass.append(blk_max)

        if CTRL.bias_tensor is not None:
            attn_weights = attn_weights.clone()
            attn_weights[:, :, :, : CTRL.kv_pre_len] = attn_weights[:, :, :, : CTRL.kv_pre_len] + CTRL.bias_tensor

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def register_attention() -> None:
    ALL_ATTENTION_FUNCTIONS.register("living_mid", living_mid_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register("living_mid", ALL_MASK_ATTENTION_FUNCTIONS["eager"])


def bessel_i1_i0(x: float) -> float:
    t = torch.tensor(x, dtype=torch.float64)
    return float((torch.special.i1e(t) / torch.special.i0e(t).clamp_min(1e-12)).item())


def make_derangement(n: int, seed: int) -> list[int]:
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    perm = list(range(n))
    for _ in range(100):
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm
    return [(i + 1) % n for i in range(n)]


class LivingAttentionController:
    """Single-commit per-token causal attention-suppression controller (all 11 locked arms)."""

    def __init__(self, arm: str, n_blocks: int, target_idx: int, lex_scores: list[float], shuf_seed: int) -> None:
        if arm not in ALL_ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.n = n_blocks
        self.target_idx = target_idx
        self.lex_scores = list(lex_scores)
        self.perm = make_derangement(n_blocks, shuf_seed)
        self.step = 0
        self.base: torch.Tensor | None = None
        self.K = [0.0] * n_blocks
        self.K_clr = [1.0] * n_blocks
        self.last_cb = [0.0] * n_blocks
        self.dk_abs_sum = 0.0
        self.dk_updates = 0

    def excess_vec(self) -> list[float]:
        if self.arm in ("living_clr", "living_addK"):
            return [max(0.0, k - 1.0) for k in self.K_clr]
        if self.arm == "stateless":
            return [GAIN * v for v in self.last_cb]
        return list(self.K)

    def _norm_entropy(self) -> float:
        if self.n <= 1:
            return 0.0
        ex = self.excess_vec()
        tot = sum(ex)
        if tot < ENTROPY_MIN_TOT:
            return 1.0
        ps = [(v + 1e-6) / (tot + self.n * 1e-6) for v in ex]
        h = -sum(p * math.log(max(p, 1e-12)) for p in ps)
        return h / math.log(self.n)

    def current_delta(self) -> list[float]:
        if self.n <= 1 or self.arm == "dense":
            return [0.0] * self.n
        if self.arm == "causal_oracle":
            return [0.0 if i == self.target_idx else -1e4 for i in range(self.n)]
        if self.arm == "causal_oracle_16":
            return [0.0 if i == self.target_idx else -CAP_LOG for i in range(self.n)]
        if self.arm == "lexical_cap16":
            mx = max(self.lex_scores)
            if mx <= 0.0 or all(s == mx for s in self.lex_scores):
                return [0.0] * self.n
            return [0.0 if s == mx else -CAP_LOG for s in self.lex_scores]
        if self.arm == "recency_cap16":
            return [0.0 if i == self.n - 1 else -CAP_LOG for i in range(self.n)]
        if self.step < 2:
            return [0.0] * self.n

        ex = self.excess_vec()
        mx = max(ex)
        if mx < ACTIVE_MAX_THRESH:
            return [0.0] * self.n
        eps = EPS_REL * mx + EPS_ABS
        raw = [max(-CAP_LOG, min(0.0, BETA_SUPPRESS * math.log((v + eps) / (mx + eps)))) for v in ex]
        if self.arm == "shuffled":
            return [raw[self.perm[i]] for i in range(self.n)]
        return raw

    def update(self, m_lhb: torch.Tensor, is_question_tok: bool) -> None:
        self.step += 1
        if self.n <= 1 or self.arm in ("dense", "causal_oracle", "causal_oracle_16", "lexical_cap16", "recency_cap16"):
            return
        if self.arm == "frozen_qend" and not is_question_tok:
            return
        if self.base is None:
            self.base = m_lhb.clone()
            return

        exc_b = (m_lhb - self.base).clamp_min(0.0).mean(dim=(0, 1)).tolist()
        self.base = BASE_EMA_KEEP * self.base + (1.0 - BASE_EMA_KEEP) * m_lhb
        fl = min(exc_b)
        c_b = [max(0.0, v - fl) for v in exc_b]
        self.last_cb = c_b

        if self.arm == "stateless":
            return

        if self.arm in ("living_ema", "living_clr", "living_addK", "frozen_qend", "shuffled"):
            h = self._norm_entropy()
            gate = max(GATE_MIN, h ** 3)
        else:
            gate = 1.0

        rho = RHO_BASE * gate
        if self.arm in ("living_ema", "frozen_qend", "shuffled"):
            old_k = self.K
            new_k = [max(0.0, min(100.0, (1.0 - rho) * k + gate * GAIN * cb)) for k, cb in zip(old_k, c_b)]
            self.dk_abs_sum += sum(abs(a - b) for a, b in zip(new_k, old_k)) / self.n
            self.dk_updates += 1
            self.K = new_k
        elif self.arm in ("living_clr", "living_addK"):
            old_k = self.K_clr
            new_k = []
            for k, cb in zip(old_k, c_b):
                mult = bessel_i1_i0(k) if self.arm == "living_clr" else 1.0
                kn = k + gate * (GAIN * cb * mult - 2.0 * (k - 1.0) / R_COORD)
                new_k.append(max(0.1, min(100.0, kn)))
            self.dk_abs_sum += sum(abs(a - b) for a, b in zip(new_k, old_k)) / self.n
            self.dk_updates += 1
            self.K_clr = new_k

    def mean_abs_dk(self) -> float:
        return self.dk_abs_sum / self.dk_updates if self.dk_updates > 0 else 0.0

    def top1_matches_target(self) -> bool:
        if self.n <= 1:
            return True
        ex = self.excess_vec()
        if max(ex) <= 0.0:
            return False
        best = max(range(self.n), key=lambda i: ex[i])
        return best == self.target_idx


def _mean_loser_delta(ctrl: LivingAttentionController) -> float:
    if ctrl.n <= 1:
        return 0.0
    deltas = ctrl.current_delta()
    losers = [d for i, d in enumerate(deltas) if i != ctrl.target_idx]
    return sum(losers) / len(losers)


def _target_delta(ctrl: LivingAttentionController) -> float:
    if ctrl.n <= 1:
        return 0.0
    return ctrl.current_delta()[ctrl.target_idx]


@torch.no_grad()
def run_arm_batch(
    model,
    tok,
    device: str,
    dtype: torch.dtype,
    insts: list[dict[str, Any]],
    pair_ids: list[int],
    arm: str,
    max_new: int = GEN_TOKENS,
) -> list[dict[str, Any]]:
    """Run one batched arm with untouched dense prefill and exact unchanged RoPE position_ids."""
    B = len(insts)
    n_blocks = len(insts[0]["block_spans"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    if getattr(model.config, "eos_token_id", None) is not None:
        ce = model.config.eos_token_id
        eos_ids |= ({ce} if isinstance(ce, int) else set(ce))

    max_in = max(len(x["ids"]) for x in insts)
    offsets_pad = [max_in - len(x["ids"]) for x in insts]
    q_start_cols = [offsets_pad[b] + insts[b]["prefill_end"] for b in range(B)]
    pre_cut = min(min(q_start_cols), max_in - 1)

    full_ids = torch.full((B, max_in), pad_id, dtype=torch.long, device=device)
    full_mask = torch.zeros((B, max_in), dtype=torch.long, device=device)
    full_pos = torch.zeros((B, max_in), dtype=torch.long, device=device)
    for b in range(B):
        L = len(insts[b]["ids"])
        off = offsets_pad[b]
        full_ids[b, off:] = torch.tensor(insts[b]["ids"], dtype=torch.long, device=device)
        full_mask[b, off:] = 1
        full_pos[b, off:] = torch.arange(L, dtype=torch.long, device=device)

    shifted_spans = [
        [(s + offsets_pad[b], e + offsets_pad[b]) for (s, e) in insts[b]["block_spans"]]
        for b in range(B)
    ]
    for b in range(B):
        for s, e in shifted_spans[b]:
            if e > pre_cut:
                raise RuntimeError(f"block span ({s},{e}) crosses pre_cut={pre_cut}")

    block_mask_zero = torch.zeros((B, n_blocks, pre_cut), dtype=torch.float32, device=device)
    for b in range(B):
        for bi, (s, e) in enumerate(shifted_spans[b]):
            block_mask_zero[b, bi, s:e] = 1.0

    # Pair-shared shuffle seed ensures counterfactual Order 0 & Order 1 share identical derangement!
    ctrls = [
        LivingAttentionController(arm, n_blocks, insts[b]["target_idx"], insts[b]["lex_scores"], 70000 + pair_ids[b])
        for b in range(B)
    ]

    def build_bias(active_rows: list[bool]) -> torch.Tensor | None:
        if arm == "dense" or n_blocks <= 1:
            return None
        bt = torch.zeros((B, 1, 1, pre_cut), dtype=dtype, device=device)
        any_nz = False
        for b in range(B):
            if not active_rows[b]:
                continue
            for (s, e), dv in zip(shifted_spans[b], ctrls[b].current_delta()):
                if dv != 0.0:
                    bt[b, 0, 0, s:e] = dv
                    any_nz = True
        return bt if any_nz else None

    # 1. UNTOUCHED FULL-PRECISION DENSE PREFILL up to pre_cut
    CTRL.active = False
    CTRL.block_mask_zero = None
    CTRL.bias_tensor = None
    out = model(
        input_ids=full_ids[:, :pre_cut],
        attention_mask=full_mask[:, :pre_cut],
        position_ids=full_pos[:, :pre_cut],
        use_cache=True,
    )
    past = out.past_key_values

    # 2. Causal single-token pass across question tokens [pre_cut .. max_in - 1]
    L_tot = model.config.num_hidden_layers
    CTRL.active = True
    CTRL.layer_lo = L_tot // 4
    CTRL.layer_hi = (3 * L_tot) // 4
    CTRL.block_mask_zero = block_mask_zero
    CTRL.kv_pre_len = pre_cut

    last_logits = out.logits
    try:
        for col in range(pre_cut, max_in):
            active_rows = [col >= q_start_cols[b] for b in range(B)]
            CTRL.reset_step()
            CTRL.bias_tensor = build_bias(active_rows)
            out = model(
                input_ids=full_ids[:, col : col + 1],
                attention_mask=full_mask[:, : col + 1],
                position_ids=full_pos[:, col : col + 1],
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            last_logits = out.logits
            if CTRL.mid_max_mass:
                M_batch = torch.stack(CTRL.mid_max_mass, dim=0).cpu()
                for b in range(B):
                    if active_rows[b]:
                        ctrls[b].update(M_batch[:, b, :, :], is_question_tok=True)

        qend_hits = [ctrls[b].top1_matches_target() for b in range(B)]
        qend_loser_d = [_mean_loser_delta(ctrls[b]) for b in range(B)]
        qend_target_d = [_target_delta(ctrls[b]) for b in range(B)]

        # 3. Greedy decode (continuing causal single-commit living updates per generated token)
        next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gens = [next_tok]
        finished = torch.tensor([int(next_tok[b, 0].item()) in eos_ids for b in range(B)], device=device)
        cur_mask = full_mask
        next_pos = full_pos[:, -1:] + 1

        for _ in range(max_new - 1):
            if bool(finished.all()):
                break
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            active_rows = [not bool(finished[b].item()) for b in range(B)]
            CTRL.reset_step()
            CTRL.bias_tensor = build_bias(active_rows)
            out = model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                position_ids=next_pos,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            if CTRL.mid_max_mass:
                M_batch = torch.stack(CTRL.mid_max_mass, dim=0).cpu()
                for b in range(B):
                    if active_rows[b]:
                        ctrls[b].update(M_batch[:, b, :, :], is_question_tok=False)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gens.append(next_tok)
            step_fin = torch.tensor([int(next_tok[b, 0].item()) in eos_ids for b in range(B)], device=device)
            finished = finished | step_fin
            next_pos = next_pos + 1
    finally:
        CTRL.active = False
        CTRL.block_mask_zero = None
        CTRL.bias_tensor = None
        CTRL.reset_step()

    gen_mat = torch.cat(gens, dim=1).cpu().tolist()
    out_rows: list[dict[str, Any]] = []
    for b in range(B):
        raw_ids = gen_mat[b]
        pre_eos: list[int] = []
        for tid in raw_ids:
            if tid in eos_ids:
                break
            pre_eos.append(tid)
        out_rows.append({
            "gen_ids": pre_eos,
            "text": tok.decode(pre_eos, skip_special_tokens=True),
            "qend_hit": qend_hits[b],
            "end_hit": ctrls[b].top1_matches_target(),
            "qend_loser_delta": round(qend_loser_d[b], 4),
            "qend_target_delta": round(qend_target_d[b], 4),
            "end_loser_delta": round(_mean_loser_delta(ctrls[b]), 4),
            "end_target_delta": round(_target_delta(ctrls[b]), 4),
            "mean_abs_dk": round(ctrls[b].mean_abs_dk(), 6),
        })
    return out_rows
