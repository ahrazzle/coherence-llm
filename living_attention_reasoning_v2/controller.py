"""Two-Phase Read-Then-Focus Living Attention Suppression engine (v2).

Strict causal & reproducibility guarantees:
  1. Untouched full-precision dense prefill KV cache up to pre_cut (CTRL inactive).
  2. Explicit unchanged RoPE position_ids across all arms and during question-suffix replay.
  3. True PRE-CONTROLLER attention probabilities computed strictly BEFORE adding any committed
     suppression bias delta_{t,b} inside the observation band (Q3=[L//2, 3L//4) for v2 arms,
     Mid=[L//4, 3L//4) for v1 comparators), while committed bias applies across ALL layers 0..L-1.
  4. Explicit frozen ArmConfig dataclass per arm (zero implicit substring parameter overrides).
  5. Zero post-EOS updates; zero-bias rq crop+replay matches dense token-for-token (asserted).
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from panel import LISTEN_TRACE_GROUP, MODEL_CONDITION_ARMS

# Locked global constants (identical across all models & conditions)
CAP_LOG = math.log(16.0)        # max lateral suppression = -log(16) ~= -2.7726 nats
BASE_EMA_KEEP = 0.98            # slow causal RoPE/block baseline persistence
ENTROPY_MIN_TOT = 0.25          # v1 excess floor below which normalized entropy = 1.0
GATE_MIN = 0.01                 # v1 refractory plasticity floor
ACTIVE_MAX_THRESH = 0.05        # minimum winning excess before applying non-zero suppression
EPS_REL = 0.05                  # relative smoothing denominator in excess ratio
EPS_ABS = 0.02                  # absolute smoothing denominator in excess ratio
GEN_TOKENS = 44                 # greedy decode horizon (truncates early on EOS)

# Locked v2 Phase-1 activity-paced constants (identical across all models & conditions)
V2_C0 = 0.005                   # activity half-saturation scale
V2_RMAX = 0.70                  # max activity-paced Phase-1 relaxation rate
V2_INJECT_RAW = 10.0 / V2_C0    # 2000.0 linear injection scale (explicitly disclosed!)
V2_INJECT_LOG = 10.0            # log1p(c_b / c0) injection scale for bundled secondary arm
V2_FIXED_RHO = 0.35             # matched fixed-decay ablation rate
V2_HYST_RHO = 0.05              # Phase-2 living hysteresis base decay
V2_HYST_INJECT = 1.5 / V2_C0    # 300.0 Phase-2 living hysteresis linear injection scale

TIE_TOL = 1e-12


@dataclass(frozen=True)
class ArmConfig:
    name: str
    band: str              # "none", "mid", "q3"
    listen_mode: str       # "none", "oracle16", "v1_ema", "apraw", "fixed35", "last1", "aplog"
    replay_mode: str       # "none", "rq", "r1", "r0", "rq_zero_check"
    gen_mode: str          # "none", "v1_ema", "freeze", "hyst"
    beta: float            # logarithmic suppression slope
    shuffled: bool = False # pair-shared non-identity derangement applied to bias
    suppress_in_listen: bool = False  # True only for v1 online arms & oracle16


ARM_CONFIGS: dict[str, ArmConfig] = {
    "dense": ArmConfig(
        name="dense", band="none", listen_mode="none", replay_mode="none",
        gen_mode="none", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    "causal_oracle_16": ArmConfig(
        name="causal_oracle_16", band="none", listen_mode="oracle16", replay_mode="none",
        gen_mode="none", beta=2.0, shuffled=False, suppress_in_listen=True,
    ),
    "v1_living_ema": ArmConfig(
        name="v1_living_ema", band="mid", listen_mode="v1_ema", replay_mode="none",
        gen_mode="v1_ema", beta=2.0, shuffled=False, suppress_in_listen=True,
    ),
    "v1_frozen_qend": ArmConfig(
        name="v1_frozen_qend", band="mid", listen_mode="v1_ema", replay_mode="none",
        gen_mode="freeze", beta=2.0, shuffled=False, suppress_in_listen=True,
    ),
    # Sole prespecified primary controller P
    "P": ArmConfig(
        name="P", band="q3", listen_mode="apraw", replay_mode="rq",
        gen_mode="freeze", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    "rq_shuffled": ArmConfig(
        name="rq_shuffled", band="q3", listen_mode="apraw", replay_mode="rq",
        gen_mode="freeze", beta=2.0, shuffled=True, suppress_in_listen=False,
    ),
    "rq_r1": ArmConfig(
        name="rq_r1", band="q3", listen_mode="apraw", replay_mode="r1",
        gen_mode="freeze", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    "rq_r0": ArmConfig(
        name="rq_r0", band="q3", listen_mode="apraw", replay_mode="r0",
        gen_mode="freeze", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    "rq_fixed35": ArmConfig(
        name="rq_fixed35", band="q3", listen_mode="fixed35", replay_mode="rq",
        gen_mode="freeze", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    "rq_last1": ArmConfig(
        name="rq_last1", band="q3", listen_mode="last1", replay_mode="rq",
        gen_mode="freeze", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    "rq_apraw_hyst": ArmConfig(
        name="rq_apraw_hyst", band="q3", listen_mode="apraw", replay_mode="rq",
        gen_mode="hyst", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
    # Bundled encoding (log1p) + suppression slope (beta=4.0) secondary comparator
    "rq_aplog_b4": ArmConfig(
        name="rq_aplog_b4", band="q3", listen_mode="aplog", replay_mode="rq",
        gen_mode="freeze", beta=4.0, shuffled=False, suppress_in_listen=False,
    ),
    # Zero-bias cache-crop + replay verification arm (used in startup guard & unit suite)
    "rq_zero_check": ArmConfig(
        name="rq_zero_check", band="q3", listen_mode="none", replay_mode="rq_zero_check",
        gen_mode="none", beta=2.0, shuffled=False, suppress_in_listen=False,
    ),
}

# MODEL_CONDITION_ARMS and LISTEN_TRACE_GROUP are imported from panel.py (single source of truth for pure-stdlib score.py)

TRACE_SCHEMA: dict[str, Any] = {
    "winner_codes": {"-1": "zero_or_inactive", "-2": "tie_within_1e-12", "0..5": "unique_argmax_block"},
    "listen_trace_fields": ["tok_ids", "cb", "cb_top", "k_top", "k_margin", "rho", "gate"],
    "focus_fields": [
        "replay_start", "replay_len", "k_qend", "delta_qend",
        "latent_qend_top", "applied_qend_top", "first_gen_id",
    ],
    "gen_trace_fields_live_only": ["k_top", "k_margin", "dT", "dL", "abs_dk"],
    "gen_trace_timing": "consumed active pre-EOS generation tokens (0..gen_steps_active-1); dT/dL are post-update commitments applied at the next decode step",
    "gen_summary_fields": [
        "gen_steps_active", "first_lock_step", "first_loss_step",
        "recovery_count", "switch_count",
        "gen_clip_count", "total_clip_count", "gen_mean_abs_dk", "total_mean_abs_dk",
        "end_latent_top", "end_applied_top", "end_target_delta", "end_loser_delta",
    ],
}


def argmax_code(vec: list[float], positive_only: bool = True) -> int:
    """Return unique argmax index, -1 if zero/inactive, or -2 if tied within TIE_TOL."""
    if not vec:
        return -1
    mx = max(vec)
    if positive_only and mx <= TIE_TOL:
        return -1
    winners = [i for i, v in enumerate(vec) if (mx - v) <= TIE_TOL]
    if len(winners) > 1:
        return -2
    return winners[0]


def applied_winner_code(delta: list[float]) -> int:
    """Return unique least-suppressed block index from applied delta vector (-1 if all zero, -2 if tied)."""
    if not delta or all(abs(d) <= TIE_TOL for d in delta):
        return -1
    return argmax_code(delta, positive_only=False)


def contrast_margin(vec: list[float]) -> float:
    if len(vec) <= 1:
        return 1.0
    s = sorted(vec, reverse=True)
    if s[0] < ACTIVE_MAX_THRESH:
        return 0.0
    return max(0.0, min(1.0, (s[0] - s[1]) / (s[0] + 1e-6)))


def make_derangement(n: int, seed: int) -> list[int]:
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    perm = list(range(n))
    for _ in range(128):
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm
    return [(i + 1) % n for i in range(n)]


def layer_band_bounds(band: str, L_tot: int) -> tuple[int, int]:
    if band == "q3":
        return L_tot // 2, (3 * L_tot) // 4
    if band == "mid":
        return L_tot // 4, (3 * L_tot) // 4
    return 0, 0


class _BatchedMidAttnContext:
    def __init__(self) -> None:
        self.active: bool = False
        self.layer_lo: int = 0
        self.layer_hi: int = 0
        self.block_mask_zero: torch.Tensor | None = None
        self.kv_pre_len: int = 0
        self.bias_tensor: torch.Tensor | None = None
        self.mid_max_mass: list[torch.Tensor] = []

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

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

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


class LivingAttentionV2Controller:
    """Explicitly configured two-phase causal attention controller with full trace logging."""

    def __init__(self, arm: str, n_blocks: int, target_idx: int, pair_id: int) -> None:
        self.cfg: ArmConfig = ARM_CONFIGS[arm]
        self.arm = arm
        self.n = n_blocks
        self.target_idx = target_idx
        self.perm = make_derangement(n_blocks, 70000 + pair_id)

        self.step = 0
        self.base: torch.Tensor | None = None
        self.K = [0.0] * n_blocks
        self.last_cb = [0.0] * n_blocks

        # Direct Phase-1 listen traces
        self.l_tok_ids: list[int] = []
        self.l_cb: list[list[float]] = []
        self.l_cb_top: list[int] = []
        self.l_k_top: list[int] = []
        self.l_k_margin: list[float] = []
        self.l_rho: list[float] = []
        self.l_gate: list[float] = []

        # Direct Phase-2 generation traces & counters
        self.g_k_top: list[int] = []
        self.g_k_margin: list[float] = []
        self.g_dT: list[float] = []
        self.g_dL: list[float] = []
        self.g_abs_dk: list[float] = []

        self.listen_dk_abs_sum = 0.0
        self.listen_dk_updates = 0
        self.listen_clip_count = 0
        self.gen_dk_abs_sum = 0.0
        self.gen_dk_updates = 0
        self.gen_clip_count = 0

        # Track lock transitions across full sequence (listen + gen) and within generation
        self._gen_steps_active = 0
        self._first_lock_step: int | None = None
        self._first_loss_step: int | None = None
        self._recovery_count = 0
        self._switch_count = 0
        self._prev_gen_top: int | None = None
        self._ever_locked_in_gen = False
        self._was_locked_prev_gen = False

    def _norm_entropy(self) -> float:
        if self.n <= 1:
            return 0.0
        tot = sum(self.K)
        if tot < ENTROPY_MIN_TOT:
            return 1.0
        ps = [(v + 1e-6) / (tot + self.n * 1e-6) for v in self.K]
        h = -sum(p * math.log(max(p, 1e-12)) for p in ps)
        return h / math.log(self.n)

    def current_delta(self, phase: str) -> list[float]:
        """phase in {'listen', 'focus_q', 'gen'}."""
        if self.n <= 1 or self.cfg.listen_mode == "none":
            return [0.0] * self.n
        if self.cfg.listen_mode == "oracle16":
            return [0.0 if i == self.target_idx else -CAP_LOG for i in range(self.n)]
        if phase == "listen" and not self.cfg.suppress_in_listen:
            return [0.0] * self.n
        if self.step < 2:
            return [0.0] * self.n

        mx = max(self.K)
        if mx < ACTIVE_MAX_THRESH:
            return [0.0] * self.n
        eps = EPS_REL * mx + EPS_ABS
        raw = [
            max(-CAP_LOG, min(0.0, self.cfg.beta * math.log((v + eps) / (mx + eps))))
            for v in self.K
        ]
        if self.cfg.shuffled:
            return [raw[self.perm[i]] for i in range(self.n)]
        return raw

    def _apply_clip(self, vals: list[float], phase: str) -> list[float]:
        out: list[float] = []
        clips = 0
        for v in vals:
            if v < 0.0:
                clips += 1
                out.append(0.0)
            elif v > 100.0:
                clips += 1
                out.append(100.0)
            else:
                out.append(v)
        if phase == "listen":
            self.listen_clip_count += clips
        else:
            self.gen_clip_count += clips
        return out

    def update(self, m_lhb: torch.Tensor, phase: str, tok_id: int) -> None:
        """Update controller state strictly causally and log compact per-step trace."""
        if phase == "focus_q":
            # Focus replay holds committed Phase-1 K strictly unchanged!
            return
        if self.n <= 1 or self.cfg.listen_mode in ("none", "oracle16"):
            self.step += 1
            return

        if phase == "gen":
            self._gen_steps_active += 1
            if self.cfg.gen_mode == "freeze":
                # Record lock retention summary without altering K or base!
                cur_top = argmax_code(self.K, positive_only=True)
                self._record_gen_transition(cur_top, step_idx=self._gen_steps_active - 1)
                return

        self.step += 1
        if self.base is None:
            self.base = m_lhb.clone()
            if phase == "listen":
                self.l_tok_ids.append(tok_id)
                self.l_cb.append([0.0] * self.n)
                self.l_cb_top.append(-1)
                self.l_k_top.append(-1)
                self.l_k_margin.append(0.0)
                self.l_rho.append(0.0)
                self.l_gate.append(1.0)
            return

        exc_b = (m_lhb - self.base).clamp_min(0.0).mean(dim=(0, 1)).tolist()
        self.base = BASE_EMA_KEEP * self.base + (1.0 - BASE_EMA_KEEP) * m_lhb
        fl = min(exc_b)
        c_b = [max(0.0, v - fl) for v in exc_b]
        self.last_cb = c_b

        old_k = list(self.K)
        rho_used = 0.0
        gate_used = 1.0

        if phase == "listen":
            lm = self.cfg.listen_mode
            if lm == "v1_ema":
                h = self._norm_entropy()
                gate_used = max(GATE_MIN, h ** 3)
                rho_used = 0.03 * gate_used
                raw_k = [(1.0 - rho_used) * k + gate_used * 400.0 * cb for k, cb in zip(old_k, c_b)]
            elif lm == "apraw":
                mxc = max(c_b)
                act = (mxc * mxc) / (mxc * mxc + V2_C0 * V2_C0)
                rho_used = V2_RMAX * act
                raw_k = [(1.0 - rho_used) * k + V2_INJECT_RAW * cb for k, cb in zip(old_k, c_b)]
            elif lm == "fixed35":
                rho_used = V2_FIXED_RHO
                raw_k = [(1.0 - rho_used) * k + V2_INJECT_RAW * cb for k, cb in zip(old_k, c_b)]
            elif lm == "last1":
                rho_used = 1.0
                raw_k = [V2_INJECT_RAW * cb for cb in c_b]
            elif lm == "aplog":
                mxc = max(c_b)
                act = (mxc * mxc) / (mxc * mxc + V2_C0 * V2_C0)
                rho_used = V2_RMAX * act
                raw_k = [(1.0 - rho_used) * k + V2_INJECT_LOG * math.log1p(cb / V2_C0) for k, cb in zip(old_k, c_b)]
            else:
                raise ValueError(f"unknown listen_mode: {lm}")

            self.K = self._apply_clip(raw_k, phase="listen")
            abs_dk = sum(abs(a - b) for a, b in zip(self.K, old_k)) / self.n
            self.listen_dk_abs_sum += abs_dk
            self.listen_dk_updates += 1

            self.l_tok_ids.append(tok_id)
            self.l_cb.append([round(v, 5) for v in c_b])
            self.l_cb_top.append(argmax_code(c_b, positive_only=True))
            self.l_k_top.append(argmax_code(self.K, positive_only=True))
            self.l_k_margin.append(round(contrast_margin(self.K), 4))
            self.l_rho.append(round(rho_used, 4))
            self.l_gate.append(round(gate_used, 4))
        else:
            # Live Phase-2 generation updates (v1_ema or hyst)
            gm = self.cfg.gen_mode
            if gm == "v1_ema":
                h = self._norm_entropy()
                gate_used = max(GATE_MIN, h ** 3)
                rho_used = 0.03 * gate_used
                raw_k = [(1.0 - rho_used) * k + gate_used * 400.0 * cb for k, cb in zip(old_k, c_b)]
            elif gm == "hyst":
                margin = contrast_margin(old_k)
                openness = (1.0 - margin) ** 3
                mxc = max(c_b)
                act = (mxc * mxc) / (mxc * mxc + V2_C0 * V2_C0)
                rho_used = V2_HYST_RHO * openness * act
                raw_k = [(1.0 - rho_used) * k + V2_HYST_INJECT * openness * cb for k, cb in zip(old_k, c_b)]
            else:
                raise ValueError(f"unexpected live gen_mode: {gm}")

            self.K = self._apply_clip(raw_k, phase="gen")
            abs_dk = sum(abs(a - b) for a, b in zip(self.K, old_k)) / self.n
            self.gen_dk_abs_sum += abs_dk
            self.gen_dk_updates += 1

            cur_top = argmax_code(self.K, positive_only=True)
            cur_margin = contrast_margin(self.K)
            deltas = self.current_delta("gen")
            dT = deltas[self.target_idx]
            dL = sum(d for i, d in enumerate(deltas) if i != self.target_idx) / (self.n - 1)
            self.g_k_top.append(cur_top)
            self.g_k_margin.append(round(cur_margin, 4))
            self.g_dT.append(round(dT, 4))
            self.g_dL.append(round(dL, 4))
            self.g_abs_dk.append(round(abs_dk, 5))
            self._record_gen_transition(cur_top, step_idx=self._gen_steps_active - 1)

    def _record_gen_transition(self, cur_top: int, step_idx: int) -> None:
        is_locked = (cur_top == self.target_idx)
        if is_locked and self._first_lock_step is None:
            self._first_lock_step = step_idx
        if self._prev_gen_top is not None and cur_top != self._prev_gen_top:
            self._switch_count += 1
        if self._was_locked_prev_gen and not is_locked and self._first_loss_step is None:
            self._first_loss_step = step_idx
        if self._ever_locked_in_gen and (not self._was_locked_prev_gen) and is_locked:
            self._recovery_count += 1
        if is_locked:
            self._ever_locked_in_gen = True
        self._was_locked_prev_gen = is_locked
        self._prev_gen_top = cur_top

    def init_gen_lock_state(self) -> None:
        """Seed transition tracker from committed Phase-1 qEnd winner before gen step 0."""
        qtop = argmax_code(self.K, positive_only=True)
        self._prev_gen_top = qtop
        self._was_locked_prev_gen = (qtop == self.target_idx)
        self._ever_locked_in_gen = self._was_locked_prev_gen
        if self._was_locked_prev_gen:
            self._first_lock_step = -1  # already locked at qEnd

    def listen_trace_dict(self) -> dict[str, Any]:
        return {
            "tok_ids": self.l_tok_ids,
            "cb": self.l_cb,
            "cb_top": self.l_cb_top,
            "k_top": self.l_k_top,
            "k_margin": self.l_k_margin,
            "rho": self.l_rho,
            "gate": self.l_gate,
        }

    def gen_summary_dict(self) -> dict[str, Any]:
        deltas = self.current_delta("gen")
        dT = deltas[self.target_idx] if self.n > 1 else 0.0
        dL = (sum(d for i, d in enumerate(deltas) if i != self.target_idx) / (self.n - 1)) if self.n > 1 else 0.0
        end_lat = argmax_code(self.K, positive_only=True) if self.n > 1 else 0
        end_app = applied_winner_code(deltas) if self.n > 1 else 0
        tot_updates = self.listen_dk_updates + self.gen_dk_updates
        tot_abs_sum = self.listen_dk_abs_sum + self.gen_dk_abs_sum
        return {
            "gen_steps_active": self._gen_steps_active,
            "first_lock_step": self._first_lock_step,
            "first_loss_step": self._first_loss_step,
            "recovery_count": self._recovery_count,
            "switch_count": self._switch_count,
            "gen_clip_count": self.gen_clip_count,
            "total_clip_count": self.listen_clip_count + self.gen_clip_count,
            "gen_mean_abs_dk": round(self.gen_dk_abs_sum / self.gen_dk_updates, 6) if self.gen_dk_updates > 0 else 0.0,
            "total_mean_abs_dk": round(tot_abs_sum / tot_updates, 6) if tot_updates > 0 else 0.0,
            "end_latent_top": end_lat,
            "end_applied_top": end_app,
            "end_target_delta": round(dT, 4),
            "end_loser_delta": round(dL, 4),
        }

    def gen_trace_dict(self) -> dict[str, Any] | None:
        if self.cfg.gen_mode not in ("v1_ema", "hyst") or self.n <= 1:
            return None
        return {
            "k_top": self.g_k_top,
            "k_margin": self.g_k_margin,
            "dT": self.g_dT,
            "dL": self.g_dL,
            "abs_dk": self.g_abs_dk,
        }


def serialize_arm_configs() -> dict[str, dict[str, Any]]:
    return {k: asdict(v) for k, v in ARM_CONFIGS.items()}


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
    verify_replay_invariants: bool = False,
) -> list[dict[str, Any]]:
    """Execute one qlen-grouped batch with untouched dense prefill, optional question-suffix replay,
    unchanged RoPE position_ids, and direct per-token trace logging."""
    cfg = ARM_CONFIGS[arm]
    B = len(insts)
    n_blocks = len(insts[0]["block_spans"])
    L_tot = int(model.config.num_hidden_layers)
    lo, hi = layer_band_bounds(cfg.band, L_tot)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    for src_cfg in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        ce = getattr(src_cfg, "eos_token_id", None) if src_cfg is not None else None
        if ce is not None:
            eos_ids |= ({ce} if isinstance(ce, int) else set(ce))

    max_in = max(len(x["ids"]) for x in insts)
    offsets_pad = [max_in - len(x["ids"]) for x in insts]
    q_start_cols = [offsets_pad[b] + insts[b]["prefill_end"] for b in range(B)]
    pre_cut = min(min(q_start_cols), max_in - 1)
    # Because run.py groups batches by exact q_len, every row in a batch has identical q_start_cols[b] == pre_cut!
    for b in range(B):
        if q_start_cols[b] != pre_cut:
            raise RuntimeError(f"mixed q_len in batch: q_start_cols={q_start_cols}, pre_cut={pre_cut}")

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

    ctrls = [
        LivingAttentionV2Controller(arm, n_blocks, insts[b]["target_idx"], pair_ids[b])
        for b in range(B)
    ]

    def build_bias(active_rows: list[bool], phase: str) -> torch.Tensor | None:
        if cfg.listen_mode == "none" or n_blocks <= 1:
            return None
        bt = torch.zeros((B, 1, 1, pre_cut), dtype=dtype, device=device)
        any_nz = False
        for b in range(B):
            if not active_rows[b]:
                continue
            for (s, e), dv in zip(shifted_spans[b], ctrls[b].current_delta(phase)):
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

    prefix_k0_snap = past.layers[0].keys.clone() if verify_replay_invariants else None
    prefix_v0_snap = past.layers[0].values.clone() if verify_replay_invariants else None
    prefix_kl_snap = past.layers[-1].keys.clone() if verify_replay_invariants else None
    prefix_vl_snap = past.layers[-1].values.clone() if verify_replay_invariants else None

    # 2. Phase 1: Causal single-token pass across question suffix [pre_cut .. max_in - 1]
    CTRL.active = True
    CTRL.layer_lo = lo
    CTRL.layer_hi = hi
    CTRL.block_mask_zero = block_mask_zero
    CTRL.kv_pre_len = pre_cut

    last_logits = out.logits
    try:
        for col in range(pre_cut, max_in):
            active_rows = [True] * B
            CTRL.reset_step()
            CTRL.bias_tensor = build_bias(active_rows, phase="listen")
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
                    ctrls[b].update(M_batch[:, b, :, :], phase="listen", tok_id=int(full_ids[b, col].item()))
            else:
                for b in range(B):
                    ctrls[b].step += 1

        # Snapshot committed Phase-1 K & delta at qEnd
        k_qend_snaps = [[round(v, 5) for v in ctrls[b].K] for b in range(B)]
        d_qend_snaps = [[round(v, 4) for v in ctrls[b].current_delta("focus_q")] for b in range(B)]
        lat_qend_tops = [argmax_code(ctrls[b].K, positive_only=True) if n_blocks > 1 else 0 for b in range(B)]
        app_qend_tops = [applied_winner_code(ctrls[b].current_delta("focus_q")) if n_blocks > 1 else 0 for b in range(B)]

        # 2b. Phase 2 Focus Replay (strictly on question suffix; premise KV [:pre_cut] untouched!)
        replay_start = max_in
        replay_len = 0
        if cfg.replay_mode in ("rq", "rq_zero_check"):
            n_crop = max_in - pre_cut
            past.crop(-n_crop)
            if past.get_seq_length() != pre_cut:
                raise RuntimeError(f"crop mismatch: got {past.get_seq_length()} != pre_cut={pre_cut}")
            if verify_replay_invariants and prefix_k0_snap is not None and prefix_v0_snap is not None:
                if (
                    not torch.equal(past.layers[0].keys, prefix_k0_snap)
                    or not torch.equal(past.layers[0].values, prefix_v0_snap)
                    or not torch.equal(past.layers[-1].keys, prefix_kl_snap)
                    or not torch.equal(past.layers[-1].values, prefix_vl_snap)
                ):
                    raise RuntimeError("prefix KV cache altered by crop")
            replay_start = pre_cut
            replay_len = n_crop
            for col in range(pre_cut, max_in):
                CTRL.reset_step()
                CTRL.bias_tensor = build_bias([True] * B, phase="focus_q")
                out = model(
                    input_ids=full_ids[:, col : col + 1],
                    attention_mask=full_mask[:, : col + 1],
                    position_ids=full_pos[:, col : col + 1],
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                last_logits = out.logits
            if verify_replay_invariants:
                for b in range(B):
                    if [round(v, 5) for v in ctrls[b].K] != k_qend_snaps[b]:
                        raise RuntimeError("Phase-1 K mutated during focus_q replay")
        elif cfg.replay_mode == "r1" and n_blocks > 1:
            past.crop(-1)
            if past.get_seq_length() != max_in - 1:
                raise RuntimeError(f"r1 crop mismatch: got {past.get_seq_length()} != {max_in - 1}")
            replay_start = max_in - 1
            replay_len = 1
            col = max_in - 1
            CTRL.reset_step()
            CTRL.bias_tensor = build_bias([True] * B, phase="focus_q")
            out = model(
                input_ids=full_ids[:, col : col + 1],
                attention_mask=full_mask[:, : col + 1],
                position_ids=full_pos[:, col : col + 1],
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            last_logits = out.logits

        for b in range(B):
            ctrls[b].init_gen_lock_state()

        # 3. Phase 2 Greedy Decode (zero post-EOS updates!)
        next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        first_gen_ids = [int(next_tok[b, 0].item()) for b in range(B)]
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
            CTRL.bias_tensor = build_bias(active_rows, phase="gen")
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
                        ctrls[b].update(M_batch[:, b, :, :], phase="gen", tok_id=int(next_tok[b, 0].item()))
            else:
                for b in range(B):
                    if active_rows[b]:
                        ctrls[b].update(torch.zeros((1, 1, n_blocks)), phase="gen", tok_id=int(next_tok[b, 0].item()))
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
        # Convert replay_start to unpadded prompt-relative token index for exact reproducibility
        rel_replay_start = replay_start - offsets_pad[b]
        focus_rec = {
            "replay_start": rel_replay_start,
            "replay_len": replay_len,
            "k_qend": k_qend_snaps[b],
            "delta_qend": d_qend_snaps[b],
            "latent_qend_top": lat_qend_tops[b],
            "applied_qend_top": app_qend_tops[b],
            "first_gen_id": first_gen_ids[b],
        }
        out_rows.append({
            "gen_ids": pre_eos,
            "text": tok.decode(pre_eos, skip_special_tokens=True),
            "focus": focus_rec,
            "gen_summary": ctrls[b].gen_summary_dict(),
            "gen_trace": ctrls[b].gen_trace_dict(),
            "_listen_trace": ctrls[b].listen_trace_dict() if LISTEN_TRACE_GROUP[arm] is not None and n_blocks > 1 else None,
        })
    return out_rows
