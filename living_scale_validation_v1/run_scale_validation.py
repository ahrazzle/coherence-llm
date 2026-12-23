"""Pillar 3: Multi-Model Scale & Cross-Family Validation of Living Coherence Reasoning
(F1_UnicityHandoff + F2_PrefillDecontam + Track B Zero-Text Boundaries & Wavefront Relay).

Evaluates frozen open-weights models across scale and architecture families:
  - Qwen/Qwen2.5-3B-Instruct       (36L, GQA 16:2, 3B)
  - Qwen/Qwen2.5-7B-Instruct       (28L, GQA 28:4, 7B)
  - allenai/OLMo-2-1124-7B-Instruct (32L, MHA 32:32 + QK-Norm, independent family!)
  - Qwen/Qwen2.5-14B-Instruct      (48L, GQA 40:8, 14B)

Uses the exact graduated coherence_llm.living architecture-agnostic laws:
  - Single-pass whole-prompt suffix radar (`Q_len == T`, zero Python token loops!)
  - Quartile radar bands Q2 = [L//4, L//2), Q3 = [L//2, 3*L//4)
  - Compiled C++17 Phase-1 scan (with exact Python fallback)
  - Single-pass vectorized biased replay (`Q_len == L_q`)
  - Matched 5-arm comparison (`dense`, `U`, `S`, `F`, `C`) + `b* == 0` negative control
  - Track B `HeaderFree_Prose` + `OrigDelim_Headers` zero-text boundary + Wavefront Relay
  - Balanced B=1 GPU wall-clock latency timing!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# ==============================================================================
# 1. PURE-MATH COUPLING LAWS & C++17 NATIVE SCAN KERNEL
# ==============================================================================

CAP_LOG_DEEP = 8.0
EVICT_HARD = -1e4
UNICITY_TAU = 0.55
UNICITY_P = 6.0

_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
inline double sharpness_vec(const std::vector<double> & vec, int32_t pad) {
    const int32_t n = static_cast<int32_t>(vec.size());
    if (n <= 1) return 0.0;
    double top = vec[0];
    for (int32_t i = 1; i < n; ++i) if (vec[i] > top) top = vec[i];
    if (top <= 1e-12) return 0.0;
    int32_t p_star = 0;
    for (int32_t i = 0; i < n; ++i) { if (top - vec[i] <= 1e-12) { p_star = i; break; } }
    double second = 0.0;
    bool found = false;
    for (int32_t j = 0; j < n; ++j) {
        if (std::abs(j - p_star) > pad) {
            if (!found || vec[j] > second) { second = vec[j]; found = true; }
        }
    }
    if (!found) second = 0.0;
    return std::max(0.0, std::min(1.0, (top - second) / (top + 1e-12)));
}
inline double margin_vec(const std::vector<double> & vec) {
    if (vec.size() <= 1) return 0.0;
    double t1 = -1e300, t2 = -1e300;
    for (double v : vec) {
        if (v > t1) { t2 = t1; t1 = v; }
        else if (v > t2) { t2 = v; }
    }
    if (t1 < 0.05) return 0.0;
    return std::max(0.0, std::min(1.0, (t1 - t2) / (t1 + 1e-6)));
}
inline double hill_gate_val(double x, double tau, double p) {
    if (x <= 0.0) return 0.0;
    double xp = std::pow(x, p), tp = std::pow(tau, p);
    return xp / (xp + tp);
}
}  // namespace

extern "C" void living_phase1_scan(
    const float * obs_q2, const float * obs_q3,
    int32_t n_q2, int32_t n_q3, int32_t B, int32_t H_q, int32_t L_q, int32_t nb,
    double unicity_tau, double unicity_p,
    double * k2_out, double * k3_out, double * q2_acc_out, double * ho3_ev_out,
    double * ho3_norm_out, double * k_fused_out, double * u2_out, double * w2_out,
    float * b3_end_out
) {
    if (B <= 0 || H_q <= 0 || L_q <= 0 || nb <= 0) return;
    const size_t s_nb = nb, s_u = static_cast<size_t>(L_q) * s_nb;
    const size_t s_h = static_cast<size_t>(H_q) * s_u, s_b = static_cast<size_t>(B) * s_h;
    std::vector<float> b2(static_cast<size_t>(n_q2) * B * H_q * nb, 0.0f);
    std::vector<float> b3(static_cast<size_t>(n_q3) * B * H_q * nb, 0.0f);
    std::vector<double> k2(static_cast<size_t>(B) * nb, 0.0), k3(static_cast<size_t>(B) * nb, 0.0);
    std::vector<double> q2_acc(static_cast<size_t>(B) * nb, 0.0), ho3_ev(static_cast<size_t>(B) * nb, 0.0);
    std::vector<double> ev2(nb), ev3(nb), c2(nb), c3(nb);
    const double inv_hq = 1.0 / H_q;
    const double inv_nq2 = n_q2 > 0 ? 1.0 / n_q2 : 0.0;
    const double inv_nq3 = n_q3 > 0 ? 1.0 / n_q3 : 0.0;

    for (int32_t u = 0; u < L_q; ++u) {
        for (int32_t b = 0; b < B; ++b) {
            std::fill(ev2.begin(), ev2.end(), 0.0);
            std::fill(ev3.begin(), ev3.end(), 0.0);
            for (int32_t l = 0; l < n_q2; ++l) {
                for (int32_t h = 0; h < H_q; ++h) {
                    const float * mp = obs_q2 + l * s_b + b * s_h + h * s_u + u * s_nb;
                    float * bp = b2.data() + ((static_cast<size_t>(l) * B + b) * H_q + h) * nb;
                    if (u == 0) { for (int32_t bi = 0; bi < nb; ++bi) bp[bi] = mp[bi]; }
                    else {
                        for (int32_t bi = 0; bi < nb; ++bi) {
                            float d = mp[bi] - bp[bi];
                            if (d > 0.0f) ev2[bi] += static_cast<double>(d) * inv_hq;
                            bp[bi] = 0.98f * bp[bi] + 0.02f * mp[bi];
                        }
                    }
                }
            }
            for (int32_t l = 0; l < n_q3; ++l) {
                for (int32_t h = 0; h < H_q; ++h) {
                    const float * mp = obs_q3 + l * s_b + b * s_h + h * s_u + u * s_nb;
                    float * bp = b3.data() + ((static_cast<size_t>(l) * B + b) * H_q + h) * nb;
                    if (u == 0) { for (int32_t bi = 0; bi < nb; ++bi) bp[bi] = mp[bi]; }
                    else {
                        for (int32_t bi = 0; bi < nb; ++bi) {
                            float d = mp[bi] - bp[bi];
                            if (d > 0.0f) ev3[bi] += static_cast<double>(d) * inv_hq;
                            bp[bi] = 0.98f * bp[bi] + 0.02f * mp[bi];
                        }
                    }
                }
            }
            for (int32_t bi = 0; bi < nb; ++bi) { ev2[bi] *= inv_nq2; ev3[bi] *= inv_nq3; }
            double mn2 = *std::min_element(ev2.begin(), ev2.end()), m2 = 0.0;
            for (int32_t bi = 0; bi < nb; ++bi) { c2[bi] = std::max(0.0, ev2[bi] - mn2); m2 = std::max(m2, c2[bi]); }
            double sh2 = sharpness_vec(c2, 0), g2 = sh2 * sh2 * sh2 * sh2, ef2 = m2 * g2;
            double a2 = ef2 > 0.0 ? (ef2 * ef2) / (ef2 * ef2 + 0.015 * 0.015) : 0.0;
            for (int32_t bi = 0; bi < nb; ++bi) {
                size_t idx = static_cast<size_t>(b) * nb + bi;
                k2[idx] = std::max(0.0, std::min(100.0, (1.0 - 0.50 * a2) * k2[idx] + 1500.0 * a2 * g2 * c2[bi]));
                q2_acc[idx] += c2[bi];
            }
            double mn3 = *std::min_element(ev3.begin(), ev3.end()), m3 = 0.0;
            for (int32_t bi = 0; bi < nb; ++bi) { c3[bi] = std::max(0.0, ev3[bi] - mn3); m3 = std::max(m3, c3[bi]); }
            double a3 = m3 > 0.0 ? (m3 * m3) / (m3 * m3 + 0.005 * 0.005) : 0.0;
            for (int32_t bi = 0; bi < nb; ++bi) {
                size_t idx = static_cast<size_t>(b) * nb + bi;
                k3[idx] = std::max(0.0, std::min(100.0, (1.0 - 0.70 * a3) * k3[idx] + 2000.0 * c3[bi]));
                ho3_ev[idx] = ev3[bi];
            }
        }
    }
    if (b3_end_out != nullptr && !b3.empty()) std::copy(b3.begin(), b3.end(), b3_end_out);
    std::vector<double> ta(nb), th(nb);
    for (int32_t b = 0; b < B; ++b) {
        size_t off = static_cast<size_t>(b) * nb;
        for (int32_t bi = 0; bi < nb; ++bi) {
            k2_out[off + bi] = k2[off + bi]; k3_out[off + bi] = k3[off + bi];
            q2_acc_out[off + bi] = q2_acc[off + bi]; ho3_ev_out[off + bi] = ho3_ev[off + bi];
            ta[bi] = q2_acc[off + bi]; th[bi] = ho3_ev[off + bi];
        }
        double u2 = margin_vec(ta), w2 = hill_gate_val(u2, unicity_tau, unicity_p);
        u2_out[b] = u2; w2_out[b] = w2;
        double mn = *std::min_element(th.begin(), th.end()), mx = 0.0;
        for (int32_t bi = 0; bi < nb; ++bi) { th[bi] = std::max(0.0, th[bi] - mn); mx = std::max(mx, th[bi]); }
        for (int32_t bi = 0; bi < nb; ++bi) {
            double hn = mx > 1e-12 ? 100.0 * th[bi] / mx : 0.0;
            ho3_norm_out[off + bi] = hn;
            k_fused_out[off + bi] = std::min(100.0, (1.0 - w2) * hn + w2 * k2[off + bi]);
        }
    }
}
"""

_NAT_LIB: ctypes.CDLL | None = None


def _load_native() -> ctypes.CDLL | None:
    global _NAT_LIB
    if _NAT_LIB is not None:
        return _NAT_LIB
    import platform as _plat
    cxx = None
    for cand in (["/usr/bin/c++", "/usr/bin/clang++"] if _plat.system() == "Darwin" else []) + [
        shutil.which("g++"), shutil.which("c++"), shutil.which("clang++"),
    ]:
        if cand and os.path.isfile(cand):
            cxx = cand
            break
    if not cxx:
        return None
    td = Path(tempfile.gettempdir()) / "living_scale_nat"
    td.mkdir(parents=True, exist_ok=True)
    src = td / "scan.cpp"
    ext = ".dylib" if _plat.system() == "Darwin" else ".so"
    so = td / f"libscan{ext}"
    src.write_text(_CPP_SRC, encoding="utf-8")
    try:
        cmd = [cxx, "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)]
        if _plat.system() == "Darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        subprocess.run(cmd, check=True, capture_output=True)
        lib = ctypes.CDLL(str(so))
        fp, dp = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
        lib.living_phase1_scan.argtypes = [
            fp, fp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, dp, dp, dp, dp, dp, dp, dp, dp, fp,
        ]
        lib.living_phase1_scan.restype = None
        _NAT_LIB = lib
        return lib
    except Exception:
        return None


def _sync_dev(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _empty_dev_cache(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def sharpness(vec: list[float], pad: int = 0) -> float:
    n = len(vec)
    if n <= 1:
        return 0.0
    top = max(vec)
    if top <= 1e-12:
        return 0.0
    p_star = next(i for i, v in enumerate(vec) if top - v <= 1e-12)
    second = max((v for j, v in enumerate(vec) if abs(j - p_star) > pad), default=0.0)
    return max(0.0, min(1.0, (top - second) / (top + 1e-12)))


def margin_of(vec: list[float]) -> float:
    if len(vec) <= 1:
        return 0.0
    s = sorted(vec, reverse=True)
    if s[0] < 0.05:
        return 0.0
    return max(0.0, min(1.0, (s[0] - s[1]) / (s[0] + 1e-6)))


def delta_of_coupling(kv: list[float], cap_log: float = CAP_LOG_DEEP) -> list[float]:
    nb = len(kv)
    if nb <= 1:
        return [0.0] * nb
    mx = max(kv)
    if mx < 0.05:
        return [0.0] * nb
    eps = 0.05 * mx + 0.02
    return [max(-cap_log, min(0.0, 2.0 * math.log((k + eps) / (mx + eps)))) for k in kv]


def gen_update_u_candidate(k_cur: list[float], ev3: list[float]) -> tuple[list[float], float]:
    mn3 = min(ev3)
    c3 = [max(0.0, x - mn3) for x in ev3]
    m3 = max(c3)
    g3 = margin_of(c3) ** 3
    ef3 = m3 * g3
    a3 = (ef3 * ef3) / (ef3 * ef3 + 0.005**2) if ef3 > 0.0 else 0.0
    if a3 <= 0.0:
        return list(k_cur), 0.0
    nk = [max(0.0, min(100.0, (1.0 - 0.05 * a3) * k + 300.0 * a3 * g3 * cv)) for k, cv in zip(k_cur, c3)]
    return nk, sum(abs(x - y) for x, y in zip(k_cur, nk))


def phase1_scan(obs_q2: np.ndarray, obs_q3: np.ndarray) -> dict[str, Any]:
    q2c = np.ascontiguousarray(obs_q2, dtype=np.float32)
    q3c = np.ascontiguousarray(obs_q3, dtype=np.float32)
    n_q2, B, H_q, L_q, nb = q2c.shape
    n_q3 = q3c.shape[0]
    lib = _load_native()
    if lib is not None:
        k2 = np.zeros((B, nb), dtype=np.float64)
        k3 = np.zeros((B, nb), dtype=np.float64)
        q2_acc = np.zeros((B, nb), dtype=np.float64)
        ho3_ev = np.zeros((B, nb), dtype=np.float64)
        ho3_n = np.zeros((B, nb), dtype=np.float64)
        kf = np.zeros((B, nb), dtype=np.float64)
        u2 = np.zeros((B,), dtype=np.float64)
        w2 = np.zeros((B,), dtype=np.float64)
        b3e = np.zeros((n_q3, B, H_q, nb), dtype=np.float32)
        fp, dp = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
        lib.living_phase1_scan(
            q2c.ctypes.data_as(fp), q3c.ctypes.data_as(fp),
            n_q2, n_q3, B, H_q, L_q, nb, UNICITY_TAU, UNICITY_P,
            k2.ctypes.data_as(dp), k3.ctypes.data_as(dp), q2_acc.ctypes.data_as(dp),
            ho3_ev.ctypes.data_as(dp), ho3_n.ctypes.data_as(dp), kf.ctypes.data_as(dp),
            u2.ctypes.data_as(dp), w2.ctypes.data_as(dp), b3e.ctypes.data_as(fp),
        )
        return {"k_fused": kf.tolist(), "u2": u2.tolist(), "w2": w2.tolist(), "b3_end": b3e, "backend": "native_cpp"}
    # Pure Python fallback
    b2 = np.zeros((n_q2, B, H_q, nb), dtype=np.float32)
    b3 = np.zeros((n_q3, B, H_q, nb), dtype=np.float32)
    K2 = [[0.0] * nb for _ in range(B)]
    q2_acc_l = [[0.0] * nb for _ in range(B)]
    ho3_l = [[0.0] * nb for _ in range(B)]
    for u in range(L_q):
        if u == 0:
            b2[:] = q2c[:, :, :, 0, :]
            b3[:] = q3c[:, :, :, 0, :]
            r2 = np.zeros((B, nb))
            r3 = np.zeros((B, nb))
        else:
            r2 = np.maximum(0.0, q2c[:, :, :, u, :] - b2).mean(axis=2, dtype=np.float64).mean(axis=0)
            b2 = 0.98 * b2 + 0.02 * q2c[:, :, :, u, :]
            r3 = np.maximum(0.0, q3c[:, :, :, u, :] - b3).mean(axis=2, dtype=np.float64).mean(axis=0)
            b3 = 0.98 * b3 + 0.02 * q3c[:, :, :, u, :]
        for b in range(B):
            ev2 = r2[b].tolist(); mn2 = min(ev2); c2 = [max(0.0, x - mn2) for x in ev2]
            m2 = max(c2); sh2 = sharpness(c2); g2 = sh2**4; ef2 = m2 * g2
            a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015**2) if ef2 > 0.0 else 0.0
            K2[b] = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2[b], c2)]
            for bi in range(nb):
                q2_acc_l[b][bi] += c2[bi]
            ho3_l[b] = r3[b].tolist()
    kf_out, u2_out, w2_out = [], [], []
    for b in range(B):
        u2_b = margin_of(q2_acc_l[b])
        w2_b = (u2_b**UNICITY_P) / (u2_b**UNICITY_P + UNICITY_TAU**UNICITY_P) if u2_b > 0.0 else 0.0
        mn = min(ho3_l[b]); ch = [max(0.0, x - mn) for x in ho3_l[b]]; mx = max(ch)
        hn = [100.0 * x / mx for x in ch] if mx > 1e-12 else [0.0] * nb
        kf_out.append([min(100.0, (1.0 - w2_b) * h + w2_b * a) for a, h in zip(K2[b], hn)])
        u2_out.append(u2_b); w2_out.append(w2_b)
    return {"k_fused": kf_out, "u2": u2_out, "w2": w2_out, "b3_end": b3, "backend": "python"}


# ==============================================================================
# 2. VECTORIZED GQA-NATIVE SDPA HOOK (COMPATIBLE WITH QWEN2.5 & OLMO-2)
# ==============================================================================


@dataclass
class ScaleSDPAState:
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


ST = ScaleSDPAState()
ATTN_NAME = "living_scale_sdpa"


def _to_add(mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return torch.where(
            mask.to(device),
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), float("-inf"), dtype=dtype, device=device),
        )
    return mask.to(device=device, dtype=dtype)


def _rect_mask(pre_len: int, q_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t_k = pre_len + q_len
    i_idx = torch.arange(q_len, device=device).unsqueeze(1)
    j_idx = torch.arange(t_k, device=device).unsqueeze(0)
    return torch.where(
        j_idx <= (pre_len + i_idx),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), float("-inf"), dtype=dtype, device=device),
    ).view(1, 1, q_len, t_k)


def living_scale_sdpa(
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
    ng = getattr(module, "num_key_value_groups", max(1, H_q // max(H_kv, 1)))
    T_k = int(key.shape[2])

    if (
        ST.active
        and lidx in ST.radar_layers
        and ST.tok_to_block is not None
        and ST.num_blocks > 0
        and T_k >= ST.kv_pre_len
    ):
        q_off = int(ST.radar_q_offset)
        if 0 <= q_off < Q_len:
            q_sub = query[:, :, q_off:, :]
            L_r = int(q_sub.shape[2])
            aw = torch.bmm(
                q_sub.reshape(B * H_kv, ng * L_r, D),
                key.reshape(B * H_kv, T_k, D).transpose(1, 2),
            ).reshape(B, H_q, L_r, T_k) * scaling
            if attention_mask is not None:
                aw = aw + _to_add(attention_mask[:, :, q_off : q_off + L_r, :T_k], aw.dtype, aw.device)
            elif L_r > 1:
                aw = aw + _rect_mask(T_k - L_r, L_r, aw.dtype, aw.device)
            aw_f = aw.float()
            if ST.bias_tensor is not None and ST.radar_q_offset == 0 and L_r > 1:
                aw_f = aw_f.clone()
                aw_f[:, :, :, : ST.kv_pre_len] = aw_f[:, :, :, : ST.kv_pre_len] + ST.bias_tensor.to(
                    device=aw_f.device, dtype=torch.float32
                )
            lse = torch.logsumexp(aw_f, dim=-1, keepdim=True)
            aw_pre = aw_f[:, :, :, : ST.kv_pre_len]
            obs_full = torch.full((B, H_q, L_r, ST.num_blocks + 1), -1e9, dtype=torch.float32, device=aw.device)
            idx = ST.tok_to_block.view(B, 1, 1, ST.kv_pre_len).expand(B, H_q, L_r, ST.kv_pre_len)
            obs_full.scatter_reduce_(3, idx, aw_pre, reduce="amax", include_self=True)
            ST.radar_obs[lidx] = torch.exp(obs_full[:, :, :, 1:] - lse).detach()

    em = attention_mask[:, :, :, :T_k] if attention_mask is not None else None
    if ST.active and Q_len > 1 and ST.prefill_4d_mask is not None:
        if em is None:
            causal = torch.triu(
                torch.full((1, 1, Q_len, T_k), float("-inf"), dtype=query.dtype, device=query.device),
                diagonal=1,
            )
            em = causal.expand(B, 1, Q_len, T_k) + ST.prefill_4d_mask.to(device=query.device, dtype=query.dtype)
        else:
            em = _to_add(em, query.dtype, query.device) + ST.prefill_4d_mask.to(device=query.device, dtype=query.dtype)
    elif ST.active and ST.bias_tensor is not None and T_k >= ST.kv_pre_len:
        if em is None:
            if Q_len > 1:
                em = _rect_mask(T_k - Q_len, Q_len, query.dtype, query.device).expand(B, 1, Q_len, T_k).clone()
            else:
                em = torch.zeros((B, 1, 1, T_k), dtype=query.dtype, device=query.device)
        else:
            em = _to_add(em, query.dtype, query.device).clone()
        em[:, :, :, : ST.kv_pre_len] = em[:, :, :, : ST.kv_pre_len] + ST.bias_tensor.to(device=query.device, dtype=em.dtype)

    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=em, dropout_p=0.0, scale=scaling,
        is_causal=(em is None and Q_len > 1), enable_gqa=(ng > 1),
    )
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def attach_sdpa(model: nn.Module) -> Iterator[None]:
    if ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(ATTN_NAME, living_scale_sdpa)
    if ATTN_NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(ATTN_NAME, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    prev = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = ATTN_NAME
    ST.reset()
    try:
        yield
    finally:
        ST.reset()
        if prev is not None:
            model.config._attn_implementation = prev


def get_eos_ids(model: nn.Module, tok: Any) -> set[int]:
    eos = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    for src in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        ce = getattr(src, "eos_token_id", None) if src is not None else None
        if ce is not None:
            eos |= ({ce} if isinstance(ce, int) else set(ce))
    return {int(x) for x in eos if x is not None}


def render_chat(tok: Any, sys_p: str, demos: list[tuple[str, str]], user_body: str) -> str:
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "system", "content": sys_p}]
        for du, da in demos:
            msgs.append({"role": "user", "content": du})
            msgs.append({"role": "assistant", "content": da})
        msgs.append({"role": "user", "content": user_body})
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            msgs_nosys = []
            for idx, (du, da) in enumerate(demos):
                msgs_nosys.append({"role": "user", "content": (sys_p + "\n\n" + du) if idx == 0 else du})
                msgs_nosys.append({"role": "assistant", "content": da})
            msgs_nosys.append({"role": "user", "content": user_body if demos else (sys_p + "\n\n" + user_body)})
            return tok.apply_chat_template(msgs_nosys, tokenize=False, add_generation_prompt=True)
    demo_s = "\n\n".join(f"{du}\n{da}" for du, da in demos)
    return f"{sys_p}\n\n{demo_s}\n\n{user_body}\n"


def prepare_blocked(tok: Any, blocks: list[str], question: str, sys_p: str, demos: list[tuple[str, str]], sep: str = "\n") -> dict[str, Any]:
    prefix_text = sep.join(blocks)
    full_str = render_chat(tok, sys_p, demos, prefix_text + question)
    p_start = full_str.rfind(prefix_text)
    if p_start < 0:
        raise RuntimeError("prefix_text not found in rendered prompt")
    enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=False)
    ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]
    spans: list[tuple[int, int]] = []
    cur = p_start
    for btxt in blocks:
        bs = full_str.find(btxt, cur)
        if bs < 0:
            raise RuntimeError(f"block not found: {btxt[:40]!r}")
        be = bs + len(btxt)
        cur = be
        t0 = next(i for i, (a, b) in enumerate(offs) if b > bs)
        t1 = next((i for i, (a, b) in enumerate(offs) if a >= be), len(ids))
        spans.append((t0, t1))
    return {"ids": ids, "spans": spans, "doc_start": spans[0][0], "pre_cut": spans[-1][1]}


def build_retained_indices(spans: list[tuple[int, int]], pre_cut: int, hot_set: set[int]) -> list[int]:
    ev = [False] * pre_cut
    for bi, (s, e) in enumerate(spans):
        if bi not in hot_set:
            for t in range(max(0, s), min(pre_cut, e)):
                ev[t] = True
    return [t for t in range(pre_cut) if not ev[t]]


def build_4d_iso(spans: list[tuple[int, int]], hot_set: set[int], pre_cut: int, device: torch.device) -> torch.Tensor:
    p4 = torch.zeros((1, 1, pre_cut, pre_cut), dtype=torch.float32, device=device)
    q_idx = torch.arange(pre_cut, device=device).unsqueeze(1)
    k_idx = torch.arange(pre_cut, device=device).unsqueeze(0)
    ev = torch.zeros(pre_cut, dtype=torch.bool, device=device)
    for bi, (s, e) in enumerate(spans):
        if bi not in hot_set:
            ev[s:e] = True
    ret = ~ev
    p4[0, 0][ret.unsqueeze(1) & ev.unsqueeze(0) & (k_idx < q_idx)] = float("-inf")
    return p4


# ==============================================================================
# 3. BENCHMARK GENERATORS (ARITHMETIC 6-BLK & 18-BLK + HEADERFREE 3-HOP PROSE)
# ==============================================================================

SYS_ARITH = "Read the notes and compute ONLY the requested Case in exact order using the exact format shown."
DEMO_ARITH = [
    ("Case Zero: Start 7, add 2, multiply by 3, subtract 4.\nCompute the latest Case Zero.", "7 + 2 = 9 | 9 * 3 = 27 | 27 - 4 = 23"),
    ("Case Zero: Start 7, multiply by 3, add 2, subtract 4.\nCompute the latest Case Zero.", "7 * 3 = 21 | 21 + 2 = 23 | 23 - 4 = 19"),
]
SCALE_NAMES = [
    "Alder", "Bramble", "Cedar", "Drift", "Elmwood", "Fennel", "Grove", "Hazel",
    "Ivory", "Juniper", "Kestrel", "Linden", "Maple", "Nectar", "Orchid", "Poplar",
    "Quince", "Redwood", "Spruce", "Thistle", "Upland", "Verbena", "Willow", "Yarrow",
]
EXTRA_BAD_TAGS = [
    " (cancelled)", " (rejected)", " (void)", " (obsolete)", " (wrong draft)",
    " (superseded)", " (expired)", " (withdrawn)", " (retracted)", " (archived draft)",
    " (stale copy)", " (invalidated)", " (replaced)", " (old revision)",
    " (outdated)", " (deprecated)", " (discarded)",
]


def _eval_arith(x0: int, a: int, k: int, b: int, order: int) -> tuple[int, int, int]:
    if order == 0:
        s1 = x0 + a; s2 = s1 * k; s3 = s2 - b
    else:
        s1 = x0 * k; s2 = s1 + a; s3 = s2 - b
    return s1, s2, s3


def _fmt_case(name: str, tag: str, x0: int, a: int, k: int, b: int, order: int) -> str:
    if order == 0:
        return f"Case {name}{tag}: Start {x0}, add {a}, multiply by {k}, subtract {b}."
    return f"Case {name}{tag}: Start {x0}, multiply by {k}, add {a}, subtract {b}."


_STRICT_SEG = re.compile(r"^\s*([+-]?\d+)\s*([+\-*])\s*([+-]?\d+)\s*=\s*([+-]?\d+)\s*$")


def parse_arith_strict(txt: str, spec: list[int]) -> bool:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) != 1:
        return False
    segs = lines[0].split("|")
    if len(segs) != 3:
        return False
    parsed = []
    for seg in segs:
        m = _STRICT_SEG.match(seg)
        if not m:
            return False
        parsed.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))))
    x0, a, k, b, s1, s2, s3, order = spec
    exp = [(x0, "+", a, s1), (s1, "*", k, s2), (s2, "-", b, s3)] if order == 0 else [(x0, "*", k, s1), (s1, "+", a, s2), (s2, "-", b, s3)]
    return parsed == exp


def parse_arith_relaxed(txt: str, spec: list[int]) -> bool:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False
    nums = re.findall(r"=\s*([+-]?\d+)", lines[0])
    return bool(nums and int(nums[-1]) == int(spec[6]))


def build_arith_panel(seed: int, n_worlds: int = 24) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    conds: dict[str, list[dict[str, Any]]] = {
        "clean": [], "adv_negation_6": [], "status_switch_6": [],
        "adv_negation_18": [], "status_switch_18": [],
    }
    for wi in range(n_worlds):
        tname = SCALE_NAMES[wi % len(SCALE_NAMES)]
        # Sample 18 distinct tuples with pairwise distinct answers in both orders
        tuples: list[tuple[int, int, int, int]] = []
        used_ans: set[int] = set()
        while len(tuples) < 18:
            t = (rng.randint(24, 48), rng.randint(4, 19), rng.choice([2, 3, 4]), rng.randint(5, 25))
            a0 = _eval_arith(*t, 0)[2]; a1 = _eval_arith(*t, 1)[2]
            if a0 < 50 or a1 < 50 or a0 == a1 or a0 in used_ans or a1 in used_ans or t in tuples:
                continue
            used_ans.add(a0); used_ans.add(a1); tuples.append(t)
        p6 = list(range(6)); rng.shuffle(p6)
        p18 = list(range(18)); rng.shuffle(p18)

        for order in (0, 1):
            x0, a, k, b = tuples[0]
            s1, s2, s3 = _eval_arith(x0, a, k, b, order)
            spec0 = [x0, a, k, b, s1, s2, s3, order]
            if wi < min(n_worlds, 12):
                conds["clean"].append({
                    "world_id": wi, "order": order, "spec": spec0, "tgt": 0,
                    "blocks": [_fmt_case(tname, "", x0, a, k, b, order)],
                    "question": f"\nCompute the latest Case {tname}.",
                })
            # 6-block & 18-block same-name revision trails
            for n_blk, perm, k_an, k_ss in (
                (6, p6, "adv_negation_6", "status_switch_6"),
                (18, p18, "adv_negation_18", "status_switch_18"),
            ):
                raw = [(_fmt_case(tname, " (approved)", x0, a, k, b, order), "app", spec0)]
                for j in range(1, n_blk):
                    dx, da, dk, db = tuples[j]
                    ds1, ds2, ds3 = _eval_arith(dx, da, dk, db, order)
                    tg = EXTRA_BAD_TAGS[j - 1]
                    raw.append((_fmt_case(tname, tg, dx, da, dk, db, order), "can" if tg == " (cancelled)" else "d", [dx, da, dk, db, ds1, ds2, ds3, order]))
                sh = [raw[p] for p in perm]
                blks = [t for t, _, _ in sh]
                app_s = next(i for i, (_, r, _) in enumerate(sh) if r == "app")
                can_s = next(i for i, (_, r, _) in enumerate(sh) if r == "can")
                can_spec = sh[can_s][2]
                conds[k_an].append({
                    "world_id": wi, "order": order, "spec": spec0, "tgt": app_s,
                    "blocks": blks, "question": f"\nCompute the valid Case {tname}, ignoring the cancelled one.",
                })
                conds[k_ss].append({
                    "world_id": wi, "order": order, "spec": can_spec, "tgt": can_s,
                    "blocks": blks, "question": f"\nCompute the cancelled Case {tname}.",
                })
    return conds


# ==============================================================================
# 4. FAST ARITHMETIC 5-ARM + TRACK B PROSE RUNNER
# ==============================================================================


@torch.no_grad()
def _greedy_decode(model: nn.Module, eos_ids: set[int], first_logits: torch.Tensor, past: Any, max_new: int, *, next_pos: int | None = None, bias_t: torch.Tensor | None = None, pre_cut: int = 0) -> tuple[list[int], bool]:
    dev = first_logits.device
    nxt = first_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt[0, 0].item())]
    fin = gen[0] in eos_ids
    cur_pos = next_pos
    for _ in range(max_new - 1):
        if fin:
            break
        kw: dict[str, Any] = {"input_ids": nxt, "past_key_values": past, "use_cache": True}
        if cur_pos is not None:
            kw["position_ids"] = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
            cur_pos += 1
        if bias_t is not None:
            ST.active = True; ST.kv_pre_len = pre_cut; ST.bias_tensor = bias_t
        out = model(**kw)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt[0, 0].item())
        gen.append(tid)
        if tid in eos_ids:
            fin = True
    ST.reset()
    return gen, fin


def _decode_str(tok: Any, eos_ids: set[int], gen: list[int]) -> str:
    pe = []
    for t in gen:
        if t in eos_ids:
            break
        pe.append(t)
    return tok.decode(pe, skip_special_tokens=True)


@torch.no_grad()
def run_arith_item_5arms(
    model: nn.Module, tok: Any, eos_ids: set[int], prep: dict[str, Any],
    q2_layers: list[int], q3_layers: list[int], *, max_new: int = 44, force_slot: int | None = None,
) -> dict[str, Any]:
    """Run matched `dense`, `U`, `S`, `F`, `C` from ONE single-pass Phase-1 listening!"""
    dev = next(model.parameters()).device
    ids = prep["ids"]; spans = prep["spans"]; pre_cut = prep["pre_cut"]; T = len(ids); nb = len(spans)
    full_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    # Single-pass Phase-1 listening (identical compute to dense prefill!)
    ST.reset()
    ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
    ST.radar_q_offset = pre_cut; ST.radar_layers = (set(q2_layers) | set(q3_layers)) if nb > 1 else set()
    out_full = model(input_ids=full_ids, use_cache=True)
    past_full = out_full.past_key_values
    radar_obs = dict(ST.radar_obs)
    ST.reset()

    # 1. Dense decode from `past_full` then crop cleanly back to `pre_cut`!
    gen_d, fin_d = _greedy_decode(model, eos_ids, out_full.logits, past_full, max_new)
    cur_len = int(past_full.layers[0].keys.shape[2])
    if cur_len > pre_cut:
        past_full.crop(-(cur_len - pre_cut))

    res: dict[str, Any] = {"dense": {"text": _decode_str(tok, eos_ids, gen_d), "gen_ids": gen_d, "top_qend": -1}}
    if nb <= 1:
        for a in ("U", "S", "F", "C"):
            res[a] = {"text": res["dense"]["text"], "gen_ids": gen_d, "top_qend": 0}
        return res

    obs_q2 = torch.stack([radar_obs[l] for l in q2_layers], dim=0).cpu().numpy()
    obs_q3 = torch.stack([radar_obs[l] for l in q3_layers], dim=0).cpu().numpy()
    scan = phase1_scan(obs_q2, obs_q3)
    k_fused = scan["k_fused"][0]
    top_q = int(force_slot) if force_slot is not None else int(max(range(nb), key=lambda i: (k_fused[i], -i)))

    # 2. Compact (`C`) clean-desk re-prefill
    ret = build_retained_indices(spans, pre_cut, {top_q})
    c_ids = torch.tensor([[ids[i] for i in ret] + ids[pre_cut:]], dtype=torch.long, device=dev)
    out_c = model(input_ids=c_ids, use_cache=True)
    gen_c, _ = _greedy_decode(model, eos_ids, out_c.logits, out_c.past_key_values, max_new)
    res["C"] = {"text": _decode_str(tok, eos_ids, gen_c), "gen_ids": gen_c, "top_qend": top_q, "u2": scan["u2"][0], "w2": scan["w2"][0]}
    del out_c

    # 3. Stale (`S`) hard eviction at original positions (reuses cropped `past_full`!)
    bt_hard = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
    for bi, (s, e) in enumerate(spans):
        if bi != top_q:
            bt_hard[0, 0, 0, s:e] = EVICT_HARD
    ST.active = True; ST.kv_pre_len = pre_cut; ST.bias_tensor = bt_hard
    q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
    out_sq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past_full, position_ids=q_pos, use_cache=True)
    gen_s, _ = _greedy_decode(model, eos_ids, out_sq.logits, out_sq.past_key_values, max_new, next_pos=T, bias_t=bt_hard, pre_cut=pre_cut)
    cur_len = int(past_full.layers[0].keys.shape[2])
    if cur_len > pre_cut:
        past_full.crop(-(cur_len - pre_cut))
    res["S"] = {"text": _decode_str(tok, eos_ids, gen_s), "gen_ids": gen_s, "top_qend": top_q}

    # 4. Living (`U`) single-pass biased replay + live generation Q3 plasticity (`dK/dt != 0`)
    K_cur = list(k_fused)
    bt_u = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
    for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
        if dv != 0.0:
            bt_u[0, 0, 0, s:e] = dv
    ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b; ST.bias_tensor = bt_u; ST.radar_layers = set()
    out_uq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past_full, position_ids=q_pos, use_cache=True)
    past_u = out_uq.past_key_values
    nxt = out_uq.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_u = [int(nxt[0, 0].item())]; fin_u = gen_u[0] in eos_ids
    b3_loc = {l: torch.from_numpy(scan["b3_end"][i]).to(device=dev, dtype=torch.float32) for i, l in enumerate(q3_layers)}
    ST.radar_layers = set(q3_layers); ST.radar_q_offset = 0
    nz_u = 0
    for step_i in range(max_new - 1):
        if fin_u:
            break
        bt_u.zero_()
        for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
            if dv != 0.0:
                bt_u[0, 0, 0, s:e] = dv
        ST.radar_obs = {}; ST.bias_tensor = bt_u
        out_g = model(input_ids=nxt, past_key_values=past_u, position_ids=torch.tensor([[T + step_i]], dtype=torch.long, device=dev), use_cache=True)
        past_u = out_g.past_key_values
        e3 = torch.zeros((1, nb), dtype=torch.float32, device=dev)
        for l in q3_layers:
            m = ST.radar_obs[l][:, :, 0, :]
            e3 += (m - b3_loc[l]).clamp(min=0).mean(dim=1)
            b3_loc[l] = 0.98 * b3_loc[l] + 0.02 * m
        nk, disp = gen_update_u_candidate(K_cur, (e3[0] / float(len(q3_layers))).cpu().tolist())
        if disp > 1e-9:
            nz_u += 1
        K_cur = nk
        nxt = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt[0, 0].item()); gen_u.append(tid)
        if tid in eos_ids:
            fin_u = True
    ST.reset()
    del past_full, past_u
    res["U"] = {"text": _decode_str(tok, eos_ids, gen_u), "gen_ids": gen_u, "top_qend": top_q, "nz_updates": nz_u}

    # 5. Isolated (`F`) 4D-isolated fresh prefill at original positions (exact F - S test!)
    ST.reset(); ST.active = True; ST.prefill_4d_mask = build_4d_iso(spans, {top_q}, pre_cut, dev)
    out_fp = model(input_ids=full_ids[:, :pre_cut], use_cache=True)
    past_f = out_fp.past_key_values
    ST.reset(); ST.active = True; ST.kv_pre_len = pre_cut; ST.bias_tensor = bt_hard
    out_fq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past_f, position_ids=q_pos, use_cache=True)
    gen_f, _ = _greedy_decode(model, eos_ids, out_fq.logits, out_fq.past_key_values, max_new, next_pos=T, bias_t=bt_hard, pre_cut=pre_cut)
    res["F"] = {"text": _decode_str(tok, eos_ids, gen_f), "gen_ids": gen_f, "top_qend": top_q}
    del past_f, out_fp, out_fq
    return res


# ==============================================================================
# 5. TRACK B HEADER-FREE PROSE + HIDDEN-HS BOUNDARY + WAVEFRONT RELAY AT SCALE
# ==============================================================================

SYS_PROSE = "Trace the Project to its Division Director, then to the Port, then to the Audit Code.\nOutput ONLY one line: Director: NAME | Port: CITY | Code: CODE"
DEMO_PROSE = [
    ("Operations Memorandum #1: Project Alpha was transferred to Division Director Beta.\n"
     "Executive Relocation Notice #2: Division Director Beta relocated the division headquarters to Port Harbor.\n"
     "Municipal Compliance Bulletin #3: Every facility inside Port Harbor must file quarterly returns using Audit Code ECHO-10.\n\n"
     "What Audit Code applies to Project Alpha?",
     "Director: Beta | Port: Harbor | Code: ECHO-10"),
    ("Operations Memorandum #4: Project Gamma was transferred to Division Director Delta.\n"
     "Executive Relocation Notice #5: Division Director Delta relocated the division headquarters to Port Summit.\n"
     "Municipal Compliance Bulletin #6: Every facility inside Port Summit must file quarterly returns using Audit Code APEX-22.\n\n"
     "What Audit Code applies to Project Gamma?",
     "Director: Delta | Port: Summit | Code: APEX-22"),
]
P_DIRS = ["Alden", "Bramwell", "Caldwell", "Dalton", "Ellsworth", "Fairfax", "Grantham", "Halstead", "Ingram", "Jarvis", "Kendrick", "Langford"]
P_PORTS = ["Alton", "Bristol", "Cromer", "Dover", "Emsworth", "Falmouth", "Grimsby", "Harwich", "Ipswich", "Jarrow", "Kinsale", "Leith"]
P_CODES = ["BARK-14", "CLAY-23", "DUSK-37", "FERN-42", "GLEN-51", "HULL-68", "JADE-74", "KELP-85", "LOAM-91", "MOSS-19", "NAVE-27", "OPAL-34"]
P_FILLS = [
    "Monthly crane lubrication checks remain scheduled for Tuesday morning across the north dock. Maintenance staff noted in an internal bulletin that grease canisters are stocked near bay four.",
    "Updated badge readers at the west gate log shift changes automatically without manual signoff. Security issued a routine notice confirming older keycards still open the bicycle shed.",
    "Standard rain gear and reflective vests must be returned to the central locker room each Friday.",
    "Quarterly fire extinguisher inspections were completed across all administrative annexes last month. An informal memorandum praised the custodial crew for keeping exit corridors unobstructed.",
    "Harbor ferry timetables adjust by fifteen minutes whenever low tide coincides with morning fog. Commuters checking the terminal notice board should verify the afternoon return crossing.",
    "Archive boxes older than seven fiscal years will move to climate-controlled annex storage soon. The internal records audit confirmed dry shelving conditions across basement rooms.",
]


def build_headerfree_prose_worlds(seed: int, n_worlds: int = 12, n_chains: int = 8, n_fillers: int = 24) -> list[dict[str, Any]]:
    """56-memo continuous header-free prose (~2,200 tokens!) with 8 competing 3-hop chains + 24 fillers."""
    rng = random.Random(seed)
    out = []
    for wi in range(n_worlds):
        projs = rng.sample(SCALE_NAMES, n_chains)
        dirs = rng.sample(P_DIRS, n_chains)
        ports = rng.sample(P_PORTS, n_chains)
        codes = rng.sample(P_CODES, n_chains)
        rng.shuffle(dirs); rng.shuffle(ports); rng.shuffle(codes)
        q_k = rng.randrange(n_chains)
        raw = []
        for k in range(n_chains):
            raw.append((f"Following the reorganization, Project {projs[k]} was transferred to Division Director {dirs[k]} on Monday. Budget reviews now report through Division Director {dirs[k]}.", k, 0))
            raw.append((f"After reviewing regional capacity, Division Director {dirs[k]} relocated the division headquarters to Port {ports[k]} for the cycle. Schedules now follow the Port {ports[k]} calendar.", k, 1))
            raw.append((f"Under the updated maritime ordinance, every facility inside Port {ports[k]} must file quarterly returns using Audit Code {codes[k]}. Harbor records require this filing designation.", k, 2))
        for fi in range(n_fillers):
            raw.append((P_FILLS[(wi * 3 + fi) % len(P_FILLS)], -1, -1))
        perm = list(range(len(raw))); rng.shuffle(perm)
        shuf = [raw[p] for p in perm]
        hops = [next(i for i, (_, ck, hk) in enumerate(shuf) if ck == q_k and hk == h) for h in range(3)]
        out.append({
            "world_id": wi, "tp": projs[q_k], "td": dirs[q_k], "tci": ports[q_k], "tco": codes[q_k],
            "hops": hops, "blocks": [t for t, _, _ in shuf],
            "question": f"\nWhat Audit Code applies to Project {projs[q_k]}?",
        })
    return out


def parse_prose3(txt: str, item: dict[str, Any]) -> bool:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) != 1:
        return False
    m = re.fullmatch(r"Director:\s*([A-Za-z]+)\s*\|\s*Port:\s*([A-Za-z]+)\s*\|\s*Code:\s*([A-Za-z0-9\-]+)", lines[0])
    return bool(m and m.group(1) == item["td"] and m.group(2) == item["tci"] and m.group(3) == item["tco"])


def _hs_dist_from_hidden(H: torch.Tensor, W: int = 16) -> np.ndarray:
    """Zero-lm_head mid-layer Hilbert-Schmidt density distance B(t) = ||rho_L - rho_R||_F^2."""
    U = H.float() / H.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    G = (U @ U.T).clamp(-1.0, 1.0)
    S = (G * G).cpu().numpy().astype(np.float64)
    N = S.shape[0]
    out = np.zeros(N, dtype=np.float64)
    if N < 2 * W:
        return out
    P = np.zeros((N + 1, N + 1), dtype=np.float64)
    P[1:, 1:] = np.cumsum(np.cumsum(S, axis=0), axis=1)
    inv_w2 = 1.0 / float(W * W)
    for t in range(W, N - W + 1):
        s_ll = P[t, t] - P[t - W, t] - P[t, t - W] + P[t - W, t - W]
        s_rr = P[t + W, t + W] - P[t, t + W] - P[t + W, t] + P[t, t]
        s_lr = P[t, t + W] - P[t - W, t + W] - P[t, t] + P[t - W, t]
        out[t] = max(0.0, (s_ll + s_rr - 2.0 * s_lr) * inv_w2)
    return out


def _pick_nms(scores: np.ndarray, doc_start: int, pre_cut: int, n_cuts: int, min_gap: int = 32) -> list[tuple[int, int]]:
    N = pre_cut - doc_start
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
    chosen.sort()
    cuts = [doc_start] + [doc_start + c for c in chosen] + [pre_cut]
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


@torch.no_grad()
def _wavefront_step(model: nn.Module, past_doc: Any, probe_ids: torch.Tensor, spans: list[tuple[int, int]], pre_cut: int, q2_layers: list[int], excluded: set[int]) -> list[int]:
    dev = probe_ids.device; nb = len(spans); L_p = int(probe_ids.shape[1])
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1
    ST.reset(); ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb
    ST.tok_to_block = t2b; ST.radar_q_offset = 0; ST.radar_layers = set(q2_layers)
    if excluded:
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for bi in excluded:
            s, e = spans[bi]
            bt[0, 0, 0, s:e] = EVICT_HARD
        ST.bias_tensor = bt
    else:
        ST.bias_tensor = None
    pos_ids = torch.arange(pre_cut, pre_cut + L_p, dtype=torch.long, device=dev).unsqueeze(0)
    model(input_ids=probe_ids, past_key_values=past_doc, position_ids=pos_ids, use_cache=True)
    obs = torch.stack([ST.radar_obs[l][0] for l in q2_layers], dim=0).cpu().numpy()  # [n_q2, H_q, L_p, nb]
    ST.reset()
    past_doc.crop(-L_p)

    # Pure-physics Hill-gated sharpness^4 resonance energy integration (position-invariant across probe!)
    b2 = obs[:, :, 0, :].copy()
    energy = [0.0] * nb; peak_c = [0.0] * nb
    for u in range(1, L_p):
        m = obs[:, :, u, :]
        ev = np.maximum(0.0, m - b2).mean(axis=1, dtype=np.float64).mean(axis=0).tolist()
        b2 = 0.98 * b2 + 0.02 * m
        avail = [ev[i] for i in range(nb) if i not in excluded]
        if not avail:
            continue
        mn = min(avail)
        c = [0.0 if i in excluded else max(0.0, ev[i] - mn) for i in range(nb)]
        mc = max(c); sh = sharpness(c, 0); g = sh**4; eff = mc * g
        act = (eff * eff) / (eff * eff + 0.015**2) if eff > 0.0 else 0.0
        if act > 0.0:
            for bi in range(nb):
                if bi not in excluded:
                    energy[bi] += act * g * c[bi]
                    if c[bi] > peak_c[bi]:
                        peak_c[bi] = c[bi]
    cands = [i for i in range(nb) if i not in excluded]
    cands.sort(key=lambda i: (energy[i], peak_c[i], -i), reverse=True)
    return cands[:2]


@torch.no_grad()
def run_model_suite(model_id: str, n_arith: int, n_prose: int, seed: int, device: str = "mps") -> dict[str, Any]:
    print(f"\n==================== MODEL: {model_id} ({device}) ====================", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    model.eval()
    L = int(model.config.num_hidden_layers)
    q2_l = list(range(L // 4, L // 2))
    q3_l = list(range(L // 2, (3 * L) // 4))
    eos_ids = get_eos_ids(model, tok)
    dev = next(model.parameters()).device
    print(f"Loaded {model_id}: L={L}, Q2={q2_l[0]}..{q2_l[-1]}, Q3={q3_l[0]}..{q3_l[-1]} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Arithmetic F1 + F2 panel (clean, 6-block, 18-block) + b* == 0 identity check
    arith_panel = build_arith_panel(seed, n_worlds=n_arith)
    arith_summary: dict[str, Any] = {}
    b0_exact = 0; b0_total = 0

    with attach_sdpa(model):
        for cname, items in arith_panel.items():
            arm_hits = {a: 0 for a in ("dense", "U", "S", "F", "C")}
            arm_rel = {a: 0 for a in ("dense", "U", "S", "F", "C")}
            route_hits = 0
            u_nz = 0
            for idx_i, it in enumerate(items):
                prep = prepare_blocked(tok, it["blocks"], it["question"], SYS_ARITH, DEMO_ARITH, sep="\n")
                out_5 = run_arith_item_5arms(model, tok, eos_ids, prep, q2_l, q3_l, max_new=44)
                for a in arm_hits:
                    arm_hits[a] += int(parse_arith_strict(out_5[a]["text"], it["spec"]))
                    arm_rel[a] += int(parse_arith_relaxed(out_5[a]["text"], it["spec"]))
                if out_5["U"]["top_qend"] == it["tgt"]:
                    route_hits += 1
                if out_5["U"].get("nz_updates", 0) > 0:
                    u_nz += 1
                # Negative control b* == 0 on first 8 items of adv_negation_6
                if cname == "adv_negation_6" and idx_i < 8:
                    out_b0 = run_arith_item_5arms(model, tok, eos_ids, prep, q2_l, q3_l, max_new=44, force_slot=0)
                    b0_total += 1
                    b0_exact += int(out_b0["S"]["gen_ids"] == out_b0["F"]["gen_ids"])
            n = len(items)
            arith_summary[cname] = {
                "n_histories": n,
                "route_top1_pct": round(100.0 * route_hits / n, 2),
                "u_live_plasticity_pct": round(100.0 * u_nz / n, 2),
                "strict_pct": {a: round(100.0 * arm_hits[a] / n, 2) for a in arm_hits},
                "relaxed_pct": {a: round(100.0 * arm_rel[a] / n, 2) for a in arm_rel},
                "F_minus_S_pp": round(100.0 * (arm_hits["F"] - arm_hits["S"]) / n, 2),
                "C_minus_dense_pp": round(100.0 * (arm_hits["C"] - arm_hits["dense"]) / n, 2),
                "U_minus_dense_pp": round(100.0 * (arm_hits["U"] - arm_hits["dense"]) / n, 2),
            }
            print(f"  [ARITH {cname:16s}] dense={arith_summary[cname]['strict_pct']['dense']:5.1f}% U={arith_summary[cname]['strict_pct']['U']:5.1f}% S={arith_summary[cname]['strict_pct']['S']:5.1f}% F={arith_summary[cname]['strict_pct']['F']:5.1f}% C={arith_summary[cname]['strict_pct']['C']:5.1f}% (route={arith_summary[cname]['route_top1_pct']:5.1f}%)", flush=True)

        # 2. Track B HeaderFree_Prose (56-memo ~2,200-token continuous prose + Wavefront Relay!)
        prose_worlds = build_headerfree_prose_worlds(seed + 500, n_worlds=n_prose)
        p_hits = {"dense": 0, "Relay_FixedMatched": 0, "Relay_HiddenHS": 0, "Relay_MemoOracle": 0, "Yoked_Random": 0}
        p_cov = {"Relay_FixedMatched": 0, "Relay_HiddenHS": 0, "Relay_MemoOracle": 0}
        t_dense_ms, t_relay_ms = [], []
        for wi, w in enumerate(prose_worlds):
            prep = prepare_blocked(tok, w["blocks"], w["question"], SYS_PROSE, DEMO_PROSE, sep=" ")
            ids = prep["ids"]; pre_cut = prep["pre_cut"]; doc_start = prep["doc_start"]; T = len(ids)
            full_ids = torch.tensor([ids], dtype=torch.long, device=dev)

            _sync_dev(device); td0 = time.perf_counter()
            ST.reset()
            out_p = model(input_ids=full_ids[:, :pre_cut], use_cache=True, output_hidden_states=True)
            past_doc = out_p.past_key_values
            H_mid = out_p.hidden_states[L // 2 + 1][0, doc_start:pre_cut, :]
            hs_curve = _hs_dist_from_hidden(H_mid, W=8)

            q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
            out_dq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past_doc, position_ids=q_pos, use_cache=True)
            gen_d, _ = _greedy_decode(model, eos_ids, out_dq.logits, out_dq.past_key_values, 28, next_pos=T)
            _sync_dev(device); td1 = time.perf_counter()
            t_dense_ms.append((td1 - td0) * 1000.0)
            cur_len = int(past_doc.layers[0].keys.shape[2])
            if cur_len > pre_cut:
                past_doc.crop(-(cur_len - pre_cut))
            p_hits["dense"] += int(parse_prose3(_decode_str(tok, eos_ids, gen_d), w))

            # Natural zero-text peak count M_nat from Seg_HiddenHS (W=8, min_gap=16), matched 1-to-1 against FixedMatched!
            N_doc = pre_cut - doc_start
            thr = float(np.mean(hs_curve) + 0.5 * np.std(hs_curve))
            nat = []
            for idx_p in np.argsort(-hs_curve, kind="mergesort"):
                ii = int(idx_p)
                if ii < 16 or ii > N_doc - 16 or hs_curve[ii] < thr:
                    continue
                if all(abs(ii - c) >= 16 for c in nat):
                    nat.append(ii)
            n_cuts = max(1, len(nat))
            step_m = N_doc / float(n_cuts + 1)
            f_cuts = [doc_start] + [doc_start + int(round((k + 1) * step_m)) for k in range(n_cuts)] + [pre_cut]
            fixed_matched = [(f_cuts[k], f_cuts[k + 1]) for k in range(len(f_cuts) - 1)]
            hidden_hs_segs = _pick_nms(hs_curve, doc_start, pre_cut, n_cuts=n_cuts, min_gap=16)

            for label, segs in (("Relay_FixedMatched", fixed_matched), ("Relay_HiddenHS", hidden_hs_segs), ("Relay_MemoOracle", prep["spans"])):
                _sync_dev(device); tr0 = time.perf_counter()
                cores: list[int] = []
                excl: set[int] = set()
                w1 = _wavefront_step(model, past_doc, full_ids[:, pre_cut:], segs, pre_cut, q2_l, excl)
                if w1:
                    cores.append(w1[0]); excl.add(w1[0])
                # Wave 2 (beam=2 from Hop 1) + Wave 3 (top-1 from each Wave-2 branch) -> <= 5 segments!
                wave2: list[int] = []
                if cores:
                    s0, e0 = segs[cores[0]]
                    w2 = _wavefront_step(model, past_doc, full_ids[:, s0:e0], segs, pre_cut, q2_l, excl)
                    for c2 in w2[:2]:
                        if c2 not in excl:
                            cores.append(c2); excl.add(c2); wave2.append(c2)
                for src2 in wave2:
                    s0, e0 = segs[src2]
                    w3 = _wavefront_step(model, past_doc, full_ids[:, s0:e0], segs, pre_cut, q2_l, excl)
                    if w3 and w3[0] not in excl:
                        cores.append(w3[0]); excl.add(w3[0])
                ret = build_retained_indices(segs, pre_cut, set(cores))
                c_ids = torch.tensor([[ids[i] for i in ret] + ids[pre_cut:]], dtype=torch.long, device=dev)
                out_c = model(input_ids=c_ids, use_cache=True)
                gen_c, _ = _greedy_decode(model, eos_ids, out_c.logits, out_c.past_key_values, 28)
                _sync_dev(device); tr1 = time.perf_counter()
                if label == "Relay_HiddenHS":
                    t_relay_ms.append((tr1 - tr0) * 1000.0)
                p_hits[label] += int(parse_prose3(_decode_str(tok, eos_ids, gen_c), w))
                rset = set(ret)
                cov_all = all(
                    sum(1 for t in range(prep["spans"][hi][0], prep["spans"][hi][1]) if t in rset) / max(1, prep["spans"][hi][1] - prep["spans"][hi][0]) >= 0.80
                    for hi in w["hops"]
                )
                p_cov[label] += int(cov_all)
                del out_c

            # Yoked random control (matched 5 random HiddenHS segments)
            rr = random.Random(seed + 777 + wi)
            rcores = set(rr.sample(range(len(hidden_hs_segs)), min(5, len(hidden_hs_segs))))
            rret = build_retained_indices(hidden_hs_segs, pre_cut, rcores)
            out_r = model(input_ids=torch.tensor([[ids[i] for i in rret] + ids[pre_cut:]], dtype=torch.long, device=dev), use_cache=True)
            gen_r, _ = _greedy_decode(model, eos_ids, out_r.logits, out_r.past_key_values, 28)
            p_hits["Yoked_Random"] += int(parse_prose3(_decode_str(tok, eos_ids, gen_r), w))
            del past_doc, out_p, out_dq, out_r

        prose_summary = {
            "n_worlds": n_prose,
            "strict_pct": {k: round(100.0 * v / n_prose, 2) for k, v in p_hits.items()},
            "all3_hop_cov80_pct": {k: round(100.0 * v / n_prose, 2) for k, v in p_cov.items()},
            "median_dense_ms": round(statistics.median(t_dense_ms), 2),
            "median_relay_post_prefill_ms": round(statistics.median(t_relay_ms), 2),
        }
        print(f"  [PROSE HeaderFree 56-memo] {json.dumps(prose_summary)}", flush=True)

        # 3. Balanced B=1 GPU Latency on adv_negation_18 (8 histories)
        lat: dict[str, list[float]] = {"dense": [], "U": [], "C": []}
        for it in arith_panel["adv_negation_18"][:8]:
            prep = prepare_blocked(tok, it["blocks"], it["question"], SYS_ARITH, DEMO_ARITH, sep="\n")
            ids = prep["ids"]; spans = prep["spans"]; pre_cut = prep["pre_cut"]; T = len(ids); nb = len(spans)
            full_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
            for bi, (s, e) in enumerate(spans):
                t2b[0, s:e] = bi + 1

            # Dense
            _sync_dev(device); t_a = time.perf_counter()
            ST.reset(); out = model(input_ids=full_ids, use_cache=True)
            _greedy_decode(model, eos_ids, out.logits, out.past_key_values, 44)
            _sync_dev(device); lat["dense"].append((time.perf_counter() - t_a) * 1000.0)
            del out

            # Compact (C)
            _sync_dev(device); t_a = time.perf_counter()
            ST.reset(); ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_q_offset = pre_cut; ST.radar_layers = set(q2_l) | set(q3_l)
            out1 = model(input_ids=full_ids, use_cache=True)
            robs = dict(ST.radar_obs); ST.reset()
            sc = phase1_scan(
                torch.stack([robs[l] for l in q2_l], dim=0).cpu().numpy(),
                torch.stack([robs[l] for l in q3_l], dim=0).cpu().numpy(),
            )
            tq = int(max(range(nb), key=lambda i: (sc["k_fused"][0][i], -i)))
            del out1
            ret = build_retained_indices(spans, pre_cut, {tq})
            out2 = model(input_ids=torch.tensor([[ids[i] for i in ret] + ids[pre_cut:]], dtype=torch.long, device=dev), use_cache=True)
            _greedy_decode(model, eos_ids, out2.logits, out2.past_key_values, 44)
            _sync_dev(device); lat["C"].append((time.perf_counter() - t_a) * 1000.0)
            del out2

            # Living (U)
            _sync_dev(device); t_a = time.perf_counter()
            ST.reset(); ST.active = True; ST.kv_pre_len = pre_cut; ST.num_blocks = nb; ST.tok_to_block = t2b
            ST.radar_q_offset = pre_cut; ST.radar_layers = set(q2_l) | set(q3_l)
            out1 = model(input_ids=full_ids, use_cache=True)
            past1 = out1.past_key_values; robs = dict(ST.radar_obs); ST.reset()
            sc = phase1_scan(
                torch.stack([robs[l] for l in q2_l], dim=0).cpu().numpy(),
                torch.stack([robs[l] for l in q3_l], dim=0).cpu().numpy(),
            )
            past1.crop(-(T - pre_cut))
            K_cur = list(sc["k_fused"][0])
            bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
            for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
                if dv != 0.0: bt[0, 0, 0, s:e] = dv
            ST.active = True; ST.kv_pre_len = pre_cut; ST.bias_tensor = bt
            q_pos = torch.arange(pre_cut, T, dtype=torch.long, device=dev).unsqueeze(0)
            ouq = model(input_ids=full_ids[:, pre_cut:], past_key_values=past1, position_ids=q_pos, use_cache=True)
            _greedy_decode(model, eos_ids, ouq.logits, ouq.past_key_values, 44, next_pos=T, bias_t=bt, pre_cut=pre_cut)
            _sync_dev(device); lat["U"].append((time.perf_counter() - t_a) * 1000.0)
            del past1, out1, ouq

    lat_summary = {k: round(statistics.median(v), 2) for k, v in lat.items()}
    print(f"  [LATENCY adv_negation_18 median ms ({device})] {lat_summary}", flush=True)

    del model
    _empty_dev_cache(device)

    return {
        "model_id": model_id,
        "device": device,
        "num_layers": L,
        "q2_layers": [q2_l[0], q2_l[-1] + 1],
        "q3_layers": [q3_l[0], q3_l[-1] + 1],
        "native_cpp_kernel": _load_native() is not None,
        "b0_neg_control_S_eq_F": f"{b0_exact}/{b0_total}",
        "arith_summary": arith_summary,
        "prose_summary": prose_summary,
        "gpu_latency_adv18_median_ms": lat_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "allenai/OLMo-2-1124-7B-Instruct",
        ],
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--n-arith", type=int, default=12)
    ap.add_argument("--n-prose", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261240)
    ap.add_argument("--out-json", default="living_scale_validation_v1/evidence/living_scale_validation_results.json")
    args = ap.parse_args()

    dev_name = torch.cuda.get_device_name(0) if args.device == "cuda" else f"Apple Silicon ({args.device})"
    print(f"Device: {dev_name}", flush=True)
    print(f"Native C++17 scan kernel available: {_load_native() is not None}", flush=True)

    results = []
    for mid in args.models:
        try:
            results.append(run_model_suite(mid, args.n_arith, args.n_prose, args.seed, device=args.device))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"[ERROR] {mid}: {exc}", flush=True)
            results.append({"model_id": mid, "error": str(exc)})

    payload = {
        "schema_version": "living_scale_validation_v1",
        "device": dev_name,
        "torch_version": torch.__version__,
        "seed": args.seed,
        "n_arith_worlds": args.n_arith,
        "n_prose_worlds": args.n_prose,
        "models": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE] Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
