"""Pure-math coupling laws and optional C++17 native micro-kernel for Living Coherence Reasoning.

Implements the audited F1_UnicityHandoff + F2_PrefillDecontam laws plus literal
Foundation/Rung0_Substrate/CLR.lean von Mises coupling dynamics with zero
neural-network parameters and zero training.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# Canonical CLR constants from Foundation/Rung0_Substrate/CLR.lean
CLR_K0: float = 2.0 / math.pi
CLR_R: float = 6.92
CLR_ETA_DEFAULT: float = 1.0
CLR_K_MAX: float = 4.0

# Audited living_coherence_reasoning_v1 constants
CAP_LOG_DEEP: float = 8.0
CAP_LOG_FRONTIER: float = math.log(16.0)
EVICT_HARD: float = -1e4
UNICITY_TAU: float = 0.55
UNICITY_P: float = 6.0


@dataclass(frozen=True)
class LivingReasoningConfig:
    """Architecture-agnostic configuration for plug-and-play Living Coherence Reasoning."""

    q2_layers: tuple[int, ...]
    q3_layers: tuple[int, ...]
    unicity_tau: float = UNICITY_TAU
    unicity_p: float = UNICITY_P
    cap_log: float = CAP_LOG_DEEP
    evict_bias_hard: float = EVICT_HARD
    use_native_kernel: bool = True

    @classmethod
    def from_num_layers(cls, num_layers: int, **kwargs: Any) -> "LivingReasoningConfig":
        """Derive quartile Q2 (structural) and Q3 (semantic) radar bands from model depth L."""
        L = int(num_layers)
        if L < 4:
            q2 = tuple(range(max(0, L // 4), max(1, L // 2)))
            q3 = tuple(range(max(0, L // 2), max(1, L)))
        else:
            q2 = tuple(range(L // 4, L // 2))
            q3 = tuple(range(L // 2, (3 * L) // 4))
        return cls(q2_layers=q2, q3_layers=q3, **kwargs)

    @classmethod
    def from_model(cls, model: Any, **kwargs: Any) -> "LivingReasoningConfig":
        """Inspect a HuggingFace CausalLM and configure Q2/Q3 bands automatically."""
        cfg = getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        num_layers = int(getattr(text_cfg, "num_hidden_layers", getattr(text_cfg, "n_layer", 0)))
        if num_layers <= 0:
            raise ValueError("Could not determine num_hidden_layers from model.config")
        return cls.from_num_layers(num_layers, **kwargs)

    @classmethod
    def discover(
        cls,
        model: Any,
        tokenizer: Any,
        *,
        k_q2: int = 4,
        k_q3: int = 6,
        head_agg: str = "top2",
        **kwargs: Any,
    ) -> "LivingReasoningConfig":
        """Run 1-time task-disjoint geometric anatomy discovery to locate sparse Q2/Q3 bands."""
        from coherence_llm.living.anatomy_bands import discover_living_bands

        report = discover_living_bands(
            model, tokenizer, k_q2=k_q2, k_q3=k_q3, head_agg=head_agg
        )
        return cls(
            q2_layers=tuple(report.q2_layers),
            q3_layers=tuple(report.q3_layers),
            **kwargs,
        )


# ==============================================================================
# PURE-PYTHON EXACT REFERENCE KERNELS
# ==============================================================================


def bessel_i0_i1_ratio(k: float) -> float:
    """Exact float64 von Mises Bessel ratio R0(K) = I1(K) / I0(K) without scipy."""
    if k <= 0.0:
        return 0.0
    if k < 15.0:
        half_k = 0.5 * k
        hk2 = half_k * half_k
        i0 = 1.0
        t0 = 1.0
        i1 = half_k
        t1 = half_k
        for m in range(1, 50):
            t0 *= hk2 / (m * m)
            i0 += t0
            t1 *= hk2 / (m * (m + 1))
            i1 += t1
            if t0 < 1e-16 * i0 and t1 < 1e-16 * i1:
                break
        return i1 / i0
    inv = 1.0 / k
    return max(0.0, min(1.0, 1.0 - 0.5 * inv - 0.125 * inv * inv - 0.125 * inv * inv * inv))


def clr_step(
    K: list[float],
    c: list[float],
    eta: float = CLR_ETA_DEFAULT,
    r: float = CLR_R,
    k_max: float = CLR_K_MAX,
) -> list[float]:
    """One exact discrete Euler step of literal Foundation/Rung0_Substrate/CLR.lean."""
    out: list[float] = []
    for kb, cb in zip(K, c):
        kb_cl = max(0.0, float(kb))
        cb_cl = max(0.0, min(1.0, float(cb)))
        drift = cb_cl * bessel_i0_i1_ratio(kb_cl) - (2.0 * kb_cl / r)
        out.append(max(0.0, min(k_max, kb_cl + eta * drift)))
    return out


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


def hill_gate(x: float, tau: float = UNICITY_TAU, p: float = UNICITY_P) -> float:
    if x <= 0.0:
        return 0.0
    xp = x**p
    tp = tau**p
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


def layer_sinkfree_energy(
    obs_l: np.ndarray,
    excluded: set[int] | None = None,
    *,
    head_agg: str = "top2",
    pad: int = 0,
) -> np.ndarray:
    """Temporal-quantile (`q75`) sink-free `sharpness^4` block energy for ONE layer `[H, Lp, nb]`.

    Subtracting the per-head, per-block 75th percentile across query tokens cancels persistent
    attention sinks (e.g., end-of-document recency sinks) while preserving transient entity
    resonance spikes. Sparse `top2` head aggregation prevents dilution in deeper/wider stacks.
    """
    arr = np.nan_to_num(np.asarray(obs_l, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 3:
        raise ValueError(f"Expected obs_l shape [H, Lp, nb], got {arr.shape}")
    H, Lp, nb = arr.shape
    excluded = excluded or set()
    if nb == 0 or Lp == 0 or H == 0:
        return np.zeros(nb, dtype=np.float64)

    bg = np.percentile(arr, 75.0, axis=1, keepdims=True) if Lp >= 4 else arr[:, :1, :]
    delta = np.maximum(0.0, arr - bg)
    if head_agg == "max":
        ev_u = delta.max(axis=0)
    elif head_agg == "top2":
        k = min(2, H)
        ev_u = np.partition(delta, H - k, axis=0)[H - k :].mean(axis=0)
    elif head_agg == "mean":
        ev_u = delta.mean(axis=0)
    else:
        raise ValueError(f"Unsupported head_agg={head_agg!r}; expected 'top2', 'max', or 'mean'")

    energy = np.zeros(nb, dtype=np.float64)
    avail = np.ones(nb, dtype=bool)
    for ex in excluded:
        if 0 <= ex < nb:
            avail[ex] = False
    if not avail.any():
        return energy

    for u in range(Lp):
        v = ev_u[u]
        mn = float(v[avail].min())
        c = np.where(avail, np.maximum(0.0, v - mn), 0.0)
        mc = float(c.max())
        if mc <= 1e-12:
            continue
        p_star = int(np.argmax(c))
        if pad == 0:
            tmp = c.copy()
            tmp[p_star] = -1.0
            second = float(tmp.max()) if nb > 1 else 0.0
        else:
            mask = np.abs(np.arange(nb) - p_star) > pad
            second = float(c[mask].max()) if mask.any() else 0.0
        sh = max(0.0, min(1.0, (mc - second) / (mc + 1e-12)))
        g = sh**4
        eff = mc * g
        act = (eff * eff) / (eff * eff + 0.015**2) if eff > 0.0 else 0.0
        if act > 0.0:
            energy += act * g * c
    return energy


def compute_unicity_fusion(
    k2: list[float],
    k3: list[float],
    q2_acc: list[float],
    ho3_ev: list[float],
    arm: str = "U",
    *,
    unicity_tau: float = UNICITY_TAU,
    unicity_p: float = UNICITY_P,
) -> tuple[list[float], float, float, list[float]]:
    """Deterministic question-end coupling fusion (exact parity with living_coherence_reasoning_v1)."""
    u2 = margin_of(q2_acc)
    ho3_norm = norm100(ho3_ev)
    if arm == "P3_add":
        return [min(100.0, a + b) for a, b in zip(k2, k3)], u2, 1.0, ho3_norm
    if arm == "Q3_hyst":
        return list(k3), u2, 0.0, ho3_norm
    if arm in ("U", "living", "compact", "isolated", "stale", "U_cap_log16", "U_frozen", "U_orig_gen", "S", "F", "C"):
        w2 = hill_gate(u2, unicity_tau, unicity_p)
        return [min(100.0, (1.0 - w2) * h + w2 * a) for a, h in zip(k2, ho3_norm)], u2, w2, ho3_norm
    if arm == "U_w2_half":
        w2 = 0.5
        return [min(100.0, (1.0 - w2) * h + w2 * a) for a, h in zip(k2, ho3_norm)], u2, w2, ho3_norm
    if arm == "U_k3_norm":
        w2 = hill_gate(u2, unicity_tau, unicity_p)
        k3n = norm100(k3)
        return [min(100.0, (1.0 - w2) * h + w2 * a) for a, h in zip(k2, k3n)], u2, w2, ho3_norm
    raise ValueError(f"Unknown unicity fusion arm: {arm!r}")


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
    """Generation-time Q3 plasticity update (returns new_K, L1 displacement)."""
    mn3 = min(ev3)
    c3 = [max(0.0, x - mn3) for x in ev3]
    m3 = max(c3)
    g3 = margin_of(c3) ** 3
    ef3 = m3 * g3
    a3 = (ef3 * ef3) / (ef3 * ef3 + 0.005**2) if ef3 > 0.0 else 0.0
    if a3 <= 0.0:
        return list(k_cur), 0.0
    new_k = [max(0.0, min(100.0, (1.0 - 0.05 * a3) * k + 300.0 * a3 * g3 * cv)) for k, cv in zip(k_cur, c3)]
    disp = sum(abs(x - y) for x, y in zip(k_cur, new_k))
    return new_k, disp


def gen_update_frontier_hyst(k_cur: list[float], ev3: list[float]) -> tuple[list[float], float]:
    """Frontier v1 generation-time Q3 hysteresis update."""
    mn3 = min(ev3)
    c3 = [max(0.0, x - mn3) for x in ev3]
    m3 = max(c3)
    a3 = (m3 * m3) / (m3 * m3 + 0.005**2) if m3 > 0.0 else 0.0
    om = (1.0 - margin_of(k_cur)) ** 3
    new_k = [max(0.0, min(100.0, (1.0 - 0.05 * om * a3) * k + 300.0 * om * cv)) for k, cv in zip(k_cur, c3)]
    disp = sum(abs(x - y) for x, y in zip(k_cur, new_k))
    return new_k, disp


@dataclass
class LivingCursorState:
    """Two-cursor anchor + refractory challenger state for multi-hop scanning."""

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
        g = sh**4
        eff = mc * g
        act = (eff * eff) / (eff * eff + 0.015**2) if eff > 0.0 else 0.0
        rho = 0.50 * act
        self.K_anchor = [
            max(0.0, min(100.0, (1.0 - rho) * k + 2500.0 * act * g * cv))
            for k, cv in zip(self.K_anchor, c)
        ]

    def lock_question_end(self) -> None:
        if not self.K_anchor or max(self.K_anchor) < 0.05:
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
        sh_g = ch_sh**4
        eff = ch_max * sh_g
        act = (eff * eff) / (eff * eff + 0.015**2) if eff > 0.0 else 0.0
        rho = 0.85 * act
        self.K_cursor = [
            max(0.0, min(100.0, (1.0 - rho) * self.K_cursor[i] + 4000.0 * act * sh_g * chal[i]))
            for i in range(self.nb)
        ]


# ==============================================================================
# NATIVE C++17 MICRO-KERNEL LOADER + BIT-EQUIVALENT PYTHON SCAN FALLBACK
# ==============================================================================

_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_TRIED: bool = False


def _find_cxx_compiler() -> str | None:
    """Locate a working system C++ compiler (preferring /usr/bin/c++ on macOS)."""
    candidates: list[str] = []
    if platform.system() == "Darwin":
        candidates.extend(["/usr/bin/c++", "/usr/bin/clang++"])
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        candidates.append(env_cxx)
    for name in ("c++", "g++", "clang++"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen or not os.path.isfile(cand):
            continue
        seen.add(cand)
        try:
            proc = subprocess.run([cand, "--version"], capture_output=True, timeout=5)
            if proc.returncode == 0:
                return cand
        except OSError:
            continue
    return None


def load_native_kernel(*, force_recompile: bool = False) -> ctypes.CDLL | None:
    """Compile (once per source hash) and load the C++17 living_scan shared library."""
    global _NATIVE_LIB, _NATIVE_TRIED
    if _NATIVE_LIB is not None and not force_recompile:
        return _NATIVE_LIB
    if _NATIVE_TRIED and not force_recompile:
        return None
    _NATIVE_TRIED = True

    src = Path(__file__).resolve().parent / "_native" / "living_scan.cpp"
    if not src.exists():
        return None

    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    cache_dir = Path(tempfile.gettempdir()) / "coherence_llm_native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"libliving_scan_{src_hash}{ext}"

    if force_recompile or not lib_path.exists():
        cxx = _find_cxx_compiler()
        if cxx is None:
            return None
        tmp_out = cache_dir / f"libliving_scan_{src_hash}_{os.getpid()}{ext}"
        cmd = [cxx, "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(tmp_out)]
        if platform.system() == "Darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
            os.replace(tmp_out, lib_path)
        except (OSError, subprocess.SubprocessError):
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_f64_p = ctypes.POINTER(ctypes.c_double)

        lib.living_phase1_scan.argtypes = [
            c_f32_p, c_f32_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p, c_f32_p,
        ]
        lib.living_phase1_scan.restype = None

        lib.living_delta_of_coupling.argtypes = [
            c_f64_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_f64_p,
        ]
        lib.living_delta_of_coupling.restype = None

        lib.living_gen_q3_update.argtypes = [c_f64_p, c_f64_p, ctypes.c_int32, c_f64_p]
        lib.living_gen_q3_update.restype = ctypes.c_double

        lib.living_clr_step.argtypes = [
            c_f64_p, c_f64_p, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, c_f64_p,
        ]
        lib.living_clr_step.restype = None

        _NATIVE_LIB = lib
        return lib
    except OSError:
        return None


def native_kernel_available() -> bool:
    return load_native_kernel() is not None


def phase1_scan_python(
    obs_q2: np.ndarray,
    obs_q3: np.ndarray,
    *,
    unicity_tau: float = UNICITY_TAU,
    unicity_p: float = UNICITY_P,
) -> dict[str, Any]:
    """Pure-Python/NumPy exact Phase-1 scan over stacked radar tensors `[n_layers, B, H_q, L_q, nb]`."""
    n_q2, B, H_q, L_q, nb = obs_q2.shape
    n_q3 = obs_q3.shape[0]
    b2 = np.zeros((n_q2, B, H_q, nb), dtype=np.float32)
    b3 = np.zeros((n_q3, B, H_q, nb), dtype=np.float32)

    K2 = [[0.0] * nb for _ in range(B)]
    K3 = [[0.0] * nb for _ in range(B)]
    q2_acc = [[0.0] * nb for _ in range(B)]
    ho3_ev = [[0.0] * nb for _ in range(B)]

    for u in range(L_q):
        if u == 0:
            b2[:] = obs_q2[:, :, :, 0, :]
            b3[:] = obs_q3[:, :, :, 0, :]
            r2 = np.zeros((B, nb), dtype=np.float64)
            r3 = np.zeros((B, nb), dtype=np.float64)
        else:
            m2 = obs_q2[:, :, :, u, :]
            diff2 = np.maximum(0.0, m2 - b2)
            r2 = diff2.mean(axis=2, dtype=np.float64).mean(axis=0) if n_q2 > 0 else np.zeros((B, nb))
            b2 = 0.98 * b2 + 0.02 * m2

            m3 = obs_q3[:, :, :, u, :]
            diff3 = np.maximum(0.0, m3 - b3)
            r3 = diff3.mean(axis=2, dtype=np.float64).mean(axis=0) if n_q3 > 0 else np.zeros((B, nb))
            b3 = 0.98 * b3 + 0.02 * m3

        for b in range(B):
            ev2 = r2[b].tolist()
            mn2 = min(ev2)
            c2 = [max(0.0, x - mn2) for x in ev2]
            m2_val = max(c2)
            sh2 = sharpness(c2)
            g2 = sh2**4
            ef2 = m2_val * g2
            a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015**2) if ef2 > 0.0 else 0.0
            K2[b] = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2[b], c2)]
            for bi in range(nb):
                q2_acc[b][bi] += c2[bi]

            ev3 = r3[b].tolist()
            mn3 = min(ev3)
            c3 = [max(0.0, x - mn3) for x in ev3]
            m3_val = max(c3)
            a3 = (m3_val * m3_val) / (m3_val * m3_val + 0.005**2) if m3_val > 0.0 else 0.0
            K3[b] = [max(0.0, min(100.0, (1.0 - 0.70 * a3) * k + 2000.0 * cv)) for k, cv in zip(K3[b], c3)]
            ho3_ev[b] = ev3

    k_fused: list[list[float]] = []
    ho3_norm: list[list[float]] = []
    u2_list: list[float] = []
    w2_list: list[float] = []
    for b in range(B):
        kf, u2_b, w2_b, hn = compute_unicity_fusion(
            K2[b], K3[b], q2_acc[b], ho3_ev[b], "U", unicity_tau=unicity_tau, unicity_p=unicity_p
        )
        k_fused.append(kf)
        ho3_norm.append(hn)
        u2_list.append(u2_b)
        w2_list.append(w2_b)

    return {
        "k2": K2,
        "k3": K3,
        "q2_acc": q2_acc,
        "ho3_ev": ho3_ev,
        "ho3_norm": ho3_norm,
        "k_fused": k_fused,
        "u2": u2_list,
        "w2": w2_list,
        "b3_end": b3,
        "backend": "python",
    }


def phase1_scan(
    obs_q2: np.ndarray,
    obs_q3: np.ndarray,
    *,
    unicity_tau: float = UNICITY_TAU,
    unicity_p: float = UNICITY_P,
    use_native: bool = True,
) -> dict[str, Any]:
    """Run Phase-1 causal EMA + Q2/Q3 Unicity fusion via native C++17 kernel (or exact fallback)."""
    obs_q2_c = np.ascontiguousarray(obs_q2, dtype=np.float32)
    obs_q3_c = np.ascontiguousarray(obs_q3, dtype=np.float32)
    lib = load_native_kernel() if use_native else None
    if lib is None:
        return phase1_scan_python(obs_q2_c, obs_q3_c, unicity_tau=unicity_tau, unicity_p=unicity_p)

    n_q2, B, H_q, L_q, nb = obs_q2_c.shape
    n_q3 = obs_q3_c.shape[0]
    k2_out = np.zeros((B, nb), dtype=np.float64)
    k3_out = np.zeros((B, nb), dtype=np.float64)
    q2_acc_out = np.zeros((B, nb), dtype=np.float64)
    ho3_ev_out = np.zeros((B, nb), dtype=np.float64)
    ho3_norm_out = np.zeros((B, nb), dtype=np.float64)
    k_fused_out = np.zeros((B, nb), dtype=np.float64)
    u2_out = np.zeros((B,), dtype=np.float64)
    w2_out = np.zeros((B,), dtype=np.float64)
    b3_end_out = np.zeros((n_q3, B, H_q, nb), dtype=np.float32)

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    lib.living_phase1_scan(
        obs_q2_c.ctypes.data_as(c_f32_p),
        obs_q3_c.ctypes.data_as(c_f32_p),
        int(n_q2), int(n_q3), int(B), int(H_q), int(L_q), int(nb),
        float(unicity_tau), float(unicity_p),
        k2_out.ctypes.data_as(c_f64_p),
        k3_out.ctypes.data_as(c_f64_p),
        q2_acc_out.ctypes.data_as(c_f64_p),
        ho3_ev_out.ctypes.data_as(c_f64_p),
        ho3_norm_out.ctypes.data_as(c_f64_p),
        k_fused_out.ctypes.data_as(c_f64_p),
        u2_out.ctypes.data_as(c_f64_p),
        w2_out.ctypes.data_as(c_f64_p),
        b3_end_out.ctypes.data_as(c_f32_p),
    )
    return {
        "k2": k2_out.tolist(),
        "k3": k3_out.tolist(),
        "q2_acc": q2_acc_out.tolist(),
        "ho3_ev": ho3_ev_out.tolist(),
        "ho3_norm": ho3_norm_out.tolist(),
        "k_fused": k_fused_out.tolist(),
        "u2": u2_out.tolist(),
        "w2": w2_out.tolist(),
        "b3_end": b3_end_out,
        "backend": "native_cpp",
    }
