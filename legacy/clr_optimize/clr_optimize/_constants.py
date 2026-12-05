"""Shared constants derived from coherence lattice physics.

All thresholds trace back to the BKT criticality condition on the
(d-1)-sphere: tau = 0.96 / sqrt(d_model).  The 0.96 prefactor is the
universal ratio at the Berezinskii-Kosterlitz-Thouless crossover.
"""

from __future__ import annotations
import math


# ---------- Death threshold from BKT criticality ----------
def tau_from_d(d_model: int) -> float:
    """Head/channel death threshold: tau = 0.96 / sqrt(d_model)."""
    return 0.96 / math.sqrt(d_model)


# ---------- Default hyperparameters ----------
DEFAULT_SEQ_LEN = 128
DEFAULT_N_CAL = 32
DEFAULT_N_EVAL = 16
DEFAULT_SEED = 42
DEFAULT_SVD_RANK = 0          # 0 = auto: head_dim / 4 (physics-derived)
DEFAULT_KV_BITS = 4
DEFAULT_DAMPING = 0.10
DEFAULT_DTYPE = "float16"

# Models with built-in QK-normalization where spectral dampening hurts.
# Gemma 3/4 have 4 layernorms/block + QK-norm — already well-conditioned.
DAMPEN_SKIP_MODEL_TYPES = frozenset({"gemma", "gemma2", "gemma3", "gemma4"})

# ---------- Tier definitions for head pruning ----------
# (tier_name, min_dead_fraction, extra_protected_layers_from_edges)
TIER_DEFS: list[tuple[str, float, int]] = [
    ("ultra_safe", 0.75, 1),     # extra: layer 2 and n-3
    ("conservative", 0.50, 0),
    ("aggressive", 0.0, 0),
]

# ---------- Channel pruning constants ----------
CHANNEL_N_BATCHES = 4        # adiabatic steps
CHANNEL_BATCH_FRAC = 0.05   # 5% of original d_ff per batch
CHANNEL_CHAN_CHUNK = 256     # elig computation chunk
CHANNEL_N_DEFF_BINS = 8     # bins for d_eff by active fraction
CHANNEL_N_HOPS = 2          # downstream backbone hops
CHANNEL_HOP_GAMMA = 0.5     # geometric decay for hops
CHANNEL_ARCH_BB_LAYERS = 2  # first N layers use architectural backbone
CHANNEL_N_CAL_BATCHES = 4   # calibration batches per adiabatic step

# ---------- Weight quantization ----------
WQUANT_BLOCK_SIZE = 128
WQUANT_GROUP_SIZE = 128
WQUANT_HESSIAN_DAMP = 0.01

# ---------- Pipeline stages ----------
ALL_STAGES = frozenset({
    "anatomy", "prune", "sculpt", "clr_repair", "channels", "kv",
    "dampen", "qk_prune", "asvd", "wquant", "mixmlp", "evaluate", "export",
})

# Default stages: channels now included (anatomy-guided + mean comp + tangent
# protection reduced delta from +0.494 to +0.026, essentially free).
# ASVD is NOT yet in DEFAULT_STAGES — opt-in via "all" or explicit list.
# The stage wires materialized Q+O compression between dampen and wquant.
DEFAULT_STAGES = frozenset({
    "anatomy", "prune", "channels", "kv",
    "wquant", "mixmlp", "evaluate", "export",
})
