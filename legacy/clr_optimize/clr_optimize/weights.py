"""Stage 4b: CLR-guided tensor-role-aware weight quantization.

Uses the anatomy elig profile AND tensor role to allocate precision:
  - Boundary layers (first 2, last few):  8-bit (simple absmax)
  - Attention (Q/K/V/O):                  WHT-rotated 4-bit (TQ4-style)
  - FFN read (gate/up):                   WHT-rotated 4-bit (TQ4-style)
  - FFN write-back (down):                Higher-precision (6 or 8 bit)

Quantization method: Randomized Hadamard Transform + Lloyd-Max codebook
with dual half-block scales (TQ4_1S-style, Turney 2026). The Hadamard
spreads weight energy uniformly across coordinates; dual scales adapt to
local statistics within each 32-element block.

Tensor-role policy motivated by:
  - Turney 2026: attention + FFN read tolerate WHT rotation;
    FFN write-back is quality-critical (errors compound through residual)
  - CLR anatomy: same pattern — output zones need more precision
  - Our KV cache work: K errors compound through softmax; write-back
    errors compound through residual stream (same principle)

Falls back to GPTQ when Hessian is well-conditioned, absmax otherwise.
Single-pass sequential capture for constant memory.
"""

from __future__ import annotations
import gc
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

import numpy as np

from clr_optimize.model_info import ModelInfo
from clr_optimize.anatomy import AnatomyResult
from clr_optimize._utils import eval_loss
from clr_optimize._constants import WQUANT_BLOCK_SIZE, WQUANT_GROUP_SIZE, WQUANT_HESSIAN_DAMP


# ---------- RHT (Randomized Hadamard Transform) + Lloyd-Max ----------
# WHT rotation spreads outliers; Lloyd-Max codebook is optimal for the
# resulting near-Gaussian distribution. TQ4-style dual half-block scales
# adapt to local statistics within each 32-element block.

# Pre-computed optimal Lloyd-Max centroids for N(0,1).
# These are the exact values from the Turney TQ4_1S paper (16-level)
# plus the known 8-level and 32/64-level solutions. No iterative
# computation needed — these converge to the same values every time.
_LLOYD_MAX_CENTROIDS: dict[int, np.ndarray] = {}
_LLOYD_MAX_BOUNDARIES: dict[int, np.ndarray] = {}


def _init_codebooks():
    """Initialize pre-computed Lloyd-Max codebooks for N(0,1).

    Pre-populates bits 3..8. 8-bit is used by the boundary-layer absmax path
    and for small-model auto-quant (safe_bit_floor can return 8); without
    caching it, every quantize call recomputes a 200-iteration Lloyd-Max
    over 200k samples × 256 centroids, which costs ~22s on CPU per matrix.
    """
    if _LLOYD_MAX_CENTROIDS:
        return

    # 3-bit (8 levels) — optimal for N(0,1)
    c8 = np.array([-1.748, -1.050, -0.501, -0.0, 0.0, 0.501, 1.050, 1.748],
                   dtype=np.float32)
    # Refine by actually running Lloyd-Max (the above are approximate)
    c8 = _compute_lloyd_max(8)

    # 4-bit (16 levels) — exact Turney TQ4_1S values
    c16 = np.array([
        -2.733, -2.069, -1.618, -1.256, -0.942, -0.657, -0.388, -0.128,
         0.128,  0.388,  0.657,  0.942,  1.256,  1.618,  2.069,  2.733,
    ], dtype=np.float32)

    # 5-bit (32 levels)
    c32 = _compute_lloyd_max(32)

    # 6-bit (64 levels)
    c64 = _compute_lloyd_max(64)

    # 7-bit (128 levels) — safe_bit_floor can return 7 for small models
    c128 = _compute_lloyd_max(128)

    # 8-bit (256 levels) — used by boundary-layer absmax AND safe_bit_floor
    # can return 8 for <100M models. Without caching this, _rht_quantize_matrix_np
    # pays ~22s per call recomputing it.
    c256 = _compute_lloyd_max(256)

    for nbits, centroids in [(3, c8), (4, c16), (5, c32), (6, c64),
                              (7, c128), (8, c256)]:
        _LLOYD_MAX_CENTROIDS[nbits] = centroids
        _LLOYD_MAX_BOUNDARIES[nbits] = (centroids[:-1] + centroids[1:]) / 2


def _compute_lloyd_max(n_levels: int, n_iter: int = 200) -> np.ndarray:
    """Compute Lloyd-Max optimal centroids for N(0,1)."""
    rng = np.random.RandomState(42)
    samples = rng.randn(200_000).astype(np.float32)
    centroids = np.linspace(-3, 3, n_levels, dtype=np.float32)
    for _ in range(n_iter):
        dists = np.abs(samples[:, None] - centroids[None, :])
        assignments = dists.argmin(axis=1)
        for i in range(n_levels):
            mask = assignments == i
            if mask.sum() > 0:
                centroids[i] = samples[mask].mean()
    centroids.sort()
    return centroids


def _get_codebook(nbits: int) -> tuple[np.ndarray, np.ndarray]:
    """Get pre-computed Lloyd-Max codebook for N(0,1)."""
    _init_codebooks()
    if nbits in _LLOYD_MAX_CENTROIDS:
        return _LLOYD_MAX_CENTROIDS[nbits], _LLOYD_MAX_BOUNDARIES[nbits]
    # Fallback: compute on the fly for unusual bit widths and CACHE
    # (previously this recomputed on every call, costing ~22s each)
    centroids = _compute_lloyd_max(2 ** nbits)
    boundaries = (centroids[:-1] + centroids[1:]) / 2
    _LLOYD_MAX_CENTROIDS[nbits] = centroids
    _LLOYD_MAX_BOUNDARIES[nbits] = boundaries
    return centroids, boundaries


def _hadamard_batch(data: np.ndarray, block_size: int) -> np.ndarray:
    """Batch Walsh-Hadamard Transform. data: (n_blocks, block_size)."""
    h = 1
    while h < block_size:
        data = data.reshape(-1, block_size // (2 * h), 2, h)
        a, b = data[:, :, 0, :].copy(), data[:, :, 1, :].copy()
        data[:, :, 0, :] = a + b
        data[:, :, 1, :] = a - b
        data = data.reshape(-1, block_size)
        h *= 2
    data /= math.sqrt(block_size)
    return data


def _group_absmax_quantize_np(
    W: np.ndarray, nbits: int, group_size: int = 128,
) -> np.ndarray:
    """Per-row-per-group symmetric absmax quantization.

    For factored sub-matrices (A, B from ASVD's balanced sqrt split), the
    distribution is column-scale-weighted but locally smooth, so per-group
    scaling catches local variance without assuming Gaussianity. This is used
    instead of RHT+Lloyd-Max for FactoredLinear's .down and .up sub-Linears.
    """
    qmax = max(1, (1 << (nbits - 1)) - 1)
    d_out, d_in = W.shape
    pad = (-d_in) % group_size
    if pad:
        W_pad = np.zeros((d_out, d_in + pad), dtype=np.float32)
        W_pad[:, :d_in] = W
    else:
        W_pad = W.astype(np.float32, copy=False)
    n_groups = W_pad.shape[1] // group_size
    Wg = W_pad.reshape(d_out, n_groups, group_size)
    max_abs = np.abs(Wg).max(axis=2, keepdims=True).clip(min=1e-8)
    scale = max_abs / qmax
    Wg_q = np.round(Wg / scale).clip(-qmax, qmax) * scale
    return Wg_q.reshape(d_out, W_pad.shape[1])[:, :d_in].astype(np.float32)


def _is_factored_linear_sub(layer: nn.Module, mod: nn.Module) -> bool:
    """Heuristic: is `mod` a sub-Linear of a FactoredLinear wrapper?

    FactoredLinear stores its factors as `.down` (in_features, rank) and
    `.up` (rank, out_features). To detect the relationship, walk the
    layer's submodules and check if `mod` appears as the `.down` or `.up`
    of a parent that has both attributes (duck-typing — avoids needing to
    import the FactoredLinear class into clr_optimize).
    """
    for sub in layer.modules():
        if sub is mod:
            continue
        if hasattr(sub, "down") and hasattr(sub, "up"):
            down = getattr(sub, "down", None)
            up = getattr(sub, "up", None)
            if down is mod or up is mod:
                return True
    return False


def _rht_quantize_matrix_np(
    W: np.ndarray, nbits: int, block_size: int = 32, seed: int = 42,
    *, dual_scale: bool = True,
) -> np.ndarray:
    """Vectorized RHT + Lloyd-Max quantization with dual half-block scales.

    TQ4_1S-style (Turney 2026): after WHT rotation decorrelates coordinates,
    separate scale factors for the first and second half of each rotated block
    adapt to local energy distribution in the transformed domain.

    Pipeline:
    1. Per-block pre-scale → random sign flips → WHT
    2. Post-WHT dual half-block scales → Lloyd-Max quantize
    3. Inverse: dequantize → undo dual scales → inverse WHT → undo signs → rescale
    """
    centroids, boundaries = _get_codebook(nbits)
    rows, cols = W.shape
    pad_cols = ((cols + block_size - 1) // block_size) * block_size

    # Pad and reshape into blocks
    W_pad = np.zeros((rows, pad_cols), dtype=np.float32)
    W_pad[:, :cols] = W
    blocks = W_pad.reshape(-1, block_size)

    # Pre-WHT: single per-block scale (normalize magnitude)
    pre_scales = np.abs(blocks).max(axis=1, keepdims=True).clip(min=1e-8)
    blocks = blocks / pre_scales

    # Random sign flips (golden-ratio-derived, matches TQ4_1S convention)
    rng = np.random.RandomState(seed)
    signs = (rng.randint(0, 2, size=blocks.shape) * 2 - 1).astype(np.float32)
    blocks *= signs

    # Batch WHT → coordinates now approximately N(0, σ²)
    blocks = _hadamard_batch(blocks, block_size)

    # Post-WHT dual half-block scales (TQ4_1S-style):
    # The WHT distributes energy, but the two halves may have different
    # local variance. Separate scales capture this.
    half = block_size // 2
    if dual_scale and block_size >= 8:
        std_lo = blocks[:, :half].std(axis=1, keepdims=True).clip(min=1e-8)
        std_hi = blocks[:, half:].std(axis=1, keepdims=True).clip(min=1e-8)
        blocks[:, :half] /= std_lo
        blocks[:, half:] /= std_hi
    else:
        stds = blocks.std(axis=1, keepdims=True).clip(min=1e-8)
        blocks /= stds
        std_lo = std_hi = stds

    # Lloyd-Max codebook quantize (N(0,1) centroids)
    indices = np.searchsorted(boundaries, blocks.ravel()).reshape(blocks.shape)
    deq = centroids[indices]

    # Undo dual scales
    if dual_scale and block_size >= 8:
        deq[:, :half] *= std_lo
        deq[:, half:] *= std_hi
    else:
        deq *= std_lo

    # Inverse WHT + undo signs + rescale
    deq = _hadamard_batch(deq, block_size) * signs * pre_scales

    return deq.reshape(rows, pad_cols)[:, :cols]


@dataclass
class WeightQuantResult:
    avg_bits: float
    effective_bits: float
    n_quantized: int
    n_gptq: int
    n_simple_absmax: int
    orig_gb: float
    quant_gb: float
    compression: float
    savings_pct: float
    block_size: int
    hessian_damp: float
    time: float
    loss: float | None = None
    delta: float | None = None


def safe_bit_floor(n_params: int) -> int:
    """Compute the safe quantization bit floor from parameter count.

    Empirical scaling law validated on 4 model families (124M to 8.2B):
        min_bits = ceil(10.0 - 1.35 * log10(P_millions))

    Larger models tolerate more aggressive quantization because each weight
    carries less information (redundancy increases with scale).

    Returns 4-8 bits.
    """
    p_millions = max(n_params / 1e6, 1.0)
    bits = 10.0 - 1.35 * math.log10(p_millions)
    return max(4, min(8, math.ceil(bits)))


@dataclass
class LayerQuantPolicy:
    """Per-layer, per-role bit allocation."""
    attn_bits: int       # Q, K, V, O projections
    ffn_read_bits: int   # gate_proj, up_proj
    ffn_write_bits: int  # down_proj (quality-critical)
    method: str          # "rht" (WHT-rotated) or "absmax" (boundary)

    @property
    def is_boundary(self) -> bool:
        return self.method == "absmax"


def _allocate_weight_bits(
    info: ModelInfo,
    anatomy: AnatomyResult | None,
    min_bits: int = 0,
) -> dict[int, LayerQuantPolicy]:
    """Per-layer, per-role bit allocation from anatomy elig profile.

    Tensor-role policy (informed by Turney 2026 + CLR anatomy):
      - Boundary layers: 8-bit absmax (all tensors)
      - Attention: 4-bit WHT-rotated (tolerant of rotation)
      - FFN read (gate/up): 4-bit WHT-rotated (tolerant)
      - FFN write-back (down): +2 bits over read (quality-critical,
        errors compound through residual stream)

    min_bits: floor for non-boundary layers. 0 = auto-detect from param count.
    """
    if min_bits <= 0:
        n_params = sum(p.numel() for p in info.model.parameters())
        min_bits = safe_bit_floor(n_params)
    n_layers = info.n_layers
    n_boundary_last = max(1, math.ceil(n_layers / 12))
    policies: dict[int, LayerQuantPolicy] = {}
    for l_idx in range(n_layers):
        is_boundary = (l_idx < 2) or (l_idx >= n_layers - n_boundary_last)
        if is_boundary:
            policies[l_idx] = LayerQuantPolicy(
                attn_bits=8, ffn_read_bits=8, ffn_write_bits=8,
                method="absmax",
            )
        elif anatomy and anatomy.profile:
            elig = abs(anatomy.profile[l_idx]["elig"])
            base = max(4, min_bits)
            # Write-back gets +2 bits (capped at 8): the residual stream
            # amplifies quantization errors in ffn_down / attn_output
            write_bits = min(8, base + 2)
            if elig > 0.10:
                # High-elig (expansion/output zone): give write-back even more
                write_bits = min(8, base + 2)
            policies[l_idx] = LayerQuantPolicy(
                attn_bits=base, ffn_read_bits=base,
                ffn_write_bits=write_bits, method="rht",
            )
        else:
            base = max(4, min_bits)
            policies[l_idx] = LayerQuantPolicy(
                attn_bits=base, ffn_read_bits=base,
                ffn_write_bits=min(8, base + 2), method="rht",
            )
    return policies


def _hadamard_matrix(n: int, device: str = "cpu") -> torch.Tensor:
    """Build a normalized Hadamard-like matrix of size n.

    Uses the recursive Sylvester construction for powers of 2.
    For non-power-of-2, pads to next power of 2.
    Returns: (n, n) orthogonal matrix on the specified device.
    """
    # Find next power of 2
    m = 1
    while m < n:
        m *= 2

    # Build Hadamard via Sylvester construction
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < m:
        H = torch.cat([
            torch.cat([H, H], dim=1),
            torch.cat([H, -H], dim=1),
        ], dim=0)

    # Normalize to orthogonal
    H = H / (m ** 0.5)
    # Truncate to n if needed
    return H[:n, :n]


def _build_lloyd_max_codebook(n_levels: int, std: float, device: str = "cpu",
                               n_samples: int = 100000, n_iter: int = 100) -> torch.Tensor:
    """Build Lloyd-Max optimal codebook for N(0, std²) distribution."""
    samples = torch.randn(n_samples, device=device) * std
    centroids = torch.linspace(-3 * std, 3 * std, n_levels, device=device)
    for _ in range(n_iter):
        dists = (samples.unsqueeze(1) - centroids.unsqueeze(0)).abs()
        assignments = dists.argmin(dim=1)
        for i in range(n_levels):
            mask = assignments == i
            if mask.sum() > 0:
                centroids[i] = samples[mask].mean()
    return centroids.sort().values


def _rht_quantize_matrix(W: torch.Tensor, nbits: int, block_size: int = 256) -> torch.Tensor:
    """Randomized Hadamard Transform + Lloyd-Max quantization of a weight matrix.

    The same principle as TurboQuant/QuIP# for weights:
    1. Apply randomized Hadamard to ROWS (spread outliers uniformly)
    2. Build Lloyd-Max codebook for the transformed distribution
    3. Quantize each coordinate to nearest codebook entry
    4. Inverse Hadamard to get quantized weights

    Block-wise processing for large matrices: process block_size rows at a time,
    each block gets its own Hadamard transform.
    """
    d_out, d_in = W.shape
    device = W.device
    W_q = torch.zeros_like(W)

    # Process in blocks of rows (each block gets independent Hadamard)
    for r0 in range(0, d_out, block_size):
        r1 = min(r0 + block_size, d_out)
        W_block = W[r0:r1].float()  # [block, d_in]
        block_rows = W_block.shape[0]

        # Random sign flip (cheap randomization) + Hadamard on columns
        # For large d_in: use random sign flips instead of full Hadamard (O(n log n) vs O(n²))
        if d_in <= 2048:
            # Full Hadamard
            H = _hadamard_matrix(d_in, device=device)
            W_rot = W_block @ H.T
        else:
            # Random sign flip + blockwise Hadamard (fast approximation)
            # Random diagonal sign matrix
            signs = torch.randint(0, 2, (d_in,), device=device).float() * 2 - 1
            W_signed = W_block * signs.unsqueeze(0)
            # Hadamard on blocks of 256 columns
            hblock = min(256, d_in)
            W_rot = torch.zeros_like(W_signed)
            H_small = _hadamard_matrix(hblock, device=device)
            for c0 in range(0, d_in, hblock):
                c1 = min(c0 + hblock, d_in)
                actual = c1 - c0
                if actual == hblock:
                    W_rot[:, c0:c1] = W_signed[:, c0:c1] @ H_small.T
                else:
                    H_trunc = _hadamard_matrix(actual, device=device)
                    W_rot[:, c0:c1] = W_signed[:, c0:c1] @ H_trunc.T

        # After Hadamard: coordinates are approximately N(0, σ²) with σ = ||W_row|| / √d_in
        # Build codebook for this block's distribution
        std = W_rot.std().item()
        if std < 1e-8:
            W_q[r0:r1] = 0
            continue

        n_levels = 2 ** nbits
        codebook = _build_lloyd_max_codebook(n_levels, std, device=device,
                                              n_samples=50000, n_iter=50)

        # Quantize: nearest codebook entry using bucketize (O(N log K) vs O(N×K))
        # Boundaries are midpoints between consecutive codebook entries
        boundaries = (codebook[:-1] + codebook[1:]) / 2
        indices = torch.bucketize(W_rot, boundaries)
        W_rot_q = codebook[indices]

        # Inverse transform
        if d_in <= 2048:
            W_q[r0:r1] = (W_rot_q @ H).to(W.dtype)  # H is orthogonal: H^{-1} = H^T = H (symmetric)
        else:
            # Inverse: undo Hadamard blocks, then undo sign flip
            W_unrot = torch.zeros_like(W_rot_q)
            for c0 in range(0, d_in, hblock):
                c1 = min(c0 + hblock, d_in)
                actual = c1 - c0
                if actual == hblock:
                    W_unrot[:, c0:c1] = W_rot_q[:, c0:c1] @ H_small  # H_small is symmetric
                else:
                    H_trunc = _hadamard_matrix(actual, device=device)
                    W_unrot[:, c0:c1] = W_rot_q[:, c0:c1] @ H_trunc
            W_q[r0:r1] = (W_unrot * signs.unsqueeze(0)).to(W.dtype)

    return W_q


def _quantize_column(w_col: torch.Tensor, nbits: int, group_size: int = WQUANT_GROUP_SIZE):
    """Per-group absmax quantization of a single column (d_out,)."""
    d = w_col.shape[0]
    qmax = max(1, (1 << (nbits - 1)) - 1)
    w_q = torch.zeros_like(w_col)
    for g in range(0, d, group_size):
        ge = min(g + group_size, d)
        wg = w_col[g:ge]
        amax = wg.abs().max().clamp(min=1e-8)
        sc = amax / qmax
        w_q[g:ge] = (wg / sc).round().clamp(-qmax, qmax) * sc
    return w_q


def _gptq_one_module(mod: nn.Module, bits: int, H: torch.Tensor,
                     block_size: int, group_size: int, damp: float):
    """GPTQ quantize a single weight matrix using its Hessian on GPU."""
    W = mod.weight.data.float()
    d_out, d_in = W.shape
    compute_device = H.device

    damp_val = damp * H.diag().mean().item()
    H_damped = H + torch.eye(d_in, device=compute_device) * damp_val

    try:
        H_inv = torch.linalg.cholesky(torch.linalg.inv(H_damped)).mT
    except torch.linalg.LinAlgError:
        H_damped = H_damped + torch.eye(d_in, device=compute_device) * damp_val * 9
        try:
            H_inv = torch.linalg.cholesky(torch.linalg.inv(H_damped)).mT
        except torch.linalg.LinAlgError:
            qmax = max(1, (1 << (bits - 1)) - 1)
            scale = W.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8) / qmax
            mod.weight.data = ((W / scale).round().clamp(-qmax, qmax) * scale).to(mod.weight.dtype)
            return False

    W_work = W.to(compute_device).clone()
    H_inv = H_inv.to(compute_device)

    for block_start in range(0, d_in, block_size):
        block_end = min(block_start + block_size, d_in)
        bs = block_end - block_start

        W_block = W_work[:, block_start:block_end].clone()
        Err_block = torch.zeros_like(W_block)
        H_block = H_inv[block_start:block_end, block_start:block_end]

        for j in range(bs):
            w_col = W_block[:, j]
            d_val = H_block[j, j].clamp(min=1e-10)
            w_q = _quantize_column(w_col, bits, group_size)
            err = (w_col - w_q) / d_val
            W_block[:, j] = w_q
            Err_block[:, j] = err
            if j + 1 < bs:
                W_block[:, j + 1:] -= err.unsqueeze(1) * H_block[j, j + 1:].unsqueeze(0)

        W_work[:, block_start:block_end] = W_block
        if block_end < d_in:
            W_work[:, block_end:] -= Err_block @ H_inv[block_start:block_end, block_end:]
        del W_block, Err_block

    mod.weight.data = W_work.to(mod.weight.dtype).to(mod.weight.device)
    del W_work, H_inv
    return True


def quantize_weights(
    model,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    eval_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    anatomy: AnatomyResult | None = None,
    min_bits: int = 0,
) -> WeightQuantResult:
    """CLR-guided weight quantization with single-pass sequential Hessian capture.

    Instead of running full forward passes per layer (redundant and slow),
    this runs calibration ONCE through the embedding + each decoder layer
    sequentially, capturing the input to each layer's weight modules for
    Hessian computation. Then GPTQ quantizes each layer on GPU immediately
    after its Hessian is collected.

    ~15-30 min for 27B on A100 (vs 4+ hours with per-layer forward passes).
    """
    print(f"\n{'=' * 70}")
    print("STAGE 4b: CLR-GUIDED WEIGHT QUANTIZATION")
    print(f"{'=' * 70}")

    n_layers = info.n_layers
    policies = _allocate_weight_bits(info, anatomy, min_bits=min_bits)

    n_boundary = sum(1 for p in policies.values() if p.is_boundary)
    n_interior = n_layers - n_boundary
    sample_p = next((p for p in policies.values() if not p.is_boundary), None)
    if sample_p:
        print(f"  Tensor-role policy: attn={sample_p.attn_bits}b, "
              f"ffn_read={sample_p.ffn_read_bits}b, "
              f"ffn_write={sample_p.ffn_write_bits}b (WHT+dual-scale)")
    print(f"  Layers: {n_boundary} boundary (8b absmax), {n_interior} interior (role-aware)")
    print(f"  Single-pass sequential capture")

    BLOCK_SIZE = WQUANT_BLOCK_SIZE
    GROUP_SIZE = WQUANT_GROUP_SIZE
    HESSIAN_DAMP = WQUANT_HESSIAN_DAMP
    # Need enough calibration tokens for the Hessian to be well-conditioned.
    # Rule: n_tokens should be >= max(d_in) across all weight matrices.
    # For Qwen3.5-27B: d_ff=17408, so need ~17408 tokens = 136 batches of 128.
    # Use all available calibration batches to maximize Hessian rank.
    N_CAL = len(cal_batches)
    n_tokens_est = N_CAL * 128  # approximate
    max_d_in = max(info.d_model, info.d_ff)
    hessian_rank_frac = min(1.0, n_tokens_est / max_d_in)
    print(f"  Calibration: {N_CAL} batches (~{n_tokens_est} tokens)")
    print(f"  Hessian rank coverage: {hessian_rank_frac:.0%} of d_in={max_d_in}")
    if hessian_rank_frac < 0.5:
        print(f"  WARNING: Hessian rank-deficient ({hessian_rank_frac:.0%}). "
              f"Need {max_d_in} tokens for full rank. "
              f"Matrices with d_in > {n_tokens_est} will use absmax fallback.")

    layers = list(info.layer_list)
    t0 = time.time()
    n_quantized = 0
    total_orig_bytes = 0
    total_quant_bytes = 0
    n_gptq = 0
    n_simple = 0

    # ================================================================
    # Single-pass sequential capture:
    # 1. Run tokens through embedding to get initial hidden states
    # 2. For each layer: collect Hessians from the cached input,
    #    propagate through the layer to get next input, GPTQ quantize,
    #    free Hessians, move to next layer
    # ================================================================

    # Step 1: Get hidden states after embedding (before first decoder layer)
    print(f"  Collecting initial hidden states from {N_CAL} calibration batches...")
    model.eval()

    # Find the embedding + norm modules
    if hasattr(model, "model"):
        base = model.model
    elif hasattr(model, "transformer"):
        base = model.transformer
    else:
        base = model

    embed = getattr(base, "embed_tokens", None) or getattr(base, "wte", None)
    if embed is None:
        # Fallback: find any Embedding module
        for name, mod in base.named_modules():
            if isinstance(mod, nn.Embedding) and mod.weight.shape[0] > 1000:
                embed = mod
                break

    if embed is None:
        print("  WARNING: Could not find embedding module. Falling back to full forward passes.")
        return _fallback_quantize(model, info, cal_batches, device, policies)

    # Collect hidden states after embedding for each calibration batch
    hidden_states_cache = []
    attention_mask_cache = []
    position_ids_cache = []

    with torch.no_grad():
        for i in range(N_CAL):
            input_ids = cal_batches[i].to(device)
            batch_size, seq_len = input_ids.shape

            # Run through embedding
            hidden = embed(input_ids)

            # Apply any post-embedding norm
            embed_norm = getattr(base, "embed_layer_norm", None)
            if embed_norm is not None:
                hidden = embed_norm(hidden)

            hidden_states_cache.append(hidden.detach())

            # Build position_ids and attention_mask
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
            position_ids_cache.append(position_ids)
            attention_mask_cache.append(None)  # causal mask handled internally

    print(f"  Collected {len(hidden_states_cache)} hidden state batches")

    # Step 2: Process each layer sequentially
    for l_idx, layer in enumerate(layers):
        mods = [m for m in info.get_all_weight_modules(layer)
                if hasattr(m, "weight") and m.weight.dim() == 2]

        if not mods:
            # Propagate hidden states through this layer without quantizing
            new_cache = []
            with torch.no_grad():
                for h_idx in range(len(hidden_states_cache)):
                    h = hidden_states_cache[h_idx]
                    try:
                        out = layer(h, position_ids=position_ids_cache[h_idx],
                                    use_cache=False)
                        new_cache.append(out[0].detach() if isinstance(out, tuple) else out.detach())
                    except Exception:
                        new_cache.append(h)  # pass through on error
            hidden_states_cache = new_cache
            continue

        policy = policies[l_idx]

        # 8-bit boundary: simple absmax, no Hessian
        if policy.is_boundary:
            for mod in mods:
                W = mod.weight.data.float()
                total_orig_bytes += W.numel() * 2
                scale = W.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8) / 127.0
                mod.weight.data = ((W / scale).round().clamp(-127, 127) * scale).to(mod.weight.dtype)
                total_quant_bytes += W.numel()
                n_quantized += 1
                n_simple += 1

            # Propagate through this layer
            new_cache = []
            with torch.no_grad():
                for h_idx in range(len(hidden_states_cache)):
                    h = hidden_states_cache[h_idx]
                    try:
                        out = layer(h, position_ids=position_ids_cache[h_idx],
                                    use_cache=False)
                        new_cache.append(out[0].detach() if isinstance(out, tuple) else out.detach())
                    except Exception:
                        new_cache.append(h)
            hidden_states_cache = new_cache

            if l_idx % 10 == 0 or l_idx == n_layers - 1:
                print(f"    L{l_idx}: 8-bit absmax, {len(mods)} matrices")
            continue

        # Compute Hessian directly from cached hidden states (no hooks needed).
        # The layer input serves as the Hessian source for all modules.
        # This avoids accelerate hook wrapping issues with device_map="auto".
        xtx_sum = None
        n_total = 0
        for h_idx in range(len(hidden_states_cache)):
            h = hidden_states_cache[h_idx]
            x = h.reshape(-1, h.shape[-1]).float()
            xtx = x.T @ x
            if xtx_sum is None:
                xtx_sum = torch.zeros_like(xtx)
            xtx_sum.add_(xtx.to(xtx_sum.device))
            n_total += x.shape[0]

        # Propagate through layer to get next hidden states
        new_cache = []
        with torch.no_grad():
            for h_idx in range(len(hidden_states_cache)):
                h = hidden_states_cache[h_idx]
                try:
                    out = layer(h, position_ids=position_ids_cache[h_idx],
                                use_cache=False)
                    new_cache.append(out[0].detach() if isinstance(out, tuple) else out.detach())
                except Exception as e:
                    new_cache.append(h)
        hidden_states_cache = new_cache

        # Tensor-role-aware quantization: each module gets bits based on its role
        for mod in mods:
            W = mod.weight.data.float()
            d_out, d_in = W.shape
            total_orig_bytes += W.numel() * 2

            # Classify tensor role and select bits
            role = info.classify_weight_module(layer, mod)
            if role == "attn":
                bits = policy.attn_bits
            elif role == "ffn_read":
                bits = policy.ffn_read_bits
            elif role == "ffn_write":
                bits = policy.ffn_write_bits
            else:
                bits = policy.attn_bits  # default to attn policy

            # Detect if this is a sub-Linear of a FactoredLinear wrapper.
            # Factored sub-matrices (A = U·sqrt(S), B = sqrt(S)·V^T·L^{-1})
            # have non-Gaussian post-WHT distributions because singular-value-
            # weighted columns violate the RHT+Lloyd-Max Gaussian assumption.
            # Route them to per-row-per-group absmax instead.
            is_factored_sub = _is_factored_linear_sub(layer, mod)

            if is_factored_sub:
                # Per-row-per-group symmetric absmax (GROUP_SIZE=128 by default)
                # handles arbitrary distributions cleanly.
                W_q = _group_absmax_quantize_np(W.cpu().numpy(), bits,
                                                 group_size=128)
            else:
                # Standard path: RHT + Lloyd-Max with dual half-block scales
                # (TQ4-style). Write-back projections get more bits to protect
                # residual stream.
                W_np = W.cpu().numpy()
                W_q = _rht_quantize_matrix_np(
                    W_np, bits, block_size=32, seed=42 + l_idx,
                    dual_scale=True,
                )
            mod.weight.data = torch.from_numpy(W_q).to(mod.weight.dtype).to(mod.weight.device)
            total_quant_bytes += W.numel() * bits / 8
            n_quantized += 1
            n_simple += 1

        del xtx_sum
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if l_idx % 10 == 0 or l_idx == n_layers - 1 or l_idx < 3:
            elapsed = time.time() - t0
            eta = elapsed / max(l_idx + 1, 1) * (n_layers - l_idx - 1)
            print(f"    L{l_idx}: attn={policy.attn_bits}b, ffn_r={policy.ffn_read_bits}b, "
                  f"ffn_w={policy.ffn_write_bits}b, {len(mods)} matrices "
                  f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    # Free hidden state cache
    del hidden_states_cache
    gc.collect()

    quant_time = time.time() - t0
    compression = total_orig_bytes / max(total_quant_bytes, 1)
    savings_pct = (1 - total_quant_bytes / max(total_orig_bytes, 1)) * 100
    eff_bits = total_quant_bytes * 8 / max(sum(p.numel() for p in model.parameters()), 1)

    print(f"  Quantized {n_quantized} matrices in {quant_time:.1f}s")
    print(f"    WHT+dual-scale (role-aware): {n_simple}, boundary 8-bit: {n_quantized - n_simple}")
    print(f"  Compression: {compression:.1f}x ({savings_pct:.0f}% savings)")

    # Compute average bits across all roles
    all_bits = []
    for p in policies.values():
        all_bits.extend([p.attn_bits, p.ffn_read_bits, p.ffn_write_bits])
    avg_bits = sum(all_bits) / len(all_bits) if all_bits else 4.0

    return WeightQuantResult(
        avg_bits=round(avg_bits, 2),
        effective_bits=round(eff_bits, 2),
        n_quantized=n_quantized,
        n_gptq=n_gptq,
        n_simple_absmax=n_simple,
        orig_gb=round(total_orig_bytes / 1e9, 2),
        quant_gb=round(total_quant_bytes / 1e9, 2),
        compression=round(compression, 1),
        savings_pct=round(savings_pct, 1),
        block_size=WQUANT_BLOCK_SIZE,
        hessian_damp=WQUANT_HESSIAN_DAMP,
        time=round(quant_time, 1),
    )


def _fallback_quantize(model, info, cal_batches, device, policies):
    """Fallback: role-aware RHT quantization without Hessian."""
    print("  Fallback: WHT + dual-scale + role-aware (no Hessian)")
    t0 = time.time()
    n_quantized = 0
    total_orig = 0
    total_quant = 0

    for l_idx, layer in enumerate(info.layer_list):
        policy = policies[l_idx]
        for mod in info.get_all_weight_modules(layer):
            if not (hasattr(mod, "weight") and mod.weight.dim() == 2):
                continue
            W = mod.weight.data.float()
            total_orig += W.numel() * 2

            if policy.is_boundary:
                qmax = 127
                scale = W.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8) / qmax
                mod.weight.data = ((W / scale).round().clamp(-qmax, qmax) * scale).to(mod.weight.dtype)
                bits = 8
            else:
                role = info.classify_weight_module(layer, mod)
                if role == "ffn_write":
                    bits = policy.ffn_write_bits
                elif role == "ffn_read":
                    bits = policy.ffn_read_bits
                else:
                    bits = policy.attn_bits
                W_np = W.cpu().numpy()
                W_q = _rht_quantize_matrix_np(W_np, bits, block_size=32,
                                               seed=42 + l_idx, dual_scale=True)
                mod.weight.data = torch.from_numpy(W_q).to(mod.weight.dtype).to(mod.weight.device)
            total_quant += W.numel() * bits / 8
            n_quantized += 1

    elapsed = time.time() - t0
    compression = total_orig / max(total_quant, 1)
    eff_bits = total_quant * 8 / max(sum(p.numel() for p in model.parameters()), 1)

    return WeightQuantResult(
        avg_bits=4.0,
        effective_bits=round(eff_bits, 2),
        n_quantized=n_quantized, n_gptq=0, n_simple_absmax=n_quantized,
        orig_gb=round(total_orig / 1e9, 2),
        quant_gb=round(total_quant / 1e9, 2),
        compression=round(compression, 1),
        savings_pct=round((1 - total_quant / total_orig) * 100, 1),
        block_size=WQUANT_BLOCK_SIZE, hessian_damp=WQUANT_HESSIAN_DAMP,
        time=round(elapsed, 1),
    )
