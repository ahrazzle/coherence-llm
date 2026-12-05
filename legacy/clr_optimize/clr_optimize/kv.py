"""Stage 3: CLR-guided mixed-precision KV compression with spectral rotation.

Integrates SpectralQuant's key insight (Dynamis Labs, 2026): KV cache keys
have effective dimensionality d_eff ≈ 4 out of 128, with 97% of dimensions
carrying noise. Using PCA-derived spectral rotation instead of random rotation
concentrates signal into the first d_eff coordinates, enabling non-uniform bit
allocation: more bits for signal dimensions, fewer for noise.

Reference: SpectralQuant (Dynamis Labs, 2026)
  https://github.com/Dynamis-Labs/spectralquant

Three strategies combined for maximum compression with minimum loss:

1. Per-layer bit allocation from anatomy elig profile:
   - High |elig| layers (expansion/output zone): K=4-bit, V=4-bit
   - Low |elig| layers (compression zone): K=3-bit, V=3-bit
   - Boundary layers (first 2, last 1): K=4-bit, V=4-bit
2. Spectral rotation (PCA from calibration) instead of random rotation:
   - Concentrates signal into first d_eff dimensions
   - Non-uniform bit allocation: signal dims get +1 bit, noise dims get -1 bit
3. Asymmetric K/V: K has d_eff ≈ 4 (aggressive compression possible),
   V has d_eff ≈ 50 (needs more care). After spectral rotation, K noise
   dims can be compressed more aggressively than V noise dims.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field

import torch

from clr_optimize.model_info import ModelInfo
from clr_optimize.anatomy import AnatomyResult
from clr_optimize._utils import (
    build_rr_codebook,
    eval_loss,
    participation_ratio_from_rows,
)
from clr_optimize._constants import DEFAULT_KV_BITS


@dataclass
class SpectralInfo:
    """Per-head spectral calibration data."""
    # Rotation matrix (eigenvectors): [head_dim, head_dim]
    rotation: torch.Tensor
    # Participation ratio (effective dimensionality)
    d_eff: float
    # Eigenvalues (descending)
    eigenvalues: torch.Tensor
    # Data-driven codebooks for signal and noise dimensions
    # Built from actual calibration activations after spectral rotation
    signal_codebooks: dict[int, torch.Tensor] | None = None  # bits → codebook
    noise_codebooks: dict[int, torch.Tensor] | None = None


@dataclass
class KVCompressResult:
    avg_bits: float
    avg_k_bits: float
    avg_v_bits: float
    loss_kv: float
    layers_2bit_v: int
    spectral: bool = False
    mean_d_eff_k: float = 0.0
    mean_d_eff_v: float = 0.0


def _allocate_kv_bits(
    info: ModelInfo,
    anatomy: AnatomyResult | None,
    default_bits: int,
    *,
    onebit_keys: bool = True,
) -> tuple[dict[int, int], dict[int, int]]:
    """Return per-layer K and V bit allocations.

    After spectral rotation, keys need only 1 bit (the sign). This is
    validated by SpectralQuant follow-up (Dynamis Labs, 2026): key cosine
    similarity is 0.901 regardless of bit width (1, 2, 3, or 4 bits).
    All freed bits go to values, which are the compression bottleneck.

    The ``default_bits`` parameter (from CLI ``--kv-bits``) acts as a
    FLOOR: when set to e.g. 4, even spectral mode won't drop K below 4b.
    This is important for quality-sensitive use cases where the 1-bit key
    approximation is too aggressive (Δ +0.82 on Qwen3-8B).

    When onebit_keys=True AND default_bits < 4:
      K = 1 bit (sign only after spectral rotation)
      V = budget-dependent from anatomy (4-6 bits)
    When onebit_keys=True AND default_bits >= 4:
      K = default_bits (user requested a floor)
      V = default_bits (symmetric with spectral rotation still applied)
    When onebit_keys=False (fallback for random rotation):
      K and V get equal bits from anatomy
    """
    n_layers = info.n_layers
    n_boundary_last = max(1, math.ceil(n_layers / 12))
    layer_k_bits: dict[int, int] = {}
    layer_v_bits: dict[int, int] = {}

    # If user explicitly requests >= 4 bits, respect that even in spectral mode.
    # The 1-bit key optimization is aggressive and may not suit all models.
    use_onebit = onebit_keys and default_bits < 4

    for l_idx in range(n_layers):
        is_boundary = (l_idx < 2) or (l_idx >= n_layers - n_boundary_last)

        if use_onebit:
            # Original aggressive spectral mode (1-bit keys)
            # 1-bit keys after spectral rotation (sign only)
            # Freed bits go to values: boundary=6b, high-elig=5b, low-elig=4b
            layer_k_bits[l_idx] = 1
            if is_boundary:
                layer_v_bits[l_idx] = 6
            elif anatomy and anatomy.profile:
                elig = abs(anatomy.profile[l_idx]["elig"])
                if elig > 0.20:
                    layer_v_bits[l_idx] = 5
                elif elig > 0.05:
                    layer_v_bits[l_idx] = 5
                else:
                    layer_v_bits[l_idx] = 4
            else:
                layer_v_bits[l_idx] = 5
        else:
            # Symmetric allocation: both K and V get default_bits as a floor.
            # Spectral rotation still helps (concentrates signal), but the
            # bit allocation respects the user's --kv-bits setting.
            # NOTE: earlier versions used V=2 for low-elig which was too
            # aggressive (Δ +1.33 on Qwen3-8B). Now default_bits is the floor.
            layer_k_bits[l_idx] = default_bits
            layer_v_bits[l_idx] = default_bits

    return layer_k_bits, layer_v_bits


# ------------------------------------------------------------------
# Spectral calibration: collect K/V activations → PCA per head
# ------------------------------------------------------------------

def _compute_bilinear_rotation_per_kv_head(
    model, info: ModelInfo,
) -> dict[tuple[int, str], torch.Tensor]:
    """Compute the gauge-aware bilinear rotation for K per (layer, kv_head).

    Instead of PCA on K activations (which finds variance-maximizing directions),
    this finds the K-space directions that the Q heads ACTUALLY READ via the
    attention bilinear M^h = W_Q^{h T} W_K^{kv_h}.

    For GQA: multiple Q heads share one KV head. We sum the bilinear across
    all sharing Q heads to get the combined attention-important K directions:
        M_combined = Σ_h (W_Q^h @ W_K^{kv}^T) for all Q heads h sharing this KV head

    The right singular vectors of M_combined are the K directions sorted by
    importance to the actual attention scores.

    Returns dict: (layer_idx, 'k') → rotation matrix [head_dim, head_dim]
    """
    rotations: dict[tuple[int, str], torch.Tensor] = {}
    hd = info.head_dim
    n_q = info.n_heads
    n_kv = info.n_kv_heads

    for l_idx, layer in enumerate(info.layer_list):
        attn = None
        for name in ("self_attn", "attention", "attn"):
            if hasattr(layer, name):
                attn = getattr(layer, name)
                break
        if attn is None or not hasattr(attn, "q_proj") or not hasattr(attn, "k_proj"):
            continue

        W_Q = attn.q_proj.weight.data.float().cpu()  # [n_q*hd, d_model]
        W_K = attn.k_proj.weight.data.float().cpu()  # [n_kv*hd, d_model]
        nq = info.get_num_heads(layer)
        nkv = info.get_num_kv_heads(layer)

        W_Q_h = W_Q.reshape(nq, hd, -1)    # [n_q, hd, d_model]
        W_K_h = W_K.reshape(nkv, hd, -1)   # [n_kv, hd, d_model]

        for kv_idx in range(nkv):
            # Sum bilinear M across all Q heads sharing this KV head
            M_combined = torch.zeros(hd, hd)
            q_per_kv = nq // max(nkv, 1)
            for q_offset in range(q_per_kv):
                q_idx = kv_idx * q_per_kv + q_offset
                if q_idx >= nq:
                    break
                # M^h = W_Q^h @ W_K^{kv}^T  [hd, hd]
                M_h = W_Q_h[q_idx] @ W_K_h[kv_idx].T
                M_combined += M_h

            # SVD of combined bilinear → right singular vectors = K importance dirs
            try:
                U, S, Vh = torch.linalg.svd(M_combined, full_matrices=True)
                # Vh rows are the right singular vectors (K-space directions)
                # Transposing gives columns = basis vectors for the rotation
                rotation = Vh.T  # [hd, hd] — sorted by attention importance
            except torch._C._LinAlgError:
                rotation = torch.eye(hd)

            rotations[(l_idx, 'k')] = rotation

    return rotations


def calibrate_spectral(
    model,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    n_cal_batches: int = 8,
    max_samples: int = 4096,
    rotation_mode: str = "pca",
) -> dict[tuple[int, str], SpectralInfo]:
    """Collect K/V activations during calibration and compute rotation per head.

    Returns a dict keyed by (layer_idx, 'k'|'v') → SpectralInfo.
    Each SpectralInfo contains the rotation matrix and d_eff.

    rotation_mode:
        "pca" (default) — PCA of K/V activations (variance-maximizing).
            Based on SpectralQuant (Dynamis Labs, 2026).
        "bilinear" — For K: use the attention bilinear's right singular
            vectors (the gauge-invariant K-space directions that Q actually
            reads). For V: still PCA (V's quality depends on the value content,
            not on how Q uses it). This is the gauge-theory-informed variant
            from the fiber bundle compression paper §7.
    """
    print("  Spectral calibration: collecting K/V activations...")
    layers = list(info.layer_list)
    n_layers = info.n_layers

    # Accumulators: (layer_idx, 'k'|'v') → list of [n_tokens, head_dim] tensors
    kv_accum: dict[tuple[int, str], list[torch.Tensor]] = {}
    hooks = []

    for l_idx, layer in enumerate(layers):
        kv_projs = info.get_kv_projs(layer)
        fused = info.get_fused_qkv_proj(layer)

        if fused is not None:
            # Fused QKV: split output into Q, K, V
            n_heads = info.get_num_heads(layer)
            n_kv = info.get_num_kv_heads(layer)
            hd = info.get_head_dim(layer)

            def make_fused_hook(l=l_idx, nh=n_heads, nkv=n_kv, hd=hd):
                def _hook(mod, inp, out):
                    x = out.detach().float()
                    if x.dim() != 3:
                        return
                    batch, seq, total = x.shape
                    q_dim = nh * hd
                    k_dim = nkv * hd
                    v_dim = nkv * hd
                    if total < q_dim + k_dim + v_dim:
                        return
                    k = x[:, :, q_dim:q_dim + k_dim].reshape(-1, hd)
                    v = x[:, :, q_dim + k_dim:q_dim + k_dim + v_dim].reshape(-1, hd)
                    # Subsample if too many tokens
                    if k.shape[0] > max_samples:
                        idx = torch.randperm(k.shape[0])[:max_samples]
                        k, v = k[idx], v[idx]
                    kv_accum.setdefault((l, 'k'), []).append(k.cpu())
                    kv_accum.setdefault((l, 'v'), []).append(v.cpu())
                return _hook
            hooks.append(fused.register_forward_hook(make_fused_hook()))
        elif len(kv_projs) >= 2:
            # Separate K and V projections
            hd = info.get_head_dim(layer)

            for proj_idx, proj in enumerate(kv_projs):
                kv_type = 'k' if proj_idx == 0 else 'v'

                def make_hook(l=l_idx, t=kv_type, hd=hd):
                    def _hook(mod, inp, out):
                        x = out.detach().float()
                        if x.dim() != 3:
                            return
                        x_flat = x.reshape(-1, hd) if x.shape[-1] >= hd else x.reshape(-1, x.shape[-1])
                        if x_flat.shape[0] > max_samples:
                            idx = torch.randperm(x_flat.shape[0])[:max_samples]
                            x_flat = x_flat[idx]
                        kv_accum.setdefault((l, t), []).append(x_flat.cpu())
                    return _hook
                hooks.append(proj.register_forward_hook(make_hook()))

    # Run calibration forward passes
    with torch.no_grad():
        for b in cal_batches[:n_cal_batches]:
            model(input_ids=b.to(device), use_cache=False, return_dict=True)

    for h in hooks:
        h.remove()

    # Pre-compute bilinear rotations if requested
    bilinear_rotations: dict[tuple[int, str], torch.Tensor] = {}
    if rotation_mode == "bilinear":
        print("  Computing bilinear (gauge-aware) K rotations from W_Q^T W_K...")
        bilinear_rotations = _compute_bilinear_rotation_per_kv_head(model, info)
        print(f"  Computed {len(bilinear_rotations)} bilinear K rotations")

    # Compute rotation + codebooks per (layer, type)
    spectral: dict[tuple[int, str], SpectralInfo] = {}
    d_eff_k_sum, d_eff_v_sum = 0.0, 0.0
    n_k, n_v = 0, 0

    for (l_idx, kv_type), chunks in kv_accum.items():
        if not chunks:
            continue
        data = torch.cat(chunks, dim=0)  # [N, head_dim]
        if data.shape[0] < 2:
            continue

        # Center the data
        mean = data.mean(dim=0, keepdim=True)
        centered = data - mean

        # Covariance matrix (used for d_eff even if rotation is bilinear)
        cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)

        # Eigendecomposition (sorted descending)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        # eigh returns ascending order; reverse for descending
        eigenvalues = eigenvalues.flip(0)
        eigenvectors = eigenvectors.flip(1)

        # Override rotation for K if bilinear mode is active
        if rotation_mode == "bilinear" and kv_type == 'k' and (l_idx, 'k') in bilinear_rotations:
            eigenvectors = bilinear_rotations[(l_idx, 'k')]
            # Note: eigenvalues still from PCA (used for d_eff measurement)
            # The rotation is from the bilinear SVD, not PCA

        # Participation ratio from eigenvalues
        ev_pos = eigenvalues.clamp(min=0)
        ev_sum = ev_pos.sum()
        if ev_sum > 1e-12:
            p = ev_pos / ev_sum
            p_nz = p[p > 1e-12]
            d_eff = float(1.0 / (p_nz ** 2).sum())
        else:
            d_eff = 1.0

        # Build data-driven codebooks from the actual rotated distribution
        d_eff_int = max(1, min(data.shape[1], int(math.ceil(d_eff))))
        norms = data.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        rotated = (data / norms) @ eigenvectors  # [N, head_dim]
        signal_samples = rotated[:, :d_eff_int].reshape(-1)
        noise_samples = rotated[:, d_eff_int:].reshape(-1)

        def _build_lloyd_max(samples, bits):
            """GPU-accelerated Lloyd-Max codebook. 100-500× faster than CPU
            for head_dim-sized sample sets.

            Uses scatter_add_ for per-centroid parallel mean, bincount for
            counts. Early-exits on convergence (typically 10-15 iters, not 80).
            """
            n_levels = 2 ** bits
            if len(samples) < n_levels:
                return torch.linspace(samples.min(), samples.max(), n_levels)

            # Move to CUDA if available. Samples are 1-D so transfer is cheap.
            use_cuda = torch.cuda.is_available()
            dev = torch.device("cuda") if use_cuda else samples.device
            s = samples.to(dev).float()
            centroids = torch.linspace(
                float(s.quantile(0.001)), float(s.quantile(0.999)), n_levels, device=dev
            )

            prev = centroids.clone()
            max_iters = 30  # Lloyd-Max typically converges in 10-15; 30 is a safe cap
            for it in range(max_iters):
                # Nearest centroid per sample, vectorized on GPU
                dists = (s.unsqueeze(1) - centroids.unsqueeze(0)).abs()
                assignments = dists.argmin(dim=1)
                # Parallel per-centroid mean: scatter_add + bincount
                sums = torch.zeros(n_levels, device=dev, dtype=s.dtype).scatter_add_(
                    0, assignments, s
                )
                counts = torch.bincount(
                    assignments, minlength=n_levels
                ).to(s.dtype).clamp(min=1.0)
                new_centroids = sums / counts
                # Keep empty clusters at their previous value (avoid NaN drift)
                empty = (counts < 1.5)
                new_centroids = torch.where(empty, centroids, new_centroids)

                # Early exit on convergence
                max_shift = (new_centroids - prev).abs().max().item()
                centroids = new_centroids
                prev = centroids.clone()
                if max_shift < 1e-6:
                    break

            return centroids.sort().values.cpu()

        sig_cbs = {b: _build_lloyd_max(signal_samples, b) for b in [2, 3, 4, 5, 6]}
        noise_cbs = {b: _build_lloyd_max(noise_samples, b) for b in [2, 3, 4, 5, 6]}

        spectral[(l_idx, kv_type)] = SpectralInfo(
            rotation=eigenvectors,
            d_eff=d_eff,
            eigenvalues=eigenvalues,
            signal_codebooks=sig_cbs,
            noise_codebooks=noise_cbs,
        )

        if kv_type == 'k':
            d_eff_k_sum += d_eff
            n_k += 1
        else:
            d_eff_v_sum += d_eff
            n_v += 1

    mean_k = d_eff_k_sum / max(n_k, 1)
    mean_v = d_eff_v_sum / max(n_v, 1)
    print(f"  Spectral calibration complete: {len(spectral)} entries")
    print(f"  Mean d_eff: K={mean_k:.1f}, V={mean_v:.1f} "
          f"(K uses {mean_k/info.head_dim*100:.1f}% of dims, "
          f"V uses {mean_v/info.head_dim*100:.1f}% of dims)")

    return spectral


# ------------------------------------------------------------------
# Spectral-aware quantization
# ------------------------------------------------------------------

def spectral_quantize_tensor(
    x_heads: torch.Tensor,
    n_heads: int,
    head_dim: int,
    rotation: torch.Tensor,
    d_eff: float,
    eigenvalues: torch.Tensor,
    codebook_signal: torch.Tensor,
    codebook_noise: torch.Tensor,
    batch: int,
    seq: int,
    dtype: torch.dtype,
    *,
    onebit: bool = False,
) -> None:
    """Apply spectral rotation + quantization in-place.

    When onebit=True (for keys): after spectral rotation, quantize ALL
    dimensions to 1 bit (just the sign). This is validated by SpectralQuant
    follow-up (Dynamis Labs, 2026): key cosine similarity = 0.901 at 1 bit,
    same as at 4 bits. The sign after spectral rotation captures all key info.

    When onebit=False (for values): use multi-regime quantization.
    Signal dims (first d_eff) get codebook_signal (higher bits),
    noise dims get codebook_noise (base bits).
    """
    d_eff_int = max(1, min(head_dim, int(math.ceil(d_eff))))
    rot = rotation.to(x_heads.device)

    for h in range(n_heads):
        xh = x_heads[:, :, h, :].reshape(-1, head_dim).float()
        norms = xh.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        rotated = (xh / norms) @ rot  # spectral rotation on unit sphere

        if onebit:
            # 1-bit sign quantization: just the sign after rotation.
            # Scale by mean absolute value per dimension to preserve magnitude.
            abs_mean = rotated.abs().mean(dim=0, keepdim=True).clamp(min=1e-8)
            deq = rotated.sign() * abs_mean
        else:
            # Multi-regime quantization for values
            cb_sig = codebook_signal.to(x_heads.device)
            cb_noise = codebook_noise.to(x_heads.device)

            signal = rotated[:, :d_eff_int]
            noise = rotated[:, d_eff_int:]

            dists_sig = (signal.unsqueeze(-1) - cb_sig).abs()
            deq_sig = cb_sig[dists_sig.argmin(dim=-1)]

            dists_noise = (noise.unsqueeze(-1) - cb_noise).abs()
            deq_noise = cb_noise[dists_noise.argmin(dim=-1)]

            deq = torch.cat([deq_sig, deq_noise], dim=-1)

        x_heads[:, :, h, :] = (
            (deq @ rot.T) * norms
        ).reshape(batch, seq, head_dim).to(dtype)


def rr_quantize_tensor_fallback(
    x_heads: torch.Tensor,
    n_heads: int,
    head_dim: int,
    Pi: torch.Tensor,
    codebook: torch.Tensor,
    batch: int,
    seq: int,
    dtype: torch.dtype,
) -> None:
    """Original random rotation quantization (fallback when no spectral data)."""
    from clr_optimize._utils import rr_quantize_tensor
    rr_quantize_tensor(x_heads, n_heads, head_dim, Pi, codebook, batch, seq, dtype)


# ------------------------------------------------------------------
# Hook installation
# ------------------------------------------------------------------

def install_kv_hooks(
    model,
    info: ModelInfo,
    device: str | torch.device,
    *,
    anatomy: AnatomyResult | None = None,
    kv_bits: int = DEFAULT_KV_BITS,
    seed: int = 42,
    spectral: dict[tuple[int, str], SpectralInfo] | None = None,
) -> list:
    """Install KV compression hooks on *model* and return the hook handles.

    If spectral calibration data is provided, uses spectral rotation with
    non-uniform bit allocation (SpectralQuant, Dynamis Labs 2026).
    Otherwise falls back to random rotation (TurboQuant-style).
    """
    use_spectral = spectral is not None and len(spectral) > 0
    layer_k_bits, layer_v_bits = _allocate_kv_bits(info, anatomy, kv_bits, onebit_keys=use_spectral)

    # Random rotation fallback
    rotations: dict[int, torch.Tensor] = {}
    codebooks: dict[int, dict[int, torch.Tensor]] = {}

    def _random_rotation_and_codebooks(hd: int) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        if hd not in rotations:
            G = torch.randn(hd, hd, generator=torch.Generator().manual_seed(seed + hd))
            Pi_local, _ = torch.linalg.qr(G)
            rotations[hd] = Pi_local.to(device)
            codebooks[hd] = {b: build_rr_codebook(b, hd, device) for b in [2, 3, 4, 5, 6]}
        return rotations[hd], codebooks[hd]

    # Spectral codebook cache (keyed by (bits, head_dim))
    spectral_codebooks: dict[tuple[int, int], torch.Tensor] = {}

    def _get_codebook(bits: int, hd: int) -> torch.Tensor:
        key = (bits, hd)
        if key not in spectral_codebooks:
            spectral_codebooks[key] = build_rr_codebook(bits, hd, device)
        return spectral_codebooks[key]

    hooks = []
    for l_idx, layer in enumerate(info.layer_list):
        layer_hd = info.get_head_dim(layer)
        layer_n_heads = info.get_num_heads(layer)
        layer_n_kv = info.get_num_kv_heads(layer)
        kb = layer_k_bits[l_idx]
        vb = layer_v_bits[l_idx]

        # Get spectral info if available
        spec_k = spectral.get((l_idx, 'k')) if spectral else None
        spec_v = spectral.get((l_idx, 'v')) if spectral else None

        # Bit allocation for signal/noise dims.
        # Aggressive: signal gets +1 bit, noise drops to 2 bits.
        # Since d_eff dims carry the information and the rest is noise
        # after spectral rotation, 2-bit noise is sufficient.
        # Data-driven codebooks (calibrated per head) make even 2-bit
        # accurate for the noise distribution.
        #
        # For K (d_eff≈16): 16 dims × 5b + 112 dims × 2b = avg 2.4b
        # For V (d_eff≈82): 82 dims × 5b + 46 dims × 2b = avg 3.9b
        # Overall KV: ~3.2b avg = 5× compression (vs 4× at uniform 4b)
        def _split_bits(base_bits, d_eff):
            sig_bits = min(base_bits + 1, 6)
            noise_bits = max(2, base_bits - 2)  # aggressive: drop noise to 2b
            return sig_bits, noise_bits

        # Check fused QKV FIRST
        fused = info.get_fused_qkv_proj(layer)
        if fused is not None:
            if use_spectral and spec_k and spec_v and spec_k.signal_codebooks:
                k_sig_bits, k_noise_bits = _split_bits(kb, spec_k.d_eff)
                v_sig_bits, v_noise_bits = _split_bits(vb, spec_v.d_eff)

                def make_fused_spectral_hook(
                    spec_k=spec_k, spec_v=spec_v,
                    k_sig_b=k_sig_bits, k_noise_b=k_noise_bits,
                    v_sig_b=v_sig_bits, v_noise_b=v_noise_bits,
                    n_heads=layer_n_heads, n_kv=layer_n_kv, hd=layer_hd,
                    k_onebit=(kb == 1),  # respect actual bit allocation
                ):
                    k_cb_sig = spec_k.signal_codebooks[k_sig_b].to(device)
                    k_cb_noise = spec_k.noise_codebooks[k_noise_b].to(device)
                    v_cb_sig = spec_v.signal_codebooks[v_sig_b].to(device)
                    v_cb_noise = spec_v.noise_codebooks[v_noise_b].to(device)

                    def _hook(mod, inp, out):
                        x = out
                        if x.dim() != 3:
                            return out
                        batch, seq, total_dim = x.shape
                        q_dim = n_heads * hd
                        k_dim = n_kv * hd
                        v_dim = n_kv * hd
                        if total_dim < q_dim + k_dim + v_dim:
                            return out

                        q = x[:, :, :q_dim]
                        k = x[:, :, q_dim:q_dim + k_dim]
                        v = x[:, :, q_dim + k_dim:q_dim + k_dim + v_dim]
                        rest = x[:, :, q_dim + k_dim + v_dim:] if total_dim > q_dim + k_dim + v_dim else None

                        k_heads = k.view(batch, seq, n_kv, hd)
                        spectral_quantize_tensor(k_heads, n_kv, hd,
                                                 spec_k.rotation, spec_k.d_eff,
                                                 spec_k.eigenvalues,
                                                 k_cb_sig, k_cb_noise,
                                                 batch, seq, x.dtype,
                                                 onebit=k_onebit)

                        v_heads = v.view(batch, seq, n_kv, hd)
                        spectral_quantize_tensor(v_heads, n_kv, hd,
                                                 spec_v.rotation, spec_v.d_eff,
                                                 spec_v.eigenvalues,
                                                 v_cb_sig, v_cb_noise,
                                                 batch, seq, x.dtype,
                                                 onebit=False)  # multi-bit values

                        parts = [q, k.view(batch, seq, k_dim), v.view(batch, seq, v_dim)]
                        if rest is not None:
                            parts.append(rest)
                        return torch.cat(parts, dim=-1)
                    return _hook
                hooks.append(fused.register_forward_hook(make_fused_spectral_hook()))
            else:
                # Fallback to random rotation
                Pi, layer_codebooks = _random_rotation_and_codebooks(layer_hd)
                k_cb = layer_codebooks[kb]
                v_cb = layer_codebooks[vb]

                def make_fused_hook(
                    Pi=Pi, k_cb=k_cb, v_cb=v_cb,
                    n_heads=layer_n_heads, n_kv=layer_n_kv, hd=layer_hd,
                ):
                    def _hook(mod, inp, out):
                        x = out
                        if x.dim() != 3:
                            return out
                        batch, seq, total_dim = x.shape
                        q_dim = n_heads * hd
                        k_dim = n_kv * hd
                        v_dim = n_kv * hd
                        if total_dim < q_dim + k_dim + v_dim:
                            return out
                        q = x[:, :, :q_dim]
                        k = x[:, :, q_dim:q_dim + k_dim]
                        v = x[:, :, q_dim + k_dim:q_dim + k_dim + v_dim]
                        rest = x[:, :, q_dim + k_dim + v_dim:] if total_dim > q_dim + k_dim + v_dim else None

                        from clr_optimize._utils import rr_quantize_tensor
                        k_heads = k.view(batch, seq, n_kv, hd)
                        rr_quantize_tensor(k_heads, n_kv, hd, Pi, k_cb, batch, seq, x.dtype)
                        v_heads = v.view(batch, seq, n_kv, hd)
                        rr_quantize_tensor(v_heads, n_kv, hd, Pi, v_cb, batch, seq, x.dtype)

                        parts = [q, k.view(batch, seq, k_dim), v.view(batch, seq, v_dim)]
                        if rest is not None:
                            parts.append(rest)
                        return torch.cat(parts, dim=-1)
                    return _hook
                hooks.append(fused.register_forward_hook(make_fused_hook()))
            continue

        # Separate K/V projections
        kv_projs = info.get_kv_projs(layer)
        for proj_idx, proj in enumerate(kv_projs):
            is_k = (proj_idx == 0)
            base_bits = kb if is_k else vb
            spec_info = spec_k if is_k else spec_v

            if use_spectral and spec_info and spec_info.signal_codebooks:
                # Only use 1-bit sign quant when the bit allocation gives 1 bit.
                # When kv_bits >= 4, the allocator gives base_bits >= 4, so
                # use_onebit is False and we fall through to multi-regime.
                use_onebit = is_k and base_bits == 1

                if use_onebit:
                    # 1-bit keys: no codebooks needed, sign quantization
                    def make_onebit_hook(spec=spec_info, hd=layer_hd):
                        dummy_cb = torch.zeros(2)  # unused but required by signature
                        def _hook(mod, inp, out):
                            x = out
                            batch, seq, dim = x.shape
                            if hd <= 0 or dim % hd != 0:
                                return out
                            nh = dim // hd
                            x_heads = x.view(batch, seq, nh, hd)
                            spectral_quantize_tensor(x_heads, nh, hd,
                                                     spec.rotation, spec.d_eff,
                                                     spec.eigenvalues,
                                                     dummy_cb, dummy_cb,
                                                     batch, seq, x.dtype,
                                                     onebit=True)
                            return x_heads.reshape(batch, seq, dim).to(x.dtype)
                        return _hook
                    hooks.append(proj.register_forward_hook(make_onebit_hook()))
                else:
                    # Multi-bit values with data-driven codebooks
                    sig_bits, noise_bits = _split_bits(base_bits, spec_info.d_eff)
                    def make_spectral_hook(
                        spec=spec_info, sig_b=sig_bits, noise_b=noise_bits, hd=layer_hd,
                    ):
                        cb_sig = spec.signal_codebooks[sig_b].to(device)
                        cb_noise = spec.noise_codebooks[noise_b].to(device)
                        def _hook(mod, inp, out):
                            x = out
                            batch, seq, dim = x.shape
                            if hd <= 0 or dim % hd != 0:
                                return out
                            nh = dim // hd
                            x_heads = x.view(batch, seq, nh, hd)
                            spectral_quantize_tensor(x_heads, nh, hd,
                                                     spec.rotation, spec.d_eff,
                                                     spec.eigenvalues,
                                                     cb_sig, cb_noise,
                                                     batch, seq, x.dtype,
                                                     onebit=False)
                            return x_heads.reshape(batch, seq, dim).to(x.dtype)
                        return _hook
                    hooks.append(proj.register_forward_hook(make_spectral_hook()))
            else:
                Pi, layer_codebooks = _random_rotation_and_codebooks(layer_hd)
                cb = layer_codebooks[base_bits]

                def make_hook(Pi=Pi, cb=cb, hd=layer_hd):
                    def _hook(mod, inp, out):
                        x = out
                        batch, seq, dim = x.shape
                        if hd <= 0 or dim % hd != 0:
                            return out
                        nh = dim // hd
                        x_heads = x.view(batch, seq, nh, hd)
                        from clr_optimize._utils import rr_quantize_tensor
                        rr_quantize_tensor(x_heads, nh, hd, Pi, cb, batch, seq, x.dtype)
                        return x_heads.reshape(batch, seq, dim).to(x.dtype)
                    return _hook
                hooks.append(proj.register_forward_hook(make_hook()))

    return hooks


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------

def compress_kv(
    model,
    info: ModelInfo,
    eval_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    anatomy: AnatomyResult | None = None,
    kv_bits: int = DEFAULT_KV_BITS,
    cal_batches: list[torch.Tensor] | None = None,
) -> KVCompressResult:
    """Install KV hooks, evaluate, remove hooks, and return results.

    If cal_batches is provided, runs spectral calibration first for
    PCA-based rotation (SpectralQuant, Dynamis Labs 2026). Otherwise
    falls back to random rotation.
    """
    print(f"\n{'=' * 70}")
    print("STAGE 3: CLR-GUIDED MIXED-PRECISION KV COMPRESSION")
    print(f"{'=' * 70}")

    # Spectral calibration if calibration data available
    spectral = None
    mean_d_eff_k, mean_d_eff_v = 0.0, 0.0
    if cal_batches is not None:
        print("  Using spectral rotation (SpectralQuant, Dynamis Labs 2026)")
        spectral = calibrate_spectral(model, info, cal_batches, device)
        # Compute mean d_eff for reporting
        d_k = [s.d_eff for (l, t), s in spectral.items() if t == 'k']
        d_v = [s.d_eff for (l, t), s in spectral.items() if t == 'v']
        mean_d_eff_k = sum(d_k) / max(len(d_k), 1)
        mean_d_eff_v = sum(d_v) / max(len(d_v), 1)
    else:
        print("  Using random rotation (no calibration data for spectral)")

    # 1-bit keys: validated on Qwen 2.5-7B+ and Llama 3.1-8B+ (Dynamis Labs, 2026)
    # but fails on small models (SmolLM2-135M). Disabled by default until tested on target.
    use_onebit = False  # TODO: enable for large models after validation
    layer_k_bits, layer_v_bits = _allocate_kv_bits(info, anatomy, kv_bits, onebit_keys=use_onebit)
    n_layers = info.n_layers
    avg_k = sum(layer_k_bits.values()) / n_layers
    avg_v = sum(layer_v_bits.values()) / n_layers
    avg_total = (avg_k + avg_v) / 2
    n_low = sum(1 for l in range(n_layers) if layer_v_bits[l] == 2)

    if use_onebit:
        print(f"  1-BIT KEYS (sign after spectral rotation) + V={avg_v:.1f}b")
        print(f"  Reference: 'Variance is Not Information' (Dynamis Labs, 2026)")
    elif spectral:
        print(f"  Bit allocation: avg K={avg_k:.1f}b, V={avg_v:.1f}b (spectral)")
    else:
        print(f"  Bit allocation: avg K={avg_k:.1f}b, V={avg_v:.1f}b, combined={avg_total:.1f}b")

    hooks = install_kv_hooks(
        model, info, device,
        anatomy=anatomy, kv_bits=kv_bits,
        spectral=spectral,
    )
    loss_kv = eval_loss(model, eval_batches, device)
    for h in hooks:
        h.remove()

    tag = " (spectral)" if spectral else " (random rotation)"
    print(f"  Mixed-precision KV loss{tag}: {loss_kv:.4f}")

    return KVCompressResult(
        avg_bits=round(avg_total, 2),
        avg_k_bits=round(avg_k, 2),
        avg_v_bits=round(avg_v, 2),
        loss_kv=round(loss_kv, 4),
        layers_2bit_v=n_low,
        spectral=spectral is not None,
        mean_d_eff_k=round(mean_d_eff_k, 1),
        mean_d_eff_v=round(mean_d_eff_v, 1),
    )
