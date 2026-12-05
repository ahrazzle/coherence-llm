"""BKT-guided spectral RoPE extension for context length scaling.

Uses measured per-frequency-band energy in key vectors to determine which
RoPE frequencies carry signal vs noise.  Signal frequencies are extended
(scaled by 1/alpha for context factor alpha); noise frequencies are frozen.

Physics motivation (BKT framework):
  Signal frequencies have long coherence length on the attention manifold.
  Extending them beyond the trained context is valid because the underlying
  correlation structure supports it.  Noise frequencies have coherence
  length ~ 1 token -- extending them injects random phase and degrades
  attention.  Freezing them preserves the trained distribution.

SpectralQuant (Dynamis Labs, 2026) showed d_eff ~ 4 for key vectors
(97% noise).  This module exploits that same spectral structure for
context extension instead of quantization.

Gemma 4 architecture:
  SWA layers:  head_dim=256, full rotation (128 bands), base=10000
  Full layers: head_dim=512, partial_rotary_factor=0.25
               (64 rotated dims = 32 bands, 192 NoPE dims), base=1000000
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from clr_optimize.model_info import ModelInfo


# ── Data structures ─────────────────────────────────────────────────

@dataclass
class BandProfile:
    """Energy profile for a single RoPE frequency band (dimension pair 2i, 2i+1)."""
    band_idx: int
    frequency: float          # theta_i = base^(-2i/d)
    energy: float             # variance of rotated component across positions
    energy_fraction: float    # fraction of total rotational energy
    classification: str       # "signal", "transition", or "noise"
    extension_factor: float   # applied scaling (1.0 = freeze, 1/alpha = full extend)


@dataclass
class LayerRoPEProfile:
    """Per-layer RoPE spectral profile."""
    layer_idx: int
    layer_type: str           # "sliding_attention" or "full_attention"
    head_dim: int
    n_rotated_dims: int       # dims that participate in rotation
    n_rope_bands: int         # n_rotated_dims // 2
    base_freq: float          # rope_theta for this layer type
    d_eff: float              # effective dimensionality from participation ratio
    bands: list[BandProfile] = field(default_factory=list)
    n_signal: int = 0
    n_transition: int = 0
    n_noise: int = 0


@dataclass
class SpectralRoPEResult:
    """Complete spectral RoPE calibration result."""
    layer_profiles: dict[int, LayerRoPEProfile]  # layer_idx -> profile
    # Aggregated per attention type
    swa_mean_d_eff: float = 0.0
    full_mean_d_eff: float = 0.0
    swa_signal_bands: float = 0.0     # mean signal bands for SWA
    full_signal_bands: float = 0.0    # mean signal bands for full attn
    extension_factor: float = 1.0     # requested extension


# ── Core calibration ────────────────────────────────────────────────

def calibrate_rope_spectrum(
    model: nn.Module,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device: str | torch.device,
    *,
    n_cal_batches: int = 8,
    max_tokens_per_layer: int = 4096,
) -> dict[int, LayerRoPEProfile]:
    """Measure per-frequency-band energy contribution in key vectors.

    For each layer, hooks the K projection output and computes the
    variance of each dimension pair (2i, 2i+1) across sequence positions.
    In the RoPE basis, dimension pair i rotates at frequency theta_i.
    High variance = this frequency band carries positional signal.
    Low variance = noise (random phase, no coherent position encoding).

    Parameters
    ----------
    model : nn.Module
        The loaded HuggingFace model.
    info : ModelInfo
        Architecture info from CLR pipeline.
    cal_batches : list[Tensor]
        Calibration batches, each shape (1, seq_len).
    device : str
        Computation device.
    n_cal_batches : int
        Number of calibration batches to use.
    max_tokens_per_layer : int
        Cap on accumulated tokens per layer for memory.

    Returns
    -------
    dict[int, LayerRoPEProfile]
        Per-layer spectral energy profiles.
    """
    print("  RoPE spectral calibration: measuring per-band energy...")
    layers = list(info.layer_list)

    # Determine per-layer RoPE config from the model's text_config
    text_config = info.text_config
    layer_types = getattr(text_config, "layer_types", None)
    rope_params = getattr(text_config, "rope_parameters", None)
    if rope_params is None:
        rope_params = getattr(text_config, "rope_scaling", None)

    # Accumulators: layer_idx -> list of [n_tokens, head_dim] key vectors
    k_accum: dict[int, list[torch.Tensor]] = {}
    hooks = []

    for l_idx, layer in enumerate(layers):
        attn = info._get_attn(layer)
        if attn is None:
            continue

        # Hook the K projection output
        k_proj = getattr(attn, "k_proj", None)
        if k_proj is None:
            continue

        hd = info.get_head_dim(layer)

        def make_hook(l=l_idx, hd=hd):
            def _hook(mod, inp, out):
                x = out.detach().float()
                if x.dim() != 3:
                    return
                # x shape: [batch, seq, n_kv_heads * head_dim]
                # Flatten to [n_tokens, head_dim] (take first head for efficiency)
                batch, seq, total = x.shape
                if total < hd:
                    return
                # Extract first KV head
                first_head = x[:, :, :hd].reshape(-1, hd)
                # Subsample if too many tokens
                if first_head.shape[0] > max_tokens_per_layer:
                    idx = torch.randperm(first_head.shape[0])[:max_tokens_per_layer]
                    first_head = first_head[idx]
                k_accum.setdefault(l, []).append(first_head.cpu())
            return _hook

        hooks.append(k_proj.register_forward_hook(make_hook()))

    # Forward passes
    with torch.no_grad():
        for b in cal_batches[:n_cal_batches]:
            model(input_ids=b.to(device), use_cache=False, return_dict=True)

    for h in hooks:
        h.remove()

    # Analyze per-frequency-band energy
    profiles: dict[int, LayerRoPEProfile] = {}

    for l_idx in range(len(layers)):
        if l_idx not in k_accum or not k_accum[l_idx]:
            continue

        data = torch.cat(k_accum[l_idx], dim=0)  # [N, head_dim]
        hd = data.shape[1]

        # Determine layer type and RoPE config
        if layer_types is not None and l_idx < len(layer_types):
            ltype = layer_types[l_idx]
        else:
            ltype = "sliding_attention"

        if rope_params and ltype in rope_params:
            rp = rope_params[ltype]
            base = rp.get("rope_theta", 10000.0)
            partial = rp.get("partial_rotary_factor", 1.0)
        else:
            base = 10000.0
            partial = 1.0

        # For full attention layers with proportional RoPE, the actual head_dim
        # may differ from config.head_dim. Use actual data dim.
        # The global_head_dim for full attention is 512 in E4B.
        if ltype == "full_attention":
            global_hd = getattr(text_config, "global_head_dim", None)
            if global_hd and global_hd != hd:
                hd = global_hd
                # Re-extract with correct dim if needed
                if data.shape[1] < hd:
                    # K proj output may already be at head_dim, not global_head_dim
                    hd = data.shape[1]

        n_rotated = int(partial * hd)
        # Round down to even
        n_rotated = (n_rotated // 2) * 2
        n_bands = n_rotated // 2

        if n_bands == 0:
            continue

        # Compute per-band energy (variance across tokens for each dim pair)
        # Band i corresponds to dimensions (2i, 2i+1)
        band_energies = []
        for i in range(n_bands):
            d0, d1 = 2 * i, 2 * i + 1
            if d1 >= data.shape[1]:
                break
            pair = data[:, d0:d1+1]  # [N, 2]
            # Energy = trace of covariance = var(d0) + var(d1)
            energy = float(pair.var(dim=0).sum())
            band_energies.append(energy)

        if not band_energies:
            continue

        total_energy = sum(band_energies)
        if total_energy < 1e-12:
            total_energy = 1.0

        # Compute d_eff from participation ratio of energy distribution
        e_arr = torch.tensor(band_energies)
        e_frac = e_arr / e_arr.sum().clamp(min=1e-12)
        e_frac_nz = e_frac[e_frac > 1e-12]
        d_eff = float(1.0 / (e_frac_nz ** 2).sum()) if len(e_frac_nz) > 0 else 1.0

        # Compute frequencies
        freqs = [1.0 / (base ** (2.0 * i / hd)) for i in range(n_bands)]

        # Build band profiles
        bands = []
        for i, (energy, freq) in enumerate(zip(band_energies, freqs)):
            bands.append(BandProfile(
                band_idx=i,
                frequency=freq,
                energy=energy,
                energy_fraction=energy / total_energy,
                classification="",  # filled below
                extension_factor=1.0,  # filled below
            ))

        profile = LayerRoPEProfile(
            layer_idx=l_idx,
            layer_type=ltype,
            head_dim=hd,
            n_rotated_dims=n_rotated,
            n_rope_bands=n_bands,
            base_freq=base,
            d_eff=d_eff,
            bands=bands,
        )
        profiles[l_idx] = profile

    # Free memory
    del k_accum

    # Report
    swa_profiles = [p for p in profiles.values() if p.layer_type == "sliding_attention"]
    full_profiles = [p for p in profiles.values() if p.layer_type == "full_attention"]

    if swa_profiles:
        mean_deff = sum(p.d_eff for p in swa_profiles) / len(swa_profiles)
        print(f"    SWA layers ({len(swa_profiles)}): mean d_eff = {mean_deff:.1f} / {swa_profiles[0].n_rope_bands} bands")
    if full_profiles:
        mean_deff = sum(p.d_eff for p in full_profiles) / len(full_profiles)
        print(f"    Full attn layers ({len(full_profiles)}): mean d_eff = {mean_deff:.1f} / {full_profiles[0].n_rope_bands} bands")

    return profiles


# ── Frequency scaling computation ──────────────────────────────────

def _classify_bands(
    profile: LayerRoPEProfile,
    *,
    signal_threshold: float | None = None,
    transition_width: float = 1.0,
) -> None:
    """Classify bands as signal/transition/noise based on energy profile.

    Uses the BKT-motivated criterion: the energy distribution has a sharp
    cutoff at d_eff bands.  Bands with energy_fraction above the uniform
    threshold (1/n_bands) are signal; bands far below are noise.

    The transition_width parameter controls how many bands around the
    threshold get sigmoid-interpolated (in units of band spacing).
    """
    n = profile.n_rope_bands
    if n == 0:
        return

    # Sort bands by energy (descending) to find the cutoff
    sorted_idx = sorted(range(n), key=lambda i: profile.bands[i].energy, reverse=True)

    # Threshold: top d_eff bands are signal
    d_eff_int = max(1, min(n, int(math.ceil(profile.d_eff))))

    if signal_threshold is None:
        # Use the energy gap between the d_eff-th and (d_eff+1)-th band
        # as the natural classification boundary
        if d_eff_int < n:
            e_signal = profile.bands[sorted_idx[d_eff_int - 1]].energy
            e_noise = profile.bands[sorted_idx[d_eff_int]].energy
            signal_threshold = (e_signal + e_noise) / 2.0
        else:
            signal_threshold = 0.0

    n_signal = 0
    n_transition = 0
    n_noise = 0

    for band in profile.bands:
        if band.energy > signal_threshold * (1.0 + transition_width * 0.5):
            band.classification = "signal"
            n_signal += 1
        elif band.energy < signal_threshold * max(0.0, 1.0 - transition_width * 0.5):
            band.classification = "noise"
            n_noise += 1
        else:
            band.classification = "transition"
            n_transition += 1

    profile.n_signal = n_signal
    profile.n_transition = n_transition
    profile.n_noise = n_noise


def compute_spectral_rope_freqs(
    profile: LayerRoPEProfile,
    extension_factor: float,
    *,
    transition_width: float = 1.0,
) -> torch.Tensor:
    """Compute custom RoPE frequency factors from spectral profile.

    For standard RoPE, inv_freq_i = 1 / base^(2i/d).
    For YaRN-style extension by factor alpha:
        inv_freq_i_extended = inv_freq_i / alpha   (all bands scaled equally)

    For BKT-spectral extension:
        signal bands:     inv_freq_i / alpha     (extend)
        noise bands:      inv_freq_i             (freeze = factor 1.0)
        transition bands: sigmoid interpolation

    The returned tensor has shape [head_dim // 2] and represents the
    frequency scaling factors to apply.  factor=1.0 means keep original,
    factor=1/alpha means full extension.

    Parameters
    ----------
    profile : LayerRoPEProfile
        Calibrated spectral profile for this layer.
    extension_factor : float
        Context extension multiplier (e.g. 2.0 for 2x context).
    transition_width : float
        Width of sigmoid transition between signal and noise (in energy units).

    Returns
    -------
    freq_factors : Tensor[float32]
        Shape [head_dim // 2].  Multiply element-wise with base inv_freq
        to get extended inv_freq.  Values in [1/extension_factor, 1.0].
        For NoPE dimensions (if partial_rotary_factor < 1), the remaining
        entries are 0.0 (indicating no rotation).
    """
    hd = profile.head_dim
    n_bands = profile.n_rope_bands
    total_half = hd // 2

    # Classify bands if not already done
    if not any(b.classification for b in profile.bands):
        _classify_bands(profile, transition_width=transition_width)

    # Compute per-band extension factor
    # factor = 1.0 means no change to inv_freq (freeze)
    # factor = 1/alpha means full extension (divide inv_freq by alpha)
    freq_factors = torch.ones(total_half, dtype=torch.float32)

    if extension_factor <= 1.0:
        return freq_factors

    inv_alpha = 1.0 / extension_factor

    # Find energy threshold for sigmoid interpolation
    sorted_energies = sorted([b.energy for b in profile.bands], reverse=True)
    d_eff_int = max(1, min(n_bands, int(math.ceil(profile.d_eff))))

    if d_eff_int < n_bands:
        e_cutoff = (sorted_energies[d_eff_int - 1] + sorted_energies[d_eff_int]) / 2.0
    else:
        e_cutoff = sorted_energies[-1] * 0.5

    # Scale for sigmoid: transition region spans ~transition_width * e_cutoff
    scale = max(e_cutoff * transition_width * 0.5, 1e-12)

    for band in profile.bands:
        i = band.band_idx
        if i >= total_half:
            break

        # Sigmoid interpolation: high energy -> full extend, low energy -> freeze
        # sigmoid((energy - cutoff) / scale) maps to [0, 1]
        # 1 -> full extend (inv_alpha), 0 -> freeze (1.0)
        x = (band.energy - e_cutoff) / scale
        # Clamp to avoid overflow in exp
        x = max(-20.0, min(20.0, x))
        sigmoid_val = 1.0 / (1.0 + math.exp(-x))

        # Interpolate: factor in [inv_alpha, 1.0]
        # sigmoid=1 (signal) -> inv_alpha (extend)
        # sigmoid=0 (noise) -> 1.0 (freeze)
        factor = 1.0 - sigmoid_val * (1.0 - inv_alpha)
        freq_factors[i] = factor
        band.extension_factor = factor

    # NoPE dimensions (beyond n_bands) stay at 0.0 to indicate no rotation
    for i in range(n_bands, total_half):
        freq_factors[i] = 0.0

    return freq_factors


def compute_yarn_rope_freqs(
    head_dim: int,
    n_rotated_dims: int,
    extension_factor: float,
) -> torch.Tensor:
    """Compute standard YaRN frequency factors (uniform scaling) for comparison.

    All rotated bands get the same 1/alpha scaling.
    NoPE dimensions get 0.0.

    Returns
    -------
    freq_factors : Tensor[float32], shape [head_dim // 2]
    """
    total_half = head_dim // 2
    n_bands = n_rotated_dims // 2
    freq_factors = torch.ones(total_half, dtype=torch.float32)

    if extension_factor <= 1.0:
        return freq_factors

    inv_alpha = 1.0 / extension_factor
    freq_factors[:n_bands] = inv_alpha

    # NoPE dims
    for i in range(n_bands, total_half):
        freq_factors[i] = 0.0

    return freq_factors


# ── High-level entry point ──────────────────────────────────────────

def apply_spectral_rope_extension(
    model: nn.Module,
    info: ModelInfo,
    cal_batches: list[torch.Tensor],
    device: str | torch.device,
    extension_factor: float = 2.0,
    *,
    n_cal_batches: int = 8,
    transition_width: float = 1.0,
) -> SpectralRoPEResult:
    """Calibrate spectral RoPE profile and compute extension freq_factors.

    This is the main entry point.  It:
    1. Runs spectral calibration to measure per-band energy
    2. Classifies bands as signal/transition/noise
    3. Computes per-band extension factors
    4. Returns the complete result with diagnostics

    Parameters
    ----------
    model : nn.Module
        Loaded model.
    info : ModelInfo
        Architecture info.
    cal_batches : list[Tensor]
        Calibration data.
    device : str
        Device.
    extension_factor : float
        Context length multiplier (e.g. 2.0 = double context).
    n_cal_batches : int
        Number of calibration batches.
    transition_width : float
        Sigmoid transition width between signal and noise bands.

    Returns
    -------
    SpectralRoPEResult
        Complete calibration result including per-layer profiles,
        band classifications, and computed freq_factors.
    """
    print(f"\n{'=' * 70}")
    print(f"SPECTRAL RoPE EXTENSION (factor={extension_factor}x)")
    print(f"{'=' * 70}")

    # Step 1: Calibrate
    profiles = calibrate_rope_spectrum(
        model, info, cal_batches, device,
        n_cal_batches=n_cal_batches,
    )

    # Step 2: Classify and compute freq_factors for each layer
    for l_idx, profile in profiles.items():
        _classify_bands(profile, transition_width=transition_width)
        compute_spectral_rope_freqs(profile, extension_factor,
                                    transition_width=transition_width)

    # Step 3: Aggregate stats
    swa_profiles = [p for p in profiles.values() if p.layer_type == "sliding_attention"]
    full_profiles = [p for p in profiles.values() if p.layer_type == "full_attention"]

    swa_mean_deff = (sum(p.d_eff for p in swa_profiles) / len(swa_profiles)) if swa_profiles else 0.0
    full_mean_deff = (sum(p.d_eff for p in full_profiles) / len(full_profiles)) if full_profiles else 0.0
    swa_sig = (sum(p.n_signal for p in swa_profiles) / len(swa_profiles)) if swa_profiles else 0.0
    full_sig = (sum(p.n_signal for p in full_profiles) / len(full_profiles)) if full_profiles else 0.0

    # Report
    print(f"\n  Summary:")
    if swa_profiles:
        swa_bands = swa_profiles[0].n_rope_bands
        print(f"    SWA layers: d_eff={swa_mean_deff:.1f}/{swa_bands} bands, "
              f"signal={swa_sig:.1f}, noise={swa_bands - swa_sig:.1f}")
    if full_profiles:
        full_bands = full_profiles[0].n_rope_bands
        print(f"    Full attn:  d_eff={full_mean_deff:.1f}/{full_bands} bands, "
              f"signal={full_sig:.1f}, noise={full_bands - full_sig:.1f}")
    print(f"    Extension factor: {extension_factor}x")
    print(f"    Strategy: extend {swa_sig:.0f}/{full_sig:.0f} signal bands, "
          f"freeze rest")

    return SpectralRoPEResult(
        layer_profiles=profiles,
        swa_mean_d_eff=round(swa_mean_deff, 2),
        full_mean_d_eff=round(full_mean_deff, 2),
        swa_signal_bands=round(swa_sig, 1),
        full_signal_bands=round(full_sig, 1),
        extension_factor=extension_factor,
    )


# ── Utility: build modified inv_freq for injection ──────────────────

def build_extended_inv_freq(
    profile: LayerRoPEProfile,
    extension_factor: float,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Build the modified inv_freq tensor for a layer.

    Computes the original inv_freq, then multiplies by the spectral
    freq_factors to produce the extended version.

    Returns
    -------
    inv_freq : Tensor[float32], shape [head_dim // 2]
        Extended inverse frequency tensor, ready for injection into
        the model's rotary embedding module.
    """
    hd = profile.head_dim
    base = profile.base_freq
    total_half = hd // 2

    # Original inv_freq (same formula as transformers)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    )

    # Get spectral scaling factors
    freq_factors = compute_spectral_rope_freqs(profile, extension_factor)

    # Apply: for rotated dims, multiply by factor
    # For NoPE dims (factor=0.0), set inv_freq to 0.0
    extended = inv_freq.clone()
    for i in range(total_half):
        if freq_factors[i] == 0.0:
            extended[i] = 0.0  # NoPE
        else:
            extended[i] = inv_freq[i] * freq_factors[i]

    return extended.to(device)
