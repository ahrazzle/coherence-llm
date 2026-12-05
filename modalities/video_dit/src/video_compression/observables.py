"""Lohe/coherence, frequency, and CLR-damage observables."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np


def _finite_array(value: np.ndarray, label: str, *, allow_complex: bool = False) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) and not allow_complex:
        raise ValueError(f"{label} must be real-valued")
    array = np.asarray(raw, dtype=np.complex128 if allow_complex else np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be non-empty and finite")
    return array


def vector_coherence(states: np.ndarray, *, axis: int = -2, eps: float = 1e-12) -> float:
    """Norm of the mean unit state, a vector Kuramoto/Lohe observable."""

    value = _finite_array(states, "states")
    norms = np.linalg.norm(value, axis=-1, keepdims=True)
    units = value / np.maximum(norms, eps)
    order = np.linalg.norm(np.mean(units, axis=axis), axis=-1)
    return float(np.mean(np.clip(order, 0.0, 1.0)))


def spectral_participation(states: np.ndarray, *, eps: float = 1e-12) -> float:
    """Effective directional rank from singular-value energy.

    The result lies in ``[1, min(samples, features)]``.  It is a bounded-sketch
    diagnostic only and never authorizes removal by itself.
    """

    value = _finite_array(states, "participation states")
    if value.ndim != 2 or min(value.shape) < 1:
        raise ValueError("participation states must have shape [samples, features]")
    norms = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norms <= eps):
        raise ValueError("participation states may not contain zero directions")
    singular_values = np.linalg.svd(value / norms, compute_uv=False)
    energy = np.square(singular_values)
    denominator = float(np.sum(np.square(energy)))
    if denominator <= eps:
        raise ValueError("participation spectrum is degenerate")
    result = float(np.square(np.sum(energy)) / denominator)
    return float(np.clip(result, 1.0, min(value.shape)))


def direction_autocorrelation(previous: np.ndarray, current: np.ndarray, *, eps: float = 1e-12) -> float:
    """Mean matched-row cosine across two denoising coordinates."""

    left = _finite_array(previous, "previous directions")
    right = _finite_array(current, "current directions")
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("direction states must share [samples, features] shape")
    left_norm = np.linalg.norm(left, axis=-1)
    right_norm = np.linalg.norm(right, axis=-1)
    if np.any(left_norm <= eps) or np.any(right_norm <= eps):
        raise ValueError("direction autocorrelation needs nonzero directions")
    cosine = np.sum(left * right, axis=-1) / (left_norm * right_norm)
    return float(np.mean(np.clip(cosine, -1.0, 1.0)))


def cross_layer_coupling(layer_states: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Absolute normalized Frobenius coupling for bounded layer sketches."""

    value = _finite_array(layer_states, "layer states")
    if value.ndim < 3 or value.shape[0] < 2:
        raise ValueError("layer states need [layers, ..., features] with at least two layers")
    flat = value.reshape(value.shape[0], -1)
    norms = np.linalg.norm(flat, axis=-1)
    if np.any(norms <= eps):
        raise ValueError("layer coupling needs nonzero sketches")
    normalized = flat / norms[:, None]
    coupling = np.abs(normalized @ normalized.T)
    coupling = np.clip(0.5 * (coupling + coupling.T), 0.0, 1.0)
    np.fill_diagonal(coupling, 1.0)
    coupling.setflags(write=False)
    return coupling


def coupling_fiedler_sensitivity(coupling: np.ndarray) -> np.ndarray:
    """Absolute Fiedler-value change after removing each coupling-graph node."""

    value = _finite_array(coupling, "coupling graph")
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] < 3:
        raise ValueError("coupling graph must be square with at least three nodes")
    if not np.allclose(value, value.T, rtol=0.0, atol=1e-12) or np.any(value < 0.0):
        raise ValueError("coupling graph must be symmetric and non-negative")
    adjacency = np.array(value, copy=True)
    np.fill_diagonal(adjacency, 0.0)

    def fiedler(matrix: np.ndarray) -> float:
        degree = matrix.sum(axis=1)
        if np.any(degree <= 0.0):
            return 0.0
        inverse_sqrt = np.diag(1.0 / np.sqrt(degree))
        laplacian = np.eye(len(matrix)) - inverse_sqrt @ matrix @ inverse_sqrt
        eigenvalues = np.linalg.eigvalsh(0.5 * (laplacian + laplacian.T))
        return float(max(eigenvalues[1], 0.0))

    baseline = fiedler(adjacency)
    sensitivity = np.asarray(
        [
            abs(baseline - fiedler(np.delete(np.delete(adjacency, index, axis=0), index, axis=1)))
            for index in range(len(adjacency))
        ],
        dtype=np.float64,
    )
    sensitivity.setflags(write=False)
    return sensitivity


def lohe_matrix_order(operators: np.ndarray, *, manifold_tolerance: float = 1e-6) -> float:
    """Frobenius order parameter for unitary/orthogonal Lohe states."""

    value = _finite_array(operators, "operators", allow_complex=True)
    if value.ndim != 3 or value.shape[1] != value.shape[2]:
        raise ValueError("operators must have shape [population, d, d]")
    if not math.isfinite(manifold_tolerance) or not 0.0 < manifold_tolerance <= 1e-3:
        raise ValueError("manifold tolerance is malformed")
    dimension = value.shape[-1]
    identity = np.eye(dimension, dtype=np.complex128)
    defects = value.conj().transpose(0, 2, 1) @ value - identity[None, :, :]
    if np.max(np.linalg.norm(defects, axis=(1, 2))) > manifold_tolerance:
        raise ValueError("Lohe operators must lie on the unitary/orthogonal manifold")
    order = np.linalg.norm(value.mean(axis=0), ord="fro") / math.sqrt(dimension)
    if order > 1.0 + manifold_tolerance:
        raise ValueError("Lohe order exceeded the unitary bound")
    return float(min(order, 1.0))


def spatiotemporal_frequency_energy(states: np.ndarray) -> Mapping[str, float]:
    """Energy fractions over explicit temporal and spatial Fourier bands.

    ``states`` has shape ``[frames, height, width, channels]``.  Band edges are
    normalized Nyquist radii and are preregistered, not fitted on held-out data.
    """

    value = _finite_array(states, "states")
    if value.ndim != 4:
        raise ValueError("states must have shape [frames, height, width, channels]")
    spectrum = np.fft.fftn(value, axes=(0, 1, 2))
    energy = np.sum(np.abs(spectrum) ** 2, axis=-1)
    total = float(energy.sum())
    if total <= 0:
        raise ValueError("frequency energy is zero")
    temporal = np.abs(np.fft.fftfreq(value.shape[0])) / 0.5
    fy = np.fft.fftfreq(value.shape[1]) / 0.5
    fx = np.fft.fftfreq(value.shape[2]) / 0.5
    spatial = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(2.0)

    def fraction(mask: np.ndarray) -> float:
        return float(energy[mask].sum() / total)

    temporal_grid = np.broadcast_to(temporal[:, None, None], energy.shape)
    spatial_grid = np.broadcast_to(spatial[None, :, :], energy.shape)
    return {
        "temporal_static": fraction(temporal_grid == 0.0),
        "temporal_slow": fraction((temporal_grid > 0.0) & (temporal_grid <= 1.0 / 3.0)),
        "temporal_fast": fraction(temporal_grid > 1.0 / 3.0),
        "spatial_low": fraction(spatial_grid <= 1.0 / 3.0),
        "spatial_mid": fraction((spatial_grid > 1.0 / 3.0) & (spatial_grid <= 2.0 / 3.0)),
        "spatial_high": fraction(spatial_grid > 2.0 / 3.0),
    }


@dataclass(frozen=True)
class CLRDamage:
    residual_alignment: float
    relative_delta_norm: float
    coherence_before: float
    coherence_after: float
    coherence_drop: float
    covariance_spectral_shift: float


def clr_damage(before: np.ndarray, after: np.ndarray) -> CLRDamage:
    """Local autopsy of a compression perturbation on matched activations."""

    reference = _finite_array(before, "before")
    candidate = _finite_array(after, "after")
    if reference.shape != candidate.shape or reference.ndim < 2:
        raise ValueError("before and after must share a rank>=2 shape")
    flat_before = reference.reshape(-1, reference.shape[-1])
    flat_after = candidate.reshape(-1, candidate.shape[-1])
    delta = flat_after - flat_before
    numerator = float(np.sum(delta * flat_before))
    denominator = float(np.linalg.norm(delta) * np.linalg.norm(flat_before))
    alignment = numerator / max(denominator, 1e-12)
    relative = float(np.linalg.norm(delta) / max(np.linalg.norm(flat_before), 1e-12))
    coherence_before = vector_coherence(flat_before)
    coherence_after = vector_coherence(flat_after)
    centered_before = flat_before - flat_before.mean(axis=0, keepdims=True)
    centered_after = flat_after - flat_after.mean(axis=0, keepdims=True)
    denominator_rows = max(flat_before.shape[0] - 1, 1)
    cov_before = centered_before.T @ centered_before / denominator_rows
    cov_after = centered_after.T @ centered_after / denominator_rows
    spectral_shift = float(
        np.linalg.norm(cov_after - cov_before, ord="fro")
        / max(np.linalg.norm(cov_before, ord="fro"), 1e-12)
    )
    return CLRDamage(
        residual_alignment=float(alignment),
        relative_delta_norm=relative,
        coherence_before=coherence_before,
        coherence_after=coherence_after,
        coherence_drop=coherence_before - coherence_after,
        covariance_spectral_shift=spectral_shift,
    )
