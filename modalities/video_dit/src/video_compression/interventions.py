"""Timestep-conditioned causal interventions and anatomy authorization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
from typing import Any, Iterable, Sequence

import numpy as np

from .adapters.base import HookSite, ProcessorSite
from .cases import GenerationCase
from .custody import canonical_sha256, require_sha256
from .contracts import (
    ConditioningBranch,
    ModuleKind,
    NoiseCoordinate,
    SpatialFrequencyBand,
    Stage,
    TemporalFrequencyBand,
    TraceContext,
)


class InterventionKind(str, Enum):
    ZERO = "zero"
    MEAN_REPLACE = "mean_replace"
    PHASE_SCRAMBLE = "phase_scramble"
    AMPLITUDE_CONTROL = "amplitude_control"
    MATCHED_RANDOM = "matched_random"


class InterventionUnit(str, Enum):
    HEAD = "head"
    MODULE = "module"
    TOKEN = "token"
    FREQUENCY = "frequency"


@dataclass(frozen=True)
class InterventionSelector:
    progress_start: float = 0.0
    progress_stop: float = 1.0
    sigma_min: float | None = None
    sigma_max: float | None = None
    log_snr_min: float | None = None
    log_snr_max: float | None = None
    stages: frozenset[Stage] = frozenset(Stage)
    layers: frozenset[int] | None = None
    branches: frozenset[ConditioningBranch] = frozenset(ConditioningBranch)
    spatial_bands: frozenset[SpatialFrequencyBand] = frozenset(SpatialFrequencyBand)
    temporal_bands: frozenset[TemporalFrequencyBand] = frozenset(TemporalFrequencyBand)
    module_kinds: frozenset[ModuleKind] = frozenset(ModuleKind)

    def __post_init__(self) -> None:
        if not 0.0 <= self.progress_start < self.progress_stop <= 1.0:
            raise ValueError("selector step interval must lie in [0, 1]")
        if not all(
            (
                self.stages,
                self.branches,
                self.spatial_bands,
                self.temporal_bands,
                self.module_kinds,
            )
        ):
            raise ValueError("selector axes must not be empty")
        if self.layers is not None and any(type(item) is not int or item < 0 for item in self.layers):
            raise ValueError("selector layers must be non-negative integers")
        for lower_name, upper_name in (
            ("sigma_min", "sigma_max"),
            ("log_snr_min", "log_snr_max"),
        ):
            lower = getattr(self, lower_name)
            upper = getattr(self, upper_name)
            if any(value is not None and not math.isfinite(float(value)) for value in (lower, upper)):
                raise ValueError("selector noise bounds must be finite when present")
            if lower is not None and upper is not None and not float(lower) < float(upper):
                raise ValueError("selector noise lower bound must be below its upper bound")

    def matches(self, context: TraceContext, module_kind: ModuleKind) -> bool:
        sigma_ok = (
            self.sigma_min is None
            or (context.noise.sigma is not None and context.noise.sigma >= self.sigma_min)
        ) and (
            self.sigma_max is None
            or (context.noise.sigma is not None and context.noise.sigma < self.sigma_max)
        )
        log_snr_ok = (
            self.log_snr_min is None
            or (context.noise.log_snr is not None and context.noise.log_snr >= self.log_snr_min)
        ) and (
            self.log_snr_max is None
            or (context.noise.log_snr is not None and context.noise.log_snr < self.log_snr_max)
        )
        return (
            self.progress_start <= context.noise.progress < self.progress_stop
            and sigma_ok
            and log_snr_ok
            and context.stage in self.stages
            and (self.layers is None or context.layer_index in self.layers)
            and context.branch in self.branches
            and context.spatial_band in self.spatial_bands
            and context.temporal_band in self.temporal_bands
            and module_kind in self.module_kinds
        )


def apply_head_intervention(
    activation: np.ndarray,
    *,
    num_heads: int,
    head_indices: Iterable[int],
    kind: InterventionKind,
    seed: int = 0,
) -> np.ndarray:
    """Apply a causal head operation to a flattened-head activation.

    The final dimension must be ``num_heads * head_dim``.  Phase scrambling is
    an equal-L2-norm orthogonal rotation inside each selected head.  The
    amplitude control is a sign-preserving scalar rescale matched to the mean
    absolute rotation displacement, providing a hostile non-phase control.
    """

    value = np.asarray(activation)
    if (
        value.ndim < 1
        or num_heads <= 0
        or value.shape[-1] % num_heads
        or not np.all(np.isfinite(value))
    ):
        raise ValueError("activation final dimension must divide into num_heads")
    indices = tuple(sorted(set(int(index) for index in head_indices)))
    if not indices or indices[0] < 0 or indices[-1] >= num_heads:
        raise ValueError("head_indices must be a non-empty in-range set")
    result = np.array(value, copy=True)
    head_dim = value.shape[-1] // num_heads
    heads = result.reshape(*result.shape[:-1], num_heads, head_dim)

    if kind is InterventionKind.MATCHED_RANDOM:
        controls = [index for index in range(num_heads) if index not in indices]
        if len(controls) < len(indices):
            raise ValueError("matched-random head control needs enough non-target heads")
        rng = np.random.default_rng(int(seed))
        random_indices = tuple(sorted(int(index) for index in rng.choice(controls, len(indices), replace=False)))
        heads[..., random_indices, :] = 0
    elif kind is InterventionKind.ZERO:
        heads[..., indices, :] = 0
    elif kind is InterventionKind.MEAN_REPLACE:
        controls = [index for index in range(num_heads) if index not in indices]
        if not controls:
            raise ValueError("mean replacement needs at least one control head")
        replacement = heads[..., controls, :].mean(axis=-2, keepdims=True)
        heads[..., indices, :] = replacement
    elif kind in (InterventionKind.PHASE_SCRAMBLE, InterventionKind.AMPLITUDE_CONTROL):
        rng = np.random.default_rng(int(seed))
        for index in indices:
            original = np.array(heads[..., index, :], copy=True)
            matrix = rng.normal(size=(head_dim, head_dim))
            q, r = np.linalg.qr(matrix)
            q *= np.sign(np.diag(r) + 1e-12)
            rotated = original @ q
            if kind is InterventionKind.PHASE_SCRAMBLE:
                heads[..., index, :] = rotated
            else:
                displacement = np.linalg.norm(rotated - original, axis=-1, keepdims=True)
                base = np.linalg.norm(original, axis=-1, keepdims=True)
                scale = 1.0 + displacement / np.maximum(base, 1e-12)
                heads[..., index, :] = original * scale
    else:  # pragma: no cover - Enum guards this for normal callers.
        raise ValueError(f"unsupported intervention: {kind}")
    return result


def _orthogonal_rotation(feature_dim: int, seed: int) -> np.ndarray:
    if feature_dim <= 0:
        raise ValueError("feature dimension must be positive")
    rng = np.random.default_rng(int(seed))
    matrix = rng.normal(size=(feature_dim, feature_dim))
    q, r = np.linalg.qr(matrix)
    q *= np.sign(np.diag(r) + 1e-12)
    return q


def apply_module_intervention(
    activation: np.ndarray,
    *,
    kind: InterventionKind,
    seed: int = 0,
) -> np.ndarray:
    """Intervene on a complete module output without mutating the input."""

    value = np.asarray(activation)
    if value.ndim < 1 or value.shape[-1] <= 0 or not np.all(np.isfinite(value)):
        raise ValueError("module activation must be finite with a feature axis")
    result = np.array(value, copy=True)
    if kind is InterventionKind.ZERO:
        result[...] = 0
    elif kind is InterventionKind.MEAN_REPLACE:
        axes = tuple(range(max(result.ndim - 1, 1)))
        result[...] = np.mean(result, axis=axes, keepdims=True)
    elif kind in (InterventionKind.PHASE_SCRAMBLE, InterventionKind.AMPLITUDE_CONTROL):
        rotated = result @ _orthogonal_rotation(result.shape[-1], seed)
        if kind is InterventionKind.PHASE_SCRAMBLE:
            result[...] = rotated
        else:
            displacement = np.linalg.norm(rotated - result, axis=-1, keepdims=True)
            base = np.linalg.norm(result, axis=-1, keepdims=True)
            result[...] = result * (1.0 + displacement / np.maximum(base, 1e-12))
    elif kind is InterventionKind.MATCHED_RANDOM:
        raise ValueError("matched-random module control requires a distinct matched control site")
    else:  # pragma: no cover
        raise ValueError(f"unsupported intervention: {kind}")
    return result


def apply_token_intervention(
    activation: np.ndarray,
    *,
    token_indices: Iterable[int],
    kind: InterventionKind,
    token_axis: int = -2,
    seed: int = 0,
) -> np.ndarray:
    """Intervene on exact token rows while preserving every unselected row."""

    value = np.asarray(activation)
    if value.ndim < 2 or not np.all(np.isfinite(value)):
        raise ValueError("token activation must be finite with token and feature axes")
    axis = token_axis % value.ndim
    if axis == value.ndim - 1:
        raise ValueError("token axis may not be the feature axis")
    indices = tuple(sorted(set(int(index) for index in token_indices)))
    token_count = value.shape[axis]
    if not indices or indices[0] < 0 or indices[-1] >= token_count:
        raise ValueError("token_indices must be a non-empty in-range set")
    result = np.array(value, copy=True)
    rows = np.moveaxis(result, axis, -2)
    selected = indices
    if kind is InterventionKind.MATCHED_RANDOM:
        controls = [index for index in range(token_count) if index not in indices]
        if len(controls) < len(indices):
            raise ValueError("matched-random token control needs enough non-target tokens")
        rng = np.random.default_rng(int(seed))
        selected = tuple(sorted(int(index) for index in rng.choice(controls, len(indices), replace=False)))
        rows[..., selected, :] = 0
    elif kind is InterventionKind.ZERO:
        rows[..., selected, :] = 0
    elif kind is InterventionKind.MEAN_REPLACE:
        controls = [index for index in range(token_count) if index not in indices]
        if not controls:
            raise ValueError("token mean replacement needs at least one control token")
        rows[..., selected, :] = rows[..., controls, :].mean(axis=-2, keepdims=True)
    elif kind in (InterventionKind.PHASE_SCRAMBLE, InterventionKind.AMPLITUDE_CONTROL):
        original = np.array(rows[..., selected, :], copy=True)
        rotated = original @ _orthogonal_rotation(rows.shape[-1], seed)
        if kind is InterventionKind.PHASE_SCRAMBLE:
            rows[..., selected, :] = rotated
        else:
            displacement = np.linalg.norm(rotated - original, axis=-1, keepdims=True)
            base = np.linalg.norm(original, axis=-1, keepdims=True)
            rows[..., selected, :] = original * (
                1.0 + displacement / np.maximum(base, 1e-12)
            )
    else:  # pragma: no cover
        raise ValueError(f"unsupported intervention: {kind}")
    return result


def frequency_band_mask(
    shape: tuple[int, int, int],
    *,
    spatial_band: SpatialFrequencyBand,
    temporal_band: TemporalFrequencyBand,
) -> np.ndarray:
    """Return the exact Hermitian-symmetric Fourier-cell mask for one band."""

    if (
        len(shape) != 3
        or any(type(size) is not int or size <= 0 for size in shape)
    ):
        raise ValueError("frequency grid must be a positive [frames, height, width] tuple")
    frames, height, width = shape
    temporal = np.abs(np.fft.fftfreq(frames)) / 0.5
    fy = np.fft.fftfreq(height) / 0.5
    fx = np.fft.fftfreq(width) / 0.5
    spatial = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(2.0)

    temporal_masks = {
        TemporalFrequencyBand.ALL: np.ones(frames, dtype=bool),
        TemporalFrequencyBand.STATIC: temporal == 0.0,
        TemporalFrequencyBand.SLOW: (temporal > 0.0) & (temporal <= 1.0 / 3.0),
        TemporalFrequencyBand.FAST: temporal > 1.0 / 3.0,
    }
    spatial_masks = {
        SpatialFrequencyBand.ALL: np.ones((height, width), dtype=bool),
        SpatialFrequencyBand.LOW: spatial <= 1.0 / 3.0,
        SpatialFrequencyBand.MID: (spatial > 1.0 / 3.0) & (spatial <= 2.0 / 3.0),
        SpatialFrequencyBand.HIGH: spatial > 2.0 / 3.0,
    }
    mask = temporal_masks[temporal_band][:, None, None] & spatial_masks[spatial_band][None]
    if not mask.any():
        raise ValueError("selected frequency band is empty on this token grid")
    return mask


def frequency_mask_sha256(mask: np.ndarray) -> str:
    value = np.asarray(mask)
    if value.ndim != 3 or value.dtype != np.bool_ or not value.any():
        raise ValueError("frequency control mask must be a non-empty rank-three boolean array")
    return canonical_sha256(
        {
            "shape": tuple(int(size) for size in value.shape),
            "true_flat_indices": tuple(int(index) for index in np.flatnonzero(value)),
        }
    )


def _is_hermitian_frequency_mask(mask: np.ndarray) -> bool:
    indices = tuple((-np.arange(size)) % size for size in mask.shape)
    return bool(np.array_equal(mask, mask[np.ix_(*indices)]))


def _randomized_hermitian_phase(
    grid_shape: tuple[int, int, int], feature_dim: int, seed: int
) -> np.ndarray:
    """Draw seeded phases whose conjugate cells are exact complex conjugates."""

    rng = np.random.default_rng(seed)
    phase = np.ones((*grid_shape, feature_dim), dtype=np.complex128)
    for coordinate in np.ndindex(grid_shape):
        conjugate = tuple(
            (-index) % size for index, size in zip(coordinate, grid_shape, strict=True)
        )
        if coordinate > conjugate:
            continue
        if coordinate == conjugate:
            signs = rng.choice(np.asarray((-1.0, 1.0)), size=feature_dim)
            phase[coordinate] = signs.astype(np.complex128)
            continue
        angles = rng.uniform(-np.pi, np.pi, size=feature_dim)
        draw = np.exp(1j * angles)
        phase[coordinate] = draw
        phase[conjugate] = np.conjugate(draw)
    return phase


def apply_frequency_band_intervention(
    activation: np.ndarray,
    *,
    spatial_band: SpatialFrequencyBand,
    temporal_band: TemporalFrequencyBand,
    kind: InterventionKind,
    seed: int = 0,
    matched_control_mask: np.ndarray | None = None,
    matched_control_mask_sha256: str | None = None,
) -> np.ndarray:
    """Mutate an actual ``[F,H,W,D]`` tensor only inside one Fourier band.

    The phase arm applies seeded randomized Hermitian phase scrambling and
    preserves every selected coefficient's energy.  Its amplitude control
    uses the identical phase draw but converts that displacement into a real
    scalar amplitude change.  A matched-random arm must supply a disjoint,
    Hermitian-symmetric, equal-cardinality mask and its canonical receipt.
    """

    value = np.asarray(activation, dtype=np.float64)
    if value.ndim != 4 or value.size == 0 or not np.all(np.isfinite(value)):
        raise ValueError("frequency intervention requires finite [F, H, W, D]")
    if type(seed) is not int or seed < 0:
        raise ValueError("frequency intervention seed must be a non-negative integer")
    target_mask = frequency_band_mask(
        tuple(int(size) for size in value.shape[:3]),
        spatial_band=spatial_band,
        temporal_band=temporal_band,
    )
    selected_mask = target_mask
    if kind is InterventionKind.MATCHED_RANDOM:
        if matched_control_mask is None or matched_control_mask_sha256 is None:
            raise ValueError("matched-random frequency arm needs a sealed control mask")
        control = np.asarray(matched_control_mask)
        if control.shape != target_mask.shape or control.dtype != np.bool_:
            raise ValueError("matched frequency mask shape/dtype drifted")
        if frequency_mask_sha256(control) != require_sha256(
            matched_control_mask_sha256, "matched frequency mask"
        ):
            raise ValueError("matched frequency mask receipt crossed")
        if (
            np.any(control & target_mask)
            or int(control.sum()) != int(target_mask.sum())
            or not _is_hermitian_frequency_mask(control)
        ):
            raise ValueError(
                "matched frequency mask must be disjoint, Hermitian, and equal-cardinality"
            )
        selected_mask = control
    elif matched_control_mask is not None or matched_control_mask_sha256 is not None:
        raise ValueError("control mask is legal only for the matched-random arm")

    spectrum = np.fft.fftn(value, axes=(0, 1, 2))
    original = np.array(spectrum[selected_mask], copy=True)
    if kind in (InterventionKind.PHASE_SCRAMBLE, InterventionKind.AMPLITUDE_CONTROL):
        if float(np.linalg.norm(original)) <= 1e-12:
            raise ValueError("selected frequency band has no energy to intervene on")
        phase = _randomized_hermitian_phase(
            tuple(int(size) for size in value.shape[:3]), value.shape[-1], seed
        )
        phased = original * phase[selected_mask]
        if np.allclose(phased, original, rtol=0.0, atol=1e-14):
            phased = -original
        if kind is InterventionKind.PHASE_SCRAMBLE:
            spectrum[selected_mask] = phased
        else:
            displacement = float(np.linalg.norm(phased - original))
            spectrum[selected_mask] = original * (
                1.0 + displacement / float(np.linalg.norm(original))
            )
    elif kind is InterventionKind.ZERO or kind is InterventionKind.MATCHED_RANDOM:
        spectrum[selected_mask] = 0.0
    elif kind is InterventionKind.MEAN_REPLACE:
        spectrum[selected_mask] = original.mean(axis=-1, keepdims=True)
    else:  # pragma: no cover
        raise ValueError(f"unsupported frequency intervention: {kind}")

    result = np.fft.ifftn(spectrum, axes=(0, 1, 2))
    imaginary = float(np.max(np.abs(result.imag)))
    scale = max(float(np.max(np.abs(result.real))), 1.0)
    if imaginary > 1e-10 * scale:
        raise ValueError("frequency intervention violated real-signal Hermitian symmetry")
    return np.asarray(result.real, dtype=np.float64)


def _sealed_frequency_control_mask(
    grid_shape: tuple[int, int, int],
    flat_indices: tuple[int, ...],
    receipt_sha256: str,
) -> np.ndarray:
    size = math.prod(grid_shape)
    if (
        not flat_indices
        or any(type(index) is not int or not 0 <= index < size for index in flat_indices)
        or tuple(sorted(set(flat_indices))) != flat_indices
    ):
        raise ValueError(
            "frequency control indices must be non-empty, sorted, unique, and in range"
        )
    mask = np.zeros(grid_shape, dtype=bool)
    mask.reshape(-1)[list(flat_indices)] = True
    if frequency_mask_sha256(mask) != require_sha256(
        receipt_sha256, "matched frequency mask"
    ):
        raise ValueError("matched frequency mask receipt crossed")
    return mask


def apply_flattened_video_frequency_intervention(
    activation: np.ndarray,
    *,
    video_token_start: int,
    grid_shape: tuple[int, int, int],
    spatial_band: SpatialFrequencyBand,
    temporal_band: TemporalFrequencyBand,
    kind: InterventionKind,
    seed: int = 0,
    matched_control_flat_indices: tuple[int, ...] = (),
    matched_control_mask_sha256: str | None = None,
) -> np.ndarray:
    """Intervene on an exact Motif video slice inside ``[B, tokens, D]``.

    ``grid_shape`` is the frozen ``(frames, height, width)`` token lattice;
    its product fixes the video slice stop.  Prefix and suffix conditioning
    tokens are copied byte-for-byte and never enter the Fourier transform.
    """

    value = np.asarray(activation)
    if (
        value.ndim != 3
        or value.shape[0] <= 0
        or value.shape[-1] <= 0
        or not np.issubdtype(value.dtype, np.floating)
        or not np.all(np.isfinite(value))
    ):
        raise ValueError("flattened frequency intervention requires finite [B, tokens, D]")
    if (
        type(video_token_start) is not int
        or video_token_start < 0
        or len(grid_shape) != 3
        or any(type(size) is not int or size <= 0 for size in grid_shape)
    ):
        raise ValueError("video slice start/grid shape is malformed")
    video_token_stop = video_token_start + math.prod(grid_shape)
    if video_token_stop > value.shape[1]:
        raise ValueError("video token slice exceeds the flattened token boundary")

    control_mask = None
    if kind is InterventionKind.MATCHED_RANDOM:
        if matched_control_mask_sha256 is None:
            raise ValueError("matched-random frequency arm needs a sealed control mask")
        control_mask = _sealed_frequency_control_mask(
            grid_shape, matched_control_flat_indices, matched_control_mask_sha256
        )
    elif matched_control_flat_indices or matched_control_mask_sha256 is not None:
        raise ValueError("control mask is legal only for the matched-random arm")

    result = np.array(value, copy=True)
    video = value[:, video_token_start:video_token_stop, :].reshape(
        value.shape[0], *grid_shape, value.shape[-1]
    )
    changed = np.empty_like(video)
    for batch_index in range(value.shape[0]):
        changed[batch_index] = apply_frequency_band_intervention(
            video[batch_index],
            spatial_band=spatial_band,
            temporal_band=temporal_band,
            kind=kind,
            seed=seed,
            matched_control_mask=control_mask,
            matched_control_mask_sha256=matched_control_mask_sha256,
        )
    result[:, video_token_start:video_token_stop, :] = changed.reshape(
        value.shape[0], math.prod(grid_shape), value.shape[-1]
    )
    return result


@dataclass(frozen=True)
class InterventionPlan:
    target_site_name: str
    selector: InterventionSelector
    kind: InterventionKind
    unit: InterventionUnit
    seed: int
    head_indices: tuple[int, ...] = ()
    token_indices: tuple[int, ...] = ()
    token_axis: int = -2
    matched_control_site_name: str | None = None
    video_token_start: int | None = None
    frequency_grid_shape: tuple[int, int, int] | None = None
    frequency_spatial_band: SpatialFrequencyBand | None = None
    frequency_temporal_band: TemporalFrequencyBand | None = None
    matched_control_flat_indices: tuple[int, ...] = ()
    matched_control_mask_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.target_site_name or type(self.seed) is not int or self.seed < 0:
            raise ValueError("intervention plan address/seed is malformed")
        if self.unit is InterventionUnit.HEAD and not self.head_indices:
            raise ValueError("head plan needs exact head indices")
        if self.unit is InterventionUnit.TOKEN and not self.token_indices:
            raise ValueError("token plan needs exact token indices")
        frequency_fields = (
            self.video_token_start,
            self.frequency_grid_shape,
            self.frequency_spatial_band,
            self.frequency_temporal_band,
        )
        if self.unit is InterventionUnit.FREQUENCY:
            if any(field is None for field in frequency_fields):
                raise ValueError("frequency plan needs an exact video slice and frequency bands")
            assert self.frequency_grid_shape is not None
            assert self.frequency_spatial_band is not None
            assert self.frequency_temporal_band is not None
            if (
                type(self.video_token_start) is not int
                or self.video_token_start < 0
                or len(self.frequency_grid_shape) != 3
                or any(
                    type(size) is not int or size <= 0 for size in self.frequency_grid_shape
                )
            ):
                raise ValueError("frequency plan video slice is malformed")
            if self.selector.spatial_bands != frozenset({self.frequency_spatial_band}):
                raise ValueError("frequency plan needs one exact spatial selector band")
            if self.selector.temporal_bands != frozenset({self.frequency_temporal_band}):
                raise ValueError("frequency plan needs one exact temporal selector band")
            if self.head_indices or self.token_indices:
                raise ValueError("frequency plan cannot carry head/token addresses")
            if self.kind is InterventionKind.MATCHED_RANDOM:
                if self.matched_control_mask_sha256 is None:
                    raise ValueError("matched-random frequency plan needs a sealed control mask")
                control = _sealed_frequency_control_mask(
                    self.frequency_grid_shape,
                    self.matched_control_flat_indices,
                    self.matched_control_mask_sha256,
                )
                target = frequency_band_mask(
                    self.frequency_grid_shape,
                    spatial_band=self.frequency_spatial_band,
                    temporal_band=self.frequency_temporal_band,
                )
                if (
                    np.any(control & target)
                    or int(control.sum()) != int(target.sum())
                    or not _is_hermitian_frequency_mask(control)
                ):
                    raise ValueError(
                        "matched frequency mask must be disjoint, Hermitian, and equal-cardinality"
                    )
            elif self.matched_control_flat_indices or self.matched_control_mask_sha256 is not None:
                raise ValueError("control mask is legal only for the matched-random arm")
        elif any(field is not None for field in frequency_fields) or (
            self.matched_control_flat_indices or self.matched_control_mask_sha256 is not None
        ):
            raise ValueError("frequency fields are legal only for frequency plans")
        if self.kind is InterventionKind.MATCHED_RANDOM and self.unit is InterventionUnit.MODULE:
            if not self.matched_control_site_name or self.matched_control_site_name == self.target_site_name:
                raise ValueError("matched-random module plan needs a distinct control site")
        elif self.matched_control_site_name is not None:
            raise ValueError("control site is legal only for matched-random module plans")

    @property
    def execution_site_name(self) -> str:
        return self.matched_control_site_name or self.target_site_name

    @property
    def receipt_sha256(self) -> str:
        """Canonical receipt for the exact executable intervention law."""

        return canonical_sha256(_intervention_plan_payload(self))


def _enum_set_payload(values: Iterable[Enum]) -> tuple[str, ...]:
    return tuple(sorted(str(value.value) for value in values))


def _selector_payload(selector: InterventionSelector) -> dict[str, object]:
    return {
        "branches": _enum_set_payload(selector.branches),
        "layers": None if selector.layers is None else tuple(sorted(selector.layers)),
        "log_snr_max": selector.log_snr_max,
        "log_snr_min": selector.log_snr_min,
        "module_kinds": _enum_set_payload(selector.module_kinds),
        "progress_start": selector.progress_start,
        "progress_stop": selector.progress_stop,
        "sigma_max": selector.sigma_max,
        "sigma_min": selector.sigma_min,
        "spatial_bands": _enum_set_payload(selector.spatial_bands),
        "stages": _enum_set_payload(selector.stages),
        "temporal_bands": _enum_set_payload(selector.temporal_bands),
    }


def _intervention_plan_payload(plan: InterventionPlan) -> dict[str, object]:
    return {
        "frequency_grid_shape": plan.frequency_grid_shape,
        "frequency_spatial_band": (
            None if plan.frequency_spatial_band is None else plan.frequency_spatial_band.value
        ),
        "frequency_temporal_band": (
            None if plan.frequency_temporal_band is None else plan.frequency_temporal_band.value
        ),
        "head_indices": plan.head_indices,
        "kind": plan.kind.value,
        "matched_control_flat_indices": plan.matched_control_flat_indices,
        "matched_control_mask_sha256": plan.matched_control_mask_sha256,
        "matched_control_site_name": plan.matched_control_site_name,
        "seed": plan.seed,
        "selector": _selector_payload(plan.selector),
        "target_site_name": plan.target_site_name,
        "token_axis": plan.token_axis,
        "token_indices": plan.token_indices,
        "unit": plan.unit.value,
        "video_token_start": plan.video_token_start,
    }


def _site_id(site: HookSite | ProcessorSite) -> str:
    return site.site_id if isinstance(site, HookSite) else site.name


def _site_payload(site: HookSite | ProcessorSite) -> dict[str, object]:
    if isinstance(site, HookSite):
        return {
            "capture": site.capture,
            "head_count": site.head_count,
            "layer_index": site.layer_index,
            "module_kind": site.module_kind.value,
            "name": site.name,
            "record_name": site.record_name,
            "site_id": site.site_id,
            "stage": site.stage.value,
            "tensor_role": site.tensor_role,
            "tuple_index": site.tuple_index,
            "type": "hook",
        }
    if isinstance(site, ProcessorSite):
        return {
            "head_count": site.head_count,
            "layer_index": site.layer_index,
            "module_kind": site.module_kind.value,
            "module_name": site.module_name,
            "name": site.name,
            "stage": site.stage.value,
            "tensor_role": site.tensor_role,
            "type": "processor",
        }
    raise TypeError("causal execution needs an exact hook or processor site")


def _denoising_context_payload(context: object) -> dict[str, object]:
    # Local import avoids the hooks -> interventions import cycle while still
    # requiring the exact factory-only runtime type at the custody boundary.
    from .hooks import DenoisingContext

    if not isinstance(context, DenoisingContext):
        raise TypeError("causal execution needs a sealed DenoisingContext")
    context.assert_integrity()
    return {
        "branch": context.branch.value,
        "case_id": context.case_id,
        "flow_time": context.flow_time,
        "log_snr": context.log_snr,
        "num_steps": context.num_steps,
        "progress": context.progress,
        "scheduler_timestep": context.scheduler_timestep,
        "settings_sha256": context.trajectory.generation_settings.digest,
        "sigma": context.sigma,
        "spatial_band": context.spatial_band.value,
        "step_index": context.step_index,
        "temporal_band": context.temporal_band.value,
        "trajectory_sha256": context.trajectory.receipt_sha256,
    }


def _trace_from_execution(context: object, site: HookSite | ProcessorSite) -> TraceContext:
    values = _denoising_context_payload(context)
    return TraceContext(
        case_id=str(values["case_id"]),
        noise=NoiseCoordinate(
            step_index=int(values["step_index"]),
            num_steps=int(values["num_steps"]),
            scheduler_timestep=float(values["scheduler_timestep"]),
            progress=float(values["progress"]),
            sigma=values["sigma"],
            log_snr=values["log_snr"],
            flow_time=values["flow_time"],
        ),
        stage=site.stage,
        layer_index=site.layer_index,
        branch=context.branch,  # type: ignore[attr-defined]
        spatial_band=context.spatial_band,  # type: ignore[attr-defined]
        temporal_band=context.temporal_band,  # type: ignore[attr-defined]
    )


def _require_exact_selector(
    context: object, site: HookSite | ProcessorSite, plan: InterventionPlan
) -> None:
    trace = _trace_from_execution(context, site)
    selector = plan.selector
    exact = (
        selector.stages == frozenset({site.stage})
        and selector.layers == frozenset({site.layer_index})
        and selector.branches == frozenset({trace.branch})
        and selector.spatial_bands == frozenset({trace.spatial_band})
        and selector.temporal_bands == frozenset({trace.temporal_band})
        and selector.module_kinds == frozenset({site.module_kind})
    )
    if not exact or not selector.matches(trace, site.module_kind):
        raise ValueError("causal execution selector is not an exact address for its context/site")
    if plan.execution_site_name != _site_id(site):
        raise ValueError("causal intervention plan crossed its execution site")
    if plan.unit is InterventionUnit.HEAD and site.head_count is None:
        raise ValueError("head causal execution reached a non-head site")
    if plan.unit is InterventionUnit.FREQUENCY:
        if isinstance(site, ProcessorSite):
            raise ValueError("frequency intervention requires a flattened video hook site")
    elif (
        trace.spatial_band is not SpatialFrequencyBand.ALL
        or trace.temporal_band is not TemporalFrequencyBand.ALL
    ):
        raise ValueError("frequency-addressed evidence must execute the frequency bridge")


@dataclass(frozen=True, init=False)
class CausalCell:
    """Exact scheduler/site coordinate derived from a sealed execution spec."""

    site_id: str
    step_index: int
    num_steps: int
    scheduler_timestep: float
    progress: float
    sigma: float | None
    log_snr: float | None
    flow_time: float | None
    branch: ConditioningBranch
    stage: Stage
    layer_index: int
    spatial_band: SpatialFrequencyBand
    temporal_band: TemporalFrequencyBand
    module_kind: ModuleKind
    settings_sha256: str
    scheduler_trajectory_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CausalCell must come from preregister_causal_execution")

    @classmethod
    def _create(cls, **fields: object) -> "CausalCell":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("causal-cell factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if not self.site_id:
            raise ValueError("causal cell site must not be empty")
        NoiseCoordinate(
            step_index=self.step_index,
            num_steps=self.num_steps,
            scheduler_timestep=self.scheduler_timestep,
            progress=self.progress,
            sigma=self.sigma,
            log_snr=self.log_snr,
            flow_time=self.flow_time,
        )
        if type(self.layer_index) is not int or self.layer_index < 0:
            raise ValueError("causal cell layer must be a non-negative integer")
        if not isinstance(self.branch, ConditioningBranch) or not isinstance(self.stage, Stage):
            raise TypeError("causal cell branch/stage must be typed")
        if not isinstance(self.spatial_band, SpatialFrequencyBand) or not isinstance(
            self.temporal_band, TemporalFrequencyBand
        ):
            raise TypeError("causal cell frequency bands must be typed")
        if not isinstance(self.module_kind, ModuleKind):
            raise TypeError("causal cell module kind must be typed")
        require_sha256(self.settings_sha256, "causal-cell settings")
        require_sha256(self.scheduler_trajectory_sha256, "causal-cell scheduler")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(_causal_cell_payload(self))


def _causal_cell_payload(cell: CausalCell) -> dict[str, object]:
    return {
        "branch": cell.branch.value,
        "flow_time": cell.flow_time,
        "layer_index": cell.layer_index,
        "log_snr": cell.log_snr,
        "module_kind": cell.module_kind.value,
        "num_steps": cell.num_steps,
        "progress": cell.progress,
        "scheduler_timestep": cell.scheduler_timestep,
        "scheduler_trajectory_sha256": cell.scheduler_trajectory_sha256,
        "settings_sha256": cell.settings_sha256,
        "sigma": cell.sigma,
        "site_id": cell.site_id,
        "spatial_band": cell.spatial_band.value,
        "stage": cell.stage.value,
        "step_index": cell.step_index,
        "temporal_band": cell.temporal_band.value,
    }


def _cell_from_execution(
    context: object, site: HookSite | ProcessorSite, plan: InterventionPlan
) -> CausalCell:
    values = _denoising_context_payload(context)
    return CausalCell._create(
        site_id=plan.target_site_name,
        step_index=values["step_index"],
        num_steps=values["num_steps"],
        scheduler_timestep=values["scheduler_timestep"],
        progress=values["progress"],
        sigma=values["sigma"],
        log_snr=values["log_snr"],
        flow_time=values["flow_time"],
        branch=context.branch,  # type: ignore[attr-defined]
        stage=site.stage,
        layer_index=site.layer_index,
        spatial_band=context.spatial_band,  # type: ignore[attr-defined]
        temporal_band=context.temporal_band,  # type: ignore[attr-defined]
        module_kind=site.module_kind,
        settings_sha256=values["settings_sha256"],
        scheduler_trajectory_sha256=values["trajectory_sha256"],
    )


@dataclass(frozen=True, init=False)
class CausalExecutionSpec:
    """Preregistered case/context/site/plan address, before outputs exist."""

    case: GenerationCase
    context: object
    site: HookSite | ProcessorSite
    plan: InterventionPlan
    partition_sha256: str
    cell: CausalCell
    context_sha256: str
    plan_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CausalExecutionSpec must come from preregister_causal_execution")

    @classmethod
    def _create(cls, **fields: object) -> "CausalExecutionSpec":
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("causal execution factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(_execution_spec_payload(value)))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not isinstance(self.case, GenerationCase):
            raise TypeError("causal execution requires an exact GenerationCase")
        if self.case.initial_latent_sha256 is None:
            raise ValueError("causal execution case needs a sealed initial latent")
        context_payload = _denoising_context_payload(self.context)
        if self.case.case_id != context_payload["case_id"]:
            raise ValueError("causal execution context crossed its GenerationCase")
        if self.case.settings_sha256 != context_payload["settings_sha256"]:
            raise ValueError("causal execution settings crossed its GenerationCase")
        require_sha256(self.partition_sha256, "causal execution partition")
        if not isinstance(self.plan, InterventionPlan):
            raise TypeError("causal execution requires an exact InterventionPlan")
        _site_payload(self.site)
        _require_exact_selector(self.context, self.site, self.plan)
        if self.context_sha256 != canonical_sha256(context_payload):
            raise ValueError("causal execution context receipt crossed")
        if self.plan_sha256 != self.plan.receipt_sha256:
            raise ValueError("causal execution plan receipt crossed")
        if self.cell != _cell_from_execution(self.context, self.site, self.plan):
            raise ValueError("causal execution cell crossed its context/site/plan")
        if self.artifact_sha256 != canonical_sha256(_execution_spec_payload(self)):
            raise ValueError("causal execution artifact receipt crossed")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def _execution_spec_payload(spec: CausalExecutionSpec) -> dict[str, object]:
    return {
        "case_sha256": spec.case.digest,
        "cell_sha256": spec.cell.receipt_sha256,
        "context_sha256": spec.context_sha256,
        "partition": spec.case.partition,
        "partition_sha256": spec.partition_sha256,
        "plan_sha256": spec.plan_sha256,
        "site": _site_payload(spec.site),
    }


def preregister_causal_execution(
    *,
    case: GenerationCase,
    context: object,
    site: HookSite | ProcessorSite,
    plan: InterventionPlan,
    partition_sha256: str,
) -> CausalExecutionSpec:
    """Freeze one exact case/coordinate/arm before observing model outputs."""

    if not isinstance(case, GenerationCase):
        raise TypeError("causal execution requires an exact GenerationCase")
    if not isinstance(plan, InterventionPlan):
        raise TypeError("causal execution requires an exact InterventionPlan")
    context_payload = _denoising_context_payload(context)
    _require_exact_selector(context, site, plan)
    return CausalExecutionSpec._create(
        case=case,
        context=context,
        site=site,
        plan=plan,
        partition_sha256=require_sha256(partition_sha256, "causal execution partition"),
        cell=_cell_from_execution(context, site, plan),
        context_sha256=canonical_sha256(context_payload),
        plan_sha256=plan.receipt_sha256,
    )


def _plan_target_payload(plan: InterventionPlan) -> dict[str, object]:
    payload = _intervention_plan_payload(plan)
    for name in (
        "kind",
        "matched_control_flat_indices",
        "matched_control_mask_sha256",
        "matched_control_site_name",
    ):
        payload.pop(name)
    return payload


@dataclass(frozen=True, init=False)
class CausalGrid:
    """Complete preregistered five-arm grid, including every paired case."""

    specs: tuple[CausalExecutionSpec, ...]
    cells: tuple[CausalCell, ...]
    settings_sha256: str
    scheduler_trajectory_sha256: str
    partition: str
    partition_sha256: str
    case_digests: tuple[str, ...]
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CausalGrid must come from preregister_causal_grid")

    @classmethod
    def _create(cls, **fields: object) -> "CausalGrid":
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("causal-grid factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(_causal_grid_payload(value)))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not self.specs or any(not isinstance(row, CausalExecutionSpec) for row in self.specs):
            raise TypeError("causal grid needs typed execution specs")
        for row in self.specs:
            row.assert_integrity()
        expected_specs = tuple(sorted(self.specs, key=_causal_spec_sort_key))
        if self.specs != expected_specs:
            raise ValueError("causal-grid specs are not canonical")
        actual_cells = tuple(sorted(set(row.cell for row in self.specs), key=_causal_cell_sort_key))
        if self.cells != actual_cells:
            raise ValueError("causal-grid cells crossed their execution specs")
        if {row.case.settings_sha256 for row in self.specs} != {self.settings_sha256}:
            raise ValueError("causal-grid settings crossed")
        if {row.cell.scheduler_trajectory_sha256 for row in self.specs} != {
            self.scheduler_trajectory_sha256
        }:
            raise ValueError("causal-grid scheduler trajectories crossed")
        if {row.case.partition for row in self.specs} != {self.partition} or {
            row.partition_sha256 for row in self.specs
        } != {self.partition_sha256}:
            raise ValueError("causal-grid partitions crossed")
        require_sha256(self.settings_sha256, "causal-grid settings")
        require_sha256(self.scheduler_trajectory_sha256, "causal-grid scheduler")
        require_sha256(self.partition_sha256, "causal-grid partition")
        actual_cases = tuple(sorted({row.case.digest for row in self.specs}))
        if self.case_digests != actual_cases:
            raise ValueError("causal-grid case roster crossed")

        addresses = [
            (row.cell.receipt_sha256, row.case.digest, row.plan.kind) for row in self.specs
        ]
        if len(addresses) != len(set(addresses)):
            raise ValueError("causal grid contains a duplicate cell/case/arm address")
        required = set(InterventionKind)
        global_cases = set(self.case_digests)
        for cell in self.cells:
            rows = tuple(row for row in self.specs if row.cell == cell)
            if {row.case.digest for row in rows} != global_cases:
                raise ValueError("every causal cell must cover the complete case roster")
            for case_digest in global_cases:
                case_rows = tuple(row for row in rows if row.case.digest == case_digest)
                if {row.plan.kind for row in case_rows} != required:
                    raise ValueError("every causal cell/case needs all five intervention arms")
                targets = {canonical_sha256(_plan_target_payload(row.plan)) for row in case_rows}
                if len(targets) != 1:
                    raise ValueError("causal arms crossed their target law")
            for kind in InterventionKind:
                if len({row.plan_sha256 for row in rows if row.plan.kind is kind}) != 1:
                    raise ValueError("causal arm law drifted across paired cases")

        cases = {row.case.digest: row.case for row in self.specs}
        case_addresses = [
            (case.prompt_group_id, case.replicate_index) for case in cases.values()
        ]
        if len(case_addresses) != len(set(case_addresses)):
            raise ValueError("causal grid duplicated a prompt-group replicate")
        group_replicates: dict[str, set[int]] = {}
        group_prompt_bindings: dict[str, set[tuple[str, str]]] = {}
        for case in cases.values():
            group_replicates.setdefault(case.prompt_group_id, set()).add(case.replicate_index)
            group_prompt_bindings.setdefault(case.prompt_group_id, set()).add(
                (case.prompt_id, case.prompt_sha256)
            )
        if len(group_replicates) < 2 or any(reps != {0, 1} for reps in group_replicates.values()):
            raise ValueError("causal grid needs two sealed replicates in each prompt group")
        if any(len(bindings) != 1 for bindings in group_prompt_bindings.values()):
            raise ValueError("causal replicate prompts crossed within a prompt group")
        if self.artifact_sha256 != canonical_sha256(_causal_grid_payload(self)):
            raise ValueError("causal-grid artifact receipt crossed")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256

    def expected_specs(self, cell: CausalCell, kind: InterventionKind) -> tuple[CausalExecutionSpec, ...]:
        return tuple(
            row for row in self.specs if row.cell == cell and row.plan.kind is kind
        )


def _causal_grid_payload(grid: CausalGrid) -> dict[str, object]:
    return {
        "case_digests": grid.case_digests,
        "cells": tuple(cell.receipt_sha256 for cell in grid.cells),
        "partition": grid.partition,
        "partition_sha256": grid.partition_sha256,
        "scheduler_trajectory_sha256": grid.scheduler_trajectory_sha256,
        "settings_sha256": grid.settings_sha256,
        "specs": tuple(row.receipt_sha256 for row in grid.specs),
    }


def preregister_causal_grid(specs: Iterable[CausalExecutionSpec]) -> CausalGrid:
    supplied = tuple(specs)
    if not supplied:
        raise ValueError("causal grid must not be empty")
    if any(not isinstance(row, CausalExecutionSpec) for row in supplied):
        raise TypeError("causal grid needs typed execution specs")
    rows = tuple(sorted(supplied, key=_causal_spec_sort_key))
    first = rows[0]
    return CausalGrid._create(
        specs=rows,
        cells=tuple(sorted(set(row.cell for row in rows), key=_causal_cell_sort_key)),
        settings_sha256=first.case.settings_sha256,
        scheduler_trajectory_sha256=first.cell.scheduler_trajectory_sha256,
        partition=first.case.partition,
        partition_sha256=first.partition_sha256,
        case_digests=tuple(sorted({row.case.digest for row in rows})),
    )


def _array_byte_receipt(value: object, label: str) -> dict[str, object]:
    array = np.asarray(value)
    if array.size == 0 or array.dtype.hasobject:
        raise ValueError(f"{label} must be a non-empty numeric array")
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.iscomplexobj(array)
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(f"{label} must contain finite numeric values")
    canonical = np.ascontiguousarray(array)
    return {
        "dtype": canonical.dtype.str,
        "nbytes": canonical.nbytes,
        "payload_sha256": hashlib.sha256(canonical.tobytes(order="C")).hexdigest(),
        "shape": tuple(int(size) for size in canonical.shape),
    }


def _local_damage(
    baseline_velocity: object,
    arm_velocity: object,
    baseline_next_latent: object,
    arm_next_latent: object,
) -> tuple[float, str, str, str]:
    base_v = np.asarray(baseline_velocity, dtype=np.float64)
    arm_v = np.asarray(arm_velocity, dtype=np.float64)
    base_z = np.asarray(baseline_next_latent, dtype=np.float64)
    arm_z = np.asarray(arm_next_latent, dtype=np.float64)
    if base_v.shape != arm_v.shape or base_z.shape != arm_z.shape:
        raise ValueError("causal local pair arrays crossed shape")
    descriptors = {
        "arm_next_latent": _array_byte_receipt(arm_next_latent, "arm next latent"),
        "arm_velocity": _array_byte_receipt(arm_velocity, "arm velocity"),
        "baseline_next_latent": _array_byte_receipt(
            baseline_next_latent, "baseline next latent"
        ),
        "baseline_velocity": _array_byte_receipt(baseline_velocity, "baseline velocity"),
    }
    velocity_relative = np.linalg.norm(arm_v - base_v) / (np.linalg.norm(base_v) + 1e-8)
    latent_relative = np.linalg.norm(arm_z - base_z) / (np.linalg.norm(base_z) + 1e-8)
    damage = float(0.5 * (velocity_relative + latent_relative))
    return (
        damage,
        canonical_sha256(
            {
                "next_latent": descriptors["baseline_next_latent"],
                "velocity": descriptors["baseline_velocity"],
            }
        ),
        canonical_sha256(
            {
                "next_latent": descriptors["arm_next_latent"],
                "velocity": descriptors["arm_velocity"],
            }
        ),
        canonical_sha256(
            {"formula": "vf001-local-velocity-damage/v1", "outputs": descriptors}
        ),
    )


@dataclass(frozen=True, init=False)
class CausalPairEvidence:
    """One factory-computed baseline/intervention pair at an exact sealed address."""

    spec: CausalExecutionSpec
    causal_grid_sha256: str
    measurement_scope: str
    damage_metric: str
    measurement_contract_sha256: str
    baseline_output_sha256: str
    arm_output_sha256: str
    measurement_bytes_sha256: str
    damage: float
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CausalPairEvidence must come from a causal pair recorder")

    @classmethod
    def _create(cls, **fields: object) -> "CausalPairEvidence":
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("causal-pair factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(_causal_pair_payload(value)))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not isinstance(self.spec, CausalExecutionSpec):
            raise TypeError("causal pair needs a typed preregistered execution")
        self.spec.assert_integrity()
        expected_metrics = {
            "local_step": {"local_damage"},
            "decoded_continuation": set(VF001_DECODED_DAMAGE_MARGINS),
        }
        if self.measurement_scope not in expected_metrics or self.damage_metric not in expected_metrics[
            self.measurement_scope
        ]:
            raise ValueError("causal pair scope/metric is outside the frozen schema")
        for name in (
            "causal_grid_sha256",
            "measurement_contract_sha256",
            "baseline_output_sha256",
            "arm_output_sha256",
            "measurement_bytes_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if not math.isfinite(float(self.damage)):
            raise ValueError("causal pair damage must be finite")
        if self.measurement_scope == "local_step" and self.damage < 0.0:
            raise ValueError("local causal damage must be non-negative")
        if self.artifact_sha256 != canonical_sha256(_causal_pair_payload(self)):
            raise ValueError("causal-pair artifact receipt crossed")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256

    @property
    def case(self) -> GenerationCase:
        return self.spec.case

    @property
    def cell(self) -> CausalCell:
        return self.spec.cell

    @property
    def kind(self) -> InterventionKind:
        return self.spec.plan.kind


def _causal_pair_payload(pair: CausalPairEvidence) -> dict[str, object]:
    return {
        "arm_output_sha256": pair.arm_output_sha256,
        "baseline_output_sha256": pair.baseline_output_sha256,
        "causal_grid_sha256": pair.causal_grid_sha256,
        "damage": pair.damage,
        "damage_metric": pair.damage_metric,
        "measurement_bytes_sha256": pair.measurement_bytes_sha256,
        "measurement_contract_sha256": pair.measurement_contract_sha256,
        "measurement_scope": pair.measurement_scope,
        "spec_sha256": pair.spec.receipt_sha256,
    }


def _validate_recording_spec(spec: CausalExecutionSpec, grid: CausalGrid) -> None:
    if not isinstance(spec, CausalExecutionSpec) or not isinstance(grid, CausalGrid):
        raise TypeError("causal recording requires typed execution and grid")
    spec.assert_integrity()
    if spec.receipt_sha256 not in {row.receipt_sha256 for row in grid.specs}:
        raise ValueError("causal execution was not preregistered in the supplied grid")


def record_local_causal_pair(
    spec: CausalExecutionSpec,
    grid: CausalGrid,
    *,
    baseline_velocity: object,
    arm_velocity: object,
    baseline_next_latent: object,
    arm_next_latent: object,
    measurement_contract_sha256: str,
) -> CausalPairEvidence:
    _validate_recording_spec(spec, grid)
    damage, baseline_digest, arm_digest, measurement_digest = _local_damage(
        baseline_velocity, arm_velocity, baseline_next_latent, arm_next_latent
    )
    return CausalPairEvidence._create(
        spec=spec,
        causal_grid_sha256=grid.receipt_sha256,
        measurement_scope="local_step",
        damage_metric="local_damage",
        measurement_contract_sha256=require_sha256(
            measurement_contract_sha256, "local measurement contract"
        ),
        baseline_output_sha256=baseline_digest,
        arm_output_sha256=arm_digest,
        measurement_bytes_sha256=measurement_digest,
        damage=damage,
    )


def record_decoded_causal_pair(
    spec: CausalExecutionSpec,
    grid: CausalGrid,
    *,
    damage_metric: str,
    baseline_decoded_output: object,
    arm_decoded_output: object,
    baseline_score: float,
    arm_score: float,
    measurement_contract_sha256: str,
) -> CausalPairEvidence:
    _validate_recording_spec(spec, grid)
    if damage_metric not in VF001_DECODED_DAMAGE_MARGINS:
        raise ValueError("decoded causal metric is outside the frozen schema")
    base_score = float(baseline_score)
    trial_score = float(arm_score)
    if (
        not math.isfinite(base_score)
        or not math.isfinite(trial_score)
        or not 0.0 <= base_score <= 1.0
        or not 0.0 <= trial_score <= 1.0
    ):
        raise ValueError("decoded causal scores must be finite values in [0, 1]")
    baseline = _array_byte_receipt(baseline_decoded_output, "baseline decoded output")
    arm = _array_byte_receipt(arm_decoded_output, "arm decoded output")
    contract = require_sha256(measurement_contract_sha256, "decoded measurement contract")
    return CausalPairEvidence._create(
        spec=spec,
        causal_grid_sha256=grid.receipt_sha256,
        measurement_scope="decoded_continuation",
        damage_metric=damage_metric,
        measurement_contract_sha256=contract,
        baseline_output_sha256=canonical_sha256(baseline),
        arm_output_sha256=canonical_sha256(arm),
        measurement_bytes_sha256=canonical_sha256(
            {
                "arm_output": arm,
                "arm_score": trial_score,
                "baseline_output": baseline,
                "baseline_score": base_score,
                "contract_sha256": contract,
                "metric": damage_metric,
            }
        ),
        damage=base_score - trial_score,
    )


VF001_CAUSAL_BOOTSTRAP_DRAWS = 10_000
VF001_CAUSAL_BOOTSTRAP_SEED = 890_741


def _cluster_damage_summary(
    pairs: Sequence[CausalPairEvidence],
) -> tuple[float, float, float, int]:
    grouped: dict[str, list[float]] = {}
    for pair in pairs:
        grouped.setdefault(pair.case.prompt_group_id, []).append(float(pair.damage))
    if len(grouped) < 2 or any(len(values) != 2 for values in grouped.values()):
        raise ValueError("causal outcome needs exactly two replicates per prompt group")
    group_means = np.asarray(
        [np.mean(grouped[group]) for group in sorted(grouped)], dtype=np.float64
    )
    mean = float(np.mean(group_means))
    rng = np.random.default_rng(VF001_CAUSAL_BOOTSTRAP_SEED)
    samples = rng.integers(0, len(group_means), size=(VF001_CAUSAL_BOOTSTRAP_DRAWS, len(group_means)))
    boot = np.mean(group_means[samples], axis=1)
    low = float(np.quantile(boot, 0.025, method="lower"))
    high = float(np.quantile(boot, 0.975, method="higher"))
    return mean, low, high, len(grouped)


@dataclass(frozen=True, init=False)
class CausalOutcome:
    cell: CausalCell
    kind: InterventionKind
    measurement_scope: str
    damage_metric: str
    damage_mean: float
    damage_ci_low: float
    damage_ci_high: float
    samples: int
    independent_prompt_groups: int
    pair_evidence: tuple[CausalPairEvidence, ...]
    pair_receipt_sha256: str
    plan_sha256: str
    causal_grid_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    partition: str
    partition_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CausalOutcome must come from aggregate_causal_outcome")

    @classmethod
    def _create(cls, **fields: object) -> "CausalOutcome":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("causal-outcome factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        self.assert_integrity()

    def assert_integrity(self) -> None:
        """Replay aggregate statistics and every nested causal-pair receipt."""

        if not self.pair_evidence or any(
            not isinstance(pair, CausalPairEvidence) for pair in self.pair_evidence
        ):
            raise TypeError("causal outcome needs typed pair evidence")
        for pair in self.pair_evidence:
            pair.assert_integrity()
        if self.pair_evidence != tuple(
            sorted(self.pair_evidence, key=lambda pair: pair.case.digest)
        ):
            raise ValueError("causal pair evidence is not canonical")
        first = self.pair_evidence[0]
        if any(
            pair.cell != self.cell
            or pair.kind is not self.kind
            or pair.measurement_scope != self.measurement_scope
            or pair.damage_metric != self.damage_metric
            or pair.spec.plan_sha256 != self.plan_sha256
            or pair.causal_grid_sha256 != self.causal_grid_sha256
            for pair in self.pair_evidence
        ):
            raise ValueError("causal outcome crossed cell/arm/metric/plan/grid evidence")
        if any(
            pair.case.settings_sha256 != self.settings_sha256
            or pair.cell.scheduler_trajectory_sha256 != self.scheduler_trajectory_sha256
            or pair.case.partition != self.partition
            or pair.spec.partition_sha256 != self.partition_sha256
            for pair in self.pair_evidence
        ):
            raise ValueError("causal outcome crossed settings/scheduler/partition")
        expected_receipt = canonical_sha256(
            {"pair_evidence": tuple(pair.receipt_sha256 for pair in self.pair_evidence)}
        )
        if self.pair_receipt_sha256 != expected_receipt:
            raise ValueError("causal pair-evidence receipt crossed")
        for name in (
            "pair_receipt_sha256",
            "plan_sha256",
            "causal_grid_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "partition_sha256",
        ):
            require_sha256(getattr(self, name), name)
        mean, low, high, groups = _cluster_damage_summary(self.pair_evidence)
        if (
            self.damage_mean != mean
            or self.damage_ci_low != low
            or self.damage_ci_high != high
            or self.samples != len(self.pair_evidence)
            or self.independent_prompt_groups != groups
        ):
            raise ValueError("causal outcome statistics crossed typed pair evidence")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(
            {
                "causal_grid_sha256": self.causal_grid_sha256,
                "cell_sha256": self.cell.receipt_sha256,
                "damage_ci_high": self.damage_ci_high,
                "damage_ci_low": self.damage_ci_low,
                "damage_mean": self.damage_mean,
                "damage_metric": self.damage_metric,
                "independent_prompt_groups": self.independent_prompt_groups,
                "kind": self.kind.value,
                "measurement_scope": self.measurement_scope,
                "pair_receipt_sha256": self.pair_receipt_sha256,
                "partition": self.partition,
                "partition_sha256": self.partition_sha256,
                "plan_sha256": self.plan_sha256,
                "samples": self.samples,
                "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
                "settings_sha256": self.settings_sha256,
            }
        )


def aggregate_causal_outcome(
    pair_evidence: Iterable[CausalPairEvidence], *, expected_grid: CausalGrid
) -> CausalOutcome:
    if not isinstance(expected_grid, CausalGrid):
        raise TypeError("causal aggregation needs a preregistered CausalGrid")
    supplied = tuple(pair_evidence)
    if not supplied:
        raise ValueError("causal aggregation needs pair evidence")
    if any(not isinstance(pair, CausalPairEvidence) for pair in supplied):
        raise TypeError("causal aggregation needs typed pair evidence")
    pairs = tuple(sorted(supplied, key=lambda pair: pair.case.digest))
    first = pairs[0]
    expected_specs = expected_grid.expected_specs(first.cell, first.kind)
    if {pair.spec.receipt_sha256 for pair in pairs} != {
        spec.receipt_sha256 for spec in expected_specs
    }:
        raise ValueError("causal outcome omitted or substituted a preregistered case pair")
    if len({pair.spec.receipt_sha256 for pair in pairs}) != len(pairs):
        raise ValueError("causal outcome contains duplicate pair evidence")
    mean, low, high, groups = _cluster_damage_summary(pairs)
    return CausalOutcome._create(
        cell=first.cell,
        kind=first.kind,
        measurement_scope=first.measurement_scope,
        damage_metric=first.damage_metric,
        damage_mean=mean,
        damage_ci_low=low,
        damage_ci_high=high,
        samples=len(pairs),
        independent_prompt_groups=groups,
        pair_evidence=pairs,
        pair_receipt_sha256=canonical_sha256(
            {"pair_evidence": tuple(pair.receipt_sha256 for pair in pairs)}
        ),
        plan_sha256=first.spec.plan_sha256,
        causal_grid_sha256=expected_grid.receipt_sha256,
        settings_sha256=first.case.settings_sha256,
        scheduler_trajectory_sha256=first.cell.scheduler_trajectory_sha256,
        partition=first.case.partition,
        partition_sha256=first.spec.partition_sha256,
    )


class CausalRole(str, Enum):
    DEAD = "causally_dead"
    OSCILLATOR = "causal_oscillator"
    ACTIVE = "causally_active"
    UNRESOLVED = "unresolved"


def _causal_cell_sort_key(cell: CausalCell) -> tuple[str, ...]:
    return (
        cell.site_id,
        f"{cell.step_index:08d}",
        f"{cell.scheduler_timestep:.17g}",
        cell.branch.value,
        cell.stage.value,
        f"{cell.layer_index:08d}",
        cell.spatial_band.value,
        cell.temporal_band.value,
        cell.module_kind.value,
        cell.scheduler_trajectory_sha256,
    )


def _causal_spec_sort_key(spec: CausalExecutionSpec) -> tuple[str, ...]:
    return (
        *_causal_cell_sort_key(spec.cell),
        spec.case.digest,
        spec.plan.kind.value,
        spec.receipt_sha256,
    )


def _causal_outcome_sort_key(outcome: CausalOutcome) -> tuple[str, ...]:
    return (
        *_causal_cell_sort_key(outcome.cell),
        outcome.measurement_scope,
        outcome.damage_metric,
        outcome.kind.value,
        outcome.pair_receipt_sha256,
    )


VF001_DEAD_NONINFERIORITY_MARGIN = 0.02
VF001_OSCILLATOR_EXCESS_MARGIN = 0.10
VF001_DECODED_DAMAGE_MARGINS = {
    "identity": 0.020,
    "motion": 0.025,
    "prompt_detail": 0.020,
    "temporal_coherence": 0.020,
}


def causal_grid_sha256(grid: CausalGrid) -> str:
    if not isinstance(grid, CausalGrid):
        raise TypeError("causal grid receipt requires a preregistered CausalGrid")
    return grid.receipt_sha256


def _classify_causal_role_validated(
    outcomes: Iterable[CausalOutcome],
    *,
    expected_grid: CausalGrid,
    dead_noninferiority_margin: float = VF001_DEAD_NONINFERIORITY_MARGIN,
    oscillator_excess_margin: float = VF001_OSCILLATOR_EXCESS_MARGIN,
) -> CausalRole:
    """Authorize a role only from paired causal interventions.

    Correlational activation scores are intentionally absent from this API.
    Every exact scheduler/site/branch cell must contain both local and decoded
    continuation evidence for zero, mean-replace, phase-scramble,
    amplitude-matched, and matched-random arms or the role stays unresolved.
    Positive damage means worse quality.
    """

    if dead_noninferiority_margin != VF001_DEAD_NONINFERIORITY_MARGIN:
        raise ValueError("VF-001 dead margin is frozen at 0.02")
    if oscillator_excess_margin != VF001_OSCILLATOR_EXCESS_MARGIN:
        raise ValueError("VF-001 oscillator margin is frozen at 0.10")
    rows = tuple(outcomes)
    if not rows:
        return CausalRole.UNRESOLVED
    if any(not isinstance(row, CausalOutcome) for row in rows):
        raise TypeError("causal role requires typed aggregate outcomes")
    expected_rows = expected_grid.cells
    expected = set(expected_rows)
    if not expected:
        return CausalRole.UNRESOLVED
    cells: dict[
        CausalCell, dict[str, dict[str, dict[InterventionKind, CausalOutcome]]]
    ] = {}
    for row in rows:
        if (
            row.causal_grid_sha256 != expected_grid.receipt_sha256
            or row.settings_sha256 != expected_grid.settings_sha256
            or row.scheduler_trajectory_sha256
            != expected_grid.scheduler_trajectory_sha256
            or row.partition != expected_grid.partition
            or row.partition_sha256 != expected_grid.partition_sha256
        ):
            raise ValueError("causal outcome crossed its preregistered grid custody")
        expected_plans = {
            spec.plan_sha256 for spec in expected_grid.expected_specs(row.cell, row.kind)
        }
        if expected_plans != {row.plan_sha256}:
            raise ValueError("causal outcome plan crossed its preregistered grid")
        bucket = (
            cells.setdefault(row.cell, {})
            .setdefault(row.measurement_scope, {})
            .setdefault(row.damage_metric, {})
        )
        if row.kind in bucket:
            return CausalRole.UNRESOLVED
        bucket[row.kind] = row
    required = set(InterventionKind)
    scope_metrics = {
        "local_step": {"local_damage"},
        "decoded_continuation": set(VF001_DECODED_DAMAGE_MARGINS),
    }
    if set(cells) != expected or any(
        set(scope_rows) != set(scope_metrics)
        or any(set(scope_rows[scope]) != metrics for scope, metrics in scope_metrics.items())
        or any(
            set(arms) != required
            for metric_rows in scope_rows.values()
            for arms in metric_rows.values()
        )
        for scope_rows in cells.values()
    ):
        return CausalRole.UNRESOLVED
    for scope_rows in cells.values():
        for metric_rows in scope_rows.values():
            for arms in metric_rows.values():
                baseline_custody: dict[str, set[tuple[str, str]]] = {}
                for outcome in arms.values():
                    for pair in outcome.pair_evidence:
                        baseline_custody.setdefault(pair.case.digest, set()).add(
                            (
                                pair.measurement_contract_sha256,
                                pair.baseline_output_sha256,
                            )
                        )
                if any(len(receipts) != 1 for receipts in baseline_custody.values()):
                    return CausalRole.UNRESOLVED
    dead = True
    for scope_rows in cells.values():
        for scope, metric_rows in scope_rows.items():
            for metric, arms in metric_rows.items():
                margin = (
                    dead_noninferiority_margin
                    if scope == "local_step"
                    else VF001_DECODED_DAMAGE_MARGINS[metric]
                )
                dead = dead and (
                    arms[InterventionKind.ZERO].damage_ci_high <= margin
                    and arms[InterventionKind.MEAN_REPLACE].damage_ci_high <= margin
                )
    if dead:
        return CausalRole.DEAD
    if all(
        arms[InterventionKind.PHASE_SCRAMBLE].damage_ci_low
        - arms[InterventionKind.AMPLITUDE_CONTROL].damage_ci_high
        >= oscillator_excess_margin
        for scope_rows in cells.values()
        for metric_rows in scope_rows.values()
        for arms in metric_rows.values()
    ):
        return CausalRole.OSCILLATOR
    if any(
        arms[InterventionKind.ZERO].damage_ci_low
        > (
            dead_noninferiority_margin
            if scope == "local_step"
            else VF001_DECODED_DAMAGE_MARGINS[metric]
        )
        for scope_rows in cells.values()
        for scope, metric_rows in scope_rows.items()
        for metric, arms in metric_rows.items()
    ):
        return CausalRole.ACTIVE
    return CausalRole.UNRESOLVED


def classify_causal_role(
    outcomes: Iterable[CausalOutcome],
    *,
    expected_grid: CausalGrid,
    dead_noninferiority_margin: float = VF001_DEAD_NONINFERIORITY_MARGIN,
    oscillator_excess_margin: float = VF001_OSCILLATOR_EXCESS_MARGIN,
) -> CausalRole:
    """Replay the complete typed grid once, then classify its computed outcomes."""

    if not isinstance(expected_grid, CausalGrid):
        raise TypeError("causal role requires a preregistered CausalGrid")
    expected_grid.assert_integrity()
    rows = tuple(outcomes)
    if any(not isinstance(row, CausalOutcome) for row in rows):
        raise TypeError("causal role requires typed aggregate outcomes")
    for row in rows:
        row.assert_integrity()
    return _classify_causal_role_validated(
        rows,
        expected_grid=expected_grid,
        dead_noninferiority_margin=dead_noninferiority_margin,
        oscillator_excess_margin=oscillator_excess_margin,
    )


@dataclass(frozen=True, init=False)
class CausalRoleDecision:
    """Factory-only causal evidence bundle consumable by later fold gates."""

    outcomes: tuple[CausalOutcome, ...]
    outcomes_sha256: str
    causal_grid: CausalGrid
    expected_grid: tuple[CausalCell, ...]
    expected_grid_sha256: str
    site_ids: tuple[str, ...]
    settings_sha256: str
    scheduler_trajectory_sha256: str
    partition: str
    partition_sha256: str
    role: CausalRole

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CausalRoleDecision must come from decide_causal_role")

    @classmethod
    def _create(cls, **fields: object) -> "CausalRoleDecision":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("causal-role decision factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if not self.outcomes or not self.expected_grid or not self.site_ids:
            raise ValueError("causal-role decision cannot bind empty evidence")
        if not isinstance(self.causal_grid, CausalGrid):
            raise TypeError("causal-role decision needs a preregistered CausalGrid")
        self.causal_grid.assert_integrity()
        if any(not isinstance(row, CausalOutcome) for row in self.outcomes):
            raise TypeError("causal-role decision needs typed aggregate outcomes")
        for row in self.outcomes:
            row.assert_integrity()
        if tuple(sorted(self.expected_grid, key=_causal_cell_sort_key)) != self.expected_grid:
            raise ValueError("causal-role expected grid is not canonical")
        if tuple(sorted(self.outcomes, key=_causal_outcome_sort_key)) != self.outcomes:
            raise ValueError("causal-role outcomes are not canonical")
        if canonical_sha256(tuple(row.receipt_sha256 for row in self.outcomes)) != require_sha256(
            self.outcomes_sha256, "causal outcomes"
        ):
            raise ValueError("causal outcome bytes crossed their receipt")
        if self.expected_grid != self.causal_grid.cells or self.causal_grid.receipt_sha256 != require_sha256(
            self.expected_grid_sha256, "expected causal grid"
        ):
            raise ValueError("expected causal grid receipt crossed")
        if tuple(sorted({cell.site_id for cell in self.expected_grid})) != self.site_ids:
            raise ValueError("causal-role site IDs crossed the expected grid")
        if (
            {row.settings_sha256 for row in self.outcomes} != {self.settings_sha256}
            or {row.scheduler_trajectory_sha256 for row in self.outcomes}
            != {self.scheduler_trajectory_sha256}
            or {row.partition for row in self.outcomes} != {self.partition}
            or {row.partition_sha256 for row in self.outcomes} != {self.partition_sha256}
        ):
            raise ValueError("causal outcomes crossed settings, scheduler, or partition")
        if (
            self.settings_sha256 != self.causal_grid.settings_sha256
            or self.scheduler_trajectory_sha256
            != self.causal_grid.scheduler_trajectory_sha256
            or self.partition != self.causal_grid.partition
            or self.partition_sha256 != self.causal_grid.partition_sha256
        ):
            raise ValueError("causal-role decision crossed its preregistered grid")
        require_sha256(self.settings_sha256, "causal-role settings")
        require_sha256(self.scheduler_trajectory_sha256, "causal-role scheduler trajectory")
        require_sha256(self.partition_sha256, "causal-role partition")
        recomputed = _classify_causal_role_validated(
            self.outcomes,
            expected_grid=self.causal_grid,
        )
        if recomputed is not self.role:
            raise ValueError("causal role crossed its bound evidence")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(
            {
                "causal_grid_sha256": self.causal_grid.receipt_sha256,
                "expected_grid_sha256": self.expected_grid_sha256,
                "outcomes_sha256": self.outcomes_sha256,
                "partition": self.partition,
                "partition_sha256": self.partition_sha256,
                "role": self.role.value,
                "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
                "settings_sha256": self.settings_sha256,
                "site_ids": self.site_ids,
            }
        )


def decide_causal_role(
    outcomes: Iterable[CausalOutcome],
    *,
    expected_grid: CausalGrid,
    dead_noninferiority_margin: float = VF001_DEAD_NONINFERIORITY_MARGIN,
    oscillator_excess_margin: float = VF001_OSCILLATOR_EXCESS_MARGIN,
) -> CausalRoleDecision:
    """Return a typed receipt that binds the complete causal outcome table."""

    if not isinstance(expected_grid, CausalGrid):
        raise TypeError("causal-role decisions require a preregistered CausalGrid")
    rows = tuple(sorted(tuple(outcomes), key=_causal_outcome_sort_key))
    grid = expected_grid.cells
    if not rows or not grid:
        raise ValueError("causal-role decisions require non-empty outcomes and grid")
    role = classify_causal_role(
        rows,
        expected_grid=expected_grid,
        dead_noninferiority_margin=dead_noninferiority_margin,
        oscillator_excess_margin=oscillator_excess_margin,
    )
    settings = {row.settings_sha256 for row in rows}
    trajectories = {row.scheduler_trajectory_sha256 for row in rows}
    partitions = {(row.partition, row.partition_sha256) for row in rows}
    if len(settings) != 1 or len(trajectories) != 1 or len(partitions) != 1:
        raise ValueError("causal outcomes crossed settings or scheduler trajectory")
    partition, partition_sha256 = next(iter(partitions))
    return CausalRoleDecision._create(
        outcomes=rows,
        outcomes_sha256=canonical_sha256(tuple(row.receipt_sha256 for row in rows)),
        causal_grid=expected_grid,
        expected_grid=grid,
        expected_grid_sha256=expected_grid.receipt_sha256,
        site_ids=tuple(sorted({cell.site_id for cell in grid})),
        settings_sha256=next(iter(settings)),
        scheduler_trajectory_sha256=next(iter(trajectories)),
        partition=partition,
        partition_sha256=partition_sha256,
        role=role,
    )
