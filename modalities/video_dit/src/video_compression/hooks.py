"""Activation capture indexed by denoising step and conditioning branch."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import hashlib
import math
import struct
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from .adapters.base import HookSite, ProcessorSite
from .contracts import (
    ConditioningBranch,
    GenerationSettings,
    NoiseCoordinate,
    SpatialFrequencyBand,
    TemporalFrequencyBand,
    TraceContext,
)
from .custody import canonical_sha256, require_sha256
from .interventions import (
    InterventionKind,
    InterventionPlan,
    InterventionUnit,
    apply_flattened_video_frequency_intervention,
    apply_head_intervention,
    apply_module_intervention,
    apply_token_intervention,
)


SCHEDULER_SEQUENCE_HASH_SCHEMA = "video-compression/scheduler-f64le/v1"


def _canonical_scheduler_values(values: Iterable[float], label: str) -> tuple[float, ...]:
    try:
        supplied = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{label} must be a finite numeric sequence") from exc
    if not supplied:
        raise ValueError(f"{label} must not be empty")
    normalized = []
    for value in supplied:
        if isinstance(value, (bool, str, bytes)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{label} must contain only real scalars")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{label} must contain only finite values")
        normalized.append(numeric)
    return tuple(normalized)


def scheduler_sequence_sha256(values: Iterable[float]) -> str:
    """Hash a scheduler sequence under one frozen byte law.

    Values are normalized to IEEE-754 binary64, encoded little-endian, and
    prefixed by the ASCII schema plus an unsigned little-endian item count.
    """

    normalized = _canonical_scheduler_values(values, "scheduler sequence")
    payload = (
        SCHEDULER_SEQUENCE_HASH_SCHEMA.encode("ascii")
        + b"\0"
        + struct.pack("<Q", len(normalized))
        + b"".join(struct.pack("<d", value) for value in normalized)
    )
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, init=False)
class SchedulerTrajectory:
    """Immutable, settings-bound FlowMatch scheduler coordinates."""

    generation_settings: GenerationSettings
    settings_sha256: str
    timesteps: tuple[float, ...]
    sigmas: tuple[float, ...]
    timesteps_sha256: str
    sigmas_sha256: str
    sequence_hash_schema: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("SchedulerTrajectory must come from seal_scheduler_trajectory")

    @classmethod
    def _create(cls, **fields: object) -> "SchedulerTrajectory":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("scheduler trajectory factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not isinstance(self.generation_settings, GenerationSettings):
            raise TypeError("scheduler trajectory needs exact GenerationSettings")
        settings = self.generation_settings
        if self.sequence_hash_schema != SCHEDULER_SEQUENCE_HASH_SCHEMA:
            raise ValueError("scheduler sequence hash schema drifted")
        if type(self.timesteps) is not tuple or type(self.sigmas) is not tuple:
            raise TypeError("scheduler trajectory sequences must be immutable tuples")
        timesteps = _canonical_scheduler_values(self.timesteps, "scheduler timesteps")
        sigmas = _canonical_scheduler_values(self.sigmas, "scheduler sigmas")
        if timesteps != self.timesteps or sigmas != self.sigmas:
            raise ValueError("scheduler trajectory scalar normalization drifted")
        if len(timesteps) != settings.steps or len(sigmas) != settings.steps + 1:
            raise ValueError("scheduler trajectory lengths crossed GenerationSettings.steps")
        if any(left < right for left, right in zip(timesteps, timesteps[1:])):
            raise ValueError("scheduler timesteps must be non-increasing")
        if any(not 0.0 <= sigma <= 1.0 for sigma in sigmas) or any(
            left < right for left, right in zip(sigmas, sigmas[1:])
        ):
            raise ValueError("scheduler sigmas must be non-increasing inside [0, 1]")
        if sigmas[-1] != 0.0:
            raise ValueError("scheduler sigmas must include the terminal zero")
        if settings.digest != require_sha256(self.settings_sha256, "scheduler settings"):
            raise ValueError("scheduler settings crossed their receipt")
        timestep_digest = scheduler_sequence_sha256(timesteps)
        sigma_digest = scheduler_sequence_sha256(sigmas)
        if timestep_digest != require_sha256(self.timesteps_sha256, "scheduler timesteps"):
            raise ValueError("scheduler timestep bytes crossed their receipt")
        if sigma_digest != require_sha256(self.sigmas_sha256, "scheduler sigmas"):
            raise ValueError("scheduler sigma bytes crossed their receipt")
        if settings.timesteps_sha256 != timestep_digest:
            raise ValueError("scheduler timesteps crossed GenerationSettings")
        if settings.sigmas_sha256 != sigma_digest:
            raise ValueError("scheduler sigmas crossed GenerationSettings")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return canonical_sha256(
            {
                "sequence_hash_schema": self.sequence_hash_schema,
                "settings_sha256": self.settings_sha256,
                "sigmas_length": len(self.sigmas),
                "sigmas_sha256": self.sigmas_sha256,
                "timesteps_length": len(self.timesteps),
                "timesteps_sha256": self.timesteps_sha256,
            }
        )


def seal_scheduler_trajectory(
    generation_settings: GenerationSettings,
    *,
    timesteps: Iterable[float],
    sigmas: Iterable[float],
) -> SchedulerTrajectory:
    """Seal exact scheduler output after ``set_timesteps(settings.steps)``."""

    if not isinstance(generation_settings, GenerationSettings):
        raise TypeError("scheduler trajectory needs exact GenerationSettings")
    exact_timesteps = _canonical_scheduler_values(timesteps, "scheduler timesteps")
    exact_sigmas = _canonical_scheduler_values(sigmas, "scheduler sigmas")
    return SchedulerTrajectory._create(
        generation_settings=generation_settings,
        settings_sha256=generation_settings.digest,
        timesteps=exact_timesteps,
        sigmas=exact_sigmas,
        timesteps_sha256=scheduler_sequence_sha256(exact_timesteps),
        sigmas_sha256=scheduler_sequence_sha256(exact_sigmas),
        sequence_hash_schema=SCHEDULER_SEQUENCE_HASH_SCHEMA,
    )


def _flow_log_snr(sigma: float) -> float | None:
    if not 0.0 < sigma < 1.0:
        return None
    return 2.0 * (math.log1p(-sigma) - math.log(sigma))


@dataclass(frozen=True, init=False)
class DenoisingContext:
    trajectory: SchedulerTrajectory
    trajectory_sha256: str
    case_id: str
    step_index: int
    num_steps: int
    scheduler_timestep: float
    progress: float
    branch: ConditioningBranch
    sigma: float | None = None
    log_snr: float | None = None
    flow_time: float | None = None
    spatial_band: SpatialFrequencyBand = SpatialFrequencyBand.ALL
    temporal_band: TemporalFrequencyBand = TemporalFrequencyBand.ALL

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("DenoisingContext must come from DenoisingContext.from_trajectory")

    @classmethod
    def _create(cls, **fields: object) -> "DenoisingContext":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("denoising-context factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    @classmethod
    def from_trajectory(
        cls,
        trajectory: SchedulerTrajectory,
        *,
        case_id: str,
        step_index: int,
        branch: ConditioningBranch,
        spatial_band: SpatialFrequencyBand = SpatialFrequencyBand.ALL,
        temporal_band: TemporalFrequencyBand = TemporalFrequencyBand.ALL,
    ) -> "DenoisingContext":
        if not isinstance(trajectory, SchedulerTrajectory):
            raise TypeError("denoising context needs a sealed SchedulerTrajectory")
        trajectory.assert_integrity()
        settings = trajectory.generation_settings
        if type(step_index) is not int or not 0 <= step_index < settings.steps:
            raise ValueError("step_index must lie inside the sealed scheduler trajectory")
        sigma = trajectory.sigmas[step_index]
        return cls._create(
            trajectory=trajectory,
            trajectory_sha256=trajectory.receipt_sha256,
            case_id=case_id,
            step_index=step_index,
            num_steps=settings.steps,
            scheduler_timestep=trajectory.timesteps[step_index],
            progress=step_index / settings.steps,
            branch=branch,
            sigma=sigma,
            log_snr=_flow_log_snr(sigma),
            flow_time=sigma,
            spatial_band=spatial_band,
            temporal_band=temporal_band,
        )

    def assert_integrity(self) -> None:
        if not isinstance(self.trajectory, SchedulerTrajectory):
            raise TypeError("denoising context lost its sealed scheduler trajectory")
        self.trajectory.assert_integrity()
        if self.trajectory.receipt_sha256 != require_sha256(
            self.trajectory_sha256, "denoising scheduler trajectory"
        ):
            raise ValueError("denoising scheduler trajectory receipt crossed")
        if not self.case_id:
            raise ValueError("case_id must not be empty")
        settings = self.trajectory.generation_settings
        if type(self.step_index) is not int or not 0 <= self.step_index < settings.steps:
            raise ValueError("step_index must lie inside the sealed scheduler trajectory")
        expected_sigma = self.trajectory.sigmas[self.step_index]
        expected = (
            settings.steps,
            self.trajectory.timesteps[self.step_index],
            self.step_index / settings.steps,
            expected_sigma,
            _flow_log_snr(expected_sigma),
            expected_sigma,
        )
        observed = (
            self.num_steps,
            self.scheduler_timestep,
            self.progress,
            self.sigma,
            self.log_snr,
            self.flow_time,
        )
        if observed != expected:
            raise ValueError("denoising coordinates crossed the sealed scheduler trajectory")
        if not isinstance(self.branch, ConditioningBranch):
            raise TypeError("denoising branch must be a ConditioningBranch")
        if not isinstance(self.spatial_band, SpatialFrequencyBand) or not isinstance(
            self.temporal_band, TemporalFrequencyBand
        ):
            raise TypeError("denoising frequency labels must be typed bands")
        NoiseCoordinate(
            step_index=self.step_index,
            num_steps=self.num_steps,
            scheduler_timestep=self.scheduler_timestep,
            progress=self.progress,
            sigma=self.sigma,
            log_snr=self.log_snr,
            flow_time=self.flow_time,
        )


_CURRENT_CONTEXT: ContextVar[DenoisingContext | None] = ContextVar(
    "video_compression_denoising_context", default=None
)


@contextmanager
def denoising_scope(context: DenoisingContext) -> Iterator[None]:
    if not isinstance(context, DenoisingContext):
        raise TypeError("denoising_scope needs a factory-produced DenoisingContext")
    context.assert_integrity()
    token = _CURRENT_CONTEXT.set(context)
    try:
        yield
    finally:
        _CURRENT_CONTEXT.reset(token)


@dataclass(frozen=True)
class ActivationSummary:
    site_name: str
    context: TraceContext
    scheduler_trajectory_sha256: str
    shape: tuple[int, ...]
    dtype: str
    mean: float
    rms: float
    max_abs: float
    sample_sha256: str

    def as_mapping(self) -> dict[str, Any]:
        row = asdict(self)
        row["context"]["stage"] = self.context.stage.value
        row["context"]["branch"] = self.context.branch.value
        row["context"]["spatial_band"] = self.context.spatial_band.value
        row["context"]["temporal_band"] = self.context.temporal_band.value
        return row


def summarize_array(
    value: Any, *, max_capture_values: int = 4096
) -> tuple[tuple[int, ...], str, float, float, float, str]:
    """Summarize a CPU array without retaining raw activations.

    GPU callers must supply a capture function that explicitly detaches and
    transfers the desired bounded slice.  Implicit CUDA-to-NumPy conversion is
    refused by the backend itself, keeping data movement visible.
    """

    array = np.asarray(value)
    if array.size == 0:
        raise ValueError("cannot summarize an empty activation")
    if array.size > max_capture_values:
        raise ValueError("captured activation exceeds the bounded summary wall")
    numeric = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("activation contains non-finite values")
    flat = np.ascontiguousarray(numeric.reshape(-1))
    digest = hashlib.sha256(flat.tobytes(order="C")).hexdigest()
    return (
        tuple(int(item) for item in array.shape),
        str(array.dtype),
        float(numeric.mean()),
        float(np.sqrt(np.mean(np.square(numeric)))),
        float(np.max(np.abs(numeric))),
        digest,
    )


class ActivationRecorder:
    """Install bounded forward hooks on an already validated topology."""

    def __init__(
        self,
        *,
        capture: Callable[[Any], Any] | None = None,
        max_records: int = 100_000,
        max_capture_values: int = 4096,
    ) -> None:
        if max_records <= 0 or max_capture_values <= 0:
            raise ValueError("record and capture bounds must be positive")
        self.capture = capture or (lambda value: value)
        self.max_records = int(max_records)
        self.max_capture_values = int(max_capture_values)
        self.records: list[ActivationSummary] = []
        self._handles: list[Any] = []

    def _record_captured(self, site: HookSite | ProcessorSite, captured: Any) -> None:
        if len(self.records) >= self.max_records:
            raise RuntimeError("activation receipt capacity exceeded")
        step = _CURRENT_CONTEXT.get()
        if step is None:
            raise RuntimeError("activation observed outside denoising_scope")
        step.assert_integrity()
        shape, dtype, mean, rms, max_abs, digest = summarize_array(
            captured, max_capture_values=self.max_capture_values
        )
        context = TraceContext(
            case_id=step.case_id,
            noise=NoiseCoordinate(
                step_index=step.step_index,
                num_steps=step.num_steps,
                scheduler_timestep=step.scheduler_timestep,
                progress=step.progress,
                sigma=step.sigma,
                log_snr=step.log_snr,
                flow_time=step.flow_time,
            ),
            stage=site.stage,
            layer_index=site.layer_index,
            branch=step.branch,
            spatial_band=step.spatial_band,
            temporal_band=step.temporal_band,
        )
        self.records.append(
            ActivationSummary(
                site.site_id if isinstance(site, HookSite) else site.name,
                context,
                step.trajectory_sha256,
                shape,
                dtype,
                mean,
                rms,
                max_abs,
                digest,
            )
        )

    def _record(self, site: HookSite | ProcessorSite, value: Any) -> None:
        self._record_captured(site, self.capture(value))

    def record_processor_tensor(self, site: ProcessorSite, value: Any) -> None:
        """Entry point for the pinned custom attention-processor bridge.

        Motif single-stream attention is ``pre_only=True`` and has no named
        output projection to hook.  A processor wrapper must call this method
        on the exact ``[batch,tokens,heads,head_dim]`` tensor returned by SDPA,
        before flattening.  Reshaping a whole block output is forbidden.
        """

        captured = self.capture(value)
        shape = tuple(int(item) for item in np.asarray(captured).shape)
        if len(shape) != 4 or shape[-2] != site.head_count:
            raise ValueError("processor tensor is not exact [batch,tokens,heads,head_dim]")
        self._record_captured(site, captured)

    def install(self, model: Any, sites: Iterable[HookSite]) -> None:
        if self._handles:
            raise RuntimeError("activation recorder is already installed")
        modules = dict(model.named_modules())
        requested = tuple(sites)
        missing = sorted(site.name for site in requested if site.name not in modules)
        if missing:
            raise ValueError(f"hook sites are absent: {', '.join(missing[:8])}")

        try:
            for site in requested:
                if site.capture == "input":
                    def _pre_hook(_module: Any, inputs: Any, *, site: HookSite = site) -> None:
                        self._record(site, _select_site_value(inputs, site))

                    self._handles.append(modules[site.name].register_forward_pre_hook(_pre_hook))
                else:
                    def _post_hook(
                        _module: Any, _inputs: Any, output: Any, *, site: HookSite = site
                    ) -> None:
                        self._record(site, _select_site_value(output, site))

                    self._handles.append(modules[site.name].register_forward_hook(_post_hook))
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def __enter__(self) -> "ActivationRecorder":
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()


def _select_site_value(container: Any, site: HookSite) -> Any:
    if isinstance(container, tuple):
        if site.tuple_index is None or site.tuple_index >= len(container):
            raise ValueError(f"tuple-valued site {site.site_id} needs a valid tuple_index")
        return container[site.tuple_index]
    if site.tuple_index is not None:
        if site.tuple_index != 0:
            raise ValueError(f"tensor-valued site {site.site_id} cannot select tuple index")
    return container


def _replace_site_value(container: Any, site: HookSite, replacement: Any) -> Any:
    if isinstance(container, tuple):
        if site.tuple_index is None or site.tuple_index >= len(container):
            raise ValueError(f"tuple-valued site {site.site_id} needs a valid tuple_index")
        rows = list(container)
        rows[site.tuple_index] = replacement
        return tuple(rows)
    if site.tuple_index not in (None, 0):
        raise ValueError(f"tensor-valued site {site.site_id} cannot select tuple index")
    return replacement


def _trace_context(site: HookSite | ProcessorSite) -> TraceContext:
    step = _CURRENT_CONTEXT.get()
    if step is None:
        raise RuntimeError("intervention observed outside denoising_scope")
    step.assert_integrity()
    return TraceContext(
        case_id=step.case_id,
        noise=NoiseCoordinate(
            step_index=step.step_index,
            num_steps=step.num_steps,
            scheduler_timestep=step.scheduler_timestep,
            progress=step.progress,
            sigma=step.sigma,
            log_snr=step.log_snr,
            flow_time=step.flow_time,
        ),
        stage=site.stage,
        layer_index=site.layer_index,
        branch=step.branch,
        spatial_band=step.spatial_band,
        temporal_band=step.temporal_band,
    )


class CausalInterventionBridge:
    """Connect a frozen timestep selector to named or processor tensor mutation.

    This NumPy reference bridge proves addressing, restoration, and hostile
    failure behavior without importing Torch.  A compute runner must provide a
    pinned Torch-native equivalent and parity receipts before the GPU gate.
    """

    def __init__(self, plan: InterventionPlan) -> None:
        self.plan = plan
        self._handles: list[Any] = []

    def _apply(self, site: HookSite | ProcessorSite, value: Any) -> Any:
        context = _trace_context(site)
        if not self.plan.selector.matches(context, site.module_kind):
            return value
        array = np.asarray(value)
        kind = self.plan.kind
        if isinstance(site, ProcessorSite):
            if self.plan.unit is not InterventionUnit.HEAD:
                raise ValueError("processor tensor interventions are head-addressed only")
            if (
                site.head_count is None
                or array.ndim != 4
                or array.shape[-2] != site.head_count
                or array.shape[-1] <= 0
            ):
                raise ValueError("processor tensor must have exact shape [B, T, H, D]")
        if self.plan.unit is InterventionUnit.HEAD:
            if site.head_count is None:
                raise ValueError("head plan reached a non-head-addressable site")
            if array.ndim == 4 and array.shape[-2] == site.head_count:
                flattened = array.reshape(*array.shape[:-2], -1)
                changed = apply_head_intervention(
                    flattened,
                    num_heads=site.head_count,
                    head_indices=self.plan.head_indices,
                    kind=kind,
                    seed=self.plan.seed,
                )
                return changed.reshape(array.shape)
            return apply_head_intervention(
                array,
                num_heads=site.head_count,
                head_indices=self.plan.head_indices,
                kind=kind,
                seed=self.plan.seed,
            )
        if self.plan.unit is InterventionUnit.TOKEN:
            return apply_token_intervention(
                array,
                token_indices=self.plan.token_indices,
                kind=kind,
                token_axis=self.plan.token_axis,
                seed=self.plan.seed,
            )
        if self.plan.unit is InterventionUnit.FREQUENCY:
            if (
                self.plan.video_token_start is None
                or self.plan.frequency_grid_shape is None
                or self.plan.frequency_spatial_band is None
                or self.plan.frequency_temporal_band is None
            ):
                raise ValueError("frequency plan lost its frozen video-grid address")
            return apply_flattened_video_frequency_intervention(
                array,
                video_token_start=self.plan.video_token_start,
                grid_shape=self.plan.frequency_grid_shape,
                spatial_band=self.plan.frequency_spatial_band,
                temporal_band=self.plan.frequency_temporal_band,
                kind=kind,
                seed=self.plan.seed,
                matched_control_flat_indices=self.plan.matched_control_flat_indices,
                matched_control_mask_sha256=self.plan.matched_control_mask_sha256,
            )
        effective_kind = InterventionKind.ZERO if kind is InterventionKind.MATCHED_RANDOM else kind
        return apply_module_intervention(array, kind=effective_kind, seed=self.plan.seed)

    def install(self, model: Any, sites: Iterable[HookSite]) -> None:
        if self._handles:
            raise RuntimeError("intervention bridge is already installed")
        modules = dict(model.named_modules())
        selected = tuple(
            site
            for site in sites
            if site.site_id == self.plan.execution_site_name
            or (site.record_name is None and site.name == self.plan.execution_site_name)
        )
        if len(selected) != 1 or selected[0].name not in modules:
            raise ValueError("intervention execution site is absent or ambiguous")
        site = selected[0]
        module = modules[site.name]
        try:
            if site.capture == "input":
                def _pre_hook(_module: Any, inputs: Any) -> Any:
                    value = _select_site_value(inputs, site)
                    return _replace_site_value(inputs, site, self._apply(site, value))

                self._handles.append(module.register_forward_pre_hook(_pre_hook))
            else:
                def _post_hook(_module: Any, _inputs: Any, output: Any) -> Any:
                    value = _select_site_value(output, site)
                    return _replace_site_value(output, site, self._apply(site, value))

                self._handles.append(module.register_forward_hook(_post_hook))
        except Exception:
            self.close()
            raise

    def intervene_processor_tensor(self, site: ProcessorSite, value: Any) -> Any:
        if site.name != self.plan.execution_site_name:
            return value
        return self._apply(site, value)

    def close(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def __enter__(self) -> "CausalInterventionBridge":
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()
