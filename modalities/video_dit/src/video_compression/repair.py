"""Localized same-seed Shannon repair and equal-compute authorization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .anatomy import H1Decision
from .cases import GenerationCase
from .blinding import EvaluatorWorkload, QUALITY_METRICS
from .contracts import GenerationSettings
from .custody import canonical_json_bytes, canonical_sha256, parse_canonical_json, require_sha256
from .profiling import (
    DecodedVideoArtifact,
    ProfileSession,
    RunProfile,
    seal_decoded_video_artifact,
)


_REPAIR_DECISION_FACTORY_TOKEN = object()
_REPAIR_PROGRAM_FACTORY_TOKEN = object()
_REPAIR_EVIDENCE_FACTORY_TOKEN = object()
REPAIR_MINIMUM_METRIC_GAIN = 0.005


def ndarray_sha256(value: np.ndarray) -> str:
    """Content-address an array with dtype and shape, not a mutable filename."""

    array = np.asarray(value)
    if array.size == 0 or array.dtype.hasobject:
        raise ValueError("repair array receipt requires non-empty numeric bytes")
    if np.issubdtype(array.dtype, np.number) and not np.all(np.isfinite(array)):
        raise ValueError("repair array receipt forbids non-finite values")
    contiguous = np.ascontiguousarray(array)
    return canonical_sha256(
        {
            "content_sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
            "dtype": contiguous.dtype.str,
            "shape": tuple(int(size) for size in contiguous.shape),
        }
    )


def scheduler_trajectory_sha256(settings: GenerationSettings) -> str:
    if not isinstance(settings, GenerationSettings):
        raise TypeError("scheduler trajectory needs exact GenerationSettings")
    return canonical_sha256(
        {
            "scheduler_class": settings.scheduler_class,
            "scheduler_config_sha256": settings.scheduler_config_sha256,
            "sigmas_sha256": settings.sigmas_sha256,
            "steps": settings.steps,
            "timesteps_sha256": settings.timesteps_sha256,
        }
    )


_MOTIF_MODULE_ADDRESS = re.compile(
    r"^(transformer_blocks|single_transformer_blocks)\.(\d+)(?:\..+)?$"
)


def _valid_motif_module_address(name: str) -> bool:
    match = _MOTIF_MODULE_ADDRESS.fullmatch(name)
    if match is None:
        return False
    limit = 12 if match.group(1) == "transformer_blocks" else 24
    return int(match.group(2)) < limit


@dataclass(frozen=True)
class LocalizedRepairPlan:
    case_seed: int
    initial_latent_sha256: str
    prompt_sha256: str
    negative_prompt_sha256: str
    scheduler_sha256: str
    basis_sha256: str
    estimator_sha256: str
    token_mask_sha256: str
    settings_sha256: str
    selected_steps: tuple[int, ...]
    selected_modules: tuple[str, ...]
    max_extra_forward_equivalents: float
    allows_new_noise: bool = False
    allows_prompt_change: bool = False
    allows_full_restart: bool = False

    def __post_init__(self) -> None:
        for name in (
            "initial_latent_sha256",
            "prompt_sha256",
            "negative_prompt_sha256",
            "scheduler_sha256",
            "basis_sha256",
            "estimator_sha256",
            "token_mask_sha256",
            "settings_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if (
            type(self.case_seed) is not int
            or self.case_seed < 0
            or not self.selected_steps
            or not self.selected_modules
        ):
            raise ValueError("repair plan needs a seed, steps, and modules")
        if tuple(sorted(set(self.selected_steps))) != self.selected_steps or self.selected_steps[0] < 0:
            raise ValueError("repair steps must be sorted unique non-negative indices")
        if tuple(dict.fromkeys(self.selected_modules)) != self.selected_modules or any(
            not _valid_motif_module_address(name) for name in self.selected_modules
        ):
            raise ValueError(
                "repair modules must be unique exact Motif transformer addresses"
            )
        if len(self.selected_steps) != 1 or len(self.selected_modules) != 1:
            raise ValueError(
                "one localized repair plan authorizes exactly one step/module address"
            )
        if not 0.0 < self.max_extra_forward_equivalents <= 0.25:
            raise ValueError("localized repair budget must be in (0, 0.25] forward equivalents")
        if self.allows_new_noise or self.allows_prompt_change or self.allows_full_restart:
            raise ValueError("repair may not become regeneration")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(self)


def _estimator_output_projection(
    output: "RepairEstimatorOutput",
) -> dict[str, object]:
    return {
        "case_digest": output.case.digest,
        "coefficients_sha256": output.coefficients_sha256,
        "damaged_activation_sha256": output.damaged_activation_sha256,
        "estimator_method_sha256": output.estimator_sha256,
        "estimator_work_receipt_sha256": output.estimator_work.receipt_sha256,
        "module_name": output.module_name,
        "plan_sha256": output.plan.receipt_sha256,
        "schema_version": "video-compression-repair-estimator-output/v2",
        "step_index": output.step_index,
        "used_dense_baseline_output": output.used_dense_baseline_output,
        "used_pristine_activation": output.used_pristine_activation,
    }


@dataclass(frozen=True, init=False, eq=False)
class RepairEstimatorOutput:
    """Factory-sealed coefficient bytes joined to one measured estimator run."""

    plan: LocalizedRepairPlan
    case: GenerationCase
    estimator_work: "RepairWorkReceipt"
    damaged_activation: np.ndarray
    coefficients: np.ndarray
    step_index: int
    module_name: str
    used_pristine_activation: bool
    used_dense_baseline_output: bool
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "repair estimator outputs must come from "
            "record_repair_estimator_output"
        )

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "RepairEstimatorOutput":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("repair estimator-output factory token crossed")
        expected = {
            "plan",
            "case",
            "estimator_work",
            "damaged_activation",
            "coefficients",
        }
        if set(fields) != expected:
            raise ValueError("repair estimator-output factory fields drifted")
        value = object.__new__(cls)
        for name in ("plan", "case", "estimator_work"):
            object.__setattr__(value, name, fields[name])
        for name in ("damaged_activation", "coefficients"):
            array = np.asarray(fields[name], dtype=np.float64).copy()
            array.setflags(write=False)
            object.__setattr__(value, name, array)
        object.__setattr__(value, "step_index", value.plan.selected_steps[0])
        object.__setattr__(value, "module_name", value.plan.selected_modules[0])
        object.__setattr__(value, "used_pristine_activation", False)
        object.__setattr__(value, "used_dense_baseline_output", False)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_estimator_output_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def plan_sha256(self) -> str:
        return self.plan.receipt_sha256

    @property
    def case_digest(self) -> str:
        return self.case.digest

    @property
    def estimator_sha256(self) -> str:
        return self.estimator_work.arm_session.workload.method_source_sha256

    @property
    def damaged_activation_sha256(self) -> str:
        return ndarray_sha256(self.damaged_activation)

    @property
    def coefficients_sha256(self) -> str:
        return ndarray_sha256(self.coefficients)

    @property
    def estimator_work_receipt_sha256(self) -> str:
        return self.estimator_work.receipt_sha256

    def assert_integrity(self) -> None:
        if (
            not isinstance(self.plan, LocalizedRepairPlan)
            or not isinstance(self.case, GenerationCase)
            or not isinstance(self.estimator_work, RepairWorkReceipt)
            or not isinstance(self.damaged_activation, np.ndarray)
            or not isinstance(self.coefficients, np.ndarray)
        ):
            raise TypeError("repair estimator output lost typed source evidence")
        self.plan.__post_init__()
        self.case.__post_init__()
        self.estimator_work.assert_integrity()
        damaged = self.damaged_activation
        coefficients = self.coefficients
        if (
            damaged.flags.writeable
            or coefficients.flags.writeable
            or damaged.ndim != 2
            or coefficients.ndim != 2
            or damaged.shape[0] != coefficients.shape[0]
            or damaged.size == 0
            or coefficients.size == 0
            or not np.all(np.isfinite(damaged))
            or not np.all(np.isfinite(coefficients))
        ):
            raise ValueError("repair estimator arrays are mutable or malformed")
        if (
            self.estimator_work.arm_id != "localized_shannon_repair"
            or self.estimator_work.plan.receipt_sha256 != self.plan.receipt_sha256
            or self.estimator_work.case.digest != self.case.digest
            or self.plan.estimator_sha256 != self.estimator_sha256
            or self.step_index != self.plan.selected_steps[0]
            or self.module_name != self.plan.selected_modules[0]
            or self.used_pristine_activation is not False
            or self.used_dense_baseline_output is not False
            or canonical_sha256(_estimator_output_projection(self))
            != require_sha256(
                self.artifact_sha256, "repair estimator-output artifact"
            )
        ):
            raise ValueError(
                "repair estimator output crossed plan/case/work/source custody"
            )

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256


def _localized_result_projection(
    result: "LocalizedRepairResult",
) -> dict[str, object]:
    return {
        "damaged_activation_sha256": result.damaged_activation_sha256,
        "estimator_output_sha256": result.estimator_output_sha256,
        "gain": result.gain,
        "module_name": result.module_name,
        "plan_sha256": result.plan_sha256,
        "repaired_activation_sha256": result.repaired_activation_sha256,
        "schema_version": "video-compression-localized-repair-result/v2",
        "step_index": result.step_index,
    }


@dataclass(frozen=True, init=False, eq=False)
class LocalizedRepairResult:
    activation: np.ndarray
    plan_sha256: str
    estimator_output_sha256: str
    damaged_activation_sha256: str
    repaired_activation_sha256: str
    step_index: int
    module_name: str
    gain: float
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "localized repair results must come from localized_basis_repair"
        )

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "LocalizedRepairResult":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("localized repair-result factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("localized repair result factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_localized_result_projection(value)),
        )
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        for name in (
            "plan_sha256",
            "estimator_output_sha256",
            "damaged_activation_sha256",
            "repaired_activation_sha256",
        ):
            require_sha256(getattr(self, name), name)
        activation = np.asarray(self.activation, dtype=np.float64).copy()
        activation.setflags(write=False)
        if ndarray_sha256(activation) != self.repaired_activation_sha256:
            raise ValueError("localized repair result bytes crossed their receipt")
        if (
            type(self.step_index) is not int
            or self.step_index < 0
            or not self.module_name
            or not math.isfinite(float(self.gain))
            or not 0.0 <= self.gain <= 1.0
        ):
            raise ValueError("localized repair result address/gain is malformed")
        object.__setattr__(self, "activation", activation)
        if canonical_sha256(_localized_result_projection(self)) != require_sha256(
            self.artifact_sha256, "localized repair-result artifact"
        ):
            raise ValueError("localized repair result crossed its sealed artifact")

    @property
    def receipt_sha256(self) -> str:
        self.__post_init__()
        return self.artifact_sha256


def localized_basis_repair(
    damaged: np.ndarray,
    correction_coefficients: np.ndarray,
    basis: np.ndarray,
    *,
    plan: LocalizedRepairPlan,
    estimator_output: RepairEstimatorOutput,
    token_mask: np.ndarray,
    gain: float = 1.0,
) -> LocalizedRepairResult:
    """Apply a predicted correction only inside a frozen, full-rank basis.

    No pristine activation or dense-baseline output enters this function.  The
    coefficients must match the preregistered estimator-output receipt, exact
    damaged activation, module, and step. This makes any same-case oracle access
    an explicit custody violation instead of an untracked repair input.
    """

    if not isinstance(estimator_output, RepairEstimatorOutput):
        raise TypeError("localized repair needs factory-produced estimator evidence")
    estimator_output.assert_integrity()
    candidate = np.asarray(damaged, dtype=np.float64)
    coefficients = np.asarray(correction_coefficients, dtype=np.float64)
    vectors = np.asarray(basis, dtype=np.float64)
    mask = np.asarray(token_mask, dtype=bool)
    if candidate.ndim != 2 or not np.all(np.isfinite(candidate)):
        raise ValueError("damaged activation must be finite [tokens, features]")
    if vectors.ndim != 2 or vectors.shape[1] != candidate.shape[1]:
        raise ValueError("basis must have shape [rank, features]")
    if not np.all(np.isfinite(vectors)) or not 0 < vectors.shape[0] <= vectors.shape[1]:
        raise ValueError("basis must be finite with rank no larger than features")
    if coefficients.shape != (candidate.shape[0], vectors.shape[0]) or not np.all(
        np.isfinite(coefficients)
    ):
        raise ValueError("correction coefficients must have shape [tokens, basis_rank]")
    if mask.shape != (candidate.shape[0],) or not mask.any():
        raise ValueError("token mask must select at least one token")
    if not 0.0 <= gain <= 1.0:
        raise ValueError("repair gain must lie in [0, 1]")
    if estimator_output.plan_sha256 != plan.receipt_sha256:
        raise ValueError("repair estimator output crossed the frozen plan")
    if estimator_output.estimator_sha256 != plan.estimator_sha256:
        raise ValueError("repair estimator implementation receipt crossed")
    if (
        estimator_output.step_index not in plan.selected_steps
        or estimator_output.module_name not in plan.selected_modules
    ):
        raise ValueError("repair estimator output lies outside the localized address")
    if estimator_output.damaged_activation_sha256 != ndarray_sha256(candidate):
        raise ValueError("repair estimator output crossed the damaged activation")
    if estimator_output.coefficients_sha256 != ndarray_sha256(coefficients):
        raise ValueError("repair coefficient receipt crossed")
    if plan.basis_sha256 != ndarray_sha256(vectors):
        raise ValueError("repair basis receipt crossed")
    if plan.token_mask_sha256 != ndarray_sha256(mask):
        raise ValueError("repair token-mask receipt crossed")
    _, singular_values, _ = np.linalg.svd(vectors, full_matrices=False)
    tolerance = max(vectors.shape) * np.finfo(np.float64).eps * singular_values[0]
    if int(np.sum(singular_values > tolerance)) != vectors.shape[0]:
        raise ValueError("frozen repair basis must have full row rank")
    correction = coefficients @ vectors
    result = np.array(candidate, copy=True)
    result[mask] += gain * correction[mask]
    return LocalizedRepairResult._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        activation=result,
        plan_sha256=plan.receipt_sha256,
        estimator_output_sha256=estimator_output.receipt_sha256,
        damaged_activation_sha256=ndarray_sha256(candidate),
        repaired_activation_sha256=ndarray_sha256(result),
        step_index=estimator_output.step_index,
        module_name=estimator_output.module_name,
        gain=float(gain),
    )

def _case_roster_row(case: GenerationCase) -> dict[str, object]:
    return {
        "case_digest": case.digest,
        "case_id": case.case_id,
        "initial_latent_sha256": case.initial_latent_sha256,
        "prompt_group_id": case.prompt_group_id,
        "prompt_id": case.prompt_id,
        "prompt_sha256": case.prompt_sha256,
        "replicate_index": case.replicate_index,
        "seed": case.seed,
    }


def _validated_calibration_b_cases(
    cases: tuple[GenerationCase, ...],
    generation_settings: GenerationSettings,
) -> tuple[GenerationCase, ...]:
    if not isinstance(generation_settings, GenerationSettings):
        raise TypeError("repair Calibration-B partition needs exact GenerationSettings")
    generation_settings.__post_init__()
    rows = tuple(cases)
    if len(rows) != 16 or any(not isinstance(case, GenerationCase) for case in rows):
        raise ValueError("repair Calibration-B partition needs exactly 16 typed cases")
    for case in rows:
        case.__post_init__()
    ordered = tuple(
        sorted(
            rows,
            key=lambda case: (
                case.prompt_group_id,
                case.replicate_index,
                case.case_id,
            ),
        )
    )
    if (
        any(
            case.partition != "calibration_b"
            or case.settings_sha256 != generation_settings.digest
            or case.initial_latent_sha256 is None
            for case in ordered
        )
        or len({case.case_id for case in ordered}) != 16
        or len({case.digest for case in ordered}) != 16
        or len({case.seed for case in ordered}) != 16
        or len({case.initial_latent_sha256 for case in ordered}) != 16
    ):
        raise ValueError("repair Calibration-B cases crossed identity/settings/latent custody")
    groups: dict[str, list[GenerationCase]] = {}
    for case in ordered:
        groups.setdefault(case.prompt_group_id, []).append(case)
    if len(groups) != 8:
        raise ValueError("repair Calibration-B partition needs eight prompt groups")
    for group in groups.values():
        if (
            len(group) != 2
            or {case.replicate_index for case in group} != {0, 1}
            or len({case.prompt_id for case in group}) != 1
            or len({case.prompt_sha256 for case in group}) != 1
        ):
            raise ValueError(
                "each repair Calibration-B group needs one prompt and both seed replicates"
            )
    return ordered


def _partition_projection(partition: "RepairCalibrationBPartition") -> dict[str, object]:
    return {
        "case_roster_sha256": partition.case_roster_sha256,
        "manifest_sha256": partition.manifest_sha256,
        "schema_version": "video-compression-repair-calibration-b-partition/v1",
        "settings_sha256": partition.settings_sha256,
    }


@dataclass(frozen=True, init=False)
class RepairCalibrationBPartition:
    """Exact 8x2 Calibration-B roster; a naked partition hash is inadmissible."""

    cases: tuple[GenerationCase, ...]
    generation_settings: GenerationSettings
    manifest_bytes: bytes
    manifest_sha256: str
    case_roster_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "repair Calibration-B partitions must come from "
            "seal_repair_calibration_b_partition"
        )

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "RepairCalibrationBPartition":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("repair Calibration-B factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("repair Calibration-B factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_partition_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def settings_sha256(self) -> str:
        return self.generation_settings.digest

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    def assert_integrity(self) -> None:
        ordered = _validated_calibration_b_cases(
            self.cases, self.generation_settings
        )
        if self.cases != ordered:
            raise ValueError("repair Calibration-B cases are not in canonical order")
        roster = tuple(_case_roster_row(case) for case in ordered)
        expected_manifest = canonical_json_bytes(
            {
                "cases": roster,
                "partition": "calibration_b",
                "schema_version": (
                    "video-compression-repair-calibration-b-manifest/v1"
                ),
                "settings_sha256": self.settings_sha256,
            }
        )
        if (
            type(self.manifest_bytes) is not bytes
            or self.manifest_bytes != expected_manifest
            or hashlib.sha256(self.manifest_bytes).hexdigest()
            != require_sha256(self.manifest_sha256, "repair Calibration-B manifest")
            or canonical_sha256({"calibration_b_cases": roster})
            != require_sha256(
                self.case_roster_sha256, "repair Calibration-B case roster"
            )
        ):
            raise ValueError("repair Calibration-B manifest crossed exact case bytes")
        if canonical_sha256(_partition_projection(self)) != require_sha256(
            self.artifact_sha256, "repair Calibration-B artifact"
        ):
            raise ValueError("repair Calibration-B partition crossed its artifact receipt")


def seal_repair_calibration_b_partition(
    cases: tuple[GenerationCase, ...],
    generation_settings: GenerationSettings,
) -> RepairCalibrationBPartition:
    ordered = _validated_calibration_b_cases(tuple(cases), generation_settings)
    roster = tuple(_case_roster_row(case) for case in ordered)
    manifest = canonical_json_bytes(
        {
            "cases": roster,
            "partition": "calibration_b",
            "schema_version": "video-compression-repair-calibration-b-manifest/v1",
            "settings_sha256": generation_settings.digest,
        }
    )
    return RepairCalibrationBPartition._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        cases=ordered,
        generation_settings=generation_settings,
        manifest_bytes=manifest,
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        case_roster_sha256=canonical_sha256({"calibration_b_cases": roster}),
    )


def _evaluation_item_projection(item: "RepairEvaluationItem") -> dict[str, object]:
    return {
        "blind_item_id": item.blind_item_id,
        "decoded_content_sha256": item.decoded_content_sha256,
        "decoded_shape": (item.frames, item.height, item.width),
        "decoded_video_sha256": item.decoded_video_sha256,
        "prompt_sha256": item.prompt_sha256,
        "schema_version": "video-compression-repair-evaluation-item/v1",
    }


@dataclass(frozen=True, init=False)
class RepairEvaluationItem:
    """Scorer-visible payload with no case, seed, group, or arm address."""

    blind_item_id: str
    prompt_utf8_bytes: bytes
    prompt_sha256: str
    decoded_bytes: bytes
    decoded_content_sha256: str
    decoded_video_sha256: str
    frames: int
    height: int
    width: int
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair evaluation items must come from score_repair_output")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "RepairEvaluationItem":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("repair evaluation-item factory token crossed")
        if set(fields) != {"prompt_utf8_bytes", "decoded_video"}:
            raise ValueError("repair evaluation-item factory fields drifted")
        prompt = fields["prompt_utf8_bytes"]
        decoded = fields["decoded_video"]
        if type(prompt) is not bytes or not isinstance(decoded, DecodedVideoArtifact):
            raise TypeError("repair evaluation item needs exact prompt/video sources")
        decoded.assert_integrity()
        value = object.__new__(cls)
        prompt_sha256 = hashlib.sha256(prompt).hexdigest()
        blind_token = canonical_sha256(
            {
                "decoded_video_sha256": decoded.receipt_sha256,
                "domain": "video-compression-repair-calibration-b-blind-item/v1",
                "prompt_sha256": prompt_sha256,
            }
        )
        object.__setattr__(value, "blind_item_id", f"repair-calb-blind-{blind_token[:32]}")
        object.__setattr__(value, "prompt_utf8_bytes", bytes(prompt))
        object.__setattr__(value, "prompt_sha256", prompt_sha256)
        object.__setattr__(value, "decoded_bytes", decoded.canonical_bytes)
        object.__setattr__(value, "decoded_content_sha256", decoded.content_sha256)
        object.__setattr__(value, "decoded_video_sha256", decoded.receipt_sha256)
        object.__setattr__(value, "frames", decoded.frames)
        object.__setattr__(value, "height", decoded.height)
        object.__setattr__(value, "width", decoded.width)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_evaluation_item_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def prompt_text(self) -> str:
        return self.prompt_utf8_bytes.decode("utf-8")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    def assert_integrity(self) -> None:
        if (
            type(self.blind_item_id) is not str
            or not self.blind_item_id.startswith("repair-calb-blind-")
            or type(self.prompt_utf8_bytes) is not bytes
            or not self.prompt_utf8_bytes
            or hashlib.sha256(self.prompt_utf8_bytes).hexdigest()
            != require_sha256(self.prompt_sha256, "repair blind prompt")
            or type(self.decoded_bytes) is not bytes
            or not self.decoded_bytes
            or hashlib.sha256(self.decoded_bytes).hexdigest()
            != require_sha256(
                self.decoded_content_sha256, "repair blind decoded content"
            )
            or any(
                type(value) is not int or value <= 0
                for value in (self.frames, self.height, self.width)
            )
        ):
            raise ValueError("repair evaluation item crossed opaque prompt/video bytes")
        try:
            self.prompt_utf8_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("repair evaluation prompt is not UTF-8") from exc
        rebuilt = seal_decoded_video_artifact(
            self.decoded_bytes,
            frames=self.frames,
            height=self.height,
            width=self.width,
        )
        expected_blind_token = canonical_sha256(
            {
                "decoded_video_sha256": rebuilt.receipt_sha256,
                "domain": "video-compression-repair-calibration-b-blind-item/v1",
                "prompt_sha256": self.prompt_sha256,
            }
        )
        if (
            rebuilt.content_sha256 != self.decoded_content_sha256
            or rebuilt.receipt_sha256
            != require_sha256(self.decoded_video_sha256, "repair blind decoded video")
            or self.blind_item_id
            != f"repair-calb-blind-{expected_blind_token[:32]}"
        ):
            raise ValueError("repair evaluation item crossed decoded-video custody")
        if canonical_sha256(_evaluation_item_projection(self)) != require_sha256(
            self.artifact_sha256, "repair evaluation item"
        ):
            raise ValueError("repair evaluation item crossed retained evidence")


def _repair_score_values(raw_score_bytes: bytes) -> dict[str, float]:
    if type(raw_score_bytes) is not bytes or not raw_score_bytes:
        raise TypeError("repair score evidence needs retained canonical bytes")
    payload = parse_canonical_json(raw_score_bytes)
    expected = {
        "evaluation_item_sha256",
        "evaluator_workload_sha256",
        "rubric_sha256",
        "schema_version",
        "scores",
    }
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise ValueError("repair score payload keys drifted")
    if payload["schema_version"] != "video-compression-repair-score/v1":
        raise ValueError("repair score schema drifted")
    scores = payload["scores"]
    if not isinstance(scores, Mapping) or set(scores) != set(QUALITY_METRICS):
        raise ValueError("repair score metric set drifted")
    result: dict[str, float] = {}
    for metric in QUALITY_METRICS:
        value = scores[metric]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("repair evaluator scores must be numeric")
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("repair evaluator scores must be finite and lie in [0, 1]")
        result[metric] = score
    return result


def _score_projection(score: "RepairScoreEvidence") -> dict[str, object]:
    return {
        "case_digest": score.case.digest,
        "decoded_video_sha256": score.decoded_video.receipt_sha256,
        "evaluation_item_sha256": score.evaluation_item.receipt_sha256,
        "evaluator_workload_sha256": score.evaluator_workload.receipt_sha256,
        "raw_score_sha256": score.raw_score_sha256,
        "rubric_sha256": score.evaluator_workload.rubric_sha256,
        "schema_version": "video-compression-repair-score-evidence/v1",
        "settings_sha256": score.generation_settings.digest,
    }


@dataclass(frozen=True, init=False)
class RepairScoreEvidence:
    case: GenerationCase
    generation_settings: GenerationSettings
    decoded_video: DecodedVideoArtifact
    evaluation_item: RepairEvaluationItem
    evaluator_workload: EvaluatorWorkload
    raw_score_bytes: bytes
    raw_score_sha256: str
    scores: Mapping[str, float]
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair scores must come from score_repair_output")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "RepairScoreEvidence":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("repair score factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256", "scores"}
        if set(fields) != expected:
            raise ValueError("repair score factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "scores",
            MappingProxyType(_repair_score_values(value.raw_score_bytes)),
        )
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_score_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256

    @property
    def evaluator_contract_sha256(self) -> str:
        return self.evaluator_workload.receipt_sha256

    @property
    def rubric_sha256(self) -> str:
        return self.evaluator_workload.rubric_sha256

    def assert_integrity(self) -> None:
        if (
            not isinstance(self.case, GenerationCase)
            or not isinstance(self.generation_settings, GenerationSettings)
            or not isinstance(self.decoded_video, DecodedVideoArtifact)
            or not isinstance(self.evaluation_item, RepairEvaluationItem)
            or not isinstance(self.evaluator_workload, EvaluatorWorkload)
        ):
            raise TypeError("repair score lost case/settings/video/evaluator evidence")
        self.case.__post_init__()
        self.generation_settings.__post_init__()
        self.decoded_video.assert_integrity()
        self.evaluation_item.assert_integrity()
        self.evaluator_workload.assert_integrity()
        values = _repair_score_values(self.raw_score_bytes)
        payload = parse_canonical_json(self.raw_score_bytes)
        if (
            payload["evaluation_item_sha256"]
            != self.evaluation_item.receipt_sha256
            or payload["evaluator_workload_sha256"]
            != self.evaluator_workload.receipt_sha256
            or payload["rubric_sha256"] != self.evaluator_workload.rubric_sha256
            or self.case.partition != "calibration_b"
            or self.case.initial_latent_sha256 is None
            or self.case.settings_sha256 != self.generation_settings.digest
            or self.case.prompt_sha256 != self.evaluation_item.prompt_sha256
            or self.decoded_video.receipt_sha256
            != self.evaluation_item.decoded_video_sha256
            or self.decoded_video.canonical_bytes != self.evaluation_item.decoded_bytes
            or (
                self.decoded_video.frames,
                self.decoded_video.height,
                self.decoded_video.width,
            )
            != (
                self.generation_settings.frames,
                self.generation_settings.height,
                self.generation_settings.width,
            )
            or dict(self.scores) != values
            or hashlib.sha256(self.raw_score_bytes).hexdigest()
            != require_sha256(self.raw_score_sha256, "repair raw score")
            or canonical_sha256(_score_projection(self))
            != require_sha256(self.artifact_sha256, "repair score artifact")
        ):
            raise ValueError("repair score crossed item/evaluator/rubric/raw bytes")


def score_repair_output(
    evaluator_workload: EvaluatorWorkload,
    case: GenerationCase,
    generation_settings: GenerationSettings,
    *,
    prompt_utf8_bytes: bytes,
    decoded_video: DecodedVideoArtifact,
) -> RepairScoreEvidence:
    """Invoke the bound evaluator; callers never provide score scalars or hashes."""

    if not isinstance(evaluator_workload, EvaluatorWorkload):
        raise TypeError("repair scoring needs a factory-bound evaluator workload")
    evaluator_workload.assert_integrity()
    if type(prompt_utf8_bytes) is not bytes:
        raise TypeError("repair scoring prompt must be exact UTF-8 bytes")
    item = RepairEvaluationItem._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        prompt_utf8_bytes=bytes(prompt_utf8_bytes),
        decoded_video=decoded_video,
    )
    raw_score = canonical_json_bytes(
        {
            "evaluation_item_sha256": item.receipt_sha256,
            "evaluator_workload_sha256": evaluator_workload.receipt_sha256,
            "rubric_sha256": evaluator_workload.rubric_sha256,
            "schema_version": "video-compression-repair-score/v1",
            "scores": evaluator_workload.function(item),
        }
    )
    _repair_score_values(raw_score)
    evaluator_workload.assert_integrity()
    item.assert_integrity()
    return RepairScoreEvidence._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        case=case,
        generation_settings=generation_settings,
        decoded_video=decoded_video,
        evaluation_item=item,
        evaluator_workload=evaluator_workload,
        raw_score_bytes=raw_score,
        raw_score_sha256=hashlib.sha256(raw_score).hexdigest(),
    )


def _validate_profile_source(
    profile: RunProfile,
    session: ProfileSession,
    case: GenerationCase,
    *,
    arm_id: str,
    generation_settings: GenerationSettings,
) -> tuple[object, ...]:
    if not isinstance(profile, RunProfile) or not isinstance(session, ProfileSession):
        raise TypeError("repair work requires typed profile/session evidence")
    profile.assert_integrity()
    session.assert_integrity()
    case.__post_init__()
    generation_settings.__post_init__()
    attempts = session.attempts_for(case)
    successful = tuple(row for row in attempts if row.status == "success")
    if (
        profile.case_id != case.case_id
        or profile.case_digest != case.digest
        or profile.prompt_group_id != case.prompt_group_id
        or profile.settings_sha256 != generation_settings.digest
        or profile.arm_id != arm_id
        or profile.execution_contract_sha256
        != session.execution_contract_sha256
        or profile.workload_sha256 != session.workload.receipt_sha256
        or profile.backend_sha256 != session.backend.receipt_sha256
        or profile.environment_sha256 != session.backend.environment_sha256
        or profile.evidence_class != session.backend.evidence_class
        or profile.session_sha256 != session.receipt_sha256
        or profile.warmup_receipt_sha256
        != session.warmup_receipt.receipt_sha256
        or session.arm_id != arm_id
        or session.settings_sha256 != generation_settings.digest
        or (profile.output_frames, profile.output_height, profile.output_width)
        != (
            generation_settings.frames,
            generation_settings.height,
            generation_settings.width,
        )
        or not attempts
        or len(successful) != 1
        or successful[0] is not attempts[-1]
        or profile.terminal_attempt_sha256 != attempts[-1].receipt_sha256
        or profile.output_sha256 != attempts[-1].output_sha256
        or profile.elapsed_ns != sum(row.elapsed_ns for row in attempts)
    ):
        raise ValueError("repair profile crossed case/session/workload/attempt evidence")
    return attempts


def _work_projection(work: "RepairWorkReceipt") -> dict[str, object]:
    return {
        "arm_id": work.arm_id,
        "arm_profile_sha256": work.arm_profile.receipt_sha256,
        "arm_session_sha256": work.arm_session.receipt_sha256,
        "baseline_forward_ns": work.baseline_forward_ns,
        "baseline_profile_sha256": work.baseline_profile.receipt_sha256,
        "baseline_session_sha256": work.baseline_session.receipt_sha256,
        "case_digest": work.case.digest,
        "compute_budget_sha256": work.compute_budget_sha256,
        "extra_compute_ns": work.extra_compute_ns,
        "plan_sha256": work.plan.receipt_sha256,
        "schema_version": "video-compression-repair-work/v2",
        "settings_sha256": work.generation_settings.digest,
    }


@dataclass(frozen=True, init=False)
class RepairWorkReceipt:
    """Work derived exclusively from real profile/session evidence."""

    plan: LocalizedRepairPlan
    case: GenerationCase
    generation_settings: GenerationSettings
    arm_id: str
    baseline_profile: RunProfile
    arm_profile: RunProfile
    baseline_session: ProfileSession
    arm_session: ProfileSession
    compute_budget_sha256: str
    baseline_forward_ns: int
    extra_compute_ns: int
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair work receipts must come from record_repair_work")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "RepairWorkReceipt":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("repair work factory token crossed")
        expected = set(cls.__dataclass_fields__) - {
            "compute_budget_sha256",
            "baseline_forward_ns",
            "extra_compute_ns",
            "artifact_sha256",
        }
        if set(fields) != expected:
            raise ValueError("repair work factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        baseline_ns = value.baseline_profile.elapsed_ns
        extra_ns = value.arm_profile.elapsed_ns - baseline_ns
        object.__setattr__(value, "baseline_forward_ns", baseline_ns)
        object.__setattr__(value, "extra_compute_ns", extra_ns)
        object.__setattr__(
            value,
            "compute_budget_sha256",
            canonical_sha256(
                {
                    "backend_sha256": value.baseline_profile.backend_sha256,
                    "baseline_profile_sha256": value.baseline_profile.receipt_sha256,
                    "case_digest": value.case.digest,
                    "extra_compute_ns": extra_ns,
                    "schema_version": "video-compression-repair-compute-budget/v2",
                    "settings_sha256": value.generation_settings.digest,
                }
            ),
        )
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_work_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def plan_sha256(self) -> str:
        return self.plan.receipt_sha256

    @property
    def case_digest(self) -> str:
        return self.case.digest

    @property
    def baseline_profile_sha256(self) -> str:
        return self.baseline_profile.receipt_sha256

    @property
    def arm_profile_sha256(self) -> str:
        return self.arm_profile.receipt_sha256

    @property
    def extra_forward_equivalents(self) -> float:
        return self.extra_compute_ns / self.baseline_forward_ns

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    def assert_integrity(self) -> None:
        if (
            not isinstance(self.plan, LocalizedRepairPlan)
            or not isinstance(self.case, GenerationCase)
            or not isinstance(self.generation_settings, GenerationSettings)
        ):
            raise TypeError("repair work lost plan/case/settings evidence")
        if type(self.arm_id) is not str or not self.arm_id:
            raise ValueError("repair work arm is unaddressed")
        self.plan.__post_init__()
        self.generation_settings.__post_init__()
        _validate_profile_source(
            self.baseline_profile,
            self.baseline_session,
            self.case,
            arm_id=self.baseline_profile.arm_id,
            generation_settings=self.generation_settings,
        )
        _validate_profile_source(
            self.arm_profile,
            self.arm_session,
            self.case,
            arm_id=self.arm_id,
            generation_settings=self.generation_settings,
        )
        expected_extra = self.arm_profile.elapsed_ns - self.baseline_profile.elapsed_ns
        expected_budget = canonical_sha256(
            {
                "backend_sha256": self.baseline_profile.backend_sha256,
                "baseline_profile_sha256": self.baseline_profile.receipt_sha256,
                "case_digest": self.case.digest,
                "extra_compute_ns": expected_extra,
                "schema_version": "video-compression-repair-compute-budget/v2",
                "settings_sha256": self.generation_settings.digest,
            }
        )
        if (
            self.plan.case_seed != self.case.seed
            or self.plan.initial_latent_sha256 != self.case.initial_latent_sha256
            or self.plan.prompt_sha256 != self.case.prompt_sha256
            or self.plan.settings_sha256 != self.generation_settings.digest
            or self.case.settings_sha256 != self.generation_settings.digest
            or self.baseline_profile.arm_id != "dense_baseline"
            or self.baseline_session.arm_id != "dense_baseline"
            or self.baseline_profile.receipt_sha256 == self.arm_profile.receipt_sha256
            or self.baseline_profile.backend_sha256 != self.arm_profile.backend_sha256
            or self.baseline_profile.environment_sha256
            != self.arm_profile.environment_sha256
            or self.baseline_profile.evidence_class != self.arm_profile.evidence_class
            or type(self.baseline_forward_ns) is not int
            or self.baseline_forward_ns != self.baseline_profile.elapsed_ns
            or self.baseline_forward_ns <= 0
            or type(self.extra_compute_ns) is not int
            or self.extra_compute_ns != expected_extra
            or self.extra_compute_ns < 0
            or self.compute_budget_sha256 != expected_budget
            or canonical_sha256(_work_projection(self))
            != require_sha256(self.artifact_sha256, "repair work artifact")
        ):
            raise ValueError("repair work crossed exact profile/session/derived timing evidence")


def record_repair_work(
    plan: LocalizedRepairPlan,
    case: GenerationCase,
    *,
    arm_id: str,
    baseline_profile: RunProfile,
    arm_profile: RunProfile,
    baseline_session: ProfileSession,
    arm_session: ProfileSession,
    generation_settings: GenerationSettings,
) -> RepairWorkReceipt:
    """Derive absolute extra work from exact E2E profiles; no time/hash inputs."""

    return RepairWorkReceipt._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        plan=plan,
        case=case,
        generation_settings=generation_settings,
        arm_id=arm_id,
        baseline_profile=baseline_profile,
        arm_profile=arm_profile,
        baseline_session=baseline_session,
        arm_session=arm_session,
    )


def record_repair_estimator_output(
    plan: LocalizedRepairPlan,
    case: GenerationCase,
    estimator_work: RepairWorkReceipt,
    *,
    damaged_activation: np.ndarray,
    coefficients: np.ndarray,
) -> RepairEstimatorOutput:
    """Seal estimator arrays against the exact profiled repair workload.

    The address and implementation identity are derived from the frozen plan
    and retained workload. Callers cannot substitute hashes, address scalars,
    or oracle-access declarations.
    """

    return RepairEstimatorOutput._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        plan=plan,
        case=case,
        estimator_work=estimator_work,
        damaged_activation=damaged_activation,
        coefficients=coefficients,
    )


def _arm_trace_projection(result: "RepairArmResult") -> dict[str, object]:
    return {
        "arm": result.arm,
        "case_digest": result.case.digest,
        "decoded_output_sha256": result.decoded_video.receipt_sha256,
        "estimator_output_sha256": (
            None
            if result.estimator_output is None
            else result.estimator_output.receipt_sha256
        ),
        "localized_output_sha256": (
            None
            if result.localized_result is None
            else result.localized_result.receipt_sha256
        ),
        "schema_version": "video-compression-repair-arm-execution/v2",
        "work_sha256": result.work.receipt_sha256,
    }


def _arm_projection(result: "RepairArmResult") -> dict[str, object]:
    return {
        "arm": result.arm,
        "case_digest": result.case.digest,
        "decoded_output_sha256": result.decoded_video.receipt_sha256,
        "execution_trace_sha256": result.execution_trace_sha256,
        "plan_sha256": result.plan.receipt_sha256,
        "regeneration_count": result.regeneration_count,
        "schema_version": "video-compression-repair-arm-result/v2",
        "score_evidence_sha256": result.score_evidence.receipt_sha256,
        "work_sha256": result.work.receipt_sha256,
    }


@dataclass(frozen=True, init=False)
class RepairArmResult:
    """One arm joined to exact runtime, output, and evaluator evidence."""

    plan: LocalizedRepairPlan
    case: GenerationCase
    work: RepairWorkReceipt
    decoded_video: DecodedVideoArtifact
    score_evidence: RepairScoreEvidence
    estimator_output: RepairEstimatorOutput | None
    localized_result: LocalizedRepairResult | None
    execution_trace_sha256: str
    regeneration_count: int
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair arm results must come from record_repair_arm_result")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "RepairArmResult":
        if _token is not _REPAIR_EVIDENCE_FACTORY_TOKEN:
            raise TypeError("repair arm-result factory token crossed")
        expected = set(cls.__dataclass_fields__) - {
            "execution_trace_sha256",
            "regeneration_count",
            "artifact_sha256",
        }
        if set(fields) != expected:
            raise ValueError("repair arm-result factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "execution_trace_sha256",
            canonical_sha256(_arm_trace_projection(value)),
        )
        object.__setattr__(
            value,
            "regeneration_count",
            max(len(value.work.arm_session.attempts_for(value.case)) - 1, 0),
        )
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_arm_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def arm(self) -> str:
        return self.work.arm_id

    @property
    def plan_sha256(self) -> str:
        return self.plan.receipt_sha256

    @property
    def case_digest(self) -> str:
        return self.case.digest

    @property
    def estimator_output_sha256(self) -> str | None:
        return (
            None
            if self.estimator_output is None
            else self.estimator_output.receipt_sha256
        )

    @property
    def localized_output_sha256(self) -> str | None:
        return (
            None
            if self.localized_result is None
            else self.localized_result.receipt_sha256
        )

    @property
    def decoded_output_sha256(self) -> str:
        return self.decoded_video.receipt_sha256

    @property
    def evaluator_contract_sha256(self) -> str:
        return self.score_evidence.evaluator_contract_sha256

    @property
    def rubric_sha256(self) -> str:
        return self.score_evidence.rubric_sha256

    @property
    def score_receipt_sha256(self) -> str:
        return self.score_evidence.receipt_sha256

    @property
    def identity(self) -> float:
        return float(self.score_evidence.scores["identity"])

    @property
    def motion(self) -> float:
        return float(self.score_evidence.scores["motion"])

    @property
    def prompt_detail(self) -> float:
        return float(self.score_evidence.scores["prompt_detail"])

    @property
    def temporal_coherence(self) -> float:
        return float(self.score_evidence.scores["temporal_coherence"])

    @property
    def extra_forward_equivalents(self) -> float:
        return self.work.extra_forward_equivalents

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    def assert_integrity(self) -> None:
        if (
            not isinstance(self.plan, LocalizedRepairPlan)
            or not isinstance(self.case, GenerationCase)
            or not isinstance(self.work, RepairWorkReceipt)
            or not isinstance(self.decoded_video, DecodedVideoArtifact)
            or not isinstance(self.score_evidence, RepairScoreEvidence)
        ):
            raise TypeError("repair arm result lost typed provenance")
        self.plan.__post_init__()
        self.case.__post_init__()
        self.work.assert_integrity()
        self.decoded_video.assert_integrity()
        self.score_evidence.assert_integrity()
        attempts = self.work.arm_session.attempts_for(self.case)
        expected_regenerations = max(len(attempts) - 1, 0)
        if (
            self.work.plan.receipt_sha256 != self.plan.receipt_sha256
            or self.work.case.digest != self.case.digest
            or self.work.arm_profile.output_sha256
            != self.decoded_video.receipt_sha256
            or self.score_evidence.case.digest != self.case.digest
            or self.score_evidence.decoded_video.receipt_sha256
            != self.decoded_video.receipt_sha256
            or self.score_evidence.generation_settings.digest
            != self.work.generation_settings.digest
            or type(self.regeneration_count) is not int
            or self.regeneration_count != expected_regenerations
        ):
            raise ValueError("repair arm crossed case/profile/output/score evidence")
        if self.arm == "localized_shannon_repair":
            if not isinstance(self.estimator_output, RepairEstimatorOutput) or not isinstance(
                self.localized_result, LocalizedRepairResult
            ):
                raise TypeError("Shannon arm needs exact estimator/localized evidence")
            self.estimator_output.assert_integrity()
            self.localized_result.__post_init__()
            if (
                self.estimator_output.plan_sha256 != self.plan.receipt_sha256
                or self.estimator_output.case_digest != self.case.digest
                or self.estimator_output.estimator_work_receipt_sha256
                != self.work.receipt_sha256
                or self.localized_result.plan_sha256 != self.plan.receipt_sha256
                or self.localized_result.estimator_output_sha256
                != self.estimator_output.receipt_sha256
            ):
                raise ValueError("Shannon arm crossed estimator/work/localized evidence")
        elif self.estimator_output is not None or self.localized_result is not None:
            raise ValueError("repair controls cannot carry Shannon-only evidence")
        if (
            canonical_sha256(_arm_trace_projection(self))
            != require_sha256(self.execution_trace_sha256, "repair execution trace")
            or canonical_sha256(_arm_projection(self))
            != require_sha256(self.artifact_sha256, "repair arm artifact")
        ):
            raise ValueError("repair arm crossed its derived execution/artifact receipt")


def record_repair_arm_result(
    plan: LocalizedRepairPlan,
    case: GenerationCase,
    work: RepairWorkReceipt,
    decoded_video: DecodedVideoArtifact,
    score_evidence: RepairScoreEvidence,
    *,
    estimator_output: RepairEstimatorOutput | None = None,
    localized_result: LocalizedRepairResult | None = None,
) -> RepairArmResult:
    """Join runtime/output/score sources; no score, hash, or regeneration inputs."""

    return RepairArmResult._create(
        _token=_REPAIR_EVIDENCE_FACTORY_TOKEN,
        plan=plan,
        case=case,
        work=work,
        decoded_video=decoded_video,
        score_evidence=score_evidence,
        estimator_output=estimator_output,
        localized_result=localized_result,
    )


_EXPECTED_REPAIR_ARMS = (
    "localized_shannon_repair",
    "no_repair",
    "matched_random_local_repair",
    "dimension_matched_off_basis",
    "equal_compute_refinement",
)


def authorize_repair(
    plan: LocalizedRepairPlan,
    case: GenerationCase,
    repair: RepairArmResult,
    no_repair_control: RepairArmResult,
    matched_random_control: RepairArmResult,
    off_basis_control: RepairArmResult,
    equal_compute_control: RepairArmResult,
    *,
    generation_settings: GenerationSettings,
    calibration_b_partition: RepairCalibrationBPartition,
) -> tuple[bool, tuple[str, ...]]:
    """Replay exact sources and require Shannon repair to beat equal work."""

    failures: list[str] = []
    if not isinstance(generation_settings, GenerationSettings):
        raise TypeError("repair authorization needs exact GenerationSettings")
    if not isinstance(calibration_b_partition, RepairCalibrationBPartition):
        raise TypeError("repair authorization needs a typed Calibration-B partition")
    generation_settings.__post_init__()
    calibration_b_partition.assert_integrity()
    if not isinstance(case, GenerationCase) or not isinstance(plan, LocalizedRepairPlan):
        raise TypeError("repair authorization needs typed case/plan evidence")
    case.__post_init__()
    plan.__post_init__()
    arms = (
        repair,
        no_repair_control,
        matched_random_control,
        off_basis_control,
        equal_compute_control,
    )
    if any(not isinstance(row, RepairArmResult) for row in arms):
        raise TypeError("repair authorization needs factory-produced arm results")
    for row in arms:
        row.assert_integrity()
    if (
        case.digest not in {row.digest for row in calibration_b_partition.cases}
        or calibration_b_partition.settings_sha256 != generation_settings.digest
        or case.settings_sha256 != generation_settings.digest
        or plan.case_seed != case.seed
        or plan.initial_latent_sha256 != case.initial_latent_sha256
        or plan.prompt_sha256 != case.prompt_sha256
        or plan.negative_prompt_sha256 != generation_settings.negative_prompt_sha256
        or plan.scheduler_sha256 != scheduler_trajectory_sha256(generation_settings)
        or plan.settings_sha256 != generation_settings.digest
    ):
        failures.append("repair plan/results crossed exact case/partition/settings identity")
    if tuple(row.arm for row in arms) != _EXPECTED_REPAIR_ARMS:
        failures.append("repair arms do not contain the four frozen controls")
    if any(
        row.case.digest != case.digest
        or row.plan.receipt_sha256 != plan.receipt_sha256
        for row in arms
    ):
        failures.append("repair arms crossed their exact case or frozen plan")
    if (
        len({row.work.baseline_profile.receipt_sha256 for row in arms}) != 1
        or len({row.work.baseline_session.receipt_sha256 for row in arms}) != 1
        or len({row.work.baseline_forward_ns for row in arms}) != 1
    ):
        failures.append("repair arms do not share one typed baseline profile/session")
    paid_arms = (repair, matched_random_control, off_basis_control, equal_compute_control)
    if (
        no_repair_control.work.extra_compute_ns != 0
        or repair.work.extra_compute_ns <= 0
        or len({row.work.extra_compute_ns for row in paid_arms}) != 1
        or len({row.work.compute_budget_sha256 for row in paid_arms}) != 1
    ):
        failures.append("repair/equal-work controls crossed derived absolute work")
    if len({row.work.arm_profile.receipt_sha256 for row in arms}) != len(arms):
        failures.append("repair controls reused a runtime profile")
    if (
        len({row.work.arm_session.workload.receipt_sha256 for row in arms})
        != len(arms)
        or len({row.work.arm_session.workload.method_sha256 for row in arms})
        != len(arms)
    ):
        failures.append("repair controls reused a runtime workload or method")
    if len({row.execution_trace_sha256 for row in arms}) != len(arms):
        failures.append("repair controls reused a derived execution trace")
    if repair.decoded_output_sha256 == equal_compute_control.decoded_output_sha256:
        failures.append("identical decoded output cannot claim a repair advantage")
    if (
        len({row.evaluator_contract_sha256 for row in arms}) != 1
        or len({row.rubric_sha256 for row in arms}) != 1
        or len({row.score_evidence.evaluator_workload.receipt_sha256 for row in arms})
        != 1
    ):
        failures.append("repair controls crossed exact evaluator workload or rubric")
    for row in arms:
        if row.regeneration_count != 0:
            failures.append(f"{row.arm} performed regeneration")
        if row.arm != "no_repair" and (
            row.extra_forward_equivalents
            > plan.max_extra_forward_equivalents + 1e-12
        ):
            failures.append(f"{row.arm} exceeded the frozen work budget")
    if any(step >= generation_settings.steps for step in plan.selected_steps):
        failures.append("repair step lies outside the frozen denoising trajectory")
    for metric in QUALITY_METRICS:
        if getattr(repair, metric) < (
            getattr(equal_compute_control, metric) + REPAIR_MINIMUM_METRIC_GAIN
        ):
            failures.append(f"repair did not beat equal-compute control on {metric}")
    return not failures, tuple(failures)


def _decision_projection(decision: "RepairAuthorizationDecision") -> dict[str, object]:
    return {
        "calibration_b_partition_sha256": (
            decision.calibration_b_partition_sha256
        ),
        "candidate_method_sha256": decision.candidate_method_sha256,
        "case_digest": decision.case.digest,
        "equal_compute_control_sha256": (
            decision.equal_compute_control.receipt_sha256
        ),
        "failures": decision.failures,
        "generation_settings_sha256": decision.generation_settings.digest,
        "matched_random_control_sha256": (
            decision.matched_random_control.receipt_sha256
        ),
        "no_repair_control_sha256": decision.no_repair_control.receipt_sha256,
        "off_basis_control_sha256": decision.off_basis_control.receipt_sha256,
        "passed": decision.passed,
        "plan_sha256": decision.plan.receipt_sha256,
        "repair_result_sha256": decision.repair.receipt_sha256,
        "schema_version": "video-compression-repair-decision/v2",
    }


@dataclass(frozen=True, init=False)
class RepairAuthorizationDecision:
    """Replayable per-case decision retaining every original typed source."""

    plan: LocalizedRepairPlan
    case: GenerationCase
    repair: RepairArmResult
    no_repair_control: RepairArmResult
    matched_random_control: RepairArmResult
    off_basis_control: RepairArmResult
    equal_compute_control: RepairArmResult
    generation_settings: GenerationSettings
    calibration_b_partition: RepairCalibrationBPartition
    candidate_method_sha256: str
    passed: bool
    failures: tuple[str, ...]
    evidence_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair decisions must come from decide_repair_authorization")

    @classmethod
    def _from_evidence(
        cls, *, _token: object, **fields: object
    ) -> "RepairAuthorizationDecision":
        if _token is not _REPAIR_DECISION_FACTORY_TOKEN:
            raise TypeError("repair-decision factory token crossed")
        expected = set(cls.__dataclass_fields__) - {
            "candidate_method_sha256",
            "evidence_sha256",
        }
        if set(fields) != expected:
            raise ValueError("repair-decision factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "candidate_method_sha256",
            value.repair.work.arm_session.workload.method_sha256,
        )
        object.__setattr__(
            value,
            "evidence_sha256",
            canonical_sha256(_decision_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def settings_sha256(self) -> str:
        return self.generation_settings.digest

    @property
    def case_digest(self) -> str:
        return self.case.digest

    @property
    def prompt_group_id(self) -> str:
        return self.case.prompt_group_id

    @property
    def replicate_index(self) -> int:
        return self.case.replicate_index

    @property
    def plan_sha256(self) -> str:
        return self.plan.receipt_sha256

    @property
    def localized_output_sha256(self) -> str:
        assert self.repair.localized_result is not None
        return self.repair.localized_result.receipt_sha256

    @property
    def repair_result_sha256(self) -> str:
        return self.repair.receipt_sha256

    @property
    def no_repair_control_sha256(self) -> str:
        return self.no_repair_control.receipt_sha256

    @property
    def matched_random_control_sha256(self) -> str:
        return self.matched_random_control.receipt_sha256

    @property
    def off_basis_control_sha256(self) -> str:
        return self.off_basis_control.receipt_sha256

    @property
    def equal_compute_control_sha256(self) -> str:
        return self.equal_compute_control.receipt_sha256

    @property
    def estimator_output(self) -> RepairEstimatorOutput:
        assert self.repair.estimator_output is not None
        return self.repair.estimator_output

    @property
    def localized_result(self) -> LocalizedRepairResult:
        assert self.repair.localized_result is not None
        return self.repair.localized_result

    @property
    def evaluator_contract_sha256(self) -> str:
        return self.repair.evaluator_contract_sha256

    @property
    def rubric_sha256(self) -> str:
        return self.repair.rubric_sha256

    @property
    def calibration_b_partition_sha256(self) -> str:
        return self.calibration_b_partition.manifest_sha256

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.evidence_sha256

    def assert_integrity(self) -> None:
        typed = (
            (self.plan, LocalizedRepairPlan),
            (self.case, GenerationCase),
            (self.repair, RepairArmResult),
            (self.no_repair_control, RepairArmResult),
            (self.matched_random_control, RepairArmResult),
            (self.off_basis_control, RepairArmResult),
            (self.equal_compute_control, RepairArmResult),
            (self.generation_settings, GenerationSettings),
            (self.calibration_b_partition, RepairCalibrationBPartition),
        )
        if any(not isinstance(value, expected) for value, expected in typed):
            raise TypeError("repair decision lost its original typed evidence")
        require_sha256(self.candidate_method_sha256, "repair candidate method")
        require_sha256(self.evidence_sha256, "repair decision evidence")
        if self.candidate_method_sha256 != (
            self.repair.work.arm_session.workload.method_sha256
        ):
            raise ValueError("repair candidate method crossed exact runtime workload")
        recomputed_passed, recomputed_failures = authorize_repair(
            self.plan,
            self.case,
            self.repair,
            self.no_repair_control,
            self.matched_random_control,
            self.off_basis_control,
            self.equal_compute_control,
            generation_settings=self.generation_settings,
            calibration_b_partition=self.calibration_b_partition,
        )
        if (
            type(self.passed) is not bool
            or self.passed != recomputed_passed
            or self.failures != recomputed_failures
            or self.passed == bool(self.failures)
        ):
            raise ValueError("repair authorization crossed replayed source evidence")
        if canonical_sha256(_decision_projection(self)) != self.evidence_sha256:
            raise ValueError("repair decision crossed its evidence receipt")


def decide_repair_authorization(
    plan: LocalizedRepairPlan,
    case: GenerationCase,
    repair: RepairArmResult,
    no_repair_control: RepairArmResult,
    matched_random_control: RepairArmResult,
    off_basis_control: RepairArmResult,
    equal_compute_control: RepairArmResult,
    *,
    generation_settings: GenerationSettings,
    calibration_b_partition: RepairCalibrationBPartition,
) -> RepairAuthorizationDecision:
    passed, failures = authorize_repair(
        plan,
        case,
        repair,
        no_repair_control,
        matched_random_control,
        off_basis_control,
        equal_compute_control,
        generation_settings=generation_settings,
        calibration_b_partition=calibration_b_partition,
    )
    return RepairAuthorizationDecision._from_evidence(
        _token=_REPAIR_DECISION_FACTORY_TOKEN,
        plan=plan,
        case=case,
        repair=repair,
        no_repair_control=no_repair_control,
        matched_random_control=matched_random_control,
        off_basis_control=off_basis_control,
        equal_compute_control=equal_compute_control,
        generation_settings=generation_settings,
        calibration_b_partition=calibration_b_partition,
        passed=passed,
        failures=failures,
    )


def _program_case_projection(row: "RepairProgramCaseEvidence") -> dict[str, object]:
    return {
        "arm_output_receipts": row.arm_output_receipts,
        "arm_profile_receipts": row.arm_profile_receipts,
        "arm_score_receipts": row.arm_score_receipts,
        "case_digest": row.case_digest,
        "case_id": row.case_id,
        "decision_sha256": row.decision_sha256,
        "initial_latent_sha256": row.initial_latent_sha256,
        "prompt_group_id": row.prompt_group_id,
        "prompt_id": row.prompt_id,
        "prompt_sha256": row.prompt_sha256,
        "replicate_index": row.replicate_index,
        "schema_version": "video-compression-repair-program-case/v2",
        "seed": row.seed,
    }


@dataclass(frozen=True, init=False)
class RepairProgramCaseEvidence:
    case_id: str
    case_digest: str
    prompt_id: str
    prompt_group_id: str
    prompt_sha256: str
    seed: int
    replicate_index: int
    initial_latent_sha256: str
    decision_sha256: str
    arm_profile_receipts: tuple[str, ...]
    arm_output_receipts: tuple[str, ...]
    arm_score_receipts: tuple[str, ...]
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair program case evidence is factory-only")

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "RepairProgramCaseEvidence":
        if _token is not _REPAIR_PROGRAM_FACTORY_TOKEN:
            raise TypeError("repair-program case factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("repair-program case factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_program_case_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if any(
            type(value) is not str or not value
            for value in (self.case_id, self.prompt_id, self.prompt_group_id)
        ):
            raise ValueError("repair-program case evidence is unaddressed")
        for name in (
            "case_digest",
            "prompt_sha256",
            "initial_latent_sha256",
            "decision_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("repair-program case seed is invalid")
        if type(self.replicate_index) is not int or self.replicate_index not in (0, 1):
            raise ValueError("repair-program replicate must be zero or one")
        for receipts in (
            self.arm_profile_receipts,
            self.arm_output_receipts,
            self.arm_score_receipts,
        ):
            if len(receipts) != 5:
                raise ValueError("repair-program case needs all five arm receipts")
            for receipt in receipts:
                require_sha256(receipt, "repair-program arm evidence")
        if len(set(self.arm_profile_receipts)) != 5:
            raise ValueError("repair-program case needs five unique runtime profiles")
        if canonical_sha256(_program_case_projection(self)) != require_sha256(
            self.artifact_sha256, "repair-program case artifact"
        ):
            raise ValueError("repair-program case evidence crossed its source receipts")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def _decision_sort_key(
    row: RepairAuthorizationDecision,
) -> tuple[str, int, str]:
    return row.prompt_group_id, row.replicate_index, row.case.case_id


def _validated_h1_repair_roster(
    h1: H1Decision,
    partition: RepairCalibrationBPartition,
) -> tuple[GenerationCase, ...]:
    """Recover the one exact 8x2 case roster witnessed across H1 proposals."""

    if not isinstance(h1, H1Decision) or h1.passed is not True:
        raise ValueError("repair program requires the exact passing H1 decision")
    if not isinstance(partition, RepairCalibrationBPartition):
        raise TypeError("repair program lost its typed case manifest")
    h1.__post_init__()
    partition.assert_integrity()
    address_cases: dict[tuple[str, int], dict[str, GenerationCase]] = {}
    for observation in h1.calibration_b_observations:
        observation.assert_integrity()
        for pair in observation.causal_pair_evidence:
            case = pair.case
            address = (case.prompt_group_id, case.replicate_index)
            address_cases.setdefault(address, {})[case.digest] = case
    if (
        len(address_cases) != 16
        or any(len(rows) != 1 for rows in address_cases.values())
    ):
        raise ValueError(
            "H1 proposals do not share one exact 8x2 Calibration-B case roster"
        )
    h1_cases = tuple(
        next(iter(rows.values()))
        for _address, rows in sorted(address_cases.items())
    )
    ordered = _validated_calibration_b_cases(
        h1_cases, partition.generation_settings
    )
    if (
        tuple(case.digest for case in ordered)
        != tuple(case.digest for case in partition.cases)
        or h1.settings_sha256 != partition.settings_sha256
        or h1.calibration_b_group_ids
        != tuple(sorted({case.prompt_group_id for case in ordered}))
        or any(
            observation.partition_sha256
            != h1.calibration_b_partition_sha256
            for observation in h1.calibration_b_observations
        )
    ):
        raise ValueError(
            "repair manifest crossed H1 partition/settings/groups/exact cases"
        )
    return ordered


def _program_plan_row(row: RepairAuthorizationDecision) -> tuple[object, ...]:
    return (
        row.plan.negative_prompt_sha256,
        row.plan.scheduler_sha256,
        row.plan.basis_sha256,
        row.plan.estimator_sha256,
        row.plan.token_mask_sha256,
        row.plan.settings_sha256,
        row.plan.selected_steps,
        row.plan.selected_modules,
        row.plan.max_extra_forward_equivalents,
        row.candidate_method_sha256,
    )


def _validated_program_decisions(
    decisions: tuple[RepairAuthorizationDecision, ...],
) -> tuple[tuple[RepairAuthorizationDecision, ...], tuple[object, ...]]:
    rows = tuple(decisions)
    if len(rows) != 16:
        raise ValueError("repair program needs all 16 Calibration-B case decisions")
    if any(not isinstance(row, RepairAuthorizationDecision) for row in rows):
        raise TypeError("repair program needs original typed case decisions")
    for row in rows:
        row.assert_integrity()
    ordered = tuple(sorted(rows, key=_decision_sort_key))
    first = ordered[0]
    if any(
        not row.passed
        or row.candidate_method_sha256 != first.candidate_method_sha256
        or row.settings_sha256 != first.settings_sha256
        or row.calibration_b_partition.receipt_sha256
        != first.calibration_b_partition.receipt_sha256
        or row.evaluator_contract_sha256 != first.evaluator_contract_sha256
        or row.rubric_sha256 != first.rubric_sha256
        for row in ordered
    ):
        raise ValueError("repair program case decisions crossed source custody")
    expected_case_digests = tuple(case.digest for case in first.calibration_b_partition.cases)
    if tuple(row.case.digest for row in ordered) != expected_case_digests:
        raise ValueError("repair decisions do not cover the exact Calibration-B roster")
    plan_rows = tuple(_program_plan_row(row) for row in ordered)
    if len(set(plan_rows)) != 1:
        raise ValueError("repair program crossed its frozen plan/runtime method")
    return ordered, plan_rows[0]


def _case_evidence(
    rows: tuple[RepairAuthorizationDecision, ...],
) -> tuple[RepairProgramCaseEvidence, ...]:
    evidence = []
    for row in rows:
        arms = (
            row.repair,
            row.no_repair_control,
            row.matched_random_control,
            row.off_basis_control,
            row.equal_compute_control,
        )
        evidence.append(
            RepairProgramCaseEvidence._create(
                _token=_REPAIR_PROGRAM_FACTORY_TOKEN,
                case_id=row.case.case_id,
                case_digest=row.case.digest,
                prompt_id=row.case.prompt_id,
                prompt_group_id=row.case.prompt_group_id,
                prompt_sha256=row.case.prompt_sha256,
                seed=row.case.seed,
                replicate_index=row.case.replicate_index,
                initial_latent_sha256=str(row.case.initial_latent_sha256),
                decision_sha256=row.receipt_sha256,
                arm_profile_receipts=tuple(
                    arm.work.arm_profile.receipt_sha256 for arm in arms
                ),
                arm_output_receipts=tuple(
                    arm.decoded_video.receipt_sha256 for arm in arms
                ),
                arm_score_receipts=tuple(
                    arm.score_evidence.receipt_sha256 for arm in arms
                ),
            )
        )
    return tuple(evidence)


def _program_projection(program: "RepairProgramAuthorization") -> dict[str, object]:
    return {
        "calibration_b_case_digests": program.calibration_b_case_digests,
        "calibration_b_group_ids": program.calibration_b_group_ids,
        "calibration_b_case_roster_sha256": (
            program.calibration_b_case_roster_sha256
        ),
        "calibration_b_partition_sha256": (
            program.calibration_b_partition_sha256
        ),
        "candidate_method_sha256": program.candidate_method_sha256,
        "case_decision_receipts": tuple(
            row.receipt_sha256 for row in program.case_decisions
        ),
        "case_evidence_receipts": tuple(
            row.receipt_sha256 for row in program.case_evidence
        ),
        "evaluator_contract_sha256": program.evaluator_contract_sha256,
        "h1_decision_sha256": program.h1.receipt_sha256,
        "passed": program.passed,
        "program_plan_sha256": program.program_plan_sha256,
        "repair_case_manifest_sha256": program.repair_case_manifest_sha256,
        "rubric_sha256": program.rubric_sha256,
        "schema_version": "video-compression-repair-program/v2",
        "settings_sha256": program.settings_sha256,
    }


@dataclass(frozen=True, init=False)
class RepairProgramAuthorization:
    """Factory aggregate produced only after replaying the exact 8x2 source bank."""

    case_decisions: tuple[RepairAuthorizationDecision, ...]
    case_evidence: tuple[RepairProgramCaseEvidence, ...]
    calibration_b_partition: RepairCalibrationBPartition
    h1: H1Decision
    candidate_method_sha256: str
    settings_sha256: str
    calibration_b_partition_sha256: str
    calibration_b_group_ids: tuple[str, ...]
    calibration_b_case_digests: tuple[str, ...]
    evaluator_contract_sha256: str
    rubric_sha256: str
    calibration_b_case_roster_sha256: str
    repair_case_manifest_sha256: str
    program_plan_sha256: str
    passed: bool
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("repair programs must come from authorize_repair_program")

    def __post_init__(self) -> None:
        """Compatibility hook for the final candidate authorization replay."""

        self.assert_integrity()

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "RepairProgramAuthorization":
        if _token is not _REPAIR_PROGRAM_FACTORY_TOKEN:
            raise TypeError("repair-program factory token crossed")
        expected = set(cls.__dataclass_fields__) - {
            "candidate_method_sha256",
            "settings_sha256",
            "calibration_b_partition_sha256",
            "calibration_b_group_ids",
            "calibration_b_case_digests",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "calibration_b_case_roster_sha256",
            "repair_case_manifest_sha256",
            "program_plan_sha256",
            "passed",
            "artifact_sha256",
        }
        if set(fields) != expected:
            raise ValueError("repair-program factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        first = value.case_decisions[0]
        _, plan_row = _validated_program_decisions(value.case_decisions)
        h1_cases = _validated_h1_repair_roster(
            value.h1, value.calibration_b_partition
        )
        object.__setattr__(
            value, "candidate_method_sha256", first.candidate_method_sha256
        )
        object.__setattr__(value, "settings_sha256", value.h1.settings_sha256)
        object.__setattr__(
            value,
            "calibration_b_partition_sha256",
            value.h1.calibration_b_partition_sha256,
        )
        object.__setattr__(
            value,
            "calibration_b_group_ids",
            value.h1.calibration_b_group_ids,
        )
        object.__setattr__(
            value,
            "calibration_b_case_digests",
            tuple(case.digest for case in h1_cases),
        )
        object.__setattr__(
            value, "evaluator_contract_sha256", first.evaluator_contract_sha256
        )
        object.__setattr__(value, "rubric_sha256", first.rubric_sha256)
        object.__setattr__(
            value,
            "calibration_b_case_roster_sha256",
            canonical_sha256(
                {
                    "calibration_b_cases": tuple(
                        _case_roster_row(case) for case in h1_cases
                    )
                }
            ),
        )
        object.__setattr__(
            value,
            "repair_case_manifest_sha256",
            value.calibration_b_partition.manifest_sha256,
        )
        object.__setattr__(
            value,
            "program_plan_sha256",
            canonical_sha256({"repair_program_plan": plan_row}),
        )
        object.__setattr__(value, "passed", True)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_program_projection(value)),
        )
        value.assert_integrity()
        return value

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    def assert_integrity(self) -> None:
        if (
            not isinstance(self.calibration_b_partition, RepairCalibrationBPartition)
            or not isinstance(self.h1, H1Decision)
        ):
            raise TypeError("repair program lost typed H1/Calibration-B evidence")
        self.calibration_b_partition.assert_integrity()
        h1_cases = _validated_h1_repair_roster(
            self.h1, self.calibration_b_partition
        )
        decisions, plan_row = _validated_program_decisions(self.case_decisions)
        if self.case_decisions != decisions:
            raise ValueError("repair-program decisions are not in canonical case order")
        expected_evidence = _case_evidence(decisions)
        if (
            self.case_evidence != expected_evidence
            or any(
                not isinstance(row, RepairProgramCaseEvidence)
                for row in self.case_evidence
            )
        ):
            raise ValueError("repair-program summaries crossed original decisions")
        for row in self.case_evidence:
            row.assert_integrity()
        first = decisions[0]
        if (
            type(self.passed) is not bool
            or self.passed is not True
            or self.candidate_method_sha256 != first.candidate_method_sha256
            or self.settings_sha256 != first.settings_sha256
            or self.calibration_b_partition_sha256
            != self.h1.calibration_b_partition_sha256
            or self.calibration_b_group_ids != self.h1.calibration_b_group_ids
            or self.calibration_b_case_digests
            != tuple(case.digest for case in h1_cases)
            or self.evaluator_contract_sha256 != first.evaluator_contract_sha256
            or self.rubric_sha256 != first.rubric_sha256
            or self.calibration_b_case_roster_sha256
            != canonical_sha256(
                {
                    "calibration_b_cases": tuple(
                        _case_roster_row(case) for case in h1_cases
                    )
                }
            )
            or self.repair_case_manifest_sha256
            != self.calibration_b_partition.manifest_sha256
            or self.program_plan_sha256
            != canonical_sha256({"repair_program_plan": plan_row})
            or canonical_sha256(_program_projection(self))
            != require_sha256(self.artifact_sha256, "repair program artifact")
        ):
            raise ValueError("repair program crossed exact source-derived fields")


def authorize_repair_program(
    case_decisions: tuple[RepairAuthorizationDecision, ...],
    *,
    h1: H1Decision,
) -> RepairProgramAuthorization:
    rows, _plan_row = _validated_program_decisions(tuple(case_decisions))
    partition = rows[0].calibration_b_partition
    _validated_h1_repair_roster(h1, partition)
    return RepairProgramAuthorization._create(
        _token=_REPAIR_PROGRAM_FACTORY_TOKEN,
        case_decisions=rows,
        case_evidence=_case_evidence(rows),
        calibration_b_partition=partition,
        h1=h1,
    )
