"""Deterministic spatial/temporal token-fold laws.

These routines prove mechanics and custody, not speed.  A fold is only a
candidate until an implementation physically shortens the Motif sequence and
passes the end-to-end wall-clock gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .anatomy import H1Decision
from .cases import GenerationCase
from .custody import canonical_sha256, parse_canonical_json, require_sha256
from .interventions import CausalCell, CausalRole, CausalRoleDecision


H2_GROUPS = 8
H2_BOOTSTRAP_DRAWS = 10_000
H2_BOOTSTRAP_SEED = 890_740
H2_CASES = 16
H2_COMPARISON_SCHEMA = "video-compression-h2-comparison/v2"
H2_CASE_EVIDENCE_SCHEMA = "video-compression-h2-case-evidence/v1"
H2_SCORE_SCHEMA = "video-compression-h2-quality-score/v1"
H2_WORK_SCHEMA = "video-compression-h2-work/v2"
H2_EXACT_WORK_SCHEMA = "video-compression-h2-exact-work/v2"
H2_WORK_FORMULA_VERSION = (
    "video-compression-h2-work/source-plus-retained-token-width-cartesian/v1"
)
H2_MOTIF_HIDDEN_WIDTH = 1_536
H2_QUALITY_METRICS = ("identity", "motion", "prompt_detail", "temporal_coherence")
H2_CANDIDATE_ARM = "candidate_fold"
H2_MATCHED_RANDOM_ARM = "matched_random_fold"
H2_COMPACT_TRACE_SCHEMA = "video-compression-compact-execution/v2"
H2_METHOD_SCHEMA = "video-compression-fold-method/v1"


@dataclass(frozen=True)
class TokenGrid:
    frames: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if any(type(item) is not int or item <= 0 for item in (self.frames, self.height, self.width)):
            raise ValueError("token grid dimensions must be positive integers")

    @property
    def size(self) -> int:
        return self.frames * self.height * self.width

    def flat_index(self, frame: int, row: int, column: int) -> int:
        if not (0 <= frame < self.frames and 0 <= row < self.height and 0 <= column < self.width):
            raise IndexError("token coordinate outside grid")
        return (frame * self.height + row) * self.width + column


@dataclass(frozen=True)
class FoldGroup:
    source_indices: tuple[int, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.source_indices or len(self.source_indices) != len(self.weights):
            raise ValueError("fold group requires aligned sources and weights")
        if tuple(sorted(set(self.source_indices))) != self.source_indices:
            raise ValueError("fold group sources must be sorted and unique")
        if any(index < 0 for index in self.source_indices):
            raise ValueError("fold sources must be non-negative")
        if any(not np.isfinite(weight) or weight <= 0 for weight in self.weights):
            raise ValueError("fold weights must be positive and finite")
        if not np.isclose(sum(self.weights), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("fold weights must sum to one")


@dataclass(frozen=True)
class FoldMap:
    source_size: int
    groups: tuple[FoldGroup, ...]
    axis: str
    source_regions: tuple[str, ...] | None = None
    protected_indices: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if self.source_size <= 0 or self.axis not in {"spatial", "temporal", "learned"}:
            raise ValueError("invalid fold map")
        covered = [index for group in self.groups for index in group.source_indices]
        if sorted(covered) != list(range(self.source_size)):
            raise ValueError("fold map must cover every source token exactly once")
        if self.source_regions is not None:
            if len(self.source_regions) != self.source_size or any(not label for label in self.source_regions):
                raise ValueError("fold source regions must address every token")
            if any(
                len({self.source_regions[index] for index in group.source_indices}) != 1
                for group in self.groups
            ):
                raise ValueError("fold group crossed a protected branch/chart/segment boundary")
        if any(type(index) is not int or not 0 <= index < self.source_size for index in self.protected_indices):
            raise ValueError("protected fold index is invalid")
        group_by_source = {
            index: group for group in self.groups for index in group.source_indices
        }
        if any(len(group_by_source[index].source_indices) != 1 for index in self.protected_indices):
            raise ValueError("protected token must remain a singleton")

    @property
    def target_size(self) -> int:
        return len(self.groups)

    @property
    def compression_ratio(self) -> float:
        return self.source_size / self.target_size

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(
            {
                "axis": self.axis,
                "groups": tuple(
                    {
                        "source_indices": group.source_indices,
                        "weights": group.weights,
                    }
                    for group in self.groups
                ),
                "protected_indices": tuple(sorted(self.protected_indices)),
                "source_regions": self.source_regions,
                "source_size": self.source_size,
            }
        )

    @property
    def log_mass_bias(self) -> np.ndarray:
        """Attention-logit correction for the number of represented tokens."""

        return np.log(np.asarray([len(group.source_indices) for group in self.groups], dtype=np.float64))

    def fold(self, values: np.ndarray, *, token_axis: int = -2) -> np.ndarray:
        source = np.asarray(values)
        axis = token_axis % source.ndim
        if source.shape[axis] != self.source_size:
            raise ValueError("fold input token axis does not match source_size")
        rows = []
        for group in self.groups:
            selected = np.take(source, group.source_indices, axis=axis)
            weights_shape = [1] * selected.ndim
            weights_shape[axis] = len(group.weights)
            weights = np.asarray(group.weights, dtype=selected.dtype).reshape(weights_shape)
            rows.append(np.sum(selected * weights, axis=axis))
        return np.stack(rows, axis=axis)

    def unfold(self, folded: np.ndarray, *, token_axis: int = -2) -> np.ndarray:
        compact = np.asarray(folded)
        axis = token_axis % compact.ndim
        if compact.shape[axis] != self.target_size:
            raise ValueError("unfold input token axis does not match target_size")
        output_shape = list(compact.shape)
        output_shape[axis] = self.source_size
        output = np.empty(output_shape, dtype=compact.dtype)
        for target, group in enumerate(self.groups):
            value = np.take(compact, target, axis=axis)
            for source_index in group.source_indices:
                destination = [slice(None)] * output.ndim
                destination[axis] = source_index
                output[tuple(destination)] = value
        return output


def _exact_keys(value: object, expected: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{label} keys drifted")
    return value


_H2_WORK_FACTORY_TOKEN = object()
_H2_CASE_FACTORY_TOKEN = object()
_H2_GROUP_FACTORY_TOKEN = object()
_H2_DECISION_FACTORY_TOKEN = object()


def _require_bytes(value: object, label: str) -> bytes:
    if type(value) is not bytes or not value:
        raise TypeError(f"{label} must be retained non-empty bytes")
    return value


@dataclass(frozen=True)
class _H2ExactWorkValues:
    source_tokens: int
    retained_tokens: int
    hidden_width: int
    evaluated_modules: tuple[str, ...]
    evaluated_steps: tuple[int, ...]
    formula_version: str
    work_units: int

    @property
    def schedule_projection(self) -> dict[str, object]:
        return {
            "evaluated_modules": self.evaluated_modules,
            "evaluated_steps": self.evaluated_steps,
            "formula_version": self.formula_version,
            "hidden_width": self.hidden_width,
            "retained_tokens": self.retained_tokens,
            "source_tokens": self.source_tokens,
        }

    @property
    def schedule_sha256(self) -> str:
        return canonical_sha256(self.schedule_projection)


def _h2_exact_work_values(
    exact_work_bytes: bytes,
    *,
    case: GenerationCase,
    fold_map: FoldMap,
    arm: str,
    method_sha256: str,
    decoded_output_sha256: str,
) -> _H2ExactWorkValues:
    payload = _exact_keys(
        parse_canonical_json(_require_bytes(exact_work_bytes, "H2 exact work evidence")),
        {
            "arm",
            "case_sha256",
            "decoded_output_sha256",
            "evaluated_modules",
            "evaluated_steps",
            "fold_map_sha256",
            "formula_version",
            "hidden_width",
            "method_sha256",
            "retained_tokens",
            "schema_version",
            "source_tokens",
            "work_units",
        },
        "H2 exact work evidence",
    )
    if payload["schema_version"] != H2_EXACT_WORK_SCHEMA:
        raise ValueError("H2 exact-work schema drifted")
    expected = {
        "arm": arm,
        "case_sha256": case.digest,
        "decoded_output_sha256": decoded_output_sha256,
        "fold_map_sha256": fold_map.receipt_sha256,
        "method_sha256": method_sha256,
    }
    if any(payload[name] != value for name, value in expected.items()):
        raise ValueError("H2 exact work bytes crossed case/arm/fold/method/output")
    source_tokens = payload["source_tokens"]
    retained_tokens = payload["retained_tokens"]
    hidden_width = payload["hidden_width"]
    raw_modules = payload["evaluated_modules"]
    raw_steps = payload["evaluated_steps"]
    formula_version = payload["formula_version"]
    if (
        type(source_tokens) is not int
        or source_tokens != fold_map.source_size
        or type(retained_tokens) is not int
        or retained_tokens != fold_map.target_size
        or type(hidden_width) is not int
        or hidden_width != H2_MOTIF_HIDDEN_WIDTH
        or formula_version != H2_WORK_FORMULA_VERSION
    ):
        raise ValueError("H2 exact work crossed its frozen token/width/formula primitives")
    if (
        type(raw_modules) is not list
        or not raw_modules
        or any(type(module) is not str or not module for module in raw_modules)
        or raw_modules != sorted(set(raw_modules))
        or type(raw_steps) is not list
        or not raw_steps
        or any(type(step) is not int or step < 0 for step in raw_steps)
        or raw_steps != sorted(set(raw_steps))
    ):
        raise ValueError("H2 exact work needs canonical unique module/step primitives")
    evaluated_modules = tuple(raw_modules)
    evaluated_steps = tuple(raw_steps)
    derived_work_units = (
        (source_tokens + retained_tokens)
        * hidden_width
        * len(evaluated_modules)
        * len(evaluated_steps)
    )
    if (
        type(payload["work_units"]) is not int
        or payload["work_units"] <= 0
        or payload["work_units"] != derived_work_units
    ):
        raise ValueError(
            "H2 declared work_units did not match the frozen primitive schedule"
        )
    return _H2ExactWorkValues(
        source_tokens=source_tokens,
        retained_tokens=retained_tokens,
        hidden_width=hidden_width,
        evaluated_modules=evaluated_modules,
        evaluated_steps=evaluated_steps,
        formula_version=formula_version,
        work_units=derived_work_units,
    )


@dataclass(frozen=True, init=False)
class FoldComparisonWorkReceipt:
    """Exact local work evidence for one candidate or matched-random arm."""

    case: GenerationCase
    fold_map: FoldMap
    arm: str
    implementation_source_bytes: bytes
    implementation_source_sha256: str
    method_sha256: str
    scheduler_trajectory_sha256: str
    calibration_b_partition_sha256: str
    decoded_output_sha256: str
    source_tokens: int
    retained_tokens: int
    hidden_width: int
    evaluated_modules: tuple[str, ...]
    evaluated_steps: tuple[int, ...]
    work_formula_version: str
    work_schedule_sha256: str
    work_units: int
    exact_work_bytes: bytes
    exact_work_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "FoldComparisonWorkReceipt must come from record_fold_comparison_work"
        )

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "FoldComparisonWorkReceipt":
        if _token is not _H2_WORK_FACTORY_TOKEN:
            raise TypeError("H2 work receipt requires the private factory token")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H2 work-receipt factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "arm": self.arm,
            "calibration_b_partition_sha256": self.calibration_b_partition_sha256,
            "case_sha256": self.case.digest,
            "decoded_output_sha256": self.decoded_output_sha256,
            "exact_work_bytes_length": len(self.exact_work_bytes),
            "exact_work_sha256": self.exact_work_sha256,
            "fold_map_sha256": self.fold_map.receipt_sha256,
            "implementation_source_bytes_length": len(self.implementation_source_bytes),
            "implementation_source_sha256": self.implementation_source_sha256,
            "method_sha256": self.method_sha256,
            "evaluated_modules": self.evaluated_modules,
            "evaluated_steps": self.evaluated_steps,
            "hidden_width": self.hidden_width,
            "retained_tokens": self.retained_tokens,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "schema_version": H2_WORK_SCHEMA,
            "settings_sha256": self.case.settings_sha256,
            "source_tokens": self.source_tokens,
            "work_formula_version": self.work_formula_version,
            "work_schedule_sha256": self.work_schedule_sha256,
            "work_units": self.work_units,
        }

    def assert_integrity(self) -> None:
        if not isinstance(self.case, GenerationCase):
            raise TypeError("H2 work receipt needs an exact GenerationCase")
        self.case.__post_init__()
        if not isinstance(self.fold_map, FoldMap):
            raise TypeError("H2 work receipt needs an exact FoldMap")
        self.fold_map.__post_init__()
        if self.arm not in {H2_CANDIDATE_ARM, H2_MATCHED_RANDOM_ARM}:
            raise ValueError("H2 work receipt arm is outside the frozen comparison")
        if self.case.partition != "calibration_b":
            raise ValueError("H2 work receipt must come from Calibration B")
        for name in (
            "method_sha256",
            "implementation_source_sha256",
            "scheduler_trajectory_sha256",
            "calibration_b_partition_sha256",
            "decoded_output_sha256",
            "exact_work_sha256",
            "artifact_sha256",
            "work_schedule_sha256",
        ):
            require_sha256(getattr(self, name), name)
        exact = _require_bytes(self.exact_work_bytes, "H2 exact work evidence")
        source = _require_bytes(
            self.implementation_source_bytes, "H2 work implementation source"
        )
        if hashlib.sha256(source).hexdigest() != self.implementation_source_sha256:
            raise ValueError("H2 implementation source bytes crossed their receipt")
        if fold_method_sha256(self.fold_map, source) != self.method_sha256:
            raise ValueError("H2 work method crossed its fold/source identity")
        if hashlib.sha256(exact).hexdigest() != self.exact_work_sha256:
            raise ValueError("H2 exact work bytes crossed their receipt")
        work_values = _h2_exact_work_values(
            exact,
            case=self.case,
            fold_map=self.fold_map,
            arm=self.arm,
            method_sha256=self.method_sha256,
            decoded_output_sha256=self.decoded_output_sha256,
        )
        if (
            self.source_tokens != work_values.source_tokens
            or self.retained_tokens != work_values.retained_tokens
            or self.hidden_width != work_values.hidden_width
            or self.evaluated_modules != work_values.evaluated_modules
            or self.evaluated_steps != work_values.evaluated_steps
            or self.work_formula_version != work_values.formula_version
            or self.work_schedule_sha256 != work_values.schedule_sha256
            or self.work_units != work_values.work_units
        ):
            raise ValueError("H2 work summary crossed its exact work bytes")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H2 work receipt crossed its exact evidence")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    @property
    def work_schedule(self) -> tuple[object, ...]:
        return (
            self.source_tokens,
            self.retained_tokens,
            self.hidden_width,
            self.evaluated_modules,
            self.evaluated_steps,
            self.work_formula_version,
        )


def record_fold_comparison_work(
    case: GenerationCase,
    fold_map: FoldMap,
    *,
    arm: str,
    implementation_source_bytes: bytes,
    scheduler_trajectory_sha256: str,
    calibration_b_partition_sha256: str,
    decoded_output_bytes: bytes,
    exact_work_bytes: bytes,
) -> FoldComparisonWorkReceipt:
    """Seal exact work bytes before they may support an H2 comparison."""

    output = _require_bytes(decoded_output_bytes, "H2 decoded output")
    work = _require_bytes(exact_work_bytes, "H2 exact work evidence")
    source = _require_bytes(
        implementation_source_bytes, "H2 work implementation source"
    )
    method_sha256 = fold_method_sha256(fold_map, source)
    decoded_output_sha256 = hashlib.sha256(output).hexdigest()
    work_values = _h2_exact_work_values(
        work,
        case=case,
        fold_map=fold_map,
        arm=arm,
        method_sha256=method_sha256,
        decoded_output_sha256=decoded_output_sha256,
    )
    return FoldComparisonWorkReceipt._create(
        _token=_H2_WORK_FACTORY_TOKEN,
        case=case,
        fold_map=fold_map,
        arm=arm,
        implementation_source_bytes=source,
        implementation_source_sha256=hashlib.sha256(source).hexdigest(),
        method_sha256=method_sha256,
        scheduler_trajectory_sha256=require_sha256(
            scheduler_trajectory_sha256, "H2 work scheduler trajectory"
        ),
        calibration_b_partition_sha256=require_sha256(
            calibration_b_partition_sha256, "H2 work Calibration-B partition"
        ),
        decoded_output_sha256=decoded_output_sha256,
        source_tokens=work_values.source_tokens,
        retained_tokens=work_values.retained_tokens,
        hidden_width=work_values.hidden_width,
        evaluated_modules=work_values.evaluated_modules,
        evaluated_steps=work_values.evaluated_steps,
        work_formula_version=work_values.formula_version,
        work_schedule_sha256=work_values.schedule_sha256,
        work_units=work_values.work_units,
        exact_work_bytes=work,
        exact_work_sha256=hashlib.sha256(work).hexdigest(),
    )


def _h2_score_values(
    score_bytes: bytes, *, decoded_output_bytes: bytes, label: str
) -> tuple[str, str, tuple[tuple[str, float], ...]]:
    raw = _require_bytes(score_bytes, f"{label} score evidence")
    output = _require_bytes(decoded_output_bytes, f"{label} decoded output")
    payload = _exact_keys(
        parse_canonical_json(raw),
        {
            "evaluator_contract_sha256",
            "output_sha256",
            "rubric_sha256",
            "schema_version",
            "scores",
        },
        f"{label} score evidence",
    )
    if payload["schema_version"] != H2_SCORE_SCHEMA:
        raise ValueError("H2 quality-score schema drifted")
    if payload["output_sha256"] != hashlib.sha256(output).hexdigest():
        raise ValueError("H2 quality score crossed its decoded output bytes")
    scores = payload["scores"]
    if not isinstance(scores, Mapping) or set(scores) != set(H2_QUALITY_METRICS):
        raise ValueError("H2 quality score metric set drifted")
    values = tuple((metric, float(scores[metric])) for metric in H2_QUALITY_METRICS)
    if any(
        type(scores[metric]) is bool
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
        for (metric, value) in values
    ):
        raise ValueError("H2 quality scores must be finite and lie in [0, 1]")
    return (
        require_sha256(payload["evaluator_contract_sha256"], "H2 evaluator contract"),
        require_sha256(payload["rubric_sha256"], "H2 rubric"),
        values,
    )


def _mean_damage(
    baseline: tuple[tuple[str, float], ...], arm: tuple[tuple[str, float], ...]
) -> float:
    if tuple(name for name, _value in baseline) != H2_QUALITY_METRICS or tuple(
        name for name, _value in arm
    ) != H2_QUALITY_METRICS:
        raise ValueError("H2 damage inputs crossed the frozen metric order")
    return float(np.mean([left - right for (_name, left), (_other, right) in zip(
        baseline, arm, strict=True
    )]))


@dataclass(frozen=True, init=False)
class FoldComparisonCaseEvidence:
    """One Calibration-B case with a shared baseline and two measured fold arms."""

    case: GenerationCase
    fold_map: FoldMap
    baseline_decoded_output_bytes: bytes
    candidate_decoded_output_bytes: bytes
    matched_random_decoded_output_bytes: bytes
    baseline_score_bytes: bytes
    candidate_score_bytes: bytes
    matched_random_score_bytes: bytes
    baseline_scores: tuple[tuple[str, float], ...]
    candidate_scores: tuple[tuple[str, float], ...]
    matched_random_scores: tuple[tuple[str, float], ...]
    candidate_work: FoldComparisonWorkReceipt
    matched_random_work: FoldComparisonWorkReceipt
    evaluator_contract_sha256: str
    rubric_sha256: str
    candidate_damage: float
    matched_random_damage: float
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "FoldComparisonCaseEvidence must come from record_fold_comparison_case"
        )

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "FoldComparisonCaseEvidence":
        if _token is not _H2_CASE_FACTORY_TOKEN:
            raise TypeError("H2 case evidence requires the private factory token")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H2 case-evidence factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "baseline_decoded_output": {
                "bytes_length": len(self.baseline_decoded_output_bytes),
                "sha256": hashlib.sha256(self.baseline_decoded_output_bytes).hexdigest(),
            },
            "baseline_score_sha256": hashlib.sha256(self.baseline_score_bytes).hexdigest(),
            "calibration_b_partition_sha256": self.calibration_b_partition_sha256,
            "candidate_damage": self.candidate_damage,
            "candidate_decoded_output": {
                "bytes_length": len(self.candidate_decoded_output_bytes),
                "sha256": hashlib.sha256(self.candidate_decoded_output_bytes).hexdigest(),
            },
            "candidate_method_sha256": self.candidate_method_sha256,
            "candidate_score_sha256": hashlib.sha256(self.candidate_score_bytes).hexdigest(),
            "candidate_work_sha256": self.candidate_work.receipt_sha256,
            "case_sha256": self.case.digest,
            "evaluator_contract_sha256": self.evaluator_contract_sha256,
            "fold_map_sha256": self.fold_map.receipt_sha256,
            "matched_random_damage": self.matched_random_damage,
            "matched_random_decoded_output": {
                "bytes_length": len(self.matched_random_decoded_output_bytes),
                "sha256": hashlib.sha256(
                    self.matched_random_decoded_output_bytes
                ).hexdigest(),
            },
            "matched_random_method_sha256": self.matched_random_method_sha256,
            "matched_random_fold_map_sha256": (
                self.matched_random_work.fold_map.receipt_sha256
            ),
            "matched_random_score_sha256": hashlib.sha256(
                self.matched_random_score_bytes
            ).hexdigest(),
            "matched_random_work_sha256": self.matched_random_work.receipt_sha256,
            "rubric_sha256": self.rubric_sha256,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "schema_version": H2_CASE_EVIDENCE_SCHEMA,
            "settings_sha256": self.settings_sha256,
        }

    def assert_integrity(self) -> None:
        if not isinstance(self.case, GenerationCase):
            raise TypeError("H2 case evidence needs an exact GenerationCase")
        self.case.__post_init__()
        if self.case.partition != "calibration_b":
            raise ValueError("H2 case evidence must come from Calibration B")
        if not isinstance(self.fold_map, FoldMap):
            raise TypeError("H2 case evidence needs an exact FoldMap")
        self.fold_map.__post_init__()
        for name in (
            "baseline_decoded_output_bytes",
            "candidate_decoded_output_bytes",
            "matched_random_decoded_output_bytes",
            "baseline_score_bytes",
            "candidate_score_bytes",
            "matched_random_score_bytes",
        ):
            _require_bytes(getattr(self, name), f"H2 {name}")
        if not isinstance(self.candidate_work, FoldComparisonWorkReceipt) or not isinstance(
            self.matched_random_work, FoldComparisonWorkReceipt
        ):
            raise TypeError("H2 case evidence needs typed candidate/random work receipts")
        self.candidate_work.assert_integrity()
        self.matched_random_work.assert_integrity()
        if (
            self.candidate_work.arm != H2_CANDIDATE_ARM
            or self.matched_random_work.arm != H2_MATCHED_RANDOM_ARM
            or self.candidate_work.case.digest != self.case.digest
            or self.matched_random_work.case.digest != self.case.digest
            or self.candidate_work.fold_map.receipt_sha256 != self.fold_map.receipt_sha256
            or self.matched_random_work.fold_map.source_size != self.fold_map.source_size
            or self.matched_random_work.fold_map.target_size != self.fold_map.target_size
            or self.candidate_work.decoded_output_sha256
            != hashlib.sha256(self.candidate_decoded_output_bytes).hexdigest()
            or self.matched_random_work.decoded_output_sha256
            != hashlib.sha256(self.matched_random_decoded_output_bytes).hexdigest()
        ):
            raise ValueError("H2 work receipts crossed case/arm/fold/output evidence")
        if self.candidate_work.method_sha256 == self.matched_random_work.method_sha256:
            raise ValueError("H2 candidate and matched-random methods must differ")
        if (
            self.candidate_work.work_schedule
            != self.matched_random_work.work_schedule
            or self.candidate_work.work_units != self.matched_random_work.work_units
        ):
            raise ValueError("H2 comparison requires exact equal positive work")
        baseline_evaluator, baseline_rubric, baseline = _h2_score_values(
            self.baseline_score_bytes,
            decoded_output_bytes=self.baseline_decoded_output_bytes,
            label="baseline",
        )
        candidate_evaluator, candidate_rubric, candidate = _h2_score_values(
            self.candidate_score_bytes,
            decoded_output_bytes=self.candidate_decoded_output_bytes,
            label="candidate",
        )
        random_evaluator, random_rubric, matched_random = _h2_score_values(
            self.matched_random_score_bytes,
            decoded_output_bytes=self.matched_random_decoded_output_bytes,
            label="matched-random",
        )
        if (
            self.baseline_scores != baseline
            or self.candidate_scores != candidate
            or self.matched_random_scores != matched_random
        ):
            raise ValueError("H2 parsed scores crossed their retained score bytes")
        if {baseline_evaluator, candidate_evaluator, random_evaluator} != {
            self.evaluator_contract_sha256
        } or {baseline_rubric, candidate_rubric, random_rubric} != {self.rubric_sha256}:
            raise ValueError("H2 comparison arms crossed evaluator or rubric custody")
        require_sha256(self.evaluator_contract_sha256, "H2 evaluator contract")
        require_sha256(self.rubric_sha256, "H2 rubric")
        candidate_damage = _mean_damage(baseline, candidate)
        matched_random_damage = _mean_damage(baseline, matched_random)
        if (
            not math.isfinite(self.candidate_damage)
            or not math.isfinite(self.matched_random_damage)
            or self.candidate_damage != candidate_damage
            or self.matched_random_damage != matched_random_damage
        ):
            raise ValueError("H2 damage crossed the same-baseline score evidence")
        if (
            self.candidate_work.scheduler_trajectory_sha256
            != self.matched_random_work.scheduler_trajectory_sha256
            or self.candidate_work.calibration_b_partition_sha256
            != self.matched_random_work.calibration_b_partition_sha256
        ):
            raise ValueError("H2 comparison work crossed scheduler or partition custody")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H2 case evidence crossed its artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    @property
    def candidate_method_sha256(self) -> str:
        return self.candidate_work.method_sha256

    @property
    def matched_random_method_sha256(self) -> str:
        return self.matched_random_work.method_sha256

    @property
    def settings_sha256(self) -> str:
        return self.case.settings_sha256

    @property
    def scheduler_trajectory_sha256(self) -> str:
        return self.candidate_work.scheduler_trajectory_sha256

    @property
    def calibration_b_partition_sha256(self) -> str:
        return self.candidate_work.calibration_b_partition_sha256

    @property
    def work_schedule_sha256(self) -> str:
        return self.candidate_work.work_schedule_sha256


def record_fold_comparison_case(
    case: GenerationCase,
    fold_map: FoldMap,
    *,
    baseline_decoded_output_bytes: bytes,
    candidate_decoded_output_bytes: bytes,
    matched_random_decoded_output_bytes: bytes,
    baseline_score_bytes: bytes,
    candidate_score_bytes: bytes,
    matched_random_score_bytes: bytes,
    candidate_work: FoldComparisonWorkReceipt,
    matched_random_work: FoldComparisonWorkReceipt,
) -> FoldComparisonCaseEvidence:
    """Compute both arm damages against one retained, byte-identical baseline."""

    baseline_output = _require_bytes(baseline_decoded_output_bytes, "H2 baseline output")
    candidate_output = _require_bytes(candidate_decoded_output_bytes, "H2 candidate output")
    random_output = _require_bytes(
        matched_random_decoded_output_bytes, "H2 matched-random output"
    )
    baseline_score = _require_bytes(baseline_score_bytes, "H2 baseline score")
    candidate_score = _require_bytes(candidate_score_bytes, "H2 candidate score")
    random_score = _require_bytes(matched_random_score_bytes, "H2 matched-random score")
    baseline_evaluator, baseline_rubric, baseline_values = _h2_score_values(
        baseline_score, decoded_output_bytes=baseline_output, label="baseline"
    )
    candidate_evaluator, candidate_rubric, candidate_values = _h2_score_values(
        candidate_score, decoded_output_bytes=candidate_output, label="candidate"
    )
    random_evaluator, random_rubric, random_values = _h2_score_values(
        random_score, decoded_output_bytes=random_output, label="matched-random"
    )
    if len({baseline_evaluator, candidate_evaluator, random_evaluator}) != 1 or len(
        {baseline_rubric, candidate_rubric, random_rubric}
    ) != 1:
        raise ValueError("H2 comparison arms crossed evaluator or rubric custody")
    return FoldComparisonCaseEvidence._create(
        _token=_H2_CASE_FACTORY_TOKEN,
        case=case,
        fold_map=fold_map,
        baseline_decoded_output_bytes=baseline_output,
        candidate_decoded_output_bytes=candidate_output,
        matched_random_decoded_output_bytes=random_output,
        baseline_score_bytes=baseline_score,
        candidate_score_bytes=candidate_score,
        matched_random_score_bytes=random_score,
        baseline_scores=baseline_values,
        candidate_scores=candidate_values,
        matched_random_scores=random_values,
        candidate_work=candidate_work,
        matched_random_work=matched_random_work,
        evaluator_contract_sha256=baseline_evaluator,
        rubric_sha256=baseline_rubric,
        candidate_damage=_mean_damage(baseline_values, candidate_values),
        matched_random_damage=_mean_damage(baseline_values, random_values),
    )


@dataclass(frozen=True, init=False)
class FoldComparisonGroup:
    group_id: str
    case_evidence: tuple[FoldComparisonCaseEvidence, FoldComparisonCaseEvidence]
    candidate_damage: float
    matched_random_damage: float

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("FoldComparisonGroup comes only from typed case evidence")

    @classmethod
    def _create(
        cls, *, _token: object, case_evidence: tuple[FoldComparisonCaseEvidence, ...]
    ) -> "FoldComparisonGroup":
        if _token is not _H2_GROUP_FACTORY_TOKEN:
            raise TypeError("H2 comparison group requires the private factory token")
        if len(case_evidence) != 2:
            raise ValueError("H2 comparison group needs exactly two case replicates")
        rows = tuple(sorted(case_evidence, key=lambda row: row.case.replicate_index))
        value = object.__new__(cls)
        object.__setattr__(value, "group_id", rows[0].case.prompt_group_id)
        object.__setattr__(value, "case_evidence", rows)
        object.__setattr__(
            value,
            "candidate_damage",
            float(np.mean([row.candidate_damage for row in rows])),
        )
        object.__setattr__(
            value,
            "matched_random_damage",
            float(np.mean([row.matched_random_damage for row in rows])),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if (
            type(self.group_id) is not str
            or not self.group_id
            or type(self.case_evidence) is not tuple
            or len(self.case_evidence) != 2
            or any(
                not isinstance(row, FoldComparisonCaseEvidence)
                for row in self.case_evidence
            )
        ):
            raise ValueError("H2 comparison group lost its two typed case replicates")
        for row in self.case_evidence:
            row.assert_integrity()
        if (
            tuple(sorted(self.case_evidence, key=lambda row: row.case.replicate_index))
            != self.case_evidence
            or {row.case.replicate_index for row in self.case_evidence} != {0, 1}
            or {row.case.prompt_group_id for row in self.case_evidence} != {self.group_id}
            or len({row.case.digest for row in self.case_evidence}) != 2
            or len({row.case.prompt_id for row in self.case_evidence}) != 1
            or len({row.case.prompt_sha256 for row in self.case_evidence}) != 1
            or len({row.case.seed for row in self.case_evidence}) != 2
            or any(row.case.initial_latent_sha256 is None for row in self.case_evidence)
        ):
            raise ValueError(
                "H2 comparison group crossed prompt/seed/latent/group/replicate custody"
            )
        candidate = float(np.mean([row.candidate_damage for row in self.case_evidence]))
        matched_random = float(
            np.mean([row.matched_random_damage for row in self.case_evidence])
        )
        if self.candidate_damage != candidate or self.matched_random_damage != matched_random:
            raise ValueError("H2 group damage crossed its exact case evidence")

    def as_mapping(self) -> dict[str, object]:
        self.assert_integrity()
        return {
            "candidate_damage": self.candidate_damage,
            "case_evidence_sha256": tuple(
                row.receipt_sha256 for row in self.case_evidence
            ),
            "group_id": self.group_id,
            "matched_random_damage": self.matched_random_damage,
        }

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(self.as_mapping())


def _h2_comparator_lower(groups: Sequence[FoldComparisonGroup]) -> float:
    improvements = np.asarray(
        [row.matched_random_damage - row.candidate_damage for row in groups],
        dtype=np.float64,
    )
    rng = np.random.default_rng(H2_BOOTSTRAP_SEED)
    samples = rng.integers(0, H2_GROUPS, size=(H2_BOOTSTRAP_DRAWS, H2_GROUPS))
    return float(np.quantile(np.mean(improvements[samples], axis=1), 0.05, method="lower"))


def _validated_h2_case_evidence(
    fold_map: FoldMap, case_evidence: Sequence[FoldComparisonCaseEvidence]
) -> tuple[FoldComparisonCaseEvidence, ...]:
    if not isinstance(fold_map, FoldMap):
        raise TypeError("H2 comparator requires an exact FoldMap")
    fold_map.__post_init__()
    rows = tuple(case_evidence)
    if len(rows) != H2_CASES or any(
        not isinstance(row, FoldComparisonCaseEvidence) for row in rows
    ):
        raise ValueError("H2 comparison needs exactly 16 typed Calibration-B cases")
    for row in rows:
        row.assert_integrity()
    rows = tuple(
        sorted(
            rows,
            key=lambda row: (
                row.case.prompt_group_id,
                row.case.replicate_index,
                row.case.case_id,
            ),
        )
    )
    if len({row.receipt_sha256 for row in rows}) != H2_CASES or len(
        {row.case.digest for row in rows}
    ) != H2_CASES:
        raise ValueError("H2 comparison reused case evidence")
    groups: dict[str, set[int]] = {}
    for row in rows:
        groups.setdefault(row.case.prompt_group_id, set()).add(row.case.replicate_index)
    if len(groups) != H2_GROUPS or any(replicates != {0, 1} for replicates in groups.values()):
        raise ValueError("H2 comparison needs eight groups with both case replicates")
    for field in (
        "candidate_method_sha256",
        "matched_random_method_sha256",
        "settings_sha256",
        "scheduler_trajectory_sha256",
        "calibration_b_partition_sha256",
        "evaluator_contract_sha256",
        "rubric_sha256",
        "work_schedule_sha256",
    ):
        if len({getattr(row, field) for row in rows}) != 1:
            raise ValueError(f"H2 comparison crossed {field}")
    if {row.fold_map.receipt_sha256 for row in rows} != {fold_map.receipt_sha256}:
        raise ValueError("H2 comparison crossed the exact fold map")
    candidate_work = tuple(row.candidate_work.receipt_sha256 for row in rows)
    random_work = tuple(row.matched_random_work.receipt_sha256 for row in rows)
    if len(set(candidate_work + random_work)) != 2 * H2_CASES:
        raise ValueError("H2 comparison reused exact work evidence")
    return rows


def _derive_h2_comparator(
    fold_map: FoldMap,
    candidate_implementation_source_bytes: bytes,
    case_evidence: Sequence[FoldComparisonCaseEvidence],
) -> tuple[
    tuple[FoldComparisonCaseEvidence, ...],
    tuple[FoldComparisonGroup, ...],
    dict[str, object],
]:
    candidate_source = _require_bytes(
        candidate_implementation_source_bytes, "H2 candidate implementation source"
    )
    rows = _validated_h2_case_evidence(fold_map, case_evidence)
    by_group = {
        group_id: tuple(row for row in rows if row.case.prompt_group_id == group_id)
        for group_id in sorted({row.case.prompt_group_id for row in rows})
    }
    groups = tuple(
        FoldComparisonGroup._create(
            _token=_H2_GROUP_FACTORY_TOKEN, case_evidence=group_rows
        )
        for group_rows in by_group.values()
    )
    first = rows[0]
    candidate_source_sha256 = hashlib.sha256(candidate_source).hexdigest()
    if (
        first.candidate_method_sha256 != fold_method_sha256(fold_map, candidate_source)
        or any(
            row.candidate_work.implementation_source_sha256
            != candidate_source_sha256
            or row.candidate_work.implementation_source_bytes != candidate_source
            for row in rows
        )
    ):
        raise ValueError("H2 comparison contains a foreign candidate method/source")
    lower = _h2_comparator_lower(groups)
    projection = {
        "calibration_b_partition_sha256": first.calibration_b_partition_sha256,
        "candidate_method_sha256": first.candidate_method_sha256,
        "candidate_implementation_source_sha256": candidate_source_sha256,
        "case_evidence_sha256": tuple(row.receipt_sha256 for row in rows),
        "fold_map_sha256": fold_map.receipt_sha256,
        "groups": tuple(row.as_mapping() for row in groups),
        "matched_random_method_sha256": first.matched_random_method_sha256,
        "scheduler_trajectory_sha256": first.scheduler_trajectory_sha256,
        "schema_version": H2_COMPARISON_SCHEMA,
        "settings_sha256": first.settings_sha256,
        "source_token_count": fold_map.source_size,
        "target_token_count": fold_map.target_size,
    }
    return rows, groups, {
        "fold_map_sha256": fold_map.receipt_sha256,
        "calibration_b_partition_sha256": first.calibration_b_partition_sha256,
        "candidate_method_sha256": first.candidate_method_sha256,
        "candidate_implementation_source_sha256": candidate_source_sha256,
        "matched_random_method_sha256": first.matched_random_method_sha256,
        "settings_sha256": first.settings_sha256,
        "scheduler_trajectory_sha256": first.scheduler_trajectory_sha256,
        "evaluator_contract_sha256": first.evaluator_contract_sha256,
        "rubric_sha256": first.rubric_sha256,
        "source_token_count": fold_map.source_size,
        "target_token_count": fold_map.target_size,
        "comparison_evidence_sha256": canonical_sha256(projection),
        "improvement_ci_low": lower,
        "passed": lower > 0.0,
    }


@dataclass(frozen=True, init=False)
class FoldComparatorDecision:
    """Replayable Calibration-B comparison against an equal-work random fold."""

    fold_map: FoldMap
    candidate_implementation_source_bytes: bytes
    case_evidence: tuple[FoldComparisonCaseEvidence, ...]
    fold_map_sha256: str
    calibration_b_partition_sha256: str
    candidate_method_sha256: str
    candidate_implementation_source_sha256: str
    matched_random_method_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    evaluator_contract_sha256: str
    rubric_sha256: str
    source_token_count: int
    target_token_count: int
    comparison_evidence_sha256: str
    groups: tuple[FoldComparisonGroup, ...]
    improvement_ci_low: float
    passed: bool = True

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("FoldComparatorDecision must come from decide_fold_comparator")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "FoldComparatorDecision":
        if _token is not _H2_DECISION_FACTORY_TOKEN:
            raise TypeError("H2 comparator decision requires the private factory token")
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("fold-comparator factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if type(self.case_evidence) is not tuple or type(self.groups) is not tuple:
            raise TypeError("H2 decision must retain canonical typed evidence")
        rows, groups, replay = _derive_h2_comparator(
            self.fold_map,
            self.candidate_implementation_source_bytes,
            self.case_evidence,
        )
        if self.case_evidence != rows:
            raise ValueError("H2 decision case evidence is not canonical")
        if self.groups != groups:
            raise ValueError("H2 decision groups crossed exact case evidence")
        for name, expected in replay.items():
            actual = getattr(self, name)
            crossed = actual is not expected if name == "passed" else actual != expected
            if crossed:
                raise ValueError(f"H2 decision {name} crossed recomputed case evidence")
        if self.passed is not True:
            raise ValueError("H2 matched-random quality advantage did not clear zero")

    @property
    def receipt_sha256(self) -> str:
        self.__post_init__()
        return canonical_sha256(
            {
                "comparison_evidence_sha256": self.comparison_evidence_sha256,
                "fold_map_sha256": self.fold_map_sha256,
                "improvement_ci_low": self.improvement_ci_low,
                "passed": self.passed,
                "schema_version": H2_COMPARISON_SCHEMA,
            }
        )

    @property
    def calibration_b_group_ids(self) -> tuple[str, ...]:
        return tuple(row.group_id for row in self.groups)

    @property
    def candidate_retained_tokens(self) -> int:
        return self.target_token_count

    @property
    def case_digests(self) -> tuple[str, ...]:
        return tuple(sorted(row.case.digest for row in self.case_evidence))


def decide_fold_comparator(
    fold_map: FoldMap,
    *,
    candidate_implementation_source_bytes: bytes,
    case_evidence: Sequence[FoldComparisonCaseEvidence],
) -> FoldComparatorDecision:
    """Authorize H2 only from the complete typed Calibration-B case bank."""

    candidate_source = _require_bytes(
        candidate_implementation_source_bytes, "H2 candidate implementation source"
    )
    rows, groups, replay = _derive_h2_comparator(
        fold_map, candidate_source, case_evidence
    )
    if replay["passed"] is not True:
        raise ValueError("H2 matched-random quality advantage did not clear zero")
    return FoldComparatorDecision._create(
        _token=_H2_DECISION_FACTORY_TOKEN,
        fold_map=fold_map,
        candidate_implementation_source_bytes=candidate_source,
        case_evidence=rows,
        groups=groups,
        **replay,
    )


def fold_method_sha256(fold_map: FoldMap, implementation_source_bytes: bytes) -> str:
    """Bind a candidate method to the exact fold law and implementation bytes."""

    if not isinstance(fold_map, FoldMap):
        raise TypeError("fold method identity requires an exact FoldMap")
    if type(implementation_source_bytes) is not bytes or not implementation_source_bytes:
        raise TypeError("fold implementation source must be non-empty bytes")
    return canonical_sha256(
        {
            "fold_map_sha256": fold_map.receipt_sha256,
            "implementation_source_sha256": hashlib.sha256(
                implementation_source_bytes
            ).hexdigest(),
            "method_schema": H2_METHOD_SCHEMA,
        }
    )


@dataclass(frozen=True, init=False)
class CompactExecutionEvent:
    """One addressed tensor-shape observation emitted by the instrumented runner."""

    event_id: str
    case_id: str
    case_digest: str
    causal_cell_sha256: str
    step_index: int
    module_name: str
    execution_kind: str
    input_shape: tuple[int, ...]
    executed_shape: tuple[int, ...]
    token_axis: int
    input_tensor_sha256: str
    executed_tensor_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CompactExecutionEvent comes only from canonical trace bytes")

    @classmethod
    def _from_mapping(
        cls,
        value: object,
        *,
        source_size: int,
        target_size: int,
    ) -> "CompactExecutionEvent":
        row = _exact_keys(value, set(cls.__dataclass_fields__), "compact execution event")
        result = object.__new__(cls)
        for name in cls.__dataclass_fields__:
            item = row[name]
            if name in {"input_shape", "executed_shape"} and isinstance(item, list):
                item = tuple(item)
            object.__setattr__(result, name, item)
        result.__post_init__(source_size=source_size, target_size=target_size)
        return result

    def __post_init__(self, *, source_size: int, target_size: int) -> None:
        for name in ("event_id", "case_id", "module_name"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError(f"compact execution {name} must be addressed")
        if type(self.step_index) is not int or self.step_index < 0:
            raise ValueError("compact execution step_index must be a non-negative integer")
        if self.execution_kind not in {"restrict_run_prolong", "kv_density"}:
            raise ValueError("compact execution kind is not an admitted physical path")
        if (
            type(self.input_shape) is not tuple
            or type(self.executed_shape) is not tuple
            or len(self.input_shape) < 2
            or len(self.input_shape) != len(self.executed_shape)
            or any(type(value) is not int or value <= 0 for value in self.input_shape)
            or any(type(value) is not int or value <= 0 for value in self.executed_shape)
        ):
            raise ValueError("compact execution shapes must be aligned positive integer tuples")
        if type(self.token_axis) is not int or not 0 <= self.token_axis < len(self.input_shape):
            raise ValueError("compact execution token axis is invalid")
        if (
            self.input_shape[self.token_axis] != source_size
            or self.executed_shape[self.token_axis] != target_size
            or any(
                before != after
                for axis, (before, after) in enumerate(
                    zip(self.input_shape, self.executed_shape, strict=True)
                )
                if axis != self.token_axis
            )
        ):
            raise ValueError("compact execution event crossed the exact fold geometry")
        require_sha256(self.input_tensor_sha256, "compact input tensor")
        require_sha256(self.executed_tensor_sha256, "compact executed tensor")
        require_sha256(self.case_digest, "compact execution case")
        require_sha256(self.causal_cell_sha256, "compact execution causal cell")
        if self.input_tensor_sha256 == self.executed_tensor_sha256:
            raise ValueError("shape-changing compact execution needs distinct tensor receipts")

    def as_mapping(self) -> dict[str, object]:
        return {
            "case_digest": self.case_digest,
            "case_id": self.case_id,
            "causal_cell_sha256": self.causal_cell_sha256,
            "event_id": self.event_id,
            "executed_shape": self.executed_shape,
            "executed_tensor_sha256": self.executed_tensor_sha256,
            "execution_kind": self.execution_kind,
            "input_shape": self.input_shape,
            "input_tensor_sha256": self.input_tensor_sha256,
            "module_name": self.module_name,
            "step_index": self.step_index,
            "token_axis": self.token_axis,
        }


@dataclass(frozen=True, init=False)
class CompactExecutionTrace:
    """Parsed evidence that an addressed model path executed the compact axis."""

    fold_map_sha256: str
    implementation_source_sha256: str
    candidate_method_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    partition: str
    partition_sha256: str
    execution_trace_sha256: str
    events: tuple[CompactExecutionEvent, ...]
    input_token_count: int
    executed_token_count: int

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("CompactExecutionTrace must come from record_compact_execution")

    @classmethod
    def _create(cls, **fields: object) -> "CompactExecutionTrace":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("compact execution factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        for name in (
            "fold_map_sha256",
            "implementation_source_sha256",
            "candidate_method_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "partition_sha256",
            "execution_trace_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if self.partition != "calibration_b":
            raise ValueError("compact execution trace must come from Calibration B")
        if (
            type(self.input_token_count) is not int
            or type(self.executed_token_count) is not int
            or not 0 < self.executed_token_count < self.input_token_count
        ):
            raise ValueError("physical fold must prove a strictly smaller executed token axis")
        if (
            not self.events
            or any(not isinstance(row, CompactExecutionEvent) for row in self.events)
            or len({row.event_id for row in self.events}) != len(self.events)
            or len(
                {
                    (row.input_tensor_sha256, row.executed_tensor_sha256)
                    for row in self.events
                }
            )
            != len(self.events)
        ):
            raise ValueError("compact execution trace reused or omitted tensor evidence")
        projection = {
            "candidate_method_sha256": self.candidate_method_sha256,
            "events": tuple(row.as_mapping() for row in self.events),
            "fold_map_sha256": self.fold_map_sha256,
            "implementation_source_sha256": self.implementation_source_sha256,
            "partition": self.partition,
            "partition_sha256": self.partition_sha256,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "schema_version": H2_COMPACT_TRACE_SCHEMA,
            "settings_sha256": self.settings_sha256,
        }
        if canonical_sha256(projection) != self.execution_trace_sha256:
            raise ValueError("compact execution bytes crossed their receipt")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(self)

    @property
    def implementation_sha256(self) -> str:
        return self.implementation_source_sha256

    @property
    def compact_tensor_executed(self) -> bool:
        return True

    @property
    def dense_fallback_used(self) -> bool:
        return False


def record_compact_execution(
    fold_map: FoldMap,
    *,
    implementation_source_bytes: bytes,
    execution_trace_bytes: bytes,
) -> CompactExecutionTrace:
    """Parse runner trace bytes; caller-supplied flags and token counts are forbidden."""

    if not isinstance(fold_map, FoldMap):
        raise TypeError("compact execution requires an exact FoldMap")
    if type(execution_trace_bytes) is not bytes or not execution_trace_bytes:
        raise TypeError("compact execution trace must be non-empty canonical JSON bytes")
    method_sha256 = fold_method_sha256(fold_map, implementation_source_bytes)
    implementation_sha256 = hashlib.sha256(implementation_source_bytes).hexdigest()
    payload = _exact_keys(
        parse_canonical_json(execution_trace_bytes),
        {
            "candidate_method_sha256",
            "events",
            "fold_map_sha256",
            "implementation_source_sha256",
            "partition",
            "partition_sha256",
            "scheduler_trajectory_sha256",
            "schema_version",
            "settings_sha256",
        },
        "compact execution trace",
    )
    if payload["schema_version"] != H2_COMPACT_TRACE_SCHEMA:
        raise ValueError("compact execution trace schema drifted")
    if payload["fold_map_sha256"] != fold_map.receipt_sha256:
        raise ValueError("compact execution trace crossed the exact fold map")
    if payload["implementation_source_sha256"] != implementation_sha256:
        raise ValueError("compact execution trace crossed implementation source bytes")
    if payload["candidate_method_sha256"] != method_sha256:
        raise ValueError("compact execution trace crossed candidate method identity")
    raw_events = payload["events"]
    if not isinstance(raw_events, list):
        raise TypeError("compact execution events must be a canonical JSON array")
    events = tuple(
        CompactExecutionEvent._from_mapping(
            row,
            source_size=fold_map.source_size,
            target_size=fold_map.target_size,
        )
        for row in raw_events
    )
    return CompactExecutionTrace._create(
        fold_map_sha256=fold_map.receipt_sha256,
        implementation_source_sha256=implementation_sha256,
        candidate_method_sha256=method_sha256,
        settings_sha256=require_sha256(payload["settings_sha256"], "H2 settings"),
        scheduler_trajectory_sha256=require_sha256(
            payload["scheduler_trajectory_sha256"], "H2 scheduler trajectory"
        ),
        partition=payload["partition"],
        partition_sha256=require_sha256(
            payload["partition_sha256"], "H2 compact-execution partition"
        ),
        execution_trace_sha256=hashlib.sha256(execution_trace_bytes).hexdigest(),
        events=events,
        input_token_count=fold_map.source_size,
        executed_token_count=fold_map.target_size,
    )


@dataclass(frozen=True, init=False)
class PhysicalFoldExecutionReceipt:
    """Typed H1/H2 evidence chain; labels and caller booleans cannot authorize it."""

    h1: H1Decision
    causal_roles: tuple[CausalRoleDecision, ...]
    comparator: FoldComparatorDecision
    execution_trace: CompactExecutionTrace
    candidate_method_sha256: str
    settings_sha256: str
    calibration_b_partition_sha256: str
    proposal_prefix_depth: int

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("PhysicalFoldExecutionReceipt must come from authorize_physical_fold")

    @classmethod
    def _create(cls, **fields: object) -> "PhysicalFoldExecutionReceipt":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("physical-fold receipt factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if not isinstance(self.h1, H1Decision) or self.h1.passed is not True:
            raise ValueError("physical folding requires a passing typed H1 decision")
        self.h1.__post_init__()
        if (
            type(self.proposal_prefix_depth) is not int
            or not 1 <= self.proposal_prefix_depth <= 8
            or len(self.causal_roles) != self.proposal_prefix_depth
        ):
            raise ValueError("H2 causal evidence must cover the exact nonzero proposal prefix")
        if any(not isinstance(row, CausalRoleDecision) for row in self.causal_roles):
            raise TypeError("H2 causal evidence must use typed CausalRoleDecision values")
        for row in self.causal_roles:
            row.__post_init__()
            row.causal_grid.assert_integrity()
        if any(row.role is not CausalRole.DEAD for row in self.causal_roles):
            raise ValueError("first-work token folding is restricted to causally dead units")
        if any(len(row.site_ids) != 1 for row in self.causal_roles) or len(
            {row.site_ids[0] for row in self.causal_roles}
        ) != len(self.causal_roles):
            raise ValueError("H2 causal decisions must bind one unique site per proposal rank")
        if tuple(row.site_ids[0] for row in self.causal_roles) != self.h1.proposal_order[
            : self.proposal_prefix_depth
        ]:
            raise ValueError("H2 causal evidence crossed the frozen H1 proposal order")
        if not isinstance(self.comparator, FoldComparatorDecision) or not self.comparator.passed:
            raise ValueError("physical folding lacks a passing matched-random comparator")
        self.comparator.__post_init__()
        if not isinstance(self.execution_trace, CompactExecutionTrace):
            raise TypeError("physical folding requires a typed compact execution trace")
        self.execution_trace.__post_init__()
        for name in (
            "candidate_method_sha256",
            "settings_sha256",
            "calibration_b_partition_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if (
            self.candidate_method_sha256 != self.comparator.candidate_method_sha256
            or self.candidate_method_sha256
            != self.execution_trace.candidate_method_sha256
        ):
            raise ValueError("H2 comparator and execution trace crossed candidate methods")
        if self.h1.settings_sha256 != self.settings_sha256:
            raise ValueError("H1 settings crossed physical folding")
        if any(row.settings_sha256 != self.settings_sha256 for row in self.causal_roles):
            raise ValueError("H2 causal-role settings crossed physical folding")
        if any(
            row.partition != "calibration_b"
            or row.partition_sha256 != self.calibration_b_partition_sha256
            for row in self.causal_roles
        ):
            raise ValueError("H2 causal roles crossed the Calibration-B partition")
        if any(
            tuple(
                sorted(
                    {spec.case.prompt_group_id for spec in row.causal_grid.specs}
                )
            )
            != self.h1.calibration_b_group_ids
            for row in self.causal_roles
        ):
            raise ValueError("H2 causal roles crossed the Calibration-B prompt groups")
        comparator_work = self.comparator.case_evidence[0].candidate_work
        expected_work_modules = tuple(
            sorted(role.site_ids[0] for role in self.causal_roles)
        )
        expected_work_steps = tuple(
            sorted(
                {
                    spec.cell.step_index
                    for role in self.causal_roles
                    for spec in role.causal_grid.specs
                }
            )
        )
        if (
            comparator_work.evaluated_modules != expected_work_modules
            or comparator_work.evaluated_steps != expected_work_steps
        ):
            raise ValueError(
                "H2 exact-work schedule crossed the causal module/step authorization"
            )
        calibration_b_case_digests = self.causal_roles[0].causal_grid.case_digests
        if any(
            role.causal_grid.case_digests != calibration_b_case_digests
            for role in self.causal_roles
        ):
            raise ValueError("H2 causal roles crossed the Calibration-B case roster")
        h1_case_digests = tuple(
            sorted(
                {
                    pair.case.digest
                    for observation in self.h1.calibration_b_observations
                    for pair in observation.causal_pair_evidence
                }
            )
        )
        if (
            len(h1_case_digests) != H2_CASES
            or self.comparator.case_digests != h1_case_digests
            or calibration_b_case_digests != h1_case_digests
        ):
            raise ValueError(
                "H1/H2 comparator and causal grids crossed the exact Calibration-B case roster"
            )
        expected_cases: dict[str, str] = {}
        expected_cells: dict[str, CausalCell] = {}
        expected_trace_addresses: set[tuple[str, str]] = set()
        for role in self.causal_roles:
            for spec in role.causal_grid.specs:
                case_digest = spec.case.digest
                case_id = expected_cases.setdefault(case_digest, spec.case.case_id)
                if case_id != spec.case.case_id:
                    raise ValueError("H2 causal grids crossed their case roster")
                cell_sha256 = spec.cell.receipt_sha256
                cell = expected_cells.setdefault(cell_sha256, spec.cell)
                if cell != spec.cell:
                    raise ValueError("H2 causal grids crossed their cell addresses")
                expected_trace_addresses.add((case_digest, cell_sha256))
        for event in self.execution_trace.events:
            if (
                event.case_digest not in expected_cases
                or event.case_id != expected_cases[event.case_digest]
            ):
                raise ValueError(
                    "H2 compact execution crossed the Calibration-B case roster"
                )
            cell = expected_cells.get(event.causal_cell_sha256)
            if cell is None:
                raise ValueError(
                    "H2 compact execution crossed the Calibration-B causal grid"
                )
            if (
                event.step_index != cell.step_index
                or event.module_name != cell.site_id
            ):
                raise ValueError(
                    "H2 compact execution crossed its causal step/module address"
                )
        actual_trace_addresses = {
            (event.case_digest, event.causal_cell_sha256)
            for event in self.execution_trace.events
        }
        if (
            actual_trace_addresses != expected_trace_addresses
            or len(self.execution_trace.events) != len(expected_trace_addresses)
        ):
            raise ValueError(
                "H2 compact execution did not cover the exact Calibration-B causal grid"
            )
        if {
            event.case_digest for event in self.execution_trace.events
        } != set(h1_case_digests):
            raise ValueError(
                "H2 compact execution crossed the exact Calibration-B case roster"
            )
        if len({row.scheduler_trajectory_sha256 for row in self.causal_roles}) != 1:
            raise ValueError("H2 causal roles crossed scheduler trajectories")
        scheduler_trajectory_sha256 = self.causal_roles[0].scheduler_trajectory_sha256
        if (
            self.h1.scheduler_trajectory_sha256 != scheduler_trajectory_sha256
            or self.comparator.settings_sha256 != self.settings_sha256
            or self.execution_trace.settings_sha256 != self.settings_sha256
            or self.execution_trace.partition != "calibration_b"
            or self.execution_trace.partition_sha256
            != self.calibration_b_partition_sha256
            or self.comparator.scheduler_trajectory_sha256
            != scheduler_trajectory_sha256
            or self.execution_trace.scheduler_trajectory_sha256
            != scheduler_trajectory_sha256
        ):
            raise ValueError("H2 comparison/execution crossed settings or scheduler trajectory")
        if (
            self.h1.calibration_b_partition_sha256
            != self.calibration_b_partition_sha256
            or self.comparator.calibration_b_partition_sha256
            != self.calibration_b_partition_sha256
        ):
            raise ValueError("H1/H2 Calibration-B partitions crossed")
        if self.comparator.calibration_b_group_ids != self.h1.calibration_b_group_ids:
            raise ValueError("H1/H2 Calibration-B prompt groups crossed")
        if (
            self.comparator.fold_map_sha256 != self.execution_trace.fold_map_sha256
            or self.comparator.source_token_count != self.execution_trace.input_token_count
            or self.comparator.candidate_retained_tokens
            != self.execution_trace.executed_token_count
        ):
            raise ValueError("H2 comparator and compact execution crossed fold-map custody")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(
            {
                "calibration_b_partition_sha256": (
                    self.calibration_b_partition_sha256
                ),
                "candidate_method_sha256": self.candidate_method_sha256,
                "causal_role_receipts": tuple(
                    row.receipt_sha256 for row in self.causal_roles
                ),
                "comparator_sha256": self.comparator.receipt_sha256,
                "execution_trace_sha256": self.execution_trace.receipt_sha256,
                "h1_sha256": self.h1.receipt_sha256,
                "proposal_prefix_depth": self.proposal_prefix_depth,
                "settings_sha256": self.settings_sha256,
            }
        )

    @property
    def fold_map_sha256(self) -> str:
        return self.execution_trace.fold_map_sha256

    @property
    def causal_authorization_sha256(self) -> str:
        return self.h1.receipt_sha256

    @property
    def implementation_sha256(self) -> str:
        return self.execution_trace.implementation_sha256

    @property
    def execution_trace_sha256(self) -> str:
        return self.execution_trace.execution_trace_sha256

    @property
    def input_token_count(self) -> int:
        return self.execution_trace.input_token_count

    @property
    def executed_token_count(self) -> int:
        return self.execution_trace.executed_token_count

    @property
    def compact_tensor_executed(self) -> bool:
        return self.execution_trace.compact_tensor_executed

    @property
    def dense_fallback_used(self) -> bool:
        return self.execution_trace.dense_fallback_used

    @property
    def scheduler_trajectory_sha256(self) -> str:
        return self.causal_roles[0].scheduler_trajectory_sha256


def authorize_physical_fold(
    *,
    fold_map: FoldMap,
    h1: H1Decision,
    causal_roles: Sequence[CausalRoleDecision],
    comparator: FoldComparatorDecision,
    execution_trace: CompactExecutionTrace,
    settings_sha256: str,
    calibration_b_partition_sha256: str,
    proposal_prefix_depth: int,
) -> PhysicalFoldExecutionReceipt:
    if not isinstance(fold_map, FoldMap):
        raise TypeError("H2 authorization requires an exact FoldMap")
    if (
        comparator.fold_map_sha256 != fold_map.receipt_sha256
        or execution_trace.fold_map_sha256 != fold_map.receipt_sha256
    ):
        raise ValueError("H2 typed evidence crossed the supplied fold map")
    return PhysicalFoldExecutionReceipt._create(
        h1=h1,
        causal_roles=tuple(causal_roles),
        comparator=comparator,
        execution_trace=execution_trace,
        candidate_method_sha256=execution_trace.candidate_method_sha256,
        settings_sha256=require_sha256(settings_sha256, "H2 settings"),
        calibration_b_partition_sha256=require_sha256(
            calibration_b_partition_sha256, "H2 Calibration-B partition"
        ),
        proposal_prefix_depth=proposal_prefix_depth,
    )


def _uniform_group(indices: Iterable[int]) -> FoldGroup:
    sources = tuple(sorted(indices))
    return FoldGroup(sources, tuple([1.0 / len(sources)] * len(sources)))


def spatial_stride_fold(grid: TokenGrid, *, stride: int = 2) -> FoldMap:
    """Fold non-overlapping spatial cells independently inside every frame."""

    if stride <= 1 or grid.height % stride or grid.width % stride:
        raise ValueError("spatial stride must divide height and width and exceed one")
    groups = []
    for frame in range(grid.frames):
        for row in range(0, grid.height, stride):
            for column in range(0, grid.width, stride):
                groups.append(
                    _uniform_group(
                        grid.flat_index(frame, row + dy, column + dx)
                        for dy in range(stride)
                        for dx in range(stride)
                    )
                )
    return FoldMap(grid.size, tuple(groups), "spatial")


def temporal_stride_fold(grid: TokenGrid, *, stride: int = 2) -> FoldMap:
    """Fold adjacent latent frames and preserve an incomplete tail exactly.

    Motif's frozen 121-frame output maps to 31 latent frames.  Requiring exact
    divisibility would make stride two unusable on the first target, so the
    final latent frame is a declared singleton rather than silently dropped or
    wrapped into a nonlocal group.
    """

    if type(stride) is not int or stride <= 1:
        raise ValueError("temporal stride must be an integer exceeding one")
    groups = []
    for frame in range(0, grid.frames, stride):
        stop = min(frame + stride, grid.frames)
        for row in range(grid.height):
            for column in range(grid.width):
                groups.append(
                    _uniform_group(
                        grid.flat_index(source_frame, row, column)
                        for source_frame in range(frame, stop)
                    )
                )
    return FoldMap(grid.size, tuple(groups), "temporal")


def fit_similarity_pair_fold(
    calibration: np.ndarray,
    *,
    candidate_window: int = 32,
    max_representation_bytes: int = 512 * 1024 * 1024,
    source_regions: Sequence[str] | None = None,
    protected_indices: Iterable[int] = (),
) -> FoldMap:
    """Greedily pair local calibration tokens by cosine similarity.

    ``calibration`` is ``[samples, tokens, features]`` and must come only from
    the declared calibration partition.  A bounded forward index window keeps
    memory linear and work ``O(tokens * candidate_window)``.  The previous
    dense token-by-token Gram law would allocate about 104 GB for Motif's
    114,080 tokens before overhead and is therefore forbidden.  Stable index
    tie-breaking makes the fitted law reproducible.
    """

    raw = np.asarray(calibration)
    if type(candidate_window) is not int or candidate_window <= 0:
        raise ValueError("candidate_window must be a positive integer")
    if type(max_representation_bytes) is not int or max_representation_bytes <= 0:
        raise ValueError("max_representation_bytes must be a positive integer")
    projected_bytes = int(raw.size) * np.dtype(np.float64).itemsize
    if projected_bytes > max_representation_bytes:
        raise ValueError("calibration representation exceeds the declared memory wall")
    value = np.asarray(raw, dtype=np.float64)
    if value.ndim != 3 or value.shape[1] < 2 or not np.all(np.isfinite(value)):
        raise ValueError("calibration must be finite [samples, tokens, features]")
    representation = value.transpose(1, 0, 2).reshape(value.shape[1], -1)
    representation /= np.maximum(np.linalg.norm(representation, axis=-1, keepdims=True), 1e-12)
    regions = (
        tuple(str(label) for label in source_regions)
        if source_regions is not None
        else tuple("video" for _ in range(value.shape[1]))
    )
    if len(regions) != value.shape[1] or any(not label for label in regions):
        raise ValueError("source_regions must address every calibration token")
    protected = frozenset(int(index) for index in protected_indices)
    if any(not 0 <= index < value.shape[1] for index in protected):
        raise ValueError("protected token index is invalid")
    active = np.ones(value.shape[1], dtype=bool)
    remaining_count = value.shape[1]
    cursor = 0
    groups: list[FoldGroup] = []
    while remaining_count >= 2:
        while cursor < value.shape[1] and not active[cursor]:
            cursor += 1
        first = cursor
        if first in protected:
            groups.append(_uniform_group((first,)))
            active[first] = False
            remaining_count -= 1
            continue
        local = [
            index
            for index in range(first + 1, min(value.shape[1], first + candidate_window + 1))
            if active[index] and index not in protected and regions[index] == regions[first]
        ]
        if not local:
            groups.append(_uniform_group((first,)))
            active[first] = False
            remaining_count -= 1
            continue
        similarities = representation[local] @ representation[first]
        partner = max(
            zip(local, similarities, strict=True),
            key=lambda pair: (float(pair[1]), -pair[0]),
        )
        partner_index = partner[0]
        groups.append(_uniform_group((first, partner_index)))
        active[first] = False
        active[partner_index] = False
        remaining_count -= 2
    if remaining_count:
        groups.append(_uniform_group(np.flatnonzero(active)))
    groups.sort(key=lambda group: group.source_indices[0])
    return FoldMap(value.shape[1], tuple(groups), "learned", regions, protected)


def folded_attention(
    query: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    fold_map: FoldMap,
    *,
    scale: float | None = None,
) -> np.ndarray:
    """Reference K/V-density fold with log-mass-corrected softmax.

    Shapes are ``query=[queries,d]``, ``keys=[source_tokens,d]``, and
    ``values=[source_tokens,value_d]``.  This is exact when keys and values are
    identical inside each group, providing the algebraic parity fixture for a
    future physical attention integration.
    """

    q = np.asarray(query, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2:
        raise ValueError("folded attention expects rank-two query/key/value")
    if k.shape[0] != fold_map.source_size or v.shape[0] != fold_map.source_size:
        raise ValueError("key/value token count does not match fold map")
    if q.shape[1] != k.shape[1]:
        raise ValueError("query and key dimensions differ")
    compact_k = fold_map.fold(k, token_axis=0)
    compact_v = fold_map.fold(v, token_axis=0)
    factor = float(scale) if scale is not None else 1.0 / np.sqrt(k.shape[1])
    logits = q @ compact_k.T * factor + fold_map.log_mass_bias[None, :]
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ compact_v
