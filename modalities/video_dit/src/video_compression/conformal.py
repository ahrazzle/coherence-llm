"""Rankwise split-conformal damage budgets for compression proposals."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping, Sequence

import numpy as np

from .anatomy import H1Observation, H1ScoringEvidence, h1_observations_sha256
from .cases import GenerationCase
from .custody import canonical_sha256, parse_canonical_json, require_sha256

VF001_ALPHA = 0.10
VF001_MIN_GROUPS_PER_RANK = 9
VF001_MAX_PREFIX = 8
VF001_MAX_TOTAL_DAMAGE = 0.10
VF001_CALIBRATION_B_MIN_COVERAGE = 0.875
VF001_CALIBRATION_A_GROUPS = 9
VF001_CALIBRATION_B_GROUPS = 8
VF001_REPLICATES = 2
H3_QUALITY_METRICS = (
    "identity",
    "motion",
    "prompt_detail",
    "temporal_coherence",
)
H3_SCORE_SCHEMA = "video-compression-h3-quality-score/v1"
H3_CALIBRATION_A_CASE_SCHEMA = "video-compression-h3-calibration-a-case/v1"
H3_CALIBRATION_B_CASE_SCHEMA = "video-compression-h3-calibration-b-case/v1"


_H3_DEVELOPMENT_FACTORY_TOKEN = object()
_H3_CALIBRATION_A_CASE_FACTORY_TOKEN = object()
_H3_CALIBRATION_FACTORY_TOKEN = object()
_H3_CALIBRATION_B_CASE_FACTORY_TOKEN = object()
_H3_CALIBRATION_B_FACTORY_TOKEN = object()
_H3_DECISION_FACTORY_TOKEN = object()


@dataclass(frozen=True, init=False)
class H3DevelopmentPredictionEvidence:
    """Development LOO predictions derived from one exact H1 scoring artifact."""

    h1_scoring_evidence_sha256: str
    h1_development_observations_sha256: str
    development_partition_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    proposal_order: tuple[str, ...]
    proposal_order_sha256: str
    rank_predictions: tuple[tuple[int, str, tuple[tuple[str, float], ...]], ...]
    prediction_bank_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "H3 development evidence must come from "
            "build_h3_development_prediction_evidence"
        )

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "H3DevelopmentPredictionEvidence":
        if _token is not _H3_DEVELOPMENT_FACTORY_TOKEN:
            raise TypeError("H3 development evidence factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H3 development-evidence factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "artifact_sha256"
        }

    def assert_integrity(self) -> None:
        for name in (
            "h1_scoring_evidence_sha256",
            "h1_development_observations_sha256",
            "development_partition_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "proposal_order_sha256",
            "prediction_bank_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if (
            not self.proposal_order
            or len(self.proposal_order) > VF001_MAX_PREFIX
            or len(set(self.proposal_order)) != len(self.proposal_order)
            or any(type(proposal) is not str or not proposal for proposal in self.proposal_order)
            or canonical_sha256({"proposal_order": self.proposal_order})
            != self.proposal_order_sha256
        ):
            raise ValueError("H3 development proposal order crossed H1 custody")
        expected_ranks = tuple(range(1, len(self.proposal_order) + 1))
        ranks = tuple(row[0] for row in self.rank_predictions)
        proposals = tuple(row[1] for row in self.rank_predictions)
        if ranks != expected_ranks or proposals != self.proposal_order:
            raise ValueError("H3 development ranks crossed the frozen H1 proposal order")
        group_rows = tuple(tuple(group for group, _value in row[2]) for row in self.rank_predictions)
        if (
            not group_rows
            or len(group_rows[0]) != 8
            or len(set(group_rows[0])) != 8
            or tuple(sorted(group_rows[0])) != group_rows[0]
            or any(groups != group_rows[0] for groups in group_rows[1:])
        ):
            raise ValueError("H3 development predictions need the same eight H1 groups per rank")
        if any(
            not math.isfinite(float(value)) or float(value) < 0.0
            for _rank, _proposal, rows in self.rank_predictions
            for _group, value in rows
        ):
            raise ValueError("H3 development predictions must be finite and non-negative")
        if canonical_sha256(self.rank_predictions) != self.prediction_bank_sha256:
            raise ValueError("H3 development prediction bank crossed its receipt")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H3 development evidence crossed its artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    @property
    def rank_ids(self) -> tuple[int, ...]:
        return tuple(row[0] for row in self.rank_predictions)

    @property
    def proposal_ids(self) -> tuple[str, ...]:
        return tuple(row[1] for row in self.rank_predictions)

    @property
    def group_ids(self) -> tuple[str, ...]:
        return tuple(group for group, _value in self.rank_predictions[0][2])

    @property
    def predicted_damage_by_rank(self) -> dict[int, dict[str, float]]:
        self.assert_integrity()
        return {
            rank: {group: float(value) for group, value in rows}
            for rank, _proposal, rows in self.rank_predictions
        }


def build_h3_development_prediction_evidence(
    scoring_evidence: H1ScoringEvidence,
    development_observations: Sequence[H1Observation],
    *,
    scoring_evidence_sha256: str,
    development_observations_sha256: str,
) -> H3DevelopmentPredictionEvidence:
    """Derive rank/group predictions from H1's sealed LOO rows, never a map."""

    if not isinstance(scoring_evidence, H1ScoringEvidence):
        raise TypeError("H3 development evidence needs H1ScoringEvidence")
    scoring_digest = require_sha256(scoring_evidence_sha256, "H1 scoring evidence")
    if scoring_evidence.receipt_sha256 != scoring_digest:
        raise ValueError("H3 development evidence crossed H1 scoring custody")
    rows = tuple(development_observations)
    observations_digest = require_sha256(
        development_observations_sha256, "H1 development observations"
    )
    actual_observations_digest = h1_observations_sha256(rows)
    if (
        observations_digest != actual_observations_digest
        or scoring_evidence.development_observations_sha256 != actual_observations_digest
    ):
        raise ValueError("H3 development observations crossed H1 scoring custody")
    if not 1 <= len(scoring_evidence.proposal_order) <= VF001_MAX_PREFIX:
        raise ValueError("H3 needs one through eight frozen H1 proposals")
    predictions = dict(scoring_evidence.loo_multiaxis_predictions)
    if set(predictions) != {row.observation_id for row in rows}:
        raise ValueError("H3 development LOO predictions crossed H1 observation IDs")
    rank_rows = []
    for rank, proposal in enumerate(scoring_evidence.proposal_order, start=1):
        proposal_rows = sorted(
            (row for row in rows if row.proposal_id == proposal),
            key=lambda row: row.prompt_group_id,
        )
        if len(proposal_rows) != 8:
            raise ValueError("H3 development proposal lacks all eight H1 groups")
        rank_rows.append(
            (
                rank,
                proposal,
                tuple(
                    (row.prompt_group_id, float(predictions[row.observation_id]))
                    for row in proposal_rows
                ),
            )
        )
    canonical_rank_rows = tuple(rank_rows)
    return H3DevelopmentPredictionEvidence._create(
        _token=_H3_DEVELOPMENT_FACTORY_TOKEN,
        h1_scoring_evidence_sha256=scoring_digest,
        h1_development_observations_sha256=actual_observations_digest,
        development_partition_sha256=scoring_evidence.development_partition_sha256,
        settings_sha256=scoring_evidence.settings_sha256,
        scheduler_trajectory_sha256=scoring_evidence.scheduler_trajectory_sha256,
        proposal_order=scoring_evidence.proposal_order,
        proposal_order_sha256=canonical_sha256(
            {"proposal_order": scoring_evidence.proposal_order}
        ),
        rank_predictions=canonical_rank_rows,
        prediction_bank_sha256=canonical_sha256(canonical_rank_rows),
    )


def _require_bytes(value: object, label: str) -> bytes:
    if type(value) is not bytes or not value:
        raise TypeError(f"{label} must be non-empty bytes")
    return value


def _exact_keys(value: object, expected: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{label} keys crossed the frozen schema")
    return value


def _h3_score_values(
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
    if payload["schema_version"] != H3_SCORE_SCHEMA:
        raise ValueError("H3 quality-score schema drifted")
    if payload["output_sha256"] != hashlib.sha256(output).hexdigest():
        raise ValueError("H3 quality score crossed its decoded output bytes")
    scores = payload["scores"]
    if not isinstance(scores, Mapping) or set(scores) != set(H3_QUALITY_METRICS):
        raise ValueError("H3 quality score metric set drifted")
    values = tuple((metric, float(scores[metric])) for metric in H3_QUALITY_METRICS)
    if any(
        type(scores[metric]) is bool
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
        for metric, value in values
    ):
        raise ValueError("H3 quality scores must be finite and lie in [0, 1]")
    return (
        require_sha256(payload["evaluator_contract_sha256"], "H3 evaluator contract"),
        require_sha256(payload["rubric_sha256"], "H3 rubric"),
        values,
    )


def _h3_damage(
    baseline: tuple[tuple[str, float], ...],
    arm: tuple[tuple[str, float], ...],
) -> float:
    if tuple(name for name, _value in baseline) != H3_QUALITY_METRICS or tuple(
        name for name, _value in arm
    ) != H3_QUALITY_METRICS:
        raise ValueError("H3 damage inputs crossed the frozen metric order")
    raw = float(
        np.mean(
            [
                left - right
                for (_name, left), (_other, right) in zip(
                    baseline, arm, strict=True
                )
            ]
        )
    )
    if not math.isfinite(raw):
        raise ValueError("H3 damage must be finite")
    # Quality improvements cannot purchase extra surgery.  Positive-is-worse
    # damage is therefore clipped at zero before conformal calibration.
    return max(0.0, raw)


def _rank_prediction_rows(
    development: H3DevelopmentPredictionEvidence, rank: int
) -> tuple[tuple[str, float], ...]:
    if type(rank) is not int or not 1 <= rank <= len(development.rank_predictions):
        raise ValueError("H3 Calibration-A rank crossed development evidence")
    row = development.rank_predictions[rank - 1]
    if row[0] != rank or row[1] != development.proposal_order[rank - 1]:
        raise ValueError("H3 development rank row crossed its proposal order")
    return row[2]


@dataclass(frozen=True, init=False)
class H3CalibrationACaseEvidence:
    """One exact Calibration-A case at one frozen proposal-prefix rank."""

    case: GenerationCase
    rank: int
    proposal_order: tuple[str, ...]
    prefix_proposal_ids: tuple[str, ...]
    candidate_method_sha256: str
    development_prediction_evidence_sha256: str
    h1_scoring_evidence_sha256: str
    proposal_order_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    calibration_a_partition_sha256: str
    rank_prediction_rows: tuple[tuple[str, float], ...]
    baseline_decoded_output_bytes: bytes
    candidate_decoded_output_bytes: bytes
    baseline_score_bytes: bytes
    candidate_score_bytes: bytes
    baseline_scores: tuple[tuple[str, float], ...]
    candidate_scores: tuple[tuple[str, float], ...]
    evaluator_contract_sha256: str
    rubric_sha256: str
    predicted_damage: float
    observed_damage: float
    residual: float
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "H3 Calibration-A case evidence must come from "
            "record_h3_calibration_a_case_evidence"
        )

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "H3CalibrationACaseEvidence":
        if _token is not _H3_CALIBRATION_A_CASE_FACTORY_TOKEN:
            raise TypeError("H3 Calibration-A case factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H3 Calibration-A case factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "baseline_decoded_output_sha256": hashlib.sha256(
                self.baseline_decoded_output_bytes
            ).hexdigest(),
            "baseline_score_sha256": hashlib.sha256(self.baseline_score_bytes).hexdigest(),
            "calibration_a_partition_sha256": self.calibration_a_partition_sha256,
            "candidate_decoded_output_sha256": hashlib.sha256(
                self.candidate_decoded_output_bytes
            ).hexdigest(),
            "candidate_method_sha256": self.candidate_method_sha256,
            "candidate_score_sha256": hashlib.sha256(self.candidate_score_bytes).hexdigest(),
            "case_sha256": self.case.digest,
            "development_prediction_evidence_sha256": (
                self.development_prediction_evidence_sha256
            ),
            "evaluator_contract_sha256": self.evaluator_contract_sha256,
            "h1_scoring_evidence_sha256": self.h1_scoring_evidence_sha256,
            "observed_damage": self.observed_damage,
            "predicted_damage": self.predicted_damage,
            "prefix_proposal_ids": self.prefix_proposal_ids,
            "proposal_order": self.proposal_order,
            "proposal_order_sha256": self.proposal_order_sha256,
            "rank": self.rank,
            "rank_prediction_rows": self.rank_prediction_rows,
            "residual": self.residual,
            "rubric_sha256": self.rubric_sha256,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "schema_version": H3_CALIBRATION_A_CASE_SCHEMA,
            "settings_sha256": self.settings_sha256,
        }

    def assert_integrity(self) -> None:
        if not isinstance(self.case, GenerationCase):
            raise TypeError("H3 Calibration-A evidence needs an exact GenerationCase")
        self.case.__post_init__()
        if self.case.partition != "calibration_a" or self.case.initial_latent_sha256 is None:
            raise ValueError("H3 Calibration-A case crossed its partition/latent custody")
        for name in (
            "candidate_method_sha256",
            "development_prediction_evidence_sha256",
            "h1_scoring_evidence_sha256",
            "proposal_order_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "calibration_a_partition_sha256",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if (
            type(self.rank) is not int
            or not 1 <= self.rank <= len(self.proposal_order)
            or self.prefix_proposal_ids != self.proposal_order[: self.rank]
            or len(set(self.proposal_order)) != len(self.proposal_order)
            or any(type(item) is not str or not item for item in self.proposal_order)
            or canonical_sha256({"proposal_order": self.proposal_order})
            != self.proposal_order_sha256
            or self.case.settings_sha256 != self.settings_sha256
        ):
            raise ValueError("H3 Calibration-A prefix/order/settings custody crossed")
        if (
            len(self.rank_prediction_rows) != 8
            or len({group for group, _value in self.rank_prediction_rows}) != 8
            or tuple(sorted(self.rank_prediction_rows)) != self.rank_prediction_rows
            or any(
                not math.isfinite(float(value)) or float(value) < 0.0
                for _group, value in self.rank_prediction_rows
            )
        ):
            raise ValueError("H3 Calibration-A prediction row is malformed")
        for name in (
            "baseline_decoded_output_bytes",
            "candidate_decoded_output_bytes",
            "baseline_score_bytes",
            "candidate_score_bytes",
        ):
            _require_bytes(getattr(self, name), f"H3 Calibration-A {name}")
        base_eval, base_rubric, baseline = _h3_score_values(
            self.baseline_score_bytes,
            decoded_output_bytes=self.baseline_decoded_output_bytes,
            label="Calibration-A baseline",
        )
        arm_eval, arm_rubric, candidate = _h3_score_values(
            self.candidate_score_bytes,
            decoded_output_bytes=self.candidate_decoded_output_bytes,
            label="Calibration-A candidate",
        )
        if (
            self.baseline_scores != baseline
            or self.candidate_scores != candidate
            or {base_eval, arm_eval} != {self.evaluator_contract_sha256}
            or {base_rubric, arm_rubric} != {self.rubric_sha256}
        ):
            raise ValueError("H3 Calibration-A scores crossed output/evaluator/rubric evidence")
        predicted = max(float(value) for _group, value in self.rank_prediction_rows)
        observed = _h3_damage(baseline, candidate)
        residual = max(0.0, observed - predicted)
        if (
            self.predicted_damage != predicted
            or self.observed_damage != observed
            or self.residual != residual
        ):
            raise ValueError("H3 Calibration-A residual crossed retained case evidence")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H3 Calibration-A case crossed its artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256


def record_h3_calibration_a_case_evidence(
    case: GenerationCase,
    development_prediction_evidence: H3DevelopmentPredictionEvidence,
    *,
    rank: int,
    candidate_method_sha256: str,
    scheduler_trajectory_sha256: str,
    calibration_a_partition_sha256: str,
    baseline_decoded_output_bytes: bytes,
    candidate_decoded_output_bytes: bytes,
    baseline_score_bytes: bytes,
    candidate_score_bytes: bytes,
) -> H3CalibrationACaseEvidence:
    """Derive one Calibration-A residual from retained outputs and score bytes."""

    if not isinstance(development_prediction_evidence, H3DevelopmentPredictionEvidence):
        raise TypeError("H3 Calibration-A case needs typed development predictions")
    development_prediction_evidence.assert_integrity()
    if not isinstance(case, GenerationCase):
        raise TypeError("H3 Calibration-A case needs a GenerationCase")
    rows = _rank_prediction_rows(development_prediction_evidence, rank)
    baseline_output = _require_bytes(
        baseline_decoded_output_bytes, "H3 Calibration-A baseline output"
    )
    candidate_output = _require_bytes(
        candidate_decoded_output_bytes, "H3 Calibration-A candidate output"
    )
    baseline_score = _require_bytes(
        baseline_score_bytes, "H3 Calibration-A baseline score"
    )
    candidate_score = _require_bytes(
        candidate_score_bytes, "H3 Calibration-A candidate score"
    )
    base_eval, base_rubric, baseline = _h3_score_values(
        baseline_score,
        decoded_output_bytes=baseline_output,
        label="Calibration-A baseline",
    )
    arm_eval, arm_rubric, candidate = _h3_score_values(
        candidate_score,
        decoded_output_bytes=candidate_output,
        label="Calibration-A candidate",
    )
    if base_eval != arm_eval or base_rubric != arm_rubric:
        raise ValueError("H3 Calibration-A arms crossed evaluator or rubric custody")
    predicted = max(float(value) for _group, value in rows)
    observed = _h3_damage(baseline, candidate)
    return H3CalibrationACaseEvidence._create(
        _token=_H3_CALIBRATION_A_CASE_FACTORY_TOKEN,
        case=case,
        rank=rank,
        proposal_order=development_prediction_evidence.proposal_order,
        prefix_proposal_ids=development_prediction_evidence.proposal_order[:rank],
        candidate_method_sha256=require_sha256(
            candidate_method_sha256, "H3 Calibration-A candidate method"
        ),
        development_prediction_evidence_sha256=(
            development_prediction_evidence.receipt_sha256
        ),
        h1_scoring_evidence_sha256=(
            development_prediction_evidence.h1_scoring_evidence_sha256
        ),
        proposal_order_sha256=development_prediction_evidence.proposal_order_sha256,
        settings_sha256=development_prediction_evidence.settings_sha256,
        scheduler_trajectory_sha256=require_sha256(
            scheduler_trajectory_sha256, "H3 Calibration-A scheduler trajectory"
        ),
        calibration_a_partition_sha256=require_sha256(
            calibration_a_partition_sha256, "H3 Calibration-A partition"
        ),
        rank_prediction_rows=rows,
        baseline_decoded_output_bytes=baseline_output,
        candidate_decoded_output_bytes=candidate_output,
        baseline_score_bytes=baseline_score,
        candidate_score_bytes=candidate_score,
        baseline_scores=baseline,
        candidate_scores=candidate,
        evaluator_contract_sha256=base_eval,
        rubric_sha256=base_rubric,
        predicted_damage=predicted,
        observed_damage=observed,
        residual=max(0.0, observed - predicted),
    )


@dataclass(frozen=True, init=False)
class RankwiseAuthorization:
    alpha: float
    rank_upper_bounds: tuple[float, ...]
    calibration_counts: tuple[int, ...]
    calibration_partition_id: str
    calibration_partition_sha256: str
    calibration_residuals_sha256: str

    @classmethod
    def _create(cls, **fields: object) -> "RankwiseAuthorization":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("rankwise authorization factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if self.alpha != VF001_ALPHA:
            raise ValueError("VF-001 alpha is frozen at 0.10")
        if not self.rank_upper_bounds or len(self.rank_upper_bounds) > VF001_MAX_PREFIX:
            raise ValueError("rankwise bounds must cover one through eight ranks")
        if len(self.calibration_counts) != len(self.rank_upper_bounds):
            raise ValueError("rankwise counts and bounds differ")
        if not all(
            math.isfinite(float(bound)) and float(bound) >= 0.0
            for bound in self.rank_upper_bounds
        ):
            raise ValueError("rankwise bounds must be finite and non-negative")
        if not all(
            type(count) is int and count >= VF001_MIN_GROUPS_PER_RANK
            for count in self.calibration_counts
        ):
            raise ValueError("rankwise calibration counts are underpowered")
        if self.calibration_partition_id != "calibration_a":
            raise ValueError("rankwise authorization must come from calibration_a")
        require_sha256(self.calibration_partition_sha256, "calibration partition")
        require_sha256(self.calibration_residuals_sha256, "calibration residuals")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(self)


def _split_conformal_upper(values: Sequence[float], alpha: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered or not all(math.isfinite(value) and value >= 0.0 for value in ordered):
        raise ValueError("calibration residuals must be finite, non-negative, and non-empty")
    rank = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    if rank > len(ordered):
        raise ValueError("calibration sample is too small for requested alpha")
    return ordered[rank - 1]


def fit_rankwise_authorization(
    residuals_by_rank: Mapping[int, Mapping[str, float]],
    *,
    alpha: float,
    calibration_partition_id: str,
    calibration_partition_sha256: str,
    min_samples_per_rank: int = VF001_MIN_GROUPS_PER_RANK,
) -> RankwiseAuthorization:
    if alpha != VF001_ALPHA:
        raise ValueError("VF-001 alpha is frozen at 0.10")
    if min_samples_per_rank != VF001_MIN_GROUPS_PER_RANK:
        raise ValueError("VF-001 needs exactly the frozen nine-group minimum")
    if calibration_partition_id != "calibration_a":
        raise ValueError("rankwise bounds may be fit only on calibration_a")
    require_sha256(calibration_partition_sha256, "calibration partition")
    ranks = sorted(residuals_by_rank)
    if ranks != list(range(1, len(ranks) + 1)):
        raise ValueError("rankwise calibration must contain contiguous ranks from one")
    if len(ranks) > VF001_MAX_PREFIX:
        raise ValueError("VF-001 candidate grid ends at rank eight")
    group_sets = []
    for rank in ranks:
        groups = residuals_by_rank[rank]
        if not isinstance(groups, Mapping) or any(not str(group_id) for group_id in groups):
            raise ValueError("rankwise residuals must be keyed by independent prompt group")
        group_sets.append(set(groups))
    if any(groups != group_sets[0] for groups in group_sets[1:]):
        raise ValueError("every rank must cover the same independent prompt groups")
    counts = tuple(len(residuals_by_rank[rank]) for rank in ranks)
    if any(count < min_samples_per_rank for count in counts):
        raise ValueError("rankwise calibration is underpowered")
    bounds = tuple(
        _split_conformal_upper(tuple(residuals_by_rank[rank].values()), alpha)
        for rank in ranks
    )
    return RankwiseAuthorization._create(
        alpha=alpha,
        rank_upper_bounds=bounds,
        calibration_counts=counts,
        calibration_partition_id=calibration_partition_id,
        calibration_partition_sha256=calibration_partition_sha256,
        calibration_residuals_sha256=canonical_sha256(residuals_by_rank),
    )


def authorized_prefix_budget(
    predicted_damage_by_rank: Mapping[int, Mapping[str, float]],
    authorization: RankwiseAuthorization,
) -> int:
    """Return the longest global prefix using max-over-development prediction."""

    values = _aggregate_development_predictions(predicted_damage_by_rank)
    if len(values) > len(authorization.rank_upper_bounds):
        raise ValueError("candidate has ranks absent from calibration")
    budget = 0
    cumulative = 0.0
    for index, value in enumerate(values):
        if not math.isfinite(value) or value < 0:
            raise ValueError("predicted damages must be finite and non-negative")
        cumulative += value + authorization.rank_upper_bounds[index]
        if cumulative >= VF001_MAX_TOTAL_DAMAGE:
            break
        budget = index + 1
    return budget


def _aggregate_development_predictions(
    predicted_damage_by_rank: Mapping[int, Mapping[str, float]],
) -> tuple[float, ...]:
    """Freeze the one global vector as each rank's max over eight dev groups."""

    ranks = sorted(predicted_damage_by_rank)
    if ranks != list(range(1, len(ranks) + 1)) or len(ranks) > VF001_MAX_PREFIX:
        raise ValueError("development predictions need contiguous ranks one through eight")
    if not ranks:
        return ()
    group_sets = [set(predicted_damage_by_rank[rank]) for rank in ranks]
    if len(group_sets[0]) != 8 or any(groups != group_sets[0] for groups in group_sets[1:]):
        raise ValueError("every predicted rank needs the same eight development prompt groups")
    maxima = []
    for rank in ranks:
        values = tuple(float(value) for value in predicted_damage_by_rank[rank].values())
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("predicted damages must be finite and non-negative")
        maxima.append(max(values))
    return tuple(maxima)


def validate_calibration_b_coverage(
    actual_cumulative_damage_by_group: Mapping[str, float],
    *,
    authorized_budget: int,
    authorization: RankwiseAuthorization,
    calibration_b_partition_sha256: str,
) -> float:
    """Validate—never refit—the frozen global prefix on Calibration B.

    Calibration B has eight independent prompt groups.  At least seven must
    remain strictly below the 0.10 cumulative-damage wall.  The authorized
    prefix is one global integer; per-group or per-prompt budgets are absent
    from this interface by design.
    """

    require_sha256(calibration_b_partition_sha256, "calibration B partition")
    if type(authorized_budget) is not int or not 0 <= authorized_budget <= len(
        authorization.rank_upper_bounds
    ):
        raise ValueError("Calibration-B budget is not a valid global prefix")
    if len(actual_cumulative_damage_by_group) != 8 or any(
        not str(group_id) for group_id in actual_cumulative_damage_by_group
    ):
        raise ValueError("Calibration B must contain exactly eight independent groups")
    values = tuple(float(value) for value in actual_cumulative_damage_by_group.values())
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("Calibration-B damages must be finite and non-negative")
    coverage = sum(value < VF001_MAX_TOTAL_DAMAGE for value in values) / len(values)
    if coverage < VF001_CALIBRATION_B_MIN_COVERAGE:
        raise ValueError("Calibration-B coverage missed the frozen seven-of-eight wall")
    return coverage


def fit_global_threshold_bound(
    residuals_by_rank: Mapping[int, Mapping[str, float]],
    *,
    calibration_partition_sha256: str,
) -> float:
    """Frozen H3 comparator: one pooled-by-group bound repeated at every rank."""

    require_sha256(calibration_partition_sha256, "calibration partition")
    ranks = sorted(residuals_by_rank)
    if ranks != list(range(1, len(ranks) + 1)) or not ranks:
        raise ValueError("global comparator requires contiguous ranks from one")
    group_sets = [set(residuals_by_rank[rank]) for rank in ranks]
    if len(group_sets[0]) < VF001_MIN_GROUPS_PER_RANK or any(
        groups != group_sets[0] for groups in group_sets[1:]
    ):
        raise ValueError("global comparator needs the same nine prompt groups at every rank")
    per_group_max = []
    for group in sorted(group_sets[0]):
        values = [float(residuals_by_rank[rank][group]) for rank in ranks]
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("global comparator residuals must be finite and non-negative")
        per_group_max.append(max(values))
    return _split_conformal_upper(per_group_max, VF001_ALPHA)


@dataclass(frozen=True, init=False)
class GlobalThresholdComparator:
    alpha: float
    upper_bound: float
    calibration_partition_sha256: str
    calibration_residuals_sha256: str

    @classmethod
    def _create(cls, **fields: object) -> "GlobalThresholdComparator":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("global comparator factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if self.alpha != VF001_ALPHA or not math.isfinite(self.upper_bound) or self.upper_bound < 0:
            raise ValueError("global comparator alpha/bound drifted")
        require_sha256(self.calibration_partition_sha256, "global calibration partition")
        require_sha256(self.calibration_residuals_sha256, "global calibration residuals")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(self)


def fit_global_threshold_comparator(
    residuals_by_rank: Mapping[int, Mapping[str, float]],
    *,
    calibration_partition_sha256: str,
) -> GlobalThresholdComparator:
    return GlobalThresholdComparator._create(
        alpha=VF001_ALPHA,
        upper_bound=fit_global_threshold_bound(
            residuals_by_rank,
            calibration_partition_sha256=calibration_partition_sha256,
        ),
        calibration_partition_sha256=calibration_partition_sha256,
        calibration_residuals_sha256=canonical_sha256(residuals_by_rank),
    )


@dataclass(frozen=True, init=False)
class H3CalibrationEvidence:
    """Retained Calibration-A cases fitted once into both H3 laws."""

    development_prediction_evidence: H3DevelopmentPredictionEvidence
    case_evidence: tuple[H3CalibrationACaseEvidence, ...]
    rankwise_authorization: RankwiseAuthorization
    global_comparator: GlobalThresholdComparator
    development_prediction_evidence_sha256: str
    h1_scoring_evidence_sha256: str
    proposal_order: tuple[str, ...]
    proposal_order_sha256: str
    calibration_partition_id: str
    calibration_partition_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    evaluator_contract_sha256: str
    rubric_sha256: str
    calibration_residuals_sha256: str
    rank_ids: tuple[int, ...]
    group_ids: tuple[str, ...]
    case_digests: tuple[str, ...]
    prefix_method_sha256_by_rank: tuple[tuple[int, str], ...]
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("H3 calibration evidence must come from fit_h3_calibration_evidence")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "H3CalibrationEvidence":
        if _token is not _H3_CALIBRATION_FACTORY_TOKEN:
            raise TypeError("H3 calibration evidence factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H3 calibration-evidence factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "calibration_partition_id": self.calibration_partition_id,
            "calibration_partition_sha256": self.calibration_partition_sha256,
            "calibration_residuals_sha256": self.calibration_residuals_sha256,
            "case_digests": self.case_digests,
            "case_evidence_sha256": tuple(row.receipt_sha256 for row in self.case_evidence),
            "development_prediction_evidence_sha256": (
                self.development_prediction_evidence_sha256
            ),
            "evaluator_contract_sha256": self.evaluator_contract_sha256,
            "global_comparator_sha256": self.global_comparator.receipt_sha256,
            "group_ids": self.group_ids,
            "h1_scoring_evidence_sha256": self.h1_scoring_evidence_sha256,
            "prefix_method_sha256_by_rank": self.prefix_method_sha256_by_rank,
            "proposal_order": self.proposal_order,
            "proposal_order_sha256": self.proposal_order_sha256,
            "rank_ids": self.rank_ids,
            "rankwise_authorization_sha256": self.rankwise_authorization.receipt_sha256,
            "rubric_sha256": self.rubric_sha256,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "settings_sha256": self.settings_sha256,
        }

    def assert_integrity(self) -> None:
        if not isinstance(
            self.development_prediction_evidence, H3DevelopmentPredictionEvidence
        ):
            raise TypeError("H3 Calibration-A evidence needs typed development predictions")
        self.development_prediction_evidence.assert_integrity()
        if (
            type(self.case_evidence) is not tuple
            or any(not isinstance(row, H3CalibrationACaseEvidence) for row in self.case_evidence)
            or not isinstance(self.rankwise_authorization, RankwiseAuthorization)
            or not isinstance(self.global_comparator, GlobalThresholdComparator)
        ):
            raise TypeError("H3 calibration evidence needs retained cases and both typed fits")
        rows, residuals, replay = _derive_h3_calibration_a(
            self.case_evidence, self.development_prediction_evidence
        )
        if self.case_evidence != rows:
            raise ValueError("H3 Calibration-A case evidence is not canonical")
        if self.calibration_partition_id != "calibration_a":
            raise ValueError("H3 calibration evidence must be Calibration A")
        for name in (
            "development_prediction_evidence_sha256",
            "h1_scoring_evidence_sha256",
            "proposal_order_sha256",
            "calibration_partition_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "calibration_residuals_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        for name, expected in replay.items():
            if getattr(self, name) != expected:
                raise ValueError(f"H3 Calibration-A {name} crossed retained case evidence")
        if (
            self.rankwise_authorization.calibration_partition_id
            != self.calibration_partition_id
            or self.rankwise_authorization.calibration_partition_sha256
            != self.calibration_partition_sha256
            or self.global_comparator.calibration_partition_sha256
            != self.calibration_partition_sha256
        ):
            raise ValueError("H3 rankwise/global Calibration-A partitions crossed")
        if (
            self.rankwise_authorization.calibration_residuals_sha256
            != self.calibration_residuals_sha256
            or self.global_comparator.calibration_residuals_sha256
            != self.calibration_residuals_sha256
        ):
            raise ValueError("H3 rankwise/global residual banks crossed")
        expected_rankwise = fit_rankwise_authorization(
            residuals,
            alpha=VF001_ALPHA,
            calibration_partition_id="calibration_a",
            calibration_partition_sha256=self.calibration_partition_sha256,
        )
        expected_global = fit_global_threshold_comparator(
            residuals,
            calibration_partition_sha256=self.calibration_partition_sha256,
        )
        if (
            self.rankwise_authorization != expected_rankwise
            or self.global_comparator != expected_global
        ):
            raise ValueError("H3 Calibration-A fits crossed exact residual evidence")
        if (
            self.rank_ids != tuple(range(1, len(self.rank_ids) + 1))
            or len(self.rank_ids) != len(self.rankwise_authorization.rank_upper_bounds)
            or not self.group_ids
            or len(set(self.group_ids)) != len(self.group_ids)
            or tuple(sorted(self.group_ids)) != self.group_ids
            or any(
                count != len(self.group_ids)
                for count in self.rankwise_authorization.calibration_counts
            )
        ):
            raise ValueError("H3 Calibration-A ranks/groups crossed their shared bank")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H3 calibration evidence crossed its artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256


def _derive_h3_calibration_a(
    case_evidence: Sequence[H3CalibrationACaseEvidence],
    development: H3DevelopmentPredictionEvidence,
) -> tuple[
    tuple[H3CalibrationACaseEvidence, ...],
    dict[int, dict[str, float]],
    dict[str, object],
]:
    if not isinstance(development, H3DevelopmentPredictionEvidence):
        raise TypeError("H3 Calibration-A needs typed development predictions")
    development.assert_integrity()
    rows = tuple(case_evidence)
    expected_count = (
        len(development.proposal_order)
        * VF001_CALIBRATION_A_GROUPS
        * VF001_REPLICATES
    )
    if len(rows) != expected_count or any(
        not isinstance(row, H3CalibrationACaseEvidence) for row in rows
    ):
        raise ValueError("H3 Calibration-A needs 9x2 exact cases at every rank")
    for row in rows:
        row.assert_integrity()
    rows = tuple(
        sorted(
            rows,
            key=lambda row: (
                row.rank,
                row.case.prompt_group_id,
                row.case.replicate_index,
                row.case.case_id,
            ),
        )
    )
    if len({row.receipt_sha256 for row in rows}) != len(rows):
        raise ValueError("H3 Calibration-A reused case/rank evidence")
    ranks = tuple(range(1, len(development.proposal_order) + 1))
    first_rank_rows = tuple(row for row in rows if row.rank == 1)
    case_digests = tuple(sorted(row.case.digest for row in first_rank_rows))
    if len(case_digests) != VF001_CALIBRATION_A_GROUPS * VF001_REPLICATES:
        raise ValueError("H3 Calibration-A rank one lacks its exact case roster")
    case_by_digest = {row.case.digest: row.case for row in first_rank_rows}
    group_ids = tuple(sorted({row.case.prompt_group_id for row in first_rank_rows}))
    if len(group_ids) != VF001_CALIBRATION_A_GROUPS:
        raise ValueError("H3 Calibration-A needs nine independent prompt groups")
    prefix_methods: list[tuple[int, str]] = []
    residuals: dict[int, dict[str, float]] = {}
    for rank in ranks:
        rank_rows = tuple(row for row in rows if row.rank == rank)
        if (
            tuple(sorted(row.case.digest for row in rank_rows)) != case_digests
            or any(row.case != case_by_digest[row.case.digest] for row in rank_rows)
        ):
            raise ValueError("H3 Calibration-A ranks crossed the exact case roster")
        groups = {
            group: tuple(row for row in rank_rows if row.case.prompt_group_id == group)
            for group in group_ids
        }
        if any(
            len(group_rows) != VF001_REPLICATES
            or {row.case.replicate_index for row in group_rows} != {0, 1}
            for group_rows in groups.values()
        ):
            raise ValueError("H3 Calibration-A groups need both frozen replicates")
        methods = {row.candidate_method_sha256 for row in rank_rows}
        if len(methods) != 1:
            raise ValueError("H3 Calibration-A rank crossed candidate methods")
        prefix_methods.append((rank, next(iter(methods))))
        residuals[rank] = {
            group: float(np.mean([row.residual for row in groups[group]]))
            for group in group_ids
        }
    singleton_fields = (
        "development_prediction_evidence_sha256",
        "h1_scoring_evidence_sha256",
        "proposal_order_sha256",
        "settings_sha256",
        "scheduler_trajectory_sha256",
        "calibration_a_partition_sha256",
        "evaluator_contract_sha256",
        "rubric_sha256",
    )
    singleton_values: dict[str, object] = {}
    for field in singleton_fields:
        values = {getattr(row, field) for row in rows}
        if len(values) != 1:
            raise ValueError(f"H3 Calibration-A crossed {field}")
        singleton_values[field] = next(iter(values))
    if (
        singleton_values["development_prediction_evidence_sha256"]
        != development.receipt_sha256
        or singleton_values["h1_scoring_evidence_sha256"]
        != development.h1_scoring_evidence_sha256
        or singleton_values["proposal_order_sha256"]
        != development.proposal_order_sha256
        or singleton_values["settings_sha256"] != development.settings_sha256
        or singleton_values["scheduler_trajectory_sha256"]
        != development.scheduler_trajectory_sha256
        or any(row.proposal_order != development.proposal_order for row in rows)
        or any(
            row.rank_prediction_rows != _rank_prediction_rows(development, row.rank)
            for row in rows
        )
    ):
        raise ValueError("H3 Calibration-A crossed H1 development scoring/order evidence")
    residual_digest = canonical_sha256(residuals)
    return rows, residuals, {
        "development_prediction_evidence_sha256": development.receipt_sha256,
        "h1_scoring_evidence_sha256": development.h1_scoring_evidence_sha256,
        "proposal_order": development.proposal_order,
        "proposal_order_sha256": development.proposal_order_sha256,
        "calibration_partition_sha256": singleton_values[
            "calibration_a_partition_sha256"
        ],
        "settings_sha256": development.settings_sha256,
        "scheduler_trajectory_sha256": development.scheduler_trajectory_sha256,
        "evaluator_contract_sha256": singleton_values["evaluator_contract_sha256"],
        "rubric_sha256": singleton_values["rubric_sha256"],
        "calibration_residuals_sha256": residual_digest,
        "rank_ids": ranks,
        "group_ids": group_ids,
        "case_digests": case_digests,
        "prefix_method_sha256_by_rank": tuple(prefix_methods),
    }


def fit_h3_calibration_evidence(
    case_evidence: Sequence[H3CalibrationACaseEvidence],
    *,
    development_prediction_evidence: H3DevelopmentPredictionEvidence,
    alpha: float,
) -> H3CalibrationEvidence:
    """Fit both H3 laws only from retained exact Calibration-A case evidence."""

    rows, residuals_by_rank, replay = _derive_h3_calibration_a(
        case_evidence, development_prediction_evidence
    )
    calibration_partition_sha256 = replay["calibration_partition_sha256"]
    assert isinstance(calibration_partition_sha256, str)
    rankwise = fit_rankwise_authorization(
        residuals_by_rank,
        alpha=alpha,
        calibration_partition_id="calibration_a",
        calibration_partition_sha256=calibration_partition_sha256,
    )
    global_comparator = fit_global_threshold_comparator(
        residuals_by_rank,
        calibration_partition_sha256=calibration_partition_sha256,
    )
    return H3CalibrationEvidence._create(
        _token=_H3_CALIBRATION_FACTORY_TOKEN,
        development_prediction_evidence=development_prediction_evidence,
        case_evidence=rows,
        rankwise_authorization=rankwise,
        global_comparator=global_comparator,
        calibration_partition_id="calibration_a",
        **replay,
    )


def global_threshold_prefix_budget(
    predicted_damage_by_rank: Mapping[int, Mapping[str, float]], *, global_upper_bound: float
) -> int:
    if not math.isfinite(global_upper_bound) or global_upper_bound < 0.0:
        raise ValueError("global upper bound must be finite and non-negative")
    values = _aggregate_development_predictions(predicted_damage_by_rank)
    cumulative = 0.0
    budget = 0
    for value in values:
        cumulative += value + global_upper_bound
        if cumulative >= VF001_MAX_TOTAL_DAMAGE:
            break
        budget += 1
    return budget


@dataclass(frozen=True, init=False)
class H3CalibrationBCaseEvidence:
    """One exact Calibration-B case under rankwise and global prefix laws."""

    case: GenerationCase
    proposal_order: tuple[str, ...]
    proposal_order_sha256: str
    development_prediction_evidence_sha256: str
    h1_scoring_evidence_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    calibration_b_partition_sha256: str
    rankwise_method_sha256: str
    global_method_sha256: str
    rankwise_budget: int
    global_budget: int
    rankwise_prefix_proposal_ids: tuple[str, ...]
    global_prefix_proposal_ids: tuple[str, ...]
    baseline_decoded_output_bytes: bytes
    rankwise_decoded_output_bytes: bytes
    global_decoded_output_bytes: bytes
    baseline_score_bytes: bytes
    rankwise_score_bytes: bytes
    global_score_bytes: bytes
    baseline_scores: tuple[tuple[str, float], ...]
    rankwise_scores: tuple[tuple[str, float], ...]
    global_scores: tuple[tuple[str, float], ...]
    evaluator_contract_sha256: str
    rubric_sha256: str
    rankwise_damage: float
    global_damage: float
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "H3 Calibration-B case evidence must come from "
            "record_h3_calibration_b_case_evidence"
        )

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "H3CalibrationBCaseEvidence":
        if _token is not _H3_CALIBRATION_B_CASE_FACTORY_TOKEN:
            raise TypeError("H3 Calibration-B case factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H3 Calibration-B case factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "baseline_decoded_output_sha256": hashlib.sha256(
                self.baseline_decoded_output_bytes
            ).hexdigest(),
            "baseline_score_sha256": hashlib.sha256(self.baseline_score_bytes).hexdigest(),
            "calibration_b_partition_sha256": self.calibration_b_partition_sha256,
            "case_sha256": self.case.digest,
            "development_prediction_evidence_sha256": (
                self.development_prediction_evidence_sha256
            ),
            "evaluator_contract_sha256": self.evaluator_contract_sha256,
            "global_budget": self.global_budget,
            "global_damage": self.global_damage,
            "global_decoded_output_sha256": hashlib.sha256(
                self.global_decoded_output_bytes
            ).hexdigest(),
            "global_method_sha256": self.global_method_sha256,
            "global_prefix_proposal_ids": self.global_prefix_proposal_ids,
            "global_score_sha256": hashlib.sha256(self.global_score_bytes).hexdigest(),
            "h1_scoring_evidence_sha256": self.h1_scoring_evidence_sha256,
            "proposal_order": self.proposal_order,
            "proposal_order_sha256": self.proposal_order_sha256,
            "rankwise_budget": self.rankwise_budget,
            "rankwise_damage": self.rankwise_damage,
            "rankwise_decoded_output_sha256": hashlib.sha256(
                self.rankwise_decoded_output_bytes
            ).hexdigest(),
            "rankwise_method_sha256": self.rankwise_method_sha256,
            "rankwise_prefix_proposal_ids": self.rankwise_prefix_proposal_ids,
            "rankwise_score_sha256": hashlib.sha256(self.rankwise_score_bytes).hexdigest(),
            "rubric_sha256": self.rubric_sha256,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "schema_version": H3_CALIBRATION_B_CASE_SCHEMA,
            "settings_sha256": self.settings_sha256,
        }

    def assert_integrity(self) -> None:
        if not isinstance(self.case, GenerationCase):
            raise TypeError("H3 Calibration-B evidence needs an exact GenerationCase")
        self.case.__post_init__()
        if self.case.partition != "calibration_b" or self.case.initial_latent_sha256 is None:
            raise ValueError("H3 Calibration-B case crossed its partition/latent custody")
        for name in (
            "proposal_order_sha256",
            "development_prediction_evidence_sha256",
            "h1_scoring_evidence_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "calibration_b_partition_sha256",
            "rankwise_method_sha256",
            "global_method_sha256",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if (
            not self.proposal_order
            or len(self.proposal_order) > VF001_MAX_PREFIX
            or len(set(self.proposal_order)) != len(self.proposal_order)
            or canonical_sha256({"proposal_order": self.proposal_order})
            != self.proposal_order_sha256
            or type(self.rankwise_budget) is not int
            or type(self.global_budget) is not int
            or not 1 <= self.rankwise_budget <= len(self.proposal_order)
            or not 0 <= self.global_budget <= len(self.proposal_order)
            or self.rankwise_prefix_proposal_ids
            != self.proposal_order[: self.rankwise_budget]
            or self.global_prefix_proposal_ids != self.proposal_order[: self.global_budget]
            or self.case.settings_sha256 != self.settings_sha256
        ):
            raise ValueError("H3 Calibration-B prefix/order/settings custody crossed")
        for name in (
            "baseline_decoded_output_bytes",
            "rankwise_decoded_output_bytes",
            "global_decoded_output_bytes",
            "baseline_score_bytes",
            "rankwise_score_bytes",
            "global_score_bytes",
        ):
            _require_bytes(getattr(self, name), f"H3 Calibration-B {name}")
        base_eval, base_rubric, baseline = _h3_score_values(
            self.baseline_score_bytes,
            decoded_output_bytes=self.baseline_decoded_output_bytes,
            label="Calibration-B baseline",
        )
        rank_eval, rank_rubric, rankwise = _h3_score_values(
            self.rankwise_score_bytes,
            decoded_output_bytes=self.rankwise_decoded_output_bytes,
            label="Calibration-B rankwise",
        )
        global_eval, global_rubric, global_values = _h3_score_values(
            self.global_score_bytes,
            decoded_output_bytes=self.global_decoded_output_bytes,
            label="Calibration-B global",
        )
        if (
            self.baseline_scores != baseline
            or self.rankwise_scores != rankwise
            or self.global_scores != global_values
            or {base_eval, rank_eval, global_eval} != {self.evaluator_contract_sha256}
            or {base_rubric, rank_rubric, global_rubric} != {self.rubric_sha256}
        ):
            raise ValueError("H3 Calibration-B scores crossed output/evaluator/rubric evidence")
        rankwise_damage = _h3_damage(baseline, rankwise)
        global_damage = _h3_damage(baseline, global_values)
        if self.rankwise_damage != rankwise_damage or self.global_damage != global_damage:
            raise ValueError("H3 Calibration-B damage crossed retained case evidence")
        if self.rankwise_method_sha256 == self.global_method_sha256 and (
            self.rankwise_budget != self.global_budget
            or self.rankwise_decoded_output_bytes != self.global_decoded_output_bytes
            or self.rankwise_score_bytes != self.global_score_bytes
        ):
            raise ValueError("one H3 method identity cannot claim two different executions")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H3 Calibration-B case crossed its artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256


def record_h3_calibration_b_case_evidence(
    case: GenerationCase,
    development_prediction_evidence: H3DevelopmentPredictionEvidence,
    *,
    rankwise_method_sha256: str,
    global_method_sha256: str,
    rankwise_budget: int,
    global_budget: int,
    scheduler_trajectory_sha256: str,
    calibration_b_partition_sha256: str,
    baseline_decoded_output_bytes: bytes,
    rankwise_decoded_output_bytes: bytes,
    global_decoded_output_bytes: bytes,
    baseline_score_bytes: bytes,
    rankwise_score_bytes: bytes,
    global_score_bytes: bytes,
) -> H3CalibrationBCaseEvidence:
    """Derive one two-law Calibration-B comparison from retained exact bytes."""

    if not isinstance(development_prediction_evidence, H3DevelopmentPredictionEvidence):
        raise TypeError("H3 Calibration-B case needs typed development predictions")
    development_prediction_evidence.assert_integrity()
    outputs = (
        _require_bytes(baseline_decoded_output_bytes, "H3 Calibration-B baseline output"),
        _require_bytes(rankwise_decoded_output_bytes, "H3 Calibration-B rankwise output"),
        _require_bytes(global_decoded_output_bytes, "H3 Calibration-B global output"),
    )
    scores = (
        _require_bytes(baseline_score_bytes, "H3 Calibration-B baseline score"),
        _require_bytes(rankwise_score_bytes, "H3 Calibration-B rankwise score"),
        _require_bytes(global_score_bytes, "H3 Calibration-B global score"),
    )
    parsed = tuple(
        _h3_score_values(score, decoded_output_bytes=output, label=label)
        for score, output, label in zip(
            scores,
            outputs,
            ("Calibration-B baseline", "Calibration-B rankwise", "Calibration-B global"),
            strict=True,
        )
    )
    if len({row[0] for row in parsed}) != 1 or len({row[1] for row in parsed}) != 1:
        raise ValueError("H3 Calibration-B arms crossed evaluator or rubric custody")
    baseline, rankwise, global_values = (row[2] for row in parsed)
    return H3CalibrationBCaseEvidence._create(
        _token=_H3_CALIBRATION_B_CASE_FACTORY_TOKEN,
        case=case,
        proposal_order=development_prediction_evidence.proposal_order,
        proposal_order_sha256=development_prediction_evidence.proposal_order_sha256,
        development_prediction_evidence_sha256=(
            development_prediction_evidence.receipt_sha256
        ),
        h1_scoring_evidence_sha256=(
            development_prediction_evidence.h1_scoring_evidence_sha256
        ),
        settings_sha256=development_prediction_evidence.settings_sha256,
        scheduler_trajectory_sha256=require_sha256(
            scheduler_trajectory_sha256, "H3 Calibration-B scheduler trajectory"
        ),
        calibration_b_partition_sha256=require_sha256(
            calibration_b_partition_sha256, "H3 Calibration-B partition"
        ),
        rankwise_method_sha256=require_sha256(
            rankwise_method_sha256, "H3 rankwise method"
        ),
        global_method_sha256=require_sha256(global_method_sha256, "H3 global method"),
        rankwise_budget=rankwise_budget,
        global_budget=global_budget,
        rankwise_prefix_proposal_ids=(
            development_prediction_evidence.proposal_order[:rankwise_budget]
        ),
        global_prefix_proposal_ids=(
            development_prediction_evidence.proposal_order[:global_budget]
        ),
        baseline_decoded_output_bytes=outputs[0],
        rankwise_decoded_output_bytes=outputs[1],
        global_decoded_output_bytes=outputs[2],
        baseline_score_bytes=scores[0],
        rankwise_score_bytes=scores[1],
        global_score_bytes=scores[2],
        baseline_scores=baseline,
        rankwise_scores=rankwise,
        global_scores=global_values,
        evaluator_contract_sha256=parsed[0][0],
        rubric_sha256=parsed[0][1],
        rankwise_damage=_h3_damage(baseline, rankwise),
        global_damage=_h3_damage(baseline, global_values),
    )


@dataclass(frozen=True, init=False)
class H3CalibrationBComparatorEvidence:
    """Exact 8x2 Calibration-B outcomes for the two frozen H3 laws."""

    development_prediction_evidence: H3DevelopmentPredictionEvidence
    case_evidence: tuple[H3CalibrationBCaseEvidence, ...]
    development_prediction_evidence_sha256: str
    h1_scoring_evidence_sha256: str
    proposal_order: tuple[str, ...]
    proposal_order_sha256: str
    calibration_b_partition_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    rankwise_method_sha256: str
    global_method_sha256: str
    rankwise_budget: int
    global_budget: int
    evaluator_contract_sha256: str
    rubric_sha256: str
    group_ids: tuple[str, ...]
    case_digests: tuple[str, ...]
    rankwise_damage: tuple[tuple[str, float], ...]
    global_damage: tuple[tuple[str, float], ...]
    rankwise_damage_sha256: str
    global_damage_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "H3 Calibration-B evidence must come from "
            "build_h3_calibration_b_comparator_evidence"
        )

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "H3CalibrationBComparatorEvidence":
        if _token is not _H3_CALIBRATION_B_FACTORY_TOKEN:
            raise TypeError("H3 Calibration-B evidence factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H3 Calibration-B evidence factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "calibration_b_partition_sha256": self.calibration_b_partition_sha256,
            "case_digests": self.case_digests,
            "case_evidence_sha256": tuple(row.receipt_sha256 for row in self.case_evidence),
            "development_prediction_evidence_sha256": (
                self.development_prediction_evidence_sha256
            ),
            "evaluator_contract_sha256": self.evaluator_contract_sha256,
            "global_budget": self.global_budget,
            "global_damage_sha256": self.global_damage_sha256,
            "global_method_sha256": self.global_method_sha256,
            "group_ids": self.group_ids,
            "h1_scoring_evidence_sha256": self.h1_scoring_evidence_sha256,
            "proposal_order": self.proposal_order,
            "proposal_order_sha256": self.proposal_order_sha256,
            "rankwise_budget": self.rankwise_budget,
            "rankwise_damage_sha256": self.rankwise_damage_sha256,
            "rankwise_method_sha256": self.rankwise_method_sha256,
            "rubric_sha256": self.rubric_sha256,
            "scheduler_trajectory_sha256": self.scheduler_trajectory_sha256,
            "settings_sha256": self.settings_sha256,
        }

    def assert_integrity(self) -> None:
        if not isinstance(
            self.development_prediction_evidence, H3DevelopmentPredictionEvidence
        ):
            raise TypeError("H3 Calibration-B needs typed development predictions")
        self.development_prediction_evidence.assert_integrity()
        if type(self.case_evidence) is not tuple or any(
            not isinstance(row, H3CalibrationBCaseEvidence) for row in self.case_evidence
        ):
            raise TypeError("H3 Calibration-B needs retained exact case evidence")
        rows, replay = _derive_h3_calibration_b(
            self.case_evidence, self.development_prediction_evidence
        )
        if self.case_evidence != rows:
            raise ValueError("H3 Calibration-B case evidence is not canonical")
        for name in (
            "development_prediction_evidence_sha256",
            "h1_scoring_evidence_sha256",
            "proposal_order_sha256",
            "calibration_b_partition_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "rankwise_method_sha256",
            "global_method_sha256",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "rankwise_damage_sha256",
            "global_damage_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        for name, expected in replay.items():
            if getattr(self, name) != expected:
                raise ValueError(f"H3 Calibration-B {name} crossed retained case evidence")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H3 Calibration-B evidence crossed its artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    @property
    def rankwise_damage_by_group(self) -> dict[str, float]:
        self.assert_integrity()
        return dict(self.rankwise_damage)

    @property
    def global_damage_by_group(self) -> dict[str, float]:
        self.assert_integrity()
        return dict(self.global_damage)

    @property
    def candidate_method_sha256(self) -> str:
        return self.rankwise_method_sha256


def _derive_h3_calibration_b(
    case_evidence: Sequence[H3CalibrationBCaseEvidence],
    development: H3DevelopmentPredictionEvidence,
) -> tuple[tuple[H3CalibrationBCaseEvidence, ...], dict[str, object]]:
    if not isinstance(development, H3DevelopmentPredictionEvidence):
        raise TypeError("H3 Calibration-B needs typed development predictions")
    development.assert_integrity()
    rows = tuple(case_evidence)
    if len(rows) != VF001_CALIBRATION_B_GROUPS * VF001_REPLICATES or any(
        not isinstance(row, H3CalibrationBCaseEvidence) for row in rows
    ):
        raise ValueError("H3 Calibration-B needs exactly 8x2 retained cases")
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
    if (
        len({row.receipt_sha256 for row in rows}) != len(rows)
        or len({row.case.digest for row in rows}) != len(rows)
    ):
        raise ValueError("H3 Calibration-B reused exact case evidence")
    groups = tuple(sorted({row.case.prompt_group_id for row in rows}))
    if len(groups) != VF001_CALIBRATION_B_GROUPS or any(
        len(group_rows := tuple(row for row in rows if row.case.prompt_group_id == group))
        != VF001_REPLICATES
        or {row.case.replicate_index for row in group_rows} != {0, 1}
        for group in groups
    ):
        raise ValueError("H3 Calibration-B needs eight groups with both replicates")
    singleton_fields = (
        "development_prediction_evidence_sha256",
        "h1_scoring_evidence_sha256",
        "proposal_order_sha256",
        "settings_sha256",
        "scheduler_trajectory_sha256",
        "calibration_b_partition_sha256",
        "rankwise_method_sha256",
        "global_method_sha256",
        "rankwise_budget",
        "global_budget",
        "evaluator_contract_sha256",
        "rubric_sha256",
    )
    values: dict[str, object] = {}
    for field in singleton_fields:
        unique = {getattr(row, field) for row in rows}
        if len(unique) != 1:
            raise ValueError(f"H3 Calibration-B crossed {field}")
        values[field] = next(iter(unique))
    if (
        values["development_prediction_evidence_sha256"] != development.receipt_sha256
        or values["h1_scoring_evidence_sha256"]
        != development.h1_scoring_evidence_sha256
        or values["proposal_order_sha256"] != development.proposal_order_sha256
        or values["settings_sha256"] != development.settings_sha256
        or values["scheduler_trajectory_sha256"]
        != development.scheduler_trajectory_sha256
        or any(row.proposal_order != development.proposal_order for row in rows)
    ):
        raise ValueError("H3 Calibration-B crossed H1 development scoring/order evidence")
    rankwise = tuple(
        (
            group,
            float(
                np.mean(
                    [row.rankwise_damage for row in rows if row.case.prompt_group_id == group]
                )
            ),
        )
        for group in groups
    )
    global_values = tuple(
        (
            group,
            float(
                np.mean(
                    [row.global_damage for row in rows if row.case.prompt_group_id == group]
                )
            ),
        )
        for group in groups
    )
    return rows, {
        "development_prediction_evidence_sha256": development.receipt_sha256,
        "h1_scoring_evidence_sha256": development.h1_scoring_evidence_sha256,
        "proposal_order": development.proposal_order,
        "proposal_order_sha256": development.proposal_order_sha256,
        "calibration_b_partition_sha256": values["calibration_b_partition_sha256"],
        "settings_sha256": development.settings_sha256,
        "scheduler_trajectory_sha256": development.scheduler_trajectory_sha256,
        "rankwise_method_sha256": values["rankwise_method_sha256"],
        "global_method_sha256": values["global_method_sha256"],
        "rankwise_budget": values["rankwise_budget"],
        "global_budget": values["global_budget"],
        "evaluator_contract_sha256": values["evaluator_contract_sha256"],
        "rubric_sha256": values["rubric_sha256"],
        "group_ids": groups,
        "case_digests": tuple(sorted(row.case.digest for row in rows)),
        "rankwise_damage": rankwise,
        "global_damage": global_values,
        "rankwise_damage_sha256": canonical_sha256(rankwise),
        "global_damage_sha256": canonical_sha256(global_values),
    }


def build_h3_calibration_b_comparator_evidence(
    case_evidence: Sequence[H3CalibrationBCaseEvidence],
    *,
    development_prediction_evidence: H3DevelopmentPredictionEvidence,
) -> H3CalibrationBComparatorEvidence:
    """Aggregate only exact 8x2 Calibration-B case evidence into H3."""

    rows, replay = _derive_h3_calibration_b(
        case_evidence, development_prediction_evidence
    )
    return H3CalibrationBComparatorEvidence._create(
        _token=_H3_CALIBRATION_B_FACTORY_TOKEN,
        development_prediction_evidence=development_prediction_evidence,
        case_evidence=rows,
        **replay,
    )


def validate_h3_rankwise_advantage(
    rankwise_damage_by_group: Mapping[str, float],
    global_damage_by_group: Mapping[str, float],
    *,
    rankwise_budget: int,
    global_budget: int,
) -> float:
    """Require rankwise coverage plus a frozen advantage over the global law."""

    if (
        type(rankwise_budget) is not int
        or type(global_budget) is not int
        or not 1 <= rankwise_budget <= VF001_MAX_PREFIX
        or not 0 <= global_budget <= VF001_MAX_PREFIX
    ):
        raise ValueError("H3 needs a nonzero rankwise prefix and global prefix in [0, 8]")
    if set(rankwise_damage_by_group) != set(global_damage_by_group) or len(
        rankwise_damage_by_group
    ) != 8:
        raise ValueError("H3 comparator needs the same eight Calibration-B groups")
    rankwise = np.asarray(
        [float(rankwise_damage_by_group[group]) for group in sorted(rankwise_damage_by_group)]
    )
    global_values = np.asarray(
        [float(global_damage_by_group[group]) for group in sorted(global_damage_by_group)]
    )
    if not np.all(np.isfinite(rankwise)) or not np.all(np.isfinite(global_values)) or np.any(
        rankwise < 0
    ) or np.any(global_values < 0):
        raise ValueError("H3 comparator damages must be finite and non-negative")
    rankwise_coverage = float(np.mean(rankwise < VF001_MAX_TOTAL_DAMAGE))
    global_coverage = float(np.mean(global_values < VF001_MAX_TOTAL_DAMAGE))
    if rankwise_coverage < VF001_CALIBRATION_B_MIN_COVERAGE:
        raise ValueError("rankwise law missed the frozen seven-of-eight coverage wall")
    if rankwise_budget > global_budget and rankwise_coverage >= global_coverage:
        return float(rankwise_budget - global_budget)
    if rankwise_budget != global_budget:
        raise ValueError("rankwise law has no depth or equal-prefix damage advantage")
    improvements = global_values - rankwise
    rng = np.random.default_rng(890_739)
    samples = rng.integers(0, 8, size=(10_000, 8))
    lower = float(np.quantile(np.mean(improvements[samples], axis=1), 0.05, method="lower"))
    if lower <= 0.0:
        raise ValueError("rankwise equal-prefix damage advantage did not clear zero")
    return lower


@dataclass(frozen=True, init=False)
class H3AuthorizationDecision:
    development_prediction_evidence: H3DevelopmentPredictionEvidence
    calibration_evidence: H3CalibrationEvidence
    calibration_b_evidence: H3CalibrationBComparatorEvidence
    predicted_damage_sha256: str
    h1_scoring_evidence_sha256: str
    proposal_order_sha256: str
    calibration_b_group_ids: tuple[str, ...]
    calibration_b_case_digests: tuple[str, ...]
    evaluator_contract_sha256: str
    rubric_sha256: str
    rankwise_budget: int
    global_budget: int
    advantage: float
    passed: bool = True
    artifact_sha256: str = ""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("H3 decisions must come from decide_h3_authorization")

    @classmethod
    def _create(
        cls, *, _token: object, **fields: object
    ) -> "H3AuthorizationDecision":
        if _token is not _H3_DECISION_FACTORY_TOKEN:
            raise TypeError("H3 decision factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H3 decision factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(value._projection()))
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "advantage": self.advantage,
            "calibration_b_case_digests": self.calibration_b_case_digests,
            "calibration_b_evidence_sha256": self.calibration_b_evidence.receipt_sha256,
            "calibration_b_group_ids": self.calibration_b_group_ids,
            "calibration_evidence_sha256": self.calibration_evidence.receipt_sha256,
            "development_prediction_evidence_sha256": (
                self.development_prediction_evidence.receipt_sha256
            ),
            "evaluator_contract_sha256": self.evaluator_contract_sha256,
            "global_budget": self.global_budget,
            "h1_scoring_evidence_sha256": self.h1_scoring_evidence_sha256,
            "passed": self.passed,
            "predicted_damage_sha256": self.predicted_damage_sha256,
            "proposal_order_sha256": self.proposal_order_sha256,
            "rankwise_budget": self.rankwise_budget,
            "rubric_sha256": self.rubric_sha256,
        }

    def assert_integrity(self) -> None:
        for name in (
            "predicted_damage_sha256",
            "h1_scoring_evidence_sha256",
            "proposal_order_sha256",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if not isinstance(
            self.development_prediction_evidence, H3DevelopmentPredictionEvidence
        ) or not isinstance(self.calibration_evidence, H3CalibrationEvidence) or not isinstance(
            self.calibration_b_evidence, H3CalibrationBComparatorEvidence
        ):
            raise TypeError(
                "H3 needs typed development, Calibration-A, and Calibration-B evidence"
            )
        self.development_prediction_evidence.assert_integrity()
        self.calibration_evidence.assert_integrity()
        self.calibration_b_evidence.assert_integrity()
        if (
            self.development_prediction_evidence.rank_ids
            != self.calibration_evidence.rank_ids
            or self.calibration_evidence.development_prediction_evidence_sha256
            != self.development_prediction_evidence.receipt_sha256
            or self.calibration_b_evidence.development_prediction_evidence_sha256
            != self.development_prediction_evidence.receipt_sha256
            or self.development_prediction_evidence.prediction_bank_sha256
            != self.predicted_damage_sha256
            or self.development_prediction_evidence.h1_scoring_evidence_sha256
            != self.h1_scoring_evidence_sha256
            or self.development_prediction_evidence.proposal_order_sha256
            != self.proposal_order_sha256
            or self.calibration_evidence.h1_scoring_evidence_sha256
            != self.h1_scoring_evidence_sha256
            or self.calibration_b_evidence.h1_scoring_evidence_sha256
            != self.h1_scoring_evidence_sha256
            or self.calibration_evidence.proposal_order_sha256
            != self.proposal_order_sha256
            or self.calibration_b_evidence.proposal_order_sha256
            != self.proposal_order_sha256
            or self.development_prediction_evidence.settings_sha256
            != self.calibration_b_evidence.settings_sha256
            or self.development_prediction_evidence.settings_sha256
            != self.calibration_evidence.settings_sha256
            or self.development_prediction_evidence.scheduler_trajectory_sha256
            != self.calibration_evidence.scheduler_trajectory_sha256
            or self.development_prediction_evidence.scheduler_trajectory_sha256
            != self.calibration_b_evidence.scheduler_trajectory_sha256
            or self.calibration_b_group_ids != self.calibration_b_evidence.group_ids
            or self.calibration_b_case_digests
            != self.calibration_b_evidence.case_digests
            or self.evaluator_contract_sha256
            != self.calibration_b_evidence.evaluator_contract_sha256
            or self.rubric_sha256 != self.calibration_b_evidence.rubric_sha256
            or self.calibration_evidence.evaluator_contract_sha256
            != self.evaluator_contract_sha256
            or self.calibration_evidence.rubric_sha256 != self.rubric_sha256
        ):
            raise ValueError(
                "H3 ranks, H1 order, predictions, settings, evaluator, or cases crossed custody"
            )
        if type(self.passed) is not bool or self.passed is not True:
            raise ValueError("only a passing H3 decision may authorize held-out work")
        if (
            type(self.rankwise_budget) is not int
            or type(self.global_budget) is not int
            or not 1 <= self.rankwise_budget <= VF001_MAX_PREFIX
            or not 0 <= self.global_budget <= VF001_MAX_PREFIX
            or not math.isfinite(self.advantage)
            or self.advantage <= 0.0
        ):
            raise ValueError("H3 authorization values are malformed")
        if (
            len(self.calibration_b_group_ids) != 8
            or len(set(self.calibration_b_group_ids)) != 8
            or tuple(sorted(self.calibration_b_group_ids)) != self.calibration_b_group_ids
            or any(type(group) is not str or not group for group in self.calibration_b_group_ids)
        ):
            raise ValueError("H3 Calibration-B group IDs drifted")
        predictions = self.development_prediction_evidence.predicted_damage_by_rank
        expected_rankwise_budget = authorized_prefix_budget(
            predictions,
            self.calibration_evidence.rankwise_authorization,
        )
        expected_global_budget = global_threshold_prefix_budget(
            predictions,
            global_upper_bound=self.calibration_evidence.global_comparator.upper_bound,
        )
        if expected_rankwise_budget == 0:
            raise ValueError("H3 replay produced a forbidden zero-depth fold")
        expected_advantage = validate_h3_rankwise_advantage(
            self.calibration_b_evidence.rankwise_damage_by_group,
            self.calibration_b_evidence.global_damage_by_group,
            rankwise_budget=expected_rankwise_budget,
            global_budget=expected_global_budget,
        )
        if (
            self.rankwise_budget != expected_rankwise_budget
            or self.global_budget != expected_global_budget
            or self.calibration_b_evidence.rankwise_budget != expected_rankwise_budget
            or self.calibration_b_evidence.global_budget != expected_global_budget
            or self.advantage != expected_advantage
        ):
            raise ValueError("H3 decision crossed its recomputed budget or advantage")
        method_by_rank = dict(self.calibration_evidence.prefix_method_sha256_by_rank)
        if (
            self.calibration_b_evidence.rankwise_method_sha256
            != method_by_rank[expected_rankwise_budget]
            or (
                expected_global_budget > 0
                and self.calibration_b_evidence.global_method_sha256
                != method_by_rank[expected_global_budget]
            )
        ):
            raise ValueError("H3 Calibration-B methods crossed Calibration-A prefix methods")
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H3 decision crossed its artifact receipt")

    def __post_init__(self) -> None:
        self.assert_integrity()

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return self.artifact_sha256

    @property
    def rankwise_authorization(self) -> RankwiseAuthorization:
        return self.calibration_evidence.rankwise_authorization

    @property
    def global_comparator(self) -> GlobalThresholdComparator:
        return self.calibration_evidence.global_comparator

    @property
    def proposal_order(self) -> tuple[str, ...]:
        return self.development_prediction_evidence.proposal_order

    @property
    def rankwise_authorization_sha256(self) -> str:
        return self.rankwise_authorization.receipt_sha256

    @property
    def global_comparator_sha256(self) -> str:
        return self.global_comparator.receipt_sha256

    @property
    def calibration_b_partition_sha256(self) -> str:
        return self.calibration_b_evidence.calibration_b_partition_sha256

    @property
    def candidate_method_sha256(self) -> str:
        return self.calibration_b_evidence.candidate_method_sha256

    @property
    def global_method_sha256(self) -> str:
        return self.calibration_b_evidence.global_method_sha256

    @property
    def settings_sha256(self) -> str:
        return self.calibration_b_evidence.settings_sha256

    @property
    def rankwise_damage_sha256(self) -> str:
        return self.calibration_b_evidence.rankwise_damage_sha256

    @property
    def global_damage_sha256(self) -> str:
        return self.calibration_b_evidence.global_damage_sha256


def decide_h3_authorization(
    *,
    development_prediction_evidence: H3DevelopmentPredictionEvidence,
    calibration_evidence: H3CalibrationEvidence,
    calibration_b_evidence: H3CalibrationBComparatorEvidence,
) -> H3AuthorizationDecision:
    if not isinstance(
        development_prediction_evidence, H3DevelopmentPredictionEvidence
    ) or not isinstance(calibration_evidence, H3CalibrationEvidence) or not isinstance(
        calibration_b_evidence, H3CalibrationBComparatorEvidence
    ):
        raise TypeError(
            "H3 requires typed development, Calibration-A, and Calibration-B evidence"
        )
    development_prediction_evidence.assert_integrity()
    calibration_evidence.assert_integrity()
    calibration_b_evidence.assert_integrity()
    if development_prediction_evidence.rank_ids != calibration_evidence.rank_ids:
        raise ValueError("H3 development and Calibration-A ranks crossed")
    if (
        development_prediction_evidence.settings_sha256
        != calibration_b_evidence.settings_sha256
        or development_prediction_evidence.receipt_sha256
        != calibration_evidence.development_prediction_evidence_sha256
        or development_prediction_evidence.receipt_sha256
        != calibration_b_evidence.development_prediction_evidence_sha256
    ):
        raise ValueError("H3 development predictions crossed Calibration evidence")
    predictions = development_prediction_evidence.predicted_damage_by_rank
    rankwise_authorization = calibration_evidence.rankwise_authorization
    global_comparator = calibration_evidence.global_comparator
    rankwise_budget = authorized_prefix_budget(predictions, rankwise_authorization)
    global_budget = global_threshold_prefix_budget(
        predictions, global_upper_bound=global_comparator.upper_bound
    )
    if rankwise_budget == 0:
        raise ValueError("H3 cannot authorize a zero-depth fold")
    if (
        calibration_b_evidence.rankwise_budget != rankwise_budget
        or calibration_b_evidence.global_budget != global_budget
    ):
        raise ValueError("H3 Calibration-B executed the wrong prefix budgets")
    method_by_rank = dict(calibration_evidence.prefix_method_sha256_by_rank)
    if (
        calibration_b_evidence.rankwise_method_sha256 != method_by_rank[rankwise_budget]
        or (
            global_budget > 0
            and calibration_b_evidence.global_method_sha256 != method_by_rank[global_budget]
        )
    ):
        raise ValueError("H3 Calibration-B executed foreign prefix methods")
    rankwise_damage_by_group = calibration_b_evidence.rankwise_damage_by_group
    global_damage_by_group = calibration_b_evidence.global_damage_by_group
    advantage = validate_h3_rankwise_advantage(
        rankwise_damage_by_group,
        global_damage_by_group,
        rankwise_budget=rankwise_budget,
        global_budget=global_budget,
    )
    return H3AuthorizationDecision._create(
        _token=_H3_DECISION_FACTORY_TOKEN,
        development_prediction_evidence=development_prediction_evidence,
        calibration_evidence=calibration_evidence,
        calibration_b_evidence=calibration_b_evidence,
        predicted_damage_sha256=development_prediction_evidence.prediction_bank_sha256,
        h1_scoring_evidence_sha256=(
            development_prediction_evidence.h1_scoring_evidence_sha256
        ),
        proposal_order_sha256=development_prediction_evidence.proposal_order_sha256,
        calibration_b_group_ids=calibration_b_evidence.group_ids,
        calibration_b_case_digests=calibration_b_evidence.case_digests,
        evaluator_contract_sha256=calibration_b_evidence.evaluator_contract_sha256,
        rubric_sha256=calibration_b_evidence.rubric_sha256,
        rankwise_budget=rankwise_budget,
        global_budget=global_budget,
        advantage=advantage,
        passed=True,
    )
