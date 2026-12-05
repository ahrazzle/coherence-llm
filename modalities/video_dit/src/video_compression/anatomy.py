"""Frozen H1 feature, score, comparator, and prompt-group authorization.

H1 is deliberately split into two transactions.  Development observations fit
an immutable scoring artifact, including preprocessing, ridge coefficients,
matched-random permutations, and leave-one-group-out proposal order.  The H1
decision then accepts Calibration-B observations, never caller-authored
prediction maps, and derives every prediction from that sealed artifact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .custody import canonical_sha256, require_sha256
from .interventions import CausalPairEvidence, InterventionKind


H1_GROUPS = 8
H1_PERMUTATIONS = 1_000
H1_PERMUTATION_SEED = 890_737
H1_BOOTSTRAP_DRAWS = 10_000
H1_BOOTSTRAP_SEED = 890_738
H1_TRANSFORM_CLIP = 5.0
H1_MAD_FLOOR = 1e-8
H1_SCORING_SCHEMA = "vf001-h1-development-scoring/v1"

H1_CONTINUOUS_FEATURES = (
    "log_rms",
    "vector_coherence",
    "lohe_matrix_order",
    "direction_autocorrelation",
    "spatial_low_fraction",
    "spatial_mid_fraction",
    "spatial_high_fraction",
    "temporal_static_fraction",
    "temporal_slow_fraction",
    "temporal_fast_fraction",
    "clr_relative_delta_norm",
    "clr_coherence_drop",
    "clr_covariance_spectral_shift",
    "fiedler_sensitivity",
)
H1_NOISE_BINS = ("high", "middle", "low")
H1_STAGES = ("dual_stream", "single_stream", "decoder")
H1_BRANCHES = ("conditional", "unconditional")
H1_SPATIAL_BANDS = ("low", "mid", "high")
H1_TEMPORAL_BANDS = ("static", "slow", "fast")
H1_ONE_HOT_FEATURES = (
    *(f"noise_bin={value}" for value in H1_NOISE_BINS),
    *(f"stage={value}" for value in H1_STAGES),
    *(f"branch={value}" for value in H1_BRANCHES),
    *(f"spatial_band={value}" for value in H1_SPATIAL_BANDS),
    *(f"temporal_band={value}" for value in H1_TEMPORAL_BANDS),
)
H1_FEATURE_SCHEMA = H1_CONTINUOUS_FEATURES + H1_ONE_HOT_FEATURES
H1_COMPARATOR_FEATURE_SCHEMA = ("log_rms", "output_energy")


def _finite_array(value: object, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be non-empty and finite")
    return array


def _finite_scalar(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


@dataclass(frozen=True)
class H1FeatureVector:
    """The exact preregistered multiaxis feature coordinates for one row."""

    log_rms: float
    output_energy: float
    vector_coherence: float
    lohe_matrix_order: float
    direction_autocorrelation: float
    spatial_low_fraction: float
    spatial_mid_fraction: float
    spatial_high_fraction: float
    temporal_static_fraction: float
    temporal_slow_fraction: float
    temporal_fast_fraction: float
    clr_relative_delta_norm: float
    clr_coherence_drop: float
    clr_covariance_spectral_shift: float
    fiedler_sensitivity: float
    noise_bin: str
    stage: str
    branch: str
    spatial_band: str
    temporal_band: str

    def __post_init__(self) -> None:
        for name in H1_CONTINUOUS_FEATURES + ("output_energy",):
            _finite_scalar(getattr(self, name), f"H1 feature {name}")
        if not 0.0 <= self.vector_coherence <= 1.0:
            raise ValueError("vector coherence must lie in [0, 1]")
        if not 0.0 <= self.lohe_matrix_order <= 1.0:
            raise ValueError("Lohe matrix order must lie in [0, 1]")
        if not -1.0 <= self.direction_autocorrelation <= 1.0:
            raise ValueError("direction autocorrelation must lie in [-1, 1]")
        if self.output_energy < 0.0 or self.clr_relative_delta_norm < 0.0:
            raise ValueError("energy and CLR relative norm must be non-negative")
        if self.clr_covariance_spectral_shift < 0.0 or self.fiedler_sensitivity < 0.0:
            raise ValueError("CLR covariance shift and Fiedler sensitivity must be non-negative")
        if not -1.0 <= self.clr_coherence_drop <= 1.0:
            raise ValueError("CLR coherence drop must lie in [-1, 1]")
        spatial = (
            self.spatial_low_fraction,
            self.spatial_mid_fraction,
            self.spatial_high_fraction,
        )
        temporal = (
            self.temporal_static_fraction,
            self.temporal_slow_fraction,
            self.temporal_fast_fraction,
        )
        if any(not 0.0 <= value <= 1.0 for value in spatial + temporal):
            raise ValueError("frequency fractions must lie in [0, 1]")
        if not math.isclose(sum(spatial), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("spatial frequency fractions must sum to one")
        if not math.isclose(sum(temporal), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("temporal frequency fractions must sum to one")
        categories = (
            (self.noise_bin, H1_NOISE_BINS, "noise bin"),
            (self.stage, H1_STAGES, "stage"),
            (self.branch, H1_BRANCHES, "branch"),
            (self.spatial_band, H1_SPATIAL_BANDS, "spatial band"),
            (self.temporal_band, H1_TEMPORAL_BANDS, "temporal band"),
        )
        for value, legal, label in categories:
            if type(value) is not str or value not in legal:
                raise ValueError(f"H1 {label} is outside the frozen schema")

    def continuous_values(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in H1_CONTINUOUS_FEATURES)

    def one_hot_values(self) -> tuple[float, ...]:
        values: list[float] = []
        for selected, categories in (
            (self.noise_bin, H1_NOISE_BINS),
            (self.stage, H1_STAGES),
            (self.branch, H1_BRANCHES),
            (self.spatial_band, H1_SPATIAL_BANDS),
            (self.temporal_band, H1_TEMPORAL_BANDS),
        ):
            values.extend(float(selected == category) for category in categories)
        return tuple(values)

    def comparator_values(self) -> tuple[float, float]:
        return float(self.log_rms), float(self.output_energy)


@dataclass(frozen=True, init=False)
class H1Observation:
    """One proposal/group row derived from two typed causal case pairs."""

    observation_id: str
    prompt_group_id: str
    proposal_id: str
    compute_class: str
    features: H1FeatureVector
    causal_pair_evidence: tuple[CausalPairEvidence, CausalPairEvidence]
    paired_damage_values: tuple[float, float]
    causal_pair_receipts: tuple[str, str]
    causal_grid_sha256: str
    measurement_contract_sha256: str
    settings_sha256: str
    scheduler_trajectory_sha256: str
    partition: str
    partition_sha256: str
    causal_cell_sha256: str
    intervention_plan_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("H1Observation must come from build_h1_observation")

    @classmethod
    def _create(cls, **fields: object) -> "H1Observation":
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("H1 observation factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if any(
            type(value) is not str or not value
            for value in (
                self.observation_id,
                self.prompt_group_id,
                self.proposal_id,
                self.compute_class,
            )
        ):
            raise ValueError("H1 observation addresses must be non-empty text")
        if not isinstance(self.features, H1FeatureVector):
            raise TypeError("H1 observation needs an exact H1FeatureVector")
        if (
            type(self.causal_pair_evidence) is not tuple
            or len(self.causal_pair_evidence) != 2
            or any(not isinstance(pair, CausalPairEvidence) for pair in self.causal_pair_evidence)
        ):
            raise TypeError("H1 observation needs exactly two typed causal pairs")
        for pair in self.causal_pair_evidence:
            pair.assert_integrity()
        expected_pairs = tuple(
            sorted(self.causal_pair_evidence, key=lambda pair: pair.case.replicate_index)
        )
        if self.causal_pair_evidence != expected_pairs:
            raise ValueError("H1 causal pairs are not in canonical replicate order")
        if {pair.case.replicate_index for pair in expected_pairs} != {0, 1}:
            raise ValueError("H1 needs the two frozen case replicates")
        if len({pair.case.digest for pair in expected_pairs}) != 2:
            raise ValueError("H1 causal case pairs must be distinct")
        if any(
            pair.measurement_scope != "local_step"
            or pair.damage_metric != "local_damage"
            or pair.kind is not InterventionKind.ZERO
            or pair.case.prompt_group_id != self.prompt_group_id
            or pair.cell.site_id != self.proposal_id
            for pair in expected_pairs
        ):
            raise ValueError("H1 observation crossed its zero-arm proposal/group pair evidence")
        if len({pair.cell for pair in expected_pairs}) != 1:
            raise ValueError("H1 replicate pairs crossed exact causal coordinates")
        if (
            type(self.paired_damage_values) is not tuple
            or len(self.paired_damage_values) != 2
            or any(_finite_scalar(value, "H1 causal damage") < 0.0 for value in self.paired_damage_values)
        ):
            raise ValueError("H1 needs exactly two non-negative paired causal damages")
        if self.paired_damage_values != tuple(float(pair.damage) for pair in expected_pairs):
            raise ValueError("H1 damage values crossed typed causal pair evidence")
        if (
            type(self.causal_pair_receipts) is not tuple
            or len(self.causal_pair_receipts) != 2
            or len(set(self.causal_pair_receipts)) != 2
        ):
            raise ValueError("H1 needs two unique causal pair receipts")
        expected_receipts = tuple(pair.receipt_sha256 for pair in expected_pairs)
        if self.causal_pair_receipts != expected_receipts:
            raise ValueError("H1 causal pair receipts crossed typed evidence")
        expected_singletons = (
            {pair.causal_grid_sha256 for pair in expected_pairs},
            {pair.measurement_contract_sha256 for pair in expected_pairs},
            {pair.case.settings_sha256 for pair in expected_pairs},
            {pair.cell.scheduler_trajectory_sha256 for pair in expected_pairs},
            {pair.case.partition for pair in expected_pairs},
            {pair.spec.partition_sha256 for pair in expected_pairs},
            {pair.cell.receipt_sha256 for pair in expected_pairs},
            {pair.spec.plan_sha256 for pair in expected_pairs},
        )
        supplied = (
            self.causal_grid_sha256,
            self.measurement_contract_sha256,
            self.settings_sha256,
            self.scheduler_trajectory_sha256,
            self.partition,
            self.partition_sha256,
            self.causal_cell_sha256,
            self.intervention_plan_sha256,
        )
        if any(values != {value} for values, value in zip(expected_singletons, supplied, strict=True)):
            raise ValueError(
                "H1 causal pairs crossed grid/contract/settings/scheduler/partition/cell/plan"
            )
        for name in (
            "causal_grid_sha256",
            "measurement_contract_sha256",
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "partition_sha256",
            "causal_cell_sha256",
            "intervention_plan_sha256",
        ):
            require_sha256(getattr(self, name), name)

    @property
    def damage(self) -> float:
        return float(np.mean(np.asarray(self.paired_damage_values, dtype=np.float64)))

    @property
    def receipt_sha256(self) -> str:
        self.assert_integrity()
        return canonical_sha256(_observation_payload((self,))[0])


def build_h1_observation(
    *,
    observation_id: str,
    proposal_id: str,
    compute_class: str,
    features: H1FeatureVector,
    causal_pair_evidence: Sequence[CausalPairEvidence],
) -> H1Observation:
    """Create one H1 row exclusively from two preregistered zero-arm pairs."""

    supplied = tuple(causal_pair_evidence)
    if len(supplied) != 2 or any(not isinstance(pair, CausalPairEvidence) for pair in supplied):
        raise TypeError("H1 observation needs exactly two typed causal pairs")
    pairs = tuple(sorted(supplied, key=lambda pair: pair.case.replicate_index))
    first = pairs[0]
    return H1Observation._create(
        observation_id=observation_id,
        prompt_group_id=first.case.prompt_group_id,
        proposal_id=proposal_id,
        compute_class=compute_class,
        features=features,
        causal_pair_evidence=pairs,
        paired_damage_values=tuple(float(pair.damage) for pair in pairs),
        causal_pair_receipts=tuple(pair.receipt_sha256 for pair in pairs),
        causal_grid_sha256=first.causal_grid_sha256,
        measurement_contract_sha256=first.measurement_contract_sha256,
        settings_sha256=first.case.settings_sha256,
        scheduler_trajectory_sha256=first.cell.scheduler_trajectory_sha256,
        partition=first.case.partition,
        partition_sha256=first.spec.partition_sha256,
        causal_cell_sha256=first.cell.receipt_sha256,
        intervention_plan_sha256=first.spec.plan_sha256,
    )


def _observation_payload(rows: Sequence[H1Observation]) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "compute_class": row.compute_class,
            "causal_pair_receipts": row.causal_pair_receipts,
            "causal_grid_sha256": row.causal_grid_sha256,
            "causal_cell_sha256": row.causal_cell_sha256,
            "damage": float(row.damage),
            "features": asdict(row.features),
            "intervention_plan_sha256": row.intervention_plan_sha256,
            "measurement_contract_sha256": row.measurement_contract_sha256,
            "observation_id": row.observation_id,
            "paired_damage_values": row.paired_damage_values,
            "partition": row.partition,
            "partition_sha256": row.partition_sha256,
            "prompt_group_id": row.prompt_group_id,
            "proposal_id": row.proposal_id,
            "scheduler_trajectory_sha256": row.scheduler_trajectory_sha256,
            "settings_sha256": row.settings_sha256,
        }
        for row in rows
    )


def _validated_rows(
    observations: Sequence[H1Observation],
    *,
    label: str,
    expected_proposals: frozenset[str] | None = None,
) -> tuple[H1Observation, ...]:
    rows = tuple(observations)
    if not rows or any(not isinstance(row, H1Observation) for row in rows):
        raise TypeError(f"{label} must contain H1Observation values")
    for row in rows:
        row.assert_integrity()
    rows = tuple(
        sorted(
            rows,
            key=lambda row: (
                row.prompt_group_id,
                row.proposal_id,
                row.observation_id,
            ),
        )
    )
    if len({row.observation_id for row in rows}) != len(rows):
        raise ValueError(f"{label} observation ids must be unique")
    pair_receipts = tuple(
        digest for row in rows for digest in row.causal_pair_receipts
    )
    if len(set(pair_receipts)) != len(pair_receipts):
        raise ValueError(f"{label} causal pair receipts must be unique")
    groups = frozenset(row.prompt_group_id for row in rows)
    proposals = frozenset(row.proposal_id for row in rows)
    if len(groups) != H1_GROUPS:
        raise ValueError(f"{label} needs exactly eight independent prompt groups")
    if len(proposals) < 2:
        raise ValueError(f"{label} needs at least two competing proposals")
    if expected_proposals is not None and proposals != expected_proposals:
        raise ValueError(f"{label} proposal set crossed development evidence")
    address_rows = tuple((row.prompt_group_id, row.proposal_id) for row in rows)
    addresses = frozenset(address_rows)
    expected_addresses = frozenset(
        (group, proposal) for group in groups for proposal in proposals
    )
    if len(address_rows) != len(addresses):
        raise ValueError(f"{label} needs one observation per proposal/prompt group")
    if addresses != expected_addresses:
        raise ValueError(f"{label} must observe every proposal in every prompt group")
    for field in (
        "causal_grid_sha256",
        "measurement_contract_sha256",
        "settings_sha256",
        "scheduler_trajectory_sha256",
        "partition",
        "partition_sha256",
    ):
        if len({getattr(row, field) for row in rows}) != 1:
            raise ValueError(f"{label} crossed {field}")
    lowered = label.lower()
    if "development" in lowered and rows[0].partition != "development":
        raise ValueError("H1 development bank must come from the development partition")
    if "calibration-b" in lowered and rows[0].partition != "calibration_b":
        raise ValueError("H1 Calibration-B bank must come from calibration_b")
    return rows


def h1_observations_sha256(observations: Sequence[H1Observation]) -> str:
    rows = _validated_rows(observations, label="H1 observation bank")
    return canonical_sha256({"observations": _observation_payload(rows)})


def local_velocity_damage(
    baseline_velocity: np.ndarray,
    arm_velocity: np.ndarray,
    baseline_next_latent: np.ndarray,
    arm_next_latent: np.ndarray,
) -> float:
    """Exact positive-is-worse VF-001 local damage for a paired slice."""

    base_v = _finite_array(baseline_velocity, "baseline velocity")
    trial_v = _finite_array(arm_velocity, "arm velocity")
    base_z = _finite_array(baseline_next_latent, "baseline next latent")
    trial_z = _finite_array(arm_next_latent, "arm next latent")
    if base_v.shape != trial_v.shape or base_z.shape != trial_z.shape:
        raise ValueError("paired velocity/latent arrays crossed shape")
    velocity_relative = np.linalg.norm(trial_v - base_v) / (np.linalg.norm(base_v) + 1e-8)
    latent_relative = np.linalg.norm(trial_z - base_z) / (np.linalg.norm(base_z) + 1e-8)
    return float(0.5 * (velocity_relative + latent_relative))


def fit_frozen_ridge_score(features: np.ndarray, damage: np.ndarray) -> np.ndarray:
    """Fit lambda-one ridge with an explicitly unpenalized intercept."""

    x = _finite_array(features, "H1 features")
    y = _finite_array(damage, "H1 damage")
    if x.ndim != 2 or y.shape != (x.shape[0],) or x.shape[0] < 2:
        raise ValueError("H1 ridge expects [cases,features] and one damage per case")
    design = np.column_stack((np.ones(x.shape[0], dtype=np.float64), x))
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    coefficients.setflags(write=False)
    return coefficients


def predict_frozen_ridge_score(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x = _finite_array(features, "H1 features")
    beta = _finite_array(coefficients, "H1 coefficients")
    if x.ndim != 2 or beta.shape != (x.shape[1] + 1,):
        raise ValueError("H1 coefficient dimension crossed")
    return beta[0] + x @ beta[1:]


def _raw_feature_matrices(
    rows: Sequence[H1Observation],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    continuous = np.asarray([row.features.continuous_values() for row in rows], dtype=np.float64)
    one_hot = np.asarray([row.features.one_hot_values() for row in rows], dtype=np.float64)
    comparator = np.asarray([row.features.comparator_values() for row in rows], dtype=np.float64)
    return continuous, one_hot, comparator


def _fit_median_mad(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = _finite_array(values, "H1 transform values")
    if raw.ndim != 2 or raw.shape[0] < 2:
        raise ValueError("H1 transform needs at least two rows")
    medians = np.median(raw, axis=0)
    mad = np.median(np.abs(raw - medians[None, :]), axis=0)
    scales = np.maximum(mad, H1_MAD_FLOOR)
    return medians, scales


def _apply_transform(values: np.ndarray, medians: np.ndarray, scales: np.ndarray) -> np.ndarray:
    raw = _finite_array(values, "H1 transform values")
    center = _finite_array(medians, "H1 transform medians")
    width = _finite_array(scales, "H1 transform scales")
    if raw.ndim != 2 or center.shape != (raw.shape[1],) or width.shape != center.shape:
        raise ValueError("H1 transform dimensions crossed")
    if np.any(width < H1_MAD_FLOOR):
        raise ValueError("H1 transform scale crossed the MAD floor")
    return np.clip((raw - center[None, :]) / width[None, :], -H1_TRANSFORM_CLIP, H1_TRANSFORM_CLIP)


def _design_from_rows(
    rows: Sequence[H1Observation],
    *,
    continuous_medians: Sequence[float],
    continuous_scales: Sequence[float],
    comparator_medians: Sequence[float],
    comparator_scales: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    continuous, one_hot, comparator = _raw_feature_matrices(rows)
    multiaxis = np.column_stack(
        (
            _apply_transform(
                continuous,
                np.asarray(continuous_medians, dtype=np.float64),
                np.asarray(continuous_scales, dtype=np.float64),
            ),
            one_hot,
        )
    )
    norm_energy = _apply_transform(
        comparator,
        np.asarray(comparator_medians, dtype=np.float64),
        np.asarray(comparator_scales, dtype=np.float64),
    )
    return multiaxis, norm_energy


@dataclass(frozen=True, init=False)
class H1ScoringEvidence:
    """Factory-produced development-only H1 scoring transaction."""

    schema_version: str
    feature_schema: tuple[str, ...]
    comparator_feature_schema: tuple[str, ...]
    settings_sha256: str
    scheduler_trajectory_sha256: str
    development_partition_sha256: str
    development_observations_sha256: str
    continuous_medians: tuple[float, ...]
    continuous_scales: tuple[float, ...]
    comparator_medians: tuple[float, ...]
    comparator_scales: tuple[float, ...]
    ridge_coefficients: tuple[float, ...]
    norm_energy_coefficients: tuple[float, ...]
    permutation_coefficients: tuple[tuple[float, ...], ...]
    permutation_seed: int
    loo_multiaxis_predictions: tuple[tuple[str, float], ...]
    loo_norm_energy_predictions: tuple[tuple[str, float], ...]
    proposal_scores: tuple[tuple[str, float], ...]
    proposal_order: tuple[str, ...]
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("H1 scoring evidence must come from fit_h1_scoring_evidence")

    @classmethod
    def _create(cls, **fields: object) -> "H1ScoringEvidence":
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("H1 scoring-evidence factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(fields))
        value.__post_init__()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "artifact_sha256"
        }

    def __post_init__(self) -> None:
        if self.schema_version != H1_SCORING_SCHEMA:
            raise ValueError("H1 scoring schema drifted")
        if self.feature_schema != H1_FEATURE_SCHEMA:
            raise ValueError("H1 multiaxis feature schema drifted")
        if self.comparator_feature_schema != H1_COMPARATOR_FEATURE_SCHEMA:
            raise ValueError("H1 norm/energy feature schema drifted")
        for name in (
            "settings_sha256",
            "scheduler_trajectory_sha256",
            "development_partition_sha256",
            "development_observations_sha256",
            "artifact_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if self.permutation_seed != H1_PERMUTATION_SEED:
            raise ValueError("H1 matched-random permutation seed drifted")
        expected_multiaxis = len(H1_FEATURE_SCHEMA) + 1
        expected_comparator = len(H1_COMPARATOR_FEATURE_SCHEMA) + 1
        if (
            len(self.continuous_medians) != len(H1_CONTINUOUS_FEATURES)
            or len(self.continuous_scales) != len(H1_CONTINUOUS_FEATURES)
            or len(self.comparator_medians) != len(H1_COMPARATOR_FEATURE_SCHEMA)
            or len(self.comparator_scales) != len(H1_COMPARATOR_FEATURE_SCHEMA)
            or len(self.ridge_coefficients) != expected_multiaxis
            or len(self.norm_energy_coefficients) != expected_comparator
            or len(self.permutation_coefficients) != H1_PERMUTATIONS
            or any(len(beta) != expected_multiaxis for beta in self.permutation_coefficients)
        ):
            raise ValueError("H1 scoring-evidence dimensions drifted")
        numeric_rows = (
            self.continuous_medians,
            self.continuous_scales,
            self.comparator_medians,
            self.comparator_scales,
            self.ridge_coefficients,
            self.norm_energy_coefficients,
            *(self.permutation_coefficients),
        )
        if any(not all(math.isfinite(float(value)) for value in row) for row in numeric_rows):
            raise ValueError("H1 scoring evidence contains non-finite values")
        if any(value < H1_MAD_FLOOR for value in self.continuous_scales) or any(
            value < H1_MAD_FLOOR for value in self.comparator_scales
        ):
            raise ValueError("H1 scoring evidence crossed the MAD floor")
        loo_ids = tuple(row[0] for row in self.loo_multiaxis_predictions)
        comparator_ids = tuple(row[0] for row in self.loo_norm_energy_predictions)
        if (
            not loo_ids
            or len(set(loo_ids)) != len(loo_ids)
            or comparator_ids != loo_ids
            or any(not math.isfinite(float(row[1])) for row in self.loo_multiaxis_predictions)
            or any(not math.isfinite(float(row[1])) for row in self.loo_norm_energy_predictions)
        ):
            raise ValueError("H1 leave-one-group-out prediction evidence drifted")
        score_ids = tuple(row[0] for row in self.proposal_scores)
        if (
            not self.proposal_order
            or len(set(self.proposal_order)) != len(self.proposal_order)
            or set(score_ids) != set(self.proposal_order)
            or any(not math.isfinite(float(row[1])) for row in self.proposal_scores)
        ):
            raise ValueError("H1 proposal-order evidence drifted")
        expected_order = tuple(
            proposal
            for proposal, _score in sorted(
                self.proposal_scores, key=lambda row: (float(row[1]), row[0])
            )
        )
        if self.proposal_order != expected_order:
            raise ValueError("H1 proposal order is not the frozen LOO order")
        self.verify_integrity()

    def verify_integrity(self) -> None:
        if canonical_sha256(self._projection()) != self.artifact_sha256:
            raise ValueError("H1 scoring-evidence integrity receipt crossed")

    @property
    def receipt_sha256(self) -> str:
        self.verify_integrity()
        return self.artifact_sha256


def fit_h1_scoring_evidence(
    development_observations: Sequence[H1Observation],
    *,
    settings_sha256: str,
    development_partition_sha256: str,
    development_observations_sha256: str,
) -> H1ScoringEvidence:
    """Fit the one frozen H1 scoring artifact using development data only."""

    rows = _validated_rows(development_observations, label="H1 development bank")
    supplied_rows_sha256 = require_sha256(
        development_observations_sha256, "H1 development observations"
    )
    actual_rows_sha256 = canonical_sha256({"observations": _observation_payload(rows)})
    if supplied_rows_sha256 != actual_rows_sha256:
        raise ValueError("H1 development observation receipt crossed")
    settings_digest = require_sha256(settings_sha256, "H1 settings")
    if {row.settings_sha256 for row in rows} != {settings_digest}:
        raise ValueError("H1 development observations crossed generation settings")
    development_digest = require_sha256(
        development_partition_sha256, "H1 development partition"
    )
    if {row.partition_sha256 for row in rows} != {development_digest} or {
        row.partition for row in rows
    } != {"development"}:
        raise ValueError("H1 development observations crossed their partition")
    trajectories = {row.scheduler_trajectory_sha256 for row in rows}
    if len(trajectories) != 1:
        raise ValueError("H1 development observations crossed scheduler trajectories")
    continuous, one_hot, comparator = _raw_feature_matrices(rows)
    continuous_medians, continuous_scales = _fit_median_mad(continuous)
    comparator_medians, comparator_scales = _fit_median_mad(comparator)
    multiaxis, norm_energy = _design_from_rows(
        rows,
        continuous_medians=continuous_medians,
        continuous_scales=continuous_scales,
        comparator_medians=comparator_medians,
        comparator_scales=comparator_scales,
    )
    damage = np.asarray([row.damage for row in rows], dtype=np.float64)
    ridge = fit_frozen_ridge_score(multiaxis, damage)
    norm_ridge = fit_frozen_ridge_score(norm_energy, damage)

    rng = np.random.default_rng(H1_PERMUTATION_SEED)
    stratum_members: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        stratum_members.setdefault((row.features.stage, row.compute_class), []).append(index)
    strata = {
        key: np.asarray(indices, dtype=np.int64)
        for key, indices in sorted(stratum_members.items())
    }
    if any(len(indices) < 2 for indices in strata.values()):
        raise ValueError("H1 permutation strata need at least two development observations")
    permutation_coefficients = []
    for _index in range(H1_PERMUTATIONS):
        permuted = np.array(damage, copy=True)
        for indices in strata.values():
            permuted[indices] = damage[rng.permutation(indices)]
        permutation_coefficients.append(
            tuple(float(value) for value in fit_frozen_ridge_score(multiaxis, permuted))
        )

    loo_multiaxis: dict[str, float] = {}
    loo_norm: dict[str, float] = {}
    groups = tuple(sorted({row.prompt_group_id for row in rows}))
    for held_group in groups:
        train_rows = tuple(row for row in rows if row.prompt_group_id != held_group)
        held_rows = tuple(row for row in rows if row.prompt_group_id == held_group)
        train_continuous, _train_one_hot, train_comparator = _raw_feature_matrices(train_rows)
        fold_continuous_medians, fold_continuous_scales = _fit_median_mad(train_continuous)
        fold_comparator_medians, fold_comparator_scales = _fit_median_mad(train_comparator)
        train_multiaxis, train_norm = _design_from_rows(
            train_rows,
            continuous_medians=fold_continuous_medians,
            continuous_scales=fold_continuous_scales,
            comparator_medians=fold_comparator_medians,
            comparator_scales=fold_comparator_scales,
        )
        held_multiaxis, held_norm = _design_from_rows(
            held_rows,
            continuous_medians=fold_continuous_medians,
            continuous_scales=fold_continuous_scales,
            comparator_medians=fold_comparator_medians,
            comparator_scales=fold_comparator_scales,
        )
        train_damage = np.asarray([row.damage for row in train_rows], dtype=np.float64)
        fold_ridge = fit_frozen_ridge_score(train_multiaxis, train_damage)
        fold_norm_ridge = fit_frozen_ridge_score(train_norm, train_damage)
        predicted = predict_frozen_ridge_score(held_multiaxis, fold_ridge)
        norm_predicted = predict_frozen_ridge_score(held_norm, fold_norm_ridge)
        for row, value, norm_value in zip(
            held_rows, predicted, norm_predicted, strict=True
        ):
            loo_multiaxis[row.observation_id] = float(value)
            loo_norm[row.observation_id] = float(norm_value)

    proposal_scores = tuple(
        (
            proposal,
            float(
                np.mean(
                    [
                        loo_multiaxis[row.observation_id]
                        for row in rows
                        if row.proposal_id == proposal
                    ]
                )
            ),
        )
        for proposal in sorted({row.proposal_id for row in rows})
    )
    proposal_order = tuple(
        proposal
        for proposal, _score in sorted(proposal_scores, key=lambda row: (row[1], row[0]))
    )
    ordered_ids = tuple(row.observation_id for row in rows)
    return H1ScoringEvidence._create(
        schema_version=H1_SCORING_SCHEMA,
        feature_schema=H1_FEATURE_SCHEMA,
        comparator_feature_schema=H1_COMPARATOR_FEATURE_SCHEMA,
        settings_sha256=settings_digest,
        scheduler_trajectory_sha256=next(iter(trajectories)),
        development_partition_sha256=development_digest,
        development_observations_sha256=actual_rows_sha256,
        continuous_medians=tuple(float(value) for value in continuous_medians),
        continuous_scales=tuple(float(value) for value in continuous_scales),
        comparator_medians=tuple(float(value) for value in comparator_medians),
        comparator_scales=tuple(float(value) for value in comparator_scales),
        ridge_coefficients=tuple(float(value) for value in ridge),
        norm_energy_coefficients=tuple(float(value) for value in norm_ridge),
        permutation_coefficients=tuple(permutation_coefficients),
        permutation_seed=H1_PERMUTATION_SEED,
        loo_multiaxis_predictions=tuple((row_id, loo_multiaxis[row_id]) for row_id in ordered_ids),
        loo_norm_energy_predictions=tuple((row_id, loo_norm[row_id]) for row_id in ordered_ids),
        proposal_scores=proposal_scores,
        proposal_order=proposal_order,
    )


def prompt_group_mae(
    actual_by_group: Mapping[str, Sequence[float]],
    predicted_by_group: Mapping[str, Sequence[float]],
) -> dict[str, float]:
    if set(actual_by_group) != set(predicted_by_group) or len(actual_by_group) != H1_GROUPS:
        raise ValueError("H1 evaluation needs the same eight Calibration-B groups")
    result = {}
    for group in sorted(actual_by_group):
        actual = _finite_array(actual_by_group[group], f"actual {group}")
        predicted = _finite_array(predicted_by_group[group], f"predicted {group}")
        if actual.shape != predicted.shape:
            raise ValueError("H1 paired predictions crossed shape")
        result[group] = float(np.mean(np.abs(predicted - actual)))
    return result


def select_best_comparator_errors(
    norm_energy_errors: Mapping[str, float],
    permutation_errors: Mapping[int, Mapping[str, float]],
) -> tuple[str, dict[str, float]]:
    """Choose norm/energy or the lower-median permutation, never the luckiest."""

    groups = set(norm_energy_errors)
    if len(groups) != H1_GROUPS or set(permutation_errors) != set(range(H1_PERMUTATIONS)):
        raise ValueError("H1 comparator grid must contain eight groups and 1,000 permutations")

    def checked(rows: Mapping[str, float]) -> dict[str, float]:
        if set(rows) != groups:
            raise ValueError("H1 permutation comparator crossed prompt groups")
        values = {group: float(rows[group]) for group in groups}
        if not all(math.isfinite(value) and value >= 0.0 for value in values.values()):
            raise ValueError("H1 comparator errors must be finite and non-negative")
        return values

    norm = checked(norm_energy_errors)
    permutations = {index: checked(permutation_errors[index]) for index in range(H1_PERMUTATIONS)}
    ordered = sorted(
        ((float(np.mean(tuple(rows.values()))), index) for index, rows in permutations.items()),
        key=lambda row: (row[0], row[1]),
    )
    median_index = ordered[(H1_PERMUTATIONS - 1) // 2][1]
    median_rows = permutations[median_index]
    if float(np.mean(tuple(norm.values()))) <= float(np.mean(tuple(median_rows.values()))):
        return "norm_energy", norm
    return f"matched_random_permutation_{median_index}", median_rows


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


_H1_DECISION_FACTORY_TOKEN = object()


def _derive_h1_decision(
    calibration_b_observations: Sequence[H1Observation],
    scoring_evidence: H1ScoringEvidence,
) -> tuple[tuple[H1Observation, ...], dict[str, object]]:
    """Replay the complete H1 decision from retained, typed source evidence."""

    if not isinstance(scoring_evidence, H1ScoringEvidence):
        raise TypeError("H1 decision needs factory-produced scoring evidence")
    scoring_evidence.__post_init__()
    rows = _validated_rows(
        calibration_b_observations,
        label="H1 Calibration-B bank",
        expected_proposals=frozenset(scoring_evidence.proposal_order),
    )
    actual_rows_sha256 = canonical_sha256({"observations": _observation_payload(rows)})
    settings_digest = scoring_evidence.settings_sha256
    if {row.settings_sha256 for row in rows} != {settings_digest}:
        raise ValueError("H1 Calibration-B observations crossed generation settings")
    if {row.scheduler_trajectory_sha256 for row in rows} != {
        scoring_evidence.scheduler_trajectory_sha256
    }:
        raise ValueError("H1 development/Calibration-B scheduler trajectories crossed")
    calibration_digest = rows[0].partition_sha256
    if {row.partition for row in rows} != {"calibration_b"} or {
        row.partition_sha256 for row in rows
    } != {calibration_digest}:
        raise ValueError("H1 Calibration-B observations crossed their partition")

    multiaxis, norm_energy = _design_from_rows(
        rows,
        continuous_medians=scoring_evidence.continuous_medians,
        continuous_scales=scoring_evidence.continuous_scales,
        comparator_medians=scoring_evidence.comparator_medians,
        comparator_scales=scoring_evidence.comparator_scales,
    )
    actual = np.asarray([row.damage for row in rows], dtype=np.float64)
    multiaxis_prediction = predict_frozen_ridge_score(
        multiaxis, np.asarray(scoring_evidence.ridge_coefficients, dtype=np.float64)
    )
    norm_prediction = predict_frozen_ridge_score(
        norm_energy,
        np.asarray(scoring_evidence.norm_energy_coefficients, dtype=np.float64),
    )
    permutation_predictions = {
        index: predict_frozen_ridge_score(multiaxis, np.asarray(beta, dtype=np.float64))
        for index, beta in enumerate(scoring_evidence.permutation_coefficients)
    }
    group_indices = {
        group: tuple(index for index, row in enumerate(rows) if row.prompt_group_id == group)
        for group in sorted({row.prompt_group_id for row in rows})
    }

    def grouped(values: np.ndarray) -> dict[str, tuple[float, ...]]:
        return {
            group: tuple(float(values[index]) for index in indices)
            for group, indices in group_indices.items()
        }

    actual_by_group = grouped(actual)
    multiaxis_by_group = grouped(multiaxis_prediction)
    norm_by_group = grouped(norm_prediction)
    permutations_by_index = {
        index: grouped(values) for index, values in permutation_predictions.items()
    }
    multiaxis_errors = prompt_group_mae(actual_by_group, multiaxis_by_group)
    norm_errors = prompt_group_mae(actual_by_group, norm_by_group)
    permutation_errors = {
        index: prompt_group_mae(actual_by_group, values)
        for index, values in permutations_by_index.items()
    }
    comparator_name, comparator_errors = select_best_comparator_errors(
        norm_errors, permutation_errors
    )
    groups = tuple(sorted(actual_by_group))
    improvements = np.asarray(
        [comparator_errors[group] - multiaxis_errors[group] for group in groups],
        dtype=np.float64,
    )
    rng = np.random.default_rng(H1_BOOTSTRAP_SEED)
    samples = rng.integers(0, H1_GROUPS, size=(H1_BOOTSTRAP_DRAWS, H1_GROUPS))
    lower = float(np.quantile(np.mean(improvements[samples], axis=1), 0.05, method="lower"))
    actual_means = np.asarray(
        [np.mean(_finite_array(actual_by_group[group], group)) for group in groups]
    )
    predicted_means = np.asarray(
        [np.mean(_finite_array(multiaxis_by_group[group], group)) for group in groups]
    )
    left = _average_ranks(actual_means)
    right = _average_ranks(predicted_means)
    left -= left.mean()
    right -= right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    spearman = float(left @ right / denominator) if denominator > 0.0 else 0.0
    scoring_evidence_sha256 = scoring_evidence.receipt_sha256
    evidence_sha256 = canonical_sha256(
        {
            "actual_damage_by_group": actual_by_group,
            "calibration_b_observations_sha256": actual_rows_sha256,
            "multiaxis_prediction_by_group": multiaxis_by_group,
            "norm_energy_prediction_by_group": norm_by_group,
            "permutation_prediction_by_index": permutations_by_index,
            "scoring_evidence_sha256": scoring_evidence_sha256,
        }
    )
    proposal_order = scoring_evidence.proposal_order
    return rows, {
        "passed": lower > 0.0 and spearman > 0.25,
        "comparator_name": comparator_name,
        "mae_improvement_ci_low": lower,
        "spearman": spearman,
        "evidence_sha256": evidence_sha256,
        "scoring_evidence_sha256": scoring_evidence_sha256,
        "calibration_b_observations_sha256": actual_rows_sha256,
        "proposal_order": proposal_order,
        "proposal_order_sha256": canonical_sha256({"proposal_order": proposal_order}),
        "calibration_b_group_ids": groups,
        "settings_sha256": settings_digest,
        "scheduler_trajectory_sha256": scoring_evidence.scheduler_trajectory_sha256,
        "development_partition_sha256": scoring_evidence.development_partition_sha256,
        "calibration_b_partition_sha256": calibration_digest,
    }


@dataclass(frozen=True, init=False)
class H1Decision:
    scoring_evidence: H1ScoringEvidence
    calibration_b_observations: tuple[H1Observation, ...]
    passed: bool
    comparator_name: str
    mae_improvement_ci_low: float
    spearman: float
    evidence_sha256: str
    scoring_evidence_sha256: str
    calibration_b_observations_sha256: str
    proposal_order: tuple[str, ...]
    proposal_order_sha256: str
    calibration_b_group_ids: tuple[str, ...]
    settings_sha256: str
    scheduler_trajectory_sha256: str
    development_partition_sha256: str
    calibration_b_partition_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("H1 decisions must come from decide_h1")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "H1Decision":
        if _token is not _H1_DECISION_FACTORY_TOKEN:
            raise TypeError("H1 decision requires the private factory token")
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("H1 decision factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if type(self.calibration_b_observations) is not tuple:
            raise TypeError("H1 decision must retain its canonical Calibration-B observations")
        rows, replay = _derive_h1_decision(
            self.calibration_b_observations, self.scoring_evidence
        )
        if self.calibration_b_observations != rows:
            raise ValueError("H1 Calibration-B observations are not canonical")
        for name, expected in replay.items():
            actual = getattr(self, name)
            crossed = actual is not expected if name == "passed" else actual != expected
            if crossed:
                raise ValueError(f"H1 decision {name} crossed recomputed evidence")

    @property
    def receipt_sha256(self) -> str:
        self.__post_init__()
        return canonical_sha256(
            {
                name: getattr(self, name)
                for name in self.__dataclass_fields__
                if name not in {"scoring_evidence", "calibration_b_observations"}
            }
        )


def decide_h1(
    calibration_b_observations: Sequence[H1Observation],
    scoring_evidence: H1ScoringEvidence,
    *,
    scoring_evidence_sha256: str,
    calibration_b_observations_sha256: str,
    settings_sha256: str,
    calibration_b_partition_sha256: str,
) -> H1Decision:
    """Derive every Calibration-B H1 prediction from sealed development evidence."""

    if not isinstance(scoring_evidence, H1ScoringEvidence):
        raise TypeError("H1 decision needs factory-produced scoring evidence")
    supplied_evidence_sha256 = require_sha256(
        scoring_evidence_sha256, "H1 scoring evidence"
    )
    if scoring_evidence.receipt_sha256 != supplied_evidence_sha256:
        raise ValueError("H1 scoring-evidence receipt crossed")
    settings_digest = require_sha256(settings_sha256, "H1 settings")
    if scoring_evidence.settings_sha256 != settings_digest:
        raise ValueError("H1 scoring evidence crossed generation settings")
    rows, replay = _derive_h1_decision(calibration_b_observations, scoring_evidence)
    supplied_rows_sha256 = require_sha256(
        calibration_b_observations_sha256, "H1 Calibration-B observations"
    )
    if replay["calibration_b_observations_sha256"] != supplied_rows_sha256:
        raise ValueError("H1 Calibration-B observation receipt crossed")
    calibration_digest = require_sha256(
        calibration_b_partition_sha256, "H1 Calibration-B partition"
    )
    if replay["settings_sha256"] != settings_digest:
        raise ValueError("H1 Calibration-B observations crossed generation settings")
    if replay["calibration_b_partition_sha256"] != calibration_digest:
        raise ValueError("H1 Calibration-B observations crossed their partition")
    return H1Decision._create(
        _token=_H1_DECISION_FACTORY_TOKEN,
        scoring_evidence=scoring_evidence,
        calibration_b_observations=rows,
        **replay,
    )
