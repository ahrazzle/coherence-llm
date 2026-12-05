import copy
import inspect
from functools import lru_cache

import numpy as np
import pytest

from video_compression.adapters.base import HookSite
from video_compression.anatomy import (
    H1_COMPARATOR_FEATURE_SCHEMA,
    H1_FEATURE_SCHEMA,
    H1_PERMUTATIONS,
    H1FeatureVector,
    H1Decision,
    H1Observation,
    H1ScoringEvidence,
    build_h1_observation,
    decide_h1,
    fit_frozen_ridge_score,
    fit_h1_scoring_evidence,
    h1_observations_sha256,
    local_velocity_damage,
    predict_frozen_ridge_score,
)
from video_compression.cases import GenerationCase
from video_compression.contracts import (
    ConditioningBranch,
    GenerationSettings,
    ModuleKind,
    SpatialFrequencyBand,
    Stage,
    TemporalFrequencyBand,
    VF001_FROZEN_SETTINGS,
)
from video_compression.hooks import (
    DenoisingContext,
    scheduler_sequence_sha256,
    seal_scheduler_trajectory,
)
from video_compression.interventions import (
    InterventionKind,
    InterventionPlan,
    InterventionSelector,
    InterventionUnit,
    preregister_causal_execution,
    preregister_causal_grid,
    record_local_causal_pair,
)


def test_local_damage_is_velocity_based_positive_and_exact():
    damage = local_velocity_damage(
        np.asarray([1.0, 0.0]),
        np.asarray([2.0, 0.0]),
        np.asarray([1.0, 1.0]),
        np.asarray([1.0, 1.0]),
    )
    assert damage == pytest.approx(0.5 / (1.0 + 1e-8))


def test_frozen_ridge_does_not_penalize_intercept():
    features = np.zeros((6, 2), dtype=np.float64)
    target = np.full(6, 3.0)
    coefficients = fit_frozen_ridge_score(features, target)
    assert coefficients[0] == pytest.approx(3.0)
    np.testing.assert_allclose(predict_frozen_ridge_score(features, coefficients), 3.0)
    with pytest.raises(ValueError, match="dimension"):
        predict_frozen_ridge_score(features, coefficients[:-1])


def _features(signal: float, *, risky: bool) -> H1FeatureVector:
    return H1FeatureVector(
        log_rms=0.0,
        output_energy=1.0,
        vector_coherence=0.55 + 0.05 * risky,
        lohe_matrix_order=0.45 + 0.05 * risky,
        direction_autocorrelation=min(0.95, signal),
        spatial_low_fraction=0.2,
        spatial_mid_fraction=0.3,
        spatial_high_fraction=0.5,
        temporal_static_fraction=0.1,
        temporal_slow_fraction=0.4,
        temporal_fast_fraction=0.5,
        clr_relative_delta_norm=signal,
        clr_coherence_drop=0.01 + 0.01 * risky,
        clr_covariance_spectral_shift=signal * 0.5,
        fiedler_sensitivity=signal * 2.0,
        noise_bin="middle",
        stage="single_stream",
        branch="conditional",
        spatial_band="high",
        temporal_band="fast",
    )


_SIGMAS = tuple(1.0 - index / 50.0 for index in range(51))
_TIMESTEPS = tuple(sigma * 1_000.0 for sigma in _SIGMAS[:-1])
_SETTINGS = GenerationSettings(
    **VF001_FROZEN_SETTINGS,
    timesteps_sha256=scheduler_sequence_sha256(_TIMESTEPS),
    sigmas_sha256=scheduler_sequence_sha256(_SIGMAS),
    device_class="cpu-h1-test",
    dependency_lock_sha256="a" * 64,
)
_TRAJECTORY = seal_scheduler_trajectory(
    _SETTINGS, timesteps=_TIMESTEPS, sigmas=_SIGMAS
)
_PARTITION_RECEIPTS = {"development": "b" * 64, "calibration_b": "c" * 64}


def _selector(layer: int) -> InterventionSelector:
    return InterventionSelector(
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({layer}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        spatial_bands=frozenset({SpatialFrequencyBand.ALL}),
        temporal_bands=frozenset({TemporalFrequencyBand.ALL}),
        module_kinds=frozenset({ModuleKind.BLOCK}),
    )


def _plan(proposal: str, layer: int, kind: InterventionKind) -> InterventionPlan:
    return InterventionPlan(
        proposal,
        _selector(layer),
        kind,
        InterventionUnit.MODULE,
        31,
        matched_control_site_name=(
            f"{proposal}-control" if kind is InterventionKind.MATCHED_RANDOM else None
        ),
    )


def _case(partition: str, group: int, replicate: int) -> GenerationCase:
    return GenerationCase(
        case_id=f"{partition}-case-{group}-{replicate}",
        prompt_id=f"{partition}-prompt-{group}",
        prompt_group_id=f"{partition}-group-{group}",
        prompt_sha256=f"{group + 1:x}" * 64,
        settings_sha256=_SETTINGS.digest,
        seed=group * 2 + replicate,
        replicate_index=replicate,
        partition=partition,
        initial_latent_sha256=f"{group + 8:x}"[0] * 64,
    )


def _arrays_for_damage(damage: float):
    baseline_velocity = np.ones(4, dtype=np.float64)
    scale = 2.0 * damage * (
        np.linalg.norm(baseline_velocity) + 1e-8
    ) / np.linalg.norm(baseline_velocity)
    return (
        baseline_velocity,
        baseline_velocity * (1.0 + scale),
        np.ones(4, dtype=np.float64),
        np.ones(4, dtype=np.float64),
    )


@lru_cache(maxsize=None)
def _observations(prefix: str, *, calibration_shift: float = 0.0):
    partition = "development" if prefix == "development" else "calibration_b"
    cases = tuple(
        _case(partition, group, replicate)
        for group in range(8)
        for replicate in range(2)
    )
    proposals = (("proposal-safe", 0, False, 0.04), ("proposal-risky", 1, True, 0.54))
    specs = []
    for case in cases:
        context = DenoisingContext.from_trajectory(
            _TRAJECTORY,
            case_id=case.case_id,
            step_index=25,
            branch=ConditioningBranch.CONDITIONAL,
        )
        for proposal, layer, _risky, _base_damage in proposals:
            for kind in InterventionKind:
                site_name = (
                    f"{proposal}-control"
                    if kind is InterventionKind.MATCHED_RANDOM
                    else proposal
                )
                specs.append(
                    preregister_causal_execution(
                        case=case,
                        context=context,
                        site=HookSite(
                            site_name, Stage.SINGLE_STREAM, layer, ModuleKind.BLOCK
                        ),
                        plan=_plan(proposal, layer, kind),
                        partition_sha256=_PARTITION_RECEIPTS[partition],
                    )
                )
    grid = preregister_causal_grid(specs)
    zero_specs = {
        (spec.case.prompt_group_id, spec.cell.site_id, spec.case.replicate_index): spec
        for spec in grid.specs
        if spec.plan.kind is InterventionKind.ZERO
    }
    rows = []
    for group in range(8):
        group_shift = 0.01 * group + calibration_shift
        group_id = f"{partition}-group-{group}"
        for proposal, _layer, risky, base_damage in proposals:
            damage = base_damage + group_shift
            pairs = []
            for replicate in (0, 1):
                exact_damage = damage + (-0.001 if replicate == 0 else 0.001)
                baseline_v, arm_v, baseline_z, arm_z = _arrays_for_damage(exact_damage)
                pairs.append(
                    record_local_causal_pair(
                        zero_specs[(group_id, proposal, replicate)],
                        grid,
                        baseline_velocity=baseline_v,
                        arm_velocity=arm_v,
                        baseline_next_latent=baseline_z,
                        arm_next_latent=arm_z,
                        measurement_contract_sha256="d" * 64,
                    )
                )
            rows.append(
                build_h1_observation(
                    observation_id=f"{prefix}-{group}-{proposal}",
                    proposal_id=proposal,
                    compute_class="attention_head",
                    features=_features(damage, risky=risky),
                    causal_pair_evidence=pairs,
                )
            )
    return tuple(rows)


def _scoring_evidence():
    development = _observations("development")
    return fit_h1_scoring_evidence(
        development,
        settings_sha256=_SETTINGS.digest,
        development_partition_sha256=_PARTITION_RECEIPTS["development"],
        development_observations_sha256=h1_observations_sha256(development),
    )


def test_h1_fits_exact_schema_transform_comparators_and_loo_order():
    evidence = _scoring_evidence()
    assert evidence.feature_schema == H1_FEATURE_SCHEMA
    assert evidence.comparator_feature_schema == H1_COMPARATOR_FEATURE_SCHEMA
    assert len(evidence.ridge_coefficients) == len(H1_FEATURE_SCHEMA) + 1
    assert len(evidence.norm_energy_coefficients) == len(H1_COMPARATOR_FEATURE_SCHEMA) + 1
    assert len(evidence.permutation_coefficients) == H1_PERMUTATIONS
    assert len(evidence.loo_multiaxis_predictions) == 16
    assert evidence.proposal_order == ("proposal-safe", "proposal-risky")
    assert min(evidence.continuous_scales) >= 1e-8
    assert min(evidence.comparator_scales) >= 1e-8
    assert len(evidence.receipt_sha256) == 64

    with pytest.raises(TypeError):
        H1ScoringEvidence()


def test_h1_derives_calibration_predictions_from_sealed_evidence_and_passes():
    evidence = _scoring_evidence()
    calibration = _observations("calibration-b", calibration_shift=0.005)
    decision = decide_h1(
        calibration,
        evidence,
        scoring_evidence_sha256=evidence.receipt_sha256,
        calibration_b_observations_sha256=h1_observations_sha256(calibration),
        settings_sha256=_SETTINGS.digest,
        calibration_b_partition_sha256=_PARTITION_RECEIPTS["calibration_b"],
    )
    assert decision.passed
    assert decision.comparator_name == "norm_energy" or decision.comparator_name.startswith(
        "matched_random_permutation_"
    )
    assert decision.mae_improvement_ci_low > 0.0
    assert decision.spearman > 0.99
    assert decision.scoring_evidence_sha256 == evidence.receipt_sha256
    assert decision.proposal_order == evidence.proposal_order
    assert decision.calibration_b_group_ids == tuple(
        f"calibration_b-group-{group}" for group in range(8)
    )
    assert decision.calibration_b_observations_sha256 == h1_observations_sha256(
        calibration
    )
    assert decision.scoring_evidence is evidence
    assert {id(row) for row in decision.calibration_b_observations} == {
        id(row) for row in calibration
    }
    assert len(decision.receipt_sha256) == 64

    parameters = inspect.signature(decide_h1).parameters
    assert "multiaxis_prediction_by_group" not in parameters
    assert "permutation_prediction_by_index" not in parameters


def test_h1_fails_closed_on_receipt_or_post_factory_tampering():
    calibration = _observations("calibration-b", calibration_shift=0.005)
    evidence = _scoring_evidence()
    kwargs = {
        "scoring_evidence_sha256": evidence.receipt_sha256,
        "calibration_b_observations_sha256": h1_observations_sha256(calibration),
        "settings_sha256": _SETTINGS.digest,
        "calibration_b_partition_sha256": _PARTITION_RECEIPTS["calibration_b"],
    }
    with pytest.raises(ValueError, match="scoring-evidence receipt crossed"):
        decide_h1(
            calibration,
            evidence,
            **{**kwargs, "scoring_evidence_sha256": "d" * 64},
        )
    with pytest.raises(ValueError, match="observation receipt crossed"):
        decide_h1(
            calibration,
            evidence,
            **{**kwargs, "calibration_b_observations_sha256": "e" * 64},
        )

    object.__setattr__(
        evidence,
        "ridge_coefficients",
        tuple(0.0 for _ in evidence.ridge_coefficients),
    )
    with pytest.raises(ValueError, match="integrity receipt crossed"):
        decide_h1(calibration, evidence, **kwargs)


def test_h1_decision_replays_retained_evidence_and_rejects_private_factory_bypass():
    calibration = _observations("calibration-b", calibration_shift=0.005)
    evidence = _scoring_evidence()
    decision = decide_h1(
        calibration,
        evidence,
        scoring_evidence_sha256=evidence.receipt_sha256,
        calibration_b_observations_sha256=h1_observations_sha256(calibration),
        settings_sha256=_SETTINGS.digest,
        calibration_b_partition_sha256=_PARTITION_RECEIPTS["calibration_b"],
    )

    with pytest.raises(TypeError, match="private factory token"):
        H1Decision._create(_token=object())

    mutations = (
        ("passed", not decision.passed),
        ("mae_improvement_ci_low", decision.mae_improvement_ci_low + 1.0),
        ("evidence_sha256", "0" * 64),
        ("proposal_order", tuple(reversed(decision.proposal_order))),
    )
    for field, replacement in mutations:
        tampered = copy.copy(decision)
        object.__setattr__(tampered, field, replacement)
        with pytest.raises(ValueError, match="crossed recomputed evidence"):
            tampered.__post_init__()

    copied_observations = list(decision.calibration_b_observations)
    copied_observation = copy.copy(copied_observations[0])
    object.__setattr__(copied_observation, "paired_damage_values", (0.0, 0.0))
    copied_observations[0] = copied_observation
    tampered = copy.copy(decision)
    object.__setattr__(tampered, "calibration_b_observations", tuple(copied_observations))
    with pytest.raises(ValueError, match="crossed typed causal pair evidence"):
        tampered.__post_init__()


def test_h1_feature_and_development_custody_rejects_drift():
    with pytest.raises(ValueError, match="spatial frequency fractions"):
        H1FeatureVector(
            **{
                **_features(0.2, risky=False).__dict__,
                "spatial_high_fraction": 0.4,
            }
        )
    development = _observations("development")
    with pytest.raises(TypeError, match="build_h1_observation"):
        H1Observation()
    first = development[0]
    original_damage = first.paired_damage_values
    object.__setattr__(first, "paired_damage_values", (0.0, 0.0))
    with pytest.raises(ValueError, match="crossed typed causal pair evidence"):
        first.assert_integrity()
    object.__setattr__(first, "paired_damage_values", original_damage)
    original_contract = first.measurement_contract_sha256
    object.__setattr__(first, "measurement_contract_sha256", "e" * 64)
    with pytest.raises(ValueError, match="crossed grid/contract"):
        first.assert_integrity()
    object.__setattr__(first, "measurement_contract_sha256", original_contract)
    with pytest.raises(ValueError, match="development observation receipt crossed"):
        fit_h1_scoring_evidence(
            development,
            settings_sha256=_SETTINGS.digest,
            development_partition_sha256=_PARTITION_RECEIPTS["development"],
            development_observations_sha256="f" * 64,
        )
    with pytest.raises(ValueError, match="every proposal"):
        h1_observations_sha256(development[:-1])
    duplicate = build_h1_observation(
        observation_id="development-duplicate",
        proposal_id=development[0].proposal_id,
        compute_class=development[0].compute_class,
        features=development[0].features,
        causal_pair_evidence=development[0].causal_pair_evidence,
    )
    with pytest.raises(ValueError, match="causal pair receipts must be unique"):
        h1_observations_sha256((*development, duplicate))
