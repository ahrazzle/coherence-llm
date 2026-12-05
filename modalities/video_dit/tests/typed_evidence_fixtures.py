"""Shared typed scientific evidence for cross-module hostile tests.

The helpers deliberately use the same public factories a real runner must use.
They never construct causal cells, outcomes, H1 observations, or role decisions
directly, so downstream tests cannot pass on decorative hashes.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from video_compression.adapters.base import HookSite
from video_compression.anatomy import (
    H1FeatureVector,
    build_h1_observation,
    decide_h1,
    fit_h1_scoring_evidence,
    h1_observations_sha256,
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
    aggregate_causal_outcome,
    decide_causal_role,
    preregister_causal_execution,
    preregister_causal_grid,
    record_decoded_causal_pair,
    record_local_causal_pair,
)


DEVELOPMENT_PARTITION_SHA256 = "8" * 64
CALIBRATION_B_PARTITION_SHA256 = "7" * 64
MEASUREMENT_CONTRACT_SHA256 = "6" * 64
SITE_ID = "single_transformer_blocks.0"
SECOND_SITE_ID = "single_transformer_blocks.1"

TYPED_SIGMAS = tuple(1.0 - index / 50.0 for index in range(51))
TYPED_TIMESTEPS = tuple(sigma * 1_000.0 for sigma in TYPED_SIGMAS[:-1])
TYPED_SETTINGS = GenerationSettings(
    **VF001_FROZEN_SETTINGS,
    timesteps_sha256=scheduler_sequence_sha256(TYPED_TIMESTEPS),
    sigmas_sha256=scheduler_sequence_sha256(TYPED_SIGMAS),
    device_class="cpu-typed-evidence",
    dependency_lock_sha256="a" * 64,
)
TYPED_TRAJECTORY = seal_scheduler_trajectory(
    TYPED_SETTINGS,
    timesteps=TYPED_TIMESTEPS,
    sigmas=TYPED_SIGMAS,
)


def _feature(signal: float) -> H1FeatureVector:
    return H1FeatureVector(
        log_rms=0.0,
        output_energy=1.0,
        vector_coherence=0.55,
        lohe_matrix_order=0.45,
        direction_autocorrelation=min(0.95, signal),
        spatial_low_fraction=0.2,
        spatial_mid_fraction=0.3,
        spatial_high_fraction=0.5,
        temporal_static_fraction=0.1,
        temporal_slow_fraction=0.4,
        temporal_fast_fraction=0.5,
        clr_relative_delta_norm=signal,
        clr_coherence_drop=0.01,
        clr_covariance_spectral_shift=signal * 0.5,
        fiedler_sensitivity=signal * 2.0,
        noise_bin="middle",
        stage="single_stream",
        branch="conditional",
        spatial_band="high",
        temporal_band="fast",
    )


def _case(partition: str, group: int, replicate: int) -> GenerationCase:
    return GenerationCase(
        case_id=f"{partition}-case-{group}-{replicate}",
        prompt_id=f"{partition}-prompt-{group}",
        prompt_group_id=f"{partition}-group-{group}",
        prompt_sha256=f"{group + 1:x}" * 64,
        settings_sha256=TYPED_SETTINGS.digest,
        seed=group * 2 + replicate,
        replicate_index=replicate,
        partition=partition,
        initial_latent_sha256=f"{group + 8:x}"[0] * 64,
    )


def _selector(layer: int) -> InterventionSelector:
    return InterventionSelector(
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({layer}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        spatial_bands=frozenset({SpatialFrequencyBand.ALL}),
        temporal_bands=frozenset({TemporalFrequencyBand.ALL}),
        module_kinds=frozenset({ModuleKind.BLOCK}),
    )


def _plan(site_id: str, layer: int, kind: InterventionKind) -> InterventionPlan:
    control_site_id = f"{site_id}.matched_control"
    return InterventionPlan(
        site_id,
        _selector(layer),
        kind,
        InterventionUnit.MODULE,
        89,
        matched_control_site_name=(
            control_site_id if kind is InterventionKind.MATCHED_RANDOM else None
        ),
    )


@lru_cache(maxsize=None)
def causal_grid(
    partition: str,
    site_ids: tuple[str, ...] = (SITE_ID, SECOND_SITE_ID),
):
    if partition not in {"development", "calibration_b"}:
        raise ValueError("typed fixture partition is outside the frozen split")
    partition_sha256 = (
        DEVELOPMENT_PARTITION_SHA256
        if partition == "development"
        else CALIBRATION_B_PARTITION_SHA256
    )
    if (
        not site_ids
        or len(set(site_ids)) != len(site_ids)
        or any(site_id not in {SITE_ID, SECOND_SITE_ID} for site_id in site_ids)
    ):
        raise ValueError("typed fixture sites crossed the frozen proposal set")
    specs = []
    for group in range(8):
        for replicate in (0, 1):
            case = _case(partition, group, replicate)
            context = DenoisingContext.from_trajectory(
                TYPED_TRAJECTORY,
                case_id=case.case_id,
                step_index=25,
                branch=ConditioningBranch.CONDITIONAL,
            )
            for site_id in site_ids:
                layer = 0 if site_id == SITE_ID else 1
                control_site_id = f"{site_id}.matched_control"
                for kind in InterventionKind:
                    execution_site_id = (
                        control_site_id
                        if kind is InterventionKind.MATCHED_RANDOM
                        else site_id
                    )
                    specs.append(
                        preregister_causal_execution(
                            case=case,
                            context=context,
                            site=HookSite(
                                execution_site_id,
                                Stage.SINGLE_STREAM,
                                layer,
                                ModuleKind.BLOCK,
                            ),
                            plan=_plan(site_id, layer, kind),
                            partition_sha256=partition_sha256,
                        )
                    )
    return preregister_causal_grid(specs)


def _local_arrays(damage: float) -> tuple[np.ndarray, ...]:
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


def _local_pair(spec, grid, damage: float):
    baseline_v, arm_v, baseline_z, arm_z = _local_arrays(damage)
    return record_local_causal_pair(
        spec,
        grid,
        baseline_velocity=baseline_v,
        arm_velocity=arm_v,
        baseline_next_latent=baseline_z,
        arm_next_latent=arm_z,
        measurement_contract_sha256=MEASUREMENT_CONTRACT_SHA256,
    )


@lru_cache(maxsize=None)
def h1_observation_bank(partition: str):
    grid = causal_grid(partition)
    zero_specs = {
        (
            spec.case.prompt_group_id,
            spec.cell.site_id,
            spec.case.replicate_index,
        ): spec
        for spec in grid.specs
        if spec.plan.kind is InterventionKind.ZERO
    }
    shift = 0.0 if partition == "development" else 0.0002
    rows = []
    for proposal_id, base_damage, group_slope in (
        (SITE_ID, 0.004, 0.0005),
        (SECOND_SITE_ID, 0.20, 0.001),
    ):
        for group in range(8):
            group_id = f"{partition}-group-{group}"
            damage = base_damage + group_slope * group + shift
            pairs = tuple(
                _local_pair(
                    zero_specs[(group_id, proposal_id, replicate)],
                    grid,
                    damage + (-0.0001 if replicate == 0 else 0.0001),
                )
                for replicate in (0, 1)
            )
            rows.append(
                build_h1_observation(
                    observation_id=f"{partition}-{group}-{proposal_id}",
                    proposal_id=proposal_id,
                    compute_class="residual_block",
                    features=_feature(damage),
                    causal_pair_evidence=pairs,
                )
            )
    return tuple(rows)


@lru_cache(maxsize=1)
def passing_h1_bundle():
    development = h1_observation_bank("development")
    scoring = fit_h1_scoring_evidence(
        development,
        settings_sha256=TYPED_SETTINGS.digest,
        development_partition_sha256=DEVELOPMENT_PARTITION_SHA256,
        development_observations_sha256=h1_observations_sha256(development),
    )
    calibration_b = h1_observation_bank("calibration_b")
    decision = decide_h1(
        calibration_b,
        scoring,
        scoring_evidence_sha256=scoring.receipt_sha256,
        calibration_b_observations_sha256=h1_observations_sha256(calibration_b),
        settings_sha256=TYPED_SETTINGS.digest,
        calibration_b_partition_sha256=CALIBRATION_B_PARTITION_SHA256,
    )
    return decision, scoring, development, calibration_b


@lru_cache(maxsize=None)
def dead_causal_role(site_id: str = SITE_ID):
    grid = causal_grid("calibration_b", (site_id,))
    damages = {
        InterventionKind.ZERO: 0.0,
        InterventionKind.MEAN_REPLACE: 0.0,
        InterventionKind.PHASE_SCRAMBLE: 0.20,
        InterventionKind.AMPLITUDE_CONTROL: 0.01,
        InterventionKind.MATCHED_RANDOM: 0.01,
    }
    outcomes = []
    for cell in grid.cells:
        for kind in InterventionKind:
            local_pairs = []
            decoded_pairs = {
                metric: []
                for metric in (
                    "identity",
                    "motion",
                    "prompt_detail",
                    "temporal_coherence",
                )
            }
            for spec in grid.expected_specs(cell, kind):
                damage = damages[kind]
                local_pairs.append(_local_pair(spec, grid, damage))
                for metric in decoded_pairs:
                    decoded_pairs[metric].append(
                        record_decoded_causal_pair(
                            spec,
                            grid,
                            damage_metric=metric,
                            baseline_decoded_output=np.ones(
                                (2, 2), dtype=np.uint8
                            ),
                            arm_decoded_output=np.zeros((2, 2), dtype=np.uint8),
                            baseline_score=0.9,
                            arm_score=0.9 - damage,
                            measurement_contract_sha256=(
                                MEASUREMENT_CONTRACT_SHA256
                            ),
                        )
                    )
            outcomes.append(
                aggregate_causal_outcome(local_pairs, expected_grid=grid)
            )
            outcomes.extend(
                aggregate_causal_outcome(pairs, expected_grid=grid)
                for pairs in decoded_pairs.values()
            )
    return decide_causal_role(outcomes, expected_grid=grid)
