import copy

import numpy as np
import pytest

from video_compression.adapters.base import HookSite
from video_compression.cases import GenerationCase
from video_compression.contracts import (
    ConditioningBranch,
    GenerationSettings,
    ModuleKind,
    NoiseCoordinate,
    SpatialFrequencyBand,
    Stage,
    TemporalFrequencyBand,
    TraceContext,
    VF001_FROZEN_SETTINGS,
)
from video_compression.hooks import (
    DenoisingContext,
    scheduler_sequence_sha256,
    seal_scheduler_trajectory,
)
from video_compression.interventions import (
    CausalExecutionSpec,
    CausalGrid,
    CausalOutcome,
    CausalRole,
    CausalRoleDecision,
    InterventionKind,
    InterventionPlan,
    InterventionSelector,
    InterventionUnit,
    apply_flattened_video_frequency_intervention,
    apply_frequency_band_intervention,
    apply_head_intervention,
    apply_module_intervention,
    apply_token_intervention,
    aggregate_causal_outcome,
    causal_grid_sha256,
    classify_causal_role,
    decide_causal_role,
    frequency_band_mask,
    frequency_mask_sha256,
    preregister_causal_execution,
    preregister_causal_grid,
    record_decoded_causal_pair,
    record_local_causal_pair,
)


def test_head_zeroing_is_exactly_addressed_and_phase_scramble_preserves_norm():
    value = np.arange(24, dtype=np.float64).reshape(2, 12)
    zeroed = apply_head_intervention(
        value, num_heads=3, head_indices=[1], kind=InterventionKind.ZERO
    ).reshape(2, 3, 4)
    original = value.reshape(2, 3, 4)
    np.testing.assert_array_equal(zeroed[:, 0], original[:, 0])
    np.testing.assert_array_equal(zeroed[:, 2], original[:, 2])
    np.testing.assert_array_equal(zeroed[:, 1], 0)

    scrambled = apply_head_intervention(
        value, num_heads=3, head_indices=[1], kind=InterventionKind.PHASE_SCRAMBLE, seed=7
    ).reshape(2, 3, 4)
    np.testing.assert_allclose(
        np.linalg.norm(scrambled[:, 1], axis=-1),
        np.linalg.norm(original[:, 1], axis=-1),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(scrambled[:, 0], original[:, 0])

    matched = apply_head_intervention(
        value, num_heads=3, head_indices=[1], kind=InterventionKind.MATCHED_RANDOM, seed=7
    ).reshape(2, 3, 4)
    np.testing.assert_array_equal(matched[:, 1], original[:, 1])
    assert sum(np.all(matched[:, index] == 0) for index in (0, 2)) == 1


def test_module_and_token_interventions_are_exact_and_non_mutating():
    value = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    original = value.copy()
    module = apply_module_intervention(value, kind=InterventionKind.ZERO)
    np.testing.assert_array_equal(module, 0)
    np.testing.assert_array_equal(value, original)

    tokens = apply_token_intervention(
        value,
        token_indices=(1,),
        kind=InterventionKind.ZERO,
        token_axis=1,
    )
    np.testing.assert_array_equal(tokens[:, 1], 0)
    np.testing.assert_array_equal(tokens[:, (0, 2)], original[:, (0, 2)])
    matched = apply_token_intervention(
        value,
        token_indices=(1,),
        kind=InterventionKind.MATCHED_RANDOM,
        token_axis=1,
        seed=2,
    )
    np.testing.assert_array_equal(matched[:, 1], original[:, 1])

    selector = InterventionSelector(module_kinds=frozenset({ModuleKind.BLOCK}))
    plan = InterventionPlan("block", selector, InterventionKind.ZERO, InterventionUnit.MODULE, 3)
    assert plan.execution_site_name == "block"
    with pytest.raises(ValueError, match="distinct control"):
        InterventionPlan(
            "block",
            selector,
            InterventionKind.MATCHED_RANDOM,
            InterventionUnit.MODULE,
            3,
        )


def test_frequency_labels_drive_band_limited_fourier_mutation():
    time = np.arange(8, dtype=np.float64)
    value = np.sin(2.0 * np.pi * time / 8.0)[:, None, None, None]
    value = np.broadcast_to(value, (8, 4, 4, 2)).copy()
    phase = apply_frequency_band_intervention(
        value,
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.SLOW,
        kind=InterventionKind.PHASE_SCRAMBLE,
        seed=11,
    )
    assert not np.allclose(phase, value)
    assert np.linalg.norm(phase) == pytest.approx(np.linalg.norm(value), rel=1e-12)
    # A circular shift applies one phase ramp to every channel.  The seeded
    # Hermitian scramble deliberately gives the identical input channels
    # distinct, reproducible phase draws.
    assert not np.allclose(phase[..., 0], phase[..., 1])
    np.testing.assert_allclose(
        phase,
        apply_frequency_band_intervention(
            value,
            spatial_band=SpatialFrequencyBand.LOW,
            temporal_band=TemporalFrequencyBand.SLOW,
            kind=InterventionKind.PHASE_SCRAMBLE,
            seed=11,
        ),
    )
    assert not np.allclose(
        phase,
        apply_frequency_band_intervention(
            value,
            spatial_band=SpatialFrequencyBand.LOW,
            temporal_band=TemporalFrequencyBand.SLOW,
            kind=InterventionKind.PHASE_SCRAMBLE,
            seed=12,
        ),
    )
    zeroed = apply_frequency_band_intervention(
        value,
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.SLOW,
        kind=InterventionKind.ZERO,
    )
    np.testing.assert_allclose(zeroed, 0.0, atol=1e-12)

    target = frequency_band_mask(
        (8, 4, 4),
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.SLOW,
    )
    static_low = frequency_band_mask(
        (8, 4, 4),
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.STATIC,
    )[0]
    control = np.zeros_like(target)
    control[2] = static_low
    control[6] = static_low

    source_spectrum = np.fft.fftn(value, axes=(0, 1, 2))
    phase_spectrum = np.fft.fftn(phase, axes=(0, 1, 2))
    np.testing.assert_allclose(
        np.abs(phase_spectrum[target]),
        np.abs(source_spectrum[target]),
        rtol=1e-12,
        atol=1e-12,
    )
    amplitude = apply_frequency_band_intervention(
        value,
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.SLOW,
        kind=InterventionKind.AMPLITUDE_CONTROL,
        seed=11,
    )
    amplitude_spectrum = np.fft.fftn(amplitude, axes=(0, 1, 2))
    expected_scale = 1.0 + np.linalg.norm(
        phase_spectrum[target] - source_spectrum[target]
    ) / np.linalg.norm(source_spectrum[target])
    np.testing.assert_allclose(
        amplitude_spectrum[target],
        source_spectrum[target] * expected_scale,
        rtol=1e-12,
        atol=1e-12,
    )
    matched = apply_frequency_band_intervention(
        value + 1.0,
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.SLOW,
        kind=InterventionKind.MATCHED_RANDOM,
        matched_control_mask=control,
        matched_control_mask_sha256=frequency_mask_sha256(control),
    )
    assert matched.shape == value.shape
    with pytest.raises(ValueError, match="receipt crossed"):
        apply_frequency_band_intervention(
            value,
            spatial_band=SpatialFrequencyBand.LOW,
            temporal_band=TemporalFrequencyBand.SLOW,
            kind=InterventionKind.MATCHED_RANDOM,
            matched_control_mask=control,
            matched_control_mask_sha256="a" * 64,
        )
    for hostile_mask in (
        target,
        np.asarray(control & (np.arange(control.size).reshape(control.shape) != 96)),
        np.isin(np.arange(control.size), (32, 33)).reshape(control.shape),
    ):
        with pytest.raises(ValueError, match="disjoint, Hermitian, and equal-cardinality"):
            apply_frequency_band_intervention(
                value + 1.0,
                spatial_band=SpatialFrequencyBand.LOW,
                temporal_band=TemporalFrequencyBand.SLOW,
                kind=InterventionKind.MATCHED_RANDOM,
                matched_control_mask=hostile_mask,
                matched_control_mask_sha256=frequency_mask_sha256(hostile_mask),
            )


def test_flattened_video_frequency_slice_is_exact_and_fail_closed():
    rng = np.random.default_rng(17)
    value = rng.normal(size=(2, 12, 3))
    original = value.copy()
    changed = apply_flattened_video_frequency_intervention(
        value,
        video_token_start=2,
        grid_shape=(2, 2, 2),
        spatial_band=SpatialFrequencyBand.ALL,
        temporal_band=TemporalFrequencyBand.ALL,
        kind=InterventionKind.ZERO,
        seed=5,
    )
    np.testing.assert_array_equal(changed[:, :2], original[:, :2])
    np.testing.assert_allclose(changed[:, 2:10], 0.0, atol=1e-12)
    np.testing.assert_array_equal(changed[:, 10:], original[:, 10:])
    np.testing.assert_array_equal(value, original)

    for malformed, message in (
        (value[:, :-3], "boundary"),
        (value[0], r"\[B, tokens, D\]"),
        (value.astype(np.int64), r"\[B, tokens, D\]"),
    ):
        with pytest.raises(ValueError, match=message):
            apply_flattened_video_frequency_intervention(
                malformed,
                video_token_start=5,
                grid_shape=(2, 2, 2),
                spatial_band=SpatialFrequencyBand.ALL,
                temporal_band=TemporalFrequencyBand.ALL,
                kind=InterventionKind.ZERO,
            )

    selector = InterventionSelector(
        spatial_bands=frozenset({SpatialFrequencyBand.LOW}),
        temporal_bands=frozenset({TemporalFrequencyBand.SLOW}),
        module_kinds=frozenset({ModuleKind.BLOCK}),
    )
    plan = InterventionPlan(
        "joint-block",
        selector,
        InterventionKind.ZERO,
        InterventionUnit.FREQUENCY,
        19,
        video_token_start=2,
        frequency_grid_shape=(8, 1, 1),
        frequency_spatial_band=SpatialFrequencyBand.LOW,
        frequency_temporal_band=TemporalFrequencyBand.SLOW,
    )
    assert plan.execution_site_name == "joint-block"
    control = np.zeros((8, 1, 1), dtype=bool)
    control.reshape(-1)[[2, 6]] = True
    matched_plan = InterventionPlan(
        "joint-block",
        selector,
        InterventionKind.MATCHED_RANDOM,
        InterventionUnit.FREQUENCY,
        19,
        video_token_start=2,
        frequency_grid_shape=(8, 1, 1),
        frequency_spatial_band=SpatialFrequencyBand.LOW,
        frequency_temporal_band=TemporalFrequencyBand.SLOW,
        matched_control_flat_indices=(2, 6),
        matched_control_mask_sha256=frequency_mask_sha256(control),
    )
    assert matched_plan.matched_control_flat_indices == (2, 6)
    nonhermitian = np.zeros((8, 1, 1), dtype=bool)
    nonhermitian.reshape(-1)[[2, 3]] = True
    with pytest.raises(ValueError, match="disjoint, Hermitian, and equal-cardinality"):
        InterventionPlan(
            "joint-block",
            selector,
            InterventionKind.MATCHED_RANDOM,
            InterventionUnit.FREQUENCY,
            19,
            video_token_start=2,
            frequency_grid_shape=(8, 1, 1),
            frequency_spatial_band=SpatialFrequencyBand.LOW,
            frequency_temporal_band=TemporalFrequencyBand.SLOW,
            matched_control_flat_indices=(2, 3),
            matched_control_mask_sha256=frequency_mask_sha256(nonhermitian),
        )
    with pytest.raises(ValueError, match="exact spatial selector"):
        InterventionPlan(
            "joint-block",
            InterventionSelector(module_kinds=frozenset({ModuleKind.BLOCK})),
            InterventionKind.ZERO,
            InterventionUnit.FREQUENCY,
            19,
            video_token_start=2,
            frequency_grid_shape=(8, 1, 1),
            frequency_spatial_band=SpatialFrequencyBand.LOW,
            frequency_temporal_band=TemporalFrequencyBand.SLOW,
        )


def _context(sigma=0.7):
    return TraceContext(
        case_id="case",
        noise=NoiseCoordinate(2, 10, 700.0, 0.2, sigma=sigma),
        stage=Stage.SINGLE_STREAM,
        layer_index=4,
        branch=ConditioningBranch.CONDITIONAL,
        spatial_band=SpatialFrequencyBand.HIGH,
        temporal_band=TemporalFrequencyBand.FAST,
    )


def test_selector_uses_noise_and_both_frequency_axes():
    selector = InterventionSelector(
        progress_start=0.1,
        progress_stop=0.4,
        sigma_min=0.5,
        sigma_max=0.9,
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({4}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        spatial_bands=frozenset({SpatialFrequencyBand.HIGH}),
        temporal_bands=frozenset({TemporalFrequencyBand.FAST}),
        module_kinds=frozenset({ModuleKind.PRE_O_HEADS}),
    )
    assert selector.matches(_context(), ModuleKind.PRE_O_HEADS)
    assert not selector.matches(_context(sigma=0.2), ModuleKind.PRE_O_HEADS)
    assert not selector.matches(_context(), ModuleKind.MLP)


_TEST_SIGMAS = tuple(1.0 - index / 50.0 for index in range(51))
_TEST_TIMESTEPS = tuple(sigma * 1_000.0 for sigma in _TEST_SIGMAS[:-1])
_TEST_SETTINGS = GenerationSettings(
    **VF001_FROZEN_SETTINGS,
    timesteps_sha256=scheduler_sequence_sha256(_TEST_TIMESTEPS),
    sigmas_sha256=scheduler_sequence_sha256(_TEST_SIGMAS),
    device_class="cpu-causal-test",
    dependency_lock_sha256="1" * 64,
)
_TEST_TRAJECTORY = seal_scheduler_trajectory(
    _TEST_SETTINGS, timesteps=_TEST_TIMESTEPS, sigmas=_TEST_SIGMAS
)
_TARGET_SITE = HookSite("site", Stage.SINGLE_STREAM, 4, ModuleKind.BLOCK)
_CONTROL_SITE = HookSite("site-control", Stage.SINGLE_STREAM, 4, ModuleKind.BLOCK)


def _case(group: int, replicate: int, *, partition: str = "development") -> GenerationCase:
    return GenerationCase(
        case_id=f"{partition}-case-{group}-{replicate}",
        prompt_id=f"{partition}-prompt-{group}",
        prompt_group_id=f"{partition}-group-{group}",
        prompt_sha256=f"{group + 2:x}" * 64,
        settings_sha256=_TEST_SETTINGS.digest,
        seed=group * 2 + replicate,
        replicate_index=replicate,
        partition=partition,
        initial_latent_sha256=f"{group + 10:x}"[0] * 64,
    )


def _exact_selector() -> InterventionSelector:
    return InterventionSelector(
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({4}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        spatial_bands=frozenset({SpatialFrequencyBand.ALL}),
        temporal_bands=frozenset({TemporalFrequencyBand.ALL}),
        module_kinds=frozenset({ModuleKind.BLOCK}),
    )


def _plan(kind: InterventionKind) -> InterventionPlan:
    return InterventionPlan(
        "site",
        _exact_selector(),
        kind,
        InterventionUnit.MODULE,
        17,
        matched_control_site_name=(
            "site-control" if kind is InterventionKind.MATCHED_RANDOM else None
        ),
    )


def _fixture(*, steps=(10, 40), oscillator=False):
    cases = tuple(_case(group, replicate) for group in range(2) for replicate in range(2))
    specs = []
    for case in cases:
        for step_index in steps:
            context = DenoisingContext.from_trajectory(
                _TEST_TRAJECTORY,
                case_id=case.case_id,
                step_index=step_index,
                branch=ConditioningBranch.CONDITIONAL,
            )
            for kind in InterventionKind:
                specs.append(
                    preregister_causal_execution(
                        case=case,
                        context=context,
                        site=(
                            _CONTROL_SITE
                            if kind is InterventionKind.MATCHED_RANDOM
                            else _TARGET_SITE
                        ),
                        plan=_plan(kind),
                        partition_sha256="2" * 64,
                    )
                )
    grid = preregister_causal_grid(specs)
    damages = (
        {
            InterventionKind.ZERO: 0.08,
            InterventionKind.MEAN_REPLACE: 0.08,
            InterventionKind.PHASE_SCRAMBLE: 0.30,
            InterventionKind.AMPLITUDE_CONTROL: 0.02,
            InterventionKind.MATCHED_RANDOM: 0.08,
        }
        if oscillator
        else {
            InterventionKind.ZERO: 0.0,
            InterventionKind.MEAN_REPLACE: 0.0,
            InterventionKind.PHASE_SCRAMBLE: 0.20,
            InterventionKind.AMPLITUDE_CONTROL: 0.01,
            InterventionKind.MATCHED_RANDOM: 0.01,
        }
    )
    outcomes = []
    for cell in grid.cells:
        for kind in InterventionKind:
            local_pairs = []
            decoded_pairs = {metric: [] for metric in ("identity", "motion", "prompt_detail", "temporal_coherence")}
            for spec in grid.expected_specs(cell, kind):
                damage = damages[kind]
                baseline_velocity = np.ones(4, dtype=np.float64)
                scale = 2.0 * damage * (
                    np.linalg.norm(baseline_velocity) + 1e-8
                ) / np.linalg.norm(baseline_velocity)
                local_pairs.append(
                    record_local_causal_pair(
                        spec,
                        grid,
                        baseline_velocity=baseline_velocity,
                        arm_velocity=baseline_velocity * (1.0 + scale),
                        baseline_next_latent=np.ones(4, dtype=np.float64),
                        arm_next_latent=np.ones(4, dtype=np.float64),
                        measurement_contract_sha256="3" * 64,
                    )
                )
                for metric in decoded_pairs:
                    decoded_pairs[metric].append(
                        record_decoded_causal_pair(
                            spec,
                            grid,
                            damage_metric=metric,
                            baseline_decoded_output=np.ones((2, 2), dtype=np.uint8),
                            arm_decoded_output=np.zeros((2, 2), dtype=np.uint8),
                            baseline_score=0.9,
                            arm_score=0.9 - damage,
                            measurement_contract_sha256="4" * 64,
                        )
                    )
            outcomes.append(aggregate_causal_outcome(local_pairs, expected_grid=grid))
            outcomes.extend(
                aggregate_causal_outcome(pairs, expected_grid=grid)
                for pairs in decoded_pairs.values()
            )
    return grid, tuple(outcomes)


def test_causal_role_requires_typed_complete_preregistered_grid():
    grid, complete = _fixture()
    first_cell = grid.cells[0]
    only_one_cell = tuple(row for row in complete if row.cell == first_cell)
    assert classify_causal_role(
        only_one_cell,
        expected_grid=grid,
        dead_noninferiority_margin=0.02,
        oscillator_excess_margin=0.1,
    ) is CausalRole.UNRESOLVED
    assert classify_causal_role(complete, expected_grid=grid) is CausalRole.DEAD
    decision = decide_causal_role(reversed(complete), expected_grid=grid)
    assert decision.role is CausalRole.DEAD
    assert decision.site_ids == ("site",)
    assert decision.settings_sha256 == _TEST_SETTINGS.digest
    assert decision.scheduler_trajectory_sha256 == _TEST_TRAJECTORY.receipt_sha256
    assert decision.partition == "development"
    assert decision.expected_grid_sha256 == causal_grid_sha256(grid)
    assert len(decision.outcomes_sha256) == len(decision.receipt_sha256) == 64
    with pytest.raises(TypeError, match="decide_causal_role"):
        CausalRoleDecision()
    with pytest.raises(TypeError, match="aggregate_causal_outcome"):
        CausalOutcome()
    assert classify_causal_role(complete[:-1], expected_grid=grid) is CausalRole.UNRESOLVED


def test_grid_rejects_missing_arm_and_frequency_labels_without_fft_execution():
    grid, _outcomes = _fixture(steps=(10,))
    with pytest.raises(ValueError, match="all five intervention arms"):
        preregister_causal_grid(
            spec for spec in grid.specs if spec.plan.kind is not InterventionKind.MEAN_REPLACE
        )

    case = _case(0, 0)
    frequency_context = DenoisingContext.from_trajectory(
        _TEST_TRAJECTORY,
        case_id=case.case_id,
        step_index=10,
        branch=ConditioningBranch.CONDITIONAL,
        spatial_band=SpatialFrequencyBand.HIGH,
        temporal_band=TemporalFrequencyBand.FAST,
    )
    broad_label_plan = InterventionPlan(
        "site",
        InterventionSelector(
            stages=frozenset({Stage.SINGLE_STREAM}),
            layers=frozenset({4}),
            branches=frozenset({ConditioningBranch.CONDITIONAL}),
            spatial_bands=frozenset({SpatialFrequencyBand.HIGH}),
            temporal_bands=frozenset({TemporalFrequencyBand.FAST}),
            module_kinds=frozenset({ModuleKind.BLOCK}),
        ),
        InterventionKind.ZERO,
        InterventionUnit.MODULE,
        17,
    )
    with pytest.raises(ValueError, match="frequency bridge"):
        preregister_causal_execution(
            case=case,
            context=frequency_context,
            site=_TARGET_SITE,
            plan=broad_label_plan,
            partition_sha256="2" * 64,
        )


def test_causal_pair_bytes_compute_damage_and_tampering_fails_closed():
    grid, outcomes = _fixture(steps=(10,))
    local = next(
        row
        for row in outcomes
        if row.kind is InterventionKind.PHASE_SCRAMBLE
        and row.measurement_scope == "local_step"
    )
    assert local.damage_mean == pytest.approx(0.20)
    assert local.samples == 4 and local.independent_prompt_groups == 2
    assert all(len(pair.baseline_output_sha256) == 64 for pair in local.pair_evidence)
    pair = local.pair_evidence[0]
    object.__setattr__(pair, "damage", 0.0)
    with pytest.raises(ValueError, match="artifact receipt crossed"):
        pair.assert_integrity()


def test_oscillator_role_still_requires_phase_over_amplitude_in_both_scopes():
    grid, outcomes = _fixture(steps=(10,), oscillator=True)
    assert classify_causal_role(outcomes, expected_grid=grid) is CausalRole.OSCILLATOR


def test_causal_role_replays_copied_outcomes_and_grid_before_authorizing():
    grid, outcomes = _fixture(steps=(10,), oscillator=True)
    tampered_outcomes = []
    for outcome in outcomes:
        copied = copy.copy(outcome)
        if copied.kind in {InterventionKind.ZERO, InterventionKind.MEAN_REPLACE}:
            object.__setattr__(copied, "damage_ci_high", 0.0)
        tampered_outcomes.append(copied)

    with pytest.raises(ValueError, match="statistics crossed typed pair evidence"):
        decide_causal_role(tampered_outcomes, expected_grid=grid)

    tampered_grid = copy.copy(grid)
    object.__setattr__(tampered_grid, "artifact_sha256", "f" * 64)
    with pytest.raises(ValueError, match="causal-grid artifact receipt crossed"):
        classify_causal_role(outcomes, expected_grid=tampered_grid)
