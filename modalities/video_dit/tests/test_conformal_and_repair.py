import copy
import hashlib
import inspect

import numpy as np
import pytest

from video_compression.anatomy import (
    H1FeatureVector,
    build_h1_observation,
    fit_h1_scoring_evidence,
    h1_observations_sha256,
)
from video_compression.adapters.base import HookSite
from video_compression.cases import GenerationCase
from video_compression.conformal import (
    H3CalibrationACaseEvidence,
    H3CalibrationEvidence,
    H3CalibrationBCaseEvidence,
    H3CalibrationBComparatorEvidence,
    H3DevelopmentPredictionEvidence,
    H3_SCORE_SCHEMA,
    authorized_prefix_budget,
    build_h3_calibration_b_comparator_evidence,
    build_h3_development_prediction_evidence,
    decide_h3_authorization,
    fit_h3_calibration_evidence,
    fit_global_threshold_bound,
    fit_global_threshold_comparator,
    fit_rankwise_authorization,
    global_threshold_prefix_budget,
    record_h3_calibration_a_case_evidence,
    record_h3_calibration_b_case_evidence,
    validate_h3_rankwise_advantage,
    validate_calibration_b_coverage,
)
from video_compression.contracts import (
    DIFFUSERS_VF001_REVISION,
    MOTIF_GUIDER_CONFIG_SHA256,
    MOTIF_SCHEDULER_CONFIG_SHA256,
    MOTIF_TEXT_ENCODER_WEIGHT_SHA256,
    MOTIF_TOKENIZER_SHA256,
    MOTIF_TRANSFORMER_WEIGHT_SHA256,
    MOTIF_VAE_WEIGHT_SHA256,
    MOTIF_VIDEO_2B_REVISION,
    VF001_NEGATIVE_PROMPT_SHA256,
    ConditioningBranch,
    GenerationSettings,
    ModuleKind,
    SpatialFrequencyBand,
    Stage,
    TemporalFrequencyBand,
)
from video_compression.custody import canonical_json_bytes, canonical_sha256
from video_compression.hooks import (
    DenoisingContext,
    scheduler_sequence_sha256 as hook_scheduler_sequence_sha256,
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
def _generation_settings():
    timesteps = tuple(float(value) for value in range(49, -1, -1))
    sigmas = tuple(float(value) / 50.0 for value in range(50, -1, -1))
    digest = "a" * 64
    return GenerationSettings(
        model_id="Motif-Technologies/Motif-Video-2B",
        model_revision=MOTIF_VIDEO_2B_REVISION,
        implementation_revision=DIFFUSERS_VF001_REVISION,
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        scheduler_config_sha256=MOTIF_SCHEDULER_CONFIG_SHA256,
        guider_class="AdaptiveProjectedGuidance",
        guider_config_sha256=MOTIF_GUIDER_CONFIG_SHA256,
        transformer_weight_sha256=MOTIF_TRANSFORMER_WEIGHT_SHA256,
        text_encoder_weight_sha256=MOTIF_TEXT_ENCODER_WEIGHT_SHA256,
        vae_weight_sha256=MOTIF_VAE_WEIGHT_SHA256,
        tokenizer_sha256=MOTIF_TOKENIZER_SHA256,
        timesteps_sha256=hook_scheduler_sequence_sha256(timesteps),
        sigmas_sha256=hook_scheduler_sequence_sha256(sigmas),
        steps=50,
        height=736,
        width=1280,
        frames=121,
        fps=24,
        dtype="bfloat16",
        attention_backend=(
            "diffusers_native_torch_sdpa_efficient_attention_only_"
            "no_auto_no_fallback_candidate"
        ),
        compile_mode="disabled",
        offload_mode="disabled",
        device_class="sealed-device",
        batch_size=1,
        max_sequence_length=512,
        guidance_scale=8.0,
        output_type="decoded_frames_in_memory",
        negative_prompt_sha256=VF001_NEGATIVE_PROMPT_SHA256,
        dependency_lock_sha256=digest,
        deterministic_algorithms=True,
        allow_tf32=False,
        cudnn_benchmark=False,
        cublas_workspace_config=":4096:8",
        warmup_runs=1,
        timed_repeats=1,
        timeout_seconds=7200,
        arm_order_seed=890736,
    )


def _h1_feature(signal: float, *, risky: bool) -> H1FeatureVector:
    return H1FeatureVector(
        log_rms=0.0,
        output_energy=1.0,
        vector_coherence=0.50 + 0.05 * risky,
        lohe_matrix_order=0.45 + 0.05 * risky,
        direction_autocorrelation=signal,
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


def _h3_development_evidence(*, generation_settings: GenerationSettings):
    timesteps = tuple(float(value) for value in range(49, -1, -1))
    sigmas = tuple(float(value) / 50.0 for value in range(50, -1, -1))
    trajectory = seal_scheduler_trajectory(
        generation_settings,
        timesteps=timesteps,
        sigmas=sigmas,
    )
    partition_sha256 = "8" * 64
    proposals = (
        ("proposal-safe", False, 0.004),
        ("proposal-next", True, 0.008),
    )
    cases = tuple(
        GenerationCase(
            case_id=f"dev-{group}-{replicate}",
            prompt_id=f"dev-prompt-{group}",
            prompt_group_id=f"dev-group-{group}",
            prompt_sha256=hashlib.sha256(f"dev-prompt-{group}".encode()).hexdigest(),
            settings_sha256=generation_settings.digest,
            seed=group * 2 + replicate,
            replicate_index=replicate,
            partition="development",
            initial_latent_sha256=hashlib.sha256(
                f"dev-latent-{group}-{replicate}".encode()
            ).hexdigest(),
        )
        for group in range(8)
        for replicate in (0, 1)
    )
    selector = InterventionSelector(
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({4}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        spatial_bands=frozenset({SpatialFrequencyBand.ALL}),
        temporal_bands=frozenset({TemporalFrequencyBand.ALL}),
        module_kinds=frozenset({ModuleKind.TOKEN}),
    )
    specs = []
    spec_by_address = {}
    for proposal, _risky, _base_damage in proposals:
        site = HookSite(proposal, Stage.SINGLE_STREAM, 4, ModuleKind.TOKEN)
        for case in cases:
            context = DenoisingContext.from_trajectory(
                trajectory,
                case_id=case.case_id,
                step_index=20,
                branch=ConditioningBranch.CONDITIONAL,
            )
            for kind in InterventionKind:
                plan = InterventionPlan(
                    target_site_name=proposal,
                    selector=selector,
                    kind=kind,
                    unit=InterventionUnit.TOKEN,
                    seed=890_740,
                    token_indices=(0,),
                )
                spec = preregister_causal_execution(
                    case=case,
                    context=context,
                    site=site,
                    plan=plan,
                    partition_sha256=partition_sha256,
                )
                specs.append(spec)
                spec_by_address[(proposal, case.case_id, kind)] = spec
    grid = preregister_causal_grid(specs)

    rows = []
    for group in range(8):
        for proposal, risky, base_damage in proposals:
            pairs = []
            damage = base_damage + group / 100_000
            for replicate in (0, 1):
                paired_damage = damage + (-0.0001 if replicate == 0 else 0.0001)
                baseline = np.ones((2,), dtype=np.float64)
                arm = baseline * (1.0 + paired_damage)
                case_id = f"dev-{group}-{replicate}"
                pairs.append(
                    record_local_causal_pair(
                        spec_by_address[(proposal, case_id, InterventionKind.ZERO)],
                        grid,
                        baseline_velocity=baseline,
                        arm_velocity=arm,
                        baseline_next_latent=baseline,
                        arm_next_latent=arm,
                        measurement_contract_sha256="5" * 64,
                    )
                )
            rows.append(
                build_h1_observation(
                    observation_id=f"dev-{group}-{proposal}",
                    proposal_id=proposal,
                    compute_class="attention_head",
                    features=_h1_feature(damage, risky=risky),
                    causal_pair_evidence=pairs,
                )
            )
    observations = tuple(rows)
    observations_sha256 = h1_observations_sha256(observations)
    scoring = fit_h1_scoring_evidence(
        observations,
        settings_sha256=generation_settings.digest,
        development_partition_sha256=partition_sha256,
        development_observations_sha256=observations_sha256,
    )
    evidence = build_h3_development_prediction_evidence(
        scoring,
        observations,
        scoring_evidence_sha256=scoring.receipt_sha256,
        development_observations_sha256=observations_sha256,
    )
    return evidence, scoring, observations


H3_EVALUATOR_SHA256 = "e" * 64
H3_RUBRIC_SHA256 = "f" * 64
H3_CALIBRATION_A_PARTITION_SHA256 = "a" * 64
H3_CALIBRATION_B_PARTITION_SHA256 = "b" * 64


def _h3_score_bytes(output: bytes, damage: float) -> bytes:
    return canonical_json_bytes(
        {
            "evaluator_contract_sha256": H3_EVALUATOR_SHA256,
            "output_sha256": hashlib.sha256(output).hexdigest(),
            "rubric_sha256": H3_RUBRIC_SHA256,
            "schema_version": H3_SCORE_SCHEMA,
            "scores": {
                metric: 0.9 - damage
                for metric in (
                    "identity",
                    "motion",
                    "prompt_detail",
                    "temporal_coherence",
                )
            },
        }
    )


def _h3_baseline_score_bytes(output: bytes) -> bytes:
    return _h3_score_bytes(output, 0.0)


def _h3_calibration_bundle(
    development: H3DevelopmentPredictionEvidence,
):
    methods = {
        rank: hashlib.sha256(f"prefix-method-{rank}".encode()).hexdigest()
        for rank in development.rank_ids
    }
    calibration_a_rows = []
    for rank, _proposal, prediction_rows in development.rank_predictions:
        predicted = max(value for _group, value in prediction_rows)
        # The high second-rank residual makes the rankwise law admit depth two
        # while the repeated global bound admits only depth one.
        residual = 0.001 if rank == 1 else 0.045
        observed_damage = predicted + residual
        for group in range(9):
            for replicate in (0, 1):
                case = GenerationCase(
                    case_id=f"cal-a-{group}-{replicate}",
                    prompt_id=f"cal-a-prompt-{group}",
                    prompt_group_id=f"cal-a-group-{group}",
                    prompt_sha256=hashlib.sha256(f"cal-a-prompt-{group}".encode()).hexdigest(),
                    settings_sha256=development.settings_sha256,
                    seed=10_000 + group * 2 + replicate,
                    replicate_index=replicate,
                    partition="calibration_a",
                    initial_latent_sha256=hashlib.sha256(
                        f"cal-a-latent-{group}-{replicate}".encode()
                    ).hexdigest(),
                )
                baseline_output = f"cal-a-baseline-{group}-{replicate}".encode()
                candidate_output = (
                    f"cal-a-candidate-{rank}-{group}-{replicate}"
                ).encode()
                calibration_a_rows.append(
                    record_h3_calibration_a_case_evidence(
                        case,
                        development,
                        rank=rank,
                        candidate_method_sha256=methods[rank],
                        scheduler_trajectory_sha256=(
                            development.scheduler_trajectory_sha256
                        ),
                        calibration_a_partition_sha256=(
                            H3_CALIBRATION_A_PARTITION_SHA256
                        ),
                        baseline_decoded_output_bytes=baseline_output,
                        candidate_decoded_output_bytes=candidate_output,
                        baseline_score_bytes=_h3_baseline_score_bytes(baseline_output),
                        candidate_score_bytes=_h3_score_bytes(
                            candidate_output, observed_damage
                        ),
                    )
                )
    calibration = fit_h3_calibration_evidence(
        calibration_a_rows,
        development_prediction_evidence=development,
        alpha=0.1,
    )
    predictions = development.predicted_damage_by_rank
    rankwise_budget = authorized_prefix_budget(
        predictions, calibration.rankwise_authorization
    )
    global_budget = global_threshold_prefix_budget(
        predictions,
        global_upper_bound=calibration.global_comparator.upper_bound,
    )
    assert (rankwise_budget, global_budget) == (2, 1)
    calibration_b_rows = []
    for group in range(8):
        for replicate in (0, 1):
            case = GenerationCase(
                case_id=f"cal-b-{group}-{replicate}",
                prompt_id=f"cal-b-prompt-{group}",
                prompt_group_id=f"cal-b-group-{group}",
                prompt_sha256=hashlib.sha256(f"cal-b-prompt-{group}".encode()).hexdigest(),
                settings_sha256=development.settings_sha256,
                seed=20_000 + group * 2 + replicate,
                replicate_index=replicate,
                partition="calibration_b",
                initial_latent_sha256=hashlib.sha256(
                    f"cal-b-latent-{group}-{replicate}".encode()
                ).hexdigest(),
            )
            baseline_output = f"cal-b-baseline-{group}-{replicate}".encode()
            rankwise_output = f"cal-b-rankwise-{group}-{replicate}".encode()
            global_output = f"cal-b-global-{group}-{replicate}".encode()
            calibration_b_rows.append(
                record_h3_calibration_b_case_evidence(
                    case,
                    development,
                    rankwise_method_sha256=methods[rankwise_budget],
                    global_method_sha256=methods[global_budget],
                    rankwise_budget=rankwise_budget,
                    global_budget=global_budget,
                    scheduler_trajectory_sha256=(
                        development.scheduler_trajectory_sha256
                    ),
                    calibration_b_partition_sha256=(
                        H3_CALIBRATION_B_PARTITION_SHA256
                    ),
                    baseline_decoded_output_bytes=baseline_output,
                    rankwise_decoded_output_bytes=rankwise_output,
                    global_decoded_output_bytes=global_output,
                    baseline_score_bytes=_h3_baseline_score_bytes(baseline_output),
                    rankwise_score_bytes=_h3_score_bytes(rankwise_output, 0.02),
                    global_score_bytes=_h3_score_bytes(global_output, 0.03),
                )
            )
    calibration_b = build_h3_calibration_b_comparator_evidence(
        calibration_b_rows,
        development_prediction_evidence=development,
    )
    return calibration, calibration_b, tuple(calibration_a_rows), tuple(calibration_b_rows)


def test_rankwise_conformal_is_finite_sample_and_ties_reject():
    residuals = {
        1: {f"group-{index}": index / 1000 for index in range(9)},
        2: {f"group-{index}": index / 2000 for index in range(9)},
    }
    authorization = fit_rankwise_authorization(
        residuals,
        alpha=0.1,
        calibration_partition_id="calibration_a",
        calibration_partition_sha256="a" * 64,
    )
    predictions = {
        1: {f"dev-{index}": 0.0 for index in range(8)},
        2: {f"dev-{index}": 0.0 for index in range(8)},
    }
    assert authorization.rank_upper_bounds == pytest.approx((0.008, 0.004))
    assert len(authorization.receipt_sha256) == 64
    assert authorized_prefix_budget(predictions, authorization) == 2
    # Equality with the global damage wall is not evidence in favor of surgery.
    assert authorized_prefix_budget(
        {1: {f"dev-{index}": 0.092 for index in range(8)}}, authorization
    ) == 0
    assert validate_calibration_b_coverage(
        {f"group-{index}": 0.05 for index in range(8)},
        authorized_budget=2,
        authorization=authorization,
        calibration_b_partition_sha256="b" * 64,
    ) == 1.0
    with pytest.raises(ValueError, match="seven-of-eight"):
        validate_calibration_b_coverage(
            {f"group-{index}": 0.2 if index > 5 else 0.05 for index in range(8)},
            authorized_budget=2,
            authorization=authorization,
            calibration_b_partition_sha256="b" * 64,
        )
    with pytest.raises(ValueError, match="finite"):
        fit_rankwise_authorization(
            {1: {f"group-{index}": float("nan") for index in range(9)}},
            alpha=0.1,
            calibration_partition_id="calibration_a",
            calibration_partition_sha256="a" * 64,
        )
    global_bound = fit_global_threshold_bound(
        residuals, calibration_partition_sha256="a" * 64
    )
    global_comparator = fit_global_threshold_comparator(
        residuals, calibration_partition_sha256="a" * 64
    )
    generation_settings = _generation_settings()
    development_evidence, scoring, development_rows = _h3_development_evidence(
        generation_settings=generation_settings
    )
    assert global_threshold_prefix_budget(predictions, global_upper_bound=global_bound) >= 1
    lower = validate_h3_rankwise_advantage(
        {f"group-{index}": 0.02 for index in range(8)},
        {f"group-{index}": 0.04 for index in range(8)},
        rankwise_budget=2,
        global_budget=2,
    )
    assert lower > 0
    (
        calibration_evidence,
        calibration_b_evidence,
        calibration_a_rows,
        calibration_b_rows,
    ) = _h3_calibration_bundle(development_evidence)
    assert len(calibration_a_rows) == 36
    assert len(calibration_evidence.case_digests) == 18
    assert len(calibration_b_rows) == 16
    assert len(calibration_b_evidence.case_digests) == 16
    assert calibration_evidence.evaluator_contract_sha256 == H3_EVALUATOR_SHA256
    assert calibration_b_evidence.rubric_sha256 == H3_RUBRIC_SHA256
    h3 = decide_h3_authorization(
        development_prediction_evidence=development_evidence,
        calibration_evidence=calibration_evidence,
        calibration_b_evidence=calibration_b_evidence,
    )
    assert h3.passed and len(h3.receipt_sha256) == 64
    assert (h3.rankwise_budget, h3.global_budget) == (2, 1)
    assert h3.proposal_order == scoring.proposal_order
    assert h3.h1_scoring_evidence_sha256 == scoring.receipt_sha256
    assert h3.predicted_damage_sha256 == development_evidence.prediction_bank_sha256
    assert h3.calibration_b_case_digests == calibration_b_evidence.case_digests
    assert h3.evaluator_contract_sha256 == H3_EVALUATOR_SHA256
    assert h3.candidate_method_sha256 == dict(
        calibration_evidence.prefix_method_sha256_by_rank
    )[2]
    first_calibration_a = calibration_a_rows[0]
    with pytest.raises(ValueError, match="crossed its decoded output bytes"):
        record_h3_calibration_a_case_evidence(
            first_calibration_a.case,
            development_evidence,
            rank=first_calibration_a.rank,
            candidate_method_sha256=first_calibration_a.candidate_method_sha256,
            scheduler_trajectory_sha256=(
                first_calibration_a.scheduler_trajectory_sha256
            ),
            calibration_a_partition_sha256=(
                first_calibration_a.calibration_a_partition_sha256
            ),
            baseline_decoded_output_bytes=(
                first_calibration_a.baseline_decoded_output_bytes
            ),
            candidate_decoded_output_bytes=(
                first_calibration_a.candidate_decoded_output_bytes + b"-foreign"
            ),
            baseline_score_bytes=first_calibration_a.baseline_score_bytes,
            candidate_score_bytes=first_calibration_a.candidate_score_bytes,
        )
    foreign_method_rows = tuple(
        record_h3_calibration_b_case_evidence(
            row.case,
            development_evidence,
            rankwise_method_sha256="9" * 64,
            global_method_sha256=row.global_method_sha256,
            rankwise_budget=row.rankwise_budget,
            global_budget=row.global_budget,
            scheduler_trajectory_sha256=row.scheduler_trajectory_sha256,
            calibration_b_partition_sha256=row.calibration_b_partition_sha256,
            baseline_decoded_output_bytes=row.baseline_decoded_output_bytes,
            rankwise_decoded_output_bytes=row.rankwise_decoded_output_bytes,
            global_decoded_output_bytes=row.global_decoded_output_bytes,
            baseline_score_bytes=row.baseline_score_bytes,
            rankwise_score_bytes=row.rankwise_score_bytes,
            global_score_bytes=row.global_score_bytes,
        )
        for row in calibration_b_rows
    )
    foreign_method_b = build_h3_calibration_b_comparator_evidence(
        foreign_method_rows,
        development_prediction_evidence=development_evidence,
    )
    with pytest.raises(ValueError, match="foreign prefix methods"):
        decide_h3_authorization(
            development_prediction_evidence=development_evidence,
            calibration_evidence=calibration_evidence,
            calibration_b_evidence=foreign_method_b,
        )
    assert "predicted_damage_by_rank" not in inspect.signature(
        decide_h3_authorization
    ).parameters
    assert "rankwise_damage_by_group" not in inspect.signature(
        decide_h3_authorization
    ).parameters
    assert "global_damage_by_group" not in inspect.signature(
        decide_h3_authorization
    ).parameters
    assert "residuals_by_rank" not in inspect.signature(
        fit_h3_calibration_evidence
    ).parameters
    assert "rankwise_damage_by_group" not in inspect.signature(
        build_h3_calibration_b_comparator_evidence
    ).parameters
    copied_h3 = copy.copy(h3)
    object.__setattr__(
        copied_h3,
        "global_budget",
        0 if h3.global_budget != 0 else 1,
    )
    with pytest.raises(ValueError, match="recomputed budget or advantage"):
        _ = copied_h3.receipt_sha256
    with pytest.raises(ValueError, match="development observations crossed"):
        build_h3_development_prediction_evidence(
            scoring,
            development_rows,
            scoring_evidence_sha256=scoring.receipt_sha256,
            development_observations_sha256="f" * 64,
        )
    with pytest.raises((TypeError, ValueError), match="Calibration-A"):
        fit_h3_calibration_evidence(
            residuals,
            development_prediction_evidence=development_evidence,
            alpha=0.1,
        )
    with pytest.raises((TypeError, ValueError), match="Calibration-B"):
        build_h3_calibration_b_comparator_evidence(
            {f"group-{index}": 0.02 for index in range(8)},
            development_prediction_evidence=development_evidence,
        )
    with pytest.raises(TypeError):
        H3DevelopmentPredictionEvidence()
    with pytest.raises(TypeError):
        H3CalibrationACaseEvidence()
    with pytest.raises(TypeError):
        H3CalibrationEvidence()
    with pytest.raises(TypeError):
        H3CalibrationBCaseEvidence()
    with pytest.raises(TypeError):
        H3CalibrationBComparatorEvidence()
    forged_calibration_a_case = copy.copy(calibration_a_rows[0])
    object.__setattr__(
        forged_calibration_a_case,
        "residual",
        forged_calibration_a_case.residual + 0.01,
    )
    with pytest.raises(ValueError, match="residual crossed"):
        fit_h3_calibration_evidence(
            (forged_calibration_a_case, *calibration_a_rows[1:]),
            development_prediction_evidence=development_evidence,
            alpha=0.1,
        )
    with pytest.raises(ValueError, match="exactly 8x2"):
        build_h3_calibration_b_comparator_evidence(
            calibration_b_rows[:-1],
            development_prediction_evidence=development_evidence,
        )
    forged_calibration_b = object.__new__(H3CalibrationBComparatorEvidence)
    for name in calibration_b_evidence.__dataclass_fields__:
        object.__setattr__(
            forged_calibration_b,
            name,
            getattr(calibration_b_evidence, name),
        )
    object.__setattr__(
        forged_calibration_b,
        "rankwise_damage",
        (
            (calibration_b_evidence.rankwise_damage[0][0], 0.09),
            *calibration_b_evidence.rankwise_damage[1:],
        ),
    )
    with pytest.raises(ValueError, match="rankwise_damage crossed"):
        decide_h3_authorization(
            development_prediction_evidence=development_evidence,
            calibration_evidence=calibration_evidence,
            calibration_b_evidence=forged_calibration_b,
        )
    with pytest.raises(ValueError, match="nonzero rankwise prefix"):
        validate_h3_rankwise_advantage(
            {f"group-{index}": 0.02 for index in range(8)},
            {f"group-{index}": 0.04 for index in range(8)},
            rankwise_budget=9,
            global_budget=2,
        )
    with pytest.raises(ValueError, match="underpowered"):
        fit_rankwise_authorization(
            {1: {f"group-{index}": 0.1 for index in range(8)}},
            alpha=0.1,
            calibration_partition_id="calibration_a",
            calibration_partition_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="calibration_a"):
        fit_rankwise_authorization(
            {1: {f"group-{index}": 0.1 for index in range(9)}},
            alpha=0.1,
            calibration_partition_id="heldout",
            calibration_partition_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="non-negative"):
        fit_rankwise_authorization(
            {1: {f"group-{index}": -0.1 for index in range(9)}},
            alpha=0.1,
            calibration_partition_id="calibration_a",
            calibration_partition_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="same independent prompt groups"):
        fit_rankwise_authorization(
            {
                1: {f"group-{index}": 0.1 for index in range(9)},
                2: {f"other-{index}": 0.1 for index in range(9)},
            },
            alpha=0.1,
            calibration_partition_id="calibration_a",
            calibration_partition_sha256="a" * 64,
        )
