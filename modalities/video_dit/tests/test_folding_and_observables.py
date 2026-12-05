import copy
import hashlib

import numpy as np
import pytest

from video_compression.cases import GenerationCase
from video_compression.custody import canonical_json_bytes
from video_compression.folding import (
    CompactExecutionTrace,
    FoldComparatorDecision,
    FoldComparisonCaseEvidence,
    FoldComparisonWorkReceipt,
    FoldGroup,
    FoldMap,
    H2_CANDIDATE_ARM,
    H2_EXACT_WORK_SCHEMA,
    H2_MATCHED_RANDOM_ARM,
    H2_MOTIF_HIDDEN_WIDTH,
    H2_SCORE_SCHEMA,
    H2_WORK_FORMULA_VERSION,
    TokenGrid,
    authorize_physical_fold,
    decide_fold_comparator,
    fit_similarity_pair_fold,
    fold_method_sha256,
    folded_attention,
    record_compact_execution,
    record_fold_comparison_case,
    record_fold_comparison_work,
    spatial_stride_fold,
    temporal_stride_fold,
)
from video_compression.observables import (
    clr_damage,
    coupling_fiedler_sensitivity,
    cross_layer_coupling,
    direction_autocorrelation,
    lohe_matrix_order,
    spectral_participation,
    spatiotemporal_frequency_energy,
    vector_coherence,
)
from video_compression.token_layout import MOTIF_720P_LAYOUT
from typed_evidence_fixtures import (
    CALIBRATION_B_PARTITION_SHA256,
    SECOND_SITE_ID,
    TYPED_SETTINGS,
    TYPED_TRAJECTORY,
    dead_causal_role,
    passing_h1_bundle,
)


def _compact_trace_bytes(
    fold_map: FoldMap,
    implementation_source_bytes: bytes,
    *,
    settings_sha256: str,
    scheduler_trajectory_sha256: str = TYPED_TRAJECTORY.receipt_sha256,
    partition_sha256: str = CALIBRATION_B_PARTITION_SHA256,
    execution_kind: str = "restrict_run_prolong",
    executed_token_count: int | None = None,
    candidate_method_sha256: str | None = None,
    causal_role=None,
    event_overrides: dict[str, object] | None = None,
    drop_last_event: bool = False,
) -> bytes:
    method_sha256 = fold_method_sha256(fold_map, implementation_source_bytes)
    role = causal_role or dead_causal_role()
    addressed = {}
    for spec in role.causal_grid.specs:
        addressed[(spec.case.digest, spec.cell.receipt_sha256)] = (
            spec.case,
            spec.cell,
        )
    events = []
    for index, ((case_digest, cell_sha256), (case, cell)) in enumerate(
        sorted(addressed.items())
    ):
        event = {
            "case_digest": case_digest,
            "case_id": case.case_id,
            "causal_cell_sha256": cell_sha256,
            "event_id": f"{case.case_id}:{cell_sha256}:compact",
            "executed_shape": [
                1,
                executed_token_count or fold_map.target_size,
                8,
            ],
            "executed_tensor_sha256": hashlib.sha256(
                f"executed compact tensor {index}".encode()
            ).hexdigest(),
            "execution_kind": execution_kind,
            "input_shape": [1, fold_map.source_size, 8],
            "input_tensor_sha256": hashlib.sha256(
                f"input dense tensor {index}".encode()
            ).hexdigest(),
            "module_name": cell.site_id,
            "step_index": cell.step_index,
            "token_axis": 1,
        }
        events.append(event)
    if event_overrides:
        events[0].update(event_overrides)
    if drop_last_event:
        events.pop()
    return canonical_json_bytes(
        {
            "candidate_method_sha256": candidate_method_sha256 or method_sha256,
            "events": events,
            "fold_map_sha256": fold_map.receipt_sha256,
            "implementation_source_sha256": hashlib.sha256(
                implementation_source_bytes
            ).hexdigest(),
            "partition": "calibration_b",
            "partition_sha256": partition_sha256,
            "scheduler_trajectory_sha256": scheduler_trajectory_sha256,
            "schema_version": "video-compression-compact-execution/v2",
            "settings_sha256": settings_sha256,
        }
    )


def _score_bytes(output: bytes, score: float) -> bytes:
    return canonical_json_bytes(
        {
            "evaluator_contract_sha256": "4" * 64,
            "output_sha256": hashlib.sha256(output).hexdigest(),
            "rubric_sha256": "5" * 64,
            "schema_version": H2_SCORE_SCHEMA,
            "scores": {
                "identity": score,
                "motion": score,
                "prompt_detail": score,
                "temporal_coherence": score,
            },
        }
    )


def _work_bytes(
    case,
    fold_map: FoldMap,
    *,
    arm: str,
    implementation_source_bytes: bytes,
    decoded_output_bytes: bytes,
    evaluated_modules: tuple[str, ...],
    evaluated_steps: tuple[int, ...],
    declared_work_units: int | None = None,
    hidden_width: int = H2_MOTIF_HIDDEN_WIDTH,
) -> bytes:
    work_units = (
        (fold_map.source_size + fold_map.target_size)
        * hidden_width
        * len(evaluated_modules)
        * len(evaluated_steps)
    )
    return canonical_json_bytes(
        {
            "arm": arm,
            "case_sha256": case.digest,
            "decoded_output_sha256": hashlib.sha256(decoded_output_bytes).hexdigest(),
            "evaluated_modules": evaluated_modules,
            "evaluated_steps": evaluated_steps,
            "fold_map_sha256": fold_map.receipt_sha256,
            "formula_version": H2_WORK_FORMULA_VERSION,
            "hidden_width": hidden_width,
            "method_sha256": fold_method_sha256(
                fold_map, implementation_source_bytes
            ),
            "retained_tokens": fold_map.target_size,
            "schema_version": H2_EXACT_WORK_SCHEMA,
            "source_tokens": fold_map.source_size,
            "work_units": (
                work_units if declared_work_units is None else declared_work_units
            ),
        }
    )


def _h2_comparison_cases(
    fold_map: FoldMap,
    causal_role,
    *,
    candidate_implementation_source_bytes: bytes,
    calibration_b_partition_sha256: str,
    scheduler_trajectory_sha256: str = TYPED_TRAJECTORY.receipt_sha256,
    candidate_damage: float = 0.01,
    matched_random_damage: float = 0.05,
    candidate_modules: tuple[str, ...] | None = None,
    matched_random_modules: tuple[str, ...] | None = None,
    candidate_declared_work_units: int | None = None,
    candidate_hidden_width: int = H2_MOTIF_HIDDEN_WIDTH,
    foreign_case_index: int | None = None,
    foreign_seed_index: int | None = None,
    foreign_prompt_index: int | None = None,
) -> tuple[FoldComparisonCaseEvidence, ...]:
    cases = {
        spec.case.digest: spec.case for spec in causal_role.causal_grid.specs
    }
    ordered_cases = tuple(
        sorted(
            cases.values(),
            key=lambda case: (
                case.prompt_group_id,
                case.replicate_index,
                case.case_id,
            ),
        )
    )
    matched_random_source = b"matched random fold implementation"
    frozen_modules = tuple(sorted(causal_role.site_ids))
    frozen_steps = tuple(
        sorted({spec.cell.step_index for spec in causal_role.causal_grid.specs})
    )
    candidate_schedule_modules = candidate_modules or frozen_modules
    matched_random_schedule_modules = matched_random_modules or frozen_modules
    rows = []
    for index, original_case in enumerate(ordered_cases):
        case = (
            GenerationCase(
                **{
                    **original_case.__dict__,
                    "seed": original_case.seed + 10_000,
                }
            )
            if foreign_seed_index == index
            else original_case
        )
        if foreign_prompt_index == index:
            case = GenerationCase(
                **{
                    **case.__dict__,
                    "prompt_id": f"foreign-{case.prompt_id}",
                    "prompt_sha256": "e" * 64,
                }
            )
        baseline_output = f"baseline-video-{index}".encode()
        candidate_output = f"candidate-video-{index}".encode()
        random_output = f"matched-random-video-{index}".encode()
        candidate_source = (
            b"foreign candidate implementation"
            if foreign_case_index == index
            else candidate_implementation_source_bytes
        )
        candidate_work = record_fold_comparison_work(
            case,
            fold_map,
            arm=H2_CANDIDATE_ARM,
            implementation_source_bytes=candidate_source,
            scheduler_trajectory_sha256=scheduler_trajectory_sha256,
            calibration_b_partition_sha256=calibration_b_partition_sha256,
            decoded_output_bytes=candidate_output,
            exact_work_bytes=_work_bytes(
                case,
                fold_map,
                arm=H2_CANDIDATE_ARM,
                implementation_source_bytes=candidate_source,
                decoded_output_bytes=candidate_output,
                evaluated_modules=candidate_schedule_modules,
                evaluated_steps=frozen_steps,
                declared_work_units=candidate_declared_work_units,
                hidden_width=candidate_hidden_width,
            ),
        )
        random_work = record_fold_comparison_work(
            case,
            fold_map,
            arm=H2_MATCHED_RANDOM_ARM,
            implementation_source_bytes=matched_random_source,
            scheduler_trajectory_sha256=scheduler_trajectory_sha256,
            calibration_b_partition_sha256=calibration_b_partition_sha256,
            decoded_output_bytes=random_output,
            exact_work_bytes=_work_bytes(
                case,
                fold_map,
                arm=H2_MATCHED_RANDOM_ARM,
                implementation_source_bytes=matched_random_source,
                decoded_output_bytes=random_output,
                evaluated_modules=matched_random_schedule_modules,
                evaluated_steps=frozen_steps,
            ),
        )
        rows.append(
            record_fold_comparison_case(
                case,
                fold_map,
                baseline_decoded_output_bytes=baseline_output,
                candidate_decoded_output_bytes=candidate_output,
                matched_random_decoded_output_bytes=random_output,
                baseline_score_bytes=_score_bytes(baseline_output, 0.90),
                candidate_score_bytes=_score_bytes(
                    candidate_output, 0.90 - candidate_damage
                ),
                matched_random_score_bytes=_score_bytes(
                    random_output, 0.90 - matched_random_damage
                ),
                candidate_work=candidate_work,
                matched_random_work=random_work,
            )
        )
    return tuple(rows)


def test_motif_layout_has_exact_space_time_addressing():
    assert (MOTIF_720P_LAYOUT.grid.frames, MOTIF_720P_LAYOUT.grid.height, MOTIF_720P_LAYOUT.grid.width) == (
        31,
        46,
        80,
    )
    assert MOTIF_720P_LAYOUT.grid.size == 114_080
    for coordinate in ((0, 0, 0), (3, 17, 29), (30, 45, 79)):
        index = MOTIF_720P_LAYOUT.token_index(*coordinate)
        assert MOTIF_720P_LAYOUT.coordinate(index) == coordinate
    with pytest.raises(IndexError):
        MOTIF_720P_LAYOUT.coordinate(114_080)


def test_spatial_and_temporal_fold_physically_reduce_shape_and_preserve_constants():
    grid = TokenGrid(2, 2, 2)
    values = np.ones((1, grid.size, 3), dtype=np.float64)
    spatial = spatial_stride_fold(grid, stride=2)
    temporal = temporal_stride_fold(grid, stride=2)
    assert spatial.fold(values).shape == (1, 2, 3)
    assert temporal.fold(values).shape == (1, 4, 3)
    np.testing.assert_array_equal(spatial.fold(values), 1.0)
    np.testing.assert_array_equal(temporal.fold(values), 1.0)
    assert spatial.unfold(spatial.fold(values)).shape == values.shape
    assert len(spatial.receipt_sha256) == 64
    settings_sha256 = TYPED_SETTINGS.digest
    calibration_b_sha256 = CALIBRATION_B_PARTITION_SHA256
    h1, _scoring, _development, _calibration_b = passing_h1_bundle()
    causal_role = dead_causal_role()
    implementation_source_bytes = b"fixture physical fold implementation"
    candidate_method_sha256 = fold_method_sha256(spatial, implementation_source_bytes)
    comparator = decide_fold_comparator(
        spatial,
        candidate_implementation_source_bytes=implementation_source_bytes,
        case_evidence=_h2_comparison_cases(
            spatial,
            causal_role,
            candidate_implementation_source_bytes=implementation_source_bytes,
            calibration_b_partition_sha256=calibration_b_sha256,
        ),
    )
    trace = record_compact_execution(
        spatial,
        implementation_source_bytes=implementation_source_bytes,
        execution_trace_bytes=_compact_trace_bytes(
            spatial,
            implementation_source_bytes,
            settings_sha256=settings_sha256,
            partition_sha256=calibration_b_sha256,
        ),
    )
    execution = authorize_physical_fold(
        fold_map=spatial,
        h1=h1,
        causal_roles=(causal_role,),
        comparator=comparator,
        execution_trace=trace,
        settings_sha256=settings_sha256,
        calibration_b_partition_sha256=calibration_b_sha256,
        proposal_prefix_depth=1,
    )
    assert len(execution.receipt_sha256) == 64
    assert execution.fold_map_sha256 == spatial.receipt_sha256
    foreign_roster_comparator = decide_fold_comparator(
        spatial,
        candidate_implementation_source_bytes=implementation_source_bytes,
        case_evidence=_h2_comparison_cases(
            spatial,
            causal_role,
            candidate_implementation_source_bytes=implementation_source_bytes,
            calibration_b_partition_sha256=calibration_b_sha256,
            foreign_seed_index=0,
        ),
    )
    with pytest.raises(ValueError, match="exact Calibration-B case roster"):
        authorize_physical_fold(
            fold_map=spatial,
            h1=h1,
            causal_roles=(causal_role,),
            comparator=foreign_roster_comparator,
            execution_trace=trace,
            settings_sha256=settings_sha256,
            calibration_b_partition_sha256=calibration_b_sha256,
            proposal_prefix_depth=1,
        )
    foreign_schedule_comparator = decide_fold_comparator(
        spatial,
        candidate_implementation_source_bytes=implementation_source_bytes,
        case_evidence=_h2_comparison_cases(
            spatial,
            causal_role,
            candidate_implementation_source_bytes=implementation_source_bytes,
            calibration_b_partition_sha256=calibration_b_sha256,
            candidate_modules=(SECOND_SITE_ID,),
            matched_random_modules=(SECOND_SITE_ID,),
        ),
    )
    with pytest.raises(ValueError, match="causal module/step authorization"):
        authorize_physical_fold(
            fold_map=spatial,
            h1=h1,
            causal_roles=(causal_role,),
            comparator=foreign_schedule_comparator,
            execution_trace=trace,
            settings_sha256=settings_sha256,
            calibration_b_partition_sha256=calibration_b_sha256,
            proposal_prefix_depth=1,
        )
    for overrides, message in (
        ({"case_id": "unrostered-case"}, "case roster"),
        ({"case_digest": "e" * 64}, "case roster"),
        ({"causal_cell_sha256": "e" * 64}, "causal grid"),
        ({"step_index": 24}, "step/module address"),
        ({"module_name": "single_transformer_blocks.0.attn"}, "step/module address"),
    ):
        hostile_trace = record_compact_execution(
            spatial,
            implementation_source_bytes=implementation_source_bytes,
            execution_trace_bytes=_compact_trace_bytes(
                spatial,
                implementation_source_bytes,
                settings_sha256=settings_sha256,
                partition_sha256=calibration_b_sha256,
                causal_role=causal_role,
                event_overrides=overrides,
            ),
        )
        with pytest.raises(ValueError, match=message):
            authorize_physical_fold(
                fold_map=spatial,
                h1=h1,
                causal_roles=(causal_role,),
                comparator=comparator,
                execution_trace=hostile_trace,
                settings_sha256=settings_sha256,
                calibration_b_partition_sha256=calibration_b_sha256,
                proposal_prefix_depth=1,
            )
    incomplete_trace = record_compact_execution(
        spatial,
        implementation_source_bytes=implementation_source_bytes,
        execution_trace_bytes=_compact_trace_bytes(
            spatial,
            implementation_source_bytes,
            settings_sha256=settings_sha256,
            partition_sha256=calibration_b_sha256,
            causal_role=causal_role,
            drop_last_event=True,
        ),
    )
    with pytest.raises(ValueError, match="exact Calibration-B causal grid"):
        authorize_physical_fold(
            fold_map=spatial,
            h1=h1,
            causal_roles=(causal_role,),
            comparator=comparator,
            execution_trace=incomplete_trace,
            settings_sha256=settings_sha256,
            calibration_b_partition_sha256=calibration_b_sha256,
            proposal_prefix_depth=1,
        )
    with pytest.raises(ValueError, match="proposal order"):
        authorize_physical_fold(
            fold_map=spatial,
            h1=h1,
            causal_roles=(dead_causal_role(SECOND_SITE_ID),),
            comparator=comparator,
            execution_trace=trace,
            settings_sha256=settings_sha256,
            calibration_b_partition_sha256=calibration_b_sha256,
            proposal_prefix_depth=1,
        )
    tampered_role = copy.copy(causal_role)
    object.__setattr__(tampered_role, "site_ids", ("forged-dead-site",))
    with pytest.raises(ValueError, match="site IDs crossed"):
        authorize_physical_fold(
            fold_map=spatial,
            h1=h1,
            causal_roles=(tampered_role,),
            comparator=comparator,
            execution_trace=trace,
            settings_sha256=settings_sha256,
            calibration_b_partition_sha256=calibration_b_sha256,
            proposal_prefix_depth=1,
        )
    with pytest.raises(TypeError, match="authorize_physical_fold"):
        type(execution)()
    with pytest.raises(TypeError, match="record_compact_execution"):
        CompactExecutionTrace()
    with pytest.raises(ValueError, match="admitted physical path"):
        record_compact_execution(
            spatial,
            implementation_source_bytes=implementation_source_bytes,
            execution_trace_bytes=_compact_trace_bytes(
                spatial,
                implementation_source_bytes,
                settings_sha256=settings_sha256,
                partition_sha256=calibration_b_sha256,
                execution_kind="dense_fallback",
            ),
        )
    with pytest.raises(ValueError, match="exact fold geometry"):
        record_compact_execution(
            spatial,
            implementation_source_bytes=implementation_source_bytes,
            execution_trace_bytes=_compact_trace_bytes(
                spatial,
                implementation_source_bytes,
                settings_sha256=settings_sha256,
                partition_sha256=calibration_b_sha256,
                executed_token_count=spatial.target_size + 1,
            ),
        )
    with pytest.raises(ValueError, match="candidate method identity"):
        record_compact_execution(
            spatial,
            implementation_source_bytes=implementation_source_bytes,
            execution_trace_bytes=_compact_trace_bytes(
                spatial,
                implementation_source_bytes,
                settings_sha256=settings_sha256,
                partition_sha256=calibration_b_sha256,
                candidate_method_sha256="d" * 64,
            ),
        )
    with pytest.raises(ValueError, match="advantage did not clear zero"):
        decide_fold_comparator(
            spatial,
            candidate_implementation_source_bytes=implementation_source_bytes,
            case_evidence=_h2_comparison_cases(
                spatial,
                causal_role,
                candidate_implementation_source_bytes=implementation_source_bytes,
                calibration_b_partition_sha256=calibration_b_sha256,
                candidate_damage=0.05,
                matched_random_damage=0.05,
            ),
        )

    motif_temporal = temporal_stride_fold(MOTIF_720P_LAYOUT.grid, stride=2)
    assert motif_temporal.source_size == 114_080
    assert motif_temporal.target_size == 16 * 46 * 80
    tail = motif_temporal.groups[-1]
    assert len(tail.source_indices) == 1
    assert tail.source_indices == (MOTIF_720P_LAYOUT.grid.flat_index(30, 45, 79),)


def test_h2_typed_case_bank_rejects_minting_mutation_omission_and_crossing():
    fold_map = spatial_stride_fold(TokenGrid(1, 2, 2), stride=2)
    causal_role = dead_causal_role()
    source = b"hostile-test candidate implementation"
    rows = _h2_comparison_cases(
        fold_map,
        causal_role,
        candidate_implementation_source_bytes=source,
        calibration_b_partition_sha256=CALIBRATION_B_PARTITION_SHA256,
    )
    decision = decide_fold_comparator(
        fold_map,
        candidate_implementation_source_bytes=source,
        case_evidence=rows,
    )
    assert decision.passed
    assert decision.case_digests == causal_role.causal_grid.case_digests
    assert len(decision.case_evidence) == 16

    for evidence_type, message in (
        (FoldComparisonWorkReceipt, "record_fold_comparison_work"),
        (FoldComparisonCaseEvidence, "record_fold_comparison_case"),
        (FoldComparatorDecision, "decide_fold_comparator"),
    ):
        with pytest.raises(TypeError, match=message):
            evidence_type()
    with pytest.raises(TypeError, match="private factory token"):
        FoldComparatorDecision._create(_token=object())

    with pytest.raises(ValueError, match="exactly 16 typed"):
        decide_fold_comparator(
            fold_map,
            candidate_implementation_source_bytes=source,
            case_evidence=rows[:-1],
        )
    with pytest.raises(ValueError, match="equal positive work"):
        _h2_comparison_cases(
            fold_map,
            causal_role,
            candidate_implementation_source_bytes=source,
            calibration_b_partition_sha256=CALIBRATION_B_PARTITION_SHA256,
            matched_random_modules=(SECOND_SITE_ID,),
        )
    with pytest.raises(ValueError, match="declared work_units"):
        _h2_comparison_cases(
            fold_map,
            causal_role,
            candidate_implementation_source_bytes=source,
            calibration_b_partition_sha256=CALIBRATION_B_PARTITION_SHA256,
            candidate_declared_work_units=1,
        )
    with pytest.raises(ValueError, match="frozen token/width/formula primitives"):
        _h2_comparison_cases(
            fold_map,
            causal_role,
            candidate_implementation_source_bytes=source,
            calibration_b_partition_sha256=CALIBRATION_B_PARTITION_SHA256,
            candidate_hidden_width=H2_MOTIF_HIDDEN_WIDTH + 1,
        )
    with pytest.raises(ValueError, match="prompt/seed/latent/group/replicate"):
        decide_fold_comparator(
            fold_map,
            candidate_implementation_source_bytes=source,
            case_evidence=_h2_comparison_cases(
                fold_map,
                causal_role,
                candidate_implementation_source_bytes=source,
                calibration_b_partition_sha256=CALIBRATION_B_PARTITION_SHA256,
                foreign_prompt_index=0,
            ),
        )
    with pytest.raises(ValueError, match="foreign candidate method/source"):
        decide_fold_comparator(
            fold_map,
            candidate_implementation_source_bytes=b"foreign implementation",
            case_evidence=rows,
        )

    tampered_rows = list(rows)
    tampered_case = copy.copy(tampered_rows[0])
    object.__setattr__(
        tampered_case,
        "candidate_damage",
        tampered_case.candidate_damage + 0.5,
    )
    tampered_rows[0] = tampered_case
    with pytest.raises(ValueError, match="same-baseline score evidence"):
        decide_fold_comparator(
            fold_map,
            candidate_implementation_source_bytes=source,
            case_evidence=tampered_rows,
        )

    tampered_work = copy.copy(rows[0].candidate_work)
    object.__setattr__(tampered_work, "exact_work_bytes", b"laundered work")
    tampered_case = copy.copy(rows[0])
    object.__setattr__(tampered_case, "candidate_work", tampered_work)
    tampered_rows = [tampered_case, *rows[1:]]
    with pytest.raises(ValueError, match="exact work bytes crossed"):
        decide_fold_comparator(
            fold_map,
            candidate_implementation_source_bytes=source,
            case_evidence=tampered_rows,
        )

    tampered_decision = copy.copy(decision)
    object.__setattr__(
        tampered_decision,
        "improvement_ci_low",
        decision.improvement_ci_low + 1.0,
    )
    with pytest.raises(ValueError, match="crossed recomputed case evidence"):
        tampered_decision.__post_init__()


def test_similarity_fold_is_deterministic_and_covers_odd_token():
    calibration = np.asarray(
        [
            [[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99], [-1, 0]],
            [[1, 0], [1.00, 0.00], [0, 1], [0.00, 1.00], [-1, 0]],
        ],
        dtype=np.float64,
    )
    first = fit_similarity_pair_fold(calibration)
    second = fit_similarity_pair_fold(calibration)
    assert first == second
    assert first.source_size == 5 and first.target_size == 3
    with pytest.raises(ValueError, match="memory wall"):
        fit_similarity_pair_fold(calibration, max_representation_bytes=1)
    bounded = fit_similarity_pair_fold(
        calibration,
        source_regions=("video", "video", "text", "text", "special"),
        protected_indices=(4,),
    )
    assert bounded.groups[-1].source_indices == (4,)
    assert all(
        len({bounded.source_regions[index] for index in group.source_indices}) == 1
        for group in bounded.groups
    )
    with pytest.raises(ValueError, match="boundary"):
        FoldMap(
            2,
            (FoldGroup((0, 1), (0.5, 0.5)),),
            "learned",
            ("conditional", "unconditional"),
        )


def test_log_mass_fold_matches_dense_attention_for_identical_group_members():
    fold = FoldMap(
        4,
        (
            FoldGroup((0, 1, 2), (1 / 3, 1 / 3, 1 / 3)),
            FoldGroup((3,), (1.0,)),
        ),
        "learned",
    )
    keys = np.asarray([[0.5, -0.25], [0.5, -0.25], [0.5, -0.25], [-0.4, 0.8]])
    values = np.asarray([[0.2, 0.7, -0.1], [0.2, 0.7, -0.1], [0.2, 0.7, -0.1], [0.9, -0.2, 0.3]])
    query = np.asarray([[1.0, 2.0], [-1.0, 0.5]])
    folded = folded_attention(query, keys, values, fold)
    logits = query @ keys.T / np.sqrt(keys.shape[1])
    dense_weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    dense_weights /= dense_weights.sum(axis=-1, keepdims=True)
    dense = dense_weights @ values
    np.testing.assert_allclose(folded, dense, atol=1e-12)


def test_coherence_frequency_and_clr_autopsy_have_sane_limits():
    aligned = np.tile(np.asarray([[1.0, 0.0]]), (8, 1))
    assert vector_coherence(aligned) == pytest.approx(1.0)
    assert spectral_participation(aligned) == pytest.approx(1.0)
    assert spectral_participation(np.eye(3)) == pytest.approx(3.0)
    assert direction_autocorrelation(aligned, aligned) == pytest.approx(1.0)
    assert direction_autocorrelation(aligned, -aligned) == pytest.approx(-1.0)
    layer_states = np.stack((np.eye(3), np.eye(3), np.fliplr(np.eye(3))))
    coupling = cross_layer_coupling(layer_states)
    assert coupling.shape == (3, 3)
    assert np.allclose(coupling, coupling.T)
    sensitivity = coupling_fiedler_sensitivity(coupling)
    assert sensitivity.shape == (3,)
    assert np.all(sensitivity >= 0.0)
    with pytest.raises(ValueError, match="symmetric"):
        coupling_fiedler_sensitivity(np.asarray([[1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [0.0, 0.3, 1.0]]))
    operators = np.stack((np.eye(2), -np.eye(2)))
    assert lohe_matrix_order(operators) == pytest.approx(0.0)
    complex_aligned = np.stack((1j * np.eye(2), 1j * np.eye(2)))
    assert lohe_matrix_order(complex_aligned) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="manifold"):
        lohe_matrix_order(np.stack((2.0 * np.eye(2), 2.0 * np.eye(2))))

    video = np.zeros((4, 4, 4, 1), dtype=np.float64)
    video[:, :, :, 0] = 1.0
    bands = spatiotemporal_frequency_energy(video)
    assert bands["temporal_static"] == pytest.approx(1.0)
    assert bands["spatial_low"] == pytest.approx(1.0)
    assert sum(bands[key] for key in ("temporal_static", "temporal_slow", "temporal_fast")) == pytest.approx(1.0)

    damage = clr_damage(aligned, aligned.copy())
    assert damage.relative_delta_norm == pytest.approx(0.0)
    assert damage.coherence_drop == pytest.approx(0.0)
    assert damage.covariance_spectral_shift == pytest.approx(0.0)
    translated = clr_damage(aligned, aligned + np.asarray([3.0, -2.0]))
    assert translated.relative_delta_norm > 0.0
    assert translated.covariance_spectral_shift == pytest.approx(0.0)
