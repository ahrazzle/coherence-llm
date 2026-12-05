import copy
from dataclasses import replace
import hashlib

import pytest

import video_compression.blinding as blinding
from video_compression.blinding import (
    BLIND_ARM_ORDER_SEED,
    OFFLINE_IN_PROCESS_EVALUATOR,
    BlindBatch,
    BlindEvaluationItem,
    BlindScoreArtifact,
    BlindScoreBatch,
    EvaluatorWorkload,
    PrivateBlindMapping,
    QualityRecord,
    bound_evaluator_source_bytes,
    bind_evaluator_workload,
    build_blind_batch,
    score_blind_batch,
    unblind_quality_records,
)
from video_compression.cases import GenerationCase
from video_compression.custody import (
    VF001_MASTER_SEED,
    canonical_json_bytes,
    canonical_sha256,
    derive_case_seed,
    parse_canonical_json,
)
from video_compression.profiling import seal_decoded_video_artifact
from typed_evidence_fixtures import TYPED_SETTINGS


ARMS = ("internal-baseline-arm", "internal-candidate-arm")
HMAC_SECRET = bytes(range(32))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _evaluator(item):
    offset = item.decoded_bytes[0] / 10_000.0
    return {
        "identity": 0.81 + offset,
        "motion": 0.79 + offset,
        "prompt_detail": 0.82 + offset,
        "temporal_coherence": 0.83 + offset,
    }


def _other_evaluator(item):
    return {
        "identity": 0.5,
        "motion": 0.5,
        "prompt_detail": 0.5,
        "temporal_coherence": 0.5,
    }


def _missing_metric_evaluator(item):
    return {
        "identity": 0.8,
        "motion": 0.8,
        "prompt_detail": 0.8,
    }


def _inputs():
    cases = []
    prompts = {}
    sources = []
    for group in range(16):
        prompt_id = f"held-prompt-{group:02d}"
        prompt_group_id = f"hidden-group-{group:02d}"
        prompt = f"Private held-out video prompt {group:02d}"
        prompts[prompt_id] = prompt
        prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
        for replicate in (0, 1):
            case = GenerationCase(
                case_id=f"held-case-{group:02d}-{replicate}",
                prompt_id=prompt_id,
                prompt_group_id=prompt_group_id,
                prompt_sha256=prompt_sha256,
                settings_sha256=TYPED_SETTINGS.digest,
                seed=derive_case_seed(
                    VF001_MASTER_SEED, prompt_id, replicate
                ),
                replicate_index=replicate,
                partition="heldout",
                initial_latent_sha256=_digest(
                    f"held-latent-{group:02d}-{replicate}"
                ),
            )
            cases.append(case)
            for arm in ARMS:
                payload = hashlib.sha256(
                    f"decoded:{case.digest}:{arm}".encode()
                ).digest()
                sources.append(
                    (
                        case.digest,
                        arm,
                        seal_decoded_video_artifact(
                            payload,
                            frames=2,
                            height=3,
                            width=4,
                        ),
                    )
                )
    return tuple(cases), prompts, tuple(sources)


def _workload(function=_evaluator):
    return bind_evaluator_workload(
        function,
        evaluator_id="frozen-heldout-evaluator",
        evaluator_source_bytes=bound_evaluator_source_bytes(function),
        dependency_manifest_bytes=b"evaluator-dependencies-lock-v1",
        rubric_bytes=b"identity,motion,prompt_detail,temporal_coherence",
    )


def _blind_fixture():
    cases, prompts, sources = _inputs()
    batch, mapping = build_blind_batch(
        cases,
        prompts,
        sources,
        generation_settings=TYPED_SETTINGS,
        arm_ids=ARMS,
        hmac_secret=HMAC_SECRET,
    )
    return cases, prompts, sources, batch, mapping


def test_evaluator_workload_retains_exact_bytes_and_stable_entrypoint():
    exact_source = bound_evaluator_source_bytes(_evaluator)
    source = bytearray(exact_source)
    dependencies = bytearray(b"locked dependencies")
    rubric = bytearray(b"frozen rubric")
    workload = bind_evaluator_workload(
        _evaluator,
        evaluator_id="evaluator-v1",
        evaluator_source_bytes=source,
        dependency_manifest_bytes=dependencies,
        rubric_bytes=rubric,
    )
    source[0] = dependencies[0] = rubric[0] = 0
    assert workload.evaluator_source_bytes == exact_source
    assert workload.dependency_manifest_bytes == b"locked dependencies"
    assert workload.rubric_bytes == b"frozen rubric"
    assert workload.entrypoint_bytecode == _evaluator.__code__.co_code
    workload.assert_integrity()
    assert workload.evidence_class == OFFLINE_IN_PROCESS_EVALUATOR

    crossed = copy.copy(workload)
    object.__setattr__(crossed, "function", _other_evaluator)
    with pytest.raises(ValueError, match="source bytes|bytecode identity"):
        crossed.assert_integrity()
    with pytest.raises(TypeError, match="bind_evaluator_workload"):
        EvaluatorWorkload()
    with pytest.raises(ValueError, match="must equal the bound entrypoint source"):
        bind_evaluator_workload(
            _evaluator,
            evaluator_id="borrowed-source",
            evaluator_source_bytes=b"unrelated evaluator source",
            dependency_manifest_bytes=b"locked dependencies",
            rubric_bytes=b"frozen rubric",
        )


def test_blind_batch_is_complete_deterministic_and_exposes_no_arm_ids():
    cases, prompts, sources, batch, mapping = _blind_fixture()
    replay, replay_mapping = build_blind_batch(
        reversed(cases),
        prompts,
        reversed(sources),
        generation_settings=TYPED_SETTINGS,
        arm_ids=tuple(reversed(ARMS)),
        hmac_secret=HMAC_SECRET,
    )
    assert BLIND_ARM_ORDER_SEED == 890_736
    assert batch.receipt_sha256 == replay.receipt_sha256
    assert mapping.receipt_sha256 == replay_mapping.receipt_sha256
    assert len(batch.items) == 64
    assert len({item.blind_item_id for item in batch.items}) == 64
    batch.assert_integrity()
    mapping.assert_integrity(HMAC_SECRET, batch)

    manifest = batch.public_manifest_bytes
    for forbidden in (
        *ARMS,
        cases[0].case_id,
        cases[0].digest,
        cases[0].prompt_group_id,
        str(cases[0].seed),
    ):
        assert forbidden.encode() not in manifest
    assert "arm_id" not in BlindEvaluationItem.__dataclass_fields__
    assert "case_id" not in BlindEvaluationItem.__dataclass_fields__
    assert "prompt_group_id" not in BlindEvaluationItem.__dataclass_fields__
    assert ARMS[0].encode() in mapping._mapping_bytes
    assert ARMS[1].encode() in mapping._mapping_bytes

    differently_keyed, _ = build_blind_batch(
        cases,
        prompts,
        sources,
        generation_settings=TYPED_SETTINGS,
        arm_ids=ARMS,
        hmac_secret=b"z" * 32,
    )
    assert tuple(item.blind_item_id for item in differently_keyed.items) != tuple(
        item.blind_item_id for item in batch.items
    )


def test_blind_batch_rejects_crossed_cases_prompts_artifacts_and_outer_hash_laundering():
    cases, prompts, sources, batch, _mapping = _blind_fixture()
    with pytest.raises(ValueError, match="missing or duplicate"):
        build_blind_batch(
            cases,
            prompts,
            (*sources[:-1], sources[0]),
            generation_settings=TYPED_SETTINGS,
            arm_ids=ARMS,
            hmac_secret=HMAC_SECRET,
        )
    with pytest.raises(ValueError, match="identity custody"):
        build_blind_batch(
            (*cases[:-1], cases[0]),
            prompts,
            sources,
            generation_settings=TYPED_SETTINGS,
            arm_ids=ARMS,
            hmac_secret=HMAC_SECRET,
        )
    crossed_prompts = dict(prompts)
    crossed_prompts[cases[0].prompt_id] += " changed"
    with pytest.raises(ValueError, match="GenerationCase receipt"):
        build_blind_batch(
            cases,
            crossed_prompts,
            sources,
            generation_settings=TYPED_SETTINGS,
            arm_ids=ARMS,
            hmac_secret=HMAC_SECRET,
        )
    crossed_seed = list(cases)
    crossed_seed[0] = replace(crossed_seed[0], seed=crossed_seed[0].seed + 1)
    with pytest.raises(ValueError, match="identity custody"):
        build_blind_batch(
            crossed_seed,
            prompts,
            sources,
            generation_settings=TYPED_SETTINGS,
            arm_ids=ARMS,
            hmac_secret=HMAC_SECRET,
        )
    crossed_settings = copy.copy(TYPED_SETTINGS)
    object.__setattr__(
        crossed_settings, "arm_order_seed", BLIND_ARM_ORDER_SEED + 1
    )
    with pytest.raises(ValueError, match="arm_order_seed|arm-order seed"):
        build_blind_batch(
            cases,
            prompts,
            sources,
            generation_settings=crossed_settings,
            arm_ids=ARMS,
            hmac_secret=HMAC_SECRET,
        )

    tampered_artifact = copy.copy(sources[0][2])
    object.__setattr__(tampered_artifact, "canonical_bytes", b"crossed video")
    tampered_sources = list(sources)
    tampered_sources[0] = (*sources[0][:2], tampered_artifact)
    with pytest.raises(ValueError, match="content receipt"):
        build_blind_batch(
            cases,
            prompts,
            tampered_sources,
            generation_settings=TYPED_SETTINGS,
            arm_ids=ARMS,
            hmac_secret=HMAC_SECRET,
        )

    crossed_item = copy.copy(batch.items[0])
    foreign_receipt = next(
        artifact.receipt_sha256
        for _case_digest, _arm_id, artifact in sources
        if artifact.receipt_sha256 != crossed_item.decoded_video_sha256
    )
    object.__setattr__(crossed_item, "decoded_video_sha256", foreign_receipt)
    object.__setattr__(
        crossed_item,
        "artifact_sha256",
        canonical_sha256(blinding._blind_item_projection(crossed_item)),
    )
    with pytest.raises(ValueError, match="receipt crossed retained bytes/shape"):
        crossed_item.assert_integrity()

    omitted_batch = copy.copy(batch)
    object.__setattr__(omitted_batch, "items", batch.items[:-1])
    with pytest.raises(ValueError, match="exactly 64"):
        omitted_batch.assert_integrity()
    duplicated_batch = copy.copy(batch)
    object.__setattr__(
        duplicated_batch, "items", (*batch.items[:-1], batch.items[0])
    )
    with pytest.raises(ValueError, match="duplicate items"):
        duplicated_batch.assert_integrity()


def test_scoring_then_hmac_unblinding_is_the_only_quality_record_factory():
    cases, _prompts, _sources, batch, mapping = _blind_fixture()
    workload = _workload()
    score_batch = score_blind_batch(workload, batch)
    assert len(score_batch.scores) == 64
    assert tuple(score.blind_item_id for score in score_batch.scores) == tuple(
        item.blind_item_id for item in batch.items
    )
    for score in score_batch.scores:
        assert score.raw_score_bytes == canonical_json_bytes(
            parse_canonical_json(score.raw_score_bytes)
        )
        score.assert_integrity()

    quality = unblind_quality_records(
        batch,
        mapping,
        score_batch,
        hmac_secret=HMAC_SECRET,
    )
    assert len(quality) == 64
    assert {row.arm_id for row in quality} == set(ARMS)
    assert all(sum(row.case_digest == case.digest for row in quality) == 2 for case in cases)
    assert all(not hasattr(row, "blinded") for row in quality)
    assert all(row.evaluator_contract_sha256 == workload.receipt_sha256 for row in quality)
    assert all(row.rubric_sha256 == workload.rubric_sha256 for row in quality)
    assert all(row.blind_batch_sha256 == batch.receipt_sha256 for row in quality)
    assert all(row.blind_score_batch_sha256 == score_batch.receipt_sha256 for row in quality)
    for row in quality:
        row.assert_integrity()
        with pytest.raises(TypeError):
            row.scores["identity"] = 0.0

    with pytest.raises(ValueError, match="HMAC verification failed"):
        unblind_quality_records(
            batch,
            mapping,
            score_batch,
            hmac_secret=b"x" * 32,
        )
    for guarded in (
        BlindEvaluationItem,
        BlindBatch,
        PrivateBlindMapping,
        BlindScoreArtifact,
        BlindScoreBatch,
        QualityRecord,
    ):
        with pytest.raises(TypeError):
            guarded()


def test_score_mapping_and_copied_mutations_fail_closed():
    _cases, _prompts, _sources, batch, mapping = _blind_fixture()
    with pytest.raises(ValueError, match="keys drifted"):
        score_blind_batch(_workload(_missing_metric_evaluator), batch)

    score_batch = score_blind_batch(_workload(), batch)
    transplanted_score = copy.copy(score_batch.scores[0])
    object.__setattr__(
        transplanted_score, "blind_item", score_batch.scores[1].blind_item
    )
    object.__setattr__(
        transplanted_score,
        "artifact_sha256",
        canonical_sha256(blinding._blind_score_projection(transplanted_score)),
    )
    with pytest.raises(ValueError, match="item/evaluator/rubric"):
        transplanted_score.assert_integrity()
    omitted = copy.copy(score_batch)
    object.__setattr__(omitted, "scores", score_batch.scores[:-1])
    with pytest.raises(ValueError, match="exactly 64"):
        omitted.assert_integrity()
    duplicated = copy.copy(score_batch)
    object.__setattr__(
        duplicated,
        "scores",
        (*score_batch.scores[:-1], score_batch.scores[0]),
    )
    with pytest.raises(ValueError, match="omitted, duplicated, or reordered"):
        duplicated.assert_integrity()

    crossed_mapping = copy.copy(mapping)
    mapping_payload = parse_canonical_json(mapping._mapping_bytes)
    first_arm = mapping_payload["records"][0]["arm_id"]
    mapping_payload["records"][0]["arm_id"] = (
        ARMS[1] if first_arm == ARMS[0] else ARMS[0]
    )
    crossed_bytes = canonical_json_bytes(mapping_payload)
    object.__setattr__(crossed_mapping, "_mapping_bytes", crossed_bytes)
    object.__setattr__(
        crossed_mapping,
        "mapping_sha256",
        hashlib.sha256(crossed_bytes).hexdigest(),
    )
    object.__setattr__(
        crossed_mapping,
        "artifact_sha256",
        canonical_sha256(blinding._private_mapping_projection(crossed_mapping)),
    )
    with pytest.raises(ValueError, match="duplicated|crossed|unknown"):
        unblind_quality_records(
            batch,
            crossed_mapping,
            score_batch,
            hmac_secret=HMAC_SECRET,
        )

    quality = unblind_quality_records(
        batch,
        mapping,
        score_batch,
        hmac_secret=HMAC_SECRET,
    )
    crossed_quality = copy.copy(quality[0])
    object.__setattr__(
        crossed_quality,
        "arm_id",
        ARMS[1] if quality[0].arm_id == ARMS[0] else ARMS[0],
    )
    object.__setattr__(
        crossed_quality,
        "score_receipt_sha256",
        canonical_sha256(blinding._quality_projection(crossed_quality)),
    )
    with pytest.raises(ValueError, match="unblinding evidence"):
        crossed_quality.assert_integrity()
