"""Factory-bound blind scoring and authenticated unblinding custody.

The scorer receives only opaque item identifiers, prompt bytes, and decoded
video bytes.  Case and arm identities live in a separate HMAC-sealed mapping
and cannot enter a quality record until the complete score bank is frozen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import inspect
import math
from types import CodeType, FunctionType, MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from .cases import GenerationCase
from .contracts import GenerationSettings
from .custody import (
    VF001_MASTER_SEED,
    canonical_json_bytes,
    canonical_sha256,
    derive_case_seed,
    parse_canonical_json,
    require_sha256,
)
from .profiling import DecodedVideoArtifact, seal_decoded_video_artifact


BLIND_ARM_ORDER_SEED = 890_736
QUALITY_METRICS = ("identity", "motion", "prompt_detail", "temporal_coherence")
EVALUATOR_WORKLOAD_SCHEMA = "video-compression-evaluator-workload/v2"
OFFLINE_IN_PROCESS_EVALUATOR = "offline_in_process_test"
ISOLATED_BLIND_EVALUATOR = "isolated_blind_evaluator"
BLIND_ITEM_SCHEMA = "video-compression-blind-item/v1"
BLIND_BATCH_SCHEMA = "video-compression-blind-batch/v1"
PRIVATE_MAPPING_SCHEMA = "video-compression-private-blind-mapping/v1"
BLIND_SCORE_SCHEMA = "video-compression-blind-score/v1"
BLIND_SCORE_BATCH_SCHEMA = "video-compression-blind-score-batch/v1"
QUALITY_RECORD_SCHEMA = "video-compression-unblinded-quality-record/v1"
_FACTORY_TOKEN = object()


def _exact_keys(value: object, expected: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{label} keys drifted")
    return value


def _retained_bytes(value: object, label: str) -> bytes:
    if not isinstance(value, (bytes, bytearray)) or not value:
        raise TypeError(f"{label} must be non-empty bytes")
    return bytes(value)


def _hmac_secret(value: object) -> bytes:
    if not isinstance(value, (bytes, bytearray)) or len(value) < 32:
        raise ValueError("blind-mapping HMAC secret must contain at least 32 bytes")
    return bytes(value)


def _constant_projection(value: object) -> object:
    if isinstance(value, CodeType):
        return {"code_sha256": _code_sha256(value)}
    if type(value) is bytes:
        return {
            "bytes_sha256": hashlib.sha256(value).hexdigest(),
            "length": len(value),
        }
    if type(value) is tuple:
        return {"tuple": tuple(_constant_projection(item) for item in value)}
    if type(value) is frozenset:
        projected = tuple(_constant_projection(item) for item in value)
        return {"frozenset": tuple(sorted(projected, key=repr))}
    if value is None or type(value) in {bool, int, float, complex, str}:
        return {"literal_type": type(value).__name__, "repr": repr(value)}
    return {"constant_type": type(value).__qualname__, "repr": repr(value)}


def _code_sha256(code: CodeType) -> str:
    """Stable code identity immune to CPython adaptive quickening."""

    return canonical_sha256(
        {
            "argcount": code.co_argcount,
            "bytecode_sha256": hashlib.sha256(code.co_code).hexdigest(),
            "cellvars": code.co_cellvars,
            "constants": tuple(_constant_projection(item) for item in code.co_consts),
            "exceptiontable_sha256": hashlib.sha256(code.co_exceptiontable).hexdigest(),
            "filename": code.co_filename,
            "firstlineno": code.co_firstlineno,
            "flags": code.co_flags,
            "freevars": code.co_freevars,
            "kwonlyargcount": code.co_kwonlyargcount,
            "linetable_sha256": hashlib.sha256(code.co_linetable).hexdigest(),
            "name": code.co_name,
            "names": code.co_names,
            "posonlyargcount": code.co_posonlyargcount,
            "qualname": code.co_qualname,
            "schema_version": "video-compression-python-code/v1",
            "stacksize": code.co_stacksize,
            "varnames": code.co_varnames,
        }
    )


def _entrypoint_identity(function: object) -> tuple[bytes, str]:
    if not isinstance(function, FunctionType):
        raise TypeError("evaluator entrypoint must be a plain Python function")
    code = function.__code__
    if code.co_argcount != 1 or code.co_posonlyargcount > 1 or code.co_kwonlyargcount:
        raise TypeError("evaluator entrypoint must accept exactly one blind item")
    if function.__closure__ or function.__defaults__ or function.__kwdefaults__:
        raise ValueError("evaluator entrypoint cannot hide state in closures or defaults")
    return bytes(code.co_code), _code_sha256(code)


def bound_evaluator_source_bytes(function: object) -> bytes:
    """Return the exact inspectable source that the evaluator receipt retains."""

    _entrypoint_identity(function)
    try:
        source = inspect.getsource(function).encode("utf-8")
    except (OSError, TypeError) as exc:
        raise ValueError("evaluator entrypoint source is not inspectable") from exc
    if not source:
        raise ValueError("evaluator entrypoint source is empty")
    return source


def _evaluator_projection(workload: "EvaluatorWorkload") -> dict[str, object]:
    return {
        "dependency_manifest_sha256": workload.dependency_manifest_sha256,
        "evidence_class": workload.evidence_class,
        "entrypoint_bytecode_sha256": workload.entrypoint_bytecode_sha256,
        "entrypoint_code_sha256": workload.entrypoint_code_sha256,
        "entrypoint_module": workload.entrypoint_module,
        "entrypoint_qualified_name": workload.entrypoint_qualified_name,
        "evaluator_id": workload.evaluator_id,
        "evaluator_source_sha256": workload.evaluator_source_sha256,
        "rubric_sha256": workload.rubric_sha256,
        "schema_version": EVALUATOR_WORKLOAD_SCHEMA,
    }


@dataclass(frozen=True, init=False)
class EvaluatorWorkload:
    """Exact evaluator code, rubric, and dependency bytes retained for replay.

    This in-process workload is deliberately nondecisive.  Its callable can
    exercise all blind-batch and score-receipt machinery offline, but Python
    ambient globals prevent it from proving process isolation from the private
    arm mapping.  A future isolated runner must mint a distinct evidence class.
    """

    function: Callable[["BlindEvaluationItem"], Mapping[str, float]] = field(
        repr=False
    )
    evidence_class: str
    evaluator_id: str
    evaluator_source_bytes: bytes = field(repr=False)
    evaluator_source_sha256: str
    dependency_manifest_bytes: bytes = field(repr=False)
    dependency_manifest_sha256: str
    rubric_bytes: bytes = field(repr=False)
    rubric_sha256: str
    entrypoint_bytecode: bytes = field(repr=False)
    entrypoint_bytecode_sha256: str
    entrypoint_code_sha256: str
    entrypoint_module: str
    entrypoint_qualified_name: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("evaluator workloads must come from bind_evaluator_workload")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "EvaluatorWorkload":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("evaluator workload factory token is private")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("evaluator-workload factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(_evaluator_projection(value)))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if self.evidence_class != OFFLINE_IN_PROCESS_EVALUATOR:
            raise ValueError(
                "in-process evaluator workloads are offline/nondecisive only"
            )
        if type(self.evaluator_id) is not str or not self.evaluator_id:
            raise ValueError("evaluator workload needs a stable non-empty id")
        if type(self.evaluator_source_bytes) is not bytes or not self.evaluator_source_bytes:
            raise TypeError("evaluator source bytes were not retained exactly")
        if self.evaluator_source_bytes != bound_evaluator_source_bytes(self.function):
            raise ValueError("evaluator source bytes do not implement its entrypoint")
        if hashlib.sha256(self.evaluator_source_bytes).hexdigest() != require_sha256(
            self.evaluator_source_sha256, "evaluator source"
        ):
            raise ValueError("evaluator source bytes crossed their receipt")
        if (
            type(self.dependency_manifest_bytes) is not bytes
            or not self.dependency_manifest_bytes
            or hashlib.sha256(self.dependency_manifest_bytes).hexdigest()
            != require_sha256(
                self.dependency_manifest_sha256, "evaluator dependency manifest"
            )
        ):
            raise ValueError("evaluator dependency-manifest bytes crossed their receipt")
        if (
            type(self.rubric_bytes) is not bytes
            or not self.rubric_bytes
            or hashlib.sha256(self.rubric_bytes).hexdigest()
            != require_sha256(self.rubric_sha256, "evaluator rubric")
        ):
            raise ValueError("evaluator rubric bytes crossed their receipt")
        actual_bytecode, actual_code_sha256 = _entrypoint_identity(self.function)
        if (
            type(self.entrypoint_bytecode) is not bytes
            or self.entrypoint_bytecode != actual_bytecode
            or hashlib.sha256(self.entrypoint_bytecode).hexdigest()
            != require_sha256(
                self.entrypoint_bytecode_sha256, "evaluator entrypoint bytecode"
            )
            or actual_code_sha256
            != require_sha256(self.entrypoint_code_sha256, "evaluator entrypoint code")
            or self.entrypoint_module != self.function.__module__
            or self.entrypoint_qualified_name != self.function.__qualname__
        ):
            raise ValueError("evaluator callable crossed its exact bytecode identity")
        if canonical_sha256(_evaluator_projection(self)) != require_sha256(
            self.artifact_sha256, "evaluator workload"
        ):
            raise ValueError("evaluator workload receipt crossed retained bytes")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256

    @property
    def evaluator_contract_sha256(self) -> str:
        return self.artifact_sha256


def bind_evaluator_workload(
    function: Callable[["BlindEvaluationItem"], Mapping[str, float]],
    *,
    evaluator_id: str,
    evaluator_source_bytes: bytes,
    dependency_manifest_bytes: bytes,
    rubric_bytes: bytes,
) -> EvaluatorWorkload:
    source = _retained_bytes(evaluator_source_bytes, "evaluator source")
    if source != bound_evaluator_source_bytes(function):
        raise ValueError("evaluator source bytes must equal the bound entrypoint source")
    dependencies = _retained_bytes(
        dependency_manifest_bytes, "evaluator dependency manifest"
    )
    rubric = _retained_bytes(rubric_bytes, "evaluator rubric")
    bytecode, code_sha256 = _entrypoint_identity(function)
    return EvaluatorWorkload._create(
        _token=_FACTORY_TOKEN,
        function=function,
        evidence_class=OFFLINE_IN_PROCESS_EVALUATOR,
        evaluator_id=evaluator_id,
        evaluator_source_bytes=source,
        evaluator_source_sha256=hashlib.sha256(source).hexdigest(),
        dependency_manifest_bytes=dependencies,
        dependency_manifest_sha256=hashlib.sha256(dependencies).hexdigest(),
        rubric_bytes=rubric,
        rubric_sha256=hashlib.sha256(rubric).hexdigest(),
        entrypoint_bytecode=bytecode,
        entrypoint_bytecode_sha256=hashlib.sha256(bytecode).hexdigest(),
        entrypoint_code_sha256=code_sha256,
        entrypoint_module=function.__module__,
        entrypoint_qualified_name=function.__qualname__,
    )


def _blind_item_projection(item: "BlindEvaluationItem") -> dict[str, object]:
    return {
        "blind_item_id": item.blind_item_id,
        "decoded_content_sha256": item.decoded_content_sha256,
        "decoded_shape": (item.frames, item.height, item.width),
        "decoded_video_sha256": item.decoded_video_sha256,
        "prompt_sha256": item.prompt_sha256,
        "schema_version": BLIND_ITEM_SCHEMA,
    }


@dataclass(frozen=True, init=False)
class BlindEvaluationItem:
    """Scorer-visible payload.  It deliberately contains no case or arm address."""

    blind_item_id: str
    prompt_utf8_bytes: bytes = field(repr=False)
    prompt_sha256: str
    decoded_bytes: bytes = field(repr=False)
    decoded_content_sha256: str
    decoded_video_sha256: str
    frames: int
    height: int
    width: int
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("blind evaluation items must come from build_blind_batch")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "BlindEvaluationItem":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("blind-item factory token is private")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("blind-item factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_blind_item_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if type(self.blind_item_id) is not str or not self.blind_item_id.startswith(
            "vf001-blind-"
        ):
            raise ValueError("blind item id is malformed")
        if type(self.prompt_utf8_bytes) is not bytes or not self.prompt_utf8_bytes:
            raise TypeError("blind item must retain exact prompt UTF-8 bytes")
        try:
            prompt = self.prompt_utf8_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("blind prompt bytes are not UTF-8") from exc
        if not prompt:
            raise ValueError("blind prompt must not be empty")
        if hashlib.sha256(self.prompt_utf8_bytes).hexdigest() != require_sha256(
            self.prompt_sha256, "blind prompt"
        ):
            raise ValueError("blind prompt bytes crossed their receipt")
        if type(self.decoded_bytes) is not bytes or not self.decoded_bytes:
            raise TypeError("blind item must retain exact decoded video bytes")
        if hashlib.sha256(self.decoded_bytes).hexdigest() != require_sha256(
            self.decoded_content_sha256, "blind decoded content"
        ):
            raise ValueError("blind decoded bytes crossed their content receipt")
        require_sha256(self.decoded_video_sha256, "blind decoded video")
        if any(
            type(value) is not int or value <= 0
            for value in (self.frames, self.height, self.width)
        ):
            raise ValueError("blind decoded video shape is malformed")
        rebuilt = seal_decoded_video_artifact(
            self.decoded_bytes,
            frames=self.frames,
            height=self.height,
            width=self.width,
        )
        if (
            rebuilt.content_sha256 != self.decoded_content_sha256
            or rebuilt.receipt_sha256 != self.decoded_video_sha256
        ):
            raise ValueError("blind decoded video receipt crossed retained bytes/shape")
        if canonical_sha256(_blind_item_projection(self)) != require_sha256(
            self.artifact_sha256, "blind item"
        ):
            raise ValueError("blind item receipt crossed retained bytes")

    @property
    def prompt_text(self) -> str:
        return self.prompt_utf8_bytes.decode("utf-8")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def _blind_batch_projection(batch: "BlindBatch") -> dict[str, object]:
    return {
        "arm_order_seed": batch.arm_order_seed,
        "case_count": batch.case_count,
        "item_receipts": tuple(item.receipt_sha256 for item in batch.items),
        "schema_version": BLIND_BATCH_SCHEMA,
        "settings_sha256": batch.settings_sha256,
    }


@dataclass(frozen=True, init=False)
class BlindBatch:
    items: tuple[BlindEvaluationItem, ...]
    generation_settings: GenerationSettings = field(repr=False)
    arm_order_seed: int
    case_count: int
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("blind batches must come from build_blind_batch")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "BlindBatch":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("blind-batch factory token is private")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("blind-batch factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_blind_batch_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if self.arm_order_seed != BLIND_ARM_ORDER_SEED or self.case_count != 32:
            raise ValueError("blind batch crossed its frozen case/arm-order law")
        if not isinstance(self.generation_settings, GenerationSettings):
            raise TypeError("blind batch must retain exact GenerationSettings")
        self.generation_settings.__post_init__()
        if self.generation_settings.arm_order_seed != BLIND_ARM_ORDER_SEED:
            raise ValueError("blind batch GenerationSettings crossed the frozen arm-order seed")
        if (
            type(self.items) is not tuple
            or len(self.items) != 64
            or any(not isinstance(item, BlindEvaluationItem) for item in self.items)
        ):
            raise ValueError("blind batch must contain exactly 64 typed items")
        for item in self.items:
            item.assert_integrity()
        if len({item.blind_item_id for item in self.items}) != 64 or len(
            {item.receipt_sha256 for item in self.items}
        ) != 64:
            raise ValueError("blind batch contains duplicate items")
        require_sha256(self.settings_sha256, "blind batch settings")
        if canonical_sha256(_blind_batch_projection(self)) != require_sha256(
            self.artifact_sha256, "blind batch"
        ):
            raise ValueError("blind batch receipt crossed its exact item order")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256

    @property
    def settings_sha256(self) -> str:
        return self.generation_settings.digest

    @property
    def public_manifest_bytes(self) -> bytes:
        """Canonical scorer manifest; contains no case, group, seed, or arm label."""

        self.assert_integrity()
        return canonical_json_bytes(_blind_batch_projection(self))


def _validate_cases(
    cases: Iterable[GenerationCase],
    generation_settings: GenerationSettings,
) -> tuple[GenerationCase, ...]:
    if not isinstance(generation_settings, GenerationSettings):
        raise TypeError("blind cases require exact GenerationSettings")
    generation_settings.__post_init__()
    if generation_settings.arm_order_seed != BLIND_ARM_ORDER_SEED:
        raise ValueError("blind cases crossed the frozen arm-order seed")
    rows = tuple(cases)
    if len(rows) != 32 or any(not isinstance(case, GenerationCase) for case in rows):
        raise ValueError("blind scoring requires exactly 32 GenerationCase descriptors")
    for case in rows:
        case.__post_init__()
    ordered = tuple(sorted(rows, key=lambda case: case.digest))
    if (
        any(case.partition != "heldout" or case.initial_latent_sha256 is None for case in ordered)
        or len({case.case_id for case in ordered}) != 32
        or len({case.digest for case in ordered}) != 32
        or len({case.seed for case in ordered}) != 32
        or len({case.initial_latent_sha256 for case in ordered}) != 32
        or {case.settings_sha256 for case in ordered} != {generation_settings.digest}
        or any(
            case.seed
            != derive_case_seed(
                VF001_MASTER_SEED, case.prompt_id, case.replicate_index
            )
            for case in ordered
        )
    ):
        raise ValueError("blind case descriptors crossed held-out identity custody")
    groups: dict[str, list[GenerationCase]] = {}
    for case in ordered:
        groups.setdefault(case.prompt_group_id, []).append(case)
    if len(groups) != 16:
        raise ValueError("blind scoring requires 16 independent prompt groups")
    for group in groups.values():
        if (
            len(group) != 2
            or {case.replicate_index for case in group} != {0, 1}
            or len({(case.prompt_id, case.prompt_sha256) for case in group}) != 1
        ):
            raise ValueError("blind prompt group crossed its exact two-replicate case law")
    prompt_bindings: dict[str, set[tuple[str, str]]] = {}
    for case in ordered:
        prompt_bindings.setdefault(case.prompt_id, set()).add(
            (case.prompt_group_id, case.prompt_sha256)
        )
    if len(prompt_bindings) != 16 or any(
        len(bindings) != 1 for bindings in prompt_bindings.values()
    ):
        raise ValueError("blind prompt ids crossed independent prompt groups")
    return ordered


def _validate_private_prompts(
    cases: tuple[GenerationCase, ...], private_prompt_texts: Mapping[str, str]
) -> tuple[dict[str, str], bytes]:
    if not isinstance(private_prompt_texts, Mapping):
        raise TypeError("private prompt texts must be an exact prompt-id mapping")
    prompt_ids = {case.prompt_id for case in cases}
    if any(type(prompt_id) is not str for prompt_id in private_prompt_texts):
        raise TypeError("private prompt ids must be exact text")
    prompts = dict(private_prompt_texts)
    if set(prompts) != prompt_ids or any(type(prompt) is not str for prompt in prompts.values()):
        raise ValueError("private prompt texts crossed the exact held-out prompt roster")
    cases_by_prompt: dict[str, set[str]] = {}
    for case in cases:
        cases_by_prompt.setdefault(case.prompt_id, set()).add(case.prompt_sha256)
    for prompt_id, prompt in prompts.items():
        if not prompt or hashlib.sha256(prompt.encode("utf-8")).hexdigest() not in cases_by_prompt[
            prompt_id
        ]:
            raise ValueError("private prompt text crossed its GenerationCase receipt")
    return prompts, canonical_json_bytes(prompts)


def _validate_decoded_sources(
    cases: tuple[GenerationCase, ...],
    decoded_artifacts: Iterable[tuple[str, str, DecodedVideoArtifact]],
    arm_ids: tuple[str, str],
) -> tuple[tuple[str, str, DecodedVideoArtifact], ...]:
    if (
        type(arm_ids) is not tuple
        or len(arm_ids) != 2
        or len(set(arm_ids)) != 2
        or any(type(arm) is not str or not arm for arm in arm_ids)
    ):
        raise ValueError("blind scoring requires two unique internal arm ids")
    supplied = tuple(decoded_artifacts)
    rows: list[tuple[str, str, DecodedVideoArtifact]] = []
    for row in supplied:
        if type(row) is not tuple or len(row) != 3:
            raise TypeError("decoded artifact sources need (case_digest, arm_id, artifact)")
        case_digest, arm_id, artifact = row
        require_sha256(case_digest, "decoded artifact case")
        if type(arm_id) is not str or not isinstance(artifact, DecodedVideoArtifact):
            raise TypeError("decoded artifact source address is malformed")
        artifact.assert_integrity()
        rows.append((case_digest, arm_id, artifact))
    expected = {(case.digest, arm_id) for case in cases for arm_id in arm_ids}
    actual = [(case_digest, arm_id) for case_digest, arm_id, _artifact in rows]
    if len(rows) != 64 or len(set(actual)) != 64 or set(actual) != expected:
        raise ValueError("decoded artifacts have a missing or duplicate case/arm item")
    return tuple(sorted(rows, key=lambda row: (row[0], row[1])))


def _blind_sort_token(
    secret: bytes, case_digest: str, arm_id: str, artifact_sha256: str
) -> str:
    payload = canonical_json_bytes(
        {
            "arm_id": arm_id,
            "arm_order_seed": BLIND_ARM_ORDER_SEED,
            "case_digest": case_digest,
            "decoded_video_sha256": artifact_sha256,
            "domain": "vf001-blind-order",
        }
    )
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def _blind_item_id(secret: bytes, *, order_index: int, sort_token: str) -> str:
    payload = canonical_json_bytes(
        {
            "arm_order_seed": BLIND_ARM_ORDER_SEED,
            "domain": "vf001-blind-item-id",
            "order_index": order_index,
            "sort_token": sort_token,
        }
    )
    return "vf001-blind-" + hmac.new(secret, payload, hashlib.sha256).hexdigest()[:32]


def _mapping_hmac(secret: bytes, mapping_bytes: bytes) -> str:
    return hmac.new(
        secret,
        b"video-compression-private-blind-mapping\x00" + mapping_bytes,
        hashlib.sha256,
    ).hexdigest()


def _private_mapping_projection(mapping: "PrivateBlindMapping") -> dict[str, object]:
    return {
        "batch_sha256": mapping.batch_sha256,
        "mapping_hmac_sha256": mapping.mapping_hmac_sha256,
        "mapping_sha256": mapping.mapping_sha256,
        "private_prompt_bank_sha256": hashlib.sha256(
            mapping._private_prompt_bytes
        ).hexdigest(),
        "schema_version": PRIVATE_MAPPING_SCHEMA,
        "source_addresses": tuple(
            {
                "arm_id": arm_id,
                "case_digest": case_digest,
                "decoded_video_sha256": artifact.receipt_sha256,
            }
            for case_digest, arm_id, artifact in mapping._decoded_sources
        ),
        "source_case_digests": tuple(case.digest for case in mapping._cases),
    }


@dataclass(frozen=True, init=False)
class PrivateBlindMapping:
    """Custodian-only case/arm reveal table sealed independently with HMAC."""

    _mapping_bytes: bytes = field(repr=False)
    _cases: tuple[GenerationCase, ...] = field(repr=False)
    _private_prompt_bytes: bytes = field(repr=False)
    _decoded_sources: tuple[tuple[str, str, DecodedVideoArtifact], ...] = field(
        repr=False
    )
    batch_sha256: str
    mapping_sha256: str
    mapping_hmac_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("private blind mappings must come from build_blind_batch")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "PrivateBlindMapping":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("private-mapping factory token is private")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("private-mapping factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value, "artifact_sha256", canonical_sha256(_private_mapping_projection(value))
        )
        return value

    def _records(self, batch: BlindBatch) -> tuple[Mapping[str, Any], ...]:
        batch.assert_integrity()
        if type(self._mapping_bytes) is not bytes or not self._mapping_bytes:
            raise TypeError("private mapping bytes were not retained")
        payload = _exact_keys(
            parse_canonical_json(self._mapping_bytes),
            {"batch_sha256", "records", "schema_version"},
            "private blind mapping",
        )
        if (
            payload["schema_version"] != PRIVATE_MAPPING_SCHEMA
            or payload["batch_sha256"] != batch.receipt_sha256
            or self.batch_sha256 != batch.receipt_sha256
        ):
            raise ValueError("private mapping crossed the blind batch")
        records = payload["records"]
        if not isinstance(records, list) or len(records) != 64:
            raise ValueError("private mapping must contain every blind item")
        expected_keys = {
            "arm_id",
            "blind_item_id",
            "blind_item_sha256",
            "case_digest",
            "case_id",
            "decoded_video_sha256",
            "order_index",
            "prompt_group_id",
            "prompt_id",
            "replicate_index",
        }
        parsed = tuple(_exact_keys(row, expected_keys, "private mapping record") for row in records)
        if len({row["blind_item_id"] for row in parsed}) != 64 or len(
            {(row["case_digest"], row["arm_id"]) for row in parsed}
        ) != 64:
            raise ValueError("private mapping duplicated a blind item or case/arm")
        if [row["order_index"] for row in parsed] != list(range(64)):
            raise ValueError("private mapping order crossed the blind batch")
        return parsed

    def assert_structure(self, batch: BlindBatch) -> None:
        cases = _validate_cases(self._cases, batch.generation_settings)
        prompts_payload = parse_canonical_json(self._private_prompt_bytes)
        prompts, prompt_bytes = _validate_private_prompts(cases, prompts_payload)
        if prompt_bytes != self._private_prompt_bytes:
            raise ValueError("private prompt-bank bytes crossed")
        arm_values = tuple(sorted({row[1] for row in self._decoded_sources}))
        if len(arm_values) != 2:
            raise ValueError("private decoded sources crossed the two-arm law")
        arm_ids = (arm_values[0], arm_values[1])
        sources = _validate_decoded_sources(cases, self._decoded_sources, arm_ids)
        if sources != self._decoded_sources:
            raise ValueError("private decoded sources are not canonical")
        records = self._records(batch)
        if hashlib.sha256(self._mapping_bytes).hexdigest() != require_sha256(
            self.mapping_sha256, "private mapping"
        ):
            raise ValueError("private mapping bytes crossed their receipt")
        require_sha256(self.mapping_hmac_sha256, "private mapping HMAC")
        case_by_digest = {case.digest: case for case in cases}
        source_by_address = {
            (case_digest, arm_id): artifact
            for case_digest, arm_id, artifact in sources
        }
        item_by_id = {item.blind_item_id: item for item in batch.items}
        expected_addresses = set(source_by_address)
        actual_addresses: set[tuple[str, str]] = set()
        for record in records:
            case = case_by_digest.get(record["case_digest"])
            artifact = source_by_address.get((record["case_digest"], record["arm_id"]))
            item = item_by_id.get(record["blind_item_id"])
            if case is None or artifact is None or item is None:
                raise ValueError("private mapping introduced an unknown case/arm/item")
            actual_addresses.add((case.digest, record["arm_id"]))
            if (
                record["case_id"] != case.case_id
                or record["prompt_group_id"] != case.prompt_group_id
                or record["prompt_id"] != case.prompt_id
                or record["replicate_index"] != case.replicate_index
                or record["decoded_video_sha256"] != artifact.receipt_sha256
                or record["blind_item_sha256"] != item.receipt_sha256
                or record["order_index"] >= len(batch.items)
                or batch.items[record["order_index"]].receipt_sha256
                != item.receipt_sha256
                or item.prompt_utf8_bytes != prompts[case.prompt_id].encode("utf-8")
                or item.decoded_bytes != artifact.canonical_bytes
                or item.decoded_content_sha256 != artifact.content_sha256
                or item.decoded_video_sha256 != artifact.receipt_sha256
                or (item.frames, item.height, item.width)
                != (artifact.frames, artifact.height, artifact.width)
            ):
                raise ValueError("private mapping crossed retained case/prompt/video evidence")
        if actual_addresses != expected_addresses:
            raise ValueError("private mapping omitted or added a case/arm")
        if canonical_sha256(_private_mapping_projection(self)) != require_sha256(
            self.artifact_sha256, "private mapping artifact"
        ):
            raise ValueError("private mapping artifact receipt crossed")

    def assert_integrity(self, secret: bytes, batch: BlindBatch) -> None:
        key = _hmac_secret(secret)
        self.assert_structure(batch)
        if not hmac.compare_digest(
            self.mapping_hmac_sha256, _mapping_hmac(key, self._mapping_bytes)
        ):
            raise ValueError("private mapping HMAC verification failed")
        records = self._records(batch)
        source_by_address = {
            (case_digest, arm_id): artifact
            for case_digest, arm_id, artifact in self._decoded_sources
        }
        expected_order = sorted(
            source_by_address,
            key=lambda address: (
                _blind_sort_token(
                    key,
                    address[0],
                    address[1],
                    source_by_address[address].receipt_sha256,
                ),
                address,
            ),
        )
        for index, (record, address) in enumerate(zip(records, expected_order, strict=True)):
            artifact = source_by_address[address]
            token = _blind_sort_token(key, address[0], address[1], artifact.receipt_sha256)
            if (
                (record["case_digest"], record["arm_id"]) != address
                or record["blind_item_id"]
                != _blind_item_id(key, order_index=index, sort_token=token)
            ):
                raise ValueError("private mapping crossed the frozen secret shuffle")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def build_blind_batch(
    cases: Iterable[GenerationCase],
    private_prompt_texts: Mapping[str, str],
    decoded_artifacts: Iterable[tuple[str, str, DecodedVideoArtifact]],
    *,
    generation_settings: GenerationSettings,
    arm_ids: tuple[str, str],
    hmac_secret: bytes,
) -> tuple[BlindBatch, PrivateBlindMapping]:
    """Seal and shuffle the complete 32-case/two-arm scorer payload."""

    key = _hmac_secret(hmac_secret)
    case_rows = _validate_cases(cases, generation_settings)
    prompts, prompt_bytes = _validate_private_prompts(case_rows, private_prompt_texts)
    sources = _validate_decoded_sources(case_rows, decoded_artifacts, arm_ids)
    case_by_digest = {case.digest: case for case in case_rows}
    ordered_sources = sorted(
        sources,
        key=lambda row: (
            _blind_sort_token(key, row[0], row[1], row[2].receipt_sha256),
            row[0],
            row[1],
        ),
    )
    items = []
    record_rows = []
    for order_index, (case_digest, arm_id, artifact) in enumerate(ordered_sources):
        case = case_by_digest[case_digest]
        token = _blind_sort_token(key, case_digest, arm_id, artifact.receipt_sha256)
        blind_item_id = _blind_item_id(key, order_index=order_index, sort_token=token)
        prompt_utf8_bytes = prompts[case.prompt_id].encode("utf-8")
        item = BlindEvaluationItem._create(
            _token=_FACTORY_TOKEN,
            blind_item_id=blind_item_id,
            prompt_utf8_bytes=bytes(prompt_utf8_bytes),
            prompt_sha256=hashlib.sha256(prompt_utf8_bytes).hexdigest(),
            decoded_bytes=bytes(artifact.canonical_bytes),
            decoded_content_sha256=artifact.content_sha256,
            decoded_video_sha256=artifact.receipt_sha256,
            frames=artifact.frames,
            height=artifact.height,
            width=artifact.width,
        )
        items.append(item)
        record_rows.append(
            {
                "arm_id": arm_id,
                "blind_item_id": blind_item_id,
                "blind_item_sha256": item.receipt_sha256,
                "case_digest": case.digest,
                "case_id": case.case_id,
                "decoded_video_sha256": artifact.receipt_sha256,
                "order_index": order_index,
                "prompt_group_id": case.prompt_group_id,
                "prompt_id": case.prompt_id,
                "replicate_index": case.replicate_index,
            }
        )
    batch = BlindBatch._create(
        _token=_FACTORY_TOKEN,
        items=tuple(items),
        generation_settings=generation_settings,
        arm_order_seed=BLIND_ARM_ORDER_SEED,
        case_count=32,
    )
    mapping_bytes = canonical_json_bytes(
        {
            "batch_sha256": batch.receipt_sha256,
            "records": record_rows,
            "schema_version": PRIVATE_MAPPING_SCHEMA,
        }
    )
    mapping = PrivateBlindMapping._create(
        _token=_FACTORY_TOKEN,
        _mapping_bytes=mapping_bytes,
        _cases=case_rows,
        _private_prompt_bytes=prompt_bytes,
        _decoded_sources=sources,
        batch_sha256=batch.receipt_sha256,
        mapping_sha256=hashlib.sha256(mapping_bytes).hexdigest(),
        mapping_hmac_sha256=_mapping_hmac(key, mapping_bytes),
    )
    mapping.assert_integrity(key, batch)
    return batch, mapping


def _score_payload(raw_score_bytes: bytes) -> Mapping[str, Any]:
    value = _exact_keys(
        parse_canonical_json(raw_score_bytes),
        {
            "blind_item_sha256",
            "evaluator_workload_sha256",
            "rubric_sha256",
            "schema_version",
            "scores",
        },
        "raw blind score artifact",
    )
    if value["schema_version"] != BLIND_SCORE_SCHEMA:
        raise ValueError("raw blind score schema drifted")
    require_sha256(value["blind_item_sha256"], "raw blind-score item")
    require_sha256(value["evaluator_workload_sha256"], "raw blind-score evaluator")
    require_sha256(value["rubric_sha256"], "raw blind-score rubric")
    return value


def _score_values(raw_score_bytes: bytes) -> dict[str, float]:
    row = _exact_keys(
        _score_payload(raw_score_bytes)["scores"],
        set(QUALITY_METRICS),
        "blind evaluator score",
    )
    scores: dict[str, float] = {}
    for metric in QUALITY_METRICS:
        score = row[metric]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError("blind evaluator scores must be numeric")
        result = float(score)
        if not math.isfinite(result) or not 0.0 <= result <= 1.0:
            raise ValueError("blind evaluator scores must be finite and lie in [0, 1]")
        scores[metric] = result
    return scores


def _blind_score_projection(score: "BlindScoreArtifact") -> dict[str, object]:
    return {
        "blind_item_sha256": score.blind_item.receipt_sha256,
        "evaluator_workload_sha256": score.evaluator_workload_sha256,
        "raw_score_sha256": score.raw_score_sha256,
        "rubric_sha256": score.rubric_sha256,
        "schema_version": BLIND_SCORE_SCHEMA,
    }


@dataclass(frozen=True, init=False)
class BlindScoreArtifact:
    blind_item: BlindEvaluationItem
    evaluator_workload_sha256: str
    rubric_sha256: str
    raw_score_bytes: bytes = field(repr=False)
    raw_score_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("blind score artifacts must come from score_blind_batch")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "BlindScoreArtifact":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("blind-score factory token is private")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("blind-score factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_blind_score_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not isinstance(self.blind_item, BlindEvaluationItem):
            raise TypeError("blind score must retain its exact blind item")
        self.blind_item.assert_integrity()
        require_sha256(self.evaluator_workload_sha256, "blind score evaluator")
        require_sha256(self.rubric_sha256, "blind score rubric")
        if type(self.raw_score_bytes) is not bytes or not self.raw_score_bytes:
            raise TypeError("blind score must retain canonical raw score bytes")
        payload = _score_payload(self.raw_score_bytes)
        _score_values(self.raw_score_bytes)
        if (
            payload["blind_item_sha256"] != self.blind_item.receipt_sha256
            or payload["evaluator_workload_sha256"]
            != self.evaluator_workload_sha256
            or payload["rubric_sha256"] != self.rubric_sha256
        ):
            raise ValueError("raw blind score crossed its item/evaluator/rubric")
        if hashlib.sha256(self.raw_score_bytes).hexdigest() != require_sha256(
            self.raw_score_sha256, "raw blind score"
        ):
            raise ValueError("raw blind score bytes crossed their receipt")
        if canonical_sha256(_blind_score_projection(self)) != require_sha256(
            self.artifact_sha256, "blind score artifact"
        ):
            raise ValueError("blind score artifact receipt crossed")

    @property
    def blind_item_id(self) -> str:
        return self.blind_item.blind_item_id

    @property
    def scores(self) -> Mapping[str, float]:
        return MappingProxyType(_score_values(self.raw_score_bytes))

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def _score_batch_projection(score_batch: "BlindScoreBatch") -> dict[str, object]:
    return {
        "blind_batch_sha256": score_batch.blind_batch.receipt_sha256,
        "evaluator_workload_sha256": score_batch.evaluator_workload.receipt_sha256,
        "schema_version": BLIND_SCORE_BATCH_SCHEMA,
        "score_receipts": tuple(score.receipt_sha256 for score in score_batch.scores),
    }


@dataclass(frozen=True, init=False)
class BlindScoreBatch:
    blind_batch: BlindBatch
    evaluator_workload: EvaluatorWorkload
    scores: tuple[BlindScoreArtifact, ...]
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("blind score batches must come from score_blind_batch")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "BlindScoreBatch":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("blind-score-batch factory token is private")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("blind-score-batch factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "artifact_sha256",
            canonical_sha256(_score_batch_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not isinstance(self.blind_batch, BlindBatch) or not isinstance(
            self.evaluator_workload, EvaluatorWorkload
        ):
            raise TypeError("blind score batch must retain its batch and evaluator")
        self.blind_batch.assert_integrity()
        self.evaluator_workload.assert_integrity()
        if (
            type(self.scores) is not tuple
            or len(self.scores) != 64
            or any(not isinstance(score, BlindScoreArtifact) for score in self.scores)
        ):
            raise ValueError("blind score batch must contain exactly 64 scores")
        for score in self.scores:
            score.assert_integrity()
        if tuple(score.blind_item_id for score in self.scores) != tuple(
            item.blind_item_id for item in self.blind_batch.items
        ):
            raise ValueError("blind score batch omitted, duplicated, or reordered an item")
        if any(
            score.evaluator_workload_sha256 != self.evaluator_workload.receipt_sha256
            or score.rubric_sha256 != self.evaluator_workload.rubric_sha256
            for score in self.scores
        ):
            raise ValueError("blind score crossed its exact evaluator workload")
        if canonical_sha256(_score_batch_projection(self)) != require_sha256(
            self.artifact_sha256, "blind score batch"
        ):
            raise ValueError("blind score-batch receipt crossed")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def score_blind_batch(
    evaluator_workload: EvaluatorWorkload, blind_batch: BlindBatch
) -> BlindScoreBatch:
    """Run the frozen evaluator once on every opaque item and retain raw bytes."""

    if not isinstance(evaluator_workload, EvaluatorWorkload):
        raise TypeError("blind scoring requires a factory-bound evaluator workload")
    if not isinstance(blind_batch, BlindBatch):
        raise TypeError("blind scoring requires a factory-bound blind batch")
    evaluator_workload.assert_integrity()
    blind_batch.assert_integrity()
    scores = []
    for item in blind_batch.items:
        raw_score_bytes = canonical_json_bytes(
            {
                "blind_item_sha256": item.receipt_sha256,
                "evaluator_workload_sha256": evaluator_workload.receipt_sha256,
                "rubric_sha256": evaluator_workload.rubric_sha256,
                "schema_version": BLIND_SCORE_SCHEMA,
                "scores": evaluator_workload.function(item),
            }
        )
        _score_values(raw_score_bytes)
        scores.append(
            BlindScoreArtifact._create(
                _token=_FACTORY_TOKEN,
                blind_item=item,
                evaluator_workload_sha256=evaluator_workload.receipt_sha256,
                rubric_sha256=evaluator_workload.rubric_sha256,
                raw_score_bytes=raw_score_bytes,
                raw_score_sha256=hashlib.sha256(raw_score_bytes).hexdigest(),
            )
        )
    evaluator_workload.assert_integrity()
    blind_batch.assert_integrity()
    return BlindScoreBatch._create(
        _token=_FACTORY_TOKEN,
        blind_batch=blind_batch,
        evaluator_workload=evaluator_workload,
        scores=tuple(scores),
    )


def _quality_projection(record: "QualityRecord") -> dict[str, object]:
    return {
        "arm_id": record.arm_id,
        "blind_batch_sha256": record.blind_batch_sha256,
        "blind_item_sha256": record.blind_item_sha256,
        "blind_score_batch_sha256": record.blind_score_batch_sha256,
        "case_digest": record.case_digest,
        "case_id": record.case_id,
        "evaluator_contract_sha256": record.evaluator_contract_sha256,
        "mapping_hmac_sha256": record.mapping_hmac_sha256,
        "output_sha256": record.output_sha256,
        "private_mapping_sha256": record.private_mapping_sha256,
        "prompt_group_id": record.prompt_group_id,
        "raw_score_sha256": record.raw_score_sha256,
        "rubric_sha256": record.rubric_sha256,
        "schema_version": QUALITY_RECORD_SCHEMA,
        "scores": dict(record.scores),
    }


@dataclass(frozen=True, init=False)
class QualityRecord:
    """Unblinded quality evidence.  Construction is possible only after HMAC reveal."""

    case_id: str
    case_digest: str
    prompt_group_id: str
    arm_id: str
    output_sha256: str
    evaluator_contract_sha256: str
    rubric_sha256: str
    scores: Mapping[str, float]
    blind_batch_sha256: str
    blind_score_batch_sha256: str
    blind_item_sha256: str
    raw_score_sha256: str
    private_mapping_sha256: str
    mapping_hmac_sha256: str
    score_receipt_sha256: str
    blind_item: BlindEvaluationItem = field(repr=False)
    blind_score: BlindScoreArtifact = field(repr=False)
    score_batch: BlindScoreBatch = field(repr=False)
    private_mapping: PrivateBlindMapping = field(repr=False)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("quality records must come from unblind_quality_records")

    @classmethod
    def _create(cls, *, _token: object, **fields: object) -> "QualityRecord":
        if _token is not _FACTORY_TOKEN:
            raise TypeError("quality-record factory token is private")
        expected = set(cls.__dataclass_fields__) - {"score_receipt_sha256"}
        if set(fields) != expected:
            raise ValueError("quality-record factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            if name == "scores":
                if not isinstance(item, Mapping):
                    raise TypeError("quality-record scores must be a mapping")
                item = MappingProxyType(
                    {str(key): float(score) for key, score in item.items()}
                )
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "score_receipt_sha256",
            canonical_sha256(_quality_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if any(
            type(value) is not str or not value
            for value in (self.case_id, self.prompt_group_id, self.arm_id)
        ):
            raise ValueError("unblinded quality record is unaddressed")
        for name in (
            "case_digest",
            "output_sha256",
            "evaluator_contract_sha256",
            "rubric_sha256",
            "blind_batch_sha256",
            "blind_score_batch_sha256",
            "blind_item_sha256",
            "raw_score_sha256",
            "private_mapping_sha256",
            "mapping_hmac_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if not isinstance(self.blind_item, BlindEvaluationItem) or not isinstance(
            self.blind_score, BlindScoreArtifact
        ):
            raise TypeError("quality record must retain its blind item and raw score")
        if not isinstance(self.score_batch, BlindScoreBatch) or not isinstance(
            self.private_mapping, PrivateBlindMapping
        ):
            raise TypeError("quality record must retain its score bank and private mapping")
        self.blind_item.assert_integrity()
        self.blind_score.assert_integrity()
        self.score_batch.assert_integrity()
        self.private_mapping.assert_structure(self.score_batch.blind_batch)
        records = {
            row["blind_item_id"]: row
            for row in self.private_mapping._records(self.score_batch.blind_batch)
        }
        mapping = records.get(self.blind_item.blind_item_id)
        if mapping is None:
            raise ValueError("quality record blind item is absent from the private mapping")
        scores = _score_values(self.blind_score.raw_score_bytes)
        if (
            self.blind_score.blind_item.receipt_sha256 != self.blind_item.receipt_sha256
            or self.blind_score not in self.score_batch.scores
            or self.case_id != mapping["case_id"]
            or self.case_digest != mapping["case_digest"]
            or self.prompt_group_id != mapping["prompt_group_id"]
            or self.arm_id != mapping["arm_id"]
            or self.output_sha256 != mapping["decoded_video_sha256"]
            or self.evaluator_contract_sha256
            != self.score_batch.evaluator_workload.receipt_sha256
            or self.rubric_sha256 != self.score_batch.evaluator_workload.rubric_sha256
            or dict(self.scores) != scores
            or self.blind_batch_sha256 != self.score_batch.blind_batch.receipt_sha256
            or self.blind_score_batch_sha256 != self.score_batch.receipt_sha256
            or self.blind_item_sha256 != self.blind_item.receipt_sha256
            or self.raw_score_sha256 != self.blind_score.raw_score_sha256
            or self.private_mapping_sha256 != self.private_mapping.receipt_sha256
            or self.mapping_hmac_sha256 != self.private_mapping.mapping_hmac_sha256
        ):
            raise ValueError("quality record crossed batch/score/evaluator/unblinding evidence")
        if canonical_sha256(_quality_projection(self)) != require_sha256(
            self.score_receipt_sha256, "quality score receipt"
        ):
            raise ValueError("quality record receipt crossed its exact provenance")

    @property
    def receipt_sha256(self) -> str:
        return self.score_receipt_sha256


def unblind_quality_records(
    blind_batch: BlindBatch,
    private_mapping: PrivateBlindMapping,
    score_batch: BlindScoreBatch,
    *,
    hmac_secret: bytes,
) -> tuple[QualityRecord, ...]:
    """Verify the complete blind chain, then and only then reveal case/arm labels."""

    if not isinstance(blind_batch, BlindBatch):
        raise TypeError("unblinding requires a factory-bound blind batch")
    if not isinstance(private_mapping, PrivateBlindMapping):
        raise TypeError("unblinding requires a factory-bound private mapping")
    if not isinstance(score_batch, BlindScoreBatch):
        raise TypeError("unblinding requires a factory-bound blind score batch")
    blind_batch.assert_integrity()
    score_batch.assert_integrity()
    if score_batch.blind_batch.receipt_sha256 != blind_batch.receipt_sha256:
        raise ValueError("unblinding score bank crossed the supplied blind batch")
    private_mapping.assert_integrity(hmac_secret, blind_batch)
    records = {
        row["blind_item_id"]: row for row in private_mapping._records(blind_batch)
    }
    quality = []
    for score in score_batch.scores:
        mapping = records[score.blind_item_id]
        quality.append(
            QualityRecord._create(
                _token=_FACTORY_TOKEN,
                case_id=mapping["case_id"],
                case_digest=mapping["case_digest"],
                prompt_group_id=mapping["prompt_group_id"],
                arm_id=mapping["arm_id"],
                output_sha256=mapping["decoded_video_sha256"],
                evaluator_contract_sha256=score_batch.evaluator_workload.receipt_sha256,
                rubric_sha256=score_batch.evaluator_workload.rubric_sha256,
                scores=score.scores,
                blind_batch_sha256=blind_batch.receipt_sha256,
                blind_score_batch_sha256=score_batch.receipt_sha256,
                blind_item_sha256=score.blind_item.receipt_sha256,
                raw_score_sha256=score.raw_score_sha256,
                private_mapping_sha256=private_mapping.receipt_sha256,
                mapping_hmac_sha256=private_mapping.mapping_hmac_sha256,
                blind_item=score.blind_item,
                blind_score=score,
                score_batch=score_batch,
                private_mapping=private_mapping,
            )
        )
    result = tuple(sorted(quality, key=lambda row: (row.arm_id, row.case_id)))
    if len(result) != 64 or len({(row.case_digest, row.arm_id) for row in result}) != 64:
        raise ValueError("unblinding omitted or duplicated a case/arm score")
    return result
