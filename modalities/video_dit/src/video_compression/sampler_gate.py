"""Static, no-spend custody gate for Motif's sampler and APG contract.

This module deliberately does not import Diffusers, Transformers, Torch, or a
Hub client.  It can bind already-retained public source/config bytes and derive
the candidate VF-001 execution contract, but it cannot attest that the pinned
packages realize that contract.  Runtime parity remains a separate, false
gate until a sealed runner executes the exact dependency lock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import struct
from typing import Any, Mapping

from .adapters.motif import (
    MOTIF_CHECKPOINT_REVISION,
    MOTIF_DIFFUSERS_REVISION,
    MOTIF_MODEL_ID,
)
from .custody import canonical_json_bytes, canonical_sha256, require_sha256
from .hooks import SCHEDULER_SEQUENCE_HASH_SCHEMA, scheduler_sequence_sha256


SAMPLER_STATIC_SCHEMA = "video-compression/motif-sampler-static-contract/v1"
SAMPLER_STATIC_EVIDENCE_CLASS = "static_candidate_execution_contract"
SAMPLER_SYNTHETIC_TEST_EVIDENCE_CLASS = "synthetic_test_candidate_contract"
F32_SEQUENCE_HASH_SCHEMA = "raw-contiguous-ieee754-binary32-little-endian/no-prefix/v1"

MOTIF_MODEL_INDEX_BYTES = 559
MOTIF_MODEL_INDEX_SHA256 = "00b8eb550ec9988567a56a9cde64389b2fc13923682f68d465bdc031b06385b1"
MOTIF_SCHEDULER_CONFIG_BYTES = 260
MOTIF_SCHEDULER_CONFIG_SHA256 = "dfc7fba0096c3ae4a175f5ac5864567279a765e0aee60823da77b22bf5b69bc1"
MOTIF_GUIDER_CONFIG_BYTES = 406
MOTIF_GUIDER_CONFIG_SHA256 = "5a6f00be62908979e4ba14f844fc07dbf974492784d79e637a5f5ddc6a96f6d9"
MOTIF_PIPELINE_SOURCE_BYTES = 36_117
MOTIF_PIPELINE_SOURCE_SHA256 = "be75261dabbde21c027983b50742c71b8612519be47280dc382c47e593ecd113"
MOTIF_FLOW_MATCH_SOURCE_BYTES = 26_979
MOTIF_FLOW_MATCH_SOURCE_SHA256 = "8b96f25a6170480fb02decb58904e026250d6d68be5de8a7b8785b4c721e9d80"
MOTIF_APG_SOURCE_BYTES = 10_595
MOTIF_APG_SOURCE_SHA256 = "55eb631e9a50c1f8ade9239ab6f36426b48a7cb9314331729f6de5081e1458ce"

MOTIF_STEPS = 50
MOTIF_FRAMES = 121
MOTIF_HEIGHT = 736
MOTIF_WIDTH = 1_280
MOTIF_VIDEO_SEQUENCE_LENGTH = 114_080
MOTIF_CALCULATED_MU = 19.767083333333332
MOTIF_INPUT_SIGMA_LAW = (
    "numpy.linspace(1.0,1/num_inference_steps,num_inference_steps)->float32"
)
MOTIF_TIMESTEPS_F32LE_SHA256 = "31ebda467cc491a850ba78123f7ab57115fb5cd392162a5fc2c6159a007502fa"
MOTIF_SIGMAS_F32LE_SHA256 = "666bc202916fd5391e9ee0fab7c1235f6114c0d4f83906e1e681b76d5fce9764"
MOTIF_TIMESTEPS_F64LE_SHA256 = "cb7dbc6896c1b151cf789edfd087e274cc4c2224b6968d1c7c6479d4f7438882"
MOTIF_SIGMAS_F64LE_SHA256 = "89f15521be85a23901ca6bf126c27783ca8a3a84dfda740ef8330217d5fbda51"


class SamplerStaticGateError(ValueError):
    """The retained bytes do not prove the frozen static contract."""


@dataclass(frozen=True)
class _ByteIdentity:
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError("source identity needs a positive byte count")
        require_sha256(self.sha256, "source identity")


@dataclass(frozen=True)
class _ExpectedSources:
    model_index: _ByteIdentity
    scheduler_config: _ByteIdentity
    guider_config: _ByteIdentity
    pipeline_source: _ByteIdentity
    flow_match_source: _ByteIdentity
    apg_source: _ByteIdentity


_PRODUCTION_SOURCES = _ExpectedSources(
    model_index=_ByteIdentity(MOTIF_MODEL_INDEX_BYTES, MOTIF_MODEL_INDEX_SHA256),
    scheduler_config=_ByteIdentity(
        MOTIF_SCHEDULER_CONFIG_BYTES, MOTIF_SCHEDULER_CONFIG_SHA256
    ),
    guider_config=_ByteIdentity(MOTIF_GUIDER_CONFIG_BYTES, MOTIF_GUIDER_CONFIG_SHA256),
    pipeline_source=_ByteIdentity(
        MOTIF_PIPELINE_SOURCE_BYTES, MOTIF_PIPELINE_SOURCE_SHA256
    ),
    flow_match_source=_ByteIdentity(
        MOTIF_FLOW_MATCH_SOURCE_BYTES, MOTIF_FLOW_MATCH_SOURCE_SHA256
    ),
    apg_source=_ByteIdentity(MOTIF_APG_SOURCE_BYTES, MOTIF_APG_SOURCE_SHA256),
)


_EXPECTED_MODEL_INDEX: dict[str, Any] = {
    "_class_name": "MotifVideoPipeline",
    "_diffusers_version": "0.35.2",
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "T5Gemma2Encoder"],
    "tokenizer": ["transformers", "GemmaTokenizer"],
    "transformer": ["diffusers", "MotifVideoTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"],
    "feature_extractor": ["transformers", "SiglipImageProcessor"],
    "guider": ["diffusers", "AdaptiveProjectedGuidance"],
}
_EXPECTED_SCHEDULER_CONFIG: dict[str, Any] = {
    "_class_name": "DPMSolverMultistepScheduler",
    "_diffusers_version": "0.36.0",
    "algorithm_type": "dpmsolver++",
    "flow_shift": 15.0,
    "num_train_timesteps": 1_000,
    "prediction_type": "flow_prediction",
    "solver_order": 2,
    "use_flow_sigmas": True,
}
_EXPECTED_GUIDER_CONFIG: dict[str, Any] = {
    "_class_name": "AdaptiveProjectedGuidance",
    "_diffusers_version": "0.39.0.dev0",
    "adaptive_projected_guidance_momentum": 0.1,
    "adaptive_projected_guidance_norm_dim": [-1, -2, -4],
    "adaptive_projected_guidance_rescale": 12.0,
    "enabled": True,
    "eta": 1.0,
    "guidance_rescale": 0.0,
    "guidance_scale": 8.0,
    "start": 0.0,
    "stop": 1.0,
    "use_original_formulation": True,
}

_PIPELINE_MARKERS = (
    "sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)",
    'self.scheduler.config.get("base_image_seq_len", 256)',
    'self.scheduler.config.get("max_image_seq_len", 4096)',
    'self.scheduler.config.get("base_shift", 0.5)',
    'self.scheduler.config.get("max_shift", 1.15)',
    "sigmas=sigmas,\n            mu=mu,",
    "for i, t in enumerate(timesteps):",
    "for guider_state_batch in guider_state:",
    "noise_pred = self.transformer(",
    "latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]",
)

_FLOW_MATCH_MARKERS = (
    "shift: float = 1.0,",
    "use_dynamic_shifting: bool = False,",
    "sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)",
    "prev_sample = sample + dt * model_output",
)
_APG_MARKERS = (
    '_input_predictions = ["pred_cond", "pred_uncond"]',
    "tuple_indices = [0] if self.num_conditions == 1 else [0, 1]",
    "new_average = self.momentum * self.running_average",
    "normalized_update = diff_orthogonal + eta * diff_parallel",
)

_RECEIPT_FACTORY_TOKEN = object()


def _strict_json_object(raw: bytes, label: str) -> dict[str, Any]:
    if type(raw) is not bytes:
        raise TypeError(f"{label} bytes must be exact bytes")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise SamplerStaticGateError(f"{label} contains duplicate JSON key: {key}")
            value[key] = item
        return value

    def reject_constant(token: str) -> None:
        raise SamplerStaticGateError(f"{label} contains non-finite JSON number: {token}")

    try:
        decoded = raw.decode("utf-8")
        value = json.loads(
            decoded,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except UnicodeDecodeError as exc:
        raise SamplerStaticGateError(f"{label} is not UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise SamplerStaticGateError(f"{label} is not strict JSON") from exc
    if type(value) is not dict:
        raise SamplerStaticGateError(f"{label} must be a JSON object")
    return value


def _verify_bytes(raw: bytes, expected: _ByteIdentity, label: str) -> str:
    if type(raw) is not bytes:
        raise TypeError(f"{label} must be exact bytes")
    if len(raw) != expected.size_bytes:
        raise SamplerStaticGateError(f"{label} byte count drifted")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected.sha256:
        raise SamplerStaticGateError(f"{label} digest drifted")
    return digest


def _require_exact_json(
    raw: bytes,
    expected: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    actual = _strict_json_object(raw, label)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise SamplerStaticGateError(f"{label} semantic contract drifted")
    return actual


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _candidate_sequences() -> tuple[tuple[float, ...], tuple[float, ...]]:
    # This is the exact result of the pinned pipeline's float64 linspace,
    # FlowMatch's float32 cast, and its default shift=1 no-op transform.
    input_sigmas = tuple(_float32(1.0 - index / MOTIF_STEPS) for index in range(MOTIF_STEPS))
    timesteps = tuple(_float32(sigma * 1_000.0) for sigma in input_sigmas)
    sigmas = (*input_sigmas, _float32(0.0))
    return timesteps, sigmas


def _raw_f32le_sha256(values: tuple[float, ...]) -> str:
    return hashlib.sha256(b"".join(struct.pack("<f", value) for value in values)).hexdigest()


_CANDIDATE_TIMESTEPS, _CANDIDATE_SIGMAS = _candidate_sequences()
if (
    _raw_f32le_sha256(_CANDIDATE_TIMESTEPS) != MOTIF_TIMESTEPS_F32LE_SHA256
    or _raw_f32le_sha256(_CANDIDATE_SIGMAS) != MOTIF_SIGMAS_F32LE_SHA256
    or scheduler_sequence_sha256(_CANDIDATE_TIMESTEPS) != MOTIF_TIMESTEPS_F64LE_SHA256
    or scheduler_sequence_sha256(_CANDIDATE_SIGMAS) != MOTIF_SIGMAS_F64LE_SHA256
):
    raise RuntimeError("Motif static scheduler derivation crossed its frozen hashes")


def _receipt_projection(receipt: "MotifSamplerStaticReceipt") -> dict[str, Any]:
    return {
        name: getattr(receipt, name)
        for name in receipt.__dataclass_fields__
        if name not in {"_factory_token", "receipt_sha256"}
    }


@dataclass(frozen=True, init=False)
class MotifSamplerStaticReceipt:
    """Immutable static evidence with explicitly zero runtime authority."""

    schema_version: str
    evidence_class: str
    model_id: str
    checkpoint_revision: str
    implementation_revision: str
    source_receipts: tuple[tuple[str, int, str], ...]
    loader_selected_scheduler_class: str
    scheduler_config_declared_class: str
    scheduler_config_solver_order: int
    effective_scheduler_order: int
    scheduler_config_flow_shift: float
    effective_shift: float
    use_dynamic_shifting: bool
    mu_applied: bool
    inert_scheduler_config_fields: tuple[str, ...]
    steps: int
    frames: int
    height: int
    width: int
    latent_frames: int
    latent_height: int
    latent_width: int
    packed_latent_frames: int
    packed_latent_height: int
    packed_latent_width: int
    video_sequence_length: int
    calculated_mu: float
    input_sigma_law: str
    input_sigma_count: int
    candidate_timestep_count: int
    candidate_sigma_count: int
    f32_sequence_hash_schema: str
    candidate_timesteps_f32le_sha256: str
    candidate_sigmas_f32le_sha256: str
    f64_sequence_hash_schema: str
    candidate_timesteps_f64le_sha256: str
    candidate_sigmas_f64le_sha256: str
    guider_class: str
    apg_parameters: tuple[tuple[str, Any], ...]
    apg_conditions_per_step: int
    transformer_forward_calls_per_step: int
    transformer_forward_calls_total: int
    static_candidate_identified: bool
    runtime_parity_passed: bool
    readiness_authority: str
    receipt_sha256: str
    _factory_token: object = field(repr=False, compare=False)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "MotifSamplerStaticReceipt must come from seal_motif_sampler_static_contract"
        )

    @classmethod
    def _create(cls, token: object, **fields: Any) -> "MotifSamplerStaticReceipt":
        if token is not _RECEIPT_FACTORY_TOKEN:
            raise TypeError("sampler static receipt factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"_factory_token", "receipt_sha256"}
        if set(fields) != expected:
            raise ValueError("sampler static receipt factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "_factory_token", token)
        object.__setattr__(value, "receipt_sha256", canonical_sha256(_receipt_projection(value)))
        value.assert_integrity()
        return value

    @property
    def may_mint_readiness(self) -> bool:
        self.assert_integrity()
        return False

    @property
    def may_support_static_readiness(self) -> bool:
        self.assert_integrity()
        return (
            self.evidence_class == SAMPLER_STATIC_EVIDENCE_CLASS
            and self.static_candidate_identified is True
            and self.runtime_parity_passed is False
        )

    def as_mapping(self) -> dict[str, Any]:
        self.assert_integrity()
        return {**_receipt_projection(self), "receipt_sha256": self.receipt_sha256}

    def assert_integrity(self) -> None:
        if self._factory_token is not _RECEIPT_FACTORY_TOKEN:
            raise TypeError("sampler static receipt did not come from its factory")
        exact = {
            "schema_version": SAMPLER_STATIC_SCHEMA,
            "model_id": MOTIF_MODEL_ID,
            "checkpoint_revision": MOTIF_CHECKPOINT_REVISION,
            "implementation_revision": MOTIF_DIFFUSERS_REVISION,
            "loader_selected_scheduler_class": "FlowMatchEulerDiscreteScheduler",
            "scheduler_config_declared_class": "DPMSolverMultistepScheduler",
            "scheduler_config_solver_order": 2,
            "effective_scheduler_order": 1,
            "scheduler_config_flow_shift": 15.0,
            "effective_shift": 1.0,
            "use_dynamic_shifting": False,
            "mu_applied": False,
            "inert_scheduler_config_fields": (
                "algorithm_type",
                "flow_shift",
                "prediction_type",
                "solver_order",
                "use_flow_sigmas",
            ),
            "steps": MOTIF_STEPS,
            "frames": MOTIF_FRAMES,
            "height": MOTIF_HEIGHT,
            "width": MOTIF_WIDTH,
            "latent_frames": 31,
            "latent_height": 92,
            "latent_width": 160,
            "packed_latent_frames": 31,
            "packed_latent_height": 46,
            "packed_latent_width": 80,
            "video_sequence_length": MOTIF_VIDEO_SEQUENCE_LENGTH,
            "calculated_mu": MOTIF_CALCULATED_MU,
            "input_sigma_law": MOTIF_INPUT_SIGMA_LAW,
            "input_sigma_count": 50,
            "candidate_timestep_count": 50,
            "candidate_sigma_count": 51,
            "f32_sequence_hash_schema": F32_SEQUENCE_HASH_SCHEMA,
            "candidate_timesteps_f32le_sha256": MOTIF_TIMESTEPS_F32LE_SHA256,
            "candidate_sigmas_f32le_sha256": MOTIF_SIGMAS_F32LE_SHA256,
            "f64_sequence_hash_schema": SCHEDULER_SEQUENCE_HASH_SCHEMA,
            "candidate_timesteps_f64le_sha256": MOTIF_TIMESTEPS_F64LE_SHA256,
            "candidate_sigmas_f64le_sha256": MOTIF_SIGMAS_F64LE_SHA256,
            "guider_class": "AdaptiveProjectedGuidance",
            "apg_parameters": (
                ("adaptive_projected_guidance_momentum", 0.1),
                ("adaptive_projected_guidance_norm_dim", (-1, -2, -4)),
                ("adaptive_projected_guidance_rescale", 12.0),
                ("enabled", True),
                ("eta", 1.0),
                ("guidance_rescale", 0.0),
                ("guidance_scale", 8.0),
                ("start", 0.0),
                ("stop", 1.0),
                ("use_original_formulation", True),
            ),
            "apg_conditions_per_step": 2,
            "transformer_forward_calls_per_step": 2,
            "transformer_forward_calls_total": 100,
            "static_candidate_identified": True,
            "runtime_parity_passed": False,
            "readiness_authority": "none",
        }
        for name, expected in exact.items():
            if getattr(self, name) != expected or type(getattr(self, name)) is not type(expected):
                raise SamplerStaticGateError(f"sampler static receipt field drifted: {name}")
        if self.evidence_class not in {
            SAMPLER_STATIC_EVIDENCE_CLASS,
            SAMPLER_SYNTHETIC_TEST_EVIDENCE_CLASS,
        }:
            raise SamplerStaticGateError("sampler static receipt evidence class drifted")
        if type(self.source_receipts) is not tuple or tuple(
            sorted(self.source_receipts)
        ) != self.source_receipts:
            raise SamplerStaticGateError("sampler source receipts are not canonical")
        if len(self.source_receipts) != 6 or len({row[0] for row in self.source_receipts}) != 6:
            raise SamplerStaticGateError("sampler source receipt roster drifted")
        for row in self.source_receipts:
            if (
                type(row) is not tuple
                or len(row) != 3
                or type(row[0]) is not str
                or not row[0]
                or type(row[1]) is not int
                or row[1] <= 0
            ):
                raise SamplerStaticGateError("sampler source receipt is malformed")
            require_sha256(row[2], f"sampler source receipt {row[0]}")
        if self.evidence_class == SAMPLER_STATIC_EVIDENCE_CLASS:
            expected_source_receipts = tuple(
                sorted(
                    (
                        (
                            "guider/guider_config.json",
                            MOTIF_GUIDER_CONFIG_BYTES,
                            MOTIF_GUIDER_CONFIG_SHA256,
                        ),
                        (
                            "model_index.json",
                            MOTIF_MODEL_INDEX_BYTES,
                            MOTIF_MODEL_INDEX_SHA256,
                        ),
                        (
                            "src/diffusers/guiders/adaptive_projected_guidance.py",
                            MOTIF_APG_SOURCE_BYTES,
                            MOTIF_APG_SOURCE_SHA256,
                        ),
                        (
                            "src/diffusers/pipelines/motif_video/pipeline_motif_video.py",
                            MOTIF_PIPELINE_SOURCE_BYTES,
                            MOTIF_PIPELINE_SOURCE_SHA256,
                        ),
                        (
                            "src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py",
                            MOTIF_FLOW_MATCH_SOURCE_BYTES,
                            MOTIF_FLOW_MATCH_SOURCE_SHA256,
                        ),
                        (
                            "scheduler/scheduler_config.json",
                            MOTIF_SCHEDULER_CONFIG_BYTES,
                            MOTIF_SCHEDULER_CONFIG_SHA256,
                        ),
                    )
                )
            )
            if self.source_receipts != expected_source_receipts:
                raise SamplerStaticGateError(
                    "sampler production source receipts crossed pinned identities"
                )
        if not math.isfinite(self.calculated_mu):
            raise SamplerStaticGateError("calculated scheduler mu is non-finite")
        if canonical_sha256(_receipt_projection(self)) != require_sha256(
            self.receipt_sha256, "sampler static receipt"
        ):
            raise SamplerStaticGateError("sampler static receipt crossed its evidence")


def _seal_sampler_static_contract(
    *,
    model_index_bytes: bytes,
    scheduler_config_bytes: bytes,
    guider_config_bytes: bytes,
    pipeline_source_bytes: bytes,
    flow_match_scheduler_source_bytes: bytes,
    apg_source_bytes: bytes,
    expected_sources: _ExpectedSources,
) -> MotifSamplerStaticReceipt:
    if type(expected_sources) is not _ExpectedSources:
        raise TypeError("sampler source identities must be typed")
    source_rows = (
        (
            "guider/guider_config.json",
            len(guider_config_bytes) if type(guider_config_bytes) is bytes else -1,
            _verify_bytes(guider_config_bytes, expected_sources.guider_config, "guider config"),
        ),
        (
            "model_index.json",
            len(model_index_bytes) if type(model_index_bytes) is bytes else -1,
            _verify_bytes(model_index_bytes, expected_sources.model_index, "model index"),
        ),
        (
            "src/diffusers/guiders/adaptive_projected_guidance.py",
            len(apg_source_bytes) if type(apg_source_bytes) is bytes else -1,
            _verify_bytes(apg_source_bytes, expected_sources.apg_source, "APG source"),
        ),
        (
            "src/diffusers/pipelines/motif_video/pipeline_motif_video.py",
            len(pipeline_source_bytes) if type(pipeline_source_bytes) is bytes else -1,
            _verify_bytes(pipeline_source_bytes, expected_sources.pipeline_source, "pipeline source"),
        ),
        (
            "src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py",
            len(flow_match_scheduler_source_bytes)
            if type(flow_match_scheduler_source_bytes) is bytes
            else -1,
            _verify_bytes(
                flow_match_scheduler_source_bytes,
                expected_sources.flow_match_source,
                "FlowMatch scheduler source",
            ),
        ),
        (
            "scheduler/scheduler_config.json",
            len(scheduler_config_bytes) if type(scheduler_config_bytes) is bytes else -1,
            _verify_bytes(
                scheduler_config_bytes, expected_sources.scheduler_config, "scheduler config"
            ),
        ),
    )

    model_index = _require_exact_json(model_index_bytes, _EXPECTED_MODEL_INDEX, "model index")
    scheduler_config = _require_exact_json(
        scheduler_config_bytes, _EXPECTED_SCHEDULER_CONFIG, "scheduler config"
    )
    guider_config = _require_exact_json(guider_config_bytes, _EXPECTED_GUIDER_CONFIG, "guider config")

    loader_scheduler = model_index["scheduler"][1]
    declared_scheduler = scheduler_config["_class_name"]
    if loader_scheduler != "FlowMatchEulerDiscreteScheduler":
        raise SamplerStaticGateError("model-index loader scheduler is not FlowMatchEuler")
    if declared_scheduler != "DPMSolverMultistepScheduler":
        raise SamplerStaticGateError("scheduler config no longer exposes the DPM class mismatch")
    if loader_scheduler == declared_scheduler:
        raise SamplerStaticGateError("loader/config scheduler mismatch was not resolved")

    try:
        source_text = pipeline_source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SamplerStaticGateError("pipeline source is not UTF-8") from exc
    for marker in _PIPELINE_MARKERS:
        if source_text.count(marker) != 1:
            raise SamplerStaticGateError(f"pipeline execution marker drifted: {marker}")
    try:
        flow_match_source_text = flow_match_scheduler_source_bytes.decode("utf-8")
        apg_source_text = apg_source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SamplerStaticGateError("scheduler or APG source is not UTF-8") from exc
    for marker in _FLOW_MATCH_MARKERS:
        if flow_match_source_text.count(marker) != 1:
            raise SamplerStaticGateError(f"FlowMatch execution marker drifted: {marker}")
    for marker in _APG_MARKERS:
        expected_count = 2 if marker.startswith("tuple_indices =") else 1
        if apg_source_text.count(marker) != expected_count:
            raise SamplerStaticGateError(f"APG execution marker drifted: {marker}")

    latent_frames = (MOTIF_FRAMES - 1) // 4 + 1
    latent_height = MOTIF_HEIGHT // 8
    latent_width = MOTIF_WIDTH // 8
    packed_latent_frames = latent_frames // 1
    packed_latent_height = latent_height // 2
    packed_latent_width = latent_width // 2
    sequence_length = packed_latent_frames * packed_latent_height * packed_latent_width
    if sequence_length != MOTIF_VIDEO_SEQUENCE_LENGTH:
        raise RuntimeError("Motif candidate shape no longer yields 114080 tokens")
    slope = (1.15 - 0.5) / (4096 - 256)
    calculated_mu = sequence_length * slope + (0.5 - slope * 256)
    if calculated_mu != MOTIF_CALCULATED_MU:
        raise RuntimeError("Motif candidate mu derivation drifted")

    apg_parameters = tuple(
        (key, tuple(value) if isinstance(value, list) else value)
        for key, value in sorted(guider_config.items())
        if not key.startswith("_")
    )
    if guider_config["enabled"] is not True or not (
        guider_config["start"] == 0.0 and guider_config["stop"] == 1.0
    ):
        raise SamplerStaticGateError("APG is not enabled across all fifty steps")

    return MotifSamplerStaticReceipt._create(
        _RECEIPT_FACTORY_TOKEN,
        schema_version=SAMPLER_STATIC_SCHEMA,
        evidence_class=(
            SAMPLER_STATIC_EVIDENCE_CLASS
            if expected_sources == _PRODUCTION_SOURCES
            else SAMPLER_SYNTHETIC_TEST_EVIDENCE_CLASS
        ),
        model_id=MOTIF_MODEL_ID,
        checkpoint_revision=MOTIF_CHECKPOINT_REVISION,
        implementation_revision=MOTIF_DIFFUSERS_REVISION,
        source_receipts=tuple(sorted(source_rows)),
        loader_selected_scheduler_class=loader_scheduler,
        scheduler_config_declared_class=declared_scheduler,
        scheduler_config_solver_order=scheduler_config["solver_order"],
        effective_scheduler_order=1,
        scheduler_config_flow_shift=scheduler_config["flow_shift"],
        effective_shift=1.0,
        use_dynamic_shifting=False,
        mu_applied=False,
        inert_scheduler_config_fields=(
            "algorithm_type",
            "flow_shift",
            "prediction_type",
            "solver_order",
            "use_flow_sigmas",
        ),
        steps=MOTIF_STEPS,
        frames=MOTIF_FRAMES,
        height=MOTIF_HEIGHT,
        width=MOTIF_WIDTH,
        latent_frames=latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        packed_latent_frames=packed_latent_frames,
        packed_latent_height=packed_latent_height,
        packed_latent_width=packed_latent_width,
        video_sequence_length=sequence_length,
        calculated_mu=calculated_mu,
        input_sigma_law=MOTIF_INPUT_SIGMA_LAW,
        input_sigma_count=len(_CANDIDATE_TIMESTEPS),
        candidate_timestep_count=len(_CANDIDATE_TIMESTEPS),
        candidate_sigma_count=len(_CANDIDATE_SIGMAS),
        f32_sequence_hash_schema=F32_SEQUENCE_HASH_SCHEMA,
        candidate_timesteps_f32le_sha256=_raw_f32le_sha256(_CANDIDATE_TIMESTEPS),
        candidate_sigmas_f32le_sha256=_raw_f32le_sha256(_CANDIDATE_SIGMAS),
        f64_sequence_hash_schema=SCHEDULER_SEQUENCE_HASH_SCHEMA,
        candidate_timesteps_f64le_sha256=scheduler_sequence_sha256(_CANDIDATE_TIMESTEPS),
        candidate_sigmas_f64le_sha256=scheduler_sequence_sha256(_CANDIDATE_SIGMAS),
        guider_class=model_index["guider"][1],
        apg_parameters=apg_parameters,
        apg_conditions_per_step=2,
        transformer_forward_calls_per_step=2,
        transformer_forward_calls_total=MOTIF_STEPS * 2,
        static_candidate_identified=True,
        runtime_parity_passed=False,
        readiness_authority="none",
    )


def seal_motif_sampler_static_contract(
    *,
    model_index_bytes: bytes,
    scheduler_config_bytes: bytes,
    guider_config_bytes: bytes,
    pipeline_source_bytes: bytes,
    flow_match_scheduler_source_bytes: bytes,
    apg_source_bytes: bytes,
) -> MotifSamplerStaticReceipt:
    """Bind only the exact pinned public bytes; never perform or attest runtime work."""

    return _seal_sampler_static_contract(
        model_index_bytes=model_index_bytes,
        scheduler_config_bytes=scheduler_config_bytes,
        guider_config_bytes=guider_config_bytes,
        pipeline_source_bytes=pipeline_source_bytes,
        flow_match_scheduler_source_bytes=flow_match_scheduler_source_bytes,
        apg_source_bytes=apg_source_bytes,
        expected_sources=_PRODUCTION_SOURCES,
    )
