"""Metadata-only adapter for the first admissible Motif-Video 2B target.

Importing this module never imports Diffusers, Torch, or Hub clients.  It binds
the exact checkpoint topology found in the pinned public config and fails if a
future config silently changes the scientific address space.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping

from ..contracts import ConditioningBranch, ModuleKind, Stage
from ..custody import canonical_sha256, require_sha256
from .base import HookSite, ModelTopology, ProcessorSite, TOPOLOGY_REGISTRY_SCHEMA


MOTIF_MODEL_ID = "Motif-Technologies/Motif-Video-2B"
MOTIF_CHECKPOINT_REVISION = "6748a1f5861a859aca13b30a0c65dd6f9942ca35"
MOTIF_DIFFUSERS_REVISION = "a3608b512ed7248499a44c61d954965ed9bdae4d"
MOTIF_TRANSFORMER_CONFIG_BYTES = 619
MOTIF_TRANSFORMER_CONFIG_SHA256 = "ae36bb6064de6a352611660cf09968b785e6566026c4ab380b8f32f1c74457ea"
MOTIF_TRANSFORMER_SOURCE_PATH = "src/diffusers/models/transformers/transformer_motif_video.py"
MOTIF_TRANSFORMER_SOURCE_BYTES = 41_610
MOTIF_TRANSFORMER_SOURCE_SHA256 = "67658ccec6b5b057206f9e76e755ec3e727c098a5f539d11ebbcc751d17bc5b4"
MOTIF_TRANSFORMER_SOURCE_STRUCTURE_SHA256 = (
    "e2f2eabf0b995b4bc4ec87cb1f581d5671f93c8deb61024856b3adc7d201efb3"
)
MOTIF_STATIC_TOPOLOGY_EVIDENCE = "pinned_static_source_contract"
MOTIF_STATIC_TOPOLOGY_SCHEMA = "video-compression/motif-static-topology-contract/v1"
MOTIF_EXPECTED_HOOK_SITES = 352
MOTIF_EXPECTED_NAMED_MODULE_PATHS = 316
MOTIF_EXPECTED_PROCESSOR_SITES = 52
# Filled from the versioned ModelTopology.registry_projection, never a caller label.
MOTIF_TOPOLOGY_REGISTRY_SHA256 = "72f1635f0910e43367f338245332517630d9c2ff2ac38e7fe0e3de81ffb849a5"

_MOTIF_TOPOLOGY_FACTORY_TOKEN = object()
_MOTIF_STATIC_SEAL_FACTORY_TOKEN = object()
_STATIC_LIMITATIONS = (
    "no_checkpoint_bytes_verified",
    "no_model_instantiated",
    "no_named_modules_runtime_traversal",
    "no_processor_wrapper_installed",
    "no_hook_firing_observed",
    "no_tensor_execution",
)

EXPECTED_CONFIG: dict[str, Any] = {
    "_class_name": "MotifVideoTransformer3DModel",
    "_diffusers_version": "0.36.0",
    "_library": "diffusers",
    "attention_head_dim": 128,
    "enable_text_cross_attention_dual": False,
    "enable_text_cross_attention_single": True,
    "image_embed_dim": 1152,
    "in_channels": 33,
    "mlp_ratio": 4.0,
    "norm_type": "layer_norm",
    "num_attention_heads": 12,
    "num_decoder_layers": 8,
    "num_layers": 12,
    "num_single_layers": 24,
    "out_channels": 16,
    "patch_size": 2,
    "patch_size_t": 1,
    "qk_norm": "rms_norm",
    "rope_axes_dim": [16, 56, 56],
    "rope_theta": 10000.0,
    "text_embed_dim": 2560,
}


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Motif config key: {key}")
        result[key] = value
    return result


def _parse_json_object(data: bytes, *, label: str) -> dict[str, Any]:
    if type(data) is not bytes or not data:
        raise TypeError(f"{label} must be retained non-empty bytes")
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token: {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not strict UTF-8 JSON") from exc
    if type(value) is not dict:
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _validate_expected_config(config: Mapping[str, Any]) -> None:
    actual = dict(config)
    mismatches = {
        key: {"expected": expected, "actual": config.get(key)}
        for key, expected in EXPECTED_CONFIG.items()
        if config.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Motif transformer config drifted: {mismatches}")
    if set(actual) != set(EXPECTED_CONFIG):
        raise ValueError("Motif transformer config keys drifted")


def _transformer_source_structure(source_bytes: bytes) -> dict[str, object]:
    try:
        source = source_bytes.decode("utf-8")
        tree = ast.parse(source)
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise ValueError("Motif transformer source is not parseable UTF-8 Python") from exc
    classes = frozenset(
        node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    )
    required_classes = frozenset(
        {
            "MotifVideoAttnProcessor2_0",
            "MotifVideoCrossAttnProcessor2_0",
            "MotifVideoAttention",
            "MotifVideoCrossAttention",
            "MotifVideoTransformer3DModel",
        }
    )
    if not required_classes <= classes:
        raise ValueError("Motif transformer source lost required attention classes")
    dispatch_calls = source.count("hidden_states = dispatch_attention_fn(")
    pre_flatten_sites = source.count("hidden_states = hidden_states.flatten(2, 3)")
    if dispatch_calls != 2 or pre_flatten_sites != 2:
        raise ValueError("Motif post-attention/pre-flatten source law drifted")
    if source.find("hidden_states = dispatch_attention_fn(") > source.find(
        "hidden_states = hidden_states.flatten(2, 3)"
    ):
        raise ValueError("Motif attention flattening crossed its dispatch")
    return {
        "dispatch_attention_call_count": dispatch_calls,
        "post_dispatch_pre_flatten_site_count": pre_flatten_sites,
        "required_class_names": tuple(sorted(required_classes)),
        "schema_version": "video-compression/motif-transformer-source-structure/v1",
    }


class Motif2BTopology(ModelTopology):
    """Exact stage/module map for the pinned Motif checkpoint."""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("Motif topology must be derived from exact pinned config bytes")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "Motif2BTopology":
        if token is not _MOTIF_TOPOLOGY_FACTORY_TOKEN:
            raise TypeError("Motif topology factory token crossed")
        expected = set(ModelTopology.__dataclass_fields__)
        if set(fields) != expected:
            raise ValueError("Motif topology factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "_factory_token", token)
        ModelTopology.__post_init__(value)
        return value

    def assert_static_integrity(self) -> None:
        if getattr(self, "_factory_token", None) is not _MOTIF_TOPOLOGY_FACTORY_TOKEN:
            raise TypeError("Motif topology did not come from its raw-byte factory")
        ModelTopology.__post_init__(self)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        config_byte_sha256: str,
    ) -> "Motif2BTopology":
        del config, config_byte_sha256
        raise TypeError(
            "caller mappings and digest labels are not evidence; use "
            "from_pinned_config_bytes"
        )

    @classmethod
    def from_pinned_config_bytes(cls, config_bytes: bytes) -> "Motif2BTopology":
        """Derive the address space only after hashing the retained raw bytes."""

        if type(config_bytes) is not bytes:
            raise TypeError("Motif transformer config must be raw bytes")
        if len(config_bytes) != MOTIF_TRANSFORMER_CONFIG_BYTES:
            raise ValueError("Motif transformer config byte length drifted")
        if hashlib.sha256(config_bytes).hexdigest() != MOTIF_TRANSFORMER_CONFIG_SHA256:
            raise ValueError("Motif transformer config byte receipt drifted")
        config = _parse_json_object(config_bytes, label="Motif transformer config")
        _validate_expected_config(config)

        heads = int(config["num_attention_heads"])
        dual = int(config["num_layers"])
        single_total = int(config["num_single_layers"])
        decoder = int(config["num_decoder_layers"])
        single_encoder = single_total - decoder
        sites: list[HookSite] = []
        processor_sites: list[ProcessorSite] = []

        for index in range(dual):
            base = f"transformer_blocks.{index}"
            sites.extend(
                (
                    HookSite(
                        base,
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.BLOCK,
                        tensor_role="video_module_output",
                        tuple_index=0,
                        record_name=f"{base}::video_output",
                    ),
                    HookSite(
                        base,
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.BLOCK,
                        tensor_role="text_module_output",
                        tuple_index=1,
                        record_name=f"{base}::text_output",
                    ),
                    HookSite(
                        f"{base}.attn.to_q",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.QUERY,
                        heads,
                        tensor_role="query_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.to_k",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.KEY,
                        heads,
                        tensor_role="key_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.to_v",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.VALUE,
                        heads,
                        tensor_role="value_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.add_q_proj",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.QUERY,
                        heads,
                        tensor_role="query_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.add_k_proj",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.KEY,
                        heads,
                        tensor_role="key_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.add_v_proj",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.VALUE,
                        heads,
                        tensor_role="value_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.to_out.0",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.PRE_O_HEADS,
                        heads,
                        capture="input",
                        tensor_role="pre_o_head_concat",
                        tuple_index=0,
                    ),
                    HookSite(
                        f"{base}.attn.to_add_out",
                        Stage.DUAL_STREAM,
                        index,
                        ModuleKind.PRE_O_HEADS,
                        heads,
                        capture="input",
                        tensor_role="pre_o_head_concat",
                        tuple_index=0,
                    ),
                    HookSite(f"{base}.ff", Stage.DUAL_STREAM, index, ModuleKind.MLP),
                    HookSite(f"{base}.ff_context", Stage.DUAL_STREAM, index, ModuleKind.MLP),
                )
            )
            processor_sites.append(
                ProcessorSite(
                    f"{base}.attn::post_sdpa_heads",
                    f"{base}.attn",
                    Stage.DUAL_STREAM,
                    index,
                    ModuleKind.PRE_O_HEADS,
                    heads,
                    "post_sdpa_pre_flatten_heads",
                )
            )

        for index in range(single_total):
            stage = Stage.SINGLE_STREAM if index < single_encoder else Stage.DECODER
            stage_index = index if stage is Stage.SINGLE_STREAM else index - single_encoder
            base = f"single_transformer_blocks.{index}"
            sites.extend(
                (
                    HookSite(
                        base,
                        stage,
                        stage_index,
                        ModuleKind.BLOCK,
                        tensor_role="video_module_output",
                        tuple_index=0,
                        record_name=f"{base}::video_output",
                    ),
                    HookSite(
                        base,
                        stage,
                        stage_index,
                        ModuleKind.BLOCK,
                        tensor_role="text_module_output",
                        tuple_index=1,
                        record_name=f"{base}::text_output",
                    ),
                    HookSite(
                        f"{base}.attn.to_q",
                        stage,
                        stage_index,
                        ModuleKind.QUERY,
                        heads,
                        tensor_role="query_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.to_k",
                        stage,
                        stage_index,
                        ModuleKind.KEY,
                        heads,
                        tensor_role="key_head_concat",
                    ),
                    HookSite(
                        f"{base}.attn.to_v",
                        stage,
                        stage_index,
                        ModuleKind.VALUE,
                        heads,
                        tensor_role="value_head_concat",
                    ),
                    HookSite(f"{base}.proj_mlp", stage, stage_index, ModuleKind.MLP),
                )
            )
            processor_sites.append(
                ProcessorSite(
                    f"{base}.attn::post_sdpa_heads",
                    f"{base}.attn",
                    stage,
                    stage_index,
                    ModuleKind.PRE_O_HEADS,
                    heads,
                    "post_sdpa_pre_flatten_heads",
                )
            )
            if stage is Stage.SINGLE_STREAM:
                sites.extend(
                    (
                        HookSite(
                            f"{base}.cross_attn.to_q",
                            stage,
                            stage_index,
                            ModuleKind.QUERY,
                            heads,
                            tensor_role="query_head_concat",
                        ),
                        HookSite(
                            f"{base}.cross_attn.to_k",
                            stage,
                            stage_index,
                            ModuleKind.KEY,
                            heads,
                            tensor_role="key_head_concat",
                        ),
                        HookSite(
                            f"{base}.cross_attn.to_v",
                            stage,
                            stage_index,
                            ModuleKind.VALUE,
                            heads,
                            tensor_role="value_head_concat",
                        ),
                        HookSite(
                            f"{base}.cross_attn.to_out.0",
                            stage,
                            stage_index,
                            ModuleKind.PRE_O_HEADS,
                            heads,
                            capture="input",
                            tensor_role="pre_o_head_concat",
                            tuple_index=0,
                        ),
                    )
                )
                processor_sites.append(
                    ProcessorSite(
                        f"{base}.cross_attn::post_sdpa_heads",
                        f"{base}.cross_attn",
                        stage,
                        stage_index,
                        ModuleKind.PRE_O_HEADS,
                        heads,
                        "post_sdpa_pre_flatten_heads",
                    )
                )

        return cls._create(
            _MOTIF_TOPOLOGY_FACTORY_TOKEN,
            model_id=MOTIF_MODEL_ID,
            checkpoint_revision=MOTIF_CHECKPOINT_REVISION,
            implementation_revision=MOTIF_DIFFUSERS_REVISION,
            sites=tuple(sites),
            processor_sites=tuple(processor_sites),
        )

    @staticmethod
    def branch_from_guidance_identifier(identifier: str) -> ConditioningBranch:
        mapping = {
            "pred_cond": ConditioningBranch.CONDITIONAL,
            "pred_uncond": ConditioningBranch.UNCONDITIONAL,
        }
        try:
            return mapping[str(identifier)]
        except KeyError as exc:
            raise ValueError(f"unknown Motif guidance branch: {identifier}") from exc


@dataclass(frozen=True, init=False)
class MotifStaticTopologySeal:
    """Static source/config evidence that deliberately carries no runtime authority."""

    topology: Motif2BTopology
    config_byte_length: int
    config_sha256: str
    transformer_source_byte_length: int
    transformer_source_sha256: str
    source_structure_sha256: str
    registry_schema: str
    registry_sha256: str
    hook_site_count: int
    named_module_path_count: int
    processor_site_count: int
    evidence_class: str
    limitations: tuple[str, ...]
    runtime_gate_satisfied: bool
    receipt_sha256: str
    _factory_token: object = field(repr=False, compare=False)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("static topology seals must come from seal_motif_static_topology")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "MotifStaticTopologySeal":
        if token is not _MOTIF_STATIC_SEAL_FACTORY_TOKEN:
            raise TypeError("static-topology seal factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"receipt_sha256", "_factory_token"}
        if set(fields) != expected:
            raise ValueError("static-topology seal fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "_factory_token", token)
        object.__setattr__(value, "receipt_sha256", value._expected_receipt_sha256())
        value.assert_integrity()
        return value

    def _projection(self) -> dict[str, object]:
        return {
            "checkpoint_revision": self.topology.checkpoint_revision,
            "config": {
                "bytes": self.config_byte_length,
                "sha256": self.config_sha256,
            },
            "evidence_class": self.evidence_class,
            "hook_site_count": self.hook_site_count,
            "implementation_revision": self.topology.implementation_revision,
            "limitations": self.limitations,
            "model_id": self.topology.model_id,
            "named_module_path_count": self.named_module_path_count,
            "processor_site_count": self.processor_site_count,
            "registry_schema": self.registry_schema,
            "registry_sha256": self.registry_sha256,
            "runtime_gate_satisfied": self.runtime_gate_satisfied,
            "schema_version": MOTIF_STATIC_TOPOLOGY_SCHEMA,
            "source_structure_sha256": self.source_structure_sha256,
            "transformer_source": {
                "bytes": self.transformer_source_byte_length,
                "path": MOTIF_TRANSFORMER_SOURCE_PATH,
                "sha256": self.transformer_source_sha256,
            },
        }

    def _expected_receipt_sha256(self) -> str:
        return canonical_sha256(self._projection())

    @property
    def may_support_static_readiness(self) -> bool:
        self.assert_integrity()
        return True

    def assert_integrity(self) -> None:
        if getattr(self, "_factory_token", None) is not _MOTIF_STATIC_SEAL_FACTORY_TOKEN:
            raise TypeError("static topology seal did not come from its source-byte factory")
        if type(self.topology) is not Motif2BTopology:
            raise TypeError("static seal crossed its Motif topology type")
        self.topology.assert_static_integrity()
        if self.topology.registry_sha256 != self.registry_sha256:
            raise ValueError("static seal topology crossed its registry receipt")
        if (
            self.config_byte_length != MOTIF_TRANSFORMER_CONFIG_BYTES
            or self.config_sha256 != MOTIF_TRANSFORMER_CONFIG_SHA256
            or self.transformer_source_byte_length != MOTIF_TRANSFORMER_SOURCE_BYTES
            or self.transformer_source_sha256 != MOTIF_TRANSFORMER_SOURCE_SHA256
        ):
            raise ValueError("static seal crossed pinned source/config identity")
        if self.registry_schema != TOPOLOGY_REGISTRY_SCHEMA:
            raise ValueError("static seal topology registry schema drifted")
        if self.registry_sha256 != MOTIF_TOPOLOGY_REGISTRY_SHA256:
            raise ValueError("static seal topology registry drifted")
        if (
            self.hook_site_count
            != len(self.topology.sites)
            or self.hook_site_count != MOTIF_EXPECTED_HOOK_SITES
            or self.named_module_path_count != len(self.topology.named_module_paths)
            or self.named_module_path_count != MOTIF_EXPECTED_NAMED_MODULE_PATHS
            or self.processor_site_count != len(self.topology.processor_sites)
            or self.processor_site_count != MOTIF_EXPECTED_PROCESSOR_SITES
        ):
            raise ValueError("static seal topology cardinalities drifted")
        if self.evidence_class != MOTIF_STATIC_TOPOLOGY_EVIDENCE:
            raise ValueError("static seal evidence class drifted")
        if self.limitations != _STATIC_LIMITATIONS or self.runtime_gate_satisfied is not False:
            raise ValueError("static seal attempted to claim runtime authority")
        if self.source_structure_sha256 != MOTIF_TRANSFORMER_SOURCE_STRUCTURE_SHA256:
            raise ValueError("Motif source structure receipt drifted")
        if self._expected_receipt_sha256() != require_sha256(
            self.receipt_sha256, "Motif static topology seal"
        ):
            raise ValueError("static topology seal receipt crossed")


def seal_motif_static_topology(
    *,
    config_bytes: bytes,
    transformer_source_bytes: bytes,
) -> MotifStaticTopologySeal:
    """Verify pinned public bytes without loading a model or importing Torch."""

    topology = Motif2BTopology.from_pinned_config_bytes(config_bytes)
    if type(transformer_source_bytes) is not bytes:
        raise TypeError("Motif transformer source must be raw bytes")
    retained_source = bytes(transformer_source_bytes)
    if len(retained_source) != MOTIF_TRANSFORMER_SOURCE_BYTES:
        raise ValueError("Motif transformer source byte length drifted")
    if hashlib.sha256(retained_source).hexdigest() != MOTIF_TRANSFORMER_SOURCE_SHA256:
        raise ValueError("Motif transformer source byte receipt drifted")
    source_structure = _transformer_source_structure(retained_source)
    return MotifStaticTopologySeal._create(
        _MOTIF_STATIC_SEAL_FACTORY_TOKEN,
        topology=topology,
        config_byte_length=len(config_bytes),
        config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        transformer_source_byte_length=len(retained_source),
        transformer_source_sha256=hashlib.sha256(retained_source).hexdigest(),
        source_structure_sha256=canonical_sha256(source_structure),
        registry_schema=TOPOLOGY_REGISTRY_SCHEMA,
        registry_sha256=topology.registry_sha256,
        hook_site_count=len(topology.sites),
        named_module_path_count=len(topology.named_module_paths),
        processor_site_count=len(topology.processor_sites),
        evidence_class=MOTIF_STATIC_TOPOLOGY_EVIDENCE,
        limitations=_STATIC_LIMITATIONS,
        runtime_gate_satisfied=False,
    )
