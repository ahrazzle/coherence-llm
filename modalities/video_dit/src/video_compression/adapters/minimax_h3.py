"""Static, metadata-only topology for the pinned MiniMax-H3 base release.

Importing this module never imports Torch, Diffusers, Hub clients, or network
code.  The public H3 checkpoint is one packed single-stream transformer: two
text-token refiner blocks followed by fifty omni blocks.  All fifty-two
attention processors expose 56 post-SDPA heads of width 128.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from ..contracts import ModuleKind, Stage
from .base import HookSite, ModelTopology, ProcessorSite


H3_MODEL_ID = "MiniMaxAI/MiniMax-H3"
H3_CHECKPOINT_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
H3_DIFFUSERS_REVISION = "119c339551f68ea523b9f204120b929e56342421"
H3_TRANSFORMER_CONFIG_BYTES = 546
H3_TRANSFORMER_CONFIG_SHA256 = (
    "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae"
)
H3_TRANSFORMER_SOURCE_PATH = (
    "src/diffusers/models/transformers/transformer_minimax_h3.py"
)
H3_TRANSFORMER_SOURCE_BYTES = 32_991
H3_TRANSFORMER_SOURCE_SHA256 = (
    "1926b1bc15a5bebda05e3dc8cde1b3955d56641ba7f8f9d6e90c8f78c66ae30c"
)
H3_LICENSE_BYTES = 17_604
H3_LICENSE_SHA256 = (
    "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"
)
H3_README_BYTES = 38_406
H3_README_SHA256 = (
    "f0116a90332496bdfcc827320c603a26b849c73bf804f2674d03682fbbd2334a"
)
H3_FL2VA_REPOSITORY_BYTES = 144_051_182_625
H3_MAIN_BLOCKS = 50
H3_REFINER_BLOCKS = 2
H3_ATTENTION_SITES = H3_MAIN_BLOCKS + H3_REFINER_BLOCKS
H3_HEADS_PER_SITE = 56
H3_HEAD_DIM = 128
H3_MAIN_HEAD_ADDRESSES = H3_MAIN_BLOCKS * H3_HEADS_PER_SITE
H3_ALL_HEAD_ADDRESSES = H3_ATTENTION_SITES * H3_HEADS_PER_SITE
H3_STATIC_EVIDENCE_CLASS = "pinned_public_config_and_source_bytes_no_weights"

EXPECTED_CONFIG: dict[str, Any] = {
    "_class_name": "MiniMaxH3Transformer3DModel",
    "_diffusers_version": "0.36.0.dev0",
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "patch_size": [1, 2, 2],
    "text_dim": 5120,
    "freq_dim": 256,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "qk_norm_eps": 1e-05,
    "final_norm_eps": 1e-05,
}

_FACTORY_TOKEN = object()


def _strict_object(data: bytes) -> dict[str, Any]:
    if type(data) is not bytes:
        raise TypeError("H3 transformer config must be retained raw bytes")

    def pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in rows:
            if key in result:
                raise ValueError(f"duplicate H3 config key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite H3 JSON token: {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("H3 transformer config is not strict UTF-8 JSON") from exc
    if type(value) is not dict:
        raise ValueError("H3 transformer config must be one JSON object")
    return value


def _site_rows(
    module_name: str, *, layer_index: int
) -> tuple[tuple[HookSite, ...], ProcessorSite]:
    stage = Stage.SINGLE_STREAM
    hooks = (
        HookSite(module_name, stage, layer_index, ModuleKind.SELF_ATTENTION),
        HookSite(
            f"{module_name}.to_q",
            stage,
            layer_index,
            ModuleKind.QUERY,
            H3_HEADS_PER_SITE,
            tensor_role="query_head_concat",
        ),
        HookSite(
            f"{module_name}.to_k",
            stage,
            layer_index,
            ModuleKind.KEY,
            H3_HEADS_PER_SITE,
            tensor_role="key_head_concat",
        ),
        HookSite(
            f"{module_name}.to_v",
            stage,
            layer_index,
            ModuleKind.VALUE,
            H3_HEADS_PER_SITE,
            tensor_role="value_head_concat",
        ),
        HookSite(
            f"{module_name}.to_out.0",
            stage,
            layer_index,
            ModuleKind.SELF_ATTENTION,
            tensor_role="projected_attention_write",
        ),
    )
    processor = ProcessorSite(
        name=f"{module_name}::post_sdpa_heads",
        module_name=module_name,
        stage=stage,
        layer_index=layer_index,
        module_kind=ModuleKind.PRE_O_HEADS,
        head_count=H3_HEADS_PER_SITE,
        tensor_role="post_sdpa_pre_flatten_heads",
    )
    return hooks, processor


class MiniMaxH3Topology(ModelTopology):
    """Factory-only H3 scientific address registry."""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("H3 topology must be derived from pinned config bytes")

    @classmethod
    def from_pinned_config_bytes(cls, data: bytes) -> "MiniMaxH3Topology":
        if len(data) != H3_TRANSFORMER_CONFIG_BYTES:
            raise ValueError("H3 transformer config byte length drifted")
        if hashlib.sha256(data).hexdigest() != H3_TRANSFORMER_CONFIG_SHA256:
            raise ValueError("H3 transformer config byte receipt drifted")
        config = _strict_object(data)
        if config != EXPECTED_CONFIG:
            raise ValueError("H3 transformer config structure drifted")

        hooks: list[HookSite] = []
        processors: list[ProcessorSite] = []
        for index in range(H3_REFINER_BLOCKS):
            base = f"token_refiner.refiner_blocks.{index}"
            hooks.extend(
                (
                    HookSite(base, Stage.SINGLE_STREAM, index, ModuleKind.BLOCK),
                    HookSite(f"{base}.ff", Stage.SINGLE_STREAM, index, ModuleKind.MLP),
                )
            )
            attention_hooks, processor = _site_rows(
                f"{base}.attn", layer_index=index
            )
            hooks.extend(attention_hooks)
            processors.append(processor)
        for index in range(H3_MAIN_BLOCKS):
            base = f"transformer_blocks.{index}"
            hooks.extend(
                (
                    HookSite(base, Stage.SINGLE_STREAM, index, ModuleKind.BLOCK),
                    HookSite(f"{base}.ff", Stage.SINGLE_STREAM, index, ModuleKind.MLP),
                    HookSite(
                        f"{base}.adaln_proj",
                        Stage.SINGLE_STREAM,
                        index,
                        ModuleKind.TOKEN,
                        tensor_role="modality_timestep_adaln_table",
                    ),
                )
            )
            attention_hooks, processor = _site_rows(
                f"{base}.attn", layer_index=index
            )
            hooks.extend(attention_hooks)
            processors.append(processor)

        value = object.__new__(cls)
        object.__setattr__(value, "model_id", H3_MODEL_ID)
        object.__setattr__(value, "checkpoint_revision", H3_CHECKPOINT_REVISION)
        object.__setattr__(value, "implementation_revision", H3_DIFFUSERS_REVISION)
        object.__setattr__(value, "sites", tuple(hooks))
        object.__setattr__(value, "processor_sites", tuple(processors))
        object.__setattr__(value, "_factory_token", _FACTORY_TOKEN)
        ModelTopology.__post_init__(value)
        return value

    def assert_static_integrity(self) -> None:
        if getattr(self, "_factory_token", None) is not _FACTORY_TOKEN:
            raise TypeError("H3 topology did not come from pinned bytes")
        ModelTopology.__post_init__(self)


def validate_h3_source_bytes(source: bytes) -> Mapping[str, object]:
    """Validate the exact public post-SDPA seam without importing Diffusers."""
    if type(source) is not bytes or len(source) != H3_TRANSFORMER_SOURCE_BYTES:
        raise ValueError("H3 transformer source byte length drifted")
    if hashlib.sha256(source).hexdigest() != H3_TRANSFORMER_SOURCE_SHA256:
        raise ValueError("H3 transformer source receipt drifted")
    text = source.decode("utf-8")
    required = (
        "class MiniMaxH3AttnProcessor",
        "class MiniMaxH3Attention",
        "class MiniMaxH3TokenRefinerBlock",
        "class MiniMaxH3TransformerBlock",
        "class MiniMaxH3Transformer3DModel",
        "hidden_states = dispatch_attention_fn(",
        "hidden_states = hidden_states.flatten(2, 3)",
        "adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags",
    )
    if any(token not in text for token in required):
        raise ValueError("H3 transformer source structure drifted")
    if text.count("hidden_states = dispatch_attention_fn(") != 1:
        raise ValueError("H3 attention dispatch seam count drifted")
    if text.find("hidden_states = dispatch_attention_fn(") > text.find(
        "hidden_states = hidden_states.flatten(2, 3)"
    ):
        raise ValueError("H3 post-SDPA seam crossed flattening")
    return {
        "all_attention_is_full_self_attention": True,
        "cross_attention_site_count": 0,
        "dispatch_seam_count": 1,
        "modality_tag_count": 3,
        "packed_modalities": ("video", "text", "audio"),
        "schema_version": "video-compression/minimax-h3-source-structure/v1",
    }
