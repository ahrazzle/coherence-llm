"""Shared, fail-closed experiment contracts.

The dimensions here are part of the scientific claim.  A score without its
denoising step, layer/stage, frequency band, and conditioning branch is not an
addressable video-model observation and cannot authorize surgery.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Any

from .custody import canonical_sha256


class Stage(str, Enum):
    DUAL_STREAM = "dual_stream"
    SINGLE_STREAM = "single_stream"
    DECODER = "decoder"


class ConditioningBranch(str, Enum):
    CONDITIONAL = "conditional"
    UNCONDITIONAL = "unconditional"
    JOINT = "joint"
    IMAGE_CONDITIONED = "image_conditioned"


class SpatialFrequencyBand(str, Enum):
    ALL = "all"
    LOW = "low"
    MID = "mid"
    HIGH = "high"


class TemporalFrequencyBand(str, Enum):
    ALL = "all"
    STATIC = "static"
    SLOW = "slow"
    FAST = "fast"


class ModuleKind(str, Enum):
    BLOCK = "block"
    SELF_ATTENTION = "self_attention"
    CROSS_ATTENTION = "cross_attention"
    MLP = "mlp"
    TOKEN = "token"
    QUERY = "query"
    KEY = "key"
    VALUE = "value"
    PRE_O_HEADS = "pre_o_heads"


MOTIF_VIDEO_2B_REVISION = "6748a1f5861a859aca13b30a0c65dd6f9942ca35"
DIFFUSERS_VF001_REVISION = "a3608b512ed7248499a44c61d954965ed9bdae4d"
MOTIF_TRANSFORMER_WEIGHT_SHA256 = (
    "3ecbfc72e943d6eebff547cd79da516c11cd5273ad8557183c1e9da0695c3541"
)
MOTIF_TEXT_ENCODER_WEIGHT_SHA256 = (
    "2957deadcb660bb6e411a88c4f8860c5972f7f4eb856ac520d2628d1e225359f"
)
MOTIF_VAE_WEIGHT_SHA256 = (
    "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"
)
MOTIF_TOKENIZER_SHA256 = (
    "3220c5bec16e78ddf8e59c08fecdede7e8d31820cb5b3e69f17fed6a29a0b30c"
)
MOTIF_SCHEDULER_CONFIG_SHA256 = (
    "dfc7fba0096c3ae4a175f5ac5864567279a765e0aee60823da77b22bf5b69bc1"
)
MOTIF_GUIDER_CONFIG_SHA256 = (
    "5a6f00be62908979e4ba14f844fc07dbf974492784d79e637a5f5ddc6a96f6d9"
)
VF001_NEGATIVE_PROMPT_SHA256 = (
    "5ff3a6d33a23185ab4a45691f44b812f090d5f47f925e9d7b69370462b463732"
)
VF001_FROZEN_SETTINGS = {
    "model_id": "Motif-Technologies/Motif-Video-2B",
    "model_revision": MOTIF_VIDEO_2B_REVISION,
    "implementation_revision": DIFFUSERS_VF001_REVISION,
    "scheduler_class": "FlowMatchEulerDiscreteScheduler",
    "scheduler_config_sha256": MOTIF_SCHEDULER_CONFIG_SHA256,
    "guider_class": "AdaptiveProjectedGuidance",
    "guider_config_sha256": MOTIF_GUIDER_CONFIG_SHA256,
    "transformer_weight_sha256": MOTIF_TRANSFORMER_WEIGHT_SHA256,
    "text_encoder_weight_sha256": MOTIF_TEXT_ENCODER_WEIGHT_SHA256,
    "vae_weight_sha256": MOTIF_VAE_WEIGHT_SHA256,
    "tokenizer_sha256": MOTIF_TOKENIZER_SHA256,
    "steps": 50,
    "height": 736,
    "width": 1280,
    "frames": 121,
    "fps": 24,
    "dtype": "bfloat16",
    "attention_backend": (
        "diffusers_native_torch_sdpa_efficient_attention_only_"
        "no_auto_no_fallback_candidate"
    ),
    "compile_mode": "disabled",
    "offload_mode": "disabled",
    "batch_size": 1,
    "max_sequence_length": 512,
    "guidance_scale": 8.0,
    "output_type": "decoded_frames_in_memory",
    "negative_prompt_sha256": VF001_NEGATIVE_PROMPT_SHA256,
    "deterministic_algorithms": True,
    "allow_tf32": False,
    "cudnn_benchmark": False,
    "cublas_workspace_config": ":4096:8",
    "warmup_runs": 1,
    "timed_repeats": 1,
    "timeout_seconds": 7200,
    "arm_order_seed": 890_736,
    "vae_decode": True,
    "export_codec": "libx264",
    "export_pixel_format": "yuv420p",
    "vae_tiling": False,
    "attention_slicing": False,
    "cache_reuse": False,
    "fused_kernels": False,
    "prompt_expansion": False,
}


def _finite(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


@dataclass(frozen=True)
class NoiseCoordinate:
    """Exact scheduler coordinate; progress alone never defines a noise state."""

    step_index: int
    num_steps: int
    scheduler_timestep: float
    progress: float
    sigma: float | None = None
    log_snr: float | None = None
    flow_time: float | None = None

    def __post_init__(self) -> None:
        if type(self.step_index) is not int or type(self.num_steps) is not int:
            raise TypeError("step indices must be integers")
        if self.num_steps <= 0 or not 0 <= self.step_index < self.num_steps:
            raise ValueError("step_index must be inside num_steps")
        _finite(self.scheduler_timestep, "scheduler_timestep")
        progress = _finite(self.progress, "progress")
        if not 0.0 <= progress <= 1.0:
            raise ValueError("progress must lie in [0, 1]")
        for name in ("sigma", "log_snr", "flow_time"):
            value = getattr(self, name)
            if value is not None:
                _finite(value, name)
        if self.sigma is None and self.log_snr is None and self.flow_time is None:
            raise ValueError("noise coordinate needs sigma, log_snr, or flow_time")


@dataclass(frozen=True)
class TraceContext:
    """Coordinates one observation or intervention in the denoising system."""

    case_id: str
    noise: NoiseCoordinate
    stage: Stage
    layer_index: int
    branch: ConditioningBranch
    spatial_band: SpatialFrequencyBand = SpatialFrequencyBand.ALL
    temporal_band: TemporalFrequencyBand = TemporalFrequencyBand.ALL

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("case_id must not be empty")
        if type(self.layer_index) is not int or self.layer_index < 0:
            raise ValueError("layer_index must be a non-negative integer")


@dataclass(frozen=True)
class GenerationSettings:
    """Every generation degree of freedom that must stay frozen in a pair."""

    model_id: str
    model_revision: str
    implementation_revision: str
    scheduler_class: str
    scheduler_config_sha256: str
    guider_class: str
    guider_config_sha256: str
    transformer_weight_sha256: str
    text_encoder_weight_sha256: str
    vae_weight_sha256: str
    tokenizer_sha256: str
    timesteps_sha256: str
    sigmas_sha256: str
    steps: int
    height: int
    width: int
    frames: int
    fps: int
    dtype: str
    attention_backend: str
    compile_mode: str
    offload_mode: str
    device_class: str
    batch_size: int
    max_sequence_length: int
    guidance_scale: float
    output_type: str
    negative_prompt_sha256: str
    dependency_lock_sha256: str
    deterministic_algorithms: bool
    allow_tf32: bool
    cudnn_benchmark: bool
    cublas_workspace_config: str
    warmup_runs: int
    timed_repeats: int
    timeout_seconds: int
    arm_order_seed: int
    vae_decode: bool = True
    export_codec: str = "libx264"
    export_pixel_format: str = "yuv420p"
    vae_tiling: bool = False
    attention_slicing: bool = False
    cache_reuse: bool = False
    fused_kernels: bool = False
    prompt_expansion: bool = False

    def __post_init__(self) -> None:
        for name in (
            "model_id",
            "model_revision",
            "implementation_revision",
            "scheduler_class",
            "guider_class",
            "dtype",
            "attention_backend",
            "compile_mode",
            "offload_mode",
            "device_class",
            "output_type",
            "export_codec",
            "export_pixel_format",
            "cublas_workspace_config",
        ):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")
        for name in (
            "scheduler_config_sha256",
            "guider_config_sha256",
            "transformer_weight_sha256",
            "text_encoder_weight_sha256",
            "vae_weight_sha256",
            "tokenizer_sha256",
            "timesteps_sha256",
            "sigmas_sha256",
            "negative_prompt_sha256",
            "dependency_lock_sha256",
        ):
            value = getattr(self, name)
            if len(value) != 64 or value.lower() != value:
                raise ValueError(f"{name} must be lowercase SHA-256")
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ValueError(f"{name} must be lowercase SHA-256") from exc
        for name in (
            "steps",
            "height",
            "width",
            "frames",
            "fps",
            "batch_size",
            "max_sequence_length",
            "warmup_runs",
            "timed_repeats",
            "timeout_seconds",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.arm_order_seed) is not int or self.arm_order_seed < 0:
            raise ValueError("arm_order_seed must be a non-negative integer")
        if any(
            type(getattr(self, name)) is not bool
            for name in (
                "vae_decode",
                "deterministic_algorithms",
                "allow_tf32",
                "cudnn_benchmark",
                "vae_tiling",
                "attention_slicing",
                "cache_reuse",
                "fused_kernels",
                "prompt_expansion",
            )
        ):
            raise TypeError("generation execution flags must be literal booleans")
        if not self.deterministic_algorithms or self.allow_tf32 or self.cudnn_benchmark:
            raise ValueError("VF-001 baseline requires deterministic algorithms with TF32/benchmark off")
        _finite(self.guidance_scale, "guidance_scale")
        drifted = {
            name: (getattr(self, name), expected)
            for name, expected in VF001_FROZEN_SETTINGS.items()
            if getattr(self, name) != expected
        }
        if drifted:
            names = ", ".join(sorted(drifted))
            raise ValueError(f"VF-001 frozen generation settings drifted: {names}")

    def as_mapping(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def digest(self) -> str:
        return canonical_sha256(self.as_mapping())
