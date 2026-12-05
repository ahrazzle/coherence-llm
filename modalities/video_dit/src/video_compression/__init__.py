"""Custody-first primitives for video-transformer compression research."""

from .contracts import (
    ConditioningBranch,
    GenerationSettings,
    ModuleKind,
    NoiseCoordinate,
    SpatialFrequencyBand,
    Stage,
    TemporalFrequencyBand,
    TraceContext,
)

__all__ = [
    "ConditioningBranch",
    "GenerationSettings",
    "ModuleKind",
    "NoiseCoordinate",
    "SpatialFrequencyBand",
    "Stage",
    "TemporalFrequencyBand",
    "TraceContext",
]
