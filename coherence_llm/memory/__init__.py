"""Reversible Virtual-Memory KV Cache (M7+M8, Semantic IVF, 64K Re-Basing, MLA, LivingCache)."""

from coherence_llm.memory.fold_cache import FoldKVCache, FoldKVConfig, FoldKVLayer
from coherence_llm.memory.hooks import FoldMemoryHandle, attach_fold_memory
from coherence_llm.memory.ivf import SphericalIVFIndex, spherical_kmeans_per_head
from coherence_llm.memory.living_cache import LIVING_CACHE_SCHEMA, LivingCache
from coherence_llm.memory.mla import MLAFoldConfig, MLAFoldLayer
from coherence_llm.memory.quant import (
    PackedKIVIBlock,
    pack_kivi_groupwise,
    quantize_4bit_clean,
    unpack_kivi_groupwise,
)
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin, rotate_half

__all__ = [
    "FoldKVConfig",
    "FoldKVLayer",
    "FoldKVCache",
    "FoldMemoryHandle",
    "attach_fold_memory",
    "MLAFoldConfig",
    "MLAFoldLayer",
    "LivingCache",
    "LIVING_CACHE_SCHEMA",
    "SphericalIVFIndex",
    "spherical_kmeans_per_head",
    "PackedKIVIBlock",
    "pack_kivi_groupwise",
    "unpack_kivi_groupwise",
    "quantize_4bit_clean",
    "rotate_half",
    "apply_rope",
    "invert_rope",
    "rope_cos_sin",
]
