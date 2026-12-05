"""Audited zero-training geometric optimizations for standard LLMs.

Only mechanisms that survived multi-pass adversarial auditing (Gates 2, 7, 13B, 16A,
M4, M5) are exposed here. Calibration-ranked static dense MLP / MoE pruning (Gates 16B/17B)
is intentionally omitted from default optimization pipelines due to OOD specialization loss.
"""

from coherence_llm.optimize.casimir_asvd import (
    CasimirASVDReport,
    FactoredLinear,
    apply_casimir_asvd,
    factor_linear_casimir,
    random_orthogonal_matrix,
    rotate_quantize_kv,
)
from coherence_llm.optimize.head_fold import (
    HeadFoldReport,
    fold_heads_mean_bias,
)
from coherence_llm.optimize.split_uv import (
    SplitUVFactoredLinear,
    SplitUVReport,
    apply_split_uv_factoring,
)

__all__ = [
    "SplitUVFactoredLinear",
    "SplitUVReport",
    "apply_split_uv_factoring",
    "HeadFoldReport",
    "fold_heads_mean_bias",
    "FactoredLinear",
    "CasimirASVDReport",
    "factor_linear_casimir",
    "apply_casimir_asvd",
    "random_orthogonal_matrix",
    "rotate_quantize_kv",
]
