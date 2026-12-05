"""The Living Cache — the fold/unfold stack as session-spanning agentic memory.

See docs/LIVING_CACHE_DESIGN_2026-07-17.md. Composes (imports, does not modify)
clr_runtime.fold_kv: ChunkedFoldedRunner + UnfoldController + a SAVE/LOAD layer.
"""

from .living_cache import LivingCache

__all__ = ["LivingCache"]
