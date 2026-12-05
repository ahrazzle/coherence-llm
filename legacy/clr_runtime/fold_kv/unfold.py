"""INDEX-TRIGGERED UNFOLD: host-side key index over evicted exact rows.

Follows UNFOLD_TRIGGER_VIABILITY_2026-07-10.md's verdict: attention mass on
mean-key bins carries NO query-content routing — the trigger must be a
host-side index over the retained EXACT evicted keys. At each decode step,
each full-attention layer's query is matched (cosine, brute-force matmul —
the "index" at this scale; a real ANN replaces it later, cost is O(M) per
step) against its owner cache's retained content-frame keys. A top-1 score
above tau triggers UNFOLD: the matched row +/- `span` neighbors are
re-uploaded as exact rows at their true positions (and subtracted from their
bins' moments — no double counting; refolding re-adds, bit-exact).

Match space (decided empirically, see UNFOLD_PROTOTYPE_2026-07-11.md):
  - "unrope":  q_content = R(q_pos)^T q_roped, cosine vs stored k_content
               (== treating the key as if at the query's own position)
  - "prerope": the pre-RoPE (post-q_norm) query, cosine vs k_content
  - "rope":    true attention geometry — keys roped at their own positions,
               scored against the roped query (distance-sensitive)
"""

from __future__ import annotations

import time

import torch

from .fold_cache import FoldingLayerCache, rope_cos_sin, apply_rope


class EvictedKeyIndex:
    """Brute-force cosine index over one cache's retained evicted keys (CPU f32)."""

    def __init__(self, cache: FoldingLayerCache):
        self.cache = cache
        self.K = None        # [n_kv, M, d] f32 cpu, L2-normalized rows
        self.K_raw = None    # [n_kv, M, d] f32 cpu (un-normalized, for "rope" space)
        self.pos = None      # [M] f32 cpu
        self.n = 0

    def sync(self) -> None:
        """Pull newly retained rows (incremental; rebuild of the normalized view)."""
        m = self.cache.n_retained
        if m == self.n:
            return
        ret = self.cache.retained_rows()
        if ret is None:
            return
        k, _, pos = ret
        self.K_raw = k.float()
        self.K = torch.nn.functional.normalize(self.K_raw, dim=-1)
        self.pos = pos
        self.n = m

    def top1(self, q_content: torch.Tensor, n_kv_groups: int) -> tuple[float, int, torch.Tensor]:
        """q_content: [H, d] cpu f32. Returns (best score, best row idx,
        per-head best scores [H]) over cosine vs retained keys, per kv head
        (head h scored against kv head h // n_kv_groups)."""
        if self.n == 0:
            return -1.0, -1, torch.zeros(q_content.shape[0])
        qh = torch.nn.functional.normalize(q_content, dim=-1)  # [H, d]
        H = qh.shape[0]
        best_s, best_i = -1.0, -1
        per_head = torch.zeros(H)
        for g in range(self.K.shape[0]):  # kv heads
            heads = range(g * n_kv_groups, (g + 1) * n_kv_groups)
            qg = qh[list(heads)]                      # [G, d]
            s = qg @ self.K[g].T                      # [G, M]
            mx, am = s.max(dim=-1)
            for j, h in enumerate(heads):
                per_head[h] = mx[j]
                if float(mx[j]) > best_s:
                    best_s, best_i = float(mx[j]), int(am[j])
        return best_s, best_i, per_head


class UnfoldController:
    """Per-runner unfold policy: score every full-attn query against the owner
    cache's evicted-key index; fire above tau; LRU-refold; log everything."""

    def __init__(self, runner, tau: float = 0.60, span: int = 8,
                 match_space: str = "unrope", record_only: bool = False,
                 cap: int = 64, ttl: int = 32, broadcast: bool = True):
        assert match_space in ("unrope", "prerope", "rope"), match_space
        self.runner = runner
        self.tau = tau
        self.span = span
        self.match_space = match_space
        self.record_only = record_only
        # broadcast: a fire in ANY layer's index unfolds the matched span in
        # EVERY owner cache (retained rows are position-aligned across owner
        # caches — same token stream, same window, same eviction schedule).
        # Measured necessity: layer-4-only restoration does not produce
        # retrieval (the retrieving heads live in the L14 family).
        self.broadcast = broadcast
        self.indices: dict[int, EvictedKeyIndex] = {}
        self.fires: list[dict] = []       # every trigger event
        self.scores: list[dict] = []      # per (step, layer) top-1 score record
        self.n_calls = 0
        self.index_time = 0.0             # cumulative seconds in scoring
        self.upload_time = 0.0            # cumulative seconds in re-upload
        for i, cache in runner.fold_caches.items():
            cache.unfold_cap = cap
            cache.unfold_ttl = ttl
            self.indices[i] = EvictedKeyIndex(cache)

    def _q_for_space(self, cache: FoldingLayerCache, q_pre: torch.Tensor,
                     q_roped: torch.Tensor, q_pos: float) -> torch.Tensor:
        if self.match_space == "prerope":
            return q_pre.float().cpu()
        if self.match_space == "unrope":
            cos, sin = rope_cos_sin(torch.tensor([q_pos]), cache.inv_freq.cpu())
            return apply_rope(q_roped.float().cpu(), cos[0], -sin[0])
        return q_roped.float().cpu()  # "rope": handled specially in on_query

    def on_query(self, owner_layer: int, cache: FoldingLayerCache,
                 q_pre: torch.Tensor, q_roped: torch.Tensor, q_pos: float,
                 n_kv_groups: int) -> None:
        """Called by the patched attention forward BEFORE cache.attend()."""
        self.n_calls += 1
        idx = self.indices[owner_layer]
        t0 = time.perf_counter()
        idx.sync()
        if idx.n == 0:
            return
        if self.match_space == "rope":
            # score in true attention geometry: rope each stored key at its own
            # position, dot with the roped query, cosine-normalized.
            cos, sin = rope_cos_sin(idx.pos, cache.inv_freq.cpu())
            kr = apply_rope(idx.K_raw, cos, sin)
            kr = torch.nn.functional.normalize(kr, dim=-1)
            qh = torch.nn.functional.normalize(q_roped.float().cpu(), dim=-1)
            best_s, best_i, per_head = -1.0, -1, torch.zeros(qh.shape[0])
            for g in range(kr.shape[0]):
                heads = list(range(g * n_kv_groups, (g + 1) * n_kv_groups))
                s = qh[heads] @ kr[g].T
                mx, am = s.max(dim=-1)
                for j, h in enumerate(heads):
                    per_head[h] = mx[j]
                    if float(mx[j]) > best_s:
                        best_s, best_i = float(mx[j]), int(am[j])
        else:
            q = self._q_for_space(cache, q_pre, q_roped, q_pos)
            best_s, best_i, per_head = idx.top1(q, n_kv_groups)
        self.index_time += time.perf_counter() - t0
        self.scores.append({"q_pos": q_pos, "layer": owner_layer,
                            "score": round(best_s, 4), "row": best_i,
                            "row_pos": float(idx.pos[best_i]) if best_i >= 0 else None})
        if best_s > self.tau and not self.record_only:
            t1 = time.perf_counter()
            lo = max(0, best_i - self.span)
            hi = min(idx.n, best_i + self.span + 1)
            targets = (self.runner.fold_caches.items() if self.broadcast
                       else [(owner_layer, cache)])
            n_new = 0
            for tl, tc in targets:
                tidx = self.indices[tl]
                tidx.sync()
                thi = min(tidx.n, hi)
                if thi <= lo:
                    continue
                k, v, pos = self.cache_rows(tc, lo, thi)
                n_new += tc.unfold_rows(k, v, pos, q_pos)
            self.upload_time += time.perf_counter() - t1
            self.fires.append({"q_pos": q_pos, "layer": owner_layer,
                               "score": round(best_s, 4),
                               "row_pos": float(idx.pos[best_i]),
                               "span": [lo, hi], "n_new": n_new})
        cache.refold_lru(q_pos)

    @staticmethod
    def cache_rows(cache: FoldingLayerCache, lo: int, hi: int):
        k, v, pos = cache.retained_rows()
        return (k[:, lo:hi, :].float(), v[:, lo:hi, :].float(), pos[lo:hi].float())

    def stats(self) -> dict:
        return {"n_calls": self.n_calls, "n_fires": len(self.fires),
                "index_time_s": round(self.index_time, 4),
                "upload_time_s": round(self.upload_time, 4),
                "fire_rate": round(len(self.fires) / max(self.n_calls, 1), 4)}
