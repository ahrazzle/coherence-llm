"""Metadata-first planning; read only the final selected value summaries.

Same Cauchy--Schwarz current/power bound as current_weighted_fold.py. That
measured prototype remains unchanged. This version separates scalar planning
from vector gathering. Construction reads all values; every query reads all K.
"""
import heapq
import math
import torch
from .current_weighted_fold import CurrentWeightedFold, CurrentDecision


class DeferredCurrentFold(CurrentWeightedFold):
    def attend(self, query, *, scaling, tolerance, max_entries):
        c = self.cache
        if len(c.nodes) != self.node_count or len(c.leaves) != self.leaf_count:
            raise ValueError("Cache appended: stale snapshot")
        if (query.device.type != "cpu" or query.ndim != 1 or query.numel() != self.keys.shape[1] or
                not torch.isfinite(query).all() or not math.isfinite(scaling) or scaling <= 0 or
                not math.isfinite(tolerance) or tolerance < 0 or type(max_entries) is not int or max_entries < 1):
            raise ValueError("Invalid query/budget")
        active = set(c.bins) | set(c.recent)
        if len(active) > max_entries:
            return CurrentDecision(None, False, math.inf, len(active), 0, 0, 0)
        logits = self.keys @ query.double()*scaling
        if not torch.isfinite(logits).all(): raise ValueError("Nonfinite logits")
        probs = logits.softmax(0)
        prefix = torch.cat([torch.zeros(1, dtype=torch.float64), probs.cumsum(0)])
        square_prefix = torch.cat([torch.zeros(1, dtype=torch.float64), probs.square().cumsum(0)])
        coefficients, bounds = {}, {}
        def node_term(ident):
            lo, hi = self.spans[ident]
            pc = float(prefix[hi]-prefix[lo]); p2 = float(square_prefix[hi]-square_prefix[lo])
            coefficients[ident] = pc
            bounds[ident] = math.sqrt(max(0., p2-pc*pc/c.nodes[ident].mass)*self.power[ident])
        for ident in sorted(active): node_term(ident)
        heap = [(-bounds[i], i) for i in active if c.nodes[i].children]
        heapq.heapify(heap); splits = 0
        while True:
            bound = math.fsum(bounds[i] for i in sorted(active))
            if bound <= tolerance:
                output = sum((coefficients[i]*c.nodes[i].value for i in sorted(active)),
                    torch.zeros(c.dimensions[1], dtype=torch.float64))
                return CurrentDecision(output, True, bound, len(active), splits, len(probs), len(active))
            if not heap or len(active) >= max_entries:
                return CurrentDecision(None, False, bound, len(active), splits, len(probs), 0)
            _, ident = heapq.heappop(heap); active.remove(ident)
            for child in c.nodes[ident].children:
                active.add(child); node_term(child)
                if c.nodes[child].children: heapq.heappush(heap, (-bounds[child], child))
            splits += 1
