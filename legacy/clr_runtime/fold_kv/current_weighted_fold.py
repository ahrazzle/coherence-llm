"""Exact-key, selectively folded-value stabilizer and an explicit O(T) control.

Mass is computed from actual query logits, not exp(query dot mean key).
For a bin C with m leaves, p_C=sum p_i, and unweighted value centroid v_C:

  ||sum_C (p_i-p_C/m)(v_i-v_C)||
      <= sqrt((sum_C p_i²-p_C²/m) * sum_C ||v_i-v_C||²).

Cauchy--Schwarz couples query concentration to value fluctuation power. This
is a finite-real attention bound, not a Shannon-entropy identity, universal
semantic law, IEEE proof, flat-inference claim, or production implementation.
Full key scan is charged; this isolates the remaining cheap-routing problem.
"""
from dataclasses import dataclass
import heapq
import math
import torch
from .positioned_stabilizer import PositionedFold


@dataclass(frozen=True)
class CurrentDecision:
    output: torch.Tensor | None
    accepted: bool
    bound: float
    entries: int
    splits: int
    key_rows_read: int
    value_summary_rows_read: int
    full_key_scan: bool = True


class CurrentWeightedFold:
    """Immutable snapshot control. Rebuild after append; no hidden stale-index reuse."""
    def __init__(self, cache: PositionedFold):
        self.cache = cache
        self.node_count = len(cache.nodes)
        self.leaf_count = len(cache.leaves)
        self.spans = {ident: (i, i+1) for i, ident in enumerate(cache.leaves)}
        self.power = {ident: 0. for ident in cache.leaves}
        # Nodes are born after children. Stable parallel-variance recurrence.
        for ident, node in enumerate(cache.nodes):
            if not node.children: continue
            left, right = node.children
            a, b = cache.nodes[left], cache.nodes[right]
            if self.spans[left][1] != self.spans[right][0]:
                raise ValueError("This version requires chronological contiguous partitions")
            self.spans[ident] = self.spans[left][0], self.spans[right][1]
            self.power[ident] = (self.power[left]+self.power[right] +
                a.mass*float((a.value-node.value).square().sum()) +
                b.mass*float((b.value-node.value).square().sum()))
        self.keys = torch.stack([cache.nodes[i].key for i in cache.leaves])

    def attend(self, query, *, scaling, tolerance, max_entries):
        c = self.cache
        if (len(c.nodes) != self.node_count or len(c.leaves) != self.leaf_count):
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
        reads = 0
        def node_term(ident):
            nonlocal reads
            lo, hi = self.spans[ident]
            pc = float(prefix[hi]-prefix[lo])
            p2 = float(square_prefix[hi]-square_prefix[lo])
            concentration = max(0., p2-pc*pc/c.nodes[ident].mass)
            coefficients[ident] = pc
            bounds[ident] = math.sqrt(concentration*self.power[ident])
            reads += 1
            return coefficients[ident]*c.nodes[ident].value
        output = sum((node_term(i) for i in sorted(active)), torch.zeros(c.dimensions[1], dtype=torch.float64))
        heap = [(-bounds[i], i) for i in active if c.nodes[i].children]
        heapq.heapify(heap)
        splits = 0
        while True:
            bound = math.fsum(bounds[i] for i in sorted(active))
            if bound <= tolerance:
                return CurrentDecision(output, True, bound, len(active), splits, len(probs), reads)
            if not heap or len(active) >= max_entries:
                return CurrentDecision(None, False, bound, len(active), splits, len(probs), reads)
            _, ident = heapq.heappop(heap)
            active.remove(ident)
            output = output-coefficients[ident]*c.nodes[ident].value
            for child in c.nodes[ident].children:
                active.add(child)
                output = output+node_term(child)
                if c.nodes[child].children: heapq.heappush(heap, (-bounds[child], child))
            splits += 1
