"""Numerically guarded DEVELOPMENT variant; not a formal IEEE certificate.

Avoids subtracting two nearly equal probability second moments. For stored
centroid c, d_i=v_i-c and pbar=sum(p_i)/m, finite-real algebra gives

  ||sum p_i*d_i|| <= ||p-pbar||_2 ||d||_F + pbar ||sum d_i||_2.

The second term pays imperfect centroid centering. Direct centered probability
scans and a deliberately conservative roundoff reserve replace the cheap prefix
formula. This adds scalar O(T*depth) worst-case work, explicitly counted. All
keys are still read. Model couplings are refreshed per read; the KV archive is
a fixed, positioned, immutable snapshot (piecewise-frozen approximation).
"""
from dataclasses import dataclass
import heapq
import math
import torch
from .current_weighted_fold import CurrentDecision


@dataclass(frozen=True)
class GuardedDecision(CurrentDecision):
    probability_rows_processed: int = 0
    numerical_certificate: str = 'float64-reference-with-roundoff-reserve-not-IEEE-proof'


class GuardedCurrentFold:
    def __init__(self, cache):
        if not cache.leaves: raise ValueError('Empty archive')
        self.cache = cache
        self.node_count, self.leaf_count = len(cache.nodes), len(cache.leaves)
        if any(not torch.isfinite(n.key).all() or not torch.isfinite(n.value).all() for n in cache.nodes):
            raise ValueError('Nonfinite archive summary')
        self.keys = torch.stack([cache.nodes[i].key for i in cache.leaves])
        values = torch.stack([cache.nodes[i].value for i in cache.leaves])
        self.spans = {ident: (i, i+1) for i, ident in enumerate(cache.leaves)}
        self.norms = {}
        # Construction reads all archived V; queries read only final centroids.
        self.construction_value_rows = 0
        for ident, node in enumerate(cache.nodes):
            if node.children:
                left, right = node.children
                if self.spans[left][1] != self.spans[right][0]: raise ValueError('Noncontiguous archive')
                self.spans[ident] = self.spans[left][0], self.spans[right][1]
            lo, hi = self.spans[ident]
            if hi-lo != node.mass: raise ValueError('Mass/span mismatch')
            delta = values[lo:hi] - node.value
            # fsum reduces the centroid residual without assuming it vanishes.
            residual = torch.tensor([math.fsum(col.tolist()) for col in delta.T], dtype=torch.float64)
            numbers = (float(delta.norm()), float(residual.norm()), float(node.value.norm()))
            if not torch.isfinite(delta).all() or not all(math.isfinite(v) for v in numbers):
                raise ValueError('Nonfinite value fluctuation metadata')
            self.norms[ident] = numbers
            self.construction_value_rows += hi-lo

    def attend(self, query, *, scaling, tolerance, max_entries):
        c = self.cache
        if len(c.nodes) != self.node_count or len(c.leaves) != self.leaf_count:
            raise ValueError('Cache appended: stale snapshot')
        if (query.device.type != 'cpu' or query.ndim != 1 or query.numel() != self.keys.shape[1] or
                not torch.isfinite(query).all() or not math.isfinite(scaling) or scaling <= 0 or
                not math.isfinite(tolerance) or tolerance < 0 or type(max_entries) is not int or max_entries < 1):
            raise ValueError('Invalid query/budget')
        active = set(c.bins) | set(c.recent)
        if len(active) > max_entries:
            return GuardedDecision(None, False, math.inf, len(active), 0, 0, 0)
        logits = self.keys @ query.double() * scaling
        if not torch.isfinite(logits).all(): raise ValueError('Nonfinite logits')
        probs = logits.softmax(0)
        if not torch.isfinite(probs).all(): raise ValueError('Nonfinite probability')
        coefficients, bounds = {}, {}
        processed = 0
        def node_term(ident):
            nonlocal processed
            lo, hi = self.spans[ident]; m = hi-lo
            ps = probs[lo:hi]; pc = math.fsum(ps.tolist()); pbar = pc/m
            dnorm, residual, vnorm = self.norms[ident]
            variation = float((ps-pbar).norm())
            # Reserve is an engineering guard, not a proved directed-rounding interval.
            reserve = torch.finfo(torch.float64).eps*(8*m+16)*(float(ps.norm())*dnorm + pc*vnorm)
            bound = variation*dnorm + pbar*residual + reserve
            if not all(math.isfinite(x) and x >= 0 for x in (pc, variation, reserve, bound)):
                raise ValueError('Nonfinite/negative decision metadata')
            coefficients[ident], bounds[ident] = pc, bound
            processed += m
        for ident in sorted(active): node_term(ident)
        heap = [(-bounds[i], i) for i in active if c.nodes[i].children]
        heapq.heapify(heap); splits = 0
        while True:
            bound = math.fsum(bounds[i] for i in sorted(active))
            if not math.isfinite(bound): raise ValueError('Nonfinite total allowance')
            if bound <= tolerance:
                output = sum((coefficients[i]*c.nodes[i].value for i in sorted(active)),
                             torch.zeros(c.dimensions[1], dtype=torch.float64))
                if not torch.isfinite(output).all(): raise ValueError('Nonfinite folded output')
                return GuardedDecision(output, True, bound, len(active), splits, len(probs), len(active),
                                       probability_rows_processed=processed)
            if not heap or len(active) >= max_entries:
                return GuardedDecision(None, False, bound, len(active), splits, len(probs), 0,
                                       probability_rows_processed=processed)
            _, ident = heapq.heappop(heap); active.remove(ident)
            for child in c.nodes[ident].children:
                active.add(child); node_term(child)
                if c.nodes[child].children: heapq.heappush(heap, (-bounds[child], child))
            splits += 1
