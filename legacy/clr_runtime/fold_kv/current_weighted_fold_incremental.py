"""Incremental value metadata and linear-work central probability reduction.

DEVELOPMENT reference, CPU/float64. No IEEE, flat-inference or latency guarantee.
Each read recomputes all query-induced couplings (fixed positioned KV snapshot).
Leaves and summaries remain archived. No probability moment subtraction, no
repeated probability-slice scans, and no old value rescan during append.
"""
from dataclasses import dataclass
import heapq
import math
import torch
from .positioned_stabilizer import PositionedFold
from .current_weighted_fold import CurrentDecision


def norm(x):
    value = math.hypot(*x.flatten().tolist())
    if not math.isfinite(value): raise ValueError('Nonfinite derived norm')
    return value


class PositiveSumTree:
    """Updates sum nonnegative leaves without total-minus-parent cancellation."""
    def __init__(self, values):
        self.width = 1 << (len(values)-1).bit_length()
        self.data = [0.]*(2*self.width)
        self.data[self.width:self.width+len(values)] = values
        self.operations = 0
        for i in range(self.width-1, 0, -1): self._sum(i)

    def _sum(self, i):
        self.data[i] = math.fsum((self.data[2*i], self.data[2*i+1]))
        self.operations += 1
        if not math.isfinite(self.data[i]): raise ValueError('Nonfinite frontier sum')

    def set(self, i, value):
        if value < 0 or not math.isfinite(value): raise ValueError('Invalid bound leaf')
        i += self.width; self.data[i] = value
        while i > 1:
            i //= 2; self._sum(i)

    @property
    def total(self): return self.data[1]


@dataclass(frozen=True)
class IncrementalDecision(CurrentDecision):
    probability_leaf_reads: int = 0
    probability_merge_operations: int = 0
    frontier_sum_terms: int = 0
    key_materialization_rows: int = 0
    numerical_certificate: str = 'central-moment-engineering-reserve-not-IEEE-proof'


class IncrementalCurrentFold:
    """Own append-only cache. Failed append invalidates the object, never serves it."""
    def __init__(self, *, exact_window=8, coordinate_id='fixed-positioned-v1'):
        self.cache = PositionedFold(exact_window=exact_window, coordinate_id=coordinate_id)
        self.metadata = []  # (deviation norm allowance, residual vector, value norm, residual norm)
        self.keys = None
        self.valid = True
        self.metadata_leaf_reads = 0
        self.metadata_merge_operations = 0
        self.last_append_new_nodes = 0

    def append(self, keys, values, *, coordinate_id):
        if not self.valid: raise ValueError('Invalidated archive')
        old = len(self.metadata)
        try:
            self.cache.append(keys, values, coordinate_id=coordinate_id)
            for node in self.cache.nodes[old:]:
                if not torch.isfinite(node.key).all() or not torch.isfinite(node.value).all():
                    raise ValueError('Nonfinite summary')
                if not node.children:
                    row = (0., torch.zeros_like(node.value), norm(node.value), 0.)
                    self.metadata_leaf_reads += 1
                else:
                    left, right = node.children
                    a, b = self.cache.nodes[left], self.cache.nodes[right]
                    da, ra, _, rna = self.metadata[left]; db, rb, _, rnb = self.metadata[right]
                    sa, sb = a.value-node.value, b.value-node.value
                    # ||d_child + shift||² = ||d_child||² + m||shift||²
                    # + 2 shift·sum(d_child). Absolute cross terms give an upper bound.
                    na, nb = norm(sa), norm(sb)
                    cross = 2*(na*rna + nb*rnb)
                    d = math.hypot(da, db, math.sqrt(a.mass)*na, math.sqrt(b.mass)*nb,
                                   math.sqrt(cross))
                    residual = ra + rb + a.mass*sa + b.mass*sb
                    row = (d, residual, norm(node.value), norm(residual))
                    self.metadata_merge_operations += 1
                if not math.isfinite(row[0]) or not torch.isfinite(row[1]).all():
                    raise ValueError('Nonfinite deviation metadata')
                self.metadata.append(row)
            self.last_append_new_nodes = len(self.metadata)-old
            self.keys = None
        except BaseException:
            self.valid = False
            raise

    def attend(self, query, *, scaling, tolerance, max_entries):
        c = self.cache
        if not self.valid: raise ValueError('Invalidated archive')
        if (not c.leaves or query.device.type != 'cpu' or query.ndim != 1 or
                query.numel() != c.dimensions[0] or not torch.isfinite(query).all() or
                not math.isfinite(scaling) or scaling <= 0 or not math.isfinite(tolerance) or tolerance < 0 or
                type(max_entries) is not int or max_entries < 1):
            raise ValueError('Invalid query/budget')
        active = set(c.bins) | set(c.recent)
        if len(active) > max_entries:
            return IncrementalDecision(None, False, math.inf, len(active), 0, 0, 0)
        materialized = 0
        if self.keys is None:
            self.keys = torch.stack([c.nodes[i].key for i in c.leaves])
            materialized = len(c.leaves)
        logits = self.keys @ query.double()*scaling
        if not torch.isfinite(logits).all(): raise ValueError('Nonfinite logits')
        probabilities = logits.softmax(0).tolist()
        if any(not math.isfinite(x) for x in probabilities): raise ValueError('Nonfinite probabilities')
        # (sum p, mean p, ||p-mean p||). Stable parallel central-moment recurrence.
        moments = [None]*len(c.nodes)
        for ident, p in zip(c.leaves, probabilities, strict=True): moments[ident] = (p, p, 0.)
        merges = 0
        for ident, node in enumerate(c.nodes):
            if not node.children: continue
            left, right = node.children
            pa, ma, ca = moments[left]; pb, mb, cb = moments[right]
            na, nb = c.nodes[left].mass, c.nodes[right].mass
            pc = pa+pb
            mean = ma*(na/node.mass)+mb*(nb/node.mass)
            centered = math.hypot(ca, cb, (ma-mb)*math.sqrt(na*nb/node.mass))
            moments[ident] = (pc, mean, centered); merges += 1
        coefficients, bounds = {}, {}
        eps = torch.finfo(torch.float64).eps
        def node_term(ident):
            pc, mean, centered = moments[ident]
            node = c.nodes[ident]; d, _, vnorm, residual_norm = self.metadata[ident]
            pnorm = math.hypot(centered, math.sqrt(node.mass)*mean)
            reserve = eps*(16*node.mass+32)*(pnorm*d + pc*vnorm)
            bound = centered*d + pc/node.mass*residual_norm + reserve
            if not all(math.isfinite(x) and x >= 0 for x in (pc, centered, reserve, bound)):
                raise ValueError('Nonfinite decision metadata')
            coefficients[ident], bounds[ident] = pc, bound
        for ident in sorted(active): node_term(ident)
        totals = PositiveSumTree([bounds.get(i, 0.) for i in range(len(c.nodes))])
        heap = [(-bounds[i], i) for i in active if c.nodes[i].children]
        heapq.heapify(heap); splits = 0
        while True:
            bound = totals.total
            if not math.isfinite(bound): raise ValueError('Nonfinite total allowance')
            accepted = bound <= tolerance
            if accepted or not heap or len(active) >= max_entries:
                output = None
                if accepted:
                    output = sum((coefficients[i]*c.nodes[i].value for i in sorted(active)),
                                 torch.zeros(c.dimensions[1], dtype=torch.float64))
                    if not torch.isfinite(output).all(): raise ValueError('Nonfinite output')
                return IncrementalDecision(output, accepted, bound, len(active), splits, len(probabilities),
                    len(active) if accepted else 0, probability_leaf_reads=len(probabilities),
                    probability_merge_operations=merges, frontier_sum_terms=totals.operations,
                    key_materialization_rows=materialized)
            _, ident = heapq.heappop(heap); active.remove(ident); totals.set(ident, 0.)
            for child in c.nodes[ident].children:
                active.add(child); node_term(child)
                totals.set(child, bounds[child])
                if c.nodes[child].children: heapq.heappush(heap, (-bounds[child], child))
            splits += 1
