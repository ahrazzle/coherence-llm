"""Experimental, CPU-float64, positioned-key fold with bounded refinement.

Not wired into the deployed Gemma cache. No IEEE, NLL, or latency certificate.
Keys are ALREADY positioned in a fixed coordinate/version, never mean-position
rotated. Query-dependent attention couplings are recomputed on every read.
Cold storage retains all leaves AND tree summaries: only the hot view is small.
"""
from collections import deque
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Node:
    mass: int
    key: torch.Tensor
    value: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    value_radius: float
    children: tuple[int, ...]


@dataclass(frozen=True)
class Decision:
    output: torch.Tensor | None
    bound: float
    accepted: bool
    entries: int
    splits: int
    summary_evaluations: int
    archive_nodes_read: int
    frontier: tuple[int, ...]


class PositionedFold:
    """One KV-head prototype, append-only archive, ephemeral per-query unfold.

    Refinement never erases provenance. A rejected view returns NO output; its
    caller must explicitly choose fallback. The bound uses summary metadata,
    not a scan of the original keys or a measured exact-attention residual.
    """
    def __init__(self, *, exact_window=16, coordinate_id="fixed-positioned-v1"):
        if type(exact_window) is not int or exact_window < 0 or not coordinate_id:
            raise ValueError("Invalid window or coordinate version")
        self.exact_window = exact_window
        self.coordinate_id = coordinate_id
        self.nodes: list[Node] = []
        self.bins: list[int] = []
        self.recent = deque()
        self.leaves: list[int] = []
        self.dimensions = None

    def append(self, keys, values, *, coordinate_id):
        if coordinate_id != self.coordinate_id:
            raise ValueError("RoPE/coordinate version changed: rebuild from archive")
        if (keys.device.type != "cpu" or values.device.type != "cpu" or
                keys.ndim != 2 or values.ndim != 2 or len(keys) != len(values) or
                keys.shape[1] == 0 or values.shape[1] == 0 or
                not torch.isfinite(keys).all() or not torch.isfinite(values).all()):
            raise ValueError("Finite CPU key/value matrices required")
        dims = keys.shape[1], values.shape[1]
        if self.dimensions is not None and dims != self.dimensions:
            raise ValueError("Dimension drift")
        self.dimensions = dims
        # Ownership: caller cannot mutate the append ledger through a view.
        for k, v in zip(keys.double(), values.double(), strict=True):
            k, v = k.clone(), v.clone()
            ident = len(self.nodes)
            self.nodes.append(Node(1, k, v, k, k, 0., ()))
            self.leaves.append(ident)
            self.recent.append(ident)
            if len(self.recent) > self.exact_window:
                self.bins.append(self.recent.popleft())
                while len(self.bins) > 1:
                    left, right = self.bins[-2:]
                    a, b = self.nodes[left], self.nodes[right]
                    if a.mass != b.mass:
                        break
                    mass = a.mass + b.mass
                    kbar = (a.key*a.mass + b.key*b.mass)/mass
                    vbar = (a.value*a.mass + b.value*b.mass)/mass
                    radius = max(a.value_radius + float((a.value-vbar).norm()),
                                 b.value_radius + float((b.value-vbar).norm()))
                    merged = Node(mass, kbar, vbar, torch.minimum(a.lower, b.lower),
                                  torch.maximum(a.upper, b.upper), radius, (left, right))
                    self.bins[-2:] = [len(self.nodes)]
                    self.nodes.append(merged)

    def _view(self, query, scaling, frontier):
        ns = [self.nodes[i] for i in frontier]
        k = torch.stack([n.key for n in ns])
        v = torch.stack([n.value for n in ns])
        lm = torch.tensor([math.log(n.mass) for n in ns], dtype=torch.float64)
        logits = k @ query * scaling + lm
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        probs = logits.softmax(0)
        output = probs @ v
        terms = []
        for p, n in zip(probs, ns, strict=True):
            # Coordinate-box support enclosure of ALL centered leaf logits.
            delta_lo, delta_hi = (n.lower-n.key)*query, (n.upper-n.key)*query
            lo = float(torch.minimum(delta_lo, delta_hi).sum())*scaling
            hi = float(torch.maximum(delta_lo, delta_hi).sum())*scaling
            eps = max(abs(lo), abs(hi))
            if eps > 700:
                terms.append(float("inf"))
                continue
            e1 = math.expm1(eps)
            # Centroid logits have mean delta=0. Jensen gives Z/Zhat>=1.
            # mean(exp(delta)-1) <= exp(eps)-1-eps; the linear term cancels.
            e2 = max(0., e1-eps)
            terms.append(float(p)*(e2*float((n.value-output).norm()) +
                                   e1*n.value_radius))
        return output, terms

    def attend(self, query, *, scaling, tolerance, max_entries):
        if (query.device.type != "cpu" or query.ndim != 1 or
                self.dimensions is None or query.numel() != self.dimensions[0] or
                not torch.isfinite(query).all() or not math.isfinite(scaling) or scaling <= 0 or
                not math.isfinite(tolerance) or tolerance < 0 or
                type(max_entries) is not int or max_entries < 1):
            raise ValueError("Invalid query or budget")
        frontier = list(self.bins) + list(self.recent)
        if len(frontier) > max_entries:
            return Decision(None, math.inf, False, len(frontier), 0, 0, 0, tuple(frontier))
        splits = evaluations = reads = 0
        while True:
            output, terms = self._view(query.double(), scaling, frontier)
            evaluations += len(frontier)
            bound = math.fsum(terms)
            if math.isfinite(bound) and bound <= tolerance:
                return Decision(output, bound, True, len(frontier), splits, evaluations, reads, tuple(frontier))
            candidates = [i for i, ident in enumerate(frontier) if self.nodes[ident].children]
            if not candidates or len(frontier) >= max_entries:
                return Decision(None, bound, False, len(frontier), splits, evaluations, reads, tuple(frontier))
            # Frozen deterministic priority; no exact outcome participates.
            i = max(candidates, key=lambda j: (terms[j], -j))
            frontier[i:i+1] = self.nodes[frontier[i]].children
            splits += 1
            reads += 2

    def exact(self, query, *, scaling):
        """Explicit O(T) diagnostic/fallback; NEVER called by attend()."""
        ns = [self.nodes[i] for i in self.leaves]
        keys = torch.stack([n.key for n in ns])
        values = torch.stack([n.value for n in ns])
        return (keys @ query.double()*scaling).softmax(0) @ values

    def storage(self):
        """Tensor bytes incl. cold summaries/leaves; excludes Python overhead."""
        # lower/upper alias key on leaves, count physical tensor storages once.
        tensors = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                   for n in self.nodes for t in (n.key, n.value, n.lower, n.upper)}
        return dict(tokens=len(self.leaves), nodes=len(self.nodes),
                    hot_entries=len(self.bins)+len(self.recent),
                    tensor_bytes=sum(tensors.values()), retains_full_archive=True)
