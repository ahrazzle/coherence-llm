"""Query-conditioned branch-and-bound refinement over a positioned Fold archive.

Experimental finite-real attention error guard; not an IEEE/semantic certificate.
Unlike centroid folding, this view keeps selected leaves exact and bounds the
possible normalized value current in every unopened node. Full archive retained.
Key probes AND value-bound work are reported. No flat-work guarantee is made.
"""
from dataclasses import dataclass
import math
import torch
from .positioned_stabilizer import PositionedFold


def omitted_bound(log_active_mass, upper_log_masses, distances):
    """max sum(z_j*d_j)/(Z_active+sum z_j), 0<=z_j<=U_j.

    The fractional-linear maximum has z_j=U_j when d_j exceeds the achieved
    ratio, and zero below it. Testing sorted-distance prefixes is sufficient.
    This is tighter than using max(distance) for every omitted group.
    """
    if not upper_log_masses:
        return 0.
    if not math.isfinite(log_active_mass) or any(not math.isfinite(x) for x in upper_log_masses+distances):
        raise ValueError("Nonfinite mass/distance")
    if len(upper_log_masses) != len(distances) or any(x < 0 for x in distances):
        raise ValueError("Invalid omitted group inventory")
    shift = max(log_active_mass, max(upper_log_masses))
    denominator = math.exp(log_active_mass-shift)
    numerator = best = 0.
    for j in sorted(range(len(distances)), key=lambda i: (-distances[i], i)):
        mass = math.exp(upper_log_masses[j]-shift)
        numerator += mass*distances[j]
        denominator += mass
        if denominator:
            best = max(best, numerator/denominator)
    return best


@dataclass(frozen=True)
class MassDecision:
    output: torch.Tensor | None
    accepted: bool
    bound: float
    selected_leaves: int
    key_summary_probes: int
    value_bound_evaluations: int
    opened_internal_nodes: int
    pending_nodes: int


def guarded_read(cache: PositionedFold, query, *, scaling, tolerance, max_key_probes):
    if (query.device.type != "cpu" or query.ndim != 1 or cache.dimensions is None or
            query.numel() != cache.dimensions[0] or not torch.isfinite(query).all() or
            not math.isfinite(scaling) or scaling <= 0 or not math.isfinite(tolerance) or tolerance < 0 or
            type(max_key_probes) is not int or max_key_probes < 1):
        raise ValueError("Invalid query or budget")
    q = query.double()
    initial = list(cache.bins)+list(cache.recent)
    if len(initial) > max_key_probes:
        return MassDecision(None, False, math.inf, 0, 0, 0, 0, len(initial))
    probes = values_read = opened = 0
    def upper(ident):
        nonlocal probes
        probes += 1
        n = cache.nodes[ident]
        if n.mass == 1:
            value = float(n.key @ q)*scaling
        else:
            value = float(torch.maximum(q*n.lower, q*n.upper).sum())*scaling + math.log(n.mass)
        if not math.isfinite(value):
            raise ValueError("Nonfinite key support")
        return value
    pending = {i: upper(i) for i in initial}
    active_ids, active_logits = [], []
    bound = math.inf
    while pending:
        if active_ids:
            logits = torch.tensor(active_logits, dtype=torch.float64)
            output = logits.softmax(0) @ torch.stack([cache.nodes[i].value for i in active_ids])
            distances = [float((cache.nodes[i].value-output).norm())+cache.nodes[i].value_radius for i in pending]
            values_read += len(pending)+len(active_ids)
            bound = omitted_bound(float(logits.logsumexp(0)), list(pending.values()), distances)
            if bound <= tolerance:
                return MassDecision(output, True, bound, len(active_ids), probes, values_read, opened, len(pending))
        ident = max(pending, key=lambda i: (pending[i], -i))
        node = cache.nodes[ident]
        if node.children:
            if probes+2 > max_key_probes:
                return MassDecision(None, False, bound, len(active_ids), probes, values_read, opened, len(pending))
            del pending[ident]
            pending.update({i: upper(i) for i in node.children})
            opened += 1
        else:
            active_ids.append(ident)
            active_logits.append(pending.pop(ident))
    logits = torch.tensor(active_logits, dtype=torch.float64)
    output = logits.softmax(0) @ torch.stack([cache.nodes[i].value for i in active_ids])
    return MassDecision(output, True, 0., len(active_ids), probes, values_read+len(active_ids), opened, 0)
