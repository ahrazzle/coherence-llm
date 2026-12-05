"""Fixed-cost oracle mechanics for token-conditioned transformer subnetworks.

The predecessor phase-regime scout discovered masks by retaining a fixed
fraction of local participation energy.  That made its compute gate
structurally unreachable.  This module reverses the constraint: it freezes a
structural work budget and maximizes retained participation inside it.

The canonical Llama-like vehicle has two positive variable-work classes:
query heads and SwiGLU channels.  For one or two cost classes the binary
selection is solved exactly by prefix enumeration.  Architectures with more
classes fail closed rather than quietly substituting a heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from clr_optimize.phase_regime_oracle import ComponentSpec


@dataclass(frozen=True)
class WorkAccounting:
    """Block-local decode FLOPs separated into fixed and maskable work."""

    variable_flops: np.ndarray
    fixed_kv_flops: float
    dense_flops: float
    positive_cost_classes: tuple[float, ...]
    context_tokens: int
    fixed_unmaskable_component_flops: float = 0.0

    @property
    def fixed_flops(self) -> float:
        """All work that remains dense under the available interventions."""

        return self.fixed_kv_flops + self.fixed_unmaskable_component_flops

    @property
    def fixed_fraction(self) -> float:
        return self.fixed_flops / self.dense_flops

    @property
    def smallest_positive_fraction(self) -> float:
        if not self.positive_cost_classes:
            return 0.0
        return min(self.positive_cost_classes) / self.dense_flops


@dataclass(frozen=True)
class FixedCostMasks:
    """One exact fixed-cost participation mask per input token."""

    masks: np.ndarray
    requested_fraction: float
    realized_fractions: np.ndarray
    retained_participation: np.ndarray
    omitted_participation: np.ndarray
    solver: str
    work_tolerance_fraction: float


@dataclass(frozen=True)
class OracleTemplateAssignment:
    """Privileged held-out assignment to a frozen template library."""

    assignment: np.ndarray
    retained_participation: np.ndarray
    omitted_participation: np.ndarray


def llama_component_work(
    specs: Sequence[ComponentSpec],
    layer_meta: Mapping[int, Mapping[str, int]],
    context_tokens: int,
) -> WorkAccounting:
    """Build conservative per-component FLOP costs with K/V always dense.

    Active query heads receive Q, attention score/value mixing, and their O
    projection slice.  Active MLP channels receive gate, up, and down work.
    K/V projection is an unmaskable fixed term because future active queries
    may consume the current token's keys and values.  Head/MLP components
    represented by the capture but unavailable to its intervention are also
    charged as fixed work.  Generic MoE signature proxies remain zero-cost:
    this adapter neither models nor claims expert-compute savings.  A
    multiply-accumulate is counted as two FLOPs, matching
    ``llama_template_flops`` for fully intervenable dense Llama blocks.
    """

    if context_tokens <= 0:
        raise ValueError("context_tokens must be positive")
    variable = np.zeros(len(specs), dtype=np.float64)
    lookup = {(spec.layer, spec.axis, spec.index): i for i, spec in enumerate(specs)}
    if len(lookup) != len(specs):
        raise ValueError("component specifications must be unique")
    fixed_kv = 0.0
    fixed_unmaskable_components = 0.0

    for layer, meta in sorted(layer_meta.items()):
        d_model = int(meta["d_model"])
        n_heads = int(meta.get("n_heads", 0))
        n_kv_heads = int(meta.get("n_kv_heads", n_heads))
        head_dim = int(meta.get("head_dim", d_model // max(n_heads, 1)))
        d_ff = int(meta.get("d_ff", 0))
        if min(d_model, n_heads, n_kv_heads, head_dim, d_ff) < 0:
            raise ValueError("negative layer metadata is invalid")

        if n_heads:
            head_positions = [lookup.get((layer, "head", head)) for head in range(n_heads)]
            if any(position is None for position in head_positions):
                raise ValueError(f"layer {layer} does not expose every query head")
            # Internal expression is MACs: Q + O + score + value mixing.
            per_head_flops = 2.0 * (
                2 * d_model * head_dim + 2 * context_tokens * head_dim
            )
            for position in head_positions:
                assert position is not None
                if specs[position].intervention_supported:
                    variable[position] = per_head_flops
                else:
                    fixed_unmaskable_components += per_head_flops
            # K and V projections, both dense, converted from MACs to FLOPs.
            fixed_kv += 2.0 * n_kv_heads * (2 * d_model * head_dim)

        if d_ff:
            mlp_positions = [lookup.get((layer, "mlp", channel)) for channel in range(d_ff)]
            if any(position is None for position in mlp_positions):
                raise ValueError(f"layer {layer} does not expose every MLP channel")
            # Gate, up, and down projection MACs, times two FLOPs per MAC.
            per_channel_flops = 2.0 * (3 * d_model)
            for position in mlp_positions:
                assert position is not None
                if specs[position].intervention_supported:
                    variable[position] = per_channel_flops
                else:
                    fixed_unmaskable_components += per_channel_flops

    positive_classes = tuple(float(value) for value in np.unique(variable[variable > 0.0]))
    dense = float(fixed_kv + fixed_unmaskable_components + variable.sum())
    if dense <= 0.0:
        raise ValueError("selected block has no accounted work")
    return WorkAccounting(
        variable_flops=variable,
        fixed_kv_flops=float(fixed_kv),
        dense_flops=dense,
        positive_cost_classes=positive_classes,
        context_tokens=int(context_tokens),
        fixed_unmaskable_component_flops=float(fixed_unmaskable_components),
    )


def _stable_energy_order(energy: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Descending energy with frozen component index as the tie breaker."""

    local = np.argsort(-energy[indices], kind="stable")
    return indices[local]


def _prefix(values: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(values, dtype=np.float64)])


def fixed_cost_participation_masks(
    salience: np.ndarray,
    accounting: WorkAccounting,
    requested_fraction: float,
) -> FixedCostMasks:
    """Exactly maximize token participation for one structural work target.

    Exactness is with respect to normalized squared participation and the
    binary one/two-cost-class problem, not downstream language-model loss.
    Zero-cost and signature-only components remain active.
    """

    salience = np.asarray(salience, dtype=np.float64)
    if salience.ndim != 2:
        raise ValueError("salience must have shape [tokens, components]")
    if salience.shape[1] != accounting.variable_flops.size:
        raise ValueError("salience/component work shape mismatch")
    requested_fraction = float(requested_fraction)
    if not (accounting.fixed_fraction <= requested_fraction <= 1.0):
        raise ValueError(
            f"requested fraction must lie in [{accounting.fixed_fraction:.6f}, 1]"
        )
    classes = accounting.positive_cost_classes
    if not 1 <= len(classes) <= 2:
        raise RuntimeError(
            "fixed-cost scout supports exactly one or two positive variable-cost classes"
        )

    target_flops = requested_fraction * accounting.dense_flops
    variable_budget = target_flops - accounting.fixed_flops
    positive = accounting.variable_flops > 0.0
    always_active = ~positive
    energy = np.square(salience)
    total_energy = np.maximum(energy.sum(axis=1), 1e-30)
    masks = np.broadcast_to(always_active, salience.shape).copy()
    realized = np.empty(salience.shape[0], dtype=np.float64)
    retained = np.empty(salience.shape[0], dtype=np.float64)
    epsilon = max(accounting.dense_flops, 1.0) * 1e-12

    # The smallest class fills the final remainder.  With two classes, only
    # the larger-cost count must be enumerated.
    low_cost = float(min(classes))
    low_indices = np.flatnonzero(accounting.variable_flops == low_cost)
    if len(classes) == 2:
        high_cost = float(max(classes))
        high_indices = np.flatnonzero(accounting.variable_flops == high_cost)
        solver = "exact-two-cost-prefix-enumeration-v1"
    else:
        high_cost = 0.0
        high_indices = np.empty(0, dtype=np.int64)
        solver = "exact-one-cost-prefix-v1"

    for token in range(salience.shape[0]):
        low_order = _stable_energy_order(energy[token], low_indices)
        low_prefix = _prefix(energy[token, low_order])
        zero_energy = float(energy[token, always_active].sum())

        if high_indices.size == 0:
            n_low = min(
                low_indices.size,
                int(np.floor((variable_budget + epsilon) / low_cost)),
            )
            masks[token, low_order[:n_low]] = True
            used_variable = n_low * low_cost
            best_energy = zero_energy + float(low_prefix[n_low])
        else:
            high_order = _stable_energy_order(energy[token], high_indices)
            high_prefix = _prefix(energy[token, high_order])
            max_high = min(
                high_indices.size,
                int(np.floor((variable_budget + epsilon) / high_cost)),
            )
            best_energy = -np.inf
            best_used = -np.inf
            best_high = 0
            best_low = 0
            for n_high in range(max_high + 1):
                remaining = variable_budget - n_high * high_cost
                if remaining < -epsilon:
                    continue
                n_low = min(
                    low_indices.size,
                    int(np.floor((remaining + epsilon) / low_cost)),
                )
                candidate_energy = (
                    zero_energy + float(high_prefix[n_high]) + float(low_prefix[n_low])
                )
                candidate_used = n_high * high_cost + n_low * low_cost
                better_energy = candidate_energy > best_energy + 1e-15
                tied_energy = abs(candidate_energy - best_energy) <= 1e-15
                better_work = candidate_used > best_used + epsilon
                # n_high is visited in ascending order, providing the final
                # stable lower-high-class-count tie break.
                if better_energy or (tied_energy and better_work):
                    best_energy = candidate_energy
                    best_used = candidate_used
                    best_high = n_high
                    best_low = n_low
            masks[token, high_order[:best_high]] = True
            masks[token, low_order[:best_low]] = True
            used_variable = best_used

        realized[token] = (
            accounting.fixed_flops + float(used_variable)
        ) / accounting.dense_flops
        retained[token] = float(best_energy) / total_energy[token]

    tolerance = accounting.smallest_positive_fraction + 2e-12
    if bool((realized > requested_fraction + 2e-12).any()):
        raise AssertionError("fixed-cost solver exceeded its requested work budget")
    if bool((requested_fraction - realized > tolerance).any()):
        raise AssertionError("fixed-cost solver underfilled by more than one smallest component")
    return FixedCostMasks(
        masks=masks,
        requested_fraction=requested_fraction,
        realized_fractions=realized,
        retained_participation=retained,
        omitted_participation=1.0 - retained,
        solver=solver,
        work_tolerance_fraction=tolerance,
    )


def stable_unique_masks(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique masks and their first source indices in stable order."""

    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 2:
        raise ValueError("masks must have shape [rows, components]")
    seen: set[bytes] = set()
    rows: list[np.ndarray] = []
    origins: list[int] = []
    for index, row in enumerate(masks):
        key = np.packbits(row, bitorder="little").tobytes()
        if key in seen:
            continue
        seen.add(key)
        rows.append(row.copy())
        origins.append(index)
    if not rows:
        return np.empty((0, masks.shape[1]), dtype=bool), np.empty(0, dtype=np.int64)
    return np.stack(rows), np.asarray(origins, dtype=np.int64)


def oracle_assign_templates(
    salience: np.ndarray,
    templates: np.ndarray,
) -> OracleTemplateAssignment:
    """Choose the frozen template retaining most held-out participation."""

    salience = np.asarray(salience, dtype=np.float64)
    templates = np.asarray(templates, dtype=bool)
    if salience.ndim != 2 or templates.ndim != 2:
        raise ValueError("salience and templates must both be matrices")
    if salience.shape[1] != templates.shape[1] or templates.shape[0] == 0:
        raise ValueError("nonempty template/component dimensions must match")
    energy = np.square(salience)
    total = np.maximum(energy.sum(axis=1, keepdims=True), 1e-30)
    retained_surface = (energy @ templates.T.astype(np.float64)) / total
    assignment = np.argmax(retained_surface, axis=1).astype(np.int64)
    retained = retained_surface[np.arange(salience.shape[0]), assignment]
    return OracleTemplateAssignment(
        assignment=assignment,
        retained_participation=retained,
        omitted_participation=1.0 - retained,
    )


def template_work_fractions(
    templates: np.ndarray,
    accounting: WorkAccounting,
) -> np.ndarray:
    """Return exact selected-block work fraction for each template."""

    templates = np.asarray(templates, dtype=bool)
    if templates.ndim != 2 or templates.shape[1] != accounting.variable_flops.size:
        raise ValueError("template/component work shape mismatch")
    active = accounting.fixed_flops + templates.astype(np.float64) @ accounting.variable_flops
    return active / accounting.dense_flops


def assigned_work_fractions(
    templates: np.ndarray,
    assignment: np.ndarray,
    accounting: WorkAccounting,
) -> np.ndarray:
    """Return per-token work fractions after template assignment."""

    assignment = np.asarray(assignment, dtype=np.int64)
    costs = template_work_fractions(templates, accounting)
    if assignment.ndim != 1 or bool((assignment < 0).any()) or bool((assignment >= costs.size).any()):
        raise ValueError("assignment contains an invalid template index")
    return costs[assignment]


def equal_organ_component_weights(
    groups: Mapping[str, np.ndarray],
    n_components: int,
) -> np.ndarray:
    """Give each layer/axis organ equal total medoid-discovery weight."""

    weights = np.zeros(n_components, dtype=np.float64)
    for indices_raw in groups.values():
        indices = np.asarray(indices_raw, dtype=np.int64)
        if indices.size:
            weights[indices] = 1.0 / indices.size
    if bool((weights <= 0.0).any()):
        raise ValueError("every component must belong to exactly one nonempty organ")
    return weights
