from __future__ import annotations

import itertools

import numpy as np
import pytest

from clr_optimize.phase_regime_fixed_cost import (
    WorkAccounting,
    assigned_work_fractions,
    equal_organ_component_weights,
    fixed_cost_participation_masks,
    llama_component_work,
    oracle_assign_templates,
    stable_unique_masks,
    template_work_fractions,
)
from clr_optimize.phase_regime_oracle import ComponentSpec, llama_template_flops


def _llama_fixture():
    specs = [
        ComponentSpec(0, "head", 0, 1.0),
        ComponentSpec(0, "head", 1, 1.0),
        *[ComponentSpec(0, "mlp", index, 1.0) for index in range(4)],
    ]
    meta = {
        0: {
            "d_model": 4,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 2,
            "d_ff": 4,
        }
    }
    return specs, meta


def test_component_accounting_matches_sealed_template_accounting() -> None:
    specs, meta = _llama_fixture()
    accounting = llama_component_work(specs, meta, context_tokens=10)
    assert accounting.positive_cost_classes == (24.0, 112.0)
    assert accounting.fixed_kv_flops == 32.0
    assert accounting.fixed_unmaskable_component_flops == 0.0
    assert accounting.fixed_flops == 32.0
    assert accounting.dense_flops == 352.0

    templates = np.asarray(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=bool,
    )
    active, full = llama_template_flops(templates, specs, meta, context_tokens=10)
    assert full == accounting.dense_flops
    assert np.array_equal(
        active,
        accounting.fixed_kv_flops
        + templates.astype(np.float64) @ accounting.variable_flops,
    )
    assert np.allclose(template_work_fractions(templates, accounting), active / full)


def test_unmaskable_computational_components_are_charged_as_fixed_work() -> None:
    specs, meta = _llama_fixture()
    specs[1] = ComponentSpec(0, "head", 1, 1.0, intervention_supported=False)
    accounting = llama_component_work(specs, meta, context_tokens=10)

    assert accounting.fixed_kv_flops == 32.0
    assert accounting.fixed_unmaskable_component_flops == 112.0
    assert accounting.fixed_flops == 144.0
    assert accounting.variable_flops.tolist() == [
        112.0,
        0.0,
        24.0,
        24.0,
        24.0,
        24.0,
    ]
    assert accounting.dense_flops == 352.0

    all_variable_off = np.zeros((1, len(specs)), dtype=bool)
    assert template_work_fractions(all_variable_off, accounting).tolist() == [
        144.0 / 352.0
    ]


def test_two_cost_solver_matches_brute_force_proxy_optimum() -> None:
    accounting = WorkAccounting(
        variable_flops=np.asarray([5.0, 5.0, 2.0, 2.0]),
        fixed_kv_flops=1.0,
        dense_flops=15.0,
        positive_cost_classes=(2.0, 5.0),
        context_tokens=8,
    )
    salience = np.asarray(
        [
            [3.0, 2.0, 2.2, 2.1],
            [0.1, 5.0, 3.0, 2.0],
        ]
    )
    target = 0.8  # total 12 FLOPs; 11 variable FLOPs available
    result = fixed_cost_participation_masks(salience, accounting, target)

    for token, chosen in enumerate(result.masks):
        chosen_energy = float(np.square(salience[token, chosen]).sum())
        chosen_work = float(accounting.variable_flops[chosen].sum())
        best_energy = -1.0
        best_work = -1.0
        for bits in itertools.product((False, True), repeat=4):
            mask = np.asarray(bits, dtype=bool)
            work = float(accounting.variable_flops[mask].sum())
            if work <= 11.0 + 1e-12:
                energy = float(np.square(salience[token, mask]).sum())
                if energy > best_energy + 1e-15 or (
                    abs(energy - best_energy) <= 1e-15 and work > best_work
                ):
                    best_energy, best_work = energy, work
        assert chosen_energy == best_energy
        assert chosen_work == best_work
    assert bool((result.realized_fractions <= target).all())
    assert bool(
        (target - result.realized_fractions <= result.work_tolerance_fraction).all()
    )


def test_one_cost_solver_fills_to_one_component_and_keeps_zero_cost_active() -> None:
    accounting = WorkAccounting(
        variable_flops=np.asarray([2.0, 2.0, 2.0, 0.0]),
        fixed_kv_flops=2.0,
        dense_flops=8.0,
        positive_cost_classes=(2.0,),
        context_tokens=4,
    )
    salience = np.asarray([[1.0, 4.0, 3.0, 0.5]])
    result = fixed_cost_participation_masks(salience, accounting, 0.625)
    assert result.masks.tolist() == [[False, True, False, True]]
    assert result.realized_fractions.tolist() == [0.5]
    assert 0.625 - result.realized_fractions[0] <= accounting.smallest_positive_fraction


def test_more_than_two_cost_classes_fail_closed() -> None:
    accounting = WorkAccounting(
        variable_flops=np.asarray([1.0, 2.0, 3.0]),
        fixed_kv_flops=1.0,
        dense_flops=7.0,
        positive_cost_classes=(1.0, 2.0, 3.0),
        context_tokens=4,
    )
    with pytest.raises(RuntimeError, match="one or two"):
        fixed_cost_participation_masks(np.ones((1, 3)), accounting, 0.8)


def test_oracle_assignment_and_assigned_costs_are_template_bound() -> None:
    salience = np.asarray([[3.0, 0.1, 2.0], [0.1, 4.0, 1.0]])
    templates = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=bool)
    assignment = oracle_assign_templates(salience, templates)
    assert assignment.assignment.tolist() == [0, 1]
    assert bool((assignment.retained_participation > 0.9).all())

    accounting = WorkAccounting(
        variable_flops=np.asarray([2.0, 2.0, 2.0]),
        fixed_kv_flops=1.0,
        dense_flops=7.0,
        positive_cost_classes=(2.0,),
        context_tokens=4,
    )
    costs = assigned_work_fractions(
        templates, assignment.assignment, accounting
    )
    assert np.allclose(costs, [5.0 / 7.0, 3.0 / 7.0])


def test_unique_masks_and_equal_organ_weights_are_stable() -> None:
    masks = np.asarray(
        [[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool
    )
    unique, origins = stable_unique_masks(masks)
    assert unique.tolist() == [[True, False, True, False], [False, True, False, True]]
    assert origins.tolist() == [0, 2]
    weights = equal_organ_component_weights(
        {"head": np.asarray([0, 1]), "mlp": np.asarray([2, 3])}, 4
    )
    assert weights.tolist() == [0.5, 0.5, 0.5, 0.5]
