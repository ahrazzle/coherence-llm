from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from clr_optimize.continuous_clr import (
    _count_active_params,
    _rank_experts,
    _rank_heads,
    _snapshot_removed_active_count,
    continuous_clr_compress,
)


class _HeadInfo:
    d_model = 4

    def __init__(self, layer):
        self.layer_list = [layer]

    @staticmethod
    def get_o_proj(layer):
        return layer.self_attn.o_proj

    @staticmethod
    def get_head_dim(_layer):
        return 2

    @staticmethod
    def get_num_heads(_layer):
        return 2


def test_head_ledger_charges_only_persistently_zeroed_o_slice():
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.o_proj = nn.Linear(4, 4, bias=False)
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    info = _HeadInfo(layer)
    context = SimpleNamespace(
        fiedler_per_head={(0, 0): 0.1, (0, 1): 0.2},
        k_bar=1.0,
    )
    candidates = _rank_heads(model, info, context, skip=set())
    assert candidates
    assert all(candidate.param_count == 4 * 2 for candidate in candidates)


def test_expert_cost_increases_with_selection_rate():
    experts = SimpleNamespace(
        gate_up_proj=torch.ones((2, 4, 3)),
        down_proj=torch.ones((2, 3, 2)),
    )
    candidates = _rank_experts(
        nn.Module(),
        SimpleNamespace(),
        [(0, None, experts, None, 2, 2)],
        {0: torch.tensor([0.1, 2.0])},
        skip=set(),
    )
    by_index = {candidate.index: candidate for candidate in candidates}
    assert by_index[0].capital_cost < by_index[1].capital_cost


def test_snapshot_delta_is_exact_and_overlap_safe():
    first = {
        "kind": "head",
        "o_slice": torch.tensor([[1.0, 0.0], [2.0, 3.0]]),
    }
    # A later whole-layer snapshot was taken after the first slice was zeroed,
    # so its zeros must not be charged a second time.
    second = {
        "kind": "layer",
        "o_weight": torch.tensor(
            [[0.0, 0.0, 4.0], [0.0, 0.0, 5.0]]
        ),
        "down_weight": torch.tensor([[6.0, 0.0]]),
    }
    assert _snapshot_removed_active_count(first) == 3
    assert _snapshot_removed_active_count(second) == 3


def test_active_parameter_count_includes_zeroed_higher_rank_experts():
    model = nn.Module()
    model.experts = nn.Parameter(torch.tensor([[[1.0, 0.0], [2.0, 3.0]]]))
    model.bias = nn.Parameter(torch.tensor([0.0, 4.0]))
    assert _count_active_params(model, SimpleNamespace()) == 4


def test_public_continuous_clr_rejects_computed_factored_weight_views():
    FactoredLinear = type("FactoredLinear", (nn.Module,), {})
    model = nn.Module()
    model.anchor = nn.Parameter(torch.ones(1))
    model.factored = FactoredLinear()
    batch = torch.ones((1, 2), dtype=torch.long)
    with pytest.raises(ValueError, match="factored modules"):
        continuous_clr_compress(
            model,
            SimpleNamespace(),
            [batch],
            [batch],
            1.0,
            max_iterations=1,
            verbose=False,
        )
