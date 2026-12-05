from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from clr_optimize.phase_regime_oracle import (
    ComponentSpec,
    additive_template_costs,
    apply_template_assignments,
    capture_participation,
    energy_support_masks,
    farthest_first_templates,
    language_model_metrics,
    llama_template_costs,
    llama_template_flops,
    oracle_assignment_curve,
)


def test_energy_support_is_group_local_and_stable() -> None:
    specs = [
        ComponentSpec(0, "head", 0, 1.0),
        ComponentSpec(0, "head", 1, 1.0),
        ComponentSpec(0, "mlp", 0, 1.0),
        ComponentSpec(0, "mlp", 1, 1.0),
        ComponentSpec(0, "moe", 0, 0.0, False),
        ComponentSpec(0, "moe", 1, 0.0, False),
    ]
    salience = np.asarray([[3.0, 1.0, 4.0, 3.0, 0.9, 0.1]])
    groups = {
        "L0:head": np.asarray([0, 1]),
        "L0:mlp": np.asarray([2, 3]),
        "L0:moe": np.asarray([4, 5]),
    }
    active = energy_support_masks(
        salience,
        groups,
        {"head": 0.8, "mlp": 0.8, "moe": 0.8},
        specs,
    )
    # Head and MoE reach 80% with their strongest item. MLP needs both
    # because 4^2 / (4^2 + 3^2) = 0.64.
    assert active.tolist() == [[True, False, True, True, True, False]]


def test_farthest_first_templates_are_observed_and_deterministic() -> None:
    rows = np.asarray(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 0, 1, 1],
            [0, 1, 0, 1],
        ],
        dtype=bool,
    )
    weights = np.asarray([0.5, 0.5, 0.5, 0.5])
    first, first_idx = farthest_first_templates(rows, 3, weights)
    second, second_idx = farthest_first_templates(rows, 3, weights)
    assert np.array_equal(first, second)
    assert first_idx == second_idx
    assert all(any(np.array_equal(template, row) for row in rows) for template in first)


def test_oracle_prefers_dense_at_zero_and_cheaper_templates_with_price() -> None:
    specs = [ComponentSpec(0, "head", 0, 1.0), ComponentSpec(0, "head", 1, 1.0)]
    salience = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    templates = np.asarray([[1, 1], [1, 0], [0, 0]], dtype=bool)
    costs = additive_template_costs(templates, specs)
    curve = oracle_assignment_curve(salience, templates, costs, [0.0, 2.0])
    assert curve[0]["assignment"].tolist() == [0, 0]
    assert curve[0]["mean_compute_fraction"] == 1.0
    assert curve[1]["mean_compute_fraction"] < 1.0


def test_llama_flop_proxy_keeps_gqa_kv_generation_dense() -> None:
    specs = [ComponentSpec(0, "head", index, 1.0) for index in range(4)]
    templates = np.asarray([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=bool)
    meta = {0: {"d_model": 4, "n_heads": 4, "n_kv_heads": 2, "head_dim": 1, "d_ff": 0}}
    active, full = llama_template_flops(templates, specs, meta, context_tokens=10)
    fractions = llama_template_costs(templates, specs, meta, context_tokens=10)
    # Dense MACs: 4 * (2*4 + 2*10) + 2 * (2*4) = 128; FLOPs = 256.
    # One active Q head still pays both K/V groups: (28 + 16) MACs = 88 FLOPs.
    assert full == 256.0
    assert active.tolist() == [256.0, 88.0]
    assert np.allclose(fractions, [1.0, 88.0 / 256.0])


class _ToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = SimpleNamespace(o_proj=nn.Linear(4, 4, bias=False))
        self.mlp = SimpleNamespace(
            up_proj=nn.Linear(4, 6, bias=False),
            down_proj=nn.Linear(6, 4, bias=False),
        )
        # SimpleNamespace children are not registered automatically.
        self.add_module("o_proj_registered", self.self_attn.o_proj)
        self.add_module("up_proj_registered", self.mlp.up_proj)
        self.add_module("down_proj_registered", self.mlp.down_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_write = self.self_attn.o_proj(x)
        hidden = torch.relu(self.mlp.up_proj(x))
        mlp_write = self.mlp.down_proj(hidden)
        return x + attention_write + mlp_write


class _ToyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(17, 4)
        self.layers = nn.ModuleList([_ToyLayer()])
        self.lm_head = nn.Linear(4, 17, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        del attention_mask
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(x))


class _ToyInfo:
    d_model = 4

    def __init__(self, model: _ToyLM) -> None:
        self.layer_list = model.layers

    @staticmethod
    def get_o_proj(layer: _ToyLayer) -> nn.Module:
        return layer.self_attn.o_proj

    @staticmethod
    def get_num_heads(layer: _ToyLayer) -> int:
        del layer
        return 2

    @staticmethod
    def get_num_kv_heads(layer: _ToyLayer) -> int:
        del layer
        return 1

    @staticmethod
    def is_moe_layer(layer: _ToyLayer) -> bool:
        del layer
        return False


def test_real_hooks_have_dense_identity_and_sparse_effect() -> None:
    torch.manual_seed(4)
    model = _ToyLM().eval()
    info = _ToyInfo(model)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
    }
    capture = capture_participation(model, info, inputs, [0])
    assert capture.salience.shape == (5, 8)  # 2 heads + 6 MLP channels

    dense = np.ones((1, 8), dtype=bool)
    assignment = np.zeros(5, dtype=np.int64)
    identity_logits = apply_template_assignments(
        model, info, inputs, capture, dense, assignment
    )
    assert torch.equal(identity_logits, capture.logits)
    identity_metrics = language_model_metrics(
        capture.logits, identity_logits, inputs["input_ids"], inputs["attention_mask"]
    )
    assert identity_metrics["delta_nll"] == 0.0
    assert identity_metrics["p99_kl"] == 0.0
    assert identity_metrics["top1_agreement"] == 1.0

    zero = np.zeros((1, 8), dtype=bool)
    sparse_logits = apply_template_assignments(model, info, inputs, capture, zero, assignment)
    assert not torch.equal(sparse_logits, capture.logits)
    sparse_metrics = language_model_metrics(
        capture.logits, sparse_logits, inputs["input_ids"], inputs["attention_mask"]
    )
    assert sparse_metrics["mean_kl"] > 0.0
    for key in (
        "p95_token_delta_nll",
        "p99_token_delta_nll",
        "max_token_delta_nll",
        "worst_5pct_mean_delta_nll",
        "p95_kl",
        "p99_kl",
        "max_kl",
    ):
        assert key in sparse_metrics
