from types import SimpleNamespace

import torch
from torch import nn

from clr_optimize import qk_prune


class _Info:
    def __init__(self, layer, *, global_head_dim, layer_head_dim):
        self.layer_list = [layer]
        self.head_dim = global_head_dim
        self.n_heads = 1
        self.n_kv_heads = 1
        self._layer_head_dim = layer_head_dim

    def get_num_heads(self, _layer):
        return 1

    def get_num_kv_heads(self, _layer):
        return 1

    def get_head_dim(self, _layer):
        return self._layer_head_dim


def _make_layer(*, head_dim=8, d_model=4):
    attn = SimpleNamespace(
        q_proj=nn.Linear(d_model, head_dim, bias=False),
        k_proj=nn.Linear(d_model, head_dim, bias=False),
    )
    with torch.no_grad():
        attn.q_proj.weight.copy_(torch.arange(head_dim * d_model).reshape(head_dim, d_model))
        attn.k_proj.weight.copy_(torch.arange(head_dim * d_model).reshape(head_dim, d_model) + 1)
    return SimpleNamespace(self_attn=attn)


def test_qk_pair_fraction_one_is_true_noop(monkeypatch):
    layer = _make_layer()
    info = _Info(layer, global_head_dim=8, layer_head_dim=8)
    q_before = layer.self_attn.q_proj.weight.detach().clone()
    k_before = layer.self_attn.k_proj.weight.detach().clone()

    def fail_capture(*_args, **_kwargs):
        raise AssertionError("pair_fraction=1.0 should skip before covariance capture")

    monkeypatch.setattr(qk_prune, "_capture_attn_input_cov", fail_capture)

    result = qk_prune.prune_qk_pairs(object(), info, [], "cpu", pair_fraction=1.0)

    assert result.n_layers_pruned == 0
    assert result.q_pairs_dropped_frac == 0.0
    assert result.k_pairs_dropped_frac == 0.0
    assert torch.equal(layer.self_attn.q_proj.weight, q_before)
    assert torch.equal(layer.self_attn.k_proj.weight, k_before)


def test_qk_target_pairs_uses_layer_specific_head_dim(monkeypatch):
    layer = _make_layer(head_dim=8, d_model=4)
    # Simulate models with per-layer head dimensions: a stale global head_dim
    # would keep 1/4 pairs at pair_fraction=.5; the layer-local value keeps 2/4.
    info = _Info(layer, global_head_dim=4, layer_head_dim=8)
    monkeypatch.setattr(
        qk_prune,
        "_capture_attn_input_cov",
        lambda *_args, **_kwargs: {0: torch.eye(4)},
    )

    result = qk_prune.prune_qk_pairs(object(), info, [], "cpu", pair_fraction=0.5)

    assert result.n_layers_pruned == 1
    assert result.q_pairs_dropped_frac == 0.5
    assert result.k_pairs_dropped_frac == 0.5
