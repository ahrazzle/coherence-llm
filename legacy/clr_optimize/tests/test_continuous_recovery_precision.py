"""Explicit mask producer and continuous micro-transaction regression fixtures."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

import clr_optimize.continuous_clr as continuous
import clr_optimize.shannon_recovery as recovery
from clr_optimize.prune_recovery_masks import build_recovery_keep_masks

TARGETS = ["q_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight"]


class Model(nn.Module):
    def __init__(self, dtype=torch.bfloat16, layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, nn.Linear(4, 4, bias=False, dtype=dtype))
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(4, 6, bias=False, dtype=dtype)
            layer.mlp.up_proj = nn.Linear(4, 6, bias=False, dtype=dtype)
            layer.mlp.down_proj = nn.Linear(6, 4, bias=True, dtype=dtype)
            self.layers.append(layer)
        for parameter in self.parameters():
            nn.init.constant_(parameter, .01)

    def forward(self, input_ids, labels=None):
        return SimpleNamespace(loss=sum(p.float().sum() for p in self.parameters()) * .001)


class Info:
    n_heads, head_dim, d_model = 2, 2, 4

    def __init__(self, model):
        self.layer_list = model.layers
        self.n_layers = len(model.layers)

    @staticmethod
    def get_o_proj(layer):
        return layer.self_attn.o_proj

    @staticmethod
    def get_head_dim(layer):
        return 2

    @staticmethod
    def get_num_heads(layer):
        return 2


def unit(kind, layer=0, index=0):
    return continuous.PrunableUnit(kind, layer, index, 0, .1)


def state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def assert_state(model, expected):
    assert set(dict(model.named_parameters())) == set(expected)
    assert all(torch.equal(p, expected[n]) for n, p in model.named_parameters())


@pytest.mark.parametrize("units", [
    [unit("head", index=1)], [unit("channel", index=5)], [unit("qk_pair", index=1)],
    [unit("layer")], [unit("head"), unit("layer"), unit("channel", index=2)],
    [unit("head", 0), unit("channel", 1, 3), unit("qk_pair", 1, 0)],
])
def test_explicit_masks_match_actual_pruner_and_reenforcer(units):
    model = Model()
    info = Info(model)
    targets = recovery._recovery_params(model, TARGETS)
    before = state(model)
    masks = build_recovery_keep_masks(model, info, units, targets)
    assert set(masks) == {n for n, _ in targets}
    assert all(m.dtype == torch.bool and m.device.type == "cpu" for m in masks.values())
    assert_state(model, before)  # The mask producer itself is read-only.
    for candidate in units:
        continuous._prune_unit(model, info, candidate)
    for name, parameter in targets:
        assert torch.equal(parameter, before[name].masked_fill(~masks[name], 0))
    with torch.no_grad():
        for _, parameter in targets:
            parameter.fill_(1)
    continuous._reapply_prune_masks(model, info, units)
    for name, parameter in targets:
        assert torch.equal(parameter.bool(), masks[name])
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters()
               if "k_proj" in n or "v_proj" in n)


def test_incidental_zeros_do_not_become_permanent_pruning_masks():
    model = Model()
    with torch.no_grad():
        model.layers[1].self_attn.q_proj.weight[0, 0] = 0
    targets = recovery._recovery_params(model, TARGETS)
    masks = build_recovery_keep_masks(model, Info(model), [unit("head")], targets)
    assert masks["layers.1.self_attn.q_proj.weight"].all()


@pytest.mark.parametrize("candidate", [
    unit("head", -1), unit("head", 2), unit("head", index=-1), unit("head", index=2),
    unit("channel", index=6), unit("qk_pair", index=4), unit("layer", index=1),
    unit("mlp_mode"),
])
def test_invalid_destinations_are_rejected_before_mutation(candidate):
    model = Model()
    before = state(model)
    with pytest.raises(ValueError):
        build_recovery_keep_masks(model, Info(model), [candidate], recovery._recovery_params(model, TARGETS))
    assert_state(model, before)


def test_computed_or_transposed_layout_fails_closed():
    model = Model()
    other = nn.Module()
    other.weight = nn.Parameter(torch.ones(4, 4))
    model.layers[0].self_attn.o_proj = other
    with pytest.raises(ValueError, match="nn.Linear"):
        build_recovery_keep_masks(model, Info(model), [unit("head")], recovery._recovery_params(model, TARGETS))


def test_fused_expert_masks_do_not_invent_2d_repair_targets():
    model = Model()
    experts = nn.Module()
    experts.gate_up_proj = nn.Parameter(torch.ones(2, 12, 4))
    experts.down_proj = nn.Parameter(torch.ones(2, 4, 6))
    model.layers[0].experts = experts
    targets = recovery._recovery_params(model, TARGETS)
    masks = build_recovery_keep_masks(model, Info(model), [unit("expert", index=1)], targets)
    assert all(mask.all() for mask in masks.values())
    assert not any("experts" in name for name in masks)
    continuous._prune_unit(model, Info(model), unit("expert", index=1))
    continuous._reapply_prune_masks(model, Info(model), [unit("expert", index=1)])
    assert not experts.gate_up_proj[1].count_nonzero() and not experts.down_proj[1].count_nonzero()
    assert experts.gate_up_proj[0].all() and experts.down_proj[0].all()


def test_mean_replacement_restores_exact_saved_bias_not_rounded_subtraction():
    model = Model()
    info = Info(model)
    bias = model.layers[0].mlp.down_proj.bias
    original = bias.detach().clone()
    candidate = unit("channel")
    snapshot = continuous._prune_channel(model, info, candidate, mean_activation=1000.)
    assert not torch.equal(bias.detach() - snapshot["bias_delta"], original)
    continuous._restore_channel(model, info, candidate, snapshot)
    assert model.layers[0].mlp.down_proj.bias is bias
    assert torch.equal(bias, original)


@pytest.fixture
def rig(monkeypatch):
    model = Model()
    info = Info(model)
    context = recovery.RecoveryContext(
        fiedler_vec=np.ones(4), lambda_2=.1, adj=np.zeros((4, 4)),
        fiedler_per_head={(l, h): .5 for l in range(2) for h in range(2)},
        casimir_bases={(l, role): torch.eye(4) for l in range(2) for role in ("qkv_in", "o_in")},
        k_bar=1., head_labels=None, head_dirs={}, a9_states={l: recovery.A9State() for l in range(2)},
        baseline_iphase_local=.5, baseline_iphase_global=.5, hc_G=0, hc_levels=[],
        baseline_eigvals=np.zeros(4), n_layers=2, n_heads=2)
    monkeypatch.setattr(continuous, "build_recovery_context", lambda *a, **k: context)
    monkeypatch.setattr(continuous, "_canonical_eval_loss", lambda *a, **k: 1.)
    monkeypatch.setattr(recovery, "_eval_ce", lambda *a, **k: 1.1)
    monkeypatch.setattr(recovery, "_fiedler_weight_gradient", lambda g, *a, **k: g)
    monkeypatch.setattr(recovery, "_a9_noise_fractions_for_step", lambda *a, **k: {0: 0., 1: 0.})
    monkeypatch.setattr(recovery, "capture_head_write_directions", lambda *a, **k: {})
    monkeypatch.setattr(recovery, "measure_head_iphase_local", lambda *a, **k: (.5, .5, 1, None))
    monkeypatch.setattr(recovery, "full_plm_snapshot", lambda *a, **k: {"npd_spec": 0, "npd_rec": 0})
    # Fixed-graph instrument: these tests exercise mutation custody, not graph estimation.
    monkeypatch.setattr(recovery, "_build_coupling_graph_fixed", lambda *a, **k: (np.ones(4), .1, np.zeros((4, 4))))
    monkeypatch.setattr(recovery, "_compute_k_bar", lambda *a, **k: 1.)
    batches = [torch.tensor([[1, 2, 3]])]

    def run(**overrides):
        kwargs = dict(max_iterations=2, micro_cycle_steps=8, micro_cycle_eta=.001,
                      rebase_every=1000, max_batch_size=1, recovery_band_size=1,
                      recovery_optimizer="sgd_momentum", verbose=False)
        kwargs.update(overrides)
        return continuous.continuous_clr_compress(model, info, batches, batches, 1., **kwargs)
    return model, info, context, run


@pytest.mark.parametrize("precision", ["parameter", "fp32_master"])
def test_actual_micro_recovery_rotates_bands_and_preserves_cumulative_masks(rig, precision):
    model, info, context, run = rig
    original = state(model)
    model.train()
    model.layers[1].eval()
    modes = [m.training for m in model.modules()]
    result = run(max_iterations=4, micro_cycle_steps=64, recovery_update_precision=precision,
                 mask_recovery_updates=True, record_recovery_updates=True)
    assert result.units_pruned == 4 and result.units_rejected == 0
    assert [r["band_before"] for r in result.recovery_update_receipts] == [0, 1, 0, 1]
    assert [r["band_after"] for r in result.recovery_update_receipts] == [1, 0, 1, 0]
    assert context.recovery_step_index == 256 and context.recovery_call_index == 4
    assert [m.training for m in model.modules()] == modes
    assert all(not info.get_o_proj(layer).weight.count_nonzero() for layer in model.layers)
    for record in result.recovery_update_receipts:
        publication = record["inner_publication"]
        assert publication["precision"] == precision
        assert publication["master_state_bytes"] == (128 if precision == "fp32_master" else 0)
        assert record["mask_inventory_cpu_bytes"] == 64
        assert record["outer_snapshot_bytes"] == 64
        assert record["accepted_by_outer_loop"]
        assert len(publication["steps"]) == 64
    for name, parameter in model.named_parameters():
        if "q_proj" in name:
            assert torch.equal(parameter, original[name]) if precision == "parameter" else bool((parameter < original[name]).all())
        elif "k_proj" in name or "v_proj" in name or "mlp" in name:
            assert torch.equal(parameter, original[name])


@pytest.mark.parametrize("failure", ["outer_reject", "inner_gate", "exception"])
def test_outer_batch_restores_nonpruned_repair_weights_and_context(rig, monkeypatch, failure):
    model, _, context, run = rig
    original = state(model)

    def fake_recovery(*a, **k):
        with torch.no_grad():
            model.layers[0].self_attn.q_proj.weight.add_(1)
            model.layers[0].self_attn.o_proj.weight[:, 2:].add_(2)
        context.current_band_idx = 1
        context.recovery_step_index = 500
        context.lambda_2 = 42.
        if failure == "exception":
            raise RuntimeError("injected failure after repair")
        return SimpleNamespace(pre_recovery_loss=1.1,
            post_recovery_loss=1.5 if failure == "outer_reject" else 1.1,
            gate_rollbacks=1 if failure == "inner_gate" else 0, knowledge_gate_rollbacks=0,
            effective_update_diagnostics={"mock_inner": True})

    monkeypatch.setattr(continuous, "shannon_recovery", fake_recovery)
    if failure == "exception":
        with pytest.raises(RuntimeError, match="injected failure"):
            run(max_iterations=1, recovery_update_precision="fp32_master")
    else:
        result = run(max_iterations=1, recovery_update_precision="fp32_master", record_recovery_updates=True)
        assert result.units_pruned == 0 and result.units_rejected == 1
        assert result.gate_rollbacks == 1
        assert result.recovery_update_receipts[0]["accepted_by_outer_loop"] is False
        assert result.recovery_update_receipts[0]["band_after"] == 0
    assert_state(model, original)
    assert context.current_band_idx == context.recovery_step_index == 0
    assert context.lambda_2 == .1


def test_exception_in_later_prune_restores_earlier_batch_members(rig, monkeypatch):
    model, _, context, run = rig
    original = state(model)
    incumbent = continuous._prune_unit
    calls = []

    def prune(*a, **k):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("second prune failed")
        return incumbent(*a, **k)

    monkeypatch.setattr(continuous, "_prune_unit", prune)
    with pytest.raises(RuntimeError, match="second prune"):
        run(max_iterations=1, max_batch_size=2, recovery_update_precision="fp32_master")
    assert_state(model, original)
    assert context.recovery_step_index == 0


def test_mask_callback_persists_accepted_prune_during_rejected_next_batch(rig, monkeypatch):
    model, _, context, run = rig
    incumbent = continuous.shannon_recovery
    calls = []

    def repair(*a, **k):
        calls.append(True)
        if len(calls) == 1:
            return incumbent(*a, **k)
        with torch.no_grad():
            model.layers[1].self_attn.q_proj.weight.add_(2)
        raise RuntimeError("second band failed")

    monkeypatch.setattr(continuous, "shannon_recovery", repair)
    original_band1 = model.layers[1].self_attn.q_proj.weight.detach().clone()
    with pytest.raises(RuntimeError, match="second band"):
        run(recovery_update_precision="fp32_master")
    assert not model.layers[0].self_attn.o_proj.weight[:, :2].count_nonzero()
    assert model.layers[0].self_attn.o_proj.weight[:, 2:].count_nonzero() == 8
    assert torch.equal(model.layers[1].self_attn.q_proj.weight, original_band1)
    assert model.layers[1].self_attn.o_proj.weight.count_nonzero() == 16
    assert context.current_band_idx == 1 and context.recovery_step_index == 8


@pytest.mark.parametrize("kwargs", [
    {"recovery_update_precision": "float64"}, {"record_recovery_updates": 1}, {"mask_recovery_updates": "yes"},
])
def test_new_options_reject_invalid_values_before_mutation(rig, kwargs):
    model, _, _, run = rig
    original = state(model)
    with pytest.raises((TypeError, ValueError)):
        run(**kwargs)
    assert_state(model, original)


def test_random_llama_public_api_smoke_with_real_context_and_no_downloads():
    from transformers import LlamaConfig, LlamaForCausalLM
    from clr_optimize.model_info import ModelInfo
    from clr_optimize._utils import eval_loss
    torch.manual_seed(890905)
    config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=12,
                         num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=32, attention_dropout=0.)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).bfloat16().eval()
    info = ModelInfo(model)
    batches = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])]
    baseline = eval_loss(model, batches, "cpu")
    result = continuous.continuous_clr_compress(
        model, info, batches, batches, baseline, max_iterations=1, max_batch_size=1,
        micro_cycle_steps=2, rebase_every=1000, recovery_band_size=1,
        recovery_update_precision="fp32_master", record_recovery_updates=True,
        gate_ce_overrun=10., min_iphase_drop_from_baseline=-2., verbose=False)
    assert result.units_pruned == 1
    assert np.isfinite(result.post_compression_loss)
    assert result.mask_recovery_updates
    assert result.recovery_update_receipts[0]["accepted_by_outer_loop"]
    chosen = result.units_log[0]
    hd = info.get_head_dim(info.layer_list[chosen.layer])
    assert not info.get_o_proj(info.layer_list[chosen.layer]).weight[:, chosen.index*hd:(chosen.index+1)*hd].count_nonzero()
