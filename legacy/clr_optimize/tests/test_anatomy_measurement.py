"""Hostile measurement-contract tests; no pretrained downloads or GPU required."""

import json
import statistics

import pytest
import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from clr_optimize.anatomy import AnatomyMeasurementError, PRODUCTION_POLICY, scan


class Layer(nn.Module):
    def __init__(self, head_dim, layout="linear", skip_negative=False):
        super().__init__()
        self.head_dim = head_dim
        self.skip_negative = skip_negative
        self.o_proj = nn.Linear(4, 4, bias=False) if layout == "linear" else Conv1D(4, 4)
        weight = torch.tensor([[0.1, 0.4, -0.1, 0.2], [-0.3, 0.2, 0.1, 0.4],
                               [0.1, 0.2, -0.5, 0.3], [0.2, -0.1, 0.2, 0.1]])
        with torch.no_grad():
            self.o_proj.weight.copy_(weight if layout == "linear" else weight.T)
            if layout != "linear":
                self.o_proj.bias.zero_()

    def forward(self, hidden):
        if self.skip_negative and hidden[0, 0, 0] < 0:
            return hidden
        return hidden + self.o_proj(hidden)


class Model(nn.Module):
    def __init__(self, dims=(1, 2, 4), layout="linear"):
        super().__init__()
        self.layers = nn.ModuleList([Layer(d, layout) for d in dims])
        self.calls = 0
        self.fail_call = None

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        if self.calls == self.fail_call:
            raise RuntimeError("injected calibration failure")
        for layer in self.layers:
            input_ids = layer(input_ids)
        return input_ids


class Info:
    tau = 0.1

    def __init__(self, model):
        self.layer_list = model.layers
        self.n_layers = len(model.layers)

    def get_num_heads(self, layer):
        return 4 // layer.head_dim

    def get_head_dim(self, layer):
        return layer.head_dim

    def get_o_proj(self, layer):
        return layer.o_proj


def batches():
    return [torch.tensor([[[1., 2., 3., 4.], [3., -1., 0., 2.]]]),
            torch.tensor([[[-2., 1., -3., 0.5], [0.5, 3., 1., -2.]]])]


def assert_clean(model):
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def reference(model, data):
    heads, layer_values = {}, {}
    with torch.no_grad():
        for batch in data:
            x = batch
            for idx, layer in enumerate(model.layers):
                w = layer.o_proj.weight if isinstance(layer.o_proj, nn.Linear) else layer.o_proj.weight.T
                for h in range(4 // layer.head_dim):
                    start, end = h * layer.head_dim, (h + 1) * layer.head_dim
                    write = x[..., start:end] @ w[:, start:end].T
                    heads.setdefault((idx, h), []).append(float(
                        torch.nn.functional.cosine_similarity(write, x, dim=-1).mean()))
                next_x = layer(x)
                layer_values.setdefault(idx, []).append(float(
                    torch.nn.functional.cosine_similarity(next_x - x, x, dim=-1).mean()))
                x = next_x
    return heads, layer_values


@pytest.mark.parametrize("layout", ["linear", "conv1d"])
def test_mixed_head_dimensions_and_projection_layout_match_independent_writes(layout):
    model = Model(layout=layout)
    expected, layer_values = reference(model, batches())
    result = scan(model, Info(model), batches(), "cpu")
    assert result.measurement_contract["expected_heads"] == 7
    assert result.measurement_contract["measured_heads"] == 7
    assert result.measurement_contract["coverage_complete"]
    assert result.measurement_contract["detector_policy"] == PRODUCTION_POLICY
    assert not result.measurement_contract["published_exp98_equivalence_claimed"]
    for row in result.head_measurements:
        assert row["batches"] == 2
        assert row["mean_cosine"] == pytest.approx(statistics.fmean(expected[row["layer"], row["head"]]))
    for idx, values in layer_values.items():
        assert result.layer_data[idx]["elig"] == pytest.approx(statistics.fmean(values))
    assert abs(layer_values[0][0] - layer_values[0][-1]) > 0.01
    assert_clean(model)


def test_batch_reordering_preserves_aggregate():
    model = Model()
    a = scan(model, Info(model), batches(), "cpu")
    b = scan(model, Info(model), list(reversed(batches())), "cpu")
    assert a.profile == b.profile
    assert a.head_measurements == b.head_measurements


def test_missing_head_observation_fails_instead_of_becoming_dead():
    model = Model(dims=(2,))
    model.layers[0].skip_negative = True
    with pytest.raises(AnatomyMeasurementError, match="Incomplete head coverage"):
        scan(model, Info(model), batches(), "cpu")
    assert_clean(model)


def test_duplicate_calls_cannot_compensate_for_missing_batch_observations():
    model = Model(dims=(2,))
    layer = model.layers[0]

    def malformed(hidden):
        if hidden[0, 0, 0] < 0:
            return hidden  # zero observations on the second batch
        return hidden + layer.o_proj(hidden) + layer.o_proj(hidden)  # two on the first

    layer.forward = malformed
    with pytest.raises(AnatomyMeasurementError, match="Incomplete head coverage"):
        scan(model, Info(model), batches(), "cpu")
    assert_clean(model)


@pytest.mark.parametrize("fail_call", [1, 3])
def test_exception_restores_hooks_and_mixed_module_modes(fail_call):
    model = Model()
    model.train()
    model.layers[0].eval()
    modes = [m.training for m in model.modules()]
    model.fail_call = fail_call
    with pytest.raises(RuntimeError, match="injected"):
        scan(model, Info(model), batches(), "cpu")
    assert [m.training for m in model.modules()] == modes
    assert_clean(model)


def test_success_restores_mixed_module_modes():
    model = Model()
    model.layers[0].eval()
    modes = [m.training for m in model.modules()]
    scan(model, Info(model), batches(), "cpu")
    assert [m.training for m in model.modules()] == modes


def test_measured_zero_is_distinct_from_missing():
    model = Model(dims=(2,))
    with torch.no_grad():
        model.layers[0].o_proj.weight.zero_()
    result = scan(model, Info(model), batches(), "cpu")
    assert len(result.dead_heads) == 2
    assert all(r["batches"] == 2 and r["mean_cosine"] == 0 for r in result.head_measurements)


@pytest.mark.parametrize("kind", ["nonfinite", "dimension", "missing_projection", "unsupported"])
def test_bad_measurements_fail_closed_and_cleanup(kind):
    model = Model(dims=(2,))
    info = Info(model)
    data = batches()
    if kind == "nonfinite":
        data[0][0, 0, 0] = float("nan")
    elif kind == "dimension":
        model.layers[0].head_dim = 3
    elif kind == "missing_projection":
        info.get_o_proj = lambda layer: None
    else:
        info.get_o_proj = lambda layer: nn.Identity()
    with pytest.raises(AnatomyMeasurementError):
        scan(model, info, data, "cpu")
    assert_clean(model)


@pytest.mark.parametrize("data,count", [([], 8), (batches(), 0)])
def test_empty_calibration_rejected(data, count):
    model = Model()
    with pytest.raises(AnatomyMeasurementError):
        scan(model, Info(model), data, "cpu", n_scan_batches=count)
    assert_clean(model)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "no_cosine", "nan"])
def test_cached_unknown_or_invalid_measurements_rejected(tmp_path, defect):
    model = Model(dims=(2,))
    rows = [{"layer": 0, "head": i, "regime": "dead", "mean_cosine": 0.0} for i in range(2)]
    if defect == "missing": rows.pop()
    if defect == "duplicate": rows.append(dict(rows[0]))
    if defect == "no_cosine": rows[0].pop("mean_cosine")
    if defect == "nan": rows[0]["mean_cosine"] = float("nan")
    path = tmp_path / "phase_a.json"
    path.write_text(json.dumps({"head_couplings": rows}))
    with pytest.raises(AnatomyMeasurementError):
        scan(model, Info(model), batches(), "cpu", phase_a_path=path)
    assert_clean(model)


def test_valid_external_cache_has_separate_policy_and_hash(tmp_path):
    model = Model(dims=(2,))
    rows = [{"layer": 0, "head": i, "regime": "dead", "mean_cosine": 0.0} for i in range(2)]
    path = tmp_path / "phase_a.json"
    path.write_text(json.dumps({"head_couplings": rows}))
    result = scan(model, Info(model), batches(), "cpu", phase_a_path=path)
    assert result.measurement_contract["detector_policy"].startswith("external-phase-a")
    assert len(result.measurement_contract["cached_phase_a_sha256"]) == 64


@pytest.mark.parametrize("family", ["llama", "gpt2"])
def test_real_transformer_implementations_without_download_or_weight_mutation(family):
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
    from clr_optimize.model_info import ModelInfo

    torch.manual_seed(890904)
    if family == "llama":
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=32))
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=2,
            n_head=4, n_positions=32))
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    data = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), torch.tensor([[8, 3, 5, 7, 1, 2, 4, 6]])]
    result = scan(model, ModelInfo(model), data, "cpu")
    assert result.measurement_contract["measured_heads"] == 8
    assert all(r["batches"] == 2 for r in result.head_measurements)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert_clean(model)
