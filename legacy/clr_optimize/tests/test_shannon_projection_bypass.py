from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

import clr_optimize.shannon_calibration as calibration_module
import clr_optimize.shannon_recovery as recovery_module
from clr_optimize.shannon_experiment import recovery_result_receipt
from clr_optimize.shannon_recovery import (
    A9State,
    RecoveryContext,
    _project_recovery_gradient,
    shannon_recovery,
)


@pytest.mark.parametrize(
    ("parameter_name", "gradient", "expected"),
    [
        (
            "model.layers.0.self_attn.q_proj.weight",
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[1.0, 0.0], [3.0, 0.0]]),
        ),
        (
            "model.layers.0.self_attn.q_proj.cluster_U.0",
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[1.0, 2.0], [0.0, 0.0]]),
        ),
    ],
)
def test_default_path_preserves_dense_and_factored_projection(
    parameter_name,
    gradient,
    expected,
):
    basis = torch.tensor([[1.0], [0.0]])
    projected = _project_recovery_gradient(
        gradient,
        parameter_name=parameter_name,
        layer_index=0,
        casimir_bases={(0, "qkv_in"): basis},
        d_model=2,
        option_b=True,
        projection_bypass=False,
    )
    assert torch.equal(projected, expected)


@pytest.mark.parametrize(
    "parameter_name",
    [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.cluster_U.0",
    ],
)
def test_bypass_never_calls_dense_or_factored_projector(
    monkeypatch,
    parameter_name,
):
    def projection_must_not_run(*_args, **_kwargs):
        raise AssertionError("Casimir projector ran under projection bypass")

    monkeypatch.setattr(
        recovery_module,
        "project_gradient_through_basis",
        projection_must_not_run,
    )
    monkeypatch.setattr(
        recovery_module,
        "project_gradient_through_basis_axis",
        projection_must_not_run,
    )
    gradient = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    unprojected = _project_recovery_gradient(
        gradient,
        parameter_name=parameter_name,
        layer_index=0,
        casimir_bases={(0, "qkv_in"): torch.tensor([[1.0], [0.0]])},
        d_model=2,
        option_b=True,
        projection_bypass=True,
    )
    assert unprojected is gradient
    assert torch.equal(unprojected, gradient)


class _ToyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(2, 2, bias=False)
        self.o_proj = nn.Linear(2, 2, bias=False)


class _ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _ToyAttention()

    def forward(self, hidden):
        return self.self_attn.o_proj(self.self_attn.q_proj(hidden))


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 2)
        self.layers = nn.ModuleList([_ToyLayer()])

    def forward(self, input_ids, labels=None):
        del labels
        hidden = self.embed_tokens(input_ids)
        hidden = self.layers[0](hidden)
        return SimpleNamespace(loss=hidden.square().mean())


class _ToyInfo:
    def __init__(self, model):
        self.layer_list = list(model.layers)
        self.n_heads = 1
        self.head_dim = 2
        self.n_layers = 1
        self.d_model = 2

    @staticmethod
    def get_o_proj(layer):
        return layer.self_attn.o_proj


def _toy_context() -> RecoveryContext:
    return RecoveryContext(
        fiedler_vec=np.array([1.0]),
        lambda_2=0.1,
        adj=np.zeros((1, 1)),
        fiedler_per_head={(0, 0): 0.5},
        casimir_bases={},
        k_bar=1.0,
        head_labels=None,
        head_dirs={},
        a9_states={0: A9State()},
        baseline_iphase_local=0.5,
        baseline_iphase_global=0.5,
        hc_G=0,
        hc_levels=[],
        baseline_eigvals=np.array([0.0]),
        n_layers=1,
        n_heads=1,
    )


def test_recovery_bypass_keeps_shaping_masks_and_receipt_binding(
    monkeypatch,
):
    torch.manual_seed(89)
    model = _ToyModel()
    info = _ToyInfo(model)
    context = _toy_context()
    calibration = [torch.tensor([[1, 2, 3]], dtype=torch.long)]
    initial_q = model.layers[0].self_attn.q_proj.weight.detach().clone()
    shaping_calls = []
    mask_calls = []
    a9_calls = []
    knowledge_gate_calls = []

    def must_not_validate_or_project(*_args, **_kwargs):
        raise AssertionError("basis machinery ran under projection bypass")

    def record_shaping(gradient, *_args, **_kwargs):
        shaping_calls.append(gradient.detach().clone())
        return gradient

    monkeypatch.setattr(
        recovery_module,
        "_validate_protective_basis_coverage",
        must_not_validate_or_project,
    )
    monkeypatch.setattr(
        recovery_module,
        "project_gradient_through_basis",
        must_not_validate_or_project,
    )
    monkeypatch.setattr(
        recovery_module,
        "project_gradient_through_basis_axis",
        must_not_validate_or_project,
    )
    monkeypatch.setattr(
        recovery_module,
        "_fiedler_weight_gradient",
        record_shaping,
    )
    monkeypatch.setattr(
        recovery_module,
        "_a9_noise_fractions_for_step",
        lambda *args, **kwargs: (
            a9_calls.append((args, kwargs))
            or {0: 0.0}
        ),
    )
    monkeypatch.setattr(
        recovery_module,
        "_eval_ce",
        lambda *_args, **_kwargs: 1.0,
    )
    monkeypatch.setattr(
        recovery_module,
        "full_plm_snapshot",
        lambda *_args, **_kwargs: {"npd_spec": 0, "npd_rec": 0},
    )
    gate_measurement = {
        "batch_sha256": "a" * 64,
        "answer_tokens": 1,
        "answer_nll": 1.0,
        "mean_correct_margin": 0.0,
        "per_example": {
            "gate-1": {
                "answer_tokens": 1,
                "answer_nll": 1.0,
                "mean_correct_margin": 0.0,
            }
        },
    }

    def evaluate_gate(*_args, **_kwargs):
        knowledge_gate_calls.append(True)
        return {
            **gate_measurement,
            "per_example": {
                key: dict(value)
                for key, value in gate_measurement["per_example"].items()
            },
        }

    monkeypatch.setattr(
        calibration_module,
        "evaluate_knowledge_gate",
        evaluate_gate,
    )

    result = shannon_recovery(
        model,
        info,
        calibration,
        calibration,
        baseline=0.0,
        mode="clr-a9",
        n_cycles=1,
        steps_per_cycle=1,
        eta=1e-2,
        context=context,
        projection_bypass=True,
        parameter_mask_enforcer=lambda: mask_calls.append(True),
        knowledge_gate_batches=[
            {
                "id": "gate-1",
                "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
                "labels": torch.tensor([[1, 2]], dtype=torch.long),
            }
        ],
        knowledge_gate_baseline=gate_measurement,
        knowledge_gate_check_every=1,
        legality_gate=False,
        verbose=False,
    )

    assert result.projection_bypass is True
    assert result.n_steps == 1
    assert len(shaping_calls) == 2
    assert len(mask_calls) >= 2
    assert len(a9_calls) == 1
    assert len(knowledge_gate_calls) >= 2
    assert result.knowledge_gate_reference == gate_measurement
    assert not torch.equal(
        model.layers[0].self_attn.q_proj.weight.detach(),
        initial_q,
    )
    assert recovery_result_receipt(result)["projection_bypass"] is True


def test_projection_bypass_is_opt_in():
    parameter = inspect.signature(shannon_recovery).parameters[
        "projection_bypass"
    ]
    assert parameter.default is False


def test_projection_bypass_rejects_truthy_non_boolean():
    model = _ToyModel()
    with pytest.raises(TypeError, match="projection_bypass must be a boolean"):
        shannon_recovery(
            model,
            _ToyInfo(model),
            [torch.tensor([[1, 2]], dtype=torch.long)],
            [torch.tensor([[1, 2]], dtype=torch.long)],
            baseline=0.0,
            projection_bypass="false",
            verbose=False,
        )
