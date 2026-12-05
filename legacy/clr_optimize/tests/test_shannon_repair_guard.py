from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import pytest

from clr_optimize.calibration import generate_self_distillation_corpus
from clr_optimize.casimir_basis import (
    capture_uncentered_bases,
    select_stratified_augment_ids,
)
from clr_optimize.plm_analysis import capture_head_write_directions
from clr_optimize.shannon_recovery import (
    A9State,
    _a9_noise_fractions_for_step,
    _deterministic_noise_like,
    _detect_factored_dmodel_axis,
    _knowledge_gate_passes,
    _preserve_model_execution_state,
    _recovery_can_skip,
    _recovery_step_budget,
    _recovery_params,
    _validate_protective_basis_coverage,
    protective_cache_basis_ids,
)


class _SamplingTokenizer:
    chat_template = "test"
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, _messages, **_kwargs):
        return torch.tensor([[1, 2]], dtype=torch.long)

    def decode(self, ids, **_kwargs):
        return ",".join(str(int(token)) for token in ids)


class _SamplingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def generate(self, input_ids, *, max_new_tokens, **_kwargs):
        sampled = torch.randint(
            3,
            50,
            (input_ids.shape[0], max_new_tokens),
            device=input_ids.device,
        )
        return torch.cat([input_ids, sampled], dim=1)


class _FlakySamplingModel(_SamplingModel):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def generate(self, input_ids, *, max_new_tokens, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient generation failure")
        return super().generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )


class _ToyAttention(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _ToyMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, d, bias=False)


class _ToyLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.self_attn = _ToyAttention(d)
        self.mlp = _ToyMLP(d)

    def forward(self, x):
        q = self.self_attn.q_proj(x)
        return self.self_attn.o_proj(q) + self.mlp.gate_proj(x)


class _ToyModel(nn.Module):
    def __init__(
        self,
        vocab: int = 32,
        d: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([_ToyLayer(d)])

    def forward(self, input_ids):
        x = self.dropout(self.embed(input_ids))
        for layer in self.layers:
            x = layer(x)
        return x


class _ToyInfo:
    def __init__(self, model: _ToyModel):
        self.layer_list = list(model.layers)
        self.n_heads = 2
        self.head_dim = 4

    @staticmethod
    def get_o_proj(layer):
        return layer.self_attn.o_proj


def test_integrated_self_distill_generation_ignores_ambient_rng_history():
    model = _SamplingModel()
    tokenizer = _SamplingTokenizer()
    model.train()
    first = generate_self_distillation_corpus(
        model,
        tokenizer,
        n_samples=3,
        max_new_tokens=4,
        seed=89,
        verbose=False,
    )
    _ = torch.rand(1000)
    second = generate_self_distillation_corpus(
        model,
        tokenizer,
        n_samples=3,
        max_new_tokens=4,
        seed=89,
        verbose=False,
    )
    assert first == second
    assert model.training


def test_integrated_self_distill_refuses_partial_corpus():
    model = _FlakySamplingModel()
    model.train()
    with pytest.raises(RuntimeError, match="refuses a partial"):
        generate_self_distillation_corpus(
            model,
            _SamplingTokenizer(),
            n_samples=3,
            max_new_tokens=2,
            seed=89,
            verbose=False,
        )
    assert model.training


def test_casimir_subsampling_is_same_seed_deterministic():
    torch.manual_seed(7)
    model = _ToyModel()
    info = _ToyInfo(model)
    cal = [
        torch.randint(0, 32, (1, 700)),
        torch.randint(0, 32, (1, 700)),
    ]
    first = capture_uncentered_bases(
        model, info, cal, k=4, n_batches=2, seed=123
    )
    _ = torch.rand(500)
    second = capture_uncentered_bases(
        model, info, cal, k=4, n_batches=2, seed=123
    )
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_casimir_capture_disables_dropout_and_restores_training_mode():
    torch.manual_seed(7)
    model = _ToyModel(dropout=0.8)
    model.train()
    info = _ToyInfo(model)
    cal = [torch.randint(0, 32, (1, 700))]
    first = capture_uncentered_bases(
        model,
        info,
        cal,
        k=4,
        n_batches=1,
        seed=123,
    )
    _ = torch.rand(500)
    second = capture_uncentered_bases(
        model,
        info,
        cal,
        k=4,
        n_batches=1,
        seed=123,
    )
    assert model.training
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_protective_basis_selection_stratifies_sentinel_and_cache():
    sentinels = [
        torch.tensor([[1, 2]]),
        torch.tensor([[3, 4]]),
    ]
    cache_rows = [
        torch.tensor([[5, 6]]),
        torch.tensor([[7, 8]]),
    ]
    selected, manifest = select_stratified_augment_ids(
        {
            "knowledge_sentinel": sentinels,
            "protective_cache": cache_rows,
        },
        n_batches=2,
    )
    assert [row.tolist() for row in selected] == [
        [[1, 2]],
        [[5, 6]],
    ]
    assert manifest["selected_by_source"] == {
        "knowledge_sentinel": 1,
        "protective_cache": 1,
    }
    assert len(manifest["selected"]) == 2
    assert all(
        len(record["sequence_sha256"]) == 64
        for record in manifest["selected"]
    )


def test_head_direction_capture_is_seeded_eval_and_restores_mode():
    torch.manual_seed(7)
    model = _ToyModel(dropout=0.8)
    model.train()
    info = _ToyInfo(model)
    cal = [torch.randint(0, 32, (1, 700))]
    first = capture_head_write_directions(
        model,
        info,
        cal,
        n_batches=1,
        max_tokens=64,
        seed=123,
    )
    _ = torch.rand(500)
    second = capture_head_write_directions(
        model,
        info,
        cal,
        n_batches=1,
        max_tokens=64,
        seed=123,
    )
    assert model.training
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_a9_clock_advances_once_per_unique_layer():
    states = {0: A9State(), 1: A9State()}
    fractions = _a9_noise_fractions_for_step(
        states,
        [0, 0, 0, 1, 1],
        i_phase=0.5,
        lambda_2=0.1,
        k_bar=1.0,
        seq_len=128,
        noise_frac_noise=0.05,
        noise_frac_min=0.002,
    )
    assert set(fractions) == {0, 1}
    assert states[0].steps_in_phase == 1
    assert states[1].steps_in_phase == 1


def test_a9_noise_is_content_addressed():
    reference = torch.zeros(4, 5)
    state = A9State(phase="NOISE", steps_in_phase=3)
    first = _deterministic_noise_like(
        reference,
        seed=42,
        step=9,
        parameter_name="model.layers.0.self_attn.q_proj.weight",
        state=state,
    )
    _ = torch.randn(100)
    second = _deterministic_noise_like(
        reference,
        seed=42,
        step=9,
        parameter_name="model.layers.0.self_attn.q_proj.weight",
        state=state,
    )
    changed = _deterministic_noise_like(
        reference,
        seed=43,
        step=9,
        parameter_name="model.layers.0.self_attn.q_proj.weight",
        state=state,
    )
    assert torch.equal(first, second)
    assert not torch.equal(first, changed)


def test_recovery_wrapper_restores_mode_and_trainability_on_failure():
    model = _SamplingModel()
    model.train()
    model.anchor.requires_grad_(False)
    original_grad = torch.ones_like(model.anchor)
    model.anchor.grad = original_grad

    @_preserve_model_execution_state
    def fail(candidate):
        candidate.eval()
        candidate.anchor.requires_grad_(True)
        candidate.anchor.grad = torch.zeros_like(candidate.anchor)
        raise RuntimeError("synthetic repair failure")

    with pytest.raises(RuntimeError, match="synthetic repair failure"):
        fail(model)
    assert model.training
    assert not model.anchor.requires_grad
    assert model.anchor.grad is original_grad


def test_recovery_wrapper_clears_new_gradients_on_success():
    model = _SamplingModel()

    @_preserve_model_execution_state
    def succeed(candidate):
        candidate.anchor.grad = torch.ones_like(candidate.anchor)
        return SimpleNamespace(gate_rollbacks=0)

    succeed(model)
    assert model.anchor.grad is None


def test_transaction_wrapper_restores_weights_and_recovery_context():
    model = nn.Module()
    model.q_proj = nn.Linear(3, 3, bias=False)
    entry_weight = model.q_proj.weight.detach().clone()
    context = SimpleNamespace(
        fiedler_vec="fiedler-entry",
        lambda_2=0.25,
        adj="adj-entry",
        fiedler_per_head={(0, 0): 0.5},
        k_bar=1.5,
        head_labels="labels-entry",
        head_dirs={(0, 0): torch.ones(1)},
        a9_states={0: A9State()},
        recovery_call_index=4,
        recovery_step_index=9,
        current_band_idx=2,
    )

    @_preserve_model_execution_state
    def fail(candidate, _info, **_kwargs):
        with torch.no_grad():
            candidate.q_proj.weight.add_(7.0)
        context.lambda_2 = 99.0
        context.a9_states[0].phase = "NOISE"
        context.a9_states[0].steps_in_phase = 12
        context.recovery_call_index += 1
        context.recovery_step_index += 3
        context.current_band_idx = 0
        raise RuntimeError("after optimizer update")

    with pytest.raises(RuntimeError, match="after optimizer update"):
        fail(
            model,
            SimpleNamespace(n_layers=1),
            context=context,
            transactional_rollback=True,
            recovery_targets=["q_proj.weight"],
        )

    assert torch.equal(model.q_proj.weight, entry_weight)
    assert context.lambda_2 == 0.25
    assert context.a9_states[0].phase == "CONSOLIDATE"
    assert context.a9_states[0].steps_in_phase == 0
    assert context.recovery_call_index == 4
    assert context.recovery_step_index == 9
    assert context.current_band_idx == 2


def test_transaction_restores_context_when_mask_enforcer_raises():
    model = nn.Module()
    model.q_proj = nn.Linear(2, 2, bias=False)
    entry_weight = model.q_proj.weight.detach().clone()
    context = SimpleNamespace(
        fiedler_vec=None,
        lambda_2=0.25,
        adj=None,
        fiedler_per_head={},
        k_bar=1.0,
        head_labels=None,
        head_dirs={},
        a9_states={0: A9State()},
        recovery_call_index=1,
        recovery_step_index=2,
        current_band_idx=0,
    )

    def broken_enforcer():
        raise RuntimeError("mask failed")

    @_preserve_model_execution_state
    def fail(candidate, _info, **kwargs):
        with torch.no_grad():
            candidate.q_proj.weight.add_(3.0)
        context.recovery_step_index = 99
        kwargs["parameter_mask_enforcer"]()

    with pytest.raises(RuntimeError, match="mask failed"):
        fail(
            model,
            SimpleNamespace(n_layers=1),
            context=context,
            transactional_rollback=True,
            recovery_targets=["q_proj.weight"],
            parameter_mask_enforcer=broken_enforcer,
        )
    assert torch.equal(model.q_proj.weight, entry_weight)
    assert context.recovery_step_index == 2


def test_transaction_restores_on_normal_gate_rejection():
    model = nn.Module()
    model.q_proj = nn.Linear(2, 2, bias=False)
    entry_weight = model.q_proj.weight.detach().clone()
    context = SimpleNamespace(
        fiedler_vec=None,
        lambda_2=0.25,
        adj=None,
        fiedler_per_head={},
        k_bar=1.0,
        head_labels=None,
        head_dirs={},
        a9_states={0: A9State()},
        recovery_call_index=1,
        recovery_step_index=2,
        current_band_idx=0,
    )

    @_preserve_model_execution_state
    def reject(candidate, _info, **_kwargs):
        with torch.no_grad():
            candidate.q_proj.weight.add_(3.0)
        context.recovery_step_index = 99
        return SimpleNamespace(gate_rollbacks=1)

    result = reject(
        model,
        SimpleNamespace(n_layers=1),
        context=context,
        transactional_rollback=True,
        recovery_targets=["q_proj.weight"],
    )
    assert result.gate_rollbacks == 1
    assert torch.equal(model.q_proj.weight, entry_weight)
    assert context.recovery_step_index == 2


def test_keyword_info_rotating_transaction_snapshots_only_active_band():
    model = _ToyModel(d=4)
    model.layers.append(_ToyLayer(4))
    context = SimpleNamespace(
        fiedler_vec=None,
        lambda_2=0.25,
        adj=None,
        fiedler_per_head={},
        k_bar=1.0,
        head_labels=None,
        head_dirs={},
        a9_states={0: A9State(), 1: A9State()},
        recovery_call_index=1,
        recovery_step_index=2,
        current_band_idx=1,
    )
    captured_names = []

    @_preserve_model_execution_state
    def inspect_snapshot(candidate, info, **kwargs):
        del candidate, info
        captured_names.extend(kwargs["_transaction_entry_snapshot"])
        return SimpleNamespace(gate_rollbacks=0)

    inspect_snapshot(
        model,
        info=SimpleNamespace(n_layers=2),
        context=context,
        transactional_rollback=True,
        recovery_targets=["q_proj.weight"],
        recovery_band_size=1,
    )
    assert captured_names
    assert all(".layers.1." in f".{name}" for name in captured_names)


def test_dense_weight_target_matches_factored_children():
    model = nn.Module()
    model.q_proj = nn.Module()
    model.q_proj.down = nn.Linear(4, 2, bias=False)
    model.q_proj.up = nn.Linear(2, 4, bias=False)
    names = {
        name
        for name, _parameter in _recovery_params(
            model,
            ["q_proj.weight"],
        )
    }
    assert names == {
        "q_proj.down.weight",
        "q_proj.up.weight",
    }


def test_dense_weight_target_matches_cluster_shared_parameters():
    model = nn.Module()
    model.q_proj = nn.Module()
    model.q_proj.cluster_U = nn.ParameterDict(
        {"0": nn.Parameter(torch.ones(4, 2))}
    )
    model.q_proj.cluster_V = nn.ParameterDict(
        {"0": nn.Parameter(torch.ones(2, 4))}
    )
    names = {
        name
        for name, _parameter in _recovery_params(
            model,
            ["q_proj.weight"],
        )
    }
    assert names == {
        "q_proj.cluster_U.0",
        "q_proj.cluster_V.0",
    }


def test_cluster_shared_o_axis_precedes_square_dense_role_heuristic():
    assert _detect_factored_dmodel_axis(
        "model.layers.0.self_attn.o_proj.cluster_U.0",
        (4, 4),
        4,
    ) == (1, "qkv_in")
    assert _detect_factored_dmodel_axis(
        "model.layers.0.self_attn.q_proj.cluster_V.0",
        (4, 4),
        4,
    ) is None
    targets = [
        (
            "model.layers.0.self_attn.o_proj.cluster_U.0",
            nn.Parameter(torch.ones(4, 4)),
        ),
        (
            "model.layers.0.self_attn.o_proj.cluster_V.0",
            nn.Parameter(torch.ones(4, 4)),
        ),
    ]
    _validate_protective_basis_coverage(
        targets,
        {(0, "qkv_in"): torch.eye(4)},
        SimpleNamespace(n_heads=2, head_dim=2, d_model=4),
        option_b=True,
    )


def test_requested_protective_basis_fails_closed_when_missing_or_mismatched():
    model = _ToyModel(d=4)
    targets = _recovery_params(model, ["q_proj.weight"])
    info = SimpleNamespace(n_heads=2, head_dim=2, d_model=4)
    with pytest.raises(RuntimeError, match="absent or incompatible"):
        _validate_protective_basis_coverage(
            targets,
            {},
            info,
            option_b=True,
        )
    with pytest.raises(RuntimeError, match="absent or incompatible"):
        _validate_protective_basis_coverage(
            targets,
            {(0, "qkv_in"): torch.eye(3)},
            info,
            option_b=True,
        )
    _validate_protective_basis_coverage(
        targets,
        {(0, "qkv_in"): torch.eye(4)},
        info,
        option_b=True,
    )


def test_knowledge_acceptance_checks_nll_and_margin():
    baseline = {"answer_nll": 2.0, "mean_correct_margin": -0.5}
    assert _knowledge_gate_passes(
        {"answer_nll": 2.05, "mean_correct_margin": -0.55},
        baseline,
        max_nll_increase=0.1,
        max_margin_drop=0.1,
    )
    assert not _knowledge_gate_passes(
        {"answer_nll": 2.2, "mean_correct_margin": -0.55},
        baseline,
        max_nll_increase=0.1,
        max_margin_drop=0.1,
    )
    assert not _knowledge_gate_passes(
        {"answer_nll": 2.05, "mean_correct_margin": -0.7},
        baseline,
        max_nll_increase=0.1,
        max_margin_drop=0.1,
    )


def test_knowledge_acceptance_cannot_hide_one_destroyed_fact():
    baseline = {
        "answer_nll": 2.0,
        "mean_correct_margin": -0.5,
        "per_example": {
            "kept": {"answer_nll": 2.0, "mean_correct_margin": -0.5},
            "lost": {"answer_nll": 2.0, "mean_correct_margin": -0.5},
        },
    }
    compensated = {
        "answer_nll": 2.0,
        "mean_correct_margin": -0.5,
        "per_example": {
            "kept": {"answer_nll": 1.0, "mean_correct_margin": 0.5},
            "lost": {"answer_nll": 3.0, "mean_correct_margin": -1.5},
        },
    }
    assert not _knowledge_gate_passes(
        compensated,
        baseline,
        max_nll_increase=0.0,
        max_margin_drop=0.0,
    )


def test_improved_inner_ce_does_not_skip_damaged_frozen_rulers():
    assert _recovery_can_skip(
        0.9,
        1.0,
        knowledge_passes=True,
        acceptance_passes=True,
    )
    assert not _recovery_can_skip(
        0.9,
        1.0,
        knowledge_passes=False,
        acceptance_passes=True,
    )
    assert not _recovery_can_skip(
        0.9,
        1.0,
        knowledge_passes=True,
        acceptance_passes=False,
    )


def test_shannon_weighted_mode_is_exactly_one_optimizer_pass():
    assert _recovery_step_budget("shannon-weighted", 3, 140) == (1, 1)
    assert _recovery_step_budget("clr", 3, 140) == (3, 420)
    assert _recovery_step_budget("clr-a9", 2, 10) == (2, 20)


def test_protective_basis_capture_trims_padding():
    cache = {
        "input_ids": torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]]),
        "attn": torch.tensor(
            [[False, True, True, False, False],
             [False, False, True, True, False]]
        ),
    }
    rows = protective_cache_basis_ids(cache)
    assert [row.shape[-1] for row in rows] == [3, 4]
