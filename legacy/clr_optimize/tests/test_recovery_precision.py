"""Publication arithmetic and rollback checks; not knowledge-repair evidence."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import clr_optimize.shannon_recovery as recovery
from clr_optimize.recovery_precision import RecoveryParameterUpdates
from clr_optimize.shannon_experiment import recovery_result_receipt


def test_matched_fp32_proposals_isolate_bf16_publication_rounding():
    params = {mode: nn.Parameter(torch.full((4,), .01, dtype=torch.bfloat16))
              for mode in ("parameter", "fp32_master")}
    initial = params["parameter"].detach().clone()
    states = {mode: RecoveryParameterUpdates([("w", p)], precision=mode, record=True)
              for mode, p in params.items()}
    proposal = torch.full((4,), 1e-6, dtype=torch.float32)
    for step in range(64):
        for state in states.values():
            state.begin_step(step + 1)
            state.apply("w", proposal)
            state.end_step()
    assert torch.equal(params["parameter"], initial)
    assert bool((params["fp32_master"] < initial).all())
    assert states["parameter"].receipt()["final_changed_fraction"] == 0
    assert states["fp32_master"].receipt()["final_changed_fraction"] == 1
    assert [r["proposed_update_l2"] for r in states["parameter"].rows] == [
        r["proposed_update_l2"] for r in states["fp32_master"].rows]


def test_fp32_parameters_have_identical_publication():
    initial = torch.tensor([.01, -.02, 1.])
    a, b = nn.Parameter(initial.clone()), nn.Parameter(initial.clone())
    direct = RecoveryParameterUpdates([("w", a)])
    master = RecoveryParameterUpdates([("w", b)], precision="fp32_master")
    for step in range(32):
        proposal = torch.tensor([1e-6, -2e-6, 1e-5]) * (step + 1)
        direct.apply("w", proposal)
        master.apply("w", proposal)
        assert torch.equal(a, b)


def test_masks_cover_gradient_moments_master_and_publication_and_are_copied():
    p = nn.Parameter(torch.tensor([0., .01], dtype=torch.bfloat16))
    mask = torch.tensor([False, True])
    state = RecoveryParameterUpdates([("w", p)], precision="fp32_master", masks={"w": mask})
    mask.fill_(True)  # Mutating the caller's mask must not reopen a pruned weight.
    m, v = {id(p): torch.ones(2)}, {id(p): torch.ones(2)}
    assert state.mask_gradient("w", torch.ones(2)).tolist() == [0., 1.]
    for _ in range(100):
        state.apply("w", torch.full((2,), 1e-6))
        state.enforce_masks((m, v))
    assert p[0] == state.master["w"][0] == m[id(p)][0] == v[id(p)][0] == 0
    assert p[1] < .01
    assert state.receipt()["master_state_bytes"] == 8
    assert state.receipt()["mask_state_bytes"] == 2


def test_reset_discards_sub_ulp_carry_and_all_moments():
    p = nn.Parameter(torch.tensor([.01], dtype=torch.bfloat16))
    initial = p.detach().clone()
    state = RecoveryParameterUpdates([("w", p)], precision="fp32_master", record=True)
    state.begin_step(1)
    state.apply("w", torch.tensor([2e-5]))
    assert torch.equal(p, initial)
    assert not torch.equal(state.master["w"], initial.float())
    m, v = {id(p): torch.ones(1)}, {id(p): torch.ones(1)}
    state.reset_from_stored("rejected", moments=(m, v))
    assert torch.equal(state.master["w"], initial.float())
    assert m[id(p)].item() == v[id(p)].item() == 0
    state.end_step()
    state.begin_step(2)
    state.apply("w", torch.tensor([2e-5]))
    state.end_step()
    assert torch.equal(p, initial)  # Stale carry would cross the rounding boundary.
    assert state.receipt()["steps"][0]["discarded_by_gate"]


@pytest.mark.parametrize("mask", [{"unknown": torch.ones(2, dtype=torch.bool)},
                                  {"w": torch.ones(2)},
                                  {"w": torch.ones(3, dtype=torch.bool)}])
def test_invalid_masks_fail_closed(mask):
    with pytest.raises(ValueError):
        RecoveryParameterUpdates([("w", nn.Parameter(torch.zeros(2)))], masks=mask)


@pytest.mark.parametrize("proposal", [torch.tensor([float("nan")]),
                                      torch.tensor([float("inf")]),
                                      torch.ones(2), torch.ones(1, dtype=torch.bfloat16)])
def test_master_rejects_invalid_proposals(proposal):
    p = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    state = RecoveryParameterUpdates([("w", p)], precision="fp32_master")
    with pytest.raises(ValueError):
        state.apply("w", proposal)
    assert p.item() == 1


def test_master_rejects_overflow_and_undeclared_callback_mutation():
    p = nn.Parameter(torch.ones(1, dtype=torch.float16))
    state = RecoveryParameterUpdates([("w", p)], precision="fp32_master")
    with pytest.raises(ValueError, match="overflowed"):
        state.apply("w", torch.tensor([-1e10]))
    assert p.item() == 1
    state.reset_from_stored("overflow-abort")
    with torch.no_grad():
        p.zero_()
    with pytest.raises(ValueError, match="outside the declared"):
        state.check_publication()


class ConstantGradientModel(nn.Module):
    """Known gradient on real recovery target names, without a fitted model."""
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        attention = nn.Module()
        attention.q_proj = nn.Linear(2, 2, bias=False, dtype=dtype)
        attention.o_proj = nn.Linear(2, 2, bias=False, dtype=dtype)
        layer = nn.Module()
        layer.self_attn = attention
        self.layers = nn.ModuleList([layer])
        for parameter in self.parameters():
            nn.init.constant_(parameter, .01)

    def forward(self, input_ids, labels=None):
        return SimpleNamespace(loss=sum(p.float().sum() for p in self.parameters()) * .001)


@pytest.fixture
def repair_fixture(monkeypatch):
    monkeypatch.setattr(recovery, "_fiedler_weight_gradient", lambda gradient, *a, **k: gradient)
    monkeypatch.setattr(recovery, "_eval_ce", lambda *a, **k: 1.)
    monkeypatch.setattr(recovery, "full_plm_snapshot", lambda *a, **k: {"npd_spec": 0, "npd_rec": 0})
    monkeypatch.setattr(recovery, "capture_head_write_directions", lambda *a, **k: {})
    monkeypatch.setattr(recovery, "measure_head_iphase_local", lambda *a, **k: (.5, .5, 1, None))
    context = recovery.RecoveryContext(
        fiedler_vec=np.array([1.]), lambda_2=.1, adj=np.zeros((1, 1)),
        fiedler_per_head={(0, 0): .5}, casimir_bases={}, k_bar=1.,
        head_labels=None, head_dirs={}, a9_states={0: recovery.A9State()},
        baseline_iphase_local=.5, baseline_iphase_global=.5,
        hc_G=0, hc_levels=[], baseline_eigvals=np.array([0.]), n_layers=1, n_heads=1)

    def run(model, **overrides):
        kwargs = dict(mode="clr", n_cycles=1, steps_per_cycle=64, eta=.001,
                      optimizer="sgd_momentum", context=context, projection_bypass=True,
                      legality_gate=False, rebuild_fiedler_every=1000,
                      record_effective_updates=True, verbose=False)
        kwargs.update(overrides)
        info = SimpleNamespace(n_heads=1, head_dim=2, n_layers=1, d_model=2,
                               layer_list=list(model.layers), get_o_proj=lambda l: l.self_attn.o_proj)
        batches = [torch.tensor([[1, 2, 3]])]
        return recovery.shannon_recovery(model, info, batches, batches, baseline=0., **kwargs)
    return run, context


@pytest.mark.parametrize("optimizer,eta", [("sgd_momentum", .001), ("adam", 1e-6)])
def test_actual_recovery_loop_preserves_same_proposals_but_accumulates(repair_fixture, optimizer, eta):
    run, _ = repair_fixture
    models = [ConstantGradientModel(), ConstantGradientModel()]
    initial = [p.detach().clone() for p in models[0].parameters()]
    results = [run(model, update_precision=mode, optimizer=optimizer, eta=eta)
               for model, mode in zip(models, ("parameter", "fp32_master"))]
    assert all(torch.equal(p, original) for p, original in zip(models[0].parameters(), initial))
    assert all(bool((p < original).all()) for p, original in zip(models[1].parameters(), initial))
    receipts = [recovery_result_receipt(result)["effective_update_diagnostics"] for result in results]
    assert [r["proposed_update_l2"] for r in receipts[0]["steps"]] == [
        r["proposed_update_l2"] for r in receipts[1]["steps"]]
    assert receipts[1]["final_changed_fraction"] == 1
    assert receipts[0]["final_changed_fraction"] == 0


def test_actual_loop_masks_remain_zero_and_callback_contract_is_required(repair_fixture):
    run, _ = repair_fixture
    model = ConstantGradientModel()
    with pytest.raises(ValueError, match="requires explicit masks"):
        run(model, update_precision="fp32_master", parameter_mask_enforcer=lambda: None)
    masks = {name: torch.tensor([[False, True], [True, True]]) for name, _ in model.named_parameters()}
    with pytest.raises(ValueError, match="already be enforced"):
        run(model, update_precision="fp32_master", parameter_update_masks=masks)
    with torch.no_grad():
        for p in model.parameters():
            p[0, 0] = 0
    result = run(model, update_precision="fp32_master", parameter_update_masks=masks,
                 parameter_mask_enforcer=lambda: None)
    assert all(p[0, 0] == 0 for p in model.parameters())
    assert result.effective_update_diagnostics["final_changed_fraction"] == .75


@pytest.mark.parametrize("transactional", [False, True])
def test_checkpoint_gate_rebases_master_and_transaction_restores_context(
        repair_fixture, monkeypatch, transactional):
    run, context = repair_fixture
    model = ConstantGradientModel()
    model.train()
    model.layers[0].eval()  # Preserve mixed execution state, not just root mode.
    flags = [m.training for m in model.modules()]
    parameters = list(model.parameters())
    parameters[0].requires_grad_(False)
    grad = torch.ones_like(parameters[1])
    parameters[1].grad = grad
    originals = [p.detach().clone() for p in parameters]
    # Pre=1, final-step checkpoint=2 (reject), final stored-weight eval=1.
    calls = iter([1., 2., 1., 1.])
    monkeypatch.setattr(recovery, "_eval_ce", lambda *a, **k: next(calls))
    result = run(model, update_precision="fp32_master", steps_per_cycle=2,
                 eta=.1, legality_gate=True, ce_check_every=2,
                 transactional_rollback=transactional)
    assert all(torch.equal(p, original) for p, original in zip(parameters, originals))
    assert result.gate_rollbacks == 1
    diagnostics = result.effective_update_diagnostics
    assert diagnostics["reset_reasons"] == (["checkpoint-gate", "transaction-reject"]
                                            if transactional else ["checkpoint-gate"])
    assert diagnostics["final_changed_fraction"] == 0
    assert [m.training for m in model.modules()] == flags
    assert not parameters[0].requires_grad and parameters[1].grad is grad
    assert context.recovery_step_index == (0 if transactional else 2)


def test_publication_exception_is_atomic_under_transaction(repair_fixture, monkeypatch):
    run, context = repair_fixture
    model = ConstantGradientModel(dtype=torch.float16)
    originals = [p.detach().clone() for p in model.parameters()]
    monkeypatch.setattr(recovery, "_fiedler_weight_gradient", lambda g, *a, **k: torch.full_like(g, float("nan")))
    with pytest.raises(ValueError, match="finite"):
        run(model, update_precision="fp32_master", transactional_rollback=True)
    assert all(torch.equal(p, original) for p, original in zip(model.parameters(), originals))
    assert context.recovery_step_index == context.recovery_call_index == 0


def test_initial_callback_cannot_silently_rebase_master(repair_fixture):
    run, _ = repair_fixture
    model = ConstantGradientModel()
    masks = {name: torch.ones_like(p, dtype=torch.bool) for name, p in model.named_parameters()}
    calls = []

    @torch.no_grad()
    def bad_once():
        if not calls:
            next(model.parameters()).zero_()
        calls.append(True)

    original = next(model.parameters()).detach().clone()
    with pytest.raises(ValueError, match="outside the declared"):
        run(model, update_precision="fp32_master", parameter_update_masks=masks,
            parameter_mask_enforcer=bad_once, transactional_rollback=True)
    assert torch.equal(next(model.parameters()), original)


def test_soft_gate_discards_master_and_net_update(repair_fixture, monkeypatch):
    run, _ = repair_fixture
    model = ConstantGradientModel()
    original = [p.detach().clone() for p in model.parameters()]
    levels = iter([.5, 0.])  # Initial capture, then the rejected update.
    monkeypatch.setattr(recovery, "measure_head_iphase_local",
                        lambda *a, **k: (next(levels), .5, 1, None))
    result = run(model, steps_per_cycle=1, update_precision="fp32_master",
                 eta=.1, legality_gate=True)
    assert result.effective_update_diagnostics["reset_reasons"] == ["soft-gate"]
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), original))


def test_best_state_restore_rebases_master_and_reports_final_net_change(repair_fixture, monkeypatch):
    run, _ = repair_fixture
    model = ConstantGradientModel()
    originals = [p.detach().clone() for p in model.parameters()]
    # Both ordinary checks accept, but the earlier checkpoint was better.
    evaluations = iter([1., .9, .92, .92])
    monkeypatch.setattr(recovery, "_eval_ce", lambda *a, **k: next(evaluations))
    rebuilds = []
    monkeypatch.setattr(recovery, "rebuild_fiedler_and_bases", lambda *a, **k: rebuilds.append(True))
    result = run(model, steps_per_cycle=2, update_precision="fp32_master",
                 eta=.1, legality_gate=True, ce_check_every=1)
    assert result.effective_update_diagnostics["reset_reasons"] == ["best-state-restore"]
    assert result.post_recovery_loss == .9 and rebuilds == [True]
    for parameter, old in zip(model.parameters(), originals):
        expected = (old.float() - torch.tensor(.001, dtype=torch.bfloat16).float() * .1).bfloat16()
        assert torch.equal(parameter, expected)


def test_precision_is_opt_in_and_telemetry_disabled_by_default():
    signature = inspect.signature(recovery.shannon_recovery)
    assert signature.parameters["update_precision"].default == "parameter"
    assert signature.parameters["record_effective_updates"].default is False
