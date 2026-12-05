import pytest
import torch
from clr_runtime.fold_kv.positioned_stabilizer import PositionedFold
from clr_runtime.fold_kv.current_weighted_fold_deferred import DeferredCurrentFold
from clr_runtime.fold_kv.current_weighted_fold_guarded import GuardedCurrentFold


def cache(keys, values):
    c = PositionedFold(exact_window=0)
    c.append(keys, values, coordinate_id=c.coordinate_id)
    return c


def test_near_uniform_zero_variance_false_certificate_regression():
    c = cache(torch.tensor([[-1.], [1.]], dtype=torch.float64), torch.tensor([[-1.], [1.]], dtype=torch.float64))
    q = torch.tensor([1e-8], dtype=torch.float64)
    legacy = DeferredCurrentFold(c).attend(q, scaling=1., tolerance=0., max_entries=1)
    assert legacy.accepted and legacy.bound == 0
    assert (legacy.output-c.exact(q, scaling=1.)).norm() > 0
    new = GuardedCurrentFold(c).attend(q, scaling=1., tolerance=0., max_entries=1)
    assert not new.accepted and new.output is None and new.bound >= 1e-8 - 1e-15


@pytest.mark.parametrize('values', [torch.full((2, 1), 1e308, dtype=torch.float64),
                                  torch.tensor([[-1e200], [1e200]], dtype=torch.float64)])
def test_finite_inputs_with_overflowed_summaries_or_norms_fail_closed(values):
    c = cache(torch.zeros(2, 1), values)
    with pytest.raises(ValueError, match='Nonfinite'): GuardedCurrentFold(c)


@pytest.mark.parametrize('seed', range(12))
def test_reference_error_and_explicit_scalar_work(seed):
    g = torch.Generator().manual_seed(seed)
    c = cache(torch.randn(128, 8, generator=g), torch.randn(128, 5, generator=g))
    f = GuardedCurrentFold(c); q = torch.randn(8, generator=g)
    for tolerance in [.01, .1, .4]:
        r = f.attend(q, scaling=.3, tolerance=tolerance, max_entries=128)
        assert r.accepted and r.bound <= tolerance
        assert (r.output-c.exact(q, scaling=.3)).norm() <= r.bound
        assert r.key_rows_read == 128 and r.value_summary_rows_read == r.entries
        assert r.probability_rows_processed >= 128
        assert f.construction_value_rows >= 128


def test_refuses_stale_snapshot():
    c = cache(torch.zeros(4, 1), torch.ones(4, 1)); f = GuardedCurrentFold(c)
    c.append(torch.zeros(1, 1), torch.ones(1, 1), coordinate_id=c.coordinate_id)
    with pytest.raises(ValueError, match='stale'): f.attend(torch.zeros(1), scaling=1., tolerance=.1, max_entries=4)
