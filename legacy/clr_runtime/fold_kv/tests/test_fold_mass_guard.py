import itertools
import math
import pytest
import torch
from clr_runtime.fold_kv.positioned_stabilizer import PositionedFold
from clr_runtime.fold_kv.fold_mass_guard import omitted_bound, guarded_read


@pytest.mark.parametrize("seed", range(10))
def test_fractional_bound_matches_all_vertices(seed):
    g = torch.Generator().manual_seed(seed)
    upper = torch.rand(5, generator=g).double()*3
    dist = torch.rand(5, generator=g).double()*10
    actual = max(float((upper*torch.tensor(bits)*dist).sum()/(2+(upper*torch.tensor(bits)).sum()))
                 for bits in itertools.product([0, 1], repeat=5))
    assert abs(omitted_bound(math.log(2), upper.log().tolist(), dist.tolist())-actual) < 1e-12


@pytest.mark.parametrize("seed", range(10))
def test_mass_guard_budget_and_exact_error(seed):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(65, 4, generator=g)
    v = torch.randn(65, 7, generator=g)
    q = torch.randn(4, generator=g)
    c = PositionedFold(exact_window=4)
    c.append(k, v, coordinate_id=c.coordinate_id)
    for cap in [16, 32, 65, 130]:
        r = guarded_read(c, q, scaling=.5, tolerance=.2, max_key_probes=cap)
        assert r.key_summary_probes <= cap
        if r.accepted:
            assert (r.output-c.exact(q, scaling=.5)).norm() <= r.bound+1e-10
        else:
            assert r.output is None
    assert r.accepted


def test_coherent_far_field_stays_folded():
    c = PositionedFold(exact_window=1)
    k = torch.cat([torch.zeros(1024, 2), torch.tensor([[20., 0.]])])
    v = torch.randn(1025, 3)
    c.append(k, v, coordinate_id=c.coordinate_id)
    r = guarded_read(c, torch.tensor([1., 0.]), scaling=1., tolerance=.001, max_key_probes=4)
    assert r.accepted and r.selected_leaves == 1 and r.key_summary_probes == 2
    assert (r.output-c.exact(torch.tensor([1., 0.]), scaling=1.)).norm() <= r.bound+1e-10


def test_shift_invariant_normalized_mass_bound():
    args = [1., 2., 3.]
    a = omitted_bound(2., args, [3., 1., 5.])
    b = omitted_bound(1002., [x+1000 for x in args], [3., 1., 5.])
    assert abs(a-b) < 1e-12


def test_no_claim_without_selected_support():
    c = PositionedFold(exact_window=0)
    c.append(torch.ones(16, 4), torch.ones(16, 4), coordinate_id=c.coordinate_id)
    r = guarded_read(c, torch.zeros(4), scaling=1., tolerance=.1, max_key_probes=1)
    assert not r.accepted and r.output is None
