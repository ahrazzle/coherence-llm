import pytest
import torch
from clr_runtime.fold_kv.positioned_stabilizer import PositionedFold
from clr_runtime.fold_kv.current_weighted_fold import CurrentWeightedFold


@pytest.mark.parametrize("seed", range(16))
def test_bound_and_full_refinement(seed):
    g = torch.Generator().manual_seed(seed)
    k, v, q = torch.randn(79, 6, generator=g), torch.randn(79, 3, generator=g), torch.randn(6, generator=g)
    c = PositionedFold(exact_window=8)
    c.append(k, v, coordinate_id=c.coordinate_id)
    f = CurrentWeightedFold(c)
    for cap in [16, 32, 79]:
        d = f.attend(q, scaling=.37, tolerance=.1, max_entries=cap)
        assert d.key_rows_read == 79
        if d.accepted:
            assert (d.output-c.exact(q, scaling=.37)).norm() <= d.bound+1e-9
        else: assert d.output is None
    assert d.accepted


def test_uniform_current_exact_despite_value_fluctuations():
    c = PositionedFold(exact_window=0)
    c.append(torch.ones(1024, 4), torch.randn(1024, 7), coordinate_id=c.coordinate_id)
    d = CurrentWeightedFold(c).attend(torch.ones(4), scaling=.5, tolerance=1e-10, max_entries=1)
    assert d.accepted and d.entries == 1 and d.key_rows_read == 1024
    assert torch.allclose(d.output, c.exact(torch.ones(4), scaling=.5))


def test_identical_values_exact_for_arbitrary_current():
    c = PositionedFold(exact_window=0)
    c.append(torch.randn(1024, 4), torch.ones(1024, 7), coordinate_id=c.coordinate_id)
    d = CurrentWeightedFold(c).attend(torch.ones(4), scaling=.5, tolerance=0., max_entries=1)
    assert d.accepted and d.bound == 0.


def test_append_invalidates_snapshot():
    c = PositionedFold(exact_window=0)
    c.append(torch.ones(4, 2), torch.ones(4, 2), coordinate_id=c.coordinate_id)
    f = CurrentWeightedFold(c)
    c.append(torch.ones(1, 2), torch.ones(1, 2), coordinate_id=c.coordinate_id)
    with pytest.raises(ValueError, match="stale"):
        f.attend(torch.ones(2), scaling=1., tolerance=.1, max_entries=2)
