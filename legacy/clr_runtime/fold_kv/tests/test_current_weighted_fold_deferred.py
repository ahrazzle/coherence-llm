import pytest
import torch
from clr_runtime.fold_kv.positioned_stabilizer import PositionedFold
from clr_runtime.fold_kv.current_weighted_fold import CurrentWeightedFold
from clr_runtime.fold_kv.current_weighted_fold_deferred import DeferredCurrentFold


@pytest.mark.parametrize("seed", range(10))
def test_same_policy_only_final_values_read(seed):
    g = torch.Generator().manual_seed(seed)
    c = PositionedFold(exact_window=8)
    c.append(torch.randn(79, 6, generator=g), torch.randn(79, 3, generator=g), coordinate_id=c.coordinate_id)
    q = torch.randn(6, generator=g)
    a, b = CurrentWeightedFold(c), DeferredCurrentFold(c)
    for cap in [16, 32, 79]:
        before = a.attend(q, scaling=.37, tolerance=.1, max_entries=cap)
        after = b.attend(q, scaling=.37, tolerance=.1, max_entries=cap)
        assert (before.bound, before.accepted, before.entries) == (after.bound, after.accepted, after.entries)
        assert after.value_summary_rows_read == (after.entries if after.accepted else 0)
        if after.accepted:
            assert torch.allclose(before.output, after.output, atol=1e-12)
            assert (after.output-c.exact(q, scaling=.37)).norm() <= after.bound+1e-9
