import pytest
import torch
from clr_runtime.fold_kv.current_weighted_fold_incremental import IncrementalCurrentFold


def make(k, v, chunk=None):
    f = IncrementalCurrentFold(exact_window=8)
    for start in range(0, len(k), chunk or len(k)):
        f.append(k[start:start+(chunk or len(k))], v[start:start+(chunk or len(k))],
                 coordinate_id=f.cache.coordinate_id)
    return f


@pytest.mark.parametrize('seed', range(12))
def test_reference_bound_and_incremental_chunk_equivalence(seed):
    g = torch.Generator().manual_seed(seed)
    k, v, q = torch.randn(137, 8, generator=g), torch.randn(137, 5, generator=g), torch.randn(8, generator=g)
    f, chunked = make(k, v), make(k, v, chunk=7)
    assert f.metadata_leaf_reads == 137
    assert f.metadata_merge_operations < 137
    for tolerance in [.01, .1, .4]:
        a = f.attend(q, scaling=.3, tolerance=tolerance, max_entries=137)
        b = chunked.attend(q, scaling=.3, tolerance=tolerance, max_entries=137)
        assert a.accepted and b.accepted
        assert a.bound == b.bound and a.entries == b.entries and torch.equal(a.output, b.output)
        assert (a.output-f.cache.exact(q, scaling=.3)).norm() <= a.bound
        assert a.probability_leaf_reads == 137 and a.probability_merge_operations < 137
        assert a.key_rows_read == 137 and a.value_summary_rows_read == a.entries


def test_cancellation_counterexample_refused():
    f = IncrementalCurrentFold(exact_window=0)
    f.append(torch.tensor([[-1.], [1.]], dtype=torch.float64), torch.tensor([[-1.], [1.]], dtype=torch.float64),
             coordinate_id=f.cache.coordinate_id)
    a = f.attend(torch.tensor([1e-8], dtype=torch.float64), scaling=1., tolerance=0., max_entries=1)
    assert not a.accepted and a.output is None and a.bound > 0


def test_append_metadata_only_visits_new_nodes_and_keys_charged():
    f = make(torch.zeros(128, 1), torch.ones(128, 1))
    a = f.attend(torch.zeros(1), scaling=1., tolerance=.1, max_entries=128)
    assert a.key_materialization_rows == 128
    b = f.attend(torch.zeros(1), scaling=1., tolerance=.1, max_entries=128)
    assert b.key_materialization_rows == 0
    count = len(f.metadata)
    f.append(torch.zeros(1, 1), torch.ones(1, 1), coordinate_id=f.cache.coordinate_id)
    assert f.last_append_new_nodes == len(f.metadata)-count
    assert f.metadata_leaf_reads == 129 and f.last_append_new_nodes <= 9
    c = f.attend(torch.zeros(1), scaling=1., tolerance=.1, max_entries=129)
    assert c.key_materialization_rows == 129


def test_rejection_has_no_hidden_value_output():
    f = make(torch.zeros(20, 1), torch.ones(20, 1))
    a = f.attend(torch.zeros(1), scaling=1., tolerance=.1, max_entries=1)
    assert not a.accepted and a.output is None and a.value_summary_rows_read == 0


def test_overflow_invalidates_append():
    f = IncrementalCurrentFold(exact_window=0)
    with pytest.raises(ValueError, match='Nonfinite'):
        f.append(torch.zeros(2, 1), torch.full((2, 1), 1e308, dtype=torch.float64), coordinate_id=f.cache.coordinate_id)
    with pytest.raises(ValueError, match='Invalidated'):
        f.attend(torch.zeros(1), scaling=1., tolerance=.1, max_entries=2)
