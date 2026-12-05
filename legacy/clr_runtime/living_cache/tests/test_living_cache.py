"""Fast, model-free tests for the LivingCache SAVE/LOAD state layer.

Validate that _cache_state -> _cache_from_state is a faithful round trip of a
FoldingLayerCache (bins + exact window + retained store), including through an
actual torch.save/torch.load to disk. No model load (memory-safe).
"""
import torch

from clr_runtime.fold_kv.fold_cache import FoldingLayerCache
from clr_runtime.living_cache.living_cache import _cache_state, _cache_from_state


def _make(n_kv=2, d=8, W=4, rung="c3l", retain=True):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2).float() / d))
    return FoldingLayerCache(n_kv=n_kv, head_dim=d, inv_freq=inv_freq,
                             exact_window=W, dtype=torch.float32, rung=rung,
                             retain_evicted=retain)


def _fill(c, T, seed=0):
    torch.manual_seed(seed)
    K = torch.randn(c.n_kv, T, c.head_dim)
    V = torch.randn(c.n_kv, T, c.head_dim)
    c.append(K, V, torch.arange(T).float())
    return K, V


def test_state_roundtrip_read_entries_identical():
    c = _make(W=4, rung="c3l")
    _fill(c, 37)
    st = _cache_state(c)
    inv_freq = c.inv_freq
    c2 = _cache_from_state(st, inv_freq, torch.device("cpu"), torch.float32)
    k1, v1, p1, lm1 = c.read_entries()
    k2, v2, p2, lm2 = c2.read_entries()
    assert torch.equal(k1, k2)
    assert torch.equal(v1, v2)
    assert torch.equal(p1, p2)
    assert torch.equal(lm1, lm2)
    assert len(c.bins) == len(c2.bins)
    assert c.total_tokens == c2.total_tokens


def test_state_roundtrip_through_disk(tmp_path):
    c = _make(W=8, rung="floor")
    _fill(c, 100)
    st = _cache_state(c)
    p = tmp_path / "cache.pt"
    torch.save(st, p)
    st2 = torch.load(p, weights_only=False)
    c2 = _cache_from_state(st2, c.inv_freq, torch.device("cpu"), torch.float32)
    # retained store preserved exactly (f16)
    r1, r2 = c.retained_rows(), c2.retained_rows()
    assert torch.equal(r1[0], r2[0]) and torch.equal(r1[2], r2[2])
    # attention output identical for a random query
    torch.manual_seed(1)
    q = torch.randn(c.n_kv, c.head_dim)
    o1 = c.attend(q, float(c.total_tokens), 0.125, 1)
    o2 = c2.attend(q, float(c2.total_tokens), 0.125, 1)
    assert torch.allclose(o1, o2, atol=1e-6)


def test_bins_are_log_bounded():
    c = _make(W=4)
    _fill(c, 1000)
    # popcount(996) bins at most; certainly << 1000
    assert len(c.bins) <= 16
