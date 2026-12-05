"""Tests for the monoid fold: bit-exact moment merge + O(log T) entry growth."""
import math
import torch
import pytest

from clr_runtime.fold_kv.fold_cache import FoldingLayerCache


def _make(n_kv=2, d=8, W=4, dtype=torch.float64, rung="floor", value_corr=False):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2).double() / d))
    return FoldingLayerCache(n_kv=n_kv, head_dim=d, inv_freq=inv_freq,
                             exact_window=W, dtype=dtype, rung=rung,
                             value_corr=value_corr)


def test_moment_sum_is_exact():
    """Sum of bin moments == sum over all folded tokens (monoid exactness)."""
    torch.manual_seed(0)
    n_kv, d, W, T = 2, 8, 4, 37
    c = _make(n_kv, d, W)
    K = torch.randn(n_kv, T, d, dtype=torch.float64)
    V = torch.randn(n_kv, T, d, dtype=torch.float64)
    for t in range(T):
        c.append(K[:, t:t+1], V[:, t:t+1], torch.tensor([float(t)]))
    # tokens NOT in the exact window are the folded ones
    n_exact = c.ex_k.shape[1]
    n_folded = T - n_exact
    tot_mass = sum(b.mass for b in c.bins)
    assert tot_mass == n_folded
    sum_k_bins = torch.stack([b.sum_k for b in c.bins]).sum(0)
    sum_k_ref = K[:, :n_folded].sum(1)
    assert torch.allclose(sum_k_bins, sum_k_ref, atol=1e-10)
    sum_v_bins = torch.stack([b.sum_v for b in c.bins]).sum(0)
    assert torch.allclose(sum_v_bins, V[:, :n_folded].sum(1), atol=1e-10)
    sum_pos = sum(b.sum_pos for b in c.bins)
    assert abs(sum_pos - sum(range(n_folded))) < 1e-6


def test_bin_count_is_log():
    """Number of summary bins == popcount(#folded) <= log2 + 1."""
    n_kv, d, W = 2, 8, 4
    for T in [8, 37, 100, 1000, 5000]:
        c = _make(n_kv, d, W)
        K = torch.randn(n_kv, T, d, dtype=torch.float64)
        V = torch.randn(n_kv, T, d, dtype=torch.float64)
        c.append(K, V, torch.arange(T).double())
        n_folded = T - c.ex_k.shape[1]
        assert len(c.bins) == bin(n_folded).count("1"), (T, len(c.bins))
        assert c.n_entries <= W + int(math.log2(max(n_folded, 1))) + 1


def test_batch_equals_incremental():
    """Appending a batch == appending one-by-one (deterministic fold tree)."""
    torch.manual_seed(1)
    n_kv, d, W, T = 3, 8, 4, 53
    K = torch.randn(n_kv, T, d, dtype=torch.float64)
    V = torch.randn(n_kv, T, d, dtype=torch.float64)
    pos = torch.arange(T).double()
    c_batch = _make(n_kv, d, W)
    c_batch.append(K, V, pos)
    c_incr = _make(n_kv, d, W)
    for t in range(T):
        c_incr.append(K[:, t:t+1], V[:, t:t+1], pos[t:t+1])
    assert len(c_batch.bins) == len(c_incr.bins)
    for a, b in zip(c_batch.bins, c_incr.bins):
        assert a.level == b.level and a.mass == b.mass
        assert torch.allclose(a.sum_k, b.sum_k, atol=1e-10)
        assert torch.allclose(a.sum_v, b.sum_v, atol=1e-10)


def test_exact_rows_bit_exact_attention():
    """With T <= W, folded attention == full attention (no bins, all exact)."""
    torch.manual_seed(2)
    n_kv, d, W, T = 1, 8, 16, 10
    c = _make(n_kv, d, W)
    K = torch.randn(n_kv, T, d, dtype=torch.float64)
    V = torch.randn(n_kv, T, d, dtype=torch.float64)
    c.append(K, V, torch.arange(T).double())
    assert len(c.bins) == 0
    # reference: full attention over roped keys at their positions
    from clr_runtime.fold_kv.fold_cache import rope_cos_sin, apply_rope
    q = torch.randn(n_kv, d, dtype=torch.float64)
    qpos = float(T - 1)
    cq, sq = rope_cos_sin(torch.tensor([qpos]).double(), c.inv_freq)
    q_r = apply_rope(q, cq[0], sq[0])
    out = c.attend(q_r, qpos, scaling=1.0 / math.sqrt(d), n_kv_groups=1)
    # manual full attention
    cos, sin = rope_cos_sin(torch.arange(T).double(), c.inv_freq)
    k_r = apply_rope(K, cos, sin)
    logits = torch.einsum("hd,hnd->hn", q_r, k_r) / math.sqrt(d)
    w = torch.softmax(logits, dim=-1)
    ref = torch.einsum("hn,hnd->hd", w, V)
    assert torch.allclose(out, ref, atol=1e-10)


def test_logmass_recovers_duplicate_key():
    """A bin of M identical keys + log(M) == M exact identical rows (softmax mass)."""
    n_kv, d, W = 1, 8, 2
    c = _make(n_kv, d, W, dtype=torch.float64)
    M = 8
    k0 = torch.randn(n_kv, d, dtype=torch.float64)
    v0 = torch.randn(n_kv, d, dtype=torch.float64)
    # identical keys/values at same position 0 so RoPE is identical
    K = k0[:, None, :].repeat(1, M + W, 1)
    V = v0[:, None, :].repeat(1, M + W, 1)
    pos = torch.zeros(M + W).double()
    c.append(K, V, pos)
    from clr_runtime.fold_kv.fold_cache import rope_cos_sin, apply_rope
    q = torch.randn(n_kv, d, dtype=torch.float64)
    cq, sq = rope_cos_sin(torch.tensor([0.0]).double(), c.inv_freq)
    q_r = apply_rope(q, cq[0], sq[0])
    out = c.attend(q_r, 0.0, scaling=1.0 / math.sqrt(d), n_kv_groups=1)
    # all keys identical -> output must equal v0 regardless of masses
    assert torch.allclose(out, v0, atol=1e-9)


def test_c3l_moments_monoid_exact():
    """Second moments (diag + full) survive binary-counter merges exactly."""
    torch.manual_seed(3)
    n_kv, d, W, T = 2, 8, 4, 41
    c = _make(n_kv, d, W, rung="c3l-full")
    K = torch.randn(n_kv, T, d, dtype=torch.float64)
    V = torch.randn(n_kv, T, d, dtype=torch.float64)
    for t in range(T):
        c.append(K[:, t:t+1], V[:, t:t+1], torch.tensor([float(t)]))
    n_folded = T - c.ex_k.shape[1]
    Kf, Vf = K[:, :n_folded], V[:, :n_folded]
    sum_k2 = torch.stack([b.sum_k2 for b in c.bins]).sum(0)
    assert torch.allclose(sum_k2, (Kf * Kf).sum(1), atol=1e-10)
    sum_kv = torch.stack([b.sum_kv for b in c.bins]).sum(0)
    assert torch.allclose(sum_kv, (Kf * Vf).sum(1), atol=1e-10)
    sum_kkT = torch.stack([b.sum_kkT for b in c.bins]).sum(0)
    ref = torch.einsum("hnd,hne->hde", Kf, Kf)
    assert torch.allclose(sum_kkT, ref, atol=1e-10)


def test_c3l_exact_window_still_bit_exact():
    """T <= W: no bins, so c3l attend == floor attend == full attention."""
    torch.manual_seed(4)
    n_kv, d, W, T = 1, 8, 16, 10
    K = torch.randn(n_kv, T, d, dtype=torch.float64)
    V = torch.randn(n_kv, T, d, dtype=torch.float64)
    q = torch.randn(n_kv, d, dtype=torch.float64)
    from clr_runtime.fold_kv.fold_cache import rope_cos_sin, apply_rope
    qpos = float(T - 1)
    outs = {}
    for rung in ["floor", "c3l", "c3l-full"]:
        c = _make(n_kv, d, W, rung=rung, value_corr=(rung != "floor"))
        c.append(K, V, torch.arange(T).double())
        assert len(c.bins) == 0
        cq, sq = rope_cos_sin(torch.tensor([qpos]).double(), c.inv_freq)
        q_r = apply_rope(q, cq[0], sq[0])
        outs[rung] = c.attend(q_r, qpos, scaling=1.0 / math.sqrt(d), n_kv_groups=1)
    assert torch.equal(outs["floor"], outs["c3l"])
    assert torch.equal(outs["floor"], outs["c3l-full"])


def test_laplace_recovers_cluster_spread():
    """A bin of keys {c+a, c-a} (variance a a^T): exact group logit is
    log-mass + q.c + log cosh(s q.a); floor drops the cosh term, c3l's
    Laplace term exp(s^2 (q.a)^2 / 2) matches it to 2nd order.
    Assert c3l output error < floor output error vs exact attention."""
    torch.manual_seed(5)
    n_kv, d, W = 1, 8, 2
    M = 8  # folded tokens -> single level-3 bin
    center = torch.randn(n_kv, d, dtype=torch.float64)
    a = torch.zeros(n_kv, d, dtype=torch.float64)
    a[:, 0] = 2.5  # axis-aligned spread: diag and full covariance agree
    K = torch.cat([ (center + ((-1.0) ** t) * a)[:, None, :] for t in range(M)], dim=1)
    Vb = torch.randn(n_kv, 1, d, dtype=torch.float64).repeat(1, M, 1)
    # exact-window tokens (distinct)
    Kw = torch.randn(n_kv, W, d, dtype=torch.float64)
    Vw = torch.randn(n_kv, W, d, dtype=torch.float64)
    K_all = torch.cat([K, Kw], dim=1)
    V_all = torch.cat([Vb, Vw], dim=1)
    pos = torch.zeros(M + W).double()  # all at pos 0: RoPE = identity-free ref
    from clr_runtime.fold_kv.fold_cache import rope_cos_sin, apply_rope
    scaling = 1.0 / math.sqrt(d)
    errs = {}
    for rung in ["floor", "c3l", "c3l-full"]:
        c = _make(n_kv, d, W, rung=rung)
        c.append(K_all, V_all, pos)
        assert len(c.bins) == 1 and c.bins[0].mass == M
        err_tot = 0.0
        for trial in range(16):
            torch.manual_seed(100 + trial)
            q = torch.randn(n_kv, d, dtype=torch.float64)
            cq, sq = rope_cos_sin(torch.tensor([0.0]).double(), c.inv_freq)
            q_r = apply_rope(q, cq[0], sq[0])
            out = c.attend(q_r, 0.0, scaling=scaling, n_kv_groups=1)
            # exact reference over the raw tokens
            k_r = apply_rope(K_all, *rope_cos_sin(pos, c.inv_freq))
            logits = torch.einsum("hd,hnd->hn", q_r, k_r) * scaling
            w = torch.softmax(logits, dim=-1)
            ref = torch.einsum("hn,hnd->hd", w, V_all)
            err_tot += float((out - ref).norm())
        errs[rung] = err_tot / 16
    # directional: the Laplace rung must beat the mean-only floor
    assert errs["c3l"] < 0.7 * errs["floor"], errs
    assert errs["c3l-full"] < 0.7 * errs["floor"], errs


def test_gate_near_noop_on_near_exact_bin():
    """The mass gate (c3l-gated default) suppresses a bin's Laplace term to EXACTLY
    zero when that bin carries negligible softmax mass — the bug fix: the positive
    Laplace bias must not fire where the floor read is already near-exact."""
    c = _make(rung="c3l-gated")            # default gate = 'mass', thr = 0.01
    assert c.laplace_gate == "mass" and c.gate_mass_thresh == 0.01
    H, B = 2, 3
    # one dominant exact row + B tiny-share bins: floor logits put ~all mass on the
    # exact column, so every bin's pre-correction share is << 0.01.
    logits = torch.tensor([[10.0, -5.0, -5.0, -5.0],
                           [10.0, -5.0, -5.0, -5.0]], dtype=torch.float64)  # [H, 1+B]
    lap = torch.full((H, B), 0.7, dtype=torch.float64)  # strictly-positive raw term
    mass = torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64)
    gated = c._gate_laplace(lap.clone(), logits, n_exact=1, mass=mass)
    assert torch.count_nonzero(gated) == 0, gated  # gate is an exact no-op here


def test_gate_active_on_high_variance_high_mass_bin():
    """The mass gate keeps a bin's full Laplace term when that bin carries
    non-trivial softmax mass — the gate is NOT a global no-op."""
    c = _make(rung="c3l-gated")
    H, B = 2, 2
    # bin 0 dominates the softmax (large logit); bin 1 is negligible.
    logits = torch.tensor([[2.0, 8.0, -6.0],
                           [2.0, 8.0, -6.0]], dtype=torch.float64)  # [H, 1exact + 2bins]
    lap = torch.tensor([[0.5, 0.9], [0.5, 0.9]], dtype=torch.float64)
    mass = torch.tensor([16.0, 1.0], dtype=torch.float64)
    gated = c._gate_laplace(lap.clone(), logits, n_exact=1, mass=mass)
    # dominant bin (col 0) survives in FULL; negligible bin (col 1) is gated to 0
    assert torch.allclose(gated[:, 0], lap[:, 0]), gated
    assert torch.count_nonzero(gated[:, 1]) == 0, gated


def test_gated_exact_window_still_bit_exact():
    """T <= W: no bins, so c3l-gated attend == floor attend == full attention."""
    torch.manual_seed(13)
    n_kv, d, W, T = 1, 8, 16, 10
    K = torch.randn(n_kv, T, d, dtype=torch.float64)
    V = torch.randn(n_kv, T, d, dtype=torch.float64)
    q = torch.randn(n_kv, d, dtype=torch.float64)
    from clr_runtime.fold_kv.fold_cache import rope_cos_sin, apply_rope
    qpos = float(T - 1)
    c_floor = _make(n_kv, d, W, rung="floor")
    c_gated = _make(n_kv, d, W, rung="c3l-gated")
    for c in (c_floor, c_gated):
        c.append(K, V, torch.arange(T).double())
        assert len(c.bins) == 0
    cq, sq = rope_cos_sin(torch.tensor([qpos]).double(), c_floor.inv_freq)
    q_r = apply_rope(q, cq[0], sq[0])
    o_floor = c_floor.attend(q_r, qpos, scaling=1.0 / math.sqrt(d), n_kv_groups=1)
    o_gated = c_gated.attend(q_r, qpos, scaling=1.0 / math.sqrt(d), n_kv_groups=1)
    assert torch.equal(o_floor, o_gated)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
