import torch
import pytest

from clr_optimize.geometric_kv import (
    GeometricKVConfig,
    apply_rope,
    apply_rope_frequencies,
    attention_output,
    compact_geometric_kv,
    merged_entry_mask,
    offset_merged_log_mass,
    rope_frequencies,
)


def test_rope_inverse_roundtrip():
    torch.manual_seed(1)
    x = torch.randn(12, 16)
    positions = torch.arange(12, dtype=torch.float32)

    rotated = apply_rope(x, positions)
    restored = apply_rope(rotated, positions, inverse=True)

    assert torch.allclose(restored, x, atol=1e-5, rtol=1e-5)


def test_explicit_rope_frequencies_support_noop_pairs():
    torch.manual_seed(11)
    n_tokens = 12
    key_dim = 16
    positions = torch.arange(n_tokens, dtype=torch.float32)
    k_content = torch.randn(n_tokens, key_dim)
    values = torch.randn(n_tokens, 8)
    inv_freq = rope_frequencies(key_dim, 10000.0)
    inv_freq[4:] = 0.0

    k_rope = apply_rope_frequencies(k_content, positions, inv_freq)
    restored = apply_rope_frequencies(k_rope, positions, inv_freq, inverse=True)

    assert torch.allclose(k_rope[:, 8:], k_content[:, 8:], atol=1e-6, rtol=1e-6)
    assert torch.allclose(restored, k_content, atol=1e-5, rtol=1e-5)

    cfg = GeometricKVConfig(
        exact_window=0,
        min_group=2,
        max_group=2,
        key_spread_threshold=1.0,
        value_residual_threshold=1.0,
        rope_theta=None,
    )
    compacted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        rope_inv_freq=inv_freq,
        config=cfg,
    )

    assert compacted.original_tokens == n_tokens
    assert compacted.entries <= n_tokens
    with pytest.raises(ValueError, match="rope_inv_freq is required"):
        compact_geometric_kv(k_rope, values, positions=positions, config=cfg)


def test_coherent_spans_compact_with_low_attention_error():
    torch.manual_seed(2)
    n_tokens = 32
    key_dim = 16
    value_dim = 8
    group = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_centers = torch.randn(n_tokens // group, key_dim)
    value_centers = torch.randn(n_tokens // group, value_dim)
    k_content = torch.repeat_interleave(key_centers, group, dim=0)
    values = torch.repeat_interleave(value_centers, group, dim=0)
    k_content = k_content + 0.003 * torch.randn_like(k_content)
    values = values + 0.003 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    cfg = GeometricKVConfig(
        exact_window=4,
        min_group=2,
        max_group=4,
        key_spread_threshold=0.001,
        value_residual_threshold=0.001,
    )
    compacted = compact_geometric_kv(k_rope, values, positions=positions, config=cfg)

    q_content = key_centers[3] + 0.01 * torch.randn(key_dim)
    q_rope = apply_rope(q_content[None, :], torch.tensor([float(n_tokens)]))[0]
    full = attention_output(q_rope, k_rope, values)
    approx = attention_output(q_rope, compacted.k, compacted.v, log_mass=compacted.log_mass)
    rel_err = (full - approx).norm() / full.norm().clamp_min(1e-8)

    assert compacted.entries < n_tokens
    assert any(block.merged for block in compacted.blocks)
    assert rel_err < 0.08


def test_free_energy_summary_reduces_probe_error():
    torch.manual_seed(4)
    n_tokens = 64
    key_dim = 32
    value_dim = 16
    group = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_centers = torch.randn(n_tokens // group, key_dim)
    value_centers = torch.randn(n_tokens // group, value_dim)
    k_content = torch.repeat_interleave(key_centers, group, dim=0)
    values = torch.repeat_interleave(value_centers, group, dim=0)
    k_content = k_content + 0.003 * torch.randn_like(k_content)
    values = values + 0.003 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    fit_q = apply_rope(torch.randn(128, key_dim), torch.full((128,), float(n_tokens)))
    eval_q = apply_rope(torch.randn(64, key_dim), torch.full((64,), float(n_tokens + 1)))
    base_cfg = dict(
        exact_window=8,
        min_group=2,
        max_group=4,
        key_spread_threshold=0.001,
        value_residual_threshold=0.001,
    )

    mean_compacted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        fit_queries=fit_q,
        config=GeometricKVConfig(**base_cfg, summary_mode="content_mean"),
    )
    free_compacted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        fit_queries=fit_q,
        config=GeometricKVConfig(**base_cfg, summary_mode="free_energy"),
    )

    full = attention_output(eval_q, k_rope, values)
    mean_approx = attention_output(eval_q, mean_compacted.k, mean_compacted.v, log_mass=mean_compacted.log_mass)
    free_approx = attention_output(eval_q, free_compacted.k, free_compacted.v, log_mass=free_compacted.log_mass)
    mean_err = (full - mean_approx).norm(dim=-1).mean() / full.norm(dim=-1).mean().clamp_min(1e-8)
    free_err = (full - free_approx).norm(dim=-1).mean() / full.norm(dim=-1).mean().clamp_min(1e-8)

    assert free_compacted.entries == mean_compacted.entries
    assert free_err < 0.75 * mean_err


def test_content_medoid_summary_emits_real_row_payload():
    torch.manual_seed(13)
    n_tokens = 2
    key_dim = 16
    value_dim = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_center = torch.randn(key_dim)
    k_content = key_center.repeat(n_tokens, 1)
    values = torch.tensor(
        [[-1.0, 0.25, 0.0, 0.0], [1.0, -0.25, 0.0, 0.0]],
        dtype=torch.float32,
    )
    k_rope = apply_rope(k_content, positions)

    compacted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        config=GeometricKVConfig(
            exact_window=0,
            min_group=2,
            max_group=2,
            key_spread_threshold=1.0,
            value_residual_threshold=10.0,
            summary_mode="content_medoid",
        ),
    )

    mean_value = values.mean(dim=0)
    assert compacted.entries == 1
    assert compacted.blocks[0].merged
    assert not torch.allclose(compacted.v[0], mean_value)
    assert any(torch.allclose(compacted.v[0], row) for row in values)


def test_query_landmark_topk_keeps_active_row_exact():
    torch.manual_seed(17)
    n_tokens = 12
    key_dim = 16
    value_dim = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)
    k_content = torch.randn(n_tokens, key_dim) * 0.01
    values = torch.randn(n_tokens, value_dim)
    active_idx = 7
    k_content[active_idx, 0] = 8.0
    k_rope = apply_rope(k_content, positions)
    fit_q = torch.zeros(1, key_dim)
    fit_q[0, 0] = 8.0

    compacted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        fit_queries=fit_q,
        config=GeometricKVConfig(
            exact_window=0,
            min_group=2,
            max_group=8,
            key_spread_threshold=10.0,
            value_residual_threshold=10.0,
            query_landmark_topk=1,
        ),
    )

    assert compacted.entries < n_tokens
    assert any(
        block.start == active_idx and block.end == active_idx + 1 and not block.merged
        for block in compacted.blocks
    )
    assert any(torch.allclose(k, k_rope[active_idx]) for k in compacted.k)


def test_fiber_summary_splits_value_modes():
    torch.manual_seed(5)
    n_tokens = 16
    key_dim = 128
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_center = torch.randn(key_dim)
    k_content = key_center.repeat(n_tokens, 1) + 0.0001 * torch.randn(n_tokens, key_dim)
    values = torch.empty(n_tokens, value_dim)
    for base in range(0, n_tokens, 8):
        values[base : base + 4] = 1.0
        values[base + 4 : base + 8] = -1.0
    values = values + 0.0001 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    fit_q = apply_rope(torch.randn(256, key_dim), torch.full((256,), float(n_tokens)))
    eval_q = apply_rope(torch.randn(128, key_dim), torch.full((128,), float(n_tokens + 1)))
    base_cfg = dict(
        exact_window=0,
        min_group=8,
        max_group=8,
        key_spread_threshold=0.001,
        value_residual_threshold=0.001,
        summary_mode="free_energy",
        logit_residual_threshold=None,
        attention_residual_threshold=0.25,
    )

    single = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        fit_queries=fit_q,
        config=GeometricKVConfig(**base_cfg, max_fibers=1),
    )
    fiber = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        fit_queries=fit_q,
        config=GeometricKVConfig(**base_cfg, max_fibers=2),
    )

    full = attention_output(eval_q, k_rope, values)
    approx = attention_output(eval_q, fiber.k, fiber.v, log_mass=fiber.log_mass)
    rel_err = (full - approx).norm() / full.norm().clamp_min(1e-8)

    assert single.entries == n_tokens
    assert fiber.entries <= n_tokens // 4
    assert any(block.emitted_entries == 2 for block in fiber.blocks)
    assert rel_err < 0.2


def test_query_role_fibers_split_by_active_query_contribution():
    torch.manual_seed(12)
    n_tokens = 16
    key_dim = 32
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)

    # Static key/value geometry is deliberately ambiguous: the active query is
    # the only reliable signal for separating the two high-impact roles.
    k_content = torch.randn(n_tokens, key_dim) * 0.01
    values = torch.randn(n_tokens, value_dim) * 0.01
    k_content[:8, 0] += 3.0
    k_content[8:, 0] += 3.0
    values[:8, 0] += 1.0
    values[8:, 0] -= 1.0
    k_rope = apply_rope(k_content, positions)
    fit_q = torch.zeros(2, key_dim)
    fit_q[:, 0] = 4.0

    cfg = GeometricKVConfig(
        exact_window=0,
        min_group=16,
        max_group=16,
        min_fibers=2,
        max_fibers=2,
        fiber_feature_mode="query_role",
        key_spread_threshold=1.0,
        value_residual_threshold=10.0,
        summary_mode="free_energy",
        logit_residual_threshold=None,
        attention_residual_threshold=2.0,
    )
    compacted = compact_geometric_kv(k_rope, values, positions=positions, fit_queries=fit_q, config=cfg)

    assert compacted.entries == 2
    assert compacted.blocks[0].emitted_entries == 2


def test_contrast_residual_preserves_margin_where_mean_and_f2_fail():
    # Planted discriminant. The group carries two value modes:
    #   * a DOMINANT high-variance mode (dim 0) whose ranking is contrast-balanced
    #     (sign alternates along it), so a widest-variance split -- multi-fiber f2,
    #     the falsified baseline -- separates rows the WRONG way and each half stays
    #     contrast-mixed;
    #   * a LOW-magnitude contrast mode (dim 1) aligned with the supplied direction,
    #     which content_mean averages away entirely.
    # The discriminant key feature (key dim 0) lets a probe query select by contrast.
    # RoPE is the identity (zero inv_freq) so probe queries align with content keys.
    torch.manual_seed(7)
    n_tokens = 16
    key_dim = 32
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    inv_freq = torch.zeros(key_dim // 2)

    sign = torch.tensor([1.0, -1.0] * (n_tokens // 2))
    k_rope = torch.randn(n_tokens, key_dim) * 0.01
    k_rope[:, 0] = 3.0 * sign
    values = torch.zeros(n_tokens, value_dim)
    values[:, 0] = torch.linspace(8.0, -8.0, n_tokens)  # dominant mode f2 splits by
    values[:, 1] = 0.3 * sign                            # low-magnitude contrast mode
    values = values + 0.001 * torch.randn(n_tokens, value_dim)

    contrast_dir = torch.zeros(1, value_dim)
    contrast_dir[0, 1] = 1.0

    q_pos = torch.zeros(1, key_dim)
    q_pos[0, 0] = 10.0
    q_neg = torch.zeros(1, key_dim)
    q_neg[0, 0] = -10.0

    def probe_margin(compacted):
        out_pos = attention_output(q_pos, compacted.k, compacted.v, log_mass=compacted.log_mass)
        out_neg = attention_output(q_neg, compacted.k, compacted.v, log_mass=compacted.log_mass)
        return float((out_pos[0, 1] - out_neg[0, 1]).item())

    base = dict(
        exact_window=0,
        min_group=n_tokens,
        max_group=n_tokens,
        key_spread_threshold=10.0,
        value_residual_threshold=1000.0,
        rope_theta=None,
        summary_mode="content_mean",
    )

    full_margin = probe_margin(
        type("F", (), {"k": k_rope, "v": values, "log_mass": torch.zeros(n_tokens)})()
    )

    mean_c = compact_geometric_kv(
        k_rope, values, positions=positions, rope_inv_freq=inv_freq,
        config=GeometricKVConfig(**base),
    )
    f2_c = compact_geometric_kv(
        k_rope, values, positions=positions, rope_inv_freq=inv_freq,
        config=GeometricKVConfig(**base, min_fibers=2, max_fibers=2, fiber_feature_mode="key_value"),
    )
    ctr_c = compact_geometric_kv(
        k_rope, values, positions=positions, contrast_directions=contrast_dir,
        rope_inv_freq=inv_freq, config=GeometricKVConfig(**base, contrast_residual_rank=1),
    )

    # The full (uncompressed) group carries a real margin.
    assert full_margin > 0.4
    # content_mean collapses to a single entry and destroys it.
    assert mean_c.entries == 1
    assert abs(probe_margin(mean_c)) < 0.02
    # Multi-fiber f2 splits by widest variance and ALSO fails (the falsified baseline).
    assert any(block.emitted_entries == 2 for block in f2_c.blocks)
    assert abs(probe_margin(f2_c)) < 0.05
    # contrast_residual_rank=1 preserves the margin at <= 2 entries / group.
    assert max(block.emitted_entries for block in ctr_c.blocks) <= 2
    assert probe_margin(ctr_c) > 0.9 * full_margin


def test_contrast_residual_rank_zero_is_bit_identical():
    # Budget honesty / regression guard: with contrast_residual_rank == 0 the
    # discriminant path is inert, so supplying contrast_directions must not
    # perturb a single emitted tensor relative to the default compaction.
    torch.manual_seed(21)
    n_tokens = 40
    key_dim = 16
    value_dim = 8
    group = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_centers = torch.randn(n_tokens // group, key_dim)
    value_centers = torch.randn(n_tokens // group, value_dim)
    k_content = torch.repeat_interleave(key_centers, group, dim=0)
    values = torch.repeat_interleave(value_centers, group, dim=0)
    k_content = k_content + 0.003 * torch.randn_like(k_content)
    values = values + 0.003 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    contrast_dir = torch.randn(2, value_dim)
    cfg = GeometricKVConfig(
        exact_window=8,
        min_group=2,
        max_group=4,
        key_spread_threshold=0.05,
        value_residual_threshold=0.05,
        contrast_residual_rank=0,
    )

    baseline = compact_geometric_kv(k_rope, values, positions=positions, config=cfg)
    with_dirs = compact_geometric_kv(
        k_rope, values, positions=positions, contrast_directions=contrast_dir, config=cfg,
    )

    assert baseline.entries < n_tokens  # some merging actually happened
    assert torch.equal(baseline.k, with_dirs.k)
    assert torch.equal(baseline.v, with_dirs.v)
    assert torch.equal(baseline.log_mass, with_dirs.log_mass)
    assert [b.emitted_entries for b in baseline.blocks] == [b.emitted_entries for b in with_dirs.blocks]


def test_contrast_residual_conserves_span_mass():
    # The residual bins partition the span, so total partition mass is preserved:
    # sum(exp(log_mass)) over ALL emitted entries (residuals included) equals the
    # original token count regardless of how many residuals each group emits.
    torch.manual_seed(31)
    n_tokens = 24
    key_dim = 16
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    inv_freq = torch.zeros(key_dim // 2)

    k_rope = torch.randn(n_tokens, key_dim)
    values = torch.randn(n_tokens, value_dim)
    contrast_dir = torch.randn(2, value_dim)

    for rank in (1, 2, 3):
        compacted = compact_geometric_kv(
            k_rope, values, positions=positions, contrast_directions=contrast_dir,
            rope_inv_freq=inv_freq,
            config=GeometricKVConfig(
                exact_window=0,
                min_group=8,
                max_group=8,
                key_spread_threshold=10.0,
                value_residual_threshold=1000.0,
                rope_theta=None,
                contrast_residual_rank=rank,
            ),
        )
        total_mass = float(compacted.log_mass.float().exp().sum().item())
        assert abs(total_mass - n_tokens) < 1e-4
        # residuals must be counted in the emitted budget
        assert compacted.entries == sum(b.emitted_entries for b in compacted.blocks)
        assert max(b.emitted_entries for b in compacted.blocks) <= rank + 1


def test_key_contrast_preserves_routing_where_mean_and_f2_fail():
    # Planted ROUTING test for the C2-K key-discriminant fiber split.
    # The group's VALUES are identical, so a value-variance split has nothing to
    # separate. Its ROPED KEYS carry two logit levels along a known direction d
    # (key dim 1), but that discriminant is LOW-magnitude and swamped by a
    # variance-dominant BALANCED key mode (key dim 0, alternating +/-B, uncorrelated
    # with the two levels). What merging destroys is the WITHIN-group log-mass/logit
    # structure: a single flat summary carries a mean key + log(n), so a query q||d
    # sees one level. We measure the group's log-sum-exp response (its attention
    # pull) to q||d -- exactly what the log-mass channel approximates.
    #   * A widest-variance f2 split cuts by the dominant balanced mode, so each
    #     fiber stays mixed on d and its mean key is balanced -> fails to recover.
    #   * contrast_fiber_mode="key" with supplied key-space direction d cuts ALONG
    #     d, so the two fiber keys straddle the discriminant -> response recovered.
    # RoPE is the identity (zero inv_freq) so probe queries live in the key space.
    import math

    torch.manual_seed(101)
    n_tokens = 16
    key_dim = 32
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    inv_freq = torch.zeros(key_dim // 2)

    A = 2.0  # two logit levels along the (low-magnitude) discriminant d = key dim 1
    B = 6.0  # variance-dominant BALANCED key mode on key dim 0
    k_rope = 0.001 * torch.randn(n_tokens, key_dim)
    k_rope[:8, 1] = A
    k_rope[8:, 1] = -A
    for i in range(n_tokens):
        k_rope[i, 0] = B if i % 2 == 0 else -B
    values = torch.zeros(n_tokens, value_dim)
    values[:, 0] = 1.0  # identical values: value-variance split can do nothing

    k_disc = torch.zeros(1, key_dim)
    k_disc[0, 1] = 1.0  # discriminant lives in the ROPED KEY space

    scale = 1.0 / math.sqrt(key_dim)
    q = torch.zeros(1, key_dim)
    q[0, 1] = 10.0  # probe query parallel to d

    def response(compacted):
        logits = scale * (q @ compacted.k.transpose(0, 1)) + compacted.log_mass[None, :]
        return float(torch.logsumexp(logits, dim=-1).item())

    class _Full:
        k = k_rope
        log_mass = torch.zeros(n_tokens)

    r_full = response(_Full())

    base = dict(
        exact_window=0,
        min_group=n_tokens,
        max_group=n_tokens,
        key_spread_threshold=100.0,
        value_residual_threshold=1e6,
        rope_theta=None,
        summary_mode="content_mean",
    )

    mean_c = compact_geometric_kv(
        k_rope, values, positions=positions, rope_inv_freq=inv_freq,
        config=GeometricKVConfig(**base),
    )
    f2_c = compact_geometric_kv(
        k_rope, values, positions=positions, rope_inv_freq=inv_freq,
        config=GeometricKVConfig(**base, min_fibers=2, max_fibers=2, fiber_feature_mode="key_value"),
    )
    kctr_c = compact_geometric_kv(
        k_rope, values, positions=positions, contrast_directions=k_disc,
        rope_inv_freq=inv_freq,
        config=GeometricKVConfig(**base, min_fibers=2, max_fibers=2, contrast_fiber_mode="key"),
    )

    r_mean = response(mean_c)
    r_f2 = response(f2_c)
    r_kctr = response(kctr_c)
    full_recoverable = r_full - r_mean

    # The flat group carries a real two-level response for the discriminating query.
    assert full_recoverable > 1.0
    # A single flat summary destroys it (one entry, response collapses to log(n)).
    assert mean_c.entries == 1
    # Widest-variance f2 spends the same 2-entry budget and still fails to recover.
    assert max(block.emitted_entries for block in f2_c.blocks) == 2
    assert (r_f2 - r_mean) < 0.2 * full_recoverable
    # Key-contrast recovers the routing margin at the SAME 2-entry budget.
    assert max(block.emitted_entries for block in kctr_c.blocks) == 2
    assert (r_kctr - r_mean) > 0.9 * full_recoverable


def test_key_contrast_conserves_span_mass():
    # The two key-discriminant fibers partition the span, so total mass is
    # preserved: sum(exp(log_mass)) over ALL emitted entries equals the token count.
    torch.manual_seed(37)
    n_tokens = 24
    key_dim = 16
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    inv_freq = torch.zeros(key_dim // 2)

    k_rope = torch.randn(n_tokens, key_dim)
    values = torch.randn(n_tokens, value_dim)
    k_disc = torch.randn(2, key_dim)

    compacted = compact_geometric_kv(
        k_rope, values, positions=positions, contrast_directions=k_disc,
        rope_inv_freq=inv_freq,
        config=GeometricKVConfig(
            exact_window=0,
            min_group=8,
            max_group=8,
            key_spread_threshold=100.0,
            value_residual_threshold=1e6,
            rope_theta=None,
            min_fibers=2,
            max_fibers=2,
            contrast_fiber_mode="key",
        ),
    )
    total_mass = float(compacted.log_mass.float().exp().sum().item())
    assert abs(total_mass - n_tokens) < 1e-4
    assert compacted.entries == sum(b.emitted_entries for b in compacted.blocks)
    assert max(b.emitted_entries for b in compacted.blocks) <= 2


def test_key_contrast_mode_none_is_bit_identical():
    # Regression guard: with contrast_fiber_mode == "none" (default) the key-side
    # path is inert, so supplying key-space contrast_directions must not perturb a
    # single emitted tensor relative to the default 2-fiber compaction.
    torch.manual_seed(23)
    n_tokens = 40
    key_dim = 16
    value_dim = 8
    group = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_centers = torch.randn(n_tokens // group, key_dim)
    value_centers = torch.randn(n_tokens // group, value_dim)
    k_content = torch.repeat_interleave(key_centers, group, dim=0)
    values = torch.repeat_interleave(value_centers, group, dim=0)
    k_content = k_content + 0.003 * torch.randn_like(k_content)
    values = values + 0.003 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    k_disc = torch.randn(2, key_dim)
    cfg = GeometricKVConfig(
        exact_window=8,
        min_group=2,
        max_group=4,
        min_fibers=2,
        max_fibers=2,
        key_spread_threshold=0.5,
        value_residual_threshold=0.5,
        summary_mode="content_mean",
    )

    baseline = compact_geometric_kv(k_rope, values, positions=positions, config=cfg)
    with_dirs = compact_geometric_kv(
        k_rope, values, positions=positions, contrast_directions=k_disc, config=cfg,
    )

    assert baseline.entries < n_tokens  # some merging actually happened
    assert torch.equal(baseline.k, with_dirs.k)
    assert torch.equal(baseline.v, with_dirs.v)
    assert torch.equal(baseline.log_mass, with_dirs.log_mass)
    assert [b.emitted_entries for b in baseline.blocks] == [b.emitted_entries for b in with_dirs.blocks]


def test_chart_specs_boundary_blocks_merge_across_charts():
    # ALLOCATION boundary rule: two adjacent charts of identical, perfectly
    # coherent rows. Without chart_specs the whole run merges into one span;
    # WITH a boundary at 4 no emitted span may straddle it, even though the rows
    # on both sides are byte-identical and would otherwise merge.
    torch.manual_seed(41)
    n_tokens = 8
    key_dim = 16
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    inv_freq = torch.zeros(key_dim // 2)

    key_center = torch.randn(key_dim)
    value_center = torch.randn(value_dim)
    k_rope = key_center.repeat(n_tokens, 1)
    values = value_center.repeat(n_tokens, 1)

    cfg = GeometricKVConfig(
        exact_window=0,
        min_group=2,
        max_group=8,
        key_spread_threshold=10.0,
        value_residual_threshold=1000.0,
        rope_theta=None,
    )

    no_charts = compact_geometric_kv(
        k_rope, values, positions=positions, rope_inv_freq=inv_freq, config=cfg
    )
    # No chart map: the coherent 8-row run collapses well below 8 entries.
    assert no_charts.entries < n_tokens
    assert any(block.start == 0 and block.end > 4 for block in no_charts.blocks)

    charted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        rope_inv_freq=inv_freq,
        chart_specs=[(0, 4, 8), (4, 8, 8)],
        config=cfg,
    )
    # No block may cross the chart boundary at 4.
    for block in charted.blocks:
        assert not (block.start < 4 and block.end > 4)
    # Each half still merges internally (charts are coherent), so there is a
    # merged block that starts at the boundary.
    assert any(block.merged and block.start == 4 for block in charted.blocks)


def test_chart_specs_allocation_arithmetic():
    # ALLOCATION arithmetic: chart A (max_group 16) merges its coherent rows into
    # ONE entry; chart B (max_group 0) keeps every row EXACT. Total emitted
    # entries == 1 (chart A) + 16 (chart B) == 17.
    torch.manual_seed(42)
    n_tokens = 32
    key_dim = 16
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    inv_freq = torch.zeros(key_dim // 2)

    key_center = torch.randn(key_dim)
    value_center = torch.randn(value_dim)
    k_rope = key_center.repeat(n_tokens, 1)
    values = value_center.repeat(n_tokens, 1)

    cfg = GeometricKVConfig(
        exact_window=0,
        min_group=2,
        max_group=16,
        key_spread_threshold=10.0,
        value_residual_threshold=1000.0,
        rope_theta=None,
    )

    charted = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        rope_inv_freq=inv_freq,
        chart_specs=[(0, 16, 16), (16, 32, 0)],
        config=cfg,
    )

    # Chart A: one merged 16-row block.
    assert any(
        block.merged and block.start == 0 and block.end == 16
        for block in charted.blocks
    )
    # Chart B: every one of its 16 rows is emitted exact (max_group 0 => anchors).
    exact_b = [
        block
        for block in charted.blocks
        if block.start >= 16 and not block.merged and block.end - block.start == 1
    ]
    assert len(exact_b) == 16
    # 1 (chart A) + 16 (chart B) == 17 emitted entries.
    assert charted.entries == 17


def test_chart_specs_none_and_full_cover_are_bit_identical():
    # Fallback + regression guard: chart_specs=None must be bit-identical to the
    # default compaction on an existing fixture, and a single full-span chart at
    # the SAME max_group must also be inert (proving the mechanism only bites
    # when a spec actually narrows the allocation).
    torch.manual_seed(2)
    n_tokens = 32
    key_dim = 16
    value_dim = 8
    group = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_centers = torch.randn(n_tokens // group, key_dim)
    value_centers = torch.randn(n_tokens // group, value_dim)
    k_content = torch.repeat_interleave(key_centers, group, dim=0)
    values = torch.repeat_interleave(value_centers, group, dim=0)
    k_content = k_content + 0.003 * torch.randn_like(k_content)
    values = values + 0.003 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    cfg = GeometricKVConfig(
        exact_window=4,
        min_group=2,
        max_group=4,
        key_spread_threshold=0.001,
        value_residual_threshold=0.001,
    )

    baseline = compact_geometric_kv(k_rope, values, positions=positions, config=cfg)
    none_charts = compact_geometric_kv(
        k_rope, values, positions=positions, chart_specs=None, config=cfg
    )
    full_cover = compact_geometric_kv(
        k_rope,
        values,
        positions=positions,
        chart_specs=[(0, n_tokens, cfg.max_group)],
        config=cfg,
    )

    assert baseline.entries < n_tokens  # some merging actually happened
    for other in (none_charts, full_cover):
        assert torch.equal(baseline.k, other.k)
        assert torch.equal(baseline.v, other.v)
        assert torch.equal(baseline.log_mass, other.log_mass)
        assert [b.emitted_entries for b in baseline.blocks] == [
            b.emitted_entries for b in other.blocks
        ]


def test_susceptibility_merged_mask_and_beta_offset():
    # Susceptibility-probe math: the merged-entry mask must come from block
    # metadata (block.merged), the +/-beta offset must touch ONLY merged entries,
    # and beta=0 must reproduce the unperturbed attention output bit-for-bit while
    # +/-beta shift it (given a query with mass on BOTH merged and exact entries).
    torch.manual_seed(2)
    n_tokens = 32
    key_dim = 16
    value_dim = 8
    group = 4
    positions = torch.arange(n_tokens, dtype=torch.float32)

    key_centers = torch.randn(n_tokens // group, key_dim)
    value_centers = torch.randn(n_tokens // group, value_dim)
    k_content = torch.repeat_interleave(key_centers, group, dim=0)
    values = torch.repeat_interleave(value_centers, group, dim=0)
    k_content = k_content + 0.003 * torch.randn_like(k_content)
    values = values + 0.003 * torch.randn_like(values)
    k_rope = apply_rope(k_content, positions)

    # exact_window keeps the newest rows exact, so the emitted cache is a MIX of
    # merged summaries and exact rows -- the regime the probe operates in.
    cfg = GeometricKVConfig(
        exact_window=4,
        min_group=2,
        max_group=4,
        key_spread_threshold=0.001,
        value_residual_threshold=0.001,
    )
    compacted = compact_geometric_kv(k_rope, values, positions=positions, config=cfg)

    mask = merged_entry_mask(compacted)
    assert mask.dtype == torch.bool
    assert mask.numel() == compacted.entries
    assert bool(mask.any())        # at least one merged summary
    assert not bool(mask.all())    # at least one exact row (exact_window)

    # The mask matches the block metadata exactly (NOT log_mass > 0).
    expected = torch.zeros(compacted.entries, dtype=torch.bool)
    cursor = 0
    for block in compacted.blocks:
        span = int(block.emitted_entries)
        if block.merged:
            expected[cursor : cursor + span] = True
        cursor += span
    assert torch.equal(mask, expected)

    # The offset touches ONLY merged entries.
    lm = compacted.log_mass.float()
    beta = 0.5
    off = offset_merged_log_mass(lm, mask, beta)
    assert torch.allclose(off[~mask], lm[~mask])
    assert torch.allclose(off[mask], lm[mask] + beta)
    # beta == 0 is an exact no-op.
    assert torch.equal(offset_merged_log_mass(lm, mask, 0.0), lm)

    # A random query attends to BOTH merged and exact entries, so beta=0 reproduces
    # the unperturbed output exactly while +/-beta change it (and differ from each
    # other).
    torch.manual_seed(99)
    q = torch.randn(1, key_dim)
    base = attention_output(q, compacted.k.float(), compacted.v.float(), log_mass=lm)
    zero = attention_output(
        q, compacted.k.float(), compacted.v.float(),
        log_mass=offset_merged_log_mass(lm, mask, 0.0),
    )
    plus = attention_output(
        q, compacted.k.float(), compacted.v.float(),
        log_mass=offset_merged_log_mass(lm, mask, beta),
    )
    minus = attention_output(
        q, compacted.k.float(), compacted.v.float(),
        log_mass=offset_merged_log_mass(lm, mask, -beta),
    )
    assert torch.allclose(zero, base)
    assert not torch.allclose(plus, base)
    assert not torch.allclose(minus, plus)


def test_anchors_and_high_spread_block_merges():
    torch.manual_seed(3)
    n_tokens = 12
    key_dim = 16
    value_dim = 8
    positions = torch.arange(n_tokens, dtype=torch.float32)
    k_rope = apply_rope(torch.randn(n_tokens, key_dim), positions)
    values = torch.randn(n_tokens, value_dim)
    anchors = torch.zeros(n_tokens, dtype=torch.bool)
    anchors[2] = True

    cfg = GeometricKVConfig(
        exact_window=0,
        min_group=2,
        max_group=4,
        key_spread_threshold=1e-6,
        value_residual_threshold=1e-6,
    )
    compacted = compact_geometric_kv(k_rope, values, positions=positions, anchors=anchors, config=cfg)

    assert compacted.entries == n_tokens
    assert not any(block.merged for block in compacted.blocks)
    assert any(block.start == 2 and block.end == 3 for block in compacted.blocks)


def test_differential_probe_signs_and_offset():
    """Differential probe: deterministic sigma, merged-only signed offset, softmax non-degeneracy."""
    from clr_optimize.geometric_kv import offset_merged_log_mass, rademacher_signs

    # Determinism + values in {-1, +1}
    s1 = rademacher_signs(16, seed=42)
    s2 = rademacher_signs(16, seed=42)
    s3 = rademacher_signs(16, seed=43)
    assert torch.equal(s1, s2)
    assert not torch.equal(s1, s3)
    assert set(s1.unique().tolist()) <= {-1.0, 1.0}

    log_mass = torch.tensor([0.0, 3.0, 3.0, 0.0, 3.0, 3.0])
    merged = torch.tensor([False, True, True, False, True, True])
    signs = torch.tensor([1.0, 1.0, -1.0, 1.0, -1.0, 1.0])

    beta = 0.5
    plus = offset_merged_log_mass(log_mass, merged, beta, signs=signs)
    minus = offset_merged_log_mass(log_mass, merged, -beta, signs=signs)
    # Exact entries untouched; merged entries shifted by beta*sign; the +/- pair
    # is anti-symmetric about the unperturbed log-mass.
    assert torch.equal(plus[~merged], log_mass[~merged])
    assert torch.equal(minus[~merged], log_mass[~merged])
    assert torch.allclose(plus[merged] - log_mass[merged], beta * signs[merged])
    assert torch.allclose((plus + minus) / 2.0, log_mass)
    # beta=0 no-op regardless of signs
    assert torch.equal(offset_merged_log_mass(log_mass, merged, 0.0, signs=signs), log_mass)

    # NON-DEGENERACY under mass saturation: when ALL mass-carrying entries are
    # merged, a UNIFORM offset is softmax-cancelled but a DIFFERENTIAL one is not.
    logits = torch.tensor([-30.0, 2.0, 1.9, -30.0, 1.5, 1.8])  # exact rows negligible
    p0 = torch.softmax(logits + log_mass, dim=-1)
    p_uniform = torch.softmax(logits + offset_merged_log_mass(log_mass, merged, beta), dim=-1)
    p_diff = torch.softmax(logits + plus, dim=-1)
    assert torch.allclose(p_uniform[merged], p0[merged], atol=1e-4)  # degenerate
    assert not torch.allclose(p_diff[merged], p0[merged], atol=1e-3)  # informative
