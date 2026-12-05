"""Prototype geometric KV cache compaction.

This module is intentionally small and model-agnostic. It tests the core idea
before any runtime surgery: inverse-RoPE old keys into a content frame, merge
only spans whose keys/values are coherent, and preserve softmax mass with a
log-mass correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch


@dataclass(frozen=True)
class GeometricKVConfig:
    """Controls the first-pass geometric KV compactor."""

    exact_window: int = 128
    min_group: int = 2
    max_group: int = 32
    min_fibers: int = 1
    max_fibers: int = 1
    fiber_feature_mode: str = "key_value"
    key_spread_threshold: float = 0.025
    value_residual_threshold: float = 0.025
    rope_theta: float | None = 10000.0
    use_log_mass: bool = True
    summary_mode: str = "content_mean"
    query_landmark_topk: int = 0
    query_landmark_topk_per_query: int = 0
    query_landmark_score: str = "max_logit"
    contrast_residual_rank: int = 0
    contrast_fiber_mode: str = "none"
    logit_residual_threshold: float | None = None
    attention_residual_threshold: float | None = None
    free_energy_ridge: float = 1e-4
    eps: float = 1e-8


@dataclass(frozen=True)
class KVBlockSummary:
    """One emitted compacted KV block."""

    start: int
    end: int
    merged: bool
    mass: int
    key_spread: float
    value_residual: float
    representative_position: float
    logit_residual: float = 0.0
    attention_residual: float = 0.0
    emitted_entries: int = 1


@dataclass
class CompactedKV:
    """Compacted KV tensors plus enough metadata to audit the merge."""

    k: torch.Tensor
    v: torch.Tensor
    log_mass: torch.Tensor
    blocks: list[KVBlockSummary] = field(default_factory=list)
    original_tokens: int = 0

    @property
    def entries(self) -> int:
        return int(self.k.shape[0])

    @property
    def compression_ratio(self) -> float:
        if self.entries == 0:
            return 0.0
        return float(self.original_tokens) / float(self.entries)


@dataclass(frozen=True)
class _CandidateSummary:
    k: torch.Tensor
    v: torch.Tensor
    log_mass: torch.Tensor
    representative_position: float
    logit_residual: float
    attention_residual: float


@dataclass(frozen=True)
class _CandidateBundle:
    k: torch.Tensor
    v: torch.Tensor
    log_mass: torch.Tensor
    representative_positions: torch.Tensor
    key_spread: float
    value_residual: float
    logit_residual: float
    attention_residual: float

    @property
    def emitted_entries(self) -> int:
        return int(self.k.shape[0])


def rope_frequencies(dim: int, theta: float = 10000.0, *, device=None, dtype=None) -> torch.Tensor:
    """Return RoPE inverse frequencies for a head dimension."""

    if dim % 2 != 0:
        raise ValueError(f"RoPE requires an even dimension, got {dim}")
    idx = torch.arange(0, dim, 2, device=device, dtype=dtype or torch.float32)
    return 1.0 / (theta ** (idx / dim))


def apply_rope_frequencies(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply or invert RoPE with explicit inverse frequencies.

    Explicit frequencies support architectures with per-layer or partial RoPE,
    including no-op pairs encoded as zero frequencies.
    """

    if x.ndim < 2:
        raise ValueError("x must have shape [..., n_tokens, head_dim]")

    n_tokens = x.shape[-2]
    dim = x.shape[-1]
    if positions.numel() != n_tokens:
        raise ValueError(f"positions has {positions.numel()} entries, expected {n_tokens}")
    if dim % 2 != 0:
        raise ValueError(f"RoPE requires an even dimension, got {dim}")
    if inv_freq.ndim != 1 or inv_freq.numel() != dim // 2:
        raise ValueError(f"inv_freq has {inv_freq.numel()} entries, expected {dim // 2}")

    work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    pos = positions.to(device=x.device, dtype=work_dtype)
    freq = inv_freq.to(device=x.device, dtype=work_dtype)
    angles = pos[:, None] * freq[None, :]
    if inverse:
        angles = -angles

    view_shape = (1,) * (x.ndim - 2) + angles.shape
    cos = angles.cos().reshape(view_shape)
    sin = angles.sin().reshape(view_shape)

    xw = x.to(work_dtype)
    even = xw[..., 0::2]
    odd = xw[..., 1::2]
    out = torch.empty_like(xw)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out.to(x.dtype)


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    theta: float = 10000.0,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply or invert standard 2D-pair RoPE.

    Args:
        x: Tensor shaped ``[..., n_tokens, head_dim]``.
        positions: Tensor shaped ``[n_tokens]``.
        theta: RoPE base.
        inverse: If true, rotate by ``-position``.
    """

    dim = x.shape[-1]
    work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    inv_freq = rope_frequencies(dim, theta, device=x.device, dtype=work_dtype)
    return apply_rope_frequencies(x, positions, inv_freq, inverse=inverse)


def attention_output(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    log_mass: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute dense attention output for probe queries."""

    if q.ndim == 1:
        q = q[None, :]
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])

    logits = scale * (q @ k.transpose(-1, -2))
    if log_mass is not None:
        logits = logits + log_mass.to(device=logits.device, dtype=logits.dtype)
    weights = torch.softmax(logits, dim=-1)
    return weights @ v


def merged_entry_mask(compacted: "CompactedKV") -> torch.Tensor:
    """Boolean mask over emitted entries: ``True`` where an entry came from a MERGED
    (summary) block, ``False`` for exact rows.

    Mergedness is read from the block metadata (``block.merged``), NOT from
    ``log_mass > 0``: under ``summary_mode="free_energy"`` the fitted bias can take
    any value (including negatives or zero for a genuinely merged span), so the
    log-mass sign is not a reliable mergedness heuristic. Each block occupies
    ``block.emitted_entries`` contiguous rows of the emitted tensors, in block order.
    """

    mask = torch.zeros(int(compacted.entries), dtype=torch.bool, device=compacted.log_mass.device)
    cursor = 0
    for block in compacted.blocks:
        span = int(block.emitted_entries)
        if bool(block.merged):
            mask[cursor : cursor + span] = True
        cursor += span
    return mask


def offset_merged_log_mass(
    log_mass: torch.Tensor,
    merged_mask: torch.Tensor,
    beta: float,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``log_mass`` perturbed by ``beta`` on MERGED entries only.

    This is the susceptibility-probe actuator. Two modes:

    * ``signs=None`` (UNIFORM): add the same ``beta`` to every merged entry.
      MEASURED DEGENERATE at long context (run 20260708_071129): when the
      summary block carries ~all attention mass (summary_attention_mass = 1.0
      at 16K/g1024, log-mass ~= log 1024 per summary), a uniform offset is an
      additive constant on every mass-carrying logit and softmax cancels it
      (median response 0.007 nats). Kept for the record / short-context use.
    * ``signs`` given (DIFFERENTIAL): add ``beta * signs`` (per-entry
      Rademacher +/-1) to merged entries. This perturbs the WITHIN-summary
      competition -- where the routing mass actually lives -- and is NOT
      softmax-degenerate. The two-point contrast pairs ``+beta*sigma`` with
      ``-beta*sigma`` (the SAME sigma), straddling the unperturbed routing
      symmetrically.

    ``beta == 0`` returns the input unchanged (bit-identical primary decode).
    """

    if merged_mask.numel() != log_mass.numel():
        raise ValueError(
            f"merged_mask has {merged_mask.numel()} entries, expected {log_mass.numel()}"
        )
    if beta == 0.0:
        return log_mass
    offset = float(beta) * merged_mask.to(device=log_mass.device, dtype=log_mass.dtype)
    if signs is not None:
        if signs.numel() != log_mass.numel():
            raise ValueError(
                f"signs has {signs.numel()} entries, expected {log_mass.numel()}"
            )
        offset = offset * signs.to(device=log_mass.device, dtype=log_mass.dtype)
    return log_mass + offset


def rademacher_signs(n: int, seed: int, *, device=None) -> torch.Tensor:
    """Deterministic per-entry +/-1 signs for the differential probe.

    A seeded CPU generator makes (seed, n) -> signs fully reproducible, so the
    +beta and -beta arms of a probe pair (and every beta rung) share one sigma.
    """

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    signs = torch.randint(0, 2, (int(n),), generator=gen, dtype=torch.int8) * 2 - 1
    out = signs.to(dtype=torch.float32)
    return out.to(device) if device is not None else out


def span_coherence(
    k_content: torch.Tensor,
    v: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[float, float]:
    """Return angular key spread and normalized value residual for a span."""

    if k_content.shape[0] <= 1:
        return 0.0, 0.0

    unit = torch.nn.functional.normalize(k_content.float(), dim=-1, eps=eps)
    centroid = torch.nn.functional.normalize(unit.mean(dim=0), dim=0, eps=eps)
    key_spread = (1.0 - unit @ centroid).mean().clamp_min(0.0)

    vf = v.float()
    residual = (vf - vf.mean(dim=0, keepdim=True)).pow(2).mean()
    energy = vf.pow(2).mean().clamp_min(eps)
    value_residual = residual / energy
    return float(key_spread.item()), float(value_residual.item())


def compact_geometric_kv(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
    anchors: torch.Tensor | None = None,
    fit_queries: torch.Tensor | None = None,
    audit_queries: torch.Tensor | None = None,
    contrast_directions: torch.Tensor | None = None,
    rope_inv_freq: torch.Tensor | None = None,
    chart_specs: list[tuple[int, int, int]] | None = None,
    config: GeometricKVConfig | None = None,
) -> CompactedKV:
    """Compact old KV entries into coherence-gated geometric summaries.

    The newest ``exact_window`` entries are kept exact. Older entries are scanned
    in powers-of-two chunks from largest to smallest. A chunk merges only when
    inverse-RoPE content keys and values pass the coherence thresholds.
    If ``fit_queries`` is supplied with ``summary_mode="free_energy"``, the
    emitted summary key is fitted to the span's log-sum-exp attention surface.

    ``contrast_directions`` (shape ``[n_dirs, value_dim]``) plus
    ``config.contrast_residual_rank >= 1`` enables the discriminant-preserving
    summary path: rather than collapsing a group to a single free-phase mean
    (which destroys the query-conditioned target-vs-competitor margin) or
    splitting it by widest *variance* (multi-fiber f2 -- a free-phase split that
    is blind to low-magnitude contrast modes), the group is partitioned along
    its leading *contrast* axis -- the projection of the values onto the supplied
    discriminant direction(s) -- into ``contrast_residual_rank + 1`` bins. Each
    bin emits a content summary whose key/value differ along the contrast axis,
    so a query aligned with a discriminant row retrieves that bin's extreme
    value instead of the washed-out mean. Directions act on the VALUE space:
    v-side corrections compose linearly and the log-mass channel cannot carry
    sign on the k side. Total span mass is conserved (the bins partition the
    span, so their log-masses sum to ``log`` of the original span length).
    When ``contrast_residual_rank == 0`` this path is inert and the compaction is
    bit-identical to the default behavior regardless of ``contrast_directions``.

    ``config.contrast_fiber_mode == "key"`` (with ``min_fibers == max_fibers == 2``)
    selects the KEY-side analogue (C2-K). Here ``contrast_directions`` are unit
    vectors in the ROPED KEY space (shape ``[n_dirs, key_dim]``) -- the same space
    whose inner product with the decode query is the attention logit. The merged
    group is split into TWO fibers by ordering rows on their signed projection onto
    the leading key-discriminant axis (``k_rope @ k_disc``) and cutting at the
    LARGEST GAP in that sorted score (median fallback when the gap is degenerate),
    so the group's response to a discriminating query is two-level instead of flat.
    Each fiber emits an ordinary content summary (own key, value, log_mass), so span
    mass is conserved exactly. This recovers the within-group log-mass/logit
    structure that a single flat-group summary destroys along discriminant query
    directions, which a widest-*variance* f2 split (blind to a low-magnitude
    discriminant swamped by a variance-dominant balanced key mode) does not. Inert
    (bit-identical to default) unless ``contrast_fiber_mode == "key"`` AND key-space
    ``contrast_directions`` are supplied AND ``min_fibers == max_fibers == 2``.

    ``chart_specs`` (a list of ``(start, end, max_group_for_that_chart)`` tuples)
    is the ALLOCATION actuator: per-chart control of the merge group size, driven
    by an external phase map. Each spec caps the merge scan inside its half-open
    ``[start, end)`` window so that (a) no emitted span ever crosses a chart
    boundary (a span may only merge rows that share one chart, or share the
    uncovered fallback region), (b) candidate span sizes are capped at that
    chart's ``max_group`` (still powers-of-two down to ``cfg.min_group``), and
    (c) a chart whose ``max_group`` is ``0`` is treated as ALL-ANCHORS -- every
    row in it is emitted exact. A chart's ``max_group`` may EXCEED ``cfg.max_group``
    (e.g. an ORDERED chart at g=4096 over a policy whose default g is 1024): the
    scan's size ladder is extended to ``max(cfg.max_group, max chart max_group)``
    and then filtered per-row by each row's chart cap. Positions not covered by
    any spec fall back to ``cfg.max_group`` and form one contiguous fallback
    region (chart id -1, so adjacent uncovered rows may still merge together).
    Implementation: a per-row cap array plus per-row contiguous-run bounds are
    precomputed once (``_chart_row_caps``); the scan rejects a candidate span when
    ``size > row_cap[i]`` or ``end > run_end[i]``. When ``chart_specs is None`` the
    caps are all ``cfg.max_group`` and the run bounds are ``n_tokens``, so the two
    rejections never fire and compaction is bit-identical to the default behavior.
    """

    cfg = config or GeometricKVConfig()
    if k_rope.ndim != 2 or v.ndim != 2:
        raise ValueError("prototype expects k_rope and v shaped [tokens, dim]")
    if k_rope.shape[0] != v.shape[0]:
        raise ValueError("k_rope and v must have the same token count")
    if cfg.min_group < 2 or cfg.max_group < cfg.min_group:
        raise ValueError("expected 2 <= min_group <= max_group")
    if cfg.min_fibers < 1:
        raise ValueError("min_fibers must be >= 1")
    if cfg.max_fibers < cfg.min_fibers:
        raise ValueError("expected min_fibers <= max_fibers")
    if cfg.summary_mode not in {"content_mean", "content_medoid", "free_energy"}:
        raise ValueError(f"unknown summary_mode: {cfg.summary_mode}")
    if cfg.fiber_feature_mode not in {"key_value", "query_role"}:
        raise ValueError(f"unknown fiber_feature_mode: {cfg.fiber_feature_mode}")
    if cfg.query_landmark_topk < 0:
        raise ValueError("query_landmark_topk must be >= 0")
    if cfg.query_landmark_topk_per_query < 0:
        raise ValueError("query_landmark_topk_per_query must be >= 0")
    if cfg.query_landmark_score not in {"max_logit", "logsumexp"}:
        raise ValueError(f"unknown query_landmark_score: {cfg.query_landmark_score}")
    if cfg.contrast_residual_rank < 0:
        raise ValueError("contrast_residual_rank must be >= 0")
    if cfg.contrast_fiber_mode not in {"none", "key"}:
        raise ValueError(f"unknown contrast_fiber_mode: {cfg.contrast_fiber_mode}")

    n_tokens = int(k_rope.shape[0])
    device = k_rope.device
    if positions is None:
        positions = torch.arange(n_tokens, device=device, dtype=torch.float32)
    else:
        positions = positions.to(device=device, dtype=torch.float32)
    if positions.numel() != n_tokens:
        raise ValueError(f"positions has {positions.numel()} entries, expected {n_tokens}")

    if anchors is None:
        anchors = torch.zeros(n_tokens, device=device, dtype=torch.bool)
    else:
        anchors = anchors.to(device=device, dtype=torch.bool)
    if anchors.numel() != n_tokens:
        raise ValueError(f"anchors has {anchors.numel()} entries, expected {n_tokens}")
    fit_queries = _prepare_probe_queries(fit_queries, k_rope, "fit_queries")
    audit_queries = _prepare_probe_queries(audit_queries, k_rope, "audit_queries")
    if cfg.contrast_fiber_mode == "key":
        prepared_contrast_directions = _prepare_key_contrast_directions(contrast_directions, k_rope, cfg)
    else:
        prepared_contrast_directions = _prepare_contrast_directions(contrast_directions, v, cfg)
    prepared_rope_inv_freq = _prepare_rope_inv_freq(rope_inv_freq, k_rope, cfg)

    cutoff = max(0, n_tokens - cfg.exact_window)
    if cutoff > 0:
        anchors = anchors | _query_landmark_anchors(
            k_rope,
            fit_queries,
            cutoff=cutoff,
            cfg=cfg,
        )
    # Per-chart allocation caps (ALLOCATION actuator). row_cap[i] is the merge
    # group-size ceiling for the chart covering row i (cfg.max_group where
    # uncovered); run_end[i] is the exclusive end of i's contiguous same-chart
    # run (a span may not cross it). chart_max_group is the widest cap, so the
    # size ladder can reach chart caps larger than cfg.max_group. A chart cap of
    # 0 marks every row EXACT (folded into anchors here).
    row_cap, run_end, chart_max_group = _chart_row_caps(chart_specs, n_tokens, cfg.max_group)
    if chart_specs is not None:
        zero_mask = torch.tensor(
            [cap == 0 for cap in row_cap], device=device, dtype=torch.bool
        )
        if bool(zero_mask.any().item()):
            anchors = anchors | zero_mask
    sizes = _powers_of_two(chart_max_group, cfg.min_group)
    emitted_k: list[torch.Tensor] = []
    emitted_v: list[torch.Tensor] = []
    emitted_log_mass: list[torch.Tensor] = []
    blocks: list[KVBlockSummary] = []

    def emit_exact(i: int) -> None:
        emitted_k.append(k_rope[i])
        emitted_v.append(v[i])
        emitted_log_mass.append(torch.zeros((), device=device, dtype=k_rope.dtype))
        blocks.append(
            KVBlockSummary(
                start=i,
                end=i + 1,
                merged=False,
                mass=1,
                key_spread=0.0,
                value_residual=0.0,
                representative_position=float(positions[i].item()),
            )
        )

    def emit_merge(
        start: int,
        end: int,
        summary: _CandidateBundle,
    ) -> None:
        mass = end - start
        for entry_idx in range(summary.emitted_entries):
            emitted_k.append(summary.k[entry_idx])
            emitted_v.append(summary.v[entry_idx])
            emitted_log_mass.append(summary.log_mass[entry_idx])
        blocks.append(
            KVBlockSummary(
                start=start,
                end=end,
                merged=True,
                mass=mass,
                key_spread=summary.key_spread,
                value_residual=summary.value_residual,
                representative_position=float(summary.representative_positions.float().mean().item()),
                logit_residual=summary.logit_residual,
                attention_residual=summary.attention_residual,
                emitted_entries=summary.emitted_entries,
            )
        )

    i = 0
    while i < cutoff:
        if bool(anchors[i].item()):
            emit_exact(i)
            i += 1
            continue

        accepted: tuple[int, _CandidateBundle] | None = None
        for size in sizes:
            end = i + size
            if end > cutoff:
                continue
            # Per-chart allocation: never exceed this row's chart cap and never
            # let a span cross the chart boundary at run_end[i].
            if size > row_cap[i] or end > run_end[i]:
                continue
            if bool(anchors[i:end].any().item()):
                continue
            summary = _candidate_bundle(
                k_rope,
                v,
                positions,
                i,
                end,
                prepared_rope_inv_freq,
                cfg,
                fit_queries,
                audit_queries,
                prepared_contrast_directions,
            )
            if summary is not None:
                accepted = (size, summary)
                break

        if accepted is None:
            emit_exact(i)
            i += 1
        else:
            size, summary = accepted
            emit_merge(i, i + size, summary)
            i += size

    for j in range(cutoff, n_tokens):
        emit_exact(j)

    if not emitted_k:
        empty_log_mass = torch.empty(0, device=device, dtype=k_rope.dtype)
        return CompactedKV(k_rope[:0], v[:0], empty_log_mass, [], n_tokens)

    return CompactedKV(
        k=torch.stack(emitted_k, dim=0),
        v=torch.stack(emitted_v, dim=0),
        log_mass=torch.stack(emitted_log_mass, dim=0),
        blocks=blocks,
        original_tokens=n_tokens,
    )


def _summarize_span(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    start: int,
    end: int,
    rope_inv_freq: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor | None,
) -> _CandidateSummary:
    """Build one summary entry for a mergeable span."""

    indices = torch.arange(start, end, device=k_rope.device)
    return _summarize_indices(k_rope, v, positions, indices, rope_inv_freq, cfg, fit_queries)


def _summarize_indices(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
    rope_inv_freq: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor | None,
) -> _CandidateSummary:
    """Build one summary entry for arbitrary indices inside a span."""

    span_pos = positions[indices]
    rep_pos = span_pos.float().mean()
    v_summary = v[indices].float().mean(dim=0).to(v.dtype)

    if cfg.summary_mode == "content_medoid":
        return _content_medoid_summary(k_rope, v, positions, indices, rope_inv_freq, cfg, fit_queries)

    if cfg.summary_mode == "free_energy" and fit_queries is not None and fit_queries.shape[0] > 0:
        return _free_energy_summary(k_rope, v, v_summary, indices, cfg, fit_queries, rep_pos)

    k_content = apply_rope_frequencies(k_rope[indices], span_pos, rope_inv_freq, inverse=True)
    k_summary_content = k_content.float().mean(dim=0)
    k_summary = apply_rope_frequencies(
        k_summary_content[None, :].to(k_rope.dtype),
        rep_pos[None],
        rope_inv_freq,
    )[0]
    mass = int(indices.numel())
    log_mass = math.log(float(mass)) if cfg.use_log_mass else 0.0
    summary = _CandidateSummary(
        k=k_summary,
        v=v_summary,
        log_mass=torch.tensor(log_mass, device=k_rope.device, dtype=k_rope.dtype),
        representative_position=float(rep_pos.item()),
        logit_residual=0.0,
        attention_residual=0.0,
    )
    if fit_queries is None or fit_queries.shape[0] == 0:
        return summary
    bundle = _bundle_from_summaries(k_rope, v, indices, [summary], fit_queries)
    return _CandidateSummary(
        k=summary.k,
        v=summary.v,
        log_mass=summary.log_mass,
        representative_position=summary.representative_position,
        logit_residual=bundle.logit_residual,
        attention_residual=bundle.attention_residual,
    )


def _content_medoid_summary(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
    rope_inv_freq: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor | None,
) -> _CandidateSummary:
    """Use an actual row as the summary payload instead of a synthetic mean.

    The selected row is the medoid of a local content-frame feature cloud:
    inverse-RoPE key direction plus normalized value residual. This preserves a
    real key/value fiber while still using log-mass to account for the collapsed
    span's softmax multiplicity.
    """

    span_pos = positions[indices]
    k_content = apply_rope_frequencies(k_rope[indices], span_pos, rope_inv_freq, inverse=True)
    key_unit = torch.nn.functional.normalize(k_content.float(), dim=-1, eps=cfg.eps)

    vf = v[indices].float()
    value_scale = vf.pow(2).mean().sqrt().clamp_min(cfg.eps)
    value_centered = (vf - vf.mean(dim=0, keepdim=True)) / value_scale
    features = torch.cat([key_unit, value_centered], dim=-1)
    centroid = features.mean(dim=0, keepdim=True)
    local_idx = int((features - centroid).pow(2).sum(dim=-1).argmin().item())
    source_idx = indices[local_idx]

    mass = int(indices.numel())
    log_mass = math.log(float(mass)) if cfg.use_log_mass else 0.0
    summary = _CandidateSummary(
        k=k_rope[source_idx],
        v=v[source_idx],
        log_mass=torch.tensor(log_mass, device=k_rope.device, dtype=k_rope.dtype),
        representative_position=float(positions[source_idx].item()),
        logit_residual=0.0,
        attention_residual=0.0,
    )
    if fit_queries is None or fit_queries.shape[0] == 0:
        return summary
    bundle = _bundle_from_summaries(k_rope, v, indices, [summary], fit_queries)
    return _CandidateSummary(
        k=summary.k,
        v=summary.v,
        log_mass=summary.log_mass,
        representative_position=summary.representative_position,
        logit_residual=bundle.logit_residual,
        attention_residual=bundle.attention_residual,
    )


def _free_energy_summary(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    v_summary: torch.Tensor,
    indices: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor,
    rep_pos: torch.Tensor,
) -> _CandidateSummary:
    """Fit a single key/bias to a span's log-sum-exp attention surface."""

    dim = k_rope.shape[-1]
    scale = 1.0 / math.sqrt(dim)
    q = fit_queries.float()
    span_k = k_rope[indices].float()
    target = torch.logsumexp(scale * (q @ span_k.transpose(0, 1)), dim=-1)

    if cfg.use_log_mass:
        design = torch.cat(
            [scale * q, torch.ones(q.shape[0], 1, device=q.device, dtype=q.dtype)],
            dim=-1,
        )
    else:
        design = scale * q

    gram = design.transpose(0, 1) @ design
    eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    rhs = design.transpose(0, 1) @ target
    solution = torch.linalg.solve(gram + cfg.free_energy_ridge * eye, rhs)

    if cfg.use_log_mass:
        k_summary = solution[:-1]
        log_mass = solution[-1]
    else:
        k_summary = solution
        log_mass = torch.zeros((), device=k_rope.device, dtype=torch.float32)

    pred = design @ solution
    residual = torch.sqrt((target - pred).pow(2).mean())
    summary = _CandidateSummary(
        k=k_summary.to(k_rope.dtype),
        v=v_summary,
        log_mass=log_mass.to(device=k_rope.device, dtype=k_rope.dtype),
        representative_position=float(rep_pos.item()),
        logit_residual=float(residual.item()),
        attention_residual=0.0,
    )
    bundle = _bundle_from_summaries(k_rope, v, indices, [summary], fit_queries)
    return _CandidateSummary(
        k=summary.k,
        v=summary.v,
        log_mass=summary.log_mass,
        representative_position=summary.representative_position,
        logit_residual=bundle.logit_residual,
        attention_residual=bundle.attention_residual,
    )


def _candidate_bundle(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    start: int,
    end: int,
    rope_inv_freq: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor | None,
    audit_queries: torch.Tensor | None,
    contrast_directions: torch.Tensor | None = None,
) -> _CandidateBundle | None:
    """Build the smallest legal summary bundle for a candidate span."""

    indices = torch.arange(start, end, device=k_rope.device)
    gate_queries = audit_queries if audit_queries is not None else fit_queries
    k_content = apply_rope_frequencies(k_rope[indices], positions[indices], rope_inv_freq, inverse=True)
    key_spread, value_residual = span_coherence(k_content, v[indices], eps=cfg.eps)

    # Key-side discriminant split (C2-K) takes priority when enabled. It is a
    # 2-way split of the ROPED keys along the supplied key-space discriminant.
    # Entirely inert (branch skipped) unless contrast_fiber_mode == "key" with a
    # 2-fiber budget, which keeps the default compaction bit-identical.
    if (
        cfg.contrast_fiber_mode == "key"
        and contrast_directions is not None
        and contrast_directions.shape[0] > 0
        and cfg.min_fibers == 2
        and cfg.max_fibers == 2
    ):
        bundle = _key_contrast_bundle(
            k_rope,
            v,
            positions,
            indices,
            rope_inv_freq,
            cfg,
            fit_queries,
            gate_queries,
            contrast_directions,
            key_spread=key_spread,
            value_residual=value_residual,
        )
        if bundle is not None and _bundle_is_legal(bundle, cfg):
            return bundle

    # Discriminant-preserving path takes priority when enabled. It is entirely
    # inert (branch skipped) when contrast_residual_rank == 0, which keeps the
    # default compaction bit-identical to prior behavior.
    if (
        cfg.contrast_residual_rank >= 1
        and contrast_directions is not None
        and contrast_directions.shape[0] > 0
    ):
        bundle = _contrast_residual_bundle(
            k_rope,
            v,
            positions,
            indices,
            rope_inv_freq,
            cfg,
            fit_queries,
            gate_queries,
            contrast_directions,
            key_spread=key_spread,
            value_residual=value_residual,
        )
        if bundle is not None and _bundle_is_legal(bundle, cfg):
            return bundle

    if cfg.min_fibers <= 1 and key_spread <= cfg.key_spread_threshold and value_residual <= cfg.value_residual_threshold:
        summary = _summarize_indices(k_rope, v, positions, indices, rope_inv_freq, cfg, fit_queries)
        bundle = _bundle_from_summaries(
            k_rope,
            v,
            indices,
            [summary],
            gate_queries,
            key_spread=key_spread,
            value_residual=value_residual,
        )
        if _bundle_is_legal(bundle, cfg):
            return bundle

    span_len = end - start
    if cfg.max_fibers <= 1 or span_len <= 2:
        return None

    for n_fibers in _fiber_counts(cfg.min_fibers, cfg.max_fibers, span_len):
        partitions = _fiber_partitions(
            k_content,
            v[indices],
            n_fibers,
            eps=cfg.eps,
            k_rope=k_rope[indices],
            fit_queries=fit_queries,
            mode=cfg.fiber_feature_mode,
        )
        if len(partitions) <= 1 or len(partitions) >= span_len:
            continue

        summaries: list[_CandidateSummary] = []
        child_key_spreads: list[float] = []
        child_value_residuals: list[float] = []
        for local in partitions:
            child_indices = indices[local]
            child_key_spread, child_value_residual = span_coherence(
                k_content[local],
                v[child_indices],
                eps=cfg.eps,
            )
            child_key_spreads.append(child_key_spread)
            child_value_residuals.append(child_value_residual)
            summaries.append(
                _summarize_indices(k_rope, v, positions, child_indices, rope_inv_freq, cfg, fit_queries)
            )

        key_spread = max(child_key_spreads, default=0.0)
        value_residual = max(child_value_residuals, default=0.0)
        if key_spread > cfg.key_spread_threshold or value_residual > cfg.value_residual_threshold:
            continue

        bundle = _bundle_from_summaries(
            k_rope,
            v,
            indices,
            summaries,
            gate_queries,
            key_spread=key_spread,
            value_residual=value_residual,
        )
        if bundle.emitted_entries >= span_len:
            continue
        if _bundle_is_legal(bundle, cfg):
            return bundle

    return None


def _bundle_from_summaries(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    summaries: list[_CandidateSummary],
    fit_queries: torch.Tensor | None,
    *,
    key_spread: float = 0.0,
    value_residual: float = 0.0,
) -> _CandidateBundle:
    """Pack one or more fiber summaries and audit local residuals."""

    k = torch.stack([summary.k for summary in summaries], dim=0)
    values = torch.stack([summary.v for summary in summaries], dim=0)
    log_mass = torch.stack([summary.log_mass for summary in summaries], dim=0)
    representative_positions = torch.tensor(
        [summary.representative_position for summary in summaries],
        device=k_rope.device,
        dtype=torch.float32,
    )
    if fit_queries is None or fit_queries.shape[0] == 0 or len(summaries) == 0:
        return _CandidateBundle(
            k=k,
            v=values,
            log_mass=log_mass,
            representative_positions=representative_positions,
            key_spread=key_spread,
            value_residual=value_residual,
            logit_residual=0.0,
            attention_residual=0.0,
        )

    q = fit_queries.float()
    span_k = k_rope[indices].float()
    span_v = v[indices].float()
    scale = 1.0 / math.sqrt(k_rope.shape[-1])
    target_logits = torch.logsumexp(scale * (q @ span_k.transpose(0, 1)), dim=-1)
    approx_logits = torch.logsumexp(
        scale * (q @ k.float().transpose(0, 1)) + log_mass.float(),
        dim=-1,
    )
    logit_residual = torch.sqrt((target_logits - approx_logits).pow(2).mean())

    full = attention_output(q, span_k, span_v)
    approx = attention_output(
        q,
        k.float(),
        values.float(),
        log_mass=log_mass.float(),
    )
    rel = (full - approx).norm(dim=-1) / full.norm(dim=-1).clamp_min(1e-8)
    return _CandidateBundle(
        k=k,
        v=values,
        log_mass=log_mass,
        representative_positions=representative_positions,
        key_spread=key_spread,
        value_residual=value_residual,
        logit_residual=float(logit_residual.item()),
        attention_residual=float(rel.mean().item()),
    )


def _contrast_residual_bundle(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
    rope_inv_freq: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor | None,
    gate_queries: torch.Tensor | None,
    contrast_directions: torch.Tensor,
    *,
    key_spread: float,
    value_residual: float,
) -> _CandidateBundle | None:
    """Summarize a span as a content mean PLUS up to ``rank`` contrast residuals.

    The span is ordered along its leading *contrast* axis -- the signed
    projection of the (mean-centered) values onto the supplied discriminant
    direction(s) in VALUE space -- and partitioned into ``rank + 1`` contiguous
    bins along that axis. Each bin emits an ordinary content summary
    (``_summarize_indices`` under the active ``summary_mode``), so:

    * the residual bins carry a DISTINGUISHING key: the content-frame mean key of
      the extreme-contrast rows, which lands along the contrast-response
      direction whenever the key encodes the discriminant. A query aligned with a
      discriminant row therefore retrieves the extreme bin's value instead of the
      washed-out span mean -- the margin content_mean destroys is recovered;
    * span mass is conserved exactly: the bins partition the span, so the emitted
      log-masses are ``log`` of the bin sizes and ``sum(exp(log_mass))`` equals
      the span length -- the same partition-mass bookkeeping the single-summary
      path uses, split rather than collapsed.

    This is the CONTRAST analogue of the multi-fiber split, which orders by widest
    *variance* (a one-point / free-phase quantity) and is by construction blind to
    a low-magnitude value mode that only shows up as target-vs-competitor margin.
    Returns ``None`` if no partition is possible (span too small to split, or the
    partition would emit as many entries as the span).
    """

    n = int(indices.numel())
    n_bins = min(cfg.contrast_residual_rank + 1, n)
    if n_bins <= 1 or n <= 1:
        return None

    vf = v[indices].float()
    centered = vf - vf.mean(dim=0, keepdim=True)
    dirs = contrast_directions.to(device=vf.device, dtype=vf.dtype)
    response = centered @ dirs.transpose(0, 1)  # [n, n_dirs]

    if response.shape[-1] == 1:
        axis = response[:, 0]
    else:
        # Order by the leading contrast MODE across supplied directions so a
        # single signed axis captures the dominant discriminant structure.
        resp_centered = response - response.mean(dim=0, keepdim=True)
        try:
            _, _, vh = torch.linalg.svd(resp_centered, full_matrices=False)
            axis = response @ vh[0]
        except RuntimeError:
            axis = response[:, 0]

    order = torch.argsort(axis)
    bins = _contiguous_bins(order, n_bins)
    if len(bins) <= 1:
        return None

    summaries: list[_CandidateSummary] = []
    child_key_spreads: list[float] = []
    child_value_residuals: list[float] = []
    k_content = apply_rope_frequencies(
        k_rope[indices], positions[indices], rope_inv_freq, inverse=True
    )
    for local in bins:
        child_indices = indices[local]
        child_key_spread, child_value_residual = span_coherence(
            k_content[local],
            v[child_indices],
            eps=cfg.eps,
        )
        child_key_spreads.append(child_key_spread)
        child_value_residuals.append(child_value_residual)
        summaries.append(
            _summarize_indices(k_rope, v, positions, child_indices, rope_inv_freq, cfg, fit_queries)
        )

    bundle = _bundle_from_summaries(
        k_rope,
        v,
        indices,
        summaries,
        gate_queries,
        key_spread=max(child_key_spreads, default=key_spread),
        value_residual=max(child_value_residuals, default=value_residual),
    )
    if bundle.emitted_entries >= n:
        return None
    return bundle


def _contiguous_bins(order: torch.Tensor, n_bins: int) -> list[torch.Tensor]:
    """Split a sorted permutation into ``n_bins`` near-equal contiguous bins.

    The bins partition every row exactly once, which is what makes the residual
    summary mass-conserving.
    """

    n = int(order.numel())
    n_bins = min(n_bins, n)
    if n_bins <= 1:
        return [order.sort().values]
    base, extra = divmod(n, n_bins)
    bins: list[torch.Tensor] = []
    pos = 0
    for i in range(n_bins):
        size = base + (1 if i < extra else 0)
        if size <= 0:
            continue
        bins.append(order[pos : pos + size].sort().values)
        pos += size
    return bins


def _key_contrast_bundle(
    k_rope: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
    rope_inv_freq: torch.Tensor,
    cfg: GeometricKVConfig,
    fit_queries: torch.Tensor | None,
    gate_queries: torch.Tensor | None,
    contrast_directions: torch.Tensor,
    *,
    key_spread: float,
    value_residual: float,
) -> _CandidateBundle | None:
    """Split a span into TWO fibers along the KEY-space discriminant axis (C2-K).

    The merge destroys within-group logit structure: a single flat summary carries
    a mean key plus ``log(n)``, so a query aligned with a discriminating direction
    sees the group as one level even when its ROPED keys actually carry two logit
    levels along that direction. This path orders the span's rows by their signed
    projection onto the leading key-discriminant axis (``k_rope @ k_disc``, taken in
    the SAME roped key space the decode query dots into -- NOT inverse-RoPE content
    keys) and cuts at the LARGEST GAP of the sorted score (median fallback when the
    score is degenerate). Each of the two fibers emits an ordinary content summary
    (own key, value, log_mass under the active ``summary_mode``), so:

    * the two fiber keys straddle the discriminant, restoring the two-level
      log-mass/logit response a discriminating query needs;
    * span mass is conserved exactly -- the two bins partition the span, so the
      emitted log-masses are ``log`` of the bin sizes and sum to the span length.

    This is the key-routing analogue of the value-side contrast residual. Unlike a
    widest-*variance* f2 split, it is not fooled by a variance-dominant balanced key
    mode that swamps a low-magnitude discriminant. Returns ``None`` if the span is
    too small to split or the split would emit as many entries as the span.
    """

    n = int(indices.numel())
    if n <= 1:
        return None

    kr = k_rope[indices].float()  # [n, key_dim] -- roped keys, the logit space
    dirs = contrast_directions.to(device=kr.device, dtype=kr.dtype)  # [n_dirs, key_dim]
    response = kr @ dirs.transpose(0, 1)  # [n, n_dirs]
    if response.shape[-1] == 1:
        axis = response[:, 0]
    else:
        # Collapse multiple key-discriminant directions to a single signed axis via
        # the leading contrast mode, so the 2-way split follows the dominant
        # discriminant structure.
        resp_centered = response - response.mean(dim=0, keepdim=True)
        try:
            _, _, vh = torch.linalg.svd(resp_centered, full_matrices=False)
            axis = response @ vh[0]
        except RuntimeError:
            axis = response[:, 0]

    order = torch.argsort(axis)
    bins = _largest_gap_bins(order, axis)
    if len(bins) <= 1:
        return None

    k_content = apply_rope_frequencies(
        k_rope[indices], positions[indices], rope_inv_freq, inverse=True
    )
    summaries: list[_CandidateSummary] = []
    child_key_spreads: list[float] = []
    child_value_residuals: list[float] = []
    for local in bins:
        child_indices = indices[local]
        child_key_spread, child_value_residual = span_coherence(
            k_content[local],
            v[child_indices],
            eps=cfg.eps,
        )
        child_key_spreads.append(child_key_spread)
        child_value_residuals.append(child_value_residual)
        summaries.append(
            _summarize_indices(k_rope, v, positions, child_indices, rope_inv_freq, cfg, fit_queries)
        )

    bundle = _bundle_from_summaries(
        k_rope,
        v,
        indices,
        summaries,
        gate_queries,
        key_spread=max(child_key_spreads, default=key_spread),
        value_residual=max(child_value_residuals, default=value_residual),
    )
    if bundle.emitted_entries >= n:
        return None
    return bundle


def _largest_gap_bins(order: torch.Tensor, axis: torch.Tensor) -> list[torch.Tensor]:
    """Cut a sorted permutation into two contiguous bins at the widest score gap.

    ``order`` sorts ``axis`` ascending. The split falls at the largest consecutive
    gap in the sorted scores so two genuine logit levels land in separate bins;
    when the score is degenerate (max gap <= 0) it falls back to the median. The
    two bins partition every row exactly once, which conserves span mass.
    """

    n = int(order.numel())
    if n <= 1:
        return [order.sort().values]
    sorted_scores = axis[order]
    diffs = sorted_scores[1:] - sorted_scores[:-1]
    if float(diffs.max().item()) <= 0.0:
        split = n // 2
    else:
        split = int(torch.argmax(diffs).item()) + 1
    split = max(1, min(n - 1, split))
    return [order[:split].sort().values, order[split:].sort().values]


def _bundle_is_legal(bundle: _CandidateBundle, cfg: GeometricKVConfig) -> bool:
    if cfg.logit_residual_threshold is not None and bundle.logit_residual > cfg.logit_residual_threshold:
        return False
    if (
        cfg.attention_residual_threshold is not None
        and bundle.attention_residual > cfg.attention_residual_threshold
    ):
        return False
    return True


def _fiber_counts(min_fibers: int, max_fibers: int, span_len: int) -> list[int]:
    """Try the smallest useful fiber count first to preserve compression."""

    counts: list[int] = []
    count = max(2, min_fibers)
    limit = min(max_fibers, span_len - 1)
    while count <= limit:
        counts.append(count)
        count *= 2
    if limit > 1 and limit not in counts:
        counts.append(limit)
    return counts


def _fiber_partitions(
    k_content: torch.Tensor,
    v: torch.Tensor,
    n_fibers: int,
    *,
    eps: float,
    k_rope: torch.Tensor | None = None,
    fit_queries: torch.Tensor | None = None,
    mode: str = "key_value",
) -> list[torch.Tensor]:
    """Recursively split a span into key/value tangent fibers."""

    local_indices = torch.arange(k_content.shape[0], device=k_content.device)
    clusters = [local_indices]
    while len(clusters) < n_fibers:
        split_idx = _widest_cluster_index(
            k_content,
            v,
            clusters,
            eps=eps,
            k_rope=k_rope,
            fit_queries=fit_queries,
            mode=mode,
        )
        if split_idx is None:
            break
        left, right = _split_cluster(
            k_content,
            v,
            clusters[split_idx],
            eps=eps,
            k_rope=k_rope,
            fit_queries=fit_queries,
            mode=mode,
        )
        if left.numel() == 0 or right.numel() == 0:
            break
        clusters[split_idx : split_idx + 1] = [left, right]
    return sorted(clusters, key=lambda item: int(item.min().item()))


def _widest_cluster_index(
    k_content: torch.Tensor,
    v: torch.Tensor,
    clusters: list[torch.Tensor],
    *,
    eps: float,
    k_rope: torch.Tensor | None = None,
    fit_queries: torch.Tensor | None = None,
    mode: str = "key_value",
) -> int | None:
    best_idx: int | None = None
    best_score = -1.0
    for idx, cluster in enumerate(clusters):
        if cluster.numel() <= 1:
            continue
        if mode == "query_role" and k_rope is not None and fit_queries is not None and fit_queries.shape[0] > 0:
            features = _fiber_features(
                k_content[cluster],
                v[cluster],
                eps=eps,
                k_rope=k_rope[cluster],
                fit_queries=fit_queries,
                mode=mode,
            )
            score = float(cluster.numel()) * float(features.float().pow(2).mean().item())
        else:
            key_spread, value_residual = span_coherence(k_content[cluster], v[cluster], eps=eps)
            score = float(cluster.numel()) * (key_spread + value_residual)
        if score > best_score:
            best_idx = idx
            best_score = score
    return best_idx


def _split_cluster(
    k_content: torch.Tensor,
    v: torch.Tensor,
    cluster: torch.Tensor,
    *,
    eps: float,
    k_rope: torch.Tensor | None = None,
    fit_queries: torch.Tensor | None = None,
    mode: str = "key_value",
) -> tuple[torch.Tensor, torch.Tensor]:
    features = _fiber_features(
        k_content[cluster],
        v[cluster],
        eps=eps,
        k_rope=k_rope[cluster] if k_rope is not None else None,
        fit_queries=fit_queries,
        mode=mode,
    )
    if features.shape[0] <= 1:
        return cluster[:0], cluster

    try:
        _, _, vh = torch.linalg.svd(features, full_matrices=False)
        direction = vh[0]
        scores = features @ direction
    except RuntimeError:
        scores = features[:, 0]

    order = torch.argsort(scores)
    split = max(1, min(order.numel() - 1, order.numel() // 2))
    left = cluster[order[:split]]
    right = cluster[order[split:]]
    return left.sort().values, right.sort().values


def _fiber_features(
    k_content: torch.Tensor,
    v: torch.Tensor,
    *,
    eps: float,
    k_rope: torch.Tensor | None = None,
    fit_queries: torch.Tensor | None = None,
    mode: str = "key_value",
) -> torch.Tensor:
    """Build sphere/tangent features for the local fiber split.

    ``key_value`` uses bare content-frame key direction and centered value.
    ``query_role`` adds the current query cone: per-token attention logits and
    value contribution features under the supplied fit queries. This is for
    heads whose failure is not static spread, but high-mass query-conditioned
    role collapse.
    """

    key_unit = torch.nn.functional.normalize(k_content.float(), dim=-1, eps=eps)
    vf = v.float()
    value_scale = vf.pow(2).mean().sqrt().clamp_min(eps)
    value_centered = (vf - vf.mean(dim=0, keepdim=True)) / value_scale
    parts = [key_unit, value_centered]
    if mode == "query_role" and k_rope is not None and fit_queries is not None and fit_queries.shape[0] > 0:
        q = fit_queries.float()
        logits = (k_rope.float() @ q.transpose(0, 1)) / math.sqrt(k_rope.shape[-1])
        logits = (logits - logits.mean(dim=0, keepdim=True)) / logits.std(dim=0, keepdim=True).clamp_min(eps)
        weights = torch.softmax((k_rope.float() @ q.transpose(0, 1)) / math.sqrt(k_rope.shape[-1]), dim=0)
        response = (weights[:, :, None] * value_centered[:, None, :]).reshape(k_rope.shape[0], -1)
        response = response - response.mean(dim=0, keepdim=True)
        parts.extend([logits, response])
    features = torch.cat(parts, dim=-1)
    return features - features.mean(dim=0, keepdim=True)


def _chart_row_caps(
    chart_specs: list[tuple[int, int, int]] | None,
    n_tokens: int,
    default_cap: int,
) -> tuple[list[int], list[int], int]:
    """Precompute per-row group-size caps and contiguous-run bounds from a chart map.

    Returns ``(row_cap, run_end, chart_max_group)``:

    * ``row_cap[i]`` -- the merge group-size ceiling for the chart covering row i,
      or ``default_cap`` (== ``cfg.max_group``) where no spec covers i. A chart's
      ``max_group`` of ``0`` records ``row_cap[i] == 0`` (the caller folds those
      rows into anchors so they emit exact).
    * ``run_end[i]`` -- the exclusive end of the maximal contiguous run of rows
      sharing i's chart id. A candidate span ``[i, end)`` may not have
      ``end > run_end[i]``, which is exactly the "no span crosses a chart
      boundary" rule (uncovered rows share chart id ``-1`` so adjacent uncovered
      rows stay in one run and may still merge).
    * ``chart_max_group`` -- ``max(default_cap, all chart max_group)``, so the
      caller's power-of-two size ladder can reach caps wider than ``cfg.max_group``.

    When ``chart_specs`` is falsy this is the inert identity: every cap is
    ``default_cap``, every run reaches ``n_tokens``, and ``chart_max_group`` is
    ``default_cap`` -- so the caller's two extra rejections never fire.
    """

    if not chart_specs:
        return (
            [default_cap] * n_tokens,
            [n_tokens] * n_tokens,
            int(default_cap),
        )

    row_cap = [int(default_cap)] * n_tokens
    chart_id = [-1] * n_tokens
    chart_max_group = int(default_cap)
    for spec_index, spec in enumerate(chart_specs):
        start, end, max_group = int(spec[0]), int(spec[1]), int(spec[2])
        if max_group < 0:
            raise ValueError(f"chart max_group must be >= 0, got {max_group}")
        chart_max_group = max(chart_max_group, max_group)
        start = max(0, start)
        end = min(n_tokens, end)
        for row in range(start, end):
            chart_id[row] = spec_index
            row_cap[row] = max_group

    run_end = [n_tokens] * n_tokens
    i = 0
    while i < n_tokens:
        j = i
        while j < n_tokens and chart_id[j] == chart_id[i]:
            j += 1
        for row in range(i, j):
            run_end[row] = j
        i = j
    return row_cap, run_end, int(chart_max_group)


def _powers_of_two(max_group: int, min_group: int) -> list[int]:
    size = 1
    while size * 2 <= max_group:
        size *= 2
    out = []
    while size >= min_group:
        out.append(size)
        size //= 2
    return out


def _prepare_probe_queries(
    queries: torch.Tensor | None,
    k_rope: torch.Tensor,
    name: str,
) -> torch.Tensor | None:
    if queries is None:
        return None
    if queries.ndim != 2 or queries.shape[-1] != k_rope.shape[-1]:
        raise ValueError(f"{name} must have shape [n_probe, key_dim]")
    return queries.to(device=k_rope.device, dtype=k_rope.dtype)


def _prepare_contrast_directions(
    directions: torch.Tensor | None,
    v: torch.Tensor,
    cfg: GeometricKVConfig,
) -> torch.Tensor | None:
    """Validate and place per-head discriminant directions (VALUE space).

    Returns ``None`` when the contrast-residual path is inert (rank 0 or no
    directions supplied), so that path is never entered and compaction stays
    bit-identical to the default behavior.
    """

    if directions is None or cfg.contrast_residual_rank < 1:
        return None
    if directions.ndim != 2 or directions.shape[-1] != v.shape[-1]:
        raise ValueError("contrast_directions must have shape [n_dirs, value_dim]")
    if directions.shape[0] == 0:
        return None
    return directions.to(device=v.device, dtype=torch.float32)


def _prepare_key_contrast_directions(
    directions: torch.Tensor | None,
    k_rope: torch.Tensor,
    cfg: GeometricKVConfig,
) -> torch.Tensor | None:
    """Validate and place per-head discriminant directions (ROPED KEY space).

    Returns ``None`` when the key-contrast path is inert (mode not "key", no
    directions, or the budget is not a 2-fiber split), so the path is never entered
    and compaction stays bit-identical to the default behavior. Directions must live
    in the roped key space, so their last dim must match ``k_rope``.
    """

    if directions is None or cfg.contrast_fiber_mode != "key":
        return None
    if not (cfg.min_fibers == 2 and cfg.max_fibers == 2):
        return None
    if directions.ndim != 2 or directions.shape[-1] != k_rope.shape[-1]:
        raise ValueError("key contrast_directions must have shape [n_dirs, key_dim]")
    if directions.shape[0] == 0:
        return None
    return directions.to(device=k_rope.device, dtype=torch.float32)


def _query_landmark_anchors(
    k_rope: torch.Tensor,
    fit_queries: torch.Tensor | None,
    *,
    cutoff: int,
    cfg: GeometricKVConfig,
) -> torch.Tensor:
    """Promote active-query retrieval landmarks to exact rows.

    This is the projection-safe variant of dynamic rescue: instead of averaging
    first and asking which block broke, it protects rows that the live query is
    already trying to retrieve. Static grouping still handles the quiet bulk.
    """

    anchors = torch.zeros(k_rope.shape[0], device=k_rope.device, dtype=torch.bool)
    if fit_queries is None or fit_queries.shape[0] == 0 or cutoff <= 0:
        return anchors
    if cfg.query_landmark_topk <= 0 and cfg.query_landmark_topk_per_query <= 0:
        return anchors

    q = fit_queries.float()
    old_k = k_rope[:cutoff].float()
    logits = (q @ old_k.transpose(0, 1)) / math.sqrt(k_rope.shape[-1])

    def mark_topk(scores: torch.Tensor, k: int) -> None:
        if k <= 0 or scores.numel() == 0:
            return
        count = min(int(k), int(scores.numel()))
        _, idx = torch.topk(scores.float(), k=count)
        anchors[idx.to(device=anchors.device)] = True

    if cfg.query_landmark_topk > 0:
        if cfg.query_landmark_score == "logsumexp":
            scores = torch.logsumexp(logits, dim=0)
        else:
            scores = logits.max(dim=0).values
        mark_topk(scores, cfg.query_landmark_topk)

    if cfg.query_landmark_topk_per_query > 0:
        for row in logits:
            mark_topk(row, cfg.query_landmark_topk_per_query)

    return anchors


def _prepare_rope_inv_freq(
    rope_inv_freq: torch.Tensor | None,
    k_rope: torch.Tensor,
    cfg: GeometricKVConfig,
) -> torch.Tensor:
    dim = k_rope.shape[-1]
    if dim % 2 != 0:
        raise ValueError(f"RoPE requires an even dimension, got {dim}")
    if rope_inv_freq is None:
        if cfg.rope_theta is None:
            raise ValueError("rope_inv_freq is required when config.rope_theta is None")
        return rope_frequencies(dim, cfg.rope_theta, device=k_rope.device, dtype=torch.float32)
    if rope_inv_freq.ndim != 1 or rope_inv_freq.numel() != dim // 2:
        raise ValueError(f"rope_inv_freq has {rope_inv_freq.numel()} entries, expected {dim // 2}")
    return rope_inv_freq.to(device=k_rope.device, dtype=torch.float32)
