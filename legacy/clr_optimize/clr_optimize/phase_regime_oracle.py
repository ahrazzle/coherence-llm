"""Oracle ceiling mechanics for phase-regime compiled subnetworks.

This module deliberately stops before classifier training.  It captures
per-token participation proxies, freezes a small library of joint templates
from a build split, and lets a held-out *oracle* choose the cheapest template
for each token.  The model adapter can then apply those masks at attention
write-back and MLP write-back boundaries and measure the true logit damage.

The oracle is not deployable: it sees the token's full baseline activations.
Its only job is to answer the prior question: does a useful template ceiling
exist before we spend effort learning a selector?
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class ComponentSpec:
    """One independently maskable (or signature-only) participation unit."""

    layer: int
    axis: str
    index: int
    cost: float
    intervention_supported: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParticipationCapture:
    """A model-linked token-by-component participation surface."""

    logits: torch.Tensor
    salience: np.ndarray
    specs: list[ComponentSpec]
    groups: dict[str, np.ndarray]
    valid_flat_indices: np.ndarray
    batch_shape: tuple[int, int]
    layer_meta: dict[int, dict[str, int]]
    axes_available: dict[str, bool]
    axes_intervenable: dict[str, bool]
    raw_summary: dict[str, Any]


def _stable_descending(values: np.ndarray) -> np.ndarray:
    return np.argsort(-values, kind="stable")


def normalized_group_salience(
    salience: np.ndarray,
    groups: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Normalize each layer/axis group to unit token-wise squared energy.

    Head write norms and MLP channel write norms have different natural
    scales.  Normalizing within a layer/axis makes the oracle omission proxy
    an equal-weight average over available organs instead of allowing the
    largest tensor to dictate every assignment.
    """

    out = np.asarray(salience, dtype=np.float64).copy()
    if out.ndim != 2:
        raise ValueError("salience must have shape [tokens, components]")
    for idx in groups.values():
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            continue
        energy = np.square(out[:, idx]).sum(axis=1, keepdims=True)
        out[:, idx] /= np.sqrt(np.maximum(energy, 1e-30))
    return out


def energy_support_masks(
    salience: np.ndarray,
    groups: Mapping[str, np.ndarray],
    retain_by_axis: Mapping[str, float],
    specs: Sequence[ComponentSpec],
) -> np.ndarray:
    """Return per-token binary signatures retaining a frozen energy fraction.

    The sort is stable, so equal-salience components break ties by their
    frozen component order.  Signature-only axes (currently generic MoE
    router proxies) remain part of template discovery even when the model
    adapter cannot intervene on them.
    """

    salience = np.asarray(salience, dtype=np.float64)
    active = np.zeros_like(salience, dtype=bool)
    for group_name, idx_raw in groups.items():
        idx = np.asarray(idx_raw, dtype=np.int64)
        if idx.size == 0:
            continue
        axis = specs[int(idx[0])].axis
        retain = float(retain_by_axis.get(axis, 0.99))
        if not (0.0 < retain <= 1.0):
            raise ValueError(f"retain energy for {axis!r} must be in (0, 1]")
        for token in range(salience.shape[0]):
            energy = np.square(salience[token, idx])
            total = float(energy.sum())
            if total <= 0.0:
                continue
            order = _stable_descending(energy)
            cumulative = np.cumsum(energy[order])
            count = int(np.searchsorted(cumulative, retain * total, side="left")) + 1
            active[token, idx[order[:count]]] = True
    return active


def _unique_rows_first_seen(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    packed = np.packbits(np.asarray(rows, dtype=np.uint8), axis=1, bitorder="little")
    seen: dict[bytes, int] = {}
    unique_rows: list[np.ndarray] = []
    first_indices: list[int] = []
    for i, key_arr in enumerate(packed):
        key = key_arr.tobytes()
        if key in seen:
            continue
        seen[key] = len(unique_rows)
        unique_rows.append(rows[i].copy())
        first_indices.append(i)
    if not unique_rows:
        return np.empty((0, rows.shape[1]), dtype=bool), np.empty(0, dtype=np.int64)
    return np.stack(unique_rows).astype(bool), np.asarray(first_indices, dtype=np.int64)


def farthest_first_templates(
    active_build: np.ndarray,
    max_templates: int,
    component_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Choose deterministic medoid signatures by weighted farthest-first.

    The seed is the observed signature nearest the component-wise majority.
    Subsequent medoids maximize distance to the existing library.  Templates
    are always actual build-split signatures; no held-out bit is used.
    """

    active_build = np.asarray(active_build, dtype=bool)
    if active_build.ndim != 2 or active_build.shape[0] == 0:
        raise ValueError("active_build must contain at least one signature")
    if max_templates <= 0:
        raise ValueError("max_templates must be positive")
    unique, first = _unique_rows_first_seen(active_build)
    if component_weights is None:
        weights = np.ones(active_build.shape[1], dtype=np.float64)
    else:
        weights = np.asarray(component_weights, dtype=np.float64)
        if weights.shape != (active_build.shape[1],):
            raise ValueError("component_weights shape mismatch")
    majority = active_build.mean(axis=0) >= 0.5
    seed_dist = np.multiply(unique != majority, weights).sum(axis=1)
    chosen = [int(np.argmin(seed_dist))]
    min_dist = np.multiply(unique != unique[chosen[0]], weights).sum(axis=1)
    while len(chosen) < min(max_templates, unique.shape[0]):
        min_dist[np.asarray(chosen, dtype=np.int64)] = -1.0
        nxt = int(np.argmax(min_dist))
        if min_dist[nxt] <= 0.0:
            break
        chosen.append(nxt)
        d = np.multiply(unique != unique[nxt], weights).sum(axis=1)
        min_dist = np.minimum(min_dist, d)
    build_indices = [int(first[i]) for i in chosen]
    return unique[np.asarray(chosen, dtype=np.int64)], build_indices


def additive_template_costs(
    templates: np.ndarray,
    specs: Sequence[ComponentSpec],
) -> np.ndarray:
    """Compute additive active-work fractions for pure/synthetic fixtures."""

    weights = np.asarray(
        [s.cost if s.intervention_supported else 0.0 for s in specs],
        dtype=np.float64,
    )
    denom = float(weights.sum())
    if denom <= 0.0:
        return np.ones(templates.shape[0], dtype=np.float64)
    return (np.asarray(templates, dtype=np.float64) @ weights) / denom


def llama_template_costs(
    templates: np.ndarray,
    specs: Sequence[ComponentSpec],
    layer_meta: Mapping[int, Mapping[str, int]],
    context_tokens: int,
) -> np.ndarray:
    """Estimate conservative structural decode work for a Llama-like block.

    This is an arithmetic proxy, not measured wall clock.  It credits skipped
    query/output and score/value-mixing work plus skipped SwiGLU channels.
    K/V generation remains dense because a key/value written by the current
    token can be consumed by a future token whose query head is active.  The
    fixed K/V term is still GQA-aware.  Generic MoE signature bits carry zero
    savings until an architecture-specific intervention exists.
    """

    active, full = llama_template_flops(
        templates, specs, layer_meta, context_tokens
    )
    return active / max(full, 1.0)


def llama_template_flops(
    templates: np.ndarray,
    specs: Sequence[ComponentSpec],
    layer_meta: Mapping[int, Mapping[str, int]],
    context_tokens: int,
) -> tuple[np.ndarray, float]:
    """Return active and dense arithmetic work per decode token.

    One multiply-add is counted as two floating-point operations.  This uses
    the same conservative support assumptions as :func:`llama_template_costs`
    and excludes layer norms, residual adds, embeddings, logits, dispatch,
    and kernel overhead.  It is therefore an idealized block-local latency
    ceiling rather than a wall-clock prediction.
    """

    templates = np.asarray(templates, dtype=bool)
    lookup = {(s.layer, s.axis, s.index): i for i, s in enumerate(specs)}
    costs = []
    dense_total: float | None = None
    for template in templates:
        active_work = 0.0
        full_work = 0.0
        for layer, meta in sorted(layer_meta.items()):
            d_model = int(meta["d_model"])
            n_heads = int(meta.get("n_heads", 0))
            n_kv_heads = int(meta.get("n_kv_heads", n_heads))
            head_dim = int(meta.get("head_dim", d_model // max(n_heads, 1)))
            d_ff = int(meta.get("d_ff", 0))
            if n_heads > 0:
                q_indices = [lookup.get((layer, "head", h)) for h in range(n_heads)]
                q_active = np.asarray(
                    [bool(template[i]) if i is not None else True for i in q_indices],
                    dtype=bool,
                )
                per_q = 2 * d_model * head_dim + 2 * context_tokens * head_dim
                per_kv = 2 * d_model * head_dim
                full_work += n_heads * per_q + n_kv_heads * per_kv
                active_work += int(q_active.sum()) * per_q + n_kv_heads * per_kv
            if d_ff > 0:
                mlp_indices = [lookup.get((layer, "mlp", c)) for c in range(d_ff)]
                mlp_active = sum(
                    int(bool(template[i])) if i is not None else 1 for i in mlp_indices
                )
                per_channel = 3 * d_model
                full_work += d_ff * per_channel
                active_work += mlp_active * per_channel
        costs.append(active_work / max(full_work, 1.0))
        if dense_total is None:
            dense_total = float(full_work)
        elif not np.isclose(dense_total, full_work):
            raise AssertionError("dense arithmetic work changed across templates")
    # The expressions above count multiply-accumulates.  Report conventional
    # FLOPs by counting one multiplication plus one addition per MAC.
    full = 2.0 * float(dense_total or 0.0)
    return np.asarray(costs, dtype=np.float64) * full, full


def oracle_assignment_curve(
    salience_eval: np.ndarray,
    templates: np.ndarray,
    template_costs: np.ndarray,
    lambdas: Iterable[float],
) -> list[dict[str, Any]]:
    """Assign held-out tokens with perfect salience knowledge.

    A dense full-work template should normally be included by the caller.
    Omission error is the fraction of normalized squared participation energy
    excluded by a template.  Ties are stable in template order.
    """

    salience_eval = np.asarray(salience_eval, dtype=np.float64)
    templates = np.asarray(templates, dtype=bool)
    template_costs = np.asarray(template_costs, dtype=np.float64)
    if templates.ndim != 2 or templates.shape[1] != salience_eval.shape[1]:
        raise ValueError("template/component shape mismatch")
    if template_costs.shape != (templates.shape[0],):
        raise ValueError("template_costs shape mismatch")
    energy = np.square(salience_eval)
    denom = np.maximum(energy.sum(axis=1, keepdims=True), 1e-30)
    omitted = (energy @ (~templates).T.astype(np.float64)) / denom
    rows: list[dict[str, Any]] = []
    for lam in lambdas:
        lam = float(lam)
        score = omitted + lam * template_costs[None, :]
        assignment = np.argmin(score, axis=1).astype(np.int64)
        tok_error = omitted[np.arange(omitted.shape[0]), assignment]
        tok_cost = template_costs[assignment]
        rows.append(
            {
                "lambda": lam,
                "assignment": assignment,
                "mean_proxy_omission": float(tok_error.mean()),
                "p95_proxy_omission": float(np.quantile(tok_error, 0.95)),
                "max_proxy_omission": float(tok_error.max()),
                "mean_compute_fraction": float(tok_cost.mean()),
                "template_histogram": {
                    str(i): int((assignment == i).sum())
                    for i in range(templates.shape[0])
                    if bool((assignment == i).any())
                },
            }
        )
    return rows


def deduplicate_assignments(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first lambda for each exact oracle assignment pattern."""

    seen: set[bytes] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        assignment = np.asarray(row["assignment"], dtype=np.int64)
        key = assignment.tobytes()
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _find_router(layer: torch.nn.Module) -> torch.nn.Module | None:
    holders = [getattr(layer, "mlp", None), layer]
    for holder in holders:
        if holder is None:
            continue
        for name in ("gate", "router", "router_gate"):
            candidate = getattr(holder, name, None)
            if isinstance(candidate, torch.nn.Module):
                return candidate
    return None


def _router_salience(output: Any) -> torch.Tensor | None:
    tensors: list[torch.Tensor] = []
    if torch.is_tensor(output):
        tensors.append(output)
    elif isinstance(output, (tuple, list)):
        tensors.extend(x for x in output if torch.is_tensor(x))
    for tensor in tensors:
        if tensor.dtype.is_floating_point and tensor.ndim >= 2 and tensor.shape[-1] > 1:
            return torch.softmax(tensor.detach().float(), dim=-1)
    return None


def capture_participation(
    model: torch.nn.Module,
    info: Any,
    model_inputs: Mapping[str, torch.Tensor],
    layer_indices: Sequence[int],
) -> ParticipationCapture:
    """Capture Llama-like head/MLP proxies plus generic MoE router proxies."""

    layers = list(info.layer_list)
    requested = [int(i) for i in layer_indices]
    if not requested or min(requested) < 0 or max(requested) >= len(layers):
        raise ValueError("layer_indices outside model depth")
    captured_o: dict[int, torch.Tensor] = {}
    captured_mlp: dict[int, torch.Tensor] = {}
    captured_router: dict[int, torch.Tensor] = {}
    hooks = []

    def capture_pre(store: dict[int, torch.Tensor], layer: int):
        def hook(_module: torch.nn.Module, args: tuple[Any, ...]):
            store[layer] = args[0].detach().float().cpu()
        return hook

    def capture_router(layer: int):
        def hook(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any):
            proxy = _router_salience(output)
            if proxy is not None:
                captured_router[layer] = proxy.cpu()
        return hook

    for layer_idx in requested:
        layer = layers[layer_idx]
        o_proj = info.get_o_proj(layer)
        if o_proj is not None:
            hooks.append(o_proj.register_forward_pre_hook(capture_pre(captured_o, layer_idx)))
        mlp = getattr(layer, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
        if down_proj is not None:
            hooks.append(down_proj.register_forward_pre_hook(capture_pre(captured_mlp, layer_idx)))
        router = _find_router(layer)
        if router is not None and info.is_moe_layer(layer):
            hooks.append(router.register_forward_hook(capture_router(layer_idx)))
    try:
        with torch.no_grad():
            outputs = model(**model_inputs)
    finally:
        for hook in hooks:
            hook.remove()

    attention_mask = model_inputs.get("attention_mask")
    input_ids = model_inputs["input_ids"]
    batch, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
    if attention_mask is None:
        valid = np.ones(batch * seq, dtype=bool)
    else:
        valid = attention_mask.detach().cpu().numpy().reshape(-1).astype(bool)
    valid_indices = np.flatnonzero(valid)

    columns: list[np.ndarray] = []
    specs: list[ComponentSpec] = []
    groups: dict[str, np.ndarray] = {}
    layer_meta: dict[int, dict[str, int]] = {}
    raw_summary: dict[str, Any] = {"groups": {}}
    cursor = 0

    for layer_idx in requested:
        layer = layers[layer_idx]
        d_model = int(info.d_model)
        meta = {
            "d_model": d_model,
            "n_heads": 0,
            "n_kv_heads": 0,
            "head_dim": 0,
            "d_ff": 0,
        }
        if layer_idx in captured_o:
            x = captured_o[layer_idx]
            o_proj = info.get_o_proj(layer)
            weight = o_proj.weight.detach().float().cpu()
            n_heads = int(info.get_num_heads(layer))
            total_dim = int(x.shape[-1])
            if n_heads > 0 and total_dim % n_heads == 0 and weight.shape[1] == total_dim:
                head_dim = total_dim // n_heads
                vals = []
                for head in range(n_heads):
                    lo, hi = head * head_dim, (head + 1) * head_dim
                    write = x[..., lo:hi] @ weight[:, lo:hi].T
                    vals.append(write.norm(dim=-1).reshape(-1).numpy()[valid_indices])
                    specs.append(ComponentSpec(layer_idx, "head", head, 1.0, True))
                block = np.stack(vals, axis=1)
                columns.append(block)
                idx = np.arange(cursor, cursor + n_heads, dtype=np.int64)
                groups[f"L{layer_idx}:head"] = idx
                cursor += n_heads
                meta.update(
                    n_heads=n_heads,
                    n_kv_heads=int(info.get_num_kv_heads(layer)),
                    head_dim=head_dim,
                )
                raw_summary["groups"][f"L{layer_idx}:head"] = {
                    "n_components": n_heads,
                    "mean_nonzero": float((block > 0).mean()),
                }
        if layer_idx in captured_mlp:
            h = captured_mlp[layer_idx]
            mlp = getattr(layer, "mlp", None)
            down = getattr(mlp, "down_proj", None)
            if down is not None and down.weight.shape[1] == h.shape[-1]:
                col_norm = down.weight.detach().float().cpu().norm(dim=0)
                block_t = h.abs() * col_norm
                block = block_t.reshape(-1, block_t.shape[-1]).numpy()[valid_indices]
                d_ff = int(block.shape[1])
                columns.append(block)
                for channel in range(d_ff):
                    specs.append(ComponentSpec(layer_idx, "mlp", channel, 1.0, True))
                idx = np.arange(cursor, cursor + d_ff, dtype=np.int64)
                groups[f"L{layer_idx}:mlp"] = idx
                cursor += d_ff
                meta["d_ff"] = d_ff
                raw_summary["groups"][f"L{layer_idx}:mlp"] = {
                    "n_components": d_ff,
                    "mean_exact_zero": float((block == 0).mean()),
                }
        if layer_idx in captured_router:
            p = captured_router[layer_idx]
            block = p.reshape(-1, p.shape[-1]).numpy()[valid_indices]
            n_experts = int(block.shape[1])
            columns.append(block)
            for expert in range(n_experts):
                specs.append(ComponentSpec(layer_idx, "moe", expert, 0.0, False))
            idx = np.arange(cursor, cursor + n_experts, dtype=np.int64)
            groups[f"L{layer_idx}:moe"] = idx
            cursor += n_experts
            raw_summary["groups"][f"L{layer_idx}:moe"] = {
                "n_components": n_experts,
                "note": "signature proxy only; generic intervention unavailable",
            }
        layer_meta[layer_idx] = meta

    if not columns:
        raise RuntimeError("no supported head, MLP, or MoE participation surface was captured")
    salience = np.concatenate(columns, axis=1).astype(np.float64, copy=False)
    if salience.shape[1] != len(specs):
        raise AssertionError("component metadata drifted from captured columns")
    salience = normalized_group_salience(salience, groups)
    axes_available = {axis: any(s.axis == axis for s in specs) for axis in ("head", "mlp", "moe")}
    axes_intervenable = {
        axis: any(s.axis == axis and s.intervention_supported for s in specs)
        for axis in ("head", "mlp", "moe")
    }
    return ParticipationCapture(
        logits=outputs.logits.detach().float().cpu(),
        salience=salience,
        specs=specs,
        groups=groups,
        valid_flat_indices=valid_indices,
        batch_shape=(batch, seq),
        layer_meta=layer_meta,
        axes_available=axes_available,
        axes_intervenable=axes_intervenable,
        raw_summary=raw_summary,
    )


def apply_template_assignments(
    model: torch.nn.Module,
    info: Any,
    model_inputs: Mapping[str, torch.Tensor],
    capture: ParticipationCapture,
    templates: np.ndarray,
    assignment: np.ndarray,
) -> torch.Tensor:
    """Run a counterfactual forward with oracle head/MLP write masks."""

    templates = np.asarray(templates, dtype=bool)
    assignment = np.asarray(assignment, dtype=np.int64)
    if assignment.shape != (capture.valid_flat_indices.size,):
        raise ValueError("assignment must contain one template id per valid token")
    if templates.shape[1] != len(capture.specs):
        raise ValueError("template/component shape mismatch")
    batch, seq = capture.batch_shape
    full_active = np.ones((batch * seq, len(capture.specs)), dtype=bool)
    full_active[capture.valid_flat_indices] = templates[assignment]
    full_active = full_active.reshape(batch, seq, -1)
    hooks = []
    layers = list(info.layer_list)
    lookup = {(s.layer, s.axis, s.index): i for i, s in enumerate(capture.specs)}

    def mask_heads(layer_idx: int, n_heads: int):
        indices = [lookup[(layer_idx, "head", h)] for h in range(n_heads)]
        mask_np = full_active[:, :, indices]

        def hook(_module: torch.nn.Module, args: tuple[Any, ...]):
            x = args[0]
            if x.ndim != 3 or x.shape[0] != batch or x.shape[1] != seq:
                raise RuntimeError("attention write shape changed between capture and intervention")
            if x.shape[-1] % n_heads != 0:
                raise RuntimeError("attention write width not divisible by frozen head count")
            head_dim = x.shape[-1] // n_heads
            mask = torch.from_numpy(mask_np).to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            masked = (x.reshape(batch, seq, n_heads, head_dim) * mask).reshape_as(x)
            return (masked,) + tuple(args[1:])

        return hook

    def mask_mlp(layer_idx: int, d_ff: int):
        indices = [lookup[(layer_idx, "mlp", c)] for c in range(d_ff)]
        mask_np = full_active[:, :, indices]

        def hook(_module: torch.nn.Module, args: tuple[Any, ...]):
            x = args[0]
            if x.shape[:2] != (batch, seq) or x.shape[-1] != d_ff:
                raise RuntimeError("MLP write shape changed between capture and intervention")
            mask = torch.from_numpy(mask_np).to(device=x.device, dtype=x.dtype)
            return (x * mask,) + tuple(args[1:])

        return hook

    for layer_idx, meta in capture.layer_meta.items():
        layer = layers[layer_idx]
        if meta.get("n_heads", 0) > 0:
            o_proj = info.get_o_proj(layer)
            hooks.append(o_proj.register_forward_pre_hook(mask_heads(layer_idx, int(meta["n_heads"]))))
        if meta.get("d_ff", 0) > 0:
            down = layer.mlp.down_proj
            hooks.append(down.register_forward_pre_hook(mask_mlp(layer_idx, int(meta["d_ff"]))))
    try:
        with torch.no_grad():
            outputs = model(**model_inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return outputs.logits.detach().float().cpu()


def language_model_metrics(
    baseline_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> dict[str, float]:
    """Teacher-forced NLL/KL metrics on non-padding next-token positions."""

    base = baseline_logits[:, :-1].float()
    cand = candidate_logits[:, :-1].float()
    labels = input_ids.detach().cpu()[:, 1:]
    if attention_mask is None:
        valid = torch.ones_like(labels, dtype=torch.bool)
    else:
        valid = attention_mask.detach().cpu()[:, 1:].bool()
    base_flat = base[valid]
    cand_flat = cand[valid]
    labels_flat = labels[valid]
    if labels_flat.numel() == 0:
        raise ValueError("no valid next-token positions")
    base_logp = torch.log_softmax(base_flat, dim=-1)
    cand_logp = torch.log_softmax(cand_flat, dim=-1)
    base_prob = base_logp.exp()
    token_kl = (base_prob * (base_logp - cand_logp)).sum(dim=-1)
    base_nll = -base_logp.gather(1, labels_flat[:, None]).squeeze(1)
    cand_nll = -cand_logp.gather(1, labels_flat[:, None]).squeeze(1)
    delta_nll = cand_nll - base_nll
    agree = (base_flat.argmax(dim=-1) == cand_flat.argmax(dim=-1)).float()
    tail_count = max(int(np.ceil(0.05 * delta_nll.numel())), 1)
    worst_delta = torch.topk(delta_nll, tail_count, largest=True).values
    return {
        "n_tokens": int(labels_flat.numel()),
        "baseline_nll": float(base_nll.mean()),
        "candidate_nll": float(cand_nll.mean()),
        "delta_nll": float(delta_nll.mean()),
        "p95_token_delta_nll": float(torch.quantile(delta_nll, 0.95)),
        "p99_token_delta_nll": float(torch.quantile(delta_nll, 0.99)),
        "max_token_delta_nll": float(delta_nll.max()),
        "worst_5pct_mean_delta_nll": float(worst_delta.mean()),
        "positive_delta_nll_fraction": float((delta_nll > 0.0).float().mean()),
        "mean_kl": float(token_kl.mean()),
        "p95_kl": float(torch.quantile(token_kl, 0.95)),
        "p99_kl": float(torch.quantile(token_kl, 0.99)),
        "max_kl": float(token_kl.max()),
        "top1_agreement": float(agree.mean()),
    }
