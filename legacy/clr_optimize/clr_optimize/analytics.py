"""CLR Analytics Suite -- comprehensive reporting and visualization for anatomy scans.

Produces terminal reports, matplotlib figures, and JSON exports from an
AnatomyResult + ModelInfo pair.  All visualizations use the Agg backend
so they work headlessly.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from clr_optimize.anatomy import AnatomyResult
from clr_optimize.model_info import ModelInfo


# ── Zone classification ──────────────────────────────────────────────

ZONE_COLORS = {
    "BOUNDARY": "#999999",
    "COMPRESSION": "#4a90d9",
    "TRANSITION": "#f5a623",
    "EXPANSION": "#d94a4a",
}

ZONE_ORDER = ["BOUNDARY", "COMPRESSION", "TRANSITION", "EXPANSION"]


def _classify_zone(layer_idx: int, elig: float, n_layers: int) -> str:
    n_boundary_last = max(1, math.ceil(n_layers / 12))
    if layer_idx < 2 or layer_idx >= n_layers - n_boundary_last:
        return "BOUNDARY"
    ae = abs(elig)
    if ae < 0.05:
        return "COMPRESSION"
    elif ae < 0.20:
        return "TRANSITION"
    else:
        return "EXPANSION"


def _allocate_kv_bits_for_report(
    info: ModelInfo, anatomy: AnatomyResult
) -> tuple[dict[int, int], dict[int, int]]:
    """Mirror the allocation logic from kv.py for reporting."""
    n_layers = info.n_layers
    n_boundary_last = max(1, math.ceil(n_layers / 12))
    layer_k: dict[int, int] = {}
    layer_v: dict[int, int] = {}
    for l in range(n_layers):
        is_boundary = l < 2 or l >= n_layers - n_boundary_last
        if is_boundary:
            layer_k[l] = 4
            layer_v[l] = 4
        elif anatomy.profile:
            ae = abs(anatomy.profile[l]["elig"])
            if ae > 0.20:
                layer_k[l] = 4; layer_v[l] = 3
            elif ae > 0.05:
                layer_k[l] = 3; layer_v[l] = 3
            else:
                layer_k[l] = 3; layer_v[l] = 2
        else:
            layer_k[l] = 4; layer_v[l] = 4
    return layer_k, layer_v


# ── KV memory estimation ────────────────────────────────────────────

def _kv_memory_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    ctx_len: int,
    bits_per_element: float,
) -> float:
    """Bytes for KV cache at given context length and bit width."""
    # 2 for K+V tensors
    return 2 * n_layers * n_kv_heads * head_dim * ctx_len * bits_per_element / 8


# ── Text report ─────────────────────────────────────────────────────

def anatomy_report(anatomy: AnatomyResult, info: ModelInfo) -> str:
    """Return a rich text report suitable for terminal printing."""
    lines: list[str] = []
    w = 78
    n_layers = info.n_layers
    n_heads = info.n_heads
    total_heads = n_layers * n_heads

    # ── Model summary ──
    lines.append("=" * w)
    lines.append("CLR ANATOMY REPORT")
    lines.append("=" * w)
    try:
        n_params = sum(p.numel() for p in info.model.parameters()) / 1e6
        param_str = f"{n_params:.1f}M"
    except (AttributeError, TypeError):
        param_str = "N/A"
    lines.append(f"  Architecture : {info.arch}")
    lines.append(f"  Parameters   : {param_str}")
    lines.append(f"  d_model      : {info.d_model}")
    lines.append(f"  n_layers     : {n_layers}")
    lines.append(f"  n_heads      : {n_heads}  (kv_heads={info.n_kv_heads})")
    lines.append(f"  head_dim     : {info.head_dim}")
    lines.append(f"  d_ff         : {info.d_ff}")
    lines.append(f"  tau (BKT)    : {info.tau:.6f}")
    lines.append(f"  GQA          : {'yes' if info.is_gqa else 'no'}")
    lines.append(f"  Scan time    : {anatomy.scan_time:.1f}s")
    lines.append("")

    # ── KV bit allocation ──
    layer_k, layer_v = _allocate_kv_bits_for_report(info, anatomy)

    # ── Per-layer profile table ──
    lines.append("-" * w)
    hdr = (
        f"{'L':>3}  {'elig':>8} {'rate':>7} {'I_rsn':>7} "
        f"{'zone':>12} {'dead':>4} {'d_frc':>5} {'Kb':>3} {'Vb':>3}"
    )
    lines.append(hdr)
    lines.append("-" * w)

    zone_counts: dict[str, int] = Counter()
    dead_per_layer: list[int] = []

    for p in anatomy.profile:
        l = p["layer"]
        zone = _classify_zone(l, p["elig"], n_layers)
        zone_counts[zone] += 1
        dead_per_layer.append(p["n_dead"])
        kb = layer_k[l]
        vb = layer_v[l]
        lines.append(
            f"  {l:3d}  {p['elig']:+8.5f} {p['rate']:7.5f} {p['I_reason']:7.5f} "
            f"{zone:>12} {p['n_dead']:4d} {p['dead_frac']:5.0%} {kb:3d} {vb:3d}"
        )

    lines.append("-" * w)
    lines.append("")

    # ── Zone summary ──
    lines.append("ZONE CLASSIFICATION")
    for z in ZONE_ORDER:
        c = zone_counts.get(z, 0)
        pct = c / n_layers * 100 if n_layers else 0
        lines.append(f"  {z:<14} {c:3d} layers ({pct:5.1f}%)")
    lines.append("")

    # ── Head death summary ──
    total_dead = len(anatomy.dead_heads)
    lines.append("HEAD DEATH SUMMARY")
    lines.append(f"  Total dead   : {total_dead}/{total_heads} ({total_dead/max(total_heads,1)*100:.1f}%)")
    for tier_name in ("ultra_safe", "conservative", "aggressive"):
        th = anatomy.tiers.get(tier_name, [])
        lines.append(f"  {tier_name:<14}: {len(th)} prunable ({len(th)/max(total_heads,1)*100:.1f}%)")
    if dead_per_layer:
        max_dead_l = int(np.argmax(dead_per_layer))
        min_dead_l = int(np.argmin(dead_per_layer))
        lines.append(f"  Most dead    : layer {max_dead_l} ({dead_per_layer[max_dead_l]} heads)")
        lines.append(f"  Least dead   : layer {min_dead_l} ({dead_per_layer[min_dead_l]} heads)")
    lines.append("")

    # ── KV allocation summary ──
    avg_k = sum(layer_k.values()) / n_layers if n_layers else 0
    avg_v = sum(layer_v.values()) / n_layers if n_layers else 0
    k_hist = Counter(layer_k.values())
    v_hist = Counter(layer_v.values())
    lines.append("KV ALLOCATION SUMMARY")
    lines.append(f"  Average K bits: {avg_k:.2f}")
    lines.append(f"  Average V bits: {avg_v:.2f}")
    lines.append(f"  K bit dist    : {dict(sorted(k_hist.items()))}")
    lines.append(f"  V bit dist    : {dict(sorted(v_hist.items()))}")
    lines.append("")

    # ── Memory savings ──
    lines.append("ESTIMATED KV MEMORY SAVINGS")
    ctx_lengths = [8_192, 32_768, 131_072, 524_288, 1_048_576]
    ctx_labels = ["8K", "32K", "128K", "512K", "1M"]
    fp16_bits = 16.0
    clr_avg_bits = (avg_k + avg_v) / 2

    lines.append(f"  {'Context':<8} {'FP16':>10} {'CLR':>10} {'Saving':>8}")
    lines.append(f"  {'-'*40}")
    for ctx, label in zip(ctx_lengths, ctx_labels):
        fp16_bytes = _kv_memory_bytes(n_layers, info.n_kv_heads, info.head_dim, ctx, fp16_bits)
        clr_bytes = _kv_memory_bytes(n_layers, info.n_kv_heads, info.head_dim, ctx, clr_avg_bits)
        saving = (1 - clr_bytes / fp16_bytes) * 100 if fp16_bytes > 0 else 0
        lines.append(
            f"  {label:<8} {fp16_bytes/1e9:>9.2f}G {clr_bytes/1e9:>9.2f}G {saving:>7.1f}%"
        )
    lines.append("")
    lines.append("=" * w)

    return "\n".join(lines)


# ── Plotting helpers ────────────────────────────────────────────────

_STYLE = "seaborn-v0_8-whitegrid"


def _apply_style():
    try:
        plt.style.use(_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8" if "seaborn-v0_8" in plt.style.available else "ggplot")


def _save(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Main plot suite ─────────────────────────────────────────────────

def plot_anatomy(
    anatomy: AnatomyResult,
    info: ModelInfo,
    output_dir: str,
) -> list[str]:
    """Generate all standard CLR anatomy figures. Returns list of saved paths."""
    _apply_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    n_layers = info.n_layers
    layers_idx = [p["layer"] for p in anatomy.profile]
    eligs = [p["elig"] for p in anatomy.profile]
    rates = [p["rate"] for p in anatomy.profile]
    zones = [_classify_zone(p["layer"], p["elig"], n_layers) for p in anatomy.profile]
    colors = [ZONE_COLORS[z] for z in zones]

    model_label = getattr(getattr(info, "config", None), "_name_or_path", "model") or "model"
    if isinstance(model_label, str) and "/" in model_label:
        model_label = model_label.split("/")[-1]

    # ── Figure 1: Eligibility Profile ──
    fig, ax1 = plt.subplots(figsize=(12, 5), layout="constrained")
    ax1.bar(layers_idx, eligs, color=colors, edgecolor="none", width=0.8)
    ax1.axhline(info.tau, ls="--", color="black", alpha=0.5, label=f"tau={info.tau:.4f}")
    ax1.axhline(-info.tau, ls="--", color="black", alpha=0.5)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Eligibility (cosine)")
    ax1.set_title(f"CLR Eligibility Profile: {model_label}")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.scatter(layers_idx, rates, color="black", s=12, alpha=0.6, zorder=5, label="rate")
    ax2.set_ylabel("Rate (||delta||/||residual||)")
    ax2.legend(loc="upper right")

    p = str(out / "elig_profile.png")
    _save(fig, p)
    saved.append(p)

    # ── Figure 2: Head Death Heatmap ──
    saved.append(_plot_head_heatmap(anatomy, info, output_dir))

    # ── Figure 3: Zone Classification ──
    fig, ax = plt.subplots(figsize=(12, 3), layout="constrained")
    for i, z in enumerate(zones):
        ax.barh(0, 1, left=i, color=ZONE_COLORS[z], edgecolor="none")
    ax.set_xlim(0, n_layers)
    ax.set_yticks([])
    ax.set_xlabel("Layer")
    ax.set_title(f"Zone Map: {model_label}")
    # Legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=ZONE_COLORS[z], label=z) for z in ZONE_ORDER]
    ax.legend(handles=handles, loc="upper right", ncol=4, fontsize=8)
    p = str(out / "zone_map.png")
    _save(fig, p)
    saved.append(p)

    # ── Figure 4: KV Bit Allocation ──
    layer_k, layer_v = _allocate_kv_bits_for_report(info, anatomy)
    k_bits = [layer_k[l] for l in range(n_layers)]
    v_bits = [layer_v[l] for l in range(n_layers)]

    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    # Zone shading
    for i, z in enumerate(zones):
        ax.axvspan(i - 0.5, i + 0.5, alpha=0.10, color=ZONE_COLORS[z])
    ax.plot(layers_idx, k_bits, "o-", markersize=4, label="K bits", color="#2c7bb6")
    ax.plot(layers_idx, v_bits, "s-", markersize=4, label="V bits", color="#d7191c")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Bits")
    ax.set_title(f"KV Bit Allocation: {model_label}")
    ax.set_yticks([2, 3, 4])
    ax.set_ylim(1.5, 4.5)
    ax.legend()
    p = str(out / "kv_bit_allocation.png")
    _save(fig, p)
    saved.append(p)

    # ── Figure 5: Compression Savings ──
    ctx_lengths = [8_192, 32_768, 131_072, 524_288, 1_048_576]
    ctx_labels = ["8K", "32K", "128K", "512K", "1M"]
    avg_clr_bits = (sum(k_bits) + sum(v_bits)) / (2 * n_layers)

    fp16_gb = [
        _kv_memory_bytes(n_layers, info.n_kv_heads, info.head_dim, c, 16.0) / 1e9
        for c in ctx_lengths
    ]
    clr_gb = [
        _kv_memory_bytes(n_layers, info.n_kv_heads, info.head_dim, c, avg_clr_bits) / 1e9
        for c in ctx_lengths
    ]

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    x = np.arange(len(ctx_labels))
    bw = 0.35
    bars1 = ax.bar(x - bw / 2, fp16_gb, bw, label="FP16 baseline", color="#abd9e9")
    bars2 = ax.bar(x + bw / 2, clr_gb, bw, label="CLR compressed", color="#2c7bb6")
    for i, (f16, clr) in enumerate(zip(fp16_gb, clr_gb)):
        saving = (1 - clr / f16) * 100 if f16 > 0 else 0
        ax.annotate(
            f"-{saving:.0f}%\n{clr:.2f}G",
            (x[i] + bw / 2, clr),
            ha="center", va="bottom", fontsize=7,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ctx_labels)
    ax.set_ylabel("KV Memory (GB)")
    ax.set_title(f"KV Memory Savings: {model_label}")
    ax.legend()
    p = str(out / "savings_projection.png")
    _save(fig, p)
    saved.append(p)

    # ── Figure 6: Dead Head Distribution ──
    dead_counts = [p["n_dead"] for p in anatomy.profile]

    # Determine tier membership per layer
    tier_layers: dict[str, set[int]] = {}
    for tier_name in ("ultra_safe", "conservative", "aggressive"):
        tier_layers[tier_name] = set(l for l, _h in anatomy.tiers.get(tier_name, []))

    tier_color = {
        "ultra_safe": "#2ca02c",
        "conservative": "#f5a623",
        "aggressive": "#d94a4a",
    }

    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    bar_colors = []
    for l in range(n_layers):
        if l in tier_layers.get("ultra_safe", set()):
            bar_colors.append(tier_color["ultra_safe"])
        elif l in tier_layers.get("conservative", set()):
            bar_colors.append(tier_color["conservative"])
        elif l in tier_layers.get("aggressive", set()):
            bar_colors.append(tier_color["aggressive"])
        else:
            bar_colors.append("#cccccc")

    ax.bar(range(n_layers), dead_counts, color=bar_colors, edgecolor="none")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Dead Heads")
    ax.set_title(f"Dead Head Distribution: {model_label}")
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=tier_color["ultra_safe"], label="ultra_safe"),
        Patch(facecolor=tier_color["conservative"], label="conservative"),
        Patch(facecolor=tier_color["aggressive"], label="aggressive"),
        Patch(facecolor="#cccccc", label="protected"),
    ]
    ax.legend(handles=handles, fontsize=8)
    p = str(out / "dead_head_distribution.png")
    _save(fig, p)
    saved.append(p)

    return saved


# ── Head eligibility matrix ─────────────────────────────────────────

def _plot_head_heatmap(
    anatomy: AnatomyResult, info: ModelInfo, output_dir: str
) -> str:
    """Build head-level heatmap from dead_heads data."""
    n_layers = info.n_layers
    n_heads = info.n_heads
    tau = info.tau

    # Build matrix: default to NaN (no data)
    matrix = np.full((n_layers, n_heads), np.nan)

    # Mark dead heads with their elig values
    dead_set: set[tuple[int, int]] = set()
    for dh in anatomy.dead_heads:
        l, h = dh["layer"], dh["head"]
        if l < n_layers and h < n_heads:
            matrix[l, h] = abs(dh["elig"])
            dead_set.add((l, h))

    # Fill living heads: use layer elig as proxy (we don't have per-head elig for living heads)
    for p in anatomy.profile:
        l = p["layer"]
        ae = abs(p["elig"])
        for h in range(n_heads):
            if (l, h) not in dead_set:
                matrix[l, h] = ae  # layer-level proxy

    model_label = getattr(getattr(info, "config", None), "_name_or_path", "model") or "model"
    if isinstance(model_label, str) and "/" in model_label:
        model_label = model_label.split("/")[-1]

    fig, ax = plt.subplots(
        figsize=(max(6, n_heads * 0.3), max(4, n_layers * 0.15)),
        layout="constrained",
    )

    # Custom colormap: red for dead (<tau), blue-green for living
    cmap = plt.cm.RdYlGn.copy()
    im = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=max(0.3, np.nanmax(matrix)),
        interpolation="nearest",
    )
    # Overlay red squares for dead heads
    for l, h in dead_set:
        ax.add_patch(plt.Rectangle(
            (h - 0.5, l - 0.5), 1, 1,
            fill=False, edgecolor="red", linewidth=0.5,
        ))

    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_title(f"Head Coherence Map: {model_label} (red border = dead, |elig| < tau)")
    fig.colorbar(im, ax=ax, label="|elig|")

    path = str(Path(output_dir) / "head_death_heatmap.png")
    _save(fig, path)
    return path


def plot_head_elig_matrix(
    anatomy: AnatomyResult, info: ModelInfo, output_dir: str
) -> str:
    """Plot per-head eligibility matrix if data is available.

    Returns the saved file path, or an informational message if
    per-head data is insufficient.
    """
    if not anatomy.dead_heads and not anatomy.profile:
        return "Per-head eligibility data not available."

    return _plot_head_heatmap(anatomy, info, output_dir)


# ── JSON export ─────────────────────────────────────────────────────

def export_anatomy_json(
    anatomy: AnatomyResult,
    info: ModelInfo,
    output_path: str,
) -> str:
    """Export full anatomy data as a clean JSON file. Returns the path."""
    n_layers = info.n_layers
    n_heads = info.n_heads
    total_heads = n_layers * n_heads

    layer_k, layer_v = _allocate_kv_bits_for_report(info, anatomy)

    per_layer = []
    zone_counts: dict[str, int] = Counter()
    for p in anatomy.profile:
        l = p["layer"]
        zone = _classify_zone(l, p["elig"], n_layers)
        zone_counts[zone] += 1
        per_layer.append({
            **p,
            "zone": zone,
            "k_bits": layer_k[l],
            "v_bits": layer_v[l],
        })

    total_dead = len(anatomy.dead_heads)
    avg_elig = float(np.mean([abs(p["elig"]) for p in anatomy.profile])) if anatomy.profile else 0

    tiers_export = {}
    for tier_name in ("ultra_safe", "conservative", "aggressive"):
        heads = anatomy.tiers.get(tier_name, [])
        tiers_export[tier_name] = {
            "count": len(heads),
            "layers": sorted(set(l for l, _h in heads)),
            "heads": [{"layer": l, "head": h} for l, h in heads],
        }

    data = {
        "model_info": {
            "arch": info.arch,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": info.n_kv_heads,
            "head_dim": info.head_dim,
            "d_model": info.d_model,
            "d_ff": info.d_ff,
            "tau": info.tau,
            "is_gqa": info.is_gqa,
        },
        "per_layer": per_layer,
        "dead_heads": [
            {"layer": dh["layer"], "head": dh["head"], "elig": dh["elig"]}
            for dh in anatomy.dead_heads
        ],
        "tiers": tiers_export,
        "summary": {
            "total_dead": total_dead,
            "total_heads": total_heads,
            "dead_pct": round(total_dead / max(total_heads, 1) * 100, 2),
            "avg_elig": round(avg_elig, 6),
            "zone_counts": dict(zone_counts),
            "kv_avg_k_bits": round(sum(layer_k.values()) / max(n_layers, 1), 2),
            "kv_avg_v_bits": round(sum(layer_v.values()) / max(n_layers, 1), 2),
            "scan_time": anatomy.scan_time,
        },
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(data, indent=2))
    return output_path
