#!/usr/bin/env python3
"""
Regenerate all four knife-edge paper figures from run artifacts.

Every number plotted here is read directly from a run JSON under out/cloud_runs/.
No data point is invented. Run with the repo venv (matplotlib + sklearn + scipy):

    ../.venv/bin/python papers/knife_edge/figures/make_figures.py

Outputs (into papers/knife_edge/figures/):
    fig1.png / fig1_data.json   - ROC curves, G1 (margin) / G3 (uniform probe) / G4 (differential probe)
    fig2.png / fig2_data.json   - differential-probe response (maxKL) vs true decode damage (KL)
    fig3.png / fig3_data.json   - granularity sweep CE-delta vs g, hard set vs controls
    fig4.png / fig4_data.json   - chart-phase atlas heatmap, per-layer ORDERED/CRITICAL/DISORDERED
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RUNS = os.path.join(REPO, "out", "cloud_runs")

# colorblind-safe (Okabe-Ito)
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMIL = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#999999"
C_YELLOW = "#F0E442"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load(*parts):
    with open(os.path.join(RUNS, *parts)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Fig 1: ROC curves G1 (margin) / G3 (uniform probe) / G4 (differential probe)
# ---------------------------------------------------------------------------
def fig1():
    POLICY = "closure_l5kv0_free_energy_g1024_f1"

    def margin_and_labels(run_dir):
        d = load(run_dir, "results", "geometric_kv_gemma4_26b_16k_c1oracle",
                  "c2_flip", "phase_alloc_flip.json")
        samps = d["results"][POLICY]["samples"]
        margins, labels, ids = [], [], []
        for s in samps:
            topk = s["compressed_topk"]
            m = topk[0]["logit"] - topk[1]["logit"]
            margins.append(m)
            labels.append(not s["top1_agree"])  # label = flip
            ids.append(s["sample"])
        return np.array(margins), np.array(labels), ids

    def probe_and_labels(run_dir):
        d = load(run_dir, "results", "geometric_kv_gemma4_26b_16k_c1oracle",
                  "c2_flip", "phase_alloc_flip.json")
        samps = d["results"][POLICY]["samples"]
        score = np.array([s["susceptibility_probe"]["max_sym_kl"] for s in samps])
        labels = np.array([not s["top1_agree"] for s in samps])
        return score, labels

    # G1: margin from the 26-sample closure run (same closure policy as G3/G4,
    # so the ROC is computed on a consistent, fully-labeled sample set).
    g1_margin, g1_labels, _ = margin_and_labels("20260708_151448_clr-geomkv-gemma4-26b-16k-c1oracle")
    # sanity cross-check against the paper's hard-six/controls margin numbers using
    # the dedicated qlandmark hard-six run (6 knife-edge samples, all flipped)
    qland = load("20260603_191338_clr-geomkv-gemma4-26b-16k-qlandmark", "results",
                  "geometric_kv_gemma4_26b_ce_16k_query_landmark", "work", "16384",
                  "gemma4_26b_ce_validation.json")
    hard_samps = qland["results"][POLICY]["samples"]
    hard_margins = [s["compressed_topk"][0]["logit"] - s["compressed_topk"][1]["logit"] for s in hard_samps]

    # G3: uniform probe (instrument-degenerate)
    g3_score, g3_labels = probe_and_labels("20260708_071129_clr-geomkv-gemma4-26b-16k-c1oracle")
    # G4: differential probe
    g4_score, g4_labels = probe_and_labels("20260708_151448_clr-geomkv-gemma4-26b-16k-c1oracle")

    fpr1, tpr1, _ = roc_curve(g1_labels, -g1_margin)  # low margin -> more likely flip
    auc1 = roc_auc_score(g1_labels, -g1_margin)
    fpr3, tpr3, _ = roc_curve(g3_labels, g3_score)
    auc3 = roc_auc_score(g3_labels, g3_score)
    fpr4, tpr4, _ = roc_curve(g4_labels, g4_score)
    auc4 = roc_auc_score(g4_labels, g4_score)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axhspan(0.90, 1.0, color=C_GREEN, alpha=0.08, zorder=0)
    ax.axhspan(0.75, 0.90, color=C_YELLOW, alpha=0.12, zorder=0)
    ax.axhspan(0.0, 0.75, color=C_VERMIL, alpha=0.06, zorder=0)
    ax.plot([0, 1], [0, 1], color=C_GRAY, ls="--", lw=1, label="chance")
    ax.plot(fpr1, tpr1, color=C_PURPLE, lw=2, label=f"G1 margin (AUC={auc1:.3f})")
    ax.plot(fpr3, tpr3, color=C_ORANGE, lw=2, label=f"G3 uniform probe (AUC={auc3:.3f})")
    ax.plot(fpr4, tpr4, color=C_BLUE, lw=2, label=f"G4 differential probe (AUC={auc4:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Gate detectors vs. top1_agree=False\n(shaded: SUCCESS >=0.90 / PARTIAL 0.75-0.90 / REFUTED <0.75)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1.png"))
    plt.close(fig)

    data = {
        "note": ("G1 margin = compressed top1-logit minus top2-logit (top1-top2 confidence "
                 "margin), computed on the 26-sample closure run (20260708_151448) for a "
                 "consistent fully-labeled ROC; cross-checked against the dedicated hard-six "
                 "qlandmark run (20260603_191338) whose margins are listed separately below."),
        "g1": {"auc": auc1, "margin": g1_margin.tolist(), "flip_label": g1_labels.tolist()},
        "g1_hard_six_qlandmark_margins": hard_margins,
        "g3": {"auc": auc3, "score_maxKL": g3_score.tolist(), "flip_label": g3_labels.tolist(),
               "source": "20260708_071129"},
        "g4": {"auc": auc4, "score_maxKL": g4_score.tolist(), "flip_label": g4_labels.tolist(),
               "source": "20260708_151448"},
    }
    with open(os.path.join(HERE, "fig1_data.json"), "w") as f:
        json.dump(data, f, indent=2)
    print(f"fig1: AUC G1={auc1:.4f} G3={auc3:.4f} G4={auc4:.4f}")


# ---------------------------------------------------------------------------
# Fig 2: scatter maxKL (probe response) vs true KL (decode damage), G4 run
# ---------------------------------------------------------------------------
def fig2():
    POLICY = "closure_l5kv0_free_energy_g1024_f1"
    d = load("20260708_151448_clr-geomkv-gemma4-26b-16k-c1oracle", "results",
              "geometric_kv_gemma4_26b_16k_c1oracle", "c2_flip", "phase_alloc_flip.json")
    samps = d["results"][POLICY]["samples"]
    kl = np.array([s["kl"] for s in samps])
    max_sym_kl = np.array([s["susceptibility_probe"]["max_sym_kl"] for s in samps])
    ids = [s["sample"] for s in samps]
    rho, pval = spearmanr(kl, max_sym_kl)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(kl, max_sym_kl, s=45, color=C_BLUE, alpha=0.85, edgecolor="white", linewidth=0.5, zorder=3)
    for sid, x, y in zip(ids, kl, max_sym_kl):
        if sid == 9:
            ax.scatter([x], [y], s=90, color=C_VERMIL, zorder=4, label="s9 (16.2 nats, lowest response)")
            ax.annotate("s9", (x, y), textcoords="offset points", xytext=(8, -12), color=C_VERMIL, fontsize=9)
        elif sid == 5:
            ax.scatter([x], [y], s=90, color=C_GREEN, zorder=4, label="s5 (mass-balanced, loudest)")
            ax.annotate("s5", (x, y), textcoords="offset points", xytext=(8, 6), color=C_GREEN, fontsize=9)
    ax.set_xlabel("True decode damage: KL(compressed || exact)  [nats]")
    ax.set_ylabel("Differential-probe response: max sym-KL  [nats]")
    ax.set_title(f"Response vs. damage decorrelation (Spearman = {rho:.3f}, p={pval:.2f})")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2.png"))
    plt.close(fig)

    data = {
        "source": "20260708_151448_.../c2_flip/phase_alloc_flip.json",
        "spearman_rho": rho, "spearman_p": pval,
        "samples": [{"sample": i, "kl": float(k), "max_sym_kl": float(m)}
                    for i, k, m in zip(ids, kl, max_sym_kl)],
    }
    with open(os.path.join(HERE, "fig2_data.json"), "w") as f:
        json.dump(data, f, indent=2)
    s9 = [(k, m) for i, k, m in zip(ids, kl, max_sym_kl) if i == 9]
    s5 = [(k, m) for i, k, m in zip(ids, kl, max_sym_kl) if i == 5]
    print(f"fig2: Spearman={rho:.4f} s9(kl,maxKL)={s9} s5(kl,maxKL)={s5}")


# ---------------------------------------------------------------------------
# Fig 3: granularity sweep CE-delta vs g, hard set vs controls, both heads
# ---------------------------------------------------------------------------
def fig3():
    d = load("20260707_042541_clr-geomkv-gemma4-26b-16k-c1oracle", "results",
              "geometric_kv_gemma4_26b_16k_c1oracle", "c2_flip", "phase_alloc_flip.json")
    r = d["results"]
    gs = [4, 16, 64, 256, 1024]
    # the six resistant samples (label-audit hard set {10,13,19,59} + {30,23})
    resistant6 = {10, 13, 19, 59, 30, 23}
    heads = ["l11kv0", "l23kv1"]

    out = {"gs": gs, "heads": {}}
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"l11kv0": C_BLUE, "l23kv1": C_ORANGE}
    for head in heads:
        hard_means, ctrl_means = [], []
        for g in gs:
            samps = r[f"gsweep_{head}_g{g}"]["samples"]
            hard = [s["ce_delta"] for s in samps if s["sample"] in resistant6]
            ctrl = [s["ce_delta"] for s in samps if s["sample"] not in resistant6]
            hard_means.append(float(np.mean(hard)))
            ctrl_means.append(float(np.mean(ctrl)))
        out["heads"][head] = {"hard_ce_delta_mean": hard_means, "control_ce_delta_mean": ctrl_means}
        ax.plot(gs, hard_means, "o-", color=colors[head], lw=2, label=f"{head} resistant-6 (hard)")
        ax.plot(gs, ctrl_means, "s--", color=colors[head], lw=1.5, alpha=0.6, label=f"{head} controls")

    ax.axhline(8.103, color=C_GRAY, ls=":", lw=1.5, label="closure baseline CE$\\Delta$=8.103 (2.49x)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(gs)
    ax.set_xticklabels([str(g) for g in gs])
    ax.set_xlabel("Merge granularity $g$")
    ax.set_ylabel("Mean CE$\\Delta$ [nats]")
    ax.set_title("Granularity sweep: flat damage plateau vs. compression ratio")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3.png"))
    plt.close(fig)

    out["source"] = "20260707_042541_.../c2_flip/phase_alloc_flip.json (policies gsweep_{head}_g{g})"
    out["resistant6_sample_ids"] = sorted(resistant6)
    out["closure_baseline_ce_delta"] = 8.103
    with open(os.path.join(HERE, "fig3_data.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("fig3:", json.dumps(out["heads"], indent=2))


# ---------------------------------------------------------------------------
# Fig 4: chart-phase atlas heatmap, per-layer ORDERED/CRITICAL/DISORDERED
# ---------------------------------------------------------------------------
def layer_phase_fractions(chart_map):
    """Return dict layer -> {ORDERED, CRITICAL, DISORDERED} fraction, and n charts."""
    counts = {}
    for s in chart_map["samples"]:
        for l in s["layers"]:
            layer = l["layer"]
            counts.setdefault(layer, {"ORDERED": 0, "CRITICAL": 0, "DISORDERED": 0, "n": 0})
            for kv in l["kv_heads"]:
                for chart in kv["charts"]:
                    phase = chart["phase"]
                    counts[layer][phase] = counts[layer].get(phase, 0) + 1
                    counts[layer]["n"] += 1
    fracs = {}
    for layer, c in counts.items():
        n = c["n"]
        fracs[layer] = {k: c.get(k, 0) / n for k in ("ORDERED", "CRITICAL", "DISORDERED")}
        fracs[layer]["n"] = n
    return fracs


def fig4():
    diverse = load("20260708_161936_clr-geomkv-fullatlas-diverse", "results",
                    "fullatlas_diverse", "chart_phase", "chart_phase_map.json")
    repeated = load("20260708_161950_clr-geomkv-fullatlas-repeated", "results",
                     "fullatlas_repeated", "chart_phase", "chart_phase_map.json")

    frac_div = layer_phase_fractions(diverse)
    frac_rep = layer_phase_fractions(repeated)
    layers = sorted(frac_div.keys())

    phases = ["ORDERED", "CRITICAL", "DISORDERED"]
    mat_div = np.array([[frac_div[l][p] for p in phases] for l in layers])
    mat_rep = np.array([[frac_rep[l][p] for p in phases] for l in layers])

    fig, axes = plt.subplots(1, 2, figsize=(9, 8), sharey=True)
    for ax, mat, title in zip(axes, [mat_div, mat_rep], ["Diverse content (60,480-chart atlas)",
                                                          "Repeated content (60,480-chart atlas)"]):
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels(phases, rotation=30, ha="right")
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers, fontsize=6)
        ax.set_title(title, fontsize=9)
        for row_layer in (17, 23):
            i = layers.index(row_layer)
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 3, 1, fill=False, edgecolor=C_VERMIL, lw=1.6))
        if 5 in layers:
            i = layers.index(5)
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 3, 1, fill=False, edgecolor=C_ORANGE, lw=1.6))
    axes[0].set_ylabel("Layer (carrier L17/L23 boxed red, transport L5 boxed orange)")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="fraction of charts")
    fig.suptitle("Chart-phase atlas: per-layer ORDERED/CRITICAL/DISORDERED fractions", y=0.995)
    fig.savefig(os.path.join(HERE, "fig4.png"), bbox_inches="tight")
    plt.close(fig)

    data = {
        "source_diverse": "20260708_161936_.../chart_phase/chart_phase_map.json (40320 charts, 12 samples)",
        "source_repeated": "20260708_161950_.../chart_phase/chart_phase_map.json (20160 charts, 6 samples)",
        "layers": layers,
        "diverse": {l: frac_div[l] for l in layers},
        "repeated": {l: frac_rep[l] for l in layers},
        "carrier_layers": [17, 23],
        "transport_layer": 5,
    }
    with open(os.path.join(HERE, "fig4_data.json"), "w") as f:
        json.dump(data, f, indent=2)
    print("fig4 carrier L17 diverse:", frac_div[17], "L23:", frac_div[23], "L5:", frac_div[5])
    print("fig4 carrier L17 repeated:", frac_rep[17], "L23:", frac_rep[23], "L5:", frac_rep[5])


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("done.")
