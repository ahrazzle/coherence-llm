"""Spearman-CE gap diagnostic.

Reports two complementary metrics for any compression operator:
    1. Δ CE   — task-level cross-entropy change on eval data
    2. Spearman(pairwise prompt-group distances, baseline vs post) — a coarser
       metric that preserves "which prompts look similar" but NOT "which token
       comes next"

Why both
========
During the topological-winding episode (2026-04-11) we discovered that a
feature that preserves Spearman correlation on pairwise prompt-category
distances can completely destroy task cross-entropy. The gap between these
two metrics characterizes how much of a layer's output is "token-specific"
(CE-sensitive, Spearman-insensitive) vs "semantic" (both sensitive).

Usage pattern
=============
    # At start of eval:
    from spearman_ce_gap import SpearmanCEEvaluator
    evaluator = SpearmanCEEvaluator(tokenizer, model, device)
    evaluator.capture_baseline()

    # After any compression / hook install:
    report = evaluator.evaluate(model)
    # report = {"ce": float, "ce_delta": float,
    #           "spearman_mean": float, "spearman_per_group": dict,
    #           "gap": float}
"""
from __future__ import annotations

import numpy as np
import torch


PROMPT_GROUPS = {
    "capital_of": [
        "Paris is the capital of",
        "Tokyo is the capital of",
        "Berlin is the capital of",
        "Rome is the capital of",
        "Madrid is the capital of",
        "Moscow is the capital of",
        "Vienna is the capital of",
        "Athens is the capital of",
    ],
    "color": [
        "The color of the sky is",
        "The color of grass is",
        "The color of snow is",
        "The color of blood is",
        "The color of fire is",
        "The color of coal is",
        "The color of gold is",
        "The color of silver is",
    ],
    "country_lang": [
        "People in France speak",
        "People in Germany speak",
        "People in Spain speak",
        "People in Japan speak",
        "People in China speak",
        "People in Italy speak",
        "People in Russia speak",
        "People in Portugal speak",
    ],
    "numeric": [
        "Two plus two equals",
        "Three plus three equals",
        "Four plus four equals",
        "Five plus five equals",
        "Six plus six equals",
        "Seven plus seven equals",
        "Eight plus eight equals",
        "Nine plus nine equals",
    ],
}


def _tokenize_prompts(tokenizer, prompts, device):
    return [tokenizer(p, return_tensors="pt")["input_ids"].to(device) for p in prompts]


def _compute_final_logits(model, prompt_ids_list):
    out = []
    with torch.no_grad():
        for ids in prompt_ids_list:
            logits = model(input_ids=ids).logits
            out.append(logits[0, -1, :].float().cpu())
    return torch.stack(out, dim=0)


def compute_spearman_vs_baseline(logits_baseline, logits_after, labels) -> dict:
    """Per-group Spearman between pairwise L1 distances of baseline and post
    logits.

    Returns {"per_group": dict, "mean": float}. Mean is nan-safe (ignores
    groups where one or both distance vectors have zero variance).
    """
    unique = list(set(labels))
    per_group = {}
    for g in unique:
        idx = [i for i, l in enumerate(labels) if l == g]
        if len(idx) < 3:
            continue
        Xb = logits_baseline[idx]
        Xa = logits_after[idx]
        n = Xb.shape[0]
        pb, pa = [], []
        for a in range(n):
            for b in range(a + 1, n):
                pb.append(torch.abs(Xb[a] - Xb[b]).sum().item())
                pa.append(torch.abs(Xa[a] - Xa[b]).sum().item())
        rb = np.argsort(np.argsort(pb))
        ra = np.argsort(np.argsort(pa))
        if len(rb) >= 2 and np.std(rb) > 0 and np.std(ra) > 0:
            per_group[g] = float(np.corrcoef(rb, ra)[0, 1])
        else:
            per_group[g] = float("nan")
    valid = [v for v in per_group.values() if not np.isnan(v)]
    return {
        "per_group": per_group,
        "mean": float(np.mean(valid)) if valid else float("nan"),
    }


class SpearmanCEEvaluator:
    """Helper: capture baseline logits once, then report gap vs post-compression.

    Gap = Spearman(baseline, post) - (1 - CE_delta / baseline_CE).

    The first term is 1.0 if prompt-group pairwise distances are fully preserved.
    The second term is 1.0 if CE is unchanged. If Spearman stays high while CE
    drops (the winding-episode failure mode), the gap is positive. If both drop
    together (healthy degradation), the gap is near zero.

    A large positive gap on a layer is a signal that compression is destroying
    task-level information that prompt-type probes cannot see.
    """

    def __init__(self, tokenizer, model, device: str, eval_ce_fn=None):
        """eval_ce_fn(model) -> float baseline CE. If None, caller must
        provide baseline_ce separately."""
        self.tokenizer = tokenizer
        self.device = device
        self.eval_ce_fn = eval_ce_fn

        self.prompts = []
        self.labels = []
        for g, plist in PROMPT_GROUPS.items():
            for p in plist:
                self.prompts.append(p)
                self.labels.append(g)
        self.prompt_ids = _tokenize_prompts(tokenizer, self.prompts, device)
        self.baseline_logits: torch.Tensor | None = None
        self.baseline_ce: float | None = None

    def capture_baseline(self, model, baseline_ce: float | None = None):
        """Capture baseline logits (for Spearman) and baseline CE."""
        self.baseline_logits = _compute_final_logits(model, self.prompt_ids)
        if baseline_ce is not None:
            self.baseline_ce = baseline_ce
        elif self.eval_ce_fn is not None:
            self.baseline_ce = float(self.eval_ce_fn(model))

    def evaluate(self, model, post_ce: float) -> dict:
        """Evaluate post-compression model against stored baseline.

        post_ce is passed in (rather than computed) because the caller
        typically already has it from their own eval loop.
        """
        if self.baseline_logits is None:
            raise RuntimeError("capture_baseline must be called first")
        logits_after = _compute_final_logits(model, self.prompt_ids)
        spearman = compute_spearman_vs_baseline(
            self.baseline_logits, logits_after, self.labels)
        # CE "preservation" on a 0..1 scale
        if self.baseline_ce is not None and self.baseline_ce > 0:
            delta = post_ce - self.baseline_ce
            ce_preservation = max(0.0, 1.0 - delta / self.baseline_ce)
        else:
            delta = 0.0
            ce_preservation = 1.0
        spearman_mean = spearman["mean"]
        gap = spearman_mean - ce_preservation
        return {
            "ce": post_ce,
            "ce_delta": delta,
            "baseline_ce": self.baseline_ce,
            "spearman_mean": spearman_mean,
            "spearman_per_group": spearman["per_group"],
            "ce_preservation": ce_preservation,
            "gap": gap,
        }
