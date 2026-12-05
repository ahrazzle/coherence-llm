"""Latency-vs-context and quality-vs-context benchmark for the folding KV cache.

Measures, at context lengths {1k,2k,4k,8k,16k}:
  (a) LATENCY: per-token decode latency, full-KV baseline vs folded cache.
      torch.mps.synchronize() wraps every timed region (no fake timing).
  (b) QUALITY: folded vs full-KV next-token agreement + cross-entropy, teacher
      -forced on the full-KV greedy trajectory (identical prefixes each step).

Usage: python -m clr_runtime.fold_kv.bench [--quick]
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import psutil
import torch

ABORT_AVAIL_GB = 6.0


def _watchdog():
    while True:
        avail = psutil.virtual_memory().available / 2**30
        if avail < ABORT_AVAIL_GB:
            print(f"\n!!! MEMORY WATCHDOG: available {avail:.1f} GiB < {ABORT_AVAIL_GB} GiB — ABORTING", flush=True)
            os._exit(42)
        time.sleep(0.5)

from .qwen_fold import load_model, FullKVRunner, FoldedRunner

# A coherent paragraph, tiled to build long contexts (real text -> meaningful
# attention, so the quality numbers reflect genuine routing, not noise).
SEED_TEXT = (
    "The lattice remembers what the tokens forget. In the coherence picture a "
    "cache is not a list of rows but a density over couplings, and the routing "
    "functional is what must be preserved as context grows without bound. When "
    "old context ages, its contribution to the next decision decays as a power "
    "law, so distant tokens can be folded into low-rank cumulant summaries "
    "without changing the argmax. Recent tokens stay exact; the past becomes a "
    "hierarchy of octave bins, each a monoid moment that merges in constant "
    "time. The claim under test is simple and falsifiable: per-token latency "
    "should stay flat while the context doubles, at a quality cost paid mostly "
    "on the hardest, knife-edge tokens. "
)


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def build_context(tok, length: int, device) -> torch.Tensor:
    base = tok(SEED_TEXT, return_tensors="pt").input_ids[0]
    reps = (length // base.numel()) + 1
    ids = base.repeat(reps)[:length]
    return ids[None, :].to(device)


def _flush(device):
    """Release transient prefill MPS allocations (untimed regions only)."""
    import gc
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def time_decode(runner, first_token: int, n_steps: int, device, warmup: int = 3) -> dict:
    """Time n_steps greedy decode steps; return per-token latency stats (ms)."""
    _flush(device)
    tok_id = first_token
    lat = []
    for i in range(n_steps + warmup):
        _sync(device)
        t0 = time.perf_counter()
        logits = runner.decode_step(tok_id)
        tok_id = int(logits.argmax().item())
        _sync(device)
        dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            lat.append(dt)
    lat_t = torch.tensor(lat)
    return {"mean_ms": float(lat_t.mean()), "median_ms": float(lat_t.median()),
            "p90_ms": float(lat_t.quantile(0.9)), "n": len(lat)}


def quality(model, tok, ids, exact_window, n_steps, device, rung="floor", value_corr=False) -> dict:
    """Teacher-forced folded-vs-full agreement + CE over n_steps decode tokens."""
    # 1) full-KV greedy trajectory (reference tokens + reference logits)
    full = FullKVRunner(model)
    ref_logits0 = full.prefill(ids)
    _flush(device)
    ref_tokens, ref_logits = [], [ref_logits0]
    t = int(ref_logits0.argmax().item())
    for _ in range(n_steps):
        ref_tokens.append(t)
        lg = full.decode_step(t)
        ref_logits.append(lg)
        t = int(lg.argmax().item())
    # 2) folded runner, teacher-forced on the SAME tokens
    del full
    _flush(device)
    fr = FoldedRunner(model, exact_window=exact_window, rung=rung, value_corr=value_corr)
    fld_logits0 = fr.prefill(ids)
    _flush(device)
    fld_logits = [fld_logits0]
    for tk in ref_tokens:
        fld_logits.append(fr.decode_step(tk))
    entries = fr.entries_per_layer()
    fr.restore()
    # 3) compare per step (including the prefill/step-0 next-token distribution)
    agree, ce_list, kl_list = [], [], []
    for rl, fl in zip(ref_logits, fld_logits):
        agree.append(int(rl.argmax().item() == fl.argmax().item()))
        p = torch.log_softmax(rl.float(), -1).exp()
        logq = torch.log_softmax(fl.float(), -1)
        logp = torch.log_softmax(rl.float(), -1)
        ce_list.append(float(-(p * logq).sum()))      # CE(full||folded)
        kl_list.append(float((p * (logp - logq)).sum()))
    a = torch.tensor(agree, dtype=torch.float32)
    kl = torch.tensor(kl_list)
    return {
        "top1_agree": float(a.mean()),
        "ce_mean": float(torch.tensor(ce_list).mean()),
        "kl_mean": float(kl.mean()),
        "kl_median": float(kl.median()),
        "kl_p90": float(kl.quantile(0.9)),
        "kl_max": float(kl.max()),
        "entries_per_layer": entries,
        "n": len(agree),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short lengths, fewer steps")
    ap.add_argument("--exact-window", type=int, default=256)
    ap.add_argument("--rung", choices=["floor", "c3l", "c3l-full"], default="floor")
    ap.add_argument("--value-corr", action="store_true")
    ap.add_argument("--n-decode", type=int, default=24)
    ap.add_argument("--lengths", type=int, nargs="*", default=None)
    ap.add_argument("--out", type=str, default="out/fold_runtime_bench.json")
    args = ap.parse_args()

    threading.Thread(target=_watchdog, daemon=True).start()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lengths = args.lengths or ([512, 1024, 2048] if args.quick else [1024, 2048, 4096, 8192, 16384])
    n_decode = 8 if args.quick else args.n_decode

    tok, model = load_model(device)
    results = {"device": str(device), "exact_window": args.exact_window,
               "rung": args.rung, "value_corr": args.value_corr,
               "n_decode": n_decode, "lengths": lengths, "rows": []}

    for L in lengths:
        ids = build_context(tok, L, device)
        row = {"length": L}
        # --- latency: full-KV baseline ---
        full = FullKVRunner(model)
        lf = full.prefill(ids)
        row["full_kv"] = time_decode(full, int(lf.argmax().item()), n_decode, device)
        del full
        if device.type == "mps":
            torch.mps.empty_cache()
        # --- latency: folded ---
        fr = FoldedRunner(model, exact_window=args.exact_window, rung=args.rung,
                          value_corr=args.value_corr)
        lo = fr.prefill(ids)
        row["folded"] = time_decode(fr, int(lo.argmax().item()), n_decode, device)
        row["folded"]["entries_per_layer"] = fr.entries_per_layer()
        fr.restore()
        del fr
        if device.type == "mps":
            torch.mps.empty_cache()
        # --- quality ---
        row["quality"] = quality(model, tok, ids, args.exact_window, n_decode, device,
                                 rung=args.rung, value_corr=args.value_corr)
        results["rows"].append(row)
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(results, indent=2))  # incremental: survive aborts
        print(f"L={L:6d}  full={row['full_kv']['median_ms']:.2f}ms  "
              f"folded={row['folded']['median_ms']:.2f}ms  "
              f"entries={row['folded']['entries_per_layer']}  "
              f"agree={row['quality']['top1_agree']:.3f}  "
              f"kl_med={row['quality']['kl_median']:.4f}", flush=True)

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=2))
    print("wrote", outp)
    return results


if __name__ == "__main__":
    main()
