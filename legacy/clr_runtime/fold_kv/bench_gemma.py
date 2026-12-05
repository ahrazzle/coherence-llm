"""Hybrid fold bench: Gemma4-E2B, folding ONLY the 7 full-attention layers.

Measures per-token decode latency and teacher-forced quality (top1-agree,
KL(full||folded)) vs the stock full-KV baseline, on NATURAL text (Moby Dick)
— the missing measurement flagged by the Qwen3-0.6B run, whose tiled-paragraph
context was the copy-head worst case.

Memory safety: a watchdog thread hard-aborts (os._exit) if system available
memory drops below ABORT_AVAIL_GB. Peak RSS is reported.

Run:  .venv/bin/python -u -m clr_runtime.fold_kv.bench_gemma
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import threading
import time

import psutil
import torch

from .gemma_fold import load_model, FoldedRunner, FullKVRunner

CONTEXTS = [1024, 2048, 4096, 8192]
DECODE_TOKENS = 64
EXACT_WINDOW = 256
ABORT_AVAIL_GB = 6.0
TEXT_PATH = os.path.join(os.path.dirname(__file__), "..", "..",
                         "scripts", "benchmarks", "summarization", ".cache", "moby_dick.txt")
OUT_JSON = os.path.join(os.path.dirname(__file__), "..", "..",
                        "out", "fold_gemma_e2b_bench.json")

_peak_rss = [0.0]


def _watchdog():
    proc = psutil.Process()
    while True:
        avail = psutil.virtual_memory().available / 2**30
        rss = proc.memory_info().rss / 2**30
        _peak_rss[0] = max(_peak_rss[0], rss)
        if avail < ABORT_AVAIL_GB:
            print(f"\n!!! MEMORY WATCHDOG: available {avail:.1f} GiB < {ABORT_AVAIL_GB} GiB — ABORTING", flush=True)
            os._exit(42)
        time.sleep(0.5)


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", choices=["floor", "c3l", "c3l-gated", "c3l-full"], default="floor")
    ap.add_argument("--value-corr", action="store_true")
    ap.add_argument("--out", type=str, default=OUT_JSON)
    ap.add_argument("--contexts", type=int, nargs="*", default=None)
    args = ap.parse_args()
    contexts = args.contexts or CONTEXTS
    threading.Thread(target=_watchdog, daemon=True).start()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}  avail={psutil.virtual_memory().available/2**30:.1f} GiB", flush=True)
    tok, model = load_model(device)
    print(f"model loaded  rss={psutil.Process().memory_info().rss/2**30:.1f} GiB", flush=True)

    text = open(TEXT_PATH).read()
    ids_all = tok(text, return_tensors="pt").input_ids[0]
    print(f"corpus tokens: {len(ids_all)}", flush=True)

    results = {"model": "google/gemma-4-E2B-it", "exact_window": EXACT_WINDOW,
               "rung": args.rung, "value_corr": args.value_corr,
               "decode_tokens": DECODE_TOKENS, "contexts": {}}

    # sanity: T < exact window ==> folded must match full closely
    ids = ids_all[: 200 + DECODE_TOKENS]
    r = run_pair(model, ids, 200, exact_window=EXACT_WINDOW, rung=args.rung,
                 value_corr=args.value_corr)
    print(f"[sanity T=200<W] top1_agree={r['top1_agree']:.3f} kl_med={r['kl_median']:.4f}", flush=True)
    results["sanity_T200"] = r

    for ctx in contexts:
        if len(ids_all) < ctx + DECODE_TOKENS:
            print(f"corpus too short for ctx={ctx}", flush=True)
            break
        ids = ids_all[: ctx + DECODE_TOKENS]
        r = run_pair(model, ids, ctx, exact_window=EXACT_WINDOW, rung=args.rung,
                     value_corr=args.value_corr)
        results["contexts"][str(ctx)] = r
        with open(args.out, "w") as f:  # incremental: survive watchdog aborts
            json.dump(results, f, indent=2)
        print(f"[ctx={ctx}] full={r['full_ms_median']:.1f}ms folded={r['folded_ms_median']:.1f}ms "
              f"entries={r['fold_entries']} top1={r['top1_agree']:.3f} "
              f"kl_med={r['kl_median']:.3f} kl_p90={r['kl_p90']:.3f} "
              f"rss={psutil.Process().memory_info().rss/2**30:.1f}GiB", flush=True)

    results["peak_rss_gib"] = round(_peak_rss[0], 2)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"peak rss {_peak_rss[0]:.1f} GiB -> {args.out}", flush=True)


def run_pair(model, ids: torch.Tensor, ctx: int, exact_window: int,
             rung: str = "floor", value_corr: bool = False) -> dict:
    """Teacher-forced decode of ids[ctx:ctx+D] under both runners."""
    device = next(model.parameters()).device
    prefix = ids[:ctx][None].to(device)
    cont = ids[ctx:].tolist()

    full = FullKVRunner(model)
    sync()
    full_logits, full_ms = teacher_forced(full, prefix, cont)
    del full._past
    gc.collect(); torch.mps.empty_cache() if device.type == "mps" else None

    folded = FoldedRunner(model, exact_window=exact_window, rung=rung, value_corr=value_corr)
    try:
        sync()
        folded_logits, folded_ms = teacher_forced(folded, prefix, cont)
        entries = folded.entries_per_layer()
    finally:
        folded.restore()
    del folded._past
    gc.collect(); torch.mps.empty_cache() if device.type == "mps" else None

    agree, kls = [], []
    for lf, lg in zip(full_logits, folded_logits):
        agree.append(float(lf.argmax() == lg.argmax()))
        p = torch.log_softmax(lf.float(), -1)
        q = torch.log_softmax(lg.float(), -1)
        kls.append(float((p.exp() * (p - q)).sum()))
    kls_t = torch.tensor(kls)
    return {
        "full_ms_median": float(torch.tensor(full_ms).median()),
        "folded_ms_median": float(torch.tensor(folded_ms).median()),
        "fold_entries": entries if isinstance(entries, int) else int(entries),
        "top1_agree": sum(agree) / len(agree),
        "kl_median": float(kls_t.median()),
        "kl_p90": float(kls_t.quantile(0.9)),
        "kl_max": float(kls_t.max()),
    }


def teacher_forced(runner, prefix: torch.Tensor, cont: list[int]):
    logits, ms = [], []
    l0 = runner.prefill(prefix)
    logits.append(l0.detach().cpu())
    sync()
    # release the prefill's transient MPS allocations (untimed region) — the
    # 8k prefill spike + caching-allocator growth is what trips the watchdog
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    for t in cont[:-1]:
        t0 = time.perf_counter()
        lg = runner.decode_step(t)
        sync()
        ms.append((time.perf_counter() - t0) * 1000)
        logits.append(lg.detach().cpu())
    return logits, ms


if __name__ == "__main__":
    main()
