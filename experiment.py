"""Offline paired Fold memory x linear RoPE experiment. Run from this repository."""
import argparse
import json
import math
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
import transformers

import coherence_llm
from inference import ARMS, ASSETS, SHA, T, C, check, forward, load, sha, tokenize

PIN = "c365f413f1e893261999912e7b8c5b48920c840e"
SPLITS = {"pilot": ("ptb.valid.txt", 924610, 2), "main": ("ptb.test.txt", 924710, 24)}
TYPES = ("natural", "repeat", "donor")


def canonical(d):
    return json.dumps(d, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def manifest(split, workers):
    src = ASSETS / "llm"
    check(Path(coherence_llm.__file__).resolve().parent == (src/"coherence_llm").resolve(), "wrong import")
    hashes = {str(p.relative_to(src)): sha(p.read_bytes()) for p in (src/"coherence_llm").rglob("*.py")}
    check(hashes == json.loads(Path("modules.json").read_text()), "module snapshot mismatch")
    dirty = bool(git("status", "--porcelain"))
    check(split == "pilot" or not dirty, "main requires clean HEAD")
    files = ["PROTOCOL.md", "modules.json", "inference.py", "experiment.py", "controls.py"]
    return dict(head=git("rev-parse", "HEAD") if not dirty else "development", dirty=dirty, split=split, sources=SHA,
                config=SPLITS[split], workers=workers, llm=PIN, torch=str(torch.__version__), numpy=np.__version__,
                transformers=transformers.__version__, python=sys.version.split()[0],
                files={f: sha(Path(f).read_bytes()) for f in files})


def histories(split):
    name, seed, count = SPLITS[split]
    stream = tokenize(name)
    offsets = random.Random(seed).sample(range(0, len(stream)-768, 768), count)
    for j, off in enumerate(offsets):
        x = stream[off:off+768]
        natural = np.concatenate(([1], x[:T])).astype("<i8")
        repeated = natural.copy()
        repeated[448:480] = natural[64:96]
        donor = repeated.copy()
        donor[64:96] = x[600:632]
        check(not np.array_equal(donor[64:96], repeated[64:96]), "same donor")
        yield j, off, dict(natural=natural, repeat=repeated, donor=donor)


def paired(values):
    n = sum(d != 0 for d in values)
    w = sum(d > 0 for d in values)
    return dict(mean=fmean(values), wins=w, ties=len(values)-n, losses=n-w,
                p=sum(math.comb(n, i) for i in range(w, n+1))/2**n)


def summarize(rows):
    by_arm = {}
    means = {}
    for arm in ARMS:
        scores = [r["arms"][arm] for r in rows]
        means[arm] = [fmean(s["natural"]["loss"]) for s in scores]
        m = fmean(means[arm])
        by_arm[arm] = dict(nll=m, ppl=math.exp(m),
                           accuracy=fmean(fmean(s["natural"]["correct"]) for s in scores),
                           repeated_nll=fmean(fmean(s["repeat"]["loss"]) for s in scores),
                           donor_effect=fmean(fmean(s["donor"]["loss"])-fmean(s["repeat"]["loss"])
                                              for s in scores),
                           peak_rows=max(scores[0]["cache"]["rows"]),
                           final_tensor_bytes=scores[0]["cache"]["tensor_bytes"],
                           cold_block_reads=scores[0]["cache"]["reads"])
    comparisons = {a: paired([x-y for x, y in zip(v, means["combined"])])
                   for a, v in means.items() if a != "combined"}
    adjusted = 0
    for i, a in enumerate(sorted(comparisons, key=lambda a: comparisons[a]["p"])):
        test = comparisons[a]
        adjusted = max(adjusted, min(1.0, (3-i)*test["p"]))
        test["holm"] = adjusted
    interaction = fmean(c-f-r+b for b,f,r,c in zip(*(means[k] for k in ARMS)))
    return dict(arms=by_arm, control_minus_combined=comparisons, interaction=interaction,
                passes=all(c["mean"] > 0 and c["holm"] <= .05 for c in comparisons.values()))


def validate(data):
    bundle = data["bundle"]
    check(sha(canonical(bundle)) == data["pre_run_bundle_sha256"], "bundle")
    split = bundle["split"]
    check(split == "pilot" or not bundle["dirty"], "dirty main")
    check(len(data["rows"]) == SPLITS[split][2], "row count")
    histories_seen, offsets, masks = set(), set(), set()
    for j, row in enumerate(data["rows"]):
        check(j == row["j"] and row["offset"] % 768 == 0 and row["offset"] not in offsets, "block")
        offsets.add(row["offset"])
        check(set(row["arms"]) == set(ARMS) and set(row["hashes"]) == set(TYPES), "arms")
        histories_seen.update(row["hashes"].values())
        for a, scores in row["arms"].items():
            cache = scores["cache"]
            masks.add(cache["ir"])
            check(cache["blocks"] == [23 if ARMS[a][0] else 0]*6, "cache")
            for task in TYPES:
                s = scores[task]
                n = C if task == "natural" else 16
                check(len(s["loss"]) == len(s["correct"]) == n and
                      all(math.isfinite(l) and l >= 0 for l in s["loss"]) and
                      all(c in (0, 1) for c in s["correct"]), "scores")
    check(len(masks) == 1 and len(histories_seen) == 3*len(offsets), "mask or duplicate input")
    check(summarize(data["rows"]) == data["summary"], "bad summary")
    return histories_seen


def run(split, workers):
    torch.set_num_threads(workers)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(36931)
    started = time.perf_counter()
    bundle = manifest(split, workers)
    data = dict(bundle=bundle, pre_run_bundle_sha256=sha(canonical(bundle)), rows=[])
    model, freq = load()
    before = sha(b"".join(p.numpy().tobytes() for p in model.parameters()))
    elapsed = dict.fromkeys(ARMS, 0.0)
    for j, off, inputs in histories(split):
        order = list(ARMS)
        order = order[j%4:] + order[:j%4]
        hashes = {name: sha(ids.tobytes()) for name, ids in inputs.items()}
        row = dict(j=j, offset=off, hashes=hashes, order=order, arms={})
        for arm in order:
            begin = time.perf_counter()
            scores = {}
            for task, ids in inputs.items():
                check(sha(ids.tobytes()) == hashes[task], "input changed")
                losses, hits, cache = forward(model, freq, ids, arm)
                region = slice(C, T) if task == "natural" else slice(463, 479)
                scores[task] = dict(loss=losses[region], correct=hits[region])
                check(scores.setdefault("cache", cache) == cache, "unequal traversal budget")
            row["arms"][arm] = scores
            elapsed[arm] += time.perf_counter()-begin
        data["rows"].append(row)
    check(sha(b"".join(p.numpy().tobytes() for p in model.parameters())) == before, "weights changed")
    check(bundle == manifest(split, workers), "provenance changed")
    data["summary"] = summarize(data["rows"])
    validate(data)
    print(canonical(data).decode())
    print(canonical(dict(seconds=time.perf_counter()-started, arm_seconds=elapsed, workers=workers,
                         maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         platform=sys.platform, raw_sha256=sha(canonical(data)+b"\n"))).decode(), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--split", choices=SPLITS, default="pilot")
    parser.add_argument("--verify", nargs="+", type=Path)
    args = parser.parse_args()
    if args.verify:
        seen = set()
        for path in args.verify:
            values = validate(json.loads(path.read_bytes()))
            check(values.isdisjoint(seen), "overlapping splits")
            seen.update(values)
            print(sha(path.read_bytes()), path.name)
    else:
        run(args.split, args.workers)
