"""Recompute all paired summaries from the archived two-color scores."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def require(ok):
    if not ok:
        raise ValueError("inconsistent paired replay")


def acc(delta):
    return (1. if delta > 0 else 0. if delta < 0 else .5)


def summarize(rows):
    require(len(rows) == len({tuple(r["objects"] + r["colors"]) for r in rows}) == 96)
    per_head = [g for row in rows for g in row["geometry"]]
    require(len(per_head) == 96*6)
    out = {"sets": len(rows), "reads": len(rows)*4,
           "key_change_by_layer": [mean(x) for x in zip(*(r["key_change"] for r in rows), strict=True)],
           "max_errors": {k: max(g[k] for g in per_head) for k in ("lag", "trace", "endpoint", "replay")},
           "probe_gap": {"min": min(g["gap"] for g in per_head),
                         "median": median(g["gap"] for g in per_head),
                         "max": max(g["gap"] for g in per_head),
                         "separated": sum(g["gap"] > 1.e-6 for g in per_head)},
           "split_error": max(r["split_error"] for r in rows),
           "storage_error": max(r["storage_error"] for r in rows), "arms": {}}
    require(max(out["max_errors"].values()) < 1.e-9)
    require(max(out["split_error"], out["storage_error"]) < 2.e-4)
    for name in rows[0]["color_logits"]:
        sets, m, last, delta, flips, reversals, current, against = [], [], [], [], [], [], [], []
        for row in rows:
            def raw(arm):
                return [a-b for a, b in row["color_logits"][arm]]
            x = raw(name)
            ref = raw("native")
            require(len(x) == 4 and all(map(math.isfinite, x)))
            # Color 0 minus color 1. Final paint in AB is [1,0] and in BA [0,1].
            correct = [-x[0], x[1], x[2], -x[3]]
            sets.append(correct)
            m.extend(correct)
            last.extend((x[0], x[1], -x[2], -x[3]))
            delta.extend(abs(x[i]-x[i+2]) for i in (0, 1))
            reversals.extend(x[i]*x[i+2] < 0 for i in (0, 1))
            flips.extend(a*b < 0 for a, b in zip(x, ref))
            current.extend(abs(a-b) for a, b in zip(x, ref))
            against.extend(abs(a-b) for a, b in zip(x, ref[2:]+ref[:2]))
        out["arms"][name] = dict(all_four=sum(min(s)>0 for s in sets),
                                positive_interaction=sum(mean(s)>0 for s in sets),
                                mean_signed_margin=mean(m), correct_equiv=sum(map(acc, m)),
                                last_equiv=sum(map(acc, last)), mean_abs_order_change=mean(delta),
                                choices_flipped_by_order=sum(reversals), changes_vs_native=sum(flips),
                                mean_abs_vs_native=mean(current), mean_abs_vs_reverse=mean(against))
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1])
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    require(digest == path.with_suffix(".sha256").read_text().split()[0])
    require(data["summary"] == summarize(data["rows"]))
    print(digest, "verified", len(data["rows"]), "paired sets")
