"""Recheck the offline tables without caches or any ML dependencies."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).with_name("evidence")
def check(ok):
    if not ok:
        raise ValueError("recount mismatch")
def same(a,b):
    check(math.isfinite(a) and abs(a-b)<1e-10)
def score(a):
    folds=a["fold_accs"]
    check(len(folds)==20 and all(0<=x<=1 for x in folds))
    same(mean(folds),a["overall_acc"])
    same(mean(a[k] for k in ("d1_acc","d2_acc","d3_acc")),a["overall_acc"])
    check(a["test_cand_oov"]==0)
    return a["overall_acc"]

for line in (root/"SHA256SUMS").read_text().splitlines():
    sha,name=line.split()
    check(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha)
pool,cross,symbols,recount=[json.loads((root/(name+".json")).read_bytes()) for name in
                            ("pool","cross","symbols","recount")]
for k in ("harvest15","harvest16"):
    p=pool[k]
    same(score(p["reference"]),p["reported_arms"][p["replayed"]])
    for a in p["arms"].values():
        score(a)
    for key,summary in p["contrasts"].items():
        a,b=[p["arms"][t]["fold_accs"] for t in key.split(" minus ")]
        diff=[x-y for x,y in zip(a,b)]
        same(mean(diff)*100,summary["delta_pp"])
        check([sum(z>1e-12 for z in diff),sum(abs(z)<=1e-12 for z in diff),sum(z< -1e-12 for z in diff)]
              ==[summary[t] for t in ("wins","ties","losses")])
    for arm,rows in cross[k]["rows"].items():
        check(len(rows)==5)
        values=list(map(score,rows))
        for m,fn in [("mean",mean),("min",min),("max",max)]:
            same(fn(values),cross[k]["summary"][arm][m])
    for a in symbols[k].values():
        score(a)
    print(k,"replayed",p["replayed"],"20 folds, all arms consistent")
for group in ("by_recipient","by_matched_donor_hit_count"):
    units=recount[group].values()
    check(sum(r["n"] for r in units)==recount["total"]["n"]==1790)
    for key,total in recount["total"]["hits"].items():
        same(sum(r["hits"][key] for r in units),total)
    for key,pair in recount["total"]["switches"].items():
        for side,n in pair.items():
            check(sum(r["switches"][key][side] for r in units)==n)
        a,b=key.split("_vs_")
        same(pair["gain"]-pair["loss"],recount["total"]["hits"][a]-recount["total"]["hits"][b])
print("Centroid totals and discordances agree across both partitions")
