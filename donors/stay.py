"""Post hoc diagnostic of stay-in-place errors, using saved one-step scores only.

No inference or model edits. No corrected action is passed to the reader.
"""
import argparse
from collections import Counter, defaultdict
from statistics import mean

from score_donors import (ARMS, DONORS, EVIDENCE, ROOMS, average, best, check, load,
                          panel, peak, reference, require, response_map, save)


def diagonal_gap(matrix):
    # Mean same-label score minus mean changed-label score. This difference
    # cancels arbitrary row and column offsets for a square assignment.
    same = [matrix[i][i] for i in range(4)]
    other = [v for i,row in enumerate(matrix) for j,v in enumerate(row) if i!=j]
    return mean(same)-mean(other)


def summarize(folder):
    _, teachers = check(folder)
    rows = []
    stats = defaultdict(Counter)
    agreement = defaultdict(Counter)
    matrices = {}
    for k,t in teachers.items():
        for n in (2,6):
            matrices[k if n==2 else k+"6"] = [average(x[:n]) for x in t["scores"]]
    matrices["mean"] = [average(list(triple)) for triple in
                        zip(*(matrices[k] for k in DONORS),strict=True)]
    gaps = {k:[[diagonal_gap(m) for m in tab] for tab in tables]
            for k,tables in matrices.items()}
    for i,g in enumerate(panel("test")):
        w = load(folder,f"book-{i:02d}")
        maps = {k:response_map(w["actions"][k]) for k in ARMS}
        offsets = {}
        for k,tables in matrices.items():
            # Estimate the baseline without any rule or answer labels, excluding
            # all gates from the current book. No tuning or fitted multiplier.
            bias = mean(v for j,t in enumerate(gaps[k]) if j!=i for v in t)
            offsets[k] = bias
            require(maps[k]==[best(m) for m in tables[i]],"permutation mismatch")
            maps["raw_"+k] = [[peak(row) for row in m] for m in tables[i]]
            maps["adjusted_"+k] = [best([[v-bias*(r==c) for c,v in enumerate(row)]
                                         for r,row in enumerate(m)]) for m in tables[i]]
        states, actual = reference(g)
        for gate,rule in enumerate(actual):
            for src,dst in enumerate(rule):
                group = "stay" if src==dst else "change"
                preds = {k:b[gate][src] for k,b in maps.items()}
                choices = {preds[k] for k in DONORS}
                agreement[group].update(n=1,any_correct=int(dst in choices),
                                        unanimous=int(len(choices)==1),
                                        unanimous_correct=int(choices=={dst}))
                for k,v in preds.items():
                    stats[k][group+"_n"] += 1
                    stats[k][group+"_correct"] += v==dst
                    stats[k]["total_correct"] += v==dst
        # Compose *discrete* paths for context only. No cache writes or answers here.
        for k,b in maps.items():
            for start,target in zip(states[0],states[-1],strict=True):
                j = ROOMS.index(start)
                for gate in g["path"]:
                    j = b[gate][j]
                stats[k]["discrete_route_correct"] += ROOMS[j]==target
        rows.append(dict(index=i,estimated_gap=offsets,adjusted={k:maps["adjusted_"+k] for k in matrices}))
    return dict(scope="Post hoc, same panel, no reader rerun", agreement=agreement,
                gap={k:mean(v for t in tt for v in t) for k,tt in gaps.items()},
                outcomes=stats, books=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args=p.parse_args()
    result=summarize(EVIDENCE)
    if args.save:
        save(EVIDENCE,"stay",result)
    require(load(EVIDENCE,"stay")==result,"stay diagnostics mismatch")
    print(result["agreement"])
    print(result["gap"])
    for k,d in result["outcomes"].items():
        print(k,d["stay_correct"],d["change_correct"],d["total_correct"],d["discrete_route_correct"])
