"""Descriptive diagnostics only. These cannot change the predeclared comparisons."""
import argparse
from collections import Counter
import math

from score_donors import (ARMS, DONORS, EVIDENCE, ROOMS, average, best, check,
                          load, panel, peak, reference, require, response_map, save)


def normalize(m):
    # Any row or column shift adds a constant to all complete assignments.
    row = [math.fsum(r)/4 for r in m]
    col = [math.fsum(c)/4 for c in zip(*m, strict=True)]
    offset = math.fsum(row)/4
    d = [[v-row[i]-col[j]+offset for j,v in enumerate(r)] for i,r in enumerate(m)]
    scale = math.sqrt(math.fsum(v*v for r in d for v in r))
    require(scale > 0, "zero contrast")
    return scale, [[v/scale for v in r] for r in d]


def cascade(book, row, game, states, maps, counts, traces):
    """Locate the first disagreement with the printed story, without inferring a cause."""
    for q,j in enumerate(game["queries"]):
        expected = [s[j] for s in states]
        selected = row["selected"]["name"][q]
        trace = dict(book=book["index"], question=q, traveler=game["names"][j],
                     gates=game["path"], expected=expected, selected=game["names"][selected],
                     records={})
        for k in ARMS:
            lane = book["lanes"][book["refs"][k]]
            discrete = [expected[0]]
            reads = []
            written = []
            first = None
            for h,s in enumerate(book["steps"]):
                gate = maps[k][s["gate"]]
                discrete.append(ROOMS[gate[ROOMS.index(discrete[-1])]])
                log = s["log"][lane]
                pos = s["order"].index(j)
                reads.append(ROOMS[peak(log["source"][pos])])
                written.append(ROOMS[peak(log["mixture"][pos])])
                if first is None:
                    if reads[-1]!=expected[h]:
                        first = "prior_read" if h else "initial_read"
                    elif written[-1]!=expected[h+1]:
                        ideal = ROOMS[gate[ROOMS.index(expected[h])]]
                        first = "rule" if ideal!=expected[h+1] else "continuous_write"
            cold = row["cold"][k][j]
            said = row["predicted"]["name"][k][q]
            if first is None:
                if cold!=expected[-1]:
                    first = "final_read"
                elif selected!=j:
                    first = "address"
                elif said!=expected[-1]:
                    first = "answer"
            c = counts[k]
            c["n"] += 1
            c["hard_correct"] += discrete[-1]==expected[-1]
            c["trace_and_hard_agree"] += discrete[-1]==said
            c["all_writes_right"] += written==expected[1:]
            c["final_correct"] += said==expected[-1]
            c["recovered_after_divergence"] += first is not None and said==expected[-1]
            if said!=expected[-1]:
                require(first is not None,"missing stage")
                c["failed_first_"+first] += 1
            trace["records"][k] = dict(discrete_path=discrete, read=reads, written=written,
                                       cold=cold, said=said, first_divergence=first)
        traces.append(trace)


def diagnostics(folder):
    _, teachers = check(folder)
    summary = load(folder,"summary")
    norms = {k:[] for k in DONORS}
    weights = {k:Counter() for k in DONORS}
    changes = {k:Counter() for k in (*DONORS,"vote","mean","action_mean")}
    checks = Counter()
    traces = []
    histories = {k:Counter() for k in ARMS}
    for i,g in enumerate(panel("test")):
        book = load(folder,f"book-{i:02d}")
        row = summary["books"][i]
        states,actual = reference(g)
        maps = {k:response_map(book["actions"][k]) for k in ARMS}
        standardized = []
        for k,w in zip(DONORS,row["weights"],strict=True):
            hits = sum(row["move"][k])
            weights[k].update(top=int(w==max(row["weights"])),
                              best=int(hits==max(sum(row["move"][d]) for d in DONORS)))
            m = average(teachers[k]["scores"][i][:2])
            scaled = []
            for mat in m:
                size, unit = normalize(mat)
                require(best(mat)==best(unit),"ambiguous assignment")
                norms[k].append(size)
                scaled.append(unit)
            standardized.append(scaled)
        maps["unit"] = [best(m) for m in average(standardized)]
        checks["all_admitted"] += min(row["weights"])>0
        checks["largest_weight_is_best"] += any(
            w==max(row["weights"]) and sum(row["move"][k])==max(sum(row["move"][d]) for d in DONORS)
            for k,w in zip(DONORS,row["weights"],strict=True))
        for h,gate in enumerate(actual):
            for src,y in enumerate(gate):
                p = {k:m[h][src] for k,m in maps.items()}
                checks["n"] += 1
                checks["unit_correct"] += p["unit"]==y
                checks["unit_changed_vs_raw"] += p["unit"]!=p["mean"]
                checks["raw_recovered_without_single"] += p["mean"]==y and all(p[k]!=y for k in DONORS)
                for k,c in changes.items():
                    c["same"] += p["pooled"]==p[k]
                    c["fixed"] += p["pooled"]==y and p[k]!=y
                    c["spoiled"] += p["pooled"]!=y and p[k]==y
                    c["changed_both_wrong"] += len({y,p["pooled"],p[k]})==3
        cascade(book,row,g,states,maps,histories,traces)
    return dict(scope="Post hoc, descriptive only", checks=checks, weights=weights,
                mean_contrast_norm={k:sum(v)/len(v) for k,v in norms.items()},
                pooled_changes=changes, histories=histories, traces=traces)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    evidence=diagnostics(EVIDENCE)
    if args.save:
        save(EVIDENCE,"diagnostics",evidence)
    require(load(EVIDENCE,"diagnostics")==evidence,"diagnostics mismatch")
    print(evidence["checks"])
    print(evidence["pooled_changes"])
