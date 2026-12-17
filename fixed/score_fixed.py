"""Reconstruct the held-out correction study with Python and Git."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

BASE = Path(__file__).resolve().parent.parent
sys.path.extend(str(BASE/s) for s in ("donors","small","bridge","recall"))
from fresh import (ARMS, CALIBRATION, N, SOURCES, dictionaries, digest, fresh, games,
                   offset, require)
from score_donors import (KINDS, average, best, load, reference, response_map,
                          save, score_history, sha)

LOCK = "a21b4b10edd34e0a2028d7210044cd6d087b4e54"
EVIDENCE = Path("fixed/evidence")
FILES = ["index",*SOURCES]+[f"book-{i:02d}" for i in range(N)]


def get_inputs(folder):
    idx = load(folder,"index")
    writers = {k:load(folder,k) for k in SOURCES}
    bundle = sha(subprocess.check_output(["git","archive",LOCK,"fixed","donors",
                                          "recall","stream","small","bridge"]))
    for r in [idx,*writers.values()]:
        require(r["commit"]==LOCK and r["pre_run_bundle_sha256"]==bundle,"lock")
    require(idx["chart"]==digest(load(Path("stream/evidence"),"anchors"))
            and idx["panel"]==digest(games()),"inputs")
    old = load(CALIBRATION,"smol")
    require(old["books"]==digest(dictionaries("test")),"calibration")
    for k,d in writers.items():
        prior = old if k=="donor" else d["calibration"]
        require(d["key"]==k and d["books"]==digest(fresh()) and d["prior"]==digest(prior)
                and idx["teachers"][k]==digest(d),"writer")
        for src in (d,prior):
            require(len(src["scores"])==N and all(len(b)==6 and all(len(view)==3 and
                    all(len(m)==4 and all(len(r)==4 and all(map(math.isfinite,r)) for r in m)
                        for m in view) for view in b) for b in src["scores"]),"scores")
        # Rebuild the same offset in a second order from six-view means.
        gaps = []
        for b in prior["scores"]:
            for m in average(b):
                diag = sum(m[i][i] for i in range(4))
                gaps.append(diag/4-(sum(map(sum,m))-diag)/12)
        require(offset(prior["scores"])==d["correction"] and
                abs(mean(gaps)-d["correction"])<1.e-10,"offset")
    return idx,writers


def assignments(book, writers, i):
    tables = {}
    for k,d in writers.items():
        mats = average(d["scores"][i])
        tables[k] = [best(m) for m in mats]
        adjusted = [best([[v-d["correction"]*(r==c) for c,v in enumerate(row)]
                          for r,row in enumerate(m)]) for m in mats]
        tables[k+"_fixed"] = tables[k+"_table"] = adjusted
        for a in (k,k+"_fixed"):
            b = book["banks"][a]
            require(b["table"]==tables[a] and b["witnesses"]==[tables[a]],"trace")
        action = [[[int(x==j) for j in range(4)] for x in p] for p in adjusted]
        require(adjusted==book["tables"][k] and action==book["actions"][k+"_table"],"table")
    for k in ARMS:
        lane = book["lanes"][book["refs"][k]]
        require(book["actions"][k]==book["actions"][lane],"lane")
    return tables


def tests(rows):
    contrasts = {}
    pairs = [("donor_fixed","donor"),("self_fixed","self"),("donor_fixed","self_fixed")]
    for k in ("move","answer"):
        extra = [(s+"_fixed",s+"_table") for s in SOURCES] if k=="answer" else []
        for a,b in pairs+extra:
            scores = [(r[k][a],r[k][b]) for r in rows]
            changes = [sum(x)-sum(y) for x,y in scores]
            gains = sum(i>j for x,y in scores for i,j in zip(x,y,strict=True))
            losses = sum(i<j for x,y in scores for i,j in zip(x,y,strict=True))
            wins,defeats = sum(d>0 for d in changes),sum(d<0 for d in changes)
            n = wins+defeats
            p = min(1.,2*sum(math.comb(n,i) for i in range(min(wins,defeats)+1))/2**n)
            contrasts[k+"."+a+"."+b] = dict(net=sum(changes),gains=gains,losses=losses,
                                            wins=wins,defeats=defeats,ties=len(rows)-n,p=p)
    require(len(contrasts)==8,"family")
    adjusted = 0.
    for i,r in enumerate(sorted(contrasts.values(),key=lambda x:x["p"])):
        adjusted = min(1.,max(adjusted,r["p"]*(8-i)))
        r.update(holm=adjusted,passed=adjusted<.05 and r["net"]>0)
    claims = {a+"_vs_"+b:all(contrasts[k+"."+a+"."+b]["passed"] for k in ("move","answer"))
              for a,b in pairs}
    for s in SOURCES:
        claims[s+"_geometry"] = contrasts["answer."+s+"_fixed."+s+"_table"]["passed"]
    return contrasts,claims


def summarize(folder):
    idx,writers = get_inputs(folder)
    totals,gates,notes,selection = [defaultdict(Counter) for _ in range(4)]
    rows = []
    for i,g in enumerate(games()):
        book = load(folder,f"book-{i:02d}")
        require(book["index"]==i,"index")
        truth,exact = reference(g)
        assigned = assignments(book,writers,i)
        rows.append(score_history(book,g,truth,exact,ARMS,assigned,[],totals,gates,notes,selection))
        for arm in ARMS:
            for pred,target in zip(response_map(book["actions"][arm]),exact,strict=True):
                for src,(x,y) in enumerate(zip(pred,target,strict=True)):
                    group = "stay" if y==src else "change"
                    gates[arm][group+"_n"] += 1
                    gates[arm][group+"_correct"] += int(x==y)
    for row in totals.values():
        require(row["n"]==4*N,"sample count")
        row["mean_nll"] = row.pop("nll")/row["n"]
    contrasts,claims = tests(rows)
    return dict(index=idx,offsets={k:v["correction"] for k,v in writers.items()},
                answers=totals,selection=selection,gates=gates,states=notes,
                tests=contrasts,claims=claims,books=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--replay",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=summarize(args.folder)
    if args.save:
        save(args.folder,"summary",result)
    require(load(args.folder,"summary")==result,"summary")
    if args.replay:
        require(summarize(args.replay)==result,"replay score")
        for f in FILES:
            require((args.folder/(f+".json")).read_bytes()==
                    (args.replay/(f+".json")).read_bytes(),"replay "+f)
    print(result["claims"])
    for k in ("native",*ARMS):
        print(k,result["gates"].get(k,{}).get("correct"),
              *(result["answers"][x+"."+k]["correct"] for x in KINDS))
