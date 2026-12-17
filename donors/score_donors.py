"""Recompute all paired endpoints and gate assignments using only Python and Git."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parent.parent
sys.path.extend(str(BASE/s) for s in ("small","bridge","recall"))
from protocol import ARMS, DONORS, N, dictionaries, digest, panel, require, splits
from cases import ROOMS, PERMS
from score_recall import reference, peak, grade
from score_results import load, save, sha
from panel import KINDS, questions

LOCK="4aaa004a08c1a498448c74516a541d7912cc94c8"
EVIDENCE=Path("donors/evidence")
BASELINES=tuple(k for k in ARMS if k!="pooled")
FILES=["index",*DONORS]+[f"book-{i:02d}" for i in range(N["test"])]


def check(folder):
    idx=load(folder,"index")
    teachers={k:load(folder,k) for k in DONORS}
    bundle=sha(subprocess.check_output(["git","archive",LOCK,"donors","recall","stream","small","bridge"]))
    for x in [idx,*teachers.values()]:
        require(x["commit"]==LOCK and x["pre_run_bundle_sha256"]==bundle and x["split"]=="test","lock")
    require(idx["panels"]==splits() and idx["chart"]==digest(load(Path("stream/evidence"),"anchors")),
            "inputs")
    for k,t in teachers.items():
        require(t["name"]==k and idx["teachers"][k]==digest(t) and
                t["books"]==digest(dictionaries("test")) and len(t["scores"])==N["test"],"teacher")
    return idx,teachers


def best(matrix):
    return list(max(PERMS,key=lambda p:math.fsum(matrix[j][p[j]] for j in range(4))))


def average(arrays):
    return [[[sum(row[g][s][t] for row in arrays)/len(arrays) for t in range(4)]
             for s in range(4)] for g in range(3)]


def inputs(samples):
    for all_views in samples.values():
        require(len(all_views)==6 and all(len(v)==3 and len(m)==4 and
                len(x)==4 and all(map(math.isfinite,x))
                for v in all_views for m in v for x in m),"views")
    means={k:average(samples[k][:2]) for k in DONORS}
    means["mean"]=average(list(means.values()))
    for k in DONORS:
        means[k+"6"]=average(samples[k])
    tables={k:[best(m) for m in a] for k,a in means.items()}
    votes=[[[sum(tables[k][g][s]==t for k in DONORS) for t in range(4)]
            for s in range(4)] for g in range(3)]
    tables["vote"]=[best(m) for m in votes]
    return tables


def response_map(actions):
    # E_i minus the common center is exactly the contrast used before an action.
    result=[]
    for m in actions:
        require(len(m)==4 and all(len(row)==4 and all(map(math.isfinite,row)) for row in m),"action")
        center=[math.fsum(col)/4 for col in zip(*m,strict=True)]
        result.append([peak([v-c for v,c in zip(row,center)]) for row in m])
    return result


def verify_bank(w,assigned):
    for arm,table in assigned.items():
        if arm=="vote":
            require(table==w["vote"],"vote")
        else:
            b=w["banks"][arm]
            require(table==b["table"] and b["witnesses"]==[table],arm)
    bank=w["banks"]["pooled"]
    require(bank["witnesses"]==[assigned[k] for k in DONORS] and
            bank["table"]==assigned["mean"],"pooled witnesses")
    weights=bank["weights"]
    require(len(weights)==3 and all(math.isfinite(x) and x>=0 for x in weights)
            and sum(weights)>0,"coherence weights")
    a=w["actions"]
    require(a["action_mean"]==average([a[k] for k in DONORS]),"action mean")
    require(a["vote"]==[[[int(c==i) for c in range(4)] for i in p] for p in assigned["vote"]],
            "vote actions")
    for k in ARMS:
        require(a[k]==a[w["lanes"][w["refs"][k]]],"wrong duplicate lane")
    return [x/sum(weights) for x in weights]


def paired(books):
    results={}
    for group in ("move","answer"):
        for k in BASELINES:
            pairs=[(r[group]["pooled"],r[group][k]) for r in books]
            diffs=[sum(a)-sum(b) for a,b in pairs]
            w=sum(x>0 for x in diffs)
            l=sum(x<0 for x in diffs)
            n=w+l
            p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
            gains=sum(x>y for a,b in pairs for x,y in zip(a,b,strict=True))
            losses=sum(x<y for a,b in pairs for x,y in zip(a,b,strict=True))
            results[group+"."+k]=dict(net=sum(diffs),gains=gains,losses=losses,wins=w,
                                     defeats=l,ties=len(books)-n,p=p)
    require(len(results)==18,"family")
    holm=0.
    for i,r in enumerate(sorted(results.values(),key=lambda x:x["p"])):
        holm=min(1.,max(holm,r["p"]*(len(results)-i)))
        r.update(holm=holm,passed=r["net"]>0 and holm<.05)
    def beats(names):
        return all(results[end+"."+k]["passed"] for k in names for end in ("move","answer"))
    singles=beats(DONORS)
    equal=singles and beats([k+"6" for k in DONORS])
    return results,dict(smol=beats(["smol"]),singles=singles,matched=equal,
                        specific=equal and beats(["vote","mean","action_mean"]))


def agreement(predictions,actual,counters):
    for g,gate in enumerate(actual):
        for i,truth in enumerate(gate):
            preds=[predictions[d][g][i] for d in DONORS]
            group={1:"unanimous",2:"majority",3:"split"}[len(set(preds))]
            out=counters[group]
            out["n"]+=1
            out["any_right"]+=truth in preds
            out["all_right"]+=all(x==truth for x in preds)
            for arm,table in predictions.items():
                out[arm]+=table[g][i]==truth
            pooled=predictions["pooled"][g][i]
            out["new_correct"]+=pooled==truth and truth not in preds
            out["lost_unanimous"]+=pooled!=truth and all(x==truth for x in preds)


def states(w,g,truth,arm,row):
    lane=w["lanes"][w["refs"][arm]]
    prev=truth[0]
    for i,(s,gate) in enumerate(zip(w["steps"],g["path"],strict=True)):
        require(s["order"]==g["orders"][i+1] and s["gate"]==gate,"step order")
        require(not i or s["tiers"]==["cold"]*4,"missing intermediate fold")
        nxt=[None]*4
        for r,j in enumerate(s["order"]):
            log=s["log"][lane]
            nxt[j]=ROOMS[peak(log["mixture"][r])]
            row.update(steps=1,read_same=int(ROOMS[peak(log["source"][r])]==prev[j]),
                       write_true=int(nxt[j]==truth[i+1][j]))
        prev=nxt
    cold=[None]*4
    for i,j in enumerate(w["steps"][-1]["order"]):
        pos=w["steps"][-1]["slots"][i]
        require(pos-4<16*w["blocks"],"hot final")
        note=w["notes"][lane]
        cold[j]=ROOMS[peak(note["source"][i])]
        row.update(final_n=1,final_truth=int(prev[j]==truth[-1][j]),
                   retained=int(cold[j]==prev[j]),cold_truth=int(cold[j]==truth[-1][j]))
    return cold


def one(w,g,samples,totals,gate_counts,notes,selection,agreement_counts):
    truth,exact=reference(g)
    assigned=inputs(samples)
    weights=verify_bank(w,assigned)
    return score_history(w,g,truth,exact,ARMS,assigned,weights,totals,gate_counts,notes,
                         selection,agreement_counts)


def score_history(w,g,truth,exact,arms,assigned,weights,totals,gate_counts,notes,
                  selection,agreement_counts=None):
    predictions={k:response_map(w["actions"][k]) for k in arms}
    if agreement_counts is not None:
        agreement(predictions,exact,agreement_counts)
    move={}
    cold={}
    for arm in arms:
        table=predictions[arm]
        move[arm]=[int(x==y) for a,b in zip(table,exact,strict=True) for x,y in zip(a,b,strict=True)]
        count=gate_counts[arm]
        count.update(n=12,correct=sum(move[arm]),perfect=sum(a==b for a,b in zip(exact,table)),
                     bijections=sum(len(set(t))==4 for t in table))
        if arm in assigned:
            count["assigned_correct"]+=sum(x==y for a,b in zip(assigned[arm],exact)
                                            for x,y in zip(a,b))
        cold[arm]=states(w,g,truth,arm,notes[arm])
    predictions_by_query={}
    selected={}
    actual=[truth[-1][q] for q in g["queries"]]
    for kind in KINDS:
        group=w["queries"][kind]
        require(group["prompts"]==questions(g,kind) and group["choices"]==list(map(peak,group["similarity"])),
                "routing")
        chosen=[w["steps"][-1]["order"][i] for i in group["choices"]]
        selected[kind]=chosen
        selection[kind].update(n=4,correct=sum(x==y for x,y in zip(chosen,g["queries"],strict=True)))
        answers={}
        for arm in ("native",)+arms:
            lane=w["lanes"][w["refs"][arm]] if arm!="native" else arm
            out=totals[kind+"."+arm]
            words=[]
            for j,(r,t) in enumerate(zip(group["answers"][lane],actual,strict=True)):
                word,metrics=grade(r,t)
                words.append(word)
                out.update(metrics)
                if arm!="native":
                    c=cold[arm][chosen[j]]
                    out.update(copied=int(word==c),selected_true=int(c==t))
            answers[arm]=words
        predictions_by_query[kind]=answers
    hits={a:[int(x==y) for x,y in zip(words,actual,strict=True)]
          for a,words in predictions_by_query["name"].items()}
    return dict(index=w["index"],weights=weights,move=move,answer=hits,truth=actual,
                predicted=predictions_by_query,selected=selected,cold=cold)


def summarize(folder):
    idx,teachers=check(folder)
    totals,gates,notes,selection,grouped=[defaultdict(Counter) for _ in range(5)]
    rows=[]
    weights=defaultdict(list)
    for i,g in enumerate(panel("test")):
        w=load(folder,f"book-{i:02d}")
        require(w["index"]==i,"index")
        row=one(w,g,{k:t["scores"][i] for k,t in teachers.items()},
                totals,gates,notes,selection,grouped)
        rows.append(row)
        for k,v in zip(DONORS,row["weights"],strict=True):
            weights[k].append(v)
    for row in totals.values():
        require(row["n"]==4*N["test"],"sample count")
        row["mean_nll"]=row.pop("nll")/row["n"]
    tests,claims=paired(rows)
    return dict(index=idx,books=rows,answers=totals,gates=gates,states=notes,tests=tests,
                claims=claims,selection=selection,agreement=grouped,
                weights={k:dict(mean=sum(v)/len(v),positive=sum(x>0 for x in v)) for k,v in weights.items()})


def compare(folder,other):
    size=0
    for key in FILES:
        raw=(folder/(key+".json")).read_bytes()
        require(raw==(other/(key+".json")).read_bytes(),key+" replay")
        size+=len(raw)
    return size


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--replay",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    summary=summarize(args.folder)
    if args.save:
        save(args.folder,"summary",summary)
    require(summary==load(args.folder,"summary"),"summary")
    if args.replay:
        require(summary==summarize(args.replay),"replay summary")
        print("Identical bytes",compare(args.folder,args.replay))
    print("Verified",summary["claims"])
    for arm in ARMS:
        print(arm,summary["gates"][arm]["correct"],
              *(summary["answers"][kind+"."+arm]["correct"] for kind in KINDS))
