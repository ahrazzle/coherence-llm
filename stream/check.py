"""Independent score reconstruction. No weights, model, geometry package or NumPy needed."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import math
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent/"small"), str(HERE.parent/"bridge")])
from cases import ROOMS, PERMS, apply, books, digest, split_seals, require
from scenes import BLOCK, SINK, K, MODES, scenes, check_splits
from score_results import load, save, sha, score_one, parse

LOCK = "69c61b665f8ec31387a0c438f1f0ec7e05c03155"
EVIDENCE = Path("stream/evidence")
N = 16
ALIGNED = "rebase.aligned"
REFRESH = "rebase.refresh"
TESTS = [(ALIGNED, k) for k in (
    "rebase.native", "dense.bare", "dense.native", "dense.aligned", "fold.aligned",
    "rebase.end_only", "rebase.permuted", "rebase.local", "rebase.table", "rebase.muted",
    "rebase.pinned")] + [(REFRESH, k) for k in ("rebase.neutral", "rebase.scrambled", ALIGNED)]


def paired(rows):
    result = {}
    for a,b in TESTS:
        left = [r[a] for r in rows]
        right = [r[b] for r in rows]
        diffs = [sum(x)-sum(y) for x,y in zip(left,right,strict=True)]
        gains = sum(k>j for x,y in zip(left,right) for k,j in zip(x,y))
        losses = sum(k<j for x,y in zip(left,right) for k,j in zip(x,y))
        w,l = sum(d>0 for d in diffs),sum(d<0 for d in diffs)
        n = w+l
        p = min(1., 2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
        result[a+" vs "+b] = dict(wins=w,ties=len(rows)-n,defeats=l,net=sum(diffs),
                                   gains=gains,losses=losses,p=p)
    adj = 0.
    for i,row in enumerate(sorted(result.values(),key=lambda v:v["p"])):
        adj = min(1., max(adj, row["p"]*(len(result)-i)))
        row.update(holm=adj,positive=adj<.05 and row["net"]>0)
    return result


def peak(row):
    require(len(row)==4 and all(map(math.isfinite,row)), "bad state")
    return max(range(4),key=row.__getitem__)


def assignments(views):
    require(len(views)==2,"two presentations")
    tables=[]
    for a,b in zip(*views,strict=True):
        m=[[(x+y)/2 for x,y in zip(u,v,strict=True)] for u,v in zip(a,b,strict=True)]
        require(len(m)==4 and all(len(r)==4 and all(map(math.isfinite,r)) for r in m),"scores")
        tables.append(list(max(PERMS,key=lambda p:math.fsum(m[i][p[i]] for i in range(4)))))
    return tables


def check_index(folder):
    idx=load(folder,"index")
    seal=sha(subprocess.check_output(["git","archive",LOCK,"stream","small","bridge"]))
    require(idx["commit"]==LOCK and idx["pre_run_bundle_sha256"]==seal,"commit")
    split_seals()
    require(idx["cases"]==N and idx["split"]=="test" and idx["panels"]==check_splits(),"split")
    anchors=load(folder,"anchors")
    require(anchors["commit"]==LOCK and anchors["pre_run_bundle_sha256"]==seal and
            idx["anchors"]==sha((folder/"anchors.json").read_bytes()),"anchors")
    require(len(anchors["values"])==45 and all(len(v)==320 and all(map(math.isfinite,v))
                                              for v in anchors["values"]),"anchor rows")
    writer=load(Path("small/evidence"),"donor")
    require(digest(writer)==idx["writer"] and writer["books"]==digest(books("test")),"teacher")
    return idx,writer["scores"]


def record_score(group,truth,counter,words):
    scored=[score_one(y,t) for y,t in zip(group,truth,strict=True)]
    hits=[e["hit"] for e in scored]
    tokens=[e["word"] for e in scored]
    words.update(tokens)
    counter.update(count=len(scored),correct=sum(hits),
                   both=sum(hits[j]*hits[j+2] for j in range(2)),
                   changed=sum(tokens[j]!=tokens[j+2] for j in range(2)),
                   restricted=sum(e["restricted"] for e in scored),
                   inside=sum(e["inside"] for e in scored),
                   nll=sum(e["nll"] for e in scored))
    return hits


def record_state(r,mode,game,starts,book,table,states):
    n=len(game["routes"][0])
    require(len(r["evidence"])==n,"move count")
    for i,step in enumerate(r["evidence"]):
        where="cold" if mode!="dense" and i==1 else "hot"
        require(step["source"]==where and len(step["delta"])==4 and
                all(math.isfinite(v) and v>1.e-6 for v in step["delta"]),"write/read")
    for arm in MODES[mode][1:]:
        counts=states[mode+"."+arm]
        for j in range(4):
            lane=MODES[mode].index(arm)*4+j
            route=game["routes"][j//2]
            start=ROOMS.index(starts[game["names"][j%2]])
            prior=start
            for i,step in enumerate(r["evidence"]):
                info=step["log"][lane-4]
                require(info["lane"]==lane,"lane")
                source,val=peak(info["source"]),peak(info["mixture"])
                counts["writes"]+=1
                counts["step_truth"]+=int(val==apply(book["table"],route[:i+1],start))
                counts["step_donor"]+=int(val==apply(table,route[:i+1],start))
                tag=("start","after_gap","third_input")[i]
                counts[tag+"_matches"]+=int(source==prior)
                counts[tag+"_n"]+=1
                prior=val
            truth=apply(book["table"],route,start)
            donor=apply(table,route,start)
            counts.update(final_n=1,final_truth=int(prior==truth),final_donor=int(prior==donor))
            if mode=="rebase" and arm=="aligned":
                read=peak(r["recall"]["aligned"]["source"][j])
                wrong=peak(r["recall"]["permuted"]["source"][j])
                require(wrong==(read+1)%4,"wrong reminder mapping")
                counts.update(cold_same=int(read==prior),cold_truth=int(read==truth),
                              cold_donor=int(read==donor))
                for k in ("aligned","pinned","muted","refresh","neutral","scrambled"):
                    out=r["delayed"][k]
                    word=out[j]["word"].strip().lower()
                    counts[k+"_copies_cold"]+=int(word==ROOMS[read])
                    counts[k+"_prefers_cold"]+=int(peak(out[j]["scores"])==read)
                    if k=="scrambled":
                        counts["scrambled_follows_shift"]+=int(word==ROOMS[wrong])


def record_cache(r,mode,counts,storage):
    m=r["metrics"]
    require(m["hot"]+m["blocks"]*BLOCK==m["sequence"] and
            m["slot"]==r["evidence"][-1]["slot"],"cache")
    length=str(m["sequence"])
    current=dict(single_bytes=m["single_bytes"],hot=m["hot"],blocks=m["blocks"],
                 logical_stock=m["sequence"]*2*30*3*64*4)
    require(storage[mode].setdefault(length,current)==current,"storage shape")
    if mode=="dense":
        require(m["blocks"]==0 and m["stock_error"]<.01 and m["intermediate_delta"]==0,"dense")
        require([e["token"] for e in r["delayed"]["stock"]]==
                [e["token"] for e in r["delayed"]["native"]],"stock top token")
        return
    require(m["blocks"]*BLOCK>m["slot"]-SINK and m["blocks"]>K,"cold last")
    for tag,info in r["restores"].items():
        expected=m["lanes"] if tag=="radar" else 4
        require(info["calls"]==30 and info["per_sample"]==30*3*20 and
                len(info["hits"])==expected and info["slots"]==expected*info["per_sample"]*K,
                "restore count")
        if tag=="pinned":
            require(all(x==info["per_sample"] for x in info["hits"]),"pinned misses")
        names=MODES[mode] if tag=="radar" else [tag]
        for i,arm in enumerate(names):
            sl=slice(i*4,i*4+4)
            counts[mode+"."+arm].update(hits=sum(info["hits"][sl]),possible=4*info["per_sample"],
                                          last=sum(info["at_last"][sl]),last_possible=4*30*3)


def summarize(folder):
    index,scores=check_index(folder)
    games=scenes("test")[:N]
    states,attention=defaultdict(Counter),defaultdict(Counter)
    storage=defaultdict(dict)
    totals,words=defaultdict(Counter),defaultdict(Counter)
    worlds=[]
    memory=Counter()
    max_error=Counter()
    labels=Counter()
    accuracy=[]
    books_used=books("test")[:N]
    for i,(game,book) in enumerate(zip(games,books_used,strict=True)):
        world=load(folder,f"world-{i:02d}")
        require(world["index"]==i and set(world["results"])==set(MODES),"index")
        table=assignments(scores[i])
        require(table==world["bank"]["table"],"calibration")
        starts,answers=parse(game)
        truth=[v for a in answers for v in a[:2]]
        labels.update(truth)
        require(all(truth[j]==ROOMS[apply(book["table"],game["routes"][j//2],
                    ROOMS.index(starts[game["names"][j%2]]))] for j in range(4)),"labels")
        for name,text in zip(game["names"],world["memory"]["recalled"],strict=True):
            require(text in game["facts"],"record")
            memory.update(reads=1,hits=int(text.startswith("Traveler "+name+" ")))
        memory["page_bytes"]+=world["memory"]["archive_bytes"]
        memory["operations_bytes"]+=len(bytes.fromhex(world["bank"]["vault"]))
        for inferred,actual in zip(table,book["table"],strict=True):
            memory.update(transitions=4,matched=sum(x==y for x,y in zip(inferred,actual)))
        donor=[ROOMS[apply(table,route,ROOMS.index(starts[name]))]
               for route in game["routes"] for name in game["names"][:2]]
        memory["donor_destinations"]+=sum(x==y for x,y in zip(truth,donor))
        trial={}
        for mode,r in world["results"].items():
            record_state(r,mode,game,starts,book,table,states)
            record_cache(r,mode,attention,storage)
            m=r["metrics"]
            max_error[mode]=max(max_error[mode],m["intermediate_delta"])
            max_error["stock_color_logits"]=max(max_error["stock_color_logits"],m.get("stock_error",0.))
            for moment in ("immediate","delayed"):
                keys=set(MODES[mode])|{"end_only"}
                if moment=="delayed":
                    if mode=="dense":
                        keys.update(("bare","stock"))
                    if mode=="rebase":
                        keys.update(("pinned","muted","refresh","scrambled","neutral"))
                require(set(r[moment])==keys,"arm mismatch")
                for arm,raw in r[moment].items():
                    name=mode+"."+arm
                    key=moment+"."+name
                    hits=record_score(raw,truth,totals[key],words[key])
                    if moment=="delayed":
                        trial[name]=hits
        accuracy.append(trial)
        worlds.append(dict(i=i,route=game["routes"][0],truth=truth,donor=donor,
                           shared=len(set(starts.values()))<4,
                           hits={k:sum(v) for k,v in trial.items()}))
    for k,t in totals.items():
        require(t["count"]==4*N,"missing trials")
        t["mean_nll"]=t.pop("nll")/t["count"]
    return dict(index=index,worlds=worlds,contrasts=paired(accuracy),results=totals,
                words=words,labels=labels,states=states,selection=attention,storage=storage,
                max_absolute_error=max_error,records=memory)


def compare(folder,ref):
    keys=["index","anchors"]+[f"world-{i:02d}" for i in range(N)]
    for k in keys:
        require((folder/(k+".json")).read_bytes()==(ref/(k+".json")).read_bytes(),k+" replay")
    return sum((ref/(k+".json")).stat().st_size for k in keys)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--replay",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    summary=summarize(args.folder)
    if args.save:
        save(args.folder,"summary",summary)
    require(summary==load(args.folder,"summary"),"score reconstruction")
    if args.replay:
        require(summarize(args.replay)==summary,"replay summary")
        print("Identical bytes",compare(args.replay,args.folder))
    print("All scores verified",len(summary["contrasts"]),"paired tests")
    for k,r in sorted(summary["results"].items()):
        print(k,r["correct"],r["restricted"],r["inside"],round(r["mean_nll"],3))
