"""Standard-library replay of task truth, selection, greedy answers and book-level tests."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import math
import re
import subprocess
import sys

BASE=Path(__file__).resolve().parent.parent
sys.path.extend([str(BASE/"small"),str(BASE/"bridge")])
from cases import GATES, ROOMS, PERMS, digest, require
from panel import COUNTS, ARCHIVE, ARMS, KINDS, dictionaries, questions, scenes, seals
from score_results import load, save, sha

EVIDENCE=Path("recall/evidence")
LOCK="ea5342d00a17bde7b73ac4aa3f264cec60e010f6"
N=COUNTS["test"]
CONTRASTS={"person":("literal","continuous","raw"),
           "answer":("neutral","other_question","literal","raw","continuous",
                     "embedding","table","local","stale","native","ambient")}


def checked(folder):
    index=load(folder,"index")
    teacher=load(folder,"donor")
    bundle=sha(subprocess.check_output(["git","archive",LOCK,"recall","stream","small","bridge"]))
    for row in index,teacher:
        require(row["commit"]==LOCK and row["split"]=="test" and
                row["pre_run_bundle_sha256"]==bundle,"source")
    require(index["panels"]==seals() and index["teacher"]==digest(teacher) and
            index["chart"]==sha(Path(ARCHIVE).read_bytes()),"inputs")
    require(teacher["books"]==digest(dictionaries("test")) and len(teacher["scores"])==N,"donor")
    return index,teacher["scores"]


def reference(g):
    rows=re.findall(r"Traveler (\w+) the (\w+) starts in (\w+)\.","".join(g["facts"]))
    rules={(a,b):c for a,b,c in re.findall(r"The (\w+) gate takes (\w+) to (\w+)\.",g["rules"])}
    require(len(rows)==4 and len(rules)==12,"incomplete printed story")
    names=[n for n,r,c in rows]
    require(names==g["names"] and [r for n,r,c in rows]==[s.split()[0] for s in g["roles"]],"people")
    states=[[c for n,r,c in rows]]
    for gate in g["path"]:
        states.append([rules[GATES[gate],c] for c in states[-1]])
    return states,[[ROOMS.index(rules[gate,c]) for c in ROOMS] for gate in GATES]


def assignment(views):
    tables=[]
    for x,y in zip(*views,strict=True):
        scores=[[(a+b)/2 for a,b in zip(u,v,strict=True)] for u,v in zip(x,y,strict=True)]
        require(len(scores)==4 and all(len(t)==4 and all(map(math.isfinite,t)) for t in scores),
                "teacher shapes")
        tables.append(list(max(PERMS,key=lambda p:math.fsum(scores[i][p[i]] for i in range(4)))))
    return tables


def peak(v):
    require(len(v)==4 and all(map(math.isfinite,v)),"scores")
    return max(range(4),key=v.__getitem__)


def phrase(pieces,stop):
    text="".join(pieces).strip().lower()
    if not stop:
        return None
    match=re.fullmatch(r""":?\s*["'“‘]?(?:the )?(blue|green|red|white)(?: room)?["'”’]?[.!?]?["'”’]?(?:<\|[^>]+\|>)?""",text)
    return match.group(1) if match else None


def grade(row,truth):
    parts=row["pieces"]
    require(len(row["tokens"])==len(parts) and 1<=len(parts)<=5,"generation length")
    stop=any(c in parts[-1] for c in (".","!","?","\n","<|"))
    require(row["stop"]==stop and (stop or len(parts)==5),"stop")
    answer=phrase(parts,stop)
    nll=row["log_z"]-row["scores"][ROOMS.index(truth)]
    require(math.isfinite(nll) and nll>=-1.e-5,"log probability")
    return answer,dict(correct=int(answer==truth),first=int(parts[0].strip().lower()==truth),
                       restricted=int(ROOMS[peak(row["scores"])]==truth),
                       valid=int(answer is not None),terminated=int(stop),n=1,nll=nll)


def contrasts(books):
    tests={}
    for kind,arms in CONTRASTS.items():
        for arm in arms:
            pairs=[(r[kind]["automatic"],r[kind][arm]) for r in books]
            changes=[sum(a)-sum(b) for a,b in pairs]
            gains=sum(x>y for a,b in pairs for x,y in zip(a,b,strict=True))
            losses=sum(x<y for a,b in pairs for x,y in zip(a,b,strict=True))
            w=sum(x>0 for x in changes)
            l=sum(x<0 for x in changes)
            n=w+l
            p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
            tests[kind+"."+arm]=dict(gains=gains,losses=losses,wins=w,ties=len(changes)-n,
                                      defeats=l,net=sum(changes),p=p)
    require(len(tests)==14,"family")
    adjusted=0.
    for i,r in enumerate(sorted(tests.values(),key=lambda r:r["p"])):
        adjusted=min(1.,max(adjusted,r["p"]*(len(tests)-i)))
        r.update(holm=adjusted,positive=adjusted<.05 and r["net"]>0)
    return tests


def selections(group,steps,g,kind):
    require(group["prompts"]==questions(g,kind) and set(group["refs"])==set(ARMS),"questions")
    people=steps[-1]["order"]
    ranks={k:list(map(peak,rows)) for k,rows in group["signals"].items()}
    ranks["raw"]=ranks.pop("focused")
    ranks["continuous"]=ranks.pop("lifted")
    ranks["embedding"]=list(map(peak,group["embedding"]))
    ranks["address"]=[people.index(q) for q in g["queries"]]
    ranks["literal"]=[next((i for i,j in enumerate(people)
                      if g["names"][j] in q[:-1].split() or g["roles"][j].split()[0] in q[:-1].split()),3)
                      for q in group["prompts"]]
    require(group["literal"]==ranks["literal"],"literal fallback")
    a=ranks["automatic"]
    ranks["other_question"]=a[1:]+a[:1]
    ranks["table"]=ranks["local"]=a
    ranks["stale"]=[steps[-2]["order"].index(people[i]) for i in a]
    for label,refs in group["refs"].items():
        require(len(refs)==4,"responses")
        step=steps[-2 if label=="stale" else -1]
        for j,i in enumerate(refs):
            pos=step["slots"][ranks[label][j]] if label in ranks else None
            lane={"native":0,"table":2,"local":3}.get(label,1)
            require(group["plan"][i]==[j,lane,pos,label not in ("ambient","native")],"fork")
    return ranks


def writing(w,g,states,exact,views,log):
    table=assignment(views)
    require(w["bank"]["table"]==table,"inferred table")
    log["terms"].update(matched=sum(x==y for a,b in zip(table,exact) for x,y in zip(a,b)),n=12)
    donor=[ROOMS.index(c) for c in states[0]]
    previous={label:donor for label in ("aligned","table","local")}
    for step,(gate,s) in enumerate(zip(g["path"],w["steps"],strict=True)):
        require(s["order"]==g["orders"][step+1],"event order")
        require(not step or s["sources"]==["cold"]*4,"cold transition")
        donor=[table[gate][c] for c in donor]
        for label,entry in s["evidence"].items():
            write=[None]*4
            for k,j in enumerate(s["order"]):
                source=peak(entry["source"][k])
                write[j]=peak(entry["mixture"][k])
                log[label].update(read_same=int(source==previous[label][j]),writes=1,
                                  step_truth=int(ROOMS[write[j]]==states[step+1][j]),
                                  step_donor=int(write[j]==donor[j]))
            previous[label]=write
    log["terms"]["donor_answers"]+=sum(ROOMS[v]==t for v,t in zip(donor,states[-1]))
    for label,row in previous.items():
        log[label].update(final_n=4,final_truth=sum(ROOMS[v]==t for v,t in zip(row,states[-1])),
                          final_donor=sum(a==b for a,b in zip(row,donor)))
    notes={}
    for note in w["notes"]:
        if note["slot"] is None:
            continue
        key=(note["lane"],note["slot"])
        notes[key]=ROOMS[peak(note["source"])]
    last=w["steps"][-1]
    for i,pos in enumerate(last["slots"]):
        require(pos-4<16*w["cache"][1],"hot final")
        color=notes[1,pos]
        log["aligned"].update(cold_same=int(color==ROOMS[previous["aligned"][last["order"][i]]]),
                              cold_truth=int(color==states[-1][last["order"][i]]))
    return notes


def summarize(folder):
    index,teacher=checked(folder)
    totals=defaultdict(Counter)
    routes=defaultdict(Counter)
    memory=defaultdict(Counter)
    tags=Counter()
    descriptions=defaultdict(Counter)
    worlds=[]
    examples=[]
    shapes={}
    for i,g in enumerate(scenes("test")):
        w=load(folder,f"book-{i:02d}")
        require(w["index"]==i and set(w["groups"])==set(KINDS),"book")
        states,exact=reference(g)
        notes=writing(w,g,states,exact,teacher[i],memory)
        shapes[str(w["cache"][0])]=w["cache"]
        for pair,recovered in zip(w["tag_ids"],w["recovered"],strict=True):
            tags.update(name=int(pair[0]==recovered[0]),occupation=int(pair[1]==recovered[1]),n=1)
        for kind in KINDS:
            group=w["groups"][kind]
            ranks=selections(group,w["steps"],g,kind)
            person={k:[int(a==b) for a,b in zip(values,ranks["address"],strict=True)]
                    for k,values in ranks.items() if k!="stale"}
            for arm,hits in person.items():
                routes[kind+"."+arm].update(n=4,correct=sum(hits))
            responses={}
            for label,refs in group["refs"].items():
                hits=[]
                counter=totals[kind+"."+label]
                for j,ref in enumerate(refs):
                    target=g["queries"][j]
                    truth=states[-1][target]
                    raw=group["answers"][ref]
                    answer,counts=grade(raw,truth)
                    hits.append(counts["correct"])
                    counter.update(counts)
                    _,lane,pos,_=group["plan"][ref]
                    if pos is not None:
                        state=notes[lane,pos]
                        counter.update(copied=int(answer==state),stored_true=int(state==truth))
                    if label=="automatic":
                        chosen=w["steps"][-1]["order"][ranks[label][j]]
                        found=chosen==target
                        counter.update(correct_found=int(found and answer==truth),
                                       correct_missed=int(not found and answer==truth))
                        if kind=="description":
                            role=g["roles"][target].split()[0]
                            descriptions[role].update(n=1,found=int(found),correct=counts["correct"])
                        examples.append(dict(book=i,kind=kind,question=group["prompts"][j],
                                             person=g["names"][target],role=g["roles"][target].split()[0],
                                             selected=g["names"][chosen],selected_role=g["roles"][chosen].split()[0],
                                             truth=truth,stored=state,generated="".join(raw["pieces"]),answer=answer))
                responses[label]=hits
            if kind=="description":
                worlds.append(dict(book=i,person=person,answer=responses))
    for row in totals.values():
        require(row["n"]==N*4,"panel size")
        row["mean_nll"]=row.pop("nll")/row["n"]
    tests=contrasts(worlds)
    passed=lambda keys:all(tests[k]["positive"] for k in keys)
    verdict=dict(person=passed(["person.literal"]),
                 benefit=passed(["answer.neutral","answer.other_question","answer.literal"]),
                 inverse=passed([c+"."+b for c in ("person","answer") for b in ("raw","continuous")]),
                 geometry=passed(["answer.table"]),alignment=passed(["answer.local"]))
    return dict(index=index,cache=shapes,tags=tags,writing=memory,routes=routes,
                answers=totals,comparisons=tests,criteria=verdict,books=worlds,
                descriptions=descriptions,examples=examples)


def replay(folder,other):
    keys=["index","donor"]+[f"book-{i:02d}" for i in range(N)]
    size=0
    for k in keys:
        data=(folder/(k+".json")).read_bytes()
        require(data==(other/(k+".json")).read_bytes(),k+" replay")
        size+=len(data)
    return size


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--save",action="store_true")
    p.add_argument("--replay",type=Path)
    args=p.parse_args()
    s=summarize(args.folder)
    if args.save:
        save(args.folder,"summary",s)
    require(s==load(args.folder,"summary"),"summary")
    if args.replay:
        require(summarize(args.replay)==s,"replay score")
        print("Identical bytes",replay(args.folder,args.replay))
    print("Verified",s["criteria"])
    for name in sorted(s["answers"]):
        print(name,s["routes"].get(name,{}).get("correct","-"),s["answers"][name]["correct"])
