"""Recreate held-out scores from all archived rows with Python's standard library."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess

from cases import ARMS, GATES, ROOMS, PERMS, books, games, digest, require, split_seals

LOCK = "bdc4d849d017c931e4a4039e3b1a2238539f1029"
EVIDENCE = Path("small/evidence")
FULL = "R1C1O1"
CONTROLS = ["large","self","table","reverse","decoy","identity","explicit"]
COMPARATORS = ["R0C0O0","large","R0C1O1","R1C0O1","R1C1O0","self","table","reverse","decoy"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(folder,key):
    name=key+".json"
    raw=(folder/name).read_bytes()
    require((folder/(name+".sha256")).read_text().split()==[sha(raw),name],key+" digest")
    return json.loads(raw)


def save(folder,key,obj):
    name=key+".json"
    raw=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    with (folder/name).open("xb") as out:
        out.write(raw)
    with (folder/(name+".sha256")).open("x") as out:
        out.write(sha(raw)+"  "+name+"\n")


def parse(game):
    """Reference answers come from the printed instructions, independently of any action matrices."""
    rules=re.findall(r"The (\w+) gate takes (\w+) to (\w+)\.",game["rules"])
    index={(g,x):y for g,x,y in rules}
    starts=dict(re.findall(r"Traveler (\w+) starts in (\w+)\.","".join(game["facts"])))
    require(len(index)==12 and len(starts)==4,"incomplete story")
    answers=[]
    for route in game["routes"]:
        loc=starts.copy()
        for g in route:
            loc={name:index[GATES[g],room] for name,room in loc.items()}
        answers.append([loc[n] for n in game["names"]])
    require(all(a!=b for a,b in zip(*answers)), "uninformative twin")
    return starts, answers


def score_one(y,truth):
    require(len(y["scores"])==4 and all(math.isfinite(z) for z in y["scores"]+[y["log_z"]]),
            "invalid response")
    word=y["word"].strip().lower()
    nll=y["log_z"]-y["scores"][ROOMS.index(truth)]
    require(nll>=-1.e-5, "log probability")
    return dict(word=word, hit=int(word==truth), nll=nll, inside=int(word in ROOMS),
                restricted=int(ROOMS[max(range(4),key=y["scores"].__getitem__)]==truth))


def contrasts(world_counts):
    out={}
    for name in COMPARATORS:
        diffs=[row[FULL]-row[name] for row in world_counts]
        wins=sum(d>0 for d in diffs)
        losses=sum(d<0 for d in diffs)
        n=wins+losses
        exact=min(1.,2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n)
        out[name]=dict(delta=sum(diffs),wins=wins,ties=len(diffs)-n,losses=losses,p=exact)
    running=0.
    for i,entry in enumerate(sorted(out.values(),key=lambda v:v["p"])):
        running=min(1.,max(running,entry["p"]*(len(out)-i)))
        entry["holm"]=running
        entry["positive"]=entry["delta"]>0 and running<.05
    return out


def audit_calibration(scores,bank,book):
    def joint(matrix):
        return max(PERMS,key=lambda p:math.fsum(matrix[i][p[i]] for i in range(4)))
    counts=Counter()
    require(len(scores)==2 and len(bank["weights"])==2,"views")
    for gate,truth in enumerate(book["table"]):
        for v,view in enumerate(scores):
            m=view[gate]
            require(all(len(row)==4 and all(map(math.isfinite,row)) for row in m),"calibration")
            guessed=joint(m)
            require(list(guessed)==bank["witnesses"][v][gate],"fit witness")
            counts[f"raw_{v}"]+=sum(max(range(4),key=row.__getitem__)==t
                                    for row,t in zip(m,truth,strict=True))
            counts[f"assigned_{v}"]+=sum(x==y for x,y in zip(guessed,truth))
        avg=[[(scores[0][gate][i][j]+scores[1][gate][i][j])/2 for j in range(4)]
             for i in range(4)]
        guessed=joint(avg)
        require(list(guessed)==bank["table"][gate],"mean table")
        counts["mean_assignment"]+=sum(x==y for x,y in zip(guessed,truth))
        counts["moves"]+=4
        counts["perfect_gates"]+=int(guessed==truth)
    counts["two_nonzero_weights"]+=int(min(bank["weights"])>0)
    counts["bytes"]+=len(bytes.fromhex(bank["vault"]))
    return counts


def summarize(folder):
    writer,reader,larger=[load(folder,key) for key in ("donor","small","large")]
    seal=sha(subprocess.check_output(["git","archive",LOCK,"bridge","small"]))
    for result in writer,reader,larger:
        require(result["source"]==LOCK and result["pre_run_bundle_sha256"]==seal,"lock")
        require(result["split"]=="test","held-out split")
    require(writer["books"]==digest(books("test")) and
            reader["seals"]==larger["seals"]==split_seals(),"split mismatch")
    arms=ARMS+CONTROLS
    totals={a:Counter() for a in arms}
    nll={a:[] for a in arms}
    starts=Counter()
    calibration={"donor":Counter(),"self":Counter()}
    worlds=[]
    for i,(game,book,small,big,src,own) in enumerate(zip(
        games("test"),books("test"),reader["rows"],larger["rows"],
        writer["scores"],reader["own_scores"],strict=True)):
        calibration["donor"].update(audit_calibration(src,small["bank"],book))
        calibration["self"].update(audit_calibration(own,small["self_bank"],book))
        truth,dest=parse(game)
        subset="shared" if len(set(truth.values()))<4 else "distinct"
        length="length"+str(len(game["routes"][0]))
        mem=small["memory"]
        starts["page_bytes"]+=mem["archive_bytes"]
        for j,name in enumerate(game["names"]):
            record=mem["recalled"][j]
            require(record=="" or record in game["facts"], "foreign page")
            starts["retrieved"]+=int(record.startswith("Traveler "+name+" "))
            starts["absent"]+=int(record=="")
            starts["count"]+=1
            for k,group in dict(**small["starts"],large=big["starts"]).items():
                starts[k]+=score_one(group[j],truth[name])["hit"]
        local={arm:[] for arm in arms}
        for v,answers in enumerate(dest):
            data=dict(**small["final"][v],large=big["final"][v])
            require(set(data)==set(arms),"arm mismatch")
            for arm in arms:
                group=[score_one(y,t) for y,t in zip(data[arm],answers,strict=True)]
                local[arm].append(group)
                for x in group:
                    totals[arm].update(correct=x["hit"],restricted=x["restricted"],inside=x["inside"],
                                       n=1,**{subset:x["hit"],length:x["hit"]})
                    nll[arm].append(x["nll"])
                totals[arm]["uniform"]+=int(len({x["word"] for x in group})==1)
        world={}
        for arm in arms:
            world[arm]=sum(x["hit"] for group in local[arm] for x in group)
            for a,b in zip(*local[arm]):
                totals[arm]["both"]+=a["hit"]*b["hit"]
                totals[arm]["changed"]+=int(a["word"]!=b["word"])
            for group,ref in zip(local[arm],local[FULL]):
                for x,y in zip(group,ref):
                    totals[arm]["fixed_by_full"]+=int(x["hit"]<y["hit"])
                    totals[arm]["broken_by_full"]+=int(x["hit"]>y["hit"])
        worlds.append(world)

    require(len(worlds)==32,"world count")
    for arm,t in totals.items():
        require(t["n"]==256 and t["distinct"]+t["shared"]==t["correct"] and
                t["length2"]+t["length3"]==t["correct"],"coverage")
        t["mean_nll"]=math.fsum(nll[arm])/t["n"]
        require(t["fixed_by_full"]-t["broken_by_full"]==totals[FULL]["correct"]-t["correct"],
                "net difference")
    switches={}
    for pos in (1,3,5):
        pairs=[(a,a[:pos]+"1"+a[pos+1:]) for a in ARMS if a[pos]=="0"]
        differences={a+" -> "+b:totals[b]["correct"]-totals[a]["correct"] for a,b in pairs}
        switches[FULL[pos-1]]=dict(mean_gain_pp=100*sum(differences.values())/1024,
                                    paired_deltas=differences)
    return dict(lock=LOCK,bundle=seal,worlds=worlds,arms=totals,switches=switches,
                calibration=calibration,starts=starts,contrasts=contrasts(worlds))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--folder",type=Path,default=EVIDENCE)
    ap.add_argument("--replay",type=Path)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=summarize(args.folder)
    if args.replay:
        for k in ("donor","small","large"):
            for suffix in (".json",".json.sha256"):
                name=k+suffix
                require((args.folder/name).read_bytes()==(args.replay/name).read_bytes(),name)
        require(summarize(args.replay)==result,"replay summary")
    if args.write:
        require(args.replay is not None,"missing replay")
        save(args.folder,"summary",result)
    else:
        require(load(args.folder,"summary")==result,"stored summary")
    print("Verified",len(result["worlds"]),"worlds,",len(result["arms"]),"conditions,",
          len(result["contrasts"]),"paired tests")
