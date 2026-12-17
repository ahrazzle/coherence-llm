"""Independent books for the multi-donor comparison. No access to any model output."""
from pathlib import Path
import random
import subprocess
import hashlib

from cases import (ROOMS, GATES, PERMS, RULE, books, apply, require, digest,
                   calibration_probe)
from panel import ROLES, WORDS, dictionaries as old_books

ROOT = Path(".local/donors")
SEEDS = {"dev": 3801051, "test": 8670223}
N = {"dev": 1, "test": 16}
DONORS = ("smol","qwen","liquid")
ARMS = DONORS+("pooled","mean","vote","action_mean")+tuple(k+"6" for k in DONORS)


def signature(table,n):
    seq=tuple(table[:n])
    return min(seq,seq[::-1])


def dictionaries(split):
    prior=[make(s) for make in (books,old_books) for s in SEEDS]
    if split=="test":
        prior.append(dictionaries("dev"))
    used={tuple(sorted(b["table"])) for group in prior for b in group}
    routes={signature(b["table"],2+(i//2)%2) for group in prior for i,b in enumerate(group)}
    rng=random.Random(SEEDS[split])
    out=[]
    for i in range(N[split]):
        n=2+(i//2)%2
        while True:
            table=rng.sample(PERMS[1:],3)
            if tuple(sorted(table)) in used or signature(table,n) in routes:
                continue
            if all(apply(table,range(n),j)!=apply(table,range(n)[::-1],j) for j in range(4)):
                break
        out.append(dict(table=table,order=[rng.sample(range(4),4) for _ in range(3)]))
        used.add(tuple(sorted(table)))
        routes.add(signature(table,n))
    return out


def panel(split):
    return build_panel(split,dictionaries(split),SEEDS[split]+807)


def build_panel(split,source,seed):
    # Reuse the previous task grammar, but draw new casts, starts, posting orders and rules.
    rng=random.Random(seed)
    pool=WORDS[4:20] if split=="dev" else WORDS[20:]
    jobs=[]
    result=[]
    for i,b in enumerate(source):
        if not jobs:
            jobs=rng.sample(ROLES[split],len(ROLES[split]))
        roles,jobs=jobs[:4],jobs[4:]
        names=rng.sample(pool,4)
        rooms=rng.sample(ROOMS,4)
        if i%2:
            rooms[-1]=rooms[0]
            rng.shuffle(rooms)
        facts=[f"Traveler {name} the {r.split()[0]} starts in {c}.\n"
               for name,r,c in zip(names,roles,rooms,strict=True)]
        rules="".join(RULE.format(g,ROOMS[j],ROOMS[b["table"][k][j]])
                      for k,g in enumerate(GATES) for j in b["order"][k])
        path=list(range(2+(i//2)%2))
        if i//4%2:
            path.reverse()
        orders=[rng.sample(range(4),4) for _ in range(len(path)+1)]
        result.append(dict(names=names,roles=roles,facts=facts,rules=rules,path=path,
                           orders=orders,queries=rng.sample(range(4),4)))
    return result


def splits():
    sets=[make(s) for make in (books,old_books,dictionaries) for s in SEEDS]
    require(len({tuple(sorted(b["table"])) for group in sets for b in group})
            ==sum(map(len,sets)),"duplicate book")
    for g in sets[-2:]:
        for i,b in enumerate(g):
            sig=signature(b["table"],2+(i//2)%2)
            require(sum(signature(z["table"],2+(j//2)%2)==sig
                        for group in sets for j,z in enumerate(group))==1,"duplicate route")
    panels={s:panel(s) for s in SEEDS}
    for k in ("names","roles"):
        a,b=({v for g in group for v in g[k]} for group in panels.values())
        require(a.isdisjoint(b),"split "+k)
    return {s:digest(g) for s,g in panels.items()}


def probe(book,gate,view):
    # Three cyclic list orders and their reversals. First pair equals the original probe.
    shift=view//2
    rows=[r[shift:]+r[:shift] for r in book["order"]]
    return calibration_probe(dict(table=book["table"],order=rows),gate,view%2)


def lock():
    git=lambda *a:subprocess.check_output(["git",*a])
    require(not git("status","--porcelain").strip(),"dirty tree")
    return dict(commit=git("rev-parse","HEAD").decode().strip(),
                pre_run_bundle_sha256=hashlib.sha256(git("archive","HEAD","donors","recall",
                                                         "stream","small","bridge")).hexdigest())
