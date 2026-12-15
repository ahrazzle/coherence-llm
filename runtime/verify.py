"""Recompute headline results without model files. Standard library only."""
from pathlib import Path
from hashlib import sha256
import json
import math
import statistics as stats
import zipfile

base = Path(__file__).with_name("evidence")
pilot = json.loads((base/"repair.json").read_text())
post = json.loads((base/"temperature.json").read_text())


def check(ok):
    if not ok:
        raise ValueError("evidence mismatch")


def load(key, digest=None):
    data = raw.read(key+".rows")
    if digest:
        check(sha256(data).hexdigest()==digest)
    rows=[tuple(map(float,line.split())) for line in data.splitlines()]
    check(all(i == r[0]*64+r[1] and all(map(math.isfinite,r)) for i,r in enumerate(rows)))
    return rows


def compare(x,y,column):
    check(len(x)==len(y) and all(a[:3]==b[:3] for a,b in zip(x,y)))
    wins=fix=lost=0
    diff=[b[column]-a[column] for a,b in zip(x,y)]
    for i in range(0,len(x),64):
        wins+=sum(diff[i:i+64])<0
    for a,b in zip(x,y):
        fix+=(a[2]!=a[3] and b[2]==b[3])
        lost+=(a[2]==a[3] and b[2]!=b[3])
    return stats.mean(diff),wins,fix,lost


with zipfile.ZipFile(base/"rows.zip") as raw:
    score=pilot["arms"]
    check(sha256((base/"rank16.map").read_bytes()).hexdigest()==score["rank16"]["map_sha256"])
    root=load("repair-01/q4")
    check(len(root)==pilot["test_tokens"]==1024)
    seen=set()
    def unique(rows):
        for i in range(0,len(rows),64):
            k=tuple(r[2] for r in rows[i:i+64])
            check(k not in seen)
            seen.add(k)
    unique(root)
    fit=load("repair-01/fit-q4")
    check(len(fit)==pilot["maps_fit_tokens"]==2048)
    compare(fit,load("repair-01/fit-f32"),4)
    unique(fit)
    for arm,m in score.items():
        rows=load("repair-01/"+arm, m["rows_sha256"])
        d,w,f,l=compare(root,rows,4)
        check(abs(stats.mean(r[4] for r in rows)-m["nll"])<1e-10)
        check(abs(d-m["delta"])<1e-10 and (w,f,l)==(m["wins"],m["fixed"],m["lost"]))
        check(sum(r[2]==r[3] for r in rows)==m["correct"])
        if arm in ("native","identity"):
            check(rows==root)
    best={}
    for split in ["valid","test","stories"]:
        tests={}
        for arm,m in post["sets"][split].items():
            rows=load("calibration-01/"+split+"-"+arm,m["sha256"])
            if split=="test":
                check([r[:5] for r in rows]==load("repair-01/"+arm))
            if arm=="q4" and split!="test":
                unique(rows)
            means=[stats.mean(r[j+4] for r in rows) for j in range(len(post["grid"]))]
            if split=="valid":
                best[arm]=means.index(min(means))
            check(m["temperature"]==post["grid"][best[arm]])
            check(abs(means[0]-m["nll"])<1e-10 and abs(means[best[arm]]-m["calibrated"])<1e-10)
            check(len(rows)==m["targets"] and sum(r[2]==r[3] for r in rows)==m["correct"])
            tests[arm]=rows
        compare(tests["q4"],tests["f32"],4)
        check(best["q4"]==best["rank16"])
        for j in [4,4+best["rank16"]]:
            print(split,post["grid"][j-4],compare(tests["q4"],tests["rank16"],j))
print("Verified all paired endpoints and temperature selections")
