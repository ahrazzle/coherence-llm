"""Fixed palette and wording follow-up on the same six noun pairs."""
import json
from pathlib import Path
import subprocess
import sys
import torch

from inference import asset, load, check, sha
from probe import stories, COLORS, QUESTION
from retrieve import OBJECTS, PALETTE
from native_check import batch, MODES, EVIDENCE


def summary(rows):
    check(len(rows) == 288, "fixed stories")
    out = {}
    for arm in MODES:
        hits = [r["target"] == r["top"][arm] for r in rows]
        base = [r["target"] == r["top"]["native"] for r in rows]
        margins = [(x-y)*[-1,1,1,-1][i%4] for i,r in enumerate(rows) for x,y in [r["pair"][arm]]]
        check(all(abs(x)>0 for x in margins), "tie")
        out[arm] = dict(pair=sum(x>0 for x in margins), greedy=sum(hits),
                        sets=sum(all(hits[j:j+4]) for j in range(0,len(rows),4)),
                        fixes=sum(a and not b for a,b in zip(hits,base)),
                        losses=sum(b and not a for a,b in zip(hits,base)))
    return out


def report(rows):
    stock = json.loads((EVIDENCE/"stock.json").read_bytes())["rows"]
    for prev, curr in zip(stock, rows["second_short"], strict=True):
        check(prev["target"] == curr["target"] and prev["top"] == curr["top"], "replica")
    return {k:summary(v) for k,v in rows.items()}


if __name__ == "__main__":
    if len(sys.argv)>1:
        p = Path(sys.argv[1])
        r = json.loads(p.read_bytes())
        check(sha(p.read_bytes()) == p.with_suffix(".sha256").read_text().split()[0], "checksum")
        check(report(r["rows"]) == r["summary"], "summary")
        print("Wording sensitivity verified", sha(p.read_bytes()))
        sys.exit(0)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    check(not git("status","--porcelain"), "clean revision")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, freq = load()
    rows = {}
    for key, colors in [("first",COLORS), ("second",PALETTE)]:
        for wording, question in [("short",QUESTION), ("explicit","Now the color of the {} was")]:
            tasks = list(stories(OBJECTS,colors,"Once upon a time, Tom liked to paint.",
                                 "Tom painted the {} {}.",question))
            cell = []
            for j in range(0,len(tasks),8):
                cell.extend(batch(tasks[j:j+8],model,freq,None))
            rows[key+"_"+wording] = cell
    print(json.dumps(dict(source=git("rev-parse","HEAD"), tier="PRELIMINARY / EXPLORATORY",
                          model=sha(asset("stories15M.bin")), rows=rows, summary=report(rows)),
                     allow_nan=False, sort_keys=True, separators=(",", ":")))
