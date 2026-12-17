"""Only one-step dictionaries are visible to this process."""
from pathlib import Path
import subprocess
import sys
import time

from cases import calibration_probe, digest, require
from support import COLORS, hidden, load_model, log_cost, write, sha, np
from panel import dictionaries

ROOT=Path(".local/recall")


def lock():
    git=lambda *a:subprocess.check_output(["git",*a])
    require(not git("status","--porcelain").strip(),"dirty source")
    return dict(commit=git("rev-parse","HEAD").decode().strip(),
                pre_run_bundle_sha256=sha(git("archive","HEAD","recall","stream","small","bridge")))


def main(folder,split):
    stamp=lock()
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    rules=dictionaries(split)
    model=load_model(360)
    counts={"tokens":0}
    scores=np.empty((len(rules),2,3,4,4))
    for v in range(2):
        for i in range(0,len(rules),4):
            batch=rules[i:i+4]
            prompts=[calibration_probe(b,k,v) for b in batch for k in range(3)]
            h=hidden(model,*zip(*prompts),counts)
            scores[i:i+len(batch),v]=(h@model.lm_head.weight[COLORS].T).reshape(-1,3,4,4).numpy()
    require(np.isfinite(scores).all() and lock()==stamp,"source or teacher")
    write(folder/"donor.json",dict(**stamp,split=split,books=digest(rules),scores=scores.tolist()))
    log_cost(start,"write",counts)


if __name__=="__main__":
    main(ROOT/sys.argv[1],sys.argv[2])
