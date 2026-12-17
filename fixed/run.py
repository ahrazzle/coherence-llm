"""Independent calibration and evaluation of the two frozen single readers."""
import sys
import time
from pathlib import Path
import numpy as np

from common import load_model, tok, read, write
from donors.extract import score
from donors.transfer import history, answer
from frames import Alignment
from operators import assignment, fit, transport, discrete
from panel import ARCHIVE
from router import vocabulary
from fresh import (ARMS, ROOT, SOURCES, CALIBRATION, dictionaries, digest, fresh,
                   games, offset, require, stamp)


def extract(folder, key, lock):
    require(key in SOURCES, "writer")
    model = load_model(360 if key=="donor" else 135)
    if key=="donor":
        prior = read(CALIBRATION/"smol.json")
        require(prior["books"]==digest(dictionaries("test")), "calibration")
        calibration = None
    else:
        prior = score(model,tok,dictionaries("test"),"smol")
        calibration = prior
    delta = offset(prior["scores"])
    # Freeze the correction before obtaining the first evaluation score.
    docs = fresh()
    results = score(model,tok,docs,"smol")
    require(lock==stamp(),"writer changed")
    write(folder/(key+".json"),dict(**lock,key=key,books=digest(docs),correction=delta,
          calibration=calibration,prior=digest(prior),**results))


def operations(teaching,i):
    banks,actions,tables = {},{},{}
    for k,row in teaching.items():
        raw = np.mean(row["scores"][i],axis=0)
        fixed = raw-row["correction"]*np.eye(4)
        for arm,matrices in ((k,raw),(k+"_fixed",fixed)):
            bank = fit(matrices[None])
            banks[arm] = bank
            actions[arm] = np.stack([transport(bank,[g]) for g in range(3)])
        tables[k] = [assignment(m) for m in fixed]
        actions[k+"_table"] = np.stack([discrete(tables[k],[g]) for g in range(3)])
    require(set(actions)==set(ARMS) and all(np.isfinite(m).all() for m in actions.values()),"bank")
    return banks,tables,actions


def evaluate(folder,lock):
    teaching = {k:read(folder/(k+".json")) for k in SOURCES}
    for k,d in teaching.items():
        require(d["key"]==k and d["books"]==digest(fresh()) and
                all(d[n]==v for n,v in lock.items()),"mismatched inputs")
    model = load_model(135)
    frame = Alignment(model,read(Path(ARCHIVE)))
    codebook = vocabulary(model)
    panel = games()
    for i,g in enumerate(panel):
        banks,tables,actions = operations(teaching,i)
        cache,steps,lanes,refs = history(model,frame,g,actions,arms=ARMS)
        layer = cache.layers[0]
        observed = answer(model,frame,cache,g,steps,lanes,codebook)
        write(folder/f"book-{i:02d}.json",dict(index=i,banks=banks,tables=tables,steps=steps,
              actions={k:v.tolist() for k,v in actions.items()},lanes=lanes,refs=refs,
              length=layer.total_tokens,blocks=layer.num_archived_blocks,**observed))
        print("reader",i,len(lanes),flush=True)
        del cache
    require(lock==stamp(),"reader changed")
    write(folder/"index.json",dict(**lock,panel=digest(panel),chart=digest(read(Path(ARCHIVE))),
          teachers={k:digest(d) for k,d in teaching.items()}))


if __name__=="__main__":
    start = time.perf_counter()
    folder = ROOT/sys.argv[1]
    folder.mkdir(parents=True,exist_ok=True)
    stage = sys.argv[2]
    if stage=="reader":
        evaluate(folder,stamp())
    else:
        extract(folder,stage,stamp())
    print(stage,"seconds",round(time.perf_counter()-start,3),flush=True)
