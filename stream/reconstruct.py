"""Reconstruct all step mixtures from the archived rotations and raw alignment scores."""
import argparse
from pathlib import Path

import numpy as np
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from check import load, scenes, MODES, N, require, EVIDENCE


def mix(scores, action):
    v=np.asarray(scores)
    y=(v-v.mean())@action
    y-=y.mean()
    soft=12*y/max(np.linalg.norm(y),1.e-12)
    y=np.exp(soft-soft.max())
    return y/y.sum()


def replay(folder):
    worst=0.
    count=0
    for i,g in enumerate(scenes("test")[:N]):
        w=load(folder,f"world-{i:02d}")
        bank=w["bank"]
        archive=FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
        archive.import_portable_vault(bytes.fromhex(bank["vault"]),np.eye(10))
        actions=[]
        for p in bank["pids"]:
            keys,values=archive.unfold_pages_exact([p])
            # The stored point pairs reconstruct the induced action without recomposing it.
            archive.refold_pages([p])
            actions.append(values@keys.T)
        for mode,r in w["results"].items():
            for step_id,step in enumerate(r["evidence"]):
                for item in step["log"]:
                    lane=item["lane"]
                    gate=g["routes"][(lane%4)//2][step_id]
                    arm=MODES[mode][lane//4]
                    m=actions[gate] if arm!="table" else np.eye(4)[bank["table"][gate]]
                    pred=mix(item["source"],m)
                    worst=max(worst,float(np.max(np.abs(pred-item["mixture"]))))
                    count+=1
            for row in r["recall"].values():
                for raw,actual in zip(row["source"],row["mixture"],strict=True):
                    pred=mix(raw,np.eye(4))
                    worst=max(worst,float(np.max(np.abs(pred-actual))))
                    count+=1
    require(count==1088 and worst<1.e-10,"reconstructed mixture")
    print("Mixtures",count,"max error",worst)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    replay(p.parse_args().folder)
