"""Independent numerical checks for the archived actions and all recorded state writes."""
import argparse
from pathlib import Path
import numpy as np
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from score_donors import EVIDENCE, load, panel, require


def mixture(raw,action):
    x=np.asarray(raw)
    x=x-x.mean(axis=1,keepdims=True)
    z=x@action
    z-=z.mean(axis=1,keepdims=True)
    z*=12/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-12)
    w=np.exp(z-z.max(axis=1,keepdims=True))
    return w/w.sum(axis=1,keepdims=True)


def audit(folder, games=None):
    objectives=[]
    actions=[]
    mixes=[]
    orth=[]
    for i,g in enumerate(panel("test") if games is None else games):
        w=load(folder,f"book-{i:02d}")
        for key,bank in w["banks"].items():
            archive=FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
            archive.import_portable_vault(bytes.fromhex(bank["vault"]),np.eye(10))
            for j,pid in enumerate(bank["pids"]):
                z,t=archive.unfold_pages_exact([pid])
                archive.refold_pages([pid])
                op=archive.get_page_descriptor(pid).gauge_fold_op
                orth.append(np.max(np.abs(op.T@op-np.eye(10))))
                require(abs(np.linalg.det(op)-1)<1.e-10,"improper rotation")
                a=t@z.T
                actions.extend([np.max(np.abs(a-w["actions"][key][j])),np.max(np.abs(z@op.T-t))])
                # At a maximizer of the orthogonal Procrustes objective the inner
                # product with the empirical moment equals its nuclear norm.
                moment=sum(weight*(z.T@z[trace[j]]) for weight,trace in
                           zip(bank["weights"],bank["witnesses"],strict=True))
                optimum=np.linalg.svd(moment,compute_uv=False).sum()
                objectives.append(abs(optimum-(op.T*moment).sum()))
        for gate,step in zip(g["path"],w["steps"],strict=True):
            for lane,record in step["log"].items():
                pred=mixture(record["source"],np.asarray(w["actions"][lane][gate]))
                mixes.extend(np.max(np.abs(pred-record["mixture"]),axis=1))
        for note in w["notes"].values():
            pred=mixture(note["source"],np.eye(4))
            mixes.extend(np.max(np.abs(pred-note["mixture"]),axis=1))
    require(max(orth)<1.e-10 and max(actions)<1.e-10 and max(mixes)<1.e-10 and
            max(objectives)<1.e-8,"numerical audit")
    print("Rotations",len(orth),"orthogonality",max(orth),"action",max(actions))
    print("Polar objective gap",max(objectives),"mixtures",len(mixes),"error",max(mixes))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    audit(p.parse_args().folder)
