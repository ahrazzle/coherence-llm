"""Independently reconstruct color contrasts from raw scores and exported pages (no PyTorch)."""
import argparse
import json
import numpy as np
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from cases import ARMS, ROOMS, games, books, apply, require
from score_results import load, EVIDENCE


def induced(record,route):
    archive=FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
    archive.import_portable_vault(bytes.fromhex(record["vault"]),np.eye(10))
    pids=[record["pids"][g] for g in route]
    z,t=archive.unfold_pages_exact([pids[0]])
    archive.refold_pages([pids[0]])
    matrix=t
    for page in pids[1:]:
        matrix=matrix@archive.get_page_descriptor(page).gauge_fold_op.T
    return matrix@z.T


def take(scores):
    return np.array([r["scores"] for r in scores],dtype=float)


def center(matrix):
    return matrix-matrix.mean(axis=1,keepdims=True)


def rule_matrix(table,route):
    return np.eye(4)[[apply(table,route,i) for i in range(4)]]


def audit(folder):
    data=load(folder,"small")
    err=0.
    count=0
    actions=0
    for g,b,row in zip(games("test"),books("test"),data["rows"],strict=True):
        for v,route in enumerate(g["routes"]):
            final=row["final"][v]
            action=induced(row["bank"],route)
            extras={"self":induced(row["self_bank"],route),
                    "reverse":induced(row["bank"],route[::-1]),
                    "table":rule_matrix(row["bank"]["table"],route),
                    "explicit":rule_matrix(b["table"],route),"identity":np.eye(4),
                    "decoy":action}
            actions+=3
            for arm in list(ARMS)+list(extras):
                r,c,o=(int(arm[j]) for j in (1,3,5)) if arm in ARMS else (1,1,1)
                if not (c or o):
                    continue
                mode="decoy" if arm=="decoy" else "one" if r else "all"
                x=center(take(row["starts"][mode] if o else final[f"R{r}C0O0"]))
                z=x-x.mean(0) if c else x
                if o:
                    z=center(z@extras.get(arm,action))
                length=np.linalg.norm(z,axis=1,keepdims=True)
                require(np.all(length>1.e-10),"unsupported contrast")
                predicted=z*np.linalg.norm(x,axis=1,keepdims=True)/length
                err=max(err,float(np.max(np.abs(center(take(final[arm]))-predicted))))
                count+=len(x)
    require(count==3072 and err<.001,"score reconstruction")
    return dict(chronological_actions=actions,reconstructed_contrasts=count,max_abs_error=err)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=str,nargs="?",default=str(EVIDENCE))
    args=parser.parse_args()
    from pathlib import Path
    print(json.dumps(audit(Path(args.folder)),sort_keys=True))
