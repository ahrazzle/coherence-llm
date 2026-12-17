"""Post hoc source of the first changed write on missed corrected-donor names."""
import argparse
from pathlib import Path
import numpy as np
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from score_fixed import EVIDENCE, games, load, reference, require, save
from cases import GATES, ROOMS


def explain(folder):
    missed = []
    for i,g in enumerate(games()):
        book = load(folder,f"book-{i:02d}")
        truth,_ = reference(g)
        summary = load(folder,"summary")["books"][i]
        lane = book["lanes"][book["refs"]["donor_fixed"]]
        bank = book["banks"]["donor_fixed"]
        archive = FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
        archive.import_portable_vault(bytes.fromhex(bank["vault"]),np.eye(10))
        for q,j in enumerate(g["queries"]):
            if summary["answer"]["donor_fixed"][q]:
                continue
            for step,s in enumerate(book["steps"]):
                idx = s["order"].index(j)
                data = s["log"][lane]
                target = ROOMS.index(truth[step+1][j])
                winner = int(np.argmax(data["mixture"][idx]))
                if target==winner:
                    continue
                k = s["gate"]
                x = np.array(data["source"][idx])
                x -= x.mean()
                pid = bank["pids"][k]
                z,t = archive.unfold_pages_exact([pid])
                archive.refold_pages([pid])
                p = np.array(book["actions"]["donor_table"][k])
                m = np.array(book["actions"]["donor_fixed"][k])
                require(np.max(np.abs(t@z.T-m))<1.e-10,"wrong action")
                # M - P = P (Z Z^T - I) + (T - P Z) Z^T for T = Z R.
                # Margins are computed before the positive rescaling and softmax.
                def margin(a):
                    out = x@a
                    return float(out[target]-out[winner])
                direct = margin(p)
                overlap = margin(p@(z@z.T-np.eye(4)))
                fit = margin((t-p@z)@z.T)
                require(abs(direct+overlap+fit-margin(m))<1.e-10,"margin")
                table_lane = book["lanes"][book["refs"]["donor_table"]]
                alt = s["log"][table_lane]
                missed.append(dict(book=i,question=q,name=g["names"][j],step=step,
                              gate=GATES[k],rule=bank["table"][k],required=truth[step+1][j],
                              chosen=ROOMS[winner],source=data["source"][idx],
                              same_source=data["source"][idx]==alt["source"][idx],
                              git_write=data["mixture"][idx],table_write=alt["mixture"][idx],
                              direct=direct,overlap=overlap,fit=fit,net=margin(m)))
                break
    return dict(scope="Post hoc, observed first write mismatches on failed donor_fixed answers",
                colors=list(ROOMS),mismatches=missed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=explain(args.folder)
    if args.save:
        save(args.folder,"margins",result)
    require(load(args.folder,"margins")==result,"margin audit")
    for row in result["mismatches"]:
        print(row)
