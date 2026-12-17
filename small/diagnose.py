"""Post hoc. Keep the four saved starting scores, swap only how rule evidence is combined.

All decisions here are restricted to the four room words. No call to a language model.
"""
import argparse
import numpy as np
from cases import games, require
from operators import discrete, fit, transport
from reconstruct import induced, take, center
from score_results import load, save, parse, EVIDENCE, ROOMS
from pathlib import Path


def diagnostic(folder):
    writer=load(folder,"donor")
    reader=load(folder,"small")
    records=[]
    for src,row,g in zip(writer["scores"],reader["rows"],games("test"),strict=True):
        bank=row["bank"]
        # A single view after the mean. Reuse exactly the assignments of the table control.
        merged=fit(np.mean(src,axis=0,keepdims=True))
        require([list(t) for t in merged["witnesses"][0]]==bank["table"],"different inputs")
        x=center(take(row["starts"]["one"]))
        x=x-x.mean(axis=0,keepdims=True)
        _,labels=parse(g)
        for v,route in enumerate(g["routes"]):
            matrices={"git":induced(bank,route),
                      "table":discrete(bank["table"],route),
                      "single_0":discrete(bank["witnesses"][0],route),
                      "single_1":discrete(bank["witnesses"][1],route),
                      "mean_first_git":transport(merged,route)}
            choices={k:[ROOMS[i] for i in (x@value).argmax(axis=1)] for k,value in matrices.items()}
            for k in ("git","table"):
                original=row["final"][v]["R1C1O1" if k=="git" else k]
                require(choices[k]==[ROOMS[j] for j in take(original).argmax(axis=1)],"replication")
            records.append(dict(truth=labels[v],choices=choices))
    results={}
    for name in records[0]["choices"]:
        pairs=[(p==t,p==q) for r in records for p,q,t in
               zip(r["choices"][name],r["choices"]["table"],r["truth"],strict=True)]
        results[name]=dict(correct=sum(x for x,_ in pairs),matches_table=sum(y for _,y in pairs))
    return dict(tier="PRELIMINARY / EXPLORATORY",scope="post hoc, four-color scores only",
                cases=records,summary=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--folder",type=Path,default=EVIDENCE)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=diagnostic(args.folder)
    if args.write:
        save(args.folder,"diagnostic",data)
    else:
        require(load(args.folder,"diagnostic")==data,"stored diagnostic")
    print(data["summary"])
