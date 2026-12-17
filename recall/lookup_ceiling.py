"""Post hoc arithmetic only. Hold the chosen person fixed, read the printed rules verbatim."""
import argparse
from collections import Counter
from pathlib import Path

from score_recall import EVIDENCE, KINDS, load, save, require, reference, scenes


def calculate(folder):
    panel=scenes("test")
    answers=load(folder,"trace")["cases"]
    data={}
    for kind in KINDS:
        counts=Counter()
        rows=[]
        for case in answers:
            if case["kind"]!=kind:
                continue
            g=panel[case["book"]]
            loc,_=reference(g)
            chosen=g["names"].index(case["selected"])
            lookup=loc[-1][chosen]
            match=lookup==case["truth"]
            counts.update(n=1,lookup_hit=int(match),actual_hit=int(case["answer"]==case["truth"]),
                          shared_hit=int(match and case["person"]!=case["selected"]))
            rows.append([case["book"],case["person"],case["selected"],lookup,case["truth"]])
        data[kind]=dict(counts=counts,rows=rows)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=calculate(args.folder)
    if args.save:
        save(args.folder,"lookup",result)
    require(result==load(args.folder,"lookup"),"lookup arithmetic")
    print({kind:d["counts"] for kind,d in result.items()})
