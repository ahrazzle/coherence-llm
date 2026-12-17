"""Post hoc routing diagnostics. Descriptive counts, no additional significance claims."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse

from check import EVIDENCE, N, load, save, parse, peak, ROOMS, scenes, require


def describe(folder):
    totals=defaultdict(Counter)
    writing=defaultdict(Counter)
    word_pairs=defaultdict(Counter)
    for i,game in enumerate(scenes("test")[:N]):
        world=load(folder,f"world-{i:02d}")
        r=world["results"]["rebase"]
        steps=r["evidence"]
        length=str(len(steps))
        _,answers=parse(game)
        truth=[ROOMS.index(v) for a in answers for v in a[:2]]
        for lane,t in enumerate(truth):
            last=peak(steps[-1]["log"][lane]["mixture"])
            cold=peak(r["recall"]["aligned"]["source"][lane])
            for source,ctrl in (("dense","aligned"),("fold","aligned"),("rebase","table"),
                                ("rebase","local"),("rebase","permuted")):
                oth=world["results"][source]
                idx=({"aligned":0,"permuted":1,"local":2,"table":3}[ctrl])*4+lane
                comparison=writing[source+"."+ctrl]
                for a,b in zip(steps,oth["evidence"],strict=True):
                    comparison["steps"]+=1
                    comparison["matches"]+=peak(a["log"][lane]["mixture"])==peak(b["log"][idx]["mixture"])
                comparison["last_matches"]+=last==peak(oth["evidence"][-1]["log"][idx]["mixture"])
                comparison["last_total"]+=1
            for arm in ("aligned","muted","pinned","refresh","neutral","scrambled","native","end_only"):
                pred=r["delayed"][arm][lane]
                first=pred["word"].strip().lower()
                auto=r["delayed"]["aligned"][lane]
                restrict=peak(pred["scores"])
                word_pairs[arm]["changed_word"]+=pred["token"]!=auto["token"]
                word_pairs[arm]["changed_preference"]+=restrict!=peak(auto["scores"])
                word_pairs[arm]["abs_color_shift"]=max(word_pairs[arm]["abs_color_shift"],
                    max(abs(a-b) for a,b in zip(auto["scores"],pred["scores"])))
                for subset in (length+" moves","stored correct" if t==cold else "stored wrong"):
                    counter=totals[arm+" / "+subset]
                    counter.update(n=1,cold_matches_write=int(last==cold),
                                   correct=int(first==ROOMS[t]),restricted=int(restrict==t),
                                   copies=int(first==ROOMS[cold]),prefers=int(restrict==cold),
                                   outside=int(first not in ROOMS))
    return dict(subgroups=totals,write_agreement=writing,change_from_auto=word_pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--folder",type=Path,default=EVIDENCE)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    results=describe(args.folder)
    if args.save:
        save(args.folder,"diagnostic",results)
    require(load(args.folder,"diagnostic")==results,"diagnostic replay")
    print("Verified descriptive routing checks")
