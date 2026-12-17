"""Exploratory error attribution. Trace only observed discrepancies, no causal estimates."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from score_recall import EVIDENCE, load, save, require, scenes, reference, peak, ROOMS


def trace(folder):
    summary=load(folder,"summary")
    results=defaultdict(Counter)
    details=[]
    groups=scenes("test")
    data=[load(folder,f"book-{i:02d}") for i in range(len(groups))]
    for case in summary["examples"]:
        idx=case["book"]
        g=groups[idx]
        w=data[idx]
        truth,_=reference(g)
        j=g["names"].index(case["person"])
        last=w["steps"][-1]
        pos=last["slots"][last["order"].index(j)]
        rec=next(r for r in w["notes"] if r["lane"]==1 and r["slot"]==pos)
        cold=ROOMS[peak(rec["source"])]
        donor=[truth[0][j]]
        actual=[truth[0][j]]
        for gate,step in zip(g["path"],w["steps"],strict=True):
            donor.append(ROOMS[w["bank"]["table"][gate][ROOMS.index(donor[-1])]])
            actual.append(ROOMS[peak(step["evidence"]["aligned"]["mixture"][step["order"].index(j)])])
        target=[s[j] for s in truth]
        expected=case["truth"]
        found=case["selected"]==case["person"]
        output=case["answer"]
        correct=output==expected
        require(target[-1]==expected and (not found or case["stored"]==cold),"state labels")
        counts=results[case["kind"]]
        counts.update(n=1,correct=int(correct),found=int(found),inferred_true=int(donor[-1]==expected),
                      cold_true=int(cold==expected),follows_donor=int(actual[-1]==donor[-1]),
                      survives=int(cold==actual[-1]),states_all_donor=int(actual==donor),
                      follows_selected=int(output==case["stored"]),
                      right_by_other=int(correct and not found))
        if correct:
            category="correct"
        elif not found:
            category="other_person"
        elif donor[-1]!=expected and cold==donor[-1]:
            category="donor_error_retained"
        elif cold!=actual[-1]:
            category="storage_mismatch"
        elif actual[-1]!=expected:
            category="write_mismatch"
        else:
            category="readout_mismatch"
        if not correct:
            counts["miss_"+category]+=1
        details.append(dict(**case,reference_path=target,donor_path=donor,write_path=actual,
                            target_cold=cold,category=category))
    return dict(counts=results,cases=details)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=EVIDENCE)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=trace(args.folder)
    if args.save:
        save(args.folder,"trace",result)
    require(result==load(args.folder,"trace"),"trace")
    print("Verified observed discrepancies",result["counts"])
