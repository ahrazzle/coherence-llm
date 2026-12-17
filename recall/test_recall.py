"""Offline scorer and split checks, plus tests for chronology and controls."""
import unittest
from collections import Counter

from score_recall import (ARMS, EVIDENCE, N, CONTRASTS, contrasts, grade, phrase, load,
                          reference, scenes, seals, selections, summarize)


class Checks(unittest.TestCase):
    def test_all_cases(self):
        data=scenes("test")
        self.assertEqual(len(seals()),2)
        self.assertEqual(len(data),16)
        self.assertEqual(Counter(r for g in data for r in g["roles"]).most_common()[-1][1],4)
        panels=Counter()
        for g in data:
            states,_=reference(g)
            panels[len(g["path"]),len(set(states[0])),g["path"][0]==0]+=1
            self.assertEqual(len(states),len(g["path"])+1)
        self.assertEqual(len(panels),8)
        self.assertEqual(set(panels.values()),{2})

    def test_termination(self):
        for val in ([" blue","."],[":",' "blue"',"<|im_end|>"],[" the"," blue"," room","."]):
            self.assertEqual(phrase(val,True),"blue")
        for val in ("blue or red.","The answer is green.","yellow.",""):
            self.assertIsNone(phrase([val],True))
        self.assertIsNone(phrase([" blue"],False))
        row=dict(pieces=[" the"," blue","."],tokens=[0,1,2],scores=[3.,1.,0.,0.],log_z=4.,stop=True)
        ans,r=grade(row,"blue")
        self.assertEqual((ans,r["first"],r["correct"],r["restricted"]),("blue",0,1,1))

    def test_book_tests(self):
        fake={k:{arm:[0]*4 for arm in ARMS} for k in CONTRASTS}
        ties=contrasts([fake]*16)
        self.assertEqual(len(ties),14)
        self.assertTrue(all(t["p"]==t["holm"]==1 for t in ties.values()))
        fake["person"]["automatic"]=[1]*4
        r=contrasts([fake]*16)["person.literal"]
        self.assertEqual(r["net"],64)
        self.assertEqual(r["holm"],14*2/2**16)
        self.assertTrue(r["positive"])

    def test_forks(self):
        for i,g in enumerate(scenes("test")):
            w=load(EVIDENCE,f"book-{i:02d}")
            last,old=w["steps"][-1],w["steps"][-2]
            for kind,group in w["groups"].items():
                ranks=selections(group,w["steps"],g,kind)
                self.assertEqual(ranks["literal"],ranks["address"] if kind=="name" else [3]*4)
                self.assertEqual(ranks["other_question"],ranks["automatic"][1:]+ranks["automatic"][:1])
                for j,p in enumerate(ranks["automatic"]):
                    stale=ranks["stale"][j]
                    self.assertEqual(last["order"][p],old["order"][stale])
                    self.assertLess(old["slots"][stale],last["slots"][p])
                    if p==ranks["address"][j]:
                        self.assertEqual(group["refs"]["automatic"][j],group["refs"]["address"][j])

    def test_recompute(self):
        self.assertEqual(summarize(EVIDENCE),load(EVIDENCE,"summary"))


if __name__=="__main__":
    unittest.main()
