"""Focused checks for the generator, controlled probes and score reconstruction."""
from collections import Counter
import unittest

from score_donors import (ARMS, DONORS, EVIDENCE, inputs, load, paired,
                          panel, response_map, splits, summarize)
from cases import apply, calibration_probe
from protocol import dictionaries, probe


class TestDonors(unittest.TestCase):
    def test_seals_and_route_balance(self):
        self.assertEqual(len(set(splits().values())),2)
        counts=Counter()
        for g,b in zip(panel("test"),dictionaries("test"),strict=True):
            path=g["path"]
            counts[len(path),path[0]==0,len(set(t.split()[-1] for t in g["facts"]))]+=1
            for i in range(4):
                self.assertNotEqual(apply(b["table"],path,i),apply(b["table"],path[::-1],i))
        self.assertEqual(len(counts),8)
        self.assertEqual(set(counts.values()),{2})

    def test_probe_identity_and_repetition(self):
        for b in dictionaries("test"):
            for gate in range(3):
                prompts=[probe(b,gate,i) for i in range(6)]
                self.assertEqual(prompts[:2],[calibration_probe(b,gate,i) for i in range(2)])
                self.assertEqual(len({p for p,_ in prompts}),6)
                self.assertEqual(len({tuple(q) for _,q in prompts}),1)

    def test_direction_and_scale(self):
        cycle=[1,2,3,0]
        rows=[[1.*(j==i) for j in range(4)] for i in cycle]
        self.assertEqual(response_map([rows]),[cycle])
        values=inputs({k:[[rows]*3]*6 for k in DONORS})
        for tables in values.values():
            self.assertEqual(tables,[cycle]*3)

    def test_exact_family(self):
        tie={name:{k:[0]*n for k in ARMS} for name,n in (("move",12),("answer",4))}
        out,claims=paired([tie]*16)
        self.assertEqual(len(out),18)
        self.assertTrue(all(x["holm"]==1 for x in out.values()))
        self.assertFalse(any(claims.values()))
        for group in tie.values():
            group["pooled"][0]=1
        out,claims=paired([tie]*16)
        self.assertTrue(all(claims.values()))
        self.assertEqual(out["move.smol"]["holm"],18*2/2**16)
        self.assertEqual(out["answer.qwen"]["gains"],16)

    def test_reconstruction(self):
        self.assertEqual(summarize(EVIDENCE),load(EVIDENCE,"summary"))


if __name__=="__main__":
    unittest.main()
