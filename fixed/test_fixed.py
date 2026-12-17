"""Guard split disjointness, correction sign, family size and score reconstruction."""
from collections import Counter
import unittest

from score_fixed import ARMS, EVIDENCE, SOURCES, load, offset, summarize, tests
from fresh import SEEDS, apply, dictionaries, fresh, games, prompts


class TestCorrection(unittest.TestCase):
    def test_split(self):
        held = {p for s in SEEDS for b in dictionaries(s) for p in prompts(b)}
        balance = Counter()
        for b,g in zip(fresh(),games(),strict=True):
            self.assertFalse(prompts(b) & held)
            path = g["path"]
            for j in range(4):
                self.assertNotEqual(apply(b["table"],path,j),apply(b["table"],path[::-1],j))
            balance[len(path),path[0]==0,len({t.split()[-1] for t in g["facts"]})]+=1
        self.assertEqual(len(balance),8)
        self.assertEqual(set(balance.values()),{2})

    def test_bias(self):
        for delta in (-3.,0.,3.):
            m = [[2*r+c+delta*(r==c) for c in range(4)] for r in range(4)]
            self.assertEqual(offset([[[m]*3]*6]*16),delta)

    def test_pairs(self):
        r = {k:{a:[0]*n for a in ARMS} for k,n in (("move",12),("answer",4))}
        family,claims = tests([r]*16)
        self.assertEqual(len(family),8)
        self.assertFalse(any(claims.values()))
        for group in r.values():
            for s in SOURCES:
                group[s+"_fixed"][0] = 1
        family,claims = tests([r]*16)
        self.assertEqual(family["move.self_fixed.self"]["holm"],8*2/2**16)
        self.assertTrue(claims["donor_fixed_vs_donor"])
        self.assertFalse(claims["donor_fixed_vs_self_fixed"])

    def test_summary(self):
        self.assertEqual(summarize(EVIDENCE),load(EVIDENCE,"summary"))


if __name__=="__main__":
    unittest.main()
