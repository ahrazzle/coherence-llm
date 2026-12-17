"""Focused CPU checks. Run with the import environment in REPLAY.md."""
import unittest

import numpy as np
from cases import games, books, split_seals, apply, calibration_probe
from operators import discrete, fit, transport, assignment
from memory import address_features, retrieve
from heads import Head
from support import load_model, torch, ids, repeat
from dev import example


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=load_model(135)

    def test_design(self):
        split_seals()
        for s in ("dev","test"):
            for i,(g,b) in enumerate(zip(games(s),books(s),strict=True)):
                self.assertEqual(len(set(g["starts"])),4-i%2)
                for gate in range(3):
                    p,qs=example(b,gate,2)
                    self.assertEqual(calibration_probe(b,gate,0),(p,[q+"The answer is" for q in qs]))
                for j in range(4):
                    self.assertNotEqual(*[apply(b["table"],x,j) for x in g["routes"]])

    def test_ops(self):
        b=books("dev")[0]
        scores=[[np.eye(4)[list(row)] for row in b["table"]]]*2
        bank=fit(scores)
        for route in ([0,1],[1,0],[2,0,1]):
            expected=[apply(b["table"],route,j) for j in range(4)]
            self.assertEqual(discrete(bank["table"],route).argmax(1).tolist(),expected)
            self.assertEqual(transport(bank,route).argmax(1).tolist(),expected)
        self.assertEqual(assignment(np.eye(4)),(0,1,2,3))

    def test_projection(self):
        head=Head(self.model)
        h=torch.randn((4,head.w.shape[1]))
        self.assertIs(head.edit(h,h,False,None),h)
        self.assertTrue(torch.allclose(head.edit(h,h,False,np.eye(4)),h))
        p=[2,0,1,3]
        y=head.edit(h,h,False,np.eye(4)[p])
        self.assertTrue(torch.allclose((y.double()@head.w.T)[:,p],h.double()@head.w.T,atol=1.e-5))
        self.assertTrue(torch.allclose(head.edit(h[p],h[p],True,None),head.edit(h,h,True,None)[p]))

    def test_recall(self):
        game=games("dev")[0]
        fn=address_features(self.model)
        got=retrieve(fn,game,8721)
        self.assertEqual(got,retrieve(fn,game,8721))
        self.assertEqual([s.split()[1] for s in got["recalled"]],game["names"])

    def test_cache(self):
        p,qs=calibration_probe(books("dev")[0],0,0)
        cache=self.model.model(ids([p]),use_cache=True).cache
        a=self.model.model(ids(qs),cache=repeat(cache,4),use_cache=True).last_hidden_state[:,-1]
        b=self.model.model(ids([p+q for q in qs]),use_cache=False).last_hidden_state[:,-1]
        x,y=[self.model.lm_head(h) for h in (a,b)]
        self.assertLess(float((x-y).abs().max()),.001)
        self.assertTrue(torch.equal(x.argmax(1),y.argmax(1)))


if __name__=="__main__":
    unittest.main()
