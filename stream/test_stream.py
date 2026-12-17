"""Method checks for locked streaming inference, run from the audit root."""
import unittest

from check import ALIGNED, REFRESH, TESTS, paired, parse, scenes
from scenes import BLOCK, SINK, WINDOW, check_splits, ROOMS, moves, ask, reminder
from common import torch, ids
from cache_ops import branch, observe, read_slot
from coherence_llm.memory import FoldKVConfig, FoldKVCache


class Experiment(unittest.TestCase):
    def test_orders_and_balance(self):
        self.assertEqual(len(check_splits()),2)
        groups={}
        for g in scenes("test")[:16]:
            loc,answers=parse(g)
            self.assertTrue(all(x!=y for x,y in zip(*answers)))
            group=(len(g["routes"][0]),len(set(loc.values())))
            groups[group]=groups.get(group,0)+1
            for n in g["names"][:2]:
                for gate in range(3):
                    self.assertEqual(ids([moves(gate,n)]).shape[-1],15)
                    self.assertEqual(ids([moves(gate,n)])[0,-3].item(),ids([" inside"]).item())
                self.assertEqual(ids([reminder(n)])[0,-3].item(),ids([" there"]).item())
                self.assertEqual(ids([ask(n)]).shape[-1],20)
        self.assertEqual(groups,{(2,3):4,(2,4):4,(3,3):4,(3,4):4})

    def test_holm_and_ties(self):
        scores={name:[0,0,0,0] for pair in TESTS for name in pair}
        self.assertEqual(len(TESTS),14)
        self.assertTrue(all(row["p"]==row["holm"]==1 for row in paired([scores]*16).values()))
        scores[REFRESH]=[1,1,1,1]
        result=paired([scores]*16)
        row=result[REFRESH+" vs "+ALIGNED]
        self.assertEqual(row["net"],64)
        self.assertEqual(row["wins"],16)
        self.assertEqual(row["holm"],14*2/2**16)
        self.assertTrue(row["positive"])

    def test_cold_slot_and_forks(self):
        cfg=FoldKVConfig(window_size=WINDOW,block_size=BLOCK,sink_tokens=SINK,k_unfold=2,
                         cold_bits=3,kivi_group_size=16,rebase_positions=True,index_mode="flat")
        cache=FoldKVCache(num_layers=3,head_dim=64,config=cfg,inv_freq=torch.ones(32))
        count=WINDOW+4*BLOCK+SINK
        generator=torch.Generator().manual_seed(8)
        shape=(3,3,count,64)
        key=torch.randn(*shape,generator=generator)
        value=torch.randint(0,8,shape,generator=generator).float()
        for layer in cache.layers:
            layer.append_tokens(key,value,k_pre=key,positions=torch.arange(count).float())
        slot=SINK+2*BLOCK+7
        child=branch(cache,[2,0,2])
        for where,idx in [("cold",slot),("hot",count-1)]:
            read,tier=read_slot(child,idx)
            self.assertEqual(tier,where)
            torch.testing.assert_close(read,value[[2,0,2],:,idx].flatten(1),atol=.003,rtol=0)
        mask=torch.tensor([0,2]).expand(3,3,1,2)
        layer=child.layers[2]
        def get(blocks):
            return layer.unfold_blocks(blocks,device=torch.device("cpu"),dtype=torch.float32,
                                       content_frame=True)
        k,v=get(mask)
        with observe(child,slot,3,"muted"):
            k2,muted=get(mask)
        expected=v.clone()
        expected[:,:,:,BLOCK+7,:]=0
        self.assertTrue(torch.equal(k,k2) and torch.equal(muted,expected))
        self.assertTrue(torch.equal(v,get(mask)[1]))
        with observe(child,slot,3,"pinned") as trace:
            _,pinned=get(mask- torch.tensor([0,1]))
        self.assertEqual(trace["hits"].tolist(),[3,3,3])
        self.assertTrue(torch.equal(v[:,:,:,BLOCK:],pinned[:,:,:,BLOCK:]))
        new=key[:,:,:16]
        layer.append_tokens(new,new,k_pre=new,positions=torch.arange(count,count+16).float())
        self.assertEqual(cache.layers[2].total_tokens,count)
        self.assertEqual(cache.layers[2].num_archived_blocks,4)
        self.assertEqual(child.layers[2].num_archived_blocks,5)

    def test_readout_not_a_label(self):
        from score_results import score_one
        example=dict(word=" the",scores=[0.,1.,2.,3.],log_z=5.)
        result=score_one(example,ROOMS[3])
        self.assertEqual((result["hit"],result["restricted"]),(0,1))


if __name__=="__main__":
    unittest.main()
