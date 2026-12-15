"""One-hot coordinates fit within D=24 on both finite benchmarks."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from zero_nn.gauge_coherence_capital import _polar_orth_canonical


def discrete(obs,shared,route,weights,score):
    coordinates={}
    mats={k:np.empty((3,4,24,24)) for k in ["polar","counts","assignment"]}
    for s in range(3):
        symbols=set(shared[s])
        for data in obs.values():
            for i,m,x,y in data["transitions"]:
                if i==s:
                    symbols.update([x,y])
        pos={a:j for j,a in enumerate(sorted(symbols,key=repr))}
        n=len(pos)
        if n>24:
            raise ValueError(n)
        coordinates[s]={"state_to_idx":pos,"Z_fiber":np.eye(24)[:n]}
        for move in range(4):
            counts=np.zeros((24,24))
            for d,w in weights[s].items():
                contribution=np.zeros_like(counts)
                for i,m,x,y in obs[d]["transitions"]:
                    if i==s and m==move:
                        contribution[pos[x],pos[y]]+=1.
                counts+=w*contribution
            mats["polar"][s,move]=_polar_orth_canonical(counts)
            probs=counts.copy()
            absent=np.where(probs.sum(axis=1)==0)[0]
            probs[absent,absent]=1.
            mats["counts"][s,move]=probs/probs.sum(axis=1,keepdims=True)
            left,right=linear_sum_assignment(counts[:n,:n],maximize=True)
            code=np.eye(24)
            code[:n,:n]=0
            code[left,right]=1.
            mats["assignment"][s,move]=code
    return {k:score(dict(sector_fibers=coordinates,bank=dict(centroids=route["sector_centroids"],
                   R_sectors=ops,n_sectors=3,n_moves=4,dim=24))) for k,ops in mats.items()}
