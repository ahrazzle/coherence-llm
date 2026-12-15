"""Crossed chart and transport diagnostic after inspecting both historical cohorts."""
import numpy as np
from zero_nn.gauge_coherence_capital import _polar_orth_canonical
from zero_nn.unsupervised_fiber_transfer import discover_unsupervised_transition_fiber


def crossed(num, obs, shared, route, weights, score, seed):
    single = "qwen3_06b" if num == 16 else "qwen3_4b"
    sources = {
        "single": [{single: 1.} for _ in range(3)],
        "all": [{d: 1. for d in obs} for _ in range(3)],
        "screen": [{d: w for d, w in weights[s].items() if w>0} for s in range(3)]
    }
    edges = [{d:[(m,x,y) for i,m,x,y in data["transitions"] if i==s]
              for d,data in obs.items()} for s in range(3)]
    vocab = [sorted(set(shared[s]).union(t for rows in edges[s].values()
                     for m,x,y in rows for t in (x,y)),key=repr) for s in range(3)]
    def chart(source, offset):
        sectors = {}
        for s, symbols in enumerate(vocab):
            key=seed+3000+s+offset
            if source=="random":
                z=np.random.default_rng(key).normal(size=(len(symbols),24))
                sectors[s]=dict(Z_fiber=z/np.linalg.norm(z,axis=1,keepdims=True),
                                state_to_idx={t:i for i,t in enumerate(symbols)})
            else:
                pairs=[(x,y) for d in sources[source][s] for m,x,y in edges[s][d]]
                sectors[s]=discover_unsupervised_transition_fiber(pairs,symbols,dim=24,
                    p=1.,n_steps=80,seed=key)
        return sectors

    def operators(coords, source):
        matrices=np.empty((3,4,24,24))
        for s in range(3):
            pos=coords[s]["state_to_idx"]
            z=coords[s]["Z_fiber"]
            for move in range(4):
                moment=np.zeros((24,24))
                for donor,w in sources[source][s].items():
                    steps=[(pos[x],pos[y]) for m,x,y in edges[s][donor] if m==move]
                    if steps:
                        start,end=zip(*steps)
                        moment+=w*(z[list(start)].T @ z[list(end)])
                matrices[s,move]=(_polar_orth_canonical(moment)
                                  if np.linalg.norm(moment)>1e-12 else np.eye(24))
        if not np.allclose(matrices.swapaxes(-1,-2)@matrices,np.eye(24),atol=1e-10,rtol=0):
            raise ValueError("orthogonality")
        return dict(centroids=route["sector_centroids"],R_sectors=matrices,n_sectors=3,n_moves=4,dim=24)

    rows={}
    for offset in range(5):
        for cs in [*sources,"random"]:
            coords=chart(cs,offset)
            for os in sources:
                b=dict(sector_fibers=coords,bank=operators(coords,os))
                rows.setdefault(cs+"/"+os,[]).append(score(b))
                if cs==os=="screen":
                    rows.setdefault("screen/screen_shuffled",[]).append(score(b,shuffle=seed+123))
    def summary(obs):
        a=np.array([o["overall_acc"] for o in obs])
        return {"mean":float(a.mean()),"min":float(a.min()),"max":float(a.max())}
    return {"single":single,"vocab_sizes":list(map(len,vocab)),
            "summary":{k:summary(v) for k,v in rows.items()},"rows":rows}
