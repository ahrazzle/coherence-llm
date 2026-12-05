"""Device-native, batched immutable-snapshot development anchor.

No Python per-bin loops or cold K/V access in view(). It vectorizes the original
box bound; it does NOT tighten it or implement a custom fused Metal kernel.
Float32 reserve is engineering-only, not an IEEE or semantic certificate.
"""
import math
import torch


class PackedTemporalAnchor:
    def __init__(self, keys, values, query, *, block_size, scaling, snapshot_id):
        if (keys.ndim != 3 or values.shape != keys.shape or query.shape != keys.shape[::2]
            or type(block_size) is not int or block_size < 1 or keys.shape[1] == 0
            or keys.shape[1] % block_size or not snapshot_id or not math.isfinite(scaling)
            or scaling <= 0 or keys.dtype not in (torch.float32,torch.float64)
            or any(x.device != keys.device or x.dtype != keys.dtype for x in (values,query))):
            raise ValueError('Invalid packed snapshot')
        if not all(bool(torch.isfinite(x).all()) for x in (keys,values,query)):
            raise ValueError('Nonfinite snapshot')
        self.snapshot_id=snapshot_id; self.scaling=scaling
        self.query=query.detach().clone(); self.shape=tuple(query.shape)
        h,t,d=keys.shape; self.tokens=t; self.block_size=block_size
        kb=keys.reshape(h,t//block_size,block_size,d)
        vb=values.reshape_as(kb)
        scores=(keys@query.unsqueeze(-1)).squeeze(-1)*scaling
        scores=scores.reshape(h,t//block_size,block_size)
        p=scores.softmax(-1)
        self.centers=kb.mean(-2)
        self.lower=kb.amin(-2)-self.centers
        self.upper=kb.amax(-2)-self.centers
        self.logz=scores.logsumexp(-1)
        self.means=(p.unsqueeze(-1)*vb).sum(-2)
        self.radii=(vb-self.means.unsqueeze(-2)).norm(dim=-1).amax(-1)
        self.value_scale=values.norm(dim=-1).amax(-1).clamp_min(1)
        self.anchor_output=(self.logz.softmax(-1).unsqueeze(-2)@self.means).squeeze(-2)
        # Packed homogeneous coordinate eliminates separate bias handling in execution.
        self.features=torch.cat([self.centers*scaling,self.logz.unsqueeze(-1)],dim=-1).contiguous()
        if not all(bool(torch.isfinite(x).all()) for x in (
            self.features,self.means,self.radii,self.anchor_output)):
            raise ValueError('Nonfinite anchor construction')

    def _delta(self, query, snapshot_id):
        if (snapshot_id!=self.snapshot_id or tuple(query.shape)!=self.shape
            or query.dtype!=self.query.dtype or query.device!=self.query.device):
            raise ValueError('Snapshot/query identity mismatch')
        # Finiteness handled by the bound's device-side fail-closed result.
        return query-self.query

    def execute(self, query, *, snapshot_id):
        delta=self._delta(query,snapshot_id)
        aug=torch.cat([delta,torch.ones_like(delta[:,:1])],dim=-1)
        logits=(self.features@aug.unsqueeze(-1)).squeeze(-1)
        return (logits.softmax(-1).unsqueeze(-2)@self.means).squeeze(-2)

    def view(self, query, *, snapshot_id):
        delta=self._delta(query,snapshot_id)
        aug=torch.cat([delta,torch.ones_like(delta[:,:1])],dim=-1)
        logits=(self.features@aug.unsqueeze(-1)).squeeze(-1)
        p=logits.softmax(-1)
        y=(p.unsqueeze(-2)@self.means).squeeze(-2)
        lo=self.lower*delta.unsqueeze(-2); hi=self.upper*delta.unsqueeze(-2)
        eps=torch.maximum(torch.minimum(lo,hi).sum(-1).abs(),
                          torch.maximum(lo,hi).sum(-1).abs())*self.scaling
        terms=p*torch.expm1(eps)*(self.radii+(self.means-y.unsqueeze(-2)).norm(dim=-1))
        bound=terms.sum(-1)/(p*torch.exp(-eps)).sum(-1)
        # Explicitly heuristic numerical reserve; scale-sensitive, nonzero at anchor.
        reserve=32*torch.finfo(query.dtype).eps*(query.shape[-1]+math.log2(self.tokens)+1)*self.value_scale*(1+logits.abs().amax(-1))
        bound=bound+reserve
        valid=torch.isfinite(bound)&torch.isfinite(y).all(-1)&torch.isfinite(query).all(-1)
        return y,torch.where(valid,bound,torch.full_like(bound,float('inf')))


class PackedTemporalReader:
    """Summary check, then exact native fallback with complete anchor rebuild.

    Batch-wide refresh is deliberately simple: every head pays on any rejection.
    A rejected candidate is NEVER returned. Rebuild and host decision costs are real.
    """
    def __init__(self, keys, values, query, *, block_size, scaling, snapshot_id):
        self.keys=keys.detach().clone(); self.values=values.detach().clone()
        self.kwargs=dict(block_size=block_size,scaling=scaling,snapshot_id=snapshot_id)
        self.anchor=PackedTemporalAnchor(self.keys,self.values,query,**self.kwargs)
        self.refreshes=0; self.fallbacks=0; self.reads=0

    def read(self, query, *, snapshot_id, tolerance):
        if not math.isfinite(tolerance) or tolerance<0:
            raise ValueError('Invalid tolerance')
        y,bound=self.anchor.view(query,snapshot_id=snapshot_id)
        if not bool(torch.isfinite(query).all()):raise ValueError('Nonfinite query')
        self.reads+=1
        if bool((bound<=tolerance).all()):return y
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        y=sdpa(query.unsqueeze(-2),self.keys,self.values,scale=self.kwargs['scaling']).squeeze(-2)
        self.fallbacks+=1
        self.anchor=PackedTemporalAnchor(self.keys,self.values,query,**self.kwargs)
        self.refreshes+=1
        return y
