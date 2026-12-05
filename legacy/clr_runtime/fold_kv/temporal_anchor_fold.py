"""Development-only per-bin exponential-tilt reuse on an immutable KV snapshot.

Finite-real bound, with an engineering floating-point reserve, NOT an IEEE
certificate. Each bin retains an exact-at-anchor partition and weighted value.
Queries change the couplings; selective reanchoring reads and charges cold K/V.
No append support, semantic guarantee, sublinear worst-case or storage claim.
"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class TemporalDecision:
    output: torch.Tensor | None
    accepted: bool
    bound: float
    refreshed_key_rows: int
    refreshed_value_rows: int
    refreshed_bins: int
    summary_evaluations: int
    value_summary_rows: int


class TemporalAnchorFold:
    def __init__(self, keys, values, query, *, scaling, block_size, snapshot_id):
        if (type(block_size) is not int or block_size < 1 or not snapshot_id
            or keys.ndim != 2 or values.ndim != 2 or len(keys)==0 or len(keys)!=len(values)
            or min(keys.shape[1],values.shape[1])<1 or keys.device.type!='cpu' or values.device.type!='cpu'
            or not torch.isfinite(keys).all() or not torch.isfinite(values).all()
            or not math.isfinite(scaling) or scaling<=0):
            raise ValueError('Invalid fixed snapshot')
        self.keys=keys.double().clone();self.values=values.double().clone()
        self.scaling=scaling;self.snapshot_id=snapshot_id;self.valid=True
        self.spans=[(i,min(i+block_size,len(keys))) for i in range(0,len(keys),block_size)]
        self.centers=torch.stack([self.keys[a:b].mean(0) for a,b in self.spans])
        self.lower=torch.stack([self.keys[a:b].amin(0) for a,b in self.spans])
        self.upper=torch.stack([self.keys[a:b].amax(0) for a,b in self.spans])
        self.anchors=[];self.logz=[];self.means=[];self.radii=[]
        q=self._query(query,snapshot_id)
        for a,b in self.spans:
            anchor,z,mean,radius=self._anchor(a,b,q)
            self.anchors.append(anchor);self.logz.append(z);self.means.append(mean);self.radii.append(radius)
        self.anchors=torch.stack(self.anchors);self.logz=torch.tensor(self.logz,dtype=torch.float64)
        self.means=torch.stack(self.means);self.radii=torch.tensor(self.radii,dtype=torch.float64)
        self.anchor_build_key_rows=len(keys);self.anchor_build_value_rows=len(values)
        self.value_scale=max(1.,float(torch.linalg.vector_norm(self.values,dim=1).max()))
        if not all(torch.isfinite(x).all() for x in [self.centers,self.logz,self.means,self.radii]):
            raise ValueError('Nonfinite anchor metadata')

    def _query(self, query, snapshot_id):
        if (not self.valid or snapshot_id!=self.snapshot_id or query.device.type!='cpu'
            or query.ndim!=1 or query.numel()!=self.keys.shape[1] or not torch.isfinite(query).all()):
            raise ValueError('Invalid query or changed snapshot/coordinate identity')
        return query.double()

    def _anchor(self,a,b,q):
        logits=(self.keys[a:b]@q)*self.scaling
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite anchor logits')
        p=logits.softmax(0);mean=p@self.values[a:b]
        radius=float(torch.linalg.vector_norm(self.values[a:b]-mean,dim=1).max())
        return q.clone(),float(logits.logsumexp(0)),mean,radius

    def _view(self,q):
        delta=q-self.anchors
        logits=self.logz+(delta*self.centers).sum(1)*self.scaling
        lo=(self.lower-self.centers)*delta;hi=(self.upper-self.centers)*delta
        eps=torch.maximum(torch.minimum(lo,hi).sum(1).abs(),torch.maximum(lo,hi).sum(1).abs())*self.scaling
        if not torch.isfinite(logits).all() or not torch.isfinite(eps).all():
            return None,math.inf,[math.inf]*len(self.spans)
        p=logits.softmax(0);y=p@self.means
        if not torch.isfinite(y).all():return None,math.inf,[math.inf]*len(self.spans)
        terms=[]
        for i,e in enumerate(eps.tolist()):
            term=math.inf if e>350 else float(p[i])*math.expm1(e)*(float(self.radii[i])+float((self.means[i]-y).norm()))
            terms.append(term)
        denominator=math.fsum(float(p[i])*math.exp(-e) for i,e in enumerate(eps.tolist()))
        reserve=torch.finfo(torch.float64).eps*128*(len(self.keys)+self.keys.shape[1]+1)*self.value_scale*(1+float(logits.abs().max()))
        bound=math.fsum(terms)/denominator+reserve if denominator>0 else math.inf
        return y,bound,terms

    def attend(self,query,*,snapshot_id,tolerance,max_refresh_rows):
        q=self._query(query,snapshot_id)
        if not math.isfinite(tolerance) or tolerance<0 or type(max_refresh_rows) is not int or max_refresh_rows<0:
            raise ValueError('Invalid tolerance/refresh budget')
        refreshed=set();rows=0;views=0
        while True:
            y,bound,terms=self._view(q);views+=1
            if math.isfinite(bound) and bound<=tolerance:
                return TemporalDecision(y,True,bound,rows,rows,len(refreshed),views*len(self.spans),views*len(self.spans))
            choices=[i for i,(a,b) in enumerate(self.spans) if i not in refreshed and rows+b-a<=max_refresh_rows]
            if not choices:
                return TemporalDecision(None,False,bound,rows,rows,len(refreshed),views*len(self.spans),views*len(self.spans))
            i=max(choices,key=lambda j:(terms[j],-j));a,b=self.spans[i]
            try:
                anchor,z,mean,radius=self._anchor(a,b,q)
                self.anchors[i]=anchor;self.logz[i]=z;self.means[i]=mean;self.radii[i]=radius
            except BaseException:
                self.valid=False;raise
            refreshed.add(i);rows+=b-a
