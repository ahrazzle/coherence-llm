"""CPU float64 development summaries: constant or first-order query response.

No archive leaves retained. Linear response stores FULL covariance matrices:
this is a coverage experiment, not a claim of compact storage. Finite-real
remainder with engineering reserve, not an IEEE or registered Lean certificate.
"""
import math
import torch


class QueryResponseAnchor:
    def __init__(self,keys,values,query,*,scaling,block_size,snapshot_id,order):
        if (order not in (0,1) or type(block_size) is not int or block_size<1
            or keys.ndim!=2 or values.ndim!=2 or len(keys)==0 or len(keys)!=len(values)
            or keys.shape[1]<1 or values.shape[1]<1 or query.shape!=(keys.shape[1],)
            or any(x.device.type!='cpu' or not torch.isfinite(x).all() for x in (keys,values,query))
            or not math.isfinite(scaling) or scaling<=0 or not snapshot_id):
            raise ValueError('Invalid query-response snapshot')
        k,v,q=keys.double(),values.double(),query.double()
        self.anchor=q.clone();self.order=order;self.scaling=scaling;self.snapshot_id=snapshot_id
        self.tokens=len(k);self.key_dim=k.shape[1];self.value_dim=v.shape[1]
        centers=[];means=[];lower=[];upper=[];logz=[];radii=[];cov=[];cross=[]
        for a in range(0,len(k),block_size):
            ki,vi=k[a:a+block_size],v[a:a+block_size]
            logits=ki@q*scaling
            if not torch.isfinite(logits).all():raise ValueError('Nonfinite anchor logits')
            p=logits.softmax(0);mu=p@vi
            center=p@ki if order else ki.mean(0)
            centers.append(center);means.append(mu);logz.append(logits.logsumexp(0))
            lower.append(ki.amin(0)-center);upper.append(ki.amax(0)-center)
            radii.append((vi-mu).norm(dim=1).max())
            if order:
                kc=ki-center;vc=vi-mu
                cov.append(kc.T@(p[:,None]*kc));cross.append(vc.T@(p[:,None]*kc))
        self.centers=torch.stack(centers);self.means=torch.stack(means)
        self.lower=torch.stack(lower);self.upper=torch.stack(upper)
        self.logz=torch.stack(logz);self.radii=torch.stack(radii)
        self.cov=torch.stack(cov) if order else torch.empty(0,dtype=torch.float64)
        self.cross=torch.stack(cross) if order else torch.empty(0,dtype=torch.float64)
        self.value_scale=max(1.,float(v.norm(dim=1).max()))
        if not all(torch.isfinite(x).all() for x in self.tensors()):
            raise ValueError('Nonfinite anchor summaries')

    def tensors(self):
        return [x for x in vars(self).values() if isinstance(x,torch.Tensor)]

    def summary_bytes(self):
        return sum(x.numel()*x.element_size() for x in self.tensors())

    def view(self,query,*,snapshot_id,extra_keys=None,extra_values=None):
        if (snapshot_id!=self.snapshot_id or query.shape!=self.anchor.shape
            or query.device.type!='cpu' or not torch.isfinite(query).all()):
            raise ValueError('Query/coordinate identity mismatch')
        dq=(query.double()-self.anchor)*self.scaling
        logits=self.logz+self.centers@dq
        lo=self.lower*dq;hi=self.upper*dq
        eps=torch.maximum(torch.minimum(lo,hi).sum(1).abs(),torch.maximum(lo,hi).sum(1).abs())
        means=self.means;radii=self.radii
        variance=(torch.matmul(self.cov,dq)*dq).sum(1).clamp_min(0) if self.order else None
        local=self.means+torch.matmul(self.cross,dq) if self.order else self.means
        extra=0
        if extra_keys is not None:
            if (extra_values is None or extra_keys.ndim!=2 or extra_values.ndim!=2
                or extra_keys.shape!=(len(extra_values),self.key_dim)
                or extra_values.shape[1]!=self.value_dim
                or any(x.device.type!='cpu' or not torch.isfinite(x).all() for x in (extra_keys,extra_values))):
                raise ValueError('Invalid appended leaves')
            extra=len(extra_keys)
            if extra:
                ek,ev=extra_keys.double(),extra_values.double()
                logits=torch.cat([logits,ek@query.double()*self.scaling])
                means=torch.cat([means,ev]);local=torch.cat([local,ev])
                radii=torch.cat([radii,torch.zeros(extra,dtype=torch.float64)])
                eps=torch.cat([eps,torch.zeros(extra,dtype=torch.float64)])
                if self.order:variance=torch.cat([variance,torch.zeros(extra,dtype=torch.float64)])
        elif extra_values is not None:raise ValueError('Missing appended keys')
        p=logits.softmax(0);y=p@local
        if not torch.isfinite(y).all() or not torch.isfinite(eps).all() or float(eps.max())>350:
            return y,math.inf
        scale=max(self.value_scale,0. if not extra else float(extra_values.double().norm(dim=1).max()))
        reserve=torch.finfo(torch.float64).eps*256*(self.tokens+extra+self.key_dim+1)*scale*(
            1+float(logits.abs().max())+float(local.abs().max()))
        displacement=(means-y).norm(dim=1)
        if self.order:
            # E[delta]=0; E exp(delta)>=1. Taylor remainder <= exp(eps)*E delta²/2.
            bound=(p*.5*torch.exp(eps)*variance*(radii+displacement)).sum()+reserve
        else:
            bound=(p*torch.expm1(eps)*(radii+displacement)).sum()/(p*torch.exp(-eps)).sum()+reserve
        return y,float(bound) if torch.isfinite(bound) else math.inf

    def attend(self,query,*,snapshot_id,tolerance,extra_keys=None,extra_values=None):
        if not math.isfinite(tolerance) or tolerance<0:raise ValueError('Invalid tolerance')
        y,b=self.view(query,snapshot_id=snapshot_id,extra_keys=extra_keys,extra_values=extra_values)
        return (y if b<=tolerance else None),b


def select_prior_anchor(anchors,query):
    """Euclidean query geometry only; deterministic earliest-index tie breaking."""
    if not anchors or any(a.snapshot_id!=anchors[0].snapshot_id for a in anchors):
        raise ValueError('Invalid anchor bank')
    if query.shape!=anchors[0].anchor.shape or query.device.type!='cpu' or not torch.isfinite(query).all():
        raise ValueError('Invalid selection query')
    distances=torch.stack([(a.anchor-query.double()).square().sum() for a in anchors])
    return int(distances.argmin())
