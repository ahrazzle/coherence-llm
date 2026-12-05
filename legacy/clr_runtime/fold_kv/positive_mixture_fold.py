"""Prior-only positive exponential mixture, CPU float64 development reference.

Balanced geometric splits retain multiple representatives per temporal block.
All means remain in the original value convex hull; no Taylor extrapolation.
The real-arithmetic error enclosure uses cross-response norm and Taylor remainder.
No full matrices or original leaves persist. Archives are separately retained by
the experiment; this class is NOT a provenance/unfold implementation. Work grows
with support count; no flat inference or hardware-speed claim.
"""
import math
import torch


class PositiveMixtureFold:
    def __init__(self, keys, values, anchor, *, scaling, block_size, supports,
                 split_law, snapshot_id):
        if (keys.ndim!=2 or values.ndim!=2 or not len(keys) or len(keys)!=len(values)
                or anchor.shape!=(keys.shape[1],) or min(keys.shape[1],values.shape[1])<1
                or type(block_size) is not int or block_size<1
                or supports not in (1,2,4,8,16,32) or supports>block_size
                or split_law not in ('key_variance','value_current')
                or not math.isfinite(scaling) or scaling<=0 or not snapshot_id
                or any(x.device.type!='cpu' or not torch.isfinite(x).all() for x in (keys,values,anchor))):
            raise ValueError('Invalid mixture inputs')
        k,v=keys.double(),values.double();self.anchor=anchor.double().clone()
        self.scaling=scaling;self.snapshot_id=snapshot_id;self.tokens=len(k)
        self.key_dim=k.shape[1];self.value_dim=v.shape[1]
        self.value_scale=max(1.,float(v.norm(dim=1).max()))
        fields={n:[] for n in ['centers','means','logz','key_radius','value_radius','key_variance','cross_norm']}
        def statistics(ids):
            ki,vi=k[ids],v[ids];logits=ki@self.anchor*scaling
            p=logits.softmax(0);m=p@ki;mu=p@vi;kc=ki-m;vc=vi-mu
            cov=kc.T@(p[:,None]*kc);cross=vc.T@(p[:,None]*kc)
            return m,mu,logits,kc,vc,cov,cross
        for start in range(0,len(k),block_size):
            groups=[torch.arange(start,min(start+block_size,len(k)))]
            for _ in range(int(math.log2(supports))):
                next_groups=[]
                for ids in groups:
                    if len(ids)==1:next_groups.append(ids);continue
                    m,mu,logits,kc,vc,cov,cross=statistics(ids)
                    operator=cov if split_law=='key_variance' or float(cross.norm())==0 else cross.T@cross
                    _,u=torch.linalg.eigh(operator);direction=u[:,-1]
                    if direction[direction.abs().argmax()]<0:direction=-direction
                    order=torch.argsort(kc@direction,stable=True);cut=len(ids)//2
                    next_groups.extend([ids[order[:cut]],ids[order[cut:]]])
                groups=next_groups
            for ids in groups:
                m,mu,logits,kc,vc,cov,cross=statistics(ids)
                for name,x in dict(centers=m,means=mu,logz=logits.logsumexp(0),
                    key_radius=kc.norm(dim=1).max(),value_radius=vc.norm(dim=1).max(),
                    key_variance=torch.trace(cov).clamp_min(0),cross_norm=cross.norm()).items():
                    fields[name].append(x)
        for name,x in fields.items():setattr(self,name,torch.stack(x))
        if not all(torch.isfinite(x).all() for x in self.tensors()):raise ValueError('Nonfinite mixture')

    def tensors(self):
        return [x for x in vars(self).values() if isinstance(x,torch.Tensor)]

    def summary_bytes(self):
        return sum(x.numel()*x.element_size() for x in self.tensors())

    def view(self,query,*,snapshot_id,extra_keys=None,extra_values=None):
        if (query.shape!=self.anchor.shape or snapshot_id!=self.snapshot_id
                or query.device.type!='cpu' or not torch.isfinite(query).all()):
            raise ValueError('Query/identity mismatch')
        if (extra_keys is None)!=(extra_values is None):raise ValueError('Partial append')
        d=(query.double()-self.anchor)*self.scaling;dn=d.norm()
        logits=self.logz+self.centers@d;means=self.means
        eps=self.key_radius*dn;variance=self.key_variance*dn.square()
        omitted=self.cross_norm*dn;radii=self.value_radius;extra=0;scale=self.value_scale
        if extra_keys is not None:
            if (extra_keys.ndim!=2 or extra_values.ndim!=2
                    or extra_keys.shape!=(len(extra_values),self.key_dim)
                    or extra_values.shape[1]!=self.value_dim
                    or any(x.device.type!='cpu' or not torch.isfinite(x).all() for x in (extra_keys,extra_values))):
                raise ValueError('Invalid appended leaves')
            extra=len(extra_keys)
            if extra:
                logits=torch.cat([logits,extra_keys.double()@query.double()*self.scaling])
                means=torch.cat([means,extra_values.double()]);z=torch.zeros(extra,dtype=torch.float64)
                eps=torch.cat([eps,z]);variance=torch.cat([variance,z]);omitted=torch.cat([omitted,z]);radii=torch.cat([radii,z])
                scale=max(scale,float(extra_values.double().norm(dim=1).max()))
        p=logits.softmax(0);y=p@means
        if not torch.isfinite(y).all() or not torch.isfinite(eps).all() or float(eps.max())>350:
            return y,math.inf
        reserve=torch.finfo(torch.float64).eps*1024*(self.tokens+extra+self.key_dim+1)*scale*(1+float(logits.abs().max()))
        bound=(p*(omitted+.5*eps.exp()*variance*(radii+(means-y).norm(dim=1)))).sum()+reserve
        return y,float(bound) if torch.isfinite(bound) else math.inf
