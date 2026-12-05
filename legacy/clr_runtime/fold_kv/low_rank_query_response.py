"""Finite-real low-rank response bound, with explicitly charged discarded modes.

Development CPU/float64 only. Constructor temporarily builds dense covariance,
then discards it. Persistent storage includes all factors and residual norms.
No original keys/values are retained. Not an IEEE or Lean certificate.
"""
import math
import torch
from .query_response_anchor import QueryResponseAnchor


class LowRankQueryResponse(QueryResponseAnchor):
    def __init__(self,keys,values,query,*,scaling,block_size,snapshot_id,rank):
        if type(rank) is not int or rank<0 or rank>keys.shape[-1]:
            raise ValueError('Invalid response rank')
        super().__init__(keys,values,query,scaling=scaling,block_size=block_size,
                         snapshot_id=snapshot_id,order=1)
        self.rank=rank
        dense_cov=self.cov;dense_cross=self.cross
        eig,u=torch.linalg.eigh(dense_cov)
        eig=eig.flip(-1).clamp_min(0);u=u.flip(-1)
        self.basis=u[:,:,:rank].contiguous()
        self.eigenvalues=eig[:,:rank].contiguous()
        self.response=torch.matmul(dense_cross,self.basis)
        approx_cov=(self.basis*self.eigenvalues.unsqueeze(-2))@self.basis.transpose(-1,-2)
        approx_cross=self.response@self.basis.transpose(-1,-2)
        # Frobenius residual dominates operator norm WITHOUT assuming an exact eigensolver.
        self.covariance_tail=(dense_cov-approx_cov).flatten(1).norm(dim=1)
        self.response_tail=(dense_cross-approx_cross).flatten(1).norm(dim=1)
        self.spectral_census=dict(
            total_key_variance=eig.sum(-1).tolist(),
            retained_key_variance=eig[:,:rank].sum(-1).tolist(),
            cross_frobenius=dense_cross.flatten(1).norm(dim=1).tolist(),
            discarded_cross_frobenius=self.response_tail.tolist())
        # spectrum census is an experiment diagnostic, NOT persistent runtime metadata.
        self.cov=torch.empty(0,dtype=torch.float64)
        self.cross=torch.empty(0,dtype=torch.float64)
        if not all(torch.isfinite(x).all() for x in self.tensors()):
            raise ValueError('Nonfinite low-rank summaries')

    def view_components(self,query,*,snapshot_id,extra_keys=None,extra_values=None):
        if (snapshot_id!=self.snapshot_id or query.shape!=self.anchor.shape
            or query.device.type!='cpu' or not torch.isfinite(query).all()):
            raise ValueError('Query/coordinate identity mismatch')
        d=(query.double()-self.anchor)*self.scaling
        logits=self.logz+self.centers@d
        lo=self.lower*d;hi=self.upper*d
        eps=torch.maximum(torch.minimum(lo,hi).sum(1).abs(),torch.maximum(lo,hi).sum(1).abs())
        coords=self.basis.transpose(-1,-2)@d
        variance=(self.eigenvalues*coords.square()).sum(-1)+self.covariance_tail*d.square().sum()
        local=self.means+torch.matmul(self.response,coords.unsqueeze(-1)).squeeze(-1)
        omitted=self.response_tail*d.norm()
        means=self.means;radii=self.radii;extra=0
        if extra_keys is not None:
            if (extra_values is None or extra_keys.ndim!=2 or extra_values.ndim!=2
                or extra_keys.shape!=(len(extra_values),self.key_dim)
                or extra_values.shape[1]!=self.value_dim
                or any(x.device.type!='cpu' or not torch.isfinite(x).all() for x in (extra_keys,extra_values))):
                raise ValueError('Invalid appended leaves')
            extra=len(extra_keys)
            if extra:
                ev=extra_values.double()
                logits=torch.cat([logits,extra_keys.double()@query.double()*self.scaling])
                means=torch.cat([means,ev]);local=torch.cat([local,ev])
                zeros=torch.zeros(extra,dtype=torch.float64)
                radii=torch.cat([radii,zeros]);eps=torch.cat([eps,zeros])
                variance=torch.cat([variance,zeros]);omitted=torch.cat([omitted,zeros])
        elif extra_values is not None:raise ValueError('Missing appended keys')
        p=logits.softmax(0);y=p@local
        if not torch.isfinite(y).all() or not torch.isfinite(eps).all() or float(eps.max())>350:
            return y,dict(bound=math.inf,nonlinear=math.inf,discarded=math.inf,reserve=math.inf)
        scale=max(self.value_scale,0. if not extra else float(extra_values.double().norm(dim=1).max()))
        reserve=torch.finfo(torch.float64).eps*512*(self.tokens+extra+self.key_dim+1)*scale*(
            1+float(logits.abs().max())+float(local.abs().max()))
        nonlinear=(p*.5*torch.exp(eps)*variance*(radii+(means-y).norm(dim=1))).sum()
        discarded=(p*omitted).sum()
        bound=nonlinear+discarded+reserve
        if not torch.isfinite(bound):return y,dict(bound=math.inf,nonlinear=math.inf,discarded=math.inf,reserve=reserve)
        return y,dict(bound=float(bound),nonlinear=float(nonlinear),discarded=float(discarded),reserve=reserve)

    def view(self,query,*,snapshot_id,extra_keys=None,extra_values=None):
        y,terms=self.view_components(query,snapshot_id=snapshot_id,extra_keys=extra_keys,extra_values=extra_values)
        return y,terms['bound']
