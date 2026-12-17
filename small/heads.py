"""Readout interventions for the static transformer. All arms still choose over the full vocabulary."""
from cases import require
from support import COLORS, np, torch, tok


def centered(x):
    return x-x.mean(-1,keepdims=True)


def norm(x):
    return torch.linalg.vector_norm(x,dim=-1,keepdim=True)


class Head:
    def __init__(self,model):
        self.model=model
        self.w=model.lm_head.weight[COLORS].double()
        self.dual=torch.linalg.pinv(self.w.T)
        require(torch.allclose(self.dual@self.w.T,torch.eye(4,dtype=torch.double)), "color chart")

    def edit(self,final,start,cleanup,action):
        if action is None and not cleanup:
            return final
        # Each row is one name, each column is one state. Peers share the same story.
        base=final.double()@self.w.T
        x=centered((final if action is None else start).double()@self.w.T)
        y=x-x.mean(0,keepdims=True) if cleanup else x
        if action is not None:
            y=centered(y@torch.as_tensor(action,dtype=torch.double))
        # Preserve original contrast length, including when lifting an earlier state.
        goal=torch.where(norm(y)>1.e-10,y*(norm(x)/norm(y).clamp_min(1.e-10)),centered(base))
        change=(goal-centered(base))@self.dual
        require(torch.allclose(change@self.w.T,goal-centered(base),atol=1.e-9),"projection")
        return (final.double()+change).float()

    def responses(self,states):
        names=list(states)
        h=torch.cat([states[k] for k in names])
        logits=self.model.lm_head(h)
        require(torch.isfinite(logits).all().item(),"nonfinite response")
        top=logits.argmax(-1).tolist()
        color=logits[:,COLORS].tolist()
        log_z=torch.logsumexp(logits,dim=1).tolist()
        output=[dict(token=t,word=tok.decode([t],skip_special_tokens=False),scores=s,log_z=z)
                for t,s,z in zip(top,color,log_z,strict=True)]
        return {name:output[i*4:i*4+4] for i,name in enumerate(names)}
