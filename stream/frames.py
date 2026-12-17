"""A shared chart of values from real cache rows. Only the recipient writes residuals."""
from pathlib import Path
import subprocess
import numpy as np
from coherence_llm.portable import CrossModelAligner
from common import ids, tok, torch, name_tokens, sha, read, write, load_model
from scenes import ANCHORS, CAL_NAMES, LAYER, READ_LAYER, ROOT, require


def stamp():
    git=lambda *args:subprocess.check_output(["git",*args])
    require(not git("status","--porcelain").strip(),"dirty tree")
    return dict(commit=git("rev-parse","HEAD").decode().strip(),
                pre_run_bundle_sha256=sha(git("archive","HEAD","stream","small","bridge")))


def measure(model):
    name_tokens(tok,ANCHORS)
    vals,prior=[],[]
    for name in CAL_NAMES:
        text=[f"Traveler {name} is now in {color}.\n" for color in ANCHORS]
        seen=[]
        def capture(module,inputs):
            seen.append(inputs[0][:,-3].detach().clone())
        hook=model.model.layers[LAYER].register_forward_pre_hook(capture)
        try:
            x=ids(text)
            require(x[:,-3].tolist()==name_tokens(tok,ANCHORS),"calibration slot")
            cache=model.model(x,use_cache=True).cache
            v=cache.layers[READ_LAYER].values[:,:,-3,:].flatten(1)
            vals.append(v.numpy())
            prior.append(seen[0])
        finally:
            hook.remove()
    return np.mean(np.stack(vals).astype("d"),0),torch.stack(prior).mean(0)


class Alignment:
    def __init__(self,model,donor):
        source=np.asarray(donor["values"])
        target,states=measure(model)
        self.frame=CrossModelAligner.fit(source,target,dim=24,allow_reflection=True,
                                          src_name="360M-v2",dst_name="135M-v2")
        self.anchors=self.frame.project_src_to_dst(source[:4])
        self.local=self.frame.project_dst(target[:4])
        self.states=states[:4].double()
        self.matches=int(np.sum((self.anchors@self.local.T).argmax(1)==np.arange(4)))

    def read(self,values,mode):
        anchors=self.local if mode=="local" else self.anchors
        if mode=="permuted":
            anchors=np.roll(anchors,1,axis=0)
        return self.frame.project_dst(values.detach().numpy())@anchors.T

    def advance(self,values,mode,matrix):
        raw=self.read(values,mode)
        z=(raw-raw.mean(1,keepdims=True))@matrix
        z-=z.mean(1,keepdims=True)
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-12)
        weights=torch.softmax(12*torch.from_numpy(z),1)
        return (weights@self.states).float(),raw,weights.tolist()


if __name__=="__main__":
    import sys
    folder=ROOT/sys.argv[1]
    lock=stamp()
    folder.mkdir(exist_ok=False,parents=True)
    values,_=measure(load_model(360))
    require(stamp()==lock,"moved source")
    write(folder/"anchors.json",dict(**lock,values=values.tolist()))
    print("Donor calibration sealed",values.shape)
