"""Rebuild the question rankings from packed-row readings and frozen weights.

This separates the locked model run from a reconstruction of its scoring operations.
Use the pinned inference environment. No simulator files are modified.
"""
import numpy as np
from common import load_model, tok, ids, torch
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from score_recall import EVIDENCE, load, require, scenes, questions, KINDS


def unit(x):
    return x/torch.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1.e-12)


def mix(x,m):
    z=np.asarray(x)
    y=(z-z.mean())@m
    y-=y.mean()
    y*=12/max(np.linalg.norm(y),1.e-12)
    p=np.exp(y-y.max())
    return p/p.sum()


def actions(w,g):
    bank=w["bank"]
    a=FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
    a.import_portable_vault(bytes.fromhex(bank["vault"]),np.eye(10))
    matrices=[]
    for page in bank["pids"]:
        k,v=a.unfold_pages_exact([page])
        a.refold_pages([page])
        matrices.append(v@k.T)
    checks=[]
    for step,gate in zip(w["steps"],g["path"],strict=True):
        for lane,log in step["evidence"].items():
            mat=np.eye(4)[bank["table"][gate]] if lane=="table" else matrices[gate]
            for x,y in zip(log["source"],log["mixture"],strict=True):
                checks.append(np.max(np.abs(mix(x,mat)-y)))
    for note in w["notes"]:
        if note["slot"] is not None:
            checks.append(np.max(np.abs(mix(note["source"],np.eye(4))-note["mixture"])))
    return checks


def verify():
    model=load_model(135)
    embedding=model.model.embed_tokens.weight.double()
    layer=model.model.layers[0]
    # Explicit matrices in float64. RMS denominator cancels in cosine scores.
    k=layer.self_attn.k_proj.weight.double()*layer.input_layernorm.weight.double()
    v=layer.self_attn.v_proj.weight.double()*layer.input_layernorm.weight.double()
    basis=torch.cat((k,v))
    gram=basis@basis.T
    transform=torch.linalg.inv(gram+.01*gram.diagonal().mean()*torch.eye(len(gram)))@basis
    key_lib=unit(embedding@k.T)
    val_lib=unit(embedding@v.T)
    errors=[]
    mixtures=[]
    n=0
    for i,g in enumerate(scenes("test")):
        w=load(EVIDENCE,f"book-{i:02d}")
        mixtures.extend(actions(w,g))
        ka,va=torch.tensor(w["compressed_tags"],dtype=torch.float64)
        s=.5*(unit(ka)@key_lib.T+unit(va)@val_lib.T)
        strength,decoded=s.max(-1)
        require(decoded.tolist()==w["recovered"],"vocabulary lookup")
        errors.append((strength-torch.tensor(w["cosine"])).abs().max().item())
        tags=ids([" "+g["names"][j]+" "+g["roles"][j].split()[0] for j in g["orders"][-1]])
        require(tags.tolist()==w["tag_ids"],"literal identities")
        approx=torch.cat((ka,va),dim=-1)@transform
        for field,kind in enumerate(KINDS):
            group=w["groups"][kind]
            require(group["prompts"]==questions(g,kind),"question")
            for j,person in enumerate(g["queries"]):
                variable=g["names"][person] if field==0 else g["roles"][person].split(" ",1)[1]
                x=embedding[ids([" "+variable])[0]]
                for label,candidates in (("automatic",embedding[decoded[:,field]]),
                                         ("lifted",approx[:,field]),
                                         ("embedding",embedding[tags[:,field]])):
                    expected=(unit(x)@unit(candidates).T).mean(0)
                    saved=(group if label=="embedding" else group["signals"])[label][j]
                    errors.append((expected-torch.tensor(saved,dtype=torch.float64)).abs().max().item())
                expected=.5*((unit(x@k.T)@unit(ka[:,field]).T).mean(0)+
                             (unit(x@v.T)@unit(va[:,field]).T).mean(0))
                errors.append((expected-torch.tensor(group["signals"]["focused"][j])).abs().max().item())
                n+=1
            for row in group["answers"]:
                tokens=[tok.decode([t],skip_special_tokens=False) for t in row["tokens"]]
                require(tokens==row["pieces"],"generated words")
    require(max(errors)<2.e-6 and max(mixtures)<1.e-10,"numerical reconstruction")
    print("Questions",n,"max cosine error",max(errors))
    print("Mixtures",len(mixtures),"max absolute error",max(mixtures))


if __name__=="__main__":
    verify()
