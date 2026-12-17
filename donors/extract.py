"""Independent one-gate elicitation. There are no journeys or queried people here."""
import hashlib
import json
from pathlib import Path
import sys
import time

from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from common import tok, load_model, write, torch, repeat
from protocol import ROOT, DONORS, dictionaries, digest, lock, probe, require, ROOMS


def open_donor(name):
    if name=="smol":
        return load_model(360),tok
    folder=ROOT/name
    files=json.loads(Path("donors/models.json").read_text())[name]["files"]
    for f,h in files.items():
        with (folder/f).open("rb") as stream:
            require(hashlib.file_digest(stream,"sha256").hexdigest()==h,"model hash")
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,use_safetensors=True,
            trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    return model.requires_grad_(False),Tokenizer.from_file(str(folder/"tokenizer.json"))


def score(model,tokenizer,books,name):
    """Same full prompt bytes for every donor. Use each tokenizer's own BOS policy."""
    enc=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    full=lambda s:tokenizer.encode(s).ids
    colors=[enc(" "+r) for r in ROOMS]
    require(all(len(c)==1 for c in colors),"color width")
    ids=[c[0] for c in colors]
    weight=model.lm_head.weight[ids]
    require(model.lm_head.bias is None,"projection bias")
    total=0
    output=[]
    check=0.
    for j,b in enumerate(books):
        layouts=[probe(b,g,v) for v in range(6) for g in range(3)]
        result=[]
        for start in range(0,len(layouts),6):
            batch=layouts[start:start+6]
            a=torch.tensor([full(p) for p,_ in batch])
            z=torch.tensor([enc(q) for _,qs in batch for q in qs])
            whole=torch.cat((a.repeat_interleave(4,dim=0),z),dim=1)
            require(whole.tolist()==[full(p+q) for p,qs in batch for q in qs],"probe merge")
            if name=="liquid":
                # Hybrid convolution/attention state. Each example gets its own prefix.
                h=model.model(whole,use_cache=False).last_hidden_state[:,-1]
                total+=whole.numel()
            else:
                prefix=model.model(a,use_cache=True).cache
                h=model.model(z,cache=repeat(prefix,4),use_cache=True).last_hidden_state[:,-1]
                total+=a.numel()+z.numel()
            logits=h@weight.T
            require(torch.isfinite(logits).all().item(),"finite logits")
            if j==0 and start==0:
                raw=model.model(whole[:4],use_cache=False).last_hidden_state[:,-1]
                check=float((raw@weight.T-logits[:4]).abs().max())
                require(check<.003,"prefix parity")
            result.append(logits)
        output.append(torch.cat(result).double().reshape(6,3,4,4).tolist())
        print(name,"book",j,flush=True)
    return dict(scores=output,color_ids=ids,forward_tokens=total,initial_check=check)


def run(folder,split,name):
    require(name in DONORS,"unknown donor")
    t=time.perf_counter()
    stamp=lock()
    folder.mkdir(parents=True,exist_ok=True)
    require(not (folder/(name+".json")).exists(),"existing run")
    model,tokenizer=open_donor(name)
    docs=dictionaries(split)
    raw=score(model,tokenizer,docs,name)
    require(lock()==stamp,"source moved")
    write(folder/(name+".json"),dict(**stamp,split=split,name=name,books=digest(docs),**raw))
    print(name,"seconds",round(time.perf_counter()-t,3),flush=True)


if __name__=="__main__":
    run(ROOT/sys.argv[1],sys.argv[2],sys.argv[3])
