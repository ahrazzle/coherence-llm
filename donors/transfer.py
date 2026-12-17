"""Transfer real gate operators from independently isolated model probes into native FoldKV."""
from pathlib import Path
import sys
import time

import numpy as np

from common import load_model, ids, read, write, torch
from operators import fit, assignment, transport, discrete
from cache_ops import allocate, branch, read_slot
from frames import Alignment
from recall.reader import forward, generate
from router import cold_rows, index_keys, vocabulary, match, recover
from scenes import READ_LAYER, GAP
from panel import KINDS, ARCHIVE, NOTICE, TAIL, questions
from cases import MOVE, PROMPT
from protocol import ARMS, DONORS, ROOT, panel, dictionaries, GATES, digest, lock, require, splits


def operations(samples):
    """Allocate single-donor, pooled and matched evidence controls without test answers."""
    means=np.stack([np.mean(samples[k][:2],axis=0) for k in DONORS])
    banks={k:fit(means[j:j+1]) for j,k in enumerate(DONORS)}
    banks["pooled"]=fit(means)
    banks["mean"]=fit(np.mean(means,axis=0,keepdims=True))
    for k in DONORS:
        banks[k+"6"]=fit(np.mean(samples[k],axis=0,keepdims=True))
    # Compare against the same three rounded assignments. Resolve vote ties by
    # the lexicographically first maximum agreement bijection.
    witnesses=np.array(banks["pooled"]["witnesses"])
    votes=np.eye(4)[witnesses].sum(0)
    vote=[assignment(m) for m in votes]
    matrices={k:np.stack([transport(b,[g]) for g in range(3)]) for k,b in banks.items()}
    matrices["vote"]=np.stack([discrete(vote,[g]) for g in range(3)])
    # Only average actions in their common four-color evidence coordinates.
    matrices["action_mean"]=np.mean([matrices[k] for k in DONORS],axis=0)
    require(set(matrices)==set(ARMS) and all(np.isfinite(m).all() for m in matrices.values()),"bank")
    return banks,vote,matrices


def history(model,frame,game,actions):
    # Share a lane only if ALL of its induced matrices are identical.
    lanes=["native"]
    references={}
    for arm in ARMS:
        same=next((i for i,k in enumerate(lanes[1:],1) if np.array_equal(actions[k],actions[arm])),None)
        if same is None:
            same=len(lanes)
            lanes.append(arm)
        references[arm]=same
    n=len(lanes)
    cache=allocate(model,"rebase")
    initial=game["orders"][0]
    base=PROMPT+game["rules"]
    prefix=ids([base+"".join(game["facts"][j] for j in initial)])
    require(prefix.shape[1]==ids([base]).shape[1]+40,"fact spans")
    forward(model,cache,prefix)
    slots={j:prefix.shape[1]-40+10*i+7 for i,j in enumerate(initial)}
    cache=branch(cache,[0]*n)
    records=[]
    for step,g in enumerate(game["path"]):
        order=game["orders"][step+1]
        text=MOVE.format(GATES[g])+"".join(
            f"Traveler {game['names'][j]} the {game['roles'][j].split()[0]} is now inside.\n"
            for j in order)
        x=ids([text])
        markers=[14+10*j for j in range(4)]
        require(x.shape[1]==47 and (x[0,markers]==ids([" inside"]).item()).all().item(),"layout")
        previous=[read_slot(cache,slots[j]) for j in order]
        require(not step or all(t=="cold" for _,t in previous),"cold chaining")
        values=torch.stack([v for v,_ in previous],1)
        insert=torch.full((n,4,model.config.hidden_size),float("nan"))
        evidence={}
        for lane,arm in enumerate(lanes[1:],1):
            h,raw,mix=frame.advance(values[lane],"aligned",actions[arm][g])
            require(torch.isfinite(h).all().item(),"state")
            insert[lane]=h
            evidence[arm]=dict(source=raw.tolist(),mixture=mix)
        start=cache.layers[0].total_tokens
        forward(model,cache,x.expand(n,-1),markers,insert)
        slots={j:start+k for j,k in zip(order,markers)}
        records.append(dict(gate=g,order=order,slots=list(slots.values()),log=evidence,
                            tiers=[t for _,t in previous]))
        forward(model,cache,ids([GAP]*n))
    return cache,records,lanes,references


def answer(model,frame,cache,game,records,lanes,codebook):
    positions=records[-1]["slots"]
    # Blind automatic address. Controls on model words are diagnostic only.
    keys=index_keys(cache,positions)
    strength,decoded=recover(keys,codebook)
    template=[ids([s])[0] for s in ("What is the final room color of"," the traveler who","?")]
    selections={}
    for kind in KINDS:
        prompts=questions(game,kind)
        scores=match(model,ids(prompts),template,decoded)
        require(torch.isfinite(scores).all().item(),"selection")
        selections[kind]=dict(prompts=prompts,similarity=scores.tolist(),
                              choices=scores.argmax(-1).tolist())
    _,values=cold_rows(cache.layers[READ_LAYER],positions)
    # Prepare the four possible retrievals once per lane, then fork by selected slot.
    n=len(lanes)
    state=values[1:].reshape(4*(n-1),-1)
    h,raw,mix=frame.advance(state,"aligned",np.eye(4))
    require(torch.isfinite(h).all().item(),"reminder")
    keys=[i for i in range(1,n) for _ in range(4)]
    active=branch(cache,keys)
    note=ids([NOTICE]*len(keys))
    require((note[:,-3]==ids([" there"]).item()).all().item(),"note layout")
    forward(model,active,note,[-3],h[:,None])
    for item in selections.values():
        text=[q+TAIL for q in item["prompts"]]
        answers={"native":generate(model,branch(cache,[0]*4),text)}
        indices=[4*i+slot for i in range(n-1) for slot in item["choices"]]
        # A fixed upper bound on simultaneous forks limits peak CPU memory.
        for start in range(0,len(indices),16):
            chunk=indices[start:start+16]
            out=generate(model,branch(active,chunk),text*(len(chunk)//4))
            for i in range(0,len(chunk),4):
                answers[lanes[1+(start+i)//4]]=out[i:i+4]
        item["answers"]=answers
    return dict(queries=selections,decoded=decoded.tolist(),strength=strength.tolist(),
                notes={arm:dict(source=raw[4*i:4*i+4].tolist(),mixture=mix[4*i:4*i+4])
                       for i,arm in enumerate(lanes[1:])})


def run(folder,split,development=False):
    t=time.perf_counter()
    stamp=lock()
    inputs={name:read(folder/(name+".json")) for name in DONORS}
    for k,data in inputs.items():
        require(data["name"]==k and data["split"]==split and
                data["books"]==digest(dictionaries(split)),"teacher")
        require(all(data[a]==v for a,v in stamp.items()) or
                (development and split=="dev" and data["commit"]=="62471539de15b7bfb95954e94de02cb652ca0bb8"),
                "source mismatch")
    model=load_model(135)
    frame=Alignment(model,read(Path(ARCHIVE)))
    codebook=vocabulary(model)
    seals=splits()
    for i,g in enumerate(panel(split)):
        banks,vote,actions=operations({k:v["scores"][i] for k,v in inputs.items()})
        cache,steps,lanes,refs=history(model,frame,g,actions)
        layer=cache.layers[0]
        observed=answer(model,frame,cache,g,steps,lanes,codebook)
        write(folder/f"book-{i:02d}.json",dict(index=i,banks=banks,vote=vote,steps=steps,
              actions={k:v.tolist() for k,v in actions.items()},lanes=lanes,refs=refs,
              length=layer.total_tokens,blocks=layer.num_archived_blocks,**observed))
        print(i,len(lanes),round(time.perf_counter()-t,2),flush=True)
        del cache
    require(lock()==stamp,"source moved")
    write(folder/"index.json",dict(**stamp,split=split,panels=seals,
          teachers={k:digest(d) for k,d in inputs.items()},chart=digest(read(Path(ARCHIVE)))))


if __name__=="__main__":
    run(ROOT/sys.argv[1],sys.argv[2],sys.argv[2]=="dev")
