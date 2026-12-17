"""Build one shared, question-blind history per writer and fork it for all late queries."""
from pathlib import Path
import sys
import time
import numpy as np

from common import ids, tok, load_model, torch, read, write, sha
from cases import GATES, MOVE, PROMPT, require, digest
from support import COLORS, log_cost
from operators import fit, transport, discrete
from frames import Alignment
from scenes import GAP, LAYER, READ_LAYER
from cache_ops import allocate, branch, read_slot, size
from coherence_llm.memory import attach_fold_memory
from panel import ARCHIVE, NOTICE, KINDS, TAIL, dictionaries, scenes, questions, seals
from router import cold_rows, index_keys, route, baselines, lifted, inverse_projection, vocabulary, recover, match
from writer import ROOT, lock

WRITES=("native","aligned","table","local")
LIMIT=5


def forward(model,cache,x,positions=None,edits=None):
    before=cache.layers[0].total_tokens
    calls=[]
    def inject(module,inputs):
        h=inputs[0].clone()
        h[:,positions]=torch.where(torch.isfinite(edits),edits,h[:,positions])
        calls.append(1)
        return (h,)+inputs[1:]
    hook=None
    try:
        if edits is not None:
            hook=model.model.layers[LAYER].register_forward_pre_hook(inject)
        with attach_fold_memory(model,cache=cache):
            out=model.model(x,cache=cache,use_cache=True,
                            position_ids=torch.arange(before,before+x.shape[1])[None])
    finally:
        if hook is not None:
            hook.remove()
    require(len(calls)==int(edits is not None),"edit count")
    require(all(l.total_tokens==l.get_hot_length()+l.archived_tokens==before+x.shape[1]
                for l in cache.layers),"mass")
    return out.last_hidden_state[:,-1]


def write_history(model,frame,g,bank):
    """The initial record order and every successive posting order are independently shuffled."""
    cache=allocate(model,"rebase")
    first=g["orders"][0]
    facts="".join(g["facts"][i] for i in first)
    prefix=PROMPT+g["rules"]
    text=ids([prefix+facts])
    require(text.shape[1]==ids([prefix]).shape[1]+40,"fact width")
    forward(model,cache,text)
    slots={j:text.shape[1]-40+10*k+7 for k,j in enumerate(first)}
    cache=branch(cache,[0]*len(WRITES))
    steps=[]
    for step,gate in enumerate(g["path"]):
        order=g["orders"][step+1]
        header=MOVE.format(GATES[gate])
        postings=[f"Traveler {g['names'][j]} the {g['roles'][j].split()[0]} is now inside.\n"
                  for j in order]
        text=ids([header+"".join(postings)])
        markers=[text.shape[1]-40+10*k+7 for k in range(4)]
        require(text.shape[1]==47 and (text[0,markers]==ids([" inside"]).item()).all().item(),
                "event layout")
        tags=text[0,torch.tensor(markers)[:,None]-torch.tensor([5,3])]
        require(torch.equal(tags,ids([" "+g["names"][j]+" "+g["roles"][j].split()[0]
                                      for j in order])),"tag layout")
        previous=[read_slot(cache,slots[j]) for j in order]
        if step:
            require(all(tier=="cold" for _,tier in previous),"intermediate still hot")
        values=torch.stack([row for row,_ in previous],1)
        edits=torch.full((4,4,model.config.hidden_size),float("nan"))
        log={}
        for lane,mode in enumerate(WRITES[1:],1):
            op=discrete(bank["table"],[gate]) if mode=="table" else transport(bank,[gate])
            h,scores,mix=frame.advance(values[lane],mode,op)
            require(torch.isfinite(h).all().item(),"step")
            edits[lane]=h
            log[mode]=dict(source=scores.tolist(),mixture=mix)
        start=cache.layers[0].total_tokens
        forward(model,cache,text.expand(4,-1),markers,edits)
        slots={j:start+p for j,p in zip(order,markers)}
        steps.append(dict(order=order,slots=list(slots.values()),evidence=log,
                          sources=[tier for _,tier in previous]))
        forward(model,cache,ids([GAP]*4))
    # Order by physical posting time. The router gets only the projected tags.
    directory=list(slots.values())
    keys=index_keys(cache,directory)
    return cache,steps,keys,tags


def stopped(piece):
    return any(c in piece for c in (".","!","?","\n","<|"))


def generate(model,cache,text):
    """Greedy bounded completions. No changes to answer states or model weights."""
    output=[dict(tokens=[],pieces=[]) for _ in range(len(text))]
    x=ids(text)
    for step in range(LIMIT):
        h=forward(model,cache,x)
        logits=model.lm_head(h)
        require(torch.isfinite(logits).all().item(),"finite logits")
        x=logits.argmax(-1,keepdim=True)
        if not step:
            colors=logits[:,COLORS].tolist()
            z=torch.logsumexp(logits,1).tolist()
        for i,t in enumerate(x.flatten().tolist()):
            row=output[i]
            if "stop" in row:
                continue
            if not step:
                row.update(scores=colors[i],log_z=z[i])
            piece=tok.decode([t],skip_special_tokens=False)
            row["tokens"].append(t)
            row["pieces"].append(piece)
            if stopped(piece):
                row["stop"]=True
        if all("stop" in row for row in output):
            break
    for row in output:
        row.setdefault("stop",False)
    return output


def ask_group(model,projection,g,keys,decoded,tags,steps,kind):
    prompts=questions(g,kind)
    q=ids(prompts)
    sims=route(model,q,keys)
    boilerplate=[ids([s])[0] for s in ("What is the final room color of"," the traveler who","?")]
    sims["lifted"],sims["focused"]=lifted(model,q,keys,projection,boilerplate)
    sims["automatic"]=match(model,q,boilerplate,decoded)
    chosen=sims["automatic"].argmax(-1).tolist()
    literal,sims["unfiltered_embedding"]=baselines(model,q,tags)
    embedding=match(model,q,boilerplate,tags)
    require(kind=="name" or not (q[:,:,None,None]==tags[None,None]).any().item(),"token shortcut")
    # The ground-truth address is confined to one positive control, after automatic routing.
    positions=[steps[-1]["order"].index(j) for j in g["queries"]]
    previous=steps[-2]["order"]
    stale=[previous.index(steps[-1]["order"][i]) for i in chosen]
    specs={"native":(0,None),"ambient":(1,None),"neutral":(1,None),
           "automatic":(1,chosen),"continuous":(1,sims["lifted"].argmax(-1).tolist()),
           "raw":(1,sims["focused"].argmax(-1).tolist()),
           "embedding":(1,embedding.argmax(-1).tolist()),"literal":(1,literal.tolist()),"address":(1,positions),
           "other_question":(1,chosen[1:]+chosen[:1]),"stale":(1,stale),
           "table":(2,chosen),"local":(3,chosen)}
    # Identical routes with identical questions share a single forward pass.
    plan=[]
    refs={}
    for arm,(lane,rows) in specs.items():
        refs[arm]=[]
        for j in range(4):
            slot=None if rows is None else steps[-2 if arm=="stale" else -1]["slots"][rows[j]]
            record=(j,lane,slot,arm not in ("native","ambient"))
            if record not in plan:
                plan.append(record)
            refs[arm].append(plan.index(record))
    return dict(prompts=prompts,signals={k:y.tolist() for k,y in sims.items()},
                embedding=embedding.tolist(),literal=literal.tolist(),plan=plan,refs=refs)


def run_questions(model,frame,cache,groups):
    # Reuse the same selected reminder across questions. Read the native V only after routing.
    pairs=list(dict.fromkeys((lane,pos) for group in groups.values()
                             for _,lane,pos,note in group["plan"] if note))
    active=branch(cache,[lane for lane,_ in pairs])
    positions=list(dict.fromkeys(pos for lane,pos in pairs if pos is not None))
    _,values=cold_rows(cache.layers[READ_LAYER],positions)
    edits=torch.full((len(pairs),1,model.config.hidden_size),float("nan"))
    recalled=[]
    for i,(lane,pos) in enumerate(pairs):
        record=dict(lane=lane,slot=pos)
        if pos is not None:
            v=values[lane,positions.index(pos)]
            h,raw,mix=frame.advance(v[None],WRITES[lane],np.eye(4))
            require(torch.isfinite(h).all().item(),"recall")
            edits[i,0]=h[0]
            record.update(source=raw[0].tolist(),mixture=mix[0])
        recalled.append(record)
    note=ids([NOTICE]*len(pairs))
    require((note[:,-3]==ids([" there"]).item()).all().item(),"reminder offset")
    forward(model,active,note,[-3],edits)
    for kind,group in groups.items():
        rows=[None]*len(group["plan"])
        for refresh in (False,True):
            batch=[(i,j,pairs.index((lane,pos)) if refresh else lane)
                   for i,(j,lane,pos,show) in enumerate(group["plan"]) if show==refresh]
            lanes=[l for _,_,l in batch]
            fork=branch(active if refresh else cache,lanes)
            out=generate(model,fork,[group["prompts"][j]+TAIL for _,j,_ in batch])
            for (i,_,_),r in zip(batch,out,strict=True):
                rows[i]=r
        group["answers"]=rows
    return recalled


def main(folder):
    start=time.perf_counter()
    stamp=lock()
    teacher=read(folder/"donor.json")
    split=teacher["split"]
    require(all(teacher[k]==v for k,v in stamp.items()) and
            teacher["books"]==digest(dictionaries(split)),"teacher stamp")
    model=load_model(135)
    frame=Alignment(model,read(Path(ARCHIVE)))
    codebook=vocabulary(model)
    projection=inverse_projection(model)
    splits=seals()
    for i,g in enumerate(scenes(split)):
        bank=fit(np.mean(teacher["scores"][i],axis=0,keepdims=True))
        cache,steps,keys,tags=write_history(model,frame,g,bank)
        layer=cache.layers[0]
        before=(layer.total_tokens,layer.num_archived_blocks,size(cache))
        strength,decoded=recover(keys,codebook)
        groups={kind:ask_group(model,projection,g,keys,decoded,tags,steps,kind) for kind in KINDS}
        notes=run_questions(model,frame,cache,groups)
        require(before==(layer.total_tokens,layer.num_archived_blocks,size(cache)),"branch mutation")
        write(folder/f"book-{i:02d}.json",dict(index=i,bank=bank,steps=steps,notes=notes,
              groups=groups,cache=before,tag_ids=tags.tolist(),compressed_tags=[x.tolist() for x in keys],
              recovered=decoded.tolist(),cosine=strength.tolist()))
        print("book",i,round(time.perf_counter()-start,2),flush=True)
        del cache
    require(lock()==stamp,"source changed")
    write(folder/"index.json",dict(**stamp,split=split,panels=splits,teacher=digest(teacher),
                                   chart=sha(Path(ARCHIVE).read_bytes()),matches=frame.matches,
                                   codebook_bytes=codebook.untyped_storage().nbytes()))
    log_cost(start,"reader",{})


if __name__=="__main__":
    main(ROOT/sys.argv[1])
