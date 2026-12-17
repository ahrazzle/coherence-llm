"""Sequential gate writes, with labels used only in the independent scorer."""
import argparse
import time

from common import ids, torch, tok, load_model, read, write, sha
from memory import address_features, retrieve
from operators import fit, transport, discrete
from heads import Head
from support import log_cost
from frames import Alignment, stamp
from scenes import (ROOT, BASE, MODES, PROMPT, GAP, SINK, BLOCK, LAYER, K,
                    require, scenes, check_splits, ask, moves, query, reminder, books, digest)
from cache_ops import allocate, branch, run, size, observe, read_slot
import numpy as np


def dictionary(split):
    folder="dev" if split=="dev" else "evidence"
    original=read(BASE/folder/"donor.json")
    require(original["books"]==digest(books(split)) and original["split"]==split,"book mismatch")
    return original


def one_mode(model,frame,head,scene,records,bank,mode):
    # Two named people, with one stream in each order for each, and independent KV per arm.
    names=scene["names"][:2]
    paths=scene["routes"]
    arms=MODES[mode]
    base=allocate(model,mode)
    run(model,base,[PROMPT+scene["rules"]])
    cache=branch(base,[0,0])
    del base
    run(model,cache,records[:2])
    position=cache.layers[0].total_tokens-3
    start=run(model,branch(cache),[query(n,True) for n in names])
    tier="hot" if mode=="dense" else "cold"
    lanes=[(m,v,j) for m in arms for v in range(2) for j in range(2)]
    who=[j for _,_,j in lanes]
    cache=branch(cache,who)
    evidence=[]
    action=[transport(bank,[i]) for i in range(3)]
    for step in range(len(paths[0])):
        # Consume only the actual previous cached value, after the earlier chunk has completed.
        values,where=read_slot(cache,position)
        require(where==(tier if step==1 else "hot"),"step tier")
        inserted=torch.full((len(lanes),model.config.hidden_size),float("nan"))
        log=[]
        for i,(arm,v,j) in enumerate(lanes):
            gate=paths[v][step]
            if arm=="native":
                continue
            rotation=discrete(bank["table"],[gate]) if arm=="table" else action[gate]
            h,raw,w=frame.advance(values[i:i+1],arm,rotation)
            require(torch.isfinite(h).all().item(),"nonfinite edit")
            inserted[i]=h[0]
            log.append(dict(lane=i,source=raw[0].tolist(),mixture=w[0]))
        text=[moves(paths[v][step],names[j]) for _,v,j in lanes]
        run(model,cache,text,inserted)
        position=cache.layers[0].total_tokens-3
        latest,_=read_slot(cache,position)
        # Compare the same person, step and cache mode to the unedited arm.
        delta=(latest[4:8]-latest[:4]).norm(dim=1)
        require((delta>1.e-6).all().item(),"no native V write")
        if step==0:
            run(model,cache,[GAP]*len(lanes))
            restored,cold=read_slot(cache,position)
            require(cold==tier,"intermediate eviction")
            roundtrip=float((restored-latest).abs().max())
        evidence.append(dict(source=where,log=log,delta=delta.tolist(),slot=position))
    queries=[ask(names[j]) for _,_,j in lanes]
    # Remove the write intervention before any question and score the untouched model head.
    def evaluate(h):
        states={m:h[4*i:4*i+4] for i,m in enumerate(arms)}
        final=states["native"]
        states["end_only"]=torch.cat([head.edit(final[v*2:v*2+2],start,False,transport(bank,route))
                                       for v,route in enumerate(paths)])
        return head.responses(states)
    immediate=evaluate(run(model,branch(cache),queries))
    run(model,cache,[GAP]*len(lanes))
    layer=cache.layers[LAYER]
    metrics=dict(sequence=layer.total_tokens,hot=layer.get_hot_length(),blocks=layer.num_archived_blocks,
                 resident=size(cache),single_bytes=size(branch(cache,[0])),lanes=len(lanes),slot=position,
                 intermediate_delta=roundtrip)
    delayed={}
    telemetry={}
    if mode=="dense":
        delayed=evaluate(run(model,cache,queries))
        # Stock attention on exactly the same concatenated token IDs and on the full fact list.
        def stock(all_people):
            rows=[]
            for _,v,j in lanes[:4]:
                pieces=[PROMPT+scene["rules"]]+(scene["facts"] if all_people else [records[j]])
                for step,g in enumerate(paths[v]):
                    pieces.append(moves(g,names[j]))
                    if not step:
                        pieces.append(GAP)
                pieces.extend([GAP,ask(names[j])])
                rows.append(torch.cat([ids([p]) for p in pieces],1))
            return model.model(torch.cat(rows),use_cache=False).last_hidden_state[:,-1]
        delayed.update(head.responses({"stock":stock(False),"bare":stock(True)}))
        metrics["stock_error"]=max(abs(a-b) for r,s in zip(delayed["stock"],delayed["native"])
                                    for a,b in zip(r["scores"],s["scores"]))
        require(metrics["stock_error"]<.01,"dense control disagrees with stock")

    else:
        def delayed_read(variant,active,prompts):
            with observe(active,position,len(prompts),variant) as stats:
                y=run(model,active,prompts)
            require(stats["calls"]>=len(active.layers) and stats["slots"]>0,"no cold reads")
            telemetry[variant]={k:v.tolist() if torch.is_tensor(v) else v for k,v in stats.items()}
            return y
        delayed=evaluate(delayed_read("radar",branch(cache),queries))
        if mode=="rebase":
            for variant in ("pinned","muted"):
                y=delayed_read(variant,branch(cache,list(range(4,8))),queries[4:8])
                delayed.update(head.responses({variant:y}))
    # Test whether the *last archived value itself* can be made useful again.
    # All three forks include the same neutral words and earlier aligned moves.
    recall={}
    if mode=="rebase":
        forks=branch(cache,list(range(4,8))*3)
        values,tier=read_slot(forks,position)
        require(tier=="cold","final event still hot")
        edit=torch.full((12,model.config.hidden_size),float("nan"))
        for k,source in enumerate(("aligned","permuted")):
            z,raw,w=frame.advance(values[4*k:4*k+4],source,np.eye(4))
            edit[4*k:4*k+4]=z
            recall[source]=dict(source=raw.tolist(),mixture=w)
        run(model,forks,[reminder(names[j]) for _,v,j in lanes[4:8]]*3,edit)
        h=run(model,forks,queries[4:8]*3)
        delayed.update(head.responses(dict(refresh=h[:4],scrambled=h[4:8],neutral=h[8:])))
    return dict(immediate=immediate,delayed=delayed,recall=recall,evidence=evidence,metrics=metrics,
                restores=telemetry)


def main(folder,split,count):
    t=time.perf_counter()
    locked=stamp()
    donor=read(folder/"anchors.json")
    require(all(donor[k]==v for k,v in locked.items()),"anchor source")
    model=load_model(135)
    frame=Alignment(model,donor)
    head=Head(model)
    fn=address_features(model)
    writer=dictionary(split)
    panel=scenes(split)[:16]
    require(not count or split=="dev","no test slicing")
    print("chart matches",frame.matches,flush=True)
    for i,scene in enumerate(panel[:count]):
        bank=fit(np.mean(writer["scores"][i],axis=0,keepdims=True))
        memory=retrieve(fn,scene,71302+i)
        require(all(len(tok.encode(x).ids)==8 for x in memory["recalled"]),"missing starting row")
        results={}
        for mode in MODES:
            results[mode]=one_mode(model,frame,head,scene,memory["recalled"],bank,mode)
            print("world",i,mode,round(time.perf_counter()-t,2),flush=True)
        write(folder/f"world-{i:02d}.json",dict(index=i,results=results,memory=memory,bank=bank))
    require(stamp()==locked,"source moved")
    write(folder/"index.json",dict(**locked,split=split,panels=check_splits(),cases=len(panel[:count]),
          alignment=frame.matches,writer=digest(writer),anchors=sha((folder/"anchors.json").read_bytes())))
    log_cost(t,split,{})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("split",choices=("dev","test"))
    p.add_argument("--count",type=int)
    a=p.parse_args()
    main(ROOT/a.folder,a.split,a.count)
