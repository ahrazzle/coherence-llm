"""Recipient and unassisted comparison runs. No end-room answers are inputs to the model."""
import argparse
from cases import (ROOT, PROMPT, MOVE, ARMS, GATES, games, books, require, digest,
                   query, split_seals)
from support import (ids, tok, stamp, load_model, read, write, witnesses, log_cost, time, np,
                     torch, repeat)
from memory import retrieve, address_features
from heads import Head
from operators import fit, transport, discrete


def states(model, game, choices, counts):
    """One shared rule prefix, independent causal continuations. No cache write across queries."""
    p=ids([PROMPT+game["rules"]])
    prefix=model.model(p,use_cache=True).cache
    counts["tokens"]+=p.numel()
    out={}
    for mode,facts in choices.items():
        # A radar abstention leaves this reader with no starting record.
        requests={}
        for j,name in enumerate(game["names"]):
            for idx,route in enumerate([[]]+game["routes"]):
                text=facts[j]+"".join(MOVE.format(GATES[k]) for k in route)+query(name,idx==0)
                x=ids([text])[0]
                require(p[0].tolist()+x.tolist()==tok.encode(PROMPT+game["rules"]+text).ids,"prompt boundary")
                requests.setdefault(len(x),[]).append(((mode,idx,j),x))
        for batch in requests.values():
            key,x=zip(*batch)
            q=torch.stack(x)
            counts["tokens"]+=q.numel()
            h=model.model(q,cache=repeat(prefix,len(batch)),use_cache=True).last_hidden_state[:,-1]
            out.update(zip(key,h,strict=True))
    return {(mode,idx):torch.stack([out[mode,idx,j] for j in range(4)])
            for mode in choices for idx in range(3)}


def recipient(model, head, address, game, book, index, source, own, counts):
    bank=fit(source)
    self_bank=fit(own)
    memory=retrieve(address,game,8721+index)
    sel=memory["recalled"]
    full=["".join(game["facts"])]*4
    h=states(model,game,{"all":full,"one":sel,"decoy":sel[1:]+sel[:1]},counts)
    starts=head.responses({k:h[k,0] for k in ("all","one","decoy")})
    results=[]
    for v,route in enumerate(game["routes"],1):
        act=transport(bank,route)
        interventions={}
        for r,mode in enumerate(("all","one")):
            for c in range(2):
                for o in range(2):
                    interventions[f"R{r}C{c}O{o}"]=head.edit(
                        h[mode,v],h[mode,0],c,act if o else None)
        require(list(interventions)==ARMS,"arms")
        # Ablations of the full combination. Swap one component only.
        control={"self":transport(self_bank,route),"reverse":transport(bank,route[::-1]),
                 "table":discrete(bank["table"],route),"identity":np.eye(4),
                 "explicit":discrete(book["table"],route)}
        for name,t in control.items():
            interventions[name]=head.edit(h["one",v],h["one",0],True,t)
        interventions["decoy"]=head.edit(h["decoy",v],h["decoy",0],True,act)
        results.append(head.responses(interventions))
    return dict(memory=memory,bank=bank,self_bank=self_bank,starts=starts,final=results)


def run(folder,large):
    start=time.perf_counter()
    lock=stamp()
    donor=read(folder/"donor.json")
    split=donor["split"]
    require(all(donor[k]==v for k,v in lock.items()) and donor["books"]==digest(books(split)),
            "writer and reader must have the same source and rulebooks")
    if large:
        require((folder/"small.json").is_file(),"run the recipient before the independent comparator")
    model=load_model(360 if large else 135)
    head=Head(model)
    counts={"tokens":0}
    if not large:
        address=address_features(model)
        own=witnesses(model,split,counts)
        counts["self_calibration"]=counts["tokens"]
    rows=[]
    for i,(game,b) in enumerate(zip(games(split),books(split),strict=True)):
        if large:
            h=states(model,game,{"all":["".join(game["facts"])]*4},counts)
            result=head.responses({str(i):h["all",i] for i in range(3)})
            rows.append(dict(starts=result["0"],final=[result["1"],result["2"]]))
        else:
            rows.append(recipient(model,head,address,game,b,i,donor["scores"][i],own[i],counts))
        if (i+1)%4==0:
            print("worlds",i+1,round(time.perf_counter()-start,1),flush=True)
    require(stamp()==lock,"source changed")
    label="large" if large else "small"
    extras={} if large else dict(own_scores=own.tolist())
    write(folder/(label+".json"),dict(**lock,split=split,seals=split_seals(),rows=rows,**extras))
    log_cost(start,label,counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--large",action="store_true")
    a=p.parse_args()
    run(ROOT/a.folder,a.large)
