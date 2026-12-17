"""Small warm CPU diagnostic, independent of the locked inference and decision tests.

Run in one process per mode. Includes prompt building, retrieval, both opposing journeys
and next-word selection. Excludes loading the model and harvesting the archived moves.
"""
from pathlib import Path
import argparse
import resource
import statistics
import time
from cases import games, PROMPT, MOVE, GATES, query, require
from support import load_model, ids, repeat, torch, read, write
from memory import address_features, retrieve
from operators import transport
from heads import Head


def execute(model, head, address, game, index, bank):
    text=PROMPT+game["rules"]
    if bank is None:
        text+="".join(game["facts"])
        records=[""]*4
    else:
        records=retrieve(address,game,index+8721)["recalled"]
    p=ids([text])
    context=model.model(p,use_cache=True).cache
    tokens=p.numel()

    def run(route):
        nonlocal tokens
        steps="".join(MOVE.format(GATES[g]) for g in route)
        q=ids([row+steps+query(person,not route)
               for row,person in zip(records,game["names"],strict=True)])
        tokens+=q.numel()
        return model.model(q,cache=repeat(context,4),use_cache=True).last_hidden_state[:,-1]

    initial=run([]) if bank is not None else None
    hidden=[]
    for route in game["routes"]:
        final=run(route)
        if bank is not None:
            final=head.edit(final,initial,True,transport(bank,route))
        hidden.append(final)
    words=model.lm_head(torch.cat(hidden)).argmax(1).tolist()
    return words,tokens


def run_trial(mode):
    size=360 if mode=="large" else 135
    upgraded=mode=="full"
    folder=Path("small/evidence")
    # Separate precomputed actions from test labels. No actions are fitted during timing.
    data=read(folder/("large.json" if size==360 else "small.json"))["rows"]
    model=load_model(size)
    head=Head(model) if upgraded else None
    address=address_features(model) if upgraded else None
    cases=games("test")
    # One warm-up book outside the measured block.
    execute(model,head,address,cases[-1],31,data[-1]["bank"] if upgraded else None)
    times=[]
    for i,g in enumerate(cases[:4]):
        row=data[i]
        bank=row["bank"] if upgraded else None
        begin=time.perf_counter()
        words,n=execute(model,head,address,g,i,bank)
        dt=time.perf_counter()-begin
        target=[y["token"] for v in row["final"] for y in
                (v if size==360 else v["R1C1O1" if upgraded else "R0C0O0"])]
        times.append(dict(world=i,tokens=n,seconds=dt,matched=sum(a==b for a,b in zip(words,target,strict=True))))
    return dict(mode=mode,rows=times,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                median_seconds=statistics.median(t["seconds"] for t in times))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["small","large","full"])
    ap.add_argument("destination",type=Path)
    args=ap.parse_args()
    result=run_trial(args.mode)
    write(args.destination,result)
    print(result)
