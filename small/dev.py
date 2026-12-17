"""Development-only comparison of single-gate readings. No held-out schedules."""
import json
from cases import ROOT, ROOMS, GATES, books, step_probes, PERMS
from support import hidden, load_model, COLORS, np, write, stamp


def example(b, gate, view):
    if view < 2:
        return step_probes(b,gate,view)
    lines, question = [
        ("{} -> {}","What comes after {}?"),
        ("{} -> {}","{} ->"),
        ("{} is paired with {}.","What is paired with {}?"),
        ("From {} you go to {}.","Starting from {}, where do you go?"),
        ("{} = {}", "What is the value of {}?"),
        ("{}: {}", "What is the color for {}?"),
        ("The "+GATES[gate]+" gate takes {} to {}.", "The "+GATES[gate]+" gate takes {} to"),
    ][view-2]
    p="<|im_start|>user\nAnswer with just the matching color from the list.\n"
    p+="".join(lines.format(ROOMS[j],ROOMS[b["table"][gate][j]])+"\n" for j in b["order"][gate])
    return p,[question.format(r)+"<|im_end|>\n<|im_start|>assistant\n" for r in ROOMS]


if __name__=="__main__":
    lock=stamp()
    model=load_model(360)
    from support import tok
    bare=[tok.encode(c).ids for c in ROOMS]
    print(bare)
    y=np.array([g for b in books("dev") for g in b["table"]])
    data=[]
    for view in range(9):
        prefix, queries=zip(*(example(b,g,view) for b in books("dev") for g in range(3)))
        if view>=2:
            queries=[[q+"The answer is" for q in group] for group in queries]
        h=hidden(model,prefix,queries,{"tokens":0})
        z=(h @ model.lm_head.weight[COLORS].T).numpy()
        perm=np.array([max(PERMS,key=lambda p:sum(m[j,p[j]] for j in range(4))) for m in z])
        r=dict(view=view,raw=int((z.argmax(-1)==y).sum()),joint=int((perm==y).sum()))
        print(r,flush=True)
        data.append(dict(**r,scores=z.tolist()))
    write(ROOT/"wording.json",dict(**lock,rows=data))
