"""Write-only donor. It never evaluates a test question or computes a final state."""
import argparse
import time
from common import (check, lock, load_model, calibration, extract, write, write_vault,
                    ids, tok, name_tokens, repeat, torch, LAYERS, PREFIX)
from worlds import COMMON, ROOT, VIEWS, worlds, design


def transitions(model, games):
    # For each gate, complete each possible one-step transition from the rules alone.
    # No visitor, starting assignment, event order or final question enters this pass.
    all_scores = []
    for j in range(0,len(games),3):
        batch = games[j:j+3]
        c = model.model(ids([COMMON+w["rules"] for w in batch]), use_cache=True).cache
        palette = torch.tensor([name_tokens(tok,w["rooms"]) for w in batch])
        scores = []
        for view in VIEWS:
            prompts = [view.format(g,r) for w in batch for g in w["gates"] for r in w["rooms"]]
            h = model.model(ids(prompts), cache=repeat(c,6), use_cache=True).last_hidden_state[:, -1]
            z = model.lm_head(h).gather(1,palette.repeat_interleave(6,0))
            scores.append(z.reshape(len(batch),2,3,3))
        all_scores += torch.stack(scores,1).tolist()
    return all_scores


def run(folder, split):
    stamp = lock()
    start = time.monotonic()
    folder.mkdir(exist_ok=False, parents=True)
    seals = design(tok)
    write(folder/"lock.json",dict(**stamp,split=split,seals=seals))
    model = load_model(360)
    calibration(model,360,worlds("cal"),folder/"donor_cal.npz")
    print("Wrote calibration states",round(time.monotonic()-start),flush=True)
    games = worlds(split)
    # Alphabetical ordering conveys neither gate execution order nor a hidden color assignment.
    for w in games:
        w["gates"] = sorted(w["gates"])
        w["rooms"] = sorted(w["rooms"])
    info = []
    for j in range(0,len(games),4):
        chunk = games[j:j+4]
        values = extract(model,[COMMON+w["body"] for w in chunk],LAYERS)[:,:,len(PREFIX):]
        for i,x in enumerate(values):
            info.append(write_vault(folder/f"past-{j+i:03d}.npz",x.numpy()))
    print("Archived pre-question histories",len(info),round(time.monotonic()-start),flush=True)
    scores = transitions(model,games[::2])
    write(folder/"donor.json",dict(vaults=info,one_step=scores))
    print("Sealed one-step witnesses",len(scores),round(time.monotonic()-start),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("split",choices=("dev","test"))
    a=p.parse_args()
    run(ROOT/a.folder,a.split)
