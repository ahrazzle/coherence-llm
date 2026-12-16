"""Offline recipient. Construct every memory before releasing any evaluation prompts."""
from pathlib import Path
import sys
import time

from common import (lock, load_model, calibration, extract, ids, torch, tok, name_tokens,
                    sha, dump, read, write, load_vault, cache_from, repeat, np, PREFIX)
from transfer import Bridge, prepare, cold
from worlds import COMMON, ROOT, check, design, worlds, questions, question

ARMS = ("none","text","semantic","kv","path","git",
        "opposite","cold","reverse","lookup","literal","notes_only","unrelated","observed_git")


def answer(model, cache, prompt, palette, label):
    y = model.model(prompt,cache=cache,use_cache=True).last_hidden_state[:, -1]
    logits = model.lm_head(y)
    check(torch.isfinite(logits).all().item(), "nonfinite response")
    top = logits.argmax(1)
    scores = logits.gather(1,palette)
    lp = logits.log_softmax(1).gather(1,label[:,None])[:,0]
    return [dict(token=i,word=tok.decode([i],skip_special_tokens=False),palette=s,logp=p)
            for i,s,p in zip(top.tolist(),scores.tolist(),lp.tolist())]


def prep(model, folder, donor):
    calibration(model,135,worlds("cal"),folder/"target_cal.npz")
    bridge = Bridge(folder)
    decoded, notes, translated, quantized = [], [], [], []
    for i,digest in enumerate(donor["vaults"]):
        raw = load_vault(folder/f"past-{i:03d}.npz",digest)
        schema = bridge.symbols(raw)
        text, info = prepare(folder,i,schema,donor["one_step"][i//2])
        decoded.append(info)
        notes.append(text)
        translated.append(torch.from_numpy(bridge.translate(raw)))
        lossy, cost = cold(raw)
        quantized.append(torch.from_numpy(bridge.translate(lossy)))
    write(folder/"unasked.json",dict(decoded=decoded,notes=notes,resident_cold=cost))
    check(len(decoded)==len(donor["vaults"]), "coverage")
    return decoded,notes,torch.stack(translated),torch.stack(quantized)


def run(folder):
    start = time.monotonic()
    stamp = read(folder/"lock.json")
    check(stamp["commit"]==lock()["commit"] and stamp["seals"]==design(tok),"split and source lock")
    split = stamp["split"]
    donor = read(folder/"donor.json")
    model = load_model(135)
    freq = model.model.rotary_emb.inv_freq
    pre = extract(model,[COMMON],range(30))
    # The test history is not passed into any translator or path compiler.
    decoded,notes,translated,quantized = prep(model,folder,donor)
    games = worlds(split)
    print("All states sealed before questions",round(time.monotonic()-start), flush=True)
    rows = []
    parity = 0.
    sem_exact = 0
    for j in range(0,len(games),4):
        batch = games[j:j+4]
        n = len(batch)
        semantic = [x["schema"]["body"] for x in decoded[j:j+n]]
        sem_exact += sum(x==w["body"] for x,w in zip(semantic,batch))
        native = [COMMON+w["body"] for w in batch]
        prefixes = pre.expand(n,-1,-1,-1)
        exact = extract(model,native,range(30))
        a = torch.cat((prefixes,translated[j:j+n]),2)
        b = torch.cat((prefixes,quantized[j:j+n]),2)
        control = a[torch.arange(n)^1]
        outside = translated[(torch.arange(n)+j+2)%len(games)]
        entries = []
        for i,w in enumerate(batch,j):
            for name,kind,truth in questions(w["body"]):
                entries.append(dict(world=i//2,variant=i%2,name=name,kind=kind,truth=truth,
                                    options=sorted(w["rooms"]),responses={}))
        prompt = ids([question(e["kind"],e["name"]) for e in entries])
        palette = torch.tensor([name_tokens(tok,e["options"]) for e in entries])
        labels = torch.tensor(name_tokens(tok,[e["truth"] for e in entries]))
        # The translated prefix is shared by all six queries. Only suffix computation is rerun.
        for arm in ARMS:
            if arm in ("text","semantic"):
                inputs = native if arm=="text" else [COMMON+t for t in semantic]
                c = model.model(ids(inputs),use_cache=True).cache
            else:
                content = dict(none=prefixes, notes_only=prefixes, opposite=control,cold=b,unrelated=torch.cat((prefixes,outside),2)).get(arm,a)
                c = cache_from(content,freq)
                if arm in ("path","git","reverse","lookup","literal","notes_only","observed_git"):
                    key = "git" if arm=="notes_only" else arm
                    c = model.model(ids([t[key] for t in notes[j:j+n]]),cache=c,use_cache=True).cache
            ans = answer(model,repeat(c,6),prompt,palette,labels)
            for entry, item in zip(entries,ans,strict=True):
                entry["responses"][arm]=item
            if arm=="text":
                unrolled = answer(model,repeat(cache_from(exact,freq),6),prompt,palette,labels)
                for x,y in zip(ans,unrolled):
                    parity = max(parity,abs(x["logp"]-y["logp"]),*np.abs(np.subtract(x["palette"],y["palette"])))
                    check(x["token"]==y["token"] and parity<.001,"native cache round trip")
        rows.extend(entries)
        print("Read",len(rows),"questions across",len(ARMS),"arms",round(time.monotonic()-start),flush=True)
    check(stamp["commit"]==lock()["commit"],"run moved")
    write(folder/"answers.json",dict(rows=rows,parity=float(parity),sem_exact=sem_exact))


if __name__=="__main__":
    run(ROOT/sys.argv[1])
