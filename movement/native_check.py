"""Independent HF cache check and descriptive full-vocabulary next-token diagnostic.

After inspecting the forced choices, check all placement arms, native, packed and
fresh via stock forward, and count exact target token at unconstrained rank one.
The scores describe the same cases. No new model or parameter selection.
"""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import torch
from transformers import DynamicCache

from inference import load, check, sha
from probe import stories
from retrieve import OBJECTS, PALETTE

EVIDENCE = Path("movement/evidence")
MODES = ["native", "fresh", "original_slots", "close_sentence", "close_intro", "common_shift", "packed"]


def shift_key(k, delta, freq):
    # Direct complex multiplication on keys already rotated in the stock cache.
    a,b = k.chunk(2, dim=-1)
    angle = delta[:,None,:,None].double() * freq.double()
    z = torch.complex(a.double(), b.double()) * torch.polar(torch.ones_like(angle), angle)
    return torch.cat([z.real, z.imag], dim=-1).float()


@torch.inference_mode()
def batch(examples, model, freq, refs):
    _, h, q, c, intro, rounds = zip(*examples)
    prefix, ask = (torch.tensor(sum(x, [])) for x in (h,q))
    full = model.model(prefix, use_cache=True).cache
    n, length = prefix.shape
    start = intro[0]
    size = rounds[0]//2
    shift = length - start - size
    choices = torch.tensor(c).repeat_interleave(4, dim=0)
    # An independent literal address. No rotary key or angle used for routing.
    pages = prefix[:, start:].reshape(n, 4, size)
    hits = (pages == ask[:, -2, None, None]).any(-1)
    ids = torch.where(hits, torch.arange(4), -1).amax(-1)
    check((ids >= 0).all().item(), "literal match")
    cols = torch.arange(start+size).repeat(n, 1)
    cols[:, start:] += size*ids[:,None]
    flat = torch.arange(n)[:, None]
    results = [dict(target=int(pair[t]), top={}, err={})
               for pair,t in zip(choices, [1,0,0,1]*(n//4))]
    for mode in MODES:
        if mode in ("native", "fresh"):
            text = prefix if mode == "native" else prefix[flat,cols]
            out = model.model(torch.cat([text,ask], dim=1), use_cache=False)
        else:
            dest = cols.clone()
            origin = length
            if mode != "original_slots":
                dest[:,start:] = torch.arange(length-size,length)
            if mode in ("close_intro", "common_shift", "packed"):
                dest[:,1:start] += shift
            if mode in ("common_shift", "packed"):
                dest[:,0] += shift
            if mode == "packed":
                dest -= shift
                origin -= shift
            check((dest.diff(dim=1)>0).all().item() and dest.max()<origin, "chronology")
            kv = []
            for layer in full.layers:
                sel = cols[:,None,:,None].expand(n,6,start+size,48)
                kv.append((shift_key(layer.keys.gather(2,sel),dest-cols,freq),
                           layer.values.gather(2,sel)))
            cache = DynamicCache(ddp_cache_data=kv)
            pos = torch.arange(origin,origin+ask.shape[1])[None,:]
            out = model.model(ask, cache=cache, position_ids=pos, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1])
        new = logits.gather(1,choices)
        if refs is not None:
            old = torch.tensor([x for ref in refs for x in ref[mode]])
            check((new-old).abs().max().item()<2e-4, "native check "+mode)
            check(torch.equal(new.argmax(-1), old.argmax(-1)), "choice changed "+mode)
            for r,e in zip(results, (new-old).abs().amax(-1).tolist()):
                r["err"][mode] = e
        else:
            for r,pair in zip(results, new.tolist()):
                r.setdefault("pair", {})[mode] = pair
        for r,t in zip(results, logits.argmax(-1).tolist()):
            r["top"][mode] = t
    return results


def summarize(rows):
    check(len(rows)==288, "case count")
    totals = {}
    for mode in MODES:
        hits = [r["target"] == r["top"][mode] for r in rows]
        totals[mode] = dict(greedy=sum(hits),
            complete=sum(all(hits[j:j+4]) for j in range(0, len(rows),4)),
            max_error=max(r["err"][mode] for r in rows),
            frequent=Counter(r["top"][mode] for r in rows).most_common(5))
    return totals


if __name__ == "__main__":
    if len(sys.argv)>1:
        p = Path(sys.argv[1])
        data = json.loads(p.read_bytes())
        check(sha(p.read_bytes()) == p.with_suffix(".sha256").read_text().split()[0], "digest")
        check(json.loads(json.dumps(summarize(data["rows"]))) == data["summary"], "summaries")
        print("Stock-cache and greedy counts verified", sha(p.read_bytes()))
        sys.exit(0)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    check(not git("status", "--porcelain"), "clean source")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, freq = load()
    tasks = list(stories(OBJECTS, PALETTE, "Once upon a time, Tom liked to paint.",
                         "Tom painted the {} {}."))
    refs = []
    for name in ("read", "placement"):
        p = EVIDENCE/(name+".json")
        check(sha(p.read_bytes()) == p.with_suffix(".sha256").read_text().split()[0], "input checksum")
        refs.append(json.loads(p.read_bytes())["rows"])
    combined = [a["color_logits"] | b["color_logits"] for a,b in zip(*refs, strict=True)]
    rows = []
    for i in range(0, len(tasks), 8):
        rows.extend(batch(tasks[i:i+8],model,freq,combined[i:i+8]))
    print(json.dumps(dict(tier="PRELIMINARY / EXPLORATORY", source=git("rev-parse","HEAD"),
                          rows=rows, summary=summarize(rows)), indent=2, allow_nan=False))
