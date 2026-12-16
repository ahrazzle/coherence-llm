"""A hand-specified latest-match reader with full and packed positions."""
from itertools import chain
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import torch
from torch.nn.functional import normalize

from inference import asset, check, load, sha
from probe import (PAIRS, COLORS, stories, read, rotate, project,
                   pack_kivi_groupwise, unpack_kivi_groupwise)
from tally import acc

OBJECTS = [("bus", "train"), ("drum", "bell"), ("pot", "plate"), ("window", "gate"),
           ("ship", "plane"), ("lamp", "clock")]
PALETTE = ["black", "white", "brown", "orange"]
ARMS = ["native", "packed", "original_slots", "cold3", "oldest", "last_any", "mean", "fresh"]


def address(core, prefix, ask, start, size):
    layer = core.layers[0]

    def key(ids):
        content = layer.input_layernorm(core.embed_tokens(ids))
        return normalize(layer.self_attn.k_proj(content), dim=-1)

    # Only the query object and historical keys take part in the match.
    sentences = prefix[:, start:].reshape(len(prefix), 4, size)
    end = prefix[0, start-1]
    check(torch.all(sentences[:, :, -1] == end) and not torch.any(sentences[:, :, :-1] == end),
          "sentence boundaries")
    obj = ask[:, -2]
    similarity = (key(sentences)*key(obj)[:, None, None, :]).sum(-1).amax(-1)
    match = similarity > 1 - 1e-5
    literal = (sentences == obj[:, None, None]).any(-1)
    check(torch.equal(match, literal) and torch.all(match.sum(-1) == 2), "object address")
    idx = match.nonzero()[:, 1].reshape(-1, 2)
    return idx[:, 0], idx[:, 1]


def gather(x, offsets):
    return x.gather(2, offsets[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[-1]))


@torch.inference_mode()
def run_batch(model, freq, examples):
    tags, histories, questions, answers, intro, rounds = zip(*examples)
    start = intro[0]
    size = rounds[0]//2
    check(len(set(intro)) == len(set(rounds)) == 1 and 2*size == rounds[0], "sentence sizes")
    past, ask = (torch.tensor(list(chain(*x))) for x in (histories, questions))
    net = model.model
    first, last = address(net, past, ask, start, size)
    colors = torch.tensor(answers).repeat_interleave(4, 0)
    row = torch.arange(len(past))

    def indices(which):
        return start + size*which[:, None] + torch.arange(size)

    latest = indices(last)
    earliest = indices(first)
    selected = past[row[:, None], latest]
    ids = torch.cat((past[:, :start], selected, ask), dim=1)

    def output(x):
        return model.lm_head(x[:, -1]).gather(1, colors)

    def full(ids):
        return output(net(ids, use_cache=False).last_hidden_state)

    logits = dict(native=full(torch.cat((past, ask), 1)), fresh=full(ids))
    states = net(past, output_hidden_states=True, use_cache=False).hidden_states
    x0 = net.embed_tokens(ask)
    hidden = dict.fromkeys(ARMS[1:-1], x0)
    for i, layer in enumerate(net.layers):
        y = layer.input_layernorm(states[i])
        k = project(layer.self_attn.k_proj, y)
        v = project(layer.self_attn.v_proj, y)
        old = gather(k, earliest), gather(v, earliest)
        new = gather(k, latest), gather(v, latest)
        lab = rotate(k, freq)
        sink = lab[:, :, :start], v[:, :, :start]
        for name in hidden:
            k0, v0 = new
            if name == "oldest":
                k0, v0 = old
            elif name == "last_any":
                k0, v0 = k[:, :, -size:], v[:, :, -size:]
            elif name == "cold3":
                k0, v0 = unpack_kivi_groupwise(pack_kivi_groupwise(*new, n_bits=3, group_size=16))
            elif name == "mean":
                k0, v0 = [(a+b)*.5 for a,b in zip(old, new)]
            if name == "original_slots":
                kr = gather(lab, latest)
                pos = past.shape[1]
            else:
                kr = rotate(k0, freq, start)
                pos = start+size
            kv = torch.cat((sink[0], kr), 2), torch.cat((sink[1], v0), 2)
            hidden[name] = read(layer, hidden[name], kv, freq, pos)
    logits.update({a: output(net.norm(h)) for a,h in hidden.items()})
    results = []
    for j, tag in enumerate(tags):
        sl = slice(4*j, 4*j+4)
        results.append(dict(**tag, selected=last[sl].tolist(),
                            color_logits={a:x[sl].tolist() for a,x in logits.items()}))
    return results


def summarize(rows):
    check(len(rows) == len({tuple(r["objects"]+r["colors"]) for r in rows}) == 72, "case count")
    check(all(r["selected"] == [2, 3, 2, 3] for r in rows), "matched address")
    check(set(chain(*OBJECTS)).isdisjoint(chain(*PAIRS)) and set(COLORS).isdisjoint(PALETTE),
          "object and color disjointness")
    summary = {}
    for arm in ARMS:
        margins, sets, changes, last = [], [], [], []
        for case in rows:
            def one(name):
                a,b,c,d = (x-y for x,y in case["color_logits"][name])
                return [-a,b,c,-d]
            correct = one(arm)
            sets.append(min(correct) > 0)
            margins.extend(correct)
            changes.extend(acc(a) - acc(b) for a,b in zip(correct, one("native")))
            last.extend([-correct[0], correct[1], -correct[2], correct[3]])
        summary[arm] = dict(all_four=sum(sets), correct_equiv=sum(map(acc, margins)),
                            last_color_equiv=sum(map(acc, last)), mean_signed_margin=mean(margins),
                            fixes=sum(t>0 for t in changes), losses=sum(t<0 for t in changes))
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        report = json.loads(p.read_bytes())
        check(sha(p.read_bytes()) == p.with_suffix(".sha256").read_text().split()[0], "digest")
        check(report["summary"] == summarize(report["rows"]), "summary")
        print("All retrieval contrasts verified", sha(p.read_bytes()))
        sys.exit(0)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    check(not git("status", "--porcelain"), "clean checkout required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, freq = load()
    tasks = list(stories(OBJECTS, PALETTE, "Once upon a time, Tom liked to paint.",
                         "Tom painted the {} {}."))
    rows = []
    for j in range(0, len(tasks), 8):
        rows += run_batch(model, freq, tasks[j:j+8])
    print(json.dumps(dict(tier="PRELIMINARY / EXPLORATORY", source=git("rev-parse", "HEAD"),
                          model=sha(asset("stories15M.bin")), tokenizer=sha(asset("tokenizer.bin")),
                          rows=rows, summary=summarize(rows)), indent=2, allow_nan=False))
