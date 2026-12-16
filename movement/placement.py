"""Move one contiguous region at a time without changing the selected history."""
import json
from pathlib import Path
import subprocess
import sys

import torch

from inference import asset, check, load, sha
from probe import stories, project, rotate, read
from retrieve import OBJECTS, PALETTE, address, gather
from tally import acc

ARMS = ["original_slots", "close_sentence", "close_intro", "common_shift"]
REFERENCE = Path("movement/evidence/read.json")


@torch.inference_mode()
def batch(model, freq, examples):
    tags, histories, queries, colors, starts, lengths = zip(*examples)
    start, size = starts[0], lengths[0]//2
    past, ask = [torch.tensor(sum(xs, [])) for xs in (histories, queries)]
    net = model.model
    _, last = address(net, past, ask, start, size)
    index = start + last[:, None]*size + torch.arange(size)
    pre = net(past, use_cache=False, output_hidden_states=True).hidden_states
    xs = dict.fromkeys(ARMS, net.embed_tokens(ask))
    shift = past.shape[1] - start - size
    for i, layer in enumerate(net.layers):
        u = layer.input_layernorm(pre[i])
        k = project(layer.self_attn.k_proj, u)
        v = project(layer.self_attn.v_proj, u)
        values = torch.cat((v[:, :, :start], gather(v, index)), 2)
        old = rotate(k, freq)
        near = rotate(gather(k, index), freq, start+shift)
        intro = old[:, :, :start]
        shifted = rotate(k[:, :, :start], freq, shift)
        moved = torch.cat((intro[:, :, :1], shifted[:, :, 1:]), 2)
        for arm, (base, page) in zip(ARMS, [(intro, gather(old, index)), (intro, near),
                                            (moved, near), (shifted, near)], strict=True):
            kv = torch.cat((base, page), 2), values
            xs[arm] = read(layer, xs[arm], kv, freq, past.shape[1])
    candidates = torch.tensor(colors).repeat_interleave(4, 0)
    scores = {a:model.lm_head(net.norm(x)[:, -1]).gather(1, candidates) for a,x in xs.items()}
    return [dict(**tag, color_logits={a:x[4*j:4*j+4].tolist() for a,x in scores.items()})
            for j,tag in enumerate(tags)]


def summarize(rows, ref):
    check(len(ref["rows"]) == len(rows) == 72, "coverage")
    got = {a:[] for a in ARMS}
    diffs = {"original_slots":0., "common_shift":0., "adjacent":0.}
    for old, new in zip(ref["rows"], rows, strict=True):
        check(all(old[key] == list(new[key]) for key in ("objects", "colors")), "same case")
        x, y = old["color_logits"], new["color_logits"]
        for arm, target in [("original_slots", x["original_slots"]), ("common_shift", x["packed"]),
                            ("adjacent", y["original_slots"])]:
            cand = y["close_sentence" if arm=="adjacent" else arm]
            for j in ([1,3] if arm=="adjacent" else range(4)):
                diffs[arm] = max(diffs[arm], *(abs(l-r) for l,r in zip(cand[j], target[j])))
        for arm in ARMS:
            got[arm] += [acc(s*(a-b)) for (a,b),s in zip(y[arm], [-1,1,1,-1], strict=True)]
    check(max(diffs.values()) < 2e-4, "position parity")
    out = {}
    prev = got[ARMS[0]]
    for arm, vals in got.items():
        out[arm] = dict(correct=sum(vals), slot3=sum(vals[::2]), slot4=sum(vals[1::2]),
                        all_four=sum(min(vals[i:i+4])>0.5 for i in range(0, len(vals), 4)),
                        gain=sum(x>y for x,y in zip(vals,prev)), loss=sum(x<y for x,y in zip(vals,prev)))
        prev = vals
    return {"max_error":diffs,"arms":out}


if __name__ == "__main__":
    ref = json.loads(REFERENCE.read_bytes())
    check(sha(REFERENCE.read_bytes()) == REFERENCE.with_suffix(".sha256").read_text().split()[0], "input")
    if len(sys.argv)>1:
        p = Path(sys.argv[1])
        saved = json.loads(p.read_bytes())
        check(sha(p.read_bytes()) == p.with_suffix(".sha256").read_text().split()[0], "digest")
        check(saved["summary"] == summarize(saved["rows"], ref), "recount")
        print("Position controls verified", sha(p.read_bytes()))
        sys.exit(0)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    check(not git("status", "--porcelain"), "clean revision")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, freq = load()
    tasks = list(stories(OBJECTS, PALETTE, "Once upon a time, Tom liked to paint.",
                         "Tom painted the {} {}."))
    rows = []
    for i in range(0, len(tasks), 8):
        rows.extend(batch(model, freq, tasks[i:i+8]))
    print(json.dumps(dict(tier="PRELIMINARY / EXPLORATORY", source=git("rev-parse","HEAD"),
                          reference=sha(REFERENCE.read_bytes()), model=sha(asset("stories15M.bin")),
                          rows=rows, summary=summarize(rows,ref)), indent=2, allow_nan=False))
