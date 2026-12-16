"""Paired readout of closed key paths and causal cache interventions on Stories15M."""
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch
import transformers

from coherence_llm.foldcore_archive import spherical_transport
from coherence_llm.memory.quant import pack_kivi_groupwise, unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, rope_cos_sin
from inference import asset, check, load, sha
from tally import summarize

PAIRS = [("ball", "hat"), ("car", "boat"), ("box", "bag"), ("chair", "table"),
         ("door", "wall"), ("cup", "book"), ("doll", "house"), ("star", "flower")]
COLORS = ["red", "blue", "green", "yellow"]
ARMS = ["native", "storage", "relocate", "first_only", "cold3", "mean"]
OPEN = "Once upon a time, Lucy liked to paint."
QUESTION = "Now the {} was"
EVENT = "Lucy painted the {} {}."


def encoder():
    binary = asset("tokenizer.bin")
    start = 4
    pieces, ids, score = [], {}, []
    for i in range(32000):
        s, size = struct.unpack_from("<fi", binary, start)
        piece = binary[start + 8:start + 8 + size]
        pieces.append(piece)
        ids[piece] = i
        score.append(s)
        start += 8 + size
    check(start == len(binary), "tokenizer size")

    def encode(text):
        raw = b" " + text.encode("ascii")
        toks = [ids[bytes([x])] for x in raw]
        while True:
            options = [(score[t], -j, t) for j, (a, b) in enumerate(zip(toks, toks[1:]))
                       if (t := ids.get(pieces[a] + pieces[b])) is not None]
            if not options:
                check(b"".join(pieces[i] for i in toks) == raw, "round trip")
                return toks
            _, j, t = max(options)
            toks[-j:2-j] = [t]

    return encode


def stories(pairs=PAIRS, palette=COLORS, opening=OPEN, event=EVENT, question=QUESTION):
    encode = encoder()
    prefix = [1] + encode(opening)
    for nouns, colors, rev in product(pairs, combinations(palette, 2), (False, True)):
        objects = nouns[::-1] if rev else nouns
        pages = [" ".join(event.format(obj, col) for obj, col in zip(objects, pair))
                 for pair in (colors, colors[::-1])]
        answers = [encode(c) for c in colors]
        check(all(len(a) == 1 for a in answers), "single-token color")
        page_ids = [encode(x) for x in pages]
        r = len(page_ids[0])
        check(all(len(t) == r and t[-1] == prefix[-1] for t in page_ids), "closed rounds")
        prompts, queries = [], []
        for order, q in product(range(2), repeat=2):
            text = question.format(objects[q])
            parts = [opening, pages[order], pages[1-order], text]
            h = prefix + page_ids[order] + page_ids[1-order]
            check(h + encode(text) == [1] + encode(" ".join(parts)), "fragment boundary")
            prompts.append(h)
            queries.append(encode(text))
        for q in range(2):
            a, b = [prompts[j] + queries[j] for j in (q, 2+q)]
            check(a != b and Counter(a) == Counter(b) and a[-1] == b[-1], "matched tokens")
            check(Counter(zip(a, a[1:])) == Counter(zip(b, b[1:])), "matched edges")
        check(queries[0][-2] != queries[1][-2], "object position")
        yield (dict(objects=objects, colors=colors), prompts, queries,
               [a[0] for a in answers], len(prefix), r)


def project(fn, x):
    return fn(x).view(len(x), x.shape[1], 6, 48).transpose(1, 2)


def rotate(x, freq, start=0):
    pos = torch.arange(start, start+x.shape[2])
    return apply_rope(x, *rope_cos_sin(freq, pos))


def corners(history, queries, start):
    """One pair of closed first-layer paths per head, shared across the two questions."""
    keys = history[[0, 2], :, start-1:].double().numpy()
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    diff = (queries[0, :, -2] - queries[1, :, -2]).double().numpy()
    out = []
    for h, (a, b) in enumerate(zip(keys[0], keys[1])):
        n = (len(a)-1)//2
        first = spherical_transport(a[:n+1])
        second = spherical_transport(a[n:])
        ab, ba = second.after(first).R, first.after(second).R
        origin = a[0]
        t = diff[h] - (diff[h] @ origin)*origin
        check(np.linalg.norm(t) > 1e-10, "tangent direction")
        t /= np.linalg.norm(t)
        errors = dict(
            endpoint=max(np.linalg.norm(ab @ origin-origin), np.linalg.norm(ba @ origin-origin)),
            lag=np.linalg.norm(a[:-1].T @ a[1:] - b[:-1].T @ b[1:]),
            trace=abs(np.trace(ab) - np.trace(ba)),
            replay=max(np.linalg.norm(ab-spherical_transport(a).R),
                       np.linalg.norm(ba-spherical_transport(b).R)))
        check(max(errors.values()) < 1e-9, "key path checks")
        out.append(dict(gap=float(np.linalg.norm(ab @ t - ba @ t)), **errors))
    return out


def exchange(x, start, r):
    return torch.cat((x[:, :, :start], x[:, :, start+r:], x[:, :, start:start+r]), 2)


def cache_reads(k, v, layer, freq, start, r):
    lab = rotate(k, freq)
    yield lab, v
    yield exchange(lab, start, r), exchange(v, start, r)
    moved = rotate(exchange(k, start, r), freq), exchange(v, start, r)
    yield moved
    yield moved if layer == 0 else (lab, v)
    ks, vs = [lab[:, :, :start]], [v[:, :, :start]]
    for s in (start, start+r):
        block = pack_kivi_groupwise(lab[:, :, s:s+r], v[:, :, s:s+r], n_bits=3, group_size=16)
        kc, vc = unpack_kivi_groupwise(block)
        ks.append(kc)
        vs.append(vc)
    yield torch.cat(ks, 2), torch.cat(vs, 2)

    def merged(x):
        z = (x[:, :, start:start+r] + x[:, :, start+r:]) * .5
        return torch.cat((x[:, :, :start], z, z), 2)

    yield rotate(merged(k), freq), merged(v)


def read(layer, hidden, kv, freq, pos):
    x = layer.input_layernorm(hidden)
    attn = layer.self_attn
    q = rotate(project(attn.q_proj, x), freq, pos)
    k = torch.cat((kv[0], rotate(project(attn.k_proj, x), freq, pos)), 2)
    v = torch.cat((kv[1], project(attn.v_proj, x)), 2)
    # The number of visible past rows can differ from the absolute question position.
    mask = torch.ones(len(x[0]), k.shape[2], dtype=torch.bool).triu(kv[0].shape[2]+1)
    scores = (q @ k.transpose(-1, -2)) * attn.scaling
    values = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
    y = hidden + attn.o_proj(values.transpose(1, 2).reshape_as(hidden))
    return y + layer.mlp(layer.post_attention_layernorm(y))


@torch.inference_mode()
def probe(model, freq, examples):
    meta, prefix, question, choices, pre, page = zip(*examples)
    check(len(set(pre)) == len(set(page)) == 1, "fixed round size")
    start, r = pre[0], page[0]
    context = torch.tensor(sum(prefix, []))
    ask = torch.tensor(sum(question, []))
    colors = torch.tensor(choices).repeat_interleave(4, dim=0)
    past = context.shape[1]
    core = model.model
    logits = lambda h: model.lm_head(h[:, -1]).gather(1, colors)
    reference = logits(core(torch.cat((context, ask), 1), use_cache=False).last_hidden_state)
    # The prefill is run without any part of the question or answer.
    original = core(context, output_hidden_states=True, use_cache=False).hidden_states
    x0 = core.embed_tokens(ask)
    arms = {a: x0 for a in ARMS}
    records = [dict(**m, key_change=[]) for m in meta]
    for i, layer in enumerate(core.layers):
        y = layer.input_layernorm(original[i])
        k = project(layer.self_attn.k_proj, y)
        v = project(layer.self_attn.v_proj, y)
        if i == 0:
            q = project(layer.self_attn.q_proj, layer.input_layernorm(x0))
            for j, row in enumerate(records):
                sl = slice(4*j, 4*j+4)
                row["geometry"] = corners(k[sl], q[sl], start)
        aligned = exchange(k, start, r)[::4, :, start:]
        other = k[2::4, :, start:]
        dist = (aligned-other).flatten(1).norm(dim=1) / other.flatten(1).norm(dim=1)
        for row, d in zip(records, dist, strict=True):
            row["key_change"].append(float(d))
        for name, kv in zip(ARMS, cache_reads(k, v, i, freq, start, r), strict=True):
            if name == "relocate" and i == 0:
                for swapped, native in zip(kv, (rotate(k, freq), v)):
                    check((swapped[::4]-native[2::4]).abs().max().item() < 2e-5, "relocation")
            arms[name] = read(layer, arms[name], kv, freq, past)
    scores = {a: logits(core.norm(x)) for a, x in arms.items()}
    for j, row in enumerate(records):
        sl = slice(4*j, 4*j+4)
        row["color_logits"] = {a: x[sl].tolist() for a, x in scores.items()}
        row["split_error"] = float((scores["native"][sl] - reference[sl]).abs().max())
        row["storage_error"] = float((scores["native"][sl] - scores["storage"][sl]).abs().max())
        check(max(row["split_error"], row["storage_error"]) < 2e-4, "cache parity")
    return records


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, freq = load()
    inputs = list(stories())
    rows = []
    for j in range(0, len(inputs), 8):
        rows += probe(model, freq, inputs[j:j+8])
    return rows


if __name__ == "__main__":
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    check(not git("status", "--porcelain"), "clean source required")
    sources = ["movement/probe.py", "movement/tally.py", "movement/DESIGN.md", "inference.py"]
    imported = ["foldcore_archive/path_transport.py", "memory/quant.py", "memory/rope.py"]
    hashes = {p: sha(Path(p).read_bytes()) for p in sources}
    for p in imported:
        hashes[p] = sha((Path(".local/llm/coherence_llm") / p).read_bytes())
    rows = run()
    print(json.dumps(dict(tier="PRELIMINARY / EXPLORATORY", source=git("rev-parse", "HEAD"),
                          input_sha256=hashes, model=sha(asset("stories15M.bin")),
                          tokenizer=sha(asset("tokenizer.bin")), torch=torch.__version__,
                          transformers=transformers.__version__, numpy=np.__version__,
                          rows=rows, summary=summarize(rows)), indent=2, allow_nan=False))
