"""Common offline CPU utilities for the frozen model arms."""
import resource
import subprocess
import sys
import time

from common import (ids, repeat, tok, load_model, name_tokens, read, write, np, torch, sha)
from cases import GATES, ROOMS, NAMES, books, require, ROOT, calibration_probe

COLORS = name_tokens(tok, ROOMS)
name_tokens(tok, NAMES)
name_tokens(tok, GATES)


def stamp():
    git = lambda *args: subprocess.check_output(["git", *args])
    require(not git("status","--porcelain").strip(), "dirty code")
    return dict(source=git("rev-parse","HEAD").decode().strip(),
                pre_run_bundle_sha256=sha(git("archive","HEAD","bridge","small")))


def log_cost(start, stage, counters):
    # Report separately, never put clocks into byte-exact science receipts.
    print(dict(stage=stage, seconds=round(time.perf_counter()-start,3),
               peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               platform=sys.platform, **counters), flush=True)


def hidden(model, prefixes, queries, counts):
    """Share each prefix among its four questions. Uniform lengths per call."""
    for prefix,group in zip(prefixes,queries,strict=True):
        ids0=tok.encode(prefix).ids
        require(all(ids0+tok.encode(x).ids==tok.encode(prefix+x).ids for x in group),"probe boundary")
    inp = ids(prefixes)
    q = ids([x for group in queries for x in group])
    require(len(q)==4*len(inp), "question count")
    counts["tokens"] += inp.numel()+q.numel()
    cache = model.model(inp, use_cache=True).cache
    return model.model(q, cache=repeat(cache,4), use_cache=True).last_hidden_state[:, -1].reshape(
        len(inp),4,-1)


def witnesses(model, split, counts):
    rules = books(split)
    logits = np.empty((len(rules),2,3,4,4))
    for view in range(2):
        for i in range(0,len(rules),4):
            prompts = [calibration_probe(b, gate, view) for b in rules[i:i+4] for gate in range(3)]
            prefix, queries = zip(*prompts)
            h = hidden(model,prefix,queries,counts)
            color_scores = h @ model.lm_head.weight[COLORS].T
            logits[i:i+4,view] = color_scores.reshape(-1,3,4,4).numpy()
    require(np.isfinite(logits).all(),"nonfinite one-step scores")
    return logits
