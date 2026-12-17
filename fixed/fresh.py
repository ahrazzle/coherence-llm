"""Hold out new dictionaries and journeys for the single-offset follow-up."""
from pathlib import Path
import hashlib
import random
import subprocess
from statistics import mean

from protocol import (PERMS, SEEDS, apply, books, build_panel, dictionaries, digest,
                      old_books, probe, require, signature)

ROOT = Path(".local/fixed")
CALIBRATION = Path("donors/evidence")
SEED = 148375
N = 16
SOURCES = ("donor", "self")
ARMS = tuple(k + suffix for k in SOURCES for suffix in ("", "_fixed", "_table"))


def prompts(b):
    return {probe(b,g,v)[0] for g in range(3) for v in range(6)}


def fresh():
    prior = [maker(s) for maker in (books, old_books, dictionaries) for s in SEEDS]
    seen = {tuple(sorted(b["table"])) for group in prior for b in group}
    paths = {signature(b["table"], 2+(i//2)%2) for group in prior for i,b in enumerate(group)}
    held = {p for group in prior[-2:] for b in group for p in prompts(b)}
    options = {}
    for p in PERMS[1:]:
        options[p] = [list(order) for order in PERMS if all(
            probe({"order":[list(order)],"table":[p]},0,v)[0] not in held for v in range(6))]
    available = [p for p in options if options[p]]
    rng = random.Random(SEED)
    result = []
    for i in range(N):
        n = 2+(i//2)%2
        for _ in range(10000):
            table = rng.sample(available,3)
            key, route = tuple(sorted(table)), signature(table,n)
            if key in seen or route in paths:
                continue
            if all(apply(table,range(n),s)!=apply(table,range(n)[::-1],s) for s in range(4)):
                break
        else:
            raise RuntimeError("no admissible book")
        seen.add(key)
        paths.add(route)
        b = dict(table=table,order=[rng.choice(options[p]) for p in table])
        require(not prompts(b).intersection(held),"calibration prompt")
        result.append(b)
    return result


def games():
    return build_panel("test",fresh(),SEED+807)


def offset(scores):
    # The diagonal contrast is linear, so averaging over views commutes with it.
    require(len(scores)==16 and all(len(b)==6 for b in scores),"calibration count")
    return mean(mean(m[i][i] for i in range(4)) -
                mean(m[i][j] for i in range(4) for j in range(4) if i!=j)
                for b in scores for view in b for m in view)


def stamp():
    git = lambda *args: subprocess.check_output(["git",*args])
    require(not git("status","--porcelain").strip(),"dirty source")
    archive = git("archive","HEAD","fixed","donors","recall","stream","small","bridge")
    return dict(commit=git("rev-parse","HEAD").decode().strip(),
                pre_run_bundle_sha256=hashlib.sha256(archive).hexdigest())
