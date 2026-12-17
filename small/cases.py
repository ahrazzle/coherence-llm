"""Four-room stories. The writer receives dictionaries only, never requests or journeys."""
from itertools import permutations
from pathlib import Path
import random
import hashlib
import json

ROOT = Path(".local/small")
ROOMS = ("blue", "green", "red", "white")
GATES = ("cloud", "lake", "tree")
NAMES = ("Sophie Nancy Edgar Andy Jess Clara Quinn Julie Kay Jill Eve Max Finn Lucas Lane Jake "
         "Omar Matt Hans Erin Linda Louis Lee Dean Brian Sandy Sue Scott Molly Hope Heather Karl "
         "Larry Ashley Roy Ivan Jim Mira Amy June Ana Oliver Sara Gary Leon Annie Susan Ann Mia Meg "
         "Kim Marco Amelia Iris Owen Louise Ian Thomas Ted Phil Morgan April Jesse Ross Richard Florence").split()
PERMS = list(permutations(range(4)))
SEEDS = {"dev": 320498, "test": 966481}
SIZES = {"dev": 4, "test": 32}
ARMS = [f"R{r}C{c}O{o}" for r in range(2) for c in range(2) for o in range(2)]
PROMPT = ("<|im_start|>user\nThe rooms are blue, green, red and white. People may share rooms. "
          "Each gate moves everyone according to its rules.\n")
FACT = "Traveler {} starts in {}.\n"
MOVE = "Everyone uses the {} gate.\n"
RULE = "The {} gate takes {} to {}.\n"
ASK = ("What is the {} room color of {}?<|im_end|>\n<|im_start|>assistant\nTraveler {} {} in")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def apply(table, route, start):
    for op in route:
        start = table[op][start]
    return start


def books(split):
    """Rulebook split. Require the first two moves or all three to interact, as appropriate."""
    rng = random.Random(SEEDS[split])
    result = []
    for i in range(SIZES[split]):
        used = range(2 + ((i // 2) % 2))
        while True:
            table = rng.sample(PERMS[1:], 3)
            if all(apply(table, used, s) != apply(table, used[::-1], s) for s in range(4)):
                break
        order = [rng.sample(range(4), 4) for _ in range(3)]
        result.append(dict(table=table, order=order))
    return result


def games(split):
    """The starting assignments and the questions are generated outside the writer."""
    rng = random.Random(SEEDS[split]+9127)
    names = NAMES[:16] if split == "dev" else NAMES[16:]
    out = []
    for i, book in enumerate(books(split)):
        rooms = rng.sample(range(4), 4)
        if i % 2:
            rooms[3] = rooms[0]
            rng.shuffle(rooms)
        people = rng.sample(names, 4)
        presentation = rng.sample(range(4), 4)
        facts = [FACT.format(people[j], ROOMS[rooms[j]]) for j in presentation]
        rules = "".join(RULE.format(g, ROOMS[j], ROOMS[book["table"][m][j]])
                        for m, g in enumerate(GATES) for j in book["order"][m])
        first = list(range(2 + ((i // 2) % 2)))
        if rng.randrange(2):
            first.reverse()
        out.append(dict(names=people, starts=rooms, facts=facts, rules=rules, routes=[first, first[::-1]]))
    return out


def split_seals():
    sets = [games(s) for s in SEEDS]
    books_used = [b["table"] for s in SEEDS for b in books(s)]
    require(len({tuple(sorted(t)) for t in books_used}) == len(books_used), "rulebook overlap")
    require(len({g["rules"] for group in sets for g in group}) == len(books_used), "text overlap")
    require(not {x for g in sets[0] for x in g["names"]} & {x for g in sets[1] for x in g["names"]},
            "traveler overlap")
    return {s:digest(group) for s, group in zip(SEEDS,sets)}


def query(name, start):
    return ASK.format("starting" if start else "final", name, name, "starts" if start else "ends")


def step_probes(book, gate, view):
    """All four transitions, in presentation order. No single-row hint or end label."""
    g = GATES[gate]
    table = book["table"][gate]
    if view == 0:
        template = "The {} gate takes {} to"
    else:
        template = "{} gate: {} ->"
    prefix = "<|im_start|>user\nUse these rules.\n" + "".join(
        template.format(g, ROOMS[j])+" "+ROOMS[table[j]]+".\n" for j in book["order"][gate])
    return prefix, [template.format(g, r) for r in ROOMS]


def calibration_probe(book, gate, view):
    # The instruction variant selected on the dev split, with both list orders.
    order=book["order"][gate][::1 if view==0 else -1]
    prefix="<|im_start|>user\nAnswer with just the matching color from the list.\n"
    prefix+="".join(f"{ROOMS[j]} -> {ROOMS[book['table'][gate][j]]}\n" for j in order)
    return prefix, [f"What comes after {r}?<|im_end|>\n<|im_start|>assistant\nThe answer is" for r in ROOMS]
