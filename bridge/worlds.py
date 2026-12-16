"""Synthetic archives. Truth and the query set are built only by the evaluator."""
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random

ROOT = Path(".local/bridge")
MODELS = ROOT / "models"
WORDS = ("Tom Ben Mary Lucy Alan Eva Alice Sam Alex Lily Tim Emma Rose Nick George Paul "
         "John Harry Grace Steven Peter Dave Leo Lisa Jack Frank James David Sarah Anna Maria "
         "Bob Emily Tony Jane Mark Carl Helen William Chris Robert Daniel Adam Luke Noah Josh "
         "Simon Charles Michael Carol Taylor Laura Jenny Steve Bill Julia Mario Ray Kelly Greg "
         "Henry Jason Sally Joe Betty Mike Victor Fred Bruce Eric Ryan Oscar Barry Ruby Kevin "
         "Vera Dan Ed Kate Walter Terry Roger").split()
ROOMS = "red blue green yellow black white orange brown gray gold silver pink".split()
GATES = "moon sun star river cloud snow wind stone lake fire rain tree bird fox horse cat dog bear".split()
COMMON = ("<|im_start|>user\nThere are three rooms. Each gate changes the room as shown. "
          "Track the travelers in order.\n")
EVENT = "Everyone uses the {} gate.\n"
RULE = "The {} gate takes {} to {}.\n"
START = "Traveler {} starts in {}.\n"
ASK = "What is the {} room color of {}?<|im_end|>\n<|im_start|>assistant\nThe color is"
VIEWS = ["The {} gate takes {} to", "After using the {} gate from {}, the room color is"]
KINDS = ("starting", "final")
ANSWER = "Traveler {} ends in {}.\n"
SEEDS = {"cal": 713095, "dev": 442036, "test": 926818}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def name_tokens(tok, words):
    ids = [tok.encode(" "+w).ids for w in words]
    check(all(len(x)==1 for x in ids), "not single "+str([w for x,w in zip(ids,words) if len(x)!=1]))
    return [x[0] for x in ids]


def worlds(split):
    """One game per pair of routes. Neither route contains any stated final location."""
    rng = random.Random(SEEDS[split])
    perms = list(permutations(range(3)))
    pairs = [(a,b) for a,b in permutations(perms, 2)
             if all(a[b[i]] != b[a[i]] for i in range(3))]
    check(len(pairs)==18, "noncommuting pairs")
    rng.shuffle(pairs)
    if split == "cal":
        pairs = [(x,x) for x in [rng.choice(perms) for _ in range(16)]]
    if split == "dev":
        pairs = pairs[:2]
    names = {"cal": WORDS[:16], "dev": WORDS[16:22], "test": WORDS[22:]}[split]
    rng.shuffle(names)
    out = []
    for i, (a,b) in enumerate(pairs):
        who = rng.sample(names,3) if split=="cal" else names[3*i:3*i+3]
        gates = rng.sample(GATES,2)
        rooms = rng.sample(ROOMS,3)
        starts = rng.sample(rooms,3)
        rules = [(m,rooms[s],rooms[p[s]]) for m,p in zip(gates,(a,b)) for s in range(3)]
        rng.shuffle(rules)
        facts = list(zip(who, starts, strict=True))
        records = "".join(RULE.format(*x) for x in rules)
        setup = records + "".join(START.format(*x) for x in facts)
        for turn in range(1 if split=="cal" else 2):
            moves = gates[::-1] if turn else gates
            history = setup + "".join(EVENT.format(m) for m in moves)
            out.append(dict(body=history, rules=records, people=who, rooms=rooms, gates=gates))
    return out


def questions(body):
    """Score from the literal world independently of all geometry and operations."""
    import re
    sentences = body.splitlines()
    move = {(m,x):y for m,x,y in re.findall(r"The (\w+) gate takes (\w+) to (\w+)\.",body)}
    actors = re.findall(r"Traveler (\w+) starts in (\w+)\.",body)
    seq = re.findall(r"Everyone uses the (\w+) gate\.",body)
    check((len(sentences),len(move),len(actors),len(seq))==(11,6,3,2), "world schema")
    return [(person,kind,start if kind=="starting" else move[seq[1],move[seq[0],start]])
            for kind in KINDS for person,start in actors]


def design(tok):
    all_splits = {split:worlds(split) for split in SEEDS}
    for a,b in permutations(all_splits,2):
        for key in ("body","rules","people"):
            S = lambda split: {v for w in all_splits[split] for v in
                               (w[key] if key=="people" else [w[key]])}
            check(S(a).isdisjoint(S(b)), key)
    check(len({w["body"] for data in all_splits.values() for w in data})==56,"duplicates")
    name_tokens(tok,WORDS+ROOMS+GATES)
    check(len(set(WORDS))==len(WORDS) and len(WORDS)>=76,"name inventory")
    example = all_splits["cal"][0]
    ids = lambda s: tok.encode(s).ids
    for data in all_splits.values():
        for w in data:
            check(ids(COMMON+w["body"])==ids(COMMON)+ids(w["body"]), "tokenization")
            check(len(ids(w["body"]))==len(ids(example["body"])),"variable length")
            if data is not all_splits["cal"]:
                continue
            for who in w["people"]:
                for kind in KINDS:
                    question = ASK.format(kind,who)
                    check(ids(w["body"]+question)==ids(w["body"])+ids(question),"question boundary")
                    check(len(ids(question))==len(ids(ASK.format(KINDS[0],WORDS[0]))),"question length")
    return {s:sha(dump(data).encode()) for s,data in all_splits.items()}

def question(kind, who):
    verb = {"starting":"starts", "final":"ends"}[kind]
    return ASK.format(kind,who).replace("The color is",f"Traveler {who} {verb} in")
