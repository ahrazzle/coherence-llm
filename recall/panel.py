"""Make gate dictionaries before any query, and reproducible, disjoint traveler panels."""
from cases import PERMS, PROMPT, RULE, GATES, ROOMS, apply, books, digest, require
from worlds import WORDS
import random

ARCHIVE = "stream/evidence/anchors.json"
SEEDS = {"dev": 862313, "test": 985734}
COUNTS = {"dev": 2, "test": 16}
ROLES = {
    "dev": ("architect designs buildings", "coach trains athletes",
            "scientist runs experiments", "reporter reports news"),
    "test": ("pilot flies planes", "doctor treats patients", "farmer grows crops",
             "teacher teaches students", "artist paints pictures", "driver drives cars",
             "singer performs songs", "writer writes novels", "judge decides cases",
             "chef prepares meals", "dentist fixes teeth", "soldier fights battles",
             "photographer takes photos", "actor plays characters", "baker makes bread",
             "mechanic repairs engines"),
}
NOTICE = "The final room color is there.\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\nThe final room color is"
ARMS = ("native", "ambient", "neutral", "automatic", "continuous", "raw", "embedding", "literal", "address",
        "other_question", "stale", "table", "local")
KINDS = ("name", "description")


def dictionaries(split):
    rng = random.Random(SEEDS[split])
    def signature(table,n):
        used = tuple(table[:n])
        return min(used,used[::-1])
    previous = [books(s) for s in SEEDS] + ([dictionaries("dev")] if split=="test" else [])
    seen = {tuple(sorted(b["table"])) for group in previous for b in group}
    paths = {signature(b["table"],2+(j//2)%2) for group in previous for j,b in enumerate(group)}
    result = []
    for i in range(COUNTS[split]):
        gates = range(2 + (i//2)%2)
        while True:
            table = rng.sample(PERMS[1:], 3)
            if tuple(sorted(table)) in seen or signature(table,len(gates)) in paths:
                continue
            if all(apply(table, gates, j) != apply(table, gates[::-1], j) for j in range(4)):
                break
        seen.add(tuple(sorted(table)))
        paths.add(signature(table,len(gates)))
        result.append(dict(table=table, order=[rng.sample(range(4), 4) for _ in range(3)]))
    return result


def scenes(split):
    pool = WORDS[4:20] if split == "dev" else WORDS[20:]
    rng = random.Random(SEEDS[split] + 17)
    jobs = []
    while len(jobs) < 4*COUNTS[split]:
        jobs += rng.sample(ROLES[split], len(ROLES[split]))
    result = []
    for i,book in enumerate(dictionaries(split)):
        names = rng.sample(pool, 4)
        roles = jobs[i*4:i*4+4]
        start = rng.sample(ROOMS,4)
        if i%2:
            start[-1] = start[0]
            rng.shuffle(start)
        facts = [f"Traveler {names[j]} the {roles[j].split()[0]} starts in {start[j]}.\n"
                 for j in range(4)]
        rules = "".join(RULE.format(g,ROOMS[j],ROOMS[book["table"][k][j]])
                        for k,g in enumerate(GATES) for j in book["order"][k])
        path = list(range(2+(i//2)%2))
        if (i//4)%2:
            path.reverse()
        orders = [rng.sample(range(4),4) for _ in range(len(path)+1)]
        result.append(dict(names=names, roles=roles, facts=facts, rules=rules, path=path,
                           orders=orders, queries=rng.sample(range(4),4)))
    return result


def questions(g,kind):
    out=[]
    for j in g["queries"]:
        ref = g["names"][j] if kind=="name" else "the traveler who "+g["roles"][j].split(" ",1)[1]
        out.append("What is the final room color of "+ref+"?")
    return out


def seals():
    panels = {s:scenes(s) for s in SEEDS}
    entries = [tuple(sorted(b["table"])) for split in SEEDS
               for b in dictionaries(split)+books(split)]
    require(len(set(entries))==len(entries),"overlapping rulebooks")
    for field in ("names","roles"):
        sets = [{x for g in games for x in g[field]} for games in panels.values()]
        require(sets[0].isdisjoint(sets[1]),field)
    for games in panels.values():
        for g in games:
            tags = set(g["names"]+[r.split()[0] for r in g["roles"]])
            require(len(tags)==8, "duplicated tags")
            for q in questions(g,"description"):
                require(tags.isdisjoint(q.rstrip("?").split()),"literal cue in description")
    return {s:digest(games) for s,games in panels.items()}
