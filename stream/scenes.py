"""A matched intervention on the previous rulebooks, using fresh starting records."""
from pathlib import Path
import random
from cases import (GATES, ROOMS, PROMPT, FACT, MOVE, games, books, require, digest, NAMES,
                   query, apply)
from worlds import WORDS

ROOT=Path(".local/stream")
LAYER=1
READ_LAYER=2
WINDOW=24
BLOCK=16
SINK=4
K=2
GAP=("Travelers wait at the station. The clock is on the wall. A bell will ring soon. "
     "Please stay seated.\n")*2
ANCHORS=tuple(("blue green red white black yellow brown pink orange gold silver gray dark light "
               "purple violet grey olive rose peach bronze copper cream tan wine ivory cyan crystal "
               "lime navy indigo sky lavender steel bright soft warm cool pale smooth stone metal "
               "amber coral cherry").split())
CAL_NAMES=WORDS[:4]
MODES={"dense":("native","aligned"),"fold":("native","aligned"),
       "rebase":("native","aligned","permuted","local","table")}
SEEDS={"dev":724003,"test":192872}
BASE=Path("small")


def scenes(split):
    rng=random.Random(SEEDS[split])
    pool=WORDS[4:20] if split=="dev" else WORDS[20:]
    out=[]
    for i,g in enumerate(games(split)):
        names=rng.sample(pool,4)
        rooms=rng.sample(range(4),4)
        if i%2:
            rooms[-1]=rooms[0]
            rng.shuffle(rooms)
        facts=[FACT.format(names[j],ROOMS[rooms[j]]) for j in rng.sample(range(4),4)]
        out.append(dict(names=names,facts=facts,rules=g["rules"],routes=g["routes"]))
    return out


def check_splits():
    require(not set(WORDS)&set(NAMES) and ANCHORS[:4]==ROOMS,"anchor vocabulary")
    panels={s:scenes(s) for s in SEEDS}
    people=lambda s:{n for g in panels[s] for n in g["names"]}
    require(not people("dev")&people("test") and not set(CAL_NAMES)&people("test"),"people")
    require(len({tuple(g["facts"]) for ss in panels.values() for g in ss})==36,"stories")
    return {s:digest(g) for s,g in panels.items()}


def moves(gate,person):
    return MOVE.format(GATES[gate])+f"Traveler {person} is now inside.\n"


def ask(name):
    return (f"What is the final room color of {name}? Choose blue, green, red or white."
            f"<|im_end|>\n<|im_start|>assistant\nThe final room color of {name} is")
