"""Only one-step completions. End this process before starting any test journeys."""
import argparse
from cases import ROOT, books, digest, require
from support import stamp, load_model, witnesses, write, time, log_cost


def run(folder,split):
    start=time.perf_counter()
    lock=stamp()
    folder.mkdir(parents=True,exist_ok=False)
    counts={"tokens":0}
    logits=witnesses(load_model(360),split,counts)
    require(stamp()==lock,"source moved")
    write(folder/"donor.json",dict(**lock,split=split,books=digest(books(split)),scores=logits.tolist()))
    log_cost(start,"donor",counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("split",choices=("dev","test"))
    a=p.parse_args()
    run(ROOT/a.folder,a.split)
