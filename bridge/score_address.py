"""Verify the existing-case readout diagnostic without importing either model."""
import argparse
import itertools
import math
from pathlib import Path
import subprocess

from score import best, check, load, paired, save, score, sha

LOCK = "b3dcf7e41de9d2f3000f89b6436453eab97ad995"
EVIDENCE = Path("bridge/evidence")


def witness_details(archive):
    candidates = [0, 0]
    multi = 0
    top_correct = other_correct = 0
    complete = [0, 0]
    for entry in archive["decoded"][::2]:
        weights = entry["git"]["weights"]
        check(len(weights) == 2 and all(math.isfinite(w) for w in weights), "view weights")
        top = max(range(2), key=weights.__getitem__)
        multi += min(weights) > 0
        candidates[top] += 1
        correct = [sum(a == b for row, actual in zip(view, entry["schema"]["table"])
                       for a, b in zip(row, actual)) for view in entry["witness"]]
        for j in (0, 1):
            complete[j] += correct[j] == 6
        top_correct += correct[top]
        other_correct += correct[1 - top]
    return dict(higher_weight=candidates, both_nonzero=multi, complete_tables=complete,
                retained_step_correct=top_correct, other_step_correct=other_correct)


def summarize(folder, name):
    raw = load(folder, name)
    check(raw["commit"] == LOCK and raw["pre_run_bundle_sha256"] == sha(
        subprocess.check_output(["git", "archive", LOCK, "bridge"])), "source lock")
    check(sha((EVIDENCE / "answers.json").read_bytes()) == raw["rows_sha256"], "question source")
    score(EVIDENCE)
    previous = load(EVIDENCE, "answers.json")
    archive = load(EVIDENCE, "unasked.json")
    rows = [r for r in previous["rows"] if r["kind"] == "final"]
    truth = [r["truth"] for r in rows]
    results, overlap = {}, {}
    for source, context, view, order in itertools.product(("observed_git", "git"),
            ("cache", "prompt"), ("all", "last", "one"), ("same", "twin")):
        key = ".".join((source, context, view, order))
        responses = raw["outcomes"][key]
        supplied = []
        for row in rows:
            i = 2*row["world"] + (row["variant"] ^ int(order == "twin"))
            decoded = archive["decoded"][i]
            schema = decoded["schema"]
            j = schema["names"].index(row["name"])
            supplied.append(schema["rooms"][decoded["summaries"][source][j]])
        words = [x["word"].strip().lower() for x in responses]
        check(all(math.isfinite(x["logp"]) for x in responses), key)
        results[key] = dict(**paired(words, truth),
                            followed=sum(w == t for w, t in zip(words, supplied)),
                            supplied_correct=sum(t == y for t, y in zip(supplied, truth)),
                            mean_nll=-math.fsum(x["logp"] for x in responses)/len(rows),
                            restricted=sum(r["options"][best(x["palette"])] == r["truth"]
                                           for r, x in zip(rows, responses)))
        if view == "all":
            replications = {
                ("cache", "observed_git", "same"): ("observed_git", "literal"),
                ("cache", "git", "same"): ("git",),
                ("cache", "git", "twin"): ("reverse",),
                ("prompt", "git", "same"): ("notes_only",)}
            for arm in replications.get((context, source, order), ()):
                overlap[arm] = sum(x["token"] == r["responses"][arm]["token"]
                                   for r, x in zip(rows, responses))
    check(set(results) == set(raw["outcomes"]), "coverage")
    return dict(commit=LOCK, conditions=results, main_token_agreement=overlap,
                witnesses=witness_details(archive),
                pre_run_bundle_sha256=raw["pre_run_bundle_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path, help="Compare to a separately generated JSON replay")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = summarize(EVIDENCE, "readout.json")
    if args.compare:
        check((EVIDENCE/"readout.json").read_bytes() == args.compare.read_bytes(), "byte replay")
        check(summarize(args.compare.parent, args.compare.name) == result, "replay summary")
    if args.write:
        check(args.compare is not None, "include replay")
        save(EVIDENCE, "readout_summary.json", result)
    else:
        check(result == load(EVIDENCE, "readout_summary.json"), "readout summary")
    print(len(result["conditions"]), "readout conditions verified. Matching tokens out of 108",
          result["main_token_agreement"])
