"""Re-score the locked transfer experiment with Python's standard library."""
import argparse
import itertools
import json
import math
from pathlib import Path
import re
import subprocess

from worlds import ANSWER, KINDS, SEEDS, check, dump, questions, sha, worlds

LOCK = "ea4fc769bae2fcc7c635e23e443f9240670b8d06"
ARMS = ("none", "text", "semantic", "kv", "path", "git", "opposite", "cold",
        "reverse", "lookup", "literal", "notes_only", "unrelated", "observed_git")
NOTES = ("path", "git", "reverse", "lookup", "literal", "observed_git")


def load(folder, name):
    raw = (folder / name).read_bytes()
    check((folder / (name + ".sha256")).read_text().split() == [sha(raw), name], name)
    return json.loads(raw)


def save(folder, name, value):
    raw = (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with (folder / name).open("xb") as f:
        f.write(raw)
    with (folder / (name + ".sha256")).open("x") as f:
        f.write(sha(raw) + "  " + name + "\n")


def check_split(stamp):
    data = {s: worlds(s) for s in SEEDS}
    check(stamp["commit"] == LOCK and stamp["split"] == "test", "run")
    check(sha(subprocess.check_output(["git", "archive", LOCK, "bridge"])) ==
          stamp["pre_run_bundle_sha256"], "bundle")
    check(stamp["seals"] == {s: sha(dump(g).encode()) for s, g in data.items()}, "split")
    for left, right in itertools.combinations(data.values(), 2):
        for key in ("rules", "body", "people"):
            def members(games):
                return {v for game in games for v in
                        (game[key] if key == "people" else [game[key]])}
            check(members(left).isdisjoint(members(right)), key)
    return data["test"]


def best(scores):
    check(len(scores) == 3 and all(map(math.isfinite, scores)), "palette")
    return max(range(3), key=scores.__getitem__)


def audit_routes(games, archive, donor, folder):
    # Compare pre-question notes to an independent reading of the generated stories.
    step = [0, 0]
    exact = 0
    answers = {k: [] for k in NOTES}
    decoded = archive["decoded"]
    check(len(games) == len(donor["vaults"]) == len(decoded) == len(archive["notes"]) == 36,
          "archived histories")
    check(len(donor["one_step"]) == 18, "witness count")
    for i, (game, item) in enumerate(zip(games, decoded)):
        schema = item["schema"]
        exact += schema["body"] == game["body"]
        colors = sorted(game["rooms"])
        rules = {(g, x): y for g, x, y in
                 re.findall(r"The (\w+) gate takes (\w+) to (\w+)\.", game["rules"])}
        for v, view in enumerate(donor["one_step"][i // 2]):
            for j, gate in enumerate(sorted(game["gates"])):
                for k, color in enumerate(colors):
                    guess = best(view[j][k])
                    check(guess == item["witness"][v][j][k], "one-step choice")
                    if i % 2 == 0:
                        step[v] += colors[guess] == rules[gate, color]
        for key, prefix in (("git", "git"), ("observed", "obs"), ("path", "polar")):
            action = item[key]
            check([best(x) for x in action["scores"]] == action["pred"], "action scores")
            check(action["pred"] == item["summaries"]["observed_git" if key == "observed" else key],
                  "action decode")
            page = folder / f"{prefix}-{i:03d}.vault"
            if page.exists():
                check(sha(page.read_bytes()) == action["digest"], "page")
        for key in NOTES:
            predicted = [schema["rooms"][j] for j in item["summaries"][key]]
            rendered = "".join(ANSWER.format(n, y) for n, y in
                               zip(schema["names"], predicted, strict=True))
            check(rendered == archive["notes"][i][key], "note")
            answers[key].extend(predicted)
        check(item["summaries"]["reverse"] == decoded[i ^ 1]["summaries"]["git"],
              "reversal vs other history")
    return answers, exact, step


def paired(pred, truth):
    ok = [p == t for p, t in zip(pred, truth, strict=True)]
    pairs = [(i, i+3) for i in range(len(pred)) if i % 6 < 3]
    return dict(correct=sum(ok), both=sum(ok[i] and ok[j] for i, j in pairs),
                changed=sum(pred[i] != pred[j] for i, j in pairs),
                constant_trios=sum(len(set(pred[i:i+3])) == 1 for i in range(0, len(pred), 3)))


def comparison(left, right, truth):
    fixes = losses = wins = defeats = 0
    for i in range(0, len(truth), 6):
        diff = 0
        for j in range(i, i+6):
            d = int(left[j] == truth[j]) - int(right[j] == truth[j])
            fixes += d > 0
            losses += d < 0
            diff += d
        wins += diff > 0
        defeats += diff < 0
    n = wins + defeats
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, defeats)+1)) / 2**n)
    return dict(fixes=fixes, losses=losses, wins=wins, ties=len(truth)//6-n, defeats=defeats, p=p)


def tests(predictions, labels):
    planned = [("final", "kv", x) for x in ("none", "unrelated", "opposite")]
    planned += [("final", "git", x) for x in ("text", "kv", "reverse", "lookup", "notes_only")]
    planned.append(("starting", "kv", "unrelated"))
    out = {}
    for kind, x, y in planned:
        p = predictions[kind]
        out[f"{kind} {x} vs {y}"] = comparison(p[x], p[y], labels[kind])
    running = 0.
    for i, t in enumerate(sorted(out.values(), key=lambda t: t["p"])):
        running = min(1., max(running, (len(out)-i)*t["p"]))
        t["holm"] = running
    return out


def score(folder):
    stamp = load(folder, "lock.json")
    games = check_split(stamp)
    results = load(folder, "answers.json")
    archive = load(folder, "unasked.json")
    notes, exact, step = audit_routes(games, archive, load(folder, "donor.json"), folder)
    check(results["parity"] < .001 and exact == results["sem_exact"], "parity")
    rows = results["rows"]
    expected = [(i // 2, i % 2, n, k, t, sorted(g["rooms"])) for i, g in enumerate(games)
                for n, k, t in questions(g["body"])]
    check([(r["world"], r["variant"], r["name"], r["kind"], r["truth"], r["options"])
           for r in rows] == expected, "questions, label and order")
    check(all(set(r["responses"]) == set(ARMS) for r in rows), "arms")
    by_kind, predictions, labels = {}, {}, {}
    for kind in KINDS:
        bucket = [r for r in rows if r["kind"] == kind]
        gold = [r["truth"] for r in bucket]
        check(len(gold) == 108 and paired(gold, gold)["changed"] ==
              (54 if kind == "final" else 0), "counterfactuals")
        labels[kind] = gold
        predictions[kind], by_kind[kind] = {}, {}
        for arm in ARMS:
            a = [r["responses"][arm] for r in bucket]
            check(all(math.isfinite(x["logp"]) for x in a), "target log-probability")
            words = [x["word"].strip().lower() for x in a]
            predictions[kind][arm] = words
            ranked = [r["options"][best(x["palette"])] for r, x in zip(bucket, a)]
            by_kind[kind][arm] = dict(
                **paired(words, gold),
                in_palette=sum(w in r["options"] for w, r in zip(words, bucket)),
                restricted=sum(w == t for w, t in zip(ranked, gold)),
                mean_nll=-math.fsum(x["logp"] for x in a)/len(a))
    aux = {}
    for k, words in notes.items():
        check(len(words) == 108, "note count")
        aux[k] = dict(**paired(words, labels["final"]),
                      followed=sum(p == w for p, w in zip(predictions["final"][k], words)))
    arms = predictions["final"]
    return dict(lock=stamp, worlds=len(games)//2, semantic_exact=exact, parity=results["parity"],
                semantic_identical=sum(r["responses"]["semantic"] == r["responses"]["text"]
                                       for r in rows),
                one_step_out_of_108=step, cold_bytes=archive["resident_cold"],
                notes=aux, responses=by_kind, tests=tests(predictions, labels),
                same_word_as_kv={k: sum(p == q for p, q in zip(arms["kv"], seq))
                                 for k, seq in arms.items()})


def manifest(folder):
    return {p.name: dict(bytes=p.stat().st_size, sha256=sha(p.read_bytes()))
            for p in sorted(folder.iterdir()) if p.is_file() and
            (p.suffix in {".npz", ".vault"} or p.name.split(".")[0] in
             {"answers", "lock", "unasked", "donor"})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("bridge/evidence"))
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--write", type=Path, help="Create fresh summary files alongside copied rows")
    args = parser.parse_args()
    result = score(args.folder)
    if args.replay:
        replay = manifest(args.replay)
        original = (manifest(args.folder) if args.write else load(args.folder, "replay.json"))
        check(len(replay) == 156 and original == replay, "byte replay")
        check(score(args.replay) == result, "score replay")
        print(len(replay), "matching files", sum(x["bytes"] for x in replay.values()), "bytes")
    if args.write:
        check(args.replay is not None and score(args.write) == result, "evidence copy")
        save(args.write, "summary.json", result)
        save(args.write, "replay.json", original)
    else:
        check(load(args.folder, "summary.json") == result, "summary")
        recorded = load(args.folder, "replay.json")
        present = manifest(args.folder)
        check(set(present) == {key for key in recorded if not key.endswith(".npz")}, "evidence coverage")
        for name, record in present.items():
            check(record == recorded[name], name)
    print("Verified", len(result["tests"]), "paired contrasts", result["worlds"], "worlds",
          len(ARMS), "arms")


if __name__ == "__main__":
    main()
