"""Post hoc study of how the same recipient reads the same precomputed records."""
import argparse
from itertools import product
from pathlib import Path
import time

from common import (cache_from, extract, ids, load_model, load_vault, lock, name_tokens,
                    np, read, sha, tok, torch, write)
from reader import answer
from worlds import COMMON, ROOT, check, question

EVIDENCE = Path("bridge/evidence")


def run(folder, output):
    stamp = lock()
    start = time.monotonic()
    previous = read(EVIDENCE / "answers.json")
    archive = read(EVIDENCE / "unasked.json")
    manifest = read(EVIDENCE / "replay.json")
    vaults = read(EVIDENCE / "donor.json")["vaults"]
    rows = [r for r in previous["rows"] if r["kind"] == "final"]
    model = load_model(135)
    pre = extract(model, [COMMON], range(30))
    freq = model.model.rotary_emb.inv_freq
    check(sha((folder / "linear.npz").read_bytes()) == manifest["linear.npz"]["sha256"], "map")
    with np.load(folder / "linear.npz") as linear:
        weight, bias = linear["weights"], linear["bias"]
    translated = []
    for i, digest in enumerate(vaults):
        raw = load_vault(folder / f"past-{i:03d}.npz", digest)
        translated.append(torch.from_numpy(raw @ weight + bias[:, None, :]))
    history = torch.cat((pre.expand(len(vaults), -1, -1, -1), torch.stack(translated)), 2)
    outcomes = {}
    # Prompt text is selected by name only. The alternative swaps the route of the note
    # but leaves the full cache, the task instruction and the question alone.
    for source, context, view, order in product(("observed_git", "git"), ("cache", "prompt"),
                                                 ("all", "last", "one"), ("same", "twin")):
        key = ".".join((source, context, view, order))
        texts = []
        for r in rows:
            i = 2*r["world"] + (r["variant"] ^ int(order == "twin"))
            names = archive["decoded"][i]["schema"]["names"]
            j = names.index(r["name"])
            notes = archive["notes"][i][source].splitlines(keepends=True)
            selected = notes.pop(j)
            if view == "one":
                texts.append(selected)
            elif view == "last":
                texts.append("".join(notes) + selected)
            else:
                texts.append(archive["notes"][i][source])
        responses = []
        for offset in range(0, len(rows), 12):
            batch = rows[offset:offset+12]
            idx = [2*r["world"] + r["variant"] for r in batch]
            prefix = history[idx] if context == "cache" else pre.expand(len(batch), -1, -1, -1)
            c = cache_from(prefix, freq)
            c = model.model(ids(texts[offset:offset+12]), cache=c, use_cache=True).cache
            queries = ids([question("final", r["name"]) for r in batch])
            # The scorer gathers these coordinates only after predicting the next token.
            palette = torch.tensor([name_tokens(tok, r["options"]) for r in batch])
            labels = torch.tensor(name_tokens(tok, [r["truth"] for r in batch]))
            responses.extend(answer(model, c, queries, palette, labels))
        outcomes[key] = responses
        print(key, round(time.monotonic()-start), flush=True)
    check(lock() == stamp, "source moved")
    write(output, dict(**stamp, rows_sha256=sha((EVIDENCE/"answers.json").read_bytes()),
                       outcomes=outcomes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", help="Prior run folder, relative to .local/bridge")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(ROOT/args.bank, args.output)
