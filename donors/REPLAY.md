# Replaying the combined-rule test

The rules are extracted before the small reader begins a journey. You can check how those rules compare with the printed lists and how the reader answered using the saved records alone. A full rerun also regenerates those records from the original models.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run from the audit root with full local Git history. The [inference lock](PROTOCOL.md) fixed the comparisons and endpoints. The scorer, numerical checks and descriptive diagnostics were written separately after the lock.

### Offline verification

The following checks use only Python 3.11 and Git, plus `shasum` for file checks. They reconstruct the assigned permutations from the raw probe scores, recover the printed answers and selected people, score terminated phrases, check the histories and repeat the paired tests with Holm adjustment.

```bash
set -eu
for opt in "" "-O"
do
    python3 -B $opt donors/score_donors.py
    python3 -B $opt donors/test_donors.py
    python3 -B $opt donors/diagnostics.py
    python3 -B $opt donors/stay.py
done
(cd donors/evidence && shasum -a 256 -c *.sha256)
(cd donors/dev && shasum -a 256 -c *.sha256)
```

### Recreating inference

In a fresh, isolated copy of the audit repository, follow [the bridge input preparation](../bridge/REPLAY.md#inference-inputs) for pinned source exports, the two SmolLM2 checkpoints, library versions, offline mode and thread caps. The existing [neutral calibration](../stream/evidence/anchors.json) is part of the source lock. Its generation is described [here](../stream/REPLAY.md). The following optional downloads are required only if the two other public model families are missing locally. [The manifest](models.json) lists the revisions and digests. No tasks, prompts or model outputs are uploaded.

```bash
set -eu
export PYTHONPATH="$PWD/small:$PWD/stream:$PWD/recall:$PYTHONPATH"
export TRANSFORMERS_OFFLINE=1
python3 -B - <<'PY'
import hashlib, json, pathlib, subprocess
for key, spec in json.loads(pathlib.Path("donors/models.json").read_text()).items():
    folder = pathlib.Path(".local/donors") / key
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in spec["files"].items():
        out = folder / name
        if not out.exists():
            url = "https://huggingface.co/{checkpoint}/resolve/{revision}/".format(**spec) + name
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", out, url], check=True)
        with out.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(name)
PY
python3 -B donors/audit_operations.py
python3 -B -O donors/audit_operations.py
```

The numerical audit reads the stored pages using the pinned FoldCore implementation and NumPy. It checks orthogonality, determinant, page actions, the optimal polar objective for each weighted moment, the intermediate writes and the reminder mixtures. It uses recorded source evidence. Fresh model inference also checks how that evidence was produced.

Change revisions only inside the new isolated copy. Use unused run names. Existing raw records must be preserved. The lock checks the source tree before and after each stage. The archive digest should be `7ef5b2141255dcb9f5a5a149c26941e43fa7a58c832d8821bbcd21c19b434661`.

```bash
set -eu
release=$(git rev-parse HEAD)
git switch --detach 4aaa004a08c1a498448c74516a541d7912cc94c8
git archive HEAD donors recall stream small bridge | shasum -a 256
for run in normal optimized
do
    opt=""
    if [ "$run" = optimized ]; then opt="-O"; fi
    test ! -e ".local/donors/$run"
    for src in smol qwen liquid
    do
        python3 -B $opt donors/extract.py "$run" test "$src"
    done
    python3 -B $opt donors/transfer.py "$run" test
done
git switch --detach "$release"
python3 -B donors/score_donors.py --replay .local/donors/normal
python3 -B -O donors/score_donors.py --replay .local/donors/optimized
```

### Reading the files

* [Generator](protocol.py) defines the sealed splits, rulebooks, actions and probe orders. [Extraction](extract.py) scores all four destinations for each start. [Transfer](transfer.py) exports and imports rotations through [the earlier GIT helper](../small/operators.py) and runs the folded histories and questions.
* The [index](evidence/index.json) pins the source, input and calibration digests. The three teacher files contain six probe views per book. Each book stores the rounded traces, shared weights, page bytes as hex, all induced actions, step evidence, post-fold label estimates and retrieval scores, selected slots, reminder mixtures, generated tokens and scores. Use `lanes[refs[arm]]` to resolve identical actions sharing one inference lane. An arm's final slot indexes the last posting order. In the pooled bank `table` is the raw-mean reference. Only `witnesses` and their weights enter the pooled moment.
* [Summary](evidence/summary.json) contains paired per-book hits and all contrasts. [Diagnostics](evidence/diagnostics.json) include traveler paths, disagreements and an exploratory rescaling check. Discrete paths are predictions from repeated one-step argmax, while actual writes use continuous evidence. [Stay checks](evidence/stay.json) use leave-one-book-out scoring offsets without rerunning the reader. Timing metadata is separate from deterministic inference outputs. Exact replay on other hardware, dependency versions or kernels remains untested.
* The [pilot](dev/) used donor extraction at `6247153` and a reader at `eebbb07` after fixing an import collision with a previous reader. Its separate timestamps in Git and different source stamps are intentional. No pilot observations enter the test. The full test requires a common source stamp.
