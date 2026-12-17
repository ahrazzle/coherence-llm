# Replaying the small-model experiment

The main comparison used a larger model to read short lists of rules. It finished and exited before the smaller model saw any traveler or trip. A separate process then measured how the larger model would have done on its own. All answers and failed controls are retained. You can recalculate the comparisons without either model.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run from this audit repository's root with its full Git history. The source check reconstructs a Git archive by commit. The following checks need only Python 3.11 and Git.

```bash
python3 -B small/score_results.py
python3 -B -O small/score_results.py
(cd small/evidence && shasum -a 256 -c *.sha256)
```

Use the [bridge setup](../bridge/REPLAY.md#inference-inputs) for the exact offline model assets, model hashes, exported Python modules, package versions and environment. Use **only** its inference inputs section. The commands below assume a new, isolated copy of this audit repository, preserving the existing evidence. Commands assume the model interpreter is available as `python3`. Set up the same PYTHONPATH and thread limits even for the unit tests. The machine used Darwin on Apple silicon, CPU float32 inference and at most two Torch threads.

```bash
python3 -B small/test_methods.py
python3 -B -O small/test_methods.py
python3 -B small/reconstruct.py
python3 -B -O small/reconstruct.py
python3 -B small/diagnose.py
python3 -B -O small/diagnose.py
```

The methods checks exercise the split, development prompt, operator direction, readout projection, actual retrieval and prefix cache. The independent NumPy check reimports archived operators, applies the page values and later matrices one at a time, and rebuilds the color contrasts from saved float32 scores. The decoy check uses the saved decoy starting evidence. The separate diagnostic is post hoc. It holds the starting evidence fixed and uses the restricted four-color vocabulary only.

### Inference from the locked source

Use the following only in a fresh isolated copy with no existing output directories. The clean-tree check covers tracked and untracked files outside ignored directories. The development probe and both pilots are preserved separately. No script overwrites an existing scientific receipt.

```bash
set -eu
release=$(git rev-parse HEAD)
git switch --detach bdc4d849d017c931e4a4039e3b1a2238539f1029
git archive HEAD bridge small | shasum -a 256
python3 -B small/write.py normal test
python3 -B small/read.py normal
python3 -B small/read.py normal --large
python3 -B -O small/write.py optimized test
python3 -B -O small/read.py optimized
python3 -B -O small/read.py optimized --large
git switch --detach "$release"
python3 -B small/score_results.py --replay .local/small/normal
python3 -B -O small/score_results.py --replay .local/small/optimized
```

The three deterministic JSONs contain one-step logits, all final and starting response tokens, color scores, log normalizers, retrieved sentence payloads, serialized action banks and controls. The verifier re-parses the printed facts and gate rules, rolls the reference outcomes, checks assignment calibration and redoes all factorial and world-level comparisons. The summary calculation was specified before inference and implemented during the runs. It is not part of the source archive. Different CPU kernels or archive implementations can affect byte reproduction.

### Cost sample

The following optional post hoc probe times the first four books, one of each route-length and sharing combination, after one unmeasured warm-up book. It uses a separate process per condition, an existing action bank and one prefix shared across the four names and two variants. Native references share their entire fact prefix. The full system pays to construct and query the starting archive, read the four starting states, import the saved rule operators, apply the edits and produce unrestricted predictions. No teacher process or fitting is timed here. Peak RSS is process-wide, including loading and warm-up. Compare the token IDs against the corresponding locked run. Do not expect wall time or memory to be byte-reproducible.

```bash
mkdir -p .local/small
for mode in small full large
do
    python3 -B small/warm.py "$mode" ".local/small/warm-$mode.json"
done
```
