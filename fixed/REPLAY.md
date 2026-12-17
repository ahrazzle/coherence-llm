# Replaying the correction study

The frozen adjustment comes entirely from earlier list scores. The new stories are scored separately. Checking the published local records needs no models. A full rerun regenerates every held-out prediction and answer from the frozen models.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Start in the audit root with the full local Git history. The [scorer](score_fixed.py) verifies the source and panel digests, recomputes both offsets, derives assignments from each writer's scores, parses the printed rules, checks the intermediate and final cold state, reconstructs the answer scores and repeats all eight paired tests. Scoring and numerical audit scripts were prepared separately from the locked inference program.

```bash
set -eu
python3 -B fixed/score_fixed.py
python3 -B -O fixed/score_fixed.py
python3 -B fixed/test_fixed.py
python3 -B -O fixed/test_fixed.py
(cd fixed/evidence && shasum -a 256 -c *.sha256)
```

### Fresh model replay

Use an isolated copy. Follow [the bridge input setup](../bridge/REPLAY.md#inference-inputs) for the two SmolLM2 models, pinned library exports and CPU settings. No Qwen or LFM2 weights are required. The [360M calibration scores](../donors/evidence/smol.json) and [anchor chart](../stream/evidence/anchors.json) are part of this revision. The [earlier replay](../donors/REPLAY.md) covers their provenance. Only the small writer regenerates its own calibration scores here.

```bash
set -eu
export PYTHONPATH="$PWD/donors:$PWD/small:$PWD/stream:$PWD/recall:$PYTHONPATH"
export TRANSFORMERS_OFFLINE=1
python3 -B fixed/audit.py
python3 -B -O fixed/audit.py
python3 -B fixed/margins.py
python3 -B -O fixed/margins.py
release=$(git rev-parse HEAD)
git switch --detach a21b4b10edd34e0a2028d7210044cd6d087b4e54
git archive HEAD fixed donors recall stream small bridge | shasum -a 256
for run in normal optimized
do
    opt=""
    if [ "$run" = optimized ]; then opt="-O"; fi
    test ! -e ".local/fixed/$run"
    for stage in donor self reader
    do
        python3 -B $opt fixed/run.py "$run" "$stage"
    done
done
git switch --detach "$release"
python3 -B fixed/score_fixed.py --replay .local/fixed/normal
python3 -B -O fixed/score_fixed.py --replay .local/fixed/optimized
```

The expected archive SHA-256 is `e5bd3bf2612c27cf51497261b4cd58ace6eafb53b03158e9cad14f5f7538b3fd`. Both ends of each stage check for a clean tree. Use fresh output names to preserve prior runs. Timings are kept separate from deterministic model records. Cross-platform bit identity is untested.

* [The panel](fresh.py) verifies separation from the prior studies. [The driver](run.py) calls [the earlier probe](../donors/extract.py) and [folded history implementation](../donors/transfer.py). Both writers expose the same four candidates. Six list orders per gate give 1,152 evaluations per writer on the fresh books. The self condition uses the same static 135M checkpoint in separate writing and reading processes. All conditions retain the prior 360M reference chart.
* Each [book](evidence/book-00.json) has archived rotations for the original and corrected scores of each writer, separate corrected permutation tables, color-coordinate actions, recorded writes and cold reads, selected slots and generated answers. `donor` and `self` denote the original six-view fits. The suffixes `_fixed` and `_table` denote corrected GIT and the direct corrected assignment. Resolve a shared lane as `lanes[refs[arm]]`. Final targets and answers are in query order in [the summary](evidence/summary.json). Cold colors are in traveler order.
* The [post hoc margin decomposition](margins.py) checks the observed readout flips. The [numerical audit](audit.py) uses the same page and write checks as the previous study, now on the fresh panel. It verifies proper rotations, the weighted polar objective, reconstructed color actions and continuous mixtures. Inference replay additionally checks the evidence supplied to those mixtures.
