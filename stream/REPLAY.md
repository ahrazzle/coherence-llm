# Reproducing the memory test

The experiment asks if a reader can carry a borrowed rule from one event to the next. The saved records include what the reader was asked, what it wrote, what it recovered, and how it answered with and without a reminder. You can verify the answer counts without loading a model.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the audit repository root with full Git history, Python 3.11 and Git, run the following. These commands check the digest sidecars for the inputs, reconstruct the experiment seal, re-parse the stories and recalculate the locked comparisons and descriptive follow-up. They do not repeat model inference.

```bash
set -eu
python3 -B stream/check.py
python3 -B -O stream/check.py
python3 -B stream/diagnose_stream.py
python3 -B -O stream/diagnose_stream.py
(cd stream/evidence && shasum -a 256 -c *.sha256)
```

The [protocol](PROTOCOL.md) was frozen at commit `69c61b665f8ec31387a0c438f1f0ec7e05c03155`. The scorer was written during inference. The route length, agreement between write mechanisms and breakdown by correctness of the stored color are descriptive post hoc calculations. All comparisons use the same first 16 prior test rulebooks, exactly the first two queried names, and both orders. All answers are present. The summary uses per-book paired decisions and a single family of 14 Holm corrections.

### Inference and numerical checks

Use a separate, clean local copy with the history of this audit repo. Follow only [the bridge inference input instructions](../bridge/REPLAY.md#inference-inputs) to prepare the same pinned Python packages, offline SafeTensors, environment and thread limits, then add the small experiment directory to the module search path. All paths below are relative to this copy. Model extraction reads frozen Git objects. Leave the primary checkout and existing receipts alone. The two inference scripts refuse to start on a dirty tree. Each folder name must be fresh.

```bash
set -eu
export PYTHONPATH="$PWD/small:$PYTHONPATH"
export TRANSFORMERS_OFFLINE=1
python3 -B stream/test_stream.py
python3 -B -O stream/test_stream.py
python3 -B stream/reconstruct.py
python3 -B -O stream/reconstruct.py
release=$(git rev-parse HEAD)
git switch --detach 69c61b665f8ec31387a0c438f1f0ec7e05c03155
git archive HEAD stream small bridge | shasum -a 256
python3 -B stream/frames.py normal
python3 -B stream/run_stream.py normal test
python3 -B -O stream/frames.py optimized
python3 -B -O stream/run_stream.py optimized test
git switch --detach "$release"
python3 -B stream/check.py --replay .local/stream/normal
python3 -B -O stream/check.py --replay .local/stream/optimized
```

The source archive SHA-256 is `bd38f4213d1be19acc8d897937cfbe3918e83645a2edb00fde301f4f4ef045a6`. The [larger reader's one-gate calibration](../small/evidence/donor.json) was already on this branch at lock. Its separate inference recipe is in [the small experiment guide](../small/REPLAY.md). Here the writer process extracts the neutral chart only and exits before the reader starts. Both checkpoints and the tokenizer are verified against [the model list](../bridge/MODELS.sha256). CPU kernel and library differences may affect bitwise replay.

The [numerical check](reconstruct.py) reopens each saved vault, unfolds its point pairs and derives each action from their correlations, independently of the driver's composition function. It then reconstructs every mixture from the saved similarity scores. A separate [unit suite](test_stream.py) checks event offsets, reversal, paired arithmetic, a real quantized cache with known positions, isolated forks, pinning, muting and unrestricted scoring.

### Reading the files

* `anchors.json` holds the donor's paired calibration rows. `index.json` records the source seal and input digests. Each `world-NN.json` contains the actual returned starting records, serialized operator vault and actions, stage-by-stage scores, full-vocabulary greedy token, four logits and full log normalizer, and cache counters. Printed scenes come from [the deterministic generator](scenes.py). Query order is person A, person B, then both on the reversed route. In each mode the first four lanes are native, followed by four per listed intervention. The reminder conditions fork from those same aligned streams.
* `summary.json` derives the comparison from the raw outputs. `diagnostic.json` contains the descriptive subdivisions. Read `inside` as the number of unrestricted first tokens that happen to be a palette color. `restricted` counts correct answers only when selection is forced over those four colors. `changed` measures order sensitivity, including wrong answers.
* Development calibration and pilot trials remain separate. The first donor-only probe preceded any paired stream. The later pilots used just development book 0. Their stamps retain their original code revisions. They do not contribute to test counts.
