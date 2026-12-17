# Replaying the late-question experiment

The reader hears a story about several travelers. Only after all their records have been put away does it learn whose room to report. The scores distinguish finding the person, preserving their room, and saying it correctly. The full set of responses is saved, including errors.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the audit root, Python 3.11 and Git suffice for the checks below. The score script reconstructs the printed rules and starts, assignments from the teacher's scores, target addresses and selected slots, matched fork identities, full phrase parser and book-level tests. The score script and audits were written after the protocol lock. They do not update the sealed input files.

```bash
set -eu
python3 -B recall/score_recall.py
python3 -B -O recall/score_recall.py
python3 -B recall/test_recall.py
python3 -B -O recall/test_recall.py
python3 -B recall/trace_recall.py
python3 -B -O recall/trace_recall.py
python3 -B recall/lookup_ceiling.py
python3 -B -O recall/lookup_ceiling.py
(cd recall/evidence && shasum -a 256 -c *.sha256)
```

### Recreating inference

Use a fresh isolated copy of the audit repository with full local history. Follow only [the bridge input preparation](../bridge/REPLAY.md#inference-inputs) for the pinned exports, model files, Python dependencies, CPU thread caps and offline settings. Set the extra search paths shown here. Do not alter the pinned model or library sources. Use a new directory name for each run.

```bash
set -eu
export PYTHONPATH="$PWD/small:$PWD/stream:$PYTHONPATH"
export TRANSFORMERS_OFFLINE=1
python3 -B recall/audit_rows.py
python3 -B -O recall/audit_rows.py
release=$(git rev-parse HEAD)
git switch --detach ea5342d00a17bde7b73ac4aa3f264cec60e010f6
git archive HEAD recall stream small bridge | shasum -a 256
python3 -B recall/writer.py normal test
python3 -B recall/reader.py normal
python3 -B -O recall/writer.py optimized test
python3 -B -O recall/reader.py optimized
git switch --detach "$release"
python3 -B recall/score_recall.py --replay .local/recall/normal
python3 -B -O recall/score_recall.py --replay .local/recall/optimized
```

Inference requires a clean source check at the beginning and end. The source bundle SHA-256 is `fdb638ca699341cc616c956cd8412280d1a758caaf691bd134203d81a08ca50f`. The [prior anchor bank](../stream/evidence/anchors.json) comes from neutral calibration sentences and is included in the lock. Regenerating it is covered by [the previous study](../stream/REPLAY.md). This experiment creates new rulebooks and obtains new one-gate scores from the larger model. Only the small reader receives the stories and questions. Reproduction across platforms or different numerical kernels is untested.

### File map

* [Panel and question templates](panel.py) generate both splits, the order of postings and the late queries. The [writer](writer.py) sees only the gate dictionaries. The [reader](reader.py) runs the folded histories, controller and greedy continuations. [Router](router.py) implements folded-row extraction, the vocabulary search, the linear inverse and comparison scores.
* [Donor](evidence/donor.json) contains both presentations' raw calibration scores. The [index](evidence/index.json) records the program, panel and calibration hashes. Each book file holds archived page bytes, every move's evidence, label K and V readings from the packed cache, recovered IDs, retrieval scores, slot maps, reminder evidence and answer tokens. The zero-based slots point into that book's history. The four lanes are native, aligned, table and local.
* For each question form, look up an arm in `refs`. Its four indices select entries in both `plan` and `answers` in question order. Each plan entry gives question number, lane, selected state slot (if any), and whether the extra sentence is present. Exact duplicate requests on the same history reuse the same output, including the known-address arm when the automatic choice is correct. The router never uses the known address to decide its own slot.
* [Numerical audit](audit_rows.py) reconstructs the projected vocabulary directly from the frozen weights, checks discrete recovery and the focused rankings in float64, verifies the token strings, and reconstructs the mixtures from archived point pairs. It starts from the stored dequantized tag rows. Full inference replay additionally verifies the creation of those rows.
* Development splits are stored separately. [Pilot one](dev/pilot01/) used unfiltered matching. [Pilot two](dev/pilot02/) used a continuous inverse. Neither contributes a test observation. The [raw outputs and checksums](evidence/) are sufficient for summary verification without network access.
