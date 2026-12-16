# What survives a change of order?

## Story Emerging from the Data

We wanted to know whether a small reader could use the order of a story once it recognized the words. Imagine painting a bus black and a train white, then swapping their colors. Ask about each vehicle. Reverse the painting rounds and ask again. The stories share the same words, neighboring word pairs and ending. The right answer changes with both the order and the vehicle.

The result was mixed. A direction carried through the model's recorded key vectors ended up pointing different ways for the different stories. The ordinary reader reacted to order, yet it often repeated the last color even when asked about the other vehicle. **A record can distinguish the histories while the reader still loses track of which thing changed.**

A simple rule helped the reader favor the correct color over the alternative. Show it the latest sentence mentioning the vehicle. Bringing just that sentence close to the question worked especially well. Bringing the opening of the story along with it hurt. And when the reader was free to choose any word, it often chose an unmentioned color or continued with “very”. We had improved a comparison while sometimes making its actual next word worse.

That points to a different test of what to transfer. Try to preserve how an event changes the answer to a **particular question**, including how the reader uses the rest of the story. Check whether the reader can say the answer on its own. The geometric record is a candidate way to carry this information. These tests used an explicit lookup rule to read memory, so they cannot credit the geometry with the improvement.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** New one-worker CPU diagnostics on the offline Stories15M checkpoint. Fixed weights are a static control. The probes concern a transformer and its cache, outside the living physical substrate. No donor transfer, training, live coupling updates, long-context benchmark or runtime deployment. Each stage was committed before its own results were inspected. The follow-ups use earlier outcomes and shared templates. Treat all counts as descriptive.

### How the earlier lines of work fit

**PRELIMINARY / EXPLORATORY · source synthesis.** These experiments used different notions of a path.

* **Transformer anatomy follows a word through model depth.** Each head writes a vector into a running representation. In Gate 2 the size of that write relative to its receiving state was as informative as the turning angle to three decimal places for identifying high-impact ablations. The sign of the effect still needs a separate test. Across zero and mean ablations on three corpora, top-decile AUC was about 0.73–0.82 on 288 Qwen3-8B heads and 0.86–0.90 on 270 SmolLM2-135M heads. See `coherence-llm/docs/LOHE_SOURCE_OF_TRUTH.md:174–180`, `coherence_llm/anatomy/scanner.py:240` and `results/gate2_lohe_anatomy_qwen3_8b_20261124.json`.
* **Fold memory carries context across token time.** At a fixed layer each cached key and value was made from a particular prefix. A key also has a rotary position. Moving that position does not rebuild the earlier computations. At Gate 1, joint key/value folding improved over key-only at 2K, while exact-token selection still beat the tested joint averages by about 0.105 nats at equal bytes. The [knife-edge failures](../COMPRESSION_DEEP_DIVE.md#chronological-experiment-map) and Gate 11B show why approximate geometric agreement and easy exact retrieval can both miss damage to decisions. See the source above at lines 162–172 and `coherence_llm/memory/fold_cache.py`.
* **The Platonic experiments separate topics from ordered operations.** A causal centered topic base plus a syntax transformation improved continuous language prediction from 614.41 to 518.43 perplexity on the 50K test. In a separate hybrid, the full combination reached 85.82 versus 98.98 for static geometry and 98.07 for the transformation alone. Those gains do not identify holonomy in isolation. In the controlled role tests, even commuting updates with additive inputs could detect raw order perfectly while staying at 50% on the noun-by-order interaction. On the harder real-English role task, joint success reached 30.0% for the structured multi-bank method versus 12.5% for the commuting comparison. The prespecified transformer-aligned bundle also failed its retrieval and probe families. See `platonic-manifolds/results/FINDINGS_FIBER_BUNDLE_50K_LM_2026-11-30.md:49–64` and `papers/04_coherence_capital_gauge_atlas/MANUSCRIPT.md:272–288`.
* **GIT asks if changes compose consistently.** EXP-NEXT-15 measured returns to a starting symbol and two-step predictions. The mean out-of-fold loop cosine for top versus bottom donor/task groups was 0.8682 versus 0.5064. In the [earlier reanalysis](../research/README.md), pooling transition evidence mattered much more than changing coordinates. The score in `zero_nn/multimodel_geometric_harvesting.py:274–320` checks closure on the anchor itself. A perfect return of the anchor can coexist with rotation of a different direction. That distinction motivates the probe below. See also `papers/06_cross_company_stage_s3_transplant/MANUSCRIPT.md:154,179–195`.
* **A visible path need not predict correctness.** The Shape-of-Thought v3 emitted-text descriptors did not clear their incremental bar over perplexity on the powered primary tests. The R45 routing score had AUC 0.5483 on 104 fresh units. R47 extending the output-response proxy from one step to eight did not help (matched raw AUC 0.5522 to 0.5363). These measured different signals from hidden key trajectories. See Wayfaring `06_intelligence/coherence_lattice/coherence-lattice-compression/docs/analysis/`, `SHAPE_OF_THOUGHT_V3_2026-07-09.md`, `FOLD_R45_FRESH_CURRENT_INTEGRITY_CONFIRMATION_RESULT_2026-09-01.md` and `FOLD_R47_TRAJECTORY_RESULT_2026-09-03.md`.

**PROVEN (Lean 4) · scoped example.** In Core `4072ca68fed609c3ad631275e463f06c660c6fc1`, `lean/PathMemory.lean` constructs two loops with identical endpoints and directed edge counts. Every commutative sum of adjacent-pair features agrees. The trace of the product also agrees. Carrying a tangent distinguishes them. `lean/PathLift.lean` supplies the turn between non-antipodal directions. `lean/PathArchive.lean` tracks chronological composition. `lean/PathClock.lean` separates transport from the dwell history that drives learning. These results do not imply that a stock transformer uses this connection.

**PRELIMINARY / EXPLORATORY · archive boundary.** The Core dock study in `docs/PATH.md:162–196` recovered the specified probe from ordered rows and explicit operators in 24/24 clean and 24/24 tilted frames, while default operators and first lag each scored 0/24 in both. Separately, the living restart study in `coherence-llm/docs/organism_results.md:3–18` identified 69/80 visits after continuation through chiral bonds and 32/80 after clearing that state before continuation. The organism keeps changing its couplings. Neither these learned bonds nor elapsed time can be inferred from a transform alone.

### What the geometry detects

**ALGEBRAIC IDENTITY.** For unit first-layer content keys a and b, FoldCore uses the turn `H(a+b) H(a)` where H is a Householder reflection. Each sentence round begins and ends at the same period direction. Its product fixes that direction. For the two round products A and B, the composites BA and AB have equal trace by cyclicity. They can still act differently on another direction. This is the noncommuting part of the motion. Ordinary rotary position shifts within a given plane commute. They describe a different operation.

**PRELIMINARY / EXPLORATORY.** In the [original probe](DESIGN.md) all 96 sets × 6 heads separated the orders at the specified distance threshold of 1e-6. The tangent was the content-query difference between the objects, projected off the period direction and normalized. Its median separation was 0.00909, range 0.000518–0.536. The largest endpoint, adjacent-moment, trace or replay error was below 1.5e-14. That separation can be small. There was no noise robustness or decoding test on the tangent. We computed the probe outside attention and never fed it back. The first-layer pre-rotation keys matched exactly after aligning the rounds. At later layers, relative differences were 0.178, 0.172, 0.223, 0.292 and 0.276. These contextualized states have already been through earlier attention.

| Read on the original 384 questions | Correct of two | Picked last color | Choice flips on reversal / 192 | All four right / 96 |
|---|---:|---:|---:|---:|
| Native | 186 | 302 | 114 | 0 |
| Swap storage rows with their position tags | 186 | 302 | 114 | 0 |
| Reassign positions across all layers | 191 | 361 | 169 | 0 |
| Reassign at the first layer alone | 186 | 302 | 114 | 0 |
| 3-bit cold round trip | 185 | 293 | 113 | 1 |
| Average the rounds slot by slot | 192 | 204 | 14 | 0 |

All scores use the original story labels, including counterfactual reads. Jointly permuting earlier post-rotation keys and values changed no choices. Fully visible attention sums are invariant to their physical storage order. Reassigning the positions instead changed 63 choices versus native. The codec changed 31 despite losing only one net correct answer. Mean pooling suppressed most order sensitivity. Native gave the correct sign of the balanced object-by-order margin on 41 of 96 sets. [All color logits and probe errors](evidence/paired.json).

### Can a different read help the same model?

**PRELIMINARY / EXPLORATORY · follow-up.** The [retrieval check](READ_DESIGN.md) changed character, objects and colors. Sentence boundaries are known. The penultimate question token identifies the object. Its flattened first-layer unrotated key matched exactly the same pages as a literal token search on every case. The rule explicitly selects the most recent matching sentence. It sees no candidate answer. This is an intentionally easy addressing case with a strong prior about which mention matters. A literal last-mention rule with knowledge of the next-word template could solve it directly. The probe tests the recipient's ability to use the evidence.

| Read on 288 questions | Two-color hits | All four / 72 sets | Fixes / losses vs native |
|---|---:|---:|---:|
| Native | 142 | 0 | 0 / 0 |
| Latest matching sentence, packed after opening | 221 | 31 | 99 / 20 |
| Same sentence, original positions | 274 | 58 | 132 / 0 |
| Packed, 3-bit round trip | 225 | 30 | 100 / 17 |
| Oldest matching sentence, packed | 31 | 0 | 3 / 114 |
| Last sentence regardless of object, packed | 128 | 0 | 35 / 49 |
| Mean of both matching sentences, packed | 131 | 0 | 46 / 57 |
| Recompute selected raw text with opening | 284 | 68 | 143 / 1 |

[Raw page choices and logits](evidence/read.json). All archive reads keep the introduction. The primary measure was the number of sets with both queries correct for both histories. Recomputing the introduction plus sentence changes the context in which the vectors are made. The codec arm here stores unrotated keys and values and rotates after dequantizing. The earlier full-history codec test stored post-rotation keys. This exercises the FoldCore-adjacent codec and position utilities in isolation. It does not benchmark production routing or savings.

### A position is part of the read

**PRELIMINARY / EXPLORATORY · same cases.** Even on the already adjacent last sentence, compacting all positions reduced two-choice correctness from 143/144 to 109/144. The [placement check](PLACEMENT.md) changed one region at a time. Only past key angles and the relative positions changed. The saved content, question and exposed rows stayed fixed.

| Changes applied in sequence | Two-color hits / 288 | Complete / 72 | Step fixes / losses | Exact unrestricted next word / 288 |
|---|---:|---:|---:|---:|
| Retain original positions | 274 | 58 | — | 68 |
| Bring the selected sentence right before the question | 283 | 67 | 9 / 0 | 75 |
| Also bring the introduction forward | 250 | 43 | 0 / 33 | 25 |
| Also bring the start token forward | 221 | 31 | 1 / 30 | 2 |

[Position records](evidence/placement.json). The last row is equivalent to packing everything and shifting every position equally. It matched the original packed color logits to 0.000011. The path of interventions matters. This decomposition does not identify a universal optimal distance or isolate an attention sink as the mechanism. Earlier layers already encoded the original context when forming the saved vectors.

**Independent receiver check.** [Stock cache replay](native_check.py) uses a Transformers DynamicCache, a literal object lookup and complex phase differences on the already rotated keys. Across the 7 checked reads × 288 prompts the forced choices agreed with the custom implementation in every case. Maximum color-logit disagreement was below 0.000017. The [unrestricted next-token read](evidence/stock.json) showed a critical limitation. Full history produced 109 correct immediate tokens. Recomputing the selected text produced 84. Moving just the matched sentence produced 75 despite preferring the correct color in 283 comparisons. It chose “red” 158 times although that palette contained no red. In the fully packed read, “very” was the most common continuation at 157/288. “Very” might begin a valid phrase. This check only scores the immediate next token.

### Palette and wording sensitivity

**PRELIMINARY / EXPLORATORY · final descriptive control.** The [sensitivity check](WORDING.md) reused the same Tom stories across palettes A (red, blue, green, yellow) and B (black, white, brown, orange). Short asks “Now the bus was” and explicit asks “Now the color of the bus was”, with the actual object substituted. Each cell gives **two-color correct / unrestricted next-token correct**, both out of 288. Color candidates were used only for scoring. One cell repeats the prior cohort exactly. These are dependent comparisons.

| Read | A short | A explicit | B short | B explicit |
|---|---:|---:|---:|---:|
| Native | 149 / 130 | 139 / 132 | 142 / 109 | 142 / 98 |
| Latest match, original positions | 216 / 136 | 235 / 172 | 274 / 68 | 240 / 43 |
| Move only selected sentence | 228 / 155 | 252 / 215 | 283 / 75 | 263 / 55 |
| Also move opening except start token | 206 / 114 | 223 / 143 | 250 / 25 | 236 / 7 |
| Move start token too | 177 / 85 | 215 / 96 | 221 / 2 | 201 / 0 |
| Packed at origin | 177 / 85 | 215 / 96 | 221 / 2 | 201 / 0 |
| Recompute selected text with opening | 210 / 96 | 242 / 168 | 284 / 84 | 270 / 96 |

[All prompts by generator order, top token IDs, paired scores, gains and regressions](evidence/wording.json). The same useful movement in the two-choice comparison had opposite effects on unconstrained output across palettes. This is consistent with vocabulary preferences competing against the retrieved update. The palette also changes the vectors and removing the other sentences changes repetition. We have not isolated the exact cause. No across-cell significance or independent replication is claimed.

### What to transfer next

**HYPOTHESIS.** Extend the [small-model design](../research/ATTUNEMENT.md) with a query-dependent test. A map that recognizes the same object across models supplies an address. A useful transferred operation must preserve the **change in the answer when the order changes, conditional on which object is queried**. Require that change to distinguish which object received the update on unseen orders and that the intended answer survive competition from the full vocabulary.

1. Collect paired donor and recipient states before and after updates. Add cases where the final mention is a quotation, a negation, a prediction or a canceled instruction. A last-match router must be capable of failing. Include an ordinary program that explicitly tracks ownership as a strong control.
2. Fit the anchor alignment and the ordered operators separately on calibration examples. Hold out objects, operations in new combinations, phrasings and answer frequencies. Test a transported question direction against an additive order tag, matched random directions, a simple state tracker and a last-match read. Measure the whole answer distribution, changes on unrelated objects and flips on previously correct answers. Compare lookup costs and serialized bytes.
3. In a Fold runtime trial keep the original opening fixed while varying the gap to selected evidence. Compare with full packing, native positions and raw replay. Check full continuations, late corrections, visible attention budgets and long histories before making a default change. None of the present short prompts crosses the trained context limit.

### Replay and evidence

The offline CPU environment and asset pins are in [REPLAY.md](../REPLAY.md). Use the local Stories15M and tokenizer files and the isolated export of `coherence-llm@c365f413f1e893261999912e7b8c5b48920c840e` at `.local/llm`. Core was read at the pin above. Platonic papers 04 and 06 were read at content revisions `e0084545ea239b8a0aed004d4caa49bf536fcf5d` and `0417465bfb802ec6f4f0c57396ec69e2b83da881`. Wayfaring was inspected at `f5ad7b8d1a78266f0b8089e310fc0d401d66e286`.

The [checker](check.py) verifies source archives, receipt digests and summaries. The original checkpoint and tokenizer are required. The guide assumes the original Git history, the required dependencies and a POSIX shell with the thread limits in the parent replay guide.

```sh
export PYTHONPATH="$PWD/.local/llm:$PWD"
python -B movement/check.py
python -B -O movement/check.py
```

For numerical replay use a fresh isolated local checkout at each source lock, the matching read-only local inputs and an output directory outside tracked files. From its root run the script below each time, setting the shell variable `program` to the corresponding filename. Standard output is the raw receipt. Each normal and optimized pair was byte-identical on the original host. The exact full revision is embedded in each receipt. Source digests are of `git archive HEAD movement inference.py` at that lock, including earlier results when present.

| Lock | Program in movement | Receipt | SHA-256 |
|---|---|---|---|
| 8584046 | [probe.py](probe.py) | [paired](evidence/paired.json) | [digest](evidence/paired.sha256) |
| e3a7553 | [retrieve.py](retrieve.py) | [read](evidence/read.json) | [digest](evidence/read.sha256) |
| c25140b | [placement.py](placement.py) | [placement](evidence/placement.json) | [digest](evidence/placement.sha256) |
| 365951d | [native_check.py](native_check.py) | [stock](evidence/stock.json) | [digest](evidence/stock.sha256) |
| cb8cc02 | [wording.py](wording.py) | [wording](evidence/wording.json) | [digest](evidence/wording.sha256) |

```sh
export PYTHONPATH="$PWD/.local/llm:$PWD"
output=$(mktemp -d .local/movement-replay-XXXXXX)
git archive HEAD movement inference.py | shasum -a 256 > "$output/pre_run_bundle_sha256"
python -B "movement/$program" > "$output/normal.json"
python -B -O "movement/$program" > "$output/optimized.json"
cmp "$output/normal.json" "$output/optimized.json"
shasum -a 256 "$output/normal.json"
```
