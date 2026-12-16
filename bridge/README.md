# Can a smaller model use another model's memory?

## Story Emerging from the Data

We wanted to see whether a smaller model could inherit a journey after the larger model had left. Travelers started in different rooms and walked through gates. Reversing the gates changed where everyone ended up. Could the smaller model answer a question that the larger model had never been asked?

**The result was mixed.** We could recover every story from the larger model's stored memory using a shared dictionary and a known sentence pattern. Passing the memory straight into the smaller model usually gave it the right set of colors. It often gave different travelers the same destination, however. A useful vocabulary can look like successful recall if we only check whether answers improve over having no story at all.

We found separate problems in forming and reading memories. The larger model was unreliable when asked to predict individual moves. Combining those guesses carried the mistakes forward. When we recovered the actual rules from the stored story instead, an external geometric calculation got every journey right. An ordinary rule lookup did just as well.

A follow-up showed why having a correct record was still insufficient. Showing the smaller model everybody's destination at once often confused it. Moving the requested person to the end helped. Showing only that person's record worked best. When we deliberately gave it the wrong record, it repeated the wrong destination too. The result establishes that a reader can use a selected answer. The calculation had already been done for it.

**What to try next.** Give the smaller model a reliable description of a move. Only after the larger model is gone, reveal a new starting place and a new sequence of moves. Withhold every computed destination. Compare against a simple rule book, and check whether reversing the order still changes the answer correctly. That would separate using a stored rule from repeating an answer.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** A locked synthetic comparison plus an explicitly post hoc readout intervention. This uses static transformer weights as controls. No weight updates, living lattice, evolving couplings, trained-context extension, runtime deployment, or permanent transfer of reasoning skills. This is one related pair of models with an identical tokenizer, a finite symbol inventory and a known grammar. Universal cross-family memory remains a **HYPOTHESIS**.

### What actually crossed the boundary

* The [writing process](donor.py) used SmolLM2-360M-Instruct. It saved pre-rotary key and value rows, then exited. The [recipient process](reader.py) used SmolLM2-135M-Instruct. The larger model has 32 layers and 5 KV heads, the smaller 30 and 3. The donor saw each story and answered auxiliary one-step prompts from the rules alone. It never received a final question. All candidate journeys were compiled before the evaluator released those questions.
* [Calibration and worlds](worlds.py) used 16 commuting calibration histories, 2 development worlds and all 18 ordered pairs of noncommuting permutations of 3 states. Both orders were evaluated for every test world. The names, complete rule texts and histories were disjoint across splits. The chart included all 112 isolated vocabulary anchors, including the test names. The 26 variable slots per story and symbol classes were public. The splits share the grammar, and the development worlds can have the same abstract moves. All observations within a world are related.
* [The translator](transfer.py) projected joint 640-wide key and value rows to 384 features using 30 affine ridge fits on calibration rows. Keys were rotated at the recipient's positions. The control reconstructing the recipient's **own** cache changed no greedy decisions with maximum checked logit or log-probability difference 2.8610e-5. The byte-coded 3-bit KIVI diagnostic used 2,090,400 resident tensor bytes per source history versus 7,065,600 bytes of float32 payload. It changed 21 of 108 final words. There is no end-to-end memory or throughput claim.
* The raw joint rows traveled through a custom PortableVault layout. The semantic arm read the first layer through a 96-dimensional aligned lexical chart. It reconstructed 36/36 complete stories. All 216 response records exactly equaled native text replay. This is near-lexical recovery under a known codebook and template. It provides no evidence for a model-independent language of thought.
* The receiver built ordered FoldCore actions from predicted one-step transitions or, diagnostically, the decoded explicit rule table. Each pair of pages was exported and reimported through a 4,604-byte PLTVLT01 file. The receiver checked ordered coverage, round-trip action and direction against direct composition. A common frame and zero offsets were used. Geometric Intelligence Transfer (GIT) operates on symbolic transitions here. No native hidden reasoning trajectory was extracted from raw KV. Instructions plus generated notes, with or without translated KV, are the recipient interface.
* [Development wording](dev/wording.log) was selected before testing. All arms use the same named answer stem and unrestricted greedy next token. No multiple-choice options were given to the answering model. The scorer strips whitespace and lowercases. Log probability and preference among 3 room words are diagnostics. The full vocabulary has no fixed one-third chance rate. [Protocol and controls](PROTOCOL.md) · [Input pins](MODELS.sha256)

### Main result by recipient condition

**PRELIMINARY / EXPLORATORY · locked comparison.** Start and Final each use 108 responses. Both is the number of travelers correct in both orders out of 54. Changed is the number whose normalized answer changed on reversal out of 54. Uniform counts histories with the same prediction for all travelers out of 36. The last columns are final choices restricted to the palette and mean negative log probability of the correct word in nats.

| Input | Start | Final | Both | Changed | Uniform | Restricted | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Instruction only | 0 | 0 | 0 | 0 | 36 | 34 | 6.774 |
| Original text | 64 | 35 | 1 | 3 | 24 | 35 | 1.400 |
| Decoded story | 64 | 35 | 1 | 3 | 24 | 35 | 1.400 |
| Translated KV | 35 | 40 | 2 | 3 | 30 | 40 | 1.472 |
| KV + polar path | 46 | 35 | 3 | 10 | 29 | 35 | 1.718 |
| KV + predicted GIT | 41 | 36 | 3 | 15 | 36 | 36 | 1.804 |
| Opposite order KV | 35 | 35 | 0 | 3 | 30 | 35 | 1.472 |
| Unrelated KV | 6 | 1 | 0 | 3 | 25 | 35 | 4.417 |
| Quantized KV | 38 | 35 | 0 | 4 | 28 | 35 | 1.462 |
| KV + reversed GIT | 41 | 35 | 1 | 15 | 35 | 35 | 1.803 |
| KV + mean-logit lookup | 44 | 33 | 0 | 13 | 32 | 33 | 2.125 |
| KV + exact lookup | 42 | 43 | 9 | 35 | 28 | 43 | 1.191 |
| KV + observed GIT | 42 | 43 | 9 | 35 | 28 | 43 | 1.191 |
| Predicted GIT notes alone | 36 | 40 | 4 | 19 | 15 | 40 | 3.047 |

The no-history model continued with “the” on every query. Correct KV gave an in-world color on 108/108 final questions versus 1/108 for unrelated KV. Swapping the two trips within the same world left 102/108 final words unchanged. A policy giving one valid color to everyone scores exactly 36/108 by construction. This explains why the unrelated and no-memory controls are insufficient tests of binding. Even literal replay got both trips right for just 1/54 travelers. The starting queries show better explicit recall with text than with projected KV.

For example, in zero-based world 1, Dan's destination changes from yellow to gray, Frank's from gray to pink, and Maria's from pink to yellow. KV answered yellow for all six questions. The full [response rows](evidence/answers.json) preserve other examples and failed reads.

### Did the rules arrive intact?

**PRELIMINARY / EXPLORATORY · pre-question diagnostic.** The larger model's restricted one-step choices matched 37/108 and 48/108 moves across two phrasings. Neither view recovered a complete rule table in any world. In a post hoc count, the soft gate left just one nonzero view in every world, choosing the first 16 times and the second twice. Those retained guesses were right on 38/108 individual moves versus 47/108 for the discarded guesses. The gate measures internal consistency, which need not indicate correctness. There is **no test here of the value of averaging independent, competent models**. [One-step logits](evidence/donor.json) · [Weights, operator scores and notes](evidence/unasked.json)

| Procedure applied before any test question | Correct / 108 | Both / 54 | Changed / 54 |
|---|---:|---:|---:|
| polar path | 36 | 2 | 11 |
| predicted GIT | 36 | 4 | 20 |
| reversed GIT | 38 | 6 | 20 |
| mean-logit lookup | 36 | 1 | 15 |
| exact lookup | 108 | 54 | 54 |
| observed GIT | 108 | 54 | 54 |

On observed rules, both the geometric operator and a literal table solve everything directly. There is no demonstrated advantage over the table on this task. On predicted rules, neither composing rotations nor simple lookup rescued the noisy predictions.

### Paired checks

**PRELIMINARY / EXPLORATORY.** The [locked scoring plan](PROTOCOL.md) compares per-world counts of 6 unrestricted answers. Fixes and losses are query counts for the first arm relative to the second. W/T/L counts world-level wins, ties and losses. Exact two-sided sign tests condition on non-ties, then Holm correction is applied over all 9 contrasts. Fixed reused abstract maps and shared names within each pair constrain inference. This finite design provides no estimate of population-level reasoning ability.

| Contrast | Fixes / losses | W / T / L | Raw p | Holm p |
|---|---:|---:|---:|---:|
| final git vs kv | 14 / 18 | 0 / 15 / 3 | 0.25 | 1 |
| final git vs lookup | 17 / 14 | 3 / 15 / 0 | 0.25 | 1 |
| final git vs notes_only | 5 / 9 | 2 / 10 / 6 | 0.2891 | 1 |
| final git vs reverse | 10 / 9 | 1 / 17 / 0 | 1 | 1 |
| final git vs text | 21 / 20 | 3 / 13 / 2 | 1 | 1 |
| final kv vs none | 40 / 0 | 18 / 0 / 0 | 0.000007629 | 0.00006866 |
| final kv vs opposite | 5 / 0 | 3 / 15 / 0 | 0.25 | 1 |
| final kv vs unrelated | 40 / 1 | 18 / 0 / 0 | 0.000007629 | 0.00006866 |
| starting kv vs unrelated | 33 / 4 | 16 / 2 / 0 | 0.00003052 | 0.0002136 |

The prospective transfer criterion failed. Translated KV beat no memory and unrelated memory on unrestricted finals, with no convincing gain against the matched opposite-order control. Predicted GIT failed to clear any of its planned corrected contrasts. The main run does not establish new reasoning ability.

### What if we select the record by name?

**PRELIMINARY / EXPLORATORY · [post hoc intervention](ADDRESSING.md).** Same cases, [fresh recipient inference](address.py), no new teacher. These 24 conditions were fixed after the main result. They provide no independent confirmation. The cache column refers to the recipient input after the common instruction. Even without the cache at read time, the notes came from the archive. `last` moves the relevant note to the end with identical length and information. `one` presents only that name's record. Twin supplies notes from the other trip while leaving the question and any translated cache alone. Followed counts agreement with that traveler's supplied note, even when wrong. Both is out of 54, other counts are out of 108.

| Evidence | Cache | View | Correct | Both | Followed | Twin correct | Twin followed |
|---|---|---|---:|---:|---:|---:|---:|
| Observed | KV | all | 43 | 9 | 43 | 29 | 43 |
| Observed | KV | last | 79 | 26 | 79 | 14 | 78 |
| Observed | KV | one | 105 | 51 | 105 | 1 | 105 |
| Observed | None | all | 75 | 33 | 75 | 19 | 75 |
| Observed | None | last | 106 | 52 | 106 | 1 | 106 |
| Observed | None | one | 108 | 54 | 108 | 0 | 108 |
| Guessed | KV | all | 36 | 3 | 60 | 35 | 61 |
| Guessed | KV | last | 39 | 3 | 83 | 36 | 83 |
| Guessed | KV | one | 36 | 4 | 106 | 38 | 106 |
| Guessed | None | all | 40 | 4 | 82 | 33 | 82 |
| Guessed | None | last | 37 | 4 | 102 | 38 | 102 |
| Guessed | None | one | 36 | 4 | 108 | 38 | 108 |

All overlapping main controls reproduced their greedy tokens on all 108 final questions. The equal-length placement change alone improved correct answers from 43 to 79 with the translated cache. Removing the cache and selecting a single record yielded 108/108 correct on true observed notes and 0/108 on the opposite trip's notes. For predicted notes, the same reader reproduced every supplied answer but scored only 36/108. The intervention tests access to an **explicitly computed answer**. Returning the selected record directly achieves the same result with no language model. No guarantee extends to hidden facts, long histories, unfamiliar templates or new model families.

### Reproduction and custody

**PRELIMINARY / EXPLORATORY · local replay.** [Reproduction instructions](REPLAY.md) · [Main verifier](score.py) · [Readout verifier](score_address.py) · [Summary](evidence/summary.json) · [Readout rows](evidence/readout.json) · [Readout summary](evidence/readout_summary.json) · [Binary inventory](evidence/replay.json)

* Source lock `ea4fc769bae2fcc7c635e23e443f9240670b8d06`, [bundle and splits](evidence/lock.json). Main results committed at `100bcf54f91056431527bc7f62e99c7ad1922616`. Normal and optimized Python produced byte-identical results across 156 files totaling 467,489,945 bytes.
* Readout lock `b3dcf7e41de9d2f3000f89b6436453eab97ad995`. The replay under optimized Python matched the entire readout JSON byte for byte. All scored JSON files have SHA-256 sidecars. Large raw arrays, pilot outputs and model weights are preserved locally outside Git.
* These were local CPU runs with at most two PyTorch threads. There was no independent scientific review of this exploratory comparison. No canonical source repository was changed.
