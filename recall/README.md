# Can a question reactivate the right folded memory?

## Story Emerging from the Data

The question could often find the right person, even when it gave only a description. Getting the right answer was harder.

Take the traveler who makes bread. The reader found the baker, Fred, and recovered his note. It said blue. The printed rules put him in white. Following the borrowed rules had already put him in the wrong room before the memory was folded.

That was the most common kind of wrong answer. Better search helped us find the person, while the evidence for a reliable improvement in completed answers was mixed. A simple lookup using the original words performed just as well as recovering them from folded memory. The experiment gives us a way to recover information from an existing cache. It gives us no reason yet to prefer that extra work when we can keep the original words.

I would next keep the questions and memory fixed and test the reliability of the borrowed rules. Let independent readers infer each move from examples, check where they disagree, and compare their combined evidence against a plain table on new stories. Give every approach the same search and reminder. The key question is whether better rules survive the journey all the way to the answer.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** [Locked protocol](PROTOCOL.md) · [Full scores](evidence/summary.json) · [Individual traces](evidence/trace.json) · [Reproduction](REPLAY.md). Local offline CPU, frozen SmolLM2-360M-Instruct and SmolLM2-135M-Instruct. No weight updates, living coupling dynamics, beyond-training context test, universal memory, autonomous learned retrieval or deployed runtime claim.

### What passed

* **Finding the person passed.** On the description questions, the automatic controller selected 50/64 correct people. Literal matching had no exact name or occupation token and fell back to the latest posting, scoring 16/64. The controller won all 16 book-level comparisons against that fallback. Name queries scored 64/64 for both.
* **The end-to-end gate failed.** Automatic recall answered 31/64 description questions correctly, ahead of native folded inference at 15/64, neutral text at 19/64, switched questions at 14/64 and literal lookup at 19/64. None of the required completed-answer comparisons passed the joint statistical correction. An exact address gave 34/64. The outcome does not establish an improvement in general reasoning.
* **The compressed record retained both identity and the written color.** All 128 label tokens were recovered, comprising 64 names and 64 occupations. All 64 aligned final colors survived categorically. The memory reproduced wrong moves too. The transfer, alignment and inverse procedures did not demonstrate superiority over their strongest matched alternatives.
* **Practical tradeoff.** Using the original tag IDs and the small model's existing word embeddings gave the very same choices as the vocabulary inverse. If the writer is under our control, retaining those IDs is simpler. The full inverse is useful here as a test of what can be recovered from the compressed rows alone.

### What the question was allowed to see

**PRELIMINARY / EXPLORATORY.** Each [story](panel.py) had four travelers with shuffled order at the start and after each event. They shared a single stream within each condition. Some rooms were shared. The 16 new test books balanced two or three moves, starting arrangement and direction. The previous studies' rule triples and active paths, including reversal, were excluded. The two development books and their names and occupations were disjoint from this test. The same 16 hand-authored job descriptions recur four times each. Some share word roots with job titles. Names and templates may have appeared in earlier work.

The [writer](writer.py) saw only one-gate dictionaries in two orders, then exited. Its mean scores determined a best one-to-one mapping per gate. [GIT](../small/operators.py) fitted these traces, archived the rotations as FoldCore pages and induced four-color actions. The [reader](reader.py) used the earlier [neutral anchor chart](../stream/frames.py) including all four colors. At each event, the controller read the previous layer 2 value from the small model's cache, applied a borrowed operation, and replaced the layer 1 input on a neutral marker with a mixture of recipient color states. Gate identities, event boundaries and who traveled are structured input. The writer updates everyone without selecting a question target.

All queries arrived after the final 50-token delay. Each of the four current records competed for each question independently. The writer already tracked which four postings were current and which offsets held their name, occupation and state. **The controller had to find the person within that set.** It did not search arbitrary text, infer the latest event, resolve pronouns or discover the record boundaries. The query used no target slot, stored color or answer label. The controller processed the question first and inserted a reminder before the model saw the question. The output head and question states were left untouched by the write hook.

* [Folded memory](../stream/cache_ops.py) was native M7+M8 with Gate 17D position rebasing, 4 sinks, minimum recent window 24, block size and quantization group 16, KIVI 3-bit levels held in uint8 codes, clean IR radar and 2 automatic block restores. Prefix lengths were 371 or 468 tokens, with 21 or 27 cold blocks. The test deliberately forced eviction well inside the trained context.
* [Routing](router.py) unfolded the first-layer pre-rotation K and V for the two label rows of each current posting. The model's first projection is token-local. The frozen vocabulary supplies possible input vectors. For each stored label, the controller chose the vocabulary entry with the highest mean of K and V cosine. It then matched that entry's embedding to the question by mean word cosine. A fixed template removed boilerplate and selected the name or job field. The search never saw the original IDs or a shortlist of professions. A separate direct embedding control used the IDs.
* After choosing a slot, the controller unfolded the layer 2 V and inserted its decoded state at “there” in “The final room color is there.” The same neutral sentence without an edit was the text control. Other-question routing substituted the next query's choice. Stale routing kept the chosen person and used their previous record. Inference batched these and the other controls, sharing exact duplicate forks. All compared answers are paired.
* The [first pilot](dev/pilot01/) exposed sensitivity to common template words and punctuation. The [second pilot](dev/pilot02/) exposed job confusion with a continuous inverse. The protocol and inference code were then locked. Unfiltered whole-question KV similarity selected 39/64 names and 16/64 descriptions. Raw focused similarity selected 64/64 and 28/64. The positive result depends on an explicit template-aware controller and the recipient's vocabulary.

### Question and answer breakdown

**PRELIMINARY / EXPLORATORY.** Every cell counts successes out of 64. The primary score required a terminated answer, allowing the specified punctuation and article variants within five greedy tokens. A dash denotes no selected person. Stale uses the automatic person on an earlier version. A correct color can come from the wrong person.

| Condition | By name, found | By name, correct | Description, found | Description, correct |
|---|---:|---:|---:|---:|
| Native folded, no writes | — | 11 | — | 15 |
| Transferred moves, no reminder | — | 12 | — | 16 |
| Neutral reminder | — | 13 | — | 19 |
| **Automatic from compressed KV** | **64** | **33** | **50** | **31** |
| Raw projected K and V | 64 | 33 | 28 | 23 |
| Regularized linear inverse | 64 | 33 | 26 | 18 |
| Literal token lookup | 64 | 33 | 16 | 19 |
| Original tag embeddings | 64 | 33 | 50 | 31 |
| Known address | 64 | 33 | 64 | 34 |
| Next question's selected entry | 0 | 14 | 4 | 14 |
| Previous version of selected entry | 64 | 18 | 50 | 19 |
| Same routing, plain gate table | 64 | 31 | 50 | 30 |
| Same routing, local color chart | 64 | 33 | 50 | 31 |

Unrestricted first-token hits and forced four-color hits had the same totals as the complete responses for each condition. All automatic answers terminated and were valid. The automatic reader said the selected color on 64/64 name questions and 63/64 descriptions. The GIT and local-chart conditions had identical per-question correctness on descriptions. The plain table was one answer behind. No equivalence or advantage can be inferred.

### What went wrong

**PRELIMINARY / EXPLORATORY · post hoc.** The [trace](trace_recall.py) follows each printed route, inferred table, aligned writes, archived color, selected identity and generated answer. On the four-person histories, the larger model's assigned rules matched 146/192 printed transitions. Applying them exactly gave 33/64 correct destinations. The aligned writes followed those inferred moves on 158/160 steps and 62/64 final destinations. The plain table and local chart each followed them on all 160 steps. Each approach wrote 33 correct final destinations.

Of the 33 wrong description answers, 23 selected the intended person and repeated a wrong destination already present in the donor's inferred rule table. The remaining 10 selected someone else. Four additional selection misses still gave the right answer. The model once supplied the right color despite a wrong selected note. In the first book, the baker's correct route was red → green → white. The donor, archived writes and model answer all ended at blue.

[Arithmetic diagnostic](evidence/lookup.json). Keeping each actual automatic selection and reading the selected person's correct printed room directly gives 52/64 on descriptions, including two shared-room matches. This is a reference calculation with exact rules and perfect lookup. It is not a new model run or a forecast. The observed model with a known address and the actual borrowed rules scored 34/64.

The job descriptions were uneven. “Fixes teeth” and “makes bread” found their intended person in all four appearances, while “paints pictures” and “fights battles” missed every time. “Treats patients” picked the doctor once. These are small descriptive subgroups. Repeated occupation words and the small candidate set limit independent generalization.

### Statistical checks

**PRELIMINARY / EXPLORATORY.** The [protocol](PROTOCOL.md) specified the person and answer comparisons on descriptions. [Reconstructed results](evidence/summary.json) apply two-sided exact paired sign tests to book totals, excluding ties, with a common Holm correction over 14 tests. Positive net and corrected p below 0.05 were required. Each row compares automatic to the indicated alternative. Names are descriptive only.

| Outcome and alternative | Net | Books won / tied / lost | Raw p | Holm p |
|---|---:|---:|---:|---:|
| Person, literal | +34 | 16 / 0 / 0 | 0.00003052 | 0.0004272 |
| Person, continuous inverse | +24 | 14 / 2 / 0 | 0.0001221 | 0.001587 |
| Person, raw | +22 | 12 / 1 / 3 | 0.03516 | 0.3867 |
| Answer, neutral | +12 | 11 / 1 / 4 | 0.1185 | 0.8293 |
| Answer, next question | +17 | 10 / 4 / 2 | 0.03857 | 0.3867 |
| Answer, literal | +12 | 9 / 5 / 2 | 0.06543 | 0.5234 |
| Answer, raw | +8 | 8 / 4 / 4 | 0.3877 | 1 |
| Answer, continuous inverse | +13 | 9 / 6 / 1 | 0.02148 | 0.2578 |
| Answer, original tags | 0 | 0 / 16 / 0 | 1 | 1 |
| Answer, table | +1 | 1 / 15 / 0 | 1 | 1 |
| Answer, local chart | 0 | 0 / 16 / 0 | 1 | 1 |
| Answer, stale | +12 | 8 / 4 / 4 | 0.3877 | 1 |
| Answer, native | +16 | 11 / 2 / 3 | 0.05737 | 0.5164 |
| Answer, no reminder | +15 | 11 / 1 / 4 | 0.1185 | 0.8293 |

The prespecified retrieval test passed against literal lookup. The answer tests against neutral, switched and literal reminders did not pass. The combined inverse criterion failed. Neither a geometric advantage over a table nor a cross-model advantage over local color prototypes was established. The known-address comparison is descriptive and does not determine an upper bound on generation.

### Cost and reproducibility

**PRELIMINARY / EXPLORATORY.** The vocabulary array costs 75,497,472 bytes (72 MiB), with 49,152 rows of 384 float32 values. The packed cache read remained part of the experiment. Its four history lanes together held 47,737,032 or 59,349,312 tensor backing bytes before branching. These figures exclude model weights, temporary buffers and the other control components. For an application with a cooperating writer, the eight current tag IDs in this task fit in 16 bytes at 16 bits each, plus any slot metadata. The experiment measured the matched behavior of the original-ID control, not an optimized index implementation. No production cost saving follows from this benchmark.

* [Inference source lock](PROTOCOL.md) `ea5342d00a17bde7b73ac4aa3f264cec60e010f6`, Git archive SHA-256 `fdb638ca699341cc616c956cd8412280d1a758caaf691bd134203d81a08ca50f`.
* [Index](evidence/index.json) SHA-256 `d651bd6b41ba4344d3894d6c50dda7e0256b8952a14a7e0d913b758f135b00d5`.
* [Summary](evidence/summary.json) SHA-256 `1d7689772d9d8f4932b4876ee46928756e498e909f66360a03f6ac16b6c2736d`.
* [Error traces](evidence/trace.json) SHA-256 `007d2217ddc10f726f10b67ef4c4fbd28bfe16e5f8817d99811b0f5668d80bd4`.
* [Exact lookup diagnostic](evidence/lookup.json) SHA-256 `3fb37b1e67f793d93fe0f76aedb6284c358fb5e7c2bb9d2c349e9468aea8075c`.
* [Replay inventory](evidence/replay.json). Normal and optimized Python produced 18 byte-identical inference JSON files totaling 1,480,857 bytes, including 1,091 unique greedy continuations across matched conditions. Both modes passed the five [method checks](test_recall.py), full score reconstruction and trace checks. The [numerical audit](audit_rows.py) rebuilt 128 query rankings from the dequantized tag readings and frozen weights to maximum cosine error below 6.72 × 10⁻⁷ and 736 move and reminder mixtures to maximum absolute error below 4.45 × 10⁻¹⁶. This is an internal reconstruction and replay. No independent referee or external replication was used.
