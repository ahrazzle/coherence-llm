# Can the smaller model use a borrowed move after folding its memory?

## Story Emerging from the Data

We gave the smaller model a way to apply rules borrowed from a larger model while a story was unfolding. Then we made it put its working notes away. Could it use them to answer a question later?

**The result was mixed.** The last color written into memory survived every time. The model often failed to say it on its own. Forcing the right block of notes back into view helped in some cases. Reading the exact entry and putting its meaning back into the model just before the question worked much better. That reminder also reproduced every mistaken color. When we deliberately scrambled it, the model followed the scramble.

This separates keeping a result from knowing when and how to use it. We gave the reader an address and a small, familiar set of meanings. We also performed the borrowed moves for it. This is evidence for a way to deliver stored information to the model. It falls short of showing that the model learned the rules, that folding improves reasoning, or that this geometry is uniquely effective.

Next, let several people travel together, ask about someone chosen only at the end, and hide the address of their latest note. Make the system find that note from the question. Give a plain rule table and the smaller model's own way of recognizing colors the very same reminder. Score complete answers as well as their opening words.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · locked comparison.** [Protocol](PROTOCOL.md) · [Raw records](evidence/) · [Scoring](check.py) · [Reproduction](REPLAY.md). Frozen SmolLM2-135M-Instruct and SmolLM2-360M-Instruct. All inference was local, in Python. No weight updates, living coupling dynamics, production runtime, context extrapolation, cross-family transfer or open-ended reasoning benchmark.

### What ran

* The first 16 rulebooks from [the previous study](../small/README.md) were reused with fresh people, starting assignments and prompts. Each book had two queried people, each taking the same gates in two opposite orders. Correct destinations always differed by order. The 64 answers are clustered within 16 books. The books mix two and three gates and allow shared rooms. The larger reader's two presentations of each gate were already recorded. This is a follow-up on those rules, with no new teacher run on the journeys.
* [Starting retrieval](../small/memory.py) stored four sentences per book as FoldCoreArchive pages. C0 returned the right person on 64/64 checks, with exact read, refold and export invariance. Only the first two names per book entered scored streams. Every condition except bare received the same selected starting record. A simple name index could also do this.
* [Action transfer](../small/operators.py) first averaged the donor's real scores across the two presentations and then found the best one-to-one mapping per gate. The assignments matched 169/192 printed transitions. ZeroNN GIT used those assigned traces to fit actions. FoldCore stored proper rotations in its portable vault. This is a single donor with a permutation prior. There is no assumption that people occupy distinct rooms. The transferred table applied to the true start would yield 48/64 correct destinations. A literal parser with the exact printed rules would solve all of them.
* [Cross-model alignment](frames.py) used 45 paired words including the target palette, four neutral names and layer 2 attention values. Whitened 24-dimensional charts and an orthogonal Procrustes fit aligned the 360M and 135M projections. All four color anchor matches were in-sample.
* [Each move](run_stream.py) read the previous value from the actual 135M KV cache using the known event position. Its similarity scores in the aligned chart drove the borrowed action. A mixture of the recipient's own color prototypes replaced the residual at layer 1 on the otherwise neutral token “inside”. Later layers created the new KV entries. The previous event could be read only through this cache. A 50-token gap after the first move forced its value cold before the next move. We queried a separate branch immediately after the last move and again after a further 50-token gap. No output edit was used except in the explicitly marked end-only controls.
* [Native attention](cache_ops.py) used the pinned 30-layer M7+M8 FoldKVCache with 4 sinks, 24 minimum recent positions, 16-token blocks, clean IR centroid radar, 2 restored blocks, group 16 and KIVI 3-bit levels in uint8 storage. Fold kept original positions. Rebase used Gate 17D on both hot and restored keys. All contexts were far within 8,192 positions. This deliberately stresses a very small recent window. Dense disabled eviction. Its unedited answers and four color logits matched unpatched attention on the same input IDs exactly.

### What the model actually said

**PRELIMINARY / EXPLORATORY.** Delayed unrestricted greedy next-token accuracy is primary. Immediate and delayed hits, color-first responses and restricted hits each have denominator 64. Restricted is the highest-scored room when forced to choose among the four. Both counts people right in both orders out of 32. NLL is mean full-vocabulary negative log probability of the correct color in nats. Empty immediate entries are delayed-only forks.

| Condition | Immediate | Delayed | Color first | Restricted | Both | NLL |
|---|---:|---:|---:|---:|---:|---:|
| Stock, all facts, unaided | — | 14 | 64 | 14 | 0 | 1.921 |
| Dense, selected fact | 19 | 16 | 64 | 16 | 0 | 2.027 |
| Dense + moves | 30 | 26 | 64 | 26 | 4 | 1.643 |
| Dense, end-only | 46 | 46 | 64 | 46 | 18 | 1.231 |
| Fold | 2 | 2 | 6 | 18 | 0 | 3.339 |
| Fold + moves | 32 | 5 | 24 | 19 | 0 | 2.612 |
| Fold, end-only | 37 | 27 | 31 | 48 | 7 | 2.189 |
| Rebase | 7 | 3 | 15 | 17 | 0 | 3.124 |
| **Rebase + moves, automatic** | **33** | **11** | **38** | **17** | **0** | **2.573** |
| Rebase, end-only | 31 | 24 | 29 | 46 | 6 | 2.172 |
| Rebase, wrong chart at moves | 13 | 9 | 36 | 17 | 0 | 2.598 |
| Rebase, local color chart | 36 | 12 | 41 | 17 | 0 | 2.603 |
| Rebase, table moves | 34 | 12 | 42 | 17 | 0 | 2.539 |
| Automatic, last value muted | — | 9 | 35 | 17 | 0 | 2.710 |
| Force last block into attention | — | 26 | 40 | 41 | 7 | 1.908 |
| Neutral reminder | — | 6 | 27 | 17 | 0 | 3.045 |
| **Addressed state reminder** | — | **46** | **64** | **46** | **17** | **1.288** |
| Scrambled state reminder | — | 8 | 64 | 8 | 1 | 3.265 |

The end-only comparison uses the small reader's earlier starting-query scores, ordered transferred actions and a final hidden-state adjustment. The dense end-only control also scored 46/64. The addressed reminder has no demonstrated superiority over that simpler route. The automatic condition emitted “blue” 38 times and “the” 26 times. The score penalizes “the” even if a later word might have been correct. No continuation was scored. Forced color choice exposed a second problem. Automatic retrieval with and without transferred moves picked exactly the same preferred colors on all 64 questions, with 17 correct. The higher first-token count alone would be misleading.

### What survived, and where the answer changed

**PRELIMINARY / EXPLORATORY.** The previous color was recognized on 64/64 starts, on 62/64 reads across the first cold gap and 29/32 hot reads entering a third move. The final aligned mixture's leading color matched the donor table on 59/64 and the printed truth on 46/64. In all 64 cases the decoded last cold value matched the leading color written. This measures categorical retention. It is not lossless KV storage. Maximum absolute intermediate value change across lanes reached 0.317 with rebase and 0.319 with original positions.

The delayed question's automatic selections included the final marked block on 18,800/115,200 layer, KV-head and query-position combinations and 600/5,760 at the last query token. A selection counts block availability, not attention weight. Pinning substituted the marked block on misses without increasing the budget. This restored the block everywhere, and 55/64 preferred its color over the other candidates. Only 36/64 emitted that color first. Muting its value when selected changed three first tokens and no preferred colors. Downstream traces from earlier processing remained available.

The reminder explicitly unfolded the last recorded value by address and reapplied its color mixture at a neutral word in a fresh nine-token sentence. All reminder forks used identical text. The aligned version reproduced all 46 correct and all 18 incorrect stored colors with the untouched vocabulary head. Cyclically shifting the color anchors on this last read made the model follow the shifted color 64/64 times. The reminder has direct access to an answer-bearing state. These controls show strong steering, with no evidence here that the model itself found the right record or checked its validity.

**PRELIMINARY / EXPLORATORY · descriptive diagnostics.** [Breakdown by route length and stored correctness](evidence/diagnostic.json). Rebase, original positions and dense had the same leading aligned final writes on 64/64 questions despite different delayed answers. Rebase agreed with each of the other two on 159/160 step writes. Both the local chart and simple table followed the inferred donor transitions on all 160 step writes and reached 48/64 true destinations internally. They had 12/64 automatic first-token hits each. We did not cross either with the addressed reminder. No claim that the cross-model chart, geometric operations or compression are necessary for its gain.

### Locked comparisons

**PRELIMINARY / EXPLORATORY.** [Recomputed paired comparisons and raw counts](evidence/summary.json). Wins, ties and defeats compare correct first-token counts within books. Two-sided exact sign tests drop tied books. Holm adjustment covers all 14 simultaneous comparisons. Positive net plus adjusted p below 0.05 was required. Reused rules and repeated templates limit generalization. The score implementation followed protocol lock and used no additional confirmatory comparisons.

| Left | Right | Net hits | Won / tied / lost | Raw p | Holm p |
|---|---|---:|---:|---:|---:|
| Automatic | Rebase native | +8 | 8 / 8 / 0 | 0.007813 | 0.08594 |
| Automatic | Stock all facts | −3 | 1 / 11 / 4 | 0.375 | 1 |
| Automatic | Dense selected | −5 | 1 / 10 / 5 | 0.2188 | 1 |
| Automatic | Dense + moves | −15 | 1 / 5 / 10 | 0.01172 | 0.1172 |
| Automatic | Fold + moves | +6 | 8 / 6 / 2 | 0.1094 | 0.7656 |
| Automatic | Rebase end-only | −13 | 1 / 8 / 7 | 0.07031 | 0.5889 |
| Automatic | Wrong chart | +2 | 3 / 12 / 1 | 0.625 | 1 |
| Automatic | Local chart | −1 | 0 / 15 / 1 | 1 | 1 |
| Automatic | Table | −1 | 0 / 15 / 1 | 1 | 1 |
| Automatic | Muted | +2 | 1 / 15 / 0 | 1 | 1 |
| Automatic | Forced block | −15 | 2 / 5 / 9 | 0.06543 | 0.5889 |
| Reminder | Neutral text | +40 | 16 / 0 / 0 | 0.00003052 | 0.0004272 |
| Reminder | Scrambled | +38 | 13 / 2 / 1 | 0.001831 | 0.02197 |
| Reminder | Automatic | +35 | 15 / 1 / 0 | 0.00006104 | 0.0007935 |

The addressed reminder passed both prespecified controls. The spontaneous-transfer criterion failed. The tests also did not support superiority of folding over dense attention, cross-model anchors over local anchors, or harvested actions over a table. No equivalence claims.

### Cache cost and verification

**PRELIMINARY / EXPLORATORY.** Retained tensor backing bytes for a compact one-lane cache fork just before asking, including cache and layer metadata tensors and radar. Logical stock is a calculation from both float32 K and V, 30 layers, 3 KV heads and head width 64. The instrumented dense implementation keeps extra pre-rotation keys. Rebase keeps two cold encodings.

| Prefix tokens | Stock logical | Dense instrumented | Fold | Rebase | Hot rows in folded modes |
|---:|---:|---:|---:|---:|---:|
| 275 | 12,672,000 | 19,046,472 | 6,316,872 | 9,513,672 | 35 |
| 290 | 13,363,200 | 20,085,072 | 6,506,832 | 9,916,752 | 34 |

Rebase used about a quarter fewer cache tensor bytes than logical stock in these short sequences. The accounting excludes temporary dequantization, the other experimental lanes, model weights, the external chart and operation bank, allocator overhead and teacher computation. Starting archive payloads totaled 435,369 bytes and operation vaults 109,152 across the 16 books. This does not measure production throughput or end-to-end savings.

* Inference lock `69c61b665f8ec31387a0c438f1f0ec7e05c03155`. Source archive SHA-256 `bd38f4213d1be19acc8d897937cfbe3918e83645a2edb00fde301f4f4ef045a6`.
* Pinned Python inputs `coherence-llm@c365f413f`, `platonic-manifolds@2eb1ee929`. [Model files and hashes](../bridge/MODELS.sha256) · [dev records](dev/).
* [Index](evidence/index.json) SHA-256 `6738b7f6ba3002f016266e2d2a31ca8cf3214d2352b349ebdb6a5ca6c17a2d1e`.
* [Summary](evidence/summary.json) SHA-256 `91055a11cd73357d3fb6d659005e9f214e7bc7ce242e7c597e156560494fd9d6`.
* [Post hoc diagnostics](evidence/diagnostic.json) SHA-256 `55dc4a24e0b70e0a898acd7b4b5b863e1202a6d3cae91c4be6a73c0fdfa5fc0c`.
* Both [CPU runs](evidence/replay.json) completed on clean source. Python and optimized Python produced 18 identical inference JSON files totaling 1,044,775 bytes. Both modes passed the four [method checks](test_stream.py), replay comparison, summary reconstruction and descriptive checks. [Independent operator reconstruction](reconstruct.py) reproduced 1,088 mixtures to a maximum absolute error of 4.45 × 10⁻¹⁶ or less. This verifies the calculations conditional on the saved input scores. Neither an external referee nor an independent model family was used.
