# When the readers agree and still get the rule wrong

## Story Emerging from the Data

We asked whether combining rules borrowed from different readers would help a small model keep track of travelers. It fixed some mistakes, but the group failed to establish an advantage over a strong reader working alone or a simple vote.

Joe's journey shows the problem. He went from white to blue. The next gate left him in blue. Every reader sent him to green instead. The small model wrote green, recovered green from folded memory and said green. The group had agreed on the wrong rule.

That pattern came up repeatedly when a traveler was supposed to stay put. Even rules that fit together into a consistent map can disagree with the printed directions. Combining those maps gave the system little protection against a mistake the readers shared.

The next test should correct the tendency to change colors before the rules enter memory. The early result is striking, but we found the correction by examining these very examples. We need fresh journeys to see if it holds, including a test where the small model supplies its own rules.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** [Protocol](PROTOCOL.md) · [Scores and paired tests](evidence/summary.json) · [Journey traces](evidence/diagnostics.json) · [Stay diagnostic](evidence/stay.json) · [Reproduction](REPLAY.md). All inference was local on frozen checkpoints. The controller knows the task structure, candidate colors, event boundaries and current records. The externally assisted 135M model had no weight updates or living coupling dynamics. This study tests a specific four-room task within trained context. It does not measure general intelligence, unsupervised discovery or the effect of enabling folding versus dense memory.

### What the small model said

**PRELIMINARY / EXPLORATORY.** All conditions used the same 16 new rulebooks. The first two columns are primary. The final column uses a job description instead of a name.

| Source of rules | Correct moves / 192 | Name answers / 64 | Description answers / 64 |
|---|---:|---:|---:|
| **Coherence-weighted GIT pool** | **134** | **26** | **21** |
| Mean raw scores before assignment | 139 | 27 | 23 |
| Vote over assignments, direct table | 132 | 28 | 23 |
| Mean transported actions | 138 | 18 | 18 |
| SmolLM2-360M, two views | 122 | 22 | 19 |
| Qwen2.5-0.5B, two views | 135 | 27 | 25 |
| LFM2-350M, two views | 98 | 17 | 14 |
| SmolLM2-360M, six views | 139 | 27 | 21 |
| Qwen2.5-0.5B, six views | 138 | 29 | 27 |
| LFM2-350M, six views | 101 | 18 | 15 |
| Native folded 135M, no edits or reminder | — | 16 | 17 |

The pool corrected 19 one-step errors and spoiled 7 correct moves relative to two-view SmolLM2. It corrected 7 complete answers and spoiled 3. The book counts were 8 wins, 1 loss and 7 ties for moves and 6 wins, 2 losses and 8 ties for answers. Two-sided exact sign tests gave raw p = 0.0391 and 0.2891, Holm-adjusted p = 0.6172 and 1.0. Against two-view Qwen it fixed 6 moves and spoiled 7. At matched prompt counts, Qwen had the highest observed name score. The comparison with the pool was inconclusive.

Of the 18 prespecified contrasts **only one passed**. The pool beat six-view LFM2 for individual moves (10 books ahead, 0 behind, 6 tied, adjusted p = 0.0352). The corresponding answer comparison failed. No donor, diversity or geometric pooling advantage passed the joint criteria. These results do not establish equivalence. The native row is descriptive because it also lacks state writes and reminders.

### What happened along the way

**PRELIMINARY / EXPLORATORY.** The [writers](extract.py) saw only one-step lists. The three-model conditions consumed two views per writer, matching six views of one model on completed probes. Each condition of that size uses 1,152 prompts. Compute is unequal. Forward token counts across all six views were 24,768 for SmolLM2, 23,328 for Qwen and 49,536 for LFM2, whose hybrid state ran without prefix reuse. The initial prefix checks against full recomputation differed by at most 0.000033 logits. The same text and candidate words were used with model-specific tokenizers.

[The transfer code](transfer.py) assigned a best permutation to each donor’s scores and used the existing [ZeroNN helper](../small/operators.py). The geometric pool took the orthogonal polar factor of weighted transition moments in a common fiber. Internal consistency, fit and diversity of moves informed a single set of weights per book. Each directed move had one rounded transition per source. There were no independent loop or multi-step observations to test the resulting maps. SmolLM2, Qwen and LFM2 had mean normalized weights of 39.7%, 43.5% and 16.8%, respectively, with positive weights in 14, 15 and 8 books. All three contributed in 7 books. The pool preserved all 72 unanimous correct moves. It supplied no correct move that was absent from all three individual actions.

FoldCore exported and reloaded the rotations as pages. The recipient used its own cache evidence and color states, with a common calibrated SmolLM2 anchor chart. Real M7+M8 with Gate 17D archived 21 or 27 blocks in 371- or 468-token histories. Each intermediate posting was cold before the next gate. The same question controller found 64/64 names and 47/64 people by description. In the pooled lane, 63/64 final leading colors survived the subsequent model processing and cold read. The reader repeated 63/64 of those recovered colors on name questions. Of the 38 wrong answers, the first observed mismatch was a move whose ideal action also predicted the wrong color in 27, a continuous write despite a correct ideal action in 10 and an intermediate read in 1. This post hoc breakdown locates errors. It cannot isolate quantization from the model, projection or write process.

Inspect [Joe's book](evidence/book-09.json) at question 1 (zero-based). For a counterexample where the rule looked right, [Jane](evidence/book-13.json) moved from white to green and should have reached red. The pooled ideal discrete map was correct. On the actual continuous input it wrote green again. Her final answer was green. Averaging actions also shows why testing the whole journey matters. Its best discrete choices gave 138 correct moves but the reader produced only 18 correct name answers.

### Why inspect “stay” rules next?

**PRELIMINARY / EXPLORATORY · post hoc.** [The scale check](diagnostics.py) removed row and column offsets then divided each model's gate scores by their Frobenius norm before averaging. Qwen's mean centered norm was 4.19 versus 0.81 and 0.90. Rescaling changed 20 assignments and reduced accuracy from 139 to 131 correct moves. This is a check on scale sensitivity only.

[The stay check](stay.py) separated true fixed points from changes. The three two-view models agreed on 73 of 137 changes and were right on 72 of those. They agreed on 13 of 55 stays and **every one of those 13 agreements was wrong**. The pool handled 19/55 stays and 115/137 changes. On 32 stays no individual action was right. Only 3 changes had that problem.

As an exploratory diagnostic, estimate each model's average same-color logit minus different-color logit over the other 15 books. Subtract that one number from each diagonal score before solving the assignment. No answer labels enter this arithmetic. We chose this diagnostic after looking at the outcomes, and the other books belong to the same test panel. This cannot support an independent success claim.

| Six-view source | Raw moves / 192 | Adjusted moves / 192 | Adjusted discrete paths / 64 |
|---|---:|---:|---:|
| SmolLM2 | 139 | 192 | 64 |
| Qwen | 138 | 155 | 40 |
| LFM2 | 101 | 73 | 9 |

The correction hurt LFM2. The discrete path counts are table compositions without recipient inference. A fresh test must freeze the offset before seeing the new lists, keep the memory and reminder identical, and compare adjusted GIT to a plain table using the very same adjusted scores.

### Verification

**PRELIMINARY / EXPLORATORY.** Clean inference commit `4aaa004a08c1a498448c74516a541d7912cc94c8`. Pre-run bundle SHA-256 `7ef5b2141255dcb9f5a5a149c26941e43fa7a58c832d8821bbcd21c19b434661`. [Input lock](evidence/index.json) · [Model hashes](models.json) · [Raw data](evidence/) · [Pilot](dev/) · [Replay receipt](evidence/replay.json). The [scorer](score_donors.py) rebuilds the summaries independently of model inference. SHA-256 files accompany every JSON record.

Normal and optimized Python reproduced 20 raw files byte for byte (2,688,133 bytes). The [numerical audit](audit_operations.py) checked 384 archived rotations and 1,668 mixtures. Maximum absolute errors were 2.0e-15 for orthogonality, zero for the reconstructed actions and 5.6e-16 for the mixtures. The maximum polar objective gap was 5.4e-15 or less. The five focused tests passed in both modes.

**PRELIMINARY / EXPLORATORY · follow-up.** [A separate prospective study](../fixed/README.md) tested the proposed correction on new journeys, keeping folded memory active and including an independent plain-table comparison. It uses this panel only for calibration.
