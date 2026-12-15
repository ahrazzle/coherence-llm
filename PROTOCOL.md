# Beyond 256 tokens · paired prospective protocol

**HYPOTHESIS.** On the locked PTB passages and frozen Stories15M checkpoint,
M7+M8 plus 2× linear position interpolation will lower mean next-token
negative log likelihood (NLL) beyond training length relative to every
simpler arm. A tie or loss against any control defeats this superiority
claim here. Require all three positive paired mean gains and all three
one-sided paired sign tests at Holm-adjusted p ≤ 0.05. A sign test measures
win frequency conditional on non-ties. Report an inconclusive result if
all means win but the sign criterion fails. Report the descriptive NLL
interaction combined − Fold − interpolation + unfurled separately.
No second attempt or outcome-dependent change of reader, extension or window.

## Interpretation

[The Intelligence Conjecture](https://github.com/project-89/coherence-lattice/blob/51fb3dde7291c440db055ef29d579cfc26b23492/INTELLIGENCE_CONJECTURE.md)
separates state change from functional benefit. We use the support
mechanism of an input-driven cache with fixed parameters. At each token
the cache can append, evict, quantize and retrieve. RoPE changes the
positional phase. All learned model weights are frozen (dK/dt = 0).
There is no living substrate, adaptive coupling update, measured free
capital, organism continuation or theorem about intelligence here. The
independent functional check is a future token evaluated before being
fed back. Reduced storage or a larger numerical context alone cannot
establish that a remote observation helped.

## Frozen factors

Use [the original 15M checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add)
trained on TinyStories. The [model table](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb#models)
and binary header give 256 positions. Use the corresponding llama2.c
tokenizer, strict weight load, CPU float32, no optimizer, sampling or tuning.
The token clock remains 0 through 511 in every arm.

| Arm | Fold memory | Phase at t |
|---|---|---|
| unfurled | dense | t |
| fold | M7+M8 | t |
| rope | dense | t/2 |
| combined | M7+M8 | t/2 |

Use the same pinned coherence-llm c365f413f hook, cache reset, four
sinks, six heads, six layers, sixteen calls of 32 queries, same token,
context, worker and output budgets in each cell. Dense uses an exact
512-token window without evictions. Confirm against unhooked HF. Fold
uses a minimum recent window of 128 rows, blocks of 16, 3-bit KIVI groups of 16, flat
ir_centroid_clean retrieval of at most two cold blocks per head/query.
Block alignment leaves 140 recent rows at steady chunk boundaries.
With four sinks, two retrieved blocks and 32 new queries, the peak
logical attention width is 208. Fix the IR channel mask before interpolation. Change frequencies together
for queries, keys and archived centroids. No local position rebasing.
This is the Python reversible Fold memory treatment. The C++ monoid
runtime has a separate differential test. Different numbers of attention
rows and bytes are mechanisms of the Fold treatment. Equal input and
prediction budgets do not mean equal FLOPs. Record logical rows per
chunk, selected head-query-block reads, end-of-history tensor storage
(including views by unique storage), wall time and process peak RSS.
No speed claim. Bound each invocation to one worker in the recorded runs.

## Test population

Use local, preprocessed Penn Treebank valid and test files whose SHA-256s
are pinned in inference.py. Treat each stripped ASCII line as a separate
sentence with a leading space, greedy highest-score adjacent merges,
leftmost tie and EOS. Draw 768-token nonoverlapping blocks without
replacement from the file using Python Random, pilot valid 924610 (two),
main test 924710 (24). No fitting. No exclusions or seed replacement.
Each block starts one story-independent sample of newswire with BOS
followed by 512 tokens. Check no exact history overlap across splits.
No claim of complete pretraining decontamination. Passages share one
corpus, so sign tests are conditional diagnostics under independent
equiprobable signs, not population generalization.

For every arm, independently start three histories. First score the
unaltered held-out passage. Then copy token indices [64,96) to [448,480)
for a 384-token lag. In its matched donor control change only the earlier
source to tokens [600,632) of the same reserved block. The destination,
local prefix and answers stay identical. Compare mean donor NLL minus
intact-repeat NLL on target indices [464,480). Positive values indicate
a benefit of the remote occurrence on this probe. Substitution also
changes intermediate contextual states, so this estimates the total
effect of the remote history and cannot isolate direct retrieval. This secondary
diagnostic cannot rescue a failed primary claim.

## Decisions and verification

Primary raw rows contain the 256 unreduced nats at query positions
[256,512), predicting targets [257,513) in each unaltered history.
The unit of analysis is the paired passage. Report means, perplexity,
top-1 accuracy, wins/ties/losses and exact upper binomial tails over
non-ties, Holm corrected over the three primary comparisons. Descriptive
probe rows include the 16 unreduced losses and accuracies per condition.
No dropped errors. Require all logits finite, token conservation, 23
archived blocks per Fold layer, zero dense evictions, identical IR masks,
fixed model parameters, and exact same histories within each comparison.
Rotate arm order by passage. Validation-only controls require reversed-order
and future-edit invariance, correct onset, dense and independent interleaved
checkpoint agreement within 2e-4 maximum absolute logit error. Failures
stop the run. Preserve evidence and relock before any new main attempt.

One cold review before lock, at most one bounded verification round.
Run from clean committed sources. Pre-run digest covers revision, script,
protocol, library manifest, model/tokenizer, data, seed and runtime versions.
Replay science JSON under optimized Python byte-for-byte. Keep timing and
RSS separately since they vary. Verify paired summaries and cross-split
hashes from raw receipts before interpreting any result.
