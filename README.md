# Fold memory × RoPE past training context

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY.** Linear RoPE interpolation alone had the
lowest average prediction loss. Adding Fold reduced cache tensor storage
by 52.1% but lost to interpolation alone on 16 of 24 paired passages.
The preregistered superiority claim **failed**. This supports a narrower
engineering use for the cache when memory matters. It gives no evidence
of a living learning mechanism. The [C++ audit](audit/README.md) also
found a runtime scale mismatch, stale state on rollback and a model that
can accept Fold without activating capture. Hold deployment of that
combination on the C++ pin.

## Four matched arms

**PRELIMINARY / EXPLORATORY.** One frozen [Stories15M](https://huggingface.co/karpathy/tinyllamas)
checkpoint, [256 trained positions](https://github.com/karpathy/llama2.c#models),
512-token inputs and 6,144 held-out next-token predictions per arm.
Each passage appears once under each policy. Lower NLL is better.
Top-1 accuracy and cache costs are secondary.

| Arm | NLL, nats/token | Correct / 6,144 | Peak logical rows | Final cache tensor bytes |
|---|---:|---:|---:|---:|
| Unfurled | 9.289411 | 228 | 512 | 11,210,640 |
| Fold only | 9.367138 | 221 | 208 | 5,373,456 |
| Linear RoPE only | 9.119571 | 283 | 512 | 11,210,640 |
| Combined | 9.126188 | 285 | 208 | 5,373,456 |

The combined arm got two more top-1 answers right than interpolation
alone but had higher loss. The locked [protocol](PROTOCOL.md) gave
priority to the full predictive distribution. No arm was accurate on
this out-of-domain preprocessed newswire. This is a small stress test
of a TinyStories model, not an estimate for production models.

| PRELIMINARY / EXPLORATORY · comparator | NLL comparator − combined | Combined wins / ties / losses | One-sided Holm p |
|---|---:|---:|---:|
| Unfurled | +0.163223 | 19 / 0 / 5 | 0.006611 |
| Fold only | +0.240950 | 23 / 0 / 1 | 0.00000447 |
| Linear RoPE only | −0.006617 | 8 / 0 / 16 | 0.968043 |

The sign tests concern paired wins. They do not establish that RoPE alone
is significantly superior. The descriptive interaction was −0.071110
nats/token. Interpolation reduced Fold's penalty, yet a gap remained.
The passage, rather than each individual token, is the unit of comparison.

In the secondary 384-token repeat probe the average benefit from keeping
the original distant occurrence, measured as donor minus intact NLL, was
+0.08948 unfurled, +0.01501 Fold, +0.04914 RoPE and +0.01407 combined.
Replacing the distant source also alters intermediate states. These
numbers do not identify the direct retrieval mechanism.

## Costs and scope

Each arm processed 72 equally sized histories, each with 16 chunks.
The Fold policies archived 23 blocks per layer and requested 24,192
head-query-block reads per history across six layers. The dense policies
kept every row active. All had the same token budgets and one CPU worker.
End-of-history storage counts distinct tensor backing allocations held
by the cache. It excludes model weights, Python objects, temporary
attention workspaces and allocator overhead. This comparison gives no
wall-clock speedup claim. Main-run elapsed time was 159.81 seconds and
process peak RSS was 1,286,602,752 bytes on Darwin. See [timing](results/main.stats).

The [Intelligence Conjecture](https://github.com/project-89/coherence-lattice/blob/51fb3dde7291c440db055ef29d579cfc26b23492/INTELLIGENCE_CONJECTURE.md)
calls for separating a trace from its future benefit. Here only the cache
and activations evolve. Couplings stay fixed. Neither an adaptation
claim nor a theorem about coherence ascent follows from this result.

## Evidence

* [Lock](PROTOCOL.md) at `c777ed55950dd50a5954dd6c8e718c2bdbce5052`
  after [one cold review](audit/review.md). No second round.
* [Main per-token data](results/main.json), [pilot](results/pilot.json),
  [unlocked development run](results/development.json) and
  [controls](results/controls.json). Development and pilot share the
  same two validation passages. Main and locked pilot hashes are disjoint.
* [Runtime audit](audit/README.md), [host differential](audit/parity.json),
  [replay instructions](REPLAY.md) and [digests](SHA256SUMS).
* The matched dense paths agreed with the unhooked model exactly. Maximum
  error against an independently evaluated interleaved checkpoint was
  4.68e−5 or smaller. Reversing arm order and editing future tokens
  preserved the relevant logits exactly.
* The optimized run reproduced the complete main science JSON
  byte-for-byte. Its [timing and raw digest](results/replay.stats)
  are separate. The pre-run bundle SHA-256 is
  `879489092271da5ad7bc7ccdebc98412853339480c66b1eb382c14a3c2cfd2bf`.
  [verify.py](verify.py) independently recomputes the primary contrasts
  from raw rows using only the standard library.
