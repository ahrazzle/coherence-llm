# Fold-KV runtime audit

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY.** The binary-counter fold preserved every
shared host moment we checked. Two paths can still leave the attention
graph and the Fold host in different states. Changing the runtime RoPE
scale rotated keys differently on those paths. Removing the end of a
sequence succeeded publicly while the deleted rows remained in Fold.
A third check found a model family that accepts Fold without capturing
any rows. Hold extended-position and rollback-sensitive use on this pin.

The inspected checkout was clean at `df149494900e079290f35e21cbe4f35c902a9ebb`
on `fold-kv`, equal to the locally cached private `fold/fold-kv`. Upstream
push was disabled. No fetch, push, runtime edits or changes to the active
Python checkout. These tests used an isolated archive of that commit.
The Python reference was `c365f413f1e893261999912e7b8c5b48920c840e`.

## Findings requiring runtime work

1. **High · Runtime RoPE scale does not reach host Fold rotation.**
   In `src/models/gemma4-iswa.cpp:52–58` the graph obtains the configured
   scale through `src/llama-model.cpp:8836–8838`. In
   `src/llama-kv-cache-fold.cpp:522–554` the host instead reads the training
   base and scale, with no runtime extension factor. The same function is
   used for representative keys at line 706 and retained keys at line 897.
   On the same seeded Gemma 4 fixture, only the runtime frequency scale
   changes. The built-in check compares layer 1, position 319 in both
   paths. K cosine falls from 1.000000 to 0.331227 and maximum absolute K
   error rises from 3.815e−6 to 0.01972. V stays exact. The absolute
   diagnostic cutoff of 0.05 lets this fixture continue. Use the resolved
   per-layer parameters and actual scaling law on both paths, or reject
   unsupported overrides before decoding. Retest direction as well as
   absolute error. See [native](native.log) and [linear](linear.log).
2. **High · Suffix rollback leaves future rows.**
   `llama_kv_cache_iswa::seq_rm` delegates to its children
   (`src/llama-kv-cache-iswa.cpp:114–120`). The Fold child inherits
   `llama_kv_cache::seq_rm` at `src/llama-kv-cache.cpp:495`. It does not
   restore the host shadow. After 337 tokens, removing [329,end) reported
   success and public maximum 328. Host total was still 337, ending at
   336. Replacing token 329 produced two copies of 329 and seven later
   rows, with 338 host tokens versus 330 public positions. The new logits
   differed from a clean prefix replay by 4.38e−6 in the native fixture.
   The stale rows alone violate chronology independently of logit scale.
   Reject unsupported removal atomically or rebuild all dependent state.
   A full memory clear followed by replay reproduced the original prefill
   exactly. See [native witness](probe-native.txt).
3. **High · Fold admission is broader than graph capture.**
   The context gate at `src/llama-context.cpp:196–215` checks SWA and
   sequence count. In this revision only the Gemma 4 ISWA graph populates
   `t_fold_kv` (`src/models/gemma4-iswa.cpp:140–146`). A two-layer Gemma 3
   SWA fixture entered Fold harvest mode for 320 rows but neither layer
   had Fold state afterward. Require supported capture or fail closed.
   Verify live row counts before treating a request flag as evidence of
   compression. The non-SWA Llama and two-sequence requests were rejected.

## What did pass

* **Build, Apple Silicon CPU.** Standalone host test passed. Release
  configuration using AppleClang 17, CMake 4.5.1 and Ninja with Metal off
  hit a const-pointer error in bundled cpp-httplib against OpenSSL 4.1.
  Reconfiguring with `LLAMA_OPENSSL=OFF` built the library, fold-bench,
  arch fixture helper and tests. The [build extract](build.log) preserves
  the failure. [CTest](ctest.log) passed test-fold-state and test-sampling.
  The three focused Python regression files passed [17 tests](python-regression.log)
  and [17 optimized](python-regression-O.log). No full upstream test
  suite, Metal, HTTPS build success, production model or throughput claim.
* **Live decode instrumentation.** [The probe](probe.cpp) constructs seeded
  synthetic weights using the upstream test helper and unit frequency
  factors. It executes the actual CPU runtime with one inference thread.
  The requested 64-row window clamps to 256, shifting is unavailable.
  A single 320-token prefill produced 64 folded rows in one bin. After
  17 decode steps the ring still held 256 and three bins represented 81.
  Maximum native prefill logit difference from stock was 5.82e−11. This
  is approximate numerical agreement. Unfold retained 69 rows (70,932
  bytes) before clear. The [debug trace](debug.log) shows all 64 indexed
  self-queries found their own row, with prompt and decode fires. This
  measures index mechanics with synthetic inputs, not language recall.
* **Cross-language parity.** The [44 comparisons](parity.json) used two
  heads of dimension eight, W=256, no sinks, 11 lengths from 1 to 4097,
  floor and C3L and retention on/off. C++ appended one row at a time,
  Python ingested chunks of 37. Ring positions, K/V, bin levels, counts,
  spans, position sums, K/V sums and optional squared K sums agreed
  bit-for-bit. The retained FP16 rows differed in 16 cases, maximum
  0.00390625. The C++ header truncates mantissas and flushes subnormals,
  while Python casts via Torch. The normal and optimized differential
  receipts matched byte-for-byte.

The analogous Python implementation is `memory/monoid_fold.py` with sinks
disabled. Its C3L attention uses a Laplace score correction. The fork
records squared moments but uses mean rows and a log-mass mask, so these
host tests establish no full C3L attention equivalence. Optional retained
rows scale linearly with history even though the summaries are logarithmic.
Shift, sequence division and binary state save/restore have unsupported
paths that abort. The separate four-arm quality check targets Python
M7+M8 block archival via `attach_fold_memory`. It cannot certify C++ Fold,
its position scaling or its model quality.
