# Deterministic Replay Guide — Living Coherence Reasoning Suite v1

This guide reproduces the locked two-pass confirmatory run (`CONF_REASONING_V1 = 20261224`) and independently verifies every raw shard, SHA-256 sidecar, causal negative control, and statistical verdict.

## Environment & Locked Provenance

- **Pre-run lock commit:** `02f2b7b33d18d45c479207cef59f16d062ec4d0b` (`research/living-coherence-reasoning-v1`)
- **Pre-run locked bundle SHA-256:** `7dbd5e0a839dc14674f04763215058f1c3663ee2bec958389c2bc7b501644026`
- **Model:** Frozen local `Qwen/Qwen2.5-0.5B-Instruct` at `.local/donors/qwen` (`float32` on Apple Silicon MPS)
- **Runtime:** `Python 3.11.7`, `PyTorch 2.15.0`, `Transformers 5.26.0`, Apple Silicon MPS (~3h23m wall-clock across both full confirmatory passes including balanced `B=1` timing, estimated from artifact chronology as receipts do not record exact process-start timestamps)

## 1. Model-Free Unit Tests & Vocabulary Seal (`-B` and `-B -O`)

```bash
PYTHONHASHSEED=0 python -B -m living_coherence_reasoning_v1.audit_vocab
PYTHONHASHSEED=0 python -B -m living_coherence_reasoning_v1.test_suite
PYTHONHASHSEED=0 python -B -O -m living_coherence_reasoning_v1.test_suite
```

## 2. Full Locked Two-Pass Confirmatory Replay (from clean lock commit `02f2b7b33d18d45c479207cef59f16d062ec4d0b`)

```bash
# Pass 1 (-B, opt=0, includes descriptive balanced B=1 timing.json)
PYTHONHASHSEED=0 python -B -m living_coherence_reasoning_v1.run \
  --mode conf --seed 20261224 \
  --out-dir .local/living_coherence_reasoning_v1/pass1

# Pass 2 (-B -O, opt=1, skips non-deterministic timing sidecar)
PYTHONHASHSEED=0 python -B -O -m living_coherence_reasoning_v1.run \
  --mode conf --seed 20261224 --skip-timing \
  --out-dir .local/living_coherence_reasoning_v1/pass2
```

## 3. Independent Pure-Stdlib Scoring & Byte-Exact Replay Verification

```bash
# Against freshly generated Pass 1 (-B) and Pass 2 (-B -O) directories
PYTHONHASHSEED=0 python -B -m living_coherence_reasoning_v1.score \
  --dir .local/living_coherence_reasoning_v1/pass1 \
  --replay-dir .local/living_coherence_reasoning_v1/pass2

PYTHONHASHSEED=0 python -B -O -m living_coherence_reasoning_v1.score \
  --dir .local/living_coherence_reasoning_v1/pass1 \
  --replay-dir .local/living_coherence_reasoning_v1/pass2

# Or against committed evidence/ and a fresh Pass 2 (-B -O) directory
PYTHONHASHSEED=0 python -B -m living_coherence_reasoning_v1.score \
  --dir living_coherence_reasoning_v1/evidence \
  --replay-dir .local/living_coherence_reasoning_v1/pass2

PYTHONHASHSEED=0 python -B -O -m living_coherence_reasoning_v1.score \
  --dir living_coherence_reasoning_v1/evidence \
  --replay-dir .local/living_coherence_reasoning_v1/pass2
```

## 4. Expected Canonical Shard SHA-256 Digests

```text
0fa731198fa8a748542975501d736077f2a370574971440dd19b4db7f9202c21  arith_primary.json
4a79cf93e2167cf8ca40f07cdb4263ff8c78e648154556d406e6a33b27bd8d04  arith_secondary.json
26d8abe783dad6247cf734e390d76ef505dd94fbb149942474bba336f490d7ff  prose_decontam.json
61d5a5c379e4b0bef220da6cc7754c223a044365cc58d03f5854cd547a1df850  manifest.json
```

All four deterministic shards must match byte-for-byte between Pass 1 (`sys_flags_optimize == 0`, `sys_flags_dont_write_bytecode == 1`) and Pass 2 (`sys_flags_optimize >= 1`, `sys_flags_dont_write_bytecode == 1`).
