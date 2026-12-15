# Local Fold runtime and geometric repair

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · local CPU prototype, 15 December 2026.** A 38,020-byte correction made the quantized Stories15M model assign better probabilities to the next token on 16 out of 16 news passages. It fixed seven top choices and spoiled four. On eight short stories written after seeing the first result it fixed thirteen and spoiled six. The full precision model was still better on the stories. This is evidence for a cheap repair experiment. Whether a smaller model can acquire new knowledge or reasoning skills remains open.

The demo separates three things a user can feel. Weight compression changes what fits on disk. Fold changes which past information is available during a read. Altering a hidden state can change how the model uses information already present. For this correction we used the larger model offline to collect calibration examples. The runtime loads the corrected Q4 model without querying the original. All models here are frozen controls. No live coupling update or persistent learning occurs.

## Try it

With the local assets already prepared, run from this directory.

```sh
./demo.sh 'Once upon a time, there was a little'
```

This prints three greedy continuations in separate processes for F32, Q4 and Q4 with a rank-16 correction. It checks the two GGUF hashes first. It uses one CPU inference thread, no network or GPU, and up to 24 new tokens. Set `VERBOSE=1` for runtime messages. The comparison deliberately loads the original in the first process. For just the corrected model run the last command below. To use an ordinary compatible local GGUF, supply its path in `MODEL`. Prompts are raw text without a chat template.

```sh
work=../.local/runtime
"$work/run-local" "$MODEL" stock 'The river flowed past'
"$work/run-local" "$work/stories-q4.gguf" stock 'Once upon a time' evidence/rank16.map
```

For a **supported Gemma 4 ISWA** model, `fold` and `unfold` replace `stock` with the same model and prompt. Use more than 256 input tokens so folding is observable. The runner reports global captured layers and retained bytes, and checks that ring plus bin mass equals prompt length. The archived Stories15M checkpoint uses the Llama graph. It runs the weight comparison with stock KV. It cannot exercise this fork's Gemma 4 Fold graph. The runner caps context at the smaller of 4,096 and the GGUF configuration. The pinned llama2.c converter writes 128 for this checkpoint whose original header says 256. All scored sequences fit inside 64 input positions. This test makes **no long-context claim**.

## What the repair did

[Exploratory design](HYPOTHESIS.md) and implementation were committed at `01edf2b0d76e196caa1ee46eb04c2c144947ca4f` before the paired run. At the output of residual block three of six, collect rows for the same 2,048 token positions in Q4 and F32, without using target labels to fit the map. For centered matrices X and Y, take `U Σ Vᵀ = svd(XᵀY)`, `Q=UVᵀ`, `s=‖Y‖F/‖X‖F`. At full rank the map is `h′=μY+(h−μX)sQ`. For the small map take the first 16 right singular vectors V₁₆ of `X(sQ−I)` as columns. Set `L=(sQ−I)V₁₆`, `R=V₁₆ᵀ`, `b=μY−μX−μXLR`. The CPU callback adds `(hL)R+b` to each token separately. The unchanged downstream layers consume that edit. Truncating the **difference** keeps the original model's other directions available. The correction itself need not be orthogonal.

**PRELIMINARY / EXPLORATORY** throughout this table. Mean next-token negative log likelihood (NLL) is in nats, lower is better. Changes count top-1 predictions relative to Q4. Test inputs are 16 PTB test histories with 64 targets each. The 32 fitting histories came from PTB validation. This corpus was used in earlier research and lies far outside the training distribution. The histories share text statistics. No independent-token significance claim.

| Intervention | Mean NLL | Top-1 correct / 1,024 | Fixed / lost |
|---|---:|---:|---:|
| Q4, recording only, identity and no hook | 9.92034 | 48 | 0 / 0 |
| Shift only | 9.76097 | 48 | 5 / 5 |
| Center and scale | 9.77200 | 47 | 4 / 5 |
| Full rotation with scale | 9.70622 | 48 | 5 / 5 |
| **Rank-16 change with bias** | **9.71058** | **51** | **7 / 4** |
| Shuffled pairing | 10.76450 | 5 | 5 / 48 |
| Replace the whole layer output with paired F32 states at inference | 9.81049 | 54 | 11 / 5 |
| Standard Q5 | 9.98523 | 55 | 19 / 12 |
| F32 | 9.80412 | 50 | 10 / 8 |

The rank-16 map costs 38,020 bytes including its rank and bias. The Q4 GGUF plus map totals **19,115,428 bytes**, against Q5 at 20,975,904 and F32 at 98,357,952. The pinned converter writes separate output and embedding tensors for the tied source, so the F32 GGUF is bigger than the 60,816,028-byte original checkpoint. Q4_0 and Q5_0 fall back to Q8_0 for the output tensor. These are actual files. Their size says nothing about peak RAM, decode speed or a proprietary compressive advantage. The full rotation and scale probes use two dense factors for experimental convenience. The CPU graph callback synchronizes computation and is unoptimized.

### What survived additional controls

**PRELIMINARY / EXPLORATORY · post hoc.** After seeing the result, we selected a logit temperature separately for each arm on 16 additional PTB validation histories. These use target labels. Q4 and corrected Q4 both selected 1.6 and F32 selected 1.8. On PTB test, calibrated NLL was **8.59501 / 8.47297 / 8.42565** respectively. The Q4 correction still improved 14/16 passages. Much of the raw improvement relative to a full model can be explained by confidence and domain mismatch. Q5 had more raw top-1 hits than the correction. On the additional validation set the correction lost two net hits.

On [eight authored stories](stories.txt), ordinary-temperature Q4 scored 237/512, corrected Q4 244/512 and F32 258/512. NLL was **2.27151 / 2.24688 / 2.12147**. The correction improved 6/8 passages. Applying temperatures selected on news worsened all three story losses. The remaining Q4 advantage was just 0.00422 nats on 4/8 passages. The prompts were written for this diagnostic, without blind sampling or training-overlap checks. There is no evidence of general capability improvement here. Keep the option experimental.

### Evidence and replay

* [All main arms, asset hashes and map costs](evidence/repair.json), [temperature and story check](evidence/temperature.json), [raw per-token rows](evidence/rows.zip) and the [small map](evidence/rank16.map). The rows contain block and position, target ID, predicted ID and NLL, followed where applicable by additional NLL columns in the temperature grid order. Inputs remain local. No model weights are distributed here.
* [CPU cases](evidence/fixture.txt), [host/graph row comparisons](evidence/rotation.log) and [text smoke and legacy failures](evidence/smoke.txt). Original logs, failed runs, generated GGUFs and activation dumps remain untracked under the local experiment directory.
* Run `python3 verify.py` and `python3 check.py evidence/fixture.txt evidence/rotation.log` without model files. The initial normal and optimized Python runs produced identical per-token rows, maps and summary. SHA-256 of the main summary is `f4f144f1c1d37c83841d55a2b2c01d0ad89053d9626c15508b3bb27c8ce8cf22`.
* [Runtime coverage, missing mechanisms and the next cross-model test](ROADMAP.md).

## Build an isolated copy

Use a fresh destination. Set `CPP` to a checkout containing `df149494900e079290f35e21cbe4f35c902a9ebb`. The script exports that commit, applies [the patch](guardrails.patch) only inside the export and builds with two jobs. Tested with AppleClang 17, CMake 4.5, Ninja and Metal off on Apple Silicon. OpenSSL is disabled to avoid a known bundled HTTP library build failure. The regression fixtures are generated locally. For the optional Stories15M example, prepare the two original assets and PTB files as described in [the input notes](../REPLAY.md#inputs) in the parent of the build directory. Use NumPy 2.4.6 for the fitted maps. The probe itself requires no Torch. Different compilers or quantization backends can change hashes. Refit and check local outputs before reusing a map on a different build.

```sh
export FOLD_DEMO_DIR="$PWD/../.local/new-run"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
./bootstrap.sh
./demo.sh
here="$PWD"
cd "$FOLD_DEMO_DIR"
python3 -B "$here/repair.py" paired
python3 -B "$here/diagnostic.py" paired posthoc
```

The runner is a small experimental client of the fork, outside the canonical source. It has no chat server, conversation restore or continuous batching. The correction is checkpoint-specific. A new model requires a new measurement. A second clean export produced the identical four patched files. Under heavy workstation load I stopped the redundant second library build and linked fresh clients against the first completed build. Those clients regenerated all three GGUFs, passed the fixture comparisons and reproduced the paired summary byte for byte. The bootstrap script has therefore been checked in stages. A second uninterrupted from-scratch build remains unverified.
