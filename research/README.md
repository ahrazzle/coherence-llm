# Can a small model use what several larger models have in common?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY.** The strongest lead is a split between representing a state and knowing how to change it. In *The Platonic Manifold*, a small Qwen already matched many of the same entities as a much larger sibling. The larger model was more successful when asked to act on a replacement state with answer cues removed. In a separate analysis of Geometric Intelligence Transfer (GIT), replacing the observations used to infer **how states change** helped much more than replacing the coordinates used to represent them.

That makes a practical difference. Imagine a model that recognizes Alice, Bob and a key. Can it follow who has the key after two handoffs, especially if their order changes? We can ask whether a small model already represents the people well enough, then intervene specifically on the update for each handoff. A storage demo, a better embedding match and a correct answer are three different outcomes.

**HYPOTHESIS.** Use ZeroNN as a common frame where alignment is reliable. Estimate which operations recur across competent donors. Test whether a frozen small model can apply those operations to its *own* states on fresh problems with no donor present. Keep its private dimensions intact. A simple discrete solver beat our geometric reconstruction on one old benchmark, so it belongs in the next comparison.

**Scope.** This is a retrospective analysis of published and local results. The new calculations use cached traces and saved decisions. No new generation, parameter updates, model downloads or live organism runs occurred. The analysis concerns fixed representations and rules. Living adaptive couplings with nonzero dK/dt are a separate question. [Analysis sequence](DESIGN.md) · [Checksums](evidence/SHA256SUMS) · [Proposed test](ATTUNEMENT.md)

## 1. What aligns, and what the model can use

**PRELIMINARY / EXPLORATORY · historical results.** In `platonic-manifolds/papers/the_platonic_manifold/main.tex` at `3b47d7660ab53ae518f5d77b8ca8f07566ec881c`, lines 383 and 405, the 50,257-word ZeroNN atlas built from 49.15 million tokens aligns to GPT-2 word embeddings through one orthogonal map in 256 dimensions. On 2,000 held-out words the correct word ranked first 72.20% of the time and in the first ten 95.40%. A separate seven-encoder experiment achieved 82.0% top-1 alignment to an equal spherical centroid, with 95.5% top-10 when holding out a whole domain. These tasks support a shared, approximately alignable component. Exact isomorphism of entire transformers would also require preservation of their operations and behavior across inputs. Retrieval alone cannot establish that.

The paper's model-size ladder (lines 715–738) is more diagnostic for a small-model intervention. At fixed rank 192 and roughly quarter depth, static top-10 entity alignment to a fixed atlas trained without Wikipedia rose from 43.81% for Pythia-70M to 70.62% for Pythia-6.9B. In Qwen2.5 the pattern was different.

| Qwen2.5 recipient | 0.5B | 1.5B | 3B | 7B |
|---|---:|---:|---:|---:|
| Static top-10, redacted 1B-token atlas, 388 entities | 50.77% | 55.67% | 50.52% | 53.35% |
| Successful causal swap, same redacted atlas, 274 shared pairs | 18.25% | 23.36% | 24.45% | 27.37% |

The reported paired swap difference between endpoints is +9.12 percentage points, 95% interval +4.74 to +13.87. The rows have different targets and samples. Compare across sizes within a row. Swaps replace the last subject state on pairs already recalled by all four models and test whether the recipient produces the substituted fact. This measures causal use under intervention. Ordinary answering and acquisition of unknown facts require separate tests.

With the unredacted atlas, swap success was 41.61% for 0.5B and 44.89% for 7B. A centroid built with the answer available actually steered the smaller model **more** often (68.25% versus 54.38%). A coarse answer cue can therefore look like excellent transfer. A corpus without Wikipedia and one with answer cues redacted control different confounds.

Source files at the ladder revision `604cae9c97e58fe2e015ae4dfc9a43909ee869ac` include `experiments/eval_model_size_ladder_gpu.py` and `results/results_model_size_ladder_gpu.json`. [Extracted original values and source hashes](evidence/recount.json). The ladder entries are reported values, separate from the following decision-level recount.

## 2. What averaging bought us

**PRELIMINARY / EXPLORATORY · five-recipient intervention.** The completed experiment is in the original Wayfaring tree at `1dc3e67fc8193bf168c5afae7778c40bf8ce9e00` under `06_intelligence/coherence_lattice/experiments/platonic_centroid_causal/`. Its runner and `results/platonic_centroid_causal_results.json` accompany the earlier preregistration. [Recount](recount.py) checks the driver, dataset, splits, pairings and reported means, then counts gains and losses directly from hit arrays.

At the canonical layers, four donors supplied aligned subject states for each held-out recipient among Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B, Mistral-7B and Falcon3-7B. The split was 900 training, 241 validation and 388 test items. The same 358 eligible subject pairs were used across recipients. The 1,790 observations share pairs. The source analysis clusters by pair. Success required switching to the donor fact and excluding the old answer.

| Method | Hits / 1,790 | Swap success |
|---|---:|---:|
| Shuffled centroid | 40 | 2.23% |
| Mean success of individual donors | 659.25 equivalent | 36.83% |
| Average vectors in recipient space | 830 | 46.37% |
| Uniform centroid in shared space | 867 | 48.44% |
| Best donor selected on validation, canonical layers | 940 | 52.51% |
| Validation-weighted centroid | 945 | 52.79% |
| Selected donor with selected layer pair | 978 | 54.64% |

The uniform centroid improved on the average donor by 11.61 points (source cluster interval +10.08 to +13.18). Against a validation-selected donor it fixed 75 and broke 148. Weighting fixed 108 and broke 103 for a net five. Among 699 cases where every canonical single swap failed, the two centroids rescued 11 and 36 respectively. These overlaps suggest some complementarity. Weighting, rescue counts and the optimized layer comparison are descriptive.

The spread matters. On Qwen2.5-7B, uniform pooling scored 26.82% versus 39.94% for the selected donor. On the separate 392 verified-miss observations the uniform centroid scored 37.76%, the recalling-donor average 32.25% and direct recipient-space averaging 38.52%. A deployment proposal must include donor selection, a simple average and costs of access to donor states.

## 3. What GIT recovered

**FALSIFIED / RETIRED for the tested interventions.** The April SmolLM2 transfer series found no language-loss gain. K matching tied the ordinary cross-entropy control. Matching V or attention outputs hurt perplexity by roughly 4–11%. Random rotations tied fitted rotations. In v8, kinematic similarity rose from 0.67 to 0.77 while perplexity worsened. The July trajectory and coupling studies also found weak incremental information over token perplexity. See Wayfaring `papers/publication/geometric_intelligence_transfer/GIT_NEGATIVES_HANDOFF.md` lines 135–144 and `coherence-lattice-compression/docs/GIT_ROADMAP_2026-07-17.md` under the intelligence tree above.

**PRELIMINARY / EXPLORATORY · later trace experiments.** EXP-NEXT-12 extracted an ordered solver from uncurated outputs, scoring 59.5% versus the teacher's 42.5%. A ridge control reached 60.5%. The extracted solver was strong on affine arithmetic and weak on swaps. EXP-NEXT-13 passed 6 of 12 gates. EXP-NEXT-14 tested consistency of the same operation across prompts as a way to identify unreliable evidence. The later studies pooled *observed transitions* after inferring shared states. See `platonic-manifolds/papers/05_geometric_extraction_gauge_capital/MANUSCRIPT.md`, `papers/06_cross_company_stage_s3_transplant/MANUSCRIPT.md` and `results/FINDINGS_EXP_NEXT_{12,13,14,15,16}*`.

For a sector s and move m, let z be a row vector for a state. Form a matrix of before/after evidence, then project that sum onto the orthogonal group.

```text
M[s,m] = sum over donors d of w[d,s] * sum over observed i → j of z[i]^T z[j]
R[s,m] = polar(M[s,m])
z_final = z_start R[s,m1] R[s,m2] ... R[s,mk]
```

The implementation in `zero_nn/living_mind_organ_transplant.py` lines 248–355 estimates reliability on training traces. The gate uses the larger of 0.30 and 45% of the best sector score. Admitted transitions supply the unweighted state graph. In the soft arm their directional moments receive square-root coherence weights. Counts also matter. This procedure combines evidence before projection. It never averages raw model parameters. The order of the moves generally matters.

The historical three-donor EXP-NEXT-15 equal pool reached **73.33%** versus 55.56% for the best extracted single donor, 62.78% for selecting a sector winner and 66.11% for sharp weighting. EXP-NEXT-16 screened four donors and reached **75.56%** versus 53.89% best single and 66.11% sector winner. A later body experiment reported 75.00% separately. The two studies used different problems. Each donor also contributed its own trace calls, so a single-donor comparison does not isolate equal-cost diversity.

## 4. New checks on the original traces

**PRELIMINARY / EXPLORATORY · retrospective.** [The replay](pooling.py) matched every recorded fold for the original EXP-NEXT-15 equal pool and EXP-NEXT-16 soft pool. Each set has 270 training problems per donor and 180 test problems in 20 groups of nine. The problems cover three-slot permutations, affine arithmetic modulo 13 and square symmetries. The evaluator supplies the initial state and six candidate answers and allows fractional ties. It scores an extracted solver. Qwen itself was never run during these checks.

**Where screening mattered.** Using the same EXP-NEXT-16 code for every new comparison, all four gate/weight combinations on study 15 averaged 73.33%. On study 16 we obtained the following [matched results](evidence/pool.json).

| Donors admitted on study 16 | Equal weights | Square-root weights |
|---|---:|---:|
| All four | 62.22% | 66.67% |
| Omit Qwen3-0.6B everywhere | 69.44% | 71.11% |
| Screen by sector | 74.44% | 75.56% |

Screening excluded Qwen3-0.6B in all sectors and Phi-4-mini in one. Qwen3-4B and Gemma-3-4B passed in all three. Starting from equal pooling, the screening step contributed 22 of the 24 net answer equivalents. Weighting changed two folds for the better and tied 18. This decomposition depends on the order of the controls. Weighting first gave a larger gain. The test checks that eligibility and state coordinates stay fixed within each weight comparison.

**Which part had to move?** The original weak single donor encountered missing symbols. In the [crossed comparison](cross.py) every arm therefore gets the union of training symbols and initial symbols, an advantage over an isolated donor. We independently choose whose traces supply the undirected graph for coordinates and whose provide ordered training transitions. We refit operators in each chosen coordinate system. All use the same routing, 24 dimensions, move IDs and held-out questions. Five initializations reuse each question set and add no independent examples. [All folds, sectors and ranges](evidence/cross.json).

| Study 16 coordinate source | Qwen3-0.6B transitions | Screened donor transitions |
|---|---:|---:|
| Qwen3-0.6B trace graph | 15.72% | 71.67% |
| Screened donor graph | 16.11% | 75.56% |
| Random unit vectors | 16.00% | 69.56% |

With strong transitions, changing to the screened graph added 3.89 points over the small donor graph. With weak transitions, the corresponding gain was 0.39 points. Shuffling the move order with both sources screened gave 26.11%. Study 15 showed the same qualitative pattern even with its strongest single donor, Qwen3-4B. Starting at 55.56%, pooled coordinates alone gave 53.33%, pooled transitions alone 73.33% and both together 73.33%.

**Could an ordinary assignment solver explain it?** Each task uses only 6, 8 or 13 state symbols in 24 dimensions. [Discrete controls](symbols.py) use the identical screened observations and weights with one-hot symbols. The assignment solver chooses the highest-weight one-to-one mapping separately for each move. This gives it an explicit prior that moves are reversible.

| Method | Study 15 | Study 16 |
|---|---:|---:|
| Normalized transition counts, self-loop for unseen rows | 57.22% | 51.67% |
| One-hot symbols and polar projection | 71.67% | 73.89% |
| Maximum-weight assignment | 69.44% | **77.22%** |
| Screened state graph and polar projection | **73.33%** | 75.56% |

[Raw results](evidence/symbols.json). A permutation is itself orthogonal. The simple control supports the value of structure in the update while narrowing what these tasks can tell us about the particular continuous geometry. These are exploratory controls added in sequence after seeing prior results. No fresh significance claims or cross-study differences are inferred.

## Reproduce

Run `python3 -B research/verify.py` and `python3 -B -O research/verify.py` from the audit repository. Both check the four digests, fold and sector means, paired differences, initialization summaries and centroid totals using only the standard library. The stored summaries can be checked without a model or external checkout.

Full replay also needs the historical local trace caches, original centroid study and result files. PM points to the Platonic Manifolds repository with the original `cache/` under each of the two experiment directories. CENTROID points to the completed Wayfaring study directory above. The original traces remain in place. [Input hashes](evidence/pool.json) cover donor files, manifests, problems, reference results, tokenizer and atlas. The replay checks split separation by problem and operation sequence, reads training traces only for fitting and blanks the unused correctness flags.

```sh
set -eu
export PM CENTROID
mkdir -p .local/transfer
export PINNED="$(mktemp -d .local/transfer/pin-XXXXXX)"
git -C "$PM" archive 2eb1ee929c336c71ac6866d9e9bfd290ff956e86 \
  zero_nn experiments/exp_next_15_multimodel_harvesting/bench_exp_next_15_multimodel_harvesting.py \
  | tar -xf - -C "$PINNED"
for mode in normal optimized
do
  opt=""
  if [ "$mode" = optimized ]; then opt=-O; fi
  for arm in pool cross symbols recount
  do
    prog=pooling
    flag=""
    case "$arm" in
      cross|symbols) flag="--$arm" ;;
      recount) prog=recount ;;
    esac
    "$PM/.venv/bin/python" -B $opt "research/$prog.py" $flag > "$PINNED/$arm-$mode.json"
    cmp "$PINNED/$arm-$mode.json" "research/evidence/$arm.json"
  done
done
```

Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1 and tokenizers 0.23.3 produced byte-identical receipts in normal and optimized modes on the original host. Different libraries can choose different completions of rank-deficient polar factors. The check against the recorded folds is the first replication test.
