# The move that means “stay”

## Story Emerging from the Data

We wanted to know whether a small reader could follow a journey more reliably if we corrected a habit in how it read the rules. A gate can leave a traveler in the same room. The larger reader often moved people anyway. The smaller reader leaned the other way.

Measuring that tendency on earlier lists helped both readers recover individual rules on new lists. The larger reader recovered every rule. The small model answered far more questions when it borrowed those corrected rules than when it supplied its own. The evidence for an improvement in final answers from the correction alone was mixed under our planned test.

The simplest way of using the borrowed rules got every traveler right when asked by name. The geometric version came close. For Oscar and Ed it mistook a move to white for staying in green. Both times the input favored the right starting room. The way the geometric representation was read back let neighboring colors influence each other, and that changed what was written.

For a practical version of this task I would keep the corrected table and the folded memory. For the next geometry test I would separate the color signals during readout, then check whether that helps on new journeys without spoiling the cases that already work.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** [Locked protocol](PROTOCOL.md) · [Raw scores and paired tests](evidence/summary.json) · [Two misses](evidence/margins.json) · [Replay guide](REPLAY.md). This is the prospective follow-up to [the multi-donor study](../donors/README.md). The first panel suggested both the diagnostic and the selected model family. Its exploratory accuracy is excluded from every count here.

### What transferred

**PRELIMINARY / EXPLORATORY.** The same frozen SmolLM2-135M-Instruct answered every question. A writer received only the single-gate lists, each in six orders. A separate reader received the stories with a common controller. All conditions used folded M7+M8 memory with Gate 17D position rebasing. The direct tables skip the geometric rule fit and rotation archive. They use the same actual cache, continuous start evidence, intermediate writes, automatic address selection, reminder and greedy answer generation as the geometric arms.

| Rule writer and representation | Stay / 31 | Change / 161 | All moves / 192 | Name answers / 64 | Description answers / 64 |
|---|---:|---:|---:|---:|---:|
| 360M, original GIT | 15 | 148 | 163 | 42 | 37 |
| **360M, corrected GIT** | **31** | **161** | **192** | **62** | **50** |
| 360M, corrected table | 31 | 161 | 192 | 64 | 51 |
| 135M, original GIT | 30 | 70 | 100 | 23 | 20 |
| 135M, corrected GIT | 21 | 128 | 149 | 25 | 25 |
| 135M, corrected table | 21 | 128 | 149 | 26 | 26 |
| Native folded 135M without writes or reminder | — | — | — | 16 | 14 |

The question controller found 64/64 travelers by name and 51/64 by job description. These selections were identical across assisted arms. It knows the posting layout and uses a frozen vocabulary to recover tags from folded keys and values. The name endpoint measures full terminated replies within five greedy tokens. Descriptions are secondary. The 135M writer used its own scores to infer the rules. The common reader still used a reference chart calibrated with 360M anchors. The native comparison is descriptive because it also removes the controller's interventions.

### What cleared the planned tests

**PRELIMINARY / EXPLORATORY.** Two-sided exact sign tests use the 16 rulebooks as paired units, dropping ties. Holm adjustment covers all eight comparisons. The counts below compare the first condition to the second. Corrections and donor superiority require both the move and answer outcomes to pass. The two table comparisons use answers alone. A failure to pass does not establish equivalence.

| Comparison | Endpoint | Ahead / behind / tied books | Gains / losses | Adjusted p |
|---|---|---:|---:|---:|
| Corrected 360M vs original 360M | Moves | 9 / 0 / 7 | 29 / 0 | 0.01953 |
| Corrected 360M vs original 360M | Answers | 7 / 0 / 9 | 20 / 0 | 0.0625 |
| Corrected 135M vs original 135M | Moves | 15 / 0 / 1 | 59 / 10 | 0.00049 |
| Corrected 135M vs original 135M | Answers | 6 / 6 / 4 | 14 / 12 | 1.0 |
| Corrected 360M vs corrected 135M | Moves | 13 / 0 / 3 | 43 / 0 | 0.00171 |
| Corrected 360M vs corrected 135M | Answers | 12 / 0 / 4 | 37 / 0 | 0.00293 |
| Corrected 360M GIT vs its table | Answers | 0 / 2 / 14 | 0 / 2 | 1.0 |
| Corrected 135M GIT vs its table | Answers | 0 / 1 / 15 | 0 / 1 | 1.0 |

**Only the corrected donor advantage cleared both outcomes.** The 360M correction yielded 20 more correct name answers with no spoiled answers. All improvements were concentrated in seven books, giving a raw two-sided p of 0.015625 and an adjusted p above the preregistered 0.05 threshold. The 135M correction improved moves but changed nearly as many right answers to wrong as wrong to right. Neither geometric arm earned an advantage over its corresponding table.

### What was corrected

**PRELIMINARY / EXPLORATORY.** Compute one scalar per model on the previous 16 books. Average the logit of a repeated color minus the average logit of a different color over all starts, gates and views. The [driver](run.py) fixes this value before querying that writer on the new lists. Subtracting the estimated diagonal contrast added 0.3214314765 to each same-color score for 360M and subtracted 0.1556828105 for 135M. A maximum-weight one-to-one assignment then produced each gate. Since destinations compete for a place in a permutation, correcting a stay can also repair a change. No weights were updated. The correction can reflect both model tendencies and the calibration task's rule distribution.

The [fresh panel](fresh.py) excludes older unordered triples and routes up to reversal. None of its six-view list prompts appears in either split of the multi-donor study. The filter leaves 20 possible nonidentity gate mappings, of which this draw uses 19. The 288 list presentations include 172 distinct lists. Individual lists recur across books. The direction, length and starting arrangement are balanced. The task has only four colors, known event slots and an explicit permutation prior. The study cannot establish general reasoning gains, longer context, universal cross-model memory, autonomous learning or the benefit of folding over dense memory. No living coupling updates occur.

### Where the two misses came from

**PRELIMINARY / EXPLORATORY · post hoc.** [Oscar](evidence/book-07.json) missed his first turn and [Ed](evidence/book-09.json) his second. Different named gates shared the same permutation. In both cases green should have become white. The geometric and table writes received identical scores for all four colors. The table wrote white with mixture weights of 0.937 and 0.932. The geometric writes favored green at 0.543 and 0.503. The recipient correctly repeated the eventual recovered colors in every corrected donor name answer, including both errors.

**ALGEBRAIC IDENTITY.** With unit state rows Z, transformed rows T and desired permutation P, the implemented color action is M = T Zᵀ. Its discrepancy from a direct table is

```text
M − P = P (Z Zᵀ − I) + (T − P Z) Zᵀ.
```

The first term captures overlap of the state vectors even if the geometric move maps them exactly. The second captures residual fit error. On a centered input, take the white score minus green before positive rescaling and softmax. [Independent reconstruction](margins.py) gives the following additive decomposition.

| Traveler | Direct margin | Overlap contribution | Fit contribution | Resulting margin |
|---|---:|---:|---:|---:|
| Oscar | +0.15637 | −0.17536 | +0.01042 | −0.00857 |
| Ed | +0.14434 | −0.16647 | +0.02151 | −0.00062 |

**HYPOTHESIS.** Test a dual-basis readout that compensates for the state Gram matrix when it is well conditioned. Freeze a conditioning rule first. Compare with the direct table and present readout on fresh journeys and noisy inputs. Reject the change if it amplifies noise or fails to preserve successful routes. This analysis explains the observed margin changes without establishing the proposed remedy.

### Reproducibility

**PRELIMINARY / EXPLORATORY.** Clean inference revision `a21b4b10edd34e0a2028d7210044cd6d087b4e54`. Source archive SHA-256 `e5bd3bf2612c27cf51497261b4cd58ace6eafb53b03158e9cad14f5f7538b3fd`. [Input lock](evidence/index.json) · [Raw records](evidence/) · [Replay receipt](evidence/replay.json) · [Independent scorer](score_fixed.py). Every JSON record has a SHA-256 sidecar.

Normal and optimized Python reproduced 19 model output files byte for byte (1,595,900 bytes). All four focused tests passed in both modes. The independent audit checked 192 archived rotations and 1,180 mixtures. Maximum absolute errors stayed below 2.1e-15 for orthogonality, 2.7e-15 for the polar objective and 4.5e-16 for the mixtures. Reconstructed page actions matched exactly.
