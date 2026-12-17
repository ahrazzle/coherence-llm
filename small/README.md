# Can a small reader use a larger model's rules?

## Story Emerging from the Data

A larger model read individual gate rules and left. A smaller model then had to track people through a journey the larger model had never seen. Changing the order of the gates changed every destination. We wanted to know if the smaller model could use what the larger one had learned, even when travelers shared a room.

**It could, with help.** An external calculation took the smaller model's own evidence about the starting room, applied the borrowed moves in order, and adjusted its final choice. This nearly doubled its correct answers and beat the larger model answering unaided. Reversing the moves or fetching someone else's starting record spoiled much of the gain.

Finding the right person helped. Removing a bias common to everyone's answers had no clear benefit. A plain rule table built from the larger model's guesses scored higher than the geometric calculation. When both procedures combined the evidence before choosing a rule, their answers matched in a follow-up. The evidence supports transferring useful rules on this task. It leaves open which representation is best.

The next test should withhold the rulebook. Let the larger model learn from examples, then ask the smaller one to use those moves on unfamiliar people and instructions. Compare against the same simple table and include situations where a move cannot be undone.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · locked synthetic comparison.** SmolLM2-135M-Instruct and 360M-Instruct, fixed weights. The three switches were crossed in full. This is an external readout intervention on a known four-color vocabulary. No transformer parameters changed. No learning in a living physical substrate, free-form language benchmark, permanent skill acquisition, cross-family compatibility, or deployment in llama.cpp was tested.

The [pre-run protocol](PROTOCOL.md) and [development records](dev/) are separate from [the held-out data](evidence/). Calibration used only the larger model's one-step scores on each new rulebook. The [writer](write.py) exited before the [reader](read.py) received the names or journeys. Both models could read the same explicit rules, and even the aided reader had those rules as text. The teacher also had separate focused prompts and additional compute. No computed destination was supplied as text. The task parser provided the gate identities, sequence, people and candidate vocabulary.

### What was measured

**PRELIMINARY / EXPLORATORY.** Each of 32 test worlds had 4 people and 2 opposing routes. Each arm was scored on all 256 unrestricted greedy next words. Every top word happened to be a room color, so the restricted checks agree. Both counts travelers correct in both orders out of 128. Flip counts changed answers on reversal, including wrong changes. Distinct and shared count correct answers in the corresponding starting conditions, each out of 128. The two length columns each have 128 questions. NLL is mean target negative log probability in nats over the full vocabulary.

| Condition | Hits | Both | Flip | Distinct | Shared | 2 gates | 3 gates | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native small | 68 | 0 | 8 | 31 | 37 | 30 | 38 | 1.693 |
| Operations | 107 | 34 | 106 | 63 | 44 | 67 | 40 | 1.673 |
| Cleanup | 72 | 0 | 10 | 37 | 35 | 27 | 45 | 1.742 |
| Cleanup + operations | 98 | 25 | 108 | 51 | 47 | 61 | 37 | 1.644 |
| Retrieval | 69 | 0 | 2 | 33 | 36 | 32 | 37 | 1.788 |
| Retrieval + operations | 128 | 39 | 92 | 70 | 58 | 78 | 50 | 1.695 |
| Retrieval + cleanup | 61 | 0 | 0 | 32 | 29 | 27 | 34 | 1.867 |
| All three | 134 | 45 | 92 | 73 | 61 | 83 | 51 | 1.681 |
| Native larger | 55 | 0 | 1 | 30 | 25 | 25 | 30 | 1.820 |
| Self-harvested rules | 57 | 5 | 88 | 31 | 26 | 30 | 27 | 2.713 |
| Plain donor table | 150 | 54 | 97 | 83 | 67 | 84 | 66 | 1.621 |
| Reverse operations | 38 | 4 | 92 | 19 | 19 | 15 | 23 | 3.036 |
| Next person's record | 53 | 8 | 93 | 17 | 36 | 19 | 34 | 2.522 |
| Identity operator | 59 | 0 | 0 | 32 | 27 | 25 | 34 | 2.728 |
| Explicit rule control | 256 | 128 | 128 | 128 | 128 | 128 | 128 | 0.298 |

The full system improved over the native small reader from 26.56% to 52.34%. The larger sibling scored 21.48%. Reversing the transferred actions gave 14.84%. Translating the moves harvested from the smaller model itself yielded 22.27%. Performance still fell sharply on longer journeys. The full system's gain in average log probability was small despite the increase in correct choices. It fixed 96 native mistakes and lost 30 native successes.

**How to read the controls.** The first eight rows are the factorial arms. The larger reference has no external help. The remaining rows modify the full combination. Self substitutes smaller-model calibration. The plain donor table uses a maximum-weight assignment on the mean donor logits. Reverse reverses action order only. Decoy rotates the selected records among people, sometimes keeping the same starting color. Identity uses the starting evidence without a move. Explicit gives the external calculation the exact printed transitions. An independent deterministic parser and rule lookup would solve the task directly. Success here cannot establish new reasoning ability in the reader.

### What earned credit

**PRELIMINARY / EXPLORATORY.** Treating the world as the unit, the full system is compared against each alternative. Fixes / losses count changes at the question level. Wins / ties / defeats compare the net number of correct responses within each world. Two-sided exact sign tests exclude ties, with Holm adjustment over all nine comparisons.

| Full versus | Fixes / losses | Worlds won / tied / lost | Net | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|
| Native small | 96 / 30 | 23 / 5 / 4 | 66 | 0.0003107 | 0.002175 |
| Cleanup + operations | 55 / 19 | 19 / 7 / 6 | 36 | 0.01463 | 0.0439 |
| Retrieval + operations | 11 / 5 | 7 / 21 / 4 | 6 | 0.5488 | 1 |
| Retrieval + cleanup | 103 / 30 | 23 / 6 / 3 | 73 | 0.00008798 | 0.0007918 |
| Next person's record | 119 / 38 | 22 / 5 / 5 | 81 | 0.001514 | 0.006055 |
| Native larger | 107 / 28 | 23 / 5 / 4 | 79 | 0.0003107 | 0.002175 |
| Reverse operations | 116 / 20 | 24 / 3 / 5 | 96 | 0.0005461 | 0.002731 |
| Self-harvested rules | 101 / 24 | 24 / 4 / 4 | 77 | 0.00018 | 0.00144 |
| Plain donor table | 32 / 48 | 9 / 11 / 12 | -16 | 0.6636 | 1 |

The prespecified combined-aid criterion passed. Removing the operations or the selected starting record cost answers. The larger donor beat self-harvesting. The cleanup contrast failed, as did the test for a geometric advantage over the plain table. The latter had a 16-answer numerical lead. The test establishes neither the table's superiority nor equivalence. Repeated templates, shared colors, and a narrow family of reversible operations limit the reach of the sign tests.

The descriptive mean effects over the four settings of the other switches were **+19.24 percentage points for transferred operations, +4.59 for retrieval, −0.68 for cleanup**. Retrieval changed native accuracy by only one answer without the other aids. Its largest benefit came when both other switches were on. [World counts and all paired switch differences](evidence/summary.json).

### What the components did

* [Retrieval](memory.py) projected first-layer name keys into 24 dimensions. FoldCore C0 selected and unfolded the requested starting sentence on 128/128 reads, then refolded it. Exported bytes matched before and after reading. The model identified the starting room on 127/128 queries with that record alone, versus 84/128 with all four records. The larger model scored 88/128 with all records. A literal name index would suffice here. This is a selective-read test, with no evidence of an advantage over ordinary indexing or a compression ratio.
* [Cleanup and projection](heads.py) operate only on the four color scores, subtracting a cross-person average when enabled. The correction restores the original contrast norm and uses the minimum-norm change to the final normalized hidden vector. This changes the input to the full vocabulary head. No unique-answer constraint is imposed on people. Some moved together.
* [Operations](operators.py) assume every gate is a permutation. The larger model saw each one-gate mapping in two list orders. Independent color completions scored 115/384 and 126/384. Enforcing bijections gave 260 and 263. Combining the real-valued scores before assignment gave 309/384 versus 204/384 for the smaller model. The soft geometric method harvested the two separately assigned views with ZeroNN GIT and retained both in 24/32 worlds. These are two views of one donor. The learned actions were stored as proper rotations in a FoldCore vault and composed chronologically. The recipient moves **its own continuous starting evidence** through this bank and reads the result with its own output head.
* [Independent score reconstruction](reconstruct.py) reapplied the archived page actions one by one, checking 3,072 edited four-color contrasts. The maximum absolute discrepancy was 0.000421 or less, consistent with reconstructing from stored float32 model scores. The full-vocabulary outcome is verified by the model replay.

### Where averaging mattered

**PRELIMINARY / EXPLORATORY · post hoc.** The primary comparison changes two things at once. The GIT route rounds each view to an assignment before combining views. The table averages scores before choosing assignments. To disentangle those changes, a [separate calculation](diagnose.py) used the stored starting scores and the four known words only. No new generation. With each single view as a lookup table the scores were 122 and 103 out of 256. The original GIT and table decisions were exactly recovered. Using the *same* mean-first assignments for a single GIT fit gave 150/256 and matched every one of the 256 table choices. The gap disappeared when the inputs matched. This test cannot isolate the contribution of hard rounding versus gate weights, and averaging two lists from one teacher does not test independent donors. [Restricted choices](evidence/diagnostic.json)

### Local costs

**PRELIMINARY / EXPLORATORY · post hoc.** [Warm CPU sample](warm.py), four books, each with four named people and both routes, eight final answers per book. Timings are single-pass medians with one unmeasured warm-up, no other run of this experiment in parallel and two Torch threads. Native arms share the complete rule-and-fact prefix. The aided reader uses a precomputed operation bank and includes building and reading the starting archive, its extra starting queries and full-vocabulary end decisions. Every mode reproduced all 32 locked token IDs in this sample.

| Reader | Median seconds / book | Peak process RSS, GiB | Evaluated tokens / book |
|---|---:|---:|---:|
| [Native 135M](evidence/warm-small.json) | 0.497 | 1.14 | 441–497 |
| [Aided 135M](evidence/warm-full.json) | 0.670 | 1.14 | 585–641 |
| [Native 360M](evidence/warm-large.json) | 1.061 | 2.40 | 441–497 |

The small reader paid about 35% more warm time for the aid. The sample excludes model loading, offline teacher inference, and fitting the actions. New rulebooks incur those costs. The first [teacher process](evidence/test01-donor.log) processed 16,512 tokens for 32 books in 23.182 seconds including model load. Its optimized replay took 25.781 seconds. The donor vault payload was 6,822 bytes per book. Starting archives totaled 870,738 bytes. No energy measurements, production throughput, or end-to-end advantage at matched total cost can be inferred.

### Verification and limits

**PRELIMINARY / EXPLORATORY.** Both complete inference runs produced byte-identical donor, recipient and larger-reference JSON files totaling 1,642,995 bytes. Five targeted tests passed under normal and optimized Python. All raw scores, controls and calibration assignments are in this branch. No independent referee reviewed this exploratory experiment. The source and protocol were frozen before held-out inference. The scorer was implemented during the runs, and the cost and averaging diagnostics were added after the main comparison.

* Lock `bdc4d849d017c931e4a4039e3b1a2238539f1029`. Git archive SHA-256 `9035444a1b2f7989efc99840eab7a368cbd11cbbc6efa349ed8c618d8ee4b553`.
* [Writer](evidence/donor.json) · [All 135M answers and serialized operators](evidence/small.json) · [Unassisted 360M](evidence/large.json) · [Scorer](score_results.py) · [Reproduction](REPLAY.md).
* [Summary](evidence/summary.json) SHA-256 `a19ce41d8dbc9a2ede679cbd9546dc7888ab361f628897b8642927627fb6e373`. Per-file digests are beside the JSON receipts.
