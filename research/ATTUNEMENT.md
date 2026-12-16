# Can a small transformer inherit an operation?

## Story Emerging from the Data

**HYPOTHESIS · design for a fresh test.** The [historical results and replay](README.md) motivate a precise version of attunement. If two models describe the same objects in different coordinates, do they also make the same change to those objects when reading an instruction? We can measure both agreements separately. The decisive outcome is a better answer from a frozen small recipient on a new composition, after all teachers are gone.

For example, a key is with Alice. Alice gives it to Ben. Ben gives it to Cleo. Ask where the key ends up. Vary the names, paraphrase the verbs, insert a second object and reverse the order of independent and dependent updates. Include forms where the last person mentioned is a distractor. Balance final owners and counterfactual pairs. No answer list, named state IDs, gold boundaries or teacher traces are supplied at test time.

## Two things an alignment would have to preserve

**ALGEBRAIC IDENTITY.** With row coordinates and an orthogonal chart change Q, z maps to z Q. The corresponding representation of the same operation R is Qᵀ R Q because `(z Q)(Qᵀ R Q) = (z R) Q`. A consistent change of basis alone has no effect on answers. In a lower-dimensional projection the identity applies inside the chosen coordinates. Information in dropped directions may be essential.

**PROVEN (Lean 4) under the respective premises.** Three results in Foundation `43dc27a4ed687ed907223b62d27a88b3590e06dd` under `Foundation/Rung0_Substrate/` suggest controls.

* `PlatonicProcrustes.lean:455` gives the optimal orthogonal least-squares fit under the SVD assumptions. Compare with random orthogonal maps and inspect fit on held-out anchors.
* `TraceManifoldTransferAndAnchorGeometry.lean:1644` gives sector-wise dominance on the fit objective and a case where opposite rotations cancel. Compare local and global maps at the same total budget. Select sectors from input prefixes only.
* `HeteroscedasticFisherAndUnsupervisedFiber.lean:2494` bounds recovery from noisy transition moments under its signal and error conditions. Estimate disagreement, singular support and stability on development examples. Correlated donor errors can survive any average.

None of these statements establishes that an update in a transformer is orthogonal, that a particular shared atlas is unique or that accuracy will increase.

## First test the bridge

**HYPOTHESIS.** Start with Qwen2.5-0.5B and a larger sibling because there is already a size ladder and a live intervention result. Use floating-point weights first. Add a second donor family before claiming cross-family gains. Freeze model weights and fit all maps analytically. Keep this static transformer comparison separate from any physical system with evolving couplings.

1. Split by entities and aliases, source templates, documents and compositions **before** assembling the atlas or selecting layers. Reuse operation classes across the composition split. Hold out entire operation classes separately to measure rejection. Create fresh tasks with more states than the proposed rank, including continuous changes and irreversible updates such as overwriting a value. Include a reversible finite-state subset to connect to the old traces.
2. From matched text prefixes, record each model's hidden state before and after an instruction at equivalent text boundaries. Compare native model agreement, a train-only ZeroNN atlas, aligned neural centroids and a random chart of matched rank. Redact direct answer cues. Fit donor and recipient maps independently into each common frame. Use separate calibration examples to measure static alignment, the error of predicting the next state and whether applying two operations in the right order improves that prediction. A small static error can coexist with a large update error.
3. Keep the evidence source explicit. First estimate operations from **hidden-state pairs**. Separately try the previous trace-based extraction only if a train-only anchor map can link those symbols to native states. The old 24-dimensional trace matrices cannot simply be copied into a transformer layer. Match total calibration prompts and generated tokens when comparing donor diversity against additional draws from one donor. Count prefill and compute costs separately.
4. Use prefix-only sector and move recognition at deployment. Evaluate routing errors separately and abstain on unfamiliar moves, weak support or donor disagreement. Gold routing, teacher substitutions or explicit answers are diagnostic upper bounds only. A gain restricted to them would support a different product.

## Minimal intervention

**HYPOTHESIS.** Let U have orthonormal columns spanning the supported recipient directions, μ be the calibration mean, and s a positive calibration scale. In one layer, z(h) = (h − μ) U / s. Include the fitted orthogonal alignment in U. Estimate R for each supported operation in those shared coordinates by pooling admitted donor moments and projecting to the orthogonal group. Compare with the validation-selected single donor, equal pooling, a recipient-only fit and a rank-matched unconstrained linear update. Include a direct symbol solver where meaningful.

```text
z_expected = z(h_before) R[sector,move]
delta      = α s (z_expected − z(h_after)) Uᵀ
h_after'   = h_after + delta
```

Record h_before from the earlier causal prefix. Apply the change once at the end of a recognized instruction, before downstream layers consume that token. Let the model itself carry the intervention forward. Never feed an answer or a true intermediate state. Freeze layer, rank, strength α, support criteria and routing on development data. Set α to zero on abstention. The change lies in the supported subspace. The orthogonal complement at the injection site remains intact. Downstream computations can still change unrelated predictions.

## What would count as success?

**HYPOTHESIS.** The primary comparison crosses a predicted static correction and an ordered update, yielding four paired arms on identical prompts.

| Arm | What is changed |
|---|---|
| Frozen recipient | Nothing |
| Static only | Predict the aligned consensus state from the current recipient state via a calibration-only low-rank fit |
| Operation only | Apply the predicted next-state correction above |
| Both | Apply static correction followed by the operation correction, measuring the residual against the corrected state |

Compare the best single donor chosen on validation, a wrong operation, shuffled order, matched-norm random changes, a text retrieval aid, maximum-weight assignment of states, and a compact direct predictor at equal cost. Check whether an ordinary explicit solver plus a text hint provides the entire benefit. Measure how calibration changes the rate of confidently wrong outputs. Report failures on new continuous and irreversible tasks alongside reversible cases. If the best update is nonorthogonal, narrow the claim accordingly.

**Proposed decision rule, still to be locked before collecting new data.** Use free-response exact match on held-out compositions with prespecified normalization, paired fixes and losses, and confidence intervals clustered by independently generated problem family. Power on a separate pilot. Freeze the primary arm and strongest control on validation. Require positive paired lower bounds against the unchanged model and the strongest matched control, with multiplicity correction. Also require a prespecified noninferiority margin on unrelated tasks and ordinary language loss. Record coverage including abstentions, bytes for maps, atlas and selector, latency, peak memory and all calibration calls.

* Better alignment without better answers retires the proposed intervention.
* A gain only with live teacher access supports external assistance.
* A tie with assignment on finite tasks supports a compact rule engine. An advantage on unseen higher-dimensional compositions would motivate further geometric work.
* A robust gain with no teacher at inference justifies a second run in the [isolated local runtime](../runtime/README.md) on full precision and quantized GGUF. Compare with spending the same total bytes on stronger stock quantization. Keep Fold and context extension fixed until the transfer effect is identified.

The present replay establishes none of these prospective outcomes. It identifies which intervention is worth testing first.

## Subsequent experimental check

The [path and cache experiments](../movement/README.md) found a reason to separate forced choices from unrestricted answers. The same selective read could improve the former while damaging the latter. Require full-vocabulary and free-response tests in every arm, including a strong last-mention control and questions where it fails.
