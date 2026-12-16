# Which distance mattered?

Keeping the original positions worked better even when the chosen sentence was already next to the question. We will change the distances to the sentence, the introduction and the start of the story separately to find out where the difference arose.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Follow-up after inspecting the readout by selected slot. Same stories, same selected pages, same cached content and same frozen model. No new independent evidence. Keep the question at its original positions throughout and make only legal, strictly chronological moves. The first two cases coincide for the final sentence.

1. Keep the chosen sentence at its original positions.
2. Close only the gap between the chosen sentence and the question.
3. Also move the introduction up to the chosen sentence, leaving the start token at its original position.
4. Also move the start token. This is the original packed arm with every position shifted by a common offset. Check equivalence within 0.0002 logit units. A common shift preserves all relative positions.

Report two-color preference, complete cases, changes at each step and breakdown by slot. The decomposition can depend on the order of interventions. These artificial gaps isolate the rotary placement of existing rows. The experiment does not recompute hidden states at new positions.
