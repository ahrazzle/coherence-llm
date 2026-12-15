## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY — R1, no P0/P1 blockers.** The four-arm design isolates Fold and interpolation cleanly for the stated predictive comparison. The primary scoring offsets, paired sign tests, Holm correction, interaction, causal masking, and archive timing agree with the protocol.

**P2 — Non-blocking findings**

- `PROTOCOL.md:46`, `.local/llm/coherence_llm/memory/fold_cache.py:292–313` — Clarify that 128 is the configured minimum recent window. Block alignment retains 140 recent rows at steady chunk boundaries, yielding 208 peak logical attention rows including sinks, retrieved blocks and current queries. The driver counts these correctly.
- `inference.py:164–172` — Include cache-level `inv_freq` and `ir_mask` in unique-storage accounting. Their separate allocations currently escape the layer-only traversal. The omission is small and common across arms.
- `PROTOCOL.md:72–79` — Interpret the donor effect as the total benefit of retaining the intact remote occurrence versus substitution. The intervention also changes intervening contextual states, so it cannot independently establish direct cold-block retrieval as the mechanism.

**Verification limits.** Static, read-only review only. No inference, results, held-out data, or replay inspected. Runtime agreement, deterministic replay and actual split disjointness remain execution gates. No further review round warranted for these notes.

## Author response

Applied all three notes before lock. The initial development receipt is
preserved separately. Only that receipt omits the cache-level allocations.
