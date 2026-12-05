# MLP in the coupling-manifold paradigm — a structural view

**Date**: 2026-04-27
**Status**: working draft, motivated by Phase 0.6 finding that attention-only clr-a9 cannot heal sparse-MLP damage
**Owner**: Michael Sharpe + Claude

---

## 1. Why we need this view

Phase 0.5 measured the raw damage curve from activation-aware sparse MLP substitution. Phase 0.6 ran clr-a9 (attention-only, q_proj + o_proj) recovery on top. Result: **healing rate is 8-21%, decreasing with damage magnitude**. This is materially different from v12 which fully healed +1.83 nats and went *beyond* baseline.

The mechanism diagnosis: clr-a9 was designed for *static weight perturbation* damage (head pruning, channel pruning, MoE expert pruning, ASVD factoring). The Casimir basis projects gradients onto the empirical low-l manifold of **residual-stream activations** at d_model space. When a head is pruned, attention can reroute through surviving heads with weights adjusted via Casimir-projected gradients — the lost information is reconstructable from surviving subspaces.

Sparse-MLP damage is structurally different. It's *per-token information loss in the d_ff path*. Each token sees a different sparsity pattern. Attention adjusting upstream cannot reconstruct what got dynamically gated downstream.

This document attempts to lay out what MLPs *are* in our paradigm so that recovery (and compression) primitives can be designed for them rather than borrowing the attention machinery.

---

## 2. The standard view (what we're starting from)

Gated MLP (SwiGLU / GeGLU / GeLU+gate):

```
gate(x)  : R^d_model -> R^d_ff       # gate_proj
up(x)    : R^d_model -> R^d_ff       # up_proj
h        = SiLU(gate(x)) * up(x)     # hidden, R^d_ff
y        = down(h)                   # down_proj, R^d_model
residual = residual + y
```

In the standard view this is "two parallel projections, gated multiplication, projection back". It introduces nonlinearity (SiLU + multiplication) that attention's linear map lacks. The d_ff dimension is typically 3-8× d_model (e.g. Gemma 4 dense: d_model=2816, d_ff=2112; Llama 3: d_model=4096, d_ff=14336).

In the standard view, "compression" of this means: prune channels (rows/columns), or factor projections (low-rank).

---

## 3. The paradigm view — MLP as a fine-grained soft Mixture of Experts

In the coupling-manifold paradigm, each *channel* in d_ff space is a Lohe-sphere oscillator. Specifically:

- Row `i` of `gate_proj` is a *direction* in input space — a "feature detector" `g_i`. SiLU(g_i · x) is its activation magnitude on input x.
- Row `i` of `up_proj`, `u_i`, is a *paired feature detector* — its inner product `u_i · x` is the up-signal.
- Column `i` of `down_proj`, `d_i`, is the *write direction* — the contribution channel `i` makes to the residual stream when active.

The hidden state `h_i = SiLU(g_i · x) · (u_i · x)` is the activation magnitude of channel `i` on input `x`. The channel writes `h_i · d_i` to the residual stream.

Re-read this structurally: **each channel is a "mini-expert"** with:
- A gate-vote (`g_i · x`) — softly thresholded by SiLU
- A signal-vote (`u_i · x`) — the actual content
- A write direction (`d_i`) — where the content lands in residual

The combined hidden activation gates whether the channel writes (SiLU is 0 for very negative arguments, 1 for very positive). Tokens select which channels participate via the gate path. This **IS soft mixture-of-experts at channel granularity**.

This view is consistent with the empirical receipt: at any given input token, ~82% of channels are negligibly active (Deja Vu, PowerInfer, our own 2026-04-16 measurement). Only ~18% participate. The ENTIRE design of the gated MLP is a soft top-K selection over channel-experts.

Implication: **the gated MLP is already structurally a channel-MoE**, just without explicit routing. The "router" is the softmax-free gate signal.

---

## 4. Three regimes of channel activity

Empirically, channels divide into three populations across tokens:

1. **Statically dead (≈20% on Qwen3-8B)**: `|SiLU(gate)| ≈ 0` for essentially all tokens. These are the BKT-dead channels — pruned losslessly by static channel pruning. v12 already does this at fraction 0.10-0.15.

2. **Statically alive (≈18% on Qwen3-8B)**: high-magnitude activation across most tokens. These are core/backbone channels. Always participating.

3. **Conditionally alive (≈62% on Qwen3-8B)**: alive for *some* tokens, dead for others. This is where activation-aware sparsity gets its leverage. Token-dependent participation.

The 62% conditional band is the structural feature that distinguishes MLP from attention. Attention heads are largely "alive" or "dead" (with multi-tier head pruning catching the latter). MLP channels are *conditionally* alive — they ARE alive, just not for every token.

Static pruning can't capture this. Activation-aware sparsity can. But static recovery (Casimir on residual stream) doesn't see the conditional structure.

---

## 5. Channel clusters — the PLM analog in d_ff space

In attention, head clustering via co-write directions (cluster_heads_per_layer) groups heads that contribute to similar residual subspaces. These are PLM clusters — phase-locked modes in the head population.

The analog for MLP: **channel clusters in d_ff space**, identified by their *co-activation patterns* across tokens. Channels that fire together for the same kinds of inputs form a cluster. Within a cluster, channels are partially redundant — losing one degrades the cluster but the cluster's effect on residual stream is preserved.

This is testable. The capture is straightforward: hook `gate_proj` outputs across calibration tokens, build a [d_ff × d_ff] correlation matrix of activation patterns, cluster. Channels in the same cluster activate together. The cluster count should be << d_ff (consistent with d_total = 9-28% measurement).

If this clustering shows the predicted structure, then:
- Conditionally alive channels organize into clusters
- Each cluster is a coordinated mini-expert
- Top-K selection per token selects which CLUSTERS fire, not just which individual channels
- Compression should compress *at cluster level*, not individual channel level

This is structurally the same insight that drives MoE expert pruning: groups of co-redundant experts can be merged or pruned together.

---

## 6. Why attention-only recovery doesn't fix MLP-gating damage

Three reasons, ordered by depth:

**Surface reason**: clr-a9's recovery_targets default is `[o_proj, q_proj]`. Gradients only flow into attention parameters. MLP weights stay frozen. Whatever the threshold loses, it stays lost.

**Mechanism reason**: even if we extended targets to MLP weights, the Casimir basis is captured at the residual-stream input to attention/MLP. It's a basis on d_model space, not d_ff space. The conditional-channel structure lives in d_ff. Casimir at d_model can't see it.

**Paradigm reason**: clr-a9 operates by adjusting *static linear couplings* (W_O = V_ij gauge transport, W_Q = K_ij coupling read). It assumes the damage is in the static-coupling layer and the dynamics will re-equilibrate. Sparse-MLP damage is in the *dynamic per-token gating*, not the static weights. Re-equilibration of attention's linear couplings doesn't reach the gating nonlinearity.

To recover from sparse-MLP damage, we need:
- A Casimir basis captured on the d_ff hidden state (per-token activation profile)
- Recovery targets that include MLP weights (gate, up, down)
- A multiplicative push that respects channel cluster structure
- Bridge protection across cluster boundaries in d_ff space

This is structurally analogous to current clr-a9 but on a different manifold.

---

## 7. What this predicts for Phase 0.7 (MLP-targeted recovery, current run)

Phase 0.7 extends recovery_targets to include `gate_proj`, `up_proj`, `down_proj`. It still uses d_model Casimir (the existing infrastructure). So:

- Gradients now flow into MLP weights — direct repair of the damage source
- But Casimir projection is still d_model — the "right" subspace isn't captured
- A9' cycling and Fiedler bridge protection still apply at attention-cluster topology

Prediction: Phase 0.7 should heal more than Phase 0.6, because at minimum gradients reach the source of damage. But it likely won't heal fully — the d_model Casimir is the wrong projection for d_ff structure.

If Phase 0.7 heals 50%+ of damage at 40% sparsity (down to <+0.06 nats), the path is open and we can proceed (extension of the existing Casimir to d_ff is a multi-day refinement, but worth it).

If Phase 0.7 still heals only ~20-30%, the d_ff-Casimir extension becomes necessary and possibly insufficient — meaning the full paradigm-correct MLP recovery is multi-week.

If Phase 0.7 heals barely more than Phase 0.6, the conclusion is that activation-aware *static-threshold* sparsity loses fundamental information that no recovery can reconstruct. The path closes (in this form), and the alternative is the *predictor approach*: train a small predictor that selects channels per token. The predictor learns the conditional structure that static threshold can't access.

---

## 8. Compression implications (regardless of recovery outcome)

Whether or not Phase 0.7 unlocks recovery, this paradigm view has compression implications:

1. **Cluster-level MLP factoring**: identify channel clusters via co-activation, factor each cluster as low-rank. Cluster-of-32-channels can be replaced with rank-8 factorization at minimal loss because intra-cluster channels are partially redundant. This is a refinement of `bilinear_mlp.py` (which already does activation-aware joint SVD) — taking it from "joint SVD across all channels" to "per-cluster joint SVD".

2. **Static + conditional compression**: split channels into the three regimes (statically dead, statically alive, conditionally alive). Apply different mechanisms to each:
   - Statically dead: prune outright (current channel pruning)
   - Statically alive: keep dense, possibly apply low-rank factoring within
   - Conditionally alive: cluster-level factoring + activation-aware top-K sparsity

3. **Channel-MoE recasting**: explicitly recast the gated MLP as an MoE with k experts where k = #channel clusters. Train a router. This is a structural rewrite but unlocks the full MoE compression toolkit (expert pruning, channel-in-expert pruning, etc.) on what was previously a dense MLP.

These three compression directions are paradigm-aligned and orthogonal. Combining all three on dense MLP could yield substantial savings beyond what static channel pruning alone reaches.

---

## 9. The d_eff measurement we already have

`measure_mlp_hidden_state_profile.py` (2026-04-25 era) measures the participation ratio / Shannon entropy of MLP hidden state. Receipt: **d_total / d_model = 9-28%** (i.e. MLP hidden state is ~70-90% redundant in the residual-projection sense). This is the input to bilinear MLP factoring.

But d_total here is measured *at residual-stream output*, after down_proj. That measures how much the MLP block CONTRIBUTES to residual — not how much the d_ff hidden state itself spans. The MLP's own internal manifold could be wider than its residual contribution (e.g., the down_proj could be the rate-limiting projection).

A more paradigm-correct measurement:
- Capture the d_ff hidden state directly: `h = SiLU(gate(x)) * up(x)` for x across calibration
- Measure participation ratio of this d_ff vector across tokens (cluster count, intrinsic rank)
- This gives the "d_ff coupling-manifold dimension" — should be substantially less than d_ff (per the 82% sparsity finding)

If this gives e.g., 18% of d_ff (consistent with 82% sparsity), then the cluster-level structure has 18% × d_ff "effective channels". For Gemma 4 dense MLP (d_ff=2112): ~380 effective channels. For Qwen3 (d_ff=14336): ~2580 effective channels.

Compression target: replace the dense d_ff with cluster-level operations on these effective channels, plus activation-aware sparsity over them.

---

## 10. Summary — what this paradigm view buys us

**For recovery**: a clear answer to why Phase 0.6 didn't heal — Casimir basis on d_model can't see d_ff conditional structure. Phase 0.7 will partially fix this by routing gradients to MLP weights but won't fully fix it; the d_ff Casimir extension is the paradigm-correct refinement.

**For compression**: three new orthogonal directions —
- Cluster-level MLP factoring (refinement of bilinear MLP)
- Three-regime channel pruning (static dead / static alive / conditional)
- Channel-MoE recasting (structural rewrite)

**For inference**: validates that activation-aware sparsity (Phase 1 Metal kernel) isn't *deviating* from paradigm — it's the natural inference-time exploitation of the channel-MoE structure that gated MLPs *already are*. The question is whether we can recover quality without aux training (current evidence: barely; predictor approach likely needed).

**For the field**: the gated MLP is structurally a MoE pretending to be a dense feedforward. Treating it as such opens compression and inference techniques developed for MoE architectures.

---

## 11. Open questions for next session

1. Phase 0.7 result (in flight) — does adding MLP targets unlock meaningful recovery?
2. Implement d_ff Casimir capture and re-run recovery
3. Measure channel cluster structure on Qwen3-8B and Gemma 4 dense MLP — does the cluster count match the predicted 18% of d_ff?
4. Test cluster-level MLP factoring as a compression mechanism distinct from bilinear MLP
5. Three-regime channel partitioning: what fraction of channels are static-dead vs static-alive vs conditional on Gemma 4 IT?
