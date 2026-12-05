"""PLM cluster detection, NPD_spec / NPD_rec measurement, I_phase_local.

Implements the three core diagnostics from the NPD theorem stack:

1. **Spectral NPD (NPD_spec)** — `npd_spectral_theorem.md` Def 3.3:
   Tier count of the weighted Laplacian eigenvalues using baseline-relative
   jump ratios. Enhancement E_k = J_k / J_k^(0) must exceed R_enhance=1.5
   AND raw ratio J_k exceed R_crit=1.5 for a tier boundary. This captures
   PERSISTENT plasticity-induced coupling hierarchy.

2. **Recursive NPD (NPD_rec)** — `a9_internal_degree_generation.md` §3.1.4
   (from EXP-103 multi-cluster validation): depth of recursive PLM clustering.
   Counts TRANSIENT operational multi-cluster states even when coupling hasn't
   cemented them into the spectrum yet.

3. **I_phase_local** — `a9_internal_degree_generation.md` §"Metric Correction":
   I_phase_local = Σ_m (|C_m|/N) * PAS(C_m). This is the LT-01 coherence
   metric for multi-cluster states. Global PAS drops to 0.3-0.5 as clusters
   form, but local PAS stays ~0.99 under healthy A9' reorganization.

4. **HC(G) = hierarchical capacity** — `deep_npd_theorem.md` Def 2.3:
   max{k : λ₁(G^(k))/d_max(G^(k)) < c_cross=0.343}. Computable a priori
   from graph topology; predicts the max NPD achievable under plasticity.

References:
- papers/current/lattice_theory/a9_internal_degree_generation.md
- papers/current/lattice_theory/npd_spectral_theorem.md
- papers/current/lattice_theory/npd_growth_rate.md
- papers/current/lattice_theory/deep_npd_theorem.md
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn

# Will be used by the head-level I_phase measurement (Path B)
# Imported lazily inside the function to avoid circular imports.


# ---------------------------------------------------------------------------
# Spectral constants (from the theorem stack)
# ---------------------------------------------------------------------------

C_CROSS = 0.343                 # spectral criterion constant (Prop 6.5' / §7.1)
R_ENHANCE_DEFAULT = 1.5         # baseline-relative enhancement for tier boundary
R_CRIT_DEFAULT = 1.5            # absolute raw jump ratio for tier boundary


# ---------------------------------------------------------------------------
# NPD_spec: baseline-relative spectral tier count
# ---------------------------------------------------------------------------

def compute_npd_spec(
    eigvals: np.ndarray,
    baseline_eigvals: np.ndarray | None = None,
    *,
    r_enhance: float = R_ENHANCE_DEFAULT,
    r_crit: float = R_CRIT_DEFAULT,
    max_tiers: int = 10,
) -> tuple[int, list[int]]:
    """Count spectral tier boundaries via baseline-relative jump ratios.

    Implements Definition 3.3 of `npd_spectral_theorem.md`:
      J_k = λ_{k+1} / λ_k                         (raw jump ratio)
      E_k = J_k / J_k^(0)                         (enhancement over baseline)
      Tier boundary at k iff E_k >= r_enhance AND J_k >= r_crit AND k >= 1

    Returns (npd_spec, tier_boundary_indices). If baseline_eigvals is None,
    uses raw jump ratios only (no enhancement requirement — less selective).

    Args:
        eigvals: current Laplacian eigenvalues, sorted ascending. eigvals[0]≈0.
        baseline_eigvals: pre-damage eigenvalues (same shape). If None, skips
            enhancement check.
        r_enhance: enhancement threshold for tier boundary.
        r_crit: absolute raw jump threshold.
        max_tiers: cap on tier count (safety bound).
    """
    evals = np.asarray(eigvals, dtype=np.float64)
    if evals.size < 2:
        return 0, []

    # Skip the zero eigenvalue (connected component indicator)
    start = 1 if evals[0] < 1e-10 else 0
    positive = evals[start:]
    if positive.size < 2:
        return 0, []

    # Current jump ratios
    jumps = positive[1:] / np.clip(positive[:-1], 1e-12, None)

    # Baseline jumps (if available)
    if baseline_eigvals is not None:
        base = np.asarray(baseline_eigvals, dtype=np.float64)
        base_positive = base[start:] if base.size >= start + 2 else base
        # Trim to same length
        min_len = min(len(base_positive), len(positive))
        base_positive = base_positive[:min_len]
        positive = positive[:min_len]
        if min_len < 2:
            return 0, []
        jumps = positive[1:] / np.clip(positive[:-1], 1e-12, None)
        base_jumps = base_positive[1:] / np.clip(base_positive[:-1], 1e-12, None)
        enhance = jumps / np.clip(base_jumps, 1e-12, None)
    else:
        enhance = None

    boundaries = []
    for k in range(len(jumps)):
        if k < 1:                                   # need at least 2 eigenvalues below
            continue
        if jumps[k] < r_crit:
            continue
        if enhance is not None and enhance[k] < r_enhance:
            continue
        boundaries.append(k + start + 1)            # translate back to full-spectrum index
        if len(boundaries) >= max_tiers:
            break

    return len(boundaries), boundaries


# ---------------------------------------------------------------------------
# Spectral clustering of heads (Ng-Jordan-Weiss)
# ---------------------------------------------------------------------------

def spectral_cluster(
    adj: np.ndarray,
    k: int,
    *,
    normalized: bool = True,
) -> np.ndarray:
    """Ng-Jordan-Weiss spectral clustering on adjacency matrix.

    Returns cluster labels in [0, k) for each of adj.shape[0] nodes.

    Algorithm:
      1. Compute normalized Laplacian L_sym = I - D^(-1/2) A D^(-1/2)
      2. Take k smallest eigenvectors (the "spectral embedding")
      3. Normalize each row to unit length
      4. Run k-means in k-dimensional embedding space

    Args:
        adj: symmetric non-negative adjacency matrix [N, N]
        k: number of clusters
        normalized: use normalized Laplacian (recommended per Ng-Jordan-Weiss)

    Returns:
        labels: np.ndarray of shape (N,) with values in [0, k)
    """
    N = adj.shape[0]
    if k <= 1 or N <= k:
        return np.zeros(N, dtype=np.int64)

    deg = adj.sum(axis=1)
    if normalized:
        # L_sym = I - D^(-1/2) A D^(-1/2)
        d_inv_sqrt = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
        L_sym = np.eye(N) - (adj * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    else:
        L_sym = np.diag(deg) - adj

    # Eigenvectors of k smallest eigenvalues
    try:
        evals, evecs = np.linalg.eigh(L_sym)
    except Exception:
        return np.zeros(N, dtype=np.int64)

    # Take k smallest (sorted ascending by eigh)
    embedding = evecs[:, :k]

    # Normalize rows to unit length (Ng-Jordan-Weiss step)
    row_norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    row_norms = np.clip(row_norms, 1e-12, None)
    embedding = embedding / row_norms

    # k-means in the normalized spectral embedding
    return _kmeans(embedding, k, n_iters=30, seed=0)


def _kmeans(X: np.ndarray, k: int, n_iters: int = 30, seed: int = 0) -> np.ndarray:
    """Simple k-means with k-means++ init. Returns cluster labels."""
    rng = np.random.default_rng(seed)
    N, d = X.shape
    if N < k:
        return np.arange(N) % k

    # k-means++ init
    centroids = np.empty((k, d), dtype=X.dtype)
    first = rng.integers(0, N)
    centroids[0] = X[first]
    closest_sq = np.sum((X - centroids[0]) ** 2, axis=1)
    for i in range(1, k):
        probs = closest_sq / max(closest_sq.sum(), 1e-12)
        idx = int(rng.choice(N, p=probs))
        centroids[i] = X[idx]
        new_sq = np.sum((X - centroids[i]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, new_sq)

    labels = np.zeros(N, dtype=np.int64)
    for _ in range(n_iters):
        # Assign
        d2 = np.sum(X ** 2, axis=1, keepdims=True) \
             + np.sum(centroids ** 2, axis=1) \
             - 2 * X @ centroids.T
        new_labels = d2.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        # Update
        for c in range(k):
            mask = labels == c
            if mask.any():
                centroids[c] = X[mask].mean(axis=0)

    return labels


# ---------------------------------------------------------------------------
# Recursive NPD: iterated coarse-graining (operational multi-cluster count)
# ---------------------------------------------------------------------------

def compute_npd_rec(
    adj: np.ndarray,
    *,
    min_cluster_size: int = 2,
    max_depth: int = 6,
) -> int:
    """Recursive NPD via spectral coarse-graining depth.

    At each level: cluster the graph, check whether clusters are "coarse-grain-able"
    into fewer super-clusters. Stop when single cluster remains OR no further
    reduction possible.

    Uses spectral clustering with k chosen by eigengap heuristic.
    """
    N = adj.shape[0]
    if N < min_cluster_size * 2:
        return 0

    level = 0
    current_adj = adj.copy()
    while level < max_depth:
        N_cur = current_adj.shape[0]
        if N_cur < min_cluster_size * 2:
            break
        k = _eigengap_k(current_adj, max_k=min(N_cur // min_cluster_size, 20))
        if k < 2:
            break
        labels = spectral_cluster(current_adj, k)
        cluster_sizes = [int((labels == c).sum()) for c in range(k)]
        if min(cluster_sizes) < min_cluster_size:
            break
        # Build coarsened adjacency
        coarsened = np.zeros((k, k))
        for i in range(N_cur):
            for j in range(N_cur):
                if i == j:
                    continue
                ci, cj = int(labels[i]), int(labels[j])
                if ci != cj:
                    coarsened[ci, cj] += current_adj[i, j]
        if coarsened.sum() < 1e-10:
            break
        current_adj = coarsened
        level += 1
    return level


def _eigengap_k(adj: np.ndarray, max_k: int = 20) -> int:
    """Choose cluster count via largest eigengap in normalized Laplacian."""
    N = adj.shape[0]
    if N < 3:
        return 1
    deg = adj.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
    L_sym = np.eye(N) - (adj * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    try:
        evals = np.linalg.eigvalsh(L_sym)
    except Exception:
        return 2
    evals = evals[:max_k]
    if len(evals) < 3:
        return 2
    # Eigengaps between consecutive eigenvalues
    gaps = evals[1:] - evals[:-1]
    k_star = int(np.argmax(gaps) + 1)
    return max(2, min(k_star, max_k))


# ---------------------------------------------------------------------------
# I_phase_local via residual-stream clustering
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_iphase_local(
    residual_states: torch.Tensor,
    *,
    k: int | None = None,
    k_max: int = 12,
) -> tuple[float, float, int]:
    """I_phase_local + I_phase_global on residual-stream states.

    I_phase_local = Σ_m (|C_m|/N) * PAS(C_m) per a9_internal_degree_generation §"Metric Correction".
    PAS(C_m) = ||mean(x̂_i for i in C_m)||, the Kuramoto order parameter within cluster m.

    Returns (I_phase_local, I_phase_global, k_detected).

    Args:
        residual_states: [N, d] tensor of residual-stream states (pre/post-LN),
            already normalized or to-be-normalized. Shape [num_samples, d_model].
        k: cluster count. If None, auto-detected via eigengap.
        k_max: max clusters to consider.
    """
    X = residual_states.float()
    if X.dim() == 3:
        X = X.reshape(-1, X.shape[-1])
    N = X.shape[0]

    # Unit-normalize each token state (they're on S^(d-1) post-LN)
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    X_unit = (X / norms).cpu().numpy().astype(np.float64)

    # Global Kuramoto R
    mean_unit = X_unit.mean(axis=0)
    I_phase_global = float(np.linalg.norm(mean_unit))

    if N < 4:
        return I_phase_global, I_phase_global, 1

    # Subsample for cluster detection (keeps cost low)
    if N > 1024:
        idx = np.random.default_rng(0).choice(N, size=1024, replace=False)
        X_sample = X_unit[idx]
    else:
        X_sample = X_unit

    # Determine k if not given: eigengap on cosine-similarity graph
    if k is None:
        sim = np.clip(X_sample @ X_sample.T, -1.0, 1.0)
        sim = np.where(sim > 0, sim, 0.0)            # keep positive similarities
        np.fill_diagonal(sim, 0.0)
        k = _eigengap_k(sim, max_k=min(k_max, X_sample.shape[0] // 4))
    k = max(2, min(k, k_max))

    # k-means on unit sphere
    labels = _kmeans(X_sample, k, n_iters=20, seed=0)

    # Compute per-cluster PAS weighted by size
    total = 0.0
    for c in range(k):
        mask = labels == c
        n_c = int(mask.sum())
        if n_c < 2:
            continue
        cluster_mean = X_sample[mask].mean(axis=0)
        pas_c = float(np.linalg.norm(cluster_mean))
        total += (n_c / X_sample.shape[0]) * pas_c

    I_phase_local = float(total)
    return I_phase_local, I_phase_global, int(k)


# ---------------------------------------------------------------------------
# Head-level I_phase_local — the correct oscillator granularity for transformers
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_head_write_directions(
    model,
    info,
    cal_ids: list[torch.Tensor],
    *,
    n_batches: int = 1,
    max_tokens: int = 512,
    seed: int = 0,
) -> dict[tuple[int, int], torch.Tensor]:
    """Per-head write-direction on calibration data.

    An attention head h at layer l is an oscillator whose instantaneous output
    per token is `v_h(i) ∈ R^{head_dim}`. Its contribution to the residual
    stream is `W_O[l][:, h_slice] @ v_h(i) ∈ R^{d_model}`.

    Mean-normalize the contribution across tokens to get the head's effective
    write direction — a unit vector on S^(d_model-1) that IS the oscillator's
    phase state in the paradigm sense.

    Returns {(layer_idx, head_idx): unit_direction_vec}.
    """
    device = next(model.parameters()).device
    n_heads = info.n_heads
    head_dim = info.head_dim
    head_dirs: dict[tuple[int, int], torch.Tensor] = {}

    was_training = model.training
    model.eval()
    try:
        for l_idx, layer in enumerate(info.layer_list):
            o_proj = info.get_o_proj(layer)
            if o_proj is None:
                continue
            W_O = o_proj.weight.data.detach().float().cpu()
            if W_O.shape[1] != n_heads * head_dim:
                continue

            # Hook o_proj INPUT (= concatenated per-head attention outputs).
            captured: list[torch.Tensor] = []

            def _hook(mod, inp, out, store=captured):
                x = inp[0] if isinstance(inp, tuple) else inp
                store.append(x.detach().float().cpu())

            handle = o_proj.register_forward_hook(_hook)
            try:
                for batch in cal_ids[:n_batches]:
                    model(input_ids=batch.to(device))
            finally:
                handle.remove()

            if not captured:
                continue
            X = torch.cat(captured, dim=0)
            if X.dim() == 3:
                X = X.reshape(-1, X.shape[-1])
            if X.shape[0] > max_tokens:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(
                    (int(seed) + 1009 * l_idx) & ((1 << 63) - 1)
                )
                idx = torch.randperm(
                    X.shape[0],
                    generator=generator,
                )[:max_tokens]
                X = X[idx]

            # Per-head: project through W_O's head slice, get per-token
            # contributions, then mean-unit-normalize across tokens.
            for h in range(n_heads):
                hs, he = h * head_dim, (h + 1) * head_dim
                X_h = X[:, hs:he]
                W_h = W_O[:, hs:he]
                contrib = X_h @ W_h.t()
                mean_vec = contrib.mean(dim=0)
                nrm = mean_vec.norm().clamp(min=1e-6)
                head_dirs[(l_idx, h)] = mean_vec / nrm
    finally:
        model.train(was_training)

    return head_dirs


def measure_head_iphase_local(
    head_dirs: dict[tuple[int, int], torch.Tensor],
    adj: np.ndarray,
    n_layers: int,
    n_heads: int,
    *,
    k: int | None = None,
    k_max: int = 10,
    head_labels: np.ndarray | None = None,
) -> tuple[float, float, int, np.ndarray]:
    """Head-level I_phase_local via Fiedler-based PLM clustering.

    Per a9_internal_degree_generation §"Metric Correction", but applied at
    the HEAD level (not the token level). Heads are the transformer's
    oscillators; their write directions synchronize into PLMs; per-cluster
    PAS over head-direction alignment is the correct LT-01 coherence metric.

    Args:
        head_dirs: {(layer, head): unit vector in R^d_model} from capture_…
        adj: [N, N] adjacency matrix (from coupling_graph.build_coupling_graph)
        n_layers, n_heads: architecture dims
        k: cluster count (auto-detected via eigengap if None)
        head_labels: if provided, reuse existing clustering (amortization)

    Returns:
        (I_phase_local, I_phase_global, k_detected, head_labels)

        I_phase_local = Σ_m (|C_m|/N) × PAS(C_m)
        I_phase_global = ||mean(all unit write directions)||
        k_detected = cluster count used
        head_labels = np.ndarray [N] with cluster labels (for reuse next checkpoint)
    """
    if not head_dirs:
        return 0.5, 0.5, 1, np.zeros(n_layers * n_heads, dtype=np.int64)

    N = n_layers * n_heads

    # Cluster heads if labels not provided
    if head_labels is None:
        if k is None:
            k = _eigengap_k(adj, max_k=k_max)
        k = max(2, min(k, k_max))
        head_labels = spectral_cluster(adj, k)
    else:
        unique = np.unique(head_labels)
        k = len(unique)

    # Assemble per-head unit direction into a tensor [N, d_model]
    dirs_list = []
    idx_to_flat = []
    for (l, h), vec in head_dirs.items():
        flat = l * n_heads + h
        if flat >= N:
            continue
        dirs_list.append(vec)
        idx_to_flat.append(flat)
    if not dirs_list:
        return 0.5, 0.5, 1, head_labels
    D_all = torch.stack(dirs_list)                         # [n_valid, d_model]
    flat_arr = np.asarray(idx_to_flat)

    # Per-cluster PAS
    total_heads = len(flat_arr)
    weighted_pas = 0.0
    for c in range(k):
        mask_global = head_labels == c
        mask_local = np.isin(flat_arr, np.nonzero(mask_global)[0])
        D_c = D_all[mask_local]
        n_c = D_c.shape[0]
        if n_c < 2:
            continue
        mean_c = D_c.mean(dim=0)
        pas_c = float(mean_c.norm().item())
        weighted_pas += (n_c / total_heads) * pas_c

    I_phase_local = float(max(0.0, min(1.0, weighted_pas)))

    # Global (over all heads)
    I_phase_global = float(max(0.0, min(1.0, D_all.mean(dim=0).norm().item())))

    return I_phase_local, I_phase_global, int(k), head_labels


def _spherical_kmeans_numpy(
    X: "np.ndarray",
    k: int,
    *,
    max_iter: int = 50,
    seed: int = 0,
) -> "np.ndarray":
    """Minimal spherical kmeans (cosine similarity) in pure numpy.

    Assumes rows of X are already L2-normalized (unit vectors). Returns
    cluster labels in [0, k). Uses k-means++ initialization and standard
    Lloyd iterations; after each assignment, centroids are renormalized
    to unit norm (spherical kmeans).
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    if n <= k:
        return np.arange(n) % k

    # k-means++ init
    centroids = np.zeros((k, d), dtype=X.dtype)
    centroids[0] = X[rng.integers(n)]
    for c in range(1, k):
        dists = 1.0 - X @ centroids[:c].T    # [n, c]
        min_d = dists.min(axis=1).clip(min=0.0)
        probs = min_d / max(min_d.sum(), 1e-12)
        idx = rng.choice(n, p=probs)
        centroids[c] = X[idx]

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        sims = X @ centroids.T               # [n, k] cosine similarity
        new_labels = sims.argmax(axis=1).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        new_cents = np.zeros_like(centroids)
        for c in range(k):
            mask = labels == c
            if mask.sum() == 0:
                # Re-seed empty cluster with random point
                new_cents[c] = X[rng.integers(n)]
            else:
                new_cents[c] = X[mask].mean(axis=0)
        # Renormalize (spherical kmeans)
        norms = np.linalg.norm(new_cents, axis=1, keepdims=True) + 1e-12
        centroids = new_cents / norms
    return labels


def cluster_heads_per_layer(
    head_dirs: "dict[tuple[int, int], torch.Tensor]",
    n_layers: int,
    n_heads: int,
    *,
    k_per_layer: int = 4,
    seed: int = 0,
) -> "np.ndarray":
    """Per-layer spherical k-means clustering of head write directions.

    Each layer's n_heads heads are clustered INDEPENDENTLY. This differs
    from ``measure_head_iphase_local`` which clusters globally across all
    layers' heads. For cluster-share compression, per-layer is what's
    actually useful: we want to identify inter-head redundancy WITHIN a
    layer, because the factoring operates per-layer.

    With the global approach on Qwen3-8B, same-layer heads naturally
    co-cluster via the coupling graph, so most layers end up with 1 big
    cluster = all 32 heads → cluster-share degenerates to uniform
    low-rank SVD of Q/O. Per-layer clustering exposes genuine within-
    layer sub-PLM structure (2-4 clusters of 8-16 heads each).

    Returns a flat [n_layers * n_heads] array of cluster ids, where
    within-layer ids are in [0, k_per_layer) but GLOBAL ids span
    [0, n_layers * k_per_layer) so different layers have disjoint
    cluster ids (important for downstream code that might group
    cluster_U parameters across layers).

    Uses pure-numpy spherical kmeans (no sklearn dependency).

    Args:
        head_dirs: {(layer, head): unit vector R^d_model}
        n_layers, n_heads: architecture dims
        k_per_layer: target clusters per layer. 4 is balanced for n_heads=32.
        seed: kmeans seed.

    Returns:
        np.ndarray [n_layers * n_heads] with layer-disjoint cluster ids
    """
    N = n_layers * n_heads
    labels = np.zeros(N, dtype=np.int64)

    for l in range(n_layers):
        dirs = []
        heads_present = []
        for h in range(n_heads):
            v = head_dirs.get((l, h))
            if v is None:
                continue
            dirs.append(v)
            heads_present.append(h)
        if len(dirs) < 2:
            for h in heads_present:
                labels[l * n_heads + h] = l * k_per_layer
            continue

        X = torch.stack(dirs).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        X_unit = X / norms
        k = max(2, min(k_per_layer, len(heads_present) // 2))
        try:
            layer_labels = _spherical_kmeans_numpy(X_unit, k, seed=seed + l)
        except Exception:
            layer_labels = np.zeros(len(heads_present), dtype=np.int64)

        for i, h in enumerate(heads_present):
            labels[l * n_heads + h] = l * k_per_layer + int(layer_labels[i])

    return labels


# ---------------------------------------------------------------------------
# HC(G): hierarchical capacity from graph topology
# ---------------------------------------------------------------------------

def compute_hc(
    adj: np.ndarray,
    *,
    c_cross: float = C_CROSS,
    max_depth: int = 6,
    min_cluster_size: int = 2,
    verbose: bool = False,
) -> tuple[int, list[dict]]:
    """Compute hierarchical capacity HC(G) a priori from graph topology.

    Per deep_npd_theorem Def 2.3:
      HC(G) = max{k : λ₁(G^(k))/d_max(G^(k)) < c_cross}

    Iteratively coarsens the graph and checks the spectral criterion at each
    level. Returns (HC, level_stats).
    """
    levels: list[dict] = []
    current = adj.copy()
    hc = 0
    for depth in range(max_depth):
        N = current.shape[0]
        if N < min_cluster_size * 2:
            break
        deg = current.sum(axis=1)
        d_max = float(deg.max()) if deg.size > 0 else 0.0
        try:
            evals = np.linalg.eigvalsh(np.diag(deg) - current)
            lambda_1 = float(evals[1]) if len(evals) > 1 else 0.0
        except Exception:
            break
        ratio = lambda_1 / max(d_max, 1e-12)
        satisfies = ratio < c_cross
        levels.append({
            "depth": depth,
            "N": N,
            "lambda_1": lambda_1,
            "d_max": d_max,
            "ratio": ratio,
            "satisfies_criterion": satisfies,
        })
        if verbose:
            print(f"  [HC] level {depth}: N={N} λ₁={lambda_1:.4f} "
                  f"d_max={d_max:.2f} ratio={ratio:.4f} "
                  f"{'PASS' if satisfies else 'FAIL'}")
        if not satisfies:
            break
        hc = depth + 1
        # Coarsen: spectral clustering + build coarsened adjacency
        k = _eigengap_k(current, max_k=min(N // min_cluster_size, 20))
        if k < 2:
            break
        labels = spectral_cluster(current, k)
        coarsened = np.zeros((k, k))
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                ci, cj = int(labels[i]), int(labels[j])
                if ci != cj:
                    coarsened[ci, cj] += current[i, j]
        if coarsened.sum() < 1e-10:
            break
        current = coarsened

    return hc, levels


# ---------------------------------------------------------------------------
# One-stop diagnostic: full PLM analysis snapshot
# ---------------------------------------------------------------------------

def full_plm_snapshot(
    adj: np.ndarray,
    *,
    baseline_eigvals: np.ndarray | None = None,
) -> dict:
    """Run all PLM diagnostics on a coupling graph adjacency.

    Returns dict with:
        npd_spec : int            (baseline-relative tier count)
        npd_rec  : int            (recursive coarse-graining depth)
        hc       : int            (hierarchical capacity)
        lambda_1, d_max, ratio    (spectral criterion inputs)
        eigvals  : np.ndarray     (full spectrum, for baseline capture)
    """
    N = adj.shape[0]
    deg = adj.sum(axis=1)
    L = np.diag(deg) - adj
    try:
        evals = np.linalg.eigvalsh(L)
        evals = np.clip(evals, 0.0, None)
    except Exception:
        evals = np.zeros(N)

    lambda_1 = float(evals[1]) if len(evals) > 1 else 0.0
    d_max = float(deg.max()) if deg.size > 0 else 0.0
    ratio = lambda_1 / max(d_max, 1e-12)

    npd_spec, _ = compute_npd_spec(evals, baseline_eigvals=baseline_eigvals)
    npd_rec = compute_npd_rec(adj)
    hc, _ = compute_hc(adj)

    return {
        "npd_spec": npd_spec,
        "npd_rec": npd_rec,
        "hc": hc,
        "lambda_1": lambda_1,
        "d_max": d_max,
        "ratio": ratio,
        "eigvals": evals,
    }


# ---------------------------------------------------------------------------
# MLP channel-PLM clustering — channels as oscillators in residual stream
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_channel_plm_per_layer(
    model,
    info,
    *,
    k_clusters: int = 16,
    max_channels_sample: int | None = None,
    seed: int = 0,
) -> "dict[int, np.ndarray]":
    """Cluster MLP hidden channels by W_down column write-direction similarity.

    Channels are the MLP's "oscillators": channel m at layer l writes into
    the residual stream along direction `W_down[:, m] ∈ R^{d_model}`.
    Channels whose write directions align form a Phase-Locked Mode analog
    in MLP-channel space — they contribute to the same residual-stream
    direction, and their (gate, up, down) triples can share basis.

    Per-layer kmeans on L2-normalized W_down columns. Returns
    {layer_idx: channel_labels[d_ff]}.

    Args:
        model, info: HF model + ModelInfo
        k_clusters: target cluster count per layer (default 16 — balanced
            for d_ff~12288 with cluster size ~750, at/above the per-cluster
            savings threshold for Qwen3-8B-class models).
        max_channels_sample: if set, cluster only first N channels per
            layer (for speed / memory on very wide MLPs). None = all.
        seed: kmeans seed.

    Returns:
        {layer_idx: np.ndarray[d_ff] with values in [0, k_clusters)}
    """
    labels_per_layer: dict[int, np.ndarray] = {}

    for l_idx, layer in enumerate(info.layer_list):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        down = getattr(mlp, "down_proj", None)
        if down is None:
            continue
        # down_proj.weight shape: [d_model, d_ff]. Columns = per-channel
        # write directions into residual stream.
        W = down.weight.data
        if W.dim() != 2:
            continue
        d_model, d_ff = W.shape
        W_f = W.detach().to(torch.float32).cpu().numpy()

        # Unit-normalize each channel's column
        norms = np.linalg.norm(W_f, axis=0, keepdims=True) + 1e-9
        channel_dirs = (W_f / norms).T   # [d_ff, d_model]

        if max_channels_sample is not None and d_ff > max_channels_sample:
            channel_dirs = channel_dirs[:max_channels_sample]

        k = max(2, min(k_clusters, channel_dirs.shape[0] // 8))
        chan_labels = _spherical_kmeans_numpy(
            channel_dirs.astype(np.float32), k, seed=seed + l_idx,
        )

        labels_per_layer[l_idx] = chan_labels

    return labels_per_layer
