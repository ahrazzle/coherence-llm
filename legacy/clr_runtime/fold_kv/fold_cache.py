"""Runtime hierarchical-fold KV cache (the constant-speed-over-context prototype).

Design (follows ROUTING_GEOMETRY_DESIGN_2026-07-07.md monoid-fold theory):

- Recent tokens are kept EXACT in a sliding window (``exact_window``).
- Older tokens are folded into octave-aged summary BINS. Each bin stores the
  MONOID moment sums of its (content-frame) keys / values:
      mass      : token count            (int, additive)
      sum_k     : Σ k_content            [n_kv, head_dim]  (additive)
      sum_v     : Σ v                    [n_kv, head_dim]  (additive)
      sum_pos   : Σ position             (float, additive)
  Merging two bins is elementwise ADDITION of these moments — O(1), no refit.
  The mean key / value / representative position are derived as sum/mass.

- The aging policy is a BINARY-COUNTER (log-structured-merge): each evicted
  token is pushed as a level-0 bin; while the two youngest bins share a level
  they merge into the next level. After M evictions the number of bins equals
  popcount(M) <= floor(log2 M) + 1, so total stored entries stay
      exact_window + O(log T).

- At read time, summary bins contribute via their MEAN key with the
  softmax-mass-preserving LOG-MASS correction (logit += log(mass)), exactly the
  offline geometric_kv trick (clr_optimize/geometric_kv.py). Exact rows attend
  normally and are BIT-EXACT to full attention; summary bins are APPROXIMATE.

This module is model-agnostic at its core (`FoldingLayerCache`); the Qwen3
decode wiring lives in `qwen_fold.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
import struct

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin for arbitrary (possibly fractional) positions.

    positions: [N] float. inv_freq: [head_dim//2]. Returns cos,sin each [N, head_dim].
    """
    freqs = positions[:, None].float() * inv_freq[None, :].float()  # [N, d/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [N, d]
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., N, d]; cos/sin: [N, d]. Broadcasts over leading (head) dims."""
    return x * cos + rotate_half(x) * sin


@dataclass
class _Bin:
    level: int
    mass: int
    sum_k: torch.Tensor  # [n_kv, d]
    sum_v: torch.Tensor  # [n_kv, d]
    sum_pos: float
    # --- C3-L second-moment rung (all MONOID: merge = elementwise addition) ---
    sum_k2: torch.Tensor | None = None    # Σ k∘k        [n_kv, d]   (diagonal 2nd moment)
    sum_kv: torch.Tensor | None = None    # Σ k∘v        [n_kv, d]   (diagonal k–v cross moment)
    sum_kkT: torch.Tensor | None = None   # Σ k kᵀ       [n_kv, d, d] (full 2nd moment; c3l-full only)
    # --- instrumentation bookkeeping (additive; spans are contiguous under LSM merge) ---
    pos_lo: float = 0.0                   # min token position covered by this bin
    pos_hi: float = 0.0                   # max token position covered by this bin
    topology_revision: int = 0            # increments on every structural merge

    def merge_(self, other: "_Bin") -> None:
        assert self.level == other.level
        self.mass += other.mass
        self.sum_k += other.sum_k
        self.sum_v += other.sum_v
        self.sum_pos += other.sum_pos
        self.pos_lo = min(self.pos_lo, other.pos_lo)
        self.pos_hi = max(self.pos_hi, other.pos_hi)
        if self.sum_k2 is not None:
            self.sum_k2 += other.sum_k2
            self.sum_kv += other.sum_kv
        if self.sum_kkT is not None:
            self.sum_kkT += other.sum_kkT
        self.level += 1
        self.topology_revision += 1


@dataclass
class _BinSnapshot:
    level: int
    topology_revision: int
    mass: int
    sum_k: torch.Tensor
    sum_v: torch.Tensor
    sum_pos: float
    pos_lo: float
    pos_hi: float
    sum_k2: torch.Tensor | None
    sum_kv: torch.Tensor | None
    sum_kkT: torch.Tensor | None


@dataclass
class _StrictSurgeryJournal:
    bins: list[tuple[_Bin, _BinSnapshot, _BinSnapshot]]
    unf_k: torch.Tensor
    unf_v: torch.Tensor
    unf_pos: torch.Tensor


class FoldingLayerCache:
    """One layer's folding KV cache. Content-frame (pre-RoPE) keys/values.

    Keys/values are stored per-KV-head: shapes [n_kv, *, head_dim].
    """

    def __init__(
        self,
        n_kv: int,
        head_dim: int,
        inv_freq: torch.Tensor,
        exact_window: int = 256,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        rung: str = "floor",
        value_corr: bool = False,
        retain_evicted: bool = False,
        laplace_gate: str = "none",
        gate_mass_thresh: float = 0.01,
        gate_mag_thresh: float = 0.0,
        eviction_observer: (
            Callable[[torch.Tensor, torch.Tensor, float], None] | None
        ) = None,
    ) -> None:
        """rung: 'floor' (0th+1st cumulant, log-mass + mean-key read),
                 'c3l' (adds DIAGONAL 2nd moment + Laplace logit correction),
                 'c3l-gated' (diagonal 2nd moment + QUALITY-GATED Laplace, see below),
                 'c3l-full' (adds FULL covariance 2nd moment).

        laplace_gate (applies to c3l/c3l-gated; 'none' = the original unconditional
        Laplace term). The Laplace term ½s²qᵀΣq is a curvature correction to a bin's
        log-sum-exp; unconditionally it adds a strictly POSITIVE per-bin logit bias
        that COMPOUNDS across every folded layer in a dense model and inflates KL
        where the floor read is already near-exact (measured 2026-07-11,
        FOLD_CROSS_ARCH). The gate makes it fire only where it helps:
          'mass'        — apply only to bins whose PRE-correction softmax share
                          exceeds ``gate_mass_thresh`` (small-contribution bins carry
                          negligible curvature toward the readout; correcting them is
                          pure additive drift). Per (head,bin).
          'center'      — subtract the mass-weighted mean Laplace term across bins,
                          so it RE-RANKS bins rather than adding a shared positive
                          offset (kills the compounding drift, keeps the useful part).
          'mass+center' — mass-gate then center over the surviving bins.
          'mag'         — apply only where the term exceeds ``gate_mag_thresh``.
        'c3l-gated' rung defaults the gate to 'mass' (gate_mass_thresh=0.01) if left
        'none' — selected by the gate sweep in FOLD_C3L_GATED_2026-07-11.md (it is
        the only setting that repairs every damaged cell while removing the
        near-exact inflation; 'center'/'mass+center' never inflate but also never
        repair the damaged cells, i.e. they are near-no-ops).

        RoPE and the 2nd-order term (the documented choice): moments are stored
        in the CONTENT frame. Under RoPE rotation R(p̄) at the bin's
        representative position, the roped covariance is R Σ Rᵀ, and the exact
        quadratic form is qᵀ R Σ Rᵀ q = (Rᵀq)ᵀ Σ (Rᵀq) — so we UNROPE the query
        at each bin's rep position (exact conjugate rotation, cheap: B=O(log T)
        bins) and evaluate the content-frame quadratic form directly. This is
        EXACT for the rotation; what it ignores is the WITHIN-bin position
        spread (all keys in a bin are rotated at p̄, not their own positions) —
        the same approximation the mean-key read already makes.

        value_corr: first-order Gaussian value correction using the diagonal
        k–v cross moment:  v_eff = v̄ + scale · c_kv ∘ q̃  (q̃ = unroped query).
        """
        assert rung in ("floor", "c3l", "c3l-gated", "c3l-full"), rung
        self.rung = rung
        if rung == "c3l-gated" and laplace_gate == "none":
            laplace_gate = "mass"  # thr 0.01; selected empirically (FOLD_C3L_GATED)
        assert laplace_gate in ("none", "mass", "center", "mass+center", "mag"), laplace_gate
        self.laplace_gate = laplace_gate
        self.gate_mass_thresh = gate_mass_thresh
        self.gate_mag_thresh = gate_mag_thresh
        self.value_corr = value_corr
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.inv_freq = inv_freq
        self.exact_window = exact_window
        self.device = device or inv_freq.device
        self.dtype = dtype
        # Exact sliding window (content frame).
        self.ex_k: torch.Tensor | None = None  # [n_kv, W, d]
        self.ex_v: torch.Tensor | None = None
        self.ex_pos: torch.Tensor | None = None  # [W]
        # Summary bins (oldest -> newest), each covers a contiguous older span.
        self.bins: list[_Bin] = []
        self.total_tokens = 0
        # Optional instrumentation hook: called from attend() with a dict
        # {q_pos, w [n_heads, N] (cpu float), n_exact, ex_pos [n_exact],
        #  bin_spans [(lo,hi)...], bin_mass [...]}. Purely additive; None = off.
        self.record_hook = None
        # ---- retained evicted rows (host-side, for the unfold key index) ----
        # Evicted (k_content, v, pos) rows are ALSO folded into bins as before;
        # retention is an additive host-side copy (f16 CPU), eviction-ordered
        # (== position-ordered), so row index i is the i-th evicted token.
        self.retain_evicted = retain_evicted
        # Optional fixed-memory semantic-bank hook. It is deliberately
        # default-off; when present it observes the exact row only after that
        # row has successfully entered the monoid fold.
        self.eviction_observer = eviction_observer
        self._ret_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._ret_cat: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # ---- unfolded exact rows (re-uploaded from the retained store) ------
        # While a row is unfolded it is SUBTRACTED from its bin's moments
        # (monoid inverse — exact) and served as an exact row at its true
        # position; refolding re-adds the moments (bit-exact round trip).
        self.unf_k: torch.Tensor | None = None    # [n_kv, U, d] device
        self.unf_v: torch.Tensor | None = None
        self.unf_pos: torch.Tensor | None = None  # [U]
        self.unf_last_used: list[float] = []      # q_pos of last use per row
        self._strict_surgery_journal: _StrictSurgeryJournal | None = None
        # A causal decode may append tokens while strict surgery rows are
        # active. Folding those evictions immediately can merge into a
        # journalled bin, making byte-exact restoration impossible without
        # erasing the later contribution. Keep overflow rows exact until the
        # transaction restores its snapshot, then evict them in original
        # order. An explicit barrier gives the Fold-floor control identical
        # answer-window semantics.
        self._eviction_barrier_depth = 0
        self.unfold_cap = 64
        self.unfold_ttl = 32
        self.unfold_use_thresh = 0.02  # attn mass marking an unfolded row "used"

    # ---- monoid fold ------------------------------------------------------
    def _push_bin(self, mass: int, sum_k: torch.Tensor, sum_v: torch.Tensor, sum_pos: float,
                  sum_k2: torch.Tensor | None = None, sum_kv: torch.Tensor | None = None,
                  sum_kkT: torch.Tensor | None = None) -> None:
        b = _Bin(level=0, mass=mass, sum_k=sum_k, sum_v=sum_v, sum_pos=sum_pos,
                 sum_k2=sum_k2, sum_kv=sum_kv, sum_kkT=sum_kkT,
                 pos_lo=sum_pos / max(mass, 1), pos_hi=sum_pos / max(mass, 1))
        self.bins.append(b)
        # binary-counter merge on the youngest end
        while len(self.bins) >= 2 and self.bins[-1].level == self.bins[-2].level:
            younger = self.bins.pop()
            older = self.bins[-1]
            older.merge_(younger)

    def _evict_oldest_exact(self) -> None:
        """Move the single oldest exact token into a level-0 bin."""
        k0 = self.ex_k[:, 0, :].clone()  # [n_kv, d]
        v0 = self.ex_v[:, 0, :].clone()
        p0 = float(self.ex_pos[0].item())
        self.ex_k = self.ex_k[:, 1:, :]
        self.ex_v = self.ex_v[:, 1:, :]
        self.ex_pos = self.ex_pos[1:]
        sum_k2 = sum_kv = sum_kkT = None
        if self.rung != "floor":
            sum_k2 = k0 * k0
            sum_kv = k0 * v0
            if self.rung == "c3l-full":
                sum_kkT = torch.einsum("hd,he->hde", k0, k0)
        self._push_bin(mass=1, sum_k=k0, sum_v=v0, sum_pos=p0,
                       sum_k2=sum_k2, sum_kv=sum_kv, sum_kkT=sum_kkT)
        if self.eviction_observer is not None:
            # Do not alias the live bin tensors: later binary-counter merges
            # mutate those in place.
            self.eviction_observer(k0.clone(), v0.clone(), p0)

    def _drain_exact_overflow(self) -> None:
        if self.ex_k is None:
            return
        n_over = int(self.ex_k.shape[1] - self.exact_window)
        if n_over <= 0:
            return
        if self.retain_evicted:
            # One bulk host-side copy, preserving the same oldest-first order
            # as ordinary append-time eviction.
            self._ret_chunks.append((
                self.ex_k[:, :n_over, :].detach().contiguous().to("cpu").to(torch.float16),
                self.ex_v[:, :n_over, :].detach().contiguous().to("cpu").to(torch.float16),
                self.ex_pos[:n_over].detach().contiguous().to("cpu").to(torch.float32),
            ))
            self._ret_cat = None
        while self.ex_k.shape[1] > self.exact_window:
            self._evict_oldest_exact()

    def begin_eviction_barrier(self) -> None:
        """Defer exact-window overflow for a matched causal control window."""
        if self._strict_surgery_journal is not None:
            raise RuntimeError(
                "cannot open an explicit eviction barrier during strict surgery"
            )
        self._eviction_barrier_depth += 1

    def end_eviction_barrier(self) -> None:
        """Close one explicit barrier and replay deferred evictions in order."""
        if self._eviction_barrier_depth <= 0:
            raise RuntimeError("eviction barrier underflow")
        self._eviction_barrier_depth -= 1
        if self._eviction_barrier_depth == 0:
            self.flush_deferred_evictions()

    def flush_deferred_evictions(self) -> None:
        """Replay overflow only after strict restoration and all barriers."""
        if self._strict_surgery_journal is not None:
            raise RuntimeError(
                "cannot flush exact overflow while strict surgery is active"
            )
        if self._eviction_barrier_depth:
            raise RuntimeError(
                "cannot flush exact overflow while an eviction barrier is active"
            )
        self._drain_exact_overflow()

    def append(self, k_content: torch.Tensor, v: torch.Tensor, positions: torch.Tensor) -> None:
        """Append new tokens (prefill batch OR single decode token).

        k_content, v: [n_kv, m, d]. positions: [m].
        """
        k_content = k_content.to(self.dtype)
        v = v.to(self.dtype)
        positions = positions.to(self.dtype)
        if self.ex_k is None:
            self.ex_k = k_content
            self.ex_v = v
            self.ex_pos = positions
        else:
            self.ex_k = torch.cat([self.ex_k, k_content], dim=1)
            self.ex_v = torch.cat([self.ex_v, v], dim=1)
            self.ex_pos = torch.cat([self.ex_pos, positions], dim=0)
        self.total_tokens += int(positions.numel())
        if self._strict_surgery_journal is None and not self._eviction_barrier_depth:
            self._drain_exact_overflow()

    # ---- retained store / unfold ------------------------------------------
    @property
    def n_retained(self) -> int:
        return sum(c[2].shape[0] for c in self._ret_chunks)

    def retained_rows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """(k_content [n_kv,M,d] f16 cpu, v [n_kv,M,d] f16 cpu, pos [M] f32 cpu),
        eviction-ordered (== position-ordered). None if nothing retained."""
        if not self._ret_chunks:
            return None
        if self._ret_cat is None or self._ret_cat[2].shape[0] != self.n_retained:
            self._ret_cat = (
                torch.cat([c[0] for c in self._ret_chunks], dim=1),
                torch.cat([c[1] for c in self._ret_chunks], dim=1),
                torch.cat([c[2] for c in self._ret_chunks], dim=0),
            )
        return self._ret_cat

    def retained_bytes(self) -> int:
        return sum(c[0].numel() * 2 + c[1].numel() * 2 + c[2].numel() * 4
                   for c in self._ret_chunks)

    def _bin_containing(self, pos: float, *, sign: float) -> _Bin | None:
        """Find the static-span home for one surgery row.

        ``pos_lo``/``pos_hi`` describe the immutable span created by the fold;
        moment subtraction must not erase that routing information.  Removing
        a row requires positive live mass.  Re-adding a row deliberately also
        accepts a zero-mass bin, which is how a fully unfolded bin receives its
        first row during refold.
        """
        if sign not in (-1.0, 1.0):
            raise ValueError(f"row-surgery sign must be -1 or +1, got {sign}")
        for b in self.bins:
            in_static_span = b.pos_lo - 0.25 <= pos <= b.pos_hi + 0.25
            has_required_mass = sign > 0.0 or b.mass > 0
            if in_static_span and has_required_mass:
                return b
        return None

    @staticmethod
    def _apply_row_surgery(
        b: _Bin,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: float,
        sign: float,
    ) -> None:
        b.mass += int(sign)
        b.sum_k += sign * k
        b.sum_v += sign * v
        b.sum_pos += sign * pos
        if b.sum_k2 is not None:
            b.sum_k2 += sign * (k * k)
            b.sum_kv += sign * (k * v)
        if b.sum_kkT is not None:
            b.sum_kkT += sign * torch.einsum("hd,he->hde", k, k)

    @staticmethod
    def _capture_bin_snapshot(b: _Bin) -> _BinSnapshot:
        return _BinSnapshot(
            level=b.level,
            topology_revision=b.topology_revision,
            mass=b.mass,
            sum_k=b.sum_k.clone(),
            sum_v=b.sum_v.clone(),
            sum_pos=b.sum_pos,
            pos_lo=b.pos_lo,
            pos_hi=b.pos_hi,
            sum_k2=None if b.sum_k2 is None else b.sum_k2.clone(),
            sum_kv=None if b.sum_kv is None else b.sum_kv.clone(),
            sum_kkT=None if b.sum_kkT is None else b.sum_kkT.clone(),
        )

    @staticmethod
    def _hash_tensor(
        hasher: "hashlib._Hash",
        tensor: torch.Tensor | None,
    ) -> None:
        """Hash one tensor without numeric conversion.

        The dtype and shape are part of the receipt.  Viewing the contiguous
        CPU tensor as bytes also works for dtypes (notably bfloat16) that
        NumPy cannot represent directly.
        """
        if tensor is None:
            hasher.update(b"\x00")
            return
        hasher.update(b"\x01")
        value = tensor.detach().contiguous().to("cpu")
        dtype = str(value.dtype).encode("ascii")
        hasher.update(struct.pack("<I", len(dtype)))
        hasher.update(dtype)
        hasher.update(struct.pack("<I", value.ndim))
        for extent in value.shape:
            hasher.update(struct.pack("<q", int(extent)))
        raw = value.view(torch.uint8).numpy().tobytes(order="C")
        hasher.update(struct.pack("<Q", len(raw)))
        hasher.update(raw)

    @classmethod
    def _hash_bin(
        cls,
        hasher: "hashlib._Hash",
        b: _Bin,
    ) -> None:
        hasher.update(struct.pack("<q", int(b.level)))
        hasher.update(struct.pack("<q", int(b.topology_revision)))
        hasher.update(struct.pack("<q", int(b.mass)))
        hasher.update(struct.pack("<d", float(b.sum_pos)))
        hasher.update(struct.pack("<d", float(b.pos_lo)))
        hasher.update(struct.pack("<d", float(b.pos_hi)))
        cls._hash_tensor(hasher, b.sum_k)
        cls._hash_tensor(hasher, b.sum_v)
        cls._hash_tensor(hasher, b.sum_k2)
        cls._hash_tensor(hasher, b.sum_kv)
        cls._hash_tensor(hasher, b.sum_kkT)

    @classmethod
    def _hash_bin_snapshot(
        cls,
        hasher: "hashlib._Hash",
        snapshot: _BinSnapshot,
    ) -> None:
        hasher.update(struct.pack("<q", int(snapshot.level)))
        hasher.update(struct.pack("<q", int(snapshot.topology_revision)))
        hasher.update(struct.pack("<q", int(snapshot.mass)))
        hasher.update(struct.pack("<d", float(snapshot.sum_pos)))
        hasher.update(struct.pack("<d", float(snapshot.pos_lo)))
        hasher.update(struct.pack("<d", float(snapshot.pos_hi)))
        cls._hash_tensor(hasher, snapshot.sum_k)
        cls._hash_tensor(hasher, snapshot.sum_v)
        cls._hash_tensor(hasher, snapshot.sum_k2)
        cls._hash_tensor(hasher, snapshot.sum_kv)
        cls._hash_tensor(hasher, snapshot.sum_kkT)

    def folded_state_hash(self) -> str:
        """Exact SHA-256 receipt for all meaningful mutable folded state.

        Hooks and derived read buffers are intentionally excluded.  Retained
        chunks are included when legacy row retention is enabled; the
        materialised ``_ret_cat`` view is not, because it is a cache of those
        same chunks rather than independent state.
        """
        hasher = hashlib.sha256()
        hasher.update(b"folding-layer-cache-state-v1")
        hasher.update(struct.pack("<q", int(self.n_kv)))
        hasher.update(struct.pack("<q", int(self.head_dim)))
        hasher.update(struct.pack("<q", int(self.exact_window)))
        hasher.update(struct.pack("<q", int(self.total_tokens)))
        hasher.update(struct.pack("<q", int(self.unfold_cap)))
        hasher.update(struct.pack("<q", int(self.unfold_ttl)))
        hasher.update(struct.pack("<q", int(self._eviction_barrier_depth)))
        hasher.update(struct.pack("<d", float(self.unfold_use_thresh)))
        hasher.update(b"\x01" if self.value_corr else b"\x00")
        hasher.update(b"\x01" if self.retain_evicted else b"\x00")
        for text in (self.rung, self.laplace_gate):
            encoded = text.encode("utf-8")
            hasher.update(struct.pack("<I", len(encoded)))
            hasher.update(encoded)
        hasher.update(struct.pack("<d", float(self.gate_mass_thresh)))
        hasher.update(struct.pack("<d", float(self.gate_mag_thresh)))
        self._hash_tensor(hasher, self.inv_freq)
        self._hash_tensor(hasher, self.ex_k)
        self._hash_tensor(hasher, self.ex_v)
        self._hash_tensor(hasher, self.ex_pos)
        hasher.update(struct.pack("<Q", len(self.bins)))
        for b in self.bins:
            self._hash_bin(hasher, b)
        self._hash_tensor(hasher, self.unf_k)
        self._hash_tensor(hasher, self.unf_v)
        self._hash_tensor(hasher, self.unf_pos)
        hasher.update(struct.pack("<Q", len(self.unf_last_used)))
        for last_used in self.unf_last_used:
            hasher.update(struct.pack("<d", float(last_used)))
        journal = self._strict_surgery_journal
        if journal is None:
            hasher.update(b"\x00")
        else:
            hasher.update(b"\x01")
            hasher.update(struct.pack("<Q", len(journal.bins)))
            for b, original, active in journal.bins:
                try:
                    bin_index = next(
                        index
                        for index, candidate in enumerate(self.bins)
                        if candidate is b
                    )
                except StopIteration:
                    bin_index = -1
                hasher.update(struct.pack("<q", bin_index))
                self._hash_bin_snapshot(hasher, original)
                self._hash_bin_snapshot(hasher, active)
            self._hash_tensor(hasher, journal.unf_k)
            self._hash_tensor(hasher, journal.unf_v)
            self._hash_tensor(hasher, journal.unf_pos)
        hasher.update(struct.pack("<Q", len(self._ret_chunks)))
        for k, v, positions in self._ret_chunks:
            self._hash_tensor(hasher, k)
            self._hash_tensor(hasher, v)
            self._hash_tensor(hasher, positions)
        return hasher.hexdigest()

    def protected_state_hash(self, positions: torch.Tensor) -> str:
        """Exact append-aware receipt for the state semantic surgery may touch.

        Decode legitimately appends cue/answer rows after an unfold.  A hash
        of the whole cache would therefore compare different logical times.
        This receipt instead covers the complete bins owning ``positions``
        (all moments, mass, static span and topology), the requested absolute
        positions, and the entire unfolded/LRU state.  Appends to unrelated
        bins and normal exact-window progression are outside the receipt;
        any append that mutates a protected bin is already rejected by the
        strict surgery journal before refold.
        """
        if not isinstance(positions, torch.Tensor) or positions.ndim != 1:
            raise ValueError("protected positions must be a rank-one tensor")
        canonical = (
            positions.detach().contiguous().to("cpu").to(torch.float64)
        )
        if not bool(torch.isfinite(canonical).all()):
            raise ValueError("protected positions must be finite")
        rounded = canonical.round()
        if not torch.equal(canonical, rounded):
            raise ValueError("protected positions must be absolute integers")
        integer_positions = rounded.to(torch.int64)
        if integer_positions.unique().numel() != integer_positions.numel():
            raise ValueError("protected positions must be unique")
        integer_positions = integer_positions.sort().values

        protected: list[_Bin] = []
        seen: set[int] = set()
        for position in integer_positions.tolist():
            b = self._bin_containing(float(position), sign=+1.0)
            if b is None:
                raise ValueError(
                    f"no folded bin owns protected position {position}"
                )
            if id(b) not in seen:
                protected.append(b)
                seen.add(id(b))
        protected.sort(
            key=lambda b: (
                float(b.pos_lo),
                float(b.pos_hi),
                int(b.level),
                int(b.topology_revision),
            )
        )

        hasher = hashlib.sha256()
        hasher.update(b"folding-layer-cache-protected-state-v1")
        hasher.update(struct.pack("<q", int(self.n_kv)))
        hasher.update(struct.pack("<q", int(self.head_dim)))
        self._hash_tensor(hasher, integer_positions)
        hasher.update(struct.pack("<Q", len(protected)))
        for b in protected:
            self._hash_bin(hasher, b)
        self._hash_tensor(hasher, self.unf_k)
        self._hash_tensor(hasher, self.unf_v)
        self._hash_tensor(hasher, self.unf_pos)
        hasher.update(struct.pack("<Q", len(self.unf_last_used)))
        for last_used in self.unf_last_used:
            hasher.update(struct.pack("<d", float(last_used)))
        return hasher.hexdigest()

    @staticmethod
    def _optional_tensor_equal(
        left: torch.Tensor | None,
        right: torch.Tensor | None,
    ) -> bool:
        if left is None or right is None:
            return left is None and right is None
        return torch.equal(left, right)

    @classmethod
    def _bin_matches_snapshot(
        cls,
        b: _Bin,
        snapshot: _BinSnapshot,
    ) -> bool:
        return (
            b.level == snapshot.level
            and b.topology_revision == snapshot.topology_revision
            and b.mass == snapshot.mass
            and b.sum_pos.hex() == snapshot.sum_pos.hex()
            and b.pos_lo.hex() == snapshot.pos_lo.hex()
            and b.pos_hi.hex() == snapshot.pos_hi.hex()
            and torch.equal(b.sum_k, snapshot.sum_k)
            and torch.equal(b.sum_v, snapshot.sum_v)
            and cls._optional_tensor_equal(b.sum_k2, snapshot.sum_k2)
            and cls._optional_tensor_equal(b.sum_kv, snapshot.sum_kv)
            and cls._optional_tensor_equal(b.sum_kkT, snapshot.sum_kkT)
        )

    @staticmethod
    def _restore_bin_snapshot(b: _Bin, snapshot: _BinSnapshot) -> None:
        b.level = snapshot.level
        b.topology_revision = snapshot.topology_revision
        b.mass = snapshot.mass
        b.sum_k = snapshot.sum_k.clone()
        b.sum_v = snapshot.sum_v.clone()
        b.sum_pos = snapshot.sum_pos
        b.pos_lo = snapshot.pos_lo
        b.pos_hi = snapshot.pos_hi
        b.sum_k2 = (
            None if snapshot.sum_k2 is None else snapshot.sum_k2.clone()
        )
        b.sum_kv = (
            None if snapshot.sum_kv is None else snapshot.sum_kv.clone()
        )
        b.sum_kkT = (
            None if snapshot.sum_kkT is None else snapshot.sum_kkT.clone()
        )

    def _subtract_row_from_bin(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: float,
        sign: float,
    ) -> bool:
        """Apply one inverse-monoid surgery, returning whether it succeeded."""
        b = self._bin_containing(pos, sign=sign)
        if b is None:
            return False
        self._apply_row_surgery(b, k, v, pos, sign)
        return True

    def _validate_unfold_shapes(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        if not all(isinstance(value, torch.Tensor)
                   for value in (k, v, positions)):
            raise ValueError("unfold k, v, and positions must be tensors")
        if k.dim() != 3 or v.dim() != 3 or positions.dim() != 1:
            raise ValueError(
                "unfold rows require k/v [n_kv,m,d] and positions [m]"
            )
        expected_shape = (self.n_kv, positions.numel(), self.head_dim)
        if tuple(k.shape) != expected_shape or tuple(v.shape) != expected_shape:
            raise ValueError(
                f"unfold row shapes must be {expected_shape}, "
                f"got k={tuple(k.shape)} v={tuple(v.shape)}"
            )

    def _plan_unfold_rows(
        self,
        positions: torch.Tensor,
        *,
        require_unique: bool,
        enforce_cap: bool,
    ) -> tuple[set[int], list[tuple[int, float, _Bin]]]:
        refresh_indices: set[int] = set()
        new_rows: list[tuple[int, float, _Bin]] = []
        requested_positions: list[float] = []
        planned_per_bin: dict[int, int] = {}

        if self.unf_pos is not None:
            n_unfolded = int(self.unf_pos.shape[0])
            if (
                self.unf_k is None
                or self.unf_v is None
                or len(self.unf_last_used) != n_unfolded
            ):
                raise RuntimeError(
                    "unfolded cache state is internally inconsistent"
                )
        else:
            n_unfolded = 0

        for j in range(positions.numel()):
            p = float(positions[j].item())
            if any(abs(existing - p) < 0.25
                   for existing in requested_positions):
                if require_unique:
                    raise ValueError(
                        f"unfold positions must be unique; duplicate near {p}"
                    )
                continue
            requested_positions.append(p)

            if self.unf_pos is not None:
                hit = (self.unf_pos - p).abs() < 0.25
                if bool(hit.any()):
                    refresh_indices.add(int(hit.nonzero()[0]))
                    continue

            b = self._bin_containing(p, sign=-1.0)
            if b is None:
                raise ValueError(
                    f"cannot unfold position {p}: no live folded bin owns it"
                )
            key = id(b)
            planned_per_bin[key] = planned_per_bin.get(key, 0) + 1
            if planned_per_bin[key] > b.mass:
                raise ValueError(
                    f"cannot unfold position {p}: request exceeds live mass "
                    f"in static span [{b.pos_lo}, {b.pos_hi}]"
                )
            new_rows.append((j, p, b))

        if enforce_cap and n_unfolded + len(new_rows) > self.unfold_cap:
            raise ValueError(
                "strict unfold would exceed cap: "
                f"{n_unfolded} active + {len(new_rows)} new "
                f"> {self.unfold_cap}"
            )
        return refresh_indices, new_rows

    def preflight_unfold_rows(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Read-only strict validation for cross-cache unfold transactions."""
        if self._strict_surgery_journal is not None:
            raise RuntimeError(
                "a strict unfold transaction is already active; refold it first"
            )
        if self.unf_pos is not None:
            raise RuntimeError(
                "strict unfold requires an empty unfolded-row set"
            )
        self._validate_unfold_shapes(k, v, positions)
        self._plan_unfold_rows(
            positions,
            require_unique=True,
            enforce_cap=True,
        )

    def unfold_rows(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        q_pos: float,
        *,
        strict: bool = False,
    ) -> int:
        """Re-upload retained exact rows: serve them as exact entries at their true
        positions AND subtract them from their bins' moments (no double count).

        k, v: [n_kv, m, d] (device, cast to cache dtype); positions: [m].
        Returns the number of NEW rows unfolded (already-unfolded rows just
        refresh their LRU stamp).

        Every new position is preflighted before LRU state, bins, or unfolded
        tensors are touched.  A row outside the folded static spans therefore
        rejects the whole request instead of becoming a double-counted exact
        row.
        """
        if self._strict_surgery_journal is not None:
            raise RuntimeError(
                "cannot add unfolded rows while a strict transaction is active"
            )
        if strict:
            self.preflight_unfold_rows(k, v, positions)
        else:
            self._validate_unfold_shapes(k, v, positions)
        k = k.to(self.device, self.dtype)
        v = v.to(self.device, self.dtype)
        positions = positions.to(self.device, self.dtype)
        if positions.numel() == 0:
            return 0

        # Repeat against the converted positions so strict callers are guarded
        # even across device/dtype normalization. Non-strict callers retain
        # legacy duplicate and LRU-replacement behavior, but still fail closed
        # on missing spans before mutation.
        refresh_indices, new_rows = self._plan_unfold_rows(
            positions,
            require_unique=strict,
            enforce_cap=strict,
        )

        original_bins: list[tuple[_Bin, _BinSnapshot]] = []
        if strict:
            seen: set[int] = set()
            for _, _, b in new_rows:
                if id(b) not in seen:
                    original_bins.append(
                        (b, self._capture_bin_snapshot(b))
                    )
                    seen.add(id(b))

        try:
            for i in refresh_indices:
                self.unf_last_used[i] = q_pos

            new = 0
            for j, p, _ in new_rows:
                # Legacy mode keeps its LRU replacement behavior. Strict mode
                # preflighted an empty set and enough capacity, so this branch
                # cannot fire for a journalled transaction.
                if (
                    self.unf_pos is not None
                    and self.unf_pos.shape[0] >= self.unfold_cap
                ):
                    self.refold_indices([
                        min(
                            range(len(self.unf_last_used)),
                            key=lambda i: self.unf_last_used[i],
                        )
                    ])
                kj = k[:, j, :]
                vj = v[:, j, :]
                if not self._subtract_row_from_bin(
                    kj,
                    vj,
                    p,
                    sign=-1.0,
                ):
                    # This cannot occur without concurrent mutation: the
                    # complete request was preflighted and spans never move.
                    raise RuntimeError(
                        f"preflighted unfold surgery failed at position {p}"
                    )
                if self.unf_k is None:
                    self.unf_k = kj[:, None, :].clone()
                    self.unf_v = vj[:, None, :].clone()
                    self.unf_pos = positions[j: j + 1].clone()
                else:
                    self.unf_k = torch.cat(
                        [self.unf_k, kj[:, None, :]],
                        dim=1,
                    )
                    self.unf_v = torch.cat(
                        [self.unf_v, vj[:, None, :]],
                        dim=1,
                    )
                    self.unf_pos = torch.cat(
                        [self.unf_pos, positions[j: j + 1]],
                        dim=0,
                    )
                self.unf_last_used.append(q_pos)
                new += 1
        except Exception:
            if strict:
                for b, snapshot in original_bins:
                    self._restore_bin_snapshot(b, snapshot)
                self.unf_k = self.unf_v = self.unf_pos = None
                self.unf_last_used = []
            raise

        if strict and new:
            self._strict_surgery_journal = _StrictSurgeryJournal(
                bins=[
                    (
                        b,
                        original,
                        self._capture_bin_snapshot(b),
                    )
                    for b, original in original_bins
                ],
                unf_k=self.unf_k.clone(),
                unf_v=self.unf_v.clone(),
                unf_pos=self.unf_pos.clone(),
            )
        return new

    def _plan_refold_indices(
        self,
        idxs: list[int],
    ) -> tuple[list[tuple[int, float, _Bin]], list[int]]:
        if not idxs:
            keep = (
                []
                if self.unf_pos is None
                else list(range(int(self.unf_pos.shape[0])))
            )
            return [], keep
        if self.unf_pos is None:
            raise IndexError("cannot refold indices: no rows are unfolded")

        n_unfolded = int(self.unf_pos.shape[0])
        selected = sorted(set(int(i) for i in idxs))
        if any(i < 0 or i >= n_unfolded for i in selected):
            raise IndexError(
                f"refold index outside [0, {n_unfolded}): {idxs}"
            )
        if (
            self.unf_k is None
            or self.unf_v is None
            or len(self.unf_last_used) != n_unfolded
        ):
            raise RuntimeError("unfolded cache state is internally inconsistent")

        plans: list[tuple[int, float, _Bin]] = []
        for i in selected:
            pos = float(self.unf_pos[i].item())
            b = self._bin_containing(pos, sign=+1.0)
            if b is None:
                raise ValueError(
                    f"cannot refold position {pos}: no static folded span owns it"
                )
            plans.append((i, pos, b))

        selected_set = set(selected)
        keep = [i for i in range(n_unfolded) if i not in selected_set]
        return plans, keep

    def _preflight_strict_journal(self) -> None:
        journal = self._strict_surgery_journal
        if journal is None:
            return
        if (
            self.unf_k is None
            or self.unf_v is None
            or self.unf_pos is None
            or not torch.equal(self.unf_k, journal.unf_k)
            or not torch.equal(self.unf_v, journal.unf_v)
            or not torch.equal(self.unf_pos, journal.unf_pos)
            or len(self.unf_last_used) != journal.unf_pos.shape[0]
        ):
            raise RuntimeError(
                "strict surgery journal no longer matches unfolded rows"
            )
        for b, _, active in journal.bins:
            if not any(candidate is b for candidate in self.bins):
                raise RuntimeError(
                    "strict surgery bin disappeared from the fold topology"
                )
            if not self._bin_matches_snapshot(b, active):
                raise RuntimeError(
                    "strict surgery bin changed while rows were active; "
                    "refold refused to overwrite later contributions"
                )

    def preflight_refold_indices(self, idxs: list[int]) -> None:
        """Read-only validation for a strict selected-row refold."""
        if self._strict_surgery_journal is not None:
            if self.unf_pos is None:
                raise RuntimeError(
                    "strict surgery journal exists without unfolded rows"
                )
            n_unfolded = int(self.unf_pos.shape[0])
            selected = sorted(set(int(i) for i in idxs))
            if any(i < 0 or i >= n_unfolded for i in selected):
                raise IndexError(
                    f"refold index outside [0, {n_unfolded}): {idxs}"
                )
            if selected != list(range(n_unfolded)):
                raise RuntimeError(
                    "partial refold is forbidden while a strict surgery "
                    "journal is active"
                )
            self._preflight_strict_journal()
            return
        self._plan_refold_indices(idxs)

    def preflight_refold_all(self) -> None:
        """Read-only validation for cross-cache refold transactions."""
        if self._strict_surgery_journal is not None:
            self._preflight_strict_journal()
            return
        if self.unf_pos is None:
            return
        self._plan_refold_indices(list(range(self.unf_pos.shape[0])))

    def refold_indices(self, idxs: list[int]) -> int:
        """Strictly refold selected unfolded-row indices.

        All indices and static-span homes are resolved before any bin moment or
        unfolded tensor changes. Invalid or crossed positions fail atomically.
        Returns the number of distinct rows refolded.
        """
        if self._strict_surgery_journal is not None:
            self.preflight_refold_indices(idxs)
            journal = self._strict_surgery_journal
            count = int(self.unf_pos.shape[0])
            for b, original, _ in journal.bins:
                self._restore_bin_snapshot(b, original)
            self.unf_k = self.unf_v = self.unf_pos = None
            self.unf_last_used = []
            self._strict_surgery_journal = None
            return count

        plans, keep = self._plan_refold_indices(idxs)
        if not plans:
            return 0
        for i, pos, b in plans:
            self._apply_row_surgery(
                b,
                self.unf_k[:, i, :],
                self.unf_v[:, i, :],
                pos,
                sign=+1.0,
            )
        if keep:
            ki = torch.tensor(keep, device=self.device, dtype=torch.long)
            self.unf_k = self.unf_k[:, ki, :]
            self.unf_v = self.unf_v[:, ki, :]
            self.unf_pos = self.unf_pos[ki]
            self.unf_last_used = [self.unf_last_used[i] for i in keep]
        else:
            self.unf_k = self.unf_v = self.unf_pos = None
            self.unf_last_used = []
        return len(plans)

    def _refold_indices(self, idxs: list[int]) -> int:
        """Compatibility wrapper for the pre-R3 private helper."""
        return self.refold_indices(idxs)

    def refold_all(self) -> int:
        """Strictly return every unfolded row to its static-span bin."""
        if self.unf_pos is None:
            return 0
        self.preflight_refold_all()
        return self.refold_indices(list(range(self.unf_pos.shape[0])))

    def refold_lru(self, q_pos: float) -> int:
        """Refold unfolded rows unused for > unfold_ttl steps. Returns count."""
        if self.unf_pos is None:
            return 0
        idxs = [i for i, lu in enumerate(self.unf_last_used)
                if q_pos - lu > self.unfold_ttl]
        return self.refold_indices(idxs)

    @property
    def n_unfolded(self) -> int:
        return 0 if self.unf_pos is None else int(self.unf_pos.shape[0])

    # ---- read -------------------------------------------------------------
    @property
    def n_entries(self) -> int:
        w = 0 if self.ex_k is None else self.ex_k.shape[1]
        return w + self.n_unfolded + len(self.bins)

    def read_entries(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (k_content, v, positions, log_mass) over exact rows + bins.

        k_content, v: [n_kv, N, d]; positions: [N]; log_mass: [N] (0 for exact).
        Entry order: [exact window | unfolded rows | live bins]. Bins whose whole
        mass is currently unfolded (mass == 0) are excluded. Sets
        self._active_bins for attend()'s rung corrections.
        """
        parts_k, parts_v, parts_pos, parts_lm = [], [], [], []
        if self.ex_k is not None and self.ex_k.shape[1] > 0:
            parts_k.append(self.ex_k)
            parts_v.append(self.ex_v)
            parts_pos.append(self.ex_pos)
            parts_lm.append(torch.zeros(self.ex_k.shape[1], device=self.device, dtype=self.dtype))
        if self.unf_k is not None:
            parts_k.append(self.unf_k)
            parts_v.append(self.unf_v)
            parts_pos.append(self.unf_pos)
            parts_lm.append(torch.zeros(self.unf_k.shape[1], device=self.device, dtype=self.dtype))
        live = [b for b in self.bins if b.mass > 0]
        self._active_bins = live
        if live:
            mean_k = torch.stack([b.sum_k / b.mass for b in live], dim=1)  # [n_kv, B, d]
            mean_v = torch.stack([b.sum_v / b.mass for b in live], dim=1)
            rep_pos = torch.tensor([b.sum_pos / b.mass for b in live], device=self.device, dtype=self.dtype)
            log_mass = torch.tensor([math.log(b.mass) for b in live], device=self.device, dtype=self.dtype)
            parts_k.append(mean_k)
            parts_v.append(mean_v)
            parts_pos.append(rep_pos)
            parts_lm.append(log_mass)
        k = torch.cat(parts_k, dim=1)
        v = torch.cat(parts_v, dim=1)
        pos = torch.cat(parts_pos, dim=0)
        lm = torch.cat(parts_lm, dim=0)
        return k, v, pos, lm

    def attend(self, q_roped: torch.Tensor, q_pos: float, scaling: float, n_kv_groups: int) -> torch.Tensor:
        """Folded attention for a single decode query.

        q_roped: [n_heads, d] (already RoPE'd at q_pos by the caller).
        Returns attn output [n_heads, d].
        """
        k_content, v, pos, log_mass = self.read_entries()  # [n_kv, N, d], [N]
        cos, sin = rope_cos_sin(pos.to(self.device), self.inv_freq.to(self.device))  # [N, d]
        k_roped = apply_rope(k_content, cos, sin)  # [n_kv, N, d]
        # GQA expand kv -> heads
        if n_kv_groups > 1:
            k_roped = k_roped.repeat_interleave(n_kv_groups, dim=0)  # [n_heads, N, d]
            v = v.repeat_interleave(n_kv_groups, dim=0)
        logits = torch.einsum("hd,hnd->hn", q_roped, k_roped) * scaling  # [n_heads, N]
        logits = logits + log_mass[None, :]

        # ---- C3-L rung: Laplace second-order logit (+ optional value) correction
        bins = getattr(self, "_active_bins", self.bins)
        if self.rung != "floor" and bins:
            B = len(bins)
            n_exact = logits.shape[1] - B  # bins are the LAST B entries
            rep_pos = pos[n_exact:]
            cos_b, sin_b = rope_cos_sin(rep_pos.to(self.device), self.inv_freq.to(self.device))  # [B, d]
            # q̃_b = R(p̄_b)ᵀ q  — unrope the query at each bin's rep position (exact).
            q_t = q_roped[:, None, :] * cos_b[None] + rotate_half(q_roped[:, None, :]) * (-sin_b[None])  # [H,B,d]
            mass = torch.tensor([float(b.mass) for b in bins], device=self.device, dtype=self.dtype)  # [B]
            mean_k = torch.stack([b.sum_k for b in bins], dim=1) / mass[None, :, None]  # [n_kv,B,d]
            if self.rung == "c3l-full":
                m2 = torch.stack([b.sum_kkT for b in bins], dim=1) / mass[None, :, None, None]  # [n_kv,B,d,d]
                sigma = m2 - torch.einsum("kbd,kbe->kbde", mean_k, mean_k)
                sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
                if n_kv_groups > 1:
                    sigma = sigma.repeat_interleave(n_kv_groups, dim=0)  # [H,B,d,d]
                quad = torch.einsum("hbd,hbde,hbe->hb", q_t, sigma, q_t)
            else:
                m2 = torch.stack([b.sum_k2 for b in bins], dim=1) / mass[None, :, None]  # [n_kv,B,d]
                sigma = (m2 - mean_k * mean_k).clamp_min(0.0)
                if n_kv_groups > 1:
                    sigma = sigma.repeat_interleave(n_kv_groups, dim=0)  # [H,B,d]
                quad = (sigma * q_t * q_t).sum(-1)  # [H,B]
            lap = 0.5 * (scaling ** 2) * quad.clamp_min(0.0)  # [H,B]  >= 0
            lap = self._gate_laplace(lap, logits, n_exact, mass)
            logits[:, n_exact:] += lap

            if self.value_corr:
                sum_kv = torch.stack([b.sum_kv for b in bins], dim=1)  # [n_kv,B,d]
                mean_v = torch.stack([b.sum_v for b in bins], dim=1) / mass[None, :, None]
                c_kv = sum_kv / mass[None, :, None] - mean_k * mean_v  # diag Cov(k_j, v_j)
                if n_kv_groups > 1:
                    c_kv = c_kv.repeat_interleave(n_kv_groups, dim=0)  # [H,B,d]
                dv = scaling * c_kv * q_t  # [H,B,d]
                w = torch.softmax(logits, dim=-1)
                out = torch.einsum("hn,hnd->hd", w, v)
                out = out + torch.einsum("hb,hbd->hd", w[:, n_exact:], dv)
                self._mark_unfolded_used(w, q_pos)
                if self.record_hook is not None:
                    self._fire_record(w, q_pos)
                return out

        w = torch.softmax(logits, dim=-1)
        out = torch.einsum("hn,hnd->hd", w, v)
        self._mark_unfolded_used(w, q_pos)
        if self.record_hook is not None:
            self._fire_record(w, q_pos)
        return out

    def _gate_laplace(self, lap: torch.Tensor, logits: torch.Tensor,
                      n_exact: int, mass: torch.Tensor) -> torch.Tensor:
        """Quality-gate the (non-negative) per-bin Laplace term ``lap`` [H,B].

        ``logits`` [H,N] are the PRE-Laplace logits (floor read incl. log-mass);
        the bins are the last B columns. Returns the gated term to add. O(1) per
        bin, no stored state (mass is derived from existing moments).
        """
        gate = self.laplace_gate
        if gate == "none":
            return lap
        if gate == "mag":
            return torch.where(lap > self.gate_mag_thresh, lap, torch.zeros_like(lap))
        do_mass = gate in ("mass", "mass+center")
        do_center = gate in ("center", "mass+center")
        if do_mass:
            # pre-correction softmax share of each bin (per head), from the floor logits
            w0 = torch.softmax(logits, dim=-1)          # [H,N]
            share = w0[:, n_exact:]                      # [H,B]
            keep = (share > self.gate_mass_thresh).to(lap.dtype)  # [H,B]
            lap = lap * keep
        if do_center:
            # subtract the mass-weighted mean across bins so the term RE-RANKS bins
            # instead of adding a shared positive offset that compounds over layers.
            if do_mass:
                # centre only over surviving bins (per head); empty -> no-op
                wm = keep * mass[None, :]                 # [H,B]
                denom = wm.sum(-1, keepdim=True).clamp_min(1e-9)
                mean_lap = (lap * mass[None, :]).sum(-1, keepdim=True) / denom
                lap = (lap - mean_lap) * keep
            else:
                wm = mass[None, :]
                mean_lap = (lap * wm).sum(-1, keepdim=True) / wm.sum(-1, keepdim=True).clamp_min(1e-9)
                lap = lap - mean_lap
        return lap

    def _mark_unfolded_used(self, w: torch.Tensor, q_pos: float) -> None:
        """LRU stamp: an unfolded row is 'used' if any head puts meaningful mass on it."""
        U = self.n_unfolded
        if U == 0:
            return
        n_win = 0 if self.ex_k is None else self.ex_k.shape[1]
        w_unf = w[:, n_win: n_win + U].max(dim=0).values  # [U]
        for i in range(U):
            if float(w_unf[i]) > self.unfold_use_thresh:
                self.unf_last_used[i] = q_pos

    def _fire_record(self, w: torch.Tensor, q_pos: float) -> None:
        """Instrumentation: hand the attention weights + bin bookkeeping to the hook."""
        n_win = 0 if self.ex_k is None else self.ex_k.shape[1]
        n_exact = n_win + self.n_unfolded  # unfolded rows count as exact entries
        ex_pos_parts = [] if self.ex_pos is None else [self.ex_pos]
        if self.unf_pos is not None:
            ex_pos_parts.append(self.unf_pos)
        bins = getattr(self, "_active_bins", self.bins)
        self.record_hook({
            "q_pos": q_pos,
            "w": w.detach().float().cpu(),
            "n_exact": n_exact,
            "ex_pos": (torch.cat(ex_pos_parts).detach().float().cpu()
                       if ex_pos_parts else None),
            "bin_spans": [(b.pos_lo, b.pos_hi) for b in bins],
            "bin_mass": [b.mass for b in bins],
        })
