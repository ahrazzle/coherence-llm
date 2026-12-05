"""Fixed-capacity native semantic bank and transactional unfold controller.

This module implements the model-independent mechanics frozen in
``FOLD_NATIVE_SEMANTIC_UNFOLD_R3_PREREG_2026-07-30.md``.  It deliberately
contains no Gemma adapter and never retains an unbounded row history.

The fixed law is:

* 64 live cell slots;
* two payload slots per cell;
* 32 aligned K/V rows per payload and owner layer;
* exactly 2,016 cell-pair comparisons for every append after warm-up;
* exactly 128 allocated payload-slot visits per query;
* at most eight returned payloads / 256 unique rows per owner.

Payload construction and every tie are label-blind.  Stable SHA-256 keys cover
the absolute positions and canonical float32 K/V tensor bytes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import struct
from typing import Literal, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F


OWNER_LAYERS = (4, 9, 14)
WINDOW_ROWS = 32
CELL_SLOTS = 64
PAYLOAD_SLOTS_PER_CELL = 2
ALLOCATED_PAYLOAD_SLOTS = CELL_SLOTS * PAYLOAD_SLOTS_PER_CELL
MERGE_PAIR_COMPARISONS = CELL_SLOTS * (CELL_SLOTS - 1) // 2
QUERY_TAIL_ROWS = 8
TOP_K = 8
UNFOLD_ROW_CAP = WINDOW_ROWS * TOP_K

ScoreMode = Literal["native-raw", "native-query-contrast"]


def _require_owner_layers(owner_layers: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(layer) for layer in owner_layers)
    if result != OWNER_LAYERS:
        raise ValueError(
            f"R3 owner layers are frozen at {OWNER_LAYERS}, got {result}"
        )
    return result


def _unit(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """L2-normalise without producing NaNs for a zero vector."""

    return F.normalize(x, p=2.0, dim=dim, eps=1e-12)


def _cpu_float32(x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(x)!r}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("semantic K/V/query tensors must be finite")
    return x.detach().contiguous().to("cpu", torch.float32).clone()


def _canonical_positions(x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"expected positions tensor, got {type(x)!r}")
    if x.ndim != 1:
        raise ValueError(f"positions must be rank one, got {tuple(x.shape)}")
    # MPS cannot materialise float64.  Make the device hop first, then widen
    # on CPU; a fused ``to("cpu", float64)`` is dispatched through MPS and
    # fails before the transfer.
    xf = x.detach().contiguous().to("cpu").to(torch.float64)
    if not bool(torch.isfinite(xf).all()):
        raise ValueError("positions must be finite")
    rounded = xf.round()
    if not torch.equal(xf, rounded):
        raise ValueError("semantic payload positions must be absolute integers")
    return rounded.to(torch.int64).clone()


def _hash_tensor(hasher: "hashlib._Hash", tensor: torch.Tensor) -> None:
    value = tensor.detach().contiguous().to("cpu")
    dtype = str(value.dtype).encode("ascii")
    hasher.update(struct.pack("<I", len(dtype)))
    hasher.update(dtype)
    hasher.update(struct.pack("<I", value.ndim))
    for extent in value.shape:
        hasher.update(struct.pack("<q", int(extent)))
    hasher.update(value.numpy().tobytes(order="C"))


def _digest_parts(tag: bytes, *parts: object) -> str:
    hasher = hashlib.sha256()
    hasher.update(tag)
    for part in parts:
        if isinstance(part, torch.Tensor):
            _hash_tensor(hasher, part)
        elif isinstance(part, bytes):
            hasher.update(struct.pack("<Q", len(part)))
            hasher.update(part)
        elif isinstance(part, str):
            encoded = part.encode("utf-8")
            hasher.update(struct.pack("<Q", len(encoded)))
            hasher.update(encoded)
        elif isinstance(part, int):
            hasher.update(struct.pack("<q", part))
        elif isinstance(part, (tuple, list)):
            hasher.update(struct.pack("<Q", len(part)))
            for item in part:
                encoded = str(item).encode("utf-8")
                hasher.update(struct.pack("<Q", len(encoded)))
                hasher.update(encoded)
        else:
            raise TypeError(f"unsupported stable-digest component: {type(part)!r}")
    return hasher.hexdigest()


@dataclass(frozen=True)
class SemanticPayload:
    """One complete 32-row native K/V window across all owner layers."""

    digest: str
    positions_by_owner: Mapping[int, torch.Tensor]
    keys_by_owner: Mapping[int, torch.Tensor]
    values_by_owner: Mapping[int, torch.Tensor]
    prototypes_by_owner: Mapping[int, torch.Tensor]
    merge_prototype: torch.Tensor

    @classmethod
    def from_owner_rows(
        cls,
        keys_by_owner: Mapping[int, torch.Tensor],
        values_by_owner: Mapping[int, torch.Tensor],
        positions_by_owner: Mapping[int, torch.Tensor],
        *,
        owner_layers: Sequence[int] = OWNER_LAYERS,
    ) -> "SemanticPayload":
        owners = _require_owner_layers(owner_layers)
        required = set(owners)
        for name, values in (
            ("keys", keys_by_owner),
            ("values", values_by_owner),
            ("positions", positions_by_owner),
        ):
            if set(values) != required:
                raise ValueError(
                    f"{name} owners must be exactly {owners}, got {tuple(values)}"
                )

        keys: dict[int, torch.Tensor] = {}
        vals: dict[int, torch.Tensor] = {}
        positions: dict[int, torch.Tensor] = {}
        prototypes: dict[int, torch.Tensor] = {}
        owner_components: list[torch.Tensor] = []
        reference_positions: torch.Tensor | None = None

        for owner in owners:
            k = _cpu_float32(keys_by_owner[owner])
            v = _cpu_float32(values_by_owner[owner])
            pos = _canonical_positions(positions_by_owner[owner])
            if k.ndim != 3:
                raise ValueError(
                    f"owner {owner} K must be [n_kv, rows, d], got {tuple(k.shape)}"
                )
            if v.shape != k.shape:
                raise ValueError(
                    f"owner {owner} K/V shape mismatch: {tuple(k.shape)} != "
                    f"{tuple(v.shape)}"
                )
            if k.shape[1] != WINDOW_ROWS or pos.numel() != WINDOW_ROWS:
                raise ValueError(
                    f"payloads require exactly {WINDOW_ROWS} rows; owner {owner} "
                    f"has K rows={k.shape[1]} positions={pos.numel()}"
                )
            if not torch.equal(
                pos[1:] - pos[:-1],
                torch.ones(WINDOW_ROWS - 1, dtype=torch.int64),
            ):
                raise ValueError("payload positions must be contiguous and increasing")
            if reference_positions is None:
                reference_positions = pos
            elif not torch.equal(pos, reference_positions):
                raise ValueError(
                    f"payload positions are not aligned at owner {owner}"
                )

            kv_prototypes = _unit(k.mean(dim=1), dim=-1)
            owner_component = _unit(kv_prototypes.reshape(-1), dim=0)
            keys[owner] = k
            vals[owner] = v
            positions[owner] = pos
            prototypes[owner] = kv_prototypes
            owner_components.append(owner_component)

        merge_prototype = _unit(torch.cat(owner_components, dim=0), dim=0)
        hasher = hashlib.sha256()
        hasher.update(b"fold-native-semantic-payload-v1")
        for owner in owners:
            hasher.update(struct.pack("<q", owner))
            _hash_tensor(hasher, positions[owner])
            _hash_tensor(hasher, keys[owner])
            _hash_tensor(hasher, vals[owner])

        return cls(
            digest=hasher.hexdigest(),
            positions_by_owner=positions,
            keys_by_owner=keys,
            values_by_owner=vals,
            prototypes_by_owner=prototypes,
            merge_prototype=merge_prototype,
        )

    @property
    def positions(self) -> torch.Tensor:
        return self.positions_by_owner[OWNER_LAYERS[0]]

    @property
    def row_count(self) -> int:
        return WINDOW_ROWS

    @property
    def resident_bytes(self) -> int:
        total = 0
        for owner in OWNER_LAYERS:
            for tensor in (
                self.positions_by_owner[owner],
                self.keys_by_owner[owner],
                self.values_by_owner[owner],
                self.prototypes_by_owner[owner],
            ):
                total += tensor.numel() * tensor.element_size()
        total += (
            self.merge_prototype.numel()
            * self.merge_prototype.element_size()
        )
        return total


@dataclass(frozen=True)
class SemanticCell:
    mass: int
    prototype: torch.Tensor
    payloads: tuple[SemanticPayload, ...]


@dataclass(frozen=True)
class SlotScore:
    """Serializable descriptor and cached score for one allocated slot."""

    cell_slot: int
    payload_slot: int
    payload_digest: str | None
    positions: tuple[int, ...]
    eligible: bool
    owner_scores: tuple[float | None, ...]
    native_raw: float | None
    native_query_contrast: float | None


@dataclass(frozen=True)
class SemanticScoreField:
    """One label-blind, one-pass scan of all 128 allocated slots."""

    bank_signature: str
    owner_layers: tuple[int, ...]
    slots: tuple[SlotScore, ...]
    slot_visits: int


@dataclass(frozen=True)
class SemanticSelection:
    score_mode: str
    score_field: SemanticScoreField
    payloads: tuple[SemanticPayload, ...]
    selected_scores: tuple[float, ...]
    selected_slot_indices: tuple[int, ...]

    @property
    def selected_payload_digests(self) -> tuple[str, ...]:
        return tuple(payload.digest for payload in self.payloads)

    @property
    def selected_positions(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(int(position) for position in payload.positions.tolist())
            for payload in self.payloads
        )

    @property
    def returned_payloads(self) -> int:
        return len(self.payloads)

    @property
    def unique_rows(self) -> int:
        positions = {
            int(position)
            for payload in self.payloads
            for position in payload.positions.tolist()
        }
        return len(positions)


class FlatSemanticKVBank:
    """R2's saturated merge-replace law over native K/V payloads."""

    def __init__(self) -> None:
        self._cells: list[SemanticCell] = []
        self._prototype_shapes: dict[int, tuple[int, int]] | None = None
        # Keep counters scalar.  An append-length trace would itself be O(T)
        # resident state and would violate the fixed-storage claim.
        self.append_count = 0
        self.last_append_comparisons = 0
        self.max_append_comparisons = 0

    @staticmethod
    def _cell_digest(cell: SemanticCell) -> str:
        return _digest_parts(
            b"fold-native-semantic-cell-v1",
            cell.mass,
            cell.prototype,
            tuple(sorted(payload.digest for payload in cell.payloads)),
        )

    @staticmethod
    def _payload_pair_digest(
        left: SemanticPayload,
        right: SemanticPayload,
    ) -> str:
        return _digest_parts(
            b"fold-native-semantic-payload-pair-v1",
            tuple(sorted((left.digest, right.digest))),
        )

    def _closest_pair(self) -> tuple[int, int, int]:
        if len(self._cells) != CELL_SLOTS:
            raise RuntimeError("closest-pair search requires a saturated bank")
        # A cell is immutable for the duration of this exhaustive scan.
        # Compute its stable digest once rather than re-hashing prototype
        # tensor bytes for both endpoints of all 2,016 pairs.
        cell_digests = [
            self._cell_digest(cell) for cell in self._cells
        ]
        best: tuple[float, str, int, int] | None = None
        comparisons = 0
        for left in range(CELL_SLOTS):
            for right in range(left + 1, CELL_SLOTS):
                similarity = float(
                    torch.dot(
                        self._cells[left].prototype,
                        self._cells[right].prototype,
                    )
                )
                tie = _digest_parts(
                    b"fold-native-semantic-cell-pair-v1",
                    tuple(
                        sorted(
                            (
                                cell_digests[left],
                                cell_digests[right],
                            )
                        )
                    ),
                )
                candidate = (-similarity, tie, left, right)
                if best is None or candidate < best:
                    best = candidate
                comparisons += 1
        if best is None or comparisons != MERGE_PAIR_COMPARISONS:
            raise AssertionError(
                f"merge scan visited {comparisons}, expected "
                f"{MERGE_PAIR_COMPARISONS}"
            )
        return best[2], best[3], comparisons

    def _select_diverse_payloads(
        self,
        payloads: Sequence[SemanticPayload],
    ) -> tuple[SemanticPayload, ...]:
        unique = {
            payload.digest: payload
            for payload in payloads
        }
        ordered = [unique[digest] for digest in sorted(unique)]
        if len(ordered) <= PAYLOAD_SLOTS_PER_CELL:
            return tuple(ordered)

        best: tuple[float, str, int, int] | None = None
        for left in range(len(ordered)):
            for right in range(left + 1, len(ordered)):
                similarity = float(
                    torch.dot(
                        ordered[left].merge_prototype,
                        ordered[right].merge_prototype,
                    )
                )
                candidate = (
                    similarity,
                    self._payload_pair_digest(ordered[left], ordered[right]),
                    left,
                    right,
                )
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            raise AssertionError("payload-diversity search had no pair")
        return ordered[best[2]], ordered[best[3]]

    def _merge(
        self,
        left: SemanticCell,
        right: SemanticCell,
    ) -> SemanticCell:
        mass = left.mass + right.mass
        prototype = _unit(
            (
                left.mass * left.prototype
                + right.mass * right.prototype
            )
            / mass,
            dim=0,
        )
        return SemanticCell(
            mass=mass,
            prototype=prototype,
            payloads=self._select_diverse_payloads(
                left.payloads + right.payloads
            ),
        )

    def append(self, payload: SemanticPayload) -> None:
        shapes = {
            owner: tuple(
                int(extent)
                for extent in payload.prototypes_by_owner[owner].shape
            )
            for owner in OWNER_LAYERS
        }
        if any(len(shape) != 2 for shape in shapes.values()):
            raise ValueError("owner prototypes must be [n_kv, d]")
        if self._prototype_shapes is None:
            self._prototype_shapes = shapes
        elif shapes != self._prototype_shapes:
            raise ValueError(
                "semantic bank payload schema changed: "
                f"{shapes} != {self._prototype_shapes}"
            )

        singleton = SemanticCell(
            mass=1,
            prototype=payload.merge_prototype.clone(),
            payloads=(payload,),
        )
        if len(self._cells) < CELL_SLOTS:
            self._cells.append(singleton)
            self.append_count += 1
            self.last_append_comparisons = 0
            return

        left, right, comparisons = self._closest_pair()
        merged = self._merge(self._cells[left], self._cells[right])
        self._cells[left] = merged
        self._cells[right] = singleton
        self.append_count += 1
        self.last_append_comparisons = comparisons
        self.max_append_comparisons = max(
            self.max_append_comparisons,
            comparisons,
        )

    @property
    def cells(self) -> tuple[SemanticCell, ...]:
        return tuple(self._cells)

    @property
    def cell_slots(self) -> tuple[SemanticCell | None, ...]:
        return self.cells + (None,) * (CELL_SLOTS - len(self._cells))

    @property
    def payload_slots(self) -> tuple[SemanticPayload | None, ...]:
        slots: list[SemanticPayload | None] = []
        for cell in self.cell_slots:
            payloads = () if cell is None else cell.payloads
            for payload_slot in range(PAYLOAD_SLOTS_PER_CELL):
                slots.append(
                    payloads[payload_slot]
                    if payload_slot < len(payloads)
                    else None
                )
        if len(slots) != ALLOCATED_PAYLOAD_SLOTS:
            raise AssertionError("semantic payload allocation drifted")
        return tuple(slots)

    @property
    def live_cells(self) -> int:
        return len(self._cells)

    @property
    def live_payloads(self) -> int:
        return sum(len(cell.payloads) for cell in self._cells)

    @property
    def total_mass(self) -> int:
        return sum(cell.mass for cell in self._cells)

    @property
    def allocated_payload_slots(self) -> int:
        return ALLOCATED_PAYLOAD_SLOTS

    @property
    def resident_payload_rows(self) -> int:
        return self.live_payloads * WINDOW_ROWS

    @property
    def resident_bytes(self) -> int:
        return sum(
            payload.resident_bytes
            for payload in self.payload_slots
            if payload is not None
        )

    @property
    def signature(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(b"fold-native-semantic-bank-v1")
        for cell in self.cell_slots:
            if cell is None:
                hasher.update(b"\x00")
            else:
                hasher.update(b"\x01")
                hasher.update(self._cell_digest(cell).encode("ascii"))
        return hasher.hexdigest()

    @staticmethod
    def _validate_query_tail(
        query_tail_by_owner: Mapping[int, torch.Tensor],
        n_kv_groups_by_owner: Mapping[int, int],
    ) -> tuple[
        dict[int, torch.Tensor],
        dict[int, int],
    ]:
        required = set(OWNER_LAYERS)
        if set(query_tail_by_owner) != required:
            raise ValueError(
                f"query owners must be exactly {OWNER_LAYERS}"
            )
        if set(n_kv_groups_by_owner) != required:
            raise ValueError(
                f"GQA owners must be exactly {OWNER_LAYERS}"
            )
        tails: dict[int, torch.Tensor] = {}
        groups: dict[int, int] = {}
        for owner in OWNER_LAYERS:
            tail = _cpu_float32(query_tail_by_owner[owner])
            if tail.ndim != 3 or tail.shape[0] != QUERY_TAIL_ROWS:
                raise ValueError(
                    f"owner {owner} query tail must be "
                    f"[{QUERY_TAIL_ROWS}, H, d], got {tuple(tail.shape)}"
                )
            group_count = int(n_kv_groups_by_owner[owner])
            if group_count <= 0:
                raise ValueError("GQA group count must be positive")
            tails[owner] = _unit(tail, dim=-1)
            groups[owner] = group_count
        return tails, groups

    def scan(
        self,
        query_tail_by_owner: Mapping[int, torch.Tensor],
        n_kv_groups_by_owner: Mapping[int, int],
    ) -> SemanticScoreField:
        """Visit each of the 128 allocated slots once and cache all scores."""

        tails, groups = self._validate_query_tail(
            query_tail_by_owner,
            n_kv_groups_by_owner,
        )
        raw_owner = torch.full(
            (ALLOCATED_PAYLOAD_SLOTS, len(OWNER_LAYERS)),
            float("nan"),
            dtype=torch.float32,
        )
        eligible = torch.zeros(
            ALLOCATED_PAYLOAD_SLOTS,
            dtype=torch.bool,
        )
        slots = self.payload_slots
        prototype_batches = (
            {
                owner: torch.zeros(
                    (ALLOCATED_PAYLOAD_SLOTS,)
                    + self._prototype_shapes[owner],
                    dtype=torch.float32,
                )
                for owner in OWNER_LAYERS
            }
            if self._prototype_shapes is not None
            else None
        )
        visits = 0

        # Load each allocated slot exactly once into the fixed-size score
        # batch.  All query/prototype comparisons below are tensor operations
        # across that batch, not a payload-by-payload search.
        for slot_index, payload in enumerate(slots):
            visits += 1
            if payload is None:
                continue
            eligible[slot_index] = True
            if prototype_batches is None:
                raise AssertionError("live payload has no bank schema")
            for owner in OWNER_LAYERS:
                prototype_batches[owner][slot_index].copy_(
                    payload.prototypes_by_owner[owner]
                )

        if visits != ALLOCATED_PAYLOAD_SLOTS:
            raise AssertionError(
                f"semantic query visited {visits}, expected "
                f"{ALLOCATED_PAYLOAD_SLOTS}"
            )

        if bool(eligible.any()):
            if prototype_batches is None:
                raise AssertionError("eligible slots have no prototype batch")
            for owner_index, owner in enumerate(OWNER_LAYERS):
                prototypes = prototype_batches[owner]
                tail = tails[owner]
                n_kv = int(prototypes.shape[1])
                n_heads = int(tail.shape[1])
                group_count = groups[owner]
                if n_heads != n_kv * group_count:
                    raise ValueError(
                        f"owner {owner} has H={n_heads}, n_kv={n_kv}, "
                        f"groups={group_count}"
                    )
                if tail.shape[2] != prototypes.shape[2]:
                    raise ValueError(
                        f"owner {owner} query/key width mismatch: "
                        f"{tail.shape[2]} != {prototypes.shape[2]}"
                    )
                expanded = prototypes.repeat_interleave(
                    group_count,
                    dim=1,
                )
                cosine = torch.einsum(
                    "thd,shd->sth",
                    tail,
                    expanded,
                )
                raw_owner[:, owner_index] = cosine.amax(dim=(1, 2))
                raw_owner[~eligible, owner_index] = float("nan")

        contrast_owner = torch.full_like(raw_owner, float("nan"))
        if bool(eligible.any()):
            for owner_index in range(len(OWNER_LAYERS)):
                values = raw_owner[eligible, owner_index]
                mean = values.mean()
                std = values.std(unbiased=False)
                contrast_owner[eligible, owner_index] = (
                    values - mean
                ) / std.clamp_min(1e-6)

        records: list[SlotScore] = []
        for slot_index, payload in enumerate(slots):
            cell_slot, payload_slot = divmod(
                slot_index,
                PAYLOAD_SLOTS_PER_CELL,
            )
            if payload is None:
                records.append(
                    SlotScore(
                        cell_slot=cell_slot,
                        payload_slot=payload_slot,
                        payload_digest=None,
                        positions=(),
                        eligible=False,
                        owner_scores=(None,) * len(OWNER_LAYERS),
                        native_raw=None,
                        native_query_contrast=None,
                    )
                )
                continue
            owner_values = tuple(
                float(raw_owner[slot_index, owner_index])
                for owner_index in range(len(OWNER_LAYERS))
            )
            records.append(
                SlotScore(
                    cell_slot=cell_slot,
                    payload_slot=payload_slot,
                    payload_digest=payload.digest,
                    positions=tuple(
                        int(position)
                        for position in payload.positions.tolist()
                    ),
                    eligible=True,
                    owner_scores=owner_values,
                    native_raw=float(
                        raw_owner[slot_index].mean()
                    ),
                    native_query_contrast=float(
                        contrast_owner[slot_index].mean()
                    ),
                )
            )

        return SemanticScoreField(
            bank_signature=self.signature,
            owner_layers=OWNER_LAYERS,
            slots=tuple(records),
            slot_visits=visits,
        )

    @staticmethod
    def _record_score(record: SlotScore, score_mode: ScoreMode) -> float:
        if score_mode == "native-raw":
            value = record.native_raw
        elif score_mode == "native-query-contrast":
            value = record.native_query_contrast
        else:
            raise ValueError(f"unknown native score mode: {score_mode!r}")
        if value is None:
            raise ValueError("empty slot has no score")
        return float(value)

    def select(
        self,
        score_field: SemanticScoreField,
        *,
        score_mode: ScoreMode = "native-query-contrast",
    ) -> SemanticSelection:
        if score_field.bank_signature != self.signature:
            raise ValueError("score field belongs to a different bank layout")
        if len(score_field.slots) != ALLOCATED_PAYLOAD_SLOTS:
            raise ValueError("score field does not contain 128 slots")

        candidates: list[tuple[float, str, int]] = []
        for cell_slot in range(CELL_SLOTS):
            records = score_field.slots[
                cell_slot * PAYLOAD_SLOTS_PER_CELL:
                (cell_slot + 1) * PAYLOAD_SLOTS_PER_CELL
            ]
            eligible = [record for record in records if record.eligible]
            if not eligible:
                continue
            best = min(
                eligible,
                key=lambda record: (
                    -self._record_score(record, score_mode),
                    record.payload_digest or "",
                ),
            )
            slot_index = (
                best.cell_slot * PAYLOAD_SLOTS_PER_CELL
                + best.payload_slot
            )
            candidates.append(
                (
                    self._record_score(best, score_mode),
                    best.payload_digest or "",
                    slot_index,
                )
            )

        candidates.sort(key=lambda item: (-item[0], item[1]))
        payload_slots = self.payload_slots
        selected_payloads: list[SemanticPayload] = []
        selected_scores: list[float] = []
        selected_slots: list[int] = []
        seen: set[str] = set()
        for score, digest, slot_index in candidates:
            if digest in seen:
                continue
            payload = payload_slots[slot_index]
            if payload is None or payload.digest != digest:
                raise AssertionError("bank/score-field payload mismatch")
            seen.add(digest)
            selected_payloads.append(payload)
            selected_scores.append(score)
            selected_slots.append(slot_index)
            if len(selected_payloads) == TOP_K:
                break

        return SemanticSelection(
            score_mode=score_mode,
            score_field=score_field,
            payloads=tuple(selected_payloads),
            selected_scores=tuple(selected_scores),
            selected_slot_indices=tuple(selected_slots),
        )

    def select_payload_digests(
        self,
        score_field: SemanticScoreField,
        payload_digests: Sequence[str],
        *,
        score_mode: str = "explicit",
    ) -> SemanticSelection:
        """Construct an explicit, equal-budget transaction from current slots."""

        if score_field.bank_signature != self.signature:
            raise ValueError("score field belongs to a different bank layout")
        digests = tuple(str(digest) for digest in payload_digests)
        if len(digests) > TOP_K:
            raise ValueError(f"at most {TOP_K} payloads may be selected")
        if len(set(digests)) != len(digests):
            raise ValueError("explicit payload digests must be unique")

        first_slot: dict[str, int] = {}
        for slot_index, payload in enumerate(self.payload_slots):
            if payload is not None:
                first_slot.setdefault(payload.digest, slot_index)
        missing = [digest for digest in digests if digest not in first_slot]
        if missing:
            raise ValueError(
                f"explicit payloads are not resident: {missing}"
            )

        slots = tuple(first_slot[digest] for digest in digests)
        payloads = tuple(
            self.payload_slots[slot_index]
            for slot_index in slots
        )
        if any(payload is None for payload in payloads):
            raise AssertionError("resident digest resolved to an empty slot")
        return SemanticSelection(
            score_mode=score_mode,
            score_field=score_field,
            payloads=payloads,  # type: ignore[arg-type]
            selected_scores=(0.0,) * len(payloads),
            selected_slot_indices=slots,
        )

    def rank(
        self,
        query_tail_by_owner: Mapping[int, torch.Tensor],
        n_kv_groups_by_owner: Mapping[int, int],
        *,
        score_mode: ScoreMode = "native-query-contrast",
    ) -> SemanticSelection:
        score_field = self.scan(
            query_tail_by_owner,
            n_kv_groups_by_owner,
        )
        return self.select(score_field, score_mode=score_mode)


class StrictSemanticCache(Protocol):
    """Narrow cache protocol supplied by ``FoldingLayerCache`` wiring."""

    unfold_cap: int
    unf_pos: torch.Tensor | None

    def preflight_unfold_rows(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        ...

    def unfold_rows(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        q_pos: float,
        *,
        strict: bool = False,
    ) -> int:
        ...

    def preflight_refold_all(self) -> None:
        ...

    def refold_all(self) -> int:
        ...

    def flush_deferred_evictions(self) -> None:
        ...

    def protected_state_hash(self, positions: torch.Tensor) -> str:
        ...


@dataclass
class SemanticUnfoldReport:
    score_mode: str
    score_field: SemanticScoreField
    selection: SemanticSelection
    owner_new_rows: tuple[tuple[int, int], ...]
    unique_rows_per_owner: int
    live_cells: int
    allocated_payload_slots: int
    total_mass: int
    last_append_comparisons: int
    pre_state_hash: str
    post_refold_state_hash: str | None = None
    state_restored: bool = False

    @property
    def slots(self) -> tuple[SlotScore, ...]:
        return self.score_field.slots

    @property
    def slot_visits(self) -> int:
        return self.score_field.slot_visits

    @property
    def selected_payload_digests(self) -> tuple[str, ...]:
        return self.selection.selected_payload_digests

    @property
    def selected_positions(self) -> tuple[tuple[int, ...], ...]:
        return self.selection.selected_positions

    @property
    def returned_payloads(self) -> int:
        return self.selection.returned_payloads


class SemanticUnfoldController:
    """Bounded payload ingestion, question-tail capture, and strict transaction."""

    def __init__(
        self,
        owner_layers: Sequence[int] = OWNER_LAYERS,
        bank: FlatSemanticKVBank | None = None,
    ) -> None:
        self.owner_layers = _require_owner_layers(owner_layers)
        self.bank = bank if bank is not None else FlatSemanticKVBank()
        self._pending_k: dict[int, list[torch.Tensor]] = {
            owner: [] for owner in self.owner_layers
        }
        self._pending_v: dict[int, list[torch.Tensor]] = {
            owner: [] for owner in self.owner_layers
        }
        self._pending_positions: list[int] = []
        self._staged_row: dict[
            int,
            tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._staged_position: int | None = None
        self._last_ingested_position: int | None = None
        self._query_tail: dict[int, deque[torch.Tensor]] = {
            owner: deque(maxlen=QUERY_TAIL_ROWS)
            for owner in self.owner_layers
        }
        self._n_kv_groups: dict[int, int] = {}
        self._query_active = False
        self._bank_sealed = False
        self._prepared_score_field: SemanticScoreField | None = None
        self._active_selection: SemanticSelection | None = None
        self.last_report: SemanticUnfoldReport | None = None

    @property
    def query_active(self) -> bool:
        return self._query_active

    @property
    def pending_rows(self) -> int:
        return len(self._pending_positions)

    @property
    def resident_payload_rows(self) -> int:
        return self.bank.resident_payload_rows

    def _append_aligned_row(
        self,
        keys_by_owner: Mapping[int, torch.Tensor],
        values_by_owner: Mapping[int, torch.Tensor],
        position: int,
        *,
        already_canonical: bool = False,
    ) -> int:
        if (
            self._last_ingested_position is not None
            and position != self._last_ingested_position + 1
        ):
            raise ValueError(
                f"semantic rows must be chronological: expected "
                f"{self._last_ingested_position + 1}, got {position}"
            )

        canonical_k: dict[int, torch.Tensor] = {}
        canonical_v: dict[int, torch.Tensor] = {}
        for owner in self.owner_layers:
            if already_canonical:
                source_k = keys_by_owner[owner]
                source_v = values_by_owner[owner]
                if (
                    source_k.device.type != "cpu"
                    or source_v.device.type != "cpu"
                    or source_k.dtype != torch.float32
                    or source_v.dtype != torch.float32
                ):
                    raise AssertionError(
                        "already-canonical semantic rows must be CPU float32"
                    )
                # The whole prefill tensor was checked once.  Row slices need
                # only become compact owned tensors; do not issue thousands
                # of tiny device-to-host conversions.
                k = source_k.detach().contiguous().clone()
                v = source_v.detach().contiguous().clone()
            else:
                k = _cpu_float32(keys_by_owner[owner])
                v = _cpu_float32(values_by_owner[owner])
            if k.ndim != 2 or v.shape != k.shape:
                raise ValueError(
                    f"owner {owner} evicted K/V must be [n_kv, d]"
                )
            canonical_k[owner] = k
            canonical_v[owner] = v

        # Nothing below this line can fail shape/canonicalisation halfway
        # through one cross-owner row.
        for owner in self.owner_layers:
            self._pending_k[owner].append(canonical_k[owner])
            self._pending_v[owner].append(canonical_v[owner])
        self._pending_positions.append(position)
        self._last_ingested_position = position

        if len(self._pending_positions) < WINDOW_ROWS:
            return 0
        if len(self._pending_positions) != WINDOW_ROWS:
            raise AssertionError("semantic pending buffer exceeded 32 rows")

        positions = torch.tensor(
            self._pending_positions,
            dtype=torch.int64,
        )
        payload = SemanticPayload.from_owner_rows(
            {
                owner: torch.stack(self._pending_k[owner], dim=1)
                for owner in self.owner_layers
            },
            {
                owner: torch.stack(self._pending_v[owner], dim=1)
                for owner in self.owner_layers
            },
            {
                owner: positions
                for owner in self.owner_layers
            },
            owner_layers=self.owner_layers,
        )
        self.bank.append(payload)
        for owner in self.owner_layers:
            self._pending_k[owner].clear()
            self._pending_v[owner].clear()
        self._pending_positions.clear()
        return 1

    def ingest_prefill(
        self,
        keys_by_owner: Mapping[int, torch.Tensor],
        values_by_owner: Mapping[int, torch.Tensor],
        positions_by_owner: Mapping[int, torch.Tensor],
    ) -> int:
        """Stream all already-folded prefill rows through a <=31-row buffer."""

        required = set(self.owner_layers)
        for name, values in (
            ("keys", keys_by_owner),
            ("values", values_by_owner),
            ("positions", positions_by_owner),
        ):
            if set(values) != required:
                raise ValueError(
                    f"{name} owners must be exactly {self.owner_layers}"
                )

        canonical_positions = {
            owner: _canonical_positions(positions_by_owner[owner])
            for owner in self.owner_layers
        }
        reference = canonical_positions[self.owner_layers[0]]
        for owner in self.owner_layers[1:]:
            if not torch.equal(canonical_positions[owner], reference):
                raise ValueError(
                    f"prefill positions are not aligned at owner {owner}"
                )
        if reference.numel() > 1 and not torch.equal(
            reference[1:] - reference[:-1],
            torch.ones(reference.numel() - 1, dtype=torch.int64),
        ):
            raise ValueError("prefill positions must be contiguous")

        keys: dict[int, torch.Tensor] = {}
        vals: dict[int, torch.Tensor] = {}
        for owner in self.owner_layers:
            # One bulk conversion per K/V tensor.  Keeping the row loop on CPU
            # avoids a per-token synchronising transfer on MPS/CUDA.
            k = _cpu_float32(keys_by_owner[owner])
            v = _cpu_float32(values_by_owner[owner])
            if k.ndim != 3 or v.shape != k.shape:
                raise ValueError(
                    f"owner {owner} prefill K/V must match [n_kv, rows, d]"
                )
            if k.shape[1] != reference.numel():
                raise ValueError(
                    f"owner {owner} row/position mismatch: "
                    f"{k.shape[1]} != {reference.numel()}"
                )
            keys[owner] = k
            vals[owner] = v

        appended = 0
        for row in range(reference.numel()):
            appended += self._append_aligned_row(
                {
                    owner: keys[owner][:, row, :]
                    for owner in self.owner_layers
                },
                {
                    owner: vals[owner][:, row, :]
                    for owner in self.owner_layers
                },
                int(reference[row]),
                already_canonical=True,
            )
        return appended

    def ingest_evicted_row(
        self,
        owner_layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        position: int | float,
    ) -> int:
        """Ingest one owner callback; append only once all owners align."""

        # The preregistered candidate universe is the bank built by context
        # prefill. Question length must not change it: deranged replicas with
        # different token counts must still rank identical slot descriptors.
        # Ranking batteries restore a pre-query snapshot for every question.
        if self._bank_sealed:
            return 0

        owner = int(owner_layer)
        if owner not in self.owner_layers:
            raise ValueError(f"unexpected semantic owner layer {owner}")
        position_float = float(position)
        if not math.isfinite(position_float) or not position_float.is_integer():
            raise ValueError("evicted semantic position must be an integer")
        absolute_position = int(position_float)

        expected = (
            absolute_position
            if self._last_ingested_position is None
            else self._last_ingested_position + 1
        )
        if self._staged_position is None:
            if absolute_position != expected:
                raise ValueError(
                    f"expected evicted position {expected}, got "
                    f"{absolute_position}"
                )
            self._staged_position = absolute_position
        elif absolute_position != self._staged_position:
            raise ValueError(
                f"cross-owner position mismatch: staged "
                f"{self._staged_position}, got {absolute_position}"
            )
        if owner in self._staged_row:
            raise ValueError(
                f"duplicate evicted row for owner {owner} at "
                f"{absolute_position}"
            )

        k_cpu = _cpu_float32(k)
        v_cpu = _cpu_float32(v)
        if k_cpu.ndim != 2 or v_cpu.shape != k_cpu.shape:
            raise ValueError("evicted semantic K/V must match [n_kv, d]")
        self._staged_row[owner] = (k_cpu, v_cpu)
        if set(self._staged_row) != set(self.owner_layers):
            return 0

        staged_position = self._staged_position
        if staged_position is None:
            raise AssertionError("complete staged row has no position")
        appended = self._append_aligned_row(
            {
                layer: self._staged_row[layer][0]
                for layer in self.owner_layers
            },
            {
                layer: self._staged_row[layer][1]
                for layer in self.owner_layers
            },
            staged_position,
        )
        self._staged_row.clear()
        self._staged_position = None
        return appended

    def begin_semantic_query(self) -> None:
        if self._query_active:
            raise RuntimeError("a semantic query is already active")
        if self._active_selection is not None:
            raise RuntimeError(
                "the previous semantic selection must be refolded first"
            )
        self.seal_bank()
        for tail in self._query_tail.values():
            tail.clear()
        self._n_kv_groups.clear()
        self._prepared_score_field = None
        self._query_active = True

    def seal_bank(self) -> None:
        """Freeze the prefill candidate universe for repeatable query batteries."""
        if self._staged_row or self._staged_position is not None:
            raise RuntimeError(
                "cannot seal semantic bank with an incomplete cross-owner row"
            )
        self._bank_sealed = True

    def observe_query(
        self,
        owner_layer: int,
        q_pre: torch.Tensor,
        n_kv_groups: int,
    ) -> None:
        if not self._query_active:
            return
        owner = int(owner_layer)
        if owner not in self.owner_layers:
            raise ValueError(f"unexpected semantic query owner {owner}")
        query = _cpu_float32(q_pre)
        if query.ndim != 2:
            raise ValueError(
                f"owner {owner} q_pre must be [H, d], got "
                f"{tuple(query.shape)}"
            )
        groups = int(n_kv_groups)
        if groups <= 0:
            raise ValueError("GQA group count must be positive")
        previous = self._n_kv_groups.get(owner)
        if previous is not None and previous != groups:
            raise ValueError(
                f"owner {owner} GQA groups changed: {previous} -> {groups}"
            )
        self._n_kv_groups[owner] = groups
        self._query_tail[owner].append(query)
        self._prepared_score_field = None

    def _query_inputs(
        self,
    ) -> tuple[dict[int, torch.Tensor], dict[int, int]]:
        if not self._query_active:
            raise RuntimeError("begin_semantic_query() was not called")
        tails: dict[int, torch.Tensor] = {}
        for owner in self.owner_layers:
            if len(self._query_tail[owner]) != QUERY_TAIL_ROWS:
                raise RuntimeError(
                    f"owner {owner} captured {len(self._query_tail[owner])} "
                    f"query rows; exactly {QUERY_TAIL_ROWS} required"
                )
            if owner not in self._n_kv_groups:
                raise RuntimeError(f"owner {owner} has no GQA metadata")
            tails[owner] = torch.stack(
                tuple(self._query_tail[owner]),
                dim=0,
            )
        return tails, dict(self._n_kv_groups)

    def score_field(self) -> SemanticScoreField:
        if self._prepared_score_field is None:
            tails, groups = self._query_inputs()
            self._prepared_score_field = self.bank.scan(tails, groups)
        return self._prepared_score_field

    def rank(
        self,
        *,
        score_mode: ScoreMode = "native-query-contrast",
    ) -> SemanticSelection:
        return self.bank.select(
            self.score_field(),
            score_mode=score_mode,
        )

    @staticmethod
    def _cache_positions(cache: StrictSemanticCache) -> torch.Tensor:
        positions = getattr(cache, "unf_pos", None)
        if positions is None:
            return torch.empty(0, dtype=torch.int64)
        return _canonical_positions(positions)

    def _validate_cache_map(
        self,
        caches: Mapping[int, StrictSemanticCache],
    ) -> None:
        if set(caches) != set(self.owner_layers):
            raise ValueError(
                f"semantic caches must be exactly {self.owner_layers}"
            )

    def _selection_tensors(
        self,
        selection: SemanticSelection,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if selection.returned_payloads > TOP_K:
            raise ValueError("semantic selection exceeds top-eight budget")
        if selection.unique_rows > UNFOLD_ROW_CAP:
            raise ValueError("semantic selection exceeds 256 unique rows")

        tensors: dict[
            int,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        if not selection.payloads:
            return tensors
        for owner in self.owner_layers:
            k = torch.cat(
                [
                    payload.keys_by_owner[owner]
                    for payload in selection.payloads
                ],
                dim=1,
            )
            v = torch.cat(
                [
                    payload.values_by_owner[owner]
                    for payload in selection.payloads
                ],
                dim=1,
            )
            positions = torch.cat(
                [
                    payload.positions_by_owner[owner]
                    for payload in selection.payloads
                ],
                dim=0,
            )
            if positions.unique().numel() != positions.numel():
                raise ValueError(
                    "selected semantic payloads overlap in absolute position"
                )
            tensors[owner] = k, v, positions

        reference = tensors[self.owner_layers[0]][2]
        for owner in self.owner_layers[1:]:
            if not torch.equal(tensors[owner][2], reference):
                raise ValueError(
                    f"selected positions are not aligned at owner {owner}"
                )
        return tensors

    def _protected_state_hash(
        self,
        caches: Mapping[int, StrictSemanticCache],
        positions: torch.Tensor,
    ) -> str:
        """Combine exact per-owner append-aware transaction receipts."""
        canonical_positions = (
            _canonical_positions(positions).sort().values
        )
        hasher = hashlib.sha256()
        hasher.update(b"fold-native-semantic-transaction-state-v1")
        _hash_tensor(hasher, canonical_positions)
        for owner in self.owner_layers:
            digest = caches[owner].protected_state_hash(
                canonical_positions
            )
            hasher.update(struct.pack("<q", owner))
            hasher.update(bytes.fromhex(digest))
        return hasher.hexdigest()

    def finish_semantic_query_and_unfold(
        self,
        caches: Mapping[int, StrictSemanticCache],
        q_pos: float,
        *,
        score_mode: ScoreMode = "native-query-contrast",
        selected_payload_digests: Sequence[str] | None = None,
    ) -> SemanticUnfoldReport:
        self._validate_cache_map(caches)
        score_field = self.score_field()
        if selected_payload_digests is None:
            selection = self.bank.select(
                score_field,
                score_mode=score_mode,
            )
        else:
            selection = self.bank.select_payload_digests(
                score_field,
                selected_payload_digests,
                score_mode="explicit",
            )
        tensors = self._selection_tensors(selection)
        selected_positions = (
            torch.empty(0, dtype=torch.int64)
            if not tensors
            else tensors[self.owner_layers[0]][2]
        )

        # Semantic and legacy exact-unfold state cannot silently share a cap.
        for owner in self.owner_layers:
            if self._cache_positions(caches[owner]).numel() != 0:
                raise RuntimeError(
                    f"owner {owner} already has unfolded rows; refold before "
                    "starting a semantic transaction"
                )
        pre_state_hash = self._protected_state_hash(
            caches,
            selected_positions,
        )

        # Cross-owner preflight is complete before the first cache mutation.
        for owner in self.owner_layers:
            if owner not in tensors:
                continue
            k, v, positions = tensors[owner]
            if int(caches[owner].unfold_cap) < positions.numel():
                raise ValueError(
                    f"owner {owner} unfold cap {caches[owner].unfold_cap} "
                    f"is below requested {positions.numel()}"
                )
            caches[owner].preflight_unfold_rows(k, v, positions)

        owner_new_rows: list[tuple[int, int]] = []
        mutated: list[int] = []
        try:
            for owner in self.owner_layers:
                if owner not in tensors:
                    owner_new_rows.append((owner, 0))
                    continue
                k, v, positions = tensors[owner]
                new_rows = caches[owner].unfold_rows(
                    k,
                    v,
                    positions,
                    float(q_pos),
                    strict=True,
                )
                mutated.append(owner)
                new_rows = int(new_rows)
                owner_new_rows.append((owner, new_rows))
                if new_rows != selection.unique_rows:
                    raise RuntimeError(
                        f"owner {owner} unfolded {new_rows}, expected "
                        f"{selection.unique_rows}"
                    )
        except Exception:
            rollback_errors: list[Exception] = []
            for owner in reversed(mutated):
                try:
                    caches[owner].refold_all()
                except Exception as error:  # pragma: no cover - catastrophic
                    rollback_errors.append(error)
            if rollback_errors:
                raise RuntimeError(
                    "semantic unfold failed and rollback also failed"
                ) from rollback_errors[0]
            raise

        unique_rows = selection.unique_rows
        self._query_active = False
        self._active_selection = selection
        report = SemanticUnfoldReport(
            score_mode=selection.score_mode,
            score_field=score_field,
            selection=selection,
            owner_new_rows=tuple(owner_new_rows),
            unique_rows_per_owner=unique_rows,
            live_cells=self.bank.live_cells,
            allocated_payload_slots=self.bank.allocated_payload_slots,
            total_mass=self.bank.total_mass,
            last_append_comparisons=self.bank.last_append_comparisons,
            pre_state_hash=pre_state_hash,
        )
        self.last_report = report
        return report

    def refold_semantic_query(
        self,
        caches: Mapping[int, StrictSemanticCache],
    ) -> int:
        self._validate_cache_map(caches)
        selection = self._active_selection
        if selection is None:
            return 0
        expected = torch.tensor(
            sorted(
                {
                    int(position)
                    for payload in selection.payloads
                    for position in payload.positions.tolist()
                }
            ),
            dtype=torch.int64,
        )

        # Validate every owner, including its strict cache preflight, before
        # the first refold mutation.
        for owner in self.owner_layers:
            actual = self._cache_positions(caches[owner]).sort().values
            if not torch.equal(actual, expected):
                raise RuntimeError(
                    f"owner {owner} unfolded positions do not match the "
                    "active semantic transaction"
                )
            caches[owner].preflight_refold_all()

        total = 0
        for owner in self.owner_layers:
            count = int(caches[owner].refold_all())
            if count != expected.numel():
                raise RuntimeError(
                    f"owner {owner} refolded {count}, expected "
                    f"{expected.numel()}"
                )
            total += count
        post_refold_state_hash = self._protected_state_hash(
            caches,
            expected,
        )
        report = self.last_report
        if report is None:
            raise RuntimeError("semantic transaction has no report receipt")
        report.post_refold_state_hash = post_refold_state_hash
        report.state_restored = (
            report.pre_state_hash == post_refold_state_hash
        )
        self._active_selection = None
        if not report.state_restored:
            raise RuntimeError(
                "semantic refold did not restore the protected folded-state "
                "hash exactly"
            )
        # Appends made while strict rows were active remained exact so they
        # could not merge into a journalled bin. The receipt above is taken at
        # the restoration boundary; now replay those evictions oldest-first.
        # This produces the same post-decode folded state as the matched
        # no-surgery path without erasing any answer-time contribution.
        for owner in self.owner_layers:
            caches[owner].flush_deferred_evictions()
        return total


__all__ = [
    "ALLOCATED_PAYLOAD_SLOTS",
    "CELL_SLOTS",
    "FlatSemanticKVBank",
    "MERGE_PAIR_COMPARISONS",
    "OWNER_LAYERS",
    "PAYLOAD_SLOTS_PER_CELL",
    "QUERY_TAIL_ROWS",
    "SemanticCell",
    "SemanticPayload",
    "SemanticScoreField",
    "SemanticSelection",
    "SemanticUnfoldController",
    "SemanticUnfoldReport",
    "SlotScore",
    "StrictSemanticCache",
    "TOP_K",
    "UNFOLD_ROW_CAP",
    "WINDOW_ROWS",
]
