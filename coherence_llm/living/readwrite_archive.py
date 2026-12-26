"""Living Read/Write FoldCore Archive with Literal CLR Plasticity & Provenance Cooling.

Implements persistent cross-session memory growth (`dK/dt != 0` across sessions) with zero
neural-network weight updates:
  1. **Certainty-Gated Consolidation Write-Back:** verified clean-desk multi-hop deductions
     that clear `tau_write` are written back as high-coupling shortcut pages (`clr_step`
     boost at `c_align = 1.0`) recording exact `source_pages` provenance.
  2. **Provenance-Coupled Contradiction Cooling:** when mirror-symmetric silent `Q3`
     deliberation resolves a superseding revision, literal `clr_step` decay (`c_align = 0.0`)
     cools the superseded page AND transitively cools every derived consolidated shortcut
     descended from it into the `cold_audit` tier (preserving complete audit history — never
     deleting pages!).
  3. **Lossless JSON persistence (`to_dict` / `from_dict`)** for cross-session resume.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from coherence_llm.living.kernels import CLR_ETA_DEFAULT, CLR_K_MAX, CLR_R, clr_step


@dataclass
class LivingFoldPage:
    """Single episode or consolidated shortcut page inside a Living Read/Write FoldCore."""

    page_id: int
    session: int
    text: str
    K: float = 1.6
    kind: str = "raw"                      # "raw" | "consolidated" | "revision"
    source_pages: tuple[int, ...] = ()     # Causal provenance links for transitive cooling
    tier: str = "hot"                      # "hot" | "cold_audit"
    certainty: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "session": self.session,
            "text": self.text,
            "K": self.K,
            "kind": self.kind,
            "source_pages": list(self.source_pages),
            "tier": self.tier,
            "certainty": self.certainty,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LivingFoldPage":
        return cls(
            page_id=int(data["page_id"]),
            session=int(data["session"]),
            text=str(data["text"]),
            K=float(data["K"]),
            kind=str(data.get("kind", "raw")),
            source_pages=tuple(int(x) for x in data.get("source_pages", ())),
            tier=str(data.get("tier", "hot")),
            certainty=float(data.get("certainty", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )


class LivingReadWriteFoldCore:
    """Persistent read/write living archive governed by Foundation CLR coupling plasticity."""

    def __init__(
        self,
        *,
        k_init: float = 1.6,
        k_hot: float = 2.4,
        k_cold_threshold: float = 0.35,
        clr_eta: float = CLR_ETA_DEFAULT,
        clr_r: float = CLR_R,
        clr_k_max: float = CLR_K_MAX,
    ) -> None:
        self.pages: list[LivingFoldPage] = []
        self.k_init = float(k_init)
        self.k_hot = float(k_hot)
        self.k_cold_threshold = float(k_cold_threshold)
        self.clr_eta = float(clr_eta)
        self.clr_r = float(clr_r)
        self.clr_k_max = float(clr_k_max)
        self.write_events: list[dict[str, Any]] = []
        self.cool_events: list[dict[str, Any]] = []

    def ingest_page(
        self,
        text: str,
        session: int,
        *,
        kind: str = "raw",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        pid = len(self.pages)
        self.pages.append(
            LivingFoldPage(
                page_id=pid,
                session=int(session),
                text=text,
                K=self.k_init,
                kind=kind,
                tier="hot",
                metadata=dict(metadata or {}),
            )
        )
        return pid

    def write_consolidation(
        self,
        text: str,
        session: int,
        source_pages: tuple[int, ...] | list[int],
        certainty: float,
        *,
        tau_write: float = 0.25,
        sleep_sources: bool = True,
        relax_steps: int = 12,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        """Certainty-gated Sleep Consolidation: write a verified clean-desk shortcut page to hot
        memory and (when `sleep_sources=True`) cool absorbed raw episodic `source_pages` via
        literal CLR decay into `cold_audit` (shrinking hot memory and preventing unicity
        collisions while preserving complete audit/unfold provenance)."""
        cert = float(certainty)
        if cert < float(tau_write):
            self.write_events.append(
                {"session": int(session), "accepted": False, "certainty": round(cert, 4)}
            )
            return None
        pid = len(self.pages)
        k_new = clr_step(
            [self.k_hot], [1.0], eta=self.clr_eta, r=self.clr_r, k_max=self.clr_k_max
        )[0]
        src_tuple = tuple(int(x) for x in source_pages)
        self.pages.append(
            LivingFoldPage(
                page_id=pid,
                session=int(session),
                text=text,
                K=k_new,
                kind="consolidated",
                source_pages=src_tuple,
                tier="hot",
                certainty=cert,
                metadata=dict(metadata or {}),
            )
        )
        slept_ids: list[int] = []
        if sleep_sources and src_tuple:
            for spid in src_tuple:
                if 0 <= spid < len(self.pages) and self.pages[spid].tier == "hot":
                    k_val = self.pages[spid].K
                    for _ in range(max(1, int(relax_steps))):
                        k_val = clr_step(
                            [k_val], [0.0], eta=self.clr_eta, r=self.clr_r, k_max=self.clr_k_max
                        )[0]
                    self.pages[spid].K = k_val
                    if self.pages[spid].K < self.k_cold_threshold:
                        self.pages[spid].tier = "cold_audit"
                    slept_ids.append(spid)
        self.write_events.append(
            {
                "session": int(session),
                "accepted": True,
                "page_id": pid,
                "source_pages": list(src_tuple),
                "slept_sources": slept_ids,
                "certainty": round(cert, 4),
            }
        )
        return pid

    def patch_consolidation(
        self,
        old_shortcut_pid: int,
        revision_pid: int,
        patched_text: str,
        session: int,
        certainty: float,
        *,
        tau_write: float = 0.25,
        sleep_revision: bool = True,
        relax_steps: int = 12,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        """In-place certainty-gated shortcut patching on a live contradiction.

        When an incoming `revision_pid` supersedes an existing consolidated shortcut
        `old_shortcut_pid` in mirror-symmetric deliberation, writes a fresh patched shortcut
        (`v2`) to hot memory with boosted CLR coupling, inherits the original upstream
        provenance plus `(old_shortcut_pid, revision_pid)`, cools `old_shortcut_pid` (and
        any downstream shortcuts descended from it) into `cold_audit`, and optionally sleeps
        the absorbed `revision_pid` into `cold_audit` so 1-hop unicity stays sharp.
        """
        cert = float(certainty)
        if cert < float(tau_write):
            self.write_events.append(
                {
                    "session": int(session),
                    "kind": "patch",
                    "accepted": False,
                    "old_shortcut_pid": int(old_shortcut_pid),
                    "revision_pid": int(revision_pid),
                    "certainty": round(cert, 4),
                }
            )
            return None
        if not (0 <= int(old_shortcut_pid) < len(self.pages)):
            raise IndexError(f"Invalid old_shortcut_pid: {old_shortcut_pid}")
        if not (0 <= int(revision_pid) < len(self.pages)):
            raise IndexError(f"Invalid revision_pid: {revision_pid}")

        old_pg = self.pages[int(old_shortcut_pid)]
        # Cool old shortcut + any stale descendants BEFORE creating the new patched page
        cooled = self.cool_superseded_and_dependents(
            {int(old_shortcut_pid)}, session=session, relax_steps=relax_steps
        )
        # Preserve full audit lineage (upstream raw sources + superseded v1 + superseding revision)
        lineage = tuple(
            dict.fromkeys([*old_pg.source_pages, int(old_shortcut_pid), int(revision_pid)])
        )
        pid = len(self.pages)
        k_new = clr_step(
            [self.k_hot], [1.0], eta=self.clr_eta, r=self.clr_r, k_max=self.clr_k_max
        )[0]
        self.pages.append(
            LivingFoldPage(
                page_id=pid,
                session=int(session),
                text=patched_text,
                K=k_new,
                kind="consolidated",
                source_pages=lineage,
                tier="hot",
                certainty=cert,
                metadata={
                    "patched_from": int(old_shortcut_pid),
                    "revision_pid": int(revision_pid),
                    **dict(metadata or {}),
                },
            )
        )
        slept_rev = False
        if sleep_revision and self.pages[int(revision_pid)].tier == "hot":
            k_val = self.pages[int(revision_pid)].K
            for _ in range(max(1, int(relax_steps))):
                k_val = clr_step(
                    [k_val], [0.0], eta=self.clr_eta, r=self.clr_r, k_max=self.clr_k_max
                )[0]
            self.pages[int(revision_pid)].K = k_val
            if self.pages[int(revision_pid)].K < self.k_cold_threshold:
                self.pages[int(revision_pid)].tier = "cold_audit"
                slept_rev = True

        self.write_events.append(
            {
                "session": int(session),
                "kind": "patch",
                "accepted": True,
                "page_id": pid,
                "old_shortcut_pid": int(old_shortcut_pid),
                "revision_pid": int(revision_pid),
                "cooled_pages": cooled,
                "slept_revision": slept_rev,
                "certainty": round(cert, 4),
            }
        )
        return pid

    def wake_pages(self, pids: set[int] | list[int]) -> list[int]:
        """Provenance Unfold: re-awaken cold_audit source pages back to hot working memory."""
        woken: list[int] = []
        for pid in sorted(set(int(x) for x in pids)):
            if 0 <= pid < len(self.pages):
                pg = self.pages[pid]
                pg.K = self.k_init
                pg.tier = "hot"
                woken.append(pid)
        return woken

    def cool_superseded_and_dependents(
        self, superseded_pids: set[int] | list[int], session: int, *, relax_steps: int = 12
    ) -> list[int]:
        """Cool superseded pages AND any derived shortcuts sharing provenance via literal CLR decay.

        Pages are never deleted: once `K < k_cold_threshold`, they transition to `tier = "cold_audit"`
        so active working memory stays clean while full historical auditability is preserved.
        """
        to_cool: set[int] = {int(p) for p in superseded_pids if 0 <= int(p) < len(self.pages)}
        changed = True
        while changed:
            changed = False
            for pg in self.pages:
                if pg.page_id not in to_cool and pg.source_pages:
                    if any(sp in to_cool for sp in pg.source_pages):
                        to_cool.add(pg.page_id)
                        changed = True

        cooled: list[int] = []
        for pid in sorted(to_cool):
            pg = self.pages[pid]
            k_val = pg.K
            for _ in range(max(1, int(relax_steps))):
                k_val = clr_step(
                    [k_val], [0.0], eta=self.clr_eta, r=self.clr_r, k_max=self.clr_k_max
                )[0]
            pg.K = k_val
            if pg.K < self.k_cold_threshold:
                pg.tier = "cold_audit"
            cooled.append(pid)

        self.cool_events.append({"session": int(session), "cooled_pages": cooled})
        return cooled

    def hot_pages(self) -> list[LivingFoldPage]:
        return [p for p in self.pages if p.tier == "hot"]

    def cold_audit_pages(self) -> list[LivingFoldPage]:
        return [p for p in self.pages if p.tier == "cold_audit"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "living_readwrite_foldcore_v1",
            "k_init": self.k_init,
            "k_hot": self.k_hot,
            "k_cold_threshold": self.k_cold_threshold,
            "clr_eta": self.clr_eta,
            "clr_r": self.clr_r,
            "clr_k_max": self.clr_k_max,
            "pages": [p.to_dict() for p in self.pages],
            "write_events": list(self.write_events),
            "cool_events": list(self.cool_events),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LivingReadWriteFoldCore":
        obj = cls(
            k_init=float(data.get("k_init", 1.6)),
            k_hot=float(data.get("k_hot", 2.4)),
            k_cold_threshold=float(data.get("k_cold_threshold", 0.35)),
            clr_eta=float(data.get("clr_eta", CLR_ETA_DEFAULT)),
            clr_r=float(data.get("clr_r", CLR_R)),
            clr_k_max=float(data.get("clr_k_max", CLR_K_MAX)),
        )
        obj.pages = [LivingFoldPage.from_dict(p) for p in data.get("pages", ())]
        obj.write_events = list(data.get("write_events", ()))
        obj.cool_events = list(data.get("cool_events", ()))
        return obj
