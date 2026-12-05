"""Content-addressed generation cases and attempt ledgers."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .custody import canonical_sha256, require_sha256


@dataclass(frozen=True)
class GenerationCase:
    case_id: str
    prompt_id: str
    prompt_group_id: str
    prompt_sha256: str
    settings_sha256: str
    seed: int
    replicate_index: int
    partition: str
    initial_latent_sha256: str | None = None

    def __post_init__(self) -> None:
        if any(
            type(value) is not str or not value
            for value in (self.case_id, self.prompt_id, self.prompt_group_id)
        ):
            raise ValueError("generation case ids must not be empty")
        if self.partition not in {"development", "calibration_a", "calibration_b", "heldout"}:
            raise ValueError("generation partition is invalid")
        for name in ("prompt_sha256", "settings_sha256"):
            require_sha256(getattr(self, name), name)
        if self.initial_latent_sha256 is not None:
            require_sha256(self.initial_latent_sha256, "initial latent receipt")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("generation seed must be non-negative")
        if type(self.replicate_index) is not int or not 0 <= self.replicate_index < 2:
            raise ValueError("VF-001 generation replicate index must be zero or one")

    @property
    def digest(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True)
class AttemptReceipt:
    case_digest: str
    arm_id: str
    execution_contract_sha256: str
    attempt_index: int
    status: str
    output_sha256: str | None
    elapsed_ns: int

    def __post_init__(self) -> None:
        require_sha256(self.case_digest, "case digest")
        require_sha256(self.execution_contract_sha256, "attempt execution contract")
        if type(self.arm_id) is not str or not self.arm_id:
            raise ValueError("attempt address is malformed")
        if type(self.attempt_index) is not int or self.attempt_index < 0:
            raise ValueError("attempt index must be a non-negative integer")
        if type(self.elapsed_ns) is not int or self.elapsed_ns <= 0:
            raise ValueError("every attempt, including a failure, needs positive measured time")
        if self.status not in {"success", "oom", "timeout", "exception", "fallback"}:
            raise ValueError("attempt status is invalid")
        if self.status == "success" and self.output_sha256 is None:
            raise ValueError("successful attempt requires output receipt")
        if self.status != "success" and self.output_sha256 is not None:
            raise ValueError("failed attempt may not claim a terminal output receipt")
        if self.output_sha256 is not None:
            require_sha256(self.output_sha256, "attempt output digest")

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True)
class AttemptLedger:
    """Immutable append order for every arm/case attempt, including failures."""

    attempts: tuple[AttemptReceipt, ...]

    def __post_init__(self) -> None:
        if not self.attempts:
            raise ValueError("attempt ledger must not be empty")
        seen: set[tuple[str, str, int]] = set()
        last_index: dict[tuple[str, str], int] = {}
        for row in self.attempts:
            key = (row.case_digest, row.arm_id)
            address = (*key, row.attempt_index)
            if address in seen:
                raise ValueError("attempt ledger contains a duplicate address")
            expected = last_index.get(key, -1) + 1
            if row.attempt_index != expected:
                raise ValueError("attempt indices must be append-only and contiguous per case/arm")
            seen.add(address)
            last_index[key] = row.attempt_index

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256({"attempts": [asdict(row) for row in self.attempts]})
