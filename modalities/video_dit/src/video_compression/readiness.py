"""No-spend readiness gate for checkpoint and GPU work."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .custody import canonical_sha256, require_sha256


_READINESS_FACTORY_TOKEN = object()
_GATE_FIELDS = (
    "identity_metadata_verified",
    "exact_implementation_pinned",
    "motif_static_source_contract_verified",
    "sampler_static_execution_contract_verified",
    "motif_topology_and_hook_sites_sealed",
    "sampler_contract_resolved",
    "private_research_license_scope_sealed",
    "heldout_bank_materialized_and_sealed",
    "evaluator_and_rubric_bytes_sealed",
    "isolated_blind_evaluator_runner_sealed",
    "production_scientific_authority_runner_sealed",
    "dependency_lock_and_device_environment_sealed",
    "hostile_offline_tests_passed",
    "isolated_compute_cost_plan_sealed",
)
_DEDICATED_VERIFIER_GATES = frozenset(
    {
        "motif_static_source_contract_verified",
        "sampler_static_execution_contract_verified",
        "motif_topology_and_hook_sites_sealed",
        "sampler_contract_resolved",
        "private_research_license_scope_sealed",
        "heldout_bank_materialized_and_sealed",
        "evaluator_and_rubric_bytes_sealed",
        "isolated_blind_evaluator_runner_sealed",
        "production_scientific_authority_runner_sealed",
        "dependency_lock_and_device_environment_sealed",
    }
)


@dataclass(frozen=True, init=False)
class ReadinessEvidence:
    identity_metadata_verified: bool = False
    exact_implementation_pinned: bool = False
    motif_static_source_contract_verified: bool = False
    sampler_static_execution_contract_verified: bool = False
    motif_topology_and_hook_sites_sealed: bool = False
    sampler_contract_resolved: bool = False
    private_research_license_scope_sealed: bool = False
    heldout_bank_materialized_and_sealed: bool = False
    evaluator_and_rubric_bytes_sealed: bool = False
    isolated_blind_evaluator_runner_sealed: bool = False
    production_scientific_authority_runner_sealed: bool = False
    dependency_lock_and_device_environment_sealed: bool = False
    hostile_offline_tests_passed: bool = False
    isolated_compute_cost_plan_sealed: bool = False
    explicit_user_compute_authorization: bool = False
    evidence_receipts: tuple[tuple[str, str], ...] = ()

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "readiness evidence must come from assess_readiness and "
            "record_user_compute_authorization"
        )

    @classmethod
    def _create(cls, token: object, **fields: object) -> "ReadinessEvidence":
        if token is not _READINESS_FACTORY_TOKEN:
            raise TypeError("readiness factory token crossed")
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("readiness factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        gates = tuple(name for name in self.__dataclass_fields__ if name != "evidence_receipts")
        if any(type(getattr(self, name)) is not bool for name in gates):
            raise TypeError("readiness gates must be literal booleans")
        if self.explicit_user_compute_authorization:
            raise ValueError(
                "explicit user compute authorization is unavailable until a "
                "host-authenticated, target/cost-bound launch verifier exists"
            )
        if self.sampler_contract_resolved:
            raise ValueError(
                "sampler contract authority is unavailable until an "
                "authenticated immutable replay verifier exists"
            )
        receipt_fields = tuple(name for name, _ in self.evidence_receipts)
        if len(set(receipt_fields)) != len(receipt_fields) or any(name not in gates for name in receipt_fields):
            raise ValueError("readiness receipt field is duplicated or unknown")
        if self.evidence_receipts != tuple(sorted(self.evidence_receipts)):
            raise ValueError("readiness receipts must be in canonical field order")
        for name, digest in self.evidence_receipts:
            require_sha256(digest, f"readiness receipt for {name}")
        present = set(receipt_fields)
        if any(getattr(self, name) is not (name in present) for name in gates):
            raise ValueError("readiness gate booleans crossed their exact receipts")

    def __post_init__(self) -> None:
        self.assert_integrity()

    @property
    def _sealed_true_fields(self) -> set[str]:
        return {name for name, _ in self.evidence_receipts if getattr(self, name)}

    @property
    def blockers(self) -> tuple[str, ...]:
        self.assert_integrity()
        labels = {
            "identity_metadata_verified": "model identity metadata is unverified",
            "exact_implementation_pinned": "implementation revision is unpinned",
            "motif_static_source_contract_verified": (
                "Motif static source/config contract is unverified"
            ),
            "sampler_static_execution_contract_verified": (
                "sampler static execution contract is unverified"
            ),
            "motif_topology_and_hook_sites_sealed": (
                "Motif topology and authority-bearing hook sites are unsealed"
            ),
            "sampler_contract_resolved": "sampler/timestep contract is unresolved",
            "private_research_license_scope_sealed": (
                "private-research license scope is unsealed"
            ),
            "heldout_bank_materialized_and_sealed": (
                "held-out bank is not materialized and sealed"
            ),
            "evaluator_and_rubric_bytes_sealed": (
                "evaluator and rubric bytes are unsealed"
            ),
            "isolated_blind_evaluator_runner_sealed": (
                "isolated blind-evaluator runner is unsealed"
            ),
            "production_scientific_authority_runner_sealed": (
                "production causal/physical scientific authority runner is unsealed"
            ),
            "dependency_lock_and_device_environment_sealed": (
                "dependency lock and device environment are unsealed"
            ),
            "hostile_offline_tests_passed": "offline hostile tests have not passed",
            "isolated_compute_cost_plan_sealed": (
                "isolated compute/cost plan is unsealed"
            ),
            "explicit_user_compute_authorization": "user has not authorized compute/download",
        }
        sealed = self._sealed_true_fields
        return tuple(
            message
            for field, message in labels.items()
            if not getattr(self, field) or field not in sealed
        )

    @property
    def may_download_or_compute(self) -> bool:
        """Authorize full scientific execution, never first-launch attestation."""

        return not self.blockers

    @property
    def receipt_sha256(self) -> str:
        """Bind the exact gate state and every supporting receipt."""

        self.assert_integrity()
        return canonical_sha256(
            {
                "evidence_receipts": self.evidence_receipts,
                "gates": {
                    name: getattr(self, name)
                    for name in self.__dataclass_fields__
                    if name != "evidence_receipts"
                },
                "schema_version": "video-compression-readiness-evidence/v2",
            }
        )

    @property
    def next_status(self) -> str:
        if self.may_download_or_compute:
            return "AUTHORIZED_FOR_PINNED_COMPUTE"
        if self.blockers == ("user has not authorized compute/download",):
            return "READY_FOR_USER_COMPUTE_AUTHORIZATION"
        return "BLOCKED_MODEL_SUBSTRATE_READINESS"


def assess_readiness(
    evidence_receipts: Mapping[str, str],
    *,
    motif_static_topology_seal: object | None = None,
    sampler_static_receipt: object | None = None,
    sampler_runtime_parity_receipt: object | None = None,
    sampler_runtime_parity_request: object | None = None,
    private_research_scope_seal: object | None = None,
    return_sampler_runtime_artifact: bool = False,
) -> ReadinessEvidence | tuple[ReadinessEvidence, object]:
    """Derive documentary gates while refusing privileged capability receipts.

    A naked SHA-256 can bind bytes, but cannot prove source verification, a
    traversed topology, an independently held private bank, process isolation,
    or model execution.  Static topology, sampler, and private-research scope
    gates accept only their exact typed factory receipts.  The CPU sampler
    gate is stricter: persisted receipts and local replay results are artifact-
    only. Readiness may execute the exact typed request in a clean worker and
    return its validated documentary artifact, but it cannot mint
    ``sampler_contract_resolved`` without an authenticated immutable runner.
    Runtime capability gates stay unmintable until their own verifiers exist.
    """

    if type(evidence_receipts) is not dict:
        raise TypeError("readiness evidence receipts must be an exact dictionary")
    supplied_rows = tuple(evidence_receipts.items())
    supplied_names = tuple(name for name, _digest in supplied_rows)
    if type(return_sampler_runtime_artifact) is not bool:
        raise TypeError("sampler runtime artifact return flag must be a boolean")
    if "explicit_user_compute_authorization" in supplied_names:
        raise ValueError("user compute authorization requires its dedicated recorder")
    unknown = set(supplied_names) - set(_GATE_FIELDS)
    if unknown:
        raise ValueError("readiness evidence contains unknown gate receipts")
    privileged = set(supplied_names) & _DEDICATED_VERIFIER_GATES
    if privileged:
        raise ValueError(
            "capability readiness gates require dedicated typed verifiers: "
            + ", ".join(sorted(privileged))
        )
    retained_rows = [
        (
            name,
            require_sha256(digest, f"readiness receipt for {name}"),
        )
        for name, digest in supplied_rows
    ]
    if motif_static_topology_seal is not None:
        from .adapters.motif import MotifStaticTopologySeal

        if type(motif_static_topology_seal) is not MotifStaticTopologySeal:
            raise TypeError("Motif static readiness needs its exact typed seal")
        motif_static_topology_seal.assert_integrity()
        if motif_static_topology_seal.may_support_static_readiness is not True:
            raise ValueError("Motif static topology seal cannot support readiness")
        retained_rows.append(
            (
                "motif_static_source_contract_verified",
                motif_static_topology_seal.receipt_sha256,
            )
        )
    if sampler_static_receipt is not None:
        from .sampler_gate import MotifSamplerStaticReceipt

        if type(sampler_static_receipt) is not MotifSamplerStaticReceipt:
            raise TypeError("sampler static readiness needs its exact typed receipt")
        sampler_static_receipt.assert_integrity()
        if sampler_static_receipt.may_support_static_readiness is not True:
            raise ValueError("sampler static receipt is not pinned production evidence")
        retained_rows.append(
            (
                "sampler_static_execution_contract_verified",
                sampler_static_receipt.receipt_sha256,
            )
        )
    observed_sampler: object | None = None
    if sampler_runtime_parity_receipt is not None:
        raise TypeError(
            "persisted sampler parity receipts cannot mint readiness; "
            "supply an exact live replay request"
        )
    if sampler_runtime_parity_request is not None:
        from .sampler_parity import (
            MotifSamplerRuntimeParityRequest,
            execute_motif_sampler_cpu_parity_subprocess,
            validate_motif_sampler_runtime_parity_artifact,
        )

        if type(sampler_runtime_parity_request) is not MotifSamplerRuntimeParityRequest:
            raise TypeError("sampler runtime readiness needs its exact replay request")
        observed_sampler = execute_motif_sampler_cpu_parity_subprocess(
            sampler_runtime_parity_request
        )
        if type(observed_sampler) is not dict:
            raise TypeError("sampler runtime replay returned the wrong artifact type")
        observed_digest = validate_motif_sampler_runtime_parity_artifact(
            observed_sampler,
            dependency_lock_bytes=(
                sampler_runtime_parity_request.dependency_lock_bytes
            ),
            wheel_manifest_bytes=(
                sampler_runtime_parity_request.wheel_manifest_bytes
            ),
            public_input_receipt_bytes=(
                sampler_runtime_parity_request.public_input_receipt_bytes
            ),
            runner_source_bytes=sampler_runtime_parity_request.runner_source_bytes,
        )
        if observed_sampler.get("readiness_authority") != (
            "artifact_none_live_replay_required"
        ) or observed_sampler.get("receipt_sha256") != observed_digest:
            raise ValueError("sampler runtime artifact crossed live replay authority")
    if private_research_scope_seal is not None:
        from .license_scope import PrivateResearchScopeSeal

        if type(private_research_scope_seal) is not PrivateResearchScopeSeal:
            raise TypeError(
                "private-research readiness needs its exact typed scope seal"
            )
        private_research_scope_seal.assert_integrity()
        if (
            private_research_scope_seal.private_research_license_scope_sealed
            is not True
            or private_research_scope_seal.license_chain_resolved is not False
            or private_research_scope_seal.publication_allowed is not False
            or private_research_scope_seal.first_model_use_occurred is not False
            or private_research_scope_seal.may_authorize_download_or_compute is not False
        ):
            raise ValueError("private-research scope seal crossed its authority boundary")
        retained_rows.append(
            (
                "private_research_license_scope_sealed",
                private_research_scope_seal.receipt_sha256,
            )
        )
    if len({name for name, _digest in retained_rows}) != len(retained_rows):
        raise ValueError("readiness gate receipt was supplied through two authorities")
    retained = tuple(sorted(retained_rows))
    present = {name for name, _digest in retained}
    result = ReadinessEvidence._create(
        _READINESS_FACTORY_TOKEN,
        **{name: name in present for name in _GATE_FIELDS},
        explicit_user_compute_authorization=False,
        evidence_receipts=retained,
    )
    if return_sampler_runtime_artifact:
        if observed_sampler is None:
            raise ValueError("sampler runtime artifact return requires a live replay")
        return result, observed_sampler
    return result


def record_user_compute_authorization(
    readiness: ReadinessEvidence,
    *,
    authorization_statement_bytes: bytes,
    source_thread_id: str,
) -> ReadinessEvidence:
    """Fail closed for full scientific execution.

    Statement bytes and a task id retain the user's scope permission, but do
    not authenticate its provenance or identify a project, target, GPU, spend
    ceiling, TTL, or expiry.  This recorder remains unreachable until a host-
    or orchestrator-authenticated capability binds those fields to the exact
    permission receipt and every full-science gate is closed. It is not the
    future bounded first-launch recorder; that separate staged verifier must
    accept offline preflight evidence and treat runtime topology/device
    attestations as outputs.
    """

    if type(readiness) is not ReadinessEvidence:
        raise TypeError("user compute authorization needs typed readiness evidence")
    readiness.assert_integrity()
    if readiness.blockers != ("user has not authorized compute/download",):
        raise ValueError("user authorization cannot bypass unresolved substrate blockers")
    raise PermissionError(
        "authenticated target/cost-bound compute launch capability is not implemented"
    )
