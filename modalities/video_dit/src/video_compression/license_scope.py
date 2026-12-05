"""Factory-sealed private-research policy and transfer-target custody.

This module deliberately separates two facts that must not impersonate one
another:

* the selected private, noncommercial Motif research scope; and
* the unresolved provenance required for redistribution or release.

The resulting receipt can satisfy only the research-scope readiness gate.  It
cannot authorize a checkpoint download, model execution, accelerator spend,
publication, or work on another target.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Sequence

from .custody import CustodyError, canonical_sha256


PRIVATE_RESEARCH_SCOPE_EVIDENCE = "private_research_scope_contract"
LICENSE_ASSESSMENT_SCHEMA = "video-compression-license-research-use/v2"
TRANSFER_TARGET_SCHEMA = "video-compression-transfer-target-status/v1"
LICENSE_ASSESSMENT_BYTES = 6_597
LICENSE_ASSESSMENT_SHA256 = (
    "9fea403508af31dc0d09eb08189037aca80a8e9d78db986872410abf9579e770"
)
TRANSFER_TARGET_BYTES = 3_808
TRANSFER_TARGET_SHA256 = (
    "51bde4645eb5cc95f8c1ce0c756702142f8f809339f8bdc28dabc0f6a5a45962"
)

_SCOPE_FACTORY_TOKEN = object()
_MOTIF_MODEL_ID = "Motif-Technologies/Motif-Video-2B"
_MOTIF_REVISION = "6748a1f5861a859aca13b30a0c65dd6f9942ca35"
_ACTIVE_LANGUAGE_EXPERIMENT_AUTHORITY_FIELD = "fold" + "_r7_authority"
_SCOPE_DECISION = {
    "any_public_release_requires_separate_license_review": True,
    "checkpoint_download_authorized_now": False,
    "commercial_use_allowed": False,
    "hosted_service_allowed": False,
    "model_execution_or_compute_authorized_now": False,
    "noncommercial_only": True,
    "private_research_only": True,
    "purpose": "motif_paradigm_validation_before_minimax_h3",
    "weight_encoder_or_derivative_publication_allowed": False,
    "weight_encoder_or_derivative_redistribution_allowed": False,
}
_TRANSFER_PREREQUISITES = (
    "motif_vf_h1_causal_prediction_passes",
    "motif_vf_h2_physical_folding_passes",
    "motif_vf_h3_rankwise_authorization_passes",
    "motif_vf_h5_blinded_e2e_wall_clock_quality_and_regeneration_gate_passes",
    "mmh3_s0_substrate_eligibility_passes",
    "separate_minimax_h3_preregistration_and_compute_authorization",
)


def _reject_duplicate_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise CustodyError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _parse_document(data: bytes, *, label: str) -> Mapping[str, Any]:
    if type(data) is not bytes:
        raise TypeError(f"{label} must be exact bytes")
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                CustodyError(f"non-finite JSON token: {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CustodyError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(value, Mapping):
        raise CustodyError(f"{label} must be a JSON object")
    return value


def _require_exact(actual: object, expected: object, label: str) -> None:
    if actual != expected or type(actual) is not type(expected):
        raise CustodyError(f"private-research scope {label} drifted")


def _validate_assessment(data: bytes) -> Mapping[str, Any]:
    assessment = _parse_document(data, label="license assessment")
    _require_exact(len(data), LICENSE_ASSESSMENT_BYTES, "assessment byte count")
    _require_exact(
        hashlib.sha256(data).hexdigest(),
        LICENSE_ASSESSMENT_SHA256,
        "assessment digest",
    )
    _require_exact(assessment.get("schema_version"), LICENSE_ASSESSMENT_SCHEMA, "schema")
    _require_exact(
        assessment.get("checkpoint"),
        {"model_id": _MOTIF_MODEL_ID, "revision": _MOTIF_REVISION},
        "model identity",
    )
    _require_exact(assessment.get("program_scope_decision"), _SCOPE_DECISION, "decision")

    access = assessment.get("access_findings")
    if not isinstance(access, Mapping):
        raise CustodyError("private-research scope access findings are malformed")
    _require_exact(access.get("motif_repository_clickthrough_required"), False, "clickthrough")
    _require_exact(
        access.get("google_gate_is_motif_access_prerequisite"),
        False,
        "Google-gate relationship",
    )
    _require_exact(access.get("separate_google_repository_gated"), True, "Google gate")

    terms = assessment.get("terms_findings")
    if not isinstance(terms, Mapping):
        raise CustodyError("private-research scope terms findings are malformed")
    _require_exact(terms.get("first_model_use_occurred"), False, "first-use state")
    _require_exact(
        terms.get("terms_assent_mechanism"),
        "use_constitutes_acceptance",
        "assent mechanism",
    )
    _require_exact(
        terms.get("separate_clickthrough_is_not_required_for_motif_use"),
        True,
        "Motif assent route",
    )

    verdict = assessment.get("verdict")
    if not isinstance(verdict, Mapping):
        raise CustodyError("private-research scope verdict is malformed")
    expected_verdict = {
        "checkpoint_download_permitted_by_this_receipt": False,
        "execution_permitted_by_this_receipt": False,
        "license_chain_resolved": False,
        "manual_clickthrough_required_for_motif": False,
        "private_research_scope_selected": True,
        "program_redistribution_status": "blocked",
        "release_or_publication_status": "blocked_pending_separate_license_review",
    }
    for name, expected in expected_verdict.items():
        _require_exact(verdict.get(name), expected, f"verdict {name}")
    return assessment


def _validate_transfer_target(data: bytes) -> Mapping[str, Any]:
    target = _parse_document(data, label="transfer-target status")
    _require_exact(len(data), TRANSFER_TARGET_BYTES, "transfer byte count")
    _require_exact(
        hashlib.sha256(data).hexdigest(),
        TRANSFER_TARGET_SHA256,
        "transfer digest",
    )
    _require_exact(target.get("schema_version"), TRANSFER_TARGET_SCHEMA, "transfer schema")
    _require_exact(
        target.get("nomenclature"),
        {
            "bare_h3_label_allowed": False,
            "future_substrate_label": "MiniMax-H3",
            "scientific_hypothesis_label": "VF-H3",
            "scientific_hypothesis_meaning": "rankwise_quantile_conformal_authorization",
        },
        "H3 nomenclature",
    )
    findings = target.get("primary_source_findings")
    if not isinstance(findings, Mapping):
        raise CustodyError("private-research transfer source findings are malformed")
    for name in (
        "official_minimax_h3_architecture_found",
        "official_minimax_h3_checkpoint_found",
        "official_minimax_h3_hardware_requirements_found",
        "official_minimax_h3_implementation_found",
        "official_minimax_h3_license_found",
        "official_minimax_h3_model_identity_found",
    ):
        _require_exact(findings.get(name), False, f"transfer finding {name}")
    _require_exact(
        target.get("primary_source_byte_receipts"),
        {
            "minimax_about": {
                "bytes": 61_774,
                "retrieved_at": "2026-08-06",
                "retrieval_representation": "curl-L-compressed decoded response body",
                "sha256": (
                    "5f1ddb594a962d1813774ee3a1d48ea7aeaf1c4d06bed2243447963fdd283ad8"
                ),
                "url": "https://www.minimax.io/about",
            },
            "video_generation_docs": {
                "bytes": 409_929,
                "retrieved_at": "2026-08-06",
                "retrieval_representation": "curl-L-compressed decoded response body",
                "sha256": (
                    "d13369d22bf8f41a7e897951e608f1ec656ed8f6463bd7d0f3e2aa2143c95c85"
                ),
                "url": "https://platform.minimax.io/docs/guides/video-generation",
            },
        },
        "transfer primary-source receipts",
    )
    transfer = target.get("transfer_gate")
    if not isinstance(transfer, Mapping):
        raise CustodyError("private-research transfer gate is malformed")
    _require_exact(
        tuple(transfer.get("opens_only_after", ())),
        _TRANSFER_PREREQUISITES,
        "transfer prerequisites",
    )
    _require_exact(transfer.get("motif_receipts_may_authorize_minimax_compute"), False, "target authority")
    _require_exact(
        transfer.get("status"),
        "CLOSED_MOTIF_AND_SUBSTRATE_GATES_UNPASSED",
        "transfer status",
    )
    authority = target.get("authority")
    _require_exact(
        authority,
        {
            "checkpoint_download_authorized": False,
            "cloud_or_gpu_compute_authorized": False,
            "external_api_call_authorized": False,
            _ACTIVE_LANGUAGE_EXPERIMENT_AUTHORITY_FIELD: "none",
            "may_mint_transfer_success": False,
        },
        "transfer authority",
    )
    return target


def _derive_fields(assessment_bytes: bytes, transfer_target_bytes: bytes) -> dict[str, object]:
    _validate_assessment(assessment_bytes)
    _validate_transfer_target(transfer_target_bytes)
    assessment_sha256 = hashlib.sha256(assessment_bytes).hexdigest()
    transfer_sha256 = hashlib.sha256(transfer_target_bytes).hexdigest()
    projection = {
        "assessment_sha256": assessment_sha256,
        "evidence_class": PRIVATE_RESEARCH_SCOPE_EVIDENCE,
        "first_model_use_occurred": False,
        "license_chain_resolved": False,
        "may_authorize_download_or_compute": False,
        "minimax_h3_gate_open": False,
        "private_research_license_scope_sealed": True,
        "publication_allowed": False,
        "transfer_target_sha256": transfer_sha256,
    }
    return {**projection, "receipt_sha256": canonical_sha256(projection)}


@dataclass(frozen=True, init=False)
class PrivateResearchScopeSeal:
    """Exact receipt for research policy; never download or compute authority."""

    _assessment_bytes: bytes = field(repr=False)
    _transfer_target_bytes: bytes = field(repr=False)
    assessment_sha256: str
    transfer_target_sha256: str
    evidence_class: str
    private_research_license_scope_sealed: bool
    license_chain_resolved: bool
    publication_allowed: bool
    first_model_use_occurred: bool
    minimax_h3_gate_open: bool
    may_authorize_download_or_compute: bool
    receipt_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("private-research scope must come from seal_private_research_scope")

    @classmethod
    def _create(
        cls,
        *,
        assessment_bytes: bytes,
        transfer_target_bytes: bytes,
        token: object,
    ) -> "PrivateResearchScopeSeal":
        if token is not _SCOPE_FACTORY_TOKEN:
            raise TypeError("private-research scope factory token crossed")
        fields = _derive_fields(assessment_bytes, transfer_target_bytes)
        value = object.__new__(cls)
        object.__setattr__(value, "_assessment_bytes", bytes(assessment_bytes))
        object.__setattr__(value, "_transfer_target_bytes", bytes(transfer_target_bytes))
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        try:
            assessment_bytes = self._assessment_bytes
            transfer_target_bytes = self._transfer_target_bytes
        except AttributeError as exc:
            raise CustodyError("private-research scope retained bytes are missing") from exc
        expected = _derive_fields(assessment_bytes, transfer_target_bytes)
        for name, item in expected.items():
            _require_exact(getattr(self, name, None), item, f"sealed field {name}")


def seal_private_research_scope(
    *,
    license_assessment_bytes: bytes,
    transfer_target_bytes: bytes,
) -> PrivateResearchScopeSeal:
    """Seal the exact selected scope and still-closed future-target boundary."""

    return PrivateResearchScopeSeal._create(
        assessment_bytes=license_assessment_bytes,
        transfer_target_bytes=transfer_target_bytes,
        token=_SCOPE_FACTORY_TOKEN,
    )
