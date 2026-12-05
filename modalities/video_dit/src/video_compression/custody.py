"""Canonical byte receipts and blinded-bank custody.

The seal is intentionally boring.  Canonical JSON bytes, strict key sets, and
SHA-256 make accidental drift visible.  HMAC commitments keep held-out prompts
out of the development tree while still binding an independent custodian to
their exact normalized text and settings.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import hmac
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SEAL_SCHEMA = "video-compression-seal/v1"
BANK_SCHEMA = "video-compression-evaluation-bank/v1"
PUBLIC_BANK_SCHEMA = "video-compression-public-prompt-bank/v1"
HELDOUT_MATERIALIZATION_SCHEMA = "video-compression-heldout-materialization/v1"
HELDOUT_ROSTER_SCHEMA = "video-compression-heldout-roster/v1"
MATERIALIZED_HELDOUT_SCHEMA = "video-compression-materialized-heldout-bank/v1"
VF001_MASTER_SEED = 890_735
VF001_SEED_REPLICATES = 2
VF001_SEED_DERIVATION = "sha256(master_seed,prompt_id,replicate_index)-63bit"
REQUIRED_STRATA = frozenset(
    {
        "identity_persistence",
        "articulated_motion",
        "camera_parallax",
        "multi_agent_occlusion",
        "fine_prompt_detail",
        "long_temporal_dependence",
        "material_physics",
        "moving_high_frequency_texture",
    }
)


class CustodyError(ValueError):
    pass


_VALIDATED_HELDOUT_BANK_TOKEN = object()


class ValidatedHeldoutBank:
    """Immutable result of external-roster and custodian-HMAC verification."""

    __slots__ = (
        "_bank_bytes",
        "_public_prompt_bank_bytes",
        "_prompt_sha256_by_id_bytes",
        "_normalized_prompt_sha256_by_id_bytes",
        "bank_sha256",
        "public_prompt_bank_sha256",
        "roster_projection_sha256",
        "receipt_sha256",
        "_sealed",
    )

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("validated held-out bank is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        bank: Mapping[str, Any],
        *,
        public_prompt_bank: Mapping[str, Any],
        roster_projection_sha256: str,
        verified_prompt_sha256_by_id: Mapping[str, str],
        verified_normalized_prompt_sha256_by_id: Mapping[str, str],
        _token: object,
    ) -> None:
        if _token is not _VALIDATED_HELDOUT_BANK_TOKEN:
            raise CustodyError("validated held-out bank must come from the custody verifier")
        self._bank_bytes = canonical_json_bytes(bank)
        self.bank_sha256 = hashlib.sha256(self._bank_bytes).hexdigest()
        self._public_prompt_bank_bytes = canonical_json_bytes(
            validate_public_prompt_bank(public_prompt_bank)
        )
        self.public_prompt_bank_sha256 = hashlib.sha256(
            self._public_prompt_bank_bytes
        ).hexdigest()
        self.roster_projection_sha256 = require_sha256(
            roster_projection_sha256, "validated held-out roster"
        )
        prompt_sha256_by_id = {
            str(prompt_id): require_sha256(digest, "verified held-out raw prompt")
            for prompt_id, digest in verified_prompt_sha256_by_id.items()
        }
        normalized_prompt_sha256_by_id = {
            str(prompt_id): require_sha256(
                digest, "verified held-out normalized prompt"
            )
            for prompt_id, digest in verified_normalized_prompt_sha256_by_id.items()
        }
        expected_prompt_ids = {
            row["prompt_id"] for row in parse_canonical_json(self._bank_bytes)["commitments"]
        }
        if (
            set(prompt_sha256_by_id) != expected_prompt_ids
            or set(normalized_prompt_sha256_by_id) != expected_prompt_ids
        ):
            raise CustodyError("verified prompt hashes crossed the held-out commitments")
        if len(set(prompt_sha256_by_id.values())) != len(expected_prompt_ids):
            raise CustodyError("authenticated raw held-out prompts must be unique")
        if len(set(normalized_prompt_sha256_by_id.values())) != len(expected_prompt_ids):
            raise CustodyError("authenticated normalized held-out prompts must be unique")
        public_normalized_prompt_hashes = {
            hashlib.sha256(normalize_prompt(row["prompt"]).encode("utf-8")).hexdigest()
            for rows in parse_canonical_json(self._public_prompt_bank_bytes)[
                "partitions"
            ].values()
            for row in rows
        }
        if set(normalized_prompt_sha256_by_id.values()) & public_normalized_prompt_hashes:
            raise CustodyError(
                "authenticated normalized held-out prompt crosses the public bank"
            )
        self._prompt_sha256_by_id_bytes = canonical_json_bytes(prompt_sha256_by_id)
        self._normalized_prompt_sha256_by_id_bytes = canonical_json_bytes(
            normalized_prompt_sha256_by_id
        )
        self.receipt_sha256 = canonical_sha256(
            {
                "bank_sha256": self.bank_sha256,
                "commitment_verification": "custodian_hmac_verified",
                "public_prompt_bank_sha256": self.public_prompt_bank_sha256,
                "roster_projection_sha256": self.roster_projection_sha256,
                "verified_raw_prompt_sha256_map_sha256": hashlib.sha256(
                    self._prompt_sha256_by_id_bytes
                ).hexdigest(),
                "verified_normalized_prompt_sha256_map_sha256": hashlib.sha256(
                    self._normalized_prompt_sha256_by_id_bytes
                ).hexdigest(),
            }
        )
        self._sealed = True

    @property
    def bank(self) -> Mapping[str, Any]:
        return parse_canonical_json(self._bank_bytes)

    @property
    def public_prompt_bank(self) -> Mapping[str, Any]:
        return parse_canonical_json(self._public_prompt_bank_bytes)

    @property
    def prompt_sha256_by_id(self) -> Mapping[str, str]:
        """Private-custody raw prompt hashes authenticated during HMAC replay."""

        return parse_canonical_json(self._prompt_sha256_by_id_bytes)

    @property
    def normalized_prompt_sha256_by_id(self) -> Mapping[str, str]:
        """Private-custody normalized prompt hashes authenticated during replay."""

        return parse_canonical_json(self._normalized_prompt_sha256_by_id_bytes)

    def assert_integrity(self) -> None:
        """Recompute every non-secret internal join before decisive use."""

        bank = parse_canonical_json(self._bank_bytes)
        public_prompt_bank = parse_canonical_json(self._public_prompt_bank_bytes)
        validate_public_prompt_bank(public_prompt_bank)
        prompt_sha256_by_id = parse_canonical_json(self._prompt_sha256_by_id_bytes)
        normalized_prompt_sha256_by_id = parse_canonical_json(
            self._normalized_prompt_sha256_by_id_bytes
        )
        bank_sha256 = hashlib.sha256(self._bank_bytes).hexdigest()
        if bank_sha256 != self.bank_sha256:
            raise CustodyError("validated held-out bank bytes crossed their digest")
        public_prompt_bank_sha256 = hashlib.sha256(
            self._public_prompt_bank_bytes
        ).hexdigest()
        if public_prompt_bank_sha256 != self.public_prompt_bank_sha256:
            raise CustodyError("validated public prompt bank crossed its digest")
        if canonical_sha256(bank["roster"]) != self.roster_projection_sha256:
            raise CustodyError("validated held-out roster bytes crossed their digest")
        expected_prompt_ids = {row["prompt_id"] for row in bank["commitments"]}
        if (
            set(prompt_sha256_by_id) != expected_prompt_ids
            or set(normalized_prompt_sha256_by_id) != expected_prompt_ids
        ):
            raise CustodyError("validated held-out prompt map crossed its roster")
        if len(set(prompt_sha256_by_id.values())) != len(expected_prompt_ids):
            raise CustodyError("validated raw held-out prompt map contains duplicates")
        if len(set(normalized_prompt_sha256_by_id.values())) != len(expected_prompt_ids):
            raise CustodyError("validated normalized held-out prompt map contains duplicates")
        public_normalized_prompt_hashes = {
            hashlib.sha256(normalize_prompt(row["prompt"]).encode("utf-8")).hexdigest()
            for rows in public_prompt_bank["partitions"].values()
            for row in rows
        }
        if set(normalized_prompt_sha256_by_id.values()) & public_normalized_prompt_hashes:
            raise CustodyError(
                "validated normalized held-out prompt crosses the public bank"
            )
        expected_receipt = canonical_sha256(
            {
                "bank_sha256": bank_sha256,
                "commitment_verification": "custodian_hmac_verified",
                "public_prompt_bank_sha256": public_prompt_bank_sha256,
                "roster_projection_sha256": self.roster_projection_sha256,
                "verified_raw_prompt_sha256_map_sha256": hashlib.sha256(
                    self._prompt_sha256_by_id_bytes
                ).hexdigest(),
                "verified_normalized_prompt_sha256_map_sha256": hashlib.sha256(
                    self._normalized_prompt_sha256_by_id_bytes
                ).hexdigest(),
            }
        )
        if expected_receipt != self.receipt_sha256:
            raise CustodyError("validated held-out capability receipt crossed")


def require_sha256(value: Any, label: str) -> str:
    text = str(value)
    if len(text) != 64 or text.lower() != text:
        raise CustodyError(f"{label} must be lowercase SHA-256")
    try:
        decoded = bytes.fromhex(text)
    except ValueError as exc:
        raise CustodyError(f"{label} must be lowercase SHA-256") from exc
    if decoded.hex() != text:
        raise CustodyError(f"{label} must be lowercase SHA-256")
    return text


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise CustodyError("non-finite floats are forbidden in custody records")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise CustodyError(f"unsupported custody value: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            _jsonable(value),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seal(payload: Any, *, payload_schema: str) -> dict[str, Any]:
    projection = {
        "payload": _jsonable(payload),
        "payload_schema": str(payload_schema),
        "seal_schema": SEAL_SCHEMA,
    }
    return {**projection, "seal_sha256": canonical_sha256(projection)}


def verify_seal(value: Any, *, expected_payload_schema: str | None = None) -> Any:
    if not isinstance(value, Mapping):
        raise CustodyError("seal must be an object")
    required = {"payload", "payload_schema", "seal_schema", "seal_sha256"}
    if set(value) != required:
        raise CustodyError("seal keys drifted")
    if value["seal_schema"] != SEAL_SCHEMA:
        raise CustodyError("seal schema drifted")
    if expected_payload_schema is not None and value["payload_schema"] != expected_payload_schema:
        raise CustodyError("payload schema drifted")
    projection = {key: value[key] for key in required - {"seal_sha256"}}
    supplied_digest = require_sha256(value["seal_sha256"], "seal digest")
    if not hmac.compare_digest(supplied_digest, canonical_sha256(projection)):
        raise CustodyError("seal digest crossed")
    return value["payload"]


def _reject_duplicate_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CustodyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_canonical_json(data: bytes) -> Any:
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                CustodyError(f"non-finite JSON token: {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CustodyError("invalid UTF-8 JSON") from exc
    if data != canonical_json_bytes(value):
        raise CustodyError("JSON bytes are not canonical")
    return value


def load_canonical_json(path: str | Path, *, root: str | Path | None = None) -> Any:
    target = Path(path)
    if root is None:
        linked = target.is_symlink()
    else:
        root_path = Path(root).resolve()
        try:
            relative = target.absolute().relative_to(root_path)
        except ValueError as exc:
            raise CustodyError("canonical JSON path escapes root") from exc
        cursor = root_path
        linked = False
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                linked = True
                break
    if linked:
        raise CustodyError("canonical JSON path may not be a symlink")
    return parse_canonical_json(target.read_bytes())


def write_exclusive(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as handle:
            handle.write(canonical_json_bytes(value))
    except FileExistsError as exc:
        raise CustodyError(f"refusing to overwrite custody artifact: {target}") from exc


def normalize_prompt(prompt: str) -> str:
    normalized = " ".join(str(prompt).replace("\r\n", "\n").split())
    if not normalized:
        raise CustodyError("prompt must not be empty")
    return normalized


def heldout_prompt_commitment(
    secret: bytes,
    *,
    prompt_id: str,
    prompt: str,
    stratum: str,
    roster_projection: Mapping[str, Any],
) -> str:
    if not isinstance(secret, (bytes, bytearray)) or len(secret) < 32:
        raise CustodyError("held-out HMAC secret must contain at least 32 bytes")
    if type(prompt) is not str or type(prompt_id) is not str or not prompt_id:
        raise CustodyError("held-out prompt/id must be non-empty text")
    raw_prompt = prompt.encode("utf-8")
    if not isinstance(roster_projection, Mapping):
        raise CustodyError("held-out roster projection is malformed")
    required_roster_keys = {
        "evaluator_contract_sha256",
        "master_seed",
        "partition_id",
        "rubric_sha256",
        "schema_version",
        "seed_derivation",
        "seed_replicates",
        "settings_sha256",
        "slots",
    }
    if set(roster_projection) != required_roster_keys:
        raise CustodyError("held-out roster projection keys drifted")
    rebuilt = heldout_roster_projection(
        roster_projection["slots"],
        settings_sha256=roster_projection["settings_sha256"],
        evaluator_contract_sha256=roster_projection["evaluator_contract_sha256"],
        rubric_sha256=roster_projection["rubric_sha256"],
        master_seed=roster_projection["master_seed"],
        seed_replicates=roster_projection["seed_replicates"],
        seed_derivation=roster_projection["seed_derivation"],
    )
    if dict(roster_projection) != rebuilt:
        raise CustodyError("held-out roster projection values drifted")
    if {"prompt_id": str(prompt_id), "stratum": stratum} not in rebuilt["slots"]:
        raise CustodyError("held-out commitment address is absent from the frozen roster")
    payload = {
        "evaluator_contract_sha256": require_sha256(
            rebuilt["evaluator_contract_sha256"], "evaluator contract"
        ),
        "master_seed": rebuilt["master_seed"],
        "normalized_prompt_sha256": hashlib.sha256(
            normalize_prompt(prompt).encode("utf-8")
        ).hexdigest(),
        "partition_id": rebuilt["partition_id"],
        "prompt_id": str(prompt_id),
        "raw_prompt_sha256": hashlib.sha256(raw_prompt).hexdigest(),
        "roster_projection_sha256": canonical_sha256(rebuilt),
        "rubric_sha256": rebuilt["rubric_sha256"],
        "seed_derivation": rebuilt["seed_derivation"],
        "seed_replicates": rebuilt["seed_replicates"],
        "settings_sha256": rebuilt["settings_sha256"],
        "stratum": stratum,
    }
    return hmac.new(secret, canonical_json_bytes(payload), hashlib.sha256).hexdigest()


def heldout_roster_projection(
    slots: Sequence[Mapping[str, Any]],
    *,
    settings_sha256: str,
    evaluator_contract_sha256: str,
    rubric_sha256: str,
    master_seed: int = VF001_MASTER_SEED,
    seed_replicates: int = VF001_SEED_REPLICATES,
    seed_derivation: str = VF001_SEED_DERIVATION,
) -> dict[str, Any]:
    """Build the non-circular roster/config projection sealed before HMACs."""

    if master_seed != VF001_MASTER_SEED or seed_replicates != VF001_SEED_REPLICATES:
        raise CustodyError("held-out roster seed law drifted")
    if seed_derivation != VF001_SEED_DERIVATION:
        raise CustodyError("held-out roster seed derivation drifted")
    normalized_slots = []
    ids: set[str] = set()
    strata_counts = {stratum: 0 for stratum in REQUIRED_STRATA}
    if len(slots) != 16:
        raise CustodyError("held-out roster needs exactly 16 prompt groups")
    for row in slots:
        if not isinstance(row, Mapping) or set(row) != {"prompt_id", "stratum"}:
            raise CustodyError("held-out roster slot keys drifted")
        prompt_id = row["prompt_id"]
        stratum = row["stratum"]
        if (
            type(prompt_id) is not str
            or type(stratum) is not str
            or not prompt_id
            or prompt_id in ids
            or stratum not in strata_counts
        ):
            raise CustodyError("held-out roster identity/stratum is invalid")
        ids.add(prompt_id)
        strata_counts[stratum] += 1
        normalized_slots.append({"prompt_id": prompt_id, "stratum": stratum})
    if any(count != 2 for count in strata_counts.values()):
        raise CustodyError("held-out roster needs two prompt groups per stratum")
    normalized_slots.sort(key=lambda row: row["prompt_id"])
    return {
        "evaluator_contract_sha256": require_sha256(
            evaluator_contract_sha256, "evaluator contract"
        ),
        "master_seed": master_seed,
        "partition_id": "heldout",
        "rubric_sha256": require_sha256(rubric_sha256, "held-out rubric"),
        "schema_version": HELDOUT_ROSTER_SCHEMA,
        "seed_derivation": seed_derivation,
        "seed_replicates": seed_replicates,
        "settings_sha256": require_sha256(settings_sha256, "settings digest"),
        "slots": normalized_slots,
    }


def validate_materialized_heldout_bank(
    bank: Mapping[str, Any],
    *,
    public_prompt_bank: Mapping[str, Any],
    expected_public_prompt_bank_sha256: str,
    expected_roster_projection: Mapping[str, Any],
    expected_roster_projection_sha256: str,
    private_prompt_texts: Mapping[str, str],
    hmac_secret: bytes,
) -> ValidatedHeldoutBank:
    """Replay exact private prompt bytes against the frozen custodian HMACs.

    The verifier is deliberately not caller-injected: this function itself
    recomputes every commitment and both prompt hashes from the retained secret
    and exact private prompt mapping.
    """

    if not isinstance(public_prompt_bank, Mapping):
        raise CustodyError("materialized bank needs the authenticated public prompt bank")
    validated_public_prompt_bank = validate_public_prompt_bank(public_prompt_bank)
    expected_public_digest = require_sha256(
        expected_public_prompt_bank_sha256, "external public prompt bank"
    )
    if canonical_sha256(validated_public_prompt_bank) != expected_public_digest:
        raise CustodyError("external public prompt bank receipt crossed")
    public_normalized_prompt_hashes = {
        hashlib.sha256(normalize_prompt(row["prompt"]).encode("utf-8")).hexdigest()
        for rows in validated_public_prompt_bank["partitions"].values()
        for row in rows
    }

    required = {"commitments", "roster", "roster_projection_sha256", "schema_version"}
    if set(bank) != required or bank.get("schema_version") != MATERIALIZED_HELDOUT_SCHEMA:
        raise CustodyError("materialized held-out bank schema or keys drifted")
    roster = bank["roster"]
    if not isinstance(roster, Mapping):
        raise CustodyError("materialized held-out roster is malformed")
    expected_roster_keys = {
        "evaluator_contract_sha256",
        "master_seed",
        "partition_id",
        "rubric_sha256",
        "schema_version",
        "seed_derivation",
        "seed_replicates",
        "settings_sha256",
        "slots",
    }
    if set(roster) != expected_roster_keys:
        raise CustodyError("materialized held-out roster keys drifted")
    rebuilt = heldout_roster_projection(
        roster["slots"],
        settings_sha256=roster["settings_sha256"],
        evaluator_contract_sha256=roster["evaluator_contract_sha256"],
        rubric_sha256=roster["rubric_sha256"],
        master_seed=roster["master_seed"],
        seed_replicates=roster["seed_replicates"],
        seed_derivation=roster["seed_derivation"],
    )
    if dict(roster) != rebuilt:
        raise CustodyError("materialized held-out roster values drifted")
    if (
        not isinstance(expected_roster_projection, Mapping)
        or set(expected_roster_projection) != expected_roster_keys
    ):
        raise CustodyError("external held-out roster projection is malformed")
    expected_projection = heldout_roster_projection(
        expected_roster_projection["slots"],
        settings_sha256=expected_roster_projection["settings_sha256"],
        evaluator_contract_sha256=expected_roster_projection["evaluator_contract_sha256"],
        rubric_sha256=expected_roster_projection["rubric_sha256"],
        master_seed=expected_roster_projection["master_seed"],
        seed_replicates=expected_roster_projection["seed_replicates"],
        seed_derivation=expected_roster_projection["seed_derivation"],
    )
    expected_digest = require_sha256(
        expected_roster_projection_sha256, "external held-out roster projection"
    )
    if dict(expected_roster_projection) != expected_projection or canonical_sha256(
        expected_projection
    ) != expected_digest:
        raise CustodyError("external held-out roster projection receipt crossed")
    if rebuilt != expected_projection:
        raise CustodyError("materialized roster crossed the externally frozen projection")
    if not isinstance(private_prompt_texts, Mapping):
        raise CustodyError("materialized bank needs exact private prompt texts")
    prompt_texts = dict(private_prompt_texts)
    expected_prompt_ids = {row["prompt_id"] for row in rebuilt["slots"]}
    if set(prompt_texts) != expected_prompt_ids or any(
        type(prompt) is not str or not prompt
        for prompt in prompt_texts.values()
    ):
        raise CustodyError("private prompt texts crossed the frozen held-out roster")
    if not isinstance(hmac_secret, (bytes, bytearray)) or len(hmac_secret) < 32:
        raise CustodyError("held-out HMAC secret must contain at least 32 bytes")
    retained_hmac_secret = bytes(hmac_secret)
    projection_sha256 = require_sha256(
        bank["roster_projection_sha256"], "held-out roster projection"
    )
    if projection_sha256 != canonical_sha256(rebuilt):
        raise CustodyError("held-out roster projection digest crossed")
    commitments = bank["commitments"]
    if not isinstance(commitments, list) or len(commitments) != 16:
        raise CustodyError("materialized bank needs exactly 16 commitments")
    rows = {}
    hmacs = set()
    prompt_sha256_by_id = {}
    normalized_prompt_sha256_by_id = {}
    raw_prompt_hashes = set()
    normalized_prompt_hashes = set()
    for row in commitments:
        if not isinstance(row, Mapping) or set(row) != {
            "prompt_hmac_sha256",
            "prompt_id",
            "stratum",
        }:
            raise CustodyError("materialized commitment keys drifted")
        prompt_id = row["prompt_id"]
        if type(prompt_id) is not str or type(row["stratum"]) is not str:
            raise CustodyError("materialized commitment address must be text")
        if prompt_id in rows:
            raise CustodyError("materialized commitment id is duplicated")
        digest = require_sha256(row["prompt_hmac_sha256"], "held-out prompt commitment")
        if digest in hmacs:
            raise CustodyError("materialized prompt commitments must be unique")
        prompt = prompt_texts.get(prompt_id)
        if prompt is None:
            raise CustodyError("private prompt texts crossed the frozen held-out roster")
        try:
            expected_commitment = heldout_prompt_commitment(
                retained_hmac_secret,
                prompt_id=prompt_id,
                prompt=prompt,
                stratum=row["stratum"],
                roster_projection=rebuilt,
            )
        except CustodyError as exc:
            raise CustodyError("custodian HMAC verification failed") from exc
        if not hmac.compare_digest(expected_commitment, digest):
            raise CustodyError("custodian HMAC verification failed")
        raw_prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        normalized_prompt_sha256 = hashlib.sha256(
            normalize_prompt(prompt).encode("utf-8")
        ).hexdigest()
        if raw_prompt_sha256 in raw_prompt_hashes:
            raise CustodyError("authenticated raw held-out prompts must be unique")
        if normalized_prompt_sha256 in normalized_prompt_hashes:
            raise CustodyError("authenticated normalized held-out prompts must be unique")
        if normalized_prompt_sha256 in public_normalized_prompt_hashes:
            raise CustodyError(
                "authenticated normalized held-out prompt crosses the public bank"
            )
        prompt_sha256_by_id[prompt_id] = raw_prompt_sha256
        normalized_prompt_sha256_by_id[prompt_id] = normalized_prompt_sha256
        raw_prompt_hashes.add(raw_prompt_sha256)
        normalized_prompt_hashes.add(normalized_prompt_sha256)
        hmacs.add(digest)
        rows[prompt_id] = row["stratum"]
    if rows != {row["prompt_id"]: row["stratum"] for row in rebuilt["slots"]}:
        raise CustodyError("materialized commitments crossed the frozen roster")
    return ValidatedHeldoutBank(
        bank,
        public_prompt_bank=validated_public_prompt_bank,
        roster_projection_sha256=expected_digest,
        verified_prompt_sha256_by_id=prompt_sha256_by_id,
        verified_normalized_prompt_sha256_by_id=normalized_prompt_sha256_by_id,
        _token=_VALIDATED_HELDOUT_BANK_TOKEN,
    )


def derive_case_seed(master_seed: int, prompt_id: str, replicate_index: int) -> int:
    if type(master_seed) is not int or master_seed < 0:
        raise CustodyError("master_seed must be a non-negative integer")
    if type(replicate_index) is not int or replicate_index < 0:
        raise CustodyError("replicate_index must be a non-negative integer")
    payload = canonical_json_bytes(
        {
            "master_seed": master_seed,
            "prompt_id": str(prompt_id),
            "replicate_index": replicate_index,
        }
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def validate_bank_manifest(bank: Mapping[str, Any]) -> Mapping[str, Any]:
    required = {
        "schema_version",
        "settings_sha256",
        "development",
        "calibration",
        "heldout_commitments",
        "seed_replicates",
    }
    if set(bank) != required or bank.get("schema_version") != BANK_SCHEMA:
        raise CustodyError("evaluation-bank schema or keys drifted")
    if bank["seed_replicates"] != VF001_SEED_REPLICATES:
        raise CustodyError("VF-001 evaluation bank freezes exactly two seed replicates")
    require_sha256(bank["settings_sha256"], "settings digest")

    partitions: dict[str, list[Mapping[str, Any]]] = {}
    for name in ("development", "calibration", "heldout_commitments"):
        rows = bank[name]
        if not isinstance(rows, list) or not rows:
            raise CustodyError(f"{name} must be a non-empty list")
        partitions[name] = rows

    ids: dict[str, set[str]] = {}
    for name, rows in partitions.items():
        ids[name] = set()
        for row in rows:
            if not isinstance(row, Mapping) or "prompt_id" not in row:
                raise CustodyError(f"{name} row lacks prompt_id")
            prompt_id = row["prompt_id"]
            if type(prompt_id) is not str or not prompt_id:
                raise CustodyError(f"{name} prompt_id must be non-empty text")
            if prompt_id in ids[name]:
                raise CustodyError(f"duplicate prompt id in {name}")
            ids[name].add(prompt_id)

    if any(ids[left] & ids[right] for left, right in (
        ("development", "calibration"),
        ("development", "heldout_commitments"),
        ("calibration", "heldout_commitments"),
    )):
        raise CustodyError("prompt ids cross evaluation partitions")

    for row in partitions["heldout_commitments"]:
        if set(row) != {"prompt_id", "prompt_hmac_sha256", "stratum"}:
            raise CustodyError("held-out rows may contain commitments, never prompt text")
        if row["stratum"] not in REQUIRED_STRATA:
            raise CustodyError("held-out commitment stratum is invalid")
        require_sha256(row["prompt_hmac_sha256"], "held-out prompt commitment")
    return bank


def validate_public_prompt_bank(bank: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the exact committed development/Calibration-A/B schema."""

    required = {
        "baseline_contract",
        "master_seed",
        "partitions",
        "schema_version",
        "seed_replicates_per_group",
        "settings_status",
    }
    if set(bank) != required or bank.get("schema_version") != PUBLIC_BANK_SCHEMA:
        raise CustodyError("public prompt-bank schema or keys drifted")
    if bank["master_seed"] != VF001_MASTER_SEED:
        raise CustodyError("public bank master seed drifted")
    if (
        bank["baseline_contract"] != "B0-candidate-v2"
        or bank["settings_status"] != "B0_candidate_requires_sampler_receipt"
    ):
        raise CustodyError("public bank baseline/settings contract drifted")
    if bank["seed_replicates_per_group"] != 2:
        raise CustodyError("public bank freezes two seed replicates per group")
    partitions = bank["partitions"]
    expected_counts = {"development": 8, "calibration_a": 9, "calibration_b": 8}
    if not isinstance(partitions, Mapping) or set(partitions) != set(expected_counts):
        raise CustodyError("public prompt partitions drifted")
    all_ids: set[str] = set()
    all_prompts: set[str] = set()
    for name, count in expected_counts.items():
        rows = partitions[name]
        if not isinstance(rows, list) or len(rows) != count:
            raise CustodyError(f"{name} prompt-group count drifted")
        strata: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"prompt", "prompt_id", "stratum"}:
                raise CustodyError(f"{name} prompt row keys drifted")
            if type(row["prompt"]) is not str:
                raise CustodyError("public prompt text must be UTF-8 JSON text")
            prompt_id = row["prompt_id"]
            prompt = normalize_prompt(row["prompt"])
            stratum = row["stratum"]
            if (
                type(prompt_id) is not str
                or type(stratum) is not str
                or not prompt_id
                or prompt_id in all_ids
                or prompt in all_prompts
            ):
                raise CustodyError("public prompt id/text duplicates or crosses partitions")
            if stratum not in REQUIRED_STRATA:
                raise CustodyError("public prompt stratum is invalid")
            all_ids.add(prompt_id)
            all_prompts.add(prompt)
            strata.add(stratum)
        if strata != set(REQUIRED_STRATA):
            raise CustodyError(f"{name} does not cover every frozen stratum")
    return bank


def validate_heldout_materialization(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the public, deliberately unmaterialized held-out slot contract."""

    required = {
        "commitment",
        "materialized",
        "materialized_bank_schema",
        "master_seed",
        "minimum_prompt_groups",
        "required_strata",
        "roster_projection_status",
        "schema_version",
        "seed_derivation",
        "seed_replicates_per_group",
        "slots",
        "status",
    }
    if set(manifest) != required or manifest.get("schema_version") != HELDOUT_MATERIALIZATION_SCHEMA:
        raise CustodyError("held-out materialization schema or keys drifted")
    if manifest["materialized"] is not False or manifest["status"] != "BLOCKED_PENDING_INDEPENDENT_CUSTODIAN":
        raise CustodyError("development tree may contain only an unmaterialized held-out contract")
    if manifest["materialized_bank_schema"] != MATERIALIZED_HELDOUT_SCHEMA or manifest[
        "roster_projection_status"
    ] != "PENDING_SETTINGS_EVALUATOR_RUBRIC_SEAL":
        raise CustodyError("held-out materialization/roster contract drifted")
    if (
        manifest["minimum_prompt_groups"] != 16
        or manifest["seed_replicates_per_group"] != VF001_SEED_REPLICATES
        or manifest["master_seed"] != VF001_MASTER_SEED
        or manifest["seed_derivation"] != VF001_SEED_DERIVATION
    ):
        raise CustodyError("held-out count/replicate law drifted")
    commitment = manifest["commitment"]
    expected_payload_fields = [
        "evaluator_contract_sha256",
        "master_seed",
        "normalized_prompt_sha256",
        "partition_id",
        "prompt_id",
        "raw_prompt_sha256",
        "roster_projection_sha256",
        "rubric_sha256",
        "seed_derivation",
        "seed_replicates",
        "settings_sha256",
        "stratum",
    ]
    if commitment != {
        "algorithm": "HMAC-SHA256",
        "minimum_secret_bytes": 32,
        "payload_fields": expected_payload_fields,
        "secret_location": "independent_custodian_only",
    }:
        raise CustodyError("held-out commitment law drifted")
    if set(manifest["required_strata"]) != set(REQUIRED_STRATA):
        raise CustodyError("held-out strata drifted")
    slots = manifest["slots"]
    if not isinstance(slots, list) or len(slots) != 16:
        raise CustodyError("held-out slot count drifted")
    ids: set[str] = set()
    counts = {stratum: 0 for stratum in REQUIRED_STRATA}
    for row in slots:
        if not isinstance(row, Mapping) or set(row) != {"prompt_id", "stratum"}:
            raise CustodyError("held-out slot leaked or drifted")
        prompt_id = row["prompt_id"]
        stratum = row["stratum"]
        if (
            type(prompt_id) is not str
            or type(stratum) is not str
            or not prompt_id
            or prompt_id in ids
            or stratum not in counts
        ):
            raise CustodyError("held-out slot identity is invalid")
        ids.add(prompt_id)
        counts[stratum] += 1
    if any(count != 2 for count in counts.values()):
        raise CustodyError("held-out slots need two groups per stratum")
    return manifest


def source_receipt(paths: Iterable[str | Path], *, root: str | Path) -> dict[str, Any]:
    root_input = Path(root).absolute()
    if root_input.is_symlink():
        raise CustodyError("receipt root may not be a symlink")
    root_path = root_input.resolve()
    rows = []
    candidates = tuple(Path(path) for path in paths)
    resolved_candidates = []
    for path in candidates:
        absolute = path.absolute()
        try:
            relative_input = absolute.relative_to(root_input)
        except ValueError as exc:
            raise CustodyError("receipt path escapes root") from exc
        cursor = root_input
        for part in relative_input.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise CustodyError("receipt input may not contain a symlink")
        resolved_candidates.append(absolute.resolve())
    for item in sorted(resolved_candidates, key=str):
        try:
            relative = item.relative_to(root_path).as_posix()
        except ValueError as exc:
            raise CustodyError("receipt path escapes root") from exc
        if not item.is_file():
            raise CustodyError(f"receipt input is not a file: {relative}")
        rows.append({"path": relative, "bytes": item.stat().st_size, "sha256": file_sha256(item)})
    return seal({"files": rows}, payload_schema="video-compression-source-receipt/v1")
