import hashlib
import json
from pathlib import Path

import pytest

from video_compression.custody import (
    BANK_SCHEMA,
    CustodyError,
    canonical_json_bytes,
    canonical_sha256,
    derive_case_seed,
    heldout_prompt_commitment,
    heldout_roster_projection,
    load_canonical_json,
    normalize_prompt,
    parse_canonical_json,
    seal,
    source_receipt,
    validate_bank_manifest,
    validate_heldout_materialization,
    validate_materialized_heldout_bank,
    validate_public_prompt_bank,
    verify_seal,
    write_exclusive,
)


def test_seal_and_canonical_bytes_fail_closed(tmp_path):
    value = seal({"z": 1, "a": [2, 3]}, payload_schema="test/v1")
    assert verify_seal(value, expected_payload_schema="test/v1") == {"z": 1, "a": [2, 3]}
    crossed = dict(value)
    crossed["payload"] = {"z": 2, "a": [2, 3]}
    with pytest.raises(CustodyError, match="digest"):
        verify_seal(crossed)

    path = tmp_path / "receipt.json"
    write_exclusive(path, value)
    assert path.read_bytes() == canonical_json_bytes(value)
    with pytest.raises(CustodyError, match="overwrite"):
        write_exclusive(path, value)


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":1,"a":2}\n',
        b'{"a":NaN}\n',
        b'{ "a": 1 }\n',
        b'{"a":1}',
    ],
)
def test_noncanonical_duplicate_and_nonfinite_json_is_rejected(data):
    with pytest.raises(CustodyError):
        parse_canonical_json(data)


def _bank():
    return {
        "schema_version": BANK_SCHEMA,
        "settings_sha256": "a" * 64,
        "seed_replicates": 2,
        "development": [{"prompt_id": "dev-1", "prompt": "public"}],
        "calibration": [{"prompt_id": "cal-1", "prompt": "public"}],
        "heldout_commitments": [
            {
                "prompt_id": "held-1",
                "prompt_hmac_sha256": "b" * 64,
                "stratum": "articulated_motion",
            }
        ],
    }


def test_bank_rejects_heldout_leak_and_partition_crossing():
    assert validate_bank_manifest(_bank())["schema_version"] == BANK_SCHEMA
    leaked = _bank()
    leaked["heldout_commitments"][0]["prompt"] = "secret"
    with pytest.raises(CustodyError, match="never prompt text"):
        validate_bank_manifest(leaked)
    crossed = _bank()
    crossed["heldout_commitments"][0]["prompt_id"] = "dev-1"
    with pytest.raises(CustodyError, match="cross"):
        validate_bank_manifest(crossed)
    nonhex = _bank()
    nonhex["heldout_commitments"][0]["prompt_hmac_sha256"] = "g" * 64
    with pytest.raises(CustodyError, match="lowercase SHA-256"):
        validate_bank_manifest(nonhex)


def test_seed_and_hmac_are_order_addressed():
    one = derive_case_seed(89, "p-1", 0)
    assert one == derive_case_seed(89, "p-1", 0)
    assert one != derive_case_seed(89, "p-1", 1)
    key = bytes(range(32))
    roster = heldout_roster_projection(
        [
            {"prompt_id": f"held-{stratum}-{index}", "stratum": stratum}
            for stratum in sorted(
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
            for index in range(2)
        ],
        settings_sha256="c" * 64,
        evaluator_contract_sha256="e" * 64,
        rubric_sha256="f" * 64,
    )
    prompt_id = "held-articulated_motion-0"
    digest = heldout_prompt_commitment(
        key,
        prompt_id=prompt_id,
        prompt="  a  prompt\n",
        stratum="articulated_motion",
        roster_projection=roster,
    )
    assert len(digest) == 64
    crossed = heldout_prompt_commitment(
        key,
        prompt_id=prompt_id,
        prompt="a prompt\n",
        stratum="articulated_motion",
        roster_projection=roster,
    )
    assert crossed != digest  # raw UTF-8 bytes are bound, not merely normalized text.
    crossed_roster = dict(roster)
    crossed_roster["master_seed"] = 1
    with pytest.raises(CustodyError, match="seed law"):
        heldout_prompt_commitment(
            key,
            prompt_id=prompt_id,
            prompt="a prompt",
            stratum="articulated_motion",
            roster_projection=crossed_roster,
        )


def test_eventual_materialized_heldout_bank_is_exactly_rostered():
    root = Path(__file__).parents[1]
    manifest = json.loads((root / "custody" / "heldout_materialization.json").read_text())
    public_prompt_bank = json.loads(
        (root / "custody" / "public_prompt_bank.json").read_text()
    )
    public_prompt_bank_sha256 = canonical_sha256(public_prompt_bank)
    roster = heldout_roster_projection(
        manifest["slots"],
        settings_sha256="a" * 64,
        evaluator_contract_sha256="b" * 64,
        rubric_sha256="c" * 64,
    )
    secret = bytes(range(32))
    prompts = {row["prompt_id"]: f"hidden prompt {index}" for index, row in enumerate(roster["slots"])}

    def materialize(prompt_values):
        return {
            "commitments": [
                {
                    "prompt_hmac_sha256": heldout_prompt_commitment(
                        secret,
                        prompt_id=row["prompt_id"],
                        prompt=prompt_values[row["prompt_id"]],
                        stratum=row["stratum"],
                        roster_projection=roster,
                    ),
                    "prompt_id": row["prompt_id"],
                    "stratum": row["stratum"],
                }
                for row in roster["slots"]
            ],
            "roster": roster,
            "roster_projection_sha256": canonical_sha256(roster),
            "schema_version": "video-compression-materialized-heldout-bank/v1",
        }

    bank = materialize(prompts)

    validated = validate_materialized_heldout_bank(
        bank,
        public_prompt_bank=public_prompt_bank,
        expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
        expected_roster_projection=roster,
        expected_roster_projection_sha256=canonical_sha256(roster),
        private_prompt_texts=prompts,
        hmac_secret=secret,
    )
    assert validated.bank == bank and len(validated.receipt_sha256) == 64
    assert validated.prompt_sha256_by_id == {
        prompt_id: hashlib.sha256(prompt.encode()).hexdigest()
        for prompt_id, prompt in prompts.items()
    }
    assert validated.normalized_prompt_sha256_by_id == {
        prompt_id: hashlib.sha256(normalize_prompt(prompt).encode()).hexdigest()
        for prompt_id, prompt in prompts.items()
    }
    validated.assert_integrity()
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        validate_materialized_heldout_bank(
            bank,
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=prompts,
            hmac_secret=secret,
            commitment_verifier=lambda _row: True,
        )
    with pytest.raises(AttributeError, match="immutable"):
        validated.bank_sha256 = "f" * 64
    with pytest.raises(AttributeError, match="immutable"):
        validated.normalized_prompt_sha256_by_id = {}
    with pytest.raises(CustodyError, match="private prompt texts crossed"):
        validate_materialized_heldout_bank(
            bank,
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts={},
            hmac_secret=secret,
        )
    with pytest.raises(CustodyError, match="at least 32 bytes"):
        validate_materialized_heldout_bank(
            bank,
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=prompts,
            hmac_secret=b"too-short",
        )

    prompt_ids = [row["prompt_id"] for row in roster["slots"]]
    duplicated_raw = dict(prompts)
    duplicated_raw[prompt_ids[1]] = duplicated_raw[prompt_ids[0]]
    with pytest.raises(CustodyError, match="raw held-out prompts must be unique"):
        validate_materialized_heldout_bank(
            materialize(duplicated_raw),
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=duplicated_raw,
            hmac_secret=secret,
        )

    duplicated_normalized = dict(prompts)
    duplicated_normalized[prompt_ids[0]] = "same normalized prompt"
    duplicated_normalized[prompt_ids[1]] = "  same   normalized\nprompt  "
    with pytest.raises(CustodyError, match="normalized held-out prompts must be unique"):
        validate_materialized_heldout_bank(
            materialize(duplicated_normalized),
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=duplicated_normalized,
            hmac_secret=secret,
        )

    public_overlap = dict(prompts)
    public_prompt = public_prompt_bank["partitions"]["development"][0]["prompt"]
    public_overlap[prompt_ids[0]] = f"  {public_prompt.replace(' ', '   ')}\n"
    with pytest.raises(CustodyError, match="crosses the public bank"):
        validate_materialized_heldout_bank(
            materialize(public_overlap),
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=public_overlap,
            hmac_secret=secret,
        )
    self_chosen_public_bank = json.loads(json.dumps(public_prompt_bank))
    self_chosen_public_bank["partitions"]["development"][0]["prompt"] += " altered"
    with pytest.raises(CustodyError, match="external public prompt bank receipt crossed"):
        validate_materialized_heldout_bank(
            bank,
            public_prompt_bank=self_chosen_public_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=prompts,
            hmac_secret=secret,
        )
    crossed = json.loads(json.dumps(bank))
    crossed["commitments"][0]["stratum"] = "articulated_motion"
    with pytest.raises(CustodyError, match="verification failed|crossed"):
        validate_materialized_heldout_bank(
            crossed,
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=prompts,
            hmac_secret=secret,
        )
    self_chosen_roster = dict(roster)
    self_chosen_roster["settings_sha256"] = "d" * 64
    self_chosen_bank = json.loads(json.dumps(bank))
    self_chosen_bank["roster"] = self_chosen_roster
    self_chosen_bank["roster_projection_sha256"] = canonical_sha256(self_chosen_roster)
    with pytest.raises(CustodyError, match="externally frozen"):
        validate_materialized_heldout_bank(
            self_chosen_bank,
            public_prompt_bank=public_prompt_bank,
            expected_public_prompt_bank_sha256=public_prompt_bank_sha256,
            expected_roster_projection=roster,
            expected_roster_projection_sha256=canonical_sha256(roster),
            private_prompt_texts=prompts,
            hmac_secret=secret,
        )


def test_receipts_and_canonical_load_reject_symlinks(tmp_path):
    target = tmp_path / "target.json"
    target.write_bytes(canonical_json_bytes({"safe": True}))
    linked = tmp_path / "linked.json"
    linked.symlink_to(target)
    with pytest.raises(CustodyError, match="symlink"):
        load_canonical_json(linked)
    with pytest.raises(CustodyError, match="symlink"):
        source_receipt([linked], root=tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    (real / "nested.json").write_bytes(canonical_json_bytes({"safe": True}))
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real, target_is_directory=True)
    with pytest.raises(CustodyError, match="symlink"):
        source_receipt([linked_parent / "nested.json"], root=tmp_path)


def test_committed_bank_schemas_use_the_executable_validators():
    root = Path(__file__).parents[1]
    public = json.loads((root / "custody" / "public_prompt_bank.json").read_text())
    heldout = json.loads((root / "custody" / "heldout_materialization.json").read_text())
    assert validate_public_prompt_bank(public) is public
    assert validate_heldout_materialization(heldout) is heldout
