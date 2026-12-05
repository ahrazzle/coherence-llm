"""Dependency-locked, CPU-only runtime parity for Motif's sampler contract.

The public runner in this module executes the exact installed Diffusers
scheduler and APG implementation against tiny deterministic tensors.  It
never loads a checkpoint or invokes a transformer. The resulting receipt is
artifact-only; no local caller-process replay may mint readiness authority.

Torch, NumPy, Diffusers, Hub clients, and Transformers are deliberately absent
from module-level imports. Runtime dependencies are imported only after the
lock, interpreter, wheel archives, installed immutable members, offline
environment, and observation guards have been established.
"""

from __future__ import annotations

import base64
import builtins
from dataclasses import dataclass
import hashlib
import importlib
from importlib import metadata, util
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping
import zipfile

from .adapters.motif import (
    MOTIF_CHECKPOINT_REVISION,
    MOTIF_DIFFUSERS_REVISION,
    MOTIF_MODEL_ID,
)
from .custody import canonical_sha256, require_sha256


# Duplicated here as inert byte identities so importing this verifier cannot
# transitively execute NumPy through the static sampler module. The live replay
# imports that module only after wheel verification and checks every value.
F32_SEQUENCE_HASH_SCHEMA = (
    "raw-contiguous-ieee754-binary32-little-endian/no-prefix/v1"
)
MOTIF_MODEL_INDEX_BYTES = 559
MOTIF_MODEL_INDEX_SHA256 = (
    "00b8eb550ec9988567a56a9cde64389b2fc13923682f68d465bdc031b06385b1"
)
MOTIF_SCHEDULER_CONFIG_BYTES = 260
MOTIF_SCHEDULER_CONFIG_SHA256 = (
    "dfc7fba0096c3ae4a175f5ac5864567279a765e0aee60823da77b22bf5b69bc1"
)
MOTIF_GUIDER_CONFIG_BYTES = 406
MOTIF_GUIDER_CONFIG_SHA256 = (
    "5a6f00be62908979e4ba14f844fc07dbf974492784d79e637a5f5ddc6a96f6d9"
)
MOTIF_PIPELINE_SOURCE_BYTES = 36_117
MOTIF_PIPELINE_SOURCE_SHA256 = (
    "be75261dabbde21c027983b50742c71b8612519be47280dc382c47e593ecd113"
)
MOTIF_FLOW_MATCH_SOURCE_BYTES = 26_979
MOTIF_FLOW_MATCH_SOURCE_SHA256 = (
    "8b96f25a6170480fb02decb58904e026250d6d68be5de8a7b8785b4c721e9d80"
)
MOTIF_APG_SOURCE_BYTES = 10_595
MOTIF_APG_SOURCE_SHA256 = (
    "55eb631e9a50c1f8ade9239ab6f36426b48a7cb9314331729f6de5081e1458ce"
)
MOTIF_STEPS = 50
MOTIF_CALCULATED_MU = 19.767083333333332
MOTIF_TIMESTEPS_F32LE_SHA256 = (
    "31ebda467cc491a850ba78123f7ab57115fb5cd392162a5fc2c6159a007502fa"
)
MOTIF_SIGMAS_F32LE_SHA256 = (
    "666bc202916fd5391e9ee0fab7c1235f6114c0d4f83906e1e681b76d5fce9764"
)


SAMPLER_RUNTIME_PARITY_SCHEMA = "video-compression/motif-sampler-runtime-parity/v3"
SAMPLER_RUNTIME_PARITY_EVIDENCE = "dependency_locked_cpu_sampler_parity"
CPU_LOCK_SCHEMA = "pip-require-hashes/macos-arm64-cpython311/v1"
CPU_LOCK_SHA256 = "cc288e9d6d86280920ac6383dd16853cb90f160fb2dd0a4cb85358b667602883"
CPU_WHEEL_MANIFEST_SCHEMA = "video-compression/motif-sampler-wheel-manifest/v1"
CPU_WHEEL_MANIFEST_SHA256 = (
    "bad63b2e89f3eea476257511b6b5c9cf33b2b496b4f682e702d70fa301a7fb64"
)
PUBLIC_INPUTS_SHA256 = "2a1a67777103cc6517e7b99c8be4e3a70e47a72f912516aba08fb08d6d105fec"
PYTHON_EXECUTABLE_SHA256 = "6999015a1fc8a43b8fe5381135cd1b49b0349a77b9717fae9f92d58fd662a8ab"
SAMPLER_STATIC_RECEIPT_SHA256 = (
    "92e12d60a97fa5965a70ee9e860908abe31839ab6e24903a04ec617ad39b91cf"
)

GUIDER_UTILS_SOURCE_BYTES = 18_045
GUIDER_UTILS_SOURCE_SHA256 = "db55d3edee3edf7ab52ea3a610f9d4ce041684167c630fcac68aff9a0eab91d3"
APG_OUTPUT_TRACE_SHA256 = "cdf74c581410a67810e0b1f51cde6edba490a9ca07b58618499e35a83e3f9ecd"
APG_FINAL_MOMENTUM_SHA256 = "06050410c6d1030f9c89885819d604b6e60ceb23323fac4ace872abdaef1516f"
APG_BRANCH_TRACE_SHA256 = "0beb010516e7f594a4db2af369712dd209d7a4e98c45487c046bdb8b952f9775"
STUB_LATENT_TRACE_SHA256 = "c0c9e042dc7b2ec23fa5f7c1f5fb7d9cc0410bdee8fbbcbea271ddfbdfebeb6a"
STUB_FINAL_LATENT_SHA256 = "9a16efa6f65a32188880f7f453c83bd98b8d4df3075f941a61168d3a188b96b2"
APG_ORACLE_MAX_ABS_ERROR = 4.76837158203125e-07
TORCH_GENERATED_REMOTE_MODULE_BYTES = 2_355
TORCH_GENERATED_REMOTE_MODULE_SHA256 = (
    "8205b16956fb264841ecd8644784a0d157f87df79b17c16825dc1163433ce5d8"
)

_LOCK_LINE = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)==(?P<version>[^ ]+) "
    r"--hash=sha256:(?P<sha256>[0-9a-f]{64})$"
)
_WEIGHT_SUFFIXES = frozenset(
    {".bin", ".ckpt", ".gguf", ".pt", ".pth", ".safetensors"}
)
_RUNTIME_LIMITATIONS = (
    "macos_arm64_cpu_logic_parity_only",
    "no_checkpoint_artifact_supplied",
    "no_model_instantiation",
    "no_transformer_forward",
    "no_prompt_encoding",
    "no_latent_or_frame_decode",
    "no_quality_evaluation",
    "no_wall_clock_or_vram_claim",
    "python_guards_are_observation_telemetry_not_an_os_sandbox",
    "torch_import_precedes_accelerator_api_guards",
    "no_accelerator_execution_api_call_observed",
    "no_device_or_driver_attestation",
    "not_linux_cuda_or_gcp_substrate_parity",
    "no_same_user_concurrent_filesystem_mutation_resistance",
)
_EXPECTED_SOURCE_RECEIPTS = tuple(
    sorted(
        (
            (
                "diffusers/guiders/adaptive_projected_guidance.py",
                MOTIF_APG_SOURCE_BYTES,
                MOTIF_APG_SOURCE_SHA256,
            ),
            (
                "diffusers/guiders/guider_utils.py",
                GUIDER_UTILS_SOURCE_BYTES,
                GUIDER_UTILS_SOURCE_SHA256,
            ),
            (
                "diffusers/pipelines/motif_video/pipeline_motif_video.py",
                MOTIF_PIPELINE_SOURCE_BYTES,
                MOTIF_PIPELINE_SOURCE_SHA256,
            ),
            (
                "diffusers/schedulers/scheduling_flow_match_euler_discrete.py",
                MOTIF_FLOW_MATCH_SOURCE_BYTES,
                MOTIF_FLOW_MATCH_SOURCE_SHA256,
            ),
        )
    )
)
_EXPECTED_APG_PARAMETERS = (
    ("adaptive_projected_guidance_momentum", 0.1),
    ("adaptive_projected_guidance_norm_dim", (-1, -2, -4)),
    ("adaptive_projected_guidance_rescale", 12.0),
    ("enabled", True),
    ("eta", 1.0),
    ("guidance_rescale", 0.0),
    ("guidance_scale", 8.0),
    ("start", 0.0),
    ("stop", 1.0),
    ("use_original_formulation", True),
)
_EXPECTED_PUBLIC_IDENTITIES = {
    "guider/guider_config.json": (
        MOTIF_GUIDER_CONFIG_BYTES,
        MOTIF_GUIDER_CONFIG_SHA256,
    ),
    "model_index.json": (MOTIF_MODEL_INDEX_BYTES, MOTIF_MODEL_INDEX_SHA256),
    "scheduler/scheduler_config.json": (
        MOTIF_SCHEDULER_CONFIG_BYTES,
        MOTIF_SCHEDULER_CONFIG_SHA256,
    ),
}
_EXPECTED_PROGRAM_SOURCE_RELATIVE_PATHS = (
    "src/video_compression/__init__.py",
    "src/video_compression/adapters/__init__.py",
    "src/video_compression/adapters/base.py",
    "src/video_compression/adapters/motif.py",
    "src/video_compression/cases.py",
    "src/video_compression/contracts.py",
    "src/video_compression/custody.py",
    "src/video_compression/hooks.py",
    "src/video_compression/interventions.py",
    "src/video_compression/readiness.py",
    "src/video_compression/sampler_gate.py",
    "src/video_compression/sampler_parity.py",
)


class SamplerRuntimeParityError(ValueError):
    """The isolated runtime did not reproduce the frozen sampler contract."""


def _runtime_prefix() -> Path:
    """Return the invoked venv root without resolving its interpreter symlink."""

    return Path(sys.executable).absolute().parents[1]


def _canonical_distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _strict_json_object(raw: bytes, label: str) -> dict[str, Any]:
    if type(raw) is not bytes or not raw:
        raise TypeError(f"{label} must be exact non-empty bytes")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SamplerRuntimeParityError(f"{label} has duplicate key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                SamplerRuntimeParityError(f"{label} has non-finite value: {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SamplerRuntimeParityError(f"{label} is not strict UTF-8 JSON") from exc
    if type(value) is not dict:
        raise SamplerRuntimeParityError(f"{label} must be one JSON object")
    return value


def decode_public_sampler_inputs(receipt_bytes: bytes) -> dict[str, bytes]:
    """Recover and verify the three retained public config inputs."""

    if hashlib.sha256(receipt_bytes).hexdigest() != PUBLIC_INPUTS_SHA256:
        raise SamplerRuntimeParityError("public sampler input receipt bytes drifted")
    receipt = _strict_json_object(receipt_bytes, "public sampler input receipt")
    if (
        receipt.get("schema_version") != "video-compression/public-sampler-inputs/v1"
        or receipt.get("model_id") != MOTIF_MODEL_ID
        or receipt.get("checkpoint_revision") != MOTIF_CHECKPOINT_REVISION
    ):
        raise SamplerRuntimeParityError("public sampler input scope drifted")
    rows = receipt.get("files")
    if type(rows) is not list or len(rows) != len(_EXPECTED_PUBLIC_IDENTITIES):
        raise SamplerRuntimeParityError("public sampler input roster drifted")
    decoded: dict[str, bytes] = {}
    for row in rows:
        if type(row) is not dict or set(row) != {"base64", "bytes", "path", "sha256"}:
            raise SamplerRuntimeParityError("public sampler input row is malformed")
        path = row["path"]
        if path not in _EXPECTED_PUBLIC_IDENTITIES or path in decoded:
            raise SamplerRuntimeParityError("public sampler input path drifted")
        try:
            raw = base64.b64decode(row["base64"], validate=True)
        except (TypeError, ValueError) as exc:
            raise SamplerRuntimeParityError("public sampler input base64 drifted") from exc
        expected_size, expected_sha = _EXPECTED_PUBLIC_IDENTITIES[path]
        if (
            type(row["bytes"]) is not int
            or row["bytes"] != expected_size
            or row["sha256"] != expected_sha
            or len(raw) != expected_size
            or hashlib.sha256(raw).hexdigest() != expected_sha
        ):
            raise SamplerRuntimeParityError(f"public sampler input bytes drifted: {path}")
        decoded[path] = raw
    if set(decoded) != set(_EXPECTED_PUBLIC_IDENTITIES):
        raise SamplerRuntimeParityError("public sampler input roster is incomplete")
    return decoded


def parse_cpu_dependency_lock(lock_bytes: bytes) -> tuple[tuple[str, str, str], ...]:
    """Verify the exact lock bytes and return canonical name/version/wheel rows."""

    if type(lock_bytes) is not bytes or hashlib.sha256(lock_bytes).hexdigest() != CPU_LOCK_SHA256:
        raise SamplerRuntimeParityError("CPU dependency lock bytes drifted")
    rows: list[tuple[str, str, str]] = []
    for line in lock_bytes.decode("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        match = _LOCK_LINE.fullmatch(line)
        if match is None:
            raise SamplerRuntimeParityError("CPU dependency lock line is not exact and hashed")
        rows.append(
            (
                _canonical_distribution_name(match.group("name")),
                match.group("version"),
                match.group("sha256"),
            )
        )
    canonical = tuple(sorted(rows))
    if len(canonical) != 31 or len({name for name, _version, _sha in canonical}) != 31:
        raise SamplerRuntimeParityError("CPU dependency lock roster drifted")
    versions = {name: version for name, version, _sha in canonical}
    if versions.get("diffusers") != "0.39.0":
        raise SamplerRuntimeParityError("Diffusers runtime version drifted")
    if versions.get("torch") != "2.6.0" or versions.get("numpy") != "2.3.5":
        raise SamplerRuntimeParityError("Torch or NumPy runtime version drifted")
    if "transformers" in versions:
        raise SamplerRuntimeParityError("Transformers is outside the CPU sampler gate")
    return canonical


def _verify_interpreter() -> tuple[tuple[str, str], ...]:
    runtime_prefix = _runtime_prefix()
    config_path = runtime_prefix / "pyvenv.cfg"
    try:
        config_rows = dict(
            line.split(" = ", 1)
            for line in config_path.read_text(encoding="utf-8").splitlines()
            if " = " in line
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SamplerRuntimeParityError("sampler parity venv metadata drifted") from exc
    if (
        config_rows.get("home") != "<home>/.pyenv/versions/3.11.7/bin"
        or config_rows.get("include-system-site-packages") != "false"
        or config_rows.get("version") != "3.11.7"
        or config_rows.get("executable")
        != "<home>/.pyenv/versions/3.11.7/bin/python3.11"
    ):
        raise SamplerRuntimeParityError("sampler parity venv identity drifted")
    if not (
        sys.flags.isolated == 1
        and sys.flags.no_site == 1
        and sys.flags.no_user_site == 1
        and sys.flags.ignore_environment == 1
        and sys.flags.safe_path is True
        and sys.dont_write_bytecode is True
    ):
        raise SamplerRuntimeParityError("sampler parity requires python -I -S isolation")
    executable = Path(sys.executable)
    if hashlib.sha256(executable.read_bytes()).hexdigest() != PYTHON_EXECUTABLE_SHA256:
        raise SamplerRuntimeParityError("sampler parity interpreter bytes drifted")
    observed = (
        ("implementation", platform.python_implementation()),
        ("machine", platform.machine()),
        ("python", platform.python_version()),
        ("system", platform.system()),
    )
    expected = (
        ("implementation", "CPython"),
        ("machine", "arm64"),
        ("python", "3.11.7"),
        ("system", "Darwin"),
    )
    if observed != expected:
        raise SamplerRuntimeParityError("sampler parity interpreter/platform drifted")
    expected_path = (
        str(Path(sys.base_prefix) / "lib/python311.zip"),
        str(Path(sys.base_prefix) / "lib/python3.11"),
        str(Path(sys.base_prefix) / "lib/python3.11/lib-dynload"),
        str(runtime_prefix / "lib/python3.11/site-packages"),
        str(Path(__file__).resolve(strict=True).parents[1]),
    )
    if tuple(sys.path) != expected_path:
        raise SamplerRuntimeParityError("sampler parity isolated import path drifted")
    if (
        not isinstance(sys.pycache_prefix, str)
        or not Path(sys.pycache_prefix).is_dir()
        or any(Path(sys.pycache_prefix).iterdir())
    ):
        raise SamplerRuntimeParityError("sampler parity bytecode-cache isolation drifted")
    return observed


def parse_cpu_wheel_manifest(
    manifest_bytes: bytes,
    locked: tuple[tuple[str, str, str], ...],
) -> tuple[tuple[str, str, str, int, str, int, str], ...]:
    """Bind every locked wheel to a deterministic immutable-member projection."""

    if (
        type(manifest_bytes) is not bytes
        or hashlib.sha256(manifest_bytes).hexdigest() != CPU_WHEEL_MANIFEST_SHA256
    ):
        raise SamplerRuntimeParityError("CPU wheel manifest bytes drifted")
    manifest = _strict_json_object(manifest_bytes, "CPU wheel manifest")
    if set(manifest) != {
        "dependency_lock_sha256",
        "platform",
        "schema_version",
        "wheels",
    }:
        raise SamplerRuntimeParityError("CPU wheel manifest fields drifted")
    if (
        manifest["schema_version"] != CPU_WHEEL_MANIFEST_SCHEMA
        or manifest["dependency_lock_sha256"] != CPU_LOCK_SHA256
        or manifest["platform"]
        != {
            "implementation": "CPython",
            "machine": "arm64",
            "python": "3.11.7",
            "system": "Darwin",
        }
    ):
        raise SamplerRuntimeParityError("CPU wheel manifest scope drifted")
    wheel_rows = manifest["wheels"]
    if type(wheel_rows) is not list or len(wheel_rows) != len(locked):
        raise SamplerRuntimeParityError("CPU wheel manifest roster drifted")
    lock_by_name = {name: (version, digest) for name, version, digest in locked}
    rows: list[tuple[str, str, str, int, str, int, str]] = []
    expected_fields = {
        "distribution",
        "immutable_member_count",
        "immutable_member_projection_sha256",
        "version",
        "wheel_bytes",
        "wheel_filename",
        "wheel_sha256",
    }
    for row in wheel_rows:
        if type(row) is not dict or set(row) != expected_fields:
            raise SamplerRuntimeParityError("CPU wheel manifest row drifted")
        name = row["distribution"]
        version = row["version"]
        filename = row["wheel_filename"]
        wheel_bytes = row["wheel_bytes"]
        wheel_sha = row["wheel_sha256"]
        member_count = row["immutable_member_count"]
        member_sha = row["immutable_member_projection_sha256"]
        if (
            type(name) is not str
            or name != _canonical_distribution_name(name)
            or type(version) is not str
            or type(filename) is not str
            or Path(filename).name != filename
            or not filename.endswith(".whl")
            or type(wheel_bytes) is not int
            or wheel_bytes <= 0
            or type(member_count) is not int
            or member_count <= 0
        ):
            raise SamplerRuntimeParityError("CPU wheel manifest row is malformed")
        require_sha256(wheel_sha, f"CPU wheel manifest wheel {name}")
        require_sha256(member_sha, f"CPU wheel manifest members {name}")
        if lock_by_name.get(name) != (version, wheel_sha):
            raise SamplerRuntimeParityError("CPU wheel manifest crossed the lock")
        rows.append(
            (
                name,
                version,
                filename,
                wheel_bytes,
                wheel_sha,
                member_count,
                member_sha,
            )
        )
    canonical = tuple(sorted(rows))
    if len({name for name, *_rest in canonical}) != len(locked):
        raise SamplerRuntimeParityError("CPU wheel manifest duplicated a distribution")
    return canonical


def _compact_projection_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _wheel_member_projection(
    raw: bytes,
    *,
    expected_name: str,
    expected_version: str,
) -> tuple[tuple[str, int, str], ...]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise SamplerRuntimeParityError("locked wheel archive is malformed") from exc
    with archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise SamplerRuntimeParityError("locked wheel has duplicate members")
        metadata_paths = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise SamplerRuntimeParityError("locked wheel METADATA roster drifted")
        try:
            metadata_text = archive.read(metadata_paths[0]).decode("utf-8")
            observed_name = _canonical_distribution_name(
                next(
                    line[6:]
                    for line in metadata_text.splitlines()
                    if line.startswith("Name: ")
                )
            )
            observed_version = next(
                line[9:]
                for line in metadata_text.splitlines()
                if line.startswith("Version: ")
            )
        except (StopIteration, UnicodeDecodeError) as exc:
            raise SamplerRuntimeParityError("locked wheel METADATA drifted") from exc
        if (observed_name, observed_version) != (expected_name, expected_version):
            raise SamplerRuntimeParityError("locked wheel identity crossed its lock row")
        data_prefix = metadata_paths[0].split(".dist-info/", 1)[0] + ".data/"
        members: list[tuple[str, int, str]] = []
        for info in archive.infolist():
            relative = info.filename
            if (
                info.is_dir()
                or relative.endswith(".dist-info/RECORD")
                or relative.endswith(".pyc")
            ):
                continue
            if (
                relative.startswith("/")
                or "\\" in relative
                or ".." in Path(relative).parts
                or ((info.external_attr >> 16) & 0o170000) == 0o120000
            ):
                raise SamplerRuntimeParityError("locked wheel member escaped or linked")
            if relative.startswith(data_prefix + "data/"):
                target = relative[len(data_prefix + "data/") :]
            elif relative.startswith(data_prefix + "purelib/"):
                target = (
                    "lib/python3.11/site-packages/"
                    + relative[len(data_prefix + "purelib/") :]
                )
            elif relative.startswith(data_prefix + "platlib/"):
                target = (
                    "lib/python3.11/site-packages/"
                    + relative[len(data_prefix + "platlib/") :]
                )
            elif relative.startswith(data_prefix + "scripts/"):
                target = "bin/" + relative[len(data_prefix + "scripts/") :]
            elif relative.startswith(data_prefix):
                raise SamplerRuntimeParityError("locked wheel data scheme is unsupported")
            else:
                target = "lib/python3.11/site-packages/" + relative
            if not target or Path(target).is_absolute() or ".." in Path(target).parts:
                raise SamplerRuntimeParityError("locked wheel target escaped its environment")
            payload = archive.read(info)
            if len(payload) != info.file_size:
                raise SamplerRuntimeParityError("locked wheel member size drifted")
            members.append((target, len(payload), hashlib.sha256(payload).hexdigest()))
    return tuple(sorted(members))


def _path_has_symlink(candidate: Path, root: Path) -> bool:
    current = candidate
    while current != root:
        if current.is_symlink():
            return True
        if root not in current.parents:
            return True
        current = current.parent
    return root.is_symlink()


def _verify_wheelhouse_and_installation(
    wheelhouse_root: Path,
    wheel_rows: tuple[tuple[str, str, str, int, str, int, str], ...],
) -> tuple[
    tuple[tuple[str, str, str, int, str, int, str], ...],
    dict[Path, tuple[int, str]],
]:
    if not isinstance(wheelhouse_root, Path):
        raise TypeError("sampler parity wheelhouse root must be a Path")
    if wheelhouse_root.is_symlink():
        raise SamplerRuntimeParityError("sampler parity wheelhouse is a symlink")
    try:
        root = wheelhouse_root.resolve(strict=True)
    except FileNotFoundError as exc:
        raise SamplerRuntimeParityError("sampler parity wheelhouse is missing") from exc
    if not root.is_dir():
        raise SamplerRuntimeParityError("sampler parity wheelhouse is not a directory")
    expected_names = {row[2] for row in wheel_rows}
    observed_names = {entry.name for entry in root.iterdir()}
    if observed_names != expected_names or any(entry.is_symlink() for entry in root.iterdir()):
        raise SamplerRuntimeParityError("sampler parity wheelhouse inventory drifted")
    prefix = _runtime_prefix().resolve(strict=True)
    receipts: list[tuple[str, str, str, int, str, int, str]] = []
    verified_targets: dict[Path, tuple[int, str]] = {}
    for row in wheel_rows:
        name, version, filename, expected_size, expected_sha, count, projection_sha = row
        wheel_path = root / filename
        if wheel_path.stat().st_nlink != 1:
            raise SamplerRuntimeParityError(f"locked wheel archive is hardlinked: {name}")
        raw = wheel_path.read_bytes()
        if len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha:
            raise SamplerRuntimeParityError(f"locked wheel bytes drifted: {name}")
        members = _wheel_member_projection(
            raw,
            expected_name=name,
            expected_version=version,
        )
        if len(members) != count or _compact_projection_sha256(members) != projection_sha:
            raise SamplerRuntimeParityError(f"locked wheel member projection drifted: {name}")
        for target, member_size, member_sha in members:
            candidate = prefix / target
            if _path_has_symlink(candidate, prefix):
                raise SamplerRuntimeParityError(f"installed wheel member is linked: {name}")
            try:
                resolved = candidate.resolve(strict=True)
                resolved.relative_to(prefix)
            except (FileNotFoundError, ValueError) as exc:
                raise SamplerRuntimeParityError(
                    f"installed wheel member escaped or is missing: {name}"
                ) from exc
            installed_raw = resolved.read_bytes()
            if resolved.stat().st_nlink != 1:
                raise SamplerRuntimeParityError(
                    f"installed wheel member is hardlinked: {name}:{target}"
                )
            if (
                len(installed_raw) != member_size
                or hashlib.sha256(installed_raw).hexdigest() != member_sha
            ):
                raise SamplerRuntimeParityError(
                    f"installed wheel member drifted: {name}:{target}"
                )
            identity = (member_size, member_sha)
            if resolved in verified_targets and verified_targets[resolved] != identity:
                raise SamplerRuntimeParityError(
                    f"locked wheels collided on installed bytes: {name}:{target}"
                )
            verified_targets[resolved] = identity
        receipts.append(row)
    return tuple(receipts), verified_targets


def _verify_installed_environment(
    locked: tuple[tuple[str, str, str], ...],
) -> tuple[tuple[str, str], ...]:
    expected = {name: version for name, version, _sha in locked}
    installed: dict[str, metadata.Distribution] = {}
    for distribution in metadata.distributions():
        name = _canonical_distribution_name(distribution.metadata["Name"])
        if name in installed:
            raise SamplerRuntimeParityError(f"duplicate installed distribution: {name}")
        installed[name] = distribution
    tooling_expected = {"pip": "23.2.1", "setuptools": "65.5.0"}
    extras = set(installed) - set(expected)
    if extras != set(tooling_expected):
        raise SamplerRuntimeParityError(
            "isolated sampler environment has ambient distributions: "
            + ", ".join(sorted(extras - set(tooling_expected)))
        )
    for name, version in {**expected, **tooling_expected}.items():
        if name not in installed or installed[name].version != version:
            raise SamplerRuntimeParityError(f"installed distribution version drifted: {name}")
    return tuple(sorted(tooling_expected.items()))


def _verify_locked_target(
    path: Path,
    verified_targets: Mapping[Path, tuple[int, str]],
    *,
    label: str,
) -> None:
    try:
        expected_size, expected_sha = verified_targets[path]
    except KeyError as exc:
        raise SamplerRuntimeParityError(f"{label} is not a locked wheel member") from exc
    if path.stat().st_nlink != 1:
        raise SamplerRuntimeParityError(f"{label} became hardlinked")
    raw = path.read_bytes()
    if len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha:
        raise SamplerRuntimeParityError(f"{label} changed after wheel verification")


def _reverify_installed_targets(
    verified_targets: Mapping[Path, tuple[int, str]],
) -> None:
    for path in sorted(verified_targets):
        _verify_locked_target(path, verified_targets, label="installed wheel member")


def _verify_scientific_import_specs(
    verified_targets: Mapping[Path, tuple[int, str]],
) -> None:
    """Resolve top-level scientific packages before executing any package code."""

    for name in ("diffusers", "numpy", "torch"):
        spec = util.find_spec(name)
        origin = getattr(spec, "origin", None)
        if spec is None or not isinstance(origin, str) or not Path(origin).is_absolute():
            raise SamplerRuntimeParityError(
                f"scientific runtime import spec is unresolved: {name}"
            )
        try:
            resolved = Path(origin).resolve(strict=True)
        except FileNotFoundError as exc:
            raise SamplerRuntimeParityError(
                f"scientific runtime import origin is missing: {name}"
            ) from exc
        _verify_locked_target(
            resolved,
            verified_targets,
            label=f"scientific runtime import origin {name}",
        )


def _verify_loaded_runtime_module_origins(
    verified_targets: Mapping[Path, tuple[int, str]],
) -> None:
    """Reject runtime modules whose environment-local bytes were not in a locked wheel."""

    prefix = _runtime_prefix().resolve(strict=True)
    stdlib_root = (Path(sys.base_prefix) / "lib/python3.11").resolve(strict=True)
    program_root = Path(__file__).resolve(strict=True).parents[2]
    package_root = Path(__file__).resolve(strict=True).parent
    runner_path = program_root / "scripts/run_motif_sampler_parity.py"
    scientific_roots = ("diffusers", "numpy", "torch")
    torch_native_path: Path | None = None

    def verified_torch_native_path() -> Path:
        nonlocal torch_native_path
        if torch_native_path is None:
            torch_native = sys.modules.get("torch._C")
            torch_native_origin = getattr(torch_native, "__file__", None)
            if not isinstance(torch_native_origin, str):
                raise SamplerRuntimeParityError("verified Torch native module is missing")
            torch_native_path = Path(torch_native_origin).resolve(strict=True)
            _verify_locked_target(
                torch_native_path,
                verified_targets,
                label="Torch native module",
            )
        return torch_native_path
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str):
            spec_origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if spec_origin in {"built-in", "frozen"} or name in {
                "_cython_3_1_4",
                "_cython_3_2_1",
                "cython_runtime",
                "typing.io",
                "typing.re",
            }:
                continue
            if name == "torch._VF" or name.startswith("torch._C."):
                _verify_locked_target(
                    verified_torch_native_path(),
                    verified_targets,
                    label=f"native-created runtime module parent {name}",
                )
                continue
            raise SamplerRuntimeParityError(
                f"loaded runtime module has no explicit origin: {name}"
            )
        if not Path(origin).is_absolute():
            synthetic_sources = {
                "torch.classes": prefix / "lib/python3.11/site-packages/torch/_classes.py",
                "torch.ops": prefix / "lib/python3.11/site-packages/torch/_ops.py",
            }
            expected_source = synthetic_sources.get(name)
            if expected_source is not None and expected_source in verified_targets:
                _verify_locked_target(
                    expected_source,
                    verified_targets,
                    label=f"synthetic runtime module source {name}",
                )
                continue
            raise SamplerRuntimeParityError(
                f"loaded runtime module has an unbound relative origin: {name}"
            )
        try:
            resolved = Path(origin).resolve(strict=True)
        except FileNotFoundError as exc:
            raise SamplerRuntimeParityError(
                f"loaded runtime module lost its origin: {name}"
            ) from exc
        if name == "_remote_module_non_scriptable":
            raw = resolved.read_bytes()
            cached = getattr(module, "__cached__", None)
            if (
                resolved.name != "_remote_module_non_scriptable.py"
                or resolved.is_symlink()
                or resolved.stat().st_nlink != 1
                or len(raw) != TORCH_GENERATED_REMOTE_MODULE_BYTES
                or hashlib.sha256(raw).hexdigest()
                != TORCH_GENERATED_REMOTE_MODULE_SHA256
                or (isinstance(cached, str) and Path(cached).exists())
            ):
                raise SamplerRuntimeParityError(
                    "Torch generated remote-module source drifted"
                )
            continue
        if resolved in verified_targets:
            cached = getattr(module, "__cached__", None)
            if isinstance(cached, str) and Path(cached).exists():
                raise SamplerRuntimeParityError(
                    f"loaded runtime module used an unbound bytecode cache: {name}"
                )
            _verify_locked_target(
                resolved,
                verified_targets,
                label=f"loaded runtime module {name}",
            )
            continue
        root_name = name.split(".", 1)[0]
        if root_name in scientific_roots:
            raise SamplerRuntimeParityError(
                f"scientific runtime module escaped locked wheels: {name}"
            )
        if (
            root_name == "video_compression"
            and (resolved == package_root or package_root in resolved.parents)
        ):
            relative = resolved.relative_to(program_root).as_posix()
            if relative not in _EXPECTED_PROGRAM_SOURCE_RELATIVE_PATHS:
                raise SamplerRuntimeParityError(
                    f"unexpected program runtime module was loaded: {name}"
                )
            cached = getattr(module, "__cached__", None)
            if isinstance(cached, str) and Path(cached).exists():
                raise SamplerRuntimeParityError(
                    f"program runtime module used bytecode cache: {name}"
                )
            continue
        if name in {"__main__", "__mp_main__"} and resolved == runner_path:
            cached = getattr(module, "__cached__", None)
            if isinstance(cached, str) and Path(cached).exists():
                raise SamplerRuntimeParityError("runner used an unbound bytecode cache")
            continue
        if resolved == stdlib_root or stdlib_root in resolved.parents:
            continue
        raise SamplerRuntimeParityError(
            f"loaded runtime module is outside explicit origins: {name}"
        )


def _program_source_receipts(
    *, require_loaded_roster: bool = False
) -> tuple[tuple[str, int, str], ...]:
    """Bind the complete, exact program-source roster loaded by the replay."""

    program_root = Path(__file__).resolve(strict=True).parents[2]
    if require_loaded_roster:
        observed: set[str] = set()
        for name, module in tuple(sys.modules.items()):
            if name != "video_compression" and not name.startswith("video_compression."):
                continue
            origin = getattr(module, "__file__", None)
            if not isinstance(origin, str) or not Path(origin).is_absolute():
                raise SamplerRuntimeParityError(
                    f"loaded program module has no exact source: {name}"
                )
            try:
                relative = (
                    Path(origin)
                    .resolve(strict=True)
                    .relative_to(program_root)
                    .as_posix()
                )
            except (FileNotFoundError, ValueError) as exc:
                raise SamplerRuntimeParityError(
                    f"loaded program module escaped the program root: {name}"
                ) from exc
            observed.add(relative)
        if observed != set(_EXPECTED_PROGRAM_SOURCE_RELATIVE_PATHS):
            raise SamplerRuntimeParityError("loaded program source roster drifted")

    receipts: list[tuple[str, int, str]] = []
    for relative in _EXPECTED_PROGRAM_SOURCE_RELATIVE_PATHS:
        path = program_root / relative
        if path.is_symlink() or path.stat().st_nlink != 1:
            raise SamplerRuntimeParityError(
                f"program runtime source is linked: {relative}"
            )
        raw = path.read_bytes()
        receipts.append((relative, len(raw), hashlib.sha256(raw).hexdigest()))
    return tuple(receipts)


class _RuntimeDenyGuards:
    def __init__(self) -> None:
        self.python_network_guard_attempts_observed = 0
        self.python_weight_guard_attempts_observed = 0
        self.accelerator_availability_calls_intercepted = 0
        self.accelerator_execution_api_attempts_observed = 0
        self._restores: list[tuple[object, str, object]] = []

    def _patch(self, owner: object, name: str, replacement: object) -> None:
        self._restores.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def install_before_runtime_imports(self) -> None:
        guard = self
        socket_module = importlib.import_module("socket")
        original_socket = socket_module.socket

        class DeniedSocket(original_socket):
            def connect(self, *_args: object, **_kwargs: object) -> None:
                guard.python_network_guard_attempts_observed += 1
                raise PermissionError("network disabled during sampler parity")

            def connect_ex(self, *_args: object, **_kwargs: object) -> int:
                guard.python_network_guard_attempts_observed += 1
                raise PermissionError("network disabled during sampler parity")

        def deny_network(*_args: object, **_kwargs: object) -> None:
            guard.python_network_guard_attempts_observed += 1
            raise PermissionError("network disabled during sampler parity")

        self._patch(socket_module, "socket", DeniedSocket)
        self._patch(socket_module, "create_connection", deny_network)
        self._patch(socket_module, "getaddrinfo", deny_network)

        original_builtin_open = builtins.open
        original_io_open = io.open
        original_os_open = os.open

        def deny_weight_path(path: object) -> None:
            if isinstance(path, (str, bytes, os.PathLike)):
                suffix = Path(os.fsdecode(path)).suffix.lower()
                if suffix in _WEIGHT_SUFFIXES:
                    guard.python_weight_guard_attempts_observed += 1
                    raise PermissionError("model/checkpoint reads disabled during sampler parity")

        def guarded_builtin_open(path: object, *args: object, **kwargs: object) -> Any:
            deny_weight_path(path)
            return original_builtin_open(path, *args, **kwargs)

        def guarded_io_open(path: object, *args: object, **kwargs: object) -> Any:
            deny_weight_path(path)
            return original_io_open(path, *args, **kwargs)

        def guarded_os_open(path: object, *args: object, **kwargs: object) -> int:
            deny_weight_path(path)
            return original_os_open(path, *args, **kwargs)

        self._patch(builtins, "open", guarded_builtin_open)
        self._patch(io, "open", guarded_io_open)
        self._patch(os, "open", guarded_os_open)

    def install_accelerator_guards(self, torch_module: Any) -> None:
        guard = self

        def report_unavailable(*_args: object, **_kwargs: object) -> bool:
            # These Python availability calls happen after Torch import.  The
            # counter is telemetry, not proof that import made no driver probe.
            guard.accelerator_availability_calls_intercepted += 1
            return False

        def deny_accelerator_execution(*_args: object, **_kwargs: object) -> None:
            guard.accelerator_execution_api_attempts_observed += 1
            raise PermissionError("accelerator execution disabled during CPU sampler parity")

        for owner in (torch_module.cuda, torch_module.backends.mps, getattr(torch_module, "xpu", None)):
            if owner is None:
                continue
            for name in ("is_available", "is_built"):
                if hasattr(owner, name):
                    self._patch(owner, name, report_unavailable)
            for name in ("current_device", "device_count", "get_device_capability"):
                if hasattr(owner, name):
                    self._patch(owner, name, deny_accelerator_execution)

    def restore(self) -> None:
        while self._restores:
            owner, name, original = self._restores.pop()
            setattr(owner, name, original)


def _runtime_environment(temp_root: Path) -> tuple[dict[str, str | None], tuple[Path, ...]]:
    cache_roots = tuple(temp_root / name for name in ("hf-home", "torch-home", "xdg-cache"))
    for root in cache_roots:
        root.mkdir(mode=0o700)
    replacement = {
        "CUDA_VISIBLE_DEVICES": "",
        "DIFFUSERS_OFFLINE": "1",
        "HF_HOME": str(cache_roots[0]),
        "HF_HUB_CACHE": str(cache_roots[0] / "hub"),
        "HF_HUB_OFFLINE": "1",
        "HUGGINGFACE_HUB_CACHE": str(cache_roots[0] / "hub"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "TORCH_HOME": str(cache_roots[1]),
        "TRANSFORMERS_OFFLINE": "1",
        "XDG_CACHE_HOME": str(cache_roots[2]),
    }
    previous = {name: os.environ.get(name) for name in replacement}
    os.environ.update(replacement)
    sys.dont_write_bytecode = True
    return previous, cache_roots


def _restore_environment(previous: Mapping[str, str | None]) -> None:
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _inventory_files(roots: tuple[Path, ...]) -> tuple[str, ...]:
    files: list[str] = []
    for root in roots:
        files.extend(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
    return tuple(sorted(files))


def _raw_f32le(tensor: Any) -> bytes:
    if str(tensor.dtype) != "torch.float32" or tensor.device.type != "cpu":
        raise SamplerRuntimeParityError("sampler tensor crossed CPU float32 custody")
    array = tensor.detach().cpu().contiguous().numpy()
    return array.astype("<f4", copy=False).tobytes(order="C")


def _source_receipts(diffusers_module: Any) -> tuple[tuple[str, int, str], ...]:
    package_root = Path(diffusers_module.__file__).resolve(strict=True).parent
    expected = {path: (size, digest) for path, size, digest in _EXPECTED_SOURCE_RECEIPTS}
    rows: list[tuple[str, int, str]] = []
    for relative, (expected_size, expected_digest) in expected.items():
        path = package_root.parent / relative
        if path.is_symlink():
            raise SamplerRuntimeParityError(f"Diffusers runtime source is a symlink: {relative}")
        try:
            path.resolve(strict=True).relative_to(_runtime_prefix().resolve(strict=True))
        except (FileNotFoundError, ValueError) as exc:
            raise SamplerRuntimeParityError(
                f"Diffusers runtime source escaped the virtualenv: {relative}"
            ) from exc
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != expected_size or digest != expected_digest:
            raise SamplerRuntimeParityError(f"Diffusers runtime source drifted: {relative}")
        rows.append((relative, len(raw), digest))
    return tuple(sorted(rows))


def _load_verified_static_sampler_gate() -> Any:
    module = importlib.import_module("video_compression.sampler_gate")
    expected = {
        "F32_SEQUENCE_HASH_SCHEMA": F32_SEQUENCE_HASH_SCHEMA,
        "MOTIF_APG_SOURCE_BYTES": MOTIF_APG_SOURCE_BYTES,
        "MOTIF_APG_SOURCE_SHA256": MOTIF_APG_SOURCE_SHA256,
        "MOTIF_CALCULATED_MU": MOTIF_CALCULATED_MU,
        "MOTIF_FLOW_MATCH_SOURCE_BYTES": MOTIF_FLOW_MATCH_SOURCE_BYTES,
        "MOTIF_FLOW_MATCH_SOURCE_SHA256": MOTIF_FLOW_MATCH_SOURCE_SHA256,
        "MOTIF_GUIDER_CONFIG_BYTES": MOTIF_GUIDER_CONFIG_BYTES,
        "MOTIF_GUIDER_CONFIG_SHA256": MOTIF_GUIDER_CONFIG_SHA256,
        "MOTIF_MODEL_INDEX_BYTES": MOTIF_MODEL_INDEX_BYTES,
        "MOTIF_MODEL_INDEX_SHA256": MOTIF_MODEL_INDEX_SHA256,
        "MOTIF_PIPELINE_SOURCE_BYTES": MOTIF_PIPELINE_SOURCE_BYTES,
        "MOTIF_PIPELINE_SOURCE_SHA256": MOTIF_PIPELINE_SOURCE_SHA256,
        "MOTIF_SCHEDULER_CONFIG_BYTES": MOTIF_SCHEDULER_CONFIG_BYTES,
        "MOTIF_SCHEDULER_CONFIG_SHA256": MOTIF_SCHEDULER_CONFIG_SHA256,
        "MOTIF_SIGMAS_F32LE_SHA256": MOTIF_SIGMAS_F32LE_SHA256,
        "MOTIF_STEPS": MOTIF_STEPS,
        "MOTIF_TIMESTEPS_F32LE_SHA256": MOTIF_TIMESTEPS_F32LE_SHA256,
    }
    if any(getattr(module, name, None) != value for name, value in expected.items()):
        raise SamplerRuntimeParityError("static sampler constants crossed runtime custody")
    return module


def _materialize_fixture(root: Path, public: Mapping[str, bytes]) -> tuple[tuple[str, int, str], ...]:
    for relative, raw in public.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_bytes(raw)
    return _fixture_inventory(root)


def _fixture_inventory(root: Path) -> tuple[tuple[str, int, str], ...]:
    rows = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        if path.is_symlink():
            raise SamplerRuntimeParityError("sampler fixture contains a symlink")
        raw = path.read_bytes()
        rows.append((str(path.relative_to(root)), len(raw), hashlib.sha256(raw).hexdigest()))
    expected = tuple(
        sorted((path, size, digest) for path, (size, digest) in _EXPECTED_PUBLIC_IDENTITIES.items())
    )
    result = tuple(rows)
    if result != expected:
        raise SamplerRuntimeParityError("sampler fixture inventory drifted")
    return result


def _projection(receipt: "MotifSamplerRuntimeParityReceipt") -> dict[str, Any]:
    return {
        name: getattr(receipt, name)
        for name in receipt.__dataclass_fields__
        if name != "receipt_sha256"
    }


@dataclass(frozen=True, init=False)
class MotifSamplerRuntimeParityReceipt:
    """Artifact-only evidence for the exact no-weight CPU sampler replay.

    Persisted or reconstructed instances never mint readiness.  The readiness
    verifier independently re-executes a ``MotifSamplerRuntimeParityRequest``.
    """

    schema_version: str
    evidence_class: str
    model_id: str
    checkpoint_revision: str
    implementation_revision: str
    static_receipt_sha256: str
    dependency_lock_schema: str
    dependency_lock_sha256: str
    dependency_wheel_manifest_sha256: str
    public_inputs_sha256: str
    interpreter: tuple[tuple[str, str], ...]
    python_executable_sha256: str
    wheel_archive_receipts: tuple[
        tuple[str, str, str, int, str, int, str], ...
    ]
    installed_immutable_wheel_members_verified: int
    tooling_distributions: tuple[tuple[str, str], ...]
    source_receipts: tuple[tuple[str, int, str], ...]
    program_source_receipts: tuple[tuple[str, int, str], ...]
    resolved_scheduler_module: str
    resolved_scheduler_class: str
    scheduler_config_declared_class: str
    effective_scheduler_order: int
    effective_shift: float
    use_dynamic_shifting: bool
    calculated_mu: float
    mu_inert_parity_passed: bool
    steps: int
    timestep_count: int
    sigma_count: int
    tensor_hash_schema: str
    realized_timesteps_sha256: str
    realized_sigmas_sha256: str
    resolved_guider_module: str
    resolved_guider_class: str
    apg_parameters: tuple[tuple[str, Any], ...]
    apg_branch_order: tuple[str, str]
    apg_conditions_per_step: int
    stub_branch_evaluations_total: int
    real_transformer_forward_calls: int
    apg_branch_trace_sha256: str
    apg_output_trace_sha256: str
    apg_final_momentum_sha256: str
    apg_oracle_max_abs_error: float
    stub_latent_trace_sha256: str
    stub_final_latent_sha256: str
    fixture_inventory_before: tuple[tuple[str, int, str], ...]
    fixture_inventory_after: tuple[tuple[str, int, str], ...]
    cache_files_created: int
    python_network_guard_attempts_observed: int
    python_weight_guard_attempts_observed: int
    accelerator_availability_calls_intercepted: int
    accelerator_execution_api_attempts_observed: int
    runtime_parity_passed: bool
    model_execution_passed: bool
    readiness_authority: str
    limitations: tuple[str, ...]
    verifier_source_sha256: str
    runner_source_sha256: str
    receipt_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("runtime parity receipts must come from run_motif_sampler_cpu_parity")

    @property
    def may_mint_readiness(self) -> bool:
        self.assert_integrity()
        return False

    def as_mapping(self) -> dict[str, Any]:
        self.assert_integrity()
        return {**_projection(self), "receipt_sha256": self.receipt_sha256}

    def assert_integrity(self) -> None:
        if any(
            not hasattr(self, name)
            for name in self.__dataclass_fields__
        ):
            raise TypeError("sampler runtime parity artifact fields are incomplete")
        exact = {
            "schema_version": SAMPLER_RUNTIME_PARITY_SCHEMA,
            "evidence_class": SAMPLER_RUNTIME_PARITY_EVIDENCE,
            "model_id": MOTIF_MODEL_ID,
            "checkpoint_revision": MOTIF_CHECKPOINT_REVISION,
            "implementation_revision": MOTIF_DIFFUSERS_REVISION,
            "dependency_lock_schema": CPU_LOCK_SCHEMA,
            "dependency_lock_sha256": CPU_LOCK_SHA256,
            "dependency_wheel_manifest_sha256": CPU_WHEEL_MANIFEST_SHA256,
            "public_inputs_sha256": PUBLIC_INPUTS_SHA256,
            "interpreter": (
                ("implementation", "CPython"),
                ("machine", "arm64"),
                ("python", "3.11.7"),
                ("system", "Darwin"),
            ),
            "python_executable_sha256": PYTHON_EXECUTABLE_SHA256,
            "tooling_distributions": (("pip", "23.2.1"), ("setuptools", "65.5.0")),
            "source_receipts": _EXPECTED_SOURCE_RECEIPTS,
            "program_source_receipts": _program_source_receipts(),
            "resolved_scheduler_module": (
                "diffusers.schedulers.scheduling_flow_match_euler_discrete"
            ),
            "resolved_scheduler_class": "FlowMatchEulerDiscreteScheduler",
            "scheduler_config_declared_class": "DPMSolverMultistepScheduler",
            "effective_scheduler_order": 1,
            "effective_shift": 1.0,
            "use_dynamic_shifting": False,
            "calculated_mu": MOTIF_CALCULATED_MU,
            "mu_inert_parity_passed": True,
            "steps": MOTIF_STEPS,
            "timestep_count": 50,
            "sigma_count": 51,
            "tensor_hash_schema": F32_SEQUENCE_HASH_SCHEMA,
            "realized_timesteps_sha256": MOTIF_TIMESTEPS_F32LE_SHA256,
            "realized_sigmas_sha256": MOTIF_SIGMAS_F32LE_SHA256,
            "resolved_guider_module": "diffusers.guiders.adaptive_projected_guidance",
            "resolved_guider_class": "AdaptiveProjectedGuidance",
            "apg_parameters": _EXPECTED_APG_PARAMETERS,
            "apg_branch_order": ("pred_cond", "pred_uncond"),
            "apg_conditions_per_step": 2,
            "stub_branch_evaluations_total": 100,
            "real_transformer_forward_calls": 0,
            "apg_branch_trace_sha256": APG_BRANCH_TRACE_SHA256,
            "apg_output_trace_sha256": APG_OUTPUT_TRACE_SHA256,
            "apg_final_momentum_sha256": APG_FINAL_MOMENTUM_SHA256,
            "apg_oracle_max_abs_error": APG_ORACLE_MAX_ABS_ERROR,
            "stub_latent_trace_sha256": STUB_LATENT_TRACE_SHA256,
            "stub_final_latent_sha256": STUB_FINAL_LATENT_SHA256,
            "cache_files_created": 0,
            "installed_immutable_wheel_members_verified": 16_331,
            "python_network_guard_attempts_observed": 0,
            "python_weight_guard_attempts_observed": 0,
            "accelerator_availability_calls_intercepted": 3,
            "accelerator_execution_api_attempts_observed": 0,
            "runtime_parity_passed": True,
            "model_execution_passed": False,
            "readiness_authority": "artifact_none_live_replay_required",
            "limitations": _RUNTIME_LIMITATIONS,
        }
        for name, expected in exact.items():
            actual = getattr(self, name)
            if actual != expected or type(actual) is not type(expected):
                raise SamplerRuntimeParityError(f"runtime parity receipt field drifted: {name}")
        if self.static_receipt_sha256 != SAMPLER_STATIC_RECEIPT_SHA256:
            raise SamplerRuntimeParityError("runtime parity static parent drifted")
        require_sha256(self.verifier_source_sha256, "runtime parity verifier source")
        require_sha256(self.runner_source_sha256, "runtime parity runner source")
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != self.verifier_source_sha256:
            raise SamplerRuntimeParityError("runtime parity verifier source changed after execution")
        if self.fixture_inventory_before != self.fixture_inventory_after:
            raise SamplerRuntimeParityError("runtime parity fixture changed during execution")
        expected_fixture = tuple(
            sorted(
                (path, size, digest)
                for path, (size, digest) in _EXPECTED_PUBLIC_IDENTITIES.items()
            )
        )
        if self.fixture_inventory_before != expected_fixture:
            raise SamplerRuntimeParityError("runtime parity fixture receipt drifted")
        if (
            type(self.wheel_archive_receipts) is not tuple
            or len(self.wheel_archive_receipts) != 31
            or self.wheel_archive_receipts != tuple(sorted(self.wheel_archive_receipts))
        ):
            raise SamplerRuntimeParityError("locked wheel receipt roster drifted")
        for row in self.wheel_archive_receipts:
            if type(row) is not tuple or len(row) != 7:
                raise SamplerRuntimeParityError("locked wheel receipt row drifted")
            name, version, filename, wheel_bytes, wheel_sha, count, member_sha = row
            if (
                not name
                or not version
                or Path(filename).name != filename
                or type(wheel_bytes) is not int
                or wheel_bytes <= 0
                or type(count) is not int
                or count <= 0
            ):
                raise SamplerRuntimeParityError("locked wheel receipt is malformed")
            require_sha256(wheel_sha, f"locked wheel receipt {name}")
            require_sha256(member_sha, f"locked wheel member receipt {name}")
        if canonical_sha256(_projection(self)) != require_sha256(
            self.receipt_sha256, "sampler runtime parity receipt"
        ):
            raise SamplerRuntimeParityError("runtime parity receipt crossed its evidence")


def _build_runtime_receipt(**fields: Any) -> MotifSamplerRuntimeParityReceipt:
    expected = set(MotifSamplerRuntimeParityReceipt.__dataclass_fields__) - {
        "receipt_sha256"
    }
    if set(fields) != expected:
        raise ValueError("sampler runtime parity receipt fields drifted")
    value = object.__new__(MotifSamplerRuntimeParityReceipt)
    for name, item in fields.items():
        object.__setattr__(value, name, item)
    object.__setattr__(value, "receipt_sha256", canonical_sha256(_projection(value)))
    value.assert_integrity()
    return value


@dataclass(frozen=True, slots=True)
class MotifSamplerRuntimeParityRequest:
    """Non-authoritative inputs that readiness must execute for itself."""

    dependency_lock_bytes: bytes
    wheel_manifest_bytes: bytes
    public_input_receipt_bytes: bytes
    runner_source_bytes: bytes
    wheelhouse_root: Path


def execute_motif_sampler_cpu_parity_subprocess(
    request: MotifSamplerRuntimeParityRequest,
) -> dict[str, Any]:
    """Replay sampler parity in a fresh isolated worker and validate its artifact.

    The request contains inert bytes only. Readiness never invokes a callable
    supplied by the caller and never trusts a receipt reconstructed in its own
    process. The worker is the exact repository runner, executed by the current
    interpreter with isolated Python flags and a minimal temporary environment.
    """

    if type(request) is not MotifSamplerRuntimeParityRequest:
        raise TypeError("sampler runtime readiness needs its exact replay request")
    if (
        type(request.dependency_lock_bytes) is not bytes
        or type(request.wheel_manifest_bytes) is not bytes
        or type(request.public_input_receipt_bytes) is not bytes
        or type(request.runner_source_bytes) is not bytes
        or not isinstance(request.wheelhouse_root, Path)
    ):
        raise TypeError("sampler runtime replay request fields drifted")

    locked = parse_cpu_dependency_lock(request.dependency_lock_bytes)
    parse_cpu_wheel_manifest(request.wheel_manifest_bytes, locked)
    decode_public_sampler_inputs(request.public_input_receipt_bytes)
    if not request.runner_source_bytes:
        raise TypeError("sampler parity runner source must be exact bytes")
    if not request.wheelhouse_root.is_absolute():
        raise SamplerRuntimeParityError("sampler parity wheelhouse must be absolute")

    program_root = Path(__file__).resolve(strict=True).parents[2]
    runner_path = program_root / "scripts/run_motif_sampler_parity.py"
    if runner_path.is_symlink():
        raise SamplerRuntimeParityError("sampler parity runner is a symlink")
    try:
        resolved_runner = runner_path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise SamplerRuntimeParityError("sampler parity runner is missing") from exc
    if (
        resolved_runner != runner_path
        or resolved_runner.stat().st_nlink != 1
        or resolved_runner.read_bytes() != request.runner_source_bytes
    ):
        raise SamplerRuntimeParityError("sampler parity runner bytes drifted")

    with tempfile.TemporaryDirectory(prefix="motif-sampler-controller-") as temp_name:
        temp_root = Path(temp_name)
        environment = {
            "HOME": str(temp_root / "home"),
            "LANG": "C",
            "LC_ALL": "C",
            "PATH": "/usr/bin:/bin",
            "TMPDIR": str(temp_root / "tmp"),
            "TZ": "UTC",
        }
        (temp_root / "home").mkdir()
        (temp_root / "tmp").mkdir()
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(resolved_runner),
                    "--worker",
                    "--wheelhouse",
                    str(request.wheelhouse_root),
                ],
                cwd=program_root,
                env=environment,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise SamplerRuntimeParityError(
                "isolated sampler replay exceeded its 120-second bound"
            ) from exc
    if completed.returncode != 0:
        diagnostic = completed.stderr.decode("utf-8", errors="replace")[-4000:]
        raise SamplerRuntimeParityError(
            "isolated sampler replay failed closed: " + diagnostic
        )
    try:
        artifact = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SamplerRuntimeParityError(
            "isolated sampler replay returned malformed JSON"
        ) from exc
    if type(artifact) is not dict:
        raise SamplerRuntimeParityError(
            "isolated sampler replay returned the wrong artifact type"
        )
    validate_motif_sampler_runtime_parity_artifact(
        artifact,
        dependency_lock_bytes=request.dependency_lock_bytes,
        wheel_manifest_bytes=request.wheel_manifest_bytes,
        public_input_receipt_bytes=request.public_input_receipt_bytes,
        runner_source_bytes=request.runner_source_bytes,
    )
    return artifact


def run_motif_sampler_cpu_parity(
    *,
    dependency_lock_bytes: bytes,
    wheel_manifest_bytes: bytes,
    public_input_receipt_bytes: bytes,
    runner_source_bytes: bytes,
    wheelhouse_root: Path,
) -> MotifSamplerRuntimeParityReceipt:
    """Execute exact no-weight sampler/APG parity inside the sealed CPU lock."""

    if type(runner_source_bytes) is not bytes or not runner_source_bytes:
        raise TypeError("sampler parity runner source must be exact bytes")
    preloaded_roots = {
        name.split(".", 1)[0]
        for name in sys.modules
        if name.split(".", 1)[0]
        in {
            "diffusers",
            "huggingface" + "_hub",
            "numpy",
            "torch",
            "transformers",
        }
    }
    preloaded_native_aliases = {
        name
        for name in ("_cython_3_1_4", "_cython_3_2_1", "cython_runtime")
        if name in sys.modules
    }
    if (
        preloaded_roots
        or preloaded_native_aliases
        or "video_compression.sampler_gate" in sys.modules
    ):
        raise SamplerRuntimeParityError(
            "scientific runtime modules were preloaded before custody verification"
        )
    locked = parse_cpu_dependency_lock(dependency_lock_bytes)
    wheel_rows = parse_cpu_wheel_manifest(wheel_manifest_bytes, locked)
    public = decode_public_sampler_inputs(public_input_receipt_bytes)
    interpreter = _verify_interpreter()
    tooling = _verify_installed_environment(locked)
    wheel_receipts, verified_targets = _verify_wheelhouse_and_installation(
        wheelhouse_root,
        wheel_rows,
    )
    _verify_scientific_import_specs(verified_targets)

    guards = _RuntimeDenyGuards()
    with tempfile.TemporaryDirectory(prefix="motif-sampler-runtime-") as temp_name:
        temp_root = Path(temp_name)
        fixture_root = temp_root / "fixture"
        fixture_before = _materialize_fixture(fixture_root, public)
        previous_environment, cache_roots = _runtime_environment(temp_root)
        cache_before = _inventory_files(cache_roots)
        try:
            guards.install_before_runtime_imports()
            torch = importlib.import_module("torch")
            guards.install_accelerator_guards(torch)
            numpy = importlib.import_module("numpy")
            diffusers = importlib.import_module("diffusers")
            if diffusers.__version__ != "0.39.0":
                raise SamplerRuntimeParityError("loaded Diffusers version drifted")
            sources = _source_receipts(diffusers)

            model_index = _strict_json_object(public["model_index.json"], "model index")
            scheduler_config = _strict_json_object(
                public["scheduler/scheduler_config.json"], "scheduler config"
            )
            guider_config = _strict_json_object(
                public["guider/guider_config.json"], "guider config"
            )
            scheduler_library, scheduler_name = model_index["scheduler"]
            guider_library, guider_name = model_index["guider"]
            if scheduler_library != "diffusers" or guider_library != "diffusers":
                raise SamplerRuntimeParityError("model-index sampler libraries drifted")
            scheduler_class = getattr(importlib.import_module(scheduler_library), scheduler_name)
            guider_class = getattr(importlib.import_module(guider_library), guider_name)

            scheduler = scheduler_class.from_pretrained(
                fixture_root,
                subfolder="scheduler",
                local_files_only=True,
            )
            guider = guider_class.from_pretrained(
                fixture_root,
                subfolder="guider",
                local_files_only=True,
            )
            if type(scheduler).__module__ != (
                "diffusers.schedulers.scheduling_flow_match_euler_discrete"
            ):
                raise SamplerRuntimeParityError("runtime scheduler module drifted")
            if type(guider).__module__ != "diffusers.guiders.adaptive_projected_guidance":
                raise SamplerRuntimeParityError("runtime guider module drifted")

            sigmas = numpy.linspace(1.0, 1 / MOTIF_STEPS, MOTIF_STEPS)
            scheduler.set_timesteps(sigmas=sigmas, device="cpu", mu=MOTIF_CALCULATED_MU)
            realized_timesteps = hashlib.sha256(_raw_f32le(scheduler.timesteps)).hexdigest()
            realized_sigmas = hashlib.sha256(_raw_f32le(scheduler.sigmas)).hexdigest()

            mu_control = scheduler_class.from_pretrained(
                fixture_root,
                subfolder="scheduler",
                local_files_only=True,
            )
            mu_control.set_timesteps(sigmas=sigmas, device="cpu", mu=0.0)
            mu_inert = (
                _raw_f32le(scheduler.timesteps) == _raw_f32le(mu_control.timesteps)
                and _raw_f32le(scheduler.sigmas) == _raw_f32le(mu_control.sigmas)
            )

            torch.set_num_threads(1)
            latents = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).reshape(
                1, 2, 2, 2, 2
            )
            base = torch.linspace(-0.75, 0.75, 16, dtype=torch.float32).reshape(
                1, 2, 2, 2, 2
            )
            apg_outputs: list[bytes] = []
            latent_outputs: list[bytes] = []
            branch_rows: list[bytes] = []
            stub_evaluations = 0
            oracle_errors: list[float] = []
            reference_momentum: Any | None = None

            for step, timestep in enumerate(scheduler.timesteps):
                conditional = base + numpy.float32((step + 1) * 0.001)
                unconditional = base * numpy.float32(0.25) - numpy.float32(step * 0.0005)
                guider.set_state(
                    step=step,
                    num_inference_steps=MOTIF_STEPS,
                    timestep=timestep,
                )
                states = guider.prepare_inputs({"probe": (conditional, unconditional)})
                branch_ids: list[str] = []
                for state in states:
                    identifier = getattr(state, guider._identifier_key)
                    branch_ids.append(identifier)
                    guider.prepare_models(object())
                    state.noise_pred = (
                        conditional.clone()
                        if identifier == "pred_cond"
                        else unconditional.clone()
                    )
                    guider.cleanup_models(object())
                    stub_evaluations += 1
                if tuple(branch_ids) != ("pred_cond", "pred_uncond"):
                    raise SamplerRuntimeParityError("APG runtime branch order drifted")
                if guider._count_prepared != 2:
                    raise SamplerRuntimeParityError("APG prepare-model call count drifted")
                guided = guider(states)[0]

                difference = (
                    conditional.detach().cpu().numpy()
                    - unconditional.detach().cpu().numpy()
                ).astype(numpy.float32, copy=False)
                if reference_momentum is None:
                    reference_momentum = difference
                else:
                    reference_momentum = (
                        difference + numpy.float32(0.1) * reference_momentum
                    ).astype(numpy.float32)
                oracle = (
                    conditional.detach().cpu().numpy()
                    + numpy.float32(8.0) * reference_momentum
                ).astype(numpy.float32)
                oracle_errors.append(
                    float(numpy.max(numpy.abs(guided.detach().cpu().numpy() - oracle)))
                )

                latents = scheduler.step(
                    guided,
                    timestep,
                    latents,
                    return_dict=False,
                )[0]
                apg_outputs.append(_raw_f32le(guided))
                latent_outputs.append(_raw_f32le(latents))
                branch_rows.append("|".join(branch_ids).encode("ascii"))

            fixture_after = _fixture_inventory(fixture_root)
            cache_after = _inventory_files(cache_roots)
            if cache_before != () or cache_after != ():
                raise SamplerRuntimeParityError("sampler parity wrote into isolated caches")
            if (
                guards.python_network_guard_attempts_observed
                or guards.python_weight_guard_attempts_observed
                or guards.accelerator_execution_api_attempts_observed
            ):
                raise SamplerRuntimeParityError("sampler parity crossed a runtime denial guard")

            sampler_gate = _load_verified_static_sampler_gate()
            static_receipt = sampler_gate.seal_motif_sampler_static_contract(
                model_index_bytes=public["model_index.json"],
                scheduler_config_bytes=public["scheduler/scheduler_config.json"],
                guider_config_bytes=public["guider/guider_config.json"],
                pipeline_source_bytes=(
                    Path(diffusers.__file__).resolve().parent
                    / "pipelines/motif_video/pipeline_motif_video.py"
                ).read_bytes(),
                flow_match_scheduler_source_bytes=(
                    Path(diffusers.__file__).resolve().parent
                    / "schedulers/scheduling_flow_match_euler_discrete.py"
                ).read_bytes(),
                apg_source_bytes=(
                    Path(diffusers.__file__).resolve().parent
                    / "guiders/adaptive_projected_guidance.py"
                ).read_bytes(),
            )
            if not static_receipt.may_support_static_readiness:
                raise SamplerRuntimeParityError("runtime lost its exact static sampler parent")
            program_source_receipts = _program_source_receipts(
                require_loaded_roster=True
            )
            _verify_loaded_runtime_module_origins(verified_targets)
            _reverify_installed_targets(verified_targets)

            fields = dict(
                schema_version=SAMPLER_RUNTIME_PARITY_SCHEMA,
                evidence_class=SAMPLER_RUNTIME_PARITY_EVIDENCE,
                model_id=MOTIF_MODEL_ID,
                checkpoint_revision=MOTIF_CHECKPOINT_REVISION,
                implementation_revision=MOTIF_DIFFUSERS_REVISION,
                static_receipt_sha256=static_receipt.receipt_sha256,
                dependency_lock_schema=CPU_LOCK_SCHEMA,
                dependency_lock_sha256=hashlib.sha256(dependency_lock_bytes).hexdigest(),
                dependency_wheel_manifest_sha256=hashlib.sha256(
                    wheel_manifest_bytes
                ).hexdigest(),
                public_inputs_sha256=hashlib.sha256(public_input_receipt_bytes).hexdigest(),
                interpreter=interpreter,
                python_executable_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
                wheel_archive_receipts=wheel_receipts,
                installed_immutable_wheel_members_verified=sum(
                    row[5] for row in wheel_receipts
                ),
                tooling_distributions=tooling,
                source_receipts=sources,
                program_source_receipts=program_source_receipts,
                resolved_scheduler_module=type(scheduler).__module__,
                resolved_scheduler_class=type(scheduler).__name__,
                scheduler_config_declared_class=scheduler_config["_class_name"],
                effective_scheduler_order=scheduler.order,
                effective_shift=scheduler.shift,
                use_dynamic_shifting=scheduler.config.use_dynamic_shifting,
                calculated_mu=MOTIF_CALCULATED_MU,
                mu_inert_parity_passed=mu_inert,
                steps=MOTIF_STEPS,
                timestep_count=len(scheduler.timesteps),
                sigma_count=len(scheduler.sigmas),
                tensor_hash_schema=F32_SEQUENCE_HASH_SCHEMA,
                realized_timesteps_sha256=realized_timesteps,
                realized_sigmas_sha256=realized_sigmas,
                resolved_guider_module=type(guider).__module__,
                resolved_guider_class=type(guider).__name__,
                apg_parameters=tuple(
                    (key, tuple(value) if isinstance(value, list) else value)
                    for key, value in sorted(guider_config.items())
                    if not key.startswith("_")
                ),
                apg_branch_order=("pred_cond", "pred_uncond"),
                apg_conditions_per_step=2,
                stub_branch_evaluations_total=stub_evaluations,
                real_transformer_forward_calls=0,
                apg_branch_trace_sha256=hashlib.sha256(b"\n".join(branch_rows)).hexdigest(),
                apg_output_trace_sha256=hashlib.sha256(b"".join(apg_outputs)).hexdigest(),
                apg_final_momentum_sha256=hashlib.sha256(
                    _raw_f32le(guider.momentum_buffer.running_average)
                ).hexdigest(),
                apg_oracle_max_abs_error=max(oracle_errors),
                stub_latent_trace_sha256=hashlib.sha256(
                    b"".join(latent_outputs)
                ).hexdigest(),
                stub_final_latent_sha256=hashlib.sha256(_raw_f32le(latents)).hexdigest(),
                fixture_inventory_before=fixture_before,
                fixture_inventory_after=fixture_after,
                cache_files_created=len(cache_after),
                python_network_guard_attempts_observed=(
                    guards.python_network_guard_attempts_observed
                ),
                python_weight_guard_attempts_observed=(
                    guards.python_weight_guard_attempts_observed
                ),
                accelerator_availability_calls_intercepted=(
                    guards.accelerator_availability_calls_intercepted
                ),
                accelerator_execution_api_attempts_observed=(
                    guards.accelerator_execution_api_attempts_observed
                ),
                runtime_parity_passed=True,
                model_execution_passed=False,
                readiness_authority="artifact_none_live_replay_required",
                limitations=_RUNTIME_LIMITATIONS,
                verifier_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                runner_source_sha256=hashlib.sha256(runner_source_bytes).hexdigest(),
            )
            return _build_runtime_receipt(**fields)
        finally:
            guards.restore()
            _restore_environment(previous_environment)


def validate_motif_sampler_runtime_parity_artifact(
    artifact: Mapping[str, Any],
    *,
    dependency_lock_bytes: bytes,
    wheel_manifest_bytes: bytes,
    public_input_receipt_bytes: bytes,
    runner_source_bytes: bytes,
) -> str:
    """Validate persisted evidence without promoting it to live authority."""

    if not isinstance(artifact, Mapping):
        raise TypeError("sampler runtime parity artifact must be a mapping")
    expected_keys = set(MotifSamplerRuntimeParityReceipt.__dataclass_fields__)
    if set(artifact) != expected_keys:
        raise SamplerRuntimeParityError("sampler runtime parity artifact fields drifted")
    locked = parse_cpu_dependency_lock(dependency_lock_bytes)
    wheel_rows = parse_cpu_wheel_manifest(wheel_manifest_bytes, locked)
    decode_public_sampler_inputs(public_input_receipt_bytes)
    if type(runner_source_bytes) is not bytes or not runner_source_bytes:
        raise TypeError("sampler parity runner source must be exact bytes")

    exact: dict[str, Any] = {
        "schema_version": SAMPLER_RUNTIME_PARITY_SCHEMA,
        "evidence_class": SAMPLER_RUNTIME_PARITY_EVIDENCE,
        "model_id": MOTIF_MODEL_ID,
        "checkpoint_revision": MOTIF_CHECKPOINT_REVISION,
        "implementation_revision": MOTIF_DIFFUSERS_REVISION,
        "static_receipt_sha256": SAMPLER_STATIC_RECEIPT_SHA256,
        "dependency_lock_schema": CPU_LOCK_SCHEMA,
        "dependency_lock_sha256": CPU_LOCK_SHA256,
        "dependency_wheel_manifest_sha256": CPU_WHEEL_MANIFEST_SHA256,
        "public_inputs_sha256": PUBLIC_INPUTS_SHA256,
        "interpreter": [
            ["implementation", "CPython"],
            ["machine", "arm64"],
            ["python", "3.11.7"],
            ["system", "Darwin"],
        ],
        "python_executable_sha256": PYTHON_EXECUTABLE_SHA256,
        "tooling_distributions": [["pip", "23.2.1"], ["setuptools", "65.5.0"]],
        "source_receipts": [list(row) for row in _EXPECTED_SOURCE_RECEIPTS],
        "program_source_receipts": [list(row) for row in _program_source_receipts()],
        "resolved_scheduler_module": (
            "diffusers.schedulers.scheduling_flow_match_euler_discrete"
        ),
        "resolved_scheduler_class": "FlowMatchEulerDiscreteScheduler",
        "scheduler_config_declared_class": "DPMSolverMultistepScheduler",
        "effective_scheduler_order": 1,
        "effective_shift": 1.0,
        "use_dynamic_shifting": False,
        "calculated_mu": MOTIF_CALCULATED_MU,
        "mu_inert_parity_passed": True,
        "steps": MOTIF_STEPS,
        "timestep_count": 50,
        "sigma_count": 51,
        "tensor_hash_schema": F32_SEQUENCE_HASH_SCHEMA,
        "realized_timesteps_sha256": MOTIF_TIMESTEPS_F32LE_SHA256,
        "realized_sigmas_sha256": MOTIF_SIGMAS_F32LE_SHA256,
        "resolved_guider_module": "diffusers.guiders.adaptive_projected_guidance",
        "resolved_guider_class": "AdaptiveProjectedGuidance",
        "apg_parameters": [
            [name, list(value) if type(value) is tuple else value]
            for name, value in _EXPECTED_APG_PARAMETERS
        ],
        "apg_branch_order": ["pred_cond", "pred_uncond"],
        "apg_conditions_per_step": 2,
        "stub_branch_evaluations_total": 100,
        "real_transformer_forward_calls": 0,
        "apg_branch_trace_sha256": APG_BRANCH_TRACE_SHA256,
        "apg_output_trace_sha256": APG_OUTPUT_TRACE_SHA256,
        "apg_final_momentum_sha256": APG_FINAL_MOMENTUM_SHA256,
        "apg_oracle_max_abs_error": APG_ORACLE_MAX_ABS_ERROR,
        "stub_latent_trace_sha256": STUB_LATENT_TRACE_SHA256,
        "stub_final_latent_sha256": STUB_FINAL_LATENT_SHA256,
        "cache_files_created": 0,
        "installed_immutable_wheel_members_verified": 16_331,
        "python_network_guard_attempts_observed": 0,
        "python_weight_guard_attempts_observed": 0,
        "accelerator_availability_calls_intercepted": 3,
        "accelerator_execution_api_attempts_observed": 0,
        "runtime_parity_passed": True,
        "model_execution_passed": False,
        "readiness_authority": "artifact_none_live_replay_required",
        "limitations": list(_RUNTIME_LIMITATIONS),
    }
    for name, expected in exact.items():
        actual = artifact[name]
        if actual != expected or type(actual) is not type(expected):
            raise SamplerRuntimeParityError(f"sampler parity artifact field drifted: {name}")

    fixture = [
        [path, size, digest]
        for path, (size, digest) in sorted(_EXPECTED_PUBLIC_IDENTITIES.items())
    ]
    if artifact["fixture_inventory_before"] != fixture or artifact[
        "fixture_inventory_after"
    ] != fixture:
        raise SamplerRuntimeParityError("sampler parity artifact fixture drifted")

    expected_wheels = [list(row) for row in wheel_rows]
    if artifact["wheel_archive_receipts"] != expected_wheels:
        raise SamplerRuntimeParityError("sampler parity artifact wheel receipts drifted")

    if artifact["verifier_source_sha256"] != hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest():
        raise SamplerRuntimeParityError("sampler parity artifact verifier source drifted")
    if artifact["runner_source_sha256"] != hashlib.sha256(runner_source_bytes).hexdigest():
        raise SamplerRuntimeParityError("sampler parity artifact runner source drifted")
    projection = {name: value for name, value in artifact.items() if name != "receipt_sha256"}
    if artifact["receipt_sha256"] != canonical_sha256(projection):
        raise SamplerRuntimeParityError("sampler parity artifact receipt digest drifted")
    return require_sha256(artifact["receipt_sha256"], "sampler runtime parity artifact")
