"""Factory-produced end-to-end wall-clock and memory evidence.

Offline probes remain useful for hostile contract tests, but carry an explicit
``offline_test`` evidence class.  Only the opt-in CUDA factory can produce a
``torch_cuda_decisive`` backend; importing this module never imports torch or
touches a device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import inspect
import math
import platform
import resource
import sys
import time
from types import CodeType, FunctionType, ModuleType
from typing import Any, Callable

from .cases import AttemptReceipt, GenerationCase
from .contracts import GenerationSettings
from .custody import canonical_json_bytes, canonical_sha256, require_sha256
from .readiness import ReadinessEvidence


OFFLINE_TEST_EVIDENCE = "offline_test"
TORCH_CUDA_DECISIVE_EVIDENCE = "torch_cuda_decisive"
_EVIDENCE_CLASSES = {OFFLINE_TEST_EVIDENCE, TORCH_CUDA_DECISIVE_EVIDENCE}
_BACKEND_PAIRS = {
    "offline_stdlib_v1": OFFLINE_TEST_EVIDENCE,
    "torch_cuda_v1": TORCH_CUDA_DECISIVE_EVIDENCE,
}
_PROFILING_FACTORY_TOKEN = object()


class ProfiledAttemptError(RuntimeError):
    """Carries the measured failed-attempt receipt through exception handling."""

    def __init__(self, receipt: AttemptReceipt) -> None:
        super().__init__(f"profiled attempt failed with status={receipt.status}")
        self.receipt = receipt


def _constant_projection(value: object) -> object:
    """Stable code-constant projection immune to CPython adaptive quickening."""

    if isinstance(value, CodeType):
        return {"code_sha256": _code_sha256(value)}
    if type(value) is bytes:
        return {"bytes_sha256": hashlib.sha256(value).hexdigest(), "length": len(value)}
    if type(value) is tuple:
        return {"tuple": tuple(_constant_projection(item) for item in value)}
    if type(value) is frozenset:
        projected = tuple(_constant_projection(item) for item in value)
        return {"frozenset": tuple(sorted(projected, key=repr))}
    if value is None or type(value) in {bool, int, float, complex, str}:
        return {"literal_type": type(value).__name__, "repr": repr(value)}
    return {"constant_type": type(value).__qualname__, "repr": repr(value)}


def _code_sha256(code: CodeType) -> str:
    return canonical_sha256(
        {
            "argcount": code.co_argcount,
            "bytecode_sha256": hashlib.sha256(code.co_code).hexdigest(),
            "cellvars": code.co_cellvars,
            "constants": tuple(_constant_projection(item) for item in code.co_consts),
            "exceptiontable_sha256": hashlib.sha256(code.co_exceptiontable).hexdigest(),
            "filename": code.co_filename,
            "firstlineno": code.co_firstlineno,
            "flags": code.co_flags,
            "freevars": code.co_freevars,
            "kwonlyargcount": code.co_kwonlyargcount,
            "linetable_sha256": hashlib.sha256(code.co_linetable).hexdigest(),
            "name": code.co_name,
            "names": code.co_names,
            "posonlyargcount": code.co_posonlyargcount,
            "qualname": code.co_qualname,
            "schema_version": "video-compression-python-code/v1",
            "stacksize": code.co_stacksize,
            "varnames": code.co_varnames,
        }
    )


def _function_code_sha256(function: FunctionType) -> str:
    return _code_sha256(function.__code__)


def _entrypoint_sha256(
    function: Callable[[GenerationCase], "DecodedVideoArtifact"],
) -> str:
    """Bind the exact Python entrypoint bytecode, not a caller-supplied label."""

    if not isinstance(function, FunctionType):
        raise TypeError("profile workload entrypoint must be a plain Python function")
    code = function.__code__
    if code.co_argcount != 1 or code.co_posonlyargcount > 1 or code.co_kwonlyargcount:
        raise TypeError("profile workload entrypoint must accept exactly one generation case")
    if function.__closure__ or function.__defaults__ or function.__kwdefaults__:
        raise ValueError("profile workload entrypoint cannot hide state in closures or defaults")
    return canonical_sha256(
        {
            "bytecode_sha256": _function_code_sha256(function),
            "module": function.__module__,
            "qualified_name": function.__qualname__,
        }
    )


def profile_workload_source_bytes(
    function: Callable[[GenerationCase], "DecodedVideoArtifact"],
) -> bytes:
    """Return the exact inspectable source that a workload receipt must retain."""

    _entrypoint_sha256(function)
    try:
        source = inspect.getsource(function).encode("utf-8")
    except (OSError, TypeError) as exc:
        raise ValueError("profile workload entrypoint source is not inspectable") from exc
    if not source:
        raise ValueError("profile workload entrypoint source is empty")
    return source


def _artifact_projection(
    *,
    content_sha256: str,
    byte_length: int,
    frames: int,
    height: int,
    width: int,
) -> dict[str, object]:
    return {
        "byte_length": byte_length,
        "content_sha256": content_sha256,
        "schema_version": "video-compression-decoded-video-artifact/v1",
        "shape": (frames, height, width),
    }


@dataclass(frozen=True, init=False)
class DecodedVideoArtifact:
    """Exact retained decoded-frame bytes and their physical output shape."""

    canonical_bytes: bytes
    content_sha256: str
    frames: int
    height: int
    width: int
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("decoded video artifacts must come from seal_decoded_video_artifact")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "DecodedVideoArtifact":
        if token is not _PROFILING_FACTORY_TOKEN:
            raise TypeError("decoded-artifact factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("decoded-artifact factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        projection = _artifact_projection(
            content_sha256=value.content_sha256,
            byte_length=len(value.canonical_bytes),
            frames=value.frames,
            height=value.height,
            width=value.width,
        )
        object.__setattr__(value, "artifact_sha256", canonical_sha256(projection))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if type(self.canonical_bytes) is not bytes or not self.canonical_bytes:
            raise TypeError("decoded artifact needs retained non-empty canonical bytes")
        if any(
            type(item) is not int or item <= 0
            for item in (self.frames, self.height, self.width)
        ):
            raise ValueError("decoded artifact shape must contain positive integers")
        content = hashlib.sha256(self.canonical_bytes).hexdigest()
        if content != require_sha256(self.content_sha256, "decoded artifact content"):
            raise ValueError("decoded artifact bytes crossed their content receipt")
        projection = _artifact_projection(
            content_sha256=content,
            byte_length=len(self.canonical_bytes),
            frames=self.frames,
            height=self.height,
            width=self.width,
        )
        if canonical_sha256(projection) != require_sha256(
            self.artifact_sha256, "decoded artifact"
        ):
            raise ValueError("decoded artifact bytes/shape crossed their artifact receipt")

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def seal_decoded_video_artifact(
    canonical_bytes: bytes,
    *,
    frames: int,
    height: int,
    width: int,
) -> DecodedVideoArtifact:
    """Retain and hash the exact canonical decoded output bytes."""

    if type(canonical_bytes) is not bytes:
        raise TypeError("decoded artifact canonical bytes must be bytes")
    retained = bytes(canonical_bytes)
    return DecodedVideoArtifact._create(
        _PROFILING_FACTORY_TOKEN,
        canonical_bytes=retained,
        content_sha256=hashlib.sha256(retained).hexdigest(),
        frames=frames,
        height=height,
        width=width,
    )


@dataclass(frozen=True, init=False)
class ProfileWorkload:
    """Factory-bound callable plus the exact method/dependency bytes it may execute."""

    function: Callable[[GenerationCase], DecodedVideoArtifact]
    workload_id: str
    method_sha256: str
    method_source_bytes: bytes
    method_source_sha256: str
    dependency_manifest_bytes: bytes
    dependency_manifest_sha256: str
    entrypoint_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("profile workloads must come from bind_profile_workload")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "ProfileWorkload":
        if token is not _PROFILING_FACTORY_TOKEN:
            raise TypeError("profile-workload factory token crossed")
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("profile-workload factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if type(self.workload_id) is not str or not self.workload_id:
            raise ValueError("profile workload needs a stable non-empty id")
        require_sha256(self.method_sha256, "profile workload method")
        if type(self.method_source_bytes) is not bytes or not self.method_source_bytes:
            raise TypeError("profile workload needs retained non-empty method source bytes")
        if self.method_source_bytes != profile_workload_source_bytes(self.function):
            raise ValueError("profile workload source bytes do not implement its entrypoint")
        if hashlib.sha256(self.method_source_bytes).hexdigest() != require_sha256(
            self.method_source_sha256, "profile workload method source"
        ):
            raise ValueError("profile workload method-source bytes crossed their receipt")
        if (
            type(self.dependency_manifest_bytes) is not bytes
            or not self.dependency_manifest_bytes
        ):
            raise TypeError("profile workload needs retained dependency-manifest bytes")
        if hashlib.sha256(self.dependency_manifest_bytes).hexdigest() != require_sha256(
            self.dependency_manifest_sha256,
            "profile workload dependency manifest",
        ):
            raise ValueError("profile workload dependency bytes crossed their receipt")
        if _entrypoint_sha256(self.function) != require_sha256(
            self.entrypoint_sha256, "profile workload entrypoint"
        ):
            raise ValueError("profile workload callable crossed its bytecode receipt")

    def __post_init__(self) -> None:
        self.assert_integrity()

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(
            {
                "dependency_manifest_sha256": self.dependency_manifest_sha256,
                "entrypoint_sha256": self.entrypoint_sha256,
                "method_sha256": self.method_sha256,
                "method_source_sha256": self.method_source_sha256,
                "schema_version": "video-compression-profile-workload/v1",
                "workload_id": self.workload_id,
            }
        )


def bind_profile_workload(
    function: Callable[[GenerationCase], DecodedVideoArtifact],
    *,
    workload_id: str,
    method_sha256: str,
    method_source_bytes: bytes,
    dependency_manifest_bytes: bytes,
) -> ProfileWorkload:
    """Seal an entrypoint before a profiling session is constructed."""

    if type(method_source_bytes) is not bytes:
        raise TypeError("profile workload method source must be bytes")
    if type(dependency_manifest_bytes) is not bytes:
        raise TypeError("profile workload dependency manifest must be bytes")
    retained_source = bytes(method_source_bytes)
    if retained_source != profile_workload_source_bytes(function):
        raise ValueError("profile workload source bytes must equal the bound entrypoint source")
    return ProfileWorkload._create(
        _PROFILING_FACTORY_TOKEN,
        function=function,
        workload_id=workload_id,
        method_sha256=require_sha256(method_sha256, "profile workload method"),
        method_source_bytes=retained_source,
        method_source_sha256=hashlib.sha256(retained_source).hexdigest(),
        dependency_manifest_bytes=bytes(dependency_manifest_bytes),
        dependency_manifest_sha256=hashlib.sha256(dependency_manifest_bytes).hexdigest(),
        entrypoint_sha256=_entrypoint_sha256(function),
    )


def _backend_projection(backend: "ProfileBackend") -> dict[str, object]:
    return {
        "accelerator_runtime_version": backend.accelerator_runtime_version,
        "backend_kind": backend.backend_kind,
        "compute_authorization_sha256": backend.compute_authorization_sha256,
        "device_identity_sha256": backend.device_identity_sha256,
        "device_index": backend.device_index,
        "device_name": backend.device_name,
        "device_total_memory_bytes": backend.device_total_memory_bytes,
        "environment_sha256": backend.environment_sha256,
        "evidence_class": backend.evidence_class,
        "probe_implementation_sha256": backend.probe_implementation_sha256,
        "runtime_version": backend.runtime_version,
        "schema_version": "video-compression-profile-backend/v1",
    }


@dataclass(frozen=True, init=False)
class ProfileBackend:
    """Fixed measurement implementation; decisive probes are never injected."""

    backend_kind: str
    evidence_class: str
    compute_authorization: ReadinessEvidence | None = field(
        repr=False, compare=False
    )
    environment_bytes: bytes
    environment_sha256: str
    device_index: int
    device_name: str
    device_identity_sha256: str
    device_total_memory_bytes: int
    runtime_version: str
    accelerator_runtime_version: str
    probe_implementation_sha256: str
    _runtime: ModuleType | None = field(repr=False, compare=False)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("profile backends must come from a backend factory")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "ProfileBackend":
        if token is not _PROFILING_FACTORY_TOKEN:
            raise TypeError("profile-backend factory token crossed")
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError("profile-backend factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if self.backend_kind not in _BACKEND_PAIRS:
            raise ValueError("profile backend kind is unknown")
        if self.evidence_class != _BACKEND_PAIRS[self.backend_kind]:
            raise ValueError("profile backend crossed its evidence class")
        if self.evidence_class not in _EVIDENCE_CLASSES:
            raise ValueError("profile evidence class is unknown")
        if type(self.environment_bytes) is not bytes or not self.environment_bytes:
            raise TypeError("profile backend needs retained environment bytes")
        if hashlib.sha256(self.environment_bytes).hexdigest() != require_sha256(
            self.environment_sha256, "profile backend environment"
        ):
            raise ValueError("profile backend environment bytes crossed their receipt")
        if type(self.device_index) is not int or self.device_index < -1:
            raise ValueError("profile backend device index is malformed")
        if type(self.device_name) is not str or not self.device_name:
            raise ValueError("profile backend needs a concrete device name")
        require_sha256(self.device_identity_sha256, "profile backend device identity")
        require_sha256(self.probe_implementation_sha256, "profile backend probes")
        if self.probe_implementation_sha256 != _profile_backend_probe_sha256():
            raise ValueError("profile backend probe implementation crossed its receipt")
        if type(self.device_total_memory_bytes) is not int or self.device_total_memory_bytes < 0:
            raise ValueError("profile backend device memory is malformed")
        if not self.runtime_version or not self.accelerator_runtime_version:
            raise ValueError("profile backend runtime versions must be retained")
        if self.evidence_class == OFFLINE_TEST_EVIDENCE:
            if (
                self._runtime is not None
                or self.device_index != -1
                or self.compute_authorization is not None
            ):
                raise ValueError("offline profile backend cannot carry a device runtime")
        else:
            if (
                not isinstance(self._runtime, ModuleType)
                or self._runtime.__name__ != "torch"
                or self.device_index < 0
                or self.device_total_memory_bytes <= 0
            ):
                raise ValueError("decisive CUDA backend lacks a concrete torch device")
            if type(self.compute_authorization) is not ReadinessEvidence:
                raise ValueError(
                    "decisive backend lacks typed compute authorization evidence"
                )
            self.compute_authorization.assert_integrity()
            if not self.compute_authorization.may_download_or_compute:
                raise ValueError(
                    "decisive backend compute authorization is not fully gated"
                )
        if canonical_sha256(_backend_projection(self)) != self.receipt_sha256:
            raise ValueError("profile backend fields crossed their receipt")

    def __post_init__(self) -> None:
        self.assert_integrity()

    @property
    def receipt_sha256(self) -> str:
        return canonical_sha256(_backend_projection(self))

    @property
    def compute_authorization_sha256(self) -> str | None:
        if self.compute_authorization is None:
            return None
        return self.compute_authorization.receipt_sha256

    def synchronize(self) -> None:
        self.assert_integrity()
        if self.evidence_class == TORCH_CUDA_DECISIVE_EVIDENCE:
            assert self._runtime is not None
            self._runtime.cuda.synchronize(self.device_index)

    def reset_peak_memory(self) -> None:
        self.assert_integrity()
        if self.evidence_class == TORCH_CUDA_DECISIVE_EVIDENCE:
            assert self._runtime is not None
            self._runtime.cuda.reset_peak_memory_stats(self.device_index)

    def clock_ns(self) -> int:
        return time.perf_counter_ns()

    def classify_failure(self, error: Exception) -> str:
        """Classify only concrete language/runtime failures owned by this backend."""

        if isinstance(error, MemoryError):
            return "oom"
        if isinstance(error, TimeoutError):
            return "timeout"
        if self.evidence_class == TORCH_CUDA_DECISIVE_EVIDENCE:
            assert self._runtime is not None
            runtime_oom_types = []
            for owner in (self._runtime, self._runtime.cuda):
                candidate = getattr(owner, "OutOfMemoryError", None)
                if isinstance(candidate, type) and issubclass(candidate, Exception):
                    runtime_oom_types.append(candidate)
            if runtime_oom_types and isinstance(error, tuple(runtime_oom_types)):
                return "oom"
        return "exception"

    def peak_memory(self) -> tuple[int, int, int, int]:
        self.assert_integrity()
        if self.evidence_class == TORCH_CUDA_DECISIVE_EVIDENCE:
            assert self._runtime is not None
            allocated = int(self._runtime.cuda.max_memory_allocated(self.device_index))
            reserved = int(self._runtime.cuda.max_memory_reserved(self.device_index))
            process = int(self._runtime.cuda.memory_reserved(self.device_index))
        else:
            allocated = reserved = process = 0
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = int(usage if sys.platform == "darwin" else usage * 1024)
        return allocated, reserved, process, max(rss, 0)


def _profile_backend_probe_sha256() -> str:
    return canonical_sha256(
        {
            "classify_failure": _function_code_sha256(ProfileBackend.classify_failure),
            "clock_ns": _function_code_sha256(ProfileBackend.clock_ns),
            "peak_memory": _function_code_sha256(ProfileBackend.peak_memory),
            "reset_peak_memory": _function_code_sha256(ProfileBackend.reset_peak_memory),
            "schema_version": "video-compression-profile-probes/v1",
            "synchronize": _function_code_sha256(ProfileBackend.synchronize),
        }
    )


def make_offline_test_profile_backend() -> ProfileBackend:
    """Create an honest non-decisive backend for hostile CPU-only tests."""

    environment_bytes = canonical_json_bytes(
        {
            "backend_kind": "offline_stdlib_v1",
            "machine": platform.machine(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "schema_version": "video-compression-runtime-environment/v1",
        }
    )
    device_name = "offline-cpu"
    return ProfileBackend._create(
        _PROFILING_FACTORY_TOKEN,
        backend_kind="offline_stdlib_v1",
        evidence_class=OFFLINE_TEST_EVIDENCE,
        compute_authorization=None,
        environment_bytes=environment_bytes,
        environment_sha256=hashlib.sha256(environment_bytes).hexdigest(),
        device_index=-1,
        device_name=device_name,
        device_identity_sha256=canonical_sha256(
            {"device_name": device_name, "evidence_class": OFFLINE_TEST_EVIDENCE}
        ),
        device_total_memory_bytes=0,
        runtime_version=platform.python_version(),
        accelerator_runtime_version="none",
        probe_implementation_sha256=_profile_backend_probe_sha256(),
        _runtime=None,
    )


def make_torch_cuda_decisive_profile_backend(
    *,
    readiness: ReadinessEvidence | None = None,
    device_index: int = 0,
) -> ProfileBackend:
    """Remain inert until authenticated target/cost-bound capability exists.

    Keeping the production signature makes the eventual integration boundary
    explicit, but neither a caller-built readiness object nor any digest string
    can currently cause a Torch import, CUDA discovery, or device probe.
    """

    if type(device_index) is not int or device_index < 0:
        raise ValueError("CUDA profile device index must be a non-negative integer")
    raise PermissionError(
        "decisive CUDA profiling is unavailable until a host-authenticated, "
        "target/cost-bound launch capability and production backend factory "
        "are implemented"
    )


def _warmup_projection(receipt: "WarmupReceipt") -> dict[str, object]:
    return {
        "arm_id": receipt.arm_id,
        "backend_sha256": receipt.backend_sha256,
        "environment_sha256": receipt.environment_sha256,
        "evidence_class": receipt.evidence_class,
        "execution_contract_sha256": receipt.execution_contract_sha256,
        "schema_version": "video-compression-profile-warmup/v1",
        "settings_sha256": receipt.settings_sha256,
        "warmup_case_digests": receipt.warmup_case_digests,
        "warmup_output_sha256s": receipt.warmup_output_sha256s,
        "warmup_runs": receipt.warmup_runs,
        "workload_sha256": receipt.workload_sha256,
    }


@dataclass(frozen=True, init=False)
class WarmupReceipt:
    arm_id: str
    backend_sha256: str
    environment_sha256: str
    evidence_class: str
    execution_contract_sha256: str
    settings_sha256: str
    warmup_case_digests: tuple[str, ...]
    warmup_output_sha256s: tuple[str, ...]
    warmup_runs: int
    workload_sha256: str
    artifact_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("warmup receipts must come from prepare_profile_session")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "WarmupReceipt":
        if token is not _PROFILING_FACTORY_TOKEN:
            raise TypeError("warmup-receipt factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"artifact_sha256"}
        if set(fields) != expected:
            raise ValueError("warmup-receipt factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "artifact_sha256", canonical_sha256(_warmup_projection(value)))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not self.arm_id or self.evidence_class not in _EVIDENCE_CLASSES:
            raise ValueError("warmup receipt address/evidence class is malformed")
        for name in (
            "backend_sha256",
            "environment_sha256",
            "execution_contract_sha256",
            "settings_sha256",
            "workload_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if type(self.warmup_runs) is not int or self.warmup_runs <= 0:
            raise ValueError("warmup receipt needs a positive frozen run count")
        if not self.warmup_case_digests or len(set(self.warmup_case_digests)) != len(
            self.warmup_case_digests
        ):
            raise ValueError("warmup receipt needs unique addressed cases")
        for digest in self.warmup_case_digests:
            require_sha256(digest, "warmup case")
        if len(self.warmup_output_sha256s) != self.warmup_runs * len(
            self.warmup_case_digests
        ):
            raise ValueError("warmup outputs do not prove the frozen execution count")
        for digest in self.warmup_output_sha256s:
            require_sha256(digest, "warmup output")
        if canonical_sha256(_warmup_projection(self)) != require_sha256(
            self.artifact_sha256, "warmup artifact"
        ):
            raise ValueError("warmup receipt crossed its executed evidence")

    def __post_init__(self) -> None:
        self.assert_integrity()

    @property
    def receipt_sha256(self) -> str:
        return self.artifact_sha256


def _session_projection(session: "ProfileSession") -> dict[str, object]:
    return {
        "arm_id": session.arm_id,
        "backend_sha256": session.backend.receipt_sha256,
        "environment_sha256": session.backend.environment_sha256,
        "evidence_class": session.backend.evidence_class,
        "execution_contract_sha256": session.execution_contract_sha256,
        "schema_version": "video-compression-profile-session/v1",
        "settings_sha256": session.settings_sha256,
        "warmup_receipt_sha256": session.warmup_receipt.receipt_sha256,
        "workload_sha256": session.workload.receipt_sha256,
    }


@dataclass(init=False)
class ProfileSession:
    """One warmed arm/runtime pairing with append-only per-case attempts."""

    workload: ProfileWorkload
    backend: ProfileBackend
    arm_id: str
    execution_contract_sha256: str
    settings_sha256: str
    warmup_receipt: WarmupReceipt
    session_sha256: str
    _attempts_by_case: dict[str, list[AttemptReceipt]] = field(repr=False)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("profile sessions must come from prepare_profile_session")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "ProfileSession":
        if token is not _PROFILING_FACTORY_TOKEN:
            raise TypeError("profile-session factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"session_sha256", "_attempts_by_case"}
        if set(fields) != expected:
            raise ValueError("profile-session factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(value, "_attempts_by_case", {})
        object.__setattr__(value, "session_sha256", canonical_sha256(_session_projection(value)))
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if not isinstance(self.workload, ProfileWorkload):
            raise TypeError("profile session needs a factory-bound workload")
        if not isinstance(self.backend, ProfileBackend):
            raise TypeError("profile session needs a factory-bound backend")
        if not isinstance(self.warmup_receipt, WarmupReceipt):
            raise TypeError("profile session needs factory-produced warmup evidence")
        self.workload.assert_integrity()
        self.backend.assert_integrity()
        self.warmup_receipt.assert_integrity()
        if type(self.arm_id) is not str or not self.arm_id:
            raise ValueError("profile session arm id is malformed")
        for name in ("execution_contract_sha256", "settings_sha256"):
            require_sha256(getattr(self, name), name)
        if (
            self.warmup_receipt.arm_id != self.arm_id
            or self.warmup_receipt.backend_sha256 != self.backend.receipt_sha256
            or self.warmup_receipt.environment_sha256 != self.backend.environment_sha256
            or self.warmup_receipt.evidence_class != self.backend.evidence_class
            or self.warmup_receipt.execution_contract_sha256
            != self.execution_contract_sha256
            or self.warmup_receipt.settings_sha256 != self.settings_sha256
            or self.warmup_receipt.workload_sha256 != self.workload.receipt_sha256
        ):
            raise ValueError("profile session crossed its warmup/workload/backend custody")
        if canonical_sha256(_session_projection(self)) != require_sha256(
            self.session_sha256, "profile session"
        ):
            raise ValueError("profile session crossed its receipt")
        if type(self._attempts_by_case) is not dict:
            raise TypeError("profile session attempt state is malformed")
        for case_digest, attempts in self._attempts_by_case.items():
            require_sha256(case_digest, "profile session attempt case")
            if type(attempts) is not list:
                raise TypeError("profile session attempt prefix is malformed")
            for index, attempt in enumerate(attempts):
                attempt.__post_init__()
                if (
                    attempt.case_digest != case_digest
                    or attempt.arm_id != self.arm_id
                    or attempt.execution_contract_sha256
                    != self.execution_contract_sha256
                    or attempt.attempt_index != index
                ):
                    raise ValueError("profile session attempt prefix crossed custody")
            if any(row.status == "success" for row in attempts[:-1]):
                raise ValueError("profile session continued after a terminal success")

    @property
    def receipt_sha256(self) -> str:
        return self.session_sha256

    def attempts_for(self, case: GenerationCase) -> tuple[AttemptReceipt, ...]:
        return tuple(self._attempts_by_case.get(case.digest, ()))

    def _append_attempt(self, receipt: AttemptReceipt) -> None:
        rows = self._attempts_by_case.setdefault(receipt.case_digest, [])
        if receipt.attempt_index != len(rows):
            raise ValueError("profile session attempts must be append-only")
        rows.append(receipt)


def prepare_profile_session(
    workload: ProfileWorkload,
    backend: ProfileBackend,
    *,
    generation_settings: GenerationSettings,
    arm_id: str,
    execution_contract_sha256: str,
    warmup_cases: tuple[GenerationCase, ...],
) -> ProfileSession:
    """Execute the frozen warm-up program and open an append-only profile session."""

    if not isinstance(workload, ProfileWorkload):
        raise TypeError("profile session preparation needs a factory-bound workload")
    if not isinstance(backend, ProfileBackend):
        raise TypeError("profile session preparation needs a factory-bound backend")
    if not isinstance(generation_settings, GenerationSettings):
        raise TypeError("profile session preparation needs exact GenerationSettings")
    workload.assert_integrity()
    backend.assert_integrity()
    generation_settings.__post_init__()
    if type(arm_id) is not str or not arm_id:
        raise ValueError("profile session arm id must not be empty")
    execution_contract_sha256 = require_sha256(
        execution_contract_sha256, "profile execution contract"
    )
    if type(warmup_cases) is not tuple or not warmup_cases:
        raise TypeError("profile session needs a non-empty frozen warmup-case tuple")
    if any(not isinstance(case, GenerationCase) for case in warmup_cases):
        raise TypeError("profile warmup roster needs GenerationCase values")
    if len({case.digest for case in warmup_cases}) != len(warmup_cases):
        raise ValueError("profile warmup cases must be unique")
    if any(
        case.settings_sha256 != generation_settings.digest or case.partition == "heldout"
        for case in warmup_cases
    ):
        raise ValueError("profile warmup cases crossed settings or used held-out custody")

    output_receipts: list[str] = []
    for _run_index in range(generation_settings.warmup_runs):
        for case in warmup_cases:
            backend.synchronize()
            output = workload.function(case)
            if not isinstance(output, DecodedVideoArtifact):
                raise TypeError("profile workload warmup must return DecodedVideoArtifact")
            output.assert_integrity()
            backend.synchronize()
            output_receipts.append(output.receipt_sha256)
    warmup = WarmupReceipt._create(
        _PROFILING_FACTORY_TOKEN,
        arm_id=arm_id,
        backend_sha256=backend.receipt_sha256,
        environment_sha256=backend.environment_sha256,
        evidence_class=backend.evidence_class,
        execution_contract_sha256=execution_contract_sha256,
        settings_sha256=generation_settings.digest,
        warmup_case_digests=tuple(case.digest for case in warmup_cases),
        warmup_output_sha256s=tuple(output_receipts),
        warmup_runs=generation_settings.warmup_runs,
        workload_sha256=workload.receipt_sha256,
    )
    return ProfileSession._create(
        _PROFILING_FACTORY_TOKEN,
        workload=workload,
        backend=backend,
        arm_id=arm_id,
        execution_contract_sha256=execution_contract_sha256,
        settings_sha256=generation_settings.digest,
        warmup_receipt=warmup,
    )


def _run_profile_projection(profile: "RunProfile") -> dict[str, object]:
    return {
        "arm_id": profile.arm_id,
        "backend_kind": profile.backend_kind,
        "backend_sha256": profile.backend_sha256,
        "case_digest": profile.case_digest,
        "case_id": profile.case_id,
        "elapsed_ns": profile.elapsed_ns,
        "environment_sha256": profile.environment_sha256,
        "evidence_class": profile.evidence_class,
        "execution_contract_sha256": profile.execution_contract_sha256,
        "output_sha256": profile.output_sha256,
        "output_shape": (
            profile.output_frames,
            profile.output_height,
            profile.output_width,
        ),
        "peak_cpu_rss_bytes": profile.peak_cpu_rss_bytes,
        "peak_device_process_bytes": profile.peak_device_process_bytes,
        "peak_vram_allocated_bytes": profile.peak_vram_allocated_bytes,
        "peak_vram_reserved_bytes": profile.peak_vram_reserved_bytes,
        "prompt_group_id": profile.prompt_group_id,
        "schema_version": "video-compression-run-profile/v2",
        "scope": profile.scope,
        "session_sha256": profile.session_sha256,
        "settings_sha256": profile.settings_sha256,
        "terminal_attempt_sha256": profile.terminal_attempt_sha256,
        "warmup_receipt_sha256": profile.warmup_receipt_sha256,
        "workload_sha256": profile.workload_sha256,
    }


@dataclass(frozen=True, init=False)
class RunProfile:
    case_id: str
    case_digest: str
    prompt_group_id: str
    settings_sha256: str
    environment_sha256: str
    arm_id: str
    execution_contract_sha256: str
    workload_sha256: str
    backend_sha256: str
    backend_kind: str
    evidence_class: str
    session_sha256: str
    warmup_receipt_sha256: str
    terminal_attempt_sha256: str
    elapsed_ns: int
    peak_vram_allocated_bytes: int
    peak_vram_reserved_bytes: int
    peak_device_process_bytes: int
    peak_cpu_rss_bytes: int
    output_sha256: str
    output_frames: int
    output_height: int
    output_width: int
    scope: str
    measurement_sha256: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("run profiles must come from profile_call")

    @classmethod
    def _create(cls, token: object, **fields: object) -> "RunProfile":
        if token is not _PROFILING_FACTORY_TOKEN:
            raise TypeError("run-profile factory token crossed")
        expected = set(cls.__dataclass_fields__) - {"measurement_sha256"}
        if set(fields) != expected:
            raise ValueError("run-profile factory fields drifted")
        value = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(value, name, item)
        object.__setattr__(
            value,
            "measurement_sha256",
            canonical_sha256(_run_profile_projection(value)),
        )
        value.assert_integrity()
        return value

    def assert_integrity(self) -> None:
        if (
            not self.case_id
            or not self.prompt_group_id
            or not self.arm_id
            or type(self.elapsed_ns) is not int
            or self.elapsed_ns <= 0
        ):
            raise ValueError("profile requires an addressed positive duration")
        for name in (
            "case_digest",
            "settings_sha256",
            "environment_sha256",
            "execution_contract_sha256",
            "workload_sha256",
            "backend_sha256",
            "session_sha256",
            "warmup_receipt_sha256",
            "terminal_attempt_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if (
            self.backend_kind not in _BACKEND_PAIRS
            or self.evidence_class != _BACKEND_PAIRS[self.backend_kind]
        ):
            raise ValueError("run profile crossed its backend evidence class")
        memories = (
            self.peak_vram_allocated_bytes,
            self.peak_vram_reserved_bytes,
            self.peak_device_process_bytes,
            self.peak_cpu_rss_bytes,
        )
        if any(type(item) is not int or item < 0 for item in memories):
            raise ValueError("profile memory receipt is malformed")
        if self.peak_vram_reserved_bytes < self.peak_vram_allocated_bytes:
            raise ValueError("reserved VRAM cannot be smaller than allocated VRAM")
        require_sha256(self.output_sha256, "profile output artifact")
        if any(
            type(item) is not int or item <= 0
            for item in (self.output_frames, self.output_height, self.output_width)
        ):
            raise ValueError("profile output shape is malformed")
        if self.scope != "request_to_decoded_frames":
            raise ValueError("only the preregistered end-to-end scope is profile evidence")
        if canonical_sha256(_run_profile_projection(self)) != require_sha256(
            self.measurement_sha256, "run-profile measurement"
        ):
            raise ValueError("run-profile fields crossed measured bytes")

    def __post_init__(self) -> None:
        self.assert_integrity()

    @property
    def receipt_sha256(self) -> str:
        return self.measurement_sha256


def profile_call(
    session: ProfileSession,
    case: GenerationCase,
) -> tuple[DecodedVideoArtifact, RunProfile, AttemptReceipt]:
    """Measure one case through the warmed session-owned backend."""

    if not isinstance(session, ProfileSession):
        raise TypeError("profiling requires a factory-produced profile session")
    if not isinstance(case, GenerationCase):
        raise TypeError("profiling requires an exact GenerationCase")
    session.assert_integrity()
    if case.settings_sha256 != session.settings_sha256:
        raise ValueError("profile case crossed the session generation settings")
    prior_attempts = session.attempts_for(case)
    if prior_attempts and prior_attempts[-1].status == "success":
        raise ValueError("profile session refuses a second attempt after success")
    attempt_index = len(prior_attempts)
    backend = session.backend

    backend.synchronize()
    backend.reset_peak_memory()
    started = backend.clock_ns()
    try:
        output = session.workload.function(case)
        if not isinstance(output, DecodedVideoArtifact):
            raise TypeError("profile workload must return DecodedVideoArtifact")
        output.assert_integrity()
        backend.synchronize()
        elapsed = max(backend.clock_ns() - started, 1)
        allocated, reserved, process, rss = backend.peak_memory()
    except Exception as exc:
        try:
            backend.synchronize()
        except Exception:
            pass
        elapsed = max(backend.clock_ns() - started, 1)
        receipt = AttemptReceipt(
            case_digest=case.digest,
            arm_id=session.arm_id,
            execution_contract_sha256=session.execution_contract_sha256,
            attempt_index=attempt_index,
            status=backend.classify_failure(exc),
            output_sha256=None,
            elapsed_ns=elapsed,
        )
        session._append_attempt(receipt)
        raise ProfiledAttemptError(receipt) from exc

    attempt = AttemptReceipt(
        case_digest=case.digest,
        arm_id=session.arm_id,
        execution_contract_sha256=session.execution_contract_sha256,
        attempt_index=attempt_index,
        status="success",
        output_sha256=output.receipt_sha256,
        elapsed_ns=elapsed,
    )
    session._append_attempt(attempt)
    profile = RunProfile._create(
        _PROFILING_FACTORY_TOKEN,
        case_id=case.case_id,
        case_digest=case.digest,
        prompt_group_id=case.prompt_group_id,
        settings_sha256=case.settings_sha256,
        environment_sha256=backend.environment_sha256,
        arm_id=session.arm_id,
        execution_contract_sha256=session.execution_contract_sha256,
        workload_sha256=session.workload.receipt_sha256,
        backend_sha256=backend.receipt_sha256,
        backend_kind=backend.backend_kind,
        evidence_class=backend.evidence_class,
        session_sha256=session.receipt_sha256,
        warmup_receipt_sha256=session.warmup_receipt.receipt_sha256,
        terminal_attempt_sha256=attempt.receipt_sha256,
        elapsed_ns=sum(row.elapsed_ns for row in prior_attempts) + elapsed,
        peak_vram_allocated_bytes=int(allocated),
        peak_vram_reserved_bytes=int(reserved),
        peak_device_process_bytes=int(process),
        peak_cpu_rss_bytes=int(rss),
        output_sha256=output.receipt_sha256,
        output_frames=output.frames,
        output_height=output.height,
        output_width=output.width,
        scope="request_to_decoded_frames",
    )
    return output, profile, attempt


def paired_speed_ratios(
    baseline: list[RunProfile], candidate: list[RunProfile]
) -> list[float]:
    if any(not isinstance(row, RunProfile) for row in baseline + candidate):
        raise TypeError("paired speed ratios require factory-produced run profiles")
    for row in baseline + candidate:
        row.assert_integrity()
    base = {row.case_id: row for row in baseline}
    trial = {row.case_id: row for row in candidate}
    if len(base) != len(baseline) or len(trial) != len(candidate) or set(base) != set(trial):
        raise ValueError("profiles must be one-to-one paired by case_id")
    if len({row.arm_id for row in baseline}) != 1 or len(
        {row.arm_id for row in candidate}
    ) != 1:
        raise ValueError("each profile bank must contain one arm")
    if baseline and candidate and baseline[0].arm_id == candidate[0].arm_id:
        raise ValueError("baseline and candidate arms must differ")
    for case_id in base:
        left = base[case_id]
        right = trial[case_id]
        if (
            left.case_digest != right.case_digest
            or left.prompt_group_id != right.prompt_group_id
            or left.settings_sha256 != right.settings_sha256
            or left.environment_sha256 != right.environment_sha256
            or left.backend_sha256 != right.backend_sha256
            or left.evidence_class != right.evidence_class
            or (left.output_frames, left.output_height, left.output_width)
            != (right.output_frames, right.output_height, right.output_width)
        ):
            raise ValueError("paired profiles crossed case/settings/backend/output shape")
    ratios = [
        base[case_id].elapsed_ns / trial[case_id].elapsed_ns for case_id in sorted(base)
    ]
    if not all(math.isfinite(value) and value > 0 for value in ratios):
        raise ValueError("invalid paired speed ratio")
    return ratios
