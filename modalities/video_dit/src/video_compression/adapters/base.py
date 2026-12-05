"""Model-neutral topology descriptions used by hooks and interventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..contracts import ModuleKind, Stage
from ..custody import canonical_sha256


TOPOLOGY_REGISTRY_SCHEMA = "video-compression/topology-registry/v1"


@dataclass(frozen=True)
class HookSite:
    name: str
    stage: Stage
    layer_index: int
    module_kind: ModuleKind
    head_count: int | None = None
    capture: str = "output"
    tensor_role: str = "module_output"
    tuple_index: int | None = None
    record_name: str | None = None

    def __post_init__(self) -> None:
        if self.capture not in {"input", "output"}:
            raise ValueError("hook capture must be input or output")
        if self.tuple_index is not None and (
            type(self.tuple_index) is not int or self.tuple_index < 0
        ):
            raise ValueError("tuple index must be a non-negative integer")
        if self.record_name is not None and not self.record_name:
            raise ValueError("record name must not be empty")
        if self.head_count is not None and self.tensor_role not in {
            "query_head_concat",
            "key_head_concat",
            "value_head_concat",
            "pre_o_head_concat",
        }:
            raise ValueError("head_count is legal only for exact head-addressable tensors")

    @property
    def site_id(self) -> str:
        return self.record_name or self.name


@dataclass(frozen=True)
class ProcessorSite:
    """A tensor inside an attention processor, not a named child module."""

    name: str
    module_name: str
    stage: Stage
    layer_index: int
    module_kind: ModuleKind
    head_count: int
    tensor_role: str

    def __post_init__(self) -> None:
        if self.head_count <= 0 or self.tensor_role != "post_sdpa_pre_flatten_heads":
            raise ValueError("processor site must expose exact post-SDPA heads")


@dataclass(frozen=True)
class ModelTopology:
    """Descriptive address registry; it never proves a loaded runtime."""

    model_id: str
    checkpoint_revision: str
    implementation_revision: str
    sites: tuple[HookSite, ...]
    processor_sites: tuple[ProcessorSite, ...] = ()

    def __post_init__(self) -> None:
        for name in ("model_id", "checkpoint_revision", "implementation_revision"):
            if type(getattr(self, name)) is not str or not getattr(self, name):
                raise ValueError(f"topology {name} must be non-empty text")
        if type(self.sites) is not tuple or not self.sites:
            raise TypeError("topology sites must be a non-empty tuple")
        if type(self.processor_sites) is not tuple:
            raise TypeError("topology processor sites must be a tuple")
        if any(type(site) is not HookSite for site in self.sites):
            raise TypeError("topology contains a non-HookSite value")
        if any(type(site) is not ProcessorSite for site in self.processor_sites):
            raise TypeError("topology contains a non-ProcessorSite value")
        site_ids = tuple(site.site_id for site in self.sites)
        if len(set(site_ids)) != len(site_ids):
            raise ValueError("topology contains duplicate site ids")
        processor_ids = tuple(site.name for site in self.processor_sites)
        if len(set(processor_ids)) != len(processor_ids):
            raise ValueError("topology contains duplicate processor ids")
        for processor in self.processor_sites:
            matching = tuple(
                site
                for site in self.sites
                if site.name.startswith(f"{processor.module_name}.")
                and site.stage is processor.stage
                and site.layer_index == processor.layer_index
            )
            if not matching:
                raise ValueError(
                    "processor site is not anchored to a matching named-module prefix"
                )

    def validate_named_modules(self, names: Iterable[str]) -> None:
        available = set(names)
        missing = sorted(site.name for site in self.sites if site.name not in available)
        if missing:
            preview = ", ".join(missing[:8])
            raise ValueError(f"model topology is incompatible; missing modules: {preview}")

    def by_name(self) -> Mapping[str, HookSite]:
        result = {site.site_id: site for site in self.sites}
        if len(result) != len(self.sites):
            raise ValueError("topology contains duplicate site ids")
        return result

    @property
    def named_module_paths(self) -> tuple[str, ...]:
        return tuple(sorted({site.name for site in self.sites}))

    @property
    def registry_projection(self) -> Mapping[str, object]:
        """Canonical, versioned scientific address space for byte custody."""

        self.__post_init__()
        return {
            "checkpoint_revision": self.checkpoint_revision,
            "hook_sites": tuple(
                {
                    "capture": site.capture,
                    "head_count": site.head_count,
                    "layer_index": site.layer_index,
                    "module_kind": site.module_kind.value,
                    "name": site.name,
                    "record_name": site.record_name,
                    "site_id": site.site_id,
                    "stage": site.stage.value,
                    "tensor_role": site.tensor_role,
                    "tuple_index": site.tuple_index,
                }
                for site in self.sites
            ),
            "implementation_revision": self.implementation_revision,
            "model_id": self.model_id,
            "named_module_paths": self.named_module_paths,
            "processor_sites": tuple(
                {
                    "head_count": site.head_count,
                    "layer_index": site.layer_index,
                    "module_kind": site.module_kind.value,
                    "module_name": site.module_name,
                    "name": site.name,
                    "stage": site.stage.value,
                    "tensor_role": site.tensor_role,
                }
                for site in self.processor_sites
            ),
            "schema_version": TOPOLOGY_REGISTRY_SCHEMA,
        }

    @property
    def registry_sha256(self) -> str:
        return canonical_sha256(self.registry_projection)
