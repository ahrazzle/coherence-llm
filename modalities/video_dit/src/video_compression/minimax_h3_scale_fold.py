"""Torch-injected mechanics for cross-timestep H3 AdaLN scale folding.

The A2 harvest found low layerwise effective rank in ``scale_msa`` and
``scale_mlp`` but not in either gate field.  This module turns that observation
into a falsifiable representation test.  It deliberately does not patch a
model, claim a speedup, or authorize a gate approximation.

Torch is injected after runtime custody.  Importing this module cannot load a
checkpoint, initialize CUDA, or mutate a provider.
"""

from __future__ import annotations

from dataclasses import dataclass


H3_SCALE_FIELDS = ("scale_msa", "scale_mlp")
H3_FORBIDDEN_FOLD_FIELDS = ("gate_msa", "gate_mlp")
H3_SCALE_TRAIN_STEP_INDICES = (0, 2, 4)
H3_SCALE_HELDOUT_STEP_INDICES = (1, 3, 5)
H3_SCALE_RANKS = (1, 2, 4)


class H3ScaleFoldError(ValueError):
    """A scale-folding tensor crossed the preregistered mechanics boundary."""


@dataclass(frozen=True)
class H3ScaleSubspace:
    """A common right basis and its exact training projection.

    ``basis`` has shape ``[rank, channels]`` and ``coefficients`` has shape
    ``[cells, layers, rank]``.  The storage comparison therefore charges both
    objects; it never pretends the per-cell coefficients are free.
    """

    basis: object
    coefficients: object
    field: str
    rank: int
    source: str
    storage_scalars: int


@dataclass(frozen=True)
class H3ScaleReconstructionMetrics:
    cell_count: int
    channel_count: int
    layer_count: int
    maximum_absolute_error: float
    relative_l2: float
    storage_fraction_of_dense: float


def _shape(value: object) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.shape)
    except (AttributeError, TypeError, ValueError) as exc:
        raise H3ScaleFoldError("H3 scale samples have no exact tensor shape") from exc


def _validate_samples(torch_module: object, samples: object) -> tuple[int, int, int]:
    shape = _shape(samples)
    if len(shape) != 3 or min(shape) <= 0:
        raise H3ScaleFoldError("H3 scale samples must be [cells,layers,channels]")
    if not bool(torch_module.isfinite(samples).all().item()):
        raise H3ScaleFoldError("H3 scale samples contain a nonfinite value")
    return shape


def _validate_field(field: str) -> None:
    if field in H3_FORBIDDEN_FOLD_FIELDS:
        raise H3ScaleFoldError("H3 gate fields are coherence-conditioned and may not be low-rank folded")
    if field not in H3_SCALE_FIELDS:
        raise H3ScaleFoldError("H3 scale field roster drifted")


def _canonicalize_basis_sign(torch_module: object, basis: object) -> object:
    """Remove SVD/QR sign ambiguity using each row's largest-magnitude entry."""

    pivots = basis.abs().argmax(dim=1)
    rows = torch_module.arange(basis.shape[0], device=basis.device)
    signs = torch_module.where(
        basis[rows, pivots] < 0,
        -torch_module.ones((), dtype=basis.dtype, device=basis.device),
        torch_module.ones((), dtype=basis.dtype, device=basis.device),
    )
    return basis * signs[:, None]


def _project(samples: object, basis: object) -> tuple[object, object]:
    coefficients = samples @ basis.transpose(0, 1)
    return coefficients, coefficients @ basis


def fit_h3_scale_subspace(
    *,
    torch_module: object,
    training_samples: object,
    field: str,
    rank: int,
) -> H3ScaleSubspace:
    """Fit a common channel basis using development cells only."""

    return fit_h3_scale_subspaces(
        torch_module=torch_module,
        training_samples=training_samples,
        field=field,
        ranks=(rank,),
    )[rank]


def fit_h3_scale_subspaces(
    *,
    torch_module: object,
    training_samples: object,
    field: str,
    ranks: tuple[int, ...] = H3_SCALE_RANKS,
) -> dict[int, H3ScaleSubspace]:
    """Fit all requested nested ranks from one deterministic SVD.

    A4 evaluates ranks 1, 2, and 4 on the same data.  Recomputing the 450 by
    5,376 SVD three times would burn CPU without changing the law, so the
    runtime obtains one canonical rank-four basis and truncates it exactly.
    """

    _validate_field(field)
    cells, layers, channels = _validate_samples(torch_module, training_samples)
    if (
        type(ranks) is not tuple
        or not ranks
        or len(ranks) != len(set(ranks))
        or any(type(rank) is not int or rank not in H3_SCALE_RANKS for rank in ranks)
        or max(ranks) > min(cells * layers, channels)
    ):
        raise H3ScaleFoldError("H3 scale rank crossed the frozen rank roster")
    matrix = training_samples.to(dtype=torch_module.float64).reshape(cells * layers, channels)
    _u, _s, vh = torch_module.linalg.svd(matrix, full_matrices=False)
    largest = _canonicalize_basis_sign(torch_module, vh[: max(ranks)].contiguous())
    result = {}
    for rank in ranks:
        basis = largest[:rank].contiguous()
        coefficients, _reconstruction = _project(matrix, basis)
        result[rank] = H3ScaleSubspace(
            basis=basis,
            coefficients=coefficients.reshape(cells, layers, rank),
            field=field,
            rank=rank,
            source="development_svd",
            storage_scalars=rank * channels + cells * layers * rank,
        )
    return result


def build_equal_storage_random_control(
    *,
    torch_module: object,
    training_samples: object,
    field: str,
    rank: int,
    seed: int,
) -> H3ScaleSubspace:
    """Build an orthonormal random basis with exactly the same scalar budget."""

    _validate_field(field)
    cells, layers, channels = _validate_samples(torch_module, training_samples)
    if type(rank) is not int or rank not in H3_SCALE_RANKS or rank > channels:
        raise H3ScaleFoldError("H3 random-control rank crossed the frozen rank roster")
    if type(seed) is not int or seed < 0:
        raise H3ScaleFoldError("H3 random-control seed is invalid")
    generator = torch_module.Generator(device="cpu")
    generator.manual_seed(seed)
    draw = torch_module.randn((channels, rank), generator=generator, dtype=torch_module.float64)
    q, _r = torch_module.linalg.qr(draw, mode="reduced")
    basis = _canonicalize_basis_sign(torch_module, q.transpose(0, 1).contiguous())
    basis = basis.to(device=training_samples.device)
    matrix = training_samples.to(dtype=torch_module.float64).reshape(cells * layers, channels)
    coefficients, _reconstruction = _project(matrix, basis)
    return H3ScaleSubspace(
        basis=basis,
        coefficients=coefficients.reshape(cells, layers, rank),
        field=field,
        rank=rank,
        source=f"equal_storage_random_seed_{seed}",
        storage_scalars=rank * channels + cells * layers * rank,
    )


def evaluate_h3_scale_subspace(
    *,
    torch_module: object,
    heldout_samples: object,
    subspace: H3ScaleSubspace,
) -> H3ScaleReconstructionMetrics:
    """Evaluate without refitting on untouched timestep/prompt/seed cells."""

    _validate_field(subspace.field)
    cells, layers, channels = _validate_samples(torch_module, heldout_samples)
    if _shape(subspace.basis) != (subspace.rank, channels):
        raise H3ScaleFoldError("H3 heldout channel geometry drifted")
    matrix = heldout_samples.to(dtype=torch_module.float64).reshape(cells * layers, channels)
    _coefficients, reconstruction = _project(matrix, subspace.basis)
    delta = reconstruction - matrix
    denominator = matrix.square().sum().sqrt().clamp_min(1e-30)
    relative = float((delta.square().sum().sqrt() / denominator).item())
    maximum = float(delta.abs().max().item())
    if not (relative >= 0.0 and maximum >= 0.0):
        raise H3ScaleFoldError("H3 scale reconstruction metric is invalid")
    heldout_storage = subspace.rank * channels + cells * layers * subspace.rank
    return H3ScaleReconstructionMetrics(
        cell_count=cells,
        channel_count=channels,
        layer_count=layers,
        maximum_absolute_error=maximum,
        relative_l2=relative,
        storage_fraction_of_dense=heldout_storage / (cells * layers * channels),
    )


__all__ = [
    "H3_FORBIDDEN_FOLD_FIELDS",
    "H3_SCALE_FIELDS",
    "H3_SCALE_HELDOUT_STEP_INDICES",
    "H3_SCALE_RANKS",
    "H3_SCALE_TRAIN_STEP_INDICES",
    "H3ScaleFoldError",
    "H3ScaleReconstructionMetrics",
    "H3ScaleSubspace",
    "build_equal_storage_random_control",
    "evaluate_h3_scale_subspace",
    "fit_h3_scale_subspace",
    "fit_h3_scale_subspaces",
]
