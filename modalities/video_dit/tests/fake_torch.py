"""Small NumPy-backed Torch injection double for CPU-only runtime tests."""

from __future__ import annotations

from collections import namedtuple
import numpy as np


class Tensor:
    def __init__(self, value):
        self.array = np.asarray(value)

    @property
    def shape(self):
        return self.array.shape

    @property
    def device(self):
        return "cpu"

    @property
    def dtype(self):
        return self.array.dtype

    @property
    def T(self):
        return Tensor(self.array.T)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            key = tuple(item.array if isinstance(item, Tensor) else item for item in key)
        elif isinstance(key, Tensor):
            key = key.array
        return Tensor(self.array[key])

    def __setitem__(self, key, value):
        if isinstance(key, Tensor):
            key = key.array
        self.array[key] = value.array if isinstance(value, Tensor) else value

    def _binary(self, other, operation):
        return Tensor(operation(self.array, other.array if isinstance(other, Tensor) else other))

    def __add__(self, other):
        return self._binary(other, np.add)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, np.subtract)

    def __rsub__(self, other):
        return Tensor(np.subtract(other, self.array))

    def __mul__(self, other):
        return self._binary(other, np.multiply)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, np.divide)

    def __matmul__(self, other):
        return Tensor(self.array @ other.array)

    def __eq__(self, other):
        return self._binary(other, np.equal)

    def __ne__(self, other):
        return self._binary(other, np.not_equal)

    def __lt__(self, other):
        return self._binary(other, np.less)

    def __neg__(self):
        return Tensor(-self.array)

    def view(self, *shape):
        return Tensor(self.array.reshape(shape))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(self.array.reshape(shape))

    def flatten(self, start_dim=0, end_dim=-1):
        ndim = self.array.ndim
        end_dim = end_dim if end_dim >= 0 else ndim + end_dim
        shape = self.array.shape[:start_dim] + (-1,) + self.array.shape[end_dim + 1 :]
        return Tensor(self.array.reshape(shape))

    def unflatten(self, dim, sizes):
        dim = dim if dim >= 0 else self.array.ndim + dim
        sizes = list(sizes)
        if -1 in sizes:
            known = int(np.prod([item for item in sizes if item != -1]))
            sizes[sizes.index(-1)] = self.array.shape[dim] // known
        shape = self.array.shape[:dim] + tuple(sizes) + self.array.shape[dim + 1 :]
        return Tensor(self.array.reshape(shape))

    def transpose(self, dim0, dim1):
        return Tensor(np.swapaxes(self.array, dim0, dim1))

    def contiguous(self):
        return Tensor(np.ascontiguousarray(self.array))

    def clone(self):
        return Tensor(self.array.copy())

    def detach(self):
        return self

    def to(self, *, dtype=None, device=None):
        del device
        return Tensor(self.array.astype(dtype)) if dtype is not None else self.clone()

    def type_as(self, other):
        return Tensor(self.array.astype(other.dtype))

    def index_select(self, dim, indices):
        return Tensor(np.take(self.array, indices.array.astype(np.int64), axis=dim))

    def index_fill_(self, dim, indices, value):
        selection = [slice(None)] * self.array.ndim
        selection[dim] = indices.array.astype(np.int64)
        self.array[tuple(selection)] = value
        return self

    def index_copy_(self, dim, indices, values):
        selection = [slice(None)] * self.array.ndim
        selection[dim] = indices.array.astype(np.int64)
        self.array[tuple(selection)] = values.array
        return self

    def numel(self):
        return self.array.size

    def item(self):
        return self.array.item()

    def abs(self):
        return Tensor(np.abs(self.array))

    def argmax(self, dim=None):
        return Tensor(np.argmax(self.array, axis=dim))

    def max(self):
        return Tensor(np.max(self.array))

    def all(self):
        return Tensor(np.all(self.array))

    def square(self):
        return Tensor(np.square(self.array))

    def sum(self):
        return Tensor(np.sum(self.array))

    def sqrt(self):
        return Tensor(np.sqrt(self.array))

    def clamp_min(self, minimum):
        return Tensor(np.maximum(self.array, minimum))


QR = namedtuple("QR", "Q R")


class _Linalg:
    @staticmethod
    def svd(value, full_matrices=False):
        return tuple(Tensor(item) for item in np.linalg.svd(value.array, full_matrices=full_matrices))

    @staticmethod
    def qr(value, mode="reduced"):
        q, r = np.linalg.qr(value.array, mode=mode)
        return QR(Tensor(q), Tensor(r))


class Generator:
    def __init__(self, device="cpu"):
        if device != "cpu":
            raise ValueError("fake generator is CPU only")
        self.rng = np.random.default_rng()

    def manual_seed(self, seed):
        self.rng = np.random.default_rng(seed)
        return self


class FakeTorch:
    float32 = np.float32
    float64 = np.float64
    long = np.int64
    linalg = _Linalg()
    Generator = Generator

    def __init__(self):
        self._rng = np.random.default_rng()

    def manual_seed(self, seed):
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def tensor(value, dtype=None, device=None):
        del device
        return Tensor(np.asarray(value, dtype=dtype))

    @staticmethod
    def arange(*args, dtype=None, device=None):
        del device
        return Tensor(np.arange(*args, dtype=dtype))

    @staticmethod
    def ones(*shape, dtype=None, device=None):
        del device
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(np.ones(shape, dtype=dtype))

    @staticmethod
    def zeros(*shape, dtype=None, device=None):
        del device
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(np.zeros(shape, dtype=dtype))

    @staticmethod
    def ones_like(value):
        return Tensor(np.ones_like(value.array))

    @staticmethod
    def zeros_like(value):
        return Tensor(np.zeros_like(value.array))

    def randn(self, *shape, generator=None, dtype=None, device=None):
        del device
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        rng = generator.rng if generator is not None else self._rng
        return Tensor(rng.standard_normal(shape).astype(dtype or np.float64))

    @staticmethod
    def nonzero(value, as_tuple=False):
        indices = np.argwhere(value.array)
        if as_tuple:
            return tuple(Tensor(item) for item in np.nonzero(value.array))
        return Tensor(indices)

    @staticmethod
    def count_nonzero(value):
        return Tensor(np.count_nonzero(value.array))

    @staticmethod
    def isfinite(value):
        return Tensor(np.isfinite(value.array))

    @staticmethod
    def where(condition, first, second):
        return Tensor(np.where(condition.array, first.array, second.array))

    @staticmethod
    def equal(first, second):
        return bool(np.array_equal(first.array, second.array))


torch = FakeTorch()
