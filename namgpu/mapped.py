"""Page-locked host arrays addressable by the existing CUDA kernels.

Use only for long-lived fields. Keep the array (or one of its views) alive
until the last GPU access is complete. These allocations bypass both CuPy
pools so a large field does not round up to the next pinned pool bin or stay
in the host cache after the last reference is released.
"""
from __future__ import annotations

import ctypes
import math
import operator

import numpy as np


def _allocate(shape, dtype, clear):
    import cupy as cp

    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    shape = tuple(operator.index(d) for d in shape)
    if any(d < 0 for d in shape):
        raise ValueError(f"negative dimension in mapped array shape {shape}")
    dtype = np.dtype(dtype)
    size = math.prod(shape) * dtype.itemsize
    if not size:
        return cp.empty(shape, dtype=dtype)
    pinned = cp.cuda.PinnedMemory(size, cp.cuda.runtime.hostAllocMapped)
    attrs = cp.cuda.runtime.pointerGetAttributes(int(pinned))
    if not attrs.devicePointer:
        raise RuntimeError("CUDA could not map pinned host memory into the current GPU address space")
    if clear:
        # The allocation is new. Zero its host address before any stream sees it.
        ctypes.memset(int(pinned), 0, size)
    mem = cp.cuda.UnownedMemory(attrs.devicePointer, size, pinned, cp.cuda.runtime.getDevice())
    return cp.ndarray(shape, dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))


def empty(shape, dtype="float32"):
    """CuPy array backed by exactly one pinned host allocation."""
    return _allocate(shape, dtype, False)


def zeros(shape, dtype="float32"):
    """Zero-initialized mapped array for state and history fields."""
    return _allocate(shape, dtype, True)


def is_mapped(a) -> bool:
    """True for a mapped CuPy array or a view of one, including sliced fields."""
    mem = getattr(getattr(a, "data", None), "mem", None)
    if mem is None or not getattr(a, "nbytes", 0):
        return False
    import cupy as cp

    return (isinstance(mem, cp.cuda.UnownedMemory) and
            cp.cuda.runtime.pointerGetAttributes(mem.ptr).type == cp.cuda.runtime.memoryTypeHost)
