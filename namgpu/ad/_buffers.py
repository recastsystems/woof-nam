"""Reusable work buffers for the per-thread reverse-mode tapes of the column adjoint kernels."""
from __future__ import annotations

_POOL: dict = {}


def get_tape_buffers(n_threads: int, cap_per_thread: int = 131072):
    """``(nodes, adjs, overflow)`` on the card, grown when a launch needs more, reused otherwise.

    A tape node is 24 bytes (two int32 parents, two float64 weights). ``overflow`` is cleared here; the
    kernels set it when a thread's tape runs out, and every caller raises in that case. The number of threads
    has no limit of its own: each block keeps its threads' tape table (``cuda/ad_rev_tape.cuh``). Callers ask
    for one range of threads at a time (``tape_chunks``), so the buffers hold that range's tapes.
    """
    import cupy as cp  # noqa: PLC0415
    need_nodes_bytes = int(n_threads) * int(cap_per_thread) * 24
    need_adjs = int(n_threads) * int(cap_per_thread)
    cur = _POOL.get("shared")
    if cur is None or cur["nodes"].nbytes < need_nodes_bytes or cur["adjs"].size < need_adjs:
        cur = _POOL.pop("shared", None) and None    # the smaller buffers go back to the pool before the larger are taken
        cur = {"nodes": cp.empty(need_nodes_bytes, dtype=cp.uint8),
               "adjs": cp.empty(need_adjs, dtype=cp.float64),
               "overflow": cp.zeros(1, dtype=cp.int32)}
        _POOL["shared"] = cur
    else:
        cur["overflow"].fill(0)
    return cur["nodes"], cur["adjs"], cur["overflow"]


TAPE_NODE_BYTES = 32  # a node (24 bytes) and its float64 adjoint


def _held_bytes() -> int:
    cur = _POOL.get("shared")
    return 0 if cur is None else int(cur["nodes"].nbytes + cur["adjs"].nbytes)


def _pool_ceiling(total: int) -> int | None:
    """CUPY_GPU_MEMORY_LIMIT in bytes (a number, or a percentage of the card), None when unset."""
    import os  # noqa: PLC0415
    v = os.environ.get("CUPY_GPU_MEMORY_LIMIT", "").strip()
    if not v:
        return None
    try:
        return int(total * float(v[:-1]) / 100) if v.endswith("%") else int(float(v))
    except ValueError:
        return None


def tape_budget_bytes() -> int:
    """Card memory one launch's tapes may take: ``NAMGPU_AD_TAPE_MIB`` if set; else half of what is free for
    them now (the card's free memory, the pool's free blocks and the tape buffers already held, within
    CUPY_GPU_MEMORY_LIMIT when that is set), at most a quarter of the card and at least 256 MiB. A launch whose
    tapes need more runs in ranges of threads, one after another."""
    import os  # noqa: PLC0415
    env = os.environ.get("NAMGPU_AD_TAPE_MIB", "").strip()
    if env:
        return max(1, int(env)) << 20
    import cupy as cp  # noqa: PLC0415
    free, total = (int(x) for x in cp.cuda.Device().mem_info)
    pool = cp.get_default_memory_pool()
    held = _held_bytes()
    avail = free + int(pool.free_bytes()) + held
    ceiling = _pool_ceiling(total)
    if ceiling is not None:
        avail = min(avail, ceiling - int(pool.used_bytes()) + held)
    return max(256 << 20, min(total // 4, avail // 2))


def tape_chunks(n_threads: int, bytes_per_thread: int) -> list[tuple[int, int]]:
    """``[(tid_base, tid_count), ...]`` covering threads ``0 .. n_threads - 1`` in order, each range's tapes
    (``bytes_per_thread`` each: tape nodes, their adjoints and any per-thread work space) within
    ``tape_budget_bytes()``. One range, the whole launch, when it fits. Each column adjoint kernel returns at
    once in a thread outside its range and indexes its tape by ``tid - tid_base``; the columns are independent,
    so a launch in ranges gives the same numbers as one launch (a reduction over threads afterwards may add in
    another order)."""
    n = int(n_threads)
    per = max(1, tape_budget_bytes() // max(1, int(bytes_per_thread)))
    if per >= n:
        return [(0, n)]
    return [(b, min(per, n - b)) for b in range(0, n, per)]


def release() -> None:
    """Drop the buffers (a session's close frees its card memory)."""
    _POOL.clear()
