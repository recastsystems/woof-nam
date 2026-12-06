"""The boundary-strip launch of the ADV1/ADV2 boundary kernels (NAMGPU_FAST_KERNELS, on by default from 0.3.2).

CPU: the proof mode (NAMGPU_FAST_KERNELS=0) gives the rectangle the kernels always had; on, the strip launch covers every point any of the
three kernels' own predicates selects, each point once; recorded (adjoint) launches, row slabs and narrow grids keep
the rectangle. Card (WOOF_NAM_GPU_TESTS=1): the three kernels give the same bits in every output word, interior
included, from the rectangle and from the strip launch on identical inputs.

Run: python tests/test_boundary_launch.py   (CPU)   or   WOOF_NAM_GPU_TESTS=1 python -m pytest tests/test_boundary_launch.py
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from namgpu import kernels  # noqa: E402
from namgpu.dynamics import boundary_launch as bl  # noqa: E402

# (im, jm, lnsad): the 12 km parent (North America), a 3 km nest, small and lnsad = 1 grids.
SHAPES = [(954, 835, 7), (328, 330, 7), (65, 51, 5), (33, 34, 1)]


@contextmanager
def switch(value):
    old = os.environ.get(bl.FAST_KERNELS_ENV)
    if value is None:
        os.environ.pop(bl.FAST_KERNELS_ENV, None)
    else:
        os.environ[bl.FAST_KERNELS_ENV] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(bl.FAST_KERNELS_ENV, None)
        else:
            os.environ[bl.FAST_KERNELS_ENV] = old


def _ctx(im, jm, lm, slab=None):
    return SimpleNamespace(grid=SimpleNamespace(im=im, jm=jm, lm=lm), slab=slab)


def _rect(im, jm, lm):
    return kernels.grid_2d(im, jm, lm), kernels.BLOCK_2D


def _points(im, jm, lnsad, shape):
    """The (i0, j0) each thread of a launch maps to, as adv_boundary_point.cuh does (numpy, levels left out)."""
    (gx, gy, _), (bx, by, _) = shape
    if by != 1 or gy != 1:
        i, j = np.meshgrid(np.arange(gx * bx), np.arange(gy * by), indexing="ij")
        keep = (i < im) & (j < jm)
        return i[keep], j[keep]
    width = lnsad + 2
    x = np.arange(gx * bx)
    horiz = 2 * width * im
    top = x < horiz
    i = np.where(top, x % im, 0)
    j = np.where(top, x // im, 0)
    j = np.where(top & (j >= width), j + jm - 2 * width, j)
    off = x - horiz
    i2 = off % (2 * width)
    j2 = width + off // (2 * width)
    i2 = np.where(i2 >= width, i2 + im - 2 * width, i2)
    keep2 = ~top & (j2 < jm - width)
    return np.concatenate([i[top], i2[keep2]]), np.concatenate([j[top], j2[keep2]])


def _selected(im, jm, lnsad):
    """Union of the points the three kernels' own predicates update (one card: JOFF 0, JMG = JM)."""
    i0, j0 = np.meshgrid(np.arange(im), np.arange(jm), indexing="ij")
    i, j = i0 + 1, j0 + 1
    # dyn_adv1_bndry_t.cu and dyn_adv2_bndry.cu (the same strips)
    t = (((j >= 2) & (j <= min(1 + lnsad, jm)) & (i >= 2) & (i <= im - 1))
         | ((j >= max(jm - lnsad, 1)) & (j <= jm - 1) & (i >= 2) & (i <= im - 1))
         | ((j >= 2 + lnsad) & (j <= jm - 1 - lnsad) & (i >= 2) & (i <= min(1 + lnsad, im)))
         | ((j >= 2 + lnsad) & (j <= jm - 1 - lnsad) & (i >= max(im - lnsad, 1)) & (i <= im - 1)))
    # dyn_adv1_bndry_uv.cu (V points: one row and column farther in on the north and east)
    jw_lo, jw_hi = max(1, 2 + lnsad), min(jm, jm - 2 - lnsad)
    uv = (((j >= 2) & (j <= min(jm, 1 + lnsad)) & (i >= 2) & (i <= im - 2))
          | ((j >= max(1, jm - 1 - lnsad)) & (j <= jm - 2) & (i >= 2) & (i <= im - 2))
          | ((j >= jw_lo) & (j <= jw_hi) & (i >= 2) & (i <= min(im, 1 + lnsad)))
          | ((j >= jw_lo) & (j <= jw_hi) & (i >= max(1, im - 1 - lnsad)) & (i <= im - 2)))
    return t | uv


def test_proof_mode_is_the_rectangle():
    with switch("0"):
        for im, jm, lnsad in SHAPES:
            assert bl.launch_shape(_ctx(im, jm, 60), lnsad) == _rect(im, jm, 60)
    with switch(" 0 "):
        assert bl.launch_shape(_ctx(954, 835, 60), 7) == _rect(954, 835, 60)


def test_default_is_the_strip_launch():
    for value in (None, "", "1", "true"):
        with switch(value):
            grid, block = bl.launch_shape(_ctx(954, 835, 60), 7)
            assert block == (128, 1, 1) and grid == (250, 1, 60), (value, grid, block)


def test_strip_launch_size_conus():
    with switch("1"):
        grid, block = bl.launch_shape(_ctx(954, 835, 60), 7)
    assert block == (128, 1, 1) and grid == (250, 1, 60), (grid, block)
    (rx, ry, rz), (bx, by, bz) = _rect(954, 835, 60)
    assert rx * ry * rz * bx * by * bz == 48_384_000
    assert grid[0] * grid[1] * grid[2] * 128 == 1_920_000


def test_strip_launch_covers_every_selected_point_once():
    with switch("1"):
        for im, jm, lnsad in SHAPES:
            shape = bl.launch_shape(_ctx(im, jm, 1), lnsad)
            assert shape[1] == (128, 1, 1), (im, jm, lnsad, shape)
            i, j = _points(im, jm, lnsad, shape)
            assert i.min() >= 0 and j.min() >= 0 and i.max() < im and j.max() < jm
            hit = np.zeros((im, jm), dtype=np.int64)
            np.add.at(hit, (i, j), 1)
            assert hit.max() == 1, (im, jm, lnsad, "a point launched twice")
            missed = _selected(im, jm, lnsad) & (hit == 0)
            assert not missed.any(), (im, jm, lnsad, int(missed.sum()))


def test_recorded_slab_and_narrow_launches_keep_the_rectangle():
    with switch("1"):
        old = kernels.LAUNCH_HOOK
        kernels.LAUNCH_HOOK = lambda *a: a[2]
        try:
            assert bl.launch_shape(_ctx(954, 835, 60), 7) == _rect(954, 835, 60)
        finally:
            kernels.LAUNCH_HOOK = old
        assert bl.launch_shape(_ctx(954, 210, 60, slab=object()), 7) == _rect(954, 210, 60)
        assert bl.launch_shape(_ctx(17, 18, 3), 7) == _rect(17, 18, 3)


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


def test_kernels_same_bits_on_a_card():
    if not _card():
        print("  skipped: needs a CUDA card and WOOF_NAM_GPU_TESTS=1")
        return
    import cupy as cp
    rng = np.random.default_rng(413)

    def rnd(shape, scale=1.0, add=0.0):
        return cp.asarray(rng.standard_normal(shape, dtype=np.float32) * np.float32(scale) + np.float32(add))

    words = 0
    for im, jm, lm, lnsad in [(954, 835, 3, 7), (328, 330, 4, 7), (65, 51, 5, 5), (33, 34, 2, 1)]:
        shape = (lm, jm, im)
        rect = _rect(im, jm, lm)
        with switch("1"):
            strip = bl.launch_shape(_ctx(im, jm, lm), lnsad)
        assert strip != rect
        dt, rdy = np.float32(25.0), np.float32(1.0 / 12000.0)
        rdx = cp.linspace(1.0 / 16000.0, 1.0 / 10000.0, jm, dtype=cp.float32)
        u, v = rnd(shape, 25.0), rnd(shape, 25.0)
        t, om = rnd(shape, 1.0, 275.0), rnd(shape)
        s1 = rnd((4, *shape))
        tail = (np.int32(0), np.int32(jm))
        head = (np.int32(im), np.int32(jm), np.int32(lm))
        cases = [
            ("dyn_adv1_bndry_t", "dyn_adv1_bndry_t", head + (np.int32(lnsad), dt, rdy, rdx, u, v, t, om), [shape]),
            ("dyn_adv1_bndry_uv", "dyn_adv1_bndry_uv", head + (np.int32(lnsad), dt, rdy, rdx, u, v), [shape, shape]),
            ("dyn_adv2_bndry", "dyn_adv2_bndry_upstream",
             head + (np.int32(2), np.int32(3), np.int32(lnsad), dt, rdy, np.int32(2), rdx, u, v, s1), [(4, *shape)]),
        ]
        for unit, name, first, outs in cases:
            fn = kernels.get(unit, name)
            init = [rnd(s) for s in outs]
            a = [x.copy() for x in init]
            b = [x.copy() for x in init]
            fn(*rect, first + tuple(a) + tail)
            fn(*strip, first + tuple(b) + tail)
            cp.cuda.Device().synchronize()
            for x0, xa, xb in zip(init, a, b):
                assert int((xa != x0).sum()) > 0, (unit, im, jm, "nothing updated")
                bad = int((xa.view(cp.uint32) != xb.view(cp.uint32)).sum())
                assert bad == 0, (unit, im, jm, lm, lnsad, bad)
                words += int(xa.size)
    print(f"  {words:,} output words, same bits")


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_boundary_launch: {n} passed")
