"""The fast kernels in the short-wave seam (on by default from 0.3.2) against NAMGPU_FAST_KERNELS=0, WOOF_NAM_GPU_TESTS=1 and a card.

Two changes ride the switch: sw_seam._plane_major moves the SW optics from [column, level, plane] to
[plane, level, 1, column] with kernels/rrtm_sw_transpose.cu instead of CuPy's transposed copy, and swrad's non-fit
chunk scratch is allocated at the first chunk's real size. What this prevents: a transpose that moves a word to
the wrong place, or alters a word (NaN payloads, signed zeros, infinities), and a lazy scratch that hands a chunk
something other than the fresh zeros the eager one gave. Each test also checks that the path it judges was taken,
so a switch that silently does nothing fails here.
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="set WOOF_NAM_GPU_TESTS=1")
os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")

SPECIAL = [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC0A3E1, 0x7F812345, 1, 0xFFFFFFFF]
SHAPES = [(1, 1, 1), (9, 2, 14), (32, 60, 14), (33, 7, 14), (73, 13, 112), (128, 61, 112), (1031, 60, 112)]


@pytest.fixture
def launches(monkeypatch):
    """Count the launches of the transpose kernel (kernels.get is the only way to it)."""
    from namgpu import kernels
    seen = []
    real = kernels.get

    def get(unit, kernel):
        if unit == "rrtm_sw_transpose":
            seen.append(kernel)
        return real(unit, kernel)
    monkeypatch.setattr(kernels, "get", get)
    return seen


@pytest.mark.parametrize("fast", [False, True])
def test_plane_major_moves_every_word(monkeypatch, launches, fast):
    import cupy as cp
    from namgpu.physics.rrtm import sw_seam
    if fast:
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    else:
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")          # the released kernels (unset is the fast default)
    rng = np.random.default_rng(20261128)
    eligible = 0
    for nc, nl, ng in SHAPES:
        bits = rng.integers(0, 1 << 32, size=(nc, nl, ng), dtype=np.uint32)
        k = min(bits.size, len(SPECIAL))
        bits.ravel()[:k] = SPECIAL[:k]
        for stride in (1, 2):
            a = cp.asarray(bits)[::stride].view(cp.float32)
            got = sw_seam._plane_major(a)
            assert got.shape == (ng, nl, 1, a.shape[0]) and got.flags.c_contiguous
            want = bits[::stride].transpose(2, 1, 0)[:, :, None, :]
            assert np.array_equal(got.view(cp.uint32).get(), want), (nc, nl, ng, stride)
            eligible += int(stride == 1 and nc >= 32)
    assert len(launches) == (eligible if fast else 0)


def test_plane_major_keeps_the_copy_while_recording(monkeypatch, launches):
    import cupy as cp
    from namgpu import kernels
    from namgpu.physics.rrtm import sw_seam
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda unit, kernel, fn, kind: fn)
    a = cp.arange(64 * 5 * 14, dtype=cp.float32).reshape(64, 5, 14)
    got = sw_seam._plane_major(a)
    assert cp.array_equal(got, cp.ascontiguousarray(a.transpose(2, 1, 0)).reshape(14, 5, 1, 64))
    assert launches == []


class _St(dict):
    @property
    def fields(self):
        return self

    def add(self, key, shape):
        import cupy as cp
        if key not in self:
            self[key] = cp.zeros(shape, cp.float32)
        return self[key]


def _swrad(monkeypatch, nsun, fast):
    """The whole non-fit swrad chain on one random 3 x 40 x 60 state with nsun day columns, nc = 64."""
    import cupy as cp
    from namgpu import state
    from namgpu.physics.rrtm import phys_rrtm_sw_swrad as m
    if fast:
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    else:
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")          # the released kernels (unset is the fast default)
    monkeypatch.setattr(state, "fit_on", lambda: False)
    jm, im, lm = 3, 40, 60
    nl = lm + m.LTP
    rng = np.random.default_rng(777)

    def d(a):
        return cp.asarray(np.ascontiguousarray(a, dtype=np.float32))

    def rnd(shape, lo, hi):
        return d(rng.uniform(lo, hi, size=shape))
    shp = (nl, jm, im)
    pres = np.geomspace(0.4, 1000.0, nl + 1)[:, None, None] * rng.uniform(0.97, 1.0, size=(1, jm, im))
    inputs = dict(plvl=d(pres), plyr=d((pres[:-1] + pres[1:]) * 0.5), tlyr=rnd(shp, 230, 290),
                  qlyr=rnd(shp, 1e-5, 0.012), olyr=rnd(shp, 1e-8, 1e-6), gasvmr=rnd((m.NF_GAS,) + shp, 1e-9, 4e-4),
                  clouds=cp.zeros((m.NF_CLDS,) + shp, cp.float32), sfcalb=rnd((4, jm, im), 0.05, 0.15),
                  cosz=d(np.where(np.arange(im * jm).reshape(jm, im) < nsun, 0.75, -1.0)))
    st = _St()
    for n, v in inputs.items():
        st[m.INPUT_NAMES[n]] = v
    st["SW_IDXDAY"] = cp.arange(im * jm, dtype=cp.int32)
    st["SW_NDAY"] = cp.asarray([nsun], dtype=cp.int32)
    ctx = NS(st=st, grid=NS(im=im, jm=jm, lm=lm), stream=cp.cuda.Stream.null,
             cfg=NS(lhsw0=True, lflxprf=True, lfdncmp=True),
             tables={m.FAERSW_TABLE: cp.zeros((3 * m.NBDSW,) + shp, cp.float32), m.NDAY_KEY: nsun})
    sizes = []
    real = m.chunk_scratch

    def traced(xp, nc, *a, **kw):
        sizes.append(nc)
        return real(xp, nc, *a, **kw)
    m.chunk_scratch = traced
    try:
        m.run(ctx, has_htrswb=True, nc=64)
    finally:
        m.chunk_scratch = real
    return {k: cp.asnumpy(st[k]) for k in ("HTSWC", "TOPFLX", "SFCFLX", "HTSWB", "HSW0", "FLXPRF", "FDNCMP")}, sizes


# day columns -> scratch sizes of the default (NAMGPU_FAST_KERNELS=0) chain; nc = 64, ncur rounded up to 8
CHAIN = {0: [64], 7: [64, 8], 49: [64, 56], 64: [64], 100: [64, 40], 120: [64, 56]}
# day columns -> chunks with day columns. With the fast kernels (0.3.2) the chunk scratch is allocated once at the
# call's chunk capacity and held between calls (no chunk_scratch call), and each such chunk takes two launches of
# the transpose unit: the fused layer-major copy and the four flux arrays back to chunk order (the optical depths and
# the optics are written in plane order where they are made)
CHUNKS = {0: 0, 7: 1, 49: 1, 64: 1, 100: 2, 120: 2}
PM_KERNELS = {"rrtm_sw_layer_major_fused", "rrtm_sw_untranspose_flux4"}


@pytest.mark.parametrize("nsun", sorted(CHAIN))
def test_swrad_chain_same_words_lazy_scratch(monkeypatch, launches, nsun):
    base, base_sizes = _swrad(monkeypatch, nsun, fast=False)
    assert launches == []
    fast, fast_sizes = _swrad(monkeypatch, nsun, fast=True)
    assert base_sizes == CHAIN[nsun] and fast_sizes == []
    assert set(launches) <= PM_KERNELS and len(launches) == 2 * CHUNKS[nsun], launches
    for k, a in base.items():
        assert np.isfinite(a).all(), k
        assert np.array_equal(a.view(np.uint32), fast[k].view(np.uint32)), k
