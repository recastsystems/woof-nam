# SPDX-License-Identifier: Apache-2.0
"""Bit-exact identity test for the fused four-side H-point boundary blend (`bnd_bocoh_blend`).

Verifies that the default fast path (`NAMGPU_FAST_KERNELS=1`, four-side fused kernels) writes the
exact same uint32 words in all five output fields (`PD`, `T`, `Q`, `CW`, `PINT`) as the released
strip/corner/edge path (`NAMGPU_FAST_KERNELS=0`) across multiple strip widths (`lnsh`) and grid
shapes, including the 12 km NAM CONUS dimensions (954 x 835 x 60, `lnsh = 6`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import kernels
from namgpu.boundary import bnd_bocoh_blend


def _has_cuda() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


def _make_ctx(im: int, jm: int, lm: int, lnsh: int, seed: int):
    import cupy as cp

    rng = np.random.default_rng(seed)
    pt = np.float32(200.0)
    dsg2 = cp.asarray(rng.uniform(0.005, 0.03, lm).astype(np.float32))
    pdsg1 = rng.uniform(10.0, 500.0, lm).astype(np.float32)

    st = {
        "PD": cp.asarray(rng.uniform(50000.0, 100000.0, (jm, im)).astype(np.float32)),
        "T": cp.asarray(rng.uniform(200.0, 310.0, (lm, jm, im)).astype(np.float32)),
        "Q": cp.asarray(rng.uniform(1e-6, 0.02, (lm, jm, im)).astype(np.float32)),
        "CW": cp.asarray(rng.uniform(0.0, 1e-3, (lm, jm, im)).astype(np.float32)),
        "PINT": cp.asarray(rng.uniform(200.0, 102000.0, (lm + 1, jm, im)).astype(np.float32)),
        "DSG2": dsg2,
    }
    sn2, sn3 = (2, lnsh, im), (2, lm, lnsh, im)
    we2, we3 = (2, jm, lnsh), (2, lm, jm, lnsh)
    bc = {}
    for side, s2, s3 in (("S", sn2, sn3), ("N", sn2, sn3), ("W", we2, we3), ("E", we2, we3)):
        bc[f"{side}_PD"] = cp.asarray(rng.uniform(50000.0, 100000.0, s2).astype(np.float32))
        bc[f"{side}_T"] = cp.asarray(rng.uniform(200.0, 310.0, s3).astype(np.float32))
        bc[f"{side}_Q"] = cp.asarray(rng.uniform(1e-6, 0.02, s3).astype(np.float32))
        bc[f"{side}_CW"] = cp.asarray(rng.uniform(0.0, 1e-3, s3).astype(np.float32))

    def clone_ctx():
        return SimpleNamespace(
            st={k: v.copy() for k, v in st.items()},
            bc=bc,
            grid=SimpleNamespace(im=im, jm=jm, lm=lm, pdsg1=pdsg1, pt=pt),
            cfg=SimpleNamespace(lnsh=lnsh),
            tables={},
            stream=cp.cuda.Stream.null,
            slab=None,
        )

    return clone_ctx


def test_bnd_bocoh_blend_default_text_pin():
    cu = Path(kernels.__file__).resolve().parent / "bnd_bocoh_blend.cu"
    got = hashlib.sha256(kernels.default_text(cu.read_text(encoding="utf-8")).encode("utf-8")).hexdigest()
    assert got == "0b8dcefecd614e562ae2f4cff74337d804797dfda9a1985718234db851e2c3e1"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device required")
@pytest.mark.parametrize(
    "im,jm,lm,lnsh,seed",
    [
        (64, 48, 60, 2, 11),
        (64, 48, 60, 3, 12),
        (64, 48, 60, 4, 13),
        (64, 48, 60, 5, 14),
        (64, 48, 60, 6, 15),
        (64, 48, 60, 7, 16),
        (64, 48, 60, 8, 17),
        (64, 48, 60, 10, 18),
        (64, 48, 60, 12, 19),
        (954, 835, 60, 6, 20),
    ],
)
def test_bnd_bocoh_blend_zero_word_diff_gpu(monkeypatch, im, jm, lm, lnsh, seed):
    import cupy as cp

    clone_ctx = _make_ctx(im, jm, lm, lnsh, seed)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    monkeypatch.delenv("NAMGPU_FAST_MATH", raising=False)
    monkeypatch.delenv("NAMGPU_KERNEL_GUARDS", raising=False)

    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")
    ctx_ref = clone_ctx()
    bnd_bocoh_blend.run(ctx_ref)
    cp.cuda.Device().synchronize()

    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    ctx_fast = clone_ctx()
    bnd_bocoh_blend.run(ctx_fast)
    cp.cuda.Device().synchronize()

    for name in ("PD", "T", "Q", "CW", "PINT"):
        a = cp.asnumpy(ctx_ref.st[name]).view(np.uint32)
        b = cp.asnumpy(ctx_fast.st[name]).view(np.uint32)
        n_diff = int((a != b).sum())
        assert n_diff == 0, f"{name} ({im}x{jm}x{lm}, lnsh={lnsh}): {n_diff} differing words"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device required")
def test_bnd_bocoh_blend_launch_hook_uses_released_kernels(monkeypatch):
    import cupy as cp

    clone_ctx = _make_ctx(32, 24, 10, 6, 99)
    seen = []

    def hook(unit, name, fn, *rest):
        seen.append((unit, name))
        return fn

    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    monkeypatch.delenv("NAMGPU_FAST_MATH", raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", hook)
    ctx = clone_ctx()
    bnd_bocoh_blend.run(ctx)
    cp.cuda.Device().synchronize()

    names = [n for _, n in seen]
    assert names == [
        "bnd_bocoh_blend_strip",
        "bnd_bocoh_blend_corners",
        "bnd_bocoh_blend_pint_edges",
    ]
