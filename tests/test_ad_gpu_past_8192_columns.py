"""The covered suite's adjoint on a domain of more than 8,192 columns (WOOF_NAM_GPU_TESTS=1; a card of 32 GB or more).

The YSU and surface-layer column adjoints keep one tape per thread in a table. Before the table had one size for
every module (2**20 slots), the YSU kernel's table had 8,192: on the real 87 x 101 x 60 nest (8,787 columns) a thread
past it read another thread's tape and the gradient stopped with an illegal address in ysu_column_adj. This runs
the analytic state at that shape, one step, and asks for a finite, non-zero gradient.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="set WOOF_NAM_GPU_TESTS=1")
os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")


def test_gradient_past_8192_columns_87x101():
    import cupy as cp
    free, total = cp.cuda.runtime.memGetInfo()
    if total < 30 * 2 ** 30:
        pytest.skip("needs a card of 32 GB or more (about 19 GB of YSU tape at 8,787 columns)")
    from namgpu.ad import cases, checks
    ctx, drv = cases.synthetic(87, 101, 60, spinup_steps=1)
    assert int(ctx.cfg.im) * int(ctx.cfg.jm) > 8192
    w = checks.weights(ctx, "smooth", 7)
    g, stats = checks.gradient(ctx, drv, 1, w)
    cp.cuda.Device().synchronize()
    assert stats["launches"].get("ysu_column", 0) >= 1
    assert all(np.isfinite(v).all() for v in g.values())
    assert any(np.any(v) for v in g.values())
