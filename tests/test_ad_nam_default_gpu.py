"""Card tests of the NAM default suite's adjoint (suite "nam-default", experimental). WOOF_NAM_GPU_TESTS=1 runs them."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="set WOOF_NAM_GPU_TESTS=1")
os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")

TOOL = Path(__file__).resolve().parents[1] / "tools" / "ad_nam_default_check.py"


def _tool():
    spec = importlib.util.spec_from_file_location("_ad_nam_default_check", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def state():
    from namgpu.ad import cases
    return cases.synthetic(16, 16, 60, spinup_steps=1, suite="nam-default")


def test_recording_leaves_the_forecast_unchanged_and_the_gradient_repeats(state):
    from namgpu.ad import checks
    from namgpu.ad.session import Adjoint
    ctx, drv = state
    win = checks.Window(ctx, drv, 1, "nam-default")
    plain = win.forecast()
    ad = Adjoint(ctx, drv, suite="nam-default")
    rec = ad.record_only(1, checks.outputs)
    ad.close()
    win.reset()
    assert checks._bytes_diff({f: rec[f] for f in plain}, plain) == 0
    w = checks.weights(ctx, "smooth", 7)
    g1, _ = checks.gradient(ctx, drv, 1, w, suite="nam-default")
    g2, _ = checks.gradient(ctx, drv, 1, w, suite="nam-default")
    g0, _ = checks.gradient(ctx, drv, 1, {f: np.zeros_like(v) for f, v in w.items()}, suite="nam-default")
    assert checks._bytes_diff(g1, g2) == 0
    assert sum(int(np.count_nonzero(v)) for v in g0.values()) == 0
    assert all(np.isfinite(v).all() for v in g1.values())
    assert any(np.any(v) for v in g1.values())


def test_the_covered_suite_refuses_this_run_and_points_at_nam_default(state):
    from namgpu.ad import suite
    from namgpu.ad.session import Adjoint
    ctx, drv = state
    with pytest.raises(suite.UnsupportedSuite, match="nam-default"):
        Adjoint(ctx, drv)


def test_tape_windows_past_65536_columns_give_the_untiled_bytes(state):
    """The MYJ column kernel tiled to 70,000+ columns, its adjoint in tape windows: the same launch in windows of
    64 MiB equals one window word for word, and the tiled launch runs to the end (no fixed per-thread table).
    (The surface-layer kernel has no IM, JM arguments to tile along, which this test asked of it before.)"""
    t = _tool()
    from namgpu.ad.kernels import nam_default as nd
    ctx, drv = state
    k = "phys_myj_myjpbl_column"
    cap, _ = t.capture_all(ctx, drv, [k], 1)
    r = t.tiled_windows(k, cap.got[k], nd.meta_index()[k][1])
    assert r.get("columns", 0) > 65536 and r["pass"], r
