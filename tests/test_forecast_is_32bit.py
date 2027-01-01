# SPDX-License-Identifier: Apache-2.0
"""The default forecast runs no 64-bit arithmetic on the card.

THE BREAKAGE THIS PREVENTS: one untyped constant or library call (0.5 for 0.5f, sinf of the compiler's library) brings
64-bit instructions back into a kernel, or one NumPy scalar turns a CuPy expression into binary64, and nothing shows it
but the time: a gaming card runs them at 1/64 of the speed. Each failure names the kernel.

The first tests need NVRTC and no card. The card part, with WOOF_NAM_GPU_TESTS=1: the products' CuPy expressions; and
with WOOF_NAM_TEST_RUN (a run folder with a restart set) every kernel that steps through a radiation call compile,
CuPy's own included."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = os.environ.get("WOOF_NAM_TEST_RUN", "")
pytest.importorskip("cupy")
sys.path.insert(0, str(ROOT / "tools"))          # the counter's worker processes import it by name too
import f64_count  # noqa: E402

from namgpu import kernels  # noqa: E402


@pytest.fixture(autouse=True)
def _default(monkeypatch):
    for k in ("NAMGPU_FAST_KERNELS", "NAMGPU_FAST_MATH", "NAMGPU_KERNEL_GUARDS", "NAMGPU_ALL32"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    monkeypatch.setattr(kernels, "_RELEASED_PATH", False)
    try:
        f64_count.compile_ptx("extern \"C\" __global__ void k(float* a) { a[0] = 1.0f; }", ("-std=c++17",), "120")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"NVRTC does not run here: {e}")


def _in_64_bits(got: dict) -> dict:
    return {f"{u}: {k}": c for u, ks in got.items() for k, c in ks.items() if any(c)}


def test_the_counter_sees_a_64_bit_instruction():
    src = "extern \"C\" __global__ void k(float* a) { a[0] = a[0] * 0.1; }\n" \
          "extern \"C\" __global__ void s(float* a) { a[0] = sinf(a[0]); }\n" \
          "extern \"C\" __global__ void f(float* a) { a[0] = a[0] * 0.1f; }"
    c = f64_count.counts(f64_count.compile_ptx(src, ("-std=c++17",), "120"))
    assert c["k"][0] == 1 and c["k"][1] == 2 and c["s"][0] > 0 and c["f"] == (0, 0, 0)


@pytest.mark.parametrize("arch", ["89", "120"])
def test_no_kernel_of_the_default_forecast_has_a_64_bit_instruction(arch):
    got, bad = f64_count.all_counts(arch=arch)
    assert not bad, bad
    found = _in_64_bits(got)
    new = {k: c for k, c in found.items() if k.split(":")[0] not in kernels.F64_KEPT}
    assert not new, "64-bit instructions (arithmetic, conversions, comparisons) in the default forecast: " \
        + "; ".join(f"{k} {c}" for k, c in sorted(new.items()))
    gone = set(kernels.F64_KEPT) - {k.split(":")[0] for k in found}
    assert not gone, f"F64_KEPT names kernels that no longer hold any: {sorted(gone)}"


def test_what_is_kept_is_in_the_readme():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    part = text.split("What stays in 64 bits", 1)[1].split("Where the default is not level 1", 1)[0]
    missing = [u for u in kernels.F64_KEPT if f"`{u}`" not in part]
    assert not missing, missing


def test_the_setting_back(monkeypatch):
    """NAMGPU_ALL32=0 leaves the define out, and the kernels then read the text they had before it."""
    assert kernels.all32() and "-DNAMGPU_ALL32" in kernels.options()
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
    assert not kernels.all32()
    monkeypatch.delenv("NAMGPU_AS_RELEASE")
    monkeypatch.setenv("NAMGPU_ALL32", "0")
    assert not kernels.all32() and kernels.fast_math() and not any("ALL32" in o for o in kernels.options())
    monkeypatch.delenv("NAMGPU_ALL32")
    monkeypatch.setenv("NAMGPU_FAST_MATH", "0")
    assert not kernels.all32()
    monkeypatch.delenv("NAMGPU_FAST_MATH")
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda *a: a[2])            # namgpu.ad records
    assert not kernels.all32() and not any("ALL32" in o or "FAST" in o for o in kernels.options())


# -------------------------------------------------------------------------------------------------- the products
def _columns(n=4000, lm=40, seed=3):
    """Winter columns with warm layers aloft, cold layers at the ground, and mountains."""
    r = np.random.default_rng(seed)
    ps = (101500.0 - 25000.0 * r.random(n) ** 3).astype(np.float32)
    s = np.linspace(0.996, 0.38, lm)[:, None]
    p = (ps * s).astype(np.float32)
    h = -7600.0 * np.log(p / 101325.0)
    t = 274.0 + 6.0 * r.normal(size=n) - 0.0055 * h + 7.0 * r.random(n) * np.exp(-((h - 1800.0 * r.random(n)) / 700.0) ** 2)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    q = (0.6 + 0.4 * r.random((lm, n))) * 0.622 * es / (p - es)
    f = {"P": p, "T": t.astype(np.float32), "QV": q.astype(np.float32), "T2": (t[0] + r.normal(size=n)).astype(np.float32),
         "Q2": q[0].astype(np.float32), "PSFC": ps, "SR": r.random(n).astype(np.float32), "PREC": np.full(n, 1e-4, np.float32)}
    for k in ("QRAIN0", "QSNOW0", "QGRAUP0"):
        f[k] = (1e-4 * r.random(n)).astype(np.float32)
    return f


def test_precipitation_type_is_the_same_in_32_bits(monkeypatch):
    from namgpu.products import ptype
    f = _columns()
    new = ptype.classify_all(f, xp=np)
    monkeypatch.setenv("NAMGPU_ALL32", "0")
    old = ptype.classify_all(f, xp=np)
    assert set(np.unique(old["dominant"])) == {1, 2, 3, 4}                 # all four types are there to be told apart
    assert {k: int((new[k] != old[k]).sum()) for k in old if (new[k] != old[k]).mean() > 1e-3} == {}


def test_membrane_pressure_is_the_same_in_32_bits(monkeypatch):
    from namgpu.products import memslp
    jm, im, lm = 90, 110, 40
    y, x = np.mgrid[0:jm, 0:im]
    hgt = (3500.0 * np.exp(-(((x - 55) / 22.0) ** 2 + ((y - 45) / 18.0) ** 2)) + 30.0 * np.sin(x / 3.0) ** 2 - 20.0).astype(np.float32)
    ps = (101800.0 * np.exp(-hgt / 8100.0)).astype(np.float32)
    p = (ps * np.linspace(0.997, 0.45, lm)[:, None, None]).astype(np.float32)
    t = 288.0 - 0.006 * (-8100.0 * np.log(p / 101800.0)) + 3.0 * np.sin(y / 11.0)
    theta = (t * (1e5 / p) ** memslp.CAPPA - 300.0).astype(np.float32)
    w = np.full(p.shape, 0.004, np.float32)
    new = memslp.membrane_slp(np, theta, w, p, ps, hgt)
    monkeypatch.setenv("NAMGPU_ALL32", "0")
    old = memslp.membrane_slp(np, theta, w, p, ps, hgt)
    d = new.astype(np.float64) - old
    assert old[45, 55] > 95000.0 and np.abs(d).max() < 0.1 and abs(d.mean()) < 0.02, (np.abs(d).max(), d.mean())


# -------------------------------------------------------------------------------------------------- on the card
def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


_WATCH = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("f64_count", sys.argv[1]); fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
import cupy as cp
from cupy.cuda import compiler as cc
real, seen = cc._compile_using_nvrtc_no_warning, {}
def watch(source, options=(), arch=None, *a, **k):
    for n, c in fc.counts(fc.compile_ptx(source, tuple(options), str(arch or cc._get_arch()))).items(): seen[n] = c
    return real(source, options, arch, *a, **k)
cc._compile_using_nvrtc_no_warning = watch
"""

_PRODUCTS = _WATCH + r"""
import numpy as np
sys.path.insert(0, sys.argv[2])
from test_forecast_is_32bit import _columns
from namgpu.products import memslp, ptype
f = _columns(); ptype.classify_all(f, xp=cp)
sh = (50, 80); z = np.maximum(0.0, -8000.0 * np.log(f["PSFC"] / 101500.0)).astype(np.float32).reshape(sh)
th = (f["T"] * (1e5 / f["P"]) ** 0.2857 - 300.0).astype(np.float32)
memslp.membrane_slp(cp, th.reshape(-1, *sh), f["QV"].reshape(-1, *sh), f["P"].reshape(-1, *sh), f["PSFC"].reshape(sh), z)
print("SEEN " + json.dumps(seen))
"""

_STEPS = _WATCH + r"""
from namgpu.ad import cases
from namgpu import kernels
kernels.select_released_path = lambda: None                    # a forecast from the set, not the adjoint's arithmetic
ctx, drv = cases.from_restart(sys.argv[3], work_dir=sys.argv[4])
seen.clear(); n = int(ctx.cfg.nrads); last = (int(ctx.ntimestep) // n + 1) * n + 2
while int(ctx.ntimestep) < last: drv.step()
ctx.outputs = None; drv.write_history(); ctx.stream.synchronize()
print("SEEN " + json.dumps(seen))
"""


def _seen(tmp_path, script, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               CUPY_CACHE_DIR=str(tmp_path / "cupy"), CUPY_CACHE_IN_MEMORY="0")       # an empty cache: everything compiles
    r = subprocess.run([sys.executable, "-c", script, str(ROOT / "tools" / "f64_count.py"), str(ROOT / "tests"), *args],
                       env=env, capture_output=True, text=True, timeout=3600)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("SEEN ")]
    assert r.returncode == 0 and line, r.stderr[-3000:]
    return json.loads(line[-1][5:])


@pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")
def test_the_products_on_the_card(tmp_path):
    seen = _seen(tmp_path, _PRODUCTS)
    assert len(seen) > 20
    assert {n: c for n, c in seen.items() if any(c)} == {}


@pytest.mark.skipif(not _card() or not RUN, reason="needs a CUDA card, WOOF_NAM_GPU_TESTS=1 and WOOF_NAM_TEST_RUN")
def test_every_kernel_of_a_real_forecast(tmp_path):
    """From a real run's restart set through the next radiation call and one history hour."""
    (tmp_path / "work").mkdir()
    seen = _seen(tmp_path, _STEPS, RUN, str(tmp_path / "work"))
    assert len(seen) > 100, sorted(seen)
    assert {n: c for n, c in seen.items() if any(c)} == {}
