# SPDX-License-Identifier: Apache-2.0
"""The 0.3.2 fast paths against the released kernels on a real forecast's state, word for word. Needs a card.

From a restart set of a real run (WOOF_NAM_TEST_RUN: a run folder written with --restart-every, e.g. the 3 km nest of
the identity runs in README "Speed and memory"; a set written on either memory path), the forecast is stepped with the fast kernels on
(the default: the fused dynamics, radiation layouts, Ferrier without diagnostics and, on the full memory path, the step
graphs) and with NAMGPU_FAST_KERNELS=0 (the released kernels), each in its own process, on the fit and the full memory
path. Every state array must hold the same bytes. With NAMGPU_FAST_MATH=1 the state moves (binary32 physics): the
test records by how much and requires it finite.

How far: by default (WOOF_NAM_TEST_STEPS unset or "auto") until two steps past the next short-wave and long-wave
radiation step and, with BMJ, past the next history step's output window (phys_bmj_driver.out_reset), so the
radiation kernels and every eager-only BMJ step are reached; the test fails if no radiation step was crossed.
WOOF_NAM_TEST_STEPS=N steps N times (and does not require a radiation step).

Skipped without a card, WOOF_NAM_GPU_TESTS=1 and WOOF_NAM_TEST_RUN. Run:
  WOOF_NAM_GPU_TESTS=1 WOOF_NAM_TEST_RUN=runs/nest3km python -m pytest -q tests/test_fast_paths_real_state_gpu.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = os.environ.get("WOOF_NAM_TEST_RUN", "")
STEPS = os.environ.get("WOOF_NAM_TEST_STEPS", "auto").strip() or "auto"


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1" or not RUN:
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a CUDA card, WOOF_NAM_GPU_TESTS=1 and WOOF_NAM_TEST_RUN")

_STEP = r"""
import hashlib, json, sys
import numpy as np
import cupy as cp
from namgpu.ad import cases
from namgpu import kernels, state as statemod
kernels.select_released_path = lambda: None    # a forecast from the set: not the arithmetic namgpu.ad takes by default
ctx, drv = cases.from_restart(sys.argv[1], work_dir=sys.argv[2])
n0, cfg = int(ctx.ntimestep), ctx.cfg
if sys.argv[3] == "auto":
    def _next(n):
        return (n0 // n + 1) * n
    last = max(_next(int(cfg.nrads)), _next(int(cfg.nradl)))
    if str(cfg.convection).strip() == "bmj":
        from namgpu.physics.driver import phys_bmj_driver as _bmjd
        last = max(last, _next(_bmjd.n_out_steps(cfg)) + int(cfg.nprecip))
    steps = last - n0 + 2
else:
    steps = int(sys.argv[3])
rad = []
for _ in range(steps):
    if int(ctx.ntimestep) % int(cfg.nrads) == 0 or int(ctx.ntimestep) % int(cfg.nradl) == 0:
        rad.append(int(ctx.ntimestep))
    drv.step()
ctx.stream.synchronize()
names = sorted(n for n in statemod.all_specs() if n in ctx.st.fields)
out = {}
for n in names:
    a = cp.asnumpy(ctx.st.fields[n])
    out[n] = {"sha": hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest(),
              "finite": bool(np.isfinite(a).all()) if a.dtype.kind == "f" else True,
              "path": str(sys.argv[4]) + "/" + n + ".npy"}
    np.save(out[n]["path"], a)
print("STATE " + json.dumps({"ntimestep": int(ctx.ntimestep), "start": n0, "radiation_steps": rad,
                             "fields": out}))
"""


def _step(tmp_path, tag, env):
    work = tmp_path / tag
    dump = tmp_path / (tag + "-state")
    work.mkdir()
    dump.mkdir()
    e = {k: v for k, v in os.environ.items() if not k.startswith(("NAMGPU_FAST_", "NAMGPU_MEMORY_PATH",
                                                                    "NAMGPU_CUDA_GRAPHS", "NAMGPU_KERNEL_GUARDS"))}
    e.update(env)
    e["PYTHONPATH"] = str(ROOT) + os.pathsep + e.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", _STEP, RUN, str(work), str(STEPS), str(dump)], env=e,
                       capture_output=True, text=True, timeout=3600)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("STATE ")]
    assert r.returncode == 0 and line, (tag, r.returncode, r.stderr[-3000:])
    return json.loads(line[-1][6:])


@pytest.mark.parametrize("path", ["fit", "full"])
def test_default_is_the_released_kernels_word_for_word(tmp_path, path):
    """The fast kernels (with NAMGPU_FAST_MATH=0, the released arithmetic) against the released kernels."""
    fast = _step(tmp_path, f"fast-{path}", {"NAMGPU_MEMORY_PATH": path, "NAMGPU_FAST_MATH": "0"})
    ref = _step(tmp_path, f"ref-{path}", {"NAMGPU_MEMORY_PATH": path, "NAMGPU_FAST_KERNELS": "0"})
    assert fast["ntimestep"] == ref["ntimestep"]
    print(f"{path}: steps {ref['start']} to {ref['ntimestep']}, radiation steps {ref['radiation_steps']}")
    if STEPS == "auto":
        assert ref["radiation_steps"] and fast["radiation_steps"] == ref["radiation_steps"], ref["radiation_steps"]
    assert sorted(fast["fields"]) == sorted(ref["fields"])
    differ = [n for n in ref["fields"] if fast["fields"][n]["sha"] != ref["fields"][n]["sha"]]
    assert differ == [], f"{path}: {len(differ)} of {len(ref['fields'])} state arrays differ: {differ[:20]}"


def test_fast_math_moves_the_state_and_stays_finite(tmp_path):
    import numpy as np
    fm = _step(tmp_path, "fm-full", {"NAMGPU_MEMORY_PATH": "full", "NAMGPU_FAST_MATH": "1"})
    ref = _step(tmp_path, "ref-full", {"NAMGPU_MEMORY_PATH": "full", "NAMGPU_FAST_MATH": "0"})
    default = _step(tmp_path, "default-full", {"NAMGPU_MEMORY_PATH": "full"})
    # with nothing set a run takes level 1 (0.3.3): the default's state is level 1's, word for word
    assert sorted(default["fields"]) == sorted(fm["fields"])
    assert [n for n in fm["fields"] if default["fields"][n]["sha"] != fm["fields"][n]["sha"]] == []
    assert all(f["finite"] for f in fm["fields"].values()), [n for n, f in fm["fields"].items() if not f["finite"]]
    rows = []
    for n in ("T", "Q", "U", "V", "W", "PD", "CW"):
        if n in fm["fields"]:
            a = np.load(fm["fields"][n]["path"]).astype(np.float64)
            b = np.load(ref["fields"][n]["path"]).astype(np.float64)
            rows.append((n, float(np.sqrt(np.mean((a - b) ** 2))), float(np.max(np.abs(a - b)))))
    print("NAMGPU_FAST_MATH=1 after", STEPS, "steps (rms, max):", rows)
    assert any(r[2] > 0 for r in rows), "NAMGPU_FAST_MATH=1 left the state unchanged: the switch did not reach a kernel"


_SET = r"""
import json, sys
from namgpu.ad import cases
from namgpu import restart
from namgpu.init import slab_init
ctx, drv = cases.from_restart(sys.argv[1], work_dir=sys.argv[2])
for _ in range(4):
    drv.step()
ctx.stream.synchronize()
_jobs, _header, rec = slab_init.plan(ctx, leave_out=restart.transient(ctx))
print("SET " + json.dumps({"word": "step_ntsd_dev" in ctx.tables, "left_out": rec["left_out"]}))
"""

_PROOF = r"""
import sys
import cupy as cp
from namgpu.ad import cases
ctx, drv = cases.from_restart(sys.argv[1], work_dir=sys.argv[2])
ctx.tables["step_ntsd_dev"] = cp.zeros((1,), dtype=cp.int32)   # what a set written by the graphed default carried
for _ in range(3):
    drv.step()
ctx.stream.synchronize()
print("STEPPED")
"""


def _run(tmp_path, tag, script, env):
    work = tmp_path / tag
    work.mkdir()
    e = {k: v for k, v in os.environ.items() if not k.startswith(("NAMGPU_FAST_", "NAMGPU_MEMORY_PATH",
                                                                    "NAMGPU_CUDA_GRAPHS", "NAMGPU_KERNEL_GUARDS"))}
    e.update(env)
    e["PYTHONPATH"] = str(ROOT) + os.pathsep + e.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", script, RUN, str(work)], env=e, capture_output=True, text=True,
                          timeout=3600)


def test_a_full_path_set_leaves_the_step_words_out(tmp_path):
    """The graphed default on the full memory path makes the step-number word and the step flags; a restart set
    taken there leaves them out (restart.TRANSIENT_TABLES / TRANSIENT_ATTRS), so the proof mode and namgpu.ad can step
    it."""
    r = _run(tmp_path, "set-full", _SET, {"NAMGPU_MEMORY_PATH": "full"})
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("SET ")]
    assert r.returncode == 0 and line, (r.returncode, r.stderr[-3000:])
    got = json.loads(line[-1][4:])
    assert got["word"], "the graphs did not run (no step-number word): the test proves nothing"
    assert "step_ntsd_dev" in got["left_out"]["tables"], got["left_out"]
    assert {"capturing", "_pgforce_fused_updateuv"} <= set(got["left_out"]["attrs"]), got["left_out"]


def test_proof_mode_steps_a_state_that_holds_the_step_word(tmp_path):
    """Fail-first (a 0.3.2 candidate, before the fix): a state holding the step-number word, stepped with
    NAMGPU_FAST_KERNELS=0, called the setter kernel the released text does not have (CUDA_ERROR_NOT_FOUND)."""
    r = _run(tmp_path, "proof-full", _PROOF, {"NAMGPU_MEMORY_PATH": "full", "NAMGPU_FAST_KERNELS": "0"})
    assert r.returncode == 0 and "STEPPED" in r.stdout, (r.returncode, r.stderr[-3000:])
