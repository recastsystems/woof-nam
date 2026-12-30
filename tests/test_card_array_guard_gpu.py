"""Card test: no kernel writes past the end of its array, from the start to the forecast (tools/card_guard/sitecustomize.py).

THE BREAKAGE THIS PREVENTS. A work array sized for one input and used for a deeper one: the start of a regional source ran
seven levels past the end of two arrays, over whatever lay behind them, and the error showed in another unit or not at all.
The pattern behind every array names the array itself, whichever unit the damage would have reached.

The first test needs only a card. The second runs one nest for each physics suite on real files:
    WOOF_NAM_TEST_NEST="--center 41.6,-95.0 --size-km 330 --res-km 3 --source hrrr --start 2024052118 --cases-root DIR"
(a cases folder with that start in it, or a machine that may download it)."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEST = os.environ.get("WOOF_NAM_TEST_NEST", "").strip()
pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="needs a card: WOOF_NAM_GPU_TESTS=1")

SMALL = r'''
import sys
import cupy as cp
k = cp.RawKernel("""extern "C" __global__ void fill(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = 1.0f; }""", "fill")
held, asked = int(sys.argv[1]) * 1000, int(sys.argv[2]) * 1000
a = cp.zeros(held, cp.float32)
k(((asked + 255) // 256,), (256,), (a, cp.int32(asked)))
'''


def _guarded(argv, found, **env):
    e = dict(os.environ, WOOF_NAM_CARD_GUARD=str(found), NAMGPU_CUDA_GRAPHS="0", **env)
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT / "tools" / "card_guard"), *filter(None, [e.get("PYTHONPATH")])])
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        e["PYTHONPATH"] += os.pathsep + str(ROOT)
    p = subprocess.run([sys.executable, *argv], env=e, capture_output=True, text=True, timeout=3600)
    rows = [json.loads(ln) for ln in found.read_text().splitlines()] if found.exists() else []
    return p, [r for r in rows if "past_end_of" in r], [r["summary"] for r in rows if "summary" in r]


@pytest.mark.parametrize("held,asked", [(41, 41), (34, 41)])
def test_the_guard_finds_a_write_past_the_end(tmp_path, held, asked):
    p, hits, sums = _guarded(["-c", SMALL, str(held), str(asked)], tmp_path / "found.jsonl")
    assert p.returncode == 0, p.stderr[-2000:]
    assert sums and sums[-1]["looked"] >= 1
    assert bool(hits) == (asked > held), hits
    if hits:
        assert hits[0]["past_end_of"] == held * 4000 and hits[0]["first"] == 0


def _suites():
    from namgpu.physics import suites
    return suites.names()


@pytest.mark.skipif(not NEST, reason="needs WOOF_NAM_TEST_NEST, the nest to run (see the head of this file)")
@pytest.mark.parametrize("suite", _suites())
def test_no_kernel_of_a_nest_writes_past_its_array(tmp_path, suite):
    argv = ["-m", "namgpu.cli", "nest", *shlex.split(NEST), "--hours", "0.25", "--write", "15m", "--no-maps", "--no-sheets",
            "--no-warm", "--physics-suite", suite, "--out", str(tmp_path / "run")]
    p, hits, sums = _guarded(argv, tmp_path / "found.jsonl")
    assert not hits, json.dumps(hits[:5], indent=1)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert sum(s["looked"] for s in sums) > 1000, sums                      # the forecast itself was watched
