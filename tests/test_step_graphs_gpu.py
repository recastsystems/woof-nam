# SPDX-License-Identifier: Apache-2.0
"""The driver's CUDA step graphs on a card (namgpu.driver, on by default on the full memory path). Needs a card and
WOOF_NAM_GPU_TESTS=1.

What it prevents: a capture that takes the arrays its units allocate from the run's shared memory pool. The graph
keeps writing those addresses on every replay; if the pool hands one of them to a later array of the run, the replay
overwrites it. A capture allocates from a pool of its own, kept with the graph, and the replays write there.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="set WOOF_NAM_GPU_TESTS=1")

N = 1 << 20


def test_capture_allocates_from_the_graphs_own_pool(monkeypatch):
    import cupy as cp
    from namgpu import driver
    from namgpu.steps import drv_timing_receipt as timing
    monkeypatch.setattr(timing, "stamp", lambda ctx, label: None)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        cp.empty((4,), dtype=cp.float32).fill(1.0)          # the fill kernel compiled before the capture, as a
    stream.synchronize()                                     # key's first (eager) step does in a run
    held = []

    def eager(entries, multi, fit, spill, halo, name):
        with stream:
            a = cp.empty((N,), dtype=cp.float32)      # a unit's array, allocated inside the step and kept by the run
            a.fill(1.0)
        held.append(a)

    ctx = NS(stream=stream, cdwdt_skip=False, st=NS(fields={}), bc={}, tables={}, capturing=False)
    d = NS(ctx=ctx, _dyn_graphs={("k",): "warm"}, _phys_graphs={}, _run_entries_eager=eager)
    d._graph_addrs = lambda: driver.Driver._graph_addrs(d)
    d._graphs_still_valid = lambda rec: driver.Driver._graphs_still_valid(d, rec)
    shared = cp.get_default_memory_pool()
    stream.synchronize()
    before = shared.used_bytes()
    driver.Driver._run_group_graphed(d, "_dyn_graphs", ("k",), [], None, False, False, NS(UNIT_HASH=False), "dyn")
    rec = d._dyn_graphs[("k",)]
    assert isinstance(rec, tuple), rec                              # captured, not run eagerly
    assert shared.used_bytes() == before, "the capture allocated from the run's shared pool"
    assert rec[1].used_bytes() >= 4 * N, "the capture's arrays are not in the graph's own pool"
    # a replay writes the array the capture allocated, at the address the graph holds
    with stream:
        held[0].fill(0.0)
    driver.Driver._run_group_graphed(d, "_dyn_graphs", ("k",), [], None, False, False, NS(UNIT_HASH=False), "dyn")
    stream.synchronize()
    assert len(held) == 1 and float(held[0].min().get()) == 1.0
