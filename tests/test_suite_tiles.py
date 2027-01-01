"""CPU check: every tile of an ArWen column suite runs at one size, so all share one set of work arrays.

THE BREAKAGE THIS PREVENTS. A last tile shorter than the others kept its own work arrays: tiles of 31,842, 31,842 and
31,840 columns needed the memory of two."""
from __future__ import annotations

import os

import numpy as np
import pytest

from namgpu.physics.suite_column import SuiteColumn, _arena_for_the_call, fill


def test_fill_keeps_the_tile_and_repeats_its_last_column():
    x = np.arange(20, dtype=np.float32).reshape(2, 10)
    assert np.array_equal(fill(x, 0, 4, 4), x[:, :4])
    y = fill(x, 8, 10, 4)
    assert y.shape == (2, 4) and np.array_equal(y[:, :2], x[:, 8:]) and np.array_equal(y[:, 2:], x[:, [9, 9]])
    assert y.flags["C_CONTIGUOUS"] and fill(x[0], 8, 10, 4).tolist() == [8, 9, 9, 9]


def test_every_tile_runs_at_one_size_when_they_share():
    s = SuiteColumn.__new__(SuiteColumn)
    s.size, s.share = 31842, True
    assert s.width(63684, 95524) == 31842
    s.share = False
    assert s.width(63684, 95524) == 31840


def test_the_schemes_arena_is_there_during_the_call_alone(monkeypatch):
    """Between two physics calls the dynamics has the arena's room; the next call finds it as large as the last one left it."""
    import types
    arena = pytest.importorskip("gpuwm.core.column_scratch")
    held, seen = {"n": 0}, []
    monkeypatch.setattr(arena, "held_bytes", lambda: held["n"])
    monkeypatch.setattr(arena, "borrow", lambda n: held.update(n=max(held["n"], n)))
    monkeypatch.setattr(arena, "release", lambda device=None: seen.append(device) or held.update(n=0))
    card = types.SimpleNamespace(cuda=types.SimpleNamespace(Device=lambda: types.SimpleNamespace(id=0)))
    sc = types.SimpleNamespace(arena=0, cp=card)
    with _arena_for_the_call(sc):
        assert held["n"] == 0
        arena.borrow(700)
    assert held["n"] == 0 and sc.arena == 700 and seen == [0]
    with pytest.raises(ValueError), _arena_for_the_call(sc):       # a call that stops gives it back too
        assert held["n"] == 700
        raise ValueError
    assert held["n"] == 0 and seen == [0, 0]
    idle = types.SimpleNamespace(arena=0, cp=card)
    with _arena_for_the_call(idle):                                # schemes that borrow nothing: nothing to give back
        pass
    assert seen == [0, 0]


def test_memory_report_counts_shared_device_block_once_and_both_host_images(tmp_path):
    import json
    from types import SimpleNamespace as NS
    from namgpu.physics.suite_storage import write_report

    field = NS(data=NS(mem=NS(ptr=4096, size=512)))
    seam = NS(_restart_manifest=lambda: {"field": field}, _in={}, _species_buffers={},
              _scalar_out={}, _state=NS(_scratch={"same": field}), _driver=NS())
    stores = [NS(images={4096: NS(data=NS(ptr=p), nbytes=512)}, slots={4096: (None, 512)},
                 load=[(4096, p, 512)], save=[(p, 4096, 512)])
              for p in (8192, 16384)]
    col = NS(a={}, snap={}, _dh={}, _vc=())
    sc = NS(col=col, _shadows=None, seams=[seam, seam], stores=stores, calls=1, ctx=NS(ntimestep=2),
            im=954, jm=835, nz=60, receipt={"tiles": dict(count=2)}, arena=65536)
    path = tmp_path / "columns.json"
    write_report(sc, path)
    sc.calls = 2
    write_report(sc, path)
    actual = json.loads(path.read_text(encoding="utf-8"))
    assert actual["call"] == 1 and actual["arena_bytes"] == 65536
    assert actual["upload_bytes"] == actual["download_bytes"] == 1024
    assert actual["rows"] == [dict(array="suite/field", copies=1, device_bytes=512, host_bytes=1024)]


def test_shared_work_arrays_are_those_no_call_carries_over():
    """What the small form's tiles share must be written afresh by every call: gpuwm's restart leaves these arrays out
    for that reason. A shared array that a scheme carries would hand one tile's values to the next."""
    from namgpu.physics.suite_column import _SharedScratch
    restart = pytest.importorskip("gpuwm.io.restart")
    assert _SharedScratch.WORK <= restart.REBUILT_SCRATCH_SLOTS
    assert not _SharedScratch.WORK & restart.SERIALIZED_SCRATCH_SLOTS


def test_the_aerosol_call_is_not_recorded_with_more_tiles_than_records(monkeypatch):
    """Records that push each other out are never replayed, and each left 2 MiB of the card behind."""
    from namgpu.physics.suite_column import _more_tiles_than_records, _without_records
    graph = pytest.importorskip("gpuwm.core.physics_graph")
    kept, aerosol = graph.KEPT, {"mp_physics": 28}
    assert not _more_tiles_than_records(aerosol, kept // 2) and _more_tiles_than_records(aerosol, kept // 2 + 1)
    assert not _more_tiles_than_records({"mp_physics": 900}, 10 * kept)
    monkeypatch.delattr(graph, "KEPT")
    assert not _more_tiles_than_records(aerosol, 1) and _more_tiles_than_records(aerosol, 2)

    monkeypatch.delenv(graph.ENV, raising=False)
    with _without_records(False):
        assert graph.graphs_allowed()
    with pytest.raises(KeyError):
        with _without_records(True):
            assert not graph.graphs_allowed()
            raise KeyError
    assert graph.ENV not in os.environ
    monkeypatch.setenv(graph.ENV, "1")
    with _without_records(True):
        assert graph.graphs_allowed()


def test_compact_work_is_shared_but_accumulations_remain_private():
    from namgpu.physics.suite_column import _SharedScratch

    first = {k: object() for k in (*_SharedScratch.WORK, "mp_rainnc", "mp_other", "mynn_work")}
    other = _SharedScratch(first, {}, compact=True)
    usual = _SharedScratch(first, {})
    for key in _SharedScratch.WORK:
        assert other.get(key) is first[key] and usual.get(key) is None
    assert other.get("mp_rainnc") is None and other.get("mp_other") is None
    assert usual.get("mynn_work") is other.get("mynn_work") is first["mynn_work"]
    other["mp_rainnc"] = object()
    assert other.get("mp_rainnc") is not first["mp_rainnc"]
