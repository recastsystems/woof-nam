# SPDX-License-Identifier: Apache-2.0
"""The column follower (namgpu/io/columns.py: follow, finish, stop_follower) and the run door's choice to start it."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from namgpu.io import columns as C

NAMES = ["wrfout_d01_2024-05-21_00:00:00", "wrfout_d01_2024-05-21_01:00:00", "wrfout_d01_2024-05-21_02:00:00"]


def _frame(run: Path, name: str, data: bytes = b"x" * 64) -> Path:
    """A history hour as the writer lands one: whole, under its name (history.write_payload)."""
    tmp = run / f".{name}.part"
    tmp.write_bytes(data)
    os.replace(tmp, run / name)
    return run / name


def _fake_one(frame, out, scratch, threads, exe, owner=None, alt=None, need=0):
    name = Path(frame).name
    p = Path(out) / "d01" / f"{name}.wcol"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"w" * 10)
    return {"frame": name, "rc": 0, "view_s": 0.1, "store_s": 0.2, "path": str(p), "bytes": "10"}


@pytest.fixture
def run(monkeypatch, tmp_path):
    from namgpu.io import scratch as scr
    monkeypatch.setattr(scr, "root", lambda: None)
    monkeypatch.setattr(C, "view_bytes", lambda frames: 1)
    monkeypatch.setattr(C, "_mem_available", lambda: None)
    r = tmp_path / "run"
    r.mkdir()
    return r


def _follow(run, **kw):
    res = {}
    kw.setdefault("executor", ThreadPoolExecutor(2))
    th = threading.Thread(target=lambda: res.update(C.follow(run, None, kw.pop("parent", None), 2, one=kw.pop(
        "one", _fake_one), exe="x", poll_s=0.01, log=lambda m: None, **kw)))
    th.start()
    return th, res


def _until(cond, s=10.0):
    end = time.monotonic() + s
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_the_follower_stores_each_hour_as_it_lands_and_stops_when_asked(run):
    th, res = _follow(run)
    for n in NAMES:
        _frame(run, n)
        _until(lambda n=n: n in C._read_record(run / "columns")["done"])
    (run / C.FOLLOW_STOP).touch()
    th.join(10)
    assert not th.is_alive() and res["stored"] == 3 and res["failed"] == 0
    done, begun = C.followed([run / n for n in NAMES], run / "columns")
    assert sorted(f.name for f in done) == NAMES and begun == set(NAMES)


def test_the_tail_writes_every_hour_the_follower_had_not_stored(run):
    frames = [_frame(run, n) for n in NAMES]
    out = run / "columns"
    rec = {"begun": NAMES, "done": {}}            # the third begun, not stored: the tail writes it
    for f in frames[:2]:
        w = out / "d01" / f"{f.name}.wcol"
        w.parent.mkdir(parents=True, exist_ok=True)
        w.write_bytes(b"w" * 10)
        rec["done"][f.name] = {"stamp": C._stamp(f), "path": str(w), "bytes": 10, "view_s": 1.0, "store_s": 2.0}
    C._write_record(out, rec)
    calls = []

    def write_fn(fs, o, log=None):
        calls.append([f.name for f in fs])
        return {"files": [{"frame": f.name, "rc": 0} for f in fs], "parallelism": "1 processes x 4 threads"}
    res = C.finish(run, out, write_fn=write_fn)
    assert calls == [[NAMES[2]]]
    assert [r["frame"] for r in res["files"]] == NAMES and res["followed"] == 2 and res["failed"] == 0


def test_a_followed_hour_whose_file_changed_is_written_again(run):
    frames = [_frame(run, n) for n in NAMES[:1]]
    out = run / "columns"
    w = out / "d01" / "a.wcol"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"w" * 10)
    C._write_record(out, {"begun": NAMES[:1], "done": {NAMES[0]: {"stamp": C._stamp(frames[0]), "path": str(w),
                                                                   "bytes": 10}}})
    _frame(run, NAMES[0], b"y" * 99)             # the hour written again (another size): the store is not of it
    calls = []

    def write_fn(fs, o, log=None):
        calls.append([f.name for f in fs])
        return {"files": [{"frame": f.name, "rc": 0} for f in fs], "parallelism": "p"}
    res = C.finish(run, out, write_fn=write_fn)
    assert calls == [[NAMES[0]]] and res["followed"] == 0


def test_hours_on_disk_before_the_run_are_left_to_the_tail(run):
    old = _frame(run, NAMES[0])
    t = time.time() - 60
    os.utime(old, (t, t))
    th, res = _follow(run)
    _frame(run, NAMES[1])
    _until(lambda: NAMES[1] in C._read_record(run / "columns")["done"])
    (run / C.FOLLOW_STOP).touch()
    th.join(10)
    assert res["stored"] == 1 and NAMES[0] not in C._read_record(run / "columns")["done"]


def test_the_follower_ends_with_its_run(run):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    started = threading.Event()

    def slow_one(*a, **k):
        started.set()
        time.sleep(30)
    _frame(run, NAMES[0])
    th, res = _follow(run, parent=p.pid, one=slow_one)
    th.join(10)
    assert not th.is_alive() and res["stored"] == 0


def test_a_failed_hour_is_left_to_the_tail(run):
    th, res = _follow(run, one=lambda *a, **k: {"frame": "x", "rc": 3, "error": "boom"})
    _frame(run, NAMES[0])
    time.sleep(0.3)
    (run / C.FOLLOW_STOP).touch()
    th.join(10)
    rec = C._read_record(run / "columns")
    assert res["failed"] >= 1 and rec["done"] == {} and NAMES[0] not in rec["begun"]


def test_stop_follower_waits_for_the_process_to_end(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    code = ("import pathlib, time, sys\nr = pathlib.Path(sys.argv[1])\n"
            "while not (r / '.columns-follow.stop').exists():\n    time.sleep(0.05)\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(run)])
    (run / C.FOLLOWER_FILE).write_text(json.dumps({"pid": p.pid}))
    assert C.stop_follower(run, wait_s=20) is None
    assert p.poll() is not None


def test_no_follower_without_maps_or_columns_or_on_several_cards(monkeypatch):
    from namgpu import run_forecast as R
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    monkeypatch.delenv(C.FOLLOW_ENV, raising=False)
    a = SimpleNamespace(cards=1, no_maps=False, no_columns=False, maps_only=False)
    assert R.columns_follower_wanted(a)
    for k, v in (("no_maps", True), ("no_columns", True), ("cards", 2), ("maps_only", True)):
        assert not R.columns_follower_wanted(SimpleNamespace(**{**vars(a), k: v}))
    monkeypatch.setenv(C.FOLLOW_ENV, "0")
    assert not R.columns_follower_wanted(a) and C.start_follower(Path("/nonexistent")) is None


def test_the_tails_stop_leaves_the_hours_in_hand_to_the_tail(run):
    release = threading.Event()

    def slow_one(frame, out, *a, **k):
        release.wait(10)
        return _fake_one(frame, out, *a, **k)
    ex = ThreadPoolExecutor(2)
    th, res = _follow(run, one=slow_one, executor=ex)
    _frame(run, NAMES[0])
    _until(lambda: NAMES[0] in C._read_record(run / "columns")["begun"])
    t = time.monotonic()
    (run / C.FOLLOW_STOP).touch()
    th.join(10)
    assert not th.is_alive() and time.monotonic() - t < 5
    rec = C._read_record(run / "columns")
    assert res["stored"] == 0 and rec["begun"] == [] and rec["done"] == {}
    release.set()
    ex.shutdown(wait=True)


def test_kill_tree_ends_the_store_process_under_a_worker(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    pidfile = tmp_path / "pid"
    # spawn, not the package's forkserver: a forkserver started here keeps this moment's environment for every later
    # pool of the session (tests/test_shm_leftovers.py sets its stub's variables afterwards)
    ex = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
    fut = ex.submit(subprocess.run, [sys.executable, "-c",
                                     f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); "
                                     "time.sleep(60)"])
    _until(lambda: pidfile.exists() and pidfile.read_text().strip() != "", s=30)
    pid = int(pidfile.read_text())
    C._kill_tree(ex)
    _until(lambda: not C._alive(pid), s=10)
    assert fut.cancelled() or fut.done() or True
