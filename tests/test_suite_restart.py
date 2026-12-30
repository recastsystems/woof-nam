"""CPU checks: a restart set holds the physics of the run that wrote it, and a resumed run takes it.

THE BREAKAGES THIS PREVENTS (0.3.4). A set left out what the hrrrv5 and rapv5 physics keep between calls (soil, snow,
turbulence, radiation rates, aerosols and numbers), so the resumed run started them anew and said nothing. And a set did
not record --physics-suite or NAMGPU_CONFIG_SET, so a run resumed without them went on with other physics. The proof that a
resumed run writes the same history is a real run (README "Restarts")."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import config, restart
from namgpu.config import PARM
from namgpu.physics import suite_column


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in restart.SWITCHES:
        monkeypatch.setenv(k, "")            # put back afterwards


def _cfg(tmp_path, **keys):
    f = tmp_path / "nam_configfile_x"
    f.write_text((PARM / "nam_configfile").read_text().rstrip() + "\n" + "".join(f"{k}: {v}\n" for k, v in keys.items()))
    return config.load(f)


class _Suite:
    """Stands for the suite's working object: it cannot be pickled, and gives its state as arrays."""

    def __init__(self):
        self.lock, self.soil = (x for x in range(1)), np.arange(6, dtype=np.float32)

    def export_state(self):
        return {"format": suite_column.STATE_FORMAT, "suite": "hrrrv5", "calls": 7, "seams": [{"arrays": {"tslb": self.soil}}]}


def test_the_set_holds_the_suites_state(tmp_path):
    pytest.importorskip("cupy")
    from namgpu.init import slab_init
    grid = SimpleNamespace(jm=2, im=3, lm=1, **{k: 0.0 for k in ("pt", "pdtop", "sg1", "sg2", "dsg1", "dsg2", "sgml1", "sgml2")})
    ctx = SimpleNamespace(st=SimpleNamespace(fields={"T": np.ones((2, 3), np.float32)}), tables={"suite_column": _Suite()},
                          bc=None, grid=grid)
    jobs, header, rec = slab_init.plan(ctx, leave_out=restart.transient(ctx),
                                       extra_tables={suite_column.STATE: suite_column.export(ctx)})
    held = header["skel"]["tables"][suite_column.STATE]
    k = held["seams"][0]["arrays"]["tslb"].k
    assert held["calls"] == 7 and np.array_equal(dict(jobs)[f"a{k}.npy"], np.arange(6, dtype=np.float32))
    assert rec["skipped"] == [] and rec["left_out"]["tables"] == ["suite_column"] and suite_column.STATE not in ctx.tables


def test_a_set_without_the_state_says_what_starts_anew():
    say = lambda tables, name: suite_column.adopt(SimpleNamespace(tables=tables), name)      # noqa: E731
    full = {suite_column.STATE: _Suite().export_state()}
    assert say(full, "hrrrv5") == "" and suite_column.STATE in full
    assert say({}, "nam") == ""
    old = say({}, "hrrrv5")
    assert "hrrrv5 physics starts its own state anew" in old and "0.3.4" in old and "\n" not in old
    assert "holds the state of hrrrv5" in say(full, "rapv5") and suite_column.STATE not in full


def test_a_resumed_run_takes_the_switches_of_the_set(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "hrrrv5")
    monkeypatch.setenv("NAMGPU_CONFIG_SET", "gwdflg=false,minutes_history=30")
    meta = {"physics": restart.physics_record(_cfg(tmp_path))}
    assert meta["physics"] == {"suite": "hrrrv5", "switches": {"NAMGPU_PHYSICS_SUITE": "hrrrv5",
                                                               "NAMGPU_CONFIG_SET": "gwdflg=false,minutes_history=30"}}
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "")
    monkeypatch.setenv("NAMGPU_CONFIG_SET", "")
    said = restart.take_switches(meta)
    assert os.environ["NAMGPU_PHYSICS_SUITE"] == "hrrrv5" and "gwdflg=false" in said and "hrrrv5" in said
    assert restart.physics_record(_cfg(tmp_path)) == meta["physics"]
    assert restart.take_switches(meta) == ""                                       # nothing left to take


def test_what_this_run_names_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "hrrrv5")
    monkeypatch.setenv("NAMGPU_CONFIG_SET", "gwdflg=false,minutes_history=30")
    meta = {"physics": restart.physics_record(_cfg(tmp_path))}
    monkeypatch.setenv("NAMGPU_CONFIG_SET", "gwdflg=true")
    said = restart.take_switches(meta)
    assert "minutes_history=30" in said and "gwdflg" not in said
    cfg = _cfg(tmp_path)
    assert cfg.raw["minutes_history"] == 30 and cfg.raw["gwdflg"] is True
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "")
    assert restart.take_switches(meta, asked=("NAMGPU_PHYSICS_SUITE",)) == ""     # the command line names it


def test_a_moved_nest_keeps_the_state_of_the_shared_ground():
    """THE BREAKAGE THIS PREVENTS (0.3.4): at every move of a storm-following nest the hrrrv5 and rapv5 physics started anew
    in the whole window."""
    jm, im, dj, di = 7, 9, 2, -3
    new, kn, ko = suite_column._shared_columns(jm, im, dj, di)
    old = np.arange(4 * jm * im, dtype=np.float32).reshape(4, jm, im)
    flat, cols = old.reshape(4, -1), jm * im
    for width_old, width in ((cols, cols), (32, 32), (cols, 21)):          # whole and in tiles, the last one filled up
        cut = lambda w: [(a, min(cols, a + w)) for a in range(0, cols, w)]  # noqa: E731
        olds = [suite_column.fill(flat, a, b, width_old) for a, b in cut(width_old)]
        news = [np.full((4, width), -1.0, np.float32) for _ in cut(width)]
        suite_column._carry_array("tslb", news, cut(width), olds, cut(width_old), width_old, width, kn, ko)
        out = np.concatenate([x[:, :b - a] for x, (a, b) in zip(news, cut(width))], axis=1).reshape(4, jm, im)
        for j in range(jm):
            for i in range(im):
                jo, io = j + dj, i + di
                here = 0 < jo < jm - 1 and 0 < io < im - 1                  # the old window's outermost ring is new ground
                if new.reshape(jm, im)[j, i]:
                    assert (out[:, j, i] == -1.0).all() and not (here and 0 < j < jm - 1 and 0 < i < im - 1)
                else:
                    assert np.array_equal(out[:, j, i], old[:, jo, io])
        a, b = cut(width)[-1]
        assert np.array_equal(news[-1][:, b - a:], np.repeat(news[-1][:, b - a - 1:b - a], width - (b - a), axis=1))
    with pytest.raises(RuntimeError, match="has no rule"):
        suite_column._carry_array("x", [np.zeros((cols, 2))], [(0, cols)], [np.zeros((cols, 2))], [(0, cols)], cols, cols, kn, ko)


def test_what_a_moved_nest_takes_over(monkeypatch):
    ctx = SimpleNamespace(tables={}, cfg=SimpleNamespace(raw={}))
    held = {**_Suite().export_state(), "inputs": {}}
    assert suite_column.hand_over(ctx, held, 1, 2, from_cw=True) == "" and ctx.tables == {}          # the NAM physics
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "hrrrv5")
    assert "starts its own state anew" in suite_column.hand_over(ctx, None, 1, 2, from_cw=True) and ctx.tables == {}
    assert suite_column.hand_over(ctx, held, 1, 2, from_cw=True) == ""
    kept, dj, di = suite_column.leave(ctx)                                 # moved again before a call: both moves count
    assert kept is held and (dj, di) == (1, 2)


def test_older_sets_and_plain_runs_change_nothing(tmp_path):
    rec = restart.physics_record(_cfg(tmp_path))
    assert rec == {"switches": {}, "suite": "nam"}
    before = dict(os.environ)
    for meta in ({}, {"physics": rec}):
        assert restart.take_switches(meta) == ""
    assert dict(os.environ) == before


def test_an_option_goes_on_in_the_kept_cells_of_a_moved_nest(monkeypatch, capsys):
    """The RUC and P3 options start the new window as they start a run, then take the kept cells of the last one."""
    import sys
    from types import SimpleNamespace as NS
    import numpy as np
    from namgpu.nest import move
    monkeypatch.setitem(sys.modules, "cupy", np)
    jm, im, dj, di = 40, 31, 6, -4
    rng = np.random.default_rng(3)
    old = {"RUC_TSLB": rng.random((9, jm, im), np.float32), "RUC_LAI": rng.random((jm, im), np.float32),
           "SMC": rng.random((4, jm, im), np.float32), "T": rng.random((2, jm, im), np.float32)}
    st = NS(fields={k: np.full_like(v, -1.0) for k, v in old.items()})
    ctx = NS(st=st, grid=NS(jm=jm, im=im), tables={})
    move.hold_late(ctx, old, {"ruc_ktau": 135, "arwen_mp": {"calls": 3}}, dj, di)
    assert move.lay_late(ctx, "P3_") is None                        # nothing of P3 was kept
    assert move.lay_late(ctx, "RUC_") == {"ruc_ktau": 135} and not ctx.tables
    assert "(3 arrays, 0 words differ)" in capsys.readouterr().out
    keep = move.masks(jm, im, dj, di)["overlap"]
    jj, ii = np.nonzero(keep)
    for k in ("RUC_TSLB", "RUC_LAI", "SMC"):
        assert (st.fields[k][..., jj, ii] == old[k][..., jj + dj, ii + di]).all() and (st.fields[k][..., ~keep] == -1.0).all()
    assert (st.fields["T"] == -1.0).all() and move.lay_late(ctx, "RUC_") is None


def test_what_starts_anew_at_a_move_is_named():
    from namgpu.nest import move
    assert move.starts_anew({}) == "" and move.starts_anew({"NAMGPU_LSM": "ruc", "NAMGPU_MP": "tempo"}) == ""
    said = move.starts_anew({"NAMGPU_PBL": "mynn-v61", "NAMGPU_LSM": "noahmp"})
    assert "MYNN boundary layer" in said and "Noah-MP" in said and "\n" not in said


def test_new_ground_starts_at_the_hour_of_the_move(monkeypatch):
    """Its first radiation has the sun of now. The start of the run was taken: after 3 h the new cells had the sun of 3 h ago
    until the next radiation call."""
    from types import SimpleNamespace as NS
    seen, dt = [], 12.5
    seam = NS(_dt=dt, _step_index=0, _state=NS(domain_start_offset=0.0), restore_state=lambda p: seen.append(p["scalars"]))
    held = {"tile_columns": 6, "calls": 864, "seams": [{"arrays": {}, "scalars": {"step_index": 864}}]}
    sc = NS(moved={"held": held, "shift": (1, 0)}, tiles=[(0, 6)], seams=[seam], N=6, receipt={})
    sc._tile = lambda s, *a, **k: seen.append((s._step_index, s._state.domain_start_offset))
    monkeypatch.setattr(suite_column, "_live_state", lambda s: {"arrays": {}, "scalars": {}})
    monkeypatch.setattr(suite_column, "_carried_check", lambda *a: {"kept_columns": 4, "arrays": 0, "differing_words": 0})
    suite_column.SuiteColumn._settle(sc, (), {})
    assert seen == [(864, 3.0 * 3600.0), {"step_index": 864}] and seam._state.domain_start_offset == 0.0
    assert sc.calls == 864 and sc.moved is None


def test_the_first_call_of_new_ground_does_not_move_the_air(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (found 30 Dec 2026, before any release): with the window in one tile that call worked on the
    window's own arrays, so its physics was applied twice in every column; in tiles, on copies, once."""
    from types import SimpleNamespace as NS
    monkeypatch.setattr(suite_column, "_live_state", lambda s: {"arrays": {}, "scalars": {}})
    monkeypatch.setattr(suite_column, "_carried_check", lambda *a: {"kept_columns": 4, "arrays": 0, "differing_words": 0})
    for tiles in ([(0, 6)], [(0, 3), (3, 6)]):
        w = tiles[0][1]
        inp, spc = tuple(np.ones((2, 6), np.float32) for _ in range(9)), {"qv": np.ones((2, 6), np.float32)}

        def tile(s, a, b, inp, spc, refl_due, show=True):
            for x in (*inp[:3], *spc.values()):                          # as _tile: theta, u, v and the species in place
                y = suite_column.fill(x, a, b, w)
                y += 1.0
        held = {"tile_columns": 6, "calls": 1, "seams": [{"arrays": {}, "scalars": {"step_index": 1}}]}
        seams = [NS(_dt=1.0, _step_index=0, _state=NS(), restore_state=lambda p: None) for _ in tiles]
        sc = NS(moved={"held": held, "shift": (1, 0)}, tiles=tiles, seams=seams, N=6, receipt={}, _tile=tile)
        suite_column.SuiteColumn._settle(sc, inp, spc)
        assert all((x == 1.0).all() for x in (*inp, *spc.values())), tiles
