"""CPU check: a nest beside its live parent takes --write, and a suite fills the reflectivity before every frame it writes.

Found 30 Dec 2026: --write was taken and every hour was written; and the frames a moving nest writes beside its hours (before a
move, after a move) held the reflectivity of the last full hour, or none before the first."""
from types import SimpleNamespace as NS

import pytest

from namgpu import outputs
from namgpu.nest import coupled, live_move, twoway_door
from namgpu.physics.suite_column import SuiteColumn


def test_the_nest_times():
    cfg = NS(dt=20 / 3)
    assert outputs.nest_schedule(cfg, 2.0, None) is None                       # every hour, as before
    s = outputs.nest_schedule(cfg, 1.5, "15m")
    assert [n for n in range(1000) if s.due(n)] == [135 * k for k in range(7)]
    assert not s.light(135) and not s.lean(135)
    assert coupled.build_parser().parse_args(["--plan", "p", "--case", "c", "--case-dir", "d", "--hours", "1", "--out", "o",
                                              "--write", "15m"]).write == "15m"


def test_a_wrong_spec_stops_first():
    a = NS(two_way=False, concurrent=True, cards=1, source="gfs", write="often", hours=6)
    with pytest.raises(SystemExit, match="--write: "):
        twoway_door.main(a, [])


def test_the_reflectivity_is_due_before_the_movers_own_frames():
    cfg = NS(dt=20 / 3, nphs=2, raw={"minutes_history": 60})
    ctx = NS(cfg=cfg, ntimestep=0, outputs=None)
    due = lambda n: (setattr(ctx, "ntimestep", n), SuiteColumn._hist_due(NS(ctx=ctx)))[1]
    assert not due(268) and due(538)                                           # the hour alone
    m = NS(every=30.0, dom=NS(ctx=ctx), monitors=[NS(frames={405})])
    ctx.own_frames = lambda n, k: live_move.LiveMover.own_frame_within(m, n, k)
    assert [n for n in range(0, 540, 2) if due(n)] == [268, 404, 538]          # a check of the storm, a frame after a move
