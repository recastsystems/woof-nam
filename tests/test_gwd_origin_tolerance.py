"""init-gwd-orog's origin check: a wrong SW corner is refused, float32 rounding of a small grid's corner is not.

Before: `woof-nam nest --center 32.25,-93.25 --size-km 96 --res-km 3 --source gfs --start 2025031418` with
gwdflg=true stopped in init with "origin wbd/sbd from the SW H point (-0.0074339, -0.0075398) rad disagree with
the configured origin (-0.0074220, -0.0075398) rad": 1.19e-5 rad apart, 2 % of a grid cell, against a fixed
1e-5 rad bound. The bound is now a tenth of the grid step.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from namgpu.init.init_gwd_orog import origin_tolerance  # noqa: E402

DTR = math.pi / 180.0


def test_small_nest_rounding_passes():
    cfg = SimpleNamespace(dlmd=0.0315, dphd=0.027)          # the 96 km 3 km nest at 32.25N 93.25W
    assert abs(-0.0074339 - (-0.0074220)) <= origin_tolerance(cfg)


def test_one_cell_off_is_refused():
    for dlmd, dphd in ((0.0315, 0.027), (0.108, 0.1025), (0.0135, 0.0135)):
        cfg = SimpleNamespace(dlmd=dlmd, dphd=dphd)
        assert min(dlmd, dphd) * DTR > 5 * origin_tolerance(cfg)


def test_never_looser_than_before_on_fine_grids():
    assert origin_tolerance(SimpleNamespace(dlmd=1e-4, dphd=1e-4)) == 1e-5


if __name__ == "__main__":
    test_small_nest_rounding_passes()
    test_one_cell_off_is_refused()
    test_never_looser_than_before_on_fine_grids()
    print("test_gwd_origin_tolerance: 3 passed")
