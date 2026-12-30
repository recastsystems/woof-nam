"""CPU check: every tile of an ArWen column suite runs at one size, so all share one set of work arrays.

THE BREAKAGE THIS PREVENTS. A last tile shorter than the others kept its own work arrays: tiles of 31,842, 31,842 and
31,840 columns needed the memory of two."""
from __future__ import annotations

import numpy as np

from namgpu.physics.suite_column import SuiteColumn, fill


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
