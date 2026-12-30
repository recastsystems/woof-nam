"""CPU check: the interpolation's scratch on the input's levels follows the input (no GPU).

THE BREAKAGE THIS PREVENTS. A start from a regional source stages the GFS first (34 levels with the surface) and then its
own file (HRRR 41). Until 0.3.5 State.add gave the second pass the first one's P3DV_IN and QTMP2, and the kernels wrote
seven levels past the end of both: five HRRR starts of 27 Dec 2026 06 UTC lost their albedo, their vegetation or their
soil, differently each time. No GFS start showed it, because every file of one has the same levels.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from namgpu.init import init_gfs_vinterp as vi
from namgpu.state import State

JM, IM = 3, 4


def _state():
    return State(SimpleNamespace(im=IM, jm=JM, lm=5), xp=np, ntracers=1, names=set())


def test_level_scratch_follows_the_input():
    st = _state()
    first = vi.level_scratch(st, "P3DV_IN", (34, JM, IM))
    assert vi.level_scratch(st, "P3DV_IN", (34, JM, IM)) is first          # same levels: the held array, as before
    for nlev in (41, 34):                                                  # the HRRR after the GFS, then its boundaries
        assert vi.level_scratch(st, "P3DV_IN", (nlev, JM, IM)).shape == (nlev, JM, IM)
        assert st["P3DV_IN"].shape == (nlev, JM, IM)


def test_add_refuses_an_array_too_small_for_the_request():
    st = _state()
    held = st.add("X", (34, JM, IM))
    with pytest.raises(ValueError, match="X is held as .*would write past its end"):
        st.add("X", (41, JM, IM))
    with pytest.raises(ValueError, match="past its end"):
        st.add("X", (34, JM, IM), dtype="float64")
    assert st.add("X", (34, JM, IM)) is held and st.add("X", (2, JM, IM)) is held     # as before


def test_the_interpolation_uses_it():
    import inspect
    src = inspect.getsource(vi.run)
    for name in ("P3DV_IN", "QTMP2"):
        assert f'level_scratch(st, "{name}"' in src and f'st.add("{name}"' not in src
