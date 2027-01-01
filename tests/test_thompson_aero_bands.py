"""The surface emission of the aerosol-aware Thompson (WRF QNWFA2D) is a field of the whole domain: a band of rows reads its
own rows at every call. It was the band object's, so after the start every band used the last one's (513 million of 1,084
million history words of a 6 h nest differed between four bands and one)."""
from types import SimpleNamespace

import numpy as np

from namgpu.physics.arwen_mp.shim import ShimState


class _State:
    def __init__(self, **fields):
        self.fields = dict(fields)

    def __getitem__(self, name):
        return self.fields[name]

    def add(self, name, shape, dtype="float32"):
        return self.fields.setdefault(name, np.zeros(shape, dtype))


def _shim(st, nz, nb, nx):
    s = object.__new__(ShimState)
    s._ctx, s._cp, s._g, s._p3, s._slots = SimpleNamespace(st=st), np, 9.81, False, {}
    s.mp_physics, s.nz, s.ny, s.nx = 28, nz, nb, nx
    for n in ("p", "thp", "alt", "qv"):
        setattr(s, n, np.zeros((nz, nb, nx), np.float32))
    s.php, s.w = (np.zeros((nz + 1, nb, nx), np.float32) for _ in range(2))
    s.ht, s.nwfa2d = (np.zeros((nb, nx), np.float32) for _ in range(2))
    return s


def test_each_band_reads_the_emission_of_its_own_rows():
    nz, jm, nx, nb = 2, 10, 3, 4
    one = np.ones((nz, jm, nx), np.float32)
    st = _State(T=one, Q=0 * one, TRACERS=one[None])
    s = _shim(st, nz, nb, nx)
    air = dict(dz8w=one, rho_phy=one, p_phy=one, th_phy=one)
    bands = [(0, 4, 0, 4), (4, 8, 4, 8), (6, 10, 8, 10)]             # the last one starts over two rows of the one before
    for w0, w1, a, b in bands:                                       # the start: the fill writes the band's emission
        s.load(w0, w1, **air)
        s.nwfa2d[...] = (np.arange(w0, w1) + 1)[:, None]
        s.store_emission((a, b))
    assert np.array_equal(st["NWFA2D"][:, 0], np.arange(jm) + 1)
    for w0, w1, _a, _b in bands:                                     # any later call
        s.load(w0, w1, **air)
        assert np.array_equal(s.nwfa2d[:, 0], np.arange(w0, w1) + 1)


def test_a_restart_set_goes_on_with_its_count_of_calls(monkeypatch):
    """A set keeps the entry's plain values (its calls), not the scheme's module: the entry is built again. It stopped with
    KeyError: 'amp'."""
    import pytest

    from namgpu.physics.arwen_mp import phys_mp_arwen as m

    class Built(Exception):
        pass

    def setup(ctx, held=None):
        raise Built(held)
    monkeypatch.setattr(m, "_setup", setup)
    ctx = SimpleNamespace(st=None, grid=SimpleNamespace(im=4, jm=4, lm=2), cfg=None, tables={"arwen_mp": {"calls": 7}})
    with pytest.raises(Built) as e:
        m.run(ctx)
    assert e.value.args[0] == {"calls": 7}
