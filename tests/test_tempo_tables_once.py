"""GPU check: the TEMPO lookup tables stand once on the card and are converted in pieces.

THE BREAKAGE THIS PREVENTS. A nest beside its live parent held the tables twice, and their conversion took 2.4 GB for a
moment, so a woof-nam-next nest ran out of memory at its first microphysics call."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from namgpu.physics.driver import phys_tempo_driver as tempo  # noqa: E402


@pytest.fixture
def card():
    try:
        cp.zeros(1)
    except Exception as e:
        pytest.skip(f"no GPU: {e}")
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        yield pool


def _whole(tables):
    t = tables.astype(cp.float32)
    return cp.where(cp.abs(t) < np.float32(np.finfo(np.float32).tiny), cp.copysign(cp.float32(0), t), t)


def test_one_copy_and_the_same_words(card, monkeypatch):
    monkeypatch.setattr(tempo, "_PIECE", 1000)
    monkeypatch.setattr(tempo, "_TABLES", {})
    host = np.random.default_rng(1).standard_normal(300_007) * 10.0 ** np.random.default_rng(2).integers(-46, 30, 300_007)
    base = SimpleNamespace(_fast=lambda: True, fast_tables=_whole)
    first = tempo._device_tables(host, {"melt": 1}, base)
    peak = card.total_bytes()
    assert tempo._device_tables(host, {"melt": 1}, base) is first                  # the second domain
    assert tempo._device_tables(host, {"melt": 0}, base) is not first              # other tables are another copy
    want = _whole(cp.asarray(host))
    assert first.dtype == cp.float32 and bool((first.view(cp.uint32) == want.view(cp.uint32)).all())
    assert peak < 2 * first.nbytes                                                 # no second whole copy while converting


def test_the_card_gets_the_tables_back(card, monkeypatch):
    monkeypatch.setattr(tempo, "_TABLES", {})
    base = SimpleNamespace(_fast=lambda: False)
    blob = tempo._device_tables(np.arange(10.0), {}, base)
    assert blob.dtype == cp.float64
    del blob
    assert all(ref() is None for ref in tempo._TABLES.values())
