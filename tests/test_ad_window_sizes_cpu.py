"""The door sizes the window it is asked for (namgpu.ad.sizes.check_window) and keeps every finished window's
receipt (namgpu.ad.checks.partial; the door's named exit when a window runs out of card memory). CPU only.

Measured: woof-nam adjoint-test --suite nam-default --steps 1,6 on a 28 x 33 x 60 plain clear start, RTX 5070 Ti
16 GB (16,303 MiB, 70 multiprocessors): the 1-step window passed; the 6-step window ran out of memory in the
recorded forward 20 minutes in and the traceback took the 1-step window's receipt with it. The same 6-step window
passed on an RTX 5090 (32,607 MiB, 170 multiprocessors)."""
import pytest

from namgpu.ad import _door_test, checks, sizes

MIB = 2 ** 20
TI = (16_303 * MIB, 70)
R5090 = (32_607 * MIB, 170)
R4090 = (24_564 * MIB, 128)


def test_measured_windows(monkeypatch):
    monkeypatch.delenv(sizes.ENV_ALLOW, raising=False)
    assert sizes.check_window("nam-default", 28, 33, 60, 1, *TI) <= TI[0]          # passed
    with pytest.raises(sizes.GridTooLarge) as e:                                   # ran out
        sizes.check_window("nam-default", 28, 33, 60, 6, *TI, card_name="an RTX 5070 Ti")
    text = str(e.value)
    for part in ("6-step window", "28 x 33 x 60", "nam-default", "an RTX 5070 Ti", "longest window", "--steps",
                 sizes.ENV_ALLOW):
        assert part in text
    assert sizes.check_window("nam-default", 28, 33, 60, 6, *R5090) <= R5090[0]    # passed


def test_measured_grids_one_step(monkeypatch):
    monkeypatch.delenv(sizes.ENV_ALLOW, raising=False)
    for card in (TI, R4090, R5090):                                                # 28 x 33, 1 step: passed
        assert sizes.check_window("nam-default", 28, 33, 60, 1, *card) <= card[0]
    # 87 x 101, 1 step: one gradient on a 96 GB card (64,179 MiB peak); on 32 GB it ran out at the default tapes
    # and with the tapes capped at 2 GiB, so the estimate refuses it there
    assert sizes.check_window("nam-default", 87, 101, 60, 1, 97_887 * MIB, 188) <= 97_887 * MIB
    with pytest.raises(sizes.GridTooLarge):
        sizes.check_window("nam-default", 87, 101, 60, 1, *R5090)


def test_longest_window_is_the_edge():
    k = sizes.longest_window("nam-default", 28, 33, 60, *TI)
    assert 1 <= k < 6
    assert sizes.window_need("nam-default", 28, 33, 60, k, TI[1]) <= TI[0]
    assert sizes.window_need("nam-default", 28, 33, 60, k + 1, TI[1]) > TI[0]
    assert sizes.longest_window("nam-default", 256, 256, 60, 97_887 * MIB, 188) == 0


def test_one_step_window_is_the_old_check():
    assert sizes.window_need("covered", 87, 101, 60, 1, 188) == sizes.estimate("covered", 87, 101, 60, 1, 188)


def test_covered_measured_window_still_passes(monkeypatch):
    monkeypatch.delenv(sizes.ENV_ALLOW, raising=False)
    # covered, 87 x 101, adjoint-test --steps 1,6 exits 0 on an RTX PRO 6000 (docs/adjoint.md)
    assert sizes.check_window("covered", 87, 101, 60, 6, 97_887 * MIB, 188) <= 97_887 * MIB


def _win():
    return {"G1": {"rerun_bytes_differing": 0, "recorded_vs_plain_bytes_differing": 0, "sha256": {"T": "a"}},
            "G4": {"repeat_bytes_differing": 0, "zero_in_nonzero_words": 0, "nonfinite_words": 0},
            "G3": {"point": {"PD": {"outcome": "first-order"}}}}


def test_partial_receipt_has_a_verdict():
    rec = {"case": "restart", "windows": {"1": _win()}, "G2": {"k": {"holds": True}}, "regularisation_active": False}
    raw = {"ran": True, "other": {"versions": {}, "sha256": {"1": {"T": "a"}}}}
    part = checks.partial(rec, "/ref/python", raw, 12.34)
    assert part["complete"] is False and part["seconds"] == 12.3
    assert part["verdict"]["G1"] and part["verdict"]["G1_reference_process"]
    assert "verdict" not in rec                                     # the running receipt is not changed
    line = _door_test.window_line(part, "1")
    assert line.startswith("window 1 done: G1 holds, against the other install's process holds")


def test_oom_line_names_the_window_and_the_kept_receipt():
    part = {"windows": {"1": {}}}
    s = _door_test.oom_line("6", RuntimeError("Out of memory allocating 113,770,496 bytes"), part, "r.json")
    assert "6-step window ran out of card memory" in s and "window(s) 1" in s and "r.json" in s
    assert "no window finished" in _door_test.oom_line("1", RuntimeError("x"), None, None)


def test_driver_out_of_memory_is_named():
    class CUDADriverError(RuntimeError):
        pass
    assert _door_test.is_out_of_memory(CUDADriverError("CUDA_ERROR_OUT_OF_MEMORY: out of memory"))
    assert not _door_test.is_out_of_memory(CUDADriverError("CUDA_ERROR_ILLEGAL_ADDRESS"))
