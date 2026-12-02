"""How large a grid one card can differentiate: an estimate from measured runs, and the refusal before recording.

A window that does not fit stops with an out-of-memory error minutes into its recording. ``check`` is called
before anything is recorded and refuses a grid whose estimate is past the card, naming the grid, the card's
memory and the largest square grid the estimate lets through. ``NAMGPU_AD_ALLOW_LARGE=1`` runs it anyway.

What a window takes on the card (docs/adjoint.md, "Memory and time", has the runs):

- the Ferrier-Aligo adjoint's frames, which the CUDA driver reserves for every thread the card can hold at once:
  53,792 bytes x 1,536 threads x the card's multiprocessors (14.5 GiB on an RTX PRO 6000, 13.1 GiB on an RTX
  5090, 9.8 GiB on an RTX 4090), whatever the grid;
- the memory pool: a part that does not grow with the grid, a part for each column (the copies of the launch
  arguments of one step, the state and its float64 adjoint arrays), a part for each saved state past the first,
  and one more step's copies for each further step kept on one tape (``record_only``, gate 1 of a long window);
- the column adjoints' tapes, which run in ranges of columns inside whatever is left (256 MiB at least).

``covered`` is fitted to three runs of the candidate on an RTX PRO 6000, 60 levels: 87 x 101 (1 step 10.1 GiB of
pool with 4 GiB of tapes; 6 steps with every state kept 12.1 GiB), 256 x 256 (1 step, 35.0 GiB of pool, the tapes
taken as 12 GiB of it), and 28 x 33 for the saved states (0.23 GiB each). The copies of one step's launch
arguments were 193, 175 and 170 KiB a column in the three. Nothing larger than 256 x 256 has run, so past it the
estimate is a straight line through those runs.

``nam-default`` is a bound, not a fit. Runs that fit: 28 x 33 over 1 step on an RTX 5090, an RTX 4090 and a 16 GB
RTX 5070 Ti, and over 6 steps on the RTX 5090; 87 x 101 over 1 step on a 96 GB RTX PRO 6000 recorded and reversed a
whole gradient (card peak 64,179 MiB). Runs that did not: 256 x 256 over 1 step on a 96 GB card, and 28 x 33 over
6 steps on the RTX 5070 Ti (16,303 MiB, 70 multiprocessors; gate 1 keeps the whole window on one tape). Its column
cost, 2,020 KiB, is the least that refuses 87 x 101 over 1 step on a 32 GB RTX 5090 (32,607 MiB, 170
multiprocessors; it ran out there at the default tapes and with the tapes capped at 2 GiB); its part of each further step that does not grow with the
grid, 1,120 MiB (on top of 480 KiB a column a step), the least that then refuses the 6-step 28 x 33 run. 256 x 256 is refused
by the same line.

A door that runs a window of N steps sizes N, not one step (:func:`check_window`): gate 1 keeps N steps on one tape
and the checkpoint check keeps N states, each in turn; the refusal names the longest window the estimate lets
through on that card.
"""
from __future__ import annotations

import os

GIB = 1024 ** 3
KIB = 1024
FRAME_BYTES = 53_792
THREADS_PER_MULTIPROCESSOR = 1_536
TAPE_FLOOR = 256 * 1024 ** 2
ENV_ALLOW = "NAMGPU_AD_ALLOW_LARGE"

#: per suite, at 60 levels: pool that does not grow with the grid; pool per column of a one-step window; the
#: copies of one more step's launch arguments per column; pool per saved state past the first (a fixed part and
#: a part per column); the largest grid that has run
MODEL = {
    "covered": {"fixed": 3.5 * GIB, "column": 312 * KIB, "step_tape": 170 * KIB, "state_fixed": 0.215 * GIB,
                "state_column": 21.6 * KIB,
                "largest_run": "256 x 256 x 60 over 1 step and 87 x 101 x 60 over 6 steps"},
    "nam-default": {"fixed": 1.6 * GIB, "column": 2_020 * KIB, "step_tape": 480 * KIB, "step_fixed": 1_120 * 1024 ** 2,
                    "state_fixed": 0.215 * GIB,
                    "state_column": 21.6 * KIB,
                    "largest_run": "28 x 33 x 60 over 1 and 6 steps and one gradient of 87 x 101 x 60 over 1 step "
                                 "(256 x 256 x 60 did not fit a 96 GB card)"},
}


class GridTooLarge(ValueError):
    """The window's estimate is past the card's memory (namgpu.ad.sizes)."""


def frames(multiprocessors: int) -> int:
    return FRAME_BYTES * THREADS_PER_MULTIPROCESSOR * int(multiprocessors)


def estimate(suite: str, im: int, jm: int, lm: int, states: int, multiprocessors: int, step_tapes: int = 1) -> int:
    """Card memory, in bytes, the window is estimated to need with ``states`` saved states kept at once and
    ``step_tapes`` steps' launch copies on the tape at once."""
    m = MODEL[suite]
    cols = int(im) * int(jm) * (int(lm) / 60.0)
    return int(frames(multiprocessors) + m["fixed"] + TAPE_FLOOR + cols * m["column"]
               + max(int(step_tapes) - 1, 0) * (m.get("step_fixed", 0) + cols * m["step_tape"])
               + max(int(states) - 1, 0) * (m["state_fixed"] + cols * m["state_column"]))


def largest_square(suite: str, lm: int, states: int, card_bytes: int, multiprocessors: int, step_tapes: int = 1) -> int:
    """The side of the largest square grid whose estimate is within ``card_bytes`` (0 when none is)."""
    lo, hi = 0, 8192
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate(suite, mid, mid, lm, states, multiprocessors, step_tapes) <= card_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo


def check(suite: str, im: int, jm: int, lm: int, states: int, card_bytes: int, multiprocessors: int,
          card_name: str = "this card", step_tapes: int = 1, log=None) -> int:
    """Refuse the window when its estimate is past the card; return the estimate otherwise.

    The breakage it prevents: the 12 km parent (954 x 835 x 60) and a 256 x 256 x 60 window in the nam-default
    suite recorded for minutes and then stopped out of memory on a 96 GB card."""
    need = estimate(suite, im, jm, lm, states, multiprocessors, step_tapes)
    if need <= card_bytes:
        return need
    side = largest_square(suite, lm, states, card_bytes, multiprocessors, step_tapes)
    kept = f"{states} saved state{'s' if states != 1 else ''} kept"
    if step_tapes > 1:
        kept += f" and {step_tapes} steps on one tape"
    text = (f"namgpu.ad: a {im} x {jm} x {lm} grid ({im * jm:,} columns) in the {suite} suite, with {kept}, is "
            f"estimated to need {need / GIB:.0f} GiB on {card_name}, which has {card_bytes / GIB:.0f} GiB; the "
            f"largest square grid the estimate lets through there is {side} x {side} x {lm}"
            + (" (fewer saved states take less: checkpoints=1 keeps one)" if states > 1 else "")
            + f". The estimate is a line through measured runs, the largest {MODEL[suite]['largest_run']} "
              f"(docs/adjoint.md, Memory and time).")
    if os.environ.get(ENV_ALLOW, "0") == "1":
        (log or print)(text + f" {ENV_ALLOW}=1 is set: running anyway.")
        return need
    raise GridTooLarge(text + f" Set {ENV_ALLOW}=1 to run it anyway.")


def window_need(suite: str, im: int, jm: int, lm: int, steps: int, multiprocessors: int) -> int:
    """Card memory, in bytes, a door's window of ``steps`` steps is estimated to need: the larger of gate 1's
    recording (one state, ``steps`` steps on one tape) and the checkpoint check's (``steps`` states kept)."""
    n = max(int(steps), 1)
    return max(estimate(suite, im, jm, lm, 1, multiprocessors, n), estimate(suite, im, jm, lm, n, multiprocessors, 1))


def longest_window(suite: str, im: int, jm: int, lm: int, card_bytes: int, multiprocessors: int,
                   most: int = 100_000) -> int:
    """The most steps a door's window of this grid may have within ``card_bytes`` (0 when not even one fits)."""
    if window_need(suite, im, jm, lm, 1, multiprocessors) > card_bytes:
        return 0
    lo, hi = 1, most
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if window_need(suite, im, jm, lm, mid, multiprocessors) <= card_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo


def check_window(suite: str, im: int, jm: int, lm: int, steps: int, card_bytes: int, multiprocessors: int,
                 card_name: str = "this card", log=None) -> int:
    """Refuse a door's window of ``steps`` steps when its estimate is past the card; return the estimate otherwise.

    The breakage it prevents: woof-nam adjoint-test --suite nam-default --steps 1,6 on a 28 x 33 nest sized one step
    only, let the 6-step window through on a 16 GB card, and it ran out of memory 20 minutes in, losing the
    1-step window's receipt with it."""
    need = window_need(suite, im, jm, lm, steps, multiprocessors)
    if need <= card_bytes:
        return need
    if window_need(suite, im, jm, lm, 1, multiprocessors) > card_bytes:
        return check(suite, im, jm, lm, 1, card_bytes, multiprocessors, card_name=card_name, log=log)
    k = longest_window(suite, im, jm, lm, card_bytes, multiprocessors)
    text = (f"namgpu.ad: a {steps}-step window of the {im} x {jm} x {lm} grid in the {suite} suite is estimated to "
            f"need {need / 1024 ** 2:,.0f} MiB on {card_name}, which has {card_bytes / 1024 ** 2:,.0f} MiB (gate 1 keeps the "
            f"window's {steps} steps on one tape); the longest window the estimate lets through there is {k} "
            f"step{'s' if k != 1 else ''} (--steps {k}). The estimate is a line through measured runs "
            f"(docs/adjoint.md, Memory and time).")
    if os.environ.get(ENV_ALLOW, "0") == "1":
        (log or print)(text + f" {ENV_ALLOW}=1 is set: running anyway.")
        return need
    raise GridTooLarge(text + f" Set {ENV_ALLOW}=1 to run it anyway.")


def card_of(ctx=None):
    """(total bytes, multiprocessors, name) of the current card."""
    import cupy as cp  # noqa: PLC0415
    dev = cp.cuda.Device()
    sm = int(dev.attributes.get("MultiProcessorCount", 0)) or 188
    return int(dev.mem_info[1]), sm, f"this card ({sm} multiprocessors)"


def check_window_ctx(ctx, suite: str, steps: int) -> int:
    """``check_window`` for a loaded run on the current card."""
    total, sm, name = card_of(ctx)
    cfg = ctx.cfg
    return check_window(suite, int(cfg.im), int(cfg.jm), int(cfg.lm), int(steps), total, sm, card_name=name)


def check_ctx(ctx, suite: str, states: int, step_tapes: int = 1) -> int:
    """``check`` for a loaded run on the current card."""
    import cupy as cp  # noqa: PLC0415
    cfg = ctx.cfg
    dev = cp.cuda.Device()
    total = int(dev.mem_info[1])
    sm = int(dev.attributes.get("MultiProcessorCount", 0)) or 188
    return check(suite, int(cfg.im), int(cfg.jm), int(cfg.lm), states, total, sm,
                 card_name=f"this card ({sm} multiprocessors)", step_tapes=step_tapes)


def check_session(session, states: int, step_tapes: int = 1) -> int:
    return check_ctx(session.ctx, session.suite, states, step_tapes)
