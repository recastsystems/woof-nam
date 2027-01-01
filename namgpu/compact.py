"""Working sets for a single-card, cold start on the North America grid."""
from __future__ import annotations

import os


def eligible(a, cfg):
    """Only cold feed layouts. A restart carries its own field shapes."""
    from .physics import suites
    return (a.cards == 1 and getattr(a, "source", "native") == "gfs"
            and (cfg.im, cfg.jm, cfg.lm) == (954, 835, 60) and a.start == "cold"
            and getattr(a, "restart_every", "0") == "0"
            and not any(getattr(a, option, None) for option in
                        ("restart_at", "keep_init", "follow_control", "move_from", "managed_init"))
            and getattr(a, "init_from", None) is None and getattr(a, "resume", None) is None
            and (cfg.microphysics == "fer_hires" or bool(suites.row().get("pool"))))


THREADS = 170 * 1536        # an RTX 5090's, for an estimate without a card


def pool_gib(column):
    """The CuPy pool's limit. The context, the code and the stack of every thread lie outside it."""
    return 18.5 if column else 12.25


def peak_gib(column, threads=THREADS):
    """The pool at its limit and what lies outside it, on a card of so many threads (measured on 70 SMs, NAM physics: 13.3 GiB
    sampled where this says 13.75)."""
    from .nest.domain import VRAM, VRAM_PATH
    return round(pool_gib(column) + VRAM["lmem_bytes_per_thread"] * threads / 2**30 + VRAM_PATH["fit"]["fixed_gib"]
                 + (0.5 if column else 0.0), 2)


def beside(free_gib, column, threads=THREADS):
    """Whether one piece of the GRIB2 follower's card work has room beside the small forecast. Its two pieces then take turns
    (cardgate, `one`). With less room it waits for the end of the forecast (`defer`): every piece would make it stop and ask."""
    from .cardgate import PIECE_GIB
    return peak_gib(column, threads) + PIECE_GIB <= free_gib


def pick(fits):
    """The small form where the ordinary one does not fit (`fits`: the door's estimate against the card's free memory)."""
    override = os.environ.get("NAMGPU_COMPACT", "")
    if override in ("0", "1"):
        return override == "1"
    path = os.environ.get("NAMGPU_MEMORY_PATH", "").lower()
    if path == "full" or (not path and os.environ.get("NAMGPU_SCRATCH_ARENA") == "0"):
        return False
    return not fits


def configure(free_gib, column, threads=THREADS):
    limit = peak_gib(column, threads)
    if free_gib < limit:
        raise ValueError(f"its small form needs about {limit:g} GiB, {free_gib:.2f} GiB free")
    os.environ.update(NAMGPU_COMPACT="1", NAMGPU_MEMORY_PATH="fit",
                      NAMGPU_MEMORY_PATH_WHY=f"compact forecast on {free_gib:.2f} GiB free",
                      NAMGPU_HISTORY_WRITERS="0")
    os.environ.setdefault("NAMGPU_PHYS_BAND_ROWS", "32")
    os.environ.setdefault("NAMGPU_SUITE_TILE", "32768")
    os.environ.setdefault("NAMGPU_RRTM_POOL_GIB", "12")
    os.environ["NAMGPU_COMPACT_POOL"] = str(int(pool_gib(column) * 2**30))
    os.environ["NAMGPU_COMPACT_PRODUCTS"] = "beside" if beside(free_gib, column, threads) else "after"


def tracer_batches(driver, entries, kw):
    """Run the whole ADV2 -> MONO -> UPDATES chain on contiguous species views.

    No reduction mixes species. Keep each global row sum in the same order,
    with Q2's slot relative to the view. Restore the model's full state even
    if a kernel launch fails. The driver releases shared fluxes after the
    final batch, at their usual positions in the plan.
    """
    from .steps import drv_timing_receipt as timing
    from .steps.drv_tracer_index import host_index

    ctx = driver.ctx
    fields = ctx.st.fields
    tracers, prev = fields["TRACERS"], fields["TRACERS_PREV"]
    saved = ctx.tables.get("indx")
    tab = saved or host_index(ctx.cfg.microphysics, ctx.cfg.raw.get("num_tracers_chem", 0))
    try:
        for offset in range(kw["kss"] - 1, kw["kse"], 2):
            end = min(offset + 2, kw["kse"])
            fields["TRACERS"] = tracers[offset:end]
            fields["TRACERS_PREV"] = prev[offset:end]
            ctx.tables["indx"] = dict(tab, NUM_TRACERS_TOTAL=end - offset,
                                       INDX_Q2=tab["INDX_Q2"] - offset)
            for uid, key, args in entries:
                if driver.units[uid]["mode"] == "skip":
                    continue
                call = dict(kss=1, kse=end - offset)
                if "idtadt" in args:
                    call["idtadt"] = driver._resolve(args["idtadt"])
                timing.stamp(ctx, f"{uid}/{key}")
                driver._run_unit(uid, ctx, call)
            fields.pop("TRACERS_SQRT", None)
            fields.pop("TRACERS_TEND", None)
    finally:
        fields["TRACERS"], fields["TRACERS_PREV"] = tracers, prev
        if saved is None:
            ctx.tables.pop("indx", None)
        else:
            ctx.tables["indx"] = saved
