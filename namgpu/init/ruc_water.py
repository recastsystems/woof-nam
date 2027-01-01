"""init-ruc-water: the soil water of a start, placed on the soils of the RUC land model.

THE DEFECT THIS MENDS (31 Dec 2026): the suites with RUC (hrrrv5, rapv5, hrrr_next) laid the four soil layers of GFS, IFS and
ERA5 onto RUC's nine levels and left the water in them as it was. Soil water means something else in each land model: at 0.25
m3/m3 a loam is half way between its driest and its wettest in ECMWF's model and near field capacity in RUC. ArWen and
gpuwm-hex have moved it since 2026-10-26, by one function and one table of gpuwm's (gpuwm.ingest.land_state,
data/soil/land-state.v1.json): the water keeps its place between wilting point and field capacity, by the soil of the source
and the soil RUC runs on. This module calls that function.

Which land model a source's soil comes from is its row's key "soil_model" in sources.SOURCES (noah, htessel or ruc) and, where
the table names a soil map of its own for it, "soil_source". RUC's own soil (HRRR, RAP, RRFS) stays as it is. A nest takes the
land model of its parent run from the parent's history (SOIL_MODEL); a history of 0.3.5 or earlier does not say it, and that soil
stays as it is.
Off: start_soil_rescaled: false in the configfile, and NAMGPU_AS_RELEASE=0.3.5.
"""
from __future__ import annotations

import inspect

import numpy as np

UNIT = "init-ruc-water"
RAW = "SOILW_RUC"            # ctx.tables["raw_sfc"]: the four layers on RUC's soils, merged like SOILW where two sources make a start
TABLE = "ruc_water"          # ctx.tables: the same for the suite's first call, on the host [4, JM, IM]
WATER_CLASS = 14             # STAS
URBAN = 13                   # IGBP


def wanted(ctx) -> bool:
    from namgpu import config
    cfg = getattr(ctx, "cfg", None)
    return cfg is not None and config.start_soil_rescaled(cfg.raw)


def on_rucs_soils(water, soil_class, land, model, lat=None, lon=None, spacing=None, soil_source=None):
    """`water` (4, cells) of a source's soil model on RUC's soils -> (float32 of the same shape, gpuwm's record of it)."""
    from gpuwm.ingest.land_state import soil_moisture_index_remap as remap
    known = {"land": land, "latitude": lat, "longitude": lon, "source_spacing_deg": spacing, "soil_source": soil_source}
    takes = inspect.signature(remap).parameters            # an older gpuwm knows fewer of them
    out, record = remap(np.asarray(water, np.float64), np.asarray(soil_class, np.int32), source_model=model, target_model="ruc",
                        **{k: v for k, v in known.items() if k in takes})
    return np.asarray(out, np.float32), record


def add(ctx, raw, name, row, spacing=None) -> None:
    """Put RAW beside the start's SOILW when the run's suite wants it."""
    if not wanted(ctx):
        return
    model = row.get("soil_model")
    if model in (None, "ruc"):
        raw[RAW] = raw["SOILW"]
        return
    import cupy as cp
    host = lambda a: cp.asnumpy(cp.asarray(a))                                                                     # noqa: E731
    soil, veg = (np.rint(host(raw[k])).astype(np.int32) for k in ("SOTYP", "VGTYP"))
    land = (host(raw["LAND"]) > 0.5) & (host(raw["ICEC"]) < 0.5) & (soil != WATER_CLASS)
    if row.get("kind") in ("nam_native", "nam_history"):
        land &= veg != URBAN                               # the NAM's own urban range (init_native_sfc), not its soil's
    if not land.any():
        raw[RAW] = raw["SOILW"]
        return
    lat = np.degrees(host(ctx.st["GLAT"]).astype(np.float64))
    lon = np.degrees(host(ctx.st["GLON"]).astype(np.float64))
    moved, record = on_rucs_soils(host(raw["SOILW"]), soil, land, model, lat, np.where(lon > 180.0, lon - 360.0, lon), spacing,
                                  row.get("soil_source"))
    raw[RAW] = cp.asarray(np.ascontiguousarray(moved))
    before, after = record.get("level_mean_before") or [], record.get("level_mean_after") or []
    ctx.tables.setdefault("ruc_water_record", {})[name] = {k: v for k, v in record.items() if not k.startswith("_")}
    print(f"{UNIT}: {name} soil water ({model}) placed on RUC's soils at {record.get('cells_converted')} land points; mean of the "
          f"four layers {' '.join(f'{x:.3f}' for x in before)} -> {' '.join(f'{x:.3f}' for x in after)} m3/m3", flush=True)


def keep(ctx, raw) -> None:
    """The suite's copy, taken while raw_sfc is there (init-native-sfc). A soil-start row the user names (NAMGPU_SOIL_START) is
    taken as it gives it."""
    ctx.tables.pop(TABLE, None)
    if raw.get(RAW) is None:
        return
    from namgpu.init import soil_start
    if soil_start.mode() != "source":
        return
    import cupy as cp
    ctx.tables[TABLE] = cp.asnumpy(raw[RAW])


def show(ctx, xp) -> None:
    """The state's own four layers with the suite's water, from the first history frame on: a nest that starts from that frame
    reads it as the water of the land model the frame names."""
    if ctx.tables.get(TABLE) is None:
        return
    f, given = ctx.st.fields, xp.asarray(ctx.tables[TABLE], xp.float32)
    land = ((f["SM"] < 0.5) & (f["SICE"] < 0.5))[None]
    share = xp.where(f["SMC"] > 0, f["SH2O"] / xp.maximum(f["SMC"], xp.float32(1e-6)), xp.float32(1.0))
    f["SMC"][...] = xp.where(land, given, f["SMC"])
    f["SH2O"][...] = xp.where(land, given * share, f["SH2O"])


def lay(water4, liquid4, notland, given):
    """The suite's four layers with `given` (4, cells) on land; the liquid keeps its share of the total."""
    share = np.divide(liquid4, water4, out=np.ones_like(water4), where=water4 > 0)
    out = np.where(notland[None], water4, given).astype(np.float32)
    return out, np.where(notland[None], liquid4, out * share).astype(np.float32)
