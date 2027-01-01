# WOOF-NAM

WOOF-NAM is a GPU port of NOAA/NCEP's North American Mesoscale model (NAM, nam.v4.2.11): the NMMB
(Nonhydrostatic Multiscale Model on the B grid) dynamics and the NAM's operational physics, running
on one NVIDIA card or on several cards of one machine. NCEP retired the NAM on 2026-11-03 12Z; this
package keeps the model running.

Distribution name `recast-woof-nam` (on PyPI: `pip install recast-woof-nam`), import name `namgpu`, command `woof-nam`, version 0.3.6.

## What it looks like

The 2025-03-14 12Z case, run from a fresh clone with `woof-nam run --source native --hours 24` (the NAM
analysis start, the digital filter, every physics scheme on). The sheets come from `woof-nam side-by-side`:
MRMS observed reflectivity, WOOF-NAM and the archived operational NAM 12 km forecast of the same cycle, on
the same map frame and colour scales.

![Composite reflectivity at +24 h: MRMS, WOOF-NAM, archived NAM](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/evidence/f024_refc_mrms_woofnam_nam.png)

*Composite reflectivity, +24 h, valid 12Z 15 Mar 2025. MRMS | WOOF-NAM | NAM. Like the NAM, WOOF-NAM wraps
the comma head over the upper Midwest and puts the trailing line west of the observed one; neither model
has MRMS's second band across Mississippi and Alabama.*

![Composite reflectivity at +12 h: MRMS, WOOF-NAM, archived NAM](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/evidence/f012_refc_mrms_woofnam_nam.png)

*Composite reflectivity, +12 h, valid 00Z 15 Mar 2025. WOOF-NAM and the NAM put the same curved line with a
40+ dBZ core over Iowa and Missouri; MRMS has it farther west, over Nebraska and Kansas.*

![Total precipitation at +24 h: WOOF-NAM, archived NAM](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/evidence/f024_precip_total_woofnam_nam.png)

*Precipitation since the start, +24 h. WOOF-NAM | NAM: the same Pacific coast, upper Midwest and Ohio
Valley maxima.*

![2 m temperature at +24 h: WOOF-NAM, archived NAM](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/evidence/f024_t2_woofnam_nam.png)

*2 m temperature, +24 h. WOOF-NAM | NAM.*

![2 m dewpoint at +24 h, WOOF-NAM](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/evidence/f024_d2m_woofnam.png)

*2 m dewpoint, +24 h, one of the maps every `woof-nam run` draws.*

The +12 h sheets and the other maps are in [docs/evidence/](https://github.com/recastsystems/woof-nam/tree/v0.3.6/docs/evidence/).

## What you need

- **Linux** (x86_64) with Python 3.12 or newer.
- **An NVIDIA card of 16 GB or more for the 12 km grid from GFS** (`woof-nam run --check --source gfs --hours 84 --products`
  prints the memory and the time before anything is fetched). With about 22 GB of the card free or more the run has its
  ordinary form: 21.4 to 22.8 GiB by the door's estimate; on a 32 GB card of compute capability 12.0 its process
  held up to 24,348 MiB over a 6 h run, 26,039 MiB together with the program that writes its GRIB2 files. With less room
  it takes the small form, `compact` in `--check` and in the receipt ("Speed and memory", "The 12 km forecast on a 16 GB card"). A
  3 km nest of 333 x 333 points needs 5.8 GB. On a card with less than 64 GB the run takes the 32 GB fit by itself: arrays that live inside one step are handed
  back after their last user, the radiation working set is dropped between calls and the radiation runs in
  8-row chunks. Every physics scheme stays on. The run log and `forecast-receipt.json` name the memory path
  that ran (`memory path: fit` or `full`); `NAMGPU_MEMORY_PATH=fit` or `full` picks one on any card, and the full path takes up to 85 GB of a 96 GB card.
  Fetching data, the static fields, maps and the side-by-side panels need no big card (the static-field
  build uses an NVIDIA card for a few seconds).
- **Or two or more 32 GB cards of one machine** (`woof-nam run --cards N`, see "Running on more than one
  card"): the 12 km grid ran on 2, 4 and 8 cards of 32 GB. Runs from the same start state give the same bits (the
  compared runs are listed there). On 2 cards each one peaks at about 13 GB.
- **An NVIDIA driver for CUDA 13.** No system CUDA toolkit is needed: pip installs the CUDA runtime
  and the compiler headers (`cupy-cuda13x[ctk]`). The kernels are compiled on the card at first use
  (NVRTC) and cached.
- **Disk:** 3.4 GB of inputs for a 24 h case (about 7 GB for 48 h), 2 GB for the terrain set (about 26 GiB with the land data a nest reads),
  and room for the hourly history. The 24 h example case was fetched in 2 to 2.7 minutes (two fetches).
- **Internet access** to NOAA's open-data buckets on AWS (NAM, GFS and MRMS). No account is needed.

## Install

```
python3 -m venv woof-nam-venv && source woof-nam-venv/bin/activate
pip install recast-woof-nam          # or from GitHub: pip install "recast-woof-nam @ git+https://github.com/recastsystems/woof-nam.git"
woof-nam fetch-geog                  # terrain and land data into ~/WPS_GEOG: 2.4 GiB download, about 26 GiB on disk
woof-nam doctor                      # the card, CuPy/NVRTC, terrain and land data, writers, and what the card can run
```

pip installs `recast-woof-nam` with everything a run reads inside the package: the NAM parm files, the
NOAA radiation, CO2 and ozone fix files, the Noah tables and the CUDA kernels. It also installs
`cupy-cuda13x[ctk]`, numpy, scipy, netCDF4, Pillow, `nvidia-nccl-cu13` (NCCL, for `--cards N`) and `gpuwm` (3.1.5
or newer, below 3.2), which supplies the Rust GRIB2 decoder, the NetCDF writer, the map renderer `rw_wrfbatch`, the
schemes the physics options run and the adjoint's tape and checks (`gpuwm.ad`).
Every run reads the 30-arc-second terrain (gravity-wave drag). `woof-nam nest`, `woof-nam suite` and every grid but
the 12 km parent also build their static fields from six land sets: land use, soil texture, green fraction, albedo,
maximum snow albedo and deep-soil temperature. `woof-nam fetch-geog` stages all seven with gpuwm's pinned
`fetch-geog`; `woof-nam fetch-geog --terrain-only` stages the terrain alone (174 MiB download, 1.8 GiB on disk), which
is all the 12 km `woof-nam run` reads. The datasets are looked for under `NAMGPU_GEOG`, `WPS_GEOG`, `~/WPS_GEOG` and
the folder a plain `gpuwm fetch-geog` stages into, so a gpuwm install that has its geography needs no second copy.
A door that would read a dataset that is not on disk stops before it downloads anything and names every missing
dataset with the command that fetches them; `woof-nam doctor` lists them the same way.

**The CUDA wheels.** A plain `pip install recast-woof-nam` brings the newest CUDA 13 wheels (on 6 Dec 2026:
`cuda-toolkit` 13.5.0, NVRTC 13.5.37). `pip install "recast-woof-nam[torch]"` moves them down to the ones PyTorch
pins (PyTorch 2.15: `cuda-toolkit` 13.2.2, NVRTC 13.2.86) and pip does not say so. The kernels are compiled by that
NVRTC, and the identity runs in "Speed and memory" were measured under NVRTC 13.4.92 and 13.5.37 only;
`woof-nam doctor` names the NVRTC in use and says when it is not one of those.

**gpuwm-hex is optional.** The base install runs the NAM default physics, every grid and nest, `woof-nam suite`,
the GRIB2 products, maps and scores, and every physics option but two: TEMPO microphysics and MYNN v6.1. Those two,
and the suites that use TEMPO (`hrrrv5`, `hrrr_next`, `rapv5`, `woof-nam-next-12km`, `woof-nam-next-7p6km`), need gpuwm-hex
0.5.0 or newer: `pip install "recast-woof-nam[modern]"`. Without it, a run that asks for one stops before it starts,
with one line that says so. `woof-nam doctor` shows whether gpuwm-hex is installed.

Everything runs through one command, `woof-nam`; `woof-nam --help` lists the steps and every step has
its own `--help`. Run them from one working folder: `cases/`, `static/` and `runs/` are made there
(set `NAMGPU_ROOT` to use another folder).

## Quick start

```
mkdir nam-work && cd nam-work
woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z     # 3.4 GB, 2-3 min
woof-nam run --case 2025-03-14_12z --source native --hours 24 --out runs/2025-03-14_12z
woof-nam side-by-side mrms     --raw cases/2025-03-14_12z/raw/mrms --panels panels --hours 2025031512
woof-nam side-by-side archive  --raw cases/2025-03-14_12z/raw/nam --cycle 2025031412 --panels panels --hours 2025031512
woof-nam side-by-side woof-nam --history runs/2025-03-14_12z/wrfout_d01_* --panels panels --hours 2025031512
woof-nam side-by-side sheets   --panels panels --out sheets --hours 2025031512
```

The forecast (`woof-nam run`) needs the card above; every other line runs without it. With two or more cards
in the machine, add `--cards N` to the run (see "Running on more than one card") and check it against a
one-card run with `woof-nam compare runs/<one card> runs/<N cards>`.

## Start sources

`--source` on `woof-nam fetch` and `woof-nam run` picks the analysis the forecast starts from. Every source
goes through the same init (interpolation onto the NAM grid and its 60 levels on the GPU); only the table row
that says where the files are and which fields to read differs.

| `--source` | analysis | start times | ready after the start time | boundaries (every 3 h) | licence | for |
|---|---|---|---|---|---|---|
| `native` | archived NAM native analysis | cycles before 2026-11-03 12Z | archive only | GFS cycle 6 h older | US Government | the NAM's own start |
| `gfs` | GFS 0.25 degree (0.5 degree analyses before 2015-01-15) | from 2004-03-01 00Z (NOAA's AWS copy from 2021-01-01 00Z, older dates from the archives `woof-nam sources` reads) | about 3.5 h | GFS cycle 6 h older | US Government | real time and recent dates |
| `ifs-0p25` | ECMWF open data IFS HRES 0.25 degree | from 2025-03-14 12Z | about 7.5 h (00/12Z), 6.4 h (06/18Z) | same IFS cycle | CC BY 4.0 | real time and recent dates |
| `ifs` | ECMWF open data IFS HRES 0.1 degree | from 2026-10-20 12Z | about 9.6 h (00/12Z), 8.5 h (06/18Z) | same IFS cycle | CC BY 4.0 | real time and recent dates |
| `era5` | ECMWF ERA5 reanalysis 0.25 degree, hourly | 00, 06, 12 or 18Z from 1940-01-01 00Z | about 6 days | ERA5 analyses | CC BY 4.0 (Copernicus) | hindcasts and case studies |
| `rap` | NOAA RAP analysis, 13 km North America (radar-cycled) | from 2021-02-22 12Z | real time and archive | GFS cycle 6 h older; GFS outside RAP's grid and above 50 hPa | US Government | a radar-cycled start with its own clouds |
| `hrrr` | NOAA HRRR analysis, 3 km CONUS (radar-cycled) | from 2014-07-30 18Z | real time and archive | GFS cycle 6 h older; GFS outside CONUS and above 50 hPa | US Government | CONUS starts; soil: HRRR temperature, GFS moisture by default; with `hrrrv5`, `rapv5` and `hrrr_next` HRRR's own nine levels |
| `rrfs` | NOAA RRFS v1 analysis, 3 km | from 2026-08-12 00Z | real time and archive | as `hrrr` | US Government | as `hrrr` |
| `aifs` | ECMWF AIFS Single forecast (start: the IFS open-data analysis) | from 2025-03-14 12Z | real time and archive | AIFS forecast, every 6 h | CC BY 4.0 | AI-forecast boundaries |
| `aigfs` | NOAA AIGFS forecast (start: the GFS analysis) | from 2025-12-01 00Z | real time and archive | AIGFS forecast, every 6 h | US Government | AI-forecast boundaries |
| `gefs` | NOAA GEFS v12 member, 0.5 degree (`--member c00`, `p01`-`p30`) | from 2020-09-23 12Z | real time and archive | the same member, every 3 h | US Government | ensembles (`woof-nam ensemble`, the `sref16` domain) |

ERA5 is read without an account from Google's public ARCO-ERA5 copy, through gpuwm's own ERA5 reader.
The store publishes its last day itself, and `woof-nam fetch` refuses a run that ends past it and names
that day. On 2026-11-04 the last day was 2026-10-29: recent days are the preliminary ERA5T, and the final
ERA5 runs about four months behind. The few days ERA5 does not cover yet are what `gfs` and `ifs` are for. ERA5
has no forecast leads: the start and every boundary time are analyses, so the boundaries are as good as
the reanalysis at every hour of the run. A 24 h case fetches 9 hours, about 11.5 GB (1.3 GB per hour for
the NAM 12 km grid's latitude band, every longitude), in about 1.5 min on a fast link. The fields read and how
they are mapped to the NAM's: `namgpu/init/source_records.py` (`ERA5`).

## Get the input data

Every input comes from NOAA's open data on AWS. `woof-nam fetch` writes it to `<case-dir>/raw/` and
skips files that are already there. Name the case folder `YYYY-MM-DD_HHz`: `woof-nam run` reads the
start time from it.

**Archived NAM start (cycles before 2026-11-03 12Z).** This fetches the NAM native analysis
(`bgrd3d00`: the initial state and the static surface fields), the archived NAM forecast of the same
cycle for comparison, the GFS boundaries and MRMS reflectivity:

```
woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z
```

**GFS start (any cycle, including after the NAM's retirement).** This fetches GFS and MRMS only.
For a cycle with no NAM files on NOAA's bucket, the fetch does this by itself and says so.

```
woof-nam fetch --cycle 2026110412 --hours 24 --case-dir cases/2026-11-04_12z --gfs-only
```

A GFS start still needs the NAM grid's static surface fields (land mask, soil and vegetation type,
terrain) once. Build them from any archived NAM analysis, for example the example case's file:

```
woof-nam static cases/2025-03-14_12z/raw/nam/bgrd3d00.grib2
```

This writes `static/nam12_static.npz` (1.4 MB, a few seconds). Every later GFS start reuses it.

**A start from a GFS forecast hour, or at a chosen time.** A run need not start from an analysis. `--lead H`
starts it from forecast hour H of the `--cycle` GFS run: the run starts at cycle + H, its start state is that GFS
forecast, and its boundaries are the same GFS run's later hours, every 3 h. The case folder is named for the
start time.

```
woof-nam fetch --cycle 2026111212 --lead 201 --hours 24 --case-dir cases/2026-11-20_21z --gfs-only
woof-nam run --case 2026-11-20_21z --source gfs --hours 24 --out runs/2026-11-20_21z
```

`--at TIME` picks the GFS run itself. It takes the analysis when TIME is 00, 06, 12 or 18Z and that analysis is
posted; otherwise it takes the newest posted GFS run that reaches TIME, and prints which run and hour it chose:

```
woof-nam fetch --at 2026012315 --hours 24 --gfs-only      # prints: GFS forecast hour 3 of the 2026-01-23 12Z run
woof-nam run --case 2026-01-23_15z --source gfs --hours 24 --out runs/2026-01-23_15z
```

The fetch writes its choice to `<case>/raw/START.json`, and `woof-nam run` reads it, so the run cannot disagree
with the fetch (`woof-nam run --lead H` says it again and must match). `woof-nam nest --start TIME --lead H` and
`woof-nam suite --cycle CYCLE --lead H` take the same option; a nest under a WOOF-NAM parent follows its parent.
For `woof-nam nest`, `--start` is the start time and the run it is read from is H hours earlier. A 3 km box from hour
90 of the 2026-11-13 06Z GFS run (valid 2026-11-17 00Z), written every 15 minutes:

```
woof-nam nest --center 30N,90W --size-km 300 --res-km 3 --source gfs --start 2026111700 --lead 90 --hours 1 \
    --write 15m --products hiresf --no-sheets --out runs/box-h90
```

With a live parent (`--concurrent`) the parent and the nest both start from that forecast hour, and the parent's
edges are the same run's later hours (the command above with `--concurrent --parent-size-km 1200`).

What exists, and what does not:
- GFS posts every hour to 120 h and every 3 hours from 123 to 384 h. **Hour 200 does not exist**, and it is not
  refused: the run starts at 198, the nearest posted hour before it, runs 2 h longer, and its first output is at
  hour 200. One line says so. Likewise hour 100 for 24 h starts at 99 (its boundaries cross hour 120, where GFS goes
  3-hourly), and a window past hour 384 is cut there, with the line saying by how much.
- A start from a forecast hour is the NAM downscaling a GFS forecast. Soil temperature and moisture, snow, sea ice
  and the sea-surface temperature are the GFS's own forecast of them at that hour, not an analysis. The receipt
  (`source_cycle`, `source_lead_h`, `start_is`) and the start log say which GFS run and hour, and every map's title or
  subtitle names the hour.
- Not available: forecast-hour starts of GFS runs before 2015-01-15 (only analyses are archived; from then
  to 2020 the archive holds every 3 hours to 240 h); `--start spinup` with a forecast-hour start (the spin-up
  reads an analysis six hours earlier); a storm-following nest (`--follow`) from a forecast hour.

**Any source, any start, any output times.** `--at TIME` and `--cycle C --lead H` work on every `--source`, with the
same rule: the wanted time when the source has it, else the nearest posted time before it, and the model runs that
much longer. GFS and GEFS start from their forecast hours (GEFS posts every 3 h to 240 h, then every 6 h; a window
past 240 h takes its edges every 6 h). The others start from their newest analysis at or before the time: the NAM's
own analysis and IFS, AIFS and AIGFS every 6 h; ERA5, RAP, HRRR and RRFS every hour. RAP, HRRR and RRFS take GFS
outside their grid and on the edges; at a time that is not a GFS cycle that is the GFS forecast hour valid then.
A time may have minutes (`--at 202611201530`).

```
woof-nam fetch --source gfs --cycle 2026111212 --lead 200 --hours 6
  start 2026-11-20 18Z from GFS forecast hour 198 of the 2026-11-12 12Z run (a forecast, not an analysis);
  hour 200 is not posted: 2 h earlier, the model runs 2 h longer, first output 2026-11-20 20Z; 8 h; edges every 3 h
woof-nam fetch --source native --at 2025031414 --hours 6       # the 12Z analysis, first output 14Z, in cases/2025-03-14_12z-at-2025031414
woof-nam fetch --source gefs --member p07 --cycle 2026111206 --lead 246 --hours 48     # edges every 6 h
woof-nam fetch --source hrrr --at 2026111215 --hours 18        # HRRR 15Z, GFS 12Z hour 3 around it
woof-nam sources                                               # every source, its archive and posted hours
```

`woof-nam run --hours N` counts N from the time asked; the model runs the plan's offset longer. **Which times are
written** is `--write SPEC`: an interval (`1h`, `30m`, `15m`, `3h`), hours after the time asked (`0,1.5,3,6`), or
pieces (`0-6/15m,6-24/1h`). Default `1h`, the files every run wrote before. `--maps-at` and `--grib-at` take the same
form when maps or GRIB2 should be fewer. Any time that is a multiple of 5 minutes is exact on every grid; another
time takes the nearest model step. GRIB2 is written on whole forecast hours (a half hour is history and maps only,
and the run says so). The run adds the few history times its products read (the rain bucket starts of each GRIB2
time, the frames 1 h and 6 h before each map time, the hours a nest reads from its parent), writes them with the
rain fields only, and never draws or exports them. `<out>/OUTPUTS.json` lists every file and what it is for. The
forecast is the same whatever is written: the convection driver keeps reading `minutes_history`, which stays 60.

```
woof-nam run --case 2026-11-20_18z --source gfs --hours 6 --out runs/a --write 0,1.5,3,6 --grib-at 0,3,6 --products
woof-nam nest --center 35.2,-97.4 --size-km 600 --res-km 3 --source gfs --at 2026111921 --hours 12 --write 15m --out runs/n1
woof-nam suite --cycle 2026111212 --lead 198 --write 3h --nest-write 15m --out runs/s1
```

**IFS start (ECMWF open data, CC BY 4.0).** `--source ifs-0p25` (0.25 degree, cycles from 2025-03-14 12Z)
or `--source ifs` (0.1 degree, cycles from 2026-10-20 12Z) fetches the IFS start, its 3-hourly
boundaries from the same IFS cycle and MRMS. IFS open data has no sea-ice cover, so that one field
comes from the same cycle's GFS. An IFS start uses the same static fields as a GFS start.

```
woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z --source ifs-0p25
woof-nam run --case 2025-03-14_12z --source ifs-0p25 --hours 24 --out runs/2025-03-14_12z-ifs
```

**ERA5 start (hindcasts, CC BY 4.0).** `--source era5` fetches the ERA5 analysis at the start and every 3 h
after it, and MRMS where it exists (MRMS on NOAA's bucket starts in October 2020; older dates have no
reflectivity to compare with). ERA5 carries its own sea ice, snow, soil and sea-surface temperature, so
nothing comes from another model. An ERA5 start uses the same static fields as a GFS start.

```
woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z --source era5
woof-nam run --case 2025-03-14_12z --source era5 --hours 24 --out runs/2025-03-14_12z-era5
```

## Run one forecast

```
woof-nam run --case 2025-03-14_12z --source native --hours 24 --out runs/2025-03-14_12z
```

`--case` is the case folder from `woof-nam fetch` (a bare name is looked up under `cases/`).
`--source gfs` starts from GFS instead, `--source ifs-0p25` or `--source ifs` from the IFS, `--source era5`
from ERA5. The run writes:
- hourly history `wrfout_d01_<valid time>` (wrfout-shaped NetCDF);
- maps in `<out>/maps/<product>/` (composite reflectivity, 2 m temperature and dewpoint, 10 m and
  850 hPa wind, MSLP, 1 h precipitation);
- `forecast-receipt.json` (init time, ms per step, per-stage timing, end-of-run finite check).

`woof-nam init` builds and writes the initial state only (0 h history and maps), without a forecast.

## Restarts

`--restart-every 1h` writes the whole forecast state every hour. `--resume` continues from the newest set to
the run's original end, and a resumed run writes the same history files, byte for byte, as a run that was
never stopped.

```
woof-nam run --case 2025-03-14_12z --source native --hours 84 --out runs/x --restart-every 1h
# the machine goes away at 30 h; on this or another machine with woof-nam and the same case:
woof-nam run --resume runs/x/restart        # case, source, end hour and output folder come from the set
```

- **What a set holds.** A set is everything the step reads, taken right after that hour's history file:
  - every prognostic and physics field: soil, snow, the precipitation and max-field accumulators, the radiation state;
  - the digital-filter state;
  - the boundary arrays and the position in the boundary files;
  - the tables built at init;
  - the step and radiation counters and the clock.

  It is `<out>/restart/wrfrst_d01_<valid time>/`, 15-16 GiB for the 12 km grid on either memory path: on a card of
  64 GiB or more (the full path) a set leaves out the step scratch that path keeps between steps, as the 32 GB fit path
  has already released it. `<out>/restart/LATEST` names
  the newest complete set, and `forecast-receipt.json` gives its path as `restart_latest`. The run's boundary
  files are copied once into `<out>/restart/boco`, so a set also resumes on a machine whose case folder is
  somewhere else.
- **Safe to kill at any moment.** A set is written under a temporary name and renamed when it is complete, so a run
  killed mid-write keeps the previous set. `--restart-keep N` keeps the newest N sets (default 1).
- **On another card.** A resumed run chooses its radiation row windows and batches for the card in hand, as a fresh
  start does (from 0.3.2; before, a set resumed with other rows than it was written with stopped). A set written with
  the fast kernels and the step graphs on resumes in the proof mode (`NAMGPU_FAST_KERNELS=0`, no graphs) too.
  `woof-nam nest --resume` writes its sets under `--restart-dir`, else under its own `<out>/run/restart` (from 0.3.2;
  before, a resume without `--restart-every` wrote into the first run's restart folder).
- **The physics go on.** A set records the physics the run was started with (`--physics-suite`, `--gwd`, `--pbl`,
  `--topo-wind`, `NAMGPU_CONFIG_SET` and the other scheme switches), and a resumed run takes it, so none of these words has
  to be given again. With `hrrrv5`, `rapv5` and `hrrr_next` the set also holds what these physics keep between calls: soil, snow,
  turbulence, radiation rates, aerosols and numbers (from 0.3.5). A set of 0.3.4 or older does not hold them; a run resumed
  from it starts them anew and says so.
- **Cost.**
  - Each set is one copy of the state from the card into pinned host memory, queued in step order. The step loop
    does not wait for it: 0.01-0.02 s of host time per set.
  - The files are written by a background thread while the forecast steps on: 34-130 s per set on a busy disk.
  - The first set of a run also allocates the 15 GiB pinned buffer: 6-10 s, once.
  - Host memory: one pinned buffer the size of the state. With `hrrrv5` and `rapv5` a set is about 15 KB a column larger
    (391 MB instead of 236 MB for 10,545 columns; about 12 GB more on the whole 12 km NAM domain).
- **Proof.** 2025-03-14 12Z native start, 6 h, one 32 GB card, both runs from one saved initial state:
  - a straight run, and a run killed with SIGKILL right after its 3 h set, then resumed from that set;
  - all 7 hourly history files (0-6 h) of the two runs are byte-identical (`cmp`, and `woof-nam compare`: 0 values differ);
  - the resumed process loaded the set in 5.8 s.
  - The same on the full memory path (a 96 GB card, 2023-03-31 12Z GFS start, both runs from one saved
    initial state): a 2 h run with `--restart-every 1h`, resumed to 3 h, wrote f00-f03 byte-identical to a straight
    3 h run (85 variables, 0 values differ). Each set was 16.2 GiB, written in 2-4 s; the resume loaded it in 8-9 s.
- **Scope.** One card. With `--cards N` the restart options stop with a message: each card would have to write its
  own rows and resume on the same N cards, and that path is not written yet.

A run that has to start from the same bits as another one saves the initial state with `--keep-init` (on one
card, after the init, into `<out>/init`). The second run then starts with `--init-from <out>/init`. That only
saves the init time: two runs of the same case on the same card are bit for bit the same with a fresh init too
(12 km, GFS start, digital filter, all physics, 6 h: every history hour, 0 of 6,295,450,910 values differ).

## Spin-up start

A cold start from the GFS analysis has no cloud, rain or snow and no model-made boundary layer at hour 0. The
operational NAM started each cycle 6 h earlier and caught up to it, so its hour 0 carried them. `--start spinup`
does the same with public data:

```
woof-nam run --case 2024-08-25_18z --source gfs --hours 84 --out runs/x --start spinup                 # IAU
woof-nam run --case 2024-08-25_18z --source gfs --hours 84 --out runs/x --start spinup --spinup-update nudge
```

- **What it does.**
  1. Starts from the GFS analysis 6 h before the cycle (`--spinup-hours`, a multiple of 6).
  2. Runs the model 6 h with physics on, using the boundaries of the same GFS cycle the forecast uses, so the
     boundary has no seam at the cycle.
  3. Brings PD, T, Q, U and V to the cycle's GFS analysis. The hydrometeors, W, TKE, soil and surface keep what
     the 6 h made.
     - `iau` (the default): the increment, analysis minus model at the cycle, goes in over a 6 h window centred
       on the cycle. The run rewinds to the window's start once, through a restart set (it re-executes as
       `woof-nam run --resume`).
     - `nudge`: the state is relaxed toward the analysis over the last hour before the cycle, with a 1 h
       relaxation time.
  4. Forecasts from the cycle. Hour 0 is the cycle; accumulators start at zero.
- **Inputs.** It needs three more GFS files: the analysis 6 h earlier and the 0 and 3 h leads of that cycle.
  `woof-nam fetch --spinup-hours 6` fetches them, and `run` fetches them itself when they are missing.
- **Cost** (the 12 km parent (North America), one 96 GB card, 2024-08-25 18Z):
  - `iau` adds about 5.4 min to a cycle, `nudge` about 3.0 min.
  - Hour 0 held cloud water up to 2.4 g/kg, snow up to 9.7 g/kg and composite reflectivity to 51 dBZ, with 4.6 % of
    the grid over 20 dBZ. A cold start has none of these.
- **Scope.**
  - One card.
  - Sources gfs, ifs, ifs-0p25 and era5. The native row is one analysis file per case, and a parent run starts at
    its own hour 0.
  - The default `--start cold` path is unchanged: from one saved initial state, the 3 h histories of the engine
    before and after this change are bit for bit the same.

## Make maps

Every map is drawn by gpuwm's Rust renderer `rw_wrfbatch`. Each map is titled "WOOF-NAM 12 km" with
the init time, lead and field, plus the valid time. A forecast draws its own maps when it ends. To
redraw them from history files:

```
woof-nam maps runs/2025-03-14_12z/wrfout_d01_* --out runs/2025-03-14_12z/maps
```

To compare sources side by side (MRMS | WOOF-NAM | archived NAM, with the same colour scales, map frame
and image size), draw the panels for each source, then compose the sheets, as in the Quick start.
`--hours` takes valid times (`YYYYmmddHH`, one or more). A sheet needs every source's panel for its
hour; the MRMS and archived NAM panels can be drawn before any forecast has run.

Every `woof-nam` step is also a module (`python -m namgpu.init.init_fetch_case`, `namgpu.init.gfs_start`,
`namgpu.run_forecast`, `namgpu.run_init_case`, `namgpu.io.maps`, `namgpu.io.io_referee_panels`,
`namgpu.io.io_referee_sheets`, `namgpu.io.hist_compare`, `namgpu.licence_check`), with the same options.

## GRIB2 products (awphys shape)

`woof-nam products` writes one GRIB2 file per forecast hour in the shape of NOAA's NAM 12 km CONUS product
`nam.tHHz.awphysFF.tm00.grib2`, so code that reads NOAA's NAM files reads ours with two changes: the file name
starts with `woof-nam.`, and the generating process number is 254 where NOAA's is 84.

```
woof-nam products --run runs/2025-03-14_12z                   # every history hour of the run
woof-nam products --run runs/2025-03-14_12z --hours 0-6
woof-nam run --case 2025-03-14_12z --hours 84 --out runs/x --products   # write each hour while the forecast runs
woof-nam products --compare cases/2025-03-14_12z/raw/nam/awphys06.grib2 \
    runs/2025-03-14_12z/products/woof-nam.t12z.awphys06.tm00.grib2     # grid and inventory against NOAA's file
```

- **Files.** `<run>/products/woof-nam.tHHz.awphysFF.tm00.grib2` (HH = start hour, FF = forecast hour), a `.idx`
  beside each (exactly what `wgrib2 -s` prints, like NOAA's index files), and `index.json` for the run (file, bytes,
  records, valid time, and every record left out with its reason).
- **Grid.** NCEP grid 218: Lambert conformal, 614 x 428 points, 12.19 km, true latitude 25 N, orientation 265 E,
  NCEP's sphere. The grid section is byte-identical to NOAA's.
- **Records.** NOAA's discipline, category and parameter numbers, fixed surfaces, time ranges and record order, from
  the record table `namgpu/products/awphys.tsv` (one row per record of NOAA's file). The full 50-1000 hPa isobaric
  set every 25 hPa is in, with VVEL, DZDT, ABSV and TKE. Accumulations use NOAA's 12 h and 3 h buckets.
- **Packing.** GRIB2 complex packing, as in NOAA's files, with NOAA's own decimal and binary scale for each record.
  Values carry NOAA's precision.
- **How.** The history fields are regridded from the NMMB rotated lat-lon grid to grid 218 (bilinear; soil and
  vegetation classes and masks nearest), winds turned grid-relative as NCEP writes them, and handed to gpuwm's Rust
  GRIB2 exporter `rw_rrfs_upp`, which computes the derived fields and encodes on every core. Its column work
  runs on the GPU (`--post-device gpu`, the default). If a shared card runs out of memory, the hour waits for room
  and is rerun on the GPU instead of lost, and `index.json` lists the rerun. Every `--post-device` choice needs a
  CUDA device, `cpu` included: the writer computes the derived records of NOAA's files on a card only. With no
  device visible, `woof-nam products` stops before the first hour and says so in one line.
- **With the run.** `woof-nam run --products` returns once `<out>/products/DONE` is written, so a batch job that
  ends with the command keeps every hour. If the follower fails, the run exits non-zero with one line naming the
  hour; if it writes nothing new for `--products-stall-s` (900 s), the run stops it and exits non-zero.
  `--no-products-wait` returns at once, for a caller that waits on `DONE` itself. `woof-nam nest --products` waits
  the same way.
- **The exporter.** The GRIB2 writer is `rw_rrfs_upp` (gpuwm's Rust field-set writer with the profiles of NOAA's awphys and nest files),
  an 18 MB Linux x86-64 binary attached to the woof-nam GitHub release (manylinux_2_28: RHEL 8, Debian 10,
  Ubuntu 20.04 and later). The first
  `woof-nam products` (or `woof-nam run --products`) downloads it into `~/.woof-nam/bridges/` and checks its size
  and SHA-256 against the pins in the package before installing it. `woof-nam fetch-bridges` does the same ahead of
  time, and `woof-nam fetch-bridges --from FILE` installs a copy you already have (same pins). Set
  `WOOF_NAM_BRIDGE_URL` to fetch from a mirror, or `WOOF_NAM_RW_RRFS_UPP` to run your own build.
- **Speed.** Measured with 0.2.1 on one 32 GB card and 12 cores of a 24-core host that was busy with other work
  (2024-11-05 12Z from the NAM's analysis, maps and columns on): about 28 s of model per forecast hour; each
  GRIB2 hour took 27-66 s to frame and 12-26 s to write, two hours in flight. In a 12 h run f06 was in place
  6 min 15 s after the start and f12 after 10 min 40 s, 3 min 40 s after the forecast's last step.

**How many records.** A 0.2.1 file holds 451 records at f06 (443 at f00, 449 at f03), of NOAA's 454; the 3 left out
are named under "Not in the files" below. The four precipitation types are new in 0.2.0 and the accumulated snowfall
(WEASD) in 0.2.1, so a 0.2.0 file holds 450 at f06 and files from earlier versions at most 446. The first check
below was made with an earlier version and counts fewer.

**First check against NOAA (an earlier version).** 2025-03-14 12Z, a 6 h native start, f00-f06, each file against
NOAA's archived `nam.t12z.awphysFF.tm00.grib2` of the same hour:

| hour | records | match NOAA's inventory line and order | MB (NOAA's file) |
|---|---|---|---|
| f00 | 438 | 438 of 438 | 60.4 (54.9) |
| f01 | 442 | 442 of 444 | 63.0 (57.7) |
| f02 | 442 | 442 of 444 | 63.7 (57.9) |
| f03 | 442 | 442 of 444 | 64.5 (58.7) |
| f04 | 442 | 442 of 444 | 64.9 (58.8) |
| f05 | 442 | 442 of 444 | 65.6 (59.8) |
| f06 | 444 | 444 of 446 | 66.1 (60.4) |

- The grid section is byte-identical at every hour.
- The two records missing at f01-f06 are MAXUW and MAXVW (hourly 10 m maximum wind). The history of this check was
  written before the model wrote its hourly 10 m maximum wind. A run of this version writes it.
- f00 has fewer records because NOAA's analysis file has no hourly maxima, minima or accumulations either.
- Values, our forecast against NAM's on grid 218 at f06 (correlation): surface temperature 0.997, 2 m maximum and
  minimum temperature 0.999, 2 m maximum and minimum RH 0.986 and 0.987, gust 0.925, PBL height 0.952, Haines index
  0.951. `tools/grib2_value_check.py` prints correlation and bias for every record.
- In that history the vertical velocity is the bare W, without the terrain-forced term that W_TOT also carries, so
  VVEL and DZDT have NAM's structures at about 0.7 of its amplitude. A run of this version writes W_TOT, and
  the products use it.

**Checked again for 0.2.0.** 2026-01-23 12Z, GFS start, each file against NOAA's archived file of the same hour: f00
442 of 442, f03 448 of 448 and f06 450 of 450 records present at that hour match NOAA's inventory line and order
(MAXUW and MAXVW are written). `woof-nam inventory` against NOAA's 2026-11-03 06Z f01: 448 of NOAA's 452 records
written, the 3 below and WEASD (written from 0.2.1) not written, none unexplained. At f06, 408 of the 450 records
also carry NOAA's decimal and binary scale factors exactly and 42 differ in one or both (16 TKE, 13 HGT, 4 VVEL, 3
UGRD/VGRD pairs, DPT at 2 m, SNOD, LHTFL; `docs/COMPATIBILITY-TABLE.md` gives each).

**Not in the files.** 3 of NOAA's 454 records: visibility at cloud top, the Blackadar mixing length (NOAA's file holds
zero there) and lightning (LTNG). The four dominant precipitation types (CSNOW, CICEP, CFRZR, CRAIN) are written from
0.2.0, and the accumulated snowfall water (WEASD, NOAA's 12 h window) from 0.2.1, so a 0.2.1 file holds 451 records at
f06 (443 at f00, 449 at f03). A record that is missing is left out of the file, never written as zeros or under another record's
name. `docs/COMPATIBILITY.md` lists what a site changes, and `docs/COMPATIBILITY-TABLE.md` gives every record.

## Nest GRIB2 products (hiresf)

For a nest, `woof-nam products` writes NOAA's NAM nest files instead: one GRIB2 file per forecast hour named like
NOAA's (`woof-nam.tHHz.<nest>.hiresfFF.tm00.grib2` + `.idx`), on that nest's NOAA output grid, with NOAA's record list
and order.

```
woof-nam nest --center 32N,96W --size-km 1000 --res-km 3 --source gfs --start 2026110306 --hours 4 \
    --out runs/tx --products conusnest                         # write each hour while the nest runs
woof-nam products --run runs/tx/run --set conusnest            # or afterwards
woof-nam nest --center 9S,163W --size-km 300 --res-km 3 --source gfs --start 2026111700 --hours 1 \
    --products --no-sheets --out runs/south                    # no set: the NCEP nest this box is, else hiresf
woof-nam products --compare nam.t06z.conusnest.hiresf01.tm00.grib2 \
    runs/tx/run/products/woof-nam.t06z.conusnest.hiresf01.tm00.grib2   # grid and inventory against NOAA's file
```

| set (`--set`) | NOAA file | grid (byte-identical section 3 to NOAA's) |
|---|---|---|
| conusnest | nam.tHHz.conusnest.hiresfFF | Lambert 1799 x 1059, 3000 m (the HRRR grid) |
| alaskanest | nam.tHHz.alaskanest.hiresfFF | polar stereographic 1649 x 1105, 2976 m |
| hawaiinest | nam.tHHz.hawaiinest.hiresfFF | Mercator 321 x 225, 2500 m |
| priconest | nam.tHHz.priconest.hiresfFF | Mercator 544 x 310, 2500 m |
| firewxnest | nam.tHHz.firewxnest.hiresfFF | a Lambert box of NCEP's 1.27 km master grid around the nest (NCEP's rule; NOAA's own boxes for its two production points) |
| hiresf | (any other nest) | a Lambert box around the nest at its own spacing |

- **Which set.** `--set auto` (the default) writes awphys for the 12 km parent (North America), and for a nest the NCEP nest its
  run names (`ncep_nest` in nest-receipt.json, or the nest's name in its domain), else `hiresf`.
- **Records.** The tables `namgpu/products/hiresf-conusnest.tsv` (876 records at f01-f60) and `hiresf.tsv` (871, the
  other four nests), made from NOAA's 2026-11-03 06Z files by `tools/hiresf_tables.py`. f00 is the same list without
  the hour's maxima and minima, with the bucket accumulations and averages as "0-0 day" windows, as NOAA's.
  U/V and USTM/VSTM are two-field messages (`N.1`/`N.2` in the `.idx`), as NOAA's 66 pairs per file.
- **Windows.** NCEP's nest windows: accumulations and averages over the 3 h bucket (0-1, 0-2, 0-3, 3-4, ...), from
  NMMB's own 3 h accumulators; hourly maxima and minima over the last hour. The fire-weather nest empties its
  accumulators every hour, as NCEP's did, so its files carry 0-1, 1-2, 2-3, ... (`hiresf-firewxnest.tsv`).
- **How.** As NCEP did for its nests (nearest-neighbour regrid of the nest's own columns; budget for APCP, WEASD and
  SNOD; winds grid-relative), but before the products are computed, so each record is made from the nest column at that point. Points
  of the grid outside the nest are missing (bitmap). The writer computes only the window of the grid the nest covers,
  so a nest smaller than NOAA's grid costs its own size.
- **Packing.** Complex packing (DRT 5.3) for every nest, at NOAA's per-record scale. NOAA's Hawaii, Puerto Rico and
  fire-weather files use JPEG2000 (DRT 5.40); the records are the same, only the packing template differs.
- **Writer.** The pinned writer writes the nest files too (two-field messages, the off-grid bitmap, polar stereographic
  and Mercator vorticity). With `WOOF_NAM_RW_RRFS_UPP` set to a build of your own, `rw_rrfs_upp --capabilities` has to list
  `pair_next mask_carrier`; a writer without them is refused in one line.

**Checked against NOAA** (3 h nests from GFS 2026-11-03 06Z on all five grids against NOAA's 06Z files of the same
hours): every record we write has NOAA's inventory text and GRIB2 keys and comes in NOAA's order at f00-f03 (CONUS
799 of 876 at f01 and 783 of 860 at f00; the other nests 794 of 871 and 782 of 859; Hawaii's flight levels lack
NOAA's bitmap, below), and the grid section is identical to NOAA's on all five grids. Two things a reader of NOAA's files changes: record numbers count the records in the file,
so after the first record we leave out (CICE on the lowest model level) ours run behind NOAA's (select by inventory
text, as `wgrib2 -match` does); and on the flight levels (305-3658 m above sea level) NOAA marks the points below the
ground missing, where ours carry a value. [docs/nests/COMPATIBILITY.md](https://github.com/recastsystems/woof-nam/blob/v0.3.6/docs/nests/COMPATIBILITY.md) has every record
of every nest.

**Not in the files** (71 records, the same in every hour and cycle, each named in `index.json` with its reason; the four
precipitation types, cloud-top temperature and the LCL pressure are written from 0.2.0):
cloud ice (CICE on 40 levels and the lowest level, TCOLI: the history keeps Ferrier-Aligo's ice whole in SNMR),
lightning, the Noah canopy resistances (CCOND, RSMIN, RCS, RCT, RCQ, RCSOL), moisture
divergence (MDIV), stream function, brightness temperature, the column heating rates, the melting-ice column, cloud-top
visibility, the grid-scale cloud base and top pressures, the supercooled liquid layer heights,
instantaneous 2-5 km updraft helicity, tropopause wind shear, momentum fluxes, clear-sky downward shortwave,
instantaneous ground heat flux and the Blackadar mixing length.

## Output size

For the 12 km grid, per forecast hour:

| output | per hour | f00-f84 (85 hours) |
|---|---|---|
| awphys GRIB2 (`woof-nam products`) | 60-66 MB (f00-f06) | about 5.6 GB |
| history `wrfout_d01_*`, lossless (zlib 1 + shuffle) | about 1.0 GB | about 86 GB |
| history, uncompressed (for scale) | 2.93 GB | - |
| restart set (`--restart-every`) | 15-16 GiB per set | `--restart-keep` sets (default 1) |

- The 84 h GRIB2 figure is 85 files at the f06 size. NOAA's own files run about 10 % smaller (60.4 MB at f06).
- The history is compressed losslessly by default: 2.93 GB -> 1.01 GB an hour (2.9x), and every value reads back
  exact. Any netCDF-4 or HDF5 reader opens it with no plugin.
- `--history-fields` picks the fields of each hourly history file: `products` (default: what the maps, side-by-side
  sheets and `woof-nam products` read), `full`, `state` (the 3-D model state), or a comma list. `--full-every 3h`
  (default) makes every 3rd hour carry every field. The presets change the size little (products 1,003 MB, full
  1,012 MB, state 862 MB an hour), because the awphys records need every 3-D field and those are 98 % of the bytes.
  The way to write less is fewer history hours, or deleting the history once the GRIB2 files are written.

## Scope

- **Domains** (`--domain`, rows of `namgpu/parm/domains.json`): the NAM 12 km parent (North America; `conus12`, rotated lat-lon
  B grid, 954 x 835 x 60, 25 s step, the default); the NAM North America footprint at 7.6 km (`na7p6`, 1506 x 1318 x 60,
  15 s step); 7.6 km CONUS (`conus7p6`); 5 km and 4 km CONUS (`conus5`, `conus4`); a 16 km SREF-shape North America grid
  (`sref16`); 3 km nests anywhere (`woof-nam nest`, below).
- **Dynamics:** NMMB, ported from the NAM source to CUDA kernels.
- **Physics:** by default the NAM's suite as NCEP ran it, all on the GPU:
  - Ferrier-Aligo microphysics;
  - Betts-Miller-Janjic convection;
  - MYJ boundary layer and the Janjic surface layer;
  - Noah land surface;
  - RRTM longwave and shortwave (NCEP's RRTMG, hourly);
  - Janjic gravity-wave drag (GMTED2010 terrain).

  Newer schemes are selectable, one slot at a time or as a whole suite ("Physics suites and options" below). The
  default run is unchanged by them, bit for bit.
- **Start sources:** the archived NAM native analysis (`bgrd3d00`, for cycles before the
  retirement), GFS 0.25 degree for any date from 2021, ECMWF open data IFS (0.25 degree from 2025-03-14 12Z,
  0.1 degree from 2026-10-20 12Z) or the ERA5 reanalysis (from 1940). On the NAM and GFS starts the lateral
  boundaries come from the GFS cycle 6 hours older, as in the operational NAM; on an IFS start they come
  from the same IFS cycle; on an ERA5 start they are ERA5 analyses ("Start sources" above).
- **Not bitwise with the NAM.** The port runs in single precision with fast numerics. It is judged
  by whole wet forecasts beside the archived NAM forecast of the same cycle and MRMS reflectivity.

## Physics suites and options

The NAM suite (`nam`) is the default. Every other scheme is an option, selected one slot at a time (below) or as a whole with `--physics-suite` (rows of `namgpu/parm/physics_suites.json`). `woof-nam run` and `woof-nam nest` both take it; a nest keeps its own grid and step:

| `--physics-suite` | what runs |
|---|---|
| `nam` (default) | the NAM v4.2.11 physics above |
| `hrrrv5` | the RRFS v2 hrrrv5 suite on the NMMB dycore: TEMPO, MYNN-EDMF, MYNN surface layer, RUC, RRTMG, GSL drag, no deep convection. Needs gpuwm-hex (TEMPO). |
| `hrrr_next` (experimental) | HRRR-Next: the schemes of `hrrrv5` in their newer forms with four added stages (wet hail, winter boundary layer, land flux, radiation shading). One card. Needs gpuwm 3.1.5 or newer and gpuwm-hex (TEMPO). "The HRRR-Next suite" below. |
| `rapv5` | NOAA RAP v5 pairing on the NMMB dycore: aerosol-aware Thompson (mp28), Grell-Freitas deep convection, MYNN-EDMF, MYNN surface layer, RUC, RRTMG, GSL drag. (gpuwm pairs Grell-Freitas with Thompson, not with TEMPO, so the convection-on suite uses mp28.) Needs gpuwm-hex: it keeps TEMPO's tracer table and tables. |
| `woof-nam-next-12km` | a preset on the NAM 12 km grid: the NAM's MYJ PBL, surface layer and BMJ convection kept; RUC land (9 levels) from HRRR's soil analysis where HRRR covers the grid and the CDF soil start elsewhere; TEMPO microphysics with melting-layer reflectivity; RTE+RRTMGP radiation; UGWP drag. Needs gpuwm-hex (TEMPO). The first run fetches the soil table of its start month and the HRRR soil classes. |
| `woof-nam-next-7p6km` | the same preset on the NAM North America footprint at 7.6 km (`na7p6`, 1506 x 1318), with New Tiedtke convection (shallow on) in place of BMJ. On a 96 GB card the run takes the fit memory path by itself. Needs gpuwm-hex (TEMPO). |

### The HRRR-Next suite (experimental, off by default)

```
woof-nam nest --center 41.6,-95.0 --size-km 1000 --size-y-km 1200 --source hrrr --start 2024052118 --hours 6 \
              --physics-suite hrrr_next --write 30m --out runs/greenfield
```

`woof-nam run --physics-suite hrrr_next` takes it too, from any start source; in a configfile it is `physics_suite: hrrr_next`.
It runs a convection-allowing physics set in one piece: TEMPO microphysics with wet hail, MYNN-EDMF 6.1.1 and MYNN-SFC 6.1.0
with a winter boundary layer, the RUC land surface with refined surface fluxes, and RRTMG with the shadows of anvils and
terrain. The name and its switches are those of gpuwm's `physics_suite = "hrrr_next"`. It is made for grids of 3 km and finer.

| Part | Scheme | Added stage and its key (on in this suite) |
|---|---|---|
| microphysics | TEMPO | `wet_hail`: wet growth and shedding of hail, S-band reflectivity of the same spectra (`REFL_10CM`, `COMPOSITE`), largest hail diameter (`MAX_HAIL_DIAM`, m) |
| boundary layer | MYNN-EDMF 6.1.1, with aerosol numbers mixed too | `winter_pbl`: heat, moisture and wind mixing under winter inversions |
| surface layer | MYNN-SFC 6.1.0 | |
| land surface | RUC, 9 levels (`ruc_version: ruc_8c9f1a8`) | `land_flux`: surface fluxes that close the energy budget |
| radiation | RRTMG | `rad_shade`: shadows of anvils and of terrain at the surface |

- Each stage can be left off by its key in the configfile or in `NAMGPU_CONFIG_SET` (`NAMGPU_CONFIG_SET=rad_shade=false`), and
  the first three can be put on `hrrrv5`. Further keys: `wet_hail_refl_mode` (`nexrad_realistic` or `legacy`),
  `wet_hail_refl_blend` (1.0 in this suite), `wet_hail_phys_frac` (0.25), `rad_shade_anvil_hops` (1; 0 to 16 cells),
  `rad_shade_terrain` (true), `ruc_version` (`ruc_8c9f1a8`; `wrf_461` is `hrrrv5`'s).
- The physics run every 2 steps (`nphs: 2`), as in the other suites. `NAMGPU_CONFIG_SET=nphs=4` runs them every 4 steps: a
  forecast hour then takes about 0.6 of the time, and it is a different forecast. Over Iowa on 21 May 2024, to +6 h, the two
  score alike beside radar, rain gauges and stations; every 4 steps has fewer strong cells at +6 h (echo above 35 dBZ over 0.38
  of radar's area, 0.42 with every 2).
- Speed and memory: 343 x 400 cells of 3 km and 60 levels from HRRR to +6 h on one 32 GB card of compute capability 12.0, input
  on disk, without maps: 41 s a forecast hour, 4.7 min for the whole run with its start, about two minutes more the
  first time (the kernels are compiled once), 13.4 GiB of the card. A 16 GB card with 14.3 GiB free runs the same grid in tiles:
  112 s a forecast hour, a peak of 12.9 GiB. `hrrrv5` and `rapv5` ask for 14.9 GiB free at this size.
- The whole 12 km grid on one card: from GFS (`woof-nam run --source gfs --physics-suite hrrr_next`) with 22 GiB of the card free, in the
  small form ("The 12 km forecast on a 16 GB card"); the ordinary form asks for 52.7 GiB. On an RTX 5090 with 23.4 GiB free the run
  held at most 19.6 GiB and took 3.1 min a forecast hour. The first physics call takes minutes the first time: the kernels are
  compiled and the aerosol climatology (147 MB) is fetched, once.
- Radiation shading reaches 32 rows, so with it `--cards 2` and more is refused by name; with `rad_shade=false` the suite runs on
  several cards.
- Restarts, moving nests and nests beside a live parent work as with `hrrrv5`.
- It needs gpuwm 3.1.5 or newer. With an older one the run stops before it fetches anything and says so.

### How `hrrrv5`, `rapv5` and `hrrr_next` start and run

These three run gpuwm's schemes on the NAM's grid. What they do by default, and the switch for each:

| | default | switch |
|---|---|---|
| the start's cloud, rain and snow (HRRR, RAP, RRFS or a parent) | kept: the first maps already hold the storms that are there | `start_water: false` |
| soil, from an HRRR, RAP or RRFS start | that model's own nine levels, temperature and moisture | `start_soil_levels: 4`: four layers, with GFS moisture from an HRRR start |
| soil water, from a GFS, GEFS, ECMWF or ERA5 start or a parent run with the NAM's Noah soil | placed on RUC's soils: as wet between wilting point and field capacity as in the source | `start_soil_rescaled: false`: the source's numbers |
| kernels | gpuwm's 32-bit forms | `GPUWM_FAST_DEFAULTS=0`: the ordinary kernels, without the three corrections of radiation below |
| gpuwm's corrections of the land surface, the microphysics and the clouds radiation sees | on, as in gpuwm's own runs | each by its name in gpuwm's docs/regional-fast.md, such as `GPUWM_RUC_GROUND_COVER=0` |

- The first three are configfile keys, or words of `NAMGPU_CONFIG_SET` (`NAMGPU_CONFIG_SET=start_water=false,start_soil_levels=4`). `--soil-from` of `woof-nam run`
  (or `NAMGPU_SOIL_FROM`) picks another soil: `gfs`, or `gfs-moisture` for GFS moisture alone.
- `NAMGPU_AS_RELEASE=0.3.5` takes all of them back together: `hrrrv5` and `rapv5` then give the words of 0.3.5.
- Among the corrections: plants insulate the soil from the skin, dew enters the soil once, melted snow and the water a full canopy sheds
  reach the ground, and radiation takes the ice, the resolved cloud and the start's cloud at their own sizes (`GPUWM_ICE_SIZE`,
  `GPUWM_MYNN_RESOLVED_CLOUD`, `GPUWM_START_SIZES`). Until 0.3.5 `hrrrv5` and `rapv5` ran without them.
- `TSLB`, `SMOIS`, `SH2O` and `CANWAT` in the history are RUC's own soil and canopy water, as means over the four layers of the file.
- Nine soil levels take 0.02 GiB more of the card than four (`hrrrv5`, 343 x 400 x 60).
- Nine levels against four, `hrrr_next` at airport stations at +6 h: the mean error of the 2 m temperature 3.4 against 4.1 °F over Iowa
  (21 May 2024) and 2.7 against 3.2 °F over Oklahoma and Kansas (6 May 2024), of the dew point 3.1 against 3.9 and 3.3 against
  4.0 °F. The rain score of `hrrrv5` (0.1 inch in 6 h, equitable threat score) was 0.46 against 0.45 on the first day and 0.40
  against 0.43 on the second.
- The 32-bit forms on the same grid and card: `hrrrv5` 27 s a forecast hour and 15.9 GiB (42 s with the ordinary kernels),
  `rapv5` 27 s and 19.1 GiB (144 s). Radar, rain and station scores to +6 h are those of the ordinary
  kernels.

Single slots, each beside the NAM's other schemes:

| slot | option | select with |
|---|---|---|
| land surface | RUC (WRF v4.6.1), HRRR soil analysis start | `NAMGPU_LSM=ruc` (`NAMGPU_RUC_HRRR_SOIL=auto`, `NAMGPU_RUC_SOIL_STATIC=auto`) |
| land surface | Noah-MP (WRF-lineage v4.x) | `NAMGPU_LSM=noahmp` |
| soil start | CDF match to the NAM soil climate | `NAMGPU_SOIL_START=cdf NAMGPU_SOIL_CDF=auto` (a run fetches its month's table; `woof-nam fetch-soil-cdf` fetches all) |
| microphysics | TEMPO v3.2.5 (default for this option); v3.0.3 | `NAMGPU_MP=tempo`; add `NAMGPU_TEMPO_VERSION=v3.0.3` for the older version. Melting-layer reflectivity is on. |
| microphysics | Thompson, aerosol-aware Thompson, P3 | `--domain conus12-mp8`, `conus12-mp28`, `conus12-p3` |
| radiation | RTE+RRTMGP; WRF RRTMG | `NAMGPU_RADIATION=rrtmgp`; `NAMGPU_RADIATION=rrtmg` |
| boundary layer | YSU with the revised MM5 surface layer | `--pbl ysu` (`--topo-wind 1` adds the Jimenez-Dudhia subgrid terrain drag) |
| boundary layer | MYNN-EDMF with the MYNN surface layer | `NAMGPU_PBL=mynn-edmf` (BMJ shallow convection steps aside beside the EDMF mass flux) |
| boundary layer | MYNN-EDMF v6.1.1 with MYNN-SFC v6.1.0 (NCAR single-source repositories) | `NAMGPU_PBL=mynn-v61` |
| convection | Grell-Freitas (scale-aware); New Tiedtke | `NAMGPU_CONVECTION=gf`; `NAMGPU_CONVECTION=ntiedtke` |
| drag | NOAA-GSL UGWP drag suite | `--gwd ugwp` (`nam` default, `off`) |

The options and suites were measured on one card (`--cards 1`).

What each option needs beyond the base install:

- TEMPO in the NMMB microphysics slot (`NAMGPU_MP=tempo`): `pip install "recast-woof-nam[modern]"` (gpuwm-hex >= 0.5.0) and its tables,
  `gpuwm-hex physics-resources fetch`. The four TEMPO lookup files come from gpuwm-hex on the first TEMPO run
  (`NAMGPU_TEMPO_LOOKUP=<dir>` names a folder that holds them instead).
  The configfile key `tempo_version: v3.0.3` also selects the older version; `NAMGPU_TEMPO_VERSION` takes precedence.
  Both versions use the installed hex physics-resource packet's TEMPO maths header and shared lookup tables.
  `NAMGPU_TEMPO_REFL_MELT=0` explicitly selects the older reflectivity diagnostic. The `nam` default does not run TEMPO.
- MYNN v6.1 (`NAMGPU_PBL=mynn-v61`): gpuwm-hex 0.5.0 or newer (its MYNN v6.1 port).
- RUC with HRRR static soil classes: the BNU soil set in the geog folder. A run fetches it (8 MB) into the first geog
  root if it is missing; to stage it ahead, `gpuwm fetch-geog --datasets bnu_soiltype_top --root ~/WPS_GEOG`.
- CDF soil start: the 12 monthly tables (about 268 MB each). A run fetches the table of its start month if it is
  missing; `woof-nam fetch-soil-cdf` installs all twelve ahead (`--months` for fewer).
- UGWP: the drag statistics are built from the geog terrain by `rw_hex_ugwp_oro` (`tools/ugwp-oro`, Rust, every core),
  once per grid and month; `woof-nam fetch-bridges` stages the prebuilt program, and the first run that needs it
  downloads it.

Each option was run as one scored 12 h arm beside the default (2026-01-23 12Z, GFS start, CONUS ASOS, MRMS and Stage IV). With every option off the physics is the NAM's, computed in 32 bits ("Fast arithmetic" below; `NAMGPU_FAST_KERNELS=0` runs the released kernels). `woof-nam score` (below) scores any run the same way.

## Score against observations

`woof-nam score` scores one or more runs of a case beside the observations and draws obs | control | run sheets:

```
woof-nam score --cycle 2026012312 --case-dir cases/2026-01-23_12z --run control=runs/control --run modern=runs/modern --out score
```

ASOS 2 m temperature, dewpoint and 10 m wind (bias, MAE, RMSE at each lead), MRMS composite reflectivity (FSS at 20 and
35 dBZ), Stage IV 6 h precipitation (ETS, FSS), and the archived NAM at the same stations as a reference column. The
observation readers `rw_asos` and `rw_stage4` are release assets: `woof-nam fetch-bridges` stages them, and the first
score that needs one downloads it, checked against the pins in the package. Sheets are drawn by gpuwm's Rust renderer.

## Speed and memory

### The 12 km forecast on a 16 GB card

```sh
woof-nam run --check --source gfs --hours 84 --products                       # memory and time, before anything is fetched
woof-nam run --case 2026-12-29_12z --source gfs --hours 84 --products --no-maps
```

- `--check` reads the settings and the card's free memory. It needs no case, no writer and no output folder; give it the
  forecast's own options, the physics too. Without a visible card it prints the estimates of both forms. When a visible card has
  too little room it ends with status 3. The times are estimates: the disk, the bus and the kernels' first compilation move them.
- A cold 954 x 835 x 60 start from GFS on one card takes the small form where the ordinary one does not fit. The grid, the step,
  the schemes and the precision stay the same. Arrays of a step are released at their last use, the tracers move two species at a time, the
  column physics and the radiation run in bands of rows, and the filter's sums and a few fields lie in the computer's own memory
  (3 GB of it, page-locked). `forecast-receipt.json` then has an entry `compact`. With `hrrr_next` the small form
  needs about 22 GiB of the card, and what these physics keep between calls (9 GB) lies in the computer's memory.
  With `hrrr_next`, `hrrrv5` and `rapv5` the small form writes what the ordinary form writes, word for word (343 x 400 x 60 from GFS, to
  +2 h). Measured on the whole 12 km grid from GFS on an RTX 5090, one hour, planned for 22 GiB free: `hrrrv5` held at most
  20.2 GiB of the card and `rapv5` 21.0 GiB; the first forecast hour took 2.4 and 2.7 min, and 9 and 12 GB lay in the
  computer's memory. Both ask for 22 GiB free: a 24 GB card with nothing else on it. For `hrrr_next` see "The HRRR-Next suite".
- The GRIB2 files of `--products` come hour by hour beside the forecast where the card has room for one of their two steps, as a 16 GB
  card without a screen has; the two then take turns. With less room they are made after the forecast, and the history files stay on the
  disk until then: about 1.4 GB an hour.
- Measured on an RTX 5070 Ti (16 GB) with nothing else on it, from GFS of 29 December 2026 12Z: 84 h with hourly history and its 85 GRIB2 files in
  68.8 minutes, at most 14,973 MiB of the card with the GRIB2 program, 9.1 GiB of the computer's memory; a GRIB2 file stood 9 to 15 s after its
  history file. On one RTX 5090 both forms wrote the same history values and the same GRIB2 files, byte for byte (6 h); the small form
  writes the same GRIB2 files on an RTX 5090 and on the RTX 5070 Ti (6 h).
- `NAMGPU_COMPACT=0` keeps the ordinary form, `NAMGPU_COMPACT=1` asks for the small one. Restarts, saved starts, moving windows and
  runs on several cards keep the ordinary form.

### Earlier measurements

One 96 GB card (full memory path), fresh clone and wheel install, 2025-03-14 12Z native start:
- **Digital filter (TDFI):** 70.7 s (150 backward and 150 forward steps of 8 s), before the forecast, as the
  NAM runs it.
- **24 h forecast:** 3,456 steps in 615 s, 178 ms per step (all physics, hourly history); 731 s for the whole
  `woof-nam run`, start state and maps included. Every field finite at the end.
- **Memory:** the forecast's pool ended at 74 GiB; the card peaked at 84.5 GB.

The fit memory path (taken by itself on cards under 64 GB), 0.1.1, 2026-11-05. Each run starts from one saved
initial state (`--init-from`), runs the digital filter and then the forecast with hourly history; the peak is the
forecast process on the card (NVML, sampled every 10 ms). Every history value is the same as with 0.1.1.dev6, which
peaked where the last column says.

| Grid (points) | Card | Run | Peak on the card | 0.1.1.dev6 | Forecast step |
|---|---|---|---|---|---|
| 12 km parent, North America (954 x 835 x 60) | 32 GB card | 1 h, native 2025-03-14 12Z | 22,548 MiB | 28,638 MiB | 358.6 ms (362.7) |
| 12 km parent, North America (954 x 835 x 60) | 32 GB card held to 23,963 MiB free (a 24 GB card) | 1 h, same start | 22,468 MiB | - | 343.2 ms |
| 12 km parent, North America (954 x 835 x 60) | 2 cards of 32 GB, `--cards 2` | 1 h, same start | 13,094 + 12,996 MiB | - | same bits as 1 card |
| 3 km nest (333 x 333 x 60) | 32 GB card (shared) | 3 h, GFS 2025-03-14 12Z | 5,778 MiB | 8,654 MiB | - |
| 3 km nest (100 x 100 x 60) | 32 GB card (shared) | 1 h, GFS 2025-03-14 12Z | 3,322 MiB | 4,306 MiB | - |

- **Smallest card each grid fits:** the 12 km grid a 16 GB card from GFS (the small form above), and a 24 GB card from any start (the
  run in the table; on a 24 GB card the column physics
  works in row bands by itself when a whole-domain call would not fit, with the same output); the 333 x 333 nest (and up to
  about 415 x 414, measured) an 8 GB card (below) and the 100 x 100 nest a 4 GB card, from its peak.
- **What the peak holds:** 2.44 GiB of it, on a 32 GB card, is the local memory the GPU reserves for the step
  kernels (10,016 bytes per resident thread; a card with fewer multiprocessors reserves less), and about 0.3 GiB is the
  CUDA context and modules. The rest is the run's memory pool, which grows only when a request needs it and hands
  unused blocks back after each init stage, radiation call and history write.
- The forecast-step column is the 1 h forecast loop after the filter, on a card running nothing else; the nest rows ran on
  a shared card, so they give no step time.

**An 8 GB card.** One 8 GB card (driver for CUDA 13.0), `pip install recast-woof-nam==0.1.2` into a fresh
venv (111 s), 3 km nests from GFS 2025-03-14 12Z through the door, every physics scheme on, the card running nothing
else, e.g. `woof-nam nest --center 38.5N,91W --size-km 1148 --size-y-km 989 --res-km 3 --source gfs --start 2025031412
--hours 3 --out runs/nest`. The peak is the whole card (nvidia-smi every 0.5 s); the step is the forecast loop after the
filter. The first run compiles the CUDA kernels on the card (272 modules in 21 s on 13 processes); later runs load
them from the cache in about 1 s.

| Grid (points) | Card | Run | Peak on the card | Forecast step | Door, start to sheets |
|---|---|---|---|---|---|
| 3 km nest (99 x 100 x 60) | 8 GB card | 1 h, GFS 2025-03-14 12Z | 2,011 MiB | 9.2 ms | 149 s (68 s of it the GFS download) |
| 3 km nest (328 x 330 x 60) | 8 GB card | 3 h, same start | 4,104 MiB | 71.0 ms | 256 s (inputs already fetched) |
| 3 km nest (360 x 359 x 60) | 8 GB card | 1 h, same start; radiation in 4-row chunks (0.1.2's pick) | 4,178 MiB | 142.8 ms | 238 s (inputs already fetched) |
| 3 km nest (378 x 377 x 60) | 8 GB card | 1 h, same start; 0.1.3, radiation in 16-row chunks | 5,008 MiB | 94.9 ms | 156 s (inputs already fetched) |
| 3 km nest (415 x 414 x 60) | 8 GB card | 1 h, same start; 0.1.3, radiation in 16-row chunks | 5,614 MiB | 112.9 ms | 189 s (inputs already fetched) |
| 3 km nest (99 x 100 x 60) | 8 GB card | 1 h, ERA5 2025-03-14 12Z (`--source era5`); 0.1.3 | 1,960 MiB | 9.6 ms | 121 s (48 s of it the ERA5 download) |

From 0.1.3 the door's estimate is 1-4 % above these peaks at 4- and 8-row chunks and 15-17 % above at 16, so on an 8 GB card it
admits nests up to about 490 x 490 points and gives them the largest radiation chunks that fit; `woof-nam doctor`
prints what the card in hand can run.

**Fast paths, on by default: `NAMGPU_FAST_KERNELS`.** From 0.3.2 every run takes the faster kernels and layouts
below, each writing the same words as the released kernel it replaces. `NAMGPU_FAST_KERNELS=0` runs the released
kernels instead (the proof mode: the compiler then reads the 0.3.1 kernel text, as `namgpu.ad` does for the steps it
records, with one change: on cards of compute capability 12.x the released BMJ column's six efficiency slopes
`(x - x*f) / (1 - EFIMN)` are written as the one fused multiply-add NVRTC 13.4.92 made of them there, `fma(-x, f, x)`.
Left to the compiler, NVRTC 13.5.37 fused them otherwise on those cards, and the proof mode no longer wrote the released
words on a run with BMJ convection; on compute capability 8.9 both write the released words from the released text):
- the regional ADV1 (temperature, momentum) and ADV2 (tracer) boundary kernels launch over the boundary strips
  only instead of the whole grid (at 954 x 835 x 60, 1,920,000 threads a launch in place of 48,384,000);
- the vertical sound-wave solve (`dyn-vsound`) at 60 levels uses a column kernel that keeps five level arrays a
  thread in place of eleven;
- the vertical advection of temperature, momentum and tracers (ADV1, ADV2) and the geopotential of the pressure
  gradient keep their tridiagonal sweeps in registers and per-thread memory instead of four full 3-D work arrays;
  the pressure-gradient update and the wind update run as one kernel; the horizontal diffusion computes each
  coefficient once and writes the diffused fields in one pass;
- the short-wave optical depths move into plane order with one tiled transpose kernel, bands 16, 19, 20 and 22 and
  the aerosol and cloud optics write straight into the plane-order arrays, and the short-wave chunk scratch is
  kept between calls (full memory path);
- the short-wave `spcvrtc` runs the 14 spectral bands side by side in one launch in place of once a g-point (112);
- long-wave bands 3, 5 and 7 write straight into the radiation chunk's arrays instead of their own and a copy;
- the long-wave transfer (`rtrnmr`) runs one thread per (column, band) in place of one per column through all
  16 bands, then adds the bands in their released order; the long-wave preparation skips the zeroing of arrays it
  writes in full;
- Ferrier-Aligo, when the run asks for no microphysics diagnostics (`d_ss = 1`, every NAM run), runs a column
  kernel without the 24 diagnostic rate arrays;
- the lateral boundary blend (`bnd-bocoh-blend`) blends T, Q and CW on all four sides and every level in one launch
  and PD and PINT in another, in place of four strip launches that walk the levels;
- BMJ runs in 64-thread columns with its work arrays shared after the cloud-top exit and its tendencies written only
  for convecting columns;
- the T/Q adjustment (`drv-tqadjust`) reads a column once and returns without writing when nothing in it is
  supersaturated and no lapse-rate mixing would run (the released code writes nothing there either); the other
  columns run the released column code;
- on the full memory path (cards of 64 GB or more) and one card, the dynamics and physics step groups run as CUDA
  graphs: each step key is run once, captured on its second run and replayed after that; radiation, bucket-reset
  and boundary-read steps run eagerly, and so do BMJ's history steps and the steps of its output window (the first
  NCNVC steps after each history step); the physics group is replayed only in the NAM base plan. A replay first
  checks that every array the capture saw is where it was; when the state was rebound (`namgpu.ad` putting a saved
  state back), the graphs are dropped and the step runs eagerly.
  `NAMGPU_CUDA_GRAPHS=0` runs every step eagerly.

The same words (the fast kernels with the released arithmetic; from 0.3.3 that is `NAMGPU_FAST_MATH=0`), measured with `woof-nam compare` against the published 0.3.1 run under NVRTC 13.4.92 (every history
word of every hour; a restart set at the end compared by name, which differs only in run-local entries such as
timings, file paths and the radiation batch plan). Under NVRTC 13.4.92 and 13.5.37 each, from the built wheel, with the
fast kernels and with `NAMGPU_FAST_KERNELS=0`, GFS 2025-03-14 18Z + 6 h (the commands below):
- the 3 km nest (328 x 330 x 60, fit path): 0 of 856,178,540 words differ, on a 32 GB card of compute capability 12.0
  and on a 24 GB card of compute capability 8.9;
- the 12 km nest with BMJ (172 x 167 x 60, full path): 0 of 228,614,456, on the same two cards;
- the 12 km parent (`woof-nam run --case 2025-03-14_12z --source native --hours 12`) under NVRTC 13.5.37 on the 32 GB
  card: the fast kernels and `NAMGPU_FAST_KERNELS=0` give the same 11,774,397,050 words over 13 hours, and their
  first 7 hours equal published 0.3.1's 6 h run under NVRTC 13.4.92 (0 of 6,301,027,040 words; the 0.3.2 files also
  carry the nest hand-off set).

Published 0.3.1 itself wrote the same words under NVRTC 13.4.92 and 13.5.37 on the 12 km BMJ nest on the 24 GB card
of compute capability 8.9. Under another NVRTC (the `[torch]` extra installs 13.2) nothing was measured. Under NVRTC
13.4.92, at the cut, before the BMJ pins:
- the 12 km parent (`woof-nam run --case 2025-03-14_12z --source native --hours 6`, 954 x 835 x 60, hourly history)
  on the fit memory path, a 32 GB card of compute capability 12.0: 0 of 6,301,027,040 words differ, with the fast
  kernels and with `NAMGPU_FAST_KERNELS=0`;
- the 3 km nest (`woof-nam nest --center 38.5N,91W --size-km 1148 --size-y-km 989 --res-km 3 --source gfs --start
  2025031418 --hours 6`, 328 x 330 x 60) on the fit memory path: 0 of 856,178,540, with the fast kernels and with
  `NAMGPU_FAST_KERNELS=0`, on a 16 GB card of compute capability 12.0 and on a 24 GB card of compute capability 8.9;
- the same nest at `--size-km 700 --size-y-km 700` (201 x 234 x 60) on the full memory path (graphs, plane-order
  radiation, taller batches): 0 of 372,039,080 on the 16 GB card;
- a 12 km nest with the parent physics (BMJ) on the full memory path (`--res-km 12 --size-km 2400 --size-y-km 2000`,
  172 x 167 x 60): 0 of 228,614,456, with the fast kernels and with `NAMGPU_FAST_KERNELS=0`, on both cards; its +3 h
  restart set, written by the fast kernels with the graphs, resumed with `NAMGPU_FAST_KERNELS=0`: 0 of 97,977,624
  (24 GB card).

Measured on the 16 GB card of compute capability 12.0 running nothing else, forecast to +6 h from the run's own
receipt, two runs each: the 3 km nest above on the fit path in 84.0 and 83.7 s against 100.2 and 99.7 s with the
published 0.3.1 (99.4 s with `NAMGPU_FAST_KERNELS=0`); the 700 km nest on the full path in 36.0 and 36.0 s against
47.3 and 47.3 s, with the graphs off 36.2 and 36.1 s (no gain from the graphs could be measured at this size on this
card).

**Parallel history writer, on by default.** A history frame is compressed (zlib level 1 with the byte shuffle, as
before) on the host's cores in parallel and its chunks stored with HDF5's `H5Dwrite_chunk`; netCDF4 makes the file
and its variables first. The file holds the same dimensions, variables and global attributes as before and every
value is the same float32 word; a 3-D field is chunked in whole levels (two levels of a plane of 250,000 points or
more), so the compressed bytes differ from a netCDF4-only file. netCDF4-python, h5py, gpuwm's renderer (the maps) and
`woof-nam products` read it. If the writer cannot run (no HDF5 library found beside netCDF4, or any error inside it),
netCDF4 writes the frame as before; `NAMGPU_HISTORY_PAR_ZLIB=0` always does. The 3 km nest's seven
histories decode to the same words either way, and the maps and the `woof-nam products` hiresf files drawn from them are
the same bytes. With `NAMGPU_HISTORY_PAR_ZLIB=0` the 3 km nest's seven history files are byte for byte the
published 0.3.1's. One 12 km frame (3,594 MB of fields) takes 7.5 to 8.6 s on 5 threads against 35.0 to 39.3 s through
netCDF4 alone.

**Fast arithmetic, on by default: `NAMGPU_FAST_MATH`.** From 0.3.3 every run takes level 1 below: binary32 arithmetic
and fast intrinsics where the released kernels use binary64 or exact library functions, and passes that add in another
order. `NAMGPU_FAST_MATH=0` is the one switch back: the run is then 0.3.2's default run, word for word.
`NAMGPU_FAST_MATH=2` (experimental, off by default) adds the long-step profile of the 12 km parent. The members (the same
list as `namgpu.kernels.FAST_MATH_MEMBERS`; a test checks the two against each other):

<!-- fast-members -->
- `fer-binary32` (level 1): Ferrier-Aligo condensation and deposition in binary32.
- `gwd-binary32` (level 1): the gravity-wave drag columns in binary32, with an early exit over flat columns.
- `myj-64-thread` (level 1): MYJ as a copy in 64-thread columns with its work arrays shared.
- `myj-bmj-intrinsics` (level 1): MYJ's and BMJ's exponentials and powers as fast intrinsics.
- `tqadjust-streamed` (level 1): the T/Q adjustment in one streamed pass.
- `sw-analytic-exp` (level 1): the RRTM short-wave two-stream with an analytic exponential in place of its table, and
  the per-band surface terms.
- `lw-analytic-exp` (level 1): the long-wave transfer with analytic exponentials and the overlap flags computed once a
  column.
- `aerosol-two-stage` (level 1): the aerosol optics in two stages.
- `rad-driver-powers` (level 1): the radiation driver's powers in binary32.
- `coriolis-uv-fused` (level 1): the fused Coriolis and horizontal momentum advection.
- `optional-schemes-binary32` (level 1): the optional schemes' binary64 arithmetic in binary32 (Grell-Freitas, YSU,
  the revised surface layer, UGWP orography).
- `tracer-sums-binary32` (level 1): the tracer limiter's sums over the domain as pairs of floats (about 48 bits), its
  correction in binary32.
- `sines-binary32` (level 1): the loop's sines and cosines without the library's binary64 branch for huge arguments.
- `tables-binary32` (level 1): the solar constant, the aerosol climatology, the short-wave table and the decoded GRIB2
  values as binary32 on the card.
- `products-binary32` (level 1): the membrane sea-level pressure and the precipitation type of the GRIB2 products.
- `long-step` (level 2): on the 12 km parent, a step of 27 3/11 s in place of 25 s (132 steps an hour).
- `physics-every-6` (level 2): on the 12 km parent, turbulence, surface, convection and microphysics every 6 steps in
  place of 2.
- `advection-every-4` (level 2): on the 12 km parent, tracer and passive advection every 4 steps in place of 2.
- `radiation-40min` (level 2): on the 12 km parent, radiation every 88 steps (40 min) in place of 20 min.
- `radiation-coarse-2x2` (level 2): radiation on every second row and column (477 x 418 columns), its heating rates
  and fluxes interpolated back to the full grid.
<!-- /fast-members -->

With these the forecast loop of the NAM's own physics and the fields woof-nam computes for its products run no 64-bit
arithmetic on the card (a test fails, naming the kernel, when one comes back). `NAMGPU_ALL32=0` takes the last four back: a
run with the NAM's physics is then 0.3.5's default run, word for word. `NAMGPU_AS_RELEASE=0.3.5` does the same for every
suite 0.3.5 had. What stays in 64 bits, each once before the first step (`namgpu.kernels.F64_KEPT`):
- `init_static_build`: where each model point lies in the 30-arcsecond land and terrain data. In 32 bits the points move
  by metres, and one beside a pixel's edge takes other land.
- `init_vcoord_recover`: the least-squares fit of the model levels, sums over 800,000 columns.
- `init_grid_consts`, `init_grid_geo`, `init_gwd_orog`, `phys_gwd_init` and the option `phys_ugwp_oro`: only the
  library's sine, whose 64-bit branch never runs for these angles; left alone so that the grid keeps its words.
- `phys_rad_radconst`: no forecast launches it.
- where each model point lies in the start's own grid (CuPy expressions of `gfs_start`, `source_grids`, `soil_start`,
  `init_grid_geo`): the positions, as for the land data.

Where the default is not level 1: the proof mode (`NAMGPU_FAST_KERNELS=0`) runs the released kernels, and every adjoint
door takes the released arithmetic for the rest of its process, because the derivatives are of that step. Level 1 or 2
asked for by name is refused in both. The variable is read as `0`, `1` or `2`; any other value is `0`.

Level 2 is the long-step profile of the 12 km parent (`namgpu/fast_profile.py`). It runs on the conus12 domain with
the NAM physics, on one card, from a start without the digital filter (the NAM's own analysis, or `--filter off`);
anywhere else (a nest, another domain, a physics suite or scheme setting, `--cards N`, the spin-up, moves) the run is
refused by name. A restart set written with it resumes only with it (a set's hour is its step count times its step).
It moves the forecast more than level 1 does: the step, the physics and radiation cadences and the radiation grid all
change.

How far level 1 moves a forecast. The 3 km nest above (fit path, the 16 GB card of compute capability 12.0) at +6 h
against `NAMGPU_FAST_MATH=0`, RMS (largest):
- 2 m temperature 0.18 K (4.4 K); 10 m wind components 0.37 and 0.40 m/s (6.6 and 7.2 m/s); mean sea-level pressure
  16.3 Pa (286 Pa); grid-scale rain 0.63 mm (16.0 mm); composite reflectivity 5.7 dBZ;
- in the column: temperature 0.32 K (17.9 K), U 0.85 m/s (27.2 m/s), V 0.74 m/s (22.7 m/s), W 0.20 m/s (12.5 m/s),
  water vapour 0.20 g/kg (8.0 g/kg); every value finite; on the 24 GB card of compute capability 8.9 the column
  largest differences are larger (temperature 20.5 K, V 31.8 m/s);
- the 12 km BMJ nest above (full path, the 16 GB card): 2 m temperature 0.04 K (1.5 K); 10 m wind components 0.02 and
  0.03 m/s (0.5 and 0.5 m/s); mean sea-level pressure 0.75 Pa (31 Pa); composite reflectivity 1.6 dBZ; every value
  finite.
On the maps the squall line, its rain shield, the cold pool and the 975-1005 hPa pressure pattern are in the same
places, the cores shifted in detail. The same nest forecast to +6 h in 74.9 s (84.0 s with `NAMGPU_FAST_MATH=0`), the
700 km nest on the full path in 32.0 s (36.0 s), same card.

The 12 km parent (954 x 835 x 60) from the NAM analysis of 2024-05-21 00Z to +24 h, fit path, a 32 GB card of
compute capability 12.0, gpuwm 3.0.15: the steps took 520.6 s (warm step 138.3 ms) against 600.9 s (159.0 ms) with
0.3.2, 13 % less. Scored against observations the two forecasts are alike: ASOS 2 m temperature RMSE 2.417 K (0.3.2:
2.416 K), dewpoint 2.701 K (2.701 K), 10 m wind 1.971 m/s (1.972 m/s), means of the 24 hourly leads at about 2,200
stations; Stage IV 24 h precipitation ETS 0.481, 0.529 and 0.363 at 1, 10 and 25 mm (0.482, 0.530, 0.362); every
value finite.

**The sounding column store.** A run with maps writes the any-point column store (`<run>/columns/d01/*.wcol`,
one file per history hour; `--no-columns` skips it; `woof-nam columns <run>` writes it for a run that has none). A
follower process stores each hour as it lands, two threads a frame, while the card runs the next hours, and the run's
tail writes the hours it had not stored on every core; `NAMGPU_COLUMNS_FOLLOW=0` leaves every hour to the tail. The
12 km parent to +6 h through the door above (maps and columns on), the 32 GB card and 24 host cores: the store after
the forecast took 17.7 s (35.2 s with `NAMGPU_COLUMNS_FOLLOW=0`, 49.1 s with 0.3.2), the steps 130.6 s (130.5 s
without the follower), the store files the same bytes. What the store still costs is gpuwm's `rw_soundings` building each column's surface
section (CAPE the largest part): about 10 s a frame on 24 threads.

Benchmarks: `woof-nam bench` runs the recipes that ship with the package and prints a run's figures from its own
receipts (`docs/benchmarks.md`).

Steps recorded by `namgpu.ad` (the adjoint and tangent doors) always take the released kernels.

## Running on more than one card

The same forecast runs on several cards of one machine. Add `--cards N`:

```bash
woof-nam run --case 2025-03-14_12z --source native --hours 24 --out runs/2025-03-14_12z-4c --cards 4
woof-nam run ... --cards 4 --card-list 4,5,6,7      # pick the cards (default 0..N-1; or set NAM_CARDS)
```

Each card picks its memory path as on one card: under 64 GB every rank takes the 32 GB fit by itself (radiation
8 rows at a time). The 12 km runs in the table below used the full path with 8-row radiation
(`NAMGPU_MEMORY_PATH=full NAMGPU_RRTM_ROWS=8`), which fits 4 or 8 cards of 32 GB with room to spare and 2 only on
otherwise empty cards; on 2 cards leave the fit on.

What happens:

1. **The initial state is built once**, on the first card, and saved to `<out>/init/` (about 14 GB for the
   12 km grid). The run deletes it at the end; `--keep-init` keeps it, and `--init-from <folder>` reuses a saved
   one (from an earlier `--keep-init` run of the same case, source and hours). Add
   `--managed-init` when the whole-domain init does not fit one card.
2. **One process per card.** The grid is cut into bands of whole rows (row slabs): with `JM` rows and `N` cards
   each card owns `JM // N` rows, and the first `JM % N` cards one more. Every card keeps the full west-east width
   plus 3 halo rows on each side it shares with a neighbour. On the 12 km grid (954 x 835) that is 418 + 417
   rows on 2 cards, 209/208 on 4, 105/104 on 8.
3. **Halo rows are exchanged over NCCL** at the 21 places in the time step where NMMB itself exchanges halos,
   on the GPU stream, with no host sync. The cards need no peer-to-peer link; NCCL goes through host shared
   memory when there is none.
4. **Sums over the whole domain are made the same on any number of cards**: each card sums its own rows in a
   fixed order, the row sums are gathered, and every card adds them in row order 1..JM. One card uses the same
   code, so a forecast gives the same bits run after run. Between two computers that holds with the same C library: the grid
   and the start's tables use its 32-bit functions, and glibc 2.39 and 2.43 round some of them differently.
5. **History is one file per hour, as on one card.** Each card hands its owned rows to a pool of writer processes
   (`--hist-workers`, default 4) through `/dev/shm`, which writes `wrfout_d01_<valid time>`; maps follow as usual.
   `<out>/forecast-receipt.json` lists ms/step, memory and the non-finite census per card; `<out>/rank<r>.log` is
   each card's log.

**Same bits from the same start state.** Hourly history, 7 hours (0-6 h) x 26 variables, 0 values differ in every
pair below:
- the 12 km parent (North America), native start 2025-03-14 12Z, every physics scheme on: 2 cards vs 4 cards, and two 4-card
  runs on different cards;
- a 954 x 279 band of the same grid (its centre rows; GFS start), which fits one 32 GB card: 1 card vs 2 cards,
  1 card vs 4 cards, and one card run twice;
- the same band through the installed `woof-nam run --cards 2` with the 32 GB fit on both cards (GFS start,
  digital filter + 1 h): 2 cards vs 1 card from the same saved init, 2 hours x 26 variables.

Check your own pair with `woof-nam compare <run a> <run b>` (exit 0 when every value is identical).

`woof-nam nest` with `--cards N` takes the climatology of greenness and albedo for 00 UTC of the start day; on one card it
can be taken for another hour of that day. The two forecasts are then close, not the same bits.

**Speed and memory, the 12 km parent (North America, 954 x 835 x 60), 6 h, every physics scheme on.** Several cards: 32 GB
cards, no peer-to-peer link, NCCL 2.28 over host shared memory. ms/step is the whole-run average per card from the
receipt; the wall includes loading the saved init.

| Cards | Rows per card (owned + halo) | ms/step | Wall for 6 h (864 steps) | Memory per card |
|---|---|---|---|---|
| 1 (96 GB card) | 835 | 186-193 | about 165 s (24 h: 643 s) | 58-76 GB (pool about 58 GB) |
| 2 | 418 + 3, 417 + 3 | 174, 175 | 469 s (258 s of it loading the init on a busy host) | 26.9, 31.1 GiB |
| 4 | 209 + 3 to 6 | 89-102 | 123-151 s | 24.1-29.9 GiB |
| 8 | 105 + 3 to 6 | 53-55 | 92 s | 19.2-20.2 GiB |

So the full 12 km grid runs on one 32 GB card (the fit, 339 ms per step), on one 96 GB card (178 ms per step),
or faster on several cards.

**Other grids.** A grid is a row of `namgpu/parm/domains.json` and a configfile in `namgpu/parm/`; `woof-nam run
--domain NAME` (also `init`) selects it. `conus12` is the NAM 12 km parent (the default). `conus4` is 1371 x 1101 x 60
over NAM's CONUS-nest footprint, GFS start only: its static surface is built on the GPU from the WPS_GEOG land sets
(`NAMGPU_GEOG`, else `~/WPS_GEOG`) on the first run and again when the start month changes, and with `--cards N` its
initial state is built in CUDA managed memory. The 4 km grid ran 24 h on 8 cards of 32 GB (42.9 ms per step, 522 s
wall, 25-26 GB per card; from a checkout through `tools/run_nam_domain.sh`, which takes the same configfile).

Needs: one machine with N NVIDIA cards and the NCCL 2 library (`libnccl.so.2`) where CuPy can load it; about
14 GB of disk for the saved 12 km init; room in `/dev/shm` for one or two hours of history in flight.

## NOAA's NAM nests and the whole suite

NOAA's NAM ran five nests beside its 12 km run: CONUS, Alaska, Hawaii and Puerto Rico at 3 km to 60 h, and a 1.5 km
fire-weather nest to 36 h. Each is a row of `namgpu/nest/ncep_nests.py` with NCEP's own grid, step and keys, and the
whole suite is the table `namgpu/parm/nam_suite.json`:

```
woof-nam nest --ncep-nest hawaiinest --source gfs --start 2026110306 --out runs/hawaii --products   # one nest
woof-nam suite --cycle 2026110306 --out runs/suite-2026110306                                       # parent + all five
```

Each nest writes NOAA's nest files (`woof-nam.tHHz.<nest>.hiresfFF.tm00.grib2`) on NOAA's grid for it.
On the 4-card CONUS check (woof-nam 0.2.0, 4 cards of 96 GB, `woof-nam suite --cycle 2026012312 --domains
12km,conusnest --hours-cap 6`) each CONUS GRIB2 file was public 65-80 s after its history hour was written, and
writing products beside the run cost the four CONUS ranks about 14 % (9.4-9.7 s per forecast hour) from hour 3 on.
[docs/nests/RUNNING.md](https://github.com/recastsystems/woof-nam/blob/v0.3.6/docs/nests/RUNNING.md) covers every nest, the fire-weather point, card layouts and the output
folders; [docs/nests/COMPATIBILITY.md](https://github.com/recastsystems/woof-nam/blob/v0.3.6/docs/nests/COMPATIBILITY.md) compares the files with NOAA's record by record.

## 3 km nests anywhere

`woof-nam nest` runs a NAM-physics domain anywhere on Earth. One command builds the static fields for the
new grid, fetches the start and the boundaries, runs the forecast and draws the maps and comparison sheets:

```
woof-nam nest --center 35.7N,139.7E --size-km 1000 --res-km 3 --source gfs \
    --start 2026110218 --hours 48 --out runs/japan-3km
```

- `--center LAT,LON` with N/S/E/W or signed degrees; `--size-km` (and `--size-y-km` for a rectangle);
  `--res-km` 1.5, 3, 4, 5, 7.6 or 12. The 3 km row takes the NAM CONUS-nest step and physics keys (dt 6.25 s, radiation
  every 192 steps, no parameterised convection).
- `--source auto | gfs | ifs | ifs-0p25 | era5 | parent`. `auto` takes IFS 0.1 degree where it is published and GFS
  before; `era5` starts from the ERA5 reanalysis (from 1940 to about 6 days ago), as `woof-nam run --source era5`. `parent --parent-run DIR` is a one-way nest inside a WOOF-NAM 12 km run that wrote its hand-off set.
- Before it starts, the door checks the free memory on the card and refuses if the domain does not fit. It
  also refuses if no renderer is found. It writes `nest-receipt.json` with every stage's wall time, cores and
  VRAM. From a checkout, `tools/woof-nam nest ...` runs the same command.

Three whole 48 h runs, each 286 x 334 x 60 points at 3 km (1,000 km square), on one 32 GB card:

| case | start and boundaries | ms/step | forecast 48 h | VRAM (pool) | door, start to sheets |
|---|---|---|---|---|---|
| Missouri/Illinois squall line, 2025-03-14 12Z | WOOF-NAM 12 km parent (one-way) | 14.2 | 6.5 min | 26.8 GiB | 8.2 min |
| Japan, 2026-11-02 18Z | GFS 0.25 | 14.1 | 6.5 min | 22.7 GiB | 22.9 min |
| Southern Germany and the Alps, 2026-11-02 12Z | ECMWF IFS 0.1 | 13.8 | 6.4 min | 21.8 GiB | 21.1 min |

Most of the door time beyond the forecast goes on the download (GFS 7 min) and on drawing the referee
sheets. All three runs stayed finite to +48 h.

![Composite reflectivity, MRMS | WOOF-NAM 3 km nest | WOOF-NAM 12 km parent, +6 to +24 h](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/nests/conus-parent-refc-f06-f24.png)

*Squall line, 2025-03-14 12Z (columns: MRMS, the 3 km nest, the 12 km parent; rows: +6, +12, +18, +24 h). The
nest draws the overnight line as one continuous band on about the axis MRMS has. The parent has a chain of
separate cells there. FSS at >= 40 dBZ (40 km window) is 0.24 for the nest and 0.15 for the parent at +18 h.
Two nest defects are visible from +12 h: echo along the boundary rows, and banded echo ahead of the line.*

![2 m temperature, WOOF-NAM 3 km Japan, +6, +12, +24 and +48 h](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/nests/japan-gfs-t2m-f06-f48.png)

*Japan from GFS, 2026-11-02 18Z. The nest resolves valley, terrain and coastal structure that GFS 0.25 does
not have. Against 17-28 Japanese METARs, its 2 m temperature RMSE is 1.57, 1.93 and 1.82 C at +6, +12 and
+24 h (GFS: 1.42, 2.28, 2.50) and 1.40 C at +48 h (GFS 0.97). Its 2 m dewpoint over interior Honshu is too dry
(-1.35 C at +48 h).*

![ECMWF IFS 0.25 analysis | WOOF-NAM 3 km | ECMWF IFS 0.25 forecast, 2 m T, 2 m dewpoint, 10 m wind, MSLP and 6 h precipitation](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/nests/europe-ifs-sheets-f12-f48.png)

*Southern Germany and the Alps from IFS 0.1, 2026-11-02 12Z (columns: the IFS analysis, the 3 km nest, the
IFS forecast). Against 139-147 METARs, the nest's 10 m wind matches IFS (lower RMSE at 9 of 12 leads). Its
2 m temperature is worse than IFS at every lead from +6 h: the gap is 0.1-0.3 C by day and largest at night.
Its 2 m dewpoint is drier than IFS, and it produces light rain and drizzle at about one fifth of the observed
frequency.*

### Live-parent and two-way nests

`woof-nam nest --concurrent` (or `--two-way`) runs a 12 km parent and the nest together, in one process on one card. The nest sits on
the parent's own grid and takes its lateral boundaries from the live parent at every parent step (25 s). Each parent
step with `--two-way`, box means of the nest's temperature, moisture, condensate and winds replace the parent's values over the
overlap, so the parent carries the nest's storms. This is NMMB's own parent-child coupling and two-way feedback;
`--2way-wgt` sets the nest's weight in the overlap (default 1.0). Nests run one-way by default, as NOAA's NAM did:
giving `--parent-center`, `--parent-size-km` or `--parent-size-y-km` without `--two-way` runs the live parent with
the feedback off, the same as `--concurrent`. `--two-way` enables feedback; two-way made Ian 27 hPa deeper than
observed in our test. The parent's and nest's history land in `<out>/parent/` and `<out>/nest/`.

```
woof-nam nest --two-way --center 24N,83W --size-km 1900 --size-y-km 1400 --res-km 3     --parent-size-km 3000 --parent-size-y-km 2600 --source gfs --start 2022092612 --hours 84 --out runs/ian-2way
```

The one-way hand-off is still there: `--source parent --parent-run DIR` runs a nest from a finished WOOF-NAM 12 km
run's hand-off history, and `woof-nam nest` with no parent options runs the nest alone from the source's boundaries.
`woof-nam run` writes the hand-off set (the land and water surface state, the grid and what the run started from)
into its history by default on one card, so the Quick start's own run is such a parent:

```
woof-nam nest --source parent --parent-run runs/2025-03-14_12z --center 38.5N,91W --size-km 1000 --res-km 3 \
    --start 2025031412 --hours 12 --out runs/n3p
```

The nest takes its edges at every hour the parent wrote (every hour for `woof-nam run`; a parent that wrote every
3 h gives edges every 3 h). `woof-nam run --no-handoff` leaves the set out, and a run on several cards writes none;
the nest door refuses such a parent before it makes any folder, in one line that says how to make one.

On Hurricane Ian (GFS 2022-09-26 12Z, 84 h, one 96 GB card), the feedback brought the 12 km parent down to 919.6 hPa
at +48 h, within 1-9 hPa of the nest at every hour; without it the parent stayed at 974.0. The two-way nest was
910.5 hPa at +48 h against 931.6 with the feedback off and 937 in the best track, with a wider core and a track
further west; its deepest, 908.8 hPa, was 27 hPa below the observed 937 (one-way: 923.7). No seam shows at the
nest edge.

A 3 km nest in a 12 km parent takes 4 steps to each parent step and has 4 cells to each parent cell (a 4 km nest: 3
and 3). A 1.5 km nest takes 12 steps to each parent step but has 8 cells to each parent cell. The run log says both (`ratio 12 in time and 8 in
space`). Versions 0.2.0 and 0.2.1 used the time ratio for both, so their 1.5 km nests in a live 12 km parent read
wrong edges (CHANGELOG, 0.2.2).

Each domain of a live-parent run draws its maps in its own folder (`<out>/parent/maps/`, `<out>/nest/maps/`).

**Ladders.** `--ladder RES:SIZE[,RES:SIZE...]` puts more nests inside the nest, each a whole number of times finer
than the one outside it, all in one process on one card, one-way:

```
woof-nam nest --concurrent --center 9S,163W --res-km 3 --size-km 480 --parent-size-km 1200 --ladder 1.5:240 \
    --source gfs --start 2026111700 --hours 1 --no-sheets --out runs/ladder
```

The 12 km parent, the 3 km nest and the 1.5 km nest land in `<out>/parent/`, `<out>/nest/` and `<out>/nest2/`, each
with its maps. On this case (a South Pacific tropical cyclone, one RTX 4090 shared with other work), the run took about
a minute from start to maps and at most 4.9 GiB on the card. At +1 h the 3 km nest's surface pressure on its outer 12 rows was within 0.13 hPa of
the 12 km parent's (mean of the absolute difference) and the 1.5 km nest's within 0.07 hPa of the 3 km nest's. A step
can take its own north-south size (`1.5:240x300`). `--parent-res-km 3` starts the ladder at 3 km, for a source fine
enough to feed it, such as IFS at 0.1 degree:

```
woof-nam nest --concurrent --parent-res-km 3 --center=-9,-163 --res-km 1.5 --size-km 300 --parent-size-km 600 \
    --parent-size-y-km 600 --source ifs --start 2026111700 --hours 1 --no-sheets --out runs/ifs-3-1.5
```

A step that is not a whole number of times finer (4 km to 1.5 km), `--two-way` with `--ladder`, and a nest of NCEP's
fire-weather row with a live parent (`--ncep-nest firewxnest --concurrent`, whose true parent is the 3 km nest) are
refused in words.

### Moving nests

`woof-nam nest --follow TRACKER` runs a nest that follows a storm. It runs one-way from its boundary source: a
finished WOOF-NAM 12 km run (`--source parent --parent-run DIR`) or GFS / IFS.

```
woof-nam nest --follow tc --storm-id 2024225N22135 --size-km 1000 --res-km 3 --source gfs \
    --start 2024081512 --hours 48 --out runs/ampil-follow
```

- `--follow tc | low | object:refl | object:uh | path`. `tc` follows a tropical cyclone's pressure minimum and
  `low` an extratropical low. `object:refl` and `object:uh` follow a reflectivity or updraft-helicity object.
  `path` follows a track you give in `--follow-config`.
- Give the start position with `--storm LAT,LON` or `--storm-id SID`, an IBTrACS v04r01 storm id; the door then
  reads that storm's best-track point at `--start`. `--center` is optional here and overrides the start centre.
- `--check-minutes` sets how often the tracker reads a finished hourly frame (default 60). `--follow-config`
  (inline JSON or a file) overrides the tracker's settings, e.g. `{"core_margin_km": 300}`.
- How a move works:
  - The tracker fixes the feature on every hourly frame.
  - When the feature nears the edge, the controller plans a move. A move lands on a boundary time of the source:
    every 3 h for GFS and IFS, every hour for a parent run.
  - While the forecast runs, up to 2 background workers (`NAMGPU_FOLLOW_PREP_MAX`) build the next window: its
    static fields, start and boundaries.
  - The new window is the old one shifted by whole grid cells. Where the two overlap, the nest keeps its own
    state. The new strip starts from the source, filtered by the same digital filter a fresh start gets.
  - With `--physics-suite hrrrv5`, `rapv5` or `hrrr_next` the overlap also keeps what those physics hold between calls (soil,
    snow, turbulence, aerosols and numbers, radiation).
- The receipt's `follow` block records every fix, every move, and the first 6 steps after each move. Maps and
  sheets follow the window. `tools/follow_lead_sheets.py` draws a lead's maps beside the move history up to it, and
  `tools/follow_score.py` scores a run against IBTrACS.
- The `tc` tracker keeps the storm at least max(150 km, 0.62 x the window's half-width) from the edge, which is about
  300 km on a 1000 km nest. That keeps the rain shield inside the window, not only the eye.
- With a live parent (`--two-way`, `--concurrent`, `--parent-*`) `--follow` is refused; use `--move-nest` (below).
- Memory: the forecast and a background worker share the card, so a 1000 km moving nest at 3 km peaked at
  45-57 GiB on a 96 GB card.

48 h runs from GFS 0.25, 1000 km at 3 km on one 96 GB card, scored every 6 h (f06-f48) against IBTrACS
best track. "Static" is the same nest without `--follow`:

| storm, start | run | mean track error | mean central-pressure error | track error f24 / f36 / f48 | leads with the storm at the edge |
|---|---|---|---|---|---|
| Typhoon Ampil, 2024-08-15 12Z | moving, `tc` | **62.0 km** | **8.5 hPa** | 56 / 91 / 110 km | none |
| | static, centred on the storm at the start | 95.4 km | 23.5 hPa | 56 / 117 / 258 km | +30 to +48 h |
| | static, centred at 35.7N 139.7E | 68.8 km | 12.5 hPa | 46 / 74 / 228 km | +48 h |
| Cyclone Gabrielle, 2023-02-13 00Z | moving, `low` | 69.8 km | 1.9 hPa | 98 / 24 / 198 km | none |
| | static, centred on the storm at the start | 68.5 km | 1.9 hPa | 90 / 16 / 285 km | +42 to +48 h |
| | static, centred at 37.5S 175.5E | 81.9 km | 1.6 hPa | 84 / 33 / 280 km | +36 to +48 h |

The moving nest held both storms at every lead. The static nests lost them between +30 and +48 h, and lost
their intensity with them. While a static nest still holds the storm, its track error is close to the moving
nest's. After +36 h, the model's Gabrielle turns south where the best track goes east-south-east; the window
followed the model's low. Each 48 h forecast took 18-20 min on the card, including its moves.

On the first step after a move, the window-mean surface-pressure tendency is 5-9x what it was before the move.
It is back to 1.1-1.7x within the hour. Vertical motion along the old edge and in the new strip stays at its
level before the move, and no waves spread inward from the old edge.

![Typhoon Ampil, WOOF-NAM 3 km moving nest at +48 h: composite reflectivity, MSLP, every window with the best track, track and pressure error](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/nests/ampil-follow-f48.png)

*Typhoon Ampil from GFS, 2024-08-15 12Z, +48 h. The window moved four times (+6, +18, +30 and +42 h). At +48 h
the storm and its rain shield are near the centre of the window.*

![Ampil track and central pressure: best track, two moving nests and two static nests](https://raw.githubusercontent.com/recastsystems/woof-nam/v0.3.6/docs/nests/ampil-follow-vs-static-track.png)

*Ampil track and central pressure every 6 h. The static nest centred on the storm at the start loses it at
+30 h; from then on its pressure minimum is on the window edge (1004 hPa at +48 h). The static nest centred near
Tokyo holds it until +42 h. Both moving runs keep the storm to +48 h; their central pressure is 18-19 hPa too deep
at +18 h and 4-6 hPa too deep at +48 h. In the legend, "moving follow/all" is the default margin and "F1" is a
150 km margin.*

### A moving nest inside the live parent

`woof-nam nest --concurrent --move-nest` moves a nest with the storm inside the live 12 km parent, in one process,
one-way. It is off by default.

```
woof-nam nest --concurrent --move-nest --center 50.75N,173.5E --size-km 420 --size-y-km 480 --res-km 3 \
    --parent-center 54.3N,178.5E --parent-size-km 1500 --parent-size-y-km 1650 --move-reach-km 1240,1400 \
    --source gfs --start 2026111700 --hours 2 --no-sheets --out runs/moving
```

- Before the forecast the door builds the static fields, soil, sea surface and snow of the whole area the nest may
  visit (`--move-reach-km X,Y`, centred on the parent unless `--move-reach-center` is given), so every cell of a new
  window has its own fine terrain and land.
- Every `--move-every-min` minutes of model time (15) the storm centre is found on the card (the sea-level-pressure
  minimum after a `--move-smooth-km` box smooth, 60 km). When it is more than `--move-cells` parent cells (3) from the
  nest's centre, the nest moves by whole parent cells. Kept cells are carried over bit for bit; new ground is filled
  from the live parent at that step, on the nest's terrain, and blended into the kept cells over
  `--move-blend-cells` (12). A move that would leave the parent or the reach is held.
- The nest writes its window just before each move and just after it, beside the hourly history; the receipt's
  `move` block and `<out>/nest/move-receipt.json` list every move.
- On the North Pacific low of GFS 2026-11-17 00Z (the command above, one RTX 4090), the nest moved once in 2 h, at
  +1:45, by 8 parent cells east and 5 north, in about 2 s. All 271 state arrays of the kept cells were carried bit for
  bit. The run took about 75 s from start to maps and peaked at 11.2 GiB on the card.
- Refused in words: `--two-way` (no feedback during moves), `--ladder` (no nests inside a moving nest), and a window
  with as many rows as columns (give a different `--size-y-km`). Every live-parent run is on one card (`--cards 1`).

### Data sources for nests

Static fields come from the WPS_GEOG datasets `gpuwm fetch-geog` installs, read by
`namgpu/init/static_build.py`. Start, boundary and referee data are fetched from the open archives below.
Each row's licence is also written next to its table in the code (`static_build.DATASETS`,
`fetch_case.FETCH_ROWS`, `sources.SOURCES`, `referee_rows`). No NC-licensed data is read.

| use | dataset | source and licence |
|---|---|---|
| terrain | GMTED2010 30 arc-second | USGS/NGA (Danielson & Gesch 2011); U.S. public domain |
| land use | MODIS 20-category IGBP + lakes | NASA MODIS (MCD12Q1-derived); NASA open data |
| soil texture | SoilGrids250m texture classes | ISRIC (Hengl et al. 2017); CC BY 4.0, attribution in the static receipt |
| green fraction, albedo, max snow albedo | MODIS climatologies | NASA MODIS; Barlage et al. 2005 (max snow albedo) |
| deep-soil temperature | ERA5 1990-2019 climatology (WeatherBench 2) | Copernicus licence: free, commercial use allowed, attribution required |
| start and boundaries | GFS 0.25 degree | NOAA/NCEP, U.S. public domain (AWS NODD) |
| start and boundaries | ECMWF open data IFS 0.1 / 0.25 degree | ECMWF, CC BY 4.0 (credited on every map) |
| start and boundaries (`--source era5`) | ERA5 reanalysis 0.25 degree, from Google's public ARCO-ERA5 copy | Copernicus C3S, CC BY 4.0 (credited on every map) |
| snow, sea ice where IFS lacks them | GFS 0.25 degree f000, same cycle | NOAA/NCEP, U.S. public domain |
| parent start and boundaries | your own WOOF-NAM 12 km history | the parent's own start-source credit is carried onto the maps |
| truth (referee panels) | MRMS reflectivity and QPE; GPM IMERG | NOAA, U.S. public domain; NASA/JAXA open data |

## Gradients: the adjoint

`woof-nam sensitivity` gives the gradient of a forecast quantity (the mean of a field over a box) with respect to
the model state some steps earlier, and `woof-nam adjoint-test` checks that gradient against finite differences
of the forecast. By default they cover one physics suite (RRTMGP, YSU, revised MM5 surface layer, Noah,
Ferrier-Aligo, no convection, gravity-wave drag on or off). `--suite nam-default` (experimental, off unless asked
for) covers WOOF-NAM's default NAM suite without convection: RRTM, MYJ, Noah, Ferrier-Aligo, gravity-wave drag on
or off; BMJ is refused by name, so its forecast runs with `convection=none`. It is offered on CUDA compute
capability 12.0 and 8.9 and refused by name below that. Asked for without that name, the NAM suite is refused,
naming each scheme. A forecast that does not call them runs exactly as before. What is differentiated, held and
approximated, and what the checks found: [docs/adjoint.md](https://github.com/recastsystems/woof-nam/blob/v0.3.6/docs/adjoint.md).

```
woof-nam adjoint-test                                            # built-in 32x32x60 test state, no download
woof-nam sensitivity --steps 6 --measure 'T:12:20,12:20,55:60' --out sens
```

`adjoint-test` exits 0 when gates 1, 2 and 4 and the checkpoints hold and gate 3 (finite differences) has no gross
miss. Gate 3 misses that are not gross are the known limit: inside the finite-difference sizes the forecast crosses
its own switches (cloud, boundary-layer and saturation switches), which the adjoint differentiates as the forward
took them. The last line names them as that limit; `--strict` fails on them too. On a 16 GB card of compute
capability 12.0 the built-in state passed with such misses in the 1-step window (smooth T, Q and THS, point THS).

From PyTorch (experimental, opt-in; it moves the CUDA wheels to PyTorch's 13.2, see "Install"):
`pip install "recast-woof-nam[torch]"` installs gpuwm's PyTorch front with
the `woof-nam` engine, so `gpuwm.ad.torch.EngineModel.from_case("woof-nam", ...)` runs the covered suite's step
under `torch.autograd` (forward the engine's own steps, backward `namgpu.ad.Adjoint`), and
`python -m namgpu.ad.torch_check RUN_DIR` runs the front's checks on a real nest's restart set
([docs/adjoint.md](https://github.com/recastsystems/woof-nam/blob/v0.3.6/docs/adjoint.md), "From PyTorch").

## Layout

```
namgpu/            the package: config, grid, state, kernels/ (one .cu per unit), dynamics/,
                   boundary/, physics/, init/, io/, steps/, driver.py, cli.py (the woof-nam command)
namgpu/parm/       NAM parm files (NOAA, unmodified)
namgpu/data/       tables; fix/ NOAA radiation, CO2 and ozone fix files; fix/noah/ NCEP's NMMB Noah tables
namgpu/third_party/arwen/  ArWen (gpuwm) files reused, Apache-2.0
namgpu/UNITS.json  every port unit and its status
tools/             extract and check tools (development); fetch_fix.sh refreshes namgpu/data/fix
tests/             unit tests (python -m pytest tests/test_*.py; CPU, no card)
                   card tests: tools/card_tests.txt names them, tools/card_tests.sh GROUP runs a group
cases/<case>/      CASE.md and the referee recipe; inputs are fetched, never committed
static/            nam12_static.npz for GFS starts, built once by woof-nam static (not committed)
CONTRACT.md        array layout, step order, kernel convention, done rule
```

## Known gaps

- **NOAA's nests:** the five NAM nests run as NCEP's rows (`woof-nam nest --ncep-nest`, and `woof-nam suite`
  for a whole cycle; [docs/nests/RUNNING.md](https://github.com/recastsystems/woof-nam/blob/v0.3.6/docs/nests/RUNNING.md)). Each nest takes its start and boundaries from
  the 12 km run's hourly history, not from NCEP's in-executable coupling, and the fire-weather nest from the 12 km run
  rather than from the 3 km nest. In the nest files, flight-level records carry values below the ground where NOAA's
  are missing, and cloud ice is not written (71 records in all, docs/nests/COMPATIBILITY.md).
- **Moving nests:** with `--follow`, for the first 1-3 h after a move, the new strip holds the source's smooth rain,
  with a visible join along the old edge. The strip starts from GFS or IFS, not from the model's own state. With
  `--move-nest` the new ground starts from the live parent, so its rain totals start at zero and its small-scale
  detail is the parent's for the first hours; it runs one-way, one moving nest, one card, and has not been run over
  a landfall.
- **Multi-card:** one machine only (no multi-node runs). The 5 km and band configfiles are not rows of
  `domains.json` (not measured as a whole run); they run from a checkout through `tools/run_nam_domain.sh`.
- **Memory fit on several cards:** measured on the 954 x 279 band (2 cards, same bits as 1 card). The full
  12 km grid on several cards is measured on the full memory path only.
- **Restarts:** one card ("Restarts" above); the NAM's own restart files are not read.
- **Starts from a forecast hour:** GFS (the 12 km grid and boxes) and GEFS (the 12 km grid), and only the hours they
  post ("Get the input data" above); the other sources start from their newest analysis at or before the time. No spin-up start and no storm-following nest from a forecast hour yet.
- **GRIB2 products:** 3 of NOAA's 454 awphys records and 71 of NOAA's 876 conusnest (871 other nests) records are
  not produced ("GRIB2 products" and "Nest GRIB2 products" above). The prebuilt
  writer is for Linux x86-64; elsewhere, build `rw_rrfs_upp` from gpuwm and set `WOOF_NAM_RW_RRFS_UPP`.

## Licence

Apache-2.0 (LICENSE). The RRTMG radiation files derived from AER's code carry AER's BSD-3-Clause
notice, and the reused ArWen files are Apache-2.0. NOTICE lists every third-party origin and its
terms. `woof-nam licence-check` checks the per-file notices (in an install or a checkout).
