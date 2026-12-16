# Benchmarks: the recipes and the report

`woof-nam bench` runs the benchmark recipes that ship with the package and prints a run's figures from the run's own
receipts. Everything below works from a fresh install of the release (`pip install recast-woof-nam`), with no other
file.

```
woof-nam bench list
woof-nam bench show conus12-24h
woof-nam bench run conus12-24h --out runs/bench-conus12-24h
woof-nam bench report runs/bench-conus12-24h
```

## The recipes

Each recipe is a file in the package (`namgpu/bench/<name>.toml`): the case, the card it needs, and three commands.
`woof-nam bench show <name>` prints the commands exactly as `bench run` will run them.

| Recipe | Case | Grid | Hours | Card |
|---|---|---|---|---|
| `conus12-24h` | the 12 km parent over North America from the NAM analysis of 2024-05-21 00Z, GFS boundaries | 954 x 835 x 60 | 24 | one card of 32 GB or more |
| `conus12-84h` | the same, to 84 h (the NAM parent's forecast length) | 954 x 835 x 60 | 84 | one card of 32 GB or more |
| `nest3km-24h` | a 3 km nest over the central US (41.5N 94W, 1148 x 989 km) from GFS 2024-05-21 00Z | 328 x 330 x 60 | 24 | one card of 8 GB or more |

All three write hourly history and no maps. The 12 km parent takes the fit memory path on cards under 64 GB and the
full path (CUDA step graphs, plane-order radiation) from 64 GB; the report names the path.

## The stages, timed apart

`woof-nam bench run <name> --out <dir>` runs, in order, each timed into `<dir>/bench-receipt.json`:

1. **fetch**: the case's inputs from NOAA's open data on AWS into `cases/<case>/raw/` (files already there are kept;
   `--skip-fetch` skips the stage). The nest recipe has no separate fetch: the nest door fetches, builds its static
   fields and times each of its own stages in `<dir>/nest-receipt.json`.
2. **prepare**: every CUDA kernel compiled into the on-disk cache with the switches in force
   (`python -m namgpu.kernels warm`), so the forecast does not compile.
3. **run**: the forecast (`woof-nam run`, or `woof-nam nest`), which writes `<dir>/forecast-receipt.json`
   (a nest: `<dir>/run/forecast-receipt.json`).

`--hours H` runs a recipe for another length on the same grid and case. `--fast 0`, `1` or `2` sets
`NAMGPU_FAST_MATH` for every stage: 0 the released arithmetic (0.3.2's default), 1 the default from 0.3.3, 2 level 1
and the long-step profile, on the 12 km parent only (README "Speed and memory" lists what each level turns on). With no
`--fast` the run takes the defaults.

## What the report prints, and where each figure comes from

`woof-nam bench report <dir>` reads `forecast-receipt.json` (and `nest-receipt.json`, `bench-receipt.json` when they
are there) and nothing else. `--json` prints the same figures as one JSON object.

| Figure | From |
|---|---|
| package version, the sha256 of the installed wheel's file record, the commit (from a git checkout) | `bench.package` of the forecast receipt |
| card name, memory, compute capability; cards and layout; memory path | `bench.card`, `cards`, `memory_path` |
| case, domain, grid, hours | `case`, `domain`, `grid`, `hours` |
| steps and mean dt (simulated seconds over steps) | `steps_done`, `hours`, `dt` |
| warm step, ms | the hour lines: wall time from the first hour line to the last over the steps between them |
| forecast and output, minutes | the digital filter (`tdfi_s`), the forecast stage and the last history frames (`history_drain_s`) |
| times real time; on the warm step | simulated seconds over forecast-and-output seconds; dt over the warm step |
| card memory | the card's used memory at the hour lines (`card_used_high_gib`, every process on the card) and this run's memory-pool high-water mark (`pool.reserved_high_gib`); a nest: the door's own peak (`vram_peak_gib`) |
| output | the history files of the run folder and their bytes (`bench.history_files`, `bench.history_bytes`) |
| switches | every `NAMGPU_*` setting of the run and what it resolved to (`bench.switches`) |

A run that ended with an error or with non-finite values says so on its last line: it is not a result.

The card's used memory is read once an hour line, so it can miss a peak between hours, and on a shared card it counts
the other processes too; the pool's high-water mark is this run's alone. For a peak sampled continuously, run the
nest door (it samples the card every 2 s) or watch the card with `nvidia-smi`.

## Comparing runs

Run the same recipe with the switches to compare and the same card; `woof-nam compare <dir A> <dir B>` checks that two
runs wrote the same history word for word (the defaults against `NAMGPU_FAST_KERNELS=0`, for example), and
`woof-nam score` scores a run against observations (README "Score against observations").
