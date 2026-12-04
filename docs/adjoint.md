# The adjoint of the WOOF-NAM step (`namgpu.ad`)

`namgpu.ad` gives the gradient of a forecast quantity with respect to the model state some steps earlier:
the adjoint of the WOOF-NAM step, for one physics suite. It records a forecast window on the card, then runs
the window backwards. The forecast itself is the released engine, unchanged: nothing of the adjoint is
imported or run unless one of its two doors is called.

## The covered suite

| Scheme | Covered |
|---|---|
| Radiation | RRTMGP shortwave and longwave (`shortwave=rrtmgp`, `longwave=rrtmgp`) |
| Boundary layer | YSU (`turbulence=ysu`) |
| Surface layer | revised MM5 (`sfc_layer=sfclayrev`) |
| Land surface | Noah (`land_surface=noah`) |
| Microphysics | Ferrier-Aligo (`microphysics=fer_hires`) |
| Convection | none (`convection=none`) |
| Gravity-wave drag | NMMB orographic drag, on or off |

WOOF-NAM's default NAM suite (RRTM radiation, BMJ convection, MYJ boundary and surface layers) is not in this
suite. Its adjoint without convection is offered by name as an experimental suite, `nam-default` (next section);
asked for without that name, a session on it is refused, naming each scheme. Also refused: a nest coupled to a live parent, a run on several
cards, the digital filter's legs, and the small-card memory path (the doors set `NAMGPU_MEMORY_PATH=full`).

To run a forecast in the covered suite, set it for the run:

```
export NAMGPU_CONFIG_SET="shortwave=rrtmgp,longwave=rrtmgp,turbulence=ysu,sfc_layer=sfclayrev,land_surface=noah,microphysics=fer_hires,convection=none,nphs=1,nprecip=1,nrads=1,nradl=1,idtad=1,idtadt=1"
```

The last six settings are the step schedule every gate ran with: the boundary layer, microphysics and radiation on
every step and every tracer advected every step. A plain nest's configuration calls them less often (`nphs=2`,
`nprecip=2`, `nrads=192`, `nradl=192`); with `nprecip` above 1 a step launches `cltend`, which has no adjoint.
Every door and `Adjoint(...)` refuse a run with any of the six other than 1 before recording, naming each.

A restart set records the configfile but not `NAMGPU_CONFIG_SET`: set the same value for the adjoint's run
from that restart.

## The suites

| Suite | How to ask for it | Radiation | Boundary layer | Surface layer | Land | Microphysics | Convection | Status |
|---|---|---|---|---|---|---|---|---|
| `covered` | the default | RRTMGP, cloud fraction held (or `--cloud-fraction live`) | YSU | revised MM5 | Noah | Ferrier-Aligo | none | supported |
| `nam-default` | `--suite nam-default`, `Adjoint(ctx, drv, suite="nam-default")` | RRTM: long-wave differentiated, every kernel and its Python glue reversed; the short-wave path differentiated too (`NAMGPU_AD_SHORTWAVE=held` holds it) | MYJ | MYJ (JSFC) | Noah | Ferrier-Aligo | **BMJ refused by name**; run with `convection=none` | **experimental**, off unless asked for; offered on CUDA compute capability 12.0 and 8.9 (its whole step passes on an RTX 4090, sm_89, over 1 step) and refused by name below that |

What each part of `nam-default` is:

| Scheme | Exact (the derivative of the released kernel's arithmetic) | Held | Refused |
|---|---|---|---|
| RRTM shortwave and longwave | every kernel of the unit (setup, gases, aerosols, clouds, the 16 long-wave bands and the long-wave solver, the short-wave bands and solver, the outputs) and the Python copies between them | with `NAMGPU_AD_SHORTWAVE=held` only, the short-wave path (the solver `phys_rrtm_sw_spcvrtc` passes no gradient back and band 20 `rrtm_sw_taumol20` is not launched: short-wave fluxes and heating are held at the forecast's); always: RRTM's clouds as radiation sees them (progcld2's cloud fraction, water paths and radii, and the long- and short-wave cloud optics pass no gradient back: `cloud_fraction="held"`, the only value this suite takes; `"live"` is refused by name); the long-wave solver's transmittance tables (`exp_tbl`, `tfn_tbl`, `tau_tbl` read at an integer index of the optical depth, 10,000 steps: the derivative through a table step is zero, as in the released arithmetic); integer outputs (cloud flags, band indices, the day mask); the constant absorption and lookup tables (no table gradient is asked for) | a run that launches one of the 13 kernels no checked start launched (the 4 of BMJ and 9 paths of the RRTM unit, `namgpu.ad.suite.NOT_LAUNCHED`): their adjoints were never run, so the session names the kernel and stops; `pbl_top="held"` and `microphysics_table_width` (options of the covered suite) |
| MYJ boundary layer | `phys_myj_myjpbl_column` | the boundary-layer top level (an integer) | - |
| MYJ surface layer (JSFC) | `phys_jsfc_jsfc_pre`, `phys_jsfc_sfcdif_column`, `phys_jsfc_jsfc_post` | - | - |
| Noah, Ferrier-Aligo, dynamics, gravity-wave drag | the same kernels as the covered suite | as in the covered suite | - |
| BMJ convection | - | - | `convection=bmj`: the reverse kernel's own forward does not reproduce the released BMJ kernel (results below); a session names it and stops |

The reverse kernels of `nam-default` are generated (operator overloading, `Dual<T>` and `RevVar<T>` in
`namgpu/ad/cuda/ad_dual_rev.cuh`) from the released forward files, whose sha256 each file names; a CPU test fails when
an installed forward file no longer matches. Their per-thread tapes are sized per launch and run in windows of
threads when a launch needs more tape than the card has free (`NAMGPU_AD_TAPE_BYTES` caps one window, default 24 GiB
or half the free card memory); a tape that runs out is grown and run again, never cut. There is no fixed per-thread
table: a launch of any number of columns runs.

A 3 km nest made by `woof-nam nest` runs the default suite's schemes with convection off already (`convection=none` in its configuration), so `nam-default` covers its schemes as they are; its step schedule (`nphs=2`, `nprecip=2`, `nrads=nradl=192`) is not covered and is set to 1 for the adjoint's forecast (below; the door refuses it otherwise, naming each setting). A forecast that runs BMJ is refused, naming BMJ.

Its kernels were checked one by one on real 3 km starts (forward against the released kernel, same-source float64 Taylor test on branch-free columns or words, dot tests in float64 and float32, repeat, zero in) and the whole step through `woof-nam adjoint-test --suite nam-default`; the results are in "Results of the nam-default checks" below.

To run a forecast in the NAM default suite that `nam-default` covers:

```
export NAMGPU_CONFIG_SET="convection=none,nphs=1,nprecip=1,nrads=1,nradl=1,idtad=1,idtadt=1"
woof-nam adjoint-test --suite nam-default --case restart --run runs/realcloud
```

### What `nam-default` runs on in this release

- **The command.** On a nest made by `woof-nam nest` (its own configuration; `gwdflg` as it was made), set
  `NAMGPU_CONFIG_SET="convection=none,nphs=1,nprecip=1,nrads=1,nradl=1,idtad=1,idtadt=1"` and run
  `woof-nam adjoint-test --suite nam-default --case restart --run RUN --steps 1` (or `--steps 1,6` where it fits,
  below). Without the six schedule settings the door refuses before recording, naming each; with `gwdflg=true`
  over a nest made without the drag it refuses, naming the missing drag fields.
- **Shown** (forecast byte for byte the plain forecast and the released 0.2.2's own process, repeat 0 bytes, no
  gross gate 3 fail): the daytime clear start (28 x 33 x 60), 1 and 6 steps, on a 32 GB sm_120 card; 1 step
  on a 24 GB sm_89 card. On a 16 GB sm_120 card the 1-step window gives G1 and G4 0 bytes.
- **Does not fit:** 6 steps of the 28 x 33 start on a 16 GB card; 256 x 256 on a 96 GB card. The door refuses
  each by its estimate before recording and names the longest window that fits. 87 x 101 over 1 step: one whole
  gradient on a 96 GB card (card peak 64,179 MiB); on a 32 GB card at the default tapes it runs out, twice (before the idle-tape release at the smallest tape window, after it with `CUDA_ERROR_OUT_OF_MEMORY` in `adj_vsound_col`, 2,682 s in);
  with `NAMGPU_AD_TAPE_MIB=2048` it runs out too (2,648 s in, card peak 32,048 MiB), so the door refuses it on 32 GB and smaller cards.
- **Not shown:** 6 steps on a 24 GB card with the whole card (with the frames moved, the one try reached 14,586 MiB
  on a card shared with other work and ran out there; the estimate lets 8 steps through on a whole 24 GB card); any
  grid larger than 28 x 33 that fits a card; any card other than the three above.
- **Cards.** `check_card` refuses the suite by name below compute capability 8.9 (`NAMGPU_AD_UNCHECKED_CARD=1`
  runs it unchecked). At 8.9 and above it runs, on 9.0 and 10.x too, where no gate of this suite has run.
- **Memory.** The estimate's longest windows, 60 levels: 28 x 33: 5 steps on a 16 GB card, 7 on a 24 GB
  24 GB card, 10 on a 32 GB card, 52 on a 96 GB card; 87 x 101: none on 16 GB, none on 24 GB, none on 32 GB,
  13 on 96 GB. The largest square grid over 1 step: 67 x 67 (16 GB), 79 x 79 (24 GB), 93 x 93 (32 GB),
  202 x 202 (96 GB). Only the runs named above are measured; the rest is the estimate ("How large a grid fits one
  card").
- **Time.** `adjoint-test` runs the plain forecast twice, the recorded one, the gradient, the checkpoint check and
  gate 3's forecasts for every window, so it takes far longer than one gradient. Measured wall time of the whole door,
  1 Dec: 28 x 33, `--steps 1`, 16 GB card: 308 s; 28 x 33, `--steps 6`, 32 GB card: 2,704 s (45 minutes).
  One gradient alone on the 32 GB card (26 Nov): 151 s for 1 step, 635 s for 6 steps at 28 x 33. 87 x 101 over 1 step
  on a 96 GB card with the default tapes: one gradient took between 48 and 77 minutes (card peak 64,179 MiB),
  and the door needs several per window, so `adjoint-test --steps 1` there runs for hours. Plan on a few minutes a
  step at 28 x 33 and about an hour a step at 87 x 101, per gradient.

### Results of the nam-default checks

Kernel by kernel (`tools/ad_nam_default_check.py`, a real cloudy 3 km start, 28 x 33 x 60, restarted at +1 h, RTX 5070 Ti):
67 of 89 kernels pass every check (forward against the released kernel, float64 Taylor test on branch-free columns or
words, dot tests in float64 and float32, repeat, zero in), 16 are not launched by that state or have no derivative on
it, 6 fail one check: the long-wave solver and cloud optics and progcld2 (held, above), the short-wave solver
`phys_rrtm_sw_spcvrtc` (its own forward differs from the released kernel's by up to 5e-4 relative on that launch),
short-wave band 20 (its dot test and repeat fail; its adjoint gathers deterministically since), and the cloud albedo
(float32 dot test 9.7e-5 against 2e-5; float64 holds). The same table on an RTX 4090 (sm_89)
first read 63 pass, 16 not launched or with no derivative, 10 fail: those six, and four that were the check's
doing, not the kernels'. The MYJ kernel's float32 forward differed from the released kernel's in 5,980 of 449,988
values: the two are separately compiled, and under fast numerics NVRTC fuses multiply-adds in each as it sees fit,
differently per architecture (the released MYJ kernel itself gives 16,726 of 450,912 values differently on an RTX
4090 and an RTX PRO 6000 for one launch). With neither kernel contracted the two are equal word for word on both
cards, and each is the same on both cards; the check now makes that comparison when the fast builds differ. Three
long-wave bands (`rrtm_lw_taugb04`, `rrtm_lw_taugb12`, `phys_rrtm_lw_taugb15`) stopped on an illegal address in
the Taylor test: the check had moved absorber amounts below zero, and these bands index their tables by the ratio
of two amounts with only the upper side clamped, as their Fortran does. The check's directions now keep the sign
of every input; with them the three pass on an RTX PRO 6000, where one had stopped the same way, and on the
RTX 4090. The table again on the RTX 4090 with the changed check, on the launches kept from the RTX PRO 6000's
step (87 kernels; the MYJ kernel and the long-wave solver were left out, their check holds more card than that
machine leases, 15.4 GB for MYJ): 67 pass, 2 fail (the cloud albedo's float32 dot test, as on sm_120, and
short-wave band 20, below), 18 not judged (13 not launched, 3 with no derivative, 2 short-wave kernels that ran
out of card memory beside other work). Short-wave band 20's failures on every card (an illegal address; a dot
test of 1.4 and a repeat differing in 69,116 words on an RTX 5070 Ti) were the check's too: the kernel is launched
on views 78 g-points wide into a buffer 112 wide and indexes with those strides, and the check had packed the
views and sized its tangent and adjoint arrays to the packed shape, so the kernel ran past them. The check keeps
the launch's layout now, and band 20 passes it on an RTX PRO 6000 and on an RTX 4090 (its forward within 2.7e-7 of
the released kernel's, float64 dot test 3.8e-16, repeat 0 words, Taylor on 563,576 of 563,640 columns).
The short-wave solver's failure was the kernel's own: `phys_rrtm_sw_spcvrtc_{tl,ad}.cu` carried a rewritten layer
routine (a form scaled by the table value) in place of the released arithmetic, so its forward parted from the
released kernel's in 157,730 of 3,237,792 values of the first g-point's launch, and by up to 22 % of a field's
size at other g-points. The released statements are back, with the multiply-adds the released build fuses
written out; an opaque layer (table value 0 or subnormal: the released kernel divides by it and its clamp turns
the layer's NaN into 0) is taken as the released kernel gives it, with no derivative. Measured with the kernels
compiled as the forecast compiles them: on an RTX PRO 6000 the forward equals the released kernel's in all
3,237,792 values of the checked launch, and over every one of the 112 launches of a real step 14 of 362,632,704
values differ, by at most 1.2e-7; on an RTX 4090, whose build fuses differently, 1,524 values of the checked
launch differ, by at most 5.7e-07 of a field's size; float64 dot test 2.1e-15 and 4.9e-15, repeat 0 words, Taylor
on 774 of 924 columns on both. The whole step has since been checked with the two differentiated, on the daytime clear start (28 x 33 x 60,
windows of 1 and 6 steps, `woof-nam adjoint-test --suite nam-default` from the built wheel on an RTX 5090): the
recorded forecast is the plain forecast and the released 0.2.2's own process, byte for byte; two adjoint runs
give the same bytes; the 6-step window through 3 checkpoints equals the stored one; gate 3 has no gross fail
and prints one field as not first-order (PD over 6 steps). One step's adjoint took 151 s and six steps' 635 s,
with 11.4 and 12.9 GB of pool. So the short-wave path is differentiated by default, and
`NAMGPU_AD_SHORTWAVE=held` holds it as before (short-wave fluxes and heating then pass no gradient back).
On an RTX 4090 (sm_89) the whole step passes too: `woof-nam adjoint-test --suite nam-default`, 1 step, the
daytime clear start, the short-wave path differentiated, from a built wheel: the recorded forecast is the plain
forecast and the released 0.2.2's own process, byte for byte; two adjoint runs give the same bytes; gate 3 fails
nothing. The process held 15.8 GB with the shared tapes capped at 512 MiB. Since then the local arrays of the
suite's four largest column adjoints (BMJ, MYJ, the long-wave and short-wave solvers) are kept in pool memory
and not on every thread's stack: on an RTX 5090 the same one-step gradient took 13.8 GB where it took 17.8 GB
(the gradients equal to rounding: 7 of 15 arrays differ in last bits, at most 3.9e-15 of a field's largest
value). Six steps were tried on the RTX 4090 with the frames moved and did not finish: the process sat at 11 to
13 GB for 28 minutes and the card, with 10 GB of other work on it, ran out when it reached 14.6 GB. Six steps
have not been shown on a 24 GB card. So the
suite is offered on compute capability 12.0 and 8.9, and stays refused by name below 8.9, where nothing of it
has run (`NAMGPU_AD_UNCHECKED_CARD=1` lets it run there, unchecked, which is how such a gate is run). On sm_120 the short-wave solver and band 20 are differentiated (the doors say so in one line), the 13 kernels that state did not launch are refused by name if a run launches one, and the 3 with no derivative on the state (the day mask, the surface emissivity, the zero-cloud fill) pass none. The whole step on the clear start (RTX 5090), measured with the short-wave path still differentiated: the recorded
forecast is the plain forecast and the released wheel's, byte for byte; two adjoint runs give the same bytes; a
6-step window from 3 checkpoints equals the stored one; the finite differences of the forecast agree with the adjoint
to first order in the whole state, T, U, Q and SMC+SH2O over 1 and 6 steps (V, PD, STC, THS, TSKIN over 1 step);
`adjoint-test` exits 0. The adjoint is linear in the response to 4e-13. These are one card's and two starts'
results: classifier outcomes move between cards and starts.

## The two doors

```
woof-nam adjoint-test      check the adjoint against finite differences of the forecast
woof-nam sensitivity       the gradient of a forecast quantity with respect to an earlier state
```

Python: `namgpu.ad.Adjoint(ctx, driver).gradient(steps, {field: weights})` returns
`{field: gradient}` for the 15 prognostic fields (T, U, V, W, PD, Q, CW, F_ICE, F_RAIN, F_RIMEF, STC, SMC,
SH2O, THS, TSKIN), float64 host arrays; `namgpu.ad.adjoint_test(argv)` and `namgpu.ad.sensitivity(argv)` are
the doors as functions; `namgpu.ad.cases.synthetic()` and `namgpu.ad.cases.from_restart(run_dir)` build states.
The doors set `NAMGPU_MEMORY_PATH=full` themselves. From Python, set it before `namgpu` is imported
(`os.environ["NAMGPU_MEMORY_PATH"] = "full"`): otherwise, on a card where the forecast picks its small-card
memory path (it does on a 16 GB RTX 5070 Ti), the adjoint refuses the run and says to set it.

### Worked example: the built-in test state (no download; both windows and both direction sets)

```
woof-nam adjoint-test
```

builds a 32 x 32 x 60 analytic test state (a 3 km box at 38N 96W on 15 June 2025 18Z with a ridge, cloud, land,
sea and a snow patch, after 2 model steps), and checks the adjoint over windows of 1 and 6 steps. It prints
one line per gate and, per prognostic field, the finite-difference outcome; `--json receipt.json` writes every
number. It exits 0 when gates 1, 2 and 4 and the checkpoint check hold and gate 3 has no gross fail (the release
gate's rule, below), 1 otherwise, and 2 outside the covered suite; its last line says which. `--strict` also
exits 1 on the classifier's other gate-3 fails, which on these small float32 states come from the forecast's
switches and move from card to card. Then:

```
woof-nam sensitivity --steps 6 --measure 'T:12:20,12:20,55:60' --out sens
```

writes `sens/gradient.npz` (the gradient of the mean temperature in that box, lowest five levels, with respect
to each field 6 steps earlier), `sens/receipt.json` and `sens/sensitivity.png` (the lowest level of six
gradient fields, blue-white-red, each scaled to its own largest value; a look at the numbers, not a map).

### From a real forecast

```
export NAMGPU_GEOG=/path/to/WPS_GEOG     # a WPS_GEOG tree with GMTED2010 30 s (the nest's terrain and drag)
export NAMGPU_CONFIG_SET="shortwave=rrtmgp,longwave=rrtmgp,turbulence=ysu,sfc_layer=sfclayrev,land_surface=noah,microphysics=fer_hires,convection=none,gwdflg=true,nphs=1,nprecip=1,nrads=1,nradl=1,idtad=1,idtadt=1"
woof-nam nest --center 32.0,-93.0 --size-km 96 --res-km 3 --source gfs --start 2025031418 --hours 1 \
  --out runs/realcloud --keep-init --restart-every 30m
woof-nam adjoint-test --case restart --run runs/realcloud
woof-nam sensitivity --case restart --run runs/realcloud --steps 36 --checkpoints 6 --measure T --out sens
```

`woof-nam nest` stops with "no WPS_GEOG tree" until `NAMGPU_GEOG` names one. `idtad=1,idtadt=1` (advection
every step) is the configuration the results below and the release gate use; without it the nest runs the
configfile's advection cadence and its start differs from theirs.

This start is cloudy. With `--cloud-fraction live` gate 3 was a gross fail in temperature there when last
measured (1.15 to 1.17 at every size: the cloud-fraction row of **Exact against held** below), so
`adjoint-test --cloud-fraction live` is expected to end `FAIL` with exit status 1 on gate 3 alone. The default,
held, passed in the earlier runs on an RTX PRO 6000 and an RTX 5070 Ti (gpuwm 3.0.7 candidate). On an RTX 4090
(24 GB, sm_89) it fails: over 1 step the rain field (F_RAIN) misses gate 3's 5 % band, so `adjoint-test` ends
`FAIL` with exit status 1 there (**Results**, below).

Long windows keep `--checkpoints` saved states and recompute the rest (the schedule is `gpuwm.ad.revolve`,
the fewest recomputed steps for that many states).

### From PyTorch (experimental, opt-in)

gpuwm's PyTorch front (`gpuwm.ad.torch`) drives the WOOF-NAM step under `torch.autograd`: the forward is the
engine's own steps and the backward is `namgpu.ad.Adjoint`, for the covered suite (the NAM suite is refused as at
the two doors). It needs PyTorch and gpuwm 3.0.9 or newer, below 3.1, on CUDA 13; the extra `torch` installs them.
Nothing of PyTorch is imported unless the front asks for the `woof-nam` engine, so a forecast, and the two doors,
run as before.

```
pip install "recast-woof-nam[torch]"
python -m gpuwm.ad.torch.check --engine woof-nam --case synthetic --steps 1     # the front's checks, built-in state
python -m namgpu.ad.torch_check runs/realclear --steps 1 --json torch.json      # the same checks on a real restart set
python -m namgpu.ad.torch_example                                                # a parameter learned through the step
```

```python
import os
os.environ["NAMGPU_MEMORY_PATH"] = "full"            # as the doors set it
from gpuwm.ad.torch import EngineModel
model = EngineModel.from_case("woof-nam", "synthetic", inputs=("T",), steps=1)
```

`python -m namgpu.ad.torch_check RUN_DIR` takes a run folder that `woof-nam nest ... --restart-every` wrote with
`NAMGPU_CONFIG_SET` set to the covered suite (the commands of "From a real forecast" above) and runs gpuwm's own
checks of the front (`gpuwm.ad.torch.check.adapter_check`) on its newest restart set: the front's forward against
the engine's own steps from the same start, its gradient against `namgpu.ad.Adjoint.gradient` for the same weights,
two backward passes, a zero weight, and linearity in the weights. It exits 0 when every check holds, 1 when one
does not, and 2 when the front is not installed or the run is refused, saying why. `--restart NAME` picks another
restart set, `--steps 1,6` more windows, `--slots N` checkpointing. `NAMGPU_CONFIG_SET` stays set as it was for the
run: the restart set does not record it, and without it the run is refused.

Measured (3 Dec, RTX 5070 Ti, sm_120; torch 2.15.0 for CUDA 13.2, gpuwm 3.0.9): on the clear real start (28 x 33 x
60, made by `woof-nam nest` as above) over 1 step, the front's forward equals the engine's own steps (0 bytes), its
gradient equals `namgpu.ad.Adjoint.gradient` for the same weights (0 bytes), two backward passes give the same
bytes, a zero weight gives exactly zero, and the backward pass is linear in its weights to 2.6e-15; `torch_check`
exits 0 in 197 s with a card peak of 8,558 MiB. `python -m gpuwm.ad.torch.check --engine woof-nam --case synthetic
--steps 1` holds the same checks on the built-in state (0 bytes each, linear to 3.4e-14) and exits 0. The front's
own finite-difference row moves temperature and wind only (`fd_fields`): moisture and cloud moved by a tenth of
their spread leave their physical range, and the radiation refuses the step. That row is printed and not judged;
on these two states it is far from 1 (0.84, -5.3 and -31 on the real start; -0.017, -0.13 and 0.72 on the built-in
one), so it says nothing about the gradient: `woof-nam adjoint-test` is the finite-difference check.

## What is differentiated, held or approximated

- **Hand-written adjoints of every kernel the covered step launches** (110 forward kernels in six families:
  dynamics and boundaries, advection, Ferrier-Aligo microphysics and its driver, the turbulence driver with YSU
  and the surface layer, Noah and gravity-wave drag, and the RRTMGP kernels with the NAM radiation seam). Each
  restates its forward kernel's arithmetic in float64 on a per-thread tape and runs it backwards. They are
  transcriptions of the forward kernels, so a change to a forward kernel is not followed automatically:
  `namgpu/ad/signatures.json` pins every forward kernel's parameters and a CPU test fails when one changes.
- **Branches are differentiated as the forward took them.** Where the forecast switches (the YSU boundary-layer
  top level, cloud appearing or vanishing, Ferrier's table bins and freezing, Noah's snow and soil phases) the
  gradient is the one-sided derivative of the branch taken. Ties in a minimum or maximum split the gradient
  equally.
- **Held (no derivative):** the McICA random cloud masks of RRTMGP (0/1, held at the forward's draw); integer
  outputs (the boundary-layer top level, cloud flags, counters); four diagnostics with no effect on the state
  (`io_uphlcy`, `io_max_fields`, `bucket_reset`, `aer_trop_fill`) and the timing stamps.
- **Cloud fraction in radiation, the one approximation, on by default.** RRTMGP sees the in-cloud water path,
  the grid-box path divided by cloud fraction, while McICA draws cloudy subcolumns with probability cloud
  fraction; over the subcolumns the two cancel for thin cloud. With the masks held, differentiating the
  division alone gives the exact derivative of the held-mask radiation, which in near-saturated thin cloud
  (where cloud fraction moves by about 1e6 per kg/kg of water vapour) is far from what the forecast does over
  any finite change. `cloud_fraction="held"` (the default, `--cloud-fraction held`) holds cloud fraction where it
  divides the water path, like the masks: the sensitivity of radiation to cloud fraction is omitted; its
  sensitivity to cloud water, ice, snow, temperature, moisture and pressure is kept. `"live"` differentiates
  the division (the exact derivative of the held-mask radiation). On a real cloudy start the held version
  matches the forecast's finite differences in temperature over one step and the live one is about 16 % off
  (**Exact against held** and the results, below).
- **No tangent-linear model of the whole step.** Gate 2 is run kernel by kernel where a generated tangent-linear
  exists (below).
- **Precision.** The forecast runs in float32 as released; the adjoint accumulates in float64. The radiation
  adjoint replays the radiation unit's forward with the released kernels and checks, on every call, that the
  replay reproduces the forecast's cloud fraction and surface downward fluxes word for word; a gpuwm change that
  breaks that stops the run with the word counts (`RuntimeError`), rather than giving a quietly wrong gradient.
- **How far a gradient holds.** It is a derivative: it describes perturbations small enough not to move the
  switches above, and the forecast has switches that move at every size the checks can resolve. In the checks
  below no direction shows a Taylor pass (a remainder falling at rate 2 over two decades): the forecast is
  float32, and it flips boundary-layer tops and cloudy points at every perturbation size tried. Some of those
  switches are steps, not kinks: the YSU scheme (as WRF v4.6.1 writes it, and as the forecast runs it) changes
  its boundary-layer and entrainment-zone mixing by a finite amount when the boundary-layer top crosses a level
  or the entrainment factor crosses 4.6. A finite perturbation that pushes a column across such a step changes
  the forecast by an amount no derivative carries, and the share of columns that cross grows with the size of
  the perturbation, so the finite difference keeps a bias however small the size the float32 forecast allows.
  What that means for one response is in **Near-surface wind on a cloudy start** below. Over longer windows the
  switches multiply; no claim is made here past 6 steps (37.5 s).

## Exact against held

Two quantities can be held at the forecast's value in the derivative or differentiated exactly. Their
defaults differ: cloud fraction is held by default (the approximation the release gate is judged with), and
the boundary-layer top height is exact by default in `Adjoint(...)` and `woof-nam adjoint-test` (holding it is new
and experimental; `woof-nam sensitivity` chooses per window, **How long a window can be trusted**). The last column says
how small a perturbation must be before the forecast's own finite difference agrees with the exact
derivative: where that is smaller than a float32 forecast can resolve, the exact gradient is a sensitivity map
and not a predictor of finite changes.

| What | Exact | Held (an approximation) | Default | Size below which exact agrees with finite differences |
|---|---|---|---|---|
| Cloud fraction in radiation | `cloud_fraction="live"`, `--cloud-fraction live`: the division of the water path by cloud fraction is differentiated (the McICA masks stay held) | `cloud_fraction="held"`: cloud fraction is held where it divides the water path, so the sensitivity of radiation to cloud fraction is omitted | **held** | **None found.** Cloudy real start, 1 step, temperature: 1.15 to 1.17 at each of the 15 sizes from 1 to 2^-14 of the direction (RTX 5090). Smaller sizes are below what the float32 forecast resolves; radiation was not run in float64. Held, same start: first-order, 0.989 to 1.005 over the 7 largest sizes |
| YSU boundary-layer top height | `pbl_top="exact"`: the height is differentiated within the level the forecast diagnosed (the level itself is an integer and is always held) | `pbl_top="held"`, `--pbl-top held` (experimental): the height is held as well, so the sensitivity of the mixing to the height of the boundary-layer top is omitted, and the gradient of a response that is that height is zero | **exact** | **1e-4 of the direction and below, at the kernel** (the direction is 0.5 K and 0.5 m/s at size 1). The YSU forward kernel compiled in float64 on the cloudy start's captured launch matches the adjoint to 5 digits at moves of 1e-4 to 1e-6, with no column changing its level. At 1e-3, 3 of the 224 box columns change level and the ratio is 5.2; at 0.3, 122 change and it is -0.22. The float32 forecast cannot resolve 1e-4, so through the whole step no size agrees (**Near-surface wind on a cloudy start**, below) |
| McICA cloud masks; the boundary-layer top level; cloud flags; counters | none | always held (0/1 draws and integers have no derivative) | held | not applicable |

Held against finite-amplitude differences, `pbl_top`: the forecast's central difference over the adjoint's
derivative at sizes 1, 0.3 and 0.1, for box means of the lowest 10 levels at the window end on the two real
starts below. Measured by the option's author on its own build of this adjoint (RTX PRO 6000 Blackwell; the
direction sets are its receipt's `smooth_dyn` and `smooth_T`), not rerun from this package's wheel:

| Start, window | Response, direction | Exact | Held |
|---|---|---|---|
| cloudy, 1 step | T+U, `smooth_dyn` | 1.136, 1.147, 0.971 | 0.966, 0.975, 0.826 |
| cloudy, 1 step | U, `smooth_dyn` | 1.076, 1.080, 0.978 | 0.979, 0.983, 0.891 |
| cloudy, 1 step | T, `smooth_dyn` | 0.984, 0.980, 0.989 | 1.003, 0.999, 1.007 |
| cloudy, 1 step | U, `smooth_T` | -0.012, -0.133, -0.666 | -0.081, -0.913, -4.585 |
| cloudy, 6 steps | T+U, `smooth_dyn` | 0.545, 0.551, 0.514 | 0.746, 0.755, 0.704 |
| cloudy, 6 steps | U, `smooth_dyn` | -0.002, 0.030, -0.026 | -0.004, 0.082, -0.070 |
| clear, 1 step | T+U, `smooth_dyn` | 1.006, 1.012, 1.015 | 0.994, 0.999, 1.002 |
| clear, 6 steps | T+U, `smooth_dyn` | 0.993, 0.971, 0.957 | 1.024, 1.001, 0.986 |
| clear, 6 steps | U, `smooth_dyn` | 0.978, 0.927, 0.891 | 1.061, 1.006, 0.967 |

So holding the height brings the 1-step wind and temperature responses on the cloudy start to within a few per
cent at sizes 1 and 0.3 and removes the 6-step drift on the clear start. It does not make the wind response to a
temperature perturbation on the cloudy start predictable, nor any 6-step wind response there: those are limited
by the level switch itself and by cloud switches, which no held option removes.

## Experimental derivative-only options (all off by default)

(Off by default in `Adjoint(...)` and in `woof-nam adjoint-test`. One of them is not off in `woof-nam sensitivity`:
in the covered suite that door chooses the boundary-layer top, `--pbl-top auto`, unless told `held` or `exact`: it
holds the top over a window in which the forecast's boundary layer grows; **How long a window can be trusted**,
below, has the rule and the measurements behind it.)

Two options change the derivative the adjoint computes beyond the choice of cloud fraction above. Neither
changes the forecast: the engine's own kernels run every recorded step, byte for byte as with nothing
attached, whatever is set. Both are off unless asked for, and with both off the adjoint is the one described
above. They are experimental: neither is the derivative of the released step when it is on, and whether either
lengthens the window over which a gradient agrees with the forecast was not measured here. With one on,
`adjoint-test` prints gate 3 and does not judge it.

| Option | Python (`Adjoint(..., ...)`) | Command line | What it changes in the derivative |
|---|---|---|---|
| Boundary-layer top held | `pbl_top="held"` ("exact", off) | `--pbl-top held` | **An approximation: the sensitivity of YSU's mixing to the height of the boundary-layer top is omitted.** The height is held at the forecast's value after it is diagnosed, as its level always is. A second build of the YSU adjoint kernel file (`-DYSU_HOLD_HPBL`); the default build is the kernel without the option. YSU has no tangent-linear in this package, so the option has no dot test. |
| Interpolated rain tables | `microphysics_table_width=W` (bins; 0.0, off) | `--microphysics-table-width W` | Ferrier-Aligo reads its rain tables (mass, fall speed, accretion, ventilation) at an integer bin of the rain mean diameter, a staircase. With W > 0 the derivative interpolates linearly between bins W apart around the continuous index, so it sees a slope across a bin. The adjoint of `fer_hires` becomes a second kernel (`fer_hires_reg.cu`). |

The second kernel is one source compiled twice through NVRTC with the forward kernels' options: the
adjoint, and with `-DAD_TL_MODE` its tangent-linear, so the two are built to be each other's transpose.
`woof-nam adjoint-test` with a width on runs their dot test (`G2_regularised`): on the first launch of the
kernel in a step from the test state, the tangent-linear's outputs and inputs are found by running it, the
direction is drawn on the inputs and the weights on the outputs, and `<TL t, w>` is compared with `<t, AD w>`
in float64 (1e-12). G1, G4 and the checkpoint check are judged as without the options; G3 is printed but not
judged.

```python
from namgpu.ad import Adjoint
ad = Adjoint(ctx, drv, microphysics_table_width=1.0, pbl_top="held")
```

What was checked when the rain-table option was added, on the built-in 32 x 32 x 60 state (2 steps of
spin-up), from installed wheels of that branch, with the released recast-woof-nam 0.2.2 and gpuwm 3.0.6 as the
reference install, CuPy 14.2.0, NVRTC 13.4, one RTX PRO 6000 Blackwell (a third of the card). The first column
is cloud fraction held against live (the code of both is unchanged since; only which one is the default was
put back):

| Check | `cloud_fraction` held | `microphysics_table_width` 1 |
|---|---|---|
| G1: recorded forecast against the plain forecast, 1 and 6 steps, 18 fields; reruns | 0 B; 0 B | 0 B; 0 B |
| G1: the same windows in the released install's own process | same bytes | same bytes |
| Recorded end states against the branch without the options, 1 and 6 steps and 6 through 3 checkpoints | 0 B | 0 B |
| Dot test of the option's kernel, float64 | not tested: it acts in the radiation unit's adjoint, which has no tangent-linear in this package | `fer_hires`: 4.5e-16 to 5.2e-15 relative over three seeds at each of widths 0.5, 1 and 2 (at most 1.2e-16 of the size of the summed terms) |
| G4: repeat; zero in | 0 B; 0 words | 0 B; 0 words |
| Checkpoints (3 slots), 6 steps | 0 B | 0 B |
| Does the option act? 6-step gradient against the exact one | 2,332,498 bytes differ | 1,749,104 bytes differ |

With the width off, the gradients and end states of 1 and 6 steps and of 6 steps through 3 checkpoints equal
the branch without the options byte for byte (99 arrays), with cloud fraction live and with it held. That was
measured with the tape table the column adjoints had then, one for a whole launch. The table each block keeps
(**Memory and time**, below) is other machine code for the same arithmetic, and the kernels are compiled with
FMA contraction on, so it moved last bits: on the built-in state (RTX PRO 6000 Blackwell, NVRTC 13.5), 78 of
90 gradient arrays differ from that branch's, by at most 8.5e-14 of the array's largest value, with no value
zero in one and not in the other. Compiled without contraction the two give the same bytes in all 90, and so
does this package with the earlier table put back (measured before the column adjoints ran in ranges).

`pbl_top="held"` was added after that table. Its author's checks, on its own build of this adjoint and the
cloudy real start (RTX PRO 6000 Blackwell): the recorded forecast against the released 0.2.2's own process, 0 of
400 arrays differ over 1 and 6 steps; repeat 0 bytes; zero in, 0 nonzero words; 0 nonfinite words. From this
package's wheel the release gate runs one leg with it on (**Release cut**, below) and judges gates 1 and 4 and
the checkpoints there. With it off the session runs the build of the YSU adjoint that has no line of the
option, and `pbl_top="exact"` named gives the default's gradients byte for byte: 45 arrays at the release cut
(1 and 6 steps and 6 steps through 3 checkpoints, built-in state), and a test in `tests/test_ad_gpu.py`. It has
no dot test (YSU has no tangent-linear here).

`--tracer-sqrt-floor F` (`tracer_sqrt_floor`, kg/kg; default 0, off; experimental). The second advection pass
carries each tracer as its square root (`adv2_q2_mid_col`, `s1 = sqrt(s)`). The exact derivative, `1 / (2
sqrt(s))`, has no bound where a tracer is near zero, as cloud water is at a cloud's edge, and over a window of
minutes that is what grows on a cloudy start (**How long a window can be trusted**, below). With a floor the
derivative uses `1 / (2 sqrt(max(s, F)))`: exact where the tracer is at least F, bounded below it. It is a
second kernel compiled from one source in two builds, the adjoint and with `-DAD_TL_MODE` its tangent-linear
(dot test 1.3e-15 at F = 1e-4, float64); with F = 0 the session uses the plain adjoint and that file is not
loaded. The forecast is untouched. A gradient with the floor on is a regularised derivative, not the forecast's:
where a tracer is below F its sensitivity is damped at every step, so read the gradients of cloud water and of
water vapour aloft with that in mind. `adjoint-test` prints gate 3 with it on and does not judge it. It is
accepted in the `nam-default` suite too (both suites share the kernel; one-step `adjoint-test` runs with it
pass there on a clear and on a cloudy start, RTX PRO 6000, gate 1 against the released 0.2.2's process and the
option's own dot test, 1.1e-15 and 1.3e-15), where no window has been measured against the forecast. Measured
value to start from: 3e-5.

Not offered:
- **A smoothed YSU boundary-layer top** (`pbl_top_width` in the source archive; `pbl_top="held"` above is not
  this: it drops a term and smooths nothing). Its single-source
  tangent-linear and adjoint, run the same way on the built-in state, agree to 8.9e-12, 1.0e-12 and 1.2e-13
  relative over three seeds (at most 9.1e-14 of the size of the summed terms), against the 1e-12 the float64
  dot test asks. The result is the same at widths 0.5, 2 and 4, and input by input the same at width 0, where
  that adjoint equals the plain YSU adjoint byte for byte: the miss is in the YSU pair, not in the smoothing.
  It is refused until the two agree within the tolerance.
- **The faster float32 adjoint back end** of the same archive. It runs on a compiled tape library loaded at run
  time, which a pip install on a user's machine cannot provide; no parity test with this adjoint was run.
On the built-in state the G3 outcomes with cloud fraction held equal those with it live to three digits (the
state has little thin cloud); the difference shows on a real cloudy start (above).


Rerun: `woof-nam adjoint-test --steps 1,6 --directions smooth --microphysics-table-width 1 --reference-python PY`
(and `--pbl-top held`), PY the python of a venv with the released wheel.

## How long a window can be trusted

A gradient is the derivative of the forecast along the branches it took. Whether it also says what the forecast
does when the start is moved by a real amount depends on the weather and on the length of the window. Measured
on real 3 km nests from GFS 2025-03-14 18Z, restarted at +2 h (20Z, mid-afternoon), `woof-nam sensitivity
--measure T:<a box of 30 km, lowest 10 levels>`, the gradient it wrote against the forecast's own central
differences (RTX PRO 6000, float32 forecast, dt 6.25 s; `sens_fd.py` beside the release records). "Along the
gradient": temperature moved along its own gradient, largest move 0.5 K, at that size, 1/8 and 1/64 of it.
"Box": the box itself warmed by 0.5 K, 0.06 K and 0.008 K. The figures are forecast change over gradient.

| Start | Window | Along the gradient | Box warmed | Largest gradient of T | What the lowest-level picture shows |
|---|---|---|---|---|---|
| cloudy, 96 km (28 x 33) | 36 steps, 3.75 min | 0.982, 0.992, 0.992 | 0.996, 0.992, 0.999 | 1.2e-3 | the box and its surroundings |
| cloudy, 300 km (87 x 101) | 36 steps | 0.976, 0.998, 0.998 | 0.968, 0.997, 0.999 | 1.5e-4 | the same |
| cloudy, 96 km | 96 steps, 10 min | **0.711, 0.710, 0.735** (the lowest 20 levels alone 0.97; levels 21 to 40 alone 0.15) | 1.002, 0.993, 0.992 | 1.3e-2 | the box in T; point spikes in Q, wind and pressure (three columns at cloud level hold a quarter of the T gradient) |
| cloudy, 96 km | 288 steps, 30 min | **0.0000 to 0.0005** | 1.41, 1.36, 1.40 | 9.6 | two point spikes and nothing else |
| cloudy, 96 km | 576 steps, 60 min | **0.0000** | 0.0001 | 1,738 | point spikes |
| clear, 96 km | 96 steps, 10 min | 0.995, 0.996, 0.995 | 1.007, 0.999, 0.998 | 8.8e-4 | the box |
| clear, 96 km | 288 steps, 30 min | 0.921, 0.968, 0.952 | not resolved (the box mean no longer answers to the box) | 1.3e-3 | bands across the box |
| clear, 96 km (RTX 5090) | 576 steps, 60 min | 0.847, 0.912, 0.942 | 0.964, 0.967, 0.868 | 9.5e-4 | - |

So, with the exact derivative: **on a clear start the gradient holds to 30 minutes within about 8 % and to 60
within about 15 %; on a start with convective cloud it holds for about 4 minutes, has spikes the forecast does
not follow after 10, and is of no use at 30 minutes and beyond.** There the largest gradient value grows about
tenfold every 6 to 13 minutes of window. It is the same from both sides and at every size the float32 forecast
resolves, so it is not a single switch, and `--pbl-top held` does not change it (0.71 again at 96 steps). The
growth comes through the square-root transform of the tracer advection at cloud edges: flooring that one
derivative removes it.

**With `--tracer-sqrt-floor`** (above), the same cloudy 20Z start, RTX 5090, at the largest move and 1/8 of it
(temperature, water vapour and cloud water each moved along its own gradient; the last two by at most a tenth
of their value):

| Window | Floor | T along its gradient | Box warmed | Q along its gradient | CW along its gradient | Largest gradient of T |
|---|---|---|---|---|---|---|
| 288 steps, 30 min | 0 | 0.000, 0.000 | 0.612, 0.576 | 0.000, 0.000 | 0.000, -0.002 | 6.1 |
| | **3e-5** | **0.915, 0.945** | 1.072, 1.007 | 0.910, 1.103 | 0.979, 0.558 | 2.9e-3 |
| | 1e-4 | 0.861, 0.887 | 1.098, 1.032 | 0.966, 1.107 | 1.047, 1.447 | 3.0e-3 |
| 576 steps, 60 min | 3e-5 | 0.397, 0.411 | 1.816, -1.214 | 0.422, 0.568 | 0.102, -2.923 | 8.2e-3 |
| | 1e-4 | 0.410, 0.180 | 0.545, -0.364 | 0.700, 0.681 | -1.105, 6.380 | 8.6e-3 |

The option's author measured the same response with temperature along its gradient on two other cards: at 96
steps 0.977 to 0.989 (RTX PRO 6000) and 0.971 to 0.982 (RTX 4090); at 288 steps 0.937 to 0.960 and 0.960 to
0.993; at 576 steps 0.682 to 0.783 and 0.637, 0.850, -0.556, with the warmed box between 2.0 and -21. On the
clear start the floor changes nothing (0.994 at 96 steps and 0.92 to 0.97 at 288, with and without it).

**So with the floor at 3e-5 a temperature gradient on that cloudy start holds for 30 minutes within about 10 %
on three cards, where the exact derivative held for 4 minutes; at 60 minutes it does not hold on any of them
(0.4 to 0.85, and the warmed box changes sign with the size).** The gradient of cloud water itself is the least
sure at 30 minutes (0.56 to 1.45 at the smaller move). 3e-5 did better than 1e-4 at 30 minutes on every card.
The door does not choose the floor or shorten a window: on a cloudy start ask for it, keep the window to 30
minutes, and read `gradient_max_abs` in `receipt.json` against a shorter window's.

Longer windows and other starts of the same day (`woof-nam sensitivity --pbl-top exact`, the same box and measure;
the largest move and 1/8 of it):

| Start (96 km nest, forecast from 18Z) | Window | Floor | T along its gradient | Box warmed | Q along its gradient | Card |
|---|---|---|---|---|---|---|
| clear, 19Z (no cloud water in any column) | 1,152 steps, 2 h (ends at the 21Z boundary read) | 0 | 0.605, 0.540 | 1.29, 2.14 | 0.495, 0.421 | RTX 5070 Ti |
| | 1,440 steps, 2 h 30 (crosses the 21Z read) | 0 | 0.519, 0.505 | 0.386, 0.557 | 0.576, 0.537 | RTX 5070 Ti |
| the cloudy nest later, 22Z (cloud water in 16 % of columns; 38 % at 20Z) | 576 steps, 60 min | 3e-5 | 0.935, 0.926 | 0.921, 1.014 | 0.723, 0.774 | RTX 5090 |
| | | 1e-4 | 0.935, 0.929 | 0.918, 1.011 | 0.773, 0.769 | RTX 5090 |
| | 1,152 steps, 2 h (ends at the 00Z read) | 3e-5 | **0.977, 1.007** | 1.140, 1.081 | 0.618, 0.773 | RTX 5070 Ti |
| | | 1e-4 | 0.989, 1.010 | 1.060, 1.005 | 0.731, 0.878 | RTX 5070 Ti |

**With `--pbl-top held`** (the YSU boundary-layer top height held in the derivative, as its level always is; the
choice of `woof-nam sensitivity` in the covered suite where the boundary layer grows), the same starts, box and measure, RTX 5090; the largest
move and 1/8 of it:

| Start | Window | Floor | T along its gradient | Box warmed | Q along its gradient |
|---|---|---|---|---|---|
| clear, 19Z | 288 steps, 30 min | 0 | 1.013, 1.020 | 0.835, 0.887 | 1.027, 1.002 |
| | 576 steps, 60 min | 0 | 1.069, 1.060 | 1.129, 1.171 | 1.174, 1.212 |
| | 1,152 steps, 2 h | 0 | **1.094, 1.031** (one-sided 1.02 and 1.17; 1.10 and 0.97) | 1.12, 1.85 (not resolved: one-sided -0.27 and 2.51) | 0.901, 0.751 |
| | 1,728 steps, 3 h (crosses the 21Z read) | 0 | 0.840, 0.965 | 1.49, 2.67 (not resolved) | 0.880, 1.141 |
| cloudy, 20Z (cloud water in 38 % of columns) | 288 steps, 30 min | 3e-5 | 0.965, 1.002 | 1.070, 1.036 | 0.940, 1.134 |
| | 576 steps, 60 min | 3e-5 | 0.812, 0.924 | 0.44, 1.17 (not resolved) | 0.826, 0.662 |
| the cloudy nest later, 22Z (16 %) | 1,152 steps, 2 h | 3e-5 | 0.904, 0.854 | 1.213, 1.240 | 0.393, 0.531 |

**So how long a window can be trusted, temperature along its gradient, against the forecast's own differences:**

| Start | `--pbl-top exact` | `--pbl-top held` |
|---|---|---|
| clear daytime (19Z) | 30 min within 8 %, 60 min within 15 %, **2 h: no** (0.54 to 0.60) | 30 min within 2 %, 60 min within 7 %, **2 h within 10 %**, 3 h within 16 % |
| cloudy afternoon (20Z), floor 3e-5 | 30 min within 9 %, **60 min: no** (0.40) | 30 min within 4 %, 60 min within 19 % |
| the same nest at 22Z, floor 3e-5 | 60 min within 8 %, 2 h within 3 % | 2 h within 15 % |

Held is as close or closer in every pair but the last, and it is what turns the clear two-hour window from half the
forecast's response into the forecast's response; it gives up about a tenth on the 22Z two-hour window, and the
water-vapour gradient there is off by half with it (0.39, 0.53; 0.62, 0.77 with exact).

**What tells the two apart is whether the boundary layer grows through the window**, the cause below. The plain
forecast's YSU boundary-layer top in the measured box, read every 15 minutes (the share of the box's columns
whose top rose since the read before, averaged over the window's reads):

| Window | Share of column-reads whose top rose | The closer one |
|---|---|---|
| clear 19Z, 30 min / 60 min / 2 h / 3 h | 0.73 / 0.83 / 0.90 / 0.87 (it rises at every read to 21:30Z, then falls) | held |
| cloudy 20Z, 30 min / 60 min | 0.83 / 0.83 | held |
| the same nest at 22Z, 2 h | 0.15 (it falls for an hour, the surface heat flux changes sign near 23:15Z, the top jumps and falls) | exact |

So `woof-nam sensitivity` in the covered suite takes `--pbl-top auto` unless told `held` or `exact`: it runs the
plain forecast over the window first (nothing recorded; about 10 s for 2 hours on the 96 km nest on an RTX 4090),
puts the state back, and holds the top when it rose in more than half of the column-reads, keeping exact
otherwise. Every threshold between 0.15 and 0.73 picks the closer of the two on every window measured; a CPU test
(`tests/test_ad_regularised_cpu.py`) holds this table. The door prints the choice and the share in its first line,
and `receipt.json` records `pbl_top_option`, the chosen `regularisation.pbl_top` and `pbl_top_rule` (the share at
each read). Where no window was measured, at night or under a decaying layer, the rule keeps exact, the
derivative of the branch the forecast took. `woof-nam adjoint-test` and `Adjoint(...)` keep `exact`, which is
what the gates prove. The warmed box is the less sure direction past an hour on the
clear start: its two one-sided differences disagree, so the forecast does not resolve it at these sizes.
**Why the two-hour picture on that nest is grid-scale, and what it can be read for.** The lowest-level picture of
the clear two-hour gradient alternates from row to row, with either option. The cause is the nest, not the
derivative: the mean wind over the box is 17.5 m/s from the south (u about 0); the nest blends the boundary
file's values into its 5 outer rows at every step, and the box (rows 11 to 21 of 33) starts entering that zone
after 17 minutes and is all in it after 49. From then on the box's air has come in through the lateral boundary,
whose values pass no gradient back. The lowest ten levels' temperature gradient summed over
the nest says so: **0.30 at 30 minutes** (65 % of its weight south of the box: the box carried upwind, the
picture's solid band) and **0.0009 at 2 hours** (its positive and negative values cancel to 4 % of their summed
size). At 2 hours the box no longer depends on the nest's start at any large scale; what stays inside is the
discrete model's own response to row-to-row patterns, which the forecast confirms along the gradient (1.00 to
1.10 on an RTX 4090 and an RTX 5090) and which says nothing about where. So on such a window read the gradient
along itself, not the map. `woof-nam sensitivity` now says so before it records: from the plain forecast it runs
over the window it takes the mean wind over the measured points and the time that wind needs to carry the whole
box into the boundary zone on the upwind side; when the window is longer it prints one line with those minutes,
and it records `upwind_reach` in `receipt.json` either way. A map of a long window needs a nest that reaches at least the wind times the window upwind of
the box (here about 130 km south of it for 2 hours: the 300 km nest, 87 x 101, or larger), or the window kept
under the minutes the door prints.

**The two-row bands, and the part of the map to read.** Inside the box's own rows the lowest-level picture keeps
bands that alternate from row to row, at 30 minutes as at 2 hours. They are not the sharp edges of the box: with the
box's edges smoothed (a Gaussian of 2 cells) the share of the temperature gradient's squared size in two-cell
patterns is 0.44 at 30 minutes (0.47 with sharp edges) and 0.91 at 2 hours (0.80). They are the discrete model's own
response, mostly a two-row pattern in y: split the 30-minute gradient into a smooth part (a 1-2-1 filter applied
twice in each direction) and the rest, and the forecast confirms each part along itself (smooth 1.013 and 1.010 at
perturbations of 1 and 1/8 of the direction, grid-scale 1.009 and 1.031); at 2 hours the smooth part holds within
2 to 7 % (0.982, 1.067). So the smooth part is the map to read; the bands say nothing about where. The bands grow as
the box's upwind air comes from the boundary zone: over 45 minutes the central box (rows 11 to 21, whose upwind air
is in the zone after 17 minutes) has 0.84 of its gradient in two-cell patterns, a box in the north (rows 21 to 31,
63 km from the southern edge) 0.18, and both parts of both boxes hold against the forecast within 1 to 5 %. Measured
on the clear 19Z start of the 96 km nest on a 16 GB card of compute capability 12.0.

On the 300 km nest (87 x 101) the same two-hour window keeps the box's air inside the nest: the door prints no reach
line, the gradient summed over the nest is 0.249 (0.0009 on the 96 km nest) with 89 % of its weight south of the
box, and temperature along the gradient holds (0.957, 1.019): there the two-hour map is readable. Water vapour along
the same gradient does not hold over two hours (0.349, 0.783).

Why the exact derivative is twice the forecast's response on a clear day at two hours, with its kernel right
(above: it matches the forward kernel to 5 digits at small moves): in a growing daytime boundary layer the top's
level steps up through the window. Within a level the height follows the profile smoothly and steeply; at each
step of the level the mixing jumps back. The exact derivative is the slope inside one level. A real move of the
start, over 1,152 steps and 924 columns, crosses many of those steps and follows the mean slope, which is about
half: the forecast's response was the same fraction of the exact gradient at both sizes and for both signs. With
the height held the derivative carries neither the steep slope nor the jumps. (The option's author found the
cause; its own figures on an RTX PRO 6000 at 2 h, 1.02 to 1.14 along the temperature gradient, agree with these.)
It is not the boundary read: the window that ends at the read shows it as much as the one that crosses it. On a
cloudy afternoon start the floor is still needed, and 60 minutes is the edge with both options together.

**A window may cross a lateral-boundary read.** A nest fed from boundary files reads the next file every 3 hours
of forecast (1,728 steps at 3 km). That step has an adjoint: the file's values replace the boundary strips, so
nothing of the strips' earlier values passes back through it. `woof-nam adjoint-test` from a restart set two
steps before the 21Z read, with windows of 1 and 6 steps, the second across the read (the cloudy 96 km nest,
RTX 5070 Ti): the recorded forecast is the plain forecast and the released 0.2.2's own process, byte for byte;
two adjoint runs give the same bytes; 6 steps through 3 checkpoints equal the stored window; gate 3 has no gross
fail. The same door passes on a clear start on an RTX PRO 6000 (without the released-process leg there). A
window is refused before anything is recorded only when a boundary file it would read is not on disk, naming
the file and the longest window that fits. A forecast keeps the boundary files of its own hours, so a window
from the 22Z restart of a 6-hour forecast from 18Z fits 2 hours and is refused past 00Z (`boco.0006`).

## Memory and time

Measured on an RTX 5090 (32 GB), recast-woof-nam with this adjoint, the gpuwm 3.0.7 candidate, CuPy 14.2.0,
NVRTC 13.5:

| | 32 x 32 x 60 analytic, 1 step | 28 x 33 x 60 real start, 6 steps |
|---|---|---|
| launches recorded | 189 | 1,137 |
| step tape (copies of launch arguments) | about 0.2 GB | about 0.2 GB per step reversed |
| CuPy memory pool, peak | 5.9 GB | 7.0 GB |
| card memory of the process, peak (the whole `adjoint-test`) | 21 to 23 GiB | 21 to 23 GiB |

The numbers of this paragraph were measured before the Ferrier-Aligo adjoint's frames moved into the pool: then
that kernel kept a 53,792-byte frame on each thread's stack, and the CUDA driver reserved it for every thread the
card can hold at once (261,120 on an RTX 5090: 13.1 GB), whatever the grid. Measured on an RTX 5090 with the
release gate's cloudy start: the door's process held 15.9 GB before the move (1 step, tapes capped at 2 GiB) and
10.4 GB after it (1 and 6 steps, pool peak 2.3 GiB, tapes capped at 1 GiB). That is about 5 GiB less, not 13:
the driver still reserves for the largest frame left among the other column adjoints, which has not been
measured apart. On an RTX 5070 Ti (16 GB), the
release gate's run below: the built-in state's `adjoint-test` (1 and 6 steps, with the reference-process leg)
took 476 s on a fresh install, most of it compiling the kernels through NVRTC, and 93 s run again; pool peak 5.9
and 7.1 GB, card memory of the process at most 13,962 MiB. Each real start's took 63 to 81 s, pool peak 5.8 and
7.0 GB, card memory at most 12,702 MiB.

The column adjoints keep one tape per thread. Each block of a launch keeps its threads' tape table in shared
memory, indexed by the thread's index inside the block (at most 1,024, the CUDA limit), so the number of
threads in a launch has no limit of its own; what limits a grid is the card memory its tapes take (a thread's
tape is 256 KiB or more).

The Ferrier-Aligo adjoint's tape is 131,072 nodes (4 MiB) for every column: 4.3 GB at 32 x 32 (most of the pool
peak above), 256 GiB at 256 x 256. A column adjoint whose tapes would take more than the tape budget runs in
ranges of columns, one after another, on the same tape buffers. The budget is half of the card memory free for
the tapes when the launch starts (the card's free memory and the pool's free blocks, within
`CUPY_GPU_MEMORY_LIMIT` when that is set), at most a quarter of the card and at least 256 MiB;
`NAMGPU_AD_TAPE_MIB` sets it. The columns are independent, so ranges give the same gradient as one launch, byte
for byte: on an RTX PRO 6000, the built-in state's 180 gradient arrays (cloud fraction live and held, the
boundary-layer top exact and held, 1 step, 6 steps and 6 steps through 3 checkpoints) are the same with
`NAMGPU_AD_TAPE_MIB=512` (Ferrier-Aligo in 8 ranges, YSU in 4) as without ranges.

On an RTX PRO 6000 (96 GB) a real 256 x 256 x 60 start (65,536 columns: a 3 km nest at 32.0N 93.0W from GFS
2025-03-14 18Z, run 1 h in the covered suite by the released 0.2.2, restarted at step 576) took the 1-step
`adjoint-test` in 241 s: the adjoint 12.3 s over 192 launches of 94 kernels, step tape peak 11.4 GB, pool peak
37.6 GB, about 54 GB of card memory for the process (by the rule above, 15.5 GB of it the Ferrier-Aligo frames
on that card's 188 multiprocessors). G1 0 bytes in the process and the released one, G2 1.5e-15, G4 0 bytes;
along smooth directions the whole state, T, U, V, W, PD, Q, STC and SMC+SH2O are first-order (the whole state
0.94 to 1.00 at the eight largest sizes), F_RAIN (1.02 to 1.10) and THS (0.93 to 0.99) classifier fails, none
gross. Longer windows at this size were not run.

### How large a grid fits one card

Measured windows (RTX PRO 6000 unless named; the pool is CuPy's memory pool at its peak, to which the
Ferrier-Aligo frames of the card were added when these ran: 14.5 GiB on an RTX PRO 6000, 13.1 on an RTX 5090,
9.8 on an RTX 4090; the frames have since moved into the pool, and the estimate below still counts them, so it
is conservative, by about 5 GiB on an RTX 5090 as measured, until it is fitted again):

| Suite | Grid | Columns | Window | Pool peak | Result |
|---|---|---|---|---|---|
| covered | 28 x 33 x 60 | 924 | 1 step; 6 steps, every state kept | 5.4; 6.6 GiB (before ranges: 3.6 GiB of it Ferrier-Aligo tapes) | fits |
| covered | 87 x 101 x 60 | 8,787 | 1 step; 6 steps, every state kept | 10.1; 12.1 GiB with the tapes capped at 4 GiB (`NAMGPU_AD_TAPE_MIB=4096`); the copies of one step's launch arguments 1.5 GiB | fits: `adjoint-test --steps 1,6` exits 0 (G1, G4 and 3 checkpoints 0 bytes, no gross fail), 930 s |
| covered | 256 x 256 x 60 | 65,536 | 1 step | 35.0 GiB; one step's copies 10.6 GiB | fits (above) |
| nam-default | 28 x 33 x 60 | 924 | 1 step; 6 steps, every state kept | 7.5; 9.8 GiB (RTX 5090) | fits |
| nam-default | 28 x 33 x 60 | 924 | `adjoint-test --steps 1,6`, 16 GB card 16 GB | 1 step: G1 and G4 0 bytes (card peak 14,998 MiB); 6 steps: out of memory at 13.24 GB of a 13.55 GB pool, card peak 15,800 MiB | 1 step fits a 16 GB card; 6 steps do not |
| nam-default | 87 x 101 x 60 | 8,787 | `adjoint-test --steps 1`, 32 GB card 32 GB, default tapes, before idle tapes were handed back | out of memory at the smallest tape window (28.8 GB of a 30.5 GB pool), card peak 32,054 MiB | ran out; with the idle-tape release ran out again (`adj_vsound_col`); with `NAMGPU_AD_TAPE_MIB=2048` it ran out too |
| nam-default | 87 x 101 x 60 | 8,787 | `adjoint-test --steps 1`, 96 GB card 96 GB, default tapes | one whole gradient recorded and reversed (48 to 77 minutes), card peak 64,179 MiB; stopped in the second gradient at the box's end | the gradient fits |
| nam-default | 256 x 256 x 60 | 65,536 | 1 step | ran out at 97.9 GB | does not fit a 96 GB card |

From those, `namgpu.ad.sizes` estimates a window before it is recorded: the frames, 3.5 GiB that do not grow
with the grid, 312 KiB a column for one step (170 KiB of it the copies of that step's launch arguments), 0.2
GiB and 22 KiB a column for each further saved state, and 170 KiB a column for each further step kept on one
tape (gate 1 of `adjoint-test` records a whole window on one tape). A grid whose estimate is past the card is
refused before anything is recorded, naming the grid, the card and the largest square grid the estimate lets
through; `NAMGPU_AD_ALLOW_LARGE=1` runs it anyway. The largest square grids by that estimate, 60 levels:

| Card | covered, 1 step | covered, 6 steps, 3 checkpoints | covered, 6 steps, every state kept | covered, `adjoint-test --steps 6` (6 steps on one tape) | nam-default, 1 step |
|---|---|---|---|---|---|
| 96 GB card | 509 x 509 | 476 x 476 | 436 x 436 | 264 x 264 | 202 x 202 |
| 32 GB card | 224 x 224 | 207 x 207 | 186 x 186 | 116 x 116 | 93 x 93 |
| 24 GB card | 186 x 186 | 171 x 171 | 152 x 152 | 96 x 96 | 79 x 79 |
| 16 GB card | - | - | - | - | 67 x 67 |

**Only the rows of the first table are measured.** The covered numbers above 256 x 256 are a straight line
through three runs, up to four times the largest of them in columns. The nam-default numbers are a bound, not
a fit: the 87 x 101 run that ran out on a 32 GB card at the default tapes and with the tapes capped at 2 GiB fixes the
least a column can cost (2,020 KiB), and the 6-step 28 x 33 run that ran out on
a 16 GB card the least a further step on one tape adds (1,120 MiB and 480 KiB a column), so both are refused and
every run that fit still passes. 87 x 101 over 1 step is refused on a 32 GB card: it ran out there at both tape settings. `adjoint-test` sizes the longest window asked for (the
larger of gate 1's steps on one tape and the checkpoint check's states) and names the longest that fits. The 12 km parent grid (954 x 835 x
60, 796,590 columns) is estimated at 255 GiB for one covered step and is refused on every single card. **The
parent grid's adjoint is not part of 0.3.0.** One step's saved launch arguments alone are about 137 GiB there, so
two cards do not hold it either; what would bring it in is keeping a step's launch record on the host (or
recomputing the step in sections from checkpoints inside it) together with the column ranges the nests already
use, or splitting the parent's columns over two or more cards.

## The checks, and what they found

`woof-nam adjoint-test` runs these on the state it is given (gpuwm's one definition, `gpuwm.ad.gates`):

- **G1, forward identity.** The forecast recorded on the tape is the plain forecast, byte for byte, in all 18
  output fields after each window; reruns from the saved start are byte-identical; with `--reference-python`
  the same windows run in another install (for example the released wheel) in its own process give the same
  bytes.
- **G2, tangent-linear against adjoint.** For `dyn_pgforce_pgf` (pressure gradient), a tangent-linear generated
  from the forward file by gpuwm's `cuda-ad-gen` (`tools/ad_regen.py`, `namgpu/ad/tangent/`) is compared with the
  hand-written adjoint on a launch captured from a real step: `<TL dx, w>` against `<dx, AD w>`, float64.
  For the other kernels the generator's output does not compile yet (array views read after a write, and
  arithmetic on in-out views) or is refused (the surface layer and YSU cast to double); they have no G2.
- **G3, finite differences.** For the whole state (ALL), each prognostic field alone, and soil water as a whole
  (SMC+SH2O), along smooth directions (waves) and point directions (noise at every point), at 15 sizes from 1 to
  2^-14 of the direction fixed in advance, finite differences of the forecast without the adjoint against the
  adjoint's directional derivative. Outcomes: Taylor (the remainder falls at rate 2 over two decades),
  first-order (within 2 % of 1 at consecutive sizes spanning at least a decade, which in these halvings is five
  sizes or more, the difference itself steady), not judgeable (the forecast's own difference varies by more
  than 5 % at every window; the receipt counts the switches that flipped at each size: boundary-layer top
  levels, cloud flags, cloudy points), independent (the response does not depend on the field within the
  window: every perturbed forecast gives exactly the same response, and the adjoint is exactly zero), fail
  (anything else). Soil water is moved as a soil state: SMC is the total and SH2O its liquid part, so where the
  soil holds no ice both take the same increment, and each moves alone only where the soil holds more ice than
  Noah's frozen-soil switch (`sh2o + 0.0005 < smc`) plus the increment. SH2O moved alone where it equals SMC
  leaves the valid state for one sign (liquid above the total) and crosses that switch for the other; the
  clear-sky start, whose soil holds no ice in any of its 3,696 soil words, failed that way before this rule.
  There, SMC and SH2O alone have no direction and SMC+SH2O carries the soil-water check.
- **G4.** Two adjoint runs give the same bytes; a zero response gives exactly zero.
- **Checkpoints.** A window reversed from 3 saved states equals the window with every state kept, byte for byte.

The doors also name a **gross** gate-3 fail: a fail with no three consecutive sizes where the forecast's central
difference is within 5 % of the adjoint's derivative, the 5 % taken of the summed terms of g.d and not of their
net. The terms g_i d_i are added up inside each column, over its fields and levels, and the absolute values of
the column sums are added up; the net g.d is the same sum without the absolute values, and a direction of waves
or noise cancels in it. On the clear start below, surface potential temperature along smooth waves has a net of
2.7 % of its summed column terms, so the 0.18 % by which the forecast parts from the adjoint there is 6.6 % of
the net: as a ratio to the net, the verdict followed how far a direction cancels.

Measured over the summed terms (RTX PRO 6000, float32 forecast): the largest band a "fail" of the default
derivative needs is 2.2 % (rain fraction along smooth waves on a real 256 x 256 start; 1.5 % on a real 87 x 101
one, both over 1 step; 1.1 % for Q on the cloudy start below, 0.3 % on the clear start and on the built-in
state, over 1 and 6 steps). The one known case of a derivative off by a steady fraction, `--cloud-fraction live`
on the cloudy start (T 1.15 to 1.16 as a ratio), needs 7.8 % (T), 10.1 % (whole state) and 11.4 % (Q) to pass.
The band, 5 %, lies between 2.2 % and 7.8 %. On an RTX 4090 the cloudy start's rain over 1 step needs 5.41 %,
inside that gap, so there the 5 % band calls a fail of the default derivative gross (**Results**, below). As ratios to the net the same two groups are 6.6 % and 15.8 %;
summed point by point they are 2.1 % and 3.5 %; the column is the level of summing that tells them apart best.

Why the forecast parts at all with the derivative right: it crosses its own switches. On the cloudy start over
1 step, surface potential temperature along smooth waves gave ratios of 0.966, 0.910, 0.961 and 0.955 at the
four largest sizes while 68, 45, 29 and 13 of 924 columns changed a switch (boundary-layer top level, cloud
flag, cloudy point), and 1.007, 0.999, 0.995 and 0.996 along the same direction with those columns left out.
Each receipt carries, for every direction, the ratio, the summed terms at five levels of summing and the
departure size by size. G3's response spreads its weights over every level and field, so a response that one
scheme's steps dominate can part from the finite differences while G3 holds; the next section is such a case.

### Near-surface wind on a cloudy start

The response: the mean of U over an interior box (i 7 to 20, j 8 to 24) in the lowest 10 levels at the window
end, on the cloudy real start below in the configuration of the worked example (no `idtad=1,idtadt=1`). The
direction: smooth waves on T, U and V, 0.5 K and 0.5 m/s at size 1. The forecast's central difference over the
adjoint's derivative, RTX 5070 Ti, the released 0.2.2 forecast (in its own process; G1 makes the candidate's the
same bytes):

| Window | Sizes 1, 0.3, 0.1, 0.03, 0.01 |
|---|---|
| 1 step | 1.145, 1.143, 1.095, 1.112, 1.130 |
| 6 steps | 0.024, 0.059, -0.024, -0.89, -0.71 (the forecast's difference is about 6e-5 per unit size where the adjoint's is 2.4e-3) |

Where it parts. Adding up, launch by launch, the forecast's change against the adjoint's along the moved runs
(sizes 0.03 and 0.1) puts 64 to 90 % of the 1-step difference, and all of the 6-step one, on the YSU
boundary-layer kernel; no other kernel carries more than 0.2 %. The YSU adjoint is the derivative
of the forecast's YSU kernel: the same kernel source compiled in float64, launched on the real launch's inputs
moved along the real tangent and read with the real cotangent, matches the adjoint to 5 digits at moves of 1e-4
to 1e-6 of the real one in 5 of the 7 launches checked (the 1-step window and each step of the 6-step window);
in the other 2 the starting point itself lies within 1e-6 of a step. At the real move the float64 kernel gives
0.79 of the adjoint over 1 step: the move pushes columns across YSU's steps. Column by column, at the 1-step
launch, d(du)/d(theta) is smooth and matched by the adjoint in 909 of the 924 columns and has a step within a
relative move of 1e-6 in 15; on the clear start, 923 and 1.

So a gradient of a response that near-surface wind under a cloudy boundary layer dominates is the derivative of
the branches the forecast took. It is a sensitivity map; it does not predict the forecast's change for moves of
a few hundredths of a kelvin or metre per second and up. Temperature responses on the same start come closer
(the low box with a direction in the lowest 12 levels, sizes 1 to 0.03: 0.977 to 0.991 over 1 step, 0.955 to
1.167 over 6 steps; on the clear start, sizes 1 to 0.01: 0.998 to 1.031 and 0.995 to 1.018). The release
gate's response spreads over every field and level and does not see this case.

### Results

The release gate's run (below) of recast-woof-nam 0.3.0 candidate with the gpuwm 3.0.7 candidate, on one RTX
5070 Ti (16 GB), CuPy 14.2.0, NVRTC 13.5; forecast float32, adjoint float64, dt 6.25 s, cloud fraction held. Real
starts: 96 km 3 km nests from GFS 2025-03-14 18Z run 1 h (576 steps) in the covered suite with
`idtad=1,idtadt=1` by the released recast-woof-nam 0.2.2, cloudy at 32.0N 93.0W and clear at 35.0N 90.5W,
28 x 33 x 60. "1st" is first-order agreement; the ratios are finite difference over adjoint at the six largest
sizes (1 to 1/32 of the direction). No fail in the table is gross.

| State | Window | G1 | G2 | G4, checkpoints | G3, smooth, whole state | G3 smooth, 1st | G3 classifier fails |
|---|---|---|---|---|---|---|---|
| analytic 32x32x60, from step 2 | 1 step | 0 bytes; same as 0.2.2's process | 2.0e-16 | 0 bytes, 0 words | 1st | U, V, STC, SMC+SH2O | T 0.997 to 1.032, Q 0.966 to 1.013, THS 0.981 to 1.020, THS point 0.999 to 1.029 |
| | 6 steps | 0 bytes; same | | 0 bytes, 0 words; 0 bytes | 1st | T | none |
| real, cloudy | 1 step | 0 bytes; same | 3.0e-16 | 0 bytes, 0 words | fail: 0.979 to 1.017 | T, U, V, STC, SMC+SH2O | that one |
| | 6 steps | 0 bytes; same | | 0 bytes, 0 words; 0 bytes | fail: 0.930 to 1.010 | T, U | that one |
| real, clear | 1 step | 0 bytes; same | 6.0e-16 | 0 bytes, 0 words | 1st | T, U, V, PD, Q, STC, SMC+SH2O | W 0.957 to 1.015; ALL point 0.929 to 0.975, T point 0.971 to 1.050, STC point 0.975 to 1.002 |
| | 6 steps | 0 bytes; same | | 0 bytes, 0 words; 0 bytes | 1st | T, U, V, Q, SMC+SH2O | U point 0.990 to 1.029, V point 0.986 to 1.061 |

Soil water on the clear start, moved as a soil state (SMC+SH2O), is a first-order pass at 1 and 6 steps (ratios
1.000 at the eight largest sizes over 1 step); its soil holds no ice, so SMC and SH2O alone have no direction.
Which fields the classifier calls a fail moves from card to card: on an RTX 5090, with the soil directions of
before, the cloudy start's 6-step whole state was first-order and the clear start's 1-step SH2O alone a gross
fail. `--cloud-fraction live` was last measured on an RTX 5090: on the cloudy start over 1 step, T is a gross
fail (1.15 to 1.17, steady) and the whole state 1.22 to 1.27; it is not recommended.

On an RTX 4090 (24 GB, sm_89) the release gate is red on the cloudy start. recast-woof-nam 0.3.0 with gpuwm
3.0.8, the start made by the release gate on that machine, default derivative (cloud fraction held), 1 step,
smooth direction: rain (F_RAIN) parts from the forecast's finite differences by -0.93, -2.41, -5.41, -4.98,
-5.03, -6.42, -4.48 and -7.13 % of the summed terms at the eight sizes (ratios 1.019 to 1.149). No three sizes
in a row are within 5 %, so the fail is gross and `adjoint-test` exits 1. On the same start the classifier also
fails T, PD, Q, STC and the whole state over 1 step, and the whole state and Q over 6 steps, none gross; over
6 steps rain is not judgeable. Gates 1, 2 and 4 and the checkpoints hold: the recorded forecast is the plain
forecast and the released 0.2.2's own process, byte for byte. The clear start and the built-in state pass on
the same card. gpuwm 3.0.7, and gpuwm 3.0.8 with no memory caps, give the same numbers to the last digit. So a
rain gradient on a cloudy start is not shown to agree with the forecast on every card.
On an RTX 5070 Ti (16 GB, sm_120), recast-woof-nam 0.3.1 with gpuwm 3.0.9, the cloudy start made again by
`woof-nam nest` as in "From a real forecast", default derivative, 1 step: `adjoint-test` exits 0 (236 s, card
peak 5,002 MiB). Rain along the smooth direction is not judgeable there (+3.53, +9.09, +5.18, +3.82, -5.49, -5.83,
-6.91 and -11.24 % of the summed terms at the eight sizes); the classifier fails the whole state, Q and surface
potential temperature along the smooth direction and soil temperature point by point, none gross; gates 1, 2 and 4
and the checkpoints hold (recorded against plain 0 bytes, repeat 0 bytes).

So, in the table above (RTX 5070 Ti): with the gate's response (smooth weights on every field and level), the
default (held) gradient matches the
forecast's finite differences to first order along smooth directions in T and U on both real starts over 1 and
6 steps, for the whole state on the clear start, and for soil water on the clear start; for the whole state on
the cloudy start it is within 2.1 % over 1 step and 7 % over 6 steps. A response that near-surface wind under a
cloudy boundary layer dominates is not predicted (above). These are 1-step and 6-step windows on three states at 28 x 33 x 60 and 32 x 32 x 60, and one
1-step window at 256 x 256 x 60 (Memory and time): nothing here says how the gradient behaves over longer
windows.

## Release cut

`tools/release_adjoint_gate.sh` runs the gates at the release size beside the release's forward identity leg:
two venvs (the previous release from PyPI, untouched, and the candidate), the built-in state over 1 and 6
steps, and the two real starts above over 1 and 6 steps: with the default derivative (cloud fraction held),
with `--cloud-fraction live`, and, on the cloudy start, with `--pbl-top held`. Each leg has
`--reference-python` on the released venv. With `GPUWM_SRC` set to a gpuwm source tree it also checks that
`tools/ad_regen.py` regenerates `namgpu/ad/tangent/` byte for byte. It is red when gate 1 (in the process and
against the released one), gate 2, gate 4 or the checkpoint check fails in any receipt, or when gate 3 has a
gross fail with the default derivative. Gate 3 with cloud fraction live and with the boundary-layer top held is
printed and not judged: the first is the cloud-fraction row of **Exact against held**, the second an
experimental approximation. It prints the classifier's other fails for the release notes. The receipts go in the release evidence. `tests/test_ad_gpu.py` (`WOOF_NAM_GPU_TESTS=1`) runs the doors at 16 x 16 x 60 with the same rule;
`tests/test_ad_cpu.py` runs in CI.

## Notices

The adjoint kernels are derivatives of woof-nam's forward kernels and carry their notices: NOAA/NCEP NAM
(NMMB dynamics, Ferrier-Aligo, turbulence driver, Noah and gravity-wave drag), a US Government work; YSU and the
revised MM5 surface layer of WRF v4.6.1, under the WRF public-domain statement; RTE+RRTMGP (AER and
contributors), BSD-3-Clause, as gpuwm runs it. See NOTICE. The checkpoint schedule is gpuwm's, written from
Griewank (1992) and Griewank and Walther (2000).
