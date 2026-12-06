"""woof-nam fetch-geog: stage the WPS_GEOG datasets WOOF-NAM reads, with gpuwm's pinned fetch.

Every run reads the 30-arc-second terrain (gravity-wave drag). `woof-nam nest`, `woof-nam suite` and every grid but
the 12 km parent also build their static fields from six land sets: land use, soil texture, green fraction, albedo,
maximum snow albedo and deep-soil temperature (namgpu.init.static_build.DATASETS, the one table this door, the static
build, the nest door's check and `woof-nam doctor` all read). This door hands those names to `gpuwm fetch-geog`,
which downloads each pinned archive, checks it and unpacks it: about 2.4 GiB of downloads (2,611,334,879 bytes on 6 Dec 2026), 0.4 GiB read to build the
soil temperature, about 26 GiB on disk. `--terrain-only` stages the terrain alone (174 MiB download, 1.8 GiB on
disk), which is all the 12 km `woof-nam run` reads.

Datasets already on disk under NAMGPU_GEOG, WPS_GEOG, ~/WPS_GEOG or the folder a plain `gpuwm fetch-geog` stages into
are not fetched again. Exit 0 when every dataset asked for is on disk afterwards.

THE BREAKAGE THIS DOOR PREVENTS: the README's install staged the terrain only, so a new user's first `woof-nam nest`
stopped in the static build with a traceback naming one land set, and after that was fetched, the next
(recast-woof-nam 0.2.2 in a fresh account, 26 Nov 2026).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROG = "woof-nam fetch-geog"


def stage_root(arg=None) -> Path:
    """Where this door stages: --root, else NAMGPU_GEOG when set, else ~/WPS_GEOG."""
    return Path(arg or os.environ.get("NAMGPU_GEOG") or Path.home() / "WPS_GEOG").expanduser()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0] + " " + __doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="folder to stage into (default: NAMGPU_GEOG when set, else ~/WPS_GEOG)")
    ap.add_argument("--terrain-only", action="store_true",
                    help="stage topo_gmted2010_30s alone (174 MiB download): all the 12 km `woof-nam run` reads")
    ap.add_argument("--list", action="store_true",
                    help="print what is on disk and what would be fetched, with the gpuwm command; download nothing")
    a = ap.parse_args(argv)
    from namgpu.init import static_build as sb
    root = stage_root(a.root)
    want = [sb.TERRAIN] if a.terrain_only else [r["dataset"] for r in sb.DATASETS.values()]
    roots = [root] + [r for r in sb.geog_roots() if r != root]
    miss = sb.missing(roots, want)
    for d in want:
        if d not in miss:
            at = next(r for r in roots if (r / d / "index").is_file())
            print(f"{PROG}: on disk   {d} under {at}", flush=True)
    if not miss:
        print(f"{PROG}: all {len(want)} dataset(s) are on disk; nothing to fetch", flush=True)
        return 0
    cmd = [sys.executable, "-m", "gpuwm", "fetch-geog", "--datasets", ",".join(sb.fetch_names(miss)), "--root", str(root)]
    for d in miss:
        print(f"{PROG}: to fetch  {d}", flush=True)
    print(f"{PROG}: gpuwm fetch-geog --datasets {cmd[5]} --root {root}", flush=True)
    if a.list:
        return 0
    rc = subprocess.run(cmd).returncode
    still = sb.missing(roots, want)
    if rc != 0 or still:
        print(f"{PROG}: not staged: {', '.join(still) or 'none'} (gpuwm fetch-geog exit {rc}). Run it again, or run "
              f"the gpuwm line above by hand to see its own messages", file=sys.stderr, flush=True)
        return rc or 1
    print(f"{PROG}: {len(want)} dataset(s) on disk under {root}; `woof-nam doctor` checks them", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
