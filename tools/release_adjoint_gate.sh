#!/bin/bash
# The adjoint's gates at the release-cut size, beside the release's forward identity leg.
#
#   tools/release_adjoint_gate.sh CANDIDATE_WHEEL "GPUWM_WHEELS_OR_SPECS" PREVIOUS_RELEASE EVIDENCE_DIR
#
# Makes two venvs in EVIDENCE_DIR/venvs: "released" (recast-woof-nam==PREVIOUS_RELEASE from PyPI, untouched) and
# "candidate" (the same versions of every other dependency, then the candidate wheel and the gpuwm it needs).
# The second argument is one word holding gpuwm and its three companion distributions, separated by spaces
# (wheels, or "gpuwm==3.0.7 gpuwm-data==3.0.7 gpuwm-kernels==3.0.7 gpuwm-kernels-startup==3.0.7"): gpuwm pins
# each companion to its own version and refuses to run on another's. Then, on one card:
#   1. woof-nam adjoint-test on the built-in 32x32x60 state, windows of 1 and 6 steps;
#   2. two real starts: 96 km 3 km nests at 32.0N 93.0W (cloud) and 35.0N 90.5W (clear) from GFS 2025-03-14 18Z
#      run 1 h in the covered suite by the released wheel, then adjoint-test from each +1 h restart, windows of
#      1 and 6 steps, three ways:
#        held      the default derivative (cloud fraction held); gate 3's gross bound is judged here;
#        live      --cloud-fraction live (cloud fraction differentiated). Its gate 3 is printed, not judged: on
#                  the cloudy start it is about 16 % off in temperature at every size, which docs/adjoint.md
#                  gives as the scope of that derivative;
#        held-pbl  the cloudy start only, --pbl-top held (experimental; gate 3 printed, not judged);
# each with --reference-python pointing at the released venv (gate 1 in another install and process).
# Receipts (JSON, every size and number) and logs go to EVIDENCE_DIR. The exit status is non-zero when gate 1
# (in this process and against the released one), gate 2, gate 4 or the checkpoint check fails in any receipt,
# or gate 3 has a gross fail (namgpu.ad.checks.is_gross: the forecast's difference past GROSS_BAND of the
# summed terms of the adjoint's derivative at every three sizes in a row) on the built-in state or on a held leg (the
# default derivative). Gate 3's
# per-field outcomes, the classifier's fails included, are printed and kept in the receipts for the release
# notes. Needs about 20 GB of card memory on an RTX 5090 (14 GB on an RTX 5070 Ti) and GFS from NOAA's open
# data. POOL, if set, is a command prefix that takes the card first (a queue or lease runner).
# CAND_RW_NETCDF, if set, names gpuwm's NetCDF decoder (rw_netcdf) for the candidate's commands: a gpuwm wheel
# built from a source tree carries none of gpuwm's native programs, and the radiation tables are read through
# that one (in the gpuwm tree: cd tools/rustwx && cargo build --release --locked -p rw-netcdf). The released
# install's processes do not get it: they use what their own wheels carry. A cut against the published gpuwm
# wheels leaves it unset.
set -u
CAND=$1; GPUWM=$2; PREV=$3; EV=$4
mkdir -p "$EV/venvs" "$EV/receipts" "$EV/logs" "$EV/run"
export TMPDIR=${TMPDIR:-$EV/tmp}; mkdir -p "$TMPDIR"
POOL=${POOL:-}
UV=${UV:-uv}
die() { echo "release adjoint gate: STOPPED, $1" >&2; exit 2; }
$UV venv -q -p 3.12 "$EV/venvs/released" || die "the released venv was not made"
$UV pip install -q -p "$EV/venvs/released/bin/python" "recast-woof-nam==$PREV" || die "recast-woof-nam==$PREV did not install"
$UV pip freeze -p "$EV/venvs/released/bin/python" > "$EV/logs/freeze-released.txt" || die "no freeze of the released venv"
grep -v '^recast-woof-nam==\|^gpuwm==\|^gpuwm-data==\|^gpuwm-kernels==\|^gpuwm-kernels-startup==' "$EV/logs/freeze-released.txt" > "$EV/logs/deps.txt" || die "no dependency list"
$UV venv -q -p 3.12 "$EV/venvs/candidate" || die "the candidate venv was not made"
$UV pip install -q -p "$EV/venvs/candidate/bin/python" -r "$EV/logs/deps.txt" || die "the dependencies did not install"
# shellcheck disable=SC2086  (GPUWM is a list)
$UV pip install -q -p "$EV/venvs/candidate/bin/python" --no-deps "$CAND" $GPUWM || die "the candidate wheels did not install"
$UV pip check -p "$EV/venvs/candidate/bin/python" > "$EV/logs/pip-check-candidate.txt" 2>&1 || die "the candidate venv does not satisfy its own pins (logs/pip-check-candidate.txt)"
$UV pip freeze -p "$EV/venvs/candidate/bin/python" > "$EV/logs/freeze-candidate.txt" || die "no freeze of the candidate venv"
REL="$EV/venvs/released/bin"; CANDB="$EV/venvs/candidate/bin"
REFPY="$REL/python"; CANDENV=""
if [ -n "${CAND_RW_NETCDF:-}" ]; then
  [ -x "$CAND_RW_NETCDF" ] || die "CAND_RW_NETCDF names no program: $CAND_RW_NETCDF"
  printf '#!/bin/bash\nunset GPUWM_RW_NETCDF\nexec "%s" "$@"\n' "$REL/python" > "$EV/venvs/released-python"
  chmod +x "$EV/venvs/released-python"
  REFPY="$EV/venvs/released-python"; CANDENV="env GPUWM_RW_NETCDF=$CAND_RW_NETCDF"
fi
rc=0
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -n "${GPUWM_SRC:-}" ]; then
  "$CANDB/python" "$HERE/ad_regen.py" --gpuwm-src "$GPUWM_SRC" --check > "$EV/logs/ad_regen.txt" 2>&1 || rc=1
fi
cd "$EV/run"
export NAMGPU_ROOT="$EV/run"
$POOL $CANDENV "$CANDB/woof-nam" adjoint-test --steps 1,6 --reference-python "$REFPY" \
  --json "$EV/receipts/synthetic-32x32x60.json" > "$EV/logs/synthetic.txt" 2>&1
export NAMGPU_CONFIG_SET="shortwave=rrtmgp,longwave=rrtmgp,turbulence=ysu,sfc_layer=sfclayrev,land_surface=noah,microphysics=fer_hires,convection=none,gwdflg=true,nphs=1,nprecip=1,nrads=1,nradl=1,idtad=1,idtadt=1"
leg() {   # leg NAME LABEL [adjoint-test options]
  local name=$1 label=$2; shift 2
  $POOL $CANDENV "$CANDB/woof-nam" adjoint-test --case restart --run runs/$name --steps 1,6 "$@" \
    --reference-python "$REFPY" --json "$EV/receipts/$name-$label.json" > "$EV/logs/$name-$label.txt" 2>&1
}
for spec in realcloud:32.0,-93.0 realclear:35.0,-90.5; do
  name=${spec%%:*}; c=${spec#*:}
  $POOL "$REL/woof-nam" nest --center $c --size-km 96 --res-km 3 --source gfs --start 2025031418 --hours 1 \
    --out runs/$name --keep-init --no-maps --no-sheets --restart-every 30m --write 30m > "$EV/logs/nest-$name.txt" 2>&1 || rc=1
  leg $name held
  leg $name live --cloud-fraction live
done
leg realcloud held-pbl --pbl-top held
tail -n 12 "$EV"/logs/synthetic.txt "$EV"/logs/realcloud-held.txt "$EV"/logs/realclear-held.txt
"$CANDB/python" -I - "$EV/receipts" <<'EOF' || rc=1
import json, sys
from namgpu.ad.checks import gross_fails
d = sys.argv[1]
# receipt -> is gate 3's gross bound judged there
legs = {"synthetic-32x32x60": True, "realcloud-held": True, "realclear-held": True,
        "realcloud-live": False, "realclear-live": False, "realcloud-held-pbl": False}
bad = []
for name, judged in legs.items():
    p = f"{d}/{name}.json"
    try:
        rec = json.load(open(p))
        v = rec["verdict"]
    except (OSError, ValueError, KeyError) as e:
        bad.append(f"{name}: no receipt ({e})")
        continue
    for k in ("G1", "G4", "checkpoints", "G1_reference_process"):
        if v.get(k) is not True:
            bad.append(f"{name}: {k} {v.get(k)}")
    if v.get("G2") is not True:
        bad.append(f"{name}: G2 {v.get('G2')}")
    if v.get("G2_regularised") is False:
        bad.append(f"{name}: G2 regularised False")
    gross = gross_fails(rec)
    fails = sorted(f"{n}-step {kind} {f}" for n, w in rec["windows"].items() for kind, res in w["G3"].items()
                   for f, c in res.items() if c.get("outcome") == "fail")
    if gross and judged:
        bad.append(f"{name}: G3 gross {gross}")
    print(f"{name}: G3 classifier fails {fails or 'none'}; gross {gross or 'none'}"
          + ("" if judged else " (printed, not judged)"))
print("\n".join(bad) or "gates 1, 2, 4 and the checkpoints hold in every receipt, and gate 3's gross bound in the judged ones")
sys.exit(1 if bad else 0)
EOF
echo "release adjoint gate: rc $rc (receipts in $EV/receipts)"
exit $rc
