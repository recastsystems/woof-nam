#!/bin/bash
# tools/card_tests.sh GROUP [PYTEST ARGS...] : run one group of tools/card_tests.txt on the card in hand
# (WOOF_NAM_GPU_TESTS=1). GROUP all runs every group but realstate, which needs WOOF_NAM_TEST_RUN.
# From a checkout: run it from the repository root. Against an installed wheel: WOOF_NAM_TEST_INSTALLED=1 and a copy
# of the repository without namgpu/, so the tests import the wheel.
set -eu
G=${1:?usage: tools/card_tests.sh GROUP [PYTEST ARGS...] (kernels, adjoint, adjoint32, realstate, all)}; shift
cd "$(dirname "$0")/.."
F=$(awk -v g="$G" '!/^#/ && NF >= 2 && ($1 == g || (g == "all" && $1 != "realstate")) {print "tests/" $2}' tools/card_tests.txt)
[ -n "$F" ] || { echo "card_tests.sh: no group $G in tools/card_tests.txt" >&2; exit 2; }
WOOF_NAM_GPU_TESTS=1 exec "${PYTHON:-python}" -m pytest -q -p no:cacheprovider -rfE "$@" $F
