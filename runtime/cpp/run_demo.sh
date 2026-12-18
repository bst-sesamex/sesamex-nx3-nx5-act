#!/bin/sh
# Usage: sh run_demo.sh [a1000|c1200|-A1000|-C1200]
# Runs the ACT policy on ../../test_data/sample_0.png + sample_0_state.txt, prints the first action step and
# post-warmup timing medians (pre / inference / post / total), writes
# ../../test_data/act-aloha-sim-transfer-cube-policy_inferresult.jpg (or -a1000_inferresult.jpg on a1000).
set -e
cd "$(dirname "$0")"
CHIP=$(echo "${1:-c1200}" | tr '[:upper:]' '[:lower:]' | sed 's/^-//')
if [ -n "${BSNN_ROOT:-}" ]; then
  export LD_LIBRARY_PATH="$BSNN_ROOT/lib:$LD_LIBRARY_PATH"
fi
V=act-aloha-sim-transfer-cube-policy
SUFFIX=""
[ "$CHIP" = "a1000" ] && SUFFIX="-a1000"
"./build-$CHIP/act_policy" -m "../../model/$CHIP/$V-$CHIP/$V.meta" -i ../../test_data/sample_0.png \
  -s ../../test_data/sample_0_state.txt --norm ../../test_data/norm_stats.txt \
  -o "../../test_data/${V}${SUFFIX}_inferresult.jpg" -w 10 -l 50
