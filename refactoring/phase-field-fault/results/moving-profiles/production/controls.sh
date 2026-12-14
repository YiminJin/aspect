#!/usr/bin/env bash
# Run from the source root. Stop at any unexpected stationary result.
set -eu
sdk=$(realpath "$1")
out=$(realpath -m "$2")
pilot=benchmarks/growing_fault/nodal_friction
export PYTHONPATH=$pilot
mkdir "$out"
python3 -B -c 'from signed_reference import verify; verify()'
for name in plus plus-2 mirror retry; do
  ranks=1
  sense=1
  compare=()
  retry=()
  case "$name" in
    plus-2) ranks=2; compare=(--compare "$out/plus") ;;
    mirror) sense=-1 ;;
    retry) retry=(--retry) ;;
  esac
  python3 -B "$pilot/run.py" "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so" \
    "$out/$name" --mode signed-rsf --sense "$sense" --speed 0 --duration .01 --order 6 \
    --cells 64 --ranks "$ranks" "${retry[@]}"
  python3 -B "$pilot/check_finite_slip.py" "$out/$name" 0 "$out/measures/$name" \
    --rsf --sense "$sense" "${compare[@]}"
  echo "$name passed"
done
for f in ages-1.csv nodes-1.csv balance-0001.csv points-0001-r0.csv; do
  cmp "$out/plus/output/$f" "$out/retry/output/$f"
done
bash "$(dirname "$0")/../../stress-recovery/controls.sh" "$sdk" "$out/sharp"
