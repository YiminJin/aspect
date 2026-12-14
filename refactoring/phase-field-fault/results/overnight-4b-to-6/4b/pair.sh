#!/bin/bash
# Retain the failing measurement even when an independent gate fails.
set -eu
root=$1
variant=$2
label=$3
shift 3
here=$(dirname "$0")
for n in 1 2; do
  dest=$root/$label-$n
  flags=()
  if [[ $n == 2 ]]; then flags=(--compare "$root/$label-1"); fi
  code=0
  timeout 480 python3 -B "$here/step.py" "$root/$variant/aspect-release" \
    "$PWD/build-handoff/final/pilot/libnodal_pilot.release.so" "$dest" --ranks "$n" \
    "$@" "${flags[@]}" > "$dest.result" 2>&1 || code=$?
  echo "$code" > "$dest.exit"
  tail -3 "$dest.result"
  test -e "$dest/output/balance-0001.csv"
done
