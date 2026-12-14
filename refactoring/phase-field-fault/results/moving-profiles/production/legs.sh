#!/usr/bin/env bash
set -eu
sdk=$(realpath "$1")
work=$(realpath "$2")
pilot=benchmarks/growing_fault/nodal_friction
exe=$work/probe/aspect-release
run=(python3 -B "$pilot/run.py" "$exe")
args=(--mode signed-rsf --sense 1 --speed 6 --duration .01 --order 6 --cells 64)
for n in 1 2; do
  "${run[@]}" "$sdk/pilot/libnodal_pilot.release.so" "$work/legs$n" "${args[@]}" --ranks "$n"
done
# End time caps the clean step. The fixture uses Maximum first time step
# to manufacture the parent, so keep that parameter identical in both.
plugin=$work/short-plugin/libnodal_pilot.release.so
mkdir "$work/clean"
sed -e 's/^set End time = 0.01$/set End time = 0.005/' \
    -e "s|$work/legs1/output|$work/clean/output|" \
    -e "s|$sdk/pilot/libnodal_pilot.release.so|$plugin|" \
    "$work/legs1/case.prm" > "$work/clean/case.prm"
(cd "$work/clean" && "$exe" case.prm > log 2>&1)
"${run[@]}" "$plugin" "$work/veto" "${args[@]}" --ranks 1 --retry
for f in ages-1.csv nodes-1.csv balance-0001.csv points-000{0,1}-r0.csv returned-1-0.csv; do
  cmp "$work/clean/output/$f" "$work/veto/output/$f"
done
cmp "$work/clean/leg-1-0.bin" "$work/veto/leg-3-0.bin"
cmp "$work/clean/leg-2-0.bin" "$work/veto/leg-4-0.bin"
