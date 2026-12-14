#!/bin/bash
set -eu
w=$1
here=$(dirname "$0")
pilot=$PWD/build-handoff/final/pilot/libnodal_pilot.release.so
exe=$w/overlap/aspect-release
for n in 1 2; do
  c=$w/common-$n
  mkdir "$c"
  cp "$w/ov64-1/solved-0.txt" "$c/common.txt"
  sed "s|$w/ov64-$n/output|$c/output|" "$w/ov64-$n/case.prm" > "$c/case.prm"
  (cd "$c" && mpirun -np "$n" "$exe" case.prm > log 2>&1)
  if [[ $n == 1 ]]; then
    python3 -B "$here/step.py" "$exe" "$pilot" "$c" --check-only
  else
    python3 -B "$here/step.py" "$exe" "$pilot" "$c" --check-only --compare "$w/common-1"
  fi
done
python3 -B "$here/step.py" "$exe" "$pilot" "$w/repeat" --retry --compare "$w/ov64-1"
short=$w/short-plugin/libnodal_pilot.release.so
code=0
python3 -B benchmarks/growing_fault/nodal_friction/run.py "$exe" "$short" "$w/veto" \
  --mode signed-rsf --speed 6 --cells 64 --retry || code=$?
if ((code)); then
  grep -q "Timestep 2:" "$w/veto/log"
  grep -q "Outside the constant horizontal transport experiment" "$w/veto/log"
  test -s "$w/veto/output/balance-0001.csv"
fi
mkdir "$w/clean"
sed -e 's/^set End time = 0.01$/set End time = 0.005/' \
    -e "s|$w/ov64-1/output|$w/clean/output|" -e "s|$pilot|$short|" \
    "$w/ov64-1/case.prm" > "$w/clean/case.prm"
(cd "$w/clean" && "$exe" case.prm > log 2>&1)
for f in ages-1.csv nodes-1.csv balance-0001.csv points-000{0,1}-r0.csv returned-1-0.csv; do
  cmp "$w/clean/output/$f" "$w/veto/output/$f"
  cmp "$w/ov64-1/output/$f" "$w/repeat/output/$f"
done
for i in 1 2; do
  cmp "$w/clean/leg-$i-0.bin" "$w/veto/leg-$((i+2))-0.bin"
done
python3 -B -c 'from transport import retry; from pathlib import Path; import sys; retry(Path(sys.argv[1]))' "$w"
