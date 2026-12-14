#!/usr/bin/env bash
# Reuse the stationary controls and the unobserved moving runs from mechanics.sh.
set -eu
g=$(realpath "$(dirname "$0")")
three=$(dirname "$g")/moving-profiles
w=$(realpath "$1")
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
p=benchmarks/growing_fault/nodal_friction
test -s "$w/prod/sharp/check-status"
python3 -B "$g/observe.py" "$b" "$w/probe" > "$w/probe.log" 2>&1 || { head -c 900 "$w/probe.log"; exit 1; }
bash "$three/production/short.sh" "$b" "$w" > "$w/short.log" 2>&1
tail -2 "$w/short.log"

# Compare ordinary returned steps before substituting the serial correction.
export PYTHONPATH=$PWD/$p:$three/production:$three:$g
bash "$three/production/legs.sh" "$sdk" "$w" > "$w/legs.log" 2>&1
mkdir "$w/tables"
python3 -B "$three/production/transport.py" "$w" "$w/tables"
for n in 1 2; do
  c=$w/common/legs$n
  mkdir -p "$c"
  cp "$w/legs1/solved-0.txt" "$c/common.txt"
  sed "s|$w/legs$n/output|$c/output|" "$w/legs$n/case.prm" > "$c/case.prm"
  (cd "$c" && mpirun -np "$n" "$w/probe/aspect-release" case.prm > log 2>&1)
  flags=()
  if [[ $n == 2 ]]; then flags=(--compare "$w/common/legs1"); fi
  code=0
  python3 -B "$p/check_finite_slip.py" "$c" 6 "$w/common/measures/$n" --rsf "${flags[@]}" > "$c/check.log" 2>&1 || code=$?
  echo "common $n checker exit $code"
  test "$code" = 1
  grep -q "Failed checks: rigid stage maximum Pa" "$c/check.log"
  tail -2 "$c/check.log"
done

# The checker above reports the physical failures. Recheck identities,
# both tensor legs and the original MPI gates independently.
python3 -B "$g/partition.py" "$w" "$w/tables"
python3 -B "$g/overlap.py" "$w/tables"
python3 -B "$g/incoming.py" "$w" "$w/tables"
python3 -B "$g/energy.py" "$w" "$w/tables"
python3 -B "$g/plot.py" "$w/tables" "$w/translation.png"
