#!/usr/bin/env bash
# Exercise a stateless law, then keep physical and MPI checks separate.
set -eu
sdk=$(realpath "$1")
out=$(realpath -m "$2")
mkdir "$out"
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
pilot=benchmarks/growing_fault/nodal_friction
run=(python3 -B "$pilot/run.py" "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so")
mkdir "$out/measures"
for n in 1 2; do
  "${run[@]}" "$out/dashpot-r$n" --mode static --cells 32 --ranks "$n"
  d=$out/moving-r$n
  "${run[@]}" "$d" --mode signed-rsf --sense 1 --speed 6 --duration .01 --order 6 --cells 64 --ranks "$n"
  args=()
  if [[ $n == 2 ]]; then args=(--compare "$out/moving-r1"); fi
  code=0
  python3 -B "$pilot/check_finite_slip.py" "$d" 6 "$out/measures/moving-r$n" --rsf "${args[@]}" \
    > "$d/check.log" 2>&1 || code=$?
  echo "moving $n $code" >> "$out/check-status"
  test "$code" = 1
  grep -q 'rigid stage maximum Pa, recovered maximum Pa, rigid knot slip term Pa m, rigid knot Maxwell term Pa m' "$d/check.log"
  if [[ $n == 2 ]]; then
    grep -q 'tauzz rank comparison' "$d/check.log"
    grep -q 'tauxy rank comparison' "$d/check.log"
  fi
done
PYTHONPATH=$pilot python3 -B - "$out" <<'PY'
from pathlib import Path
from check import bulk
import sys
root = Path(sys.argv[1])
for n in (1, 2):
    case = root/f'dashpot-r{n}'
    report, _, _ = bulk(case, 'static', 32, 4, 0, root/'measures')
    print(case.name, *[(k,report[k]) for k in ('max_V_error','work_J_m','work_defect_J_m','max_tangent_error')])
    assert not list((case/'output').glob('ages*'))
PY
