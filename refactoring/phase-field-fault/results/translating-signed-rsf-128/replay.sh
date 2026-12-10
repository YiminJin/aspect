#!/usr/bin/env bash
# From the repository root. EXE and PLUGIN must be a matched Release pair.
set -eu
: "${OUT:?fresh absolute directory}" "${EXE:?}" "${PLUGIN:?}"
mkdir "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
pilot=benchmarks/growing_fault/nodal_friction
diag=refactoring/phase-field-fault/results/signed-rsf-45/diagnose.py
python3 "$pilot/finite_slip.py" > "$OUT/preflight.json"
for nx in 64 128; do
  for nr in 1 2; do
    name=moving-$nx-r$nr
    d=$OUT/$name
    m=$OUT/measures/$name
    mkdir -p "$m"
    solve=0
    python3 "$pilot/run.py" "$EXE" "$PLUGIN" "$d" --mode signed-rsf --sense 1 --speed 6 \
      --duration .01 --order 6 --cells "$nx" --ranks "$nr" --solver 'distributed Krylov' || solve=$?
    echo "$name $solve" >> "$OUT/solve-status"
    code=0
    python3 "$pilot/check_finite_slip.py" "$d" 6 "$m" --rsf > "$m/check.log" 2>&1 || code=$?
    echo "$name $code" >> "$OUT/measures/check-status"
    if [[ $solve != 0 ]]; then
      python3 "$(dirname "$0")/failed_trial.py" "$d" "$m"
    else
      test -s "$m/$name-run.csv"
      python3 "$diag" "$d" "$m"
    fi
    if [[ $nr == 2 ]]; then
      mpi=0
      PYTHONPATH="$pilot" python3 - "$OUT/moving-$nx-r1" "$d" "$m" "$solve" <<'PYMPI' || mpi=$?
from pathlib import Path
import sys
from check_finite_slip import compare_ranks
a,b,d=map(Path,sys.argv[1:4])
sys.exit(bool(compare_ranks(a,b,d,trial_only=int(sys.argv[4])!=0)))
PYMPI
      echo "$name $mpi" >> "$OUT/measures/mpi-status"
    fi
  done
done
python3 "$(dirname "$0")/plot.py" "$OUT" "$OUT/rigid-midpoint.png"
