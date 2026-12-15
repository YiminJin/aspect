#!/bin/bash
# From the worktree root. Use an absent scratch destination.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
ten=$here/../entry-and-state
w=$(realpath "$1")
mkdir "$w" "$w/old" "$w/data"
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
if [[ $# -gt 1 ]]; then
  cp "$2" "$w/aspect-release"
else
  time python3 "$here/../overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" "$w/release"
  cp "$w/release/aspect-release" "$w/"
fi
cp "$w/aspect-release" "$w/old/"
time bash "$ten/run.sh" "$w/old" build
time bash "$ten/run.sh" "$w/old" replay
time python3 "$ten/compare.py" "$w/old" "$w/old"
time python3 "$ten/front.py" "$w/old"
for table in operators front actions profiles phase; do
  if ! cmp "$ten/$table.csv" "$w/old/$table.csv"; then
    echo "Inspect differences from Stage 10B on this platform."
  fi
done
for study in reference sweep checks; do
  echo "Running $study"
  time python3 "$here/$study.py" "$w/data"
done
time bash "$here/run.sh" "$w" build
time bash "$here/run.sh" "$w" replay
time python3 "$here/compare.py" "$w" "$w/data"
time python3 "$here/summary.py" "$w/data"
time python3 "$here/plot.py" "$w/data"
(
  cd "$w"
  time ./aspect-release --test > unit.log 2>&1
  time mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' > focused.log 2>&1
)
