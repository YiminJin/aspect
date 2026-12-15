#!/bin/bash
# Run from the worktree root with a fresh scratch destination.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
mkdir "$w" "$w/data"
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
if [[ $# -gt 1 ]]; then
  cp "$2" "$w/aspect-release"
else
  time python3 "$here/../overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" "$w/release"
  cp "$w/release/aspect-release" "$w/"
fi
time python3 "$here/front.py" "$w/data"
time bash "$here/run.sh" "$w" build
time bash "$here/run.sh" "$w" replay
time python3 "$here/compare.py" "$w" "$w/data"
for study in onset branch reference midpoint audit plot; do
  echo "Running $study"
  time python3 "$here/$study.py" "$w/data"
done
(
  cd "$w"
  time ./aspect-release --test > unit.log 2>&1
  time mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' > focused.log 2>&1
)
