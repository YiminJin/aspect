#!/bin/bash
# Run from the worktree root, providing a fresh directory and the Release binary.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
mkdir "$w"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl" ASPECT_SOURCE_DIR="$PWD"
unset ASPECT_GENERATE_REFERENCE_OUTPUT
cp "$2" "$w/aspect-release"

time python3 -B "$here/equilibrium.py" "$w"
time python3 -B "$here/paths.py" "$w" starts base-{64,128,256,512,1024,2048} \
  {coarse,fine,quad,other}-2048 base-2049 {wide,thin,wrong}-2048 base-4096 | tee "$w/costs.log"
time python3 -B "$here/redistribution.py" "$w"
time python3 -B "$here/controls.py" "$w"
time python3 -B "$here/compare.py" "$w"
time python3 -B "$here/replay.py" "$w" export
time bash "$here/run.sh" "$w" build
time bash "$here/run.sh" "$w" replay
time python3 -B "$here/replay.py" "$w" check
(
  cd "$w"
  time ./aspect-release --test >unit.log 2>&1
  time mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' >focused.log 2>&1
)
# Localize poor quadrature independently of the primary refinement sweep.
time python3 -B "$here/paths.py" "$w" quad-64 quad-128 | tee "$w/coarse.log"
time python3 -B "$here/resolution.py" "$w"
time python3 -B "$here/plot.py" "$w"
