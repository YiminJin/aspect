#!/bin/bash
# Run from the worktree root. The last argument optionally reuses the Stage 9B fields.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
base="$here/../cohesive-section"
w=$(realpath "$1")
mkdir "$w" "$w/sim"
cp "$2" "$w/aspect-release"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR="$PWD" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl"
unset ASPECT_GENERATE_REFERENCE_OUTPUT
if [[ $# == 3 ]]; then
  inputs=$(realpath "$3")
else
  inputs="$w/initial"
  mkdir "$inputs"
  time python3 -B "$base/paths.py" "$inputs" base-{128,512,1024,4096} fine-2048 quad-2048
fi
time python3 -B "$here/../../stage9c_check.py" "$base" "$inputs" > "$w/companion.txt"
time python3 -B "$here/slip_control.py" "$inputs" "$w"
time python3 -B "$here/study.py" "$inputs" "$w" base-128 base-512 base-1024 fine-2048 base-4096 quad-2048 secondary
time python3 -B "$here/edge.py" "$inputs" "$w"
time python3 -B "$here/velocity.py" "$inputs" "$w"
time python3 -B "$here/resistance.py" "$inputs" "$w"
time python3 -B "$here/replay.py" "$inputs" "$w" export
time bash "$here/run.sh" "$w" build
time bash "$here/run.sh" "$w" replay
time python3 -B "$here/replay.py" "$inputs" "$w" check
time python3 -B "$here/simulator.py" "$inputs" "$w/sim"
time bash "$here/simulator.sh" "$w/sim" build
time bash "$here/simulator.sh" "$w/sim" twin
time bash "$here/simulator.sh" "$w/sim" resumed
cmp "$w/sim/"{twin,resumed}/step-2-0.txt
time python3 -B "$here/simulator.py" "$inputs" "$w/sim" "$w/sim/twin"
(
  cd "$w"
  time ./aspect-release --test >unit.log 2>&1
  time mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' >focused.log 2>&1
)
mkdir "$w/law"
ln -s "$w/sim/operator" "$w/law/operator"
time python3 -B "$here/simulator.py" "$inputs" "$w/law" signed
time bash "$here/simulator.sh" "$w/law" signed
time python3 -B "$here/simulator.py" "$inputs" "$w/law" "$w/law/signed" signed
cp "$w/sim/twin/simulator.csv" "$w/"
cp "$w/law/signed/simulator.csv" "$w/signed_simulator.csv"
time python3 -B "$here/audit.py" "$w"
time python3 -B "$here/plot.py" "$w"
