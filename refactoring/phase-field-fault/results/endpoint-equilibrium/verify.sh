#!/bin/bash
# From the worktree root. Use an absent scratch destination.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
c=$here/../midpoint-history
w=$(realpath "$1")
mkdir "$w" "$w/data" "$w/cpp" "$w/sims"
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
if [[ -n ${2:-} ]]; then
  base=$(realpath "$2")
else
  base=$w/initial
  mkdir "$base"
  time python3 "$here/../cohesive-section/paths.py" "$base" base-128 base-1024 fine-2048 base-4096
fi
if [[ -n ${3:-} ]]; then
  cp "$3" "$w/cpp/aspect-release"
else
  time python3 "$here/../overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" "$w/release"
  cp "$w/release/aspect-release" "$w/cpp/"
fi
if [[ -n ${4:-} ]]; then
  cp "$4" "$w/sims/aspect-release"
else
  time python3 "$here/instrument.py" "$PWD/build-handoff/build" "$w/traced"
  cp "$w/traced/aspect-release" "$w/sims/"
fi
for test in endpoint controls line cost ramp coupled turn; do
  echo "Running $test"
  time python3 "$here/$test.py" "$base" "$w/data"
done
time python3 "$here/maxwell.py" "$w/data"
cp "$c/run.sh" "$here/probe.cc" "$w/cpp/"
time python3 "$here/replay.py" "$base" "$w/cpp" export
time bash "$w/cpp/run.sh" "$w/cpp" build
time bash "$w/cpp/run.sh" "$w/cpp" replay
time python3 "$here/replay.py" "$base" "$w/cpp" check
cp "$w/cpp/operators.csv" "$w/data/"
time python3 "$here/fixture.py" "$base" "$w/sims"
time bash "$w/sims/simulator.sh" "$w/sims" build
time bash "$here/simulate.sh" "$base" "$w/sims"
time python3 "$here/publication.py" "$w/sims" "$w/data"
time python3 "$here/flux.py" "$w/sims" "$w/data"
(
  cd "$w/sims"
  time ./aspect-release --test > unit.log 2>&1
  time mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' > focused.log 2>&1
)
unzip -q "$here/../../stage9d_reference.zip" -d "$w/ref"
time python3 "$w/ref/stage9d_reference.py" "$w/ref/inputs" "$w/original"
time python3 "$here/audit.py" "$w/data" "$w/ref/results"
time python3 "$here/plot.py" "$w/data"
