#!/bin/bash
# Run from the ASPECT root with the pinned local Release SDK. One new work
# directory, one writer per case, one thread per rank. Stop on driver errors.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
g=$(realpath "$(dirname "$0")")
prior=$(dirname "$g")/nonuniform-normal-cuts
crop=$(dirname "$g")/overnight-4b-to-6/5/crop.py
w=$(realpath -m "${1:?supply an absent scratch directory}")
x=$w/original
y=$w/candidate
export MPLCONFIGDIR=$w/mpl

baseline() {
  mkdir "$w"
  mkdir "$w/measure"
  git status --porcelain -uall > "$w/status"
  git rev-parse HEAD > "$w/head"
  bash "$prior/verify.sh" "$x" build_experiment
  bash "$prior/cases.sh" "$x" controls
  if [[ -z ${ARCHIVE:-} ]]; then
    bash "$prior/cases.sh" "$x" mesh
    for route in cut nodal; do
      python3 "$prior/run.py" "$x" "$route-p4" "$route" 16 8 4 --mpa 110
    done
    python3 "$prior/run.py" "$x" cut-q8 cut 16 8 8 --mpa 110
    python3 "$prior/run.py" "$x" refine-q8 cut 32 8 8 --mpa 110
    bash "$prior/cases.sh" "$x" ranks
  fi
  python3 "$g/capture.py" "$x" "$w/frozen"
  if python3 "$prior/run.py" "$w/frozen" slow cut 16 8 4 --clean; then exit 1; fi
  for f in fields-1-0.txt work.txt stations-1-0.txt; do cmp "$x/slow/$f" "$w/frozen/slow/$f"; done
}

reference() {
  if [[ -f "$g/../../stage12b_checks.py" ]]; then
    python3 "$g/../../stage12b_checks.py" > "$w/measure/supplied.txt"
  else
    echo "Author's separate reference absent. See supplied.txt for its archived output." >&2
  fi
  cp "$w/frozen/slow/stations-1-0.txt" "$w/measure/labels.txt"
  g++ -std=c++17 -O2 "$g/replay.cc" -o "$w/replay" -lquadmath
  "$w/replay" "$w/frozen/slow/primitive-0.txt" > "$w/points" 2> "$w/frozen-work"
  g++ -std=c++17 -O2 "$g/controls.cc" -o "$w/controls-test" -lquadmath
  "$w/controls-test" > "$w/controls"
  python3 "$g/uncertainty.py" "$w/frozen/slow" "$w/measure"
}

candidate() {
  for part in history assembly; do
    python3 "$g/private_build.py" "$x" "$y" "$part" > "$w/$part.log" 2>&1
  done
  sha256sum "$y/experiment/aspect-release"
}

simulator() {
  bash "$g/cases.sh" "$y" first
  for name in slow slow-retry; do test -s "$y/$name/accepted.txt"; done
  local jobs=()
  for group in probes weak strong time; do
    bash "$g/cases.sh" "$y" "$group" &
    jobs+=("$!")
  done
  for job in "${jobs[@]}"; do wait "$job"; done
  for group in labels short finer ranks split serial resolution stations; do bash "$g/cases.sh" "$y" "$group"; done
}

timing() {
  for trial in 1 2 3; do
    local order=("$x" "$y")
    if [[ $trial == 2 ]]; then order=("$y" "$x"); fi
    for root in "${order[@]}"; do
      python3 "$prior/run.py" "$root" "timed$trial" cut 16 8 4 --steps 2
    done
  done
}

controls() {
  mkdir "$w/unit"
  (cd "$w/unit" && mpirun -np 1 "$y/experiment/aspect-release" --test > unit.log 2>&1)
  grep 'All tests passed' "$w/unit/unit.log"
  for root in "$x" "$y"; do python3 "$crop" "$root/experiment/aspect-release" "$root/bp" --end 1; done
  for file in "$x"/bp/output/{fault-profile-*,bp3-compression.txt,bp3-mesh.txt}; do
    cmp "$file" "$y/bp/output/$(basename "$file")"
  done
}

review() {
  python3 "$g/evidence.py" "$w" "${ARCHIVE:-$x}"
  python3 "$g/returns.py" "$w" "${ARCHIVE:-$x}"
  python3 "$g/trajectory.py" "$w"
  python3 "$g/inventory.py" "$w"
  python3 "$g/figure.py" "$w/measure"
}

shift
if [[ $# -eq 0 ]]; then set -- baseline reference candidate simulator controls timing review; fi
for group in "$@"; do
  case "$group" in
    baseline|reference|candidate|simulator|controls|timing|review) "$group" ;;
    *) exit 2 ;;
  esac
done
