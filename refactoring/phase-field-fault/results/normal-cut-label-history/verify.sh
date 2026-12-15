#!/bin/bash
# Run from the checkout root. Only a new destination is created.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
g=$(realpath "$(dirname "$0")")
prior=$(dirname "$g")/nonuniform-normal-cuts
baseline=$(dirname "$g")/normal-cut-signed-work
crop=$(dirname "$g")/overnight-4b-to-6/5/crop.py
author=$(realpath -m "$g/../../stage12b_time_check.py")
w=$(realpath -m "${1:?supply a fresh scratch path}")
x=$w/replay
y=$w/experiment
cache=$(realpath -m "${STAGE12B:-$w/cache}")
export MPLCONFIGDIR=$w/mpl

prepare() {
  mkdir "$w"
  mkdir "$x" "$w/measure"
  git status --porcelain -uall > "$w/status"
  git rev-parse HEAD > "$w/head"
  if [[ -z ${STAGE12B:-} ]]; then
    bash "$prior/verify.sh" "$w/original" build_experiment
    for unit in history assembly; do
      python3 "$baseline/private_build.py" "$w/original" "$cache" "$unit" > "$w/base-$unit.log" 2>&1
    done
  fi
  for dir in experiment operator base; do ln -s "$cache/$dir" "$x/$dir"; done
  sha256sum "$x/experiment/aspect-release" "$x/operator/libfracture_rows.release.so"
}

replay() {
  original() { python3 "$baseline/run.py" "$x" "$1" cut 16 8 4 "${@:2}"; }
  original slow --clean
  original slow-retry --retry
  original history --steps 2
  original restart --steps 2 --resume history
  original t55-32 --steps 32 --dt .015625
  for load in 55 110; do
    if original "t$load-8" --steps 8 --dt .0625 --mpa "$load"; then exit 1; fi
  done
  local args=()
  if [[ -d "$cache/fine55" ]]; then args=(--runs "$cache"); fi
  python3 "$g/projection/condition.py" "$w/projection" "${args[@]}"
  (cd "$g" && python3 -c 'from controls import *; replay(Path(sys.argv[1]),Path(sys.argv[2]))' "$w" "$cache")
  if [[ -f "$author" ]]; then
    mkdir "$w/supplied"
    ln -s "$PWD/refactoring" "$w/supplied/refactoring"
    (cd "$w/supplied" && python3 -u "$author" --radau --space > reference.log)
  fi
}

build() {
  for unit in history assembly; do
    python3 "$g/build.py" "$cache" "$y" "$unit" > "$w/$unit.log" 2>&1
  done
  sha256sum "$y/experiment/aspect-release"
}

simulator() {
  for group in warm new old verify interrupted comparison mesh ranks; do
    bash "$g/cases.sh" "$y" "$group"
  done
  for group in extra matched parallel; do bash "$g/refine.sh" "$y" "$group"; done
}

controls() {
  mkdir "$w/unit"
  (cd "$w/unit" && mpirun -np 1 "$y/experiment/aspect-release" --test > unit.log 2>&1)
  grep 'All tests passed' "$w/unit/unit.log"
  python3 "$crop" "$y/experiment/aspect-release" "$w/bp" --end 1
  local old=$cache/bp
  if [[ ! -d "$old" ]]; then
    old=$w/bp-original
    python3 "$crop" "$x/experiment/aspect-release" "$old" --end 1
  fi
  for file in "$old"/output/{fault-profile-*,bp3-compression.txt,bp3-mesh.txt}; do
    cmp "$file" "$w/bp/output/$(basename "$file")"
  done
}

reduced() {
  bash "$g/time/verify.sh" "$w/time"
  bash "$g/space/cases.sh" "$w/space/main"
}

review() {
  python3 "$g/controls.py" "$w" "$cache"
  python3 "$g/identities.py" "$w"
  python3 "$g/physical.py" "$w"
}

shift
if [[ $# -eq 0 ]]; then set -- prepare replay build simulator controls reduced review; fi
for stage in "$@"; do
  case "$stage" in
    prepare|replay|build|simulator|controls|reduced|review) "$stage" ;;
    *) exit 2 ;;
  esac
done
