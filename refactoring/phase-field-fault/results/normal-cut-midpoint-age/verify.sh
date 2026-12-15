#!/bin/bash
# Start at the checkout root. Default order is serial, including all FE jobs.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
g=$(realpath "$(dirname "$0")")
prior=$(dirname "$g")/normal-cut-label-history
crop=$(dirname "$g")/overnight-4b-to-6/5/crop.py
w=$(realpath -m "${1:?supply a fresh scratch path}")
y=$w/simulator
cache=$(realpath -m "${STAGE12C:-$w/control/experiment}")
export MPLCONFIGDIR=$w/mpl

prepare() {
  mkdir "$w"
  mkdir "$y" "$w/measure"
  git status --porcelain -uall > "$w/status"
  git rev-parse HEAD > "$w/head"
  local author=$g/../../stage12c_midpoint_check.py
  if [[ -f $author ]]; then
    mkdir "$w/supplied"
    ln -s "$PWD/refactoring" "$w/supplied/refactoring"
    (cd "$w/supplied" && python3 -u "$author" --full > output.log)
  fi
}

build() {
  if [[ -z ${STAGE12C:-} ]]; then
    bash "$prior/verify.sh" "$w/control" prepare build
  fi
  bash "$g/plugin.sh" "$y" > "$w/plugin.log" 2>&1
  python3 "$g/assemble.py" "$cache" "$y" > "$w/assembly.log" 2>&1
  sha256sum "$cache/experiment/aspect-release" "$y/experiment/aspect-release" "$y/operator/libfracture_rows.release.so"
}

baseline() {
  if [[ -n ${PRIOR_RUN:-} ]]; then
    cmp "$PRIOR_RUN/own55-16/accepted.txt" "$y/uniform-old/accepted.txt"
  else
    local baseline=$w/baseline
    mkdir "$baseline"
    ln -s "$cache/experiment" "$baseline/experiment"
    ln -s "$cache/operator" "$baseline/operator"
    python3 "$prior/run.py" "$baseline" own55-16 cut 16 8 4 --own --steps 16 --dt .03125
    cmp "$baseline/own55-16/accepted.txt" "$y/uniform-old/accepted.txt"
  fi
}

regression() {
  mkdir "$w/unit"
  (cd "$w/unit" && mpirun -np 1 "$y/experiment/aspect-release" --test > unit.log 2>&1)
  grep 'All tests passed' "$w/unit/unit.log"
  python3 "$crop" "$y/experiment/aspect-release" "$w/bp" --end 1
  local old=${PRIOR_BP:-$w/bp-original}
  if [[ ! -d "$old" ]]; then
    python3 "$crop" "$cache/experiment/aspect-release" "$old" --end 1
  fi
  for file in "$old"/output/{fault-profile-*,bp3-compression.txt,bp3-mesh.txt}; do
    cmp "$file" "$w/bp/output/$(basename "$file")"
  done
}

shift
if [[ $# -eq 0 ]]; then
  set -- prepare build uniform baseline joint25 joint10 action acceleration serial parallel match regression reduced review
fi
for stage in "$@"; do
  case "$stage" in
    prepare|build|baseline|regression) "$stage" ;;
    uniform|joint25|joint10|action|acceleration|serial|parallel|match) bash "$g/cases.sh" "$y" "$stage" ;;
    reduced)
      python3 "$g/study.py" "$w" reference time
      python3 "$g/parent.py" "$w"
      python3 "$g/passive.py" "$w"
      ;;
    review)
      python3 "$g/observe.py" "$w" controls replay
      python3 "$g/figure.py" "$w/measure"
      ;;
    *) exit 2 ;;
  esac
done
