#!/bin/bash
# Run at the worktree root, with the local Release handoff SDK and plugins.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
g=$(realpath "$(dirname "$0")")
r=$(dirname "$g")/overnight-4b-to-6
w=$(realpath -m "${1:?supply a new scratch directory}")
export MPLCONFIGDIR=$w/mpl
sdk=$PWD/build-handoff/build

build_experiment() {
  mkdir "$w"
  mkdir "$w/measure"
  git rev-parse HEAD > "$w/head"
  git status --porcelain -uall > "$w/status"
  python3 "$r/4c/build.py" "$sdk" "$w/base" > "$w/base.log" 2>&1
  bash "$g/plugin.sh" "$w" > "$w/plugin.log" 2>&1
  python3 "$g/build_experiment.py" "$w" > "$w/build.log" 2>&1
  (cd "$w" && sha256sum base/aspect-release experiment/aspect-release operator/libfracture_rows.release.so)
}

controls() {
  mkdir "$w/unit"
  (cd "$w/unit" && mpirun -np 1 "$w/experiment/aspect-release" --test > unit.log 2>&1)
  grep 'All tests passed' "$w/unit/unit.log"
  for name in base experiment; do
    python3 "$r/5/crop.py" "$w/$name/aspect-release" "$w/bp-$name"
  done
  for file in "$w"/bp-base/output/{fault-profile-*,bp3-compression.txt,bp3-mesh.txt}; do
    cmp "$file" "$w/bp-experiment/output/$(basename "$file")"
  done
}

mechanics() {
  # Four independent serial cases at most. Cost columns include contention.
  local jobs=()
  for group in nodal mesh labels controls; do
    bash "$g/cases.sh" "$w" "$group" &
    jobs+=("$!")
  done
  for job in "${jobs[@]}"; do wait "$job"; done
  bash "$g/cases.sh" "$w" cross
  bash "$g/cases.sh" "$w" ranks
}

review() {
  python3 "$g/checks.py" "$w"
  python3 "$g/uncertainty.py" "$w"
  python3 "$g/compare.py" "$w" equations
  python3 "$g/compare.py" "$w" nodal
  python3 "$g/figure.py" "$w"
  python3 "$g/summary.py" "$w"
}

shift
if [[ $# -eq 0 ]]; then set -- build_experiment controls mechanics review; fi
for group in "$@"; do
  case "$group" in
    build_experiment|controls|mechanics|review) "$group" ;;
    *) exit 2 ;;
  esac
done
