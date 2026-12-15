#!/bin/bash
# One fresh scratch directory. Individual modes also serve as restart points.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
here=$(realpath "$(dirname "$0")")
e=$(dirname "$here")
r=$e/overnight-4b-to-6
n=$e/endpoint-equilibrium
w=$(realpath -m "${1:?provide an absent scratch directory}")
export MPLCONFIGDIR=$w/mpl
sdk=$PWD/build-handoff/build
base=$w/bp/final

prepare() {
  if [[ -e $w ]]; then
    echo "Use an absent directory for a fresh run" >&2
    exit 1
  fi
  mkdir "$w" "$w/bp" "$w/measure"
  git rev-parse HEAD > "$w/head"
  git status --porcelain -uall > "$w/status"
  if [[ -n ${STAGE11_RELEASE_DIR:-} ]]; then
    cp -r "$STAGE11_RELEASE_DIR" "$base"
  else
    python3 "$r/4c/build.py" "$sdk" "$base" > "$w/base.log" 2>&1
  fi
  sha256sum "$base/aspect-release"
}

endpoint() {
  mkdir "$w/initial" "$w/sims"
  python3 "$e/cohesive-section/paths.py" "$w/initial" base-128 base-256
  g++ -O2 -Wall -std=c++17 "$here/slab.cc" -o "$w/slab"
  python3 "$here/endpoint_check.py" "$w"
  python3 "$here/inventory.py" "$w"
  python3 "$n/fixture.py" "$w/initial" "$w/sims"
  bash "$w/sims/simulator.sh" "$w/sims" build
  python3 "$here/build.py" "$base" "$w/history" > "$w/history.log" 2>&1
  cp "$w/history/aspect-release" "$w/sims/"
  bash "$n/simulate.sh" "$w/initial" "$w/sims"
  python3 "$n/publication.py" "$w/sims" "$w/measure"
  python3 "$n/flux.py" "$w/sims" "$w/measure"
  for f in legs publication exchange; do cmp "$n/$f.csv" "$w/measure/$f.csv"; done
  sed -e '/case "$2" in/a\  z|zrestart|pair) cp "$w/native.txt" "$target/native"; touch "$target/fixed" "$target/compatible";;' \
      -e 's/== resumed/== zrestart/' -e 's|"$w/twin/output|"$w/z/output|' \
      -e 's/mpirun -np 1/mpirun -np ${RANKS:-1}/' "$w/sims/simulator.sh" > "$w/sims/quiet.sh"
  for mode in z zrestart pair; do
    ranks=1
    if [[ $mode == pair ]]; then ranks=2; fi
    RANKS=$ranks bash "$w/sims/quiet.sh" "$w/sims/compatible" "$mode"
  done
  cmp "$w/sims/compatible/"{z,zrestart}/step-2-0.txt
}

combined() {
  python3 "$here/combine.py" "$base" "$w/combined" > "$w/combined.log" 2>&1
  python3 "$here/simulator.py" "$w" build
  for prefix in '' audit-; do
    for mode in both pair restart clean reject reverse storage recovery projection transfer; do
      python3 "$here/simulator.py" "$w" "$prefix$mode"
    done
  done
  python3 "$here/publication_check.py" "$w"
}

cycles() {
  python3 "$here/simulator.py" "$w" cycle-128
  # Keep the failed 256-cell projection controls distinct from a
  # converged trajectory. Stop on any unexpected failure.
  for mode in cycle distributed uniform; do
    folder=$mode
    if [[ $mode == cycle ]]; then folder=audit-cycle; fi
    if ! python3 "$here/simulator.py" "$w" "$mode-256"; then
      grep -aE "UMFPACK midpoint solve failed|Growing Krylov failed" "$w/cycle-256/$folder/run.log"
    fi
  done
  python3 "$here/lift.py" "$w" > "$w/lift.log" 2>&1
  python3 "$here/lift.py" "$w" direct-lift > "$w/direct-lift.log" 2>&1
  python3 "$here/simulator.py" "$w" lift-128
  if ! python3 "$here/simulator.py" "$w" lift-256; then
    grep -aF "Growing Krylov failed" "$w/cycle-256/lift/run.log"
  fi
  python3 "$here/simulator.py" "$w" direct-lift-256
  python3 "$here/simulator.py" "$w" direct-lift-128
  python3 "$here/cycle_check.py" "$w"
}

prior() {
  bash "$e/front-transfer/verify.sh" "$w/10d" "$base/aspect-release" > "$w/10d.log" 2>&1
  for f in unsplit ambiguity translated cancellation; do
    cmp "$e/front-transfer/$f.csv" "$w/10d/data/$f.csv"
  done
  mkdir "$w/locking"
  (cd "$w/locking" && python3 "$e/transverse-rsf/sections.py" > log)
  cmp "$e/transverse-rsf/sections.csv" "$w/locking/sections.csv"
}

sections() {
  python3 "$here/queries.py" "$w"
  mkdir "$w/precise"
  ln -s "$w"/{10d,combined,queries-*} "$w/precise/"
  bash "$here/operator.sh" "$w" build first > "$w/plugin.log" 2>&1
  bash "$here/operator.sh" "$w/precise" build > "$w/precise/plugin.log" 2>&1
  for run in "$w" "$w/precise"; do
    for n in 16 32 64 128; do
      for ranks in 1 2; do bash "$here/operator.sh" "$run" cuts "$n" "$ranks"; done
    done
  done
  python3 "$here/cut_check.py" "$w"
  python3 "$here/oblique_precision.py" "$w"
  python3 "$here/receivers.py" "$w" prepare
  for n in 32 64 128; do bash "$here/operator.sh" "$w/precise" receivers "$n" 1; done
  python3 "$here/receivers.py" "$w" check
  for run in clocks reaction; do
    mkdir "$w/$run"
    ln -s "$w"/{10d,combined,precise/plugin-build} "$w/$run/"
  done
  python3 "$here/sequence.py" "$w" prepare
  for n in 32 64 128; do
    for ranks in 1 2; do bash "$here/operator.sh" "$w/clocks" sequence "$n" "$ranks"; done
  done
  python3 "$here/sequence.py" "$w" check
  for ranks in 1 2; do bash "$here/operator.sh" "$w/reaction" cancel 8 "$ranks"; done
  python3 "$here/scalar_check.py" "$w"
  python3 "$here/matrix_check.py" "$w"
}

between() {
  mkdir "$w/between"
  ln -s "$w"/{10d,combined,precise/plugin-build} "$w/between/"
  python3 "$here/between.py" "$w" prepare
  for n in 32 64 128; do
    for ranks in 1 2; do bash "$here/operator.sh" "$w/between" sequence "$n" "$ranks"; done
  done
  python3 "$here/between.py" "$w" check
}

narrow() {
  mkdir "$w/narrow"
  ln -s "$w"/{10d,combined,precise/plugin-build} "$w/narrow/"
  python3 "$here/narrow.py" "$w" prepare
  for n in 16 32 64 128; do
    for ranks in 1 2; do bash "$here/operator.sh" "$w/narrow" cuts "$n" "$ranks"; done
  done
  python3 "$here/narrow.py" "$w" check
}

crossings() {
  for level in 0 1; do
    sub=$w/refine-$level
    mkdir "$sub"
    ln -s "$w"/{10d,combined,precise/plugin-build} "$sub/"
    python3 "$here/crossings.py" "$w" "$level"
    for n in 16 32 64 128; do
      for ranks in 1 2; do bash "$here/operator.sh" "$sub" cuts "$n" "$ranks"; done
    done
  done
  python3 "$here/crossings.py" "$w" 2
}

motion() {
  python3 "$here/translate.py" "$w" plugin build > "$w/translation.log" 2>&1
  if ! python3 "$here/translate.py" "$w" first; then
    grep -aF "First condensed free row exceeding the norm budget" "$w/moving/first/run.log"
  fi
  python3 "$here/translate.py" "$w" krylov pair
  python3 "$here/translation_check.py" "$w"
}

partitions() {
  bash "$here/ranks.sh" "$w"
}

mature() {
  python3 "$r/5/observe.py" "$w/bp" > "$w/observer.log" 2>&1
  mkdir "$w/baseline" "$w/baseline/tables"
  cp -r "$base" "$w/bp/tensor" "$w/baseline/"
  python3 "$r/5/crop.py" "$base/aspect-release" "$w/baseline/bp-ref"
  bash "$r/5/run.sh" "$w/baseline" serial
  bash "$r/5/run.sh" "$w/baseline" pairs
  python3 "$r/5/check.py" "$w/baseline" "$w/baseline/tables"
  bash "$here/bp.sh" "$w"
  for trial in baseline-1 candidate-1 candidate-2 baseline-2; do
    python3 "$here/cost.py" "$w" "$trial"
  done
}

regress() {
  bash "$here/controls.sh" "$w" candidate
  bash "$here/controls.sh" "$w" pressure
}

review() {
  python3 "$here/audit.py" "$w"
  python3 "$here/plot.py" "$w"
}

if [[ $# == 1 ]]; then
  set -- "$w" prepare endpoint combined cycles prior sections between narrow crossings motion partitions mature regress review
fi
shift
for group in "$@"; do
  case "$group" in
    prepare|endpoint|combined|cycles|prior|sections|between|narrow|crossings|motion|partitions|mature|regress|review)
      echo "$(date -Iseconds) $group"
      time "$group"
      echo "$group" >> "$w/completed" ;;
    *) echo "Unknown group $group" >&2; exit 2 ;;
  esac
done
