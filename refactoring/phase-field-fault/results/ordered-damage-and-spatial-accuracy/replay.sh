#!/usr/bin/env bash
# Run at the source root with the release build's MPI and library environment.
set -eu
build=$(realpath "$1")
mpi=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
pilot=$PWD/benchmarks/growing_fault/nodal_friction
report=$PWD/refactoring/phase-field-fault/results/ordered-damage-and-spatial-accuracy
exe=$build/aspect-release
compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
export ASPECT_SOURCE_DIR=$PWD
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for pair in "nodal:$pilot" "growing:$pilot/.." "parcel:$report/../cohesive-history-transport" "receivers:$report/../shared-midpoint-transport" "flux:$report"; do
  cmake -S "${pair#*:}" -B "$work/${pair%%:*}" -DAspect_DIR="$build" -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$work/${pair%%:*}" -j4
done
"$exe" --test
growing=$work/growing/libgrowing_fault_checks.release.so
python3 -B "$report/check_order.py" "$exe" "$mpi" "$growing" "$work/parcel/libloaded_parcel.release.so" "$work/receivers/libmidpoint_receivers.release.so" "$work/flux/libordered_damage_flux.release.so" "$work/order"
python3 -B "$report/../transport-all-faults/lifecycle.py" "$exe" "$growing" "$work/lifecycle" --positive --mpiexec "$mpi"
python3 -B benchmarks/explicit_dg_transport/check.py "$exe" "$work/receivers" "$work/mixed" --only mixed --mpiexec "$mpi"
python3 -B benchmarks/fixed_fault/check_transport.py "$exe" "$work/receivers" "$work/mature" --mpiexec "$mpi"
plugin=$work/nodal/libnodal_pilot.release.so
measure=()
for n in 16 32 48 64 80; do
  ranks=2
  if (( n==80 )); then ranks=4; fi
  for mode in moving outgoing; do
    python3 -B "$pilot/run.py" "$exe" "$plugin" "$work/$mode$n" --mode "$mode" --cells "$n" --mpi "$mpi" --ranks "$ranks"
  done
  measure+=(--sharp "$n" "$work/moving$n" --outgoing "$n" "$work/outgoing$n")
done
for ranks in 1 2; do
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$work/smooth-r$ranks" --mode smooth --cells 64 --mpi "$mpi" --ranks "$ranks"
  measure+=(--smooth 64 "$work/smooth-r$ranks")
done
python3 -B "$report/spatial.py" "$work/accuracy.csv" "${measure[@]}"
python3 -B "$report/plot.py" "$work/accuracy.csv" "$work/refinement.png"
