#!/usr/bin/env bash
# From the source root with the release build environment loaded. Use a new directory.
set -eu
build=$(realpath "$1")
mpi=$(realpath "$2")
d=$(realpath -m "$3")
mkdir "$d"
root=$PWD
p=$root/refactoring/phase-field-fault/results/shared-midpoint-transport
hist=$p/../cohesive-history-transport
pilot=$root/benchmarks/growing_fault/nodal_friction
export ASPECT_SOURCE_DIR=$root
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
exe=$build/aspect-release
compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
for pair in "receivers:$p" "nodal:$pilot" "growing:$root/benchmarks/growing_fault" "hist:$hist" "layered:$root/benchmarks/layered_moving_fault"; do
  cmake -S "${pair#*:}" -B "$d/${pair%%:*}" -DAspect_DIR="$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$compiler"
  cmake --build "$d/${pair%%:*}" -j4
done
material=$d/hist/libloaded_parcel.release.so
growing=$d/growing/libgrowing_fault_checks.release.so
receiver=$d/receivers/libmidpoint_receivers.release.so
plugin=$d/nodal/libnodal_pilot.release.so
mkdir -p "$d/prefix/bin"
ln -s "$exe" "$d/prefix/bin/aspect-release"
for folder in benchmarks tests data; do ln -s "$root/$folder" "$d/prefix/$folder"; done

"$exe" --test
python3 -B benchmarks/fixed_fault/check_transport.py "$exe" "$d/receivers" "$d/mature" --mpiexec "$mpi"
python3 -B "$p/patches.py" "$exe" "$receiver" "$growing" "$material" "$d/patch" "$mpi"
python3 -B benchmarks/fixed_fault/curved_mature/check_restart.py "$d/prefix" "$d/layered/liblayered_moving_fault.release.so" "$d/receivers/libfixed_fault.release.so" "$d/checkpoints" --mpiexec "$mpi"
python3 -B benchmarks/explicit_dg_transport/check.py "$exe" "$d/receivers" "$d/mixed" --only mixed --mpiexec "$mpi"
python3 -B "$p/../transport-all-faults/lifecycle.py" "$exe" "$growing" "$d/lifecycle" --positive --mpiexec "$mpi"

python3 -B "$hist/translation.py" "$exe" "$growing" "$material" "$d/flux-input" --cells 16 --solver 'distributed Krylov' --input-only
python3 -B "$hist/band.py" "$exe" "$growing" "$material" "$d/frozen-input" --input-only
python3 -B "$hist/band.py" "$exe" "$growing" "$material" "$d/growing-input" --evolving "$d/frozen-input/output" --input-only
status=0
python3 -B "$p/parcel_checks.py" "$exe" "$receiver" "$mpi" "$d/parcel" "$d/flux-input" "$d/frozen-input" "$d/growing-input" > "$d/parcel.log" 2>&1 || status=$?
cat "$d/parcel.log"
if (( status )); then grep -q 'Endpoint damage ordering failed' "$d/parcel.log" || exit "$status"; fi
moving_status=0
bash "$pilot/replay.sh" "$exe" "$plugin" "$mpi" "$d/replay" > "$d/moving.log" 2>&1 || moving_status=$?
cat "$d/moving.log"
if (( moving_status )); then grep -q 'moving-1 knot momentum' "$d/moving.log" || exit "$moving_status"; fi
python3 -B "$pilot/plot.py" "$d/replay" "$d/comparison.png"
for nx in 32 64; do
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$d/outgoing$nx" --mode outgoing --cells "$nx" --mpi "$mpi"
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$d/aligned-outgoing$nx" --mode outgoing --cells "$nx" --align-source --mpi "$mpi"
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$d/short$nx" --mode moving --duration .005 --cells "$nx" --mpi "$mpi"
done
python3 -B "$pilot/run.py" "$exe" "$plugin" "$d/outgoing-short" --mode outgoing --duration .005 --mpi "$mpi"
python3 -B "$p/isolation.py" "$d" "$d/isolation.csv"
exit $((status || moving_status))
