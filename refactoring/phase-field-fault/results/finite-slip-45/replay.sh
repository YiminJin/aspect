#!/usr/bin/env bash
# Run at the repository root, with the MPI libraries for the release build.
set -eu
build=$(realpath "$1")
mpi=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
pilot="$PWD/benchmarks/growing_fault/nodal_friction"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B "$pilot/finite_slip.py" > "$work/preflight.json"
compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
cmake -S "$pilot" -B "$work/plugin" -DAspect_DIR="$build" -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/plugin" -j3
run() {
  python3 -B "$pilot/run.py" "$build/aspect-release" "$work/plugin/libnodal_pilot.release.so" "$work/$1" \
    --mode finite-slip --cells 64 --duration .01 --order 6 --solver 'distributed Krylov' --speed "$2" --ranks "$3" --mpi "$mpi"
}
check() {
  python3 -B "$pilot/check_finite_slip.py" "$work/$1" "$2" "$work/results" "${@:3}"
}
run static 0 1
check static 0
run moving-1 6 1
# Replicate the same translating case on two ranks if a physical gate failed.
status=0
check moving-1 6 || status=$?
run moving-2 6 2
check moving-2 6 --compare "$work/moving-1" || status=$?
exit "$status"
