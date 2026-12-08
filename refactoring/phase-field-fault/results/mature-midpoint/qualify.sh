#!/usr/bin/env bash
# Run from the ASPECT checkout root. Supply a configured Release build,
# a fresh destination and an MPI launcher accepting "-np <count>".
set -euo pipefail
sdk=$(realpath "$1")
work=$(realpath -m "$2")
mpi=$(command -v "$3")
mpi=$(realpath "$mpi")
mkdir "$work"
export ASPECT_SOURCE_DIR="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
exe="$sdk/aspect-release"
cmake --build "$sdk" --target aspect.exe.release -j2
declare -A sources=([patch]=benchmarks/fixed_fault/midpoint_patch [probe]=benchmarks/fixed_fault/coupled_newton
                    [bp3]=benchmarks/bp3_qd_thrust [layered]=benchmarks/layered_moving_fault [growing]=benchmarks/growing_fault [ridge]=benchmarks/fixed_fault/phase_ridge)
for name in patch probe bp3 layered growing ridge; do
    cmake -S "${sources[$name]}" -B "$work/$name" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$work/$name" -j1
done
cmake -S tests -B "$work/retry" -DAspect_DIR="$sdk" -DASPECT_BINARY="$exe" -DASPECT_RUN_ALL_TESTS=ON
cmake --build "$work/retry" --target fixed_fault dg_stress_spin_order dg_stress_transport -j1
mkdir -p "$work/prefix/bin"
ln -s "$exe" "$work/prefix/bin/aspect-release"
ln -s "$PWD/benchmarks" "$work/prefix/benchmarks"
ln -s "$PWD/data" "$work/prefix/data"
(cd "$sdk/unit_tests" && "$exe" --test 'Mature midpoint Maxwell*' -s) > "$work/point.log"
python3 -B benchmarks/fixed_fault/midpoint_patch/check.py "$exe" "$work/patch/libmature_midpoint_patch.release.so" "$work/patch-runs" --mpiexec "$mpi" | tee "$work/rows.log"
for mode in hook-clamped missing duplicate; do
    python3 -B benchmarks/fixed_fault/midpoint_patch/check.py "$exe" "$work/patch/libmature_midpoint_patch.release.so" \
        "$work/datum-$mode" --stage-datum "$mode" --ranks 1
done
python3 -B benchmarks/fixed_fault/coupled_newton/check_prescribed.py "$work/prefix" \
    "$work/probe/libmature_newton_probe.release.so" "$work/bp3/libbp3_qd.release.so" \
    "$work/layered/liblayered_moving_fault.release.so" "$work/retry/libfixed_fault.release.so" "$work/prescribed" --mpiexec "$mpi" | tee "$work/mature.log"
python3 -B benchmarks/fixed_fault/curved_mature/check_restart.py "$work/prefix" "$work/layered/liblayered_moving_fault.release.so" \
    "$work/retry/libfixed_fault.release.so" "$work/interior" --mpiexec "$mpi" | tee "$work/interior.log"
python3 -B benchmarks/fixed_fault/phase_ridge/check_pressure.py "$exe" "$work/ridge/libphase_ridge.release.so" "$work/fixed-interior" --lifecycle
ctest --test-dir "$work/retry" -j1 -R '^(fixed_fault|dg_stress_spin_order|dg_stress_transport)$' --output-on-failure
python3 -B refactoring/phase-field-fault/results/transport-all-faults/lifecycle.py "$exe" "$work/growing/libgrowing_fault_checks.release.so" \
    "$work/growth-lifecycle" --ranks 2 --mpiexec "$mpi" | tee "$work/growth-lifecycle.log"
for ranks in 1 2; do
    python3 -B benchmarks/growing_fault/check_linear_backends.py run "$exe" "$work/seed-$ranks" \
        --case seed --solver 'distributed Krylov' --steps 3 --ranks "$ranks" --mpiexec "$mpi"
done
python3 -B benchmarks/growing_fault/check_linear_backends.py compare "$work/seed-1/output" "$work/seed-2/output" | tee "$work/partition.csv"
