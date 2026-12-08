#!/usr/bin/env bash
# Replay from the ASPECT checkout. Each snapshot contains a Release executable,
# matching plugins, and prefix/{data,benchmarks} pointing into the checkout.
set -euo pipefail
snapshot=$(realpath "$1")
mpi=$(realpath "$2")
work=$(realpath -m "$3")
repeat_plugin=$(realpath "$4")
mkdir -p "$work"
[[ ! -e "$work/mature-work" ]]
reference=()
pulse_reference=()
if [[ $# == 5 ]]; then
    reference=(--baseline "$(realpath "$5")/mature-work")
    pulse_reference=(--baseline "$(realpath "$5")/pulse")
fi
export ASPECT_SOURCE_DIR="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
prefix=$snapshot/prefix
exe=$prefix/bin/aspect-release
so=$snapshot/plugins
older=refactoring/phase-field-fault/results/shared-fault-newton
bench=benchmarks/fixed_fault
checks=$(dirname "$0")
plugins=("$so/libmature_newton_probe.release.so" "$so/libbp3_qd.release.so" "$so/liblayered_moving_fault.release.so")
python3 -B "$older/mature.py" "$prefix" "${plugins[@]}" "$work/mature-work" --mpiexec "$mpi" "${reference[@]}" > "$work/mature-work.log" 2>&1
python3 -B "$bench/midpoint_patch/check.py" "$exe" "$so/libmature_midpoint_patch.release.so" "$work/patch" --mpiexec "$mpi" > "$work/patch.log" 2>&1
python3 -B "$bench/coupled_newton/check_prescribed.py" "$prefix" "${plugins[@]}" "$so/libfixed_fault.release.so" "$work/prescribed" --mpiexec "$mpi" > "$work/prescribed.log" 2>&1
python3 -B "$bench/phase_ridge/check_pressure.py" "$exe" "$so/libphase_ridge.release.so" "$work/interior" --lifecycle > "$work/interior.log" 2>&1
python3 -B "$older/mature_cutback.py" "$exe" "$so/libfixed_fault.release.so" "$work/pulse" "${pulse_reference[@]}" > "$work/pulse.log" 2>&1
python3 -B "$checks/check_mature_repeat.py" "$snapshot" "$repeat_plugin" "$work" > "$work/same-duration.log" 2>&1
python3 -B "$checks/check_mature_initial_stress.py" "$snapshot" "$work" > "$work/zero-duration.log" 2>&1
if [[ $# == 5 ]]; then
    python3 -B "$checks/compare_mature_records.py" "$5" "$work" > "$work/compare-mature.log" 2>&1
fi
