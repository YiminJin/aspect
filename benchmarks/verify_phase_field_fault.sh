#!/usr/bin/env bash
# Run the distributed examples from an installed Release prefix in a fresh directory.
# Usage: bash PREFIX/benchmarks/verify_phase_field_fault.sh DEST [MPIEXEC]
set -eu
examples=$(cd "$(dirname "$0")" && pwd -P)
export ASPECT_SOURCE_DIR=$(dirname "$examples")
aspect="$ASPECT_SOURCE_DIR/bin/aspect-release"
mpi=${2:-mpirun}
out=$(realpath -m "${1:?supply a new output directory}")
mkdir "$out"
cd "$out"
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
energy="$examples/phase_field_surface_energy"
ridge="$examples/fixed_fault/phase_ridge"
moving="$examples/layered_moving_fault"
growth="$examples/growing_fault"
pilot="$growth/nodal_friction"
scalar="$examples/explicit_dg_transport"

# A failed group must not hide independent checks. Keep prerequisites and
# their comparisons together, and propagate every failure to the caller.
failures=()
check_group() {
  local name=$1
  shift
  echo "Running $name"
  if ! "$@"; then
    failures+=("$name")
  fi
}

check_ridge() {
  python3 "$ridge/run.py" "$aspect" "$ridge/libphase_ridge.release.so" "$out/ridge/free-32" free 32 &&
    PYTHONPATH="$ridge" python3 -c 'from pathlib import Path; from check import check_case; check_case(Path("ridge"), "free", 32)'
}

check_curve() {
  python3 "$pilot/run.py" "$aspect" "$pilot/libnodal_pilot.release.so" "$out/curve" --mode signed-rsf --speed 0 --cells 64 &&
    python3 "$pilot/check_finite_slip.py" "$out/curve" 0 "$out/curve-check" --rsf
}

check_group layered python3 "$moving/check_review.py" "$aspect" "$moving/liblayered_moving_fault.release.so" "$out/moving"
check_group energy python3 "$energy/check.py" "$aspect" "$out/energy"
check_group energy-mpi python3 "$energy/check.py" "$aspect" "$out/energy-mpi" --mpi "$mpi"
check_group ridge check_ridge
check_group pressure python3 "$ridge/check_pressure.py" "$aspect" "$ridge/libphase_ridge.release.so" "$out/pressure"
check_group curve check_curve
check_group scalar python3 "$scalar/check_3d.py" "$aspect" "$scalar" "$out/scalar" --slabs-only --mpiexec "$mpi"

if ((${#failures[@]})); then
  printf 'Failed verification group %s\n' "${failures[@]}" >&2
  exit 1
fi
echo "All installed verification groups passed."
