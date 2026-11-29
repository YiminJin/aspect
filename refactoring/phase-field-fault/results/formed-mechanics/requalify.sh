#!/usr/bin/env bash
# Run from the worktree root. Use a fresh qualification destination.
set -euo pipefail
root=$PWD
work=${WORK:?Set WORK to the absolute qualification directory}
prefix=${PREFIX:?Set PREFIX to the matching Release installation}
baseline=${BASELINE:-$root/build-fault-parcel}
mpi=${MPIEXEC:-mpiexec}
aspect=$prefix/bin/aspect-release
results=$root/refactoring/phase-field-fault/results
growth=$root/benchmarks/growing_fault
solver_check=$growth/check_midpoint_solvers.py
parcel=$growth/transport
plugins=$work/plugins
strip_plugin=$plugins/growing/libgrowing_fault_checks.release.so
layered=$plugins/layered/liblayered_moving_fault.release.so
parcel_plugin=$plugins/parcel/libparcel_probe.release.so
export ASPECT_SOURCE_DIR=$root OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPIEXEC=$mpi MPLBACKEND=Agg MPLCONFIGDIR=$work/matplotlib
mkdir -p "$work"

build_extension() {
  cmake -S "$1" -B "$2" -DAspect_DIR="$prefix/lib/cmake/Aspect"
  cmake --build "$2" -j2
}

# Preserve independently comparable trajectories when one comparison is red.
# The group still exits unsuccessfully and each failed comparator prints its
# clock, physical identity and threshold before the subsequent checks run.
comparison_status=0
compare_frames() {
  echo "Comparing accepted frames $*"
  python3 -Bu "$solver_check" compare "$@" || comparison_status=1
}

case ${1:-} in
  plugins)
    build_extension "$prefix/benchmarks/growing_fault" "$plugins/growing"
    build_extension "$prefix/benchmarks/growing_fault/transport" "$plugins/parcel"
    build_extension "$prefix/benchmarks/layered_moving_fault" "$plugins/layered"
    build_extension "$prefix/benchmarks/fixed_fault/coupled_newton" "$plugins/probe"
    # Only the test harness builds these two signal/assembly observers.
    cmake -S tests -B "$plugins/regression" -DAspect_DIR="$prefix/lib/cmake/Aspect" \
      -DASPECT_BINARY="$aspect" -DASPECT_RUN_ALL_TESTS=ON
    cmake --build "$plugins/regression" --target fixed_fault dg_stress_transport dg_stress_spin_order -j2
    ;;
  mature)
    python3 -Bu benchmarks/fixed_fault/check_transport.py "$aspect" "$plugins/regression" "$work/face" --mpiexec "$mpi"
    python3 -Bu benchmarks/fixed_fault/coupled_newton/check.py "$prefix" "$plugins/probe/libmature_newton_probe.release.so" \
      "$layered" "$plugins/regression/libfixed_fault.release.so" "$work/mature" --mpiexec "$mpi"
    python3 -Bu "$results/mature-release/run_curve.py" "$prefix" "$layered" "$work/curve" \
      --transport-baseline "$work/transport-baseline-curve/observed/output"
    python3 -Bu "$prefix/benchmarks/fixed_fault/curved_mature/check_curve.py" "$work/curve/observed/output"
    mkdir "$work/moving"
    cat > "$work/moving/case.prm" <<PRM
include $prefix/benchmarks/layered_moving_fault/layered.prm
set Additional shared libraries = $layered
set Output directory = $work/moving/output-layered_moving_fault
PRM
    (cd "$work/moving" && ASPECT_SOURCE_DIR="$prefix" "$aspect" case.prm && python3 "$root/tests/layered_moving_fault.sh")
    ;;
  growth)
    python3 -Bu "$solver_check" run "$aspect" "$work/seed" --solver 'distributed Krylov' --ranks 2 --mpiexec "$mpi"
    python3 -Bu "$solver_check" compare "$baseline/seed-krylov/output" "$work/seed/output"
    python3 -Bu "$growth/check_history.py" "$work/seed/output"
    python3 -Bu "$growth/check_state_free.py" "$aspect" "$strip_plugin" "$work/dashpot"
    python3 -Bu "$growth/check_repairs.py" "$aspect" "$strip_plugin" "$work/cold" friction
    ;;
  parcel)
    python3 -Bu "$parcel/run.py" "$aspect" "$parcel_plugin" "$work/parcel-direct" --steps 3 --visualization
    python3 -Bu "$parcel/run.py" "$aspect" "$parcel_plugin" "$work/parcel-serial" --steps 3 --solver 'distributed Krylov'
    python3 -Bu "$parcel/run.py" "$aspect" "$parcel_plugin" "$work/parcel-mpi" --steps 3 --solver 'distributed Krylov' --ranks 2
    python3 -Bu "$parcel/compare.py" "$work/parcel-serial/output" "$work/parcel-mpi/output"
    if python3 -Bu "$parcel/check.py" "$work/parcel-direct/output" --stationary-reference > "$work/stationary-control.log" 2>&1; then
      echo "The old-cell prediction unexpectedly passed" >&2
      exit 1
    fi
    grep -F 'Failed receiving-slab comparison' "$work/stationary-control.log"
    ;;
  remesh)
    python3 -Bu "$results/transport-all-faults/lifecycle.py" "$aspect" "$strip_plugin" "$work/remesh" --remesh --ranks 2 --mpiexec "$mpi"
    python3 -Bu benchmarks/granite_fault_growth/check_remesh_history.py "$work/remesh/clean/output" --ranks 2
    compare_frames "$baseline/final-remesh/clean/output" "$work/remesh/clean/output"
    python3 -Bu "$solver_check" run "$aspect" "$work/remesh-krylov" --case remesh --solver 'distributed Krylov' --ranks 2 --plugin "$strip_plugin" --mpiexec "$mpi"
    compare_frames "$baseline/remesh-krylov/output" "$work/remesh-krylov/output"
    # Change just the linear solver after the direct run's first endpoint.
    common=$work/remesh-common
    mkdir -p "$common/output/restart"
    cp -a "$work/remesh/clean/output/restart/02" "$common/output/restart/"
    cp "$work/remesh-krylov/input.prm" "$common/input.prm"
    cat >> "$common/input.prm" <<PRM
set Output directory = $common/output
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 2
end
PRM
    "$mpi" -np 2 "$aspect" "$common/input.prm" >"$common/log" 2>&1
    compare_frames "$work/remesh/clean/output" "$common/output" --from-step 2
    # Preserve the strict, independent-start comparison, including its nonzero exit.
    compare_frames "$work/remesh/clean/output" "$work/remesh-krylov/output"
    ;;
  granite)
    mkdir "$work/granite-package"
    unzip -q "$results/formed-mechanics/example2_granite.zip" -d "$work/granite-package"
    cd "$work/granite-package/example2_granite"
    build_extension plugins/compact_history plugins/build
    for file in granite_startup.prm granite_growth.prm granite_observed.prm; do "$aspect" --validate "$file"; done
    "$mpi" -np 2 "$aspect" granite_startup.prm > startup.log 2>&1
    compare_frames "$baseline/qualified-package/example2_granite/output-granite-startup" output-granite-startup
    python3 -Bu "$solver_check" run "$aspect" "$work/granite-direct" --case granite --solver direct --steps 1 --ranks 2 --mpiexec "$mpi"
    compare_frames "$work/transport-baseline-granite-direct/output" "$work/granite-direct/output"
    compare_frames "$work/granite-direct/output" output-granite-startup
    mkdir output-resume
    cp -a "$baseline/qualified-package/example2_granite/output-granite-startup/restart" output-resume/restart
    cat > resume.prm <<'PRM'
include granite_startup.prm
set Output directory = output-resume
set End time = 1.5e-5
set Resume computation = true
PRM
    "$mpi" -np 2 "$aspect" resume.prm > resume.log 2>&1
    compare_frames "$baseline/qualified-package/example2_granite/output-resume" output-resume --from-step 2
    ;;
  bp3)
    unzip -q "$results/formed-mechanics/bp3-stampede3.zip" -d "$work"
    cd "$work/bp3"
    build_extension plugins plugins
    test "$(realpath plugins/aspect-release)" = "$aspect"
    "$aspect" --validate production.prm
    python3 "$root/benchmarks/bp3_qd_thrust/make_historical_vertices.py" --verify-shipped historical-vertices.txt
    python3 -Bu "$results/bp3-fresh-start/local_launch.py" "$work/bp3" "$work/bp3-two" --ranks 2
    python3 -Bu "$results/mature-newton-scheme/replay_final.py" "$work/bp3" "$work/bp3-two" "$work/bp3-dense"
    python3 -Bu "$results/formed-mechanics/compare_bp3.py" "$baseline" "$work"
    ;;
  ctest)
    cmake -S tests -B "$work/ctest" -DAspect_DIR="$prefix/lib/cmake/Aspect" -DASPECT_BINARY="$aspect" \
      -DASPECT_RUN_ALL_TESTS=OFF -DASPECT_COMPARE_TEST_RESULTS=ON
    ctest --test-dir "$work/ctest" -E '^quick_mpi$' --output-on-failure -j1
    mkdir "$work/unit"
    (cd "$work/unit" && "$aspect" --test)
    ;;
  *) echo "Use plugins, mature, growth, parcel, remesh, granite, bp3 or ctest." >&2; exit 2;;
esac
exit "$comparison_status"
