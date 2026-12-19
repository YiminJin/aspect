#!/usr/bin/env bash
# ASPECT_SOURCE_DIR, x (new work root), a (matching build), and MPI environment set by caller.
set -eu
r=$PWD/refactoring/phase-field-fault/results
f=$r/overnight-matched-sliding
plugin () {
  cmake -S "$1" -B "$2" -DAspect_DIR="$a" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
  cmake --build "$2" -j1
}
case "$1" in
  unit)
    mkdir "$x/unit"
    (cd "$x/unit" && "$a/aspect" --test)
    python3 "$r/fixed-load-damage-feedback/regression.py"
    ;;
  frozen)
    plugin benchmarks/growing_fault/stationary_cuts "$x/frozen"
    cd "$x/frozen"
    "$a/aspect" --validate stationary.prm > validate.log
    "$a/aspect" stationary.prm > direct.log
    sed 's/solver = direct/solver = distributed Krylov/;s/output-stationary-cuts/output-krylov/' stationary.prm > krylov.prm
    "$a/aspect" krylov.prm > krylov.log
    tail -1 output-stationary-cuts/band.txt
    tail -1 output-krylov/band.txt
    ;;
  examples)
    pre=$x/release
    mkdir -p "$pre/bin" "$pre/benchmarks"
    ln -s "$a/aspect-release" "$pre/bin/aspect-release"
    cp -r benchmarks/{verify_phase_field_fault.sh,layered_moving_fault,phase_field_surface_energy,fixed_fault,growing_fault,explicit_dg_transport,bp3_qd_thrust} "$pre/benchmarks/"
    ln -s "$x/ctest/liblayered_moving_fault.release.so" "$pre/benchmarks/layered_moving_fault/"
    ln -s "$x/ctest/libexplicit_dg_compositions.release.so" "$pre/benchmarks/explicit_dg_transport/"
    for name in growing_fault/nodal_friction fixed_fault/phase_ridge fixed_fault/midpoint_patch fixed_fault/coupled_newton bp3_qd_thrust; do
      plugin "benchmarks/$name" "$x/legacy/$name"
      cp "$x/legacy/$name"/*.release.so "$pre/benchmarks/$name/"
    done
    bash "$pre/benchmarks/verify_phase_field_fault.sh" "$x/installed"
    ;;
  mature)
    pre=$x/release
    fixed=$pre/benchmarks/fixed_fault
    curve=$fixed/coupled_newton
    probe=$curve/libmature_newton_probe.release.so
    layer=$x/ctest/liblayered_moving_fault.release.so
    retry=$x/ctest/libfixed_fault.release.so
    ridge=$fixed/phase_ridge
    exe=$a/aspect-release
    python3 -u "$curve/check_prescribed.py" "$pre" "$probe" "$pre/benchmarks/bp3_qd_thrust/libbp3_qd.release.so" "$layer" "$retry" "$x/prescribed"
    python3 -u "$curve/check.py" "$pre" "$probe" "$layer" "$retry" "$x/mature"
    python3 "$ridge/check_pressure.py" "$exe" "$ridge/libphase_ridge.release.so" "$x/life" --lifecycle
    python3 "$ridge/check_stage_pressure.py" "$exe" "$ridge/libphase_ridge.release.so" "$retry" "$x/stage"
    python3 "$fixed/midpoint_patch/check.py" "$exe" "$fixed/midpoint_patch/libmature_midpoint_patch.release.so" "$x/hanging"
    ;;
  history)
    mkdir -p "$x/sdk"
    ln -s "$a/aspect-release" "$x/sdk/aspect-release"
    ln -s "$x/legacy/growing_fault/nodal_friction" "$x/sdk/pilot"
    ln -s "$x/legacy/fixed_fault/coupled_newton" "$x/sdk/section"
    plugin benchmarks/fixed_fault/picard_section "$x/sdk/picard"
    python3 "$r/solver-ownership/check_history.py" "$x/sdk" "$x/ctest" "$x/signed/case.prm" "$x/history"
    ;;
  installed)
    bash "$x/release/benchmarks/verify_phase_field_fault.sh" "$x/installed-repeat"
    ;;
  transported)
    pilot=benchmarks/growing_fault/nodal_friction
    lib=$x/legacy/growing_fault/nodal_friction/libnodal_pilot.release.so
    python3 "$pilot/run.py" "$a/aspect-release" "$lib" "$x/signed" --mode signed-rsf --speed 0 --cells 16 --order 6 --duration .01 --solver 'distributed Krylov'
    python3 "$pilot/check_resistance.py" "$a/aspect-release" "$x/signed/case.prm" "$x/transport"
    ;;
  ctest)
    tar -xaf "$HOME/.cache/yay/numdiff/numdiff-5.9.0-1-x86_64.pkg.tar.zst" -C "$x" usr/bin/numdiff
    cmake -S tests -B "$x/ctest" -DAspect_DIR="$a" -DASPECT_BINARY="$a/aspect-release" \
       -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
       -DNUMDIFF_EXECUTABLE="$x/usr/bin/numdiff"
    source <(grep -E '^(scope|ordinary|off)=' "$r/test-cleanup/REPRODUCE.md")
    status=0
    for name in scope ordinary off; do
      ctest --test-dir "$x/ctest" -j1 --output-on-failure -R "${!name}" > "$x/logs/$name" 2>&1 || status=1
      tail -8 "$x/logs/$name"
    done
    exit "$status"
    ;;
  strip)
    root=$x/strip
    mkdir -p "$root/data"
    ln -s "$a" "$root/build"
    plugin "$f" "$root/plugin"
    python3 "$f/run.py" "$root" fixtures
    python3 "$f/mixed.py" "$root/input" "$root/data"
    case15 () { python3 "$f/run.py" "$root" "$@"; }
    case15 hold --hold --end 1
    case15 fineHold --nx 16 --n 8 --hold --end 1
    case15 coarse4 --save
    python3 "$f/verify_strip.py" "$root" hold fineHold coarse4
    ;;
esac
