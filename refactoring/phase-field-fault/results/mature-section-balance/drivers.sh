#!/bin/bash
set -eu
out=$1
fixed=benchmarks/fixed_fault
newton=$fixed/coupled_newton
ridge=$fixed/phase_ridge
prefix=$out/prefix
exe=$out/aspect-release
mkdir -p "$prefix/bin"
ln -s "$exe" "$prefix/bin/aspect-release"
ln -s "$PWD/benchmarks" "$prefix/benchmarks"
probe=$out/section/libmature_newton_probe.release.so
layered=$out/ctest/liblayered_moving_fault.release.so
retry=$out/ctest/libfixed_fault.release.so
pressure=$out/ridge/libphase_ridge.release.so
check() {
  local name=$1
  shift
  echo "$name"
  TIMEFORMAT="$name %3R %3U %3S"
  { time python3 -Bu "$@" > "$out/$name.log" 2>&1; } 2>> "$out/times"
}
check prescribed "$newton/check_prescribed.py" "$prefix" "$probe" "$out/bp/libbp3_qd.release.so" "$layered" "$retry" "$out/prescribed"
check newton "$newton/check.py" "$prefix" "$probe" "$layered" "$retry" "$out/newton"
check frozen "$fixed/picard_section/check.py" "$exe" "$out/picard/libpicard_section.release.so" "$out/frozen"
check hanging "$fixed/midpoint_patch/check.py" "$exe" "$out/hanging/libmature_midpoint_patch.release.so" "$out/patch"
check stage "$ridge/check_stage_pressure.py" "$exe" "$pressure" "$retry" "$out/stage"
check pressure "$ridge/check_pressure.py" "$exe" "$pressure" "$out/pressure"
check pressure2 "$ridge/check_pressure.py" "$exe" "$pressure" "$out/pressure2" --ranks 2 --serial "$out/pressure"
check closure "$ridge/check_pressure.py" "$exe" "$pressure" "$out/closure" --lifecycle
check contact refactoring/phase-field-fault/results/fault-correctness/check_compression.py "$out" "$out/contact"
check lifecycle "$fixed/check_lifecycle.py" "$exe" "$out/ctest/libstationary_fault.release.so" "$out/lifecycle" --case stationary_fault
check continuation "$fixed/curved_mature/check_restart.py" "$prefix" "$layered" "$retry" "$out/continuation"
