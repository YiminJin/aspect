#!/usr/bin/env bash
# Reuse the handoff Release build and Stage 2 test-only link.
set -eu
w=$(realpath "$1")
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
exe=$sdk/aspect-release
two=$PWD/refactoring/phase-field-fault/results/stationary-sections
nd=$PWD/build-physical-fields/usr/bin/numdiff
export PYTHONPATH=$two:$two/../transverse-mechanics
scope='^(dg_stress_spin_order|dg_stress_transport|explicit_dg_compositions|explicit_dg_phase|explicit_dg_phase_statistics|explicit_dg_slabs|fixed_fault|stationary_fault|layered_moving_fault|layered_fault_traction_step|phase_field_model_without_reporter|postprocess/phase_field_surface_energy_at2|pressure_constraint)$'
replay=$PWD/build-stationary-sections/link/probe
out=$w/stationary
mkdir -p "$out/runs"
python3 -B - "$out/runs" <<'PY'
from experiment import suite, run
from pathlib import Path
import sys
for args in suite("pilot"):
    if args[1] == "wave" and args[3] in ("L", "R0"):
        run(Path(sys.argv[1]), *args)
PY
for n in 1 2; do
  mkdir "$out/production-$n"
  cp "$out/runs/L.txt" "$out/runs/R0.txt" "$out/production-$n/"
  (cd "$out/production-$n" && mpirun -np "$n" "$replay" --test 'Stationary sections*' > test.log 2>&1)
  (cd "$out" && mpirun -np "$n" "$exe" --test '*cohesive*,*mature*,*signed*' > "unit-$n.log" 2>&1)
  grep 'All tests passed' "$out/unit-$n.log" "$out/production-$n/test.log"
done
python3 -B "$two/production.py" "$out"
cmp "$two/tables/production.csv" "$out/production.csv"
ct=$w/ctest
cmake -S tests -B "$ct" -DAspect_DIR="$b" -DASPECT_BINARY="$exe" \
  -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
  -DNUMDIFF_EXECUTABLE="$nd" > "$w/configure.log" 2>&1
"$exe" --test > "$w/unit.log" 2>&1
tail -6 "$w/unit.log"
ctest --test-dir "$ct" -j1 --output-on-failure -R "$scope" > "$w/scope.log" 2>&1 || {
  grep -F '1 tests failed out of 13' "$w/scope.log"
  grep -F 'pressure_constraint (Failed)' "$w/scope.log"
}
for name in statistics.notime statistics.cmp.notime; do
  cmp "$sdk/ctest/output-pressure_constraint/$name" "$ct/output-pressure_constraint/$name"
done
diff -u <(sed "s|$sdk|RUN|g" "$sdk/ctest/output-pressure_constraint/statistics.diff.failed") \
        <(sed "s|$w|RUN|g" "$ct/output-pressure_constraint/statistics.diff.failed")
