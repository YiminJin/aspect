#!/usr/bin/env bash
# Compare the locally unpacked launch inputs to the last same-solver qualification.
# Run from the source root. Each case requires a fresh destination under WORK.
set -euo pipefail
root=$PWD
: "${PREFIX:?Set PREFIX to the Release install}" "${WORK:?Set WORK to the qualification directory}"
baseline=${BASELINE:-$root/build-formed-mechanics/final}
results=$root/refactoring/phase-field-fault/results
archives=${ARCHIVES:-$results/stress-composition-inputs}
aspect=$PREFIX/bin/aspect-release
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK"
build_plugin() {
  cmake -S "$1" -B "$2" -DAspect_DIR="$PREFIX/lib/cmake/Aspect"
  cmake --build "$2" -j2
}
case ${1:-} in
  bp3)
    mkdir "$WORK/bp3"
    unzip -q "$archives/bp3-stampede3.zip" -d "$WORK"
    cd "$WORK/bp3"
    build_plugin plugins plugins
    test "$(realpath plugins/aspect-release)" = "$(realpath "$aspect")"
    "$aspect" --validate production.prm
    "$aspect" --output-json production.prm > full-production.log
    sed -n '/^{/,$p' full-production.log > full-production.json
    PYTHONPATH="$PWD/tools" python3 -c 'import json; from startup import check_stress_input; check_stress_input(json.load(open("full-production.json")))'
    python3 "$root/benchmarks/bp3_qd_thrust/make_historical_vertices.py" --verify-shipped historical-vertices.txt
    python3 -Bu "$results/bp3-fresh-start/local_launch.py" "$WORK/bp3" "$WORK/bp3-two" --ranks 2
    python3 -Bu "$results/mature-newton-scheme/replay_final.py" "$WORK/bp3" "$WORK/bp3-two" "$WORK/bp3-dense"
    python3 -Bu "$results/formed-mechanics/compare_bp3.py" "$baseline" "$WORK"
    ;;
  granite)
    mkdir "$WORK/granite-package"
    unzip -q "$archives/example2_granite.zip" -d "$WORK/granite-package"
    cd "$WORK/granite-package/example2_granite"
    build_plugin plugins/compact_history plugins/build
    for input in granite_startup.prm granite_growth.prm granite_observed.prm; do
      "$aspect" --validate "$input"
    done
    mpiexec -n 2 "$aspect" granite_startup.prm > startup.log 2>&1
    python3 - <<'CHECK'
import csv
from pathlib import Path
points = [p for file in Path("output-granite-startup").glob("points-0000-r*.csv")
          for p in csv.DictReader(file.open())]
target = 52500004.2031734
if not points or any(float(p["tauxy"]) != target or
                     any(float(p[c]) != 0. for c in ("tauxx", "tauyy", "tauzz", "Axx", "Ayy", "Azz", "Axy"))
                     for p in points):
    raise ValueError("Initial granite prestress or recoverable strain disagrees with the physical input")
print(f"{len(points)} initially refined native points, shear {target} Pa, zero recoverable strain")
CHECK
    reference=$baseline/granite-package/example2_granite
    check=$root/benchmarks/growing_fault/check_midpoint_solvers.py
    # Start the independent continuation with the previous executable's checkpoint.
    mkdir output-resume
    cp -a "$reference/output-granite-startup/restart" output-resume/
    cat > resume.prm <<'PRM'
include granite_startup.prm
set Output directory = output-resume
set End time = 1.5e-5
set Resume computation = true
PRM
    mpiexec -n 2 "$aspect" resume.prm > resume.log 2>&1
    result=0
    python3 -Bu "$check" compare "$reference/output-granite-startup" output-granite-startup || result=1
    python3 -Bu "$check" compare "$reference/output-resume" output-resume --from-step 2 || result=1
    exit "$result"
    ;;
  *) echo 'Select bp3 or granite.' >&2; exit 2;;
esac
