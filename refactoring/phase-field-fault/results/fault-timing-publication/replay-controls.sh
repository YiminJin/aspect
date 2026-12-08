#!/usr/bin/env bash
# Run at the checkout root, with the candidate's sources and Release SDK.
set -euo pipefail
base=$(realpath "$1")
candidate=$(realpath "$2")
sdk=$(realpath "$3")
tests=$(realpath "$4")
work=$(realpath -m "$5")
mkdir "$work"
root="$PWD"
export ASPECT_SOURCE_DIR="$root" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
# The parcel plugin directly accesses fault material and strip history. Freeze
# the baseline headers and benchmark code even when the release SDK points here.
mkdir "$work/c2-source" "$work/probes"
git archive 2f55cc2ba include/aspect benchmarks/growing_fault/transport/probe.cc \
    benchmarks/growing_fault/linear_resistance.cc tests/prescribed_dilation_newton_singleadvection.cc \
    tests/prescribed_dilation.cc | tar -x -C "$work/c2-source"
cat > "$work/probes/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR} $ENV{ASPECT_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(control_plugins)
add_library(parcel_probe SHARED ${CHECKOUT}/benchmarks/growing_fault/transport/probe.cc
                               ${CHECKOUT}/benchmarks/growing_fault/linear_resistance.cc)
add_library(dilation_control SHARED ${CHECKOUT}/tests/prescribed_dilation_newton_singleadvection.cc)
foreach(plugin IN ITEMS parcel_probe dilation_control)
  target_include_directories(${plugin} BEFORE PRIVATE "${CHECKOUT}/include")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
CMAKE
for side in c2 candidate; do
    source_tree="$root"
    exe="$candidate"
    if [[ "$side" == c2 ]]; then source_tree="$work/c2-source"; exe="$base"; fi
    d="$work/$side"
    mkdir "$d"
    cmake -S "$work/probes" -B "$d/plugins" -DCHECKOUT="$source_tree" \
        -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release > "$d/configure.log"
    cmake --build "$d/plugins" -j1 > "$d/build.log" 2>&1
    cat > "$d/input.prm" <<PRM
include $root/tests/prescribed_dilation_newton_singleadvection.prm
set Output directory = $d/output
set Additional shared libraries = $d/plugins/libdilation_control.release.so
PRM
    (cd "$d" && "$exe" input.prm > log 2>&1)
done
python3 -B - "$work" <<'PY'
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
work = Path(sys.argv[1])
def manufactured(side):
    d = work/side
    records = re.findall(r'^\s*((?:Initial Newton Stokes residual =|Solving Stokes system \(GMG\)|'
                         r'Nonlinear residual reduction has been very large|Errors u_L2, p_L2:).*)$',
                         (d/'log').read_text(), re.M)
    assert len(records) == 8 and 'Coupled fault Newton' not in (d/'log').read_text()
    pieces = sorted((d/'output/solution').glob('*.vtu'))
    assert len(pieces) == 2
    # Parse all XML elements. The wall clock is confined to a file comment.
    return records, [ET.tostring(ET.parse(p).getroot()) for p in pieces]
baseline = manufactured('c2')
assert baseline == manufactured('candidate')
print('\n'.join(baseline[0]))
print('Both ordinary Newton histories and both complete VTU mesh/field payloads matched.')
PY
checks=refactoring/phase-field-fault/results
"$checks/shared-fault-newton/trace-mature-failure.sh" "$base" "$candidate" \
    "$work/c2/plugins/libparcel_probe.release.so" "$work/mixed-wall" unchanged \
    "$work/candidate/plugins/libparcel_probe.release.so"
(cd "$sdk/unit_tests" && "$candidate" --test > "$work/unit.log" 2>&1)
tail -5 "$work/unit.log"
# Verify the actual executable configured in the CTest tree.
ctest_aspect=$(sed -n 's/^ASPECT_BINARY:[^=]*=//p' "$tests/CMakeCache.txt")
cmp "$ctest_aspect" "$candidate"
ctest --test-dir "$tests" -j1 --output-on-failure --no-tests=error \
    -R '^(fixed_fault|dg_stress_spin_order|dg_stress_transport|boundary_traction_function_cartesian_free_surface|traction_ascii_data|traction_multiple_model|prescribed_dilation_newton_singleadvection)$' \
    | tee "$work/ctest.log"
rg -q '100% tests passed(, 0 tests failed)? out of 7' "$work/ctest.log"
