# Reproduce the phase and history checks

Use Bash at the source root, separate destinations for each revision and one thread per rank. Set `w` to the same unused absolute directory on each visit. Keep `ASPECT_SOURCE_DIR` at the current revision. The commands below use the system installations of the original verification machine. The pilot plugin compiler selection must also apply to incremental builds.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
w=$PWD/build-handoff
results=$PWD/refactoring/phase-field-fault/results
here=$results/phase-handoff-and-history
replay=$results/newton-iteration
base=$w/start
numdiff=$PWD/build-physical-fields/usr/bin/numdiff
git rev-parse HEAD
git status --porcelain -uall
~~~

## Builds and comparisons

Use `stage=start` on `dd3a176f2`, `stage=mature` on `07b4a391e` and `stage=final` on the commit containing this report. The first two revisions respectively contain the unchanged production sources of `b67c17095` and `a22332551`, plus the new tests. The mature replay ran at `a22332551` before adding the receiver checks. The recorded baseline reused the matched Release executable from `build-readability/build`. The candidate build directory was configured once at the original revision and rebuilt after each refactor. To build afresh on each revision use the following commands.

~~~bash
out=$w/$stage
build=$out/build
mkdir -p "$out"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$build" -j3
cp "$build/aspect-release" "$out/"
sha256sum "$out/aspect-release"
(
  export OMPI_CXX=/usr/bin/g++
  build_plugin() {
    cmake -S "$1" -B "$out/$2" -DAspect_DIR="$build"
    cmake --build "$out/$2" -j1
  }
  build_plugin "$here/phase" phase
  build_plugin benchmarks/growing_fault/nodal_friction pilot
  build_plugin benchmarks/fixed_fault/midpoint_age patch
  build_plugin benchmarks/fixed_fault/coupled_newton section
  build_plugin benchmarks/fixed_fault/picard_section picard
)
readelf -p .comment "$out/pilot/libnodal_pilot.release.so"
ct=$out/ctest
exe=$out/aspect-release
scope='^(dg_stress_spin_order|dg_stress_transport|explicit_dg_compositions|explicit_dg_phase|explicit_dg_phase_statistics|explicit_dg_slabs|fixed_fault|stationary_fault|layered_moving_fault|layered_fault_traction_step|phase_field_model_without_reporter|postprocess/phase_field_surface_energy_at2|pressure_constraint)$'
cmake -S tests -B "$ct" -DAspect_DIR="$build" -DASPECT_BINARY="$exe" \
  -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
  -DNUMDIFF_EXECUTABLE="$numdiff"
ctest --test-dir "$ct" -N -R "$scope" > "$out/inventory"
"$exe" --test > "$out/unit" 2>&1
ctest --test-dir "$ct" -j1 --output-on-failure -R "$scope" > "$out/scope" 2>&1 || {
  grep -F '1 tests failed out of 13' "$out/scope"
  grep -F 'pressure_constraint (Failed)' "$out/scope"
}
for name in statistics.notime statistics.cmp.notime; do
  cmp "$base/ctest/output-pressure_constraint/$name" "$ct/output-pressure_constraint/$name"
done
diff -u <(sed "s|$base|RUN|g" "$base/ctest/output-pressure_constraint/statistics.diff.failed") \
        <(sed "s|$out|RUN|g" "$ct/output-pressure_constraint/statistics.diff.failed")
~~~

## Independent checks

Use the observer code at each revision. Only the instrumentation anchors and access to the renamed variables change in the last commit. The history probe recompiles one generated unity file in a private directory and relinks a private executable. The added calls use copies of the source, keep the normal incoming parent and discard the extra results. The energy check uses the ordinary pilot's recovered and accepted records. Pass `--read` to recheck an existing set of native outputs.

~~~bash
args=()
if [[ $stage != start ]]; then args=(--baseline "$base/phase-cases"); fi
python3 -Bu "$here/phase/check.py" "$out" "$out/phase-cases" "${args[@]}" > "$out/phase.log"
if [[ $stage != start ]]; then
  python3 -B "$here/history/build.py" "$build" "$out/probe"
  args=()
  if [[ $stage == final ]]; then args=(--baseline "$w/mature/native"); fi
  python3 -Bu "$here/history/check.py" "$out" "${args[@]}" > "$out/native.log"
  python3 "$results/solver-ownership/compare.py" "$w/mature/native" "$out/native"
fi
~~~

## Replay and ordinary refinement

The baseline used the retained last readability checkpoint. Omit the last argument of the baseline replay if that checkpoint is unavailable. Each candidate reads the baseline 16 × 8 signed generation at 10 ms. The controls script checks the specific known moving failures and the stateless law.

~~~bash
checkpoint=$base/run/history/signed-continuous/output/restart/02
if [[ $stage == start ]]; then
  checkpoint=$PWD/build-readability/final/run/history/signed-continuous/output/restart/02
fi
bash "$replay/replay.sh" "$out" "$out/run" "$checkpoint" > "$out/replay.log" 2>&1
python3 "$replay/verify.py" "$base/run" "$out/run" > "$out/verify.log"
python3 "$results/fault-solver-readability/bounds.py" "$out/run" > "$out/bounds.log"
cmp "$base/bounds.log" "$out/bounds.log"
find "$out/run" -name log -exec grep -h 'Growing Newton work' {} + | sort | uniq -c
bash "$results/stress-recovery/controls.sh" "$out" "$out/controls" > "$out/controls.log" 2>&1
python3 "$results/solver-ownership/compare.py" "$base/controls" "$out/controls"
mkdir "$out/adapt"
cat > "$out/adapt/case.prm" <<PRM
include $out/run/small-distributed-r2/case.prm
set End time = .02
set Output directory = $out/adapt/output
subsection Mesh refinement
  set Strategy = composition
  set Additional refinement times = .015
  set Coarsening fraction = 0
  set Refinement fraction = .25
end
PRM
mpirun -np 2 "$exe" "$out/adapt/case.prm" > "$out/adapt/log" 2>&1
grep -E 'active cells|Timestep|Growing Newton work' "$out/adapt/log"
wc -l "$out"/adapt/output/points-0002-r*.csv
python3 "$results/solver-ownership/compare.py" "$base/adapt" "$out/adapt"
~~~

For the additional mature controls use the final two Bash blocks of [the previous reproducer](../fault-solver-readability/REPRODUCE.md#additional-measurements) with `dest=$out/supplement`, `reference=$PWD/build-readability/final/controls` and `"$out/supplement/$suite"` as the candidate. Compare `$reference/../aspect-release` with `$base/aspect-release` before using those retained exports.
