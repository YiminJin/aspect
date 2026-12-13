# Replaying the two changes

Run in Bash at the source root of each revision. Use an unused absolute work directory shared across the three runs. Keep the baseline run, including its restart generation, until both comparisons finish. Set `here` to the absolute path of this report directory so the supplementary bounds check is available on earlier revisions. No reference generation is involved.

~~~bash
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
w=$PWD/build-readability
here=${here:-$PWD/refactoring/phase-field-fault/results/fault-solver-readability}
replay=$PWD/refactoring/phase-field-fault/results/newton-iteration
numdiff=$PWD/build-physical-fields/usr/bin/numdiff
old=$PWD/build-physical-fields/after/history/signed-continuous/output/restart/02
git rev-parse HEAD
git status --porcelain -uall
~~~

## Build and test each source revision

The baseline reused the matched Release build verified at the end of [section balance](../mature-section-balance/README.md). Its configured banner still says `a3185379c`. The comparison uses the executable digest and source revision recorded here. For a fresh baseline use the same configure command with a separate build directory. The new Release tree was configured at `b76836edd` and rebuilt after each edit. Each run has a private executable, probe builds, standalone CTest tree and output directory.

~~~bash
# Set stage to start, one or final at the corresponding revision.
out=$w/$stage
mkdir -p "$out"
build=$w/build
if [[ $stage == start ]]; then
  build=$PWD/build-section-review/build
else
  if [[ $stage == one ]]; then
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR=/opt/dealii/9.6-local \
      -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
      -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
      -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  fi
  cmake --build "$build" -j2
fi
cp "$build/aspect-release" "$out/"
sha256sum "$out/aspect-release"
(
  export OMPI_CXX=/usr/bin/g++
  for name in pilot patch section picard; do
    case $name in
      pilot) src=benchmarks/growing_fault/nodal_friction ;;
      patch) src=benchmarks/fixed_fault/midpoint_age ;;
      section) src=benchmarks/fixed_fault/coupled_newton ;;
      picard) src=benchmarks/fixed_fault/picard_section ;;
    esac
    cmake -S "$src" -B "$out/$name" -DAspect_DIR="$build"
    cmake --build "$out/$name" -j1
  done
)
ct=$out/ctest
exe=$out/aspect-release
scope='^(dg_stress_spin_order|dg_stress_transport|explicit_dg_compositions|explicit_dg_phase|explicit_dg_phase_statistics|explicit_dg_slabs|fixed_fault|stationary_fault|layered_moving_fault|layered_fault_traction_step|phase_field_model_without_reporter|postprocess/phase_field_surface_energy_at2|pressure_constraint)$'
cmake -S tests -B "$ct" -DAspect_DIR="$build" -DASPECT_BINARY="$exe" \
  -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
  -DNUMDIFF_EXECUTABLE="$numdiff" > "$out/conf" 2>&1
ctest --test-dir "$ct" -N -R "$scope" > "$out/inventory"
"$exe" --test > "$out/unit" 2>&1
ctest --test-dir "$ct" -j1 --output-on-failure -R "$scope" > "$out/scope" 2>&1
~~~

Inspect the nonzero CTest result before continuing. All twelve fault and transport controls must pass. The single failure is `pressure_constraint`. Compare both input tables byte for byte and the diagnostic with only the directory prefix removed. CTest also builds the fixed and layered libraries used by the restart checks.

~~~bash
base=$w/start
grep -F '1 tests failed out of 13' "$out/scope"
grep -F 'pressure_constraint (Failed)' "$out/scope"
for name in statistics.notime statistics.cmp.notime; do
  cmp "$base/ctest/output-pressure_constraint/$name" "$ct/output-pressure_constraint/$name"
done
diff -u <(sed "s|$base|RUN|g" "$base/ctest/output-pressure_constraint/statistics.diff.failed") \
        <(sed "s|$out|RUN|g" "$ct/output-pressure_constraint/statistics.diff.failed")
~~~

## Replay and compare

The historical driver takes the SDK root containing `aspect-release`, `pilot`, `patch`, `section`, `picard` and `ctest`. It creates the run directory itself. The third argument is the directory of a matching 16 × 8 signed checkpoint at 10 ms. We used the retained physical-fields checkpoint for the baseline. If unavailable, omit argument three on the baseline only to generate it during that replay. Both candidates read the unchanged baseline generation. Comparing the baseline to itself runs the independent equation checks before the refactor comparisons.

~~~bash
checkpoint=$base/run/history/signed-continuous/output/restart/02
if [[ $stage == start ]]; then checkpoint=$old; fi
test -s "$checkpoint/resume.z"
bash "$replay/replay.sh" "$out" "$out/run" "$checkpoint" > "$out/replay.log" 2>&1
python3 "$replay/verify.py" "$base/run" "$out/run" > "$out/verify.log" 2>&1
python3 "$here/bounds.py" "$out/run" > "$out/bounds.log"
cmp "$base/bounds.log" "$out/bounds.log"
find "$out/run" -name log -exec grep -h 'Growing Newton work' {} + | sort | uniq -c
tail -3 "$out/run/driver.log"
cat "$out/verify.log"
~~~

For the detailed callback trace on the first candidate, and to read the physical table on each revision, use the following commands. The verbose call supplements the filtered run in the replay.

~~~bash
"$exe" --test 'Fault Newton*' -s > "$out/driver-verbose" 2>&1
for case_dir in "$out/run"/{signed-*,small-*}; do
  echo "$case_dir"
  grep -E 'Growing (FGMRES|UMFPACK|Newton work)|Midpoint iteration' "$case_dir/log"
  cat "$case_dir/output/balance-0001.csv"
done
find "$out/run" -name log | wc -l
~~~

## Formatting and local diff

Run before each commit. The formatter runs on copies because pre-existing portions of the files have unrelated formatting differences. Review its diff against the changed lines only.

~~~bash
tip=b76836edd6b3e2c616a888f1eb100ef3be179ec5
dir=$w/style
mkdir -p "$dir"/{include,source,benchmarks,cookbooks,unit_tests,doc,tests,contrib/utilities}
cp contrib/utilities/{indent,astyle.rc} "$dir/contrib/utilities/"
files=$(git diff --name-only "$tip" | grep -E '\.(cc|h)$')
for file in $files; do cp --parents "$file" "$dir"; done
(cd "$dir"; PATH=/opt/astyle/2.04/bin:$PATH bash contrib/utilities/indent)
for file in $files; do diff -U0 "$file" "$dir/$file" || true; done
git diff --check "$tip"
git diff --cached --check
~~~

The local build path stays fixed between edits. The first build began during source preparation and its initial link referenced the retired `Residual` symbol. The subsequent build recompiled the affected solver units and linked successfully before any candidate run. Executable SHA-256 digests in baseline, convergence and physical-order sequence follow.

~~~text
40148d7a37db60a7e4a46b7466e5d45a8155e9d62db3d2e54addc5673014978c
74b00cda6ea336797ef3ab571529e575435a80da44cf9f4272fc19f54d5b51e6
03a7a832da59d20079cc61eeedec6de01f414c8a975ba3080e0a4c3eb47ed18e
~~~

## Additional measurements

This prints the infinity norms of the independent moment difference and of the solved moments in m²/s for the single-step coarse cases. The initial signed shear is zero. It uses the same records as the historical verifier.

~~~bash
python3 - "$replay" "$out/run" <<'PY'
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, sys.argv[1])
from verify import M, H, frame, records, shards

for case in sorted(Path(sys.argv[2]).glob("small-*")):
    output = case / "output"
    trial = shards(output, "trial-*.csv", ["cell", "q"])
    returned = shards(output, "returned-1-*.csv", ["cell", "q"])
    nodes = records(output / "nodes-1.csv")
    _, _, basis = frame(trial["x"], trial["y"], 0.)
    load = basis.T @ (trial["area"] * returned["signed_shear"]) / (2*H)
    moments = M @ nodes["V"]
    print(case.name, np.max(abs(moments-load)), np.max(abs(moments)))
PY
~~~

The final candidate also runs the active guide's mature Newton, hanging-node and pressure checks. The matched pre-change exports are the retained final section-balance controls. Use the final SDK root as `out` and its corresponding build as `build`. Run these commands in a subshell.

~~~bash
(
export OMPI_CXX=/usr/bin/g++
for name in hanging ridge bp; do
  case $name in
    hanging) src=benchmarks/fixed_fault/midpoint_patch ;;
    ridge) src=benchmarks/fixed_fault/phase_ridge ;;
    bp) src=benchmarks/bp3_qd_thrust ;;
  esac
  cmake -S "$src" -B "$out/$name" -DAspect_DIR="$build"
  cmake --build "$out/$name" -j1
done
dest=$out/controls
prefix=$dest/prefix
exe=$out/aspect-release
probe=$out/section/libmature_newton_probe.release.so
layered=$out/ctest/liblayered_moving_fault.release.so
retry=$out/ctest/libfixed_fault.release.so
pressure=$out/ridge/libphase_ridge.release.so
fixed=benchmarks/fixed_fault
mkdir -p "$prefix/bin"
ln -s "$exe" "$prefix/bin/aspect-release"
ln -s "$PWD/benchmarks" "$prefix/benchmarks"
run_check() {
  local name=$1
  shift
  python3 -Bu "$@" > "$dest/$name.log" 2>&1
  echo "passed $name"
}
run_check prescribed "$fixed/coupled_newton/check_prescribed.py" "$prefix" "$probe" "$out/bp/libbp3_qd.release.so" "$layered" "$retry" "$dest/prescribed"
run_check newton "$fixed/coupled_newton/check.py" "$prefix" "$probe" "$layered" "$retry" "$dest/newton"
run_check hanging "$fixed/midpoint_patch/check.py" "$exe" "$out/hanging/libmature_midpoint_patch.release.so" "$dest/patch"
run_check stage "$fixed/phase_ridge/check_stage_pressure.py" "$exe" "$pressure" "$retry" "$dest/stage"
run_check closure "$fixed/phase_ridge/check_pressure.py" "$exe" "$pressure" "$dest/closure" --lifecycle
)
~~~

Compare the supplementary CSVs against the retained baseline exports. The baseline executable is byte-identical to the one in the main replay. For a fresh baseline repeat the preceding block in its private SDK and use `reference=$w/start/controls` in place of the first two lines below.

~~~bash
reference=$PWD/build-section-review/final
cmp "$reference/aspect-release" "$w/start/aspect-release"
for suite in prescribed newton patch stage closure; do
  python3 "$replay/../solver-ownership/compare.py" "$reference/$suite" "$out/controls/$suite"
done
~~~
