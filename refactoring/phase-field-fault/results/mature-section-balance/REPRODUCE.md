# Local commands

Run from the project root at each indicated source revision with Bash. Set `here` to the absolute directory containing this record so the helpers are available on the older checkouts. Use an unused working root and fresh plugin and output directories for each revision. The ASPECT, deal.II and MPI versions and local Numdiff 5.9.0 are the ones in the [test cleanup](../test-cleanup/REPRODUCE.md). No golden files are written.

~~~bash
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
here=${here:-$PWD/refactoring/phase-field-fault/results/mature-section-balance}
w=$PWD/build-section-review
baseline=$PWD/build-maxwell-curve/release
build=$w/build
export NUMDIFF=$PWD/build-physical-fields/usr/bin/numdiff
git status --short --untracked-files=all
git rev-parse HEAD
build_release() (
  set -eu
  dir=$1
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR=/opt/dealii/9.6-local \
    -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
    -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
    -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  cmake --build "$dir" -j2
)
build_plugins() (
  set -eu
  out=$1
  build=$2
  export OMPI_CXX=/usr/bin/g++
  build_plugin() {
    cmake -S "$2" -B "$out/$1" -DAspect_DIR="$build" -DCMAKE_INSTALL_PREFIX="$out/install/$2"
    cmake --build "$out/$1" -j"${JOBS:-1}"
  }
  build_plugin section benchmarks/fixed_fault/coupled_newton
  build_plugin picard benchmarks/fixed_fault/picard_section
  build_plugin hanging benchmarks/fixed_fault/midpoint_patch
  build_plugin ridge benchmarks/fixed_fault/phase_ridge
  build_plugin bp benchmarks/bp3_qd_thrust
  bash refactoring/phase-field-fault/results/fault-correctness/build-compression.sh "$build" "$out" "${JOBS:-1}"
)
run_tests() (
  set -eu
  out=$1
  build=$2
  ct=$out/ctest
  exe=$out/aspect-release
  scope='^(dg_stress_spin_order|dg_stress_transport|explicit_dg_compositions|explicit_dg_phase|explicit_dg_phase_statistics|explicit_dg_slabs|fixed_fault|stationary_fault|layered_moving_fault|layered_fault_traction_step|phase_field_model_without_reporter|postprocess/phase_field_surface_energy_at2|pressure_constraint)$'
  if [[ ${3:-} == affected ]]; then
    scope="^(fixed_fault|layered_fault_traction_step|layered_moving_fault|pressure_constraint|stationary_fault)$"
  fi
  cmake -S tests -B "$ct" -DAspect_DIR="$build" -DASPECT_BINARY="$exe" -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON -DNUMDIFF_EXECUTABLE="${NUMDIFF:-$PWD/build-physical-fields/usr/bin/numdiff}" > "$out/conf" 2>&1
  ctest --test-dir "$ct" -N -R "$scope" > "$out/inventory"
  "$exe" --test > "$out/unit" 2>&1 || exit 2
  tail -3 "$out/unit"
  ctest --test-dir "$ct" -j1 --output-on-failure -R "$scope" > "$out/scope" 2>&1 || { tail -10 "$out/scope"; exit 1; }
)
install_examples() (
  set -eu
  build=$1
  out=$2
  dest=$out/install
  cmake --install "$build" --prefix "$dest"
  cat > "$out/examples.cmake" <<'CMAKE'
  file(COPY benchmarks/ DESTINATION "${prefix}/benchmarks" FILES_MATCHING PATTERN "*" PATTERN "__pycache__" EXCLUDE)
CMAKE
  cmake -Dprefix="$dest" -P "$out/examples.cmake"
  export OMPI_CXX=/usr/bin/g++
  for src in benchmarks/fixed_fault/phase_ridge benchmarks/layered_moving_fault \
             benchmarks/growing_fault/nodal_friction benchmarks/explicit_dg_transport; do
    work=$out/examples/$src
    if [[ $src == benchmarks/fixed_fault/phase_ridge ]]; then
      work=$out/ridge
    else
      cmake -S "$src" -B "$work" -DAspect_DIR="$build" -DCMAKE_INSTALL_PREFIX="$dest/$src"
      cmake --build "$work" -j2
    fi
    cmake --install "$work" --component examples
  done
  cp tests/explicit_dg_compositions.cc "$dest/benchmarks/explicit_dg_transport/"
)

mkdir -p "$w/start"
cp "$baseline/aspect-release" "$w/start/"
run_tests "$w/start" "$baseline"
build_plugins "$w/start" "$baseline"
bash "$here/drivers.sh" "$w/start"
bash refactoring/phase-field-fault/results/fault-correctness/contact.sh "$baseline" "$w/start" "$w/start/contact" "$w/start/region"
bash "$here/count.sh" "$w/start"
bash "$here/opening.sh" "$w/start"
bash "$here/unloaded.sh" "$w/start"
~~~

The first CTest invocation exits nonzero. Use `a3185379c` for the start, `5f204fed6` for the first increment and the revision containing this report for the final commands. The calls are grouped by stage. Some compilations overlapped checks, with no more than four concurrent workers. Compare the full pressure difference and `statistics.notime`. For a baseline rebuild use the same `build_release` as for the candidate in a separate directory. Here the starting executable matched the test-cleanup SHA-256. The independent candidate build began during the baseline checks and was rebuilt after editing. The late baseline region plugin used the original CMake package with the source include directory redirected to `git archive a3185379c include` in the baseline directory.

~~~bash
# First increment
mkdir -p "$w/one"
build_release "$build"
cmake --build "$build" -j2
cp "$build/aspect-release" "$w/one/"
build_plugins "$w/one" "$build"
bash "$here/unloaded.sh" "$w/one"
check_stage() (
  set -eu
  out=$1
  code=0
  run_tests "$out" "$build" "$2" || code=$?
  test "$code" = 1
  grep -q '1 tests failed out of' "$out/scope"
  grep -q 'pressure_constraint (Failed)' "$out/scope"
  test -s "$out/ctest/output-pressure_constraint/statistics.diff.failed"
  if [[ $2 == final ]]; then
    mpirun -np 2 "$out/aspect-release" --test "Mature section support*" > "$out/split" 2>&1
    tail -6 "$out/split"
  fi
  bash "$here/drivers.sh" "$out"
  bash refactoring/phase-field-fault/results/fault-correctness/contact.sh "$build" "$out" "$out/contact" "$out/region"
  bash "$here/opening.sh" "$out"
  bash "$here/count.sh" "$out"
)
check_stage "$w/one" affected
python3 "$here/compare.py" "$w/start" "$w/one"
~~~

For the old-guard control, append just the two-point test to a disposable copy of the first increment's fixed-fault unit tests, using the first increment's `rows.sum(comm)` signature. The local run relinked only that unity object using the same method as `test-cleanup/diagnose.py`. For a regular incremental rebuild in a disposable checkout of the first increment, use `final_src` to name the final worktree. This repeats the control with the final assertions, including the invalid-input checks. The private first run used just the two-point table and checked the formatted exception text.

~~~bash
sed -n '/^TEST_CASE("Mature section support/,/^TEST_CASE("Fault Newton line search/{ /Fault Newton line search/!p; }' \
  "$final_src/unit_tests/fixed_fault.cc" | sed 's/rows.sum(comm,points)/rows.sum(comm)/g' >> unit_tests/fixed_fault.cc
build_release "$w/guard"
for ranks in 1 2; do
  mpirun -np "$ranks" "$w/guard/aspect-release" --test 'Mature section support*'
done
~~~

The old guard must fail the expected diagnostic checks. In the final suite both the one-rank and split-rank filters must pass. Return to the final sources before the following commands.

~~~bash
mkdir -p "$w/final"
cmake --build "$build" -j3
cp "$build/aspect-release" "$w/final/"
build_plugins "$w/final" "$build"
"$w/final/aspect-release" --test 'Mature section support*'
bash "$here/unloaded.sh" "$w/final"
check_stage "$w/final" final
python3 "$here/compare.py" "$w/start" "$w/final"
for stage in start one final; do
  python3 "$here/moments.py" "$w/$stage"
  cat "$w/$stage/times"
  sha256sum "$w/$stage/aspect-release"
done
install_examples "$build" "$w/final"
bash "$w/final/install/benchmarks/verify_phase_field_fault.sh" "$w/final/installed-output" mpirun
git diff --check a3185379c
mkdir -p "$w/style"/{include,source,benchmarks,cookbooks,unit_tests,doc,tests,contrib/utilities}
cp contrib/utilities/{indent,astyle.rc} "$w/style/contrib/utilities/"
files=$(git diff --name-only a3185379c -- '*.h' '*.cc')
cp --parents $files "$w/style"
(cd "$w/style" && PATH=/opt/astyle/2.04/bin:$PATH bash contrib/utilities/indent)
mkdir -p "$w/old-style"/{include,source,benchmarks,cookbooks,unit_tests,doc,tests,contrib/utilities}
git archive a3185379c $files contrib/utilities/indent contrib/utilities/astyle.rc | tar -x -C "$w/old-style"
(cd "$w/old-style" && PATH=/opt/astyle/2.04/bin:$PATH bash contrib/utilities/indent)
for file in $files; do diff -U0 "$file" "$w/style/$file"; done | grep -E '^[-+][^-+]' > "$w/new-lines"
for file in $files; do git show "a3185379c:$file" | diff -U0 - "$w/old-style/$file"; done | grep -E '^[-+][^-+]' > "$w/old-lines"
cmp "$w/new-lines" "$w/old-lines"
~~~

`run_tests` prints the unit result and the tail of CTest, leaving full logs under each stage. `check_stage` requires the single historical failure. `drivers.sh` stores one log per driver and Bash elapsed, user and system seconds. `count.sh` uses unstripped Release symbols and batch GDB on the serial curved decks. It checks the final accepted shear files against ordinary runs. Those instrumented runs are excluded from timings.
