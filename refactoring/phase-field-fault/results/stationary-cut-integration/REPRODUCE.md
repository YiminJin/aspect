# Reproduce Stage 14

Use Bash at the source root. The ordinary example needs only the main Release build and the first benchmark library. The extended checks also need NumPy, SciPy and Matplotlib. Use one thread per MPI rank and at most four local workers across all jobs. Each job gets a fresh output directory. Keep prior runs and archived inputs unchanged.

## Build and replay

The local scratch root was `/tmp/rf14-b12d9dcf8`. Select a new one for a repeat. Compiler and dependency paths below identify this machine. The same common configuration was used for the pinned baseline, candidate and capability-off builds.

~~~sh
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
w=$(mktemp -d)
export MPLCONFIGDIR=$w/mpl
d=refactoring/phase-field-fault
e=$d/results
g=$e/stationary-cut-integration
f=benchmarks/growing_fault/stationary_cuts
b=$w/build
configure_aspect() {
  cmake -S . -B "$1" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
    -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
    -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
    -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "${@:2}"
  cmake --build "$1" --target aspect -j2
}
build_plugin() {
  cmake -S "$1" -B "$2" -DAspect_DIR="${3:-$b}" \
    -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
  cmake --build "$2" -j1
}
mkdir "$w/ref"
python3 "$g/reference.py" "$w/ref"
cmp "$g/data/fixed.txt" "$w/ref/fixed.txt"
cmp "$g/data/predictions.csv" "$w/ref/predictions.csv"
configure_aspect "$b"
build_plugin "$f" "$w/plugin"
build_plugin "$g" "$w/audit"
(cd "$w"; "$b/aspect-release" --test)
(cd "$w/plugin"; "$b/aspect" --validate stationary.prm)
python3 -u "$g/run.py" "$w" "$w/final"
python3 -u "$g/verify.py" "$w/final" "$w/final-data"
python3 "$g/figure.py" "$w/final-data"
configure_aspect "$w/noquad/build" -DASPECT_WITH_QUADMATH=OFF
build_plugin "$f" "$w/noquad/plugin" "$w/noquad/build"
(cd "$w/noquad"; ./build/aspect-release --test)
python3 "$g/run.py" "$w/noquad" "$w/noquad/verification" noquad
~~~

For the short serial regression, append `serial` to both driver commands and use separate output directories. The runner also accepts a list of case names. Run serial and parallel before dependent jobs. The complete repeat here used the following groups after the initial experiments.

~~~sh
python3 -u "$g/run.py" "$w" "$w/final" serial parallel krylov plain-two fixed horizontal clean same split joined incompatible changed relax growth amr
python3 -u "$g/run.py" "$w" "$w/negatives" moving boundary
python3 -u "$g/run.py" "$w" "$w/final" export plain
python3 -u "$g/verify.py" "$w/final" "$w/final-data"
~~~

The first moving-wall invocation did not replace its input newline and repeated the zero-wall solution. The corrected driver checks the substitution explicitly. The failed control directory was retained separately from the corrected negatives. Each expected rejection requires a nonzero exit and a specific diagnostic. `plain` and `plain-two` omit the audit observer. The extra accepted export run exercises the ordinary postprocessor. The driver records per-rank child CPU and peak RSS using Python resource accounting and measures wall time around the whole command. Cost includes output, process startup, checkpoint and any diagnostic work. The MPI command uses `mpirun --bind-to none -np 2`.

The audit writes transient native arrays in physical order and C++ checkpoint records without casting wide history. Python compares hashes, reads only the separate binary64 diagnostic samples for numerical checks and imports the archived independent equations. It does not require the private 13B executable. `attempts.csv` includes inherited prefixes on restarts. `cost.csv` counts only the actually executed suffix. `gates.csv` and `replay.csv` give columnwise absolute maxima, so the largest gate and the largest defect need not occur together. `gate_ratio` uses the budget of each individual attempt.

## Existing branch checks

Use the existing checkout of numdiff or specify an equivalent installation. The ordinary failures remain visible. Run once for the pinned baseline with its own executable and again for the final build. The comparison normalizes only the differing directory names inside the numdiff footer.

~~~sh
phys=$PWD/build-physical-fields
eval "$(grep -E '^(scope|ordinary|off)=' "$e/test-cleanup/REPRODUCE.md")"
check_suite() {
  local z=$1
  mkdir -p "$z"
  cp "$b/aspect-release" "$z/aspect-release"
  sha256sum "$z/aspect-release"
  (cd "$z"; ./aspect-release --test > unit.log 2>&1)
  cmake -S "$PWD/tests" -B "$z/tests" -DAspect_DIR="$b" -DASPECT_BINARY="$z/aspect-release" \
    -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
    -DNUMDIFF_EXECUTABLE="$phys/usr/bin/numdiff"
  for name in scope ordinary off; do
    ctest --test-dir "$z/tests" -j1 --output-on-failure -R "${!name}" > "$z/$name.log" 2>&1 || tail -10 "$z/$name.log"
  done
}
check_suite "$w/final-ctest"
for file in "$w/baseline"/tests/output-*/*.diff.failed; do
  new="$w/final-ctest/tests${file#*baseline/tests}"
  diff -q <(sed 's,/baseline/,/final-ctest/,g' "$file") "$new"
done
~~~

The first candidate suite used `candidate` as the destination. Its matched plugins and test prefix supplied the following checks. Use `final-ctest` for a new build. The prefix below stages the relevant example subtrees and their actual libraries. The historical stress driver expects extra failures on rank comparisons and can exit nonzero even when the two runs agree. Keep its metric tables.

~~~sh
sdk=$w/sdk
ct=$w/final-ctest/tests
z=$w/control
prefix=$w/prefix
bs=benchmarks/fixed_fault
cn=$bs/coupled_newton
ridge=$bs/phase_ridge
n=benchmarks/growing_fault/nodal_friction
pf=$e/physical-fields
mkdir -p "$sdk" "$z" "$prefix/bin" "$prefix/benchmarks"
ln -s "$ct" "$sdk/ctest"
ln -s "$w/final-ctest/aspect-release" "$sdk/aspect-release"
exe=$sdk/aspect-release
ln -s "$exe" "$prefix/bin/aspect-release"
ln -s "$PWD/data" "$prefix/data"
cp -r benchmarks/{explicit_dg_transport,growing_fault,fixed_fault,layered_moving_fault,phase_field_surface_energy,verify_phase_field_fault.sh} "$prefix/benchmarks"
for pair in 'fixed_fault/phase_ridge ridge' 'fixed_fault/coupled_newton section' \
    'growing_fault/nodal_friction pilot' 'fixed_fault/midpoint_patch hanging' \
    'fixed_fault/midpoint_age patch' 'fixed_fault/picard_section picard' \
    'bp3_qd_thrust bp' 'fixed_fault/bulk_stokes_patch bulk' 'fixed_fault/strain_rate_output strain'; do
  build_plugin "benchmarks/${pair% *}" "$sdk/${pair#* }"
done
ln -s pilot "$sdk/samples"
build_plugin "$pf" "$sdk/probe"
CXX=/opt/gcc/12.4.0/bin/g++ bash "$e/fault-correctness/build-compression.sh" "$b" "$sdk" 1
probe=$sdk/section/libmature_newton_probe.release.so
bp3=$sdk/bp/libbp3_qd.release.so
lf=$ct/liblayered_moving_fault.release.so
retry=$ct/libfixed_fault.release.so
ridge_plugin=$sdk/ridge/libphase_ridge.release.so
ln -s "$ridge_plugin" "$prefix/benchmarks/fixed_fault/phase_ridge/"
ln -s "$sdk/pilot/libnodal_pilot.release.so" "$prefix/benchmarks/growing_fault/nodal_friction/"
ln -s "$lf" "$prefix/benchmarks/layered_moving_fault/"
ln -s "$ct/libexplicit_dg_compositions.release.so" "$prefix/benchmarks/explicit_dg_transport/"
python3 -u "$cn/check_prescribed.py" "$prefix" "$probe" "$bp3" "$lf" "$retry" "$z/prescribed"
python3 -u "$cn/check.py" "$prefix" "$probe" "$lf" "$retry" "$z/newton"
python3 -u "$ridge/check_pressure.py" "$exe" "$ridge_plugin" "$z/pressure"
python3 -u "$ridge/check_pressure.py" "$exe" "$ridge_plugin" "$z/pressure-two" --ranks 2 --serial "$z/pressure"
python3 -u "$ridge/check_pressure.py" "$exe" "$ridge_plugin" "$z/life" --lifecycle
python3 -u "$ridge/check_stage_pressure.py" "$exe" "$ridge_plugin" "$retry" "$z/stage"
python3 -B "$bs/midpoint_patch/check.py" "$exe" "$sdk/hanging/libmature_midpoint_patch.release.so" "$z/hanging"
bash "$e/stress-recovery/projection.sh" "$sdk" "$z/moments"
bash "$e/stress-recovery/controls.sh" "$sdk" "$z/controls"
bash "$prefix/benchmarks/verify_phase_field_fault.sh" "$z/installed"
python3 -B "$pf/run.py" "$exe" "$sdk" "$phys/audit" "$z/temperature"
python3 -B "$pf/temperature.py" "$z/temperature"
python3 -B "$pf/observations.py" "$exe" "$sdk" "$phys/audit" "$z/observations"
python3 -B "$pf/observations.py" "$z/observations"
python3 -B "$pf/stress.py" "$exe" "$sdk" "$phys/audit" "$phys/seed/case.prm" "$z/stress"
python3 -B "$pf/stress.py" "$z/stress"
~~~

The original staged prefix omitted the explicit DG library. The scalar group was repeated separately once it was linked.

~~~sh
python3 -B "$prefix/benchmarks/explicit_dg_transport/check_3d.py" "$exe" "$prefix/benchmarks/explicit_dg_transport" "$z/scalar" --slabs-only --mpiexec mpirun
~~~

For the GCC 12 comparison the pinned executable and its tests were retained before rebuilding. The pre-integration plugin used its matching headers. All archives below go into scratch, leaving the source and donor untouched.

~~~sh
mkdir -p "$w/old"
git archive b12d9dcf8 include benchmarks/growing_fault/nodal_friction benchmarks/growing_fault/linear_resistance.cc | tar -x -C "$w/old"
echo 'target_include_directories(nodal_pilot BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)' >> "$w/old/$n/CMakeLists.txt"
build_plugin "$w/old/$n" "$w/old/pilot"
ln -s "$w/baseline/aspect-release" "$w/old/aspect-release"
ln -s "$w/baseline/tests" "$w/old/ctest"
for lib in picard section patch; do ln -s "$sdk/$lib" "$w/old/"; done
bash "$e/stress-recovery/controls.sh" "$w/old" "$z/basemoving"
diff -qr --exclude='*-run.csv' "$z/basemoving/measures" "$z/controls/measures"
bash "$e/newton-iteration/replay.sh" "$w/old" "$z/before"
bash "$e/newton-iteration/replay.sh" "$sdk" "$z/current" "$z/before/history/signed-continuous/output/restart/02"
python3 "$e/newton-iteration/verify.py" "$z/before" "$z/current"
~~~

For the last replay here `final-sdk` linked the final rebuilt executable and the same GCC 12 probes. For the older archive the following original command and the variant with the GCC 16 pilot and age patch were also tried. Both incompatibilities are discussed in the review.

~~~sh
bash "$e/newton-iteration/replay.sh" "$sdk" "$z/after" "$phys/after/history/signed-continuous/output/restart/02"
mkdir -p "$w/matched"
ln -s "$b/aspect-release" "$w/matched/aspect-release"
for lib in ctest picard section; do ln -s "$sdk/$lib" "$w/matched/"; done
for pair in "$n pilot" "$bs/midpoint_age patch"; do
  dest=$w/matched/${pair#* }
  OMPI_CXX=/usr/bin/g++ cmake -S "${pair% *}" -B "$dest" -DAspect_DIR="$b" -DCMAKE_CXX_COMPILER=/opt/openmpi/5.0.6/bin/mpic++
  OMPI_CXX=/usr/bin/g++ cmake --build "$dest" -j1
done
bash "$e/newton-iteration/replay.sh" "$w/matched" "$z/matched" "$phys/after/history/signed-continuous/output/restart/02"
~~~

Use the checkout's AStyle 2.04 configuration on the changed C++ files. Format copies of established files first and keep pre-existing formatting outside the changed hunks. Verify with `git diff --check b12d9dcf8 HEAD` and `git status --short --untracked-files=all`.

For the additional pinned comparison of the two historical archive failures, repeat the following after generating the baseline and candidate legacy histories. The two resistance probes here are expected to return nonzero. Verify the diagnostic in the first case and compare each of the endpoint files from the second.

~~~sh
old=$w/old
checkpoint=$phys/after/history/signed-continuous/output/restart/02
python3 "$n/check_resistance.py" "$old/aspect-release" "$z/before/signed-1-r1/case.prm" "$z/old-archive12" --checkpoint "$checkpoint"
grep 'Checkpoint material vertices differ' "$z/old-archive12/resumed/log"
OMPI_CXX=/usr/bin/g++ cmake -S "$old/$n" -B "$old/pilot16" -DAspect_DIR="$b" -DCMAKE_CXX_COMPILER=/opt/openmpi/5.0.6/bin/mpic++
OMPI_CXX=/usr/bin/g++ cmake --build "$old/pilot16" -j1
sed "s|$old/pilot/|$old/pilot16/|g" "$z/before/signed-1-r1/case.prm" > "$z/seed16.prm"
python3 "$n/check_resistance.py" "$old/aspect-release" "$z/seed16.prm" "$z/old-archive16" --checkpoint "$checkpoint"
for kind in clean resumed; do
  cmp "$z/old-archive16/$kind/output/nodes-2.csv" "$z/matched/publication/$kind/output/nodes-2.csv"
done
~~~

The final complete installed example repeat used a new staged tree, the final executable and all the libraries above.

~~~sh
mkdir -p "$w/check-prefix/bin"
ln -s "$b/aspect-release" "$w/check-prefix/bin/aspect-release"
ln -s "$PWD/data" "$w/check-prefix/data"
cp -a "$w/prefix/benchmarks" "$w/check-prefix/benchmarks"
bash "$w/check-prefix/benchmarks/verify_phase_field_fault.sh" "$z/full-install"
~~~
