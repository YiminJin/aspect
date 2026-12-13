# Correctness verification commands

Run from the source root in Bash. Use new destinations to repeat the measurements. These are the names used for the recorded runs. The initial SDK and matching earlier replay and checkpoint controls are retained from the preceding stress recovery entry in the working record. The configured ASPECT Release tree uses CMake Unix Makefiles, unity compilation and `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. The injection script needs that layout to build a private test executable. Keep the scripts from this series available when running them against a source revision preceding their addition.

```bash
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLCONFIGDIR=/tmp/mpl-fault-newton
w=$PWD/build-fault-correctness
r=$PWD/build-stress-recovery
b=$PWD/build-maxwell-curve/release
e=$PWD/refactoring/phase-field-fault/results
g=$e/fault-correctness
p=benchmarks/growing_fault/nodal_friction
m=benchmarks/fixed_fault/midpoint_patch
cn=benchmarks/fixed_fault/coupled_newton
layer=$r/final/ctest/liblayered_moving_fault.release.so
```

## Paired focused runs

The starting executable and matching libraries were copied before edits. For each production revision in sequence (`one`, `two`, `three`, `final`) the build and copy were equivalent to the following. Do this at the corresponding revision before that revision's checks. GCC 12.4 compiled ASPECT and the CTest, hanging and bulk probes. The other probe builds use the retained GCC 16.2 override through the Open MPI wrapper. An exploratory run with a pre-layout age plugin gave spurious traction and was discarded. Rebuilding matching plugins restored agreement. Do not mix the two layouts.

```bash
# Example for 433928fc7. Use the same commands with two, three and final.
sdk=$w/one
mkdir -p "$sdk"
cmake --build "$b" --target aspect -j3
cp "$b/aspect-release" "$sdk/"
```

**Publication.** Use the original BP3 plugin source at `f952519d8` and the updated one at `433928fc7`, respectively. The plugin copies change the station locations, reporting trigger and callbacks only in the test directory. The compression script drives both rejection mechanisms, clean controls, disabled output and checkpoint continuation.

```bash
bash "$g/build-compression.sh" "$b" "$w/base" 3
python3 -B "$g/check_compression.py" "$w/base" "$w/b1" --baseline
bash "$g/build-compression.sh" "$b" "$w/one" 1
python3 -B "$g/check_compression.py" "$w/one" "$w/c1"
```

**Numerical validity.** Run the first injection at `433928fc7` before any balance changes and the second at `935415dee`. The scripts compile the real caller with three additional private injection sites and replace the resistance law in a private copy of the Picard probe. The ordinary executable needs no instrumentation for the bad law tests. The pre-fix repeat below uses the same test law as the corrected executable to avoid an assertion inside the supplemental age observer.

```bash
OMPI_CXX=/usr/bin/g++ python3 -B "$g/inject.py" "$b" "$w/inj-old"
python3 -B "$g/finite.py" "$w/inj-old" "$layer" "$w/b2" --baseline
OMPI_CXX=/usr/bin/g++ python3 -B "$g/inject.py" "$b" "$w/inj"
python3 -B "$g/finite.py" "$w/inj" "$layer" "$w/c2"
mkdir "$w/old-law"
ln -s "$w/inj-old/aspect-release" "$w/old-law/"
ln -s "$w/inj/plugin" "$w/old-law/"
python3 -B "$g/finite.py" "$w/old-law" "$layer" "$w/old-law/controls" --baseline
```

For the direct starting-binary check the same `traction`, `prescribed` and `slope` decks were run using `base/aspect-release` with fresh destinations on both MPI layouts. The equivalent replay below rewrites only the output location of each deck.

```bash
for n in 1 2; do
  for label in traction prescribed slope; do
    dst=$w/original-$label-$n
    mkdir "$dst"
    sed "s|^set Output directory = .*|set Output directory = $dst/output|" \
      "$w/b2/$label-$n/case.prm" > "$dst/case.prm"
    case $label in
      traction) flags=(BAD_TRACTION=1) ;;
      prescribed) flags=(BAD_TRACTION=1 FIX_ALL=1) ;;
      slope) flags=(BAD_SLOPE=1 FIX_ALL=1) ;;
    esac
    env "${flags[@]}" mpirun -np "$n" "$w/base/aspect-release" "$dst/case.prm" > "$dst/log" 2>&1
    test -s "$dst/output/accepted-0.csv"
  done
done
```

**Cohesive clock and configuration.** The unchanged pilot was instrumented before the clock change. The clock test prints accepted state through a private callback. The alternate provider was built before changing configuration checks. The direct run of the same translating seed (`--solver direct`) failed on the baseline. The clock comparison uses distributed Krylov throughout.

```bash
bash "$g/curve-probe.sh" "$b" "$w/probe" 1
python3 -B "$p/run.py" "$w/base/aspect-release" "$w/probe/pilot/libnodal_pilot.release.so" \
  "$w/clock-seed" --mode signed-rsf --speed .125 --cells 16 --order 6 --duration .01 --solver 'distributed Krylov'
deck=$w/clock-seed/case.prm
python3 -B "$g/clock.py" "$w/base/aspect-release" "$deck" "$w/b3" --baseline
python3 -B "$g/clock.py" "$w/three/aspect-release" "$deck" "$w/c3-full"
bash "$g/build-curves.sh" "$b" "$w/geometry"
provider=$w/geometry/pilot/libnodal_pilot.release.so
python3 -B "$g/configuration.py" "$w/base/aspect-release" "$provider" "$deck" "$w/b3" "$w/b4" --baseline
python3 -B "$g/configuration.py" "$w/final/aspect-release" "$provider" "$deck" "$w/b3" "$w/c4"
python3 -B "$g/clock.py" "$w/final/aspect-release" "$deck" "$w/final-clock"
```

## Verification after all production changes

The matching plugin and CTest builds used the same sequence as the stress recovery review. The fourth revision preserves the observer and coupling layout introduced in the first. The final compression, immediate raw rejection and accepted contact tests use the first revision's balanced observer. The contact plugin omits the historical mesh inventory callback that assumes the full production domain.

```bash
sdk=$w/final
for item in hanging:fixed_fault/midpoint_patch bulk:fixed_fault/bulk_stokes_patch pilot:growing_fault/nodal_friction patch:fixed_fault/midpoint_age picard:fixed_fault/picard_section section:fixed_fault/coupled_newton bp:bp3_qd_thrust; do
  (
    case "$item" in hanging:*|bulk:*) ;; *) export OMPI_CXX=/usr/bin/g++ ;; esac
    cmake -S "benchmarks/${item#*:}" -B "$sdk/${item%%:*}" -DAspect_DIR="$b"
    cmake --build "$sdk/${item%%:*}" -j1
  )
done
ln -s pilot "$sdk/samples"
ln -s ../one/compression "$sdk/compression"
ln -s ../one/compression-src "$sdk/compression-src"
python3 -B "$g/check_compression.py" "$sdk" "$w/final-acceptance"
bash "$g/contact.sh" "$b" "$sdk" "$w/final-acceptance" "$w/contact"
cmake -S tests -B "$sdk/ctest" -DAspect_DIR="$b" -DASPECT_BINARY="$sdk/aspect-release" \
  -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON
ctest --test-dir "$sdk/ctest" -R '^(fixed_fault|layered_moving_fault|dg_stress_spin_order|dg_stress_transport)$' --output-on-failure -j1
export OMPI_MCA_btl=^smcuda
touch "$sdk/ctest/matrix_nonzeros_1.x.prm"
ctest --test-dir "$sdk/ctest" -R '^matrix_nonzeros_1$' --output-on-failure -j1
```

The Newton replay calls the complete `--test` suite as well as the scoped driver tests. It builds a temporary prefix and checks Picard and Newton, signed friction, bounds, exhaustion, restart and retry. The moving controls deliberately record the existing physical and rank failures. The comparisons also check the CSV inventories.

```bash
bash "$e/newton-iteration/replay.sh" "$sdk" "$w/after" "$r/after/history/signed-continuous/output/restart/02"
python3 -B "$e/newton-iteration/verify.py" "$r/after" "$w/after"
mkdir "$w/final-test"
python3 -B "$m/check.py" "$sdk/aspect-release" "$sdk/hanging/libmature_midpoint_patch.release.so" "$w/final-test/hanging"
bash "$e/stress-recovery/projection.sh" "$sdk" "$w/final-test/moments"
bash "$e/stress-recovery/controls.sh" "$sdk" "$w/controls"
for name in hanging moments; do
  python3 -B "$e/solver-ownership/compare.py" "$r/final-test/$name" "$w/final-test/$name"
done
python3 -B "$e/solver-ownership/compare.py" "$r/controls-final" "$w/controls"
```

**Additional existing failures.** Run these separately. The original shear override and incoming-age probe exit nonzero. The private supplemental test prints the known older active-set mismatch, checks the actual locked reactions and free equations, and runs the remaining Jacobian and prescribed-rate checks with their original limits. It leaves all checked-in reference data and production code intact.

```bash
prefix=$w/after/history/prefix
probe=$sdk/section/libmature_newton_probe.release.so
lf=$sdk/ctest/liblayered_moving_fault.release.so
retry=$sdk/ctest/libfixed_fault.release.so
python3 -Bu "$cn/check.py" "$prefix" "$probe" "$lf" "$retry" "$w/newton"
python3 -Bu "$cn/check_prescribed.py" "$prefix" "$probe" "$sdk/bp/libbp3_qd.release.so" "$lf" "$retry" "$w/prescribed"
python3 -Bu "$cn/check_prescribed.py" "$r/after/history/prefix" "$w/base/section/libmature_newton_probe.release.so" \
  "$w/base/bp/libbp3_qd.release.so" "$layer" "$r/final/ctest/libfixed_fault.release.so" "$w/base-prescribed"
bash "$g/extra-controls.sh" "$b" "$sdk" "$prefix" "$w/rows-verified"
```

**Read-only consumer audit and scoped style.** The plot and measurement definitions are in the adjacent consumer report. The formatter ran on copies so that previously unformatted lines outside this review stayed intact. Inspect the emitted hunks against the production diff.

```bash
bash "$g/consumers.sh" "$sdk" "$w/one/compression/libbp3_qd.release.so" "$w/consumer-faces"
MPLBACKEND=Agg python3 -B "$g/fields.py" "$w/consumer-faces"
style=$w/style
mkdir -p "$style"/{include,source,benchmarks,cookbooks,unit_tests,doc,tests,contrib/utilities}
cp contrib/utilities/{indent,astyle.rc} "$style/contrib/utilities/"
files=$(git diff --name-only f952519d8..HEAD -- '*.cc' '*.h')
for file in $files; do cp --parents "$file" "$style"; done
(cd "$style" && PATH=/opt/astyle/2.04/bin:$PATH bash contrib/utilities/indent)
for file in $files; do diff -U0 "$file" "$style/$file" || true; done
git diff --check f952519d8..HEAD
```
