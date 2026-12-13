# Repeating the physical field review

Run in Bash from the source root. Keep the checks in this directory available when using an earlier source revision. Use new output directories, including for a repeat of the same build. The paths below identify this run. The retained previous results supply the starting executable, matching regression records and signed checkpoint. [Previous build and replay](../fault-correctness/REPRODUCE.md) gives their provenance. The three revisions have the same plugin ABI. Only nonvirtual methods were added to the loading provider. The final runs use newly built copies of every probe.

## Build

ASPECT 3.1.0 Release, unity build, GCC 12.4, Open MPI 5.0.6, deal.II 9.6.2 (`6890ca740b`), Trilinos 14.2, p4est 2.8.7, 32-bit indices. The configured banner still prints `75e6d9902`. Identify the binaries by SHA-256. The executable for the starting revision matched the configured tree before edits.

| Directory | Revision | SHA-256 |
|---|---|---|
| base | `fe1c3b016` | `77109522213dabf254af3f84cd33a16471fa593638d5c1f4d6699ce48fa1ea23` |
| one | `64f18b463` | `a115a1503d149b627ab0355ccfd2685500c3c452e8634a424bde17e4db42ed3f` |
| two | `af3f69e59` | `fffe09bb54af49e4c48511a164bb613f1442e16e73bdd56a3a6076636b8ac8e8` |
| final | Expose accepted plane-strain fault stress and diagnose incompatible visualizations | `fbb06ba7f128b5c26c6bd7d6d09ec81f7cbd6a04dc96283d61f6e84b3c378d36` |

The executable, CTests, bulk and hanging plugins used GCC 12.4. The other benchmark plugins used the Open MPI wrapper with the system GCC 16.2.1 override used by the preceding review. Thermal, bulk and pilot plugin hashes matched across the focused runs. The private BP3 observer changes reporting geometry, trigger and test callbacks in a copy. Its source copies matched. Its binary embeds build paths. The ordinary BP3 library was rebuilt separately for the strain derivative.

| Library | SHA-256 |
|---|---|
| thermal_probe | `c6cd4c1e06ac82d4e85bb92f1a6635ff0ffba6fda4f013295eace413e4d4b4a6` |
| bulk_stokes_patch | `a16718703d8408fb7b0be9bb00fa3defcb06f0ce514b1fd2dbfee4ba393cf94c` |
| nodal_pilot | `f2cbbf73d354b7917a4b8cce6dc8472ccd2b27d474865b1f7c0f9f36dfe0dec3` |
| bp3_qd private base | `679fc8b20d54801d6daa17dd70da86b22d4b45985442e0e3d5099d2ffa02ba3f` |
| bp3_qd private final | `551257211c10b368b888a4bc0257c475093c3667a602d48ead9c4f1766a8ccfd` |
| bp3_qd ordinary final | `749bd287a182eae9ee0fad1988911d0637381ed26800ff8c28021f910fe789ae` |
| strain_rate_loading | `8bbd38437ee4a08537a1f1a39b7e2e26f9447006f5e5d68975e8e4195c995487` |

One thread per rank, one or two ranks per focused run, at most four concurrent local workers. Python uses NumPy, VTK and Matplotlib. The following consolidates the batched runs, expands local build helpers and omits log redirections.

```bash
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLCONFIGDIR=/tmp/mpl-fault-newton MPLBACKEND=Agg
prev=$PWD/build-fault-correctness
w=$PWD/build-physical-fields
b=$PWD/build-maxwell-curve/release
sdk=$w/final
e=$PWD/refactoring/phase-field-fault/results
g=$e/physical-fields
audit=$e/fault-correctness
p=benchmarks/growing_fault/nodal_friction
m=benchmarks/fixed_fault/midpoint_patch
mkdir -p "$w/base"
cp "$prev/final/aspect-release" "$w/base/"
cmp "$b/aspect-release" "$w/base/aspect-release"

build_field_probe () {
  cmake -S "$1" -B "$2" -DAspect_DIR="$b"
  cmake --build "$2" -j1
}
build_field_probe benchmarks/fixed_fault/bulk_stokes_patch "$w/base/bulk"
bash "$audit/build-compression.sh" "$b" "$w/base" 2
OMPI_CXX=/usr/bin/g++ build_field_probe "$g" "$w/base/probe"
OMPI_CXX=/usr/bin/g++ build_field_probe "$p" "$w/base/pilot"
bash "$audit/consumers.sh" "$w/base" "$w/base/compression/libbp3_qd.release.so" "$w/audit"
python3 -B "$audit/fields.py" "$w/audit"

# Invoke at each corresponding source revision, in order.
build_field_revision () {
  mkdir -p "$w/$1"
  cmake --build "$b" --target aspect -j3
  cp "$b/aspect-release" "$w/$1/"
  sha256sum "$w/$1/aspect-release"
}
# build_field_revision one
# build_field_revision two
# build_field_revision final
```

The original audit prints its observations. The new checks read all pieces and assert the physical values. The original comparisons for temperature and observations intentionally exit nonzero at the first discrepancy. The baseline mode of the stress script positively identifies the old viscous values and missing cohesive outputs.

```bash
python3 -B "$g/run.py" "$w/base/aspect-release" "$w/base" "$w/audit" "$w/before2" wall supg dg inflow lift mixed
python3 -B "$g/temperature.py" "$w/before2"  # expected failure
python3 -B "$g/run.py" "$w/one/aspect-release" "$w/base" "$w/audit" "$w/thermal2"
python3 -B "$g/temperature.py" "$w/thermal2"

python3 -B "$g/observations.py" "$w/one/aspect-release" "$w/base" "$w/audit" "$w/obs-old"
python3 -B "$g/observations.py" "$w/obs-old"  # expected failure
python3 -B "$g/observations.py" "$w/two/aspect-release" "$w/base" "$w/audit" "$w/obs"
python3 -B "$g/observations.py" "$w/obs"

python3 -B "$p/run.py" "$w/two/aspect-release" "$w/base/pilot/libnodal_pilot.release.so" "$w/seed" \
  --mode signed-rsf --speed 0 --cells 16 --order 6 --duration .01 --solver 'distributed Krylov'
python3 -B "$g/stress.py" "$w/two/aspect-release" "$w/base" "$w/audit" "$w/seed/case.prm" "$w/stress-old" --baseline
python3 -B "$g/stress.py" "$w/stress-old" --baseline
```

The earlier unanchored SUPG experiment can be regenerated by omitting the conductivity and boundary-temperature overrides in the generated SUPG input and changing its output directory. The passing SUPG test keeps the nonzero conductivity and fixes the linear profile on all sides.

## Final checks

```bash
build_field_probe "$m" "$sdk/hanging"
build_field_probe benchmarks/fixed_fault/bulk_stokes_patch "$sdk/bulk"
(
  export OMPI_CXX=/usr/bin/g++
  build_field_probe "$p" "$sdk/pilot"
  ln -s pilot "$sdk/samples"
  build_field_probe benchmarks/fixed_fault/midpoint_age "$sdk/patch"
  build_field_probe benchmarks/fixed_fault/picard_section "$sdk/picard"
  build_field_probe benchmarks/fixed_fault/coupled_newton "$sdk/section"
  build_field_probe "$g" "$sdk/probe"
  build_field_probe benchmarks/fixed_fault/strain_rate_output "$sdk/strain"
  build_field_probe benchmarks/bp3_qd_thrust "$sdk/bp"
)
bash "$audit/build-compression.sh" "$b" "$sdk" 1
python3 -B "$g/run.py" "$sdk/aspect-release" "$sdk" "$w/audit" "$w/final-temperature"
python3 -B "$g/temperature.py" "$w/final-temperature"
cmp "$w/final-temperature/temperature.png" "$g/temperature.png"
python3 -B "$g/observations.py" "$sdk/aspect-release" "$sdk" "$w/audit" "$w/final-observations"
python3 -B "$g/observations.py" "$w/final-observations"
python3 -B "$g/protected.py" "$sdk/aspect-release" "$sdk" "$w/audit" "$w/protected" "$w/before2" "$w/final-temperature"
python3 -B "$g/stress.py" "$sdk/aspect-release" "$sdk" "$w/audit" "$w/seed/case.prm" "$w/final-stress"
python3 -B "$g/stress.py" "$w/final-stress"
python3 -B benchmarks/fixed_fault/strain_rate_output/check.py "$sdk/aspect-release" \
  "$sdk/strain/libstrain_rate_loading.release.so" "$w/strain" --bp3-plugin "$sdk/bp/libbp3_qd.release.so"
python3 -B "$audit/check_compression.py" "$sdk" "$w/compression"
```

Use Numdiff 5.9.0 with the repository's existing comparison settings. Plain `diff` first flagged roundoff on both continuous and DG controls. A local extraction supplied the numerical comparator. CMake's ASPECT tests build the fixed-fault and layered plugins used in the replay.

```bash
tar -xaf "$HOME/.cache/yay/numdiff/numdiff-5.9.0-1-x86_64.pkg.tar.zst" -C "$w" usr/bin/numdiff
for build in base one two final; do
  cmake -S tests -B "$w/$build/ctest" -DAspect_DIR="$b" -DASPECT_BINARY="$w/$build/aspect-release" \
    -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON \
    -DNUMDIFF_EXECUTABLE="$w/usr/bin/numdiff"
done
for build in base one; do
  ctest --test-dir "$w/$build/ctest" -j1 -R '^(iterated_advection_and_stokes|iterated_advection_and_stokes_DG|supg)$' --output-on-failure
done
# The following comparison groups also include the pre-existing failures listed in STATUS.
for build in base two; do
  ctest --test-dir "$w/$build/ctest" -j1 -R '^(velocity_boundary_statistics|simple_shear_output_the_mobility|ascii_data_boundary_velocity_residual_shell|heat_flux_map)$' --output-on-failure
done
ctest --test-dir "$w/base/ctest" -j1 -R '^(viscoelastic_stress_postprocessor|prescribed_solution_velocity_function_box)$' --output-on-failure
ctest --test-dir "$sdk/ctest" -R '^(fixed_fault|layered_moving_fault|dg_stress_spin_order|dg_stress_transport|iterated_advection_and_stokes|iterated_advection_and_stokes_DG|supg|viscoelastic_stress_postprocessor|prescribed_solution_velocity_function_box|velocity_boundary_statistics)$' -j1 --output-on-failure
for test in simple_shear_output_the_mobility ascii_data_boundary_velocity_residual_shell heat_flux_map; do
  for file in "$w/base/ctest/output-$test/"{screen-output,statistics}.notime; do
    if test -s "$file"; then cmp "$file" "$w/two/ctest/output-$test/$(basename "$file")"; fi
  done
done
for file in output-prescribed_solution_velocity_function_box/screen-output.notime output-viscoelastic_stress_postprocessor/statistics.notime; do
  cmp "$w/base/ctest/$file" "$sdk/ctest/$file"
done
PYTHONPATH="$g" python3 -B - "$w" <<'PY'
import sys
from reference import Path, read, np
for k in [0,1]:
    a,b = [read(Path(sys.argv[1])/i/'ctest/output-prescribed_solution_velocity_function_box',k) for i in ('base','final')]
    assert set(a)==set(b)
    for name in a:
        np.testing.assert_array_equal(a[name],b[name])
PY
for file in "$sdk"/ctest/output-viscoelastic_stress_postprocessor/solution/*gnuplot; do
  diff -q -I '^# Time =' "$file" "$w/base/ctest/output-viscoelastic_stress_postprocessor/solution/$(basename "$file")"
done
```

```bash
bash "$e/newton-iteration/replay.sh" "$sdk" "$w/after" "$prev/after/history/signed-continuous/output/restart/02"
python3 -B "$e/newton-iteration/verify.py" "$prev/after" "$w/after"
bash "$e/stress-recovery/controls.sh" "$sdk" "$w/controls"
python3 -B "$e/solver-ownership/compare.py" "$prev/controls" "$w/controls"
mkdir "$w/final-test"
python3 -B "$m/check.py" "$sdk/aspect-release" "$sdk/hanging/libmature_midpoint_patch.release.so" "$w/final-test/hanging"
bash "$e/stress-recovery/projection.sh" "$sdk" "$w/final-test/moments"
for name in hanging moments; do
  python3 -B "$e/solver-ownership/compare.py" "$prev/final-test/$name" "$w/final-test/$name"
done
```

The replay includes `--test "Fault Newton*"` and `--test`. The movement controls require the documented sharp-profile and cross-rank failures to remain observable. The matching CSV checks exclude only the timing columns named by the existing comparison scripts.

## Scoped formatting

```bash
style=$w/style
mkdir -p "$style"/{include,source,benchmarks,cookbooks,unit_tests,doc,tests,contrib/utilities}
cp contrib/utilities/{indent,astyle.rc} "$style/contrib/utilities/"
files=$(git diff --name-only fe1c3b016 -- '*.cc' '*.h' | grep -v '^refactoring/')
for file in $files; do cp --parents "$file" "$style"; done
cp "$g/thermal_probe.cc" "$style/source/"
(cd "$style" && PATH=/opt/astyle/2.04/bin:$PATH bash contrib/utilities/indent)
for file in $files; do diff -U0 "$file" "$style/$file" || true; done
cmp "$style/source/thermal_probe.cc" "$g/thermal_probe.cc"
git diff --check fe1c3b016
```

The formatter suggested changes only in four unrelated pre-existing hunks of the fault material. Those lines were left alone.
