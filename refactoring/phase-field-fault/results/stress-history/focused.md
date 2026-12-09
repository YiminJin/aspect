# Supplied-row, prescribed-trace, SDK and unit controls

The paired inputs use Release, direct and distributed Krylov growing corrections, prescribed-trace Picard and Newton, and one or two MPI ranks with one worker thread each. One-rank runs were pinned to core 8. Two-rank runs used cores 8 and 10.

All three builds (pre-patch, Stage A and Stage B) passed the serial unit suite (3,525 assertions in 86 cases), all 24 supplied-row cases (both matrices and backends on both layouts), and all four prescribed trace cases. Every manufactured correction converged in three prescribed solves. Over the supplied cases the maximum correction error was 4.71e−13, fixed-row error zero, free residual 2.18e−15, and original physical row reaction error 2.13e−14. Each trace case checked 213 independent rows and 756 published DG coefficients. The largest residual disagreement was 8.29e−16 Pa m and accepted-coefficient disagreement 7.58e−12 Pa. Both independent physical budgets passed (2e−11 Pa m and 2e−10 Pa). For each of the two adjacent-revision comparisons, the 60 correction summary lines (including classifications, solve counts, and original-row reactions), all 16 midpoint summary lines, and all 24 physical CSV shards were byte identical.

The manufactured problem uses its assembled row scaling. The bounds below are those in the benchmark checker. Each post-patch result equals the corresponding pre-patch result at the same solver and rank count.

| Manufactured check | Maximum over checked layouts and backends | Required |
| --- | ---: | ---: |
| Increment error | 4.71e−13 | < 1e−8 |
| Prescribed row increment error | 0 | < 1e−12 |
| Free residual from the original equation | 2.18e−15 | < 1e−10 |
| Signed reaction error from the original equation | 2.13e−14 | < 1e−10 |
| Mechanical residual after three corrections | 2.74e−19 | < 1e−11 |
| Projected phase residual after three corrections | 1.68e−13 | < 1e−11 |

All four manufactured Newton trajectories released three bounds together. Their accepted lower and upper signed reactions divided by mass were +0.08 and −0.06 to the printed precision of these two values.

## Two-rank unit-suite fixtures

The ordinary ASPECT unit CTest invokes the executable directly. Under a two-rank invocation, the initial pre-patch executable passed all 86 stock cases on rank zero. Rank one failed 58 assertions across the three cases below. Stage A and Stage B reproduced all 58 original failing assertion values and exceptions. The other 83 stock cases passed on both ranks (3,075 assertions per rank).

* Two CPO tests check a fixed set of orientation matrices recorded with effective random seed 1. Initialization seeds the generator with the input seed plus the MPI rank. With the stock test's input of 1, rank one uses effective seed 2. The first failed component was data[3] in the spin tensor test, 0.8726216496 against 0.8794381492. This accounts for 57 failed value checks.
* The missing-file unit case expects the rank-zero text “Could not open” on every process. ASPECT throws its documented diagnostic on rank zero and a QuietException after broadcasting the failure flag to other ranks. This accounts for the remaining failed assertion.

An isolated test DSO uses the same three case bodies with distinct Catch names. Its three CPO parameter assignments set the input seed to 1 minus the rank, giving effective seed 1 in this two-rank experiment. Every original numerical expectation is exercised. The file-reading test invokes the same collective on both ranks and checks the exception appropriate to each participant. Loading the DSO in each build's actual executable preserves the solver objects. The Catch filter selects the other 83 stock tests and the three rank-aware test cases. Both ranks passed 3,461 assertions in 86 cases in all three runs.

## Commands

The actual build root was `build-history-handoff`. Each revision directory (`pre`, `A`, `B`) contains the simulator under `prefix/bin`, its copied benchmark inputs under `prefix/benchmarks`, and the revision's SDK (configure the benchmark plugins with `-DAspect_DIR="$d/sdk"`). The SDK snapshot copies the source headers and build-generated headers, with those include paths embedded in its CMake config. MPI and library setup used the existing local helper.

```sh
source build-pressure-velocity/env-bulk.sh
w=$PWD/build-history-handoff
r=refactoring/phase-field-fault/results/stress-history
d="$w/A"  # repeat with pre and B in their own fresh directories
for spec in growing:growing_fault midpoint:fixed_fault/midpoint_patch bulk:fixed_fault/bulk_stokes_patch newton:fixed_fault/coupled_newton; do
  cmake -S "$d/prefix/benchmarks/${spec#*:}" -B "$d/${spec%%:*}" \
    -DAspect_DIR="$d/sdk" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  cmake --build "$d/${spec%%:*}" -j1
done
bin="$d/prefix/bin/aspect-release"
g="$d/growing/libgrowing_fault_checks.release.so"
m="$d/midpoint/libmature_midpoint_patch.release.so"
mkdir "$d/unit" "$d/unit-2"
(cd "$d/unit" && taskset -c 8 "$bin" --test)
(cd "$d/unit-2" && "$mpi" -np 2 "$bin" --test)  # original rank-1 diagnoses above
taskset -c 8 python3 -B "$d/prefix/benchmarks/growing_fault/check_newton_correction.py" \
  "$bin" "$g" "$d/correction" --ranks 1 2 --mpiexec "$mpi" > "$d/correction.log"
taskset -c 8 python3 -B "$d/prefix/benchmarks/fixed_fault/midpoint_patch/check.py" \
  "$bin" "$m" "$d/trace" --methods Picard Newton --ranks 1 2 --mpiexec "$mpi" > "$d/trace.log"
python3 -B "$r/mpi_unit_fixture.py" "$PWD" "$w/pre" --mpiexec "$mpi"
# Reuse the identical test DSO in the A and B executables.
python3 -B "$r/mpi_unit_fixture.py" "$PWD" "$d" --fixture "$w/pre/unit-2-full/fixtures.so" --mpiexec "$mpi"
for pair in pre:A A:B; do
  left="$w/${pair%%:*}"
  right="$w/${pair#*:}"
  cmp "$left/correction.log" "$right/correction.log"
  cmp "$left/trace.log" "$right/trace.log"
  for f in "$left"/trace/*/output/{rows,section,constraints,published}-*.csv; do
    cmp "$f" "$right/${f#"$left/"}"
  done
done
```

For the Stage A SDK compatibility check, use the plugin’s standard compile flags recorded in its `compile_commands.json`. Replace the midpoint patch TU with each of two separate translation units, including the owning section header or the compatibility header, and compile `static_assert(sizeof(aspect::FaultStokesCoupling<2>::SectionLinearization)>0);` below that include. Both compiled.

```text
include/aspect/simulator/solver/fault_stokes_coupling.h
include/aspect/simulator/solver/fault_section_balance.h
```
