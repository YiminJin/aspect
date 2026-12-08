# Shared mature and growing fault Newton driver

The working source was clean at `123e84adb28b5986c1ea49889c553e61e60508eb`. The assignment was supplied at the checkout root. The 45 incoming untracked files, including that assignment, were recorded before editing. The pinned pre-change Release executable has SHA-256 `0bb6ee1d1b7d9d0da2de33fb32935b0cb1ebb229e1bb7afe496954e00662d3c4`. The clock and endpoint extraction is commit `ef46569e6`. The final Release link, including the line-search threshold unit test, has SHA-256 `f8f9eb08748b0ca3ad0eb4483fd0b52a7c872de54180440e530ebdefee6471c9`. The full replay used separate baseline and candidate outputs, GCC 12.4, deal.II 9.6, and one computational thread per MPI rank.

## Production call paths and state

Both routes start at `Simulator::solve_single_advection_iterated_newton_stokes`, after the ordinary temperature and composition stages. [Simulator dispatch](../../../../source/simulator/solver_schemes.cc)

| Formulation | Supplies to the shared loop | Successful return |
| --- | --- | --- |
| `solve_stokes_by_mature_fault_newton → StokesSolver::solve_mature_fault_newton` | Free scaled Stokes residual, free Q1 section imbalance, condensed FGMRES direction with the constrained rate recovery. Each fraction reconstructs the constrained physical velocity and pressure and assembles the load for that rate vector. There are zero phase equations. | Retains the accepted bulk iterate, section Jacobian, residual and projected load. The Simulator normalizes pressure, returns both Stokes blocks and sends the solve notification. |
| `GrowingFault::advance_midpoint → solve_midpoint` | Mechanical and projected Bernstein phase residual, caller-prescribed increments, direct or Krylov direction, projection at each trial and an optional positive phase direction. A preliminary working-set hint can restart cold at the same physical duration. | Refreshes changed planes at the same fields and iteration count. A fresh evaluation checks the final mechanics, phase and signed-slip inventory before staging native tensors, phase and section history. |

[The common implementation](../../../../source/simulator/solver/fault_newton.cc) owns the physical stopping test, correction budget, Armijo threshold, attempted fractions, comparison between directions and promotion of the selected trial. A successful last correction and a plane-only recheck both pass through the current-state test. [The interface](../../../../include/aspect/simulator/solver/fault_newton.h) carries the two norms with their formulation-specific targets. For growing phase, changing a bound policy still edits the row classification and projection with the growing equations. Either prescribed-row backend can consume the resulting increments. Neither geometry nor either linear backend owns a backtracking loop. [Mature equations](../../../../source/simulator/solver/mature_fault_newton.cc) · [Growing nonlinear step](../../../../source/simulator/solver/growing_fault_step.cc)

Both use ASPECT’s attempted endpoint and explicit duration in seconds. `advance_time` shifts the accepted FE solution and advances the clock to the next attempted endpoint. Repetition replaces the duration from the same physical parent. The checkpoint serializes the clock and durations after the shift. The stage uses $t_1-\Delta t/2$ and DG inflow starts at $t_1-\Delta t$. At step zero the mature material uses its finite constitutive initialization interval, with zero physical increment in stress, rotation, age and slip. Growing limits the initial phase and skips the positive-duration solve. Both recover native tensors as twice stage minus transported parent, retaining the original operation order. The existing Simulator acceptance signal publishes once after the repeat decision. [Physical interval](../../../../include/aspect/time_stepping/step_interval.h) · [Accepted time levels](../../../../source/simulator/helper_functions.cc) · [Publication](../../../../source/simulator/core.cc)

## Before and after

| Positive-duration case | Accepted corrections | Linear solves | Trial fractions and outcome |
| --- | ---: | --- | --- |
| Mature, prescribed-node case, 12.5 ms | 3 | 3 condensed Stokes solves | 1, 1, 1. Four physical Stokes assemblies including the incoming state. Final bulk 1.88841e−16 against 2.0612e−14, free section 3.12938e−14 against 1e−12. |
| Growing direct seed, 5 ms | 3 | 5 prescribed-row solves plus 1 continuity solve | The five directions tried 7, 1, 5, 1 and 1 fractions, each starting at 1 and successively halved. One plane change. Final mechanics 7.99786e−13 against 1e−9, phase 1.41772e−11 against 1e−7. |
| Growing with one correction allowed, 5 ms | 1 | 1 prescribed-row solve plus continuity | One case converged at 1.68613e−12 mechanics and zero projected phase. The other reached 9.62799e−9, failed and cut back twice before accepting 1.25 ms. An initially equilibrated case spent zero corrections. |
| Mature manufactured patch with one correction allowed, 100 ms | 1 | 1 condensed Stokes solve | Full step. Final bulk 2.81303e−14 against 2.14382e−13, free section 3.53709e−17 against 1e−12. The ordinary post-accept probe verified the DG endpoint. |

The matched runs retained the same fractions and solve counts. On a converging mature trajectory the driver uses the accepted trial assembly directly. The growing seed on one and two ranks, with direct and distributed Krylov backends, reproduced all 88 physical output files byte for byte. The four formed-band output sets also reproduced the pin. At 25 ms the mature rate was 1.0008532329789759 m/s and growing was 0.8938403169432224 m/s. Each agreed with its own constitutive reference within 2.7e−13 m/s against 4e−10 m/s allowed. [Mature residuals, reactions and solver signals](mature-coupling.md) · [Growing trial sequences, reactions, assembly counts and formed-band references](growing.md)

For the same accepted physical intervals, three interleaved fresh one-rank runs pinned to CPU 12 gave the following startup-inclusive medians. They include executable startup, parameter reading, normal output and solver work. The run order was baseline/candidate, candidate/baseline, baseline/candidate. Each input set a fresh output directory. Elapsed time was measured with Python `time.monotonic()` around `taskset -c 12 <executable> run.prm`; peak resident set size was taken from the same child with `os.wait4`.

| Input and physical interval | Baseline / candidate wall time (s) | Baseline / candidate peak RSS (MiB) |
| --- | ---: | ---: |
| Prescribed-node trace, 0–25 ms | 2.172 / 2.180 | 243.6 / 244.8 |
| Direct growing seed, 0–15 ms | 4.556 / 4.552 | 253.7 / 254.7 |

Each of the four Newton/Picard and one/two-rank patch runs checked 213 free Stokes rows and 756 DG coefficients. All 24 native CSV shards matched the corresponding pinned outputs bytewise. The maximum free-row error was 8.29e−16 Pa m (2e−11 allowed), mixed tangent error 3.47e−17 Pa m, centered-difference error 1.39e−13 Pa m and endpoint coefficient error 7.58e−12 Pa (2e−10 allowed). Substituting the endpoint in momentum first fails free x-row 16 at (0.0625, 0.0625) m by +6.52006e−4 Pa m. Storing stage stress first fails cell `0_2:00`, xx coefficient 0, by +0.1 Pa. [Patch equations and tolerances](../../../../benchmarks/fixed_fault/midpoint_patch/README.md)

A 6 Pa tensile traction pulse queried at 18.75 ms caused a genuine mature Newton failure on the 12.5–25 ms interval. ASPECT cut once. Only 0, 12.5, 18.75 and 25 ms produced accepted output. The clean split and retry agreed exactly through 18.75 ms, with maximum absolute difference 2.22e−16 over all snapshot columns at 25 ms. Both trajectories separately matched their pinned snapshots exactly. The prescribed-node continuation independently checks stress, rates, age, slip and work across a checkpoint. Growing retry and checkpoint matched all accepted times through 15 ms, including cohesive history and signed work. [Pulse reproducer](mature_cutback.py) · [Mature lifecycle](mature-coupling.md) · [Growing lifecycle](growing.md)

## Clock precision and limits

At a 1 ms start, the first changing interior velocity constraint was at x = 0.75 m for the stage and 1.25 m for the endpoint. The corresponding pressures were 103.5 and 106 Pa. At the second midpoint the two timestamp arithmetic orders differ by 1.735e−18 s. The earliest changed FE value in that replay was x-velocity on cell `0_0:`, local row 0, differing by 1.30e−18 m/s. Peak native stress change was 3.34e−13 Pa. A repeated growing step also changed a single clock by 1.735e−18 s. All original tolerances passed. [Nonzero and repeated clocks](nonzero-time.md) · [First repeated-step row](growing.md)

The mature late-start patch sets $t_0=2^{26}$ s and requests $\Delta t=0.1$ s. Subtracting the rounded endpoint and parent would give 0.09999999403953552 s. The true midpoint selects the 0.1375 m/s wall and interior constraint. The endpoint selects 0.15 m/s and releases that interior row. On both executables all 214 free rows and 756 DG coefficients passed at the requested duration. The largest endpoint stress error was 5.20e−14 Pa. [Late-start input](../../../../benchmarks/fixed_fault/midpoint_patch/late_start.prm)

The strict two-cell mixed-wall startup still exhausts its line search after 42 accepted corrections. The baseline took 596 Stokes assemblies. The new path takes 597 because it reinstalls the retained fields, rates and load after all 25 trial fractions fail. Neither run publishes an endpoint. The earlier Increment 1 versus combined-Newton seed discrepancy also persists on the two-rank direct run at 10 ms, first at native zz stress, cell `0_0:`, quadrature point 29. The historical difference is 2.6349e−6 Pa against 1.1028e−6 Pa allowed. These limitations retain their original tolerances. [Mature rejected rates and reproducer](mature-coupling.md) · [Growing comparison and reproducer](growing.md)

## Replay

Run at the ASPECT checkout root. The pinned binary and the SDK’s plugins were saved before changing production sources. For a clean build of the fixture plugins, use the CMake commands in [the midpoint qualification](../mature-midpoint/qualify.sh). Set `w` to a fresh destination and use an MPI launcher that accepts `-np`. The specialized growing and mature replay commands are in their evidence records.

```sh
sdk=$PWD/build-maxwell-curve
exe=$sdk/release/aspect-release
base=$PWD/build-shared-fault-newton/baseline/aspect-release
check=refactoring/phase-field-fault/results/shared-fault-newton
patch=benchmarks/fixed_fault/midpoint_patch
plugin=$sdk/patch/libmature_midpoint_patch.release.so
mpi=$PWD/build-midpoint-source-review/mpi-failure-local
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
w=$PWD/build-shared-fault-newton/replay
mkdir -p "$w"
cmake --build "$sdk/release" --target aspect.exe.release -j2
(cd "$sdk/release/unit_tests" && "$exe" --test)
python3 -B "$patch/check.py" "$exe" "$plugin" "$w/patch" --mpiexec "$mpi"
python3 -B "$check/mature_cutback.py" "$base" "$sdk/retry/libfixed_fault.release.so" "$w/pulse-baseline"
python3 -B "$check/mature_cutback.py" "$exe" "$sdk/retry/libfixed_fault.release.so" "$w/pulse" --baseline "$w/pulse-baseline"
mkdir "$w/late"
cp "$patch/late_start.prm" "$w/late/input.prm"
echo "set Output directory = $w/late/output" >> "$w/late/input.prm"
echo "set Additional shared libraries = $plugin" >> "$w/late/input.prm"
"$exe" "$w/late/input.prm"
PYTHONPATH="$patch" python3 -B -c 'from pathlib import Path; from check import verify; import sys; verify(Path(sys.argv[1]), 1, True)' "$w/late/output"
ctest --test-dir "$sdk/retry" -j1 --output-on-failure -R '^(fixed_fault|dg_stress_spin_order|dg_stress_transport|boundary_traction_function_cartesian_free_surface|traction_ascii_data|traction_multiple_model)$'
```

All 3,459 assertions in 83 unit tests and all six scoped CTests passed. A focused unit case reaches the smallest allowed fraction and exactly equals the Armijo threshold. It accepts under the mature rule and exhausts the search under the growing rule.
