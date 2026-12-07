# Increment 1 — linear correction with prescribed increments

On the nine-strip specimen, supplying a provisional set gives the independently manufactured correction to within 4.703e−13 across the tested matrices, backends and MPI layouts. The ordinary one-at-a-time policy still binds and releases the same rows on the same passes. Two strict field comparisons between independently started backends exceed their existing tolerances on the baseline. The discrepancies and commands appear below.

## Baseline and scope

The starting tree was branch `pf-rsf`, HEAD `af265c0e2e3bfe95a8864aa769673c891f09566c`. The latest production change was `9bb3e9f2d`. The index was empty. Only the revised root instructions differed in tracked files. The incoming assignment, research inputs, plugins, archives and scripts are listed and hashed in the manifest. An uncompressed tar preserves all incoming untracked files. The ordinary Release executable was copied before editing. The baseline benchmark plugin was rebuilt from an isolated copy of the unchanged source. Each oracle loads its own version. The baseline and candidate share unchanged system libraries and Release objects outside the single affected unity unit. The cached CMake version banner says `f9ee50d84` in both executables. Use the actual bytes and source manifest for identification.

| Artifact (SHA-256) | Baseline | Candidate |
| --- | --- | --- |
| Release executable | `12293ce20706515afc3ca6a41ffcbe4aaf480d5380d7ee8eb6534c810823031d` | `8b329b129a0eef3f16da842f4ce8a2d19cab7979a78382032c3da13a0dd953f7` |
| Growing correction plugin | `bcdfbe3c581259d51db632e4412575ade904224e63bc42a367903bfc8a9c836b` | `79429f2617cb053284c712d3b20979898caee82acad6e34810772b673f714fc3` |

ASPECT 3.1.0, GCC 12.4.0, deal.II 9.6.2 with 32-bit indices and AVX, Trilinos 14.2.0, p4est 2.8.7 and Open MPI 5.0.6. The Release command includes `-O3 -DNDEBUG` with effective options `-fopenmp-simd -march=native -O2 -funroll-loops -funroll-all-loops -fstrict-aliasing`. FP exceptions are disabled. The full compile, link and library identities are retained locally. The small ordinary comparisons used two ranks, the supplied-set oracle used one and two, and the pressure-datum remesh used one. Numerical thread counts were one per rank. All runs used private outputs on this workstation.

As a separate provenance check, the affected unity unit was rebuilt from the pinned Git source with the cached Release compiler command, then relinked. This second baseline executable has SHA-256 `035be978047c6caca31127c314a28f7ece81891e9bd5655add7730f927f34db2`. Its generated machine code differs in template emission and also in the nonlinear driver and hint selector. The exact reason for the binary difference remains unresolved. Both baseline binaries reproduced all eight manufactured lines, the per-solve counts and true residuals, 247 CSVs across the ordinary, predictor and recovery controls, and all four BP3 profiles. These comparisons verify the running pre-edit solver and the checked-in implementation at the measured clocks. The two baselines remain available independently.

```text
build-linear-increment-1/verified-source/results.json
build-linear-increment-1/verify-source-results.py
```

## Where to review the change

The growing-fault scheme in `solver_schemes.cc` calls `advance_midpoint`, which constructs the attempt in `solve_midpoint`. At a frozen parent, stage, plane map and matrix, a caller supplies a read-only map from independent global row identities owned on this rank to increments. For the constrained set C and free complement F, both backends return

```text
d_C = c
J_FF d_F = -r_F - J_FC c
g = r + J d
```

The Q2 displacement increment is in metres, the Q1 pressure increment in p/G, and the DG Bernstein phase increment is dimensionless. The phase stage runs between the accepted coefficient and half of one plus that coefficient. The two bound increments are the corresponding bound minus the current iterate. The condensed bulk action is A − BC because the strip equation has identity border and zero residual. Either sign of the physical bound-row reaction is returned for a provisional set. Coincident phase bounds stay fixed in the obstacle solve. Hanging slots reconstruct from independent masters on return.

Start with the declaration of `MidpointSystem::solve_prescribed_rows`, then the direct implementation of the same method. `DirectMidpointCorrection::solve_prescribed_rows` eliminates the lift from the entire bordered free RHS. `CondensedMidpointOperator::CorrectionSolver::solve_prescribed_rows` applies the complete distributed condensed operator to the lift. `MidpointSystem::solve_linearized_obstacle` and `solve_distributed_obstacle` own the feasible update, deterministic blocker/release tests and stopping condition. Continuity restoration calls the prescribed operation with wall/gauge increments and zero phase increments. No material, friction, global timestep, published state or nonlinear update was changed.

```text
include/aspect/simulator/solver/midpoint_system.h
source/simulator/solver/midpoint_fault.cc
include/aspect/simulator/solver/midpoint_krylov.h
source/simulator/solver/midpoint_krylov.cc
benchmarks/growing_fault/midpoint_correction.cc
benchmarks/growing_fault/check_midpoint_correction.py
```

After converging the coupled residual and prospective plane map, the simulator returns candidate FE fields and the material stages the native history. The time-stepping manager's accept decision promotes the first-correction hint and signals the material to publish. A mesh setup clears the hint. A same-duration cold retry rebuilds from the same physical parent. A replacement bound policy could supply a different row map to either backend at the same linearization. The test does exactly this without a new parameter.

## Independent checks

Maxima below include both matrices, direct and distributed solves and both rank counts. The correction and residual infinity norms take componentwise maxima in existing scaled stage coordinates. The divided phase reaction is dimensionless. The physical tangent alone is checked by a centered difference. Both operators are checked by scalar multiplication of the explicit border.

| Quantity | Existing or prescribed gate | Measured |
| --- | ---: | ---: |
| Full obstacle correction error | <1e−8 | 6.09e−15 |
| Full obstacle free gradient | <1e−10 | 5.19e−17 |
| Final infeasibility | <1e−12 | 0 |
| Upper reaction/mass, released lower gap | −0.05 ±1e−8, gap >0.005 | −0.05, 0.02035898385 |
| Prescribed increment error | <1e−12 | 0 |
| Prescribed-set correction error | <1e−8 | 4.703e−13 |
| Free residual, signed reaction error | each <1e−10 | 2.18e−15, 2.14e−14 |
| Physical tangent centered relative error | <2e−5 | 6.62e−11 |
| Condensed action vs explicit border | <1e−10 | 1.39e−17 |

The fixture includes a moving wall, nonzero interior-to-upper and interior-to-lower lifts, a free phase crossing by 0.02, a wrong-sign upper reaction, all phase coefficients prescribed, and an exact zero lifted load. The provisional mask is unchanged. On two ranks the perturbed phase on one owner gives a mechanical response of 6.02e−10 on receiving displacement row 185. Strip 5 contributes 3.60e−10. The independent remote difference error is 1.38e−16. For the full policy the physical tangent releases lower row 351, binds upper 352 and accepts. The positive search matrix binds 352, releases 351 and accepts. Both traces match all intermediate lower/upper/free identities on both layouts.

The continuity probe reduced the independent Q1 residual including the gauge from 1.18006e−5 m² to at most 1.143e−18 m² (input unsigned assembly scale 3.93147e−5 m²). Phase, prescribed wall and gauge remained exact. The separate affine solenoidal predictor was bitwise unchanged on the distributed bypass. The one-rank datum remesh published 100 Pa and 0.01125 m/s maximum wall speed at 5, 10 and 15 ms, from an initial pressure of 200 Pa.

**Private negative control.** Replacing the returned reaction by the identity-row residual fails at global phase row 352 on the physical provisional set. Its increment is correctly 0.19689110867544646. The explicit row gives r = −0.0013380602527083092 and Jd = +0.0018241713638194169. Their sum is +0.00048611111111111115, while the replaced row returns zero. The shipped source returns the signed physical reaction. To reproduce the private failure using the retained Release build:

```sh
python3 -B build-linear-increment-1/negative.py
```

## Strict cross-backend comparisons

The direct and Krylov seed trajectories pass the usual comparator. On the loaded remesh the first failing output is **before refinement**, at 5 ms, section 14. The angle is −0.49047549772989707 rad direct and −0.49047534117701597 rad distributed, a +1.565528811e−7 rad difference against 1.490475498e−7 rad allowed. Independent starts retain these formed angles. The same first failure was recorded in the earlier refined-operator report, whose common-parent and angle-substitution experiments localized subsequent stress differences to the first angular selections.

On the 7.5 µs granite startup the first failing output is cell `0_1:0`, stress_xx (component 4), local coefficient 1. The direct value is 0.0010310034260074641 Pa and Krylov gives 0.0010309566219657046 Pa. The absolute difference is 4.6804e−8 Pa against 1.0410e−10 Pa allowed by this coefficient's absolute-plus-relative gate. Independent weighted Q2 fits to the native stresses reproduce each solver's coefficient within 2.52e−17 Pa. The native stress comparison passes its separate tolerance. The discrepancy is present in the separately solved native fields before export. These two cross-backend gates remain open. No tolerance or reference was changed.

```sh
w=$PWD/build-linear-increment-1
b=benchmarks/growing_fault/check_midpoint_solvers.py
for v in baseline candidate; do
  for c in remesh granite; do
    OPENBLAS_NUM_THREADS=1 python3 "$b" compare "$w/$v/$c-direct/output" "$w/$v/$c-distributed/output"
  done
done
OPENBLAS_NUM_THREADS=1 python3 -B "$w/granite-row.py"
```

## Accepted history, cost and failure controls

The same-backend comparisons passed all gates. All 146 CSVs matched byte for byte, including both seeds (26 per backend), both remesh runs (26 each), both granite startups (12 each) and the pressure-datum control (18). They cover section rate and slip, formed plane and age, native point stress and cohesive history, DG coefficients, signed work, mechanical residual and phase KKT residual at common clocks. The independent remesh checks migrated 12 cells, from 32 to 77 cells, retaining all 18 material IDs. The largest phase-transfer defect was 7.91e−16. The fracture penalty change was 1.73044305400820 J/m versus 1.73044305400822 J/m by independent face quadrature.

| Fresh paired inputs | Accepted intervals | Obstacle passes, both builds | UMFPACK factorizations | FGMRES iterations | Candidate FGMRES polishes |
| --- | --- | ---: | ---: | ---: | ---: |
| Seed | 3 × 5 ms | 177 | 180 | 9,695 | 0 |
| Loaded remesh | 3 × 5 ms | 399 | 402 | 30,140 | 0 |
| Granite startup | 1 × 7.5 µs | 28 | 29 | 3,629 | 2 |
| Granite warm-release | 2568–2570, endpoint 100.113713941 ms | 8 | — | 6,825 | 3 |

In the paired direct startup repeat on Linux CPUs 1 and 3 (separate physical cores), baseline setup and solve took 1.556 and 32.213 s. The candidate took 1.549 and 31.361 s. The physical interval took 34.741 and 33.874 s respectively. Peak rank RSS was 643,116 and 660,448 KiB. The ordinary default-placement pair took 35.81 vs 35.92 s. All four runs produced the same 12 physical CSVs. The maximum returned condensed free-row residual was 1.356e−13 on both builds. The largest intermediate direct bordered residual, 6.009e−10, uses the separate border-force scale.

The per-step cost table records both executables at all 14 backend/clock pairs. Their nonlinear correction counts, factorization or iteration counts, obstacle pass counts, reported residuals, and accepted work agree. The totals include continuity where it actually solved. The separate pass column counts physical obstacle passes. Baseline logs do not count residual polishes separately. UMFPACK gathers and builds the bordered graph once per linearization. It reuses the sparse matrix and work vectors and factors once per supplied set. The external direct entry gathers its caller's prescribed map once, including for continuity. Its optional full reaction broadcasts one additional bulk vector only when requested. The distributed policy keeps the bulk matrix, velocity ILU, free-phase graph and vector workspace across passes, including the distributed scratch vector owned by the Schur preconditioner. Changing the mask updates the restricted phase preconditioner. A blocking pass skips the extra physical action formerly skipped by that path. The fixed-set entry computes the unmasked physical residual including the strip contribution before returning. The prescribed and full-obstacle paths share the same solve kernel within each backend.

The warm-release pair used the 738-cell, 48-strip native restart, with 13,800 bordered unknowns. The first stage predicted 126 free coefficients from the phase metric. Each of the next two stages used the previous accepted hint. All 21 physical CSVs matched byte for byte, and the original budgets passed. Largest true relative residual 1.60e−13 (limit 8e−13), mechanical residual 1.414e−18 and projected phase residual 3.675e−13. Neither run retried. On Linux CPUs 8 and 10 (separate physical cores), one thread per rank, baseline vs candidate wall time was 17.740 vs 19.161 s, setup 0.657 vs 0.613 s and solve 11.252 vs 11.112 s. Peak RSS by rank in KiB was (387996, 383772) vs (388864, 383940). These are short workstation measurements on the same two physical cores.

In an additional ten-step oblique seed comparison (5 ms steps, adaptive hint selection), the two baseline executables agreed byte for byte. Comparing the candidate to either baseline passes the shipped tolerances at all ten clocks. All ten hint choices and scores match, including the cold and two-step choices, as do the 32 iteration/pass reports. Across 65 physical CSVs, 42 differ in bytes. The first difference is at step 4. The second nonlinear correction at 20 ms took two passes and 128 iterations in both builds. Its printed free phase residual was 7.45749e−18 baseline vs 7.37022e−18 candidate. At the first native point (cell `0_0:`, q = 0), xx stress changed from −72.950160665196393 to −72.950160665196407 Pa. Across ten clocks the largest difference in section rate was 5.73e−17 m/s and all angles matched. In the private final trace, 1,260 vector records agreed before the warm-start update on the second pass. The same initial guess and Arnoldi direction were combined with a residual norm of 0.48602220648181876 in the baseline and 0.48602220648181871 in the candidate. These two norms reproduce all 639 updated entries in their respective builds. The first different normalized displacement was at global row 10 on rank 0. The traced final run reproduced all six uninstrumented step-4 output CSVs byte for byte. A preliminary end-time-only control took an additional 6.94e−18 s step at 50 ms. Using the documented end-step criterion gave ten complete intervals in the matched runs.

```sh
OPENBLAS_NUM_THREADS=1 python3 build-linear-increment-1/compare-adaptive.py
```

```text
build-linear-increment-1/adaptive-arithmetic.md
```

The prediction control selected 62 free coefficients on startup and reused the accepted hint. The deliberately exhausted nonlinear solve retried cold at the same duration and then exited 1 in both builds. The two-rank reject/retry and checkpoint suite reproduced all three clean endpoints through 15 ms after two completed-and-rejected attempts. Enabling hint reuse in a second clean/retry pair gave the same result. The three attempts at step 2 all selected the previous accepted step. The existing single-owner gravity failure reported one of two ranks and exited collectively in both builds. Both Release unit suites passed 3,416 assertions in 80 tests.

A private two-rank diagnostic raised one exception on rank 0 just after the actual UMFPACK backsolve and one on rank 1 just after the local phase ILU application. In each job both ranks caught the propagated error, compared the serialized native parent, frozen matrix, fields, load and row map against their originals, and repeated the same provisional solve. Free residuals were 5.55e−17 direct and 2.18e−15 distributed. Both jobs completed the ordinary step afterward.

The balanced 60° BP3 two-rank crop accepted 1,600, 3,200 and 4,800 s. All four station profiles (including initialization), mesh diagnostics and startup cuts were byte-identical. An initial baseline launch loaded an older compiled BP3 plugin and failed its 3.90625 m band check. Building the same BP3 plugin source against the matching Release SDK restored the crop. The originally archived datum deck also predates the required three transported stress fields. Its failure is retained alongside the successful datum on the current hanging-mesh input.

## Application and parent inventory

The 2521 production input uses a private stage/affine-predictor overlay on the stock solver, four ranks, 2,322 cells and 42,907 bordered rows. The slow trajectory's accepted parent was step 2520 at 0.10008554246711003 s, and its duration was 3.9854353931503336e−7 s. The saved step-2519 generation and compact step-2520 fields survive. The archive selected the set from **two** accepted steps earlier, used 63 and 32 passes and 60,900 and 44,100 FGMRES iterations. Starting from 2519 and replaying 2520 recovers only one in-memory hint. The earlier pending-2512 generation and original slip-0.5, log-age-0.2 input are identified in the parent inventory. Step 2521's figures are archived. The fresh warm comparison above uses the smaller three-step restart.

The compact advancing horizontal taper remains reproducible for the next increment. Its recorded two-rank preventive run moved the supported tip to 1.2666666667 m and advanced through 5 ms. The curved mature box preserves the segment geometry, stress and restart checks. A qualified regional gravity-loaded transect with regional materials, temperature, pressure/stress reference and station validation remains outstanding.

```text
benchmarks/bp3_qd_thrust/stampede3/crop.prm
benchmarks/granite_fault_growth/granite_krylov_startup.prm
benchmarks/granite_fault_growth/amr/compact.prm
benchmarks/granite_fault_growth/amr/run_advancing.py
benchmarks/fixed_fault/curved_mature/curved_mature.prm
refactoring/phase-field-fault/example2/amr/advancing.md
build-linear-increment-1/granite-parent.md
```

## Reproduction

Run from the worktree root. The copied executable, matching plugins, resolved input, stdout, per-rank native fields, timing and previous failures are retained in the local verification directory. `commands-all.json` contains the actual comparison argv and exit codes. The original two-rank sandbox launch failed at the MPI socket setup. The reported runs used the local MPI launcher with socket access. For fresh comparison outputs against the preserved pair:

```sh
w=$PWD/build-linear-increment-1
export ASPECT_INCREMENT_RUN_ROOT="$(mktemp -d "$w/replay.XXXXXX")"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
for v in baseline candidate; do
  python3 "$w/run-controls.py" "$v" oracle ordinary extra datum bp3 granite-direct
done
python3 benchmarks/growing_fault/check_midpoint_solvers.py compare \
  "$ASPECT_INCREMENT_RUN_ROOT/baseline/seed-distributed/output" \
  "$ASPECT_INCREMENT_RUN_ROOT/candidate/seed-distributed/output"
```

The single changed Release unity unit and standalone benchmark plugin were built with:

```sh
w=$PWD/build-linear-increment-1
python3 "$w/build-solver.py" candidate
cmake -S benchmarks/growing_fault -B "$w/candidate/plugin" \
  -DAspect_DIR="$PWD/build-6b/release" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build "$w/candidate/plugin" -j1
```

For the recorded run, regenerate measurements and the figure with:

```sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/aspect-lincorr-plot python3 -B build-linear-increment-1/measure.py all
```

```sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/aspect-lincorr-plot python3 -B refactoring/phase-field-fault/results/linear-solve-1/plot_seed.py
# To regenerate its compact input table from the original runs as well, add --runs build-linear-increment-1.
```

**Figure.** Signed stage slip rate (m/s) against section arclength (m) for the nine-strip seed at the accepted 5, 10 and 15 ms clocks. Baseline lines and candidate markers coincide in each backend panel.

```text
refactoring/phase-field-fault/results/linear-solve-1/seed-rates.png
refactoring/phase-field-fault/results/linear-solve-1/seed-rates.csv
refactoring/phase-field-fault/results/linear-solve-1/plot_seed.py
build-linear-increment-1/comparisons/commands-all.json
refactoring/phase-field-fault/results/linear-solve-1/cost-all.csv
build-linear-increment-1/comparisons/accepted-csv-equality.json
build-linear-increment-1/comparisons/warm-granite-pinned.json
build-linear-increment-1/manifest/increment-1.patch
build-linear-increment-1/manifest/candidate-source.sha256
build-linear-increment-1/manifest/incoming.status
build-linear-increment-1/manifest/unstaged.patch
build-linear-increment-1/manifest/incoming-untracked.tar
build-linear-increment-1/manifest/build-and-fixture.sha256
build-linear-increment-1/manifest/libraries.sha256
build-linear-increment-1/manifest/compile_commands.json
build-linear-increment-1/policy-comparison.txt
build-linear-increment-1/negative.py
build-linear-increment-1/negative/log
build-linear-increment-1/recovery.py
```

Additional local records and executable diagnostics:

```text
build-linear-increment-1/comparisons/pinned-direct-granite.json
build-linear-increment-1/collective-final/result.md
build-linear-increment-1/candidate/oracle-check.log
build-linear-increment-1/baseline/unit.log
build-linear-increment-1/candidate/unit.log
build-linear-increment-1/rebuild-baseline.py
build-linear-increment-1/rebuild-baseline.log
build-linear-increment-1/baseline-rebuilt/kernel-comparison.txt
```
