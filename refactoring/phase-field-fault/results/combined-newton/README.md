# Combined active-set Newton for the growing fault

**Review decision.** Keep the combined policy in review. The one-system-per-direction implementation passes the independent equations and cuts the number of solves on the advancing compact taper. The quiet seed, loaded remesh, granite startup and warm restart each have accepted fields outside an unchanged comparison budget. The first warm step also exceeds the signed phase-work comparison budget. The shared growing/mature Maxwell update belongs to the next separately verified increment.

## Reference and equations

The reference is the Increment 1 growing solver on branch `pf-rsf`. The working tree started at `40c16a0bcf5369a39bad9049d536b5a9e39dda37` with a clean index and 42 untracked assignment and research files. The verification directory preserves their names and contents, the reference Release executable (SHA-256 `8b329b129a0eef3f16da842f4ce8a2d19cab7979a78382032c3da13a0dd953f7`), matching benchmark plugin, compiler command and library identities. Measurements use two local ranks and one numerical thread per rank unless indicated. Each comparison starts in a separate output directory.

The final ASPECT executable SHA-256 is `9de51933f846df27308c842af52cb0e1814a24cc7579f7631a1af98a46f0a163`. The Increment 1 and final oracle plugin hashes are `79429f2617cb053284c712d3b20979898caee82acad6e34810772b673f714fc3` and `d382ca8ec11c7cc5410654e74a607b0d9f92fa42c060dc12e57522b53d634761`. The ASPECT 3.1.0 Release executable uses GCC 12.4.0, deal.II 9.6.2, Trilinos 14.2 and Open MPI 5.0.6. The two primary ranks were pinned to CPUs 1 and 3, and the compact/warm ranks to CPUs 8 and 10, with one numerical thread per rank. The compiler command, binary hashes and loaded libraries identify the build. The inherited CMake banner predates the preserved source revision.

The mechanical, strip and phase assembly uses a single accepted parent and a fixed prospective plane map. The variables are Q2 displacement increment in metres, Q1 pressure divided by shear modulus, and independent DG Bernstein phase coefficients at the midpoint. For each coefficient the physical phase row divided by its positive Bernstein test mass is dimensionless. With stage bounds equal to the accepted coefficient and half of one plus that coefficient, the dimensionless projected residual is

$$
s_i=q_i-g_i/m_i,\qquad P_i=q_i-\operatorname{clamp}(s_i,l_i,u_i).
$$

The lower and upper branches impose the respective bound minus the current coefficient. Free phase rows use the physical derivative. A lower-bound reaction is nonnegative and an upper-bound reaction is nonpositive. One rank owns each independent row. The rank-zero bordered solve and the distributed condensed solve receive the same classification. Each solve includes the wall, pressure datum and phase lift in the free mechanical, phase and strip equations. Continuity restoration remains a separate mechanical projection.

A feasible line-search trial is evaluated at the full physical stress and strip response. The line search scales the mechanical norm by the positive configured tolerance and the maximum projected phase residual by $10^{-7}$. At zero mechanical tolerance it uses machine epsilon solely to rank trials. Publication compares the finite physical norms directly to the configured tolerances. Convergence requires both blocks, the actual section-rate certificate, signed virtual work, feasible endpoint fields and a stable prospective plane map. Constitutive evaluation retains the accepted parent throughout the attempt. The simulator publishes fields and promotes numerical hints on physical acceptance. The decision to share implicit-midpoint Maxwell stress with the mature path is recorded for the subsequent stress increment.

## Call path and ownership

The ordinary two-dimensional Newton Stokes scheme calls `GrowingFault::advance_midpoint` for the midpoint phase field. It constructs the attempt in `solve_midpoint`. The material owns accepted native cell and section history. `MidpointSystem::assemble_stage` reads that immutable parent, evaluates the local constitutive response and assembles the unmodified physical FE equations on the current prospective planes. The projected row classifier supplies locally owned prescribed increments to the existing direct bordered or distributed condensed linear solver. The solver and publication interfaces below are the smallest starting point for review.

```text
include/aspect/simulator/solver/midpoint_system.h
source/simulator/solver/midpoint_fault.cc
source/simulator/solver/midpoint_krylov.cc
source/simulator/solver_schemes.cc
source/simulator/core.cc
```

A proposed direction gets one coupled linear solve. After a heavily damped or unsuccessful physical step, a bounded projected-gradient solve of the positive fracture-plus-mass phase model supplies another feasible direction. Its phase increment is lifted through the coupled mechanics/strip equations. At most 512 phase sweeps are available, with neighbor ghost exchange. This work is included in wall time. Each line search allows 12 halvings. Nonconverged accepted trials must decrease the scaled physical maximum by at least the Armijo fraction for that step. A repeated mask can advance under this same test. The optional initialization uses accepted free rows on this mesh or a phase prediction when its prescription differs from the cold system. A failed initialization triggers one same-duration cold attempt from the parent. Trials and prediction do not promote the accepted hint.

The correction budget counts accepted updates of the stage fields. On exhaustion, the driver freshly assembles the mechanical norm and projected phase maximum without forming another tangent. If both are finite and within tolerance, it reselects prospective planes. A changed map requires another residual evaluation at the same fields, even at the limit. Map rechecks have their own limit of 12. Only a stable map can reach the final physical assembly, strip-rate and signed-work checks, Bernstein feasibility check and publication. The simulator promotes the hint and signals publication after its time-stepping manager accepts. The mature solver, material stress/age equations and core timestep acceptance sequence retain their existing behavior.

The rank-owned phase model stores one working vector with ghosts and two arrays of local phase values. During globalization a trial can coexist with the current stage and best accepted candidate. The existing direct bordered matrix is imported for factorization on rank zero. The distributed path keeps the masked operator, structural constraints and low-rank strip response distributed. Per-rank peak RSS, factorization and Krylov counts appear in the cost data.

## Independent equations

The oracle uses a manufactured stage and constant load with known signed reactions. It assembles the explicit strip border independently of the masked solver and reevaluates the physical nonlinear residual after each update. On both backends and one and two ranks, phase rows 351, 360 and 495 had to leave the lower set simultaneously. They left on the first reclassification. Row 352 remained lower with reaction/mass +0.08 and 353 upper with −0.06. Each run converged in three prescribed solves. The first projected maximum was 0.0237330 and the next was 0.00378728. The worst final stage error was 1.563e−13, physical mechanical norm 1.548e−19, projected phase maximum 2.079e−13 and normalized reaction error 8.408e−13. The full simulator exercises globalization, plane rechecks and publication separately.

All 24 Increment 1 fixed-row checks passed, including signed reactions, both search matrices, nonzero lifts, all phase rows prescribed and a zero lifted load. Maximum correction error was 4.703e−13, free residual 2.176e−15 and signed-reaction error 2.135e−14. Prescribed increments were exact. The oracle also checked eight matrix actions across backend/layout combinations. No disagreement with the independent prescribed equations was observed.

## Last permitted correction

These ordinary one-rank direct runs use the two-metre seed box, a nonuniform initial shear stress of $100xy$ Pa and an unchanged physical parent during each attempt. Changing the flat initial phase from $10^{-7}$ to $10^{-4}$ makes a second coupled correction necessary at 5 ms. The tolerances are $10^{-9}$ for mechanics and $10^{-7}$ for projected phase unless shown otherwise.

| Case | Allowed updates | Physical mechanical norm after the last update | Projected phase maximum | Result |
|---|---:|---:|---:|---|
| Smaller initial phase, 5 ms | 1 | 1.686128278e−12 | 0 | Published after one correction |
| Larger initial phase, 5 ms | 1 | 9.62799e−9 | 0 | Normal nonlinear failure, zero endpoint files |
| Same larger phase and clock | 2 | 6.340837258e−16 | 0 | Published after the second correction |
| Larger phase with timestep recovery | 1 per attempt | 5 ms 9.628e−9, 2.5 ms 4.954e−9, 1.25 ms 3.563e−10 | 0 | Two cuts, 1.25 ms accepted, matched a clean first step from the same parent |

In a separate one-correction oblique case, apparent equilibrium at 3.16862e−11 caused sections 7 and 8 to turn to −0.42456115981501441 and −0.43708427770313063 radians. Reassembling at the same fields on those planes gave 1.6015439156214284e−10. At tolerance $10^{-9}$ the simulator published the returned state. At $10^{-10}$ it rejected through normal nonlinear failure and published no endpoint. This comparison detects both a missed terminal check and acceptance on stale planes. The pinned Increment 1 executable rejected both specimens at their exact required budgets (one and two corrections). With budget eight it published the same 5 ms endpoints after one and two corrections, with mechanical norms 1.686128272e−12 and 6.340780116e−16. The earlier combined loop also rejected the one-correction equilibrium case. An eighth ordinary run used a fully unloaded specimen and exactly zero nonlinear tolerance, a supported input. The old normalized merit evaluated zero divided by zero. The final executable tests finite physical residuals directly, accepts exact zero mechanical and phase residuals at 5 ms, and records zero corrections, solves and backtracks.

```sh
python3 -B benchmarks/growing_fault/check_midpoint_iteration_limit.py \
    build-combined-newton/final-release/aspect-release /tmp/aspect-increment2-limit-replay
```

## Accepted histories and accuracy

The seed was run through 5, 10 and 15 ms, the loaded remesh through the same clocks, and fresh granite through 7.5 µs. Like-backend comparisons used independent fresh output directories. Seed first exceeds the native zz stress budget at 10 ms on both backends. The full row values, allowed errors, common-parent continuations and timestep sensitivity are recorded alongside the cost data.

```text
refactoring/phase-field-fault/results/combined-newton/primary-sensitivity.md
refactoring/phase-field-fault/results/combined-newton/primary-sensitivity.csv
refactoring/phase-field-fault/results/combined-newton/primary-cost.csv
refactoring/phase-field-fault/results/combined-newton/hard-first-rows.csv
refactoring/phase-field-fault/results/combined-newton/hard-intervals.csv
refactoring/phase-field-fault/results/combined-newton/hard-refinement.csv
```

After restoring the same 5 ms Increment 1 direct checkpoint on the loaded mesh, each algorithm passed its direct/Krylov comparison at 10 and 15 ms. At 10 ms like-backend DG xx stress still differed by 5.24e−8 Pa on cell `0_1:2`, coefficient 8, against 1.45e−9 Pa allowed. Halving the first timestep improved one remesh angle comparison and worsened a DG stress comparison. At one quarter of the timestep both executables rejected the first interval on the native signed-rate certificate. The reconstructed increments reversed the sign of a nonzero root near $10^{-20}$ m/s. On the final combined run strip 4 gave −1.98307e−20 m/s from the native increments against a +2.5878e−20 m/s root. The independent inventory check rejected before publication. Replay that specific failure with a fresh output directory using the following workstation command.

```sh
sed -E 's@^set Output directory = .*$@set Output directory = /tmp/combined-remesh-quarter-replay@' \
  build-combined-newton-final/refinement/candidate-remesh-distributed-4/case.prm > /tmp/combined-remesh-quarter.prm
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 \
  build-combined-newton-final/mpi-local -np 2 build-combined-newton/final-release/aspect-release \
  /tmp/combined-remesh-quarter.prm
```


On the 48-strip warm granite restart, the first out-of-budget native xx stress was at cell `10_2:00`, quadrature point 24, at 0.10011318999851794 s (step 2568). Increment 1 returned 10282.645196876781 Pa and combined Newton returned 10282.642652037022 Pa. The change of −0.00254484 Pa exceeds the 0.00102926 Pa allowance. Phase at that point was 0.9340292025636603 on both runs, on the same formed plane. The projected phase maxima were 3.675e−13 and 6.607e−8. Signed phase work changed from +2.744e−18 to −1.872e−11 J/m against a 1e−11 J/m allowance. Both runs passed the native signed shear-work certificate. The first accepted parent and step were identical inputs to all three warm timestep configurations. Splitting the next interval changed native xx stress by about 8.77 Pa and then 2.20 Pa in each policy. The strict discrepancy persists on the shared first step. The four-rank step 2521 used a private overlay and two-step hint history and remains archived.

For the compact taper, the fresh uniform 128-cell run and restart from the saved 92-cell time-zero parent matched in physical fields after one genuine pre-publication repeat onto 128 cells. Both policies and both backends completed the two 2.5 ms intervals. In the historical preventive fresh 8-by-4 initialization the transverse Q2 interpolant through samples $[0,0,4/9]$ reaches −1/18. The preserved baseline rejected that starting field on initial remeshing. The measured uniform and checkpoint-repeat routes exercise the advancing AMR reference. At 5 ms the strict direct gate first fails on the DG yy coefficient in cell `2_1:2`, local 2, by +2.645e−10 Pa against 3.036e−11 Pa. At quarter timestep a native xx value on the first step already differs by −3.471e−6 Pa against 1.017e−6 Pa allowed. Formation counts, connected contours and supported tip agree between the policies at each timestep tested. The station-9 rate at 5 ms changed from 0.000245 to 0.001325 to 0.002038 m/s as the timestep halved. Agreement of the tip positions does not establish temporal convergence of that rate.

**Figure.** The figure shows rightmost seed-connected 0.01 and 0.05 phase contours and the supported strip tip, in metres against endpoint time in milliseconds. Curves give Increment 1 and symbols give combined Newton. At 5 ms both policies give 12 formed sections, contour positions 1.44238 and 1.37402 m and supported tip 1.26667 m at the coarse timestep. The contour sampling diagonal is 2.76 mm. The lower panels show how halving the timestep advances the time of the second extension.

```text
refactoring/phase-field-fault/results/combined-newton/compact-front.png
refactoring/phase-field-fault/results/combined-newton/compact-front.csv
refactoring/phase-field-fault/results/combined-newton/compact_front.py
```

```sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/combined-newton-plot python3 -B \
  refactoring/phase-field-fault/results/combined-newton/compact_front.py \
  --run-root build-combined-newton-final --candidate final-hard
```

## Work per accepted interval

The CSVs record proposed directions, prescribed solves, positive and provisional directions, continuity solves, backtracks, changed plane maps, cold retries, timestep cuts, linear iterations or factorizations, setup/solve times, wall time and peak resident memory. The quiet, loaded, granite and advancing trajectories are recorded separately. A positive-model proposal counts once and can be a provisional direction. The measured Krylov and factorization totals include continuity and discarded attempts. The wall interval is from timestep entry to native acceptance output. Each timing is a single pinned workstation sample. A provisional set in Increment 1 initialized its inner obstacle solver. Its positive-direction count is reconstructed from its logged residuals and switching rule.

| Physical endpoints | Prescribed solves, Increment 1 | Prescribed solves, combined Newton | Comparison outcome |
|---|---|---|---|
| Quiet seed, 5 / 10 / 15 ms | 65 / 66 / 46 | 5 / 4 / 8 | Strict gate passes at 5 ms |
| Loaded remesh, 5 / 10 / 15 ms | 67 / 168 / 164 | 7 / 4 / 3 | First field or angle failure at 5 ms |
| Granite startup, 7.5 µs | 28 | 3 | Near-zero DG xx coefficient outside budget |
| Fresh advancing taper, 2.5 / 5 ms | 162 / 152 | 6 / 7 | Strict gate passes at 2.5 ms |
| Warm granite, steps 2568 / 2569 / 2570 | 2 / 4 / 2 | 3 / 4 / 4 | Native xx and phase work outside budget from step 2568 |

At the 5 ms seed endpoint the strict same-backend state comparison passed. Direct wall time fell from 0.772 to 0.419 s and distributed wall time from 0.729 to 0.271 s (3,645 to 459 FGMRES iterations including continuity). For the also-passing first 2.5 ms taper interval, direct wall time fell from 10.73 to 2.24 s and distributed wall time from 10.64 to 0.99 s. At the final returned direct correction the condensed free relative residuals for the three seed intervals were 9.80e−17, 8.93e−17 and 3.49e−15. On granite the last correction measured 5.79e−15. An intermediate proposed direction there measured 4.00e−11, while the worst condensed residual in an advancing taper direct solve was 4.88e−13. The direct wrapper reports these residuals. The distributed solver gates its condensed residual. Direct peak RSS on the granite startup was 639,960 KiB per rank under Increment 1 and 644,852 KiB on the combined run. Distributed peak RSS was 394,132 and 376,800 KiB respectively. The full short warm trajectory used 8,853 FGMRES iterations and 21.16 s including launch, versus 6,825 iterations and 18.24 s for Increment 1. Warm feedback changed 126, 28 and 29 initial phase rows on the three steps. The two nonlinear policies followed the same sampled geometry, but the other field and work gates prevent a general performance claim at matched accuracy. Compensation by tightening a nonlinear or loosening a comparison tolerance was outside this measurement.

## Unaffected controls and recovery

The BP3 crop published at 0, 1600, 3200 and 4800 s. All four profiles, the mesh and the startup cuts were byte-identical to the preserved release. A separate nine-strip control rejected a physical interval twice and reproduced the clean trajectory through 15 ms. An on-disk restart matched the accepted native fields, sections and balance at the resumed step. The phase predictor and same-duration cold-retry regression filters passed, and the unit suite passed 3,416 assertions across 80 test cases. Regional native signed shear increments independently reconstructed each section's rate and signed frictional work at the first endpoint of the six seed/remesh/granite backend runs for both executables.

## Failed globalization experiment

In the first physical Newton implementation the standard classified tangent and a positive phase matrix on the same classified rows could both stall on the quiet seed. At 5 ms the one-rank initial classification contained 223 lower, 59 upper and 6 free rows. On row 374, $q=l=-0.0158622856050$, $u=0.492068857197$, $g=-0.045712534493$ m² and $m=0.00694444444444$ m², so $P=-0.507931142803$. At the last iterate row 501 had $q=0.0466580655893$, $l=0.0102272727273$, $u=0.505113636364$ and $P=-0.458455570774$. The two-rank direct calculation failed after 18 prescribed solves. Its final condensed linear residual on the last solve was $1.12\times10^{-16}$. The independently verified fixed-row solution therefore did not resolve the stalled nonlinear search. This failed run is preserved with its inputs and physical rows.

## Reproduction

The following commands compare the preserved physical rows directly and leave the outputs available for inspection. A failing strict gate prints its first physical row and exits nonzero. For a fresh ordinary replay choose a new destination. The public benchmark driver writes the expanded input and rank-local outputs. The full local comparison driver requires new output directories. Each process records its actual command and exit status.

```sh
python3 -B benchmarks/growing_fault/check_midpoint_solvers.py compare \
  build-combined-newton/baseline/warm-krylov/output \
  build-combined-newton-final/final-hard/warm-krylov/output --from-step 2568
python3 -B benchmarks/growing_fault/check_midpoint_solvers.py compare \
  build-combined-newton/runs/baseline/seed-direct/output \
  build-combined-newton-final/runs/candidate/seed-direct/output
python3 -B benchmarks/growing_fault/check_midpoint_solvers.py run \
  build-combined-newton/final-release/aspect-release /tmp/combined-seed-direct-replay \
  --case seed --solver direct --steps 3 --ranks 2 --mpiexec "$PWD/build-combined-newton-final/mpi-local"
```

Build commands for the affected simulator unity objects against the original Release SDK and for the separately loaded oracle plugin are

```sh
python3 -B build-combined-newton/build-solver.py final-release
cmake -S benchmarks/growing_fault -B build-combined-newton/candidate/plugin -DAspect_DIR="$PWD/build-6b/release"
cmake --build build-combined-newton/candidate/plugin -j 1
python3 -B build-combined-newton-final/verify.py
python3 -B build-combined-newton-final/summarize.py
python3 -B build-combined-newton/hard-results.py build-combined-newton-final
```

Local verification scripts and inputs are rooted at the following paths.

```text
build-combined-newton/manifest/revision.txt
build-combined-newton/manifest/incoming.status
build-combined-newton/manifest/incoming-untracked.tar
build-combined-newton/manifest/baseline.sha256
build-combined-newton/build-solver.py
build-combined-newton/controls.py
build-combined-newton/compare_controls.py
build-combined-newton/draft-2/runs
build-combined-newton/runs/diagnostic/seed-direct
build-combined-newton/runs/iteration-limit-release.log
build-combined-newton-final/runs/candidate/oracle.log
build-combined-newton-final/runs/comparisons
build-combined-newton-final/common-parent/checkpoint-sha256.json
build-combined-newton-final/native-work.txt
```
