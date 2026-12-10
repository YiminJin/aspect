# First correction on the translating signed-RSF fault

**The distributed solver reaches 10 ms on both meshes and rank layouts. The translating case remains open on physical and MPI grounds.** On the fine grid the 5 ms rigid-trial slip contribution misses the 2% gate before a Newton correction is applied. At 10 ms the published Cartesian stresses have rank discrepancies even though the compared recovered fields pass.

## Frozen correction

Production baseline `47b6a8eee42de0990aea57ecdfeb1186368c79cd`; checker `6bee928a9bd80b66c1b3497af4fdb1965b48877f`. A detached clean checkout of the checker ran the full replay using the archived Release executable and matching pilot. All common measurement CSV values reproduced, except elapsed time. Solver / full physical checker exit codes were 0 / 1 on both coarse layouts and 1 / 1 on both fine layouts. The coarse MPI comparison returned 1. Fine MPI returned 0 on the available source and rigid trial only. Both fine runs stopped on prescribed solve 1 with the original accepted time of 0 ms, before recovery, outgoing transport, or publication. Substitution ran on each mesh, including the fine case with no receiver above 600 Pa.

The Simulator calls the coupled midpoint driver. On its fixed material parent and 5 ms stage, the fault stage system assembles the physical rows and the four force borders. Their elimination gives $J=A-BC$. For prescribed increment $l$ extended by zero on free rows, solve $J_{FF}y=(-r-Jl)_F=b$, then restore $d=l+y$. The tests use the original Q2 displacement $hu$ in m, Q1 pressure $p/G$, and DG phase coefficients. The four rates remain free, wall and datum increments are prescribed, and frozen damage is fixed to the transported phase. No phase row contributes to the measured Krylov residual. The physical equation after restoring the lift uses the original rows.

On the *same assembled evaluation and prescribed map*, rank-zero bordered UMFPACK required one factorization and zero polishes. Applying the distributed constrained operator to its correction gave the following results. On two ranks the diagnostic imports the owned residual entries for the serial factorization. The distributed action still uses its usual owned rows, force reductions, and masks.

| Fine ranks | Direct condensed residual | Distributed residual / $\|b\|_2$ | Max prescribed error | Gauge row / error in $p/G$ |
|---:|---:|---:|---:|---:|
| 1 | 4.58e−16 | 5.94e−16 | 0 | 66306 / 0 |
| 2 | 4.28e−16 | 5.51e−16 | 0 | 66306 / 0 |

The table below gives the actual directions and independently formed relative residual at each completed pass. Each baseline and wider pass used all 700 iterations. The coarse solves met the tolerance after pass two. The CSV also gives the Arnoldi estimate, each block norm, iterations, wall seconds and process high-water memory at every pass. Estimates and block norms are relative to the **initial full lifted RHS norm**, including rescaling of each polish, with the same mixed stage units as the outer solve.

| Mesh, ranks | Effective restart lengths | True residual at pass ends |
|---|---|---|
| 64 × 32, 1 | 70, 111 | 1.672e−7, 6.496e−14 |
| 64 × 32, 2 | 70, 223 | 1.654e−7, 6.401e−16 |
| 128 × 64, 1 | 27, 27, 27 | 1.317e−4, 3.263e−5, 3.262e−5 |
| 128 × 64, 2 | 55, 55, 55 | 1.140e−4, 5.887e−5, 5.878e−5 |
| 128 × 64, 1, wider | 70, 225, 225 | 5.540e−5, 1.901e−7, 1.493e−9 |

The fine one-rank partition has 148,419 physical entries. The diagnostic increased the basis storage target from 64 to 512 MiB on a machine with about 22 GiB available. At 225 directions the retained entries take $(2\times225+1)\times148419\times8$ bytes. The per-pass ceiling, ILU preconditioner, load, and $8\times10^{-13}$ tolerance stayed fixed. Widening helped substantially but missed the gate by a factor of 1,866. The baseline's terminal velocity, pressure and phase contributions were 3.262e−5, 1.909e−7, 0 on one rank and 5.878e−5, 8.814e−7, 0 on two. The estimator tracked the independently applied residual.

The matched fine one-rank runs used 2,100 iterations each. Baseline versus wider took **31.52 / 51.52 s** in the three Arnoldi passes and **57.20 / 75.55 s** from creation to final write of the run log. The process high-water marks through pass three were **2,633,408 / 2,672,608 KiB** (2.51 / 2.55 GiB). These include earlier assembly and tangent audits. The full candidate used the original 27-direction fine basis and 137 outer iterations on one rank.

**Solver change `35485d77cdcdc47643a2fa0cc943e299a0de0260`.** Reuse ASPECT’s inexact velocity-block solve inside the block Schur preconditioner. BiCGStab with the existing ILU solves the velocity metric to 5% relative accuracy on each application. Its fixed rows are identities and their columns can still enter free rows. Local ILU failures are agreed across ranks before the next inner reduction. Flexible GMRES retains the original basis budget and both independent full-system acceptance checks. The margin comes from resolving the dominant momentum error. No public parameter or fallback was added.

## Coupled results

| Mesh | Ranks | Accepted (ms) | True residual | Outer iterations | Corrections / retries | Wall (s) | Peak summed RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 × 32 | 1 | 10 | 1.16e-13 | 59 | 1 / 0 | 9.73 | 0.796 |
| 64 × 32 | 2 | 10 | 9.41e-14 | 60 | 1 / 0 | 6.91 | 1.020 |
| 128 × 64 | 1 | 10 | 1.49e-13 | 137 | 1 / 0 | 47.35 | 2.511 |
| 128 × 64 | 2 | 10 | 1.32e-13 | 110 | 1 / 0 | 30.78 | 2.778 |

Wall time spans execution of ASPECT, and memory is the maximum sum of live rank RSS sampled every 0.25 s. One worker thread per rank. Baseline one-/two-rank runs took 17.30/13.09 s coarse and 68.25/42.40 s fine. The unit suite passed 3,233 assertions in 79 cases. The prescribed-row oracle exercised physical and positive phase matrices with provisional, all-phase-fixed and zero-load prescriptions on both backends and layouts. The archived independent bordered reference and gate values were run against the current four-node curve at 16 × 8. All 24 passed. The maximum errors were 1.61e-11 in the correction, 0 on equalities, 4.05e-15 on free rows and 9.38e-13 in signed reactions.

| Mesh | Arriving | Rigid stage | Recovered | Published | Work, J/m |
|---|---:|---:|---:|---:|---:|
| 64 × 32 | 184.125 / 35.625 | 680.831 / 63.392 | 752.692 / 71.592 | 504.174 / 70.059 | 0.360443367 |
| 128 × 64 | 58.506 / 8.590 | 81.294 / 9.713 | 92.715 / 14.042 | 78.593 / 14.515 | 0.361596215 |

Stress errors are domain peak / support RMS in Pa, with limits of 600 / 200 Pa. Both meshes and layouts verify the 0.030 m midpoint and 0.060 m endpoint shifts, all four signed speeds and resistances, the nodal equations, 96 station ages and tractions, curve and bulk directional derivatives, and native, nodal and independent frictional work. The analytic work is 0.361798778 J/m. Per-node rates (m/s), resistances (Pa), positions (m), and slip (m) for all layouts are in the node table.

The coarse rigid knot slip / Maxwell / sum are −17.653733 / +17.664852 / +0.011119 Pa m against −17.036185 / +17.036185 / 0. Both individual terms fail the 0.340724 Pa m budget. The fine grid’s only failed physical gate is the slip term, with 2.130% error. The individual fine Maxwell and summed row pass. On one fine rank the knot is in cell `1830_0:`, global x-momentum row 15032. The cell reference uses the Q2 x-momentum bubble at material node 1, native cell dimensions on the 2 × 1 m domain and an independent split integral at each spline break.

The MPI comparison sorts every shard by physical identity and applies the original $3\times10^{-11}$ relative tolerance with $10^{-8}$ Pa absolute tolerance on stress. On both meshes the sole failing output is the published stress at 10 ms. The one- and two-rank source, rigid trial, recovered records, node outputs and ages pass.

| Published field | Previous violations | Final violations | Largest difference (Pa) | First cell / quadrature index |
|---|---:|---:|---:|---|
| Coarse zz | 5 | 6 | 1.142e−8 | 1_0: / 2 |
| Coarse xy | 29 | 30 | 2.595e−8 | 1_0: / 1 |
| Fine zz | No accepted output | 19 | 1.921e−8 | 1_0: / 30 |
| Fine xy | No accepted output | 63 | 4.533e−8 | 1_0: / 24 |

All 34 previous coarse violations recur at the same identities. None resolved. The additional coarse identities are zz at cell 1_0:, q18, and xy at cell 4_0:, q11. The fine initial and trial records continue to pass. Its 82 published violations are newly observable with an accepted step.

## Which incoming histories change the first slip load?

Each row independently re-solves the four signed friction equations on the same receivers, pullback weights and material labels. With stage half-duration $h$, integration uses $GBh\int (\partial_x z)\dot\gamma\,dA$ and $-B\int(\partial_x z)\tau_{in}\,dA$ for the slip and Maxwell terms. The checker reconstructs the measured local rates before making substitutions. The four substitutions and their interaction gave identical values from both archived rank layouts. Damage and recoverable cohesive strain enter together. Signed errors below use analytic targets −12.599678658 / +12.599678658 / 0 Pa m.

| Incoming inputs | Slip (error), Pa m | Maxwell (error), Pa m | Sum and its error, Pa m | Peak stage error, Pa |
|---|---:|---:|---:|---:|
| Measured | −12.868004 (−0.268325) | +12.816914 (+0.217235) | −0.051090 | 81.2941 |
| Exact stress | −12.758046 (−0.158368) | +12.599679 (0) | −0.158368 | 85.7020 |
| Exact damage and strain | −12.709759 (−0.110081) | +12.816914 (+0.217235) | +0.107155 | 20.7679 |
| All exact | −12.599682 (−0.000003728) | +12.599679 (0) | −0.000003728 | 0.0343 |

The stress-only change shifts slip by +0.109958 Pa m, and the paired change shifts it by +0.158245 Pa m. Their interaction (both minus the two single substitutions plus measured) is +0.000119 Pa m in slip and sum, zero in Maxwell. For the peak statistic the same difference is −25.142 Pa; the maximum can select a different receiver. These substitutions attribute the force error to the incoming fields. They do not identify a particular transport or limiter mechanism.

**Next review.** The shared linear change passes its correction gates. The translating application stays open at the original force and MPI tolerances. Trace the published stress discrepancies at the recorded physical identities and separately examine the spatial accuracy of incoming histories at the knot.

## Replay and evidence

The figure shows recomputed fine residuals at pass endpoints on one rank and the four force substitutions at 5 ms. Lines connect sampled endpoints. Dotted lines give the unchanged gates.

```text
refactoring/phase-field-fault/results/translating-rsf-fine-grid/fine-grid.png
refactoring/phase-field-fault/results/translating-rsf-fine-grid/arnoldi.csv
refactoring/phase-field-fault/results/translating-rsf-fine-grid/gates.csv
refactoring/phase-field-fault/results/translating-rsf-fine-grid/mpi.csv
refactoring/phase-field-fault/results/translating-rsf-fine-grid/coarse-published-mpi.csv
refactoring/phase-field-fault/results/translating-rsf-fine-grid/nodes.csv
```

The smallest production entry points for review are the fixed-row API, its solver and the upstream velocity inverse. The Simulator owns scheduling and acceptance. The fault material owns the transported incoming state and published histories.

```text
include/aspect/simulator/solver/fault_stage_krylov.h
source/simulator/solver/fault_stage_linear_solver.cc
include/aspect/simulator/solver/block_stokes_preconditioner.h
```

Commands below assume the local Release toolchain and matched nodal pilot described in the previous replay. Use new output destinations. The clean replay used executable SHA-256 `f8d3a8ca0a089105d5eb30dd97e5a75346f9ce91e9b4718fafbbc768411d1f8e` and plugin `9307facba7608889b08673883789417b17b91b20f816d79443d0c9c935381a7b`. Release used deal.II 9.6.2 / Trilinos 14.2 / Open MPI 5.0.6. The full physical checker deliberately returns nonzero on the measured gate failures. The replay records its status independently of the process and MPI-comparison statuses.

```bash
source /tmp/rsf128-build/env
repo=$PWD
r=$repo/refactoring/phase-field-fault/results/translating-rsf-fine-grid
old=$repo/build-maxwell-curve/translating-signed-rsf-128
w=$repo/build-maxwell-curve/fine-grid-correction
pilot=benchmarks/growing_fault/nodal_friction
replay=refactoring/phase-field-fault/results/translating-signed-rsf-128/replay.sh
git worktree add --detach /tmp/rsf-fine-clean 6bee928a9
(cd /tmp/rsf-fine-clean && ASPECT_SOURCE_DIR=$PWD EXE="$w/baseline" OUT="$w/clean-replay" bash "$replay")
python3 "$r/force_inputs.py" "$old/moving-128-r1" "$r/force-inputs.csv"
python3 "$r/force_inputs.py" "$old/moving-128-r2" "$w/force-inputs-r2.csv"
cmp "$r/force-inputs.csv" "$w/force-inputs-r2.csv"
```

To rebuild the instrumented executable, apply the saved edit to a diagnostic checkout of the checker revision and build ASPECT and its pilot with the Release commands in the archived replay. The first patch measures per-pass residuals and enables the three private test controls. The second patch imports the RHS by owner for the two-rank direct cross-check. The measured two-rank variant compiled the same modified unity translation unit and linked it with the other cached Release objects. In the diagnostic checkout:

```bash
git apply "$r/frozen-system.patch"
cmake -S . -B "$w/diagnostic-build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/diagnostic-build" --target aspect -j2
cp "$w/diagnostic-build/aspect-release" "$w/diagnostic"
git apply "$r/distributed-direct.patch"
cmake --build "$w/diagnostic-build" --target aspect -j2
cp "$w/diagnostic-build/aspect-release" "$w/diag-mpi"
```

Run from the worktree root using a fresh working directory. The two expected failure return codes on the fine baseline and widened correction should be recorded with their solver logs. A direct cross-check runs before the subsequent Krylov attempt on the identical matrix.

```bash
run_case() {
  python3 "$pilot/run.py" "${4:-$w/diagnostic}" "$PLUGIN" "$w/$1" \
    --mode signed-rsf --sense 1 --speed 6 --duration .01 --order 6 \
    --cells "$2" --ranks "$3" --solver 'distributed Krylov'
}
run_case base-coarse1 64 1
run_case base-coarse2 64 2
FAULT_TEST_DIRECT=1 run_case base-fine1 128 1
run_case base-fine2 128 2
FAULT_TEST_DIRECT=1 run_case cross-fine2 128 2 "$w/diag-mpi"
run_case matched-baseline 128 1
FAULT_TEST_WIDE=1 run_case matched-wide 128 1
FAULT_TEST_INNER=1 run_case inner-fine1 128 1
```

On the solver revision, with the original pilot and a clean output root:

```bash
export SDK=$repo/build-maxwell-curve/release EXE=$repo/build-maxwell-curve/release/aspect-release
cmake --build "$SDK" --target aspect -j1
"$EXE" --test
CONTROL_OUT="$w/final-controls" bash "$r/prescribed_controls.sh"
OUT="$w/final" python3 "$r/monitor.py"
python3 "$r/collect.py" "$w" "$old" "$r"
python3 "$r/plot_results.py"
```

The native records, both failure logs, separate checker exit files, and final accepted exports remain under these worktree directories.

```text
build-maxwell-curve/translating-signed-rsf-128
build-maxwell-curve/fine-grid-correction/clean-replay
build-maxwell-curve/fine-grid-correction/final
build-maxwell-curve/fine-grid-correction/final-controls
```
