# Stage 9C run record

## Baseline

Actual and reviewed start `56d0d7945fb0eda450a4ed541650daedfaa3e0c1` on `experiment/nodal-cohesive-friction`. No tracked or staged changes. Preserved 123 untracked files including the assignment, PDF and Python reference. Used the same Stage 7 Release relink and handoff SDK as Stage 9B. There are no differences in include, source, unit_tests or benchmarks from `77d4e19bf` through this review tip. The configured `b67c17095` banner predates the relink.

| Input or artifact | SHA-256 |
|---|---|
| Initial `git status --porcelain -uall` | `849ae017163684d02ebc02dec4e09732cf7069772ab9d77229b9f711468f05fa` |
| Stage 9 PDF | `1309e394ff1c120f283eb20c27f1fef6891e87b9288b82fc3bb91d6a18f3180b` |
| Stage 9C reference | `31356b809c3ec0f193d3b7111a7abb525bce22345ccec92db588827e9730acc4` |
| Release executable | `45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a` |
| Pilot library supplying the existing linear dashpot | `59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f` |
| Clean operator plugin | `9ab3cdac494ea720edbf30c9332126cd90641a912c12e27bc79c1ca23738a159` |
| Clean injected material plugin | `cd7bd5a30416bdbfd9ee19dfb059c2a3b5b4ad6cfe6bb1cf31417f2dcff910e5` |
| Second-step native and curve export, uninterrupted and restarted | `de4eebb2e057457046d29e2dbab323a95a50c11c66a787f7e38097af013a45b8` |

Linux x86-64, ASPECT 3.1.0 Release, deal.II 9.6.2, Trilinos 14.2.0, p4est 2.8.7, GCC 12.4.0, Open MPI 5.0.6. Plugins use OMPI_CXX=/usr/bin/g++ 16.2.1, CMake 4.4.4 and AStyle 2.04. Their binaries embed build paths. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. Extended precision state and residuals, double sparse corrections.

## Exact commands from the worktree root

Run in Bash with local MPI sockets available. The fresh destination must not exist. The optional third argument points to the earlier stationary fields. Without it the script regenerates those six paths. The supplied reference uses only its own scratch inputs and is never imported. Paths under /tmp identify local scratch, not repository dependencies.

~~~bash
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset ASPECT_GENERATE_REFERENCE_OUTPUT
d=$PWD/refactoring/phase-field-fault
g=$d/results/midpoint-history
w=$(mktemp -d /tmp/stage9c-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
git diff --stat 77d4e19bf..56d0d7945 -- include source benchmarks unit_tests
pdftotext -layout "$d/stage9.pdf" "$w/stage9.txt"
exe=/tmp/stage7-77d4e19bf/final/aspect-release
if [[ ! -x "$exe" ]]; then
  python3 -B "$d/results/overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" \
    "$w/final" > "$w/build.log" 2>&1
  exe=$w/final/aspect-release
fi
inputs=/tmp/stage9b-51915d976/clean
if [[ ! -f "$inputs/fine-2048.npz" ]]; then
  inputs="$w/initial"
  mkdir "$inputs"
  python3 -B "$d/results/cohesive-section/paths.py" "$inputs" \
    base-{128,512,1024,4096} fine-2048 quad-2048
fi
time bash "$g/verify.sh" "$w/clean" "$exe" "$inputs" > "$w/clean.log" 2>&1
for f in "$g"/*.csv "$g/companion.txt" "$g/hold.png"; do
  cmp "$f" "$w/clean/$(basename "$f")"
done
for f in frozen.cc probe.cc; do
  cp "$g/$f" "$w/format.cc"
  astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
  cmp "$w/format.cc" "$g/$f"
done
git diff --check 56d0d7945 HEAD
~~~

On the recorded stack all table and figure comparisons passed. Byte identity on a different stack is not an acceptance criterion. Use the physical thresholds in the contract. To reproduce only the plot from retained data run `python3 -B "$g/plot.py" "$g"`. The printout of the companion contains µm in both final columns. Convert the signed column by 1,000 for nm.

## Evidence and costs

One thread per rank, one process per Python calculation, serial plugin builds. Operator replay uses one and two MPI ranks, frozen Simulator and restart one rank. At most four workers. The clean run under `/tmp/stage9c-56d0d7945/clean` with existing Stage 9B fields took 220.57 s before the supplementary signed Simulator run and reporting. The latter operations and extra resistance mesh check were executed separately and are included in the consolidated commands above. These are local wall times, not throughput estimates for production growth.

| Operation | Seconds | Coverage |
|---|---:|---|
| Reference and Jacobian directions | 4.36 + .34 | 16 printed paths, 32 directional checks |
| History sweeps | 65.30 | 44 main ramps, 4,339 accepted Newton corrections, 228 branch summaries and separate failed attempts |
| Obstacle investigation | 67.15 | 28 branches including the 4,096-cell edge |
| Continuous Q2 weak check | 1.89 | four meshes with native and projected parents |
| Resistance comparison | 26.83 | 12 paths and scalar refinement, 29.82 s repeat including eight second-mesh paths |
| C++ point, phase and line replay | .53 + 9.72 + 9.22 + 4.67 | export, compile, execute, check 56 cases |
| Frozen elastic Simulator | .39 + 12.32 + 8.50 + 4.25 + .60 | export, compile, uninterrupted, resumed, check |
| Signed Simulator | .62 + 6.33 + .54 | export, run and check |
| Unit tests | 2.68 + 1.78 | 3,490 assertions in 86 tests, two-rank cohesive and signed filter 222 and 223 assertions in 12 tests per rank |

The first .25 m wide, two-column Simulator box had aspect ratio 64. Its automatic Krylov continuity correction missed the 8×10⁻¹³ true relative residual criterion at 3.687×10⁻¹². Direct correction also failed, first over-budget condensed row 2519, final relative residual 2.031×10⁻¹². The invariant direction was shortened to .015625 m, aspect ratio 4, retaining all transverse cells and the direct backend. Each accepted step took one continuity correction and one Newton correction. Final condensed relative residuals on the continuity solves were ≤6.32×10⁻¹³ and Newton solves ≤4.06×10⁻¹⁶. No tolerance edits. The retained Simulator log excerpt includes those failures and the excluded rate-weakening input. The wide box and rejected coefficients are historical failure evidence, not rerun by the passing script.

### Table guide

Stems below name the CSVs alongside this record. All dimensional fields use SI except center percentages and normalized ramp increment du. Full native exports, build trees and checkpoint generations stay in scratch.

* `actions` tests the full equilibrium derivative and the control missing the reaction derivative. `ramps` includes the start checks, stress spread in Pa, KKT and energy balance. `comparison` compares signed and absolute results after solving. `uncertainty` separates the mesh and order terms.
* `holds` gives the first and cumulative increments for successful retained-phase branches. The column `local` is ∫|δa|dz, `travel` is cumulative ∑|V|Δt. The quiet branch starts directly at equilibrium. `steps` gives the individual primary histories. Cumulative columns start anew at each branch label. Concatenate its ramp and selected branch to obtain the entire path. `compat` is max |a−Ht/G|, the zero-resistance rest test. At nonzero resistance this includes the effect of f. `shape_error` in `friction_steps` isolates the nonuniform error relative to the instantaneous U. The hold-only error is relative to the discrete target and is undefined during ramp and unload.
* Full physical rows for each ramp and successful main unload/hold pair are recorded in the scratch NPZ files ending in `-physical`. Array `rows` is in step order, ramp then U and wall, with full cell and Bernstein order before replacement. Iteration zero means the initial guess passed without correction. Signed and absolute inventories are measured relative to entry. `edge` gives the failing row, both last phase levels, surface and drive, then each new obstacle solution. `secondary` and `secondary_trace` preserve the longer rejected paths. A `retained` entry here denotes a test at unchanged phase, not its acceptance.
* `velocity` checks the full Q2 velocity action. `resistance`, `resistance_mesh` and `friction_steps` distinguish trajectory error, same-entry relaxation and shape error. `operators` records measured rank-layout errors. `simulator` and `signed_simulator` compare the transported parent, raw and accepted tensors. `raw` and `published` measure from the transported incoming state. The `accepted_` differences start from the preceding actual accepted state. The first injected native inventories sum the local changes since the compatible start. Curve slip is referenced to the injection time. No initial velocity or age is reconstructed from the absolute inventory.

### Production trace

The Simulator calls the coupled solve through `advance_step`. `prepare_stress_history_for_attempt` supplies the transported parent. `assemble_bulk_response` owns the point response and reflected trial. `finish_endpoint_recovery` forms vertex observables. `stage_transported_endpoint` and `CohesiveCurveHistory::accept_endpoint` separate trial transport from accepted physical history. The timestep controller reads the parent and candidate station rates through `timestep_rates`.

~~~text
source/simulator/solver/growing_fault_step.cc
source/simulator/solver/phase_field_fault_assembly.cc
include/aspect/material_model/rheology/cohesive_maxwell.h
source/material_model/rheology/cohesive_maxwell.cc
include/aspect/material_model/rheology/fault_maxwell.h
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
source/material_model/phase_field_fault.cc
include/aspect/material_model/phase_field_fault/cohesive_curve_history.h
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/rheology/fault_resistance.cc
source/material_model/rheology/rate_and_state_friction.cc
source/time_stepping/fault_rsf.cc
source/postprocess/growing_fault_history.cc
~~~
