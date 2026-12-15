# Stage 10B run record

Entry HEAD and reviewed revision both `59fe85c298ba96984c03047842354f0c45673fd7` on `experiment/nodal-cohesive-friction` in YiminJin/aspect. No staged or tracked edits. All 126 existing untracked entries were left in place. No changes in include, source, benchmarks or unit_tests since the Stage 7 Release relink. Reused the same uninstrumented executable as 9D. Its configured banner predates the relink. No growth, parameter, solver, transport or acceptance changes.

| SHA-256 input or artifact | Digest |
|---|---|
| Initial porcelain status, all untracked paths | c5bb84af4200d39775b27dc2ad9ba5ee5cf9e10affd6d868ae66864d395daf50 |
| Assignment | fda61cedcefd8f9bad68aed31801ea6e95e402cf17824e2720b318fef208d6a4 |
| Release executable | 45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a |
| Clean private plugin | addeb630621fb53958ba2c64f06ebe7f2de232c5617a70d99c51cd3ae0040410 |

## Reproduction

Bash from the worktree root on the existing Linux handoff build. ASPECT 3.1.0 Release, deal.II 9.6.2, Open MPI 5.0.6, GCC 12.4.0 with the plugin built using OMPI_CXX=/usr/bin/g++ 16.2.1. AStyle 2.04, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. Use a fresh absent destination on a host allowing local MPI sockets. This run used /tmp/stage10b-59fe85c29 as w. Plugin hashes can depend on build paths.

~~~bash
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset ASPECT_GENERATE_REFERENCE_OUTPUT
tip=59fe85c298ba96984c03047842354f0c45673fd7
d=$PWD/refactoring/phase-field-fault
g=$d/results/entry-and-state
w=$(mktemp -d /tmp/stage10b-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
exe=/tmp/stage7-77d4e19bf/final/aspect-release
git diff --stat 77d4e19bf "$tip" -- include source benchmarks unit_tests
git status --porcelain -uall > "$w/status"
for script in "$g"/*.sh; do bash -n "$script"; done
cp "$g/probe.cc" "$w/format.cc"
astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
cmp "$w/format.cc" "$g/probe.cc"
time bash "$g/verify.sh" "$w/clean" "$exe" > "$w/clean.log" 2>&1
tail -6 "$w/clean/unit.log"
tail -6 "$w/clean/focused.log"
sha256sum "$w/clean/aspect-release" "$w/clean/operator/libfracture_rows.release.so"
for file in "$w/clean/data/"*; do cmp "$file" "$g/$(basename "$file")"; done
git diff --check "$tip" HEAD
git status --porcelain -uall | diff -u "$w/status" -
~~~

If the saved executable is absent, use `bash "$g/verify.sh" "$w/clean"` to include the existing Release relink recipe. To regenerate just the two figures from the retained tables use `python3 "$g/plot.py" "$g"`. All CSVs use decimal SI in the spatial and primal studies and MPa, μm, seconds and J/m² for evolution, with the Stage 9B row calibration described in the report. Compare numeric values with the recorded tolerances across library versions.

The clean run took 40.34 s wall, one worker except the two-rank MPI checks, one thread per rank. Plugin build 5.97 s and six zero-duration host runs 12.60 s. Stationary branch 1.07 s, independent integration 3.63 s, four M levels including restart controls 8.32 s. No full coupled system solves. Serial `./aspect-release --test` passed 3,490 assertions in 86 cases. Two-rank `mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*'` passed 12 cases on both ranks, 222 and 223 assertions. Formatter comparison and shell syntax checks passed. Keep operator comparisons at 10⁻¹⁰ absolute plus 10⁻⁹ relative, using absolute tolerance at zero. The original Stage 9B row tests are unchanged.

## Inspection map

Start with the comparison contract and the private C++ replay. The independent spatial integrations, two-reader audit and primal test are beside it.

~~~text
refactoring/phase-field-fault/results/entry-and-state/CONTRACT.md
refactoring/phase-field-fault/results/entry-and-state/probe.cc
refactoring/phase-field-fault/results/entry-and-state/front.py
refactoring/phase-field-fault/results/entry-and-state/compare.py
refactoring/phase-field-fault/results/entry-and-state/onset.py
~~~

In the spatial CSVs, `operators` records owned and active measures, unreplaced rows, projected gradients, reader agreement and work. Its `native_gap` uses resampled V_h rather than prescribed q. `load_work` refers to the forward load, unused on a prescribed ramp. `front` contains split and shared fields, powers and quadrature changes. `phase` varies line and phase resolution independently. `profiles` and `actions` contain nodal plots and directional checks. `primal` contains the epigraph solves, `mobility` the full finite-rate potential and rest intervals, and `sliding` the forced mobile neighbor.

For the clock study read the continuum fit and independent DG checks, schedules, M, continuous reference and cross-comparison in order.

~~~text
refactoring/phase-field-fault/results/entry-and-state/branch.py
refactoring/phase-field-fault/results/entry-and-state/experiments.py
refactoring/phase-field-fault/results/entry-and-state/midpoint.py
refactoring/phase-field-fault/results/entry-and-state/reference.py
refactoring/phase-field-fault/results/entry-and-state/audit.py
refactoring/phase-field-fault/results/entry-and-state/verify.sh
~~~

`branch` gives first-integral checks, `starts` retains each tiny-slip Newton trace and `rows` includes failures. In `reference` and `midpoint` join by law, clock, slope, pause stress and hold duration. A zero in an unformed hold's age column denotes absence of a state, never an input to the logarithm. `rate` and `travel` are the traction at the rate and slip events. `end_mean` is the last interval's integrated slip divided by duration. `end_V` is instantaneous. `convergence` gives absolute maxima against the tight reference, except that `small` is the actual signed peak difference, `direct` its error, `ledger` the absolute balance defect and `storage` the cohesive mismatch against section energy. `arrest` and `retry` isolate the extra event and history controls.

The smallest production reading pair is the transfer header and the cohesive assembly. Follow with the normal dispatch, bound classification, geometry, phase guard, accepted age owner and signed response. These files are read-only evidence in this assignment.

~~~text
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver_schemes.cc
source/simulator/solver/growing_fault_step.cc
source/reconstructed_fault/material_fault_trace.cc
source/material_model/phase_field_fault.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/rheology/rate_and_state_friction.cc
source/material_model/rheology/cohesive_maxwell.cc
~~~
