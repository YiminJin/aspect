# Stage 10D run record

Reviewed and actual entry HEAD `d1be8a9d81f9e864c5cbca89a2eba52896aa8151`, YiminJin/aspect, `experiment/nodal-cohesive-friction`. No tracked or staged changes. Preserved all 128 untracked paths, including the assignment and decision. No production differences in include, source, benchmarks or unit_tests since `77d4e19bf`. The Stage 10B scratch executable was absent. The existing Release relink reproduced its checksum. The configured banner `b67c17095` predates that relink.

| Input or result | SHA-256 |
|---|---|
| Entry status, porcelain with all untracked paths | 4e2dcbd7aabf95f9c521a59c3255688cbd0824fdbcf662ddf34743343deb975c |
| Assignment | 5e5e5736f885411c598346b678dd5d8a0c180b1f3ad76ed0f62a351024247697 |
| Stage 10C decision | 8eb35283b3c6d503864ae9825542c142c00b1b6c1fe3abf6a42976da863684a5 |
| Release executable | 45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a |
| Private column plugin | 7c08b1724888bcf116ee983a83dd293ecb8b0954e564a0a08e7e5a8108db4279 |

## Commands

Bash from the worktree root with the existing Linux handoff build, local MPI sockets and a fresh scratch directory. This run used /tmp/stage10d-d1be8a9d8 for w. ASPECT 3.1.0 Release, deal.II 9.6.2, Open MPI 5.0.6, GCC 12.4.0, plugin compilation via OMPI_CXX=/usr/bin/g++ 16.2.1, AStyle 2.04. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1 and Matplotlib 3.11.2. Use the original operator comparison of 10⁻¹⁰ absolute plus 10⁻⁹ relative in SI. Additional small-rate checks require a nonzero answer and relative agreement. The private scalar root targets a residual ≤10⁻¹⁴ times the absolute free load, then the external comparison checks the original 10⁻¹² relative balance requirement. A zero free load solves exactly. Binary hashes can depend on build paths. Byte comparisons are for this stack.

~~~bash
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset ASPECT_GENERATE_REFERENCE_OUTPUT
tip=d1be8a9d81f9e864c5cbca89a2eba52896aa8151
d=$PWD/refactoring/phase-field-fault
e=$d/results
g=$e/front-transfer
w=$(mktemp -d /tmp/stage10d-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
git status --porcelain -uall > "$w/status"
git diff --stat 77d4e19bf "$tip" -- include source benchmarks unit_tests
sha256sum "$w/status" "$d/CODEX_STAGE_10D_SPATIAL_TRANSFER.md" "$d/Stage_10C_decision.pdf"
time python3 "$e/overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" "$w/release" > "$w/build.log" 2>&1
for script in "$g"/*.sh; do bash -n "$script"; done
cp "$g/probe.cc" "$w/format.cc"
astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
cmp "$w/format.cc" "$g/probe.cc"
time bash "$g/verify.sh" "$w/anchored" "$w/release/aspect-release" > "$w/anchored.log" 2>&1
sha256sum "$w/anchored/aspect-release" "$w/anchored/operator/libfracture_rows.release.so"
tail -4 "$w/anchored/unit.log"
tail -6 "$w/anchored/focused.log"
grep Postprocessing "$w"/anchored/columns-*/run.log
for file in "$w/anchored/data/"*; do cmp "$file" "$g/$(basename "$file")"; done
git diff --check "$tip" HEAD
git status --porcelain -uall | diff -u "$w/status" -
~~~

With an existing matching Release executable omit the relink and pass its path as the second argument. With only the scratch destination the script performs its own relink. Regenerate the single figure from retained measurements with `python3 "$g/plot.py" "$g"`.

## Verification and cost

All work was local and sequential except the two-rank runs. One thread per rank. Release relink 257.50 s. The final verification took 51.44 s wall, including both C++ plugin builds (7.37 and 7.52 s), six Stage 10B runs (12.79 s), six candidate runs (13.78 s), Python calculations, figure and unit tests. No application, coupled global fault solve, timestep acceptance or checkpoint. The box host executes its ordinary zero-load initialization.

| Horizontal cells | Native columns | Postprocessor, 1 rank (s) | 2 ranks (s) |
|---:|---:|---:|---:|
|12|64|.0252|.0172|
|24|128|.0523|.0341|
|48|256|.1060|.0685|

These single observations include eleven fields, finite differences, fracture assembly and output. The probe replicates four arrays of 32 doubles per column via four MPI sums per field, 256 KiB per rank for those arrays at the largest size. The coupled solves are independent scalar equations at fixed bulk predictors. No scalability or speedup claim.

- All five rerun Stage 10B spatial tables matched the archive byte for byte. All 54 ordinary candidate comparisons passed. The 12 cancellation cases separately record 1,792 failed force comparisons against accurate summation and six reversed signs across the two layouts. A successful script exit means the controls ran and their checks were evaluated. It does not certify the proposed transfer.
- Serial `./aspect-release --test` passed 3,490 assertions in 86 cases. `mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*'` passed 12 cases on each rank with 222 and 223 assertions. Shell syntax, formatting and whitespace checks passed.
- Early harness issues included a scratch path that selected the old postprocessor and a comparison of absent travel fields as numbers. The run script sets the intended library explicitly and checks absent results for matching absence. The small-coefficient cancellation, endpoint indexing test and physical failures are retained separately in the tables.

## Code and evidence

For the actual path, start with the production transfer header and the bulk assembly. `Simulator<2>::solve_coupled_fault_newton` dispatches to `GrowingFault::advance_step`. `CohesiveFaultSystem` gathers free rates and F/(GBh) at active feet, solves the signed Q1 mass balance, interpolates the force and subtracts the physical driving term. `MaterialFaultTrace::project` uses tangential and normal support. The parameter reader enforces fixed phase. Only `CohesiveCurveHistory::accept_endpoint` advances station histories from the actual accepted curve. Stage 9D showed 3.819 nm local motion after projecting compatible stress alone on 128 cells. This stage avoids that publication path entirely.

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

For this private test read the contract, analytic reference, column work pair and C++ probe. The latter reuses the actual line projection, point law, signed kernel, age owner, surface rows and bound projection. Its transverse sum and scalar solve are experimental. The off-grid phase tests and moving sweeps are independent Python experiments.

~~~text
refactoring/phase-field-fault/results/front-transfer/CONTRACT.md
refactoring/phase-field-fault/results/front-transfer/reference.py
refactoring/phase-field-fault/results/front-transfer/columns.py
refactoring/phase-field-fault/results/front-transfer/probe.cc
refactoring/phase-field-fault/results/front-transfer/compare.py
refactoring/phase-field-fault/results/front-transfer/sweep.py
refactoring/phase-field-fault/results/front-transfer/checks.py
refactoring/phase-field-fault/results/front-transfer/verify.sh
~~~

CSV quantities are SI except the onset extrema in `resolution`, given in MPa. `unsplit` contains both quadratures and the exact split moments. `original` revisits the two-metre controls with columns. `inside` compares supplied and inferred cuts. `translated` records both slip signs and test supports. `resolution` summarizes the latter. `separate` isolates line, bulk and order variation. `ambiguity` gives both physical answers for each identical sample array. `operators` and `cancellation` report the MPI measurements separately. Blank travel fields denote cases without history queries. `conditioning`, `events`, `history` and `ties` cover small cuts, one-sided actions, immutable labels and the known-knot lookup issue. Detailed rank exports remain reproducible in scratch.
