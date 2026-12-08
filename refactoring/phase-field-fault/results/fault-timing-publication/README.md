# Fault pressure, strain-rate output and accepted DG stress

The starting revision on `pf-rsf` was `7306e56f6fadf75f8dfc62f7c2db9795f951380b`. Its tracked tree was clean. The incoming status listed 46 untracked paths. The original Release executable, matching shared libraries and file hashes were saved before editing. All simulations used fresh output directories. Each MPI rank used one computational thread. The patch, seed, fixed-row, and publication comparisons include layouts with owned cells contributing on both ranks.

| Revision | Role in the comparison | Release executable SHA-256 |
|---|---|---|
| `7306e56f6` | Original pressure and visualization controls | `f8f9eb08748b0ca3ad0eb4483fd0b52a7c872de54180440e530ebdefee6471c9` |
| `4b465fa10` | Midpoint adiabatic pressure | `97730f5413343cc0a6f76cf5806ddbf690e020a5b5cfd801f5bbe9d69fa68f7f` |
| `2f55cc2ba` | Physical strain rate and numerical reference for both structural revisions | `7a713b17981e7eb42b61a59ee8cc8b4c68fcab0a525481c9356ef71362b40c48` |
| `683142231` | Shared Simulator entry and completion | `6da5be8091e8a3c655ba101da1a7950a2de946704be7e98d52b65aaedb547e68` |
| Commit introducing this record | Material acceptance subscriber and DG writer | `183b4db758847db0eb7d97201d4cae1f934e84aab6e806bae6ed247ce9581313` |

## Numerical fixes

The mature projected trace foot and the growing physical strip station both query the stage column prepared for their attempt. For the quadratic surface-pressure ramp, the old growing executable returned 106 Pa in the midpoint force. At the first affected strip its resistance at the measured rate exceeded the independent RSF force by 1.88454973646 Pa. The original mature executable rejected the input at parse time. Both corrected routes consumed 102 Pa at the full midpoint, 100.75 Pa at the shorter midpoint, and returned ordinary endpoint pressures of 106 and 102 Pa respectively. The linear ramp gave 101 and 102 Pa. Full measurements, retry and restart behavior, provider qualifications and the row-level reproducer are in [the pressure verification](pressure.md).

The pointwise shear tensor and scalar invariant each measured 0.5 s⁻¹ for the horizontal reference, and zero with the opposing correction. The older executable returned zero at the first horizontal sample and −0.5 s⁻¹ for the opposing off-diagonals. The [strain-rate verification](strain.md) covers physical velocities and gradients, scalar and tensor units, the written surface fields and statistics, actual provider derivatives, mechanical output on/off, and ordinary ASPECT controls.

## Reproducing the structural comparisons

Use separate compiled executables and load the plugins built with each revision’s headers. Each archived snapshot has `prefix/bin/aspect-release`, symlinks `prefix/benchmarks` and `prefix/data`, and a `plugins` directory. The comparison scripts take a fresh output directory independently of the executable location. The reference and candidate arguments always refer to the same backend and MPI layout.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ASPECT_SOURCE_DIR=$PWD OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
checks=refactoring/phase-field-fault/results/fault-timing-publication
pins=$PWD/build-fault-timing
mpi=$PWD/build-midpoint-source-review/mpi-failure-local
```

The worktree's archived binary and plugin manifests are under `build-fault-timing/{original,fix1,fix2,entry3,publication4}/SHA256SUMS`. The [prior qualification](../shared-fault-newton/README.md) identifies the matching benchmark plugin sources and the existing midpoint and fixed-row oracles. The per-formulation replay pages below give the individual commands and native error budgets.

The signal observer is a benchmark-only postprocessor. To instrument the reference executable, build the final midpoint-patch plugin using the commit-2 headers, retaining this instrumented library separately from the ordinary patch library. Here `sdk2` is a Release SDK configured against a checkout of commit 2, with that checkout still at its recorded revision. Run the following from the final source tree.

```sh
cmake -S benchmarks/fixed_fault/midpoint_patch -B "$pins/replay-observer2" \
    -DAspect_DIR="$sdk2" -DCMAKE_BUILD_TYPE=Release
cmake --build "$pins/replay-observer2" -j1
probe=benchmarks/fixed_fault/midpoint_patch/check_step_signals.py
python3 -B "$probe" "$pins/fix2/prefix/bin/aspect-release" \
    "$pins/replay-observer2/libmature_midpoint_patch.release.so" "$pins/replay-signals2" \
    --retry-plugin "$pins/fix2/plugins/libfixed_fault.release.so"
python3 -B "$probe" "$pins/publication4/prefix/bin/aspect-release" \
    "$pins/publication4/plugins/libmature_midpoint_patch.release.so" "$pins/replay-signals4" \
    --retry-plugin "$pins/publication4/plugins/libfixed_fault.release.so"
```

The commit-3 observer records the successful completion signal. Use that revision’s copy of the runner and patch library for its comparison. The test records the initialized state separately from positive steps. With one permitted correction, the mature patch and the small-phase growing fixture each signalled success after correction 1. The larger-phase fixture failed at the positive step on its final plane map. The ordinary incompressible Newton control signalled once at its returned iteration 2. On a mature attempt rejected after convergence the timestep sequence for completion was 0, 1, 1, 2. For acceptance it was 0, 1, 2.

The [mature replay](mature-structure.md) includes both solvers, the static interior restart, zero-duration coefficient reconstruction and a rejected attempt repeated at the same duration. The [growing replay](growing.md) integrates projected energy from the unprojected Maxwell endpoint, checks slip/work and tests direct and distributed Krylov. The [ordinary ASPECT and strict-startup controls](controls.md) include the non-fault defect-correction fallback and the unresolved coarse two-cell startup. The earlier Increment 1 comparison at 10 ms, first changing native zz at point 29 of cell `0_0:`, retains its original tolerance and reproducer in [the earlier record](../shared-fault-newton/growing.md).

The final executable also repeated the full pressure/cutback comparison for the quadratic, clean and retry cases on both routes. The reported per-point pressures, recovered forces, work and ordinary endpoint checks matched commit 2. To repeat, run the pressure checker with `--cases quadratic clean retry` on each snapshot as described in [the pressure measurements](pressure.md).

## Ordinary paths and state ownership

For mature Newton, `Simulator::solve_single_advection_iterated_newton_stokes → solve_coupled_fault_newton → StokesSolver::solve_mature_fault_newton → FaultNewton::iterate`. The Simulator normalizes the returned pressure and installs both Stokes blocks. For growing Newton, the same scheme and common entry call `GrowingFault::advance_midpoint → solve_midpoint → FaultNewton::iterate`. The returned fields include the projected phase and mechanical solution. The cached material pointer refers to the Simulator-owned, parsed material. Ordinary non-fault defect correction and mature Picard retain their existing entries and solver notifications.

The Simulator repeat gate controls the material's sole accepted-step subscriber in [`PhaseFieldFault::initialize`](../../../../source/material_model/phase_field_fault.cc). The [shared writer](../../../../include/aspect/material_model/phase_field_fault/stress_fields.h) consumes each cell's scalar-element-order tensor coefficients, assigns the three owned DG components and installs the compressed blocks. Both callers retain their physical projection. Switching the growing fixed-row backend from direct to distributed Krylov uses this same entry, acceptance gate and DG writer.

## Measured structural differences against commit 2

| Same input, backend and MPI layout | Commit 3 versus commit 2 | Commit 4 versus commit 2 |
|---|---:|---:|
| Mature physical exports | 194/194 byte-identical | 194/194 byte-identical |
| Current/old FE checkpoint attachments, fixed interior and boundary spanning | 6/6 byte-identical | 6/6 byte-identical |
| Classified mature timestep/solver events | 407/407 identical | 407/407 identical |
| Growing and formed-band physical exports | 370/370 byte-identical | 370/370 byte-identical |
| Growing seed and one-correction assembly/solver traces | 115/115 and 12/12 identical | 115/115 and 12/12 identical |
| Strict two-cell startup | 42 accepted corrections, 597 assemblies, zero endpoint calls | 42 accepted corrections, 597 assemblies, zero endpoint calls |

At 12.5 ms the mature trace took three unit-length corrections. Its final bulk and free-section residuals were 1.88841e−16 and 3.12938e−14, against 2.0612e−14 and 1e−12. At 5 ms the nine-strip growing seed took three corrections, five prescribed solves and one continuity solve. The final mechanical and projected phase norms were 7.99786e−13 and 1.41772e−11, against 1e−9 and 1e−7. [Mature equilibria and reactions](mature-structure.md) · [Growing fractions, bounds and work](growing.md)

The independent mature patch passed all 213 free Stokes rows and 756 accepted DG coefficients in each of four Newton/Picard and one/two-rank combinations. The largest row defect was 8.29e−16 Pa m (2e−11 allowed) and largest coefficient defect 7.58e−12 Pa (2e−10 allowed). The growing seed's independently reconstructed 864 DG coefficients at each positive step agreed within 1.85e−12 Pa; its maximum projection-energy defect was 8.03e−18 J/m. The final strain-rate replay reproduced commit 2's reported physical-array and derivative errors. The complete solve/accept probe output matched commit 2 on each of one and two ranks. At a rejected attempt the actual material publisher ran zero times, and at each accepted positive step it ran once. All 83 unit cases (3,459 assertions) and seven scoped integration tests passed on the final executable.
