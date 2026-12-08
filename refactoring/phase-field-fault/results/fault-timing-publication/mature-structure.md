# Mature Newton, Picard and accepted stress

The numerical reference is commit 2, `2f55cc2ba5c19d4cf2abf5939d85565e36c9b0c0`. Its pinned Release executable has SHA-256 `7a713b17981e7eb42b61a59ee8cc8b4c68fcab0a525481c9356ef71362b40c48`. All runs used one computational thread per MPI rank. Serial runs used CPU 8 and two-rank runs used CPUs 8 and 10.

## Manufactured field and section equations

The unit-square patch advances 0.1 s, with midpoint at 0.05 s. Its translated parent has $T_{xx}=T_{yy}=0.3+0.5y$ Pa and $T_{xy}=0$. The midpoint Maxwell coefficients are $\beta=2/3$, $\kappa=1/3$ Pa s. The physical translation is 0.1375 m/s, with a 0.5 Pa pressure datum. The friction equation $1-\kappa V-4V=0$ gives $V=3/13$ m/s. Five-point tensor Gauss integration supplies independent weak-form Stokes rows and DG moments on the 28-cell hanging mesh. Section force and directional derivatives use free Q1 rate tests. The material publishes $2\tau_m-T$ only on acceptance. The 2D stress fields hold xx, yy and xy. [Manufactured patch and operator](../../../../benchmarks/fixed_fault/midpoint_patch/README.md)

Each row below covers 213 free Stokes rows and 756 unique accepted DG coefficients. It shows the largest absolute defects against the independent reference. The mixed tangent error was at most $3.47\times10^{-17}$ Pa m and the native centered-difference error was at most $1.39\times10^{-13}$ Pa m.

| Method | MPI ranks | Stokes residual (Pa m) | Returned equilibrium (Pa m) | DG coefficient (Pa) | DG moment (Pa m²) |
|---|---:|---:|---:|---:|---:|
| Newton | 1 | 2.62e−16 | 1.24e−14 | 4.62e−14 | 2.31e−16 |
| Newton | 2 | 5.04e−16 | 9.55e−15 | 4.26e−14 | 1.34e−16 |
| Picard | 1 | 8.00e−16 | 8.14e−14 | 7.58e−12 | 1.07e−14 |
| Picard | 2 | 8.29e−16 | 8.14e−14 | 7.52e−12 | 1.06e−14 |
| Absolute tolerance | | 2e−11 | 2e−10 | 2e−10 | 2e−12 |

An endpoint-level load substituted inside the midpoint residual fails at momentum row 16 by $6.52006\times10^{-4}$ Pa m. Publishing the stage stress fails at cell `0_2:00`, xx coefficient 0, by 0.1 Pa. At physical time zero, a separate run reconstructs all 756 Q2 stress coefficients from the accepted tensor Gauss(3) samples in each cell. Maximum initial xx, yy and xy errors are $4.32\times10^{-16}$, $4.32\times10^{-16}$ and 0 Pa against $2\times10^{-13}$ Pa allowed. All three labels return $3/13$ m/s with zero slip. The five-label rate-and-state run retains 10 s age and zero accumulated slip at initialization.

The prescribed deep-creep example has two free rates and three imposed rates. At 12.5 ms the largest independent free section imbalance is $3.13\times10^{-14}$ of its force scale, against $1.01\times10^{-12}$ allowed. The imposed reactions span 0.317301–0.634511 Pa m. The shared free/prescribed element contributes 0.000904265834 Pa m to the directional action. Each MPI rank owns 512 contributing Q8 points. At free station 1 the accepted rate is 0.21908174760620791 m/s, the age is 7.111828279725499 s and slip is 0.002738521845077599 m. The three imposed rates remain $10^{-9}$ m/s. The timestep, accepted fractions, condensed Krylov histories and returned Q1 balances are recorded in the native run.

| Time (s) | Full corrections | Condensed solves | Physical assemblies | Final bulk / target | Final free section / target |
|---:|---:|---:|---:|---|---|
| 0 | 5 | 5 | 6 | 8.80792e−17 / 2.58539e−12 | 1.60338e−13 / 1e−12 |
| 0.0125 | 3 | 3 | 4 | 1.88841e−16 / 2.06120e−14 | 3.12938e−14 / 1e−12 |
| 0.025 | 3 | 3 | 4 | 2.37799e−16 / 3.38338e−14 | 3.73608e−17 / 1e−12 |

## Publication and recovery

- The five-label Newton run solved a 25 ms candidate and repeated from the same parent at 12.5 ms. The shortened trajectory and static-pressure checkpoint continuation matched every clean exported material value at the same times. This includes rates, ages, signed slip, all three stresses, tractions and shear work at 144 bulk points. Internal work was 0.0525000000000005 J/m at 12.5 ms and 0.0250974758825466 J/m at 25 ms.
- On a separate **same-duration** repeat, the private timestep plugin compared the serialized mature material and every owned old FE coefficient before both decisions at 12.5 ms. Both matched exactly. The four solved times were 0, 0.0125, 0.0125 and 0.025 s, with exactly three accepted frames. The final fields and work matched the clean run at every accepted time. [Retry and field checks](check_mature_repeat.py)
- The physical tensile pulse caused a Newton failure and one cutback. The accepted times were 0, 0.0125, 0.01875 and 0.025 s, for both the retry and a clean pre-split schedule. Maximum absolute difference across the exported numbers was zero through 0.01875 s and $2.22\times10^{-16}$ at 0.025 s. The per-value tolerances are $10^{-12}$ absolute and $10^{-11}$ relative. Fixed-interior Picard with the supported static pressure profile also reproduced its 25 ms restarted native projection byte for byte. All 860 Q8 samples agreed at 25 ms. Changing the stored profile or pressure model reached the checkpoint diagnostic.

## Matched-revision comparisons

Commit 3, `683142231101cbed8ba8a98da1298107cd63ddb5`, reached the common Simulator entry in an ordinary prescribed Newton run. The optimized stack was `Simulator<2>::solve_timestep → solve_coupled_fault_newton → StokesSolver::solve_mature_fault_newton → FaultNewton::iterate`. Commit 4 reached the same common entry and correction loop. Commit 2 showed `solve_stokes_by_mature_fault_newton` at the same stack depth. The pinned executable SHA-256 values for commits 3 and 4 were `6da5be8091e8a3c655ba101da1a7950a2de946704be7e98d52b65aaedb547e68` and `183b4db758847db0eb7d97201d4cae1f934e84aab6e806bae6ed247ce9581313`. The native Picard patch retained seven iterations at each of steps 0 and 1. The same Newton patch accepted its only permitted correction on both steps. At the first positive endpoint the Newton residuals were $2.81303\times10^{-14}$ and $3.53709\times10^{-17}$ against bulk and section targets $2.14382\times10^{-13}$ and $10^{-12}$.

| Matched case | Byte-identical physical exports, each of commits 3 and 4 vs 2 | Matching solver and timestep events |
|---|---:|---:|
| Prescribed work and Jacobian actions | 50 | 69 |
| Newton and Picard manufactured patch | 24 | 52 |
| Prescribed-node clean, shortened retry and continued | 80 | 123 |
| Fixed-interior pressure and lifecycle | 10 | 57 |
| Tensile pulse failure and clean split | 10 | 72 |
| Zero-duration stress | 3 | 4 |
| Repeated 12.5 ms interval | 17 | 30 |
| Total | 194 | 407 |

Each revision comparison also covered all six binary checkpoint attachments from the clean fixed-interior and prescribed-node runs. ASPECT supplies its current solution and two old solution vectors to `SolutionTransfer` for these meshes. The six byte comparisons therefore include the DG stress fields of the fixed-interior projection throughout the accepted sequence. The independently timed checks compare all records on the same rank layout. [Matched native records and checkpoint data](compare_mature_records.py)

Actual `FaultStokesCoupling::accept_step` entries were counted at the function body in the unshortened retry. Both commit 2 and commit 4 gave the following order. Every attempt completed one `FaultNewton::iterate` invocation.

| Attempt | Physical time (s) | Native mature publication entries |
|---|---:|---:|
| Initialization | 0 | 1 |
| First positive attempt, rejected by timestep manager | 0.0125 | 0 |
| Same-duration retry, accepted | 0.0125 | 1 |
| Next accepted step | 0.025 | 1 |

The commit-4 `PhaseFieldFault::initialize` callback invokes the mature `FaultStokesCoupling::accept_step` at the existing ASPECT gate. On positive durations its cell projection calls `MaterialModel::write_fault_stress_fields`. This writer installs owned xx, yy and xy DG coefficients using insert compression. The zero-duration run exercises the separate initialized-rate update. [Material callback](../../../../source/material_model/phase_field_fault.cc) · [Mature stress projection](../../../../source/simulator/solver/fault_stokes_coupling.cc) · [Shared DG writer](../../../../include/aspect/material_model/phase_field_fault/stress_fields.h)

## Replay

Run at the worktree root with a Release SDK and snapshot directories containing `prefix/bin/aspect-release`, matching `plugins/*.release.so`, and `prefix/{data,benchmarks}` pointing into the checkout. The commands below use fresh output directories inside `replay`. The recorded outputs are directly inside the respective snapshot directories. The MPI wrapper on this host launches two ranks with Open MPI, each pinned to its own physical core.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib:${LD_LIBRARY_PATH:-}
export OMPI_MCA_accelerator=null OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
sdk=$PWD/build-maxwell-curve/release
w=$PWD/build-fault-timing
mpi=$PWD/build-midpoint-source-review/mpi-failure-local
checks=refactoring/phase-field-fault/results/fault-timing-publication
cmake -S "$checks/retry" -B "$w/repeat-plugin" -DAspect_DIR="$sdk"
cmake --build "$w/repeat-plugin" -j1
repeat=$w/repeat-plugin/librepeat_duration.release.so
taskset -c 8 "$checks/replay-mature.sh" "$w/fix2" "$mpi" "$w/replay/fix2" "$repeat"
for side in entry3 publication4; do
    taskset -c 8 "$checks/replay-mature.sh" "$w/$side" "$mpi" "$w/replay/$side" "$repeat" "$w/replay/fix2"
done
```

To count entries into the mature physical publication routine, launch the ordinary repeated case in GDB. This uses the symbol names of the optimized GNU/Linux x86-64 builds. The four attempts must each enter the shared correction loop, and their physical publications must be 1, 0, 1 and 1.

```sh
export ASPECT_SOURCE_DIR=$PWD DEBUGINFOD_URLS=''
cat > "$w/mature-accept.gdb" <<'GDB'
set pagination off
set confirm off
break *_ZN6aspect19FaultStokesCouplingILi2EE11accept_stepERN6dealii16TrilinosWrappers3MPI11BlockVectorE
commands
silent
echo ENTER mature accept_step\n
continue
end
break *_ZN6aspect11FaultNewton7iterateEjNS0_6SearchERKNS0_9EquationsERj
commands
silent
echo ENTER Newton iteration\n
bt 4
continue
end
run
GDB
for side in fix2 publication4; do
    snapshot=$w/$side
    trace=$snapshot/mature-accept
    mkdir "$trace"
    { cat "$snapshot/same-duration/case.prm"; echo "set Output directory = $trace/output"; } > "$trace/case.prm"
    taskset -c 8 gdb -nx --batch -iex 'maint set worker-threads 0' -iex 'set auto-solib-add off' \
        -x "$w/mature-accept.gdb" --args "$snapshot/prefix/bin/aspect-release" "$trace/case.prm" > "$trace/trace.log" 2>&1
    rg '^\*\*\* Timestep|^ENTER|exited normally' "$trace/trace.log"
done
```
