# Growing midpoint linear corrections

In either solver ASPECT advances the ordinary temperature and companion fields, then assembles the growing midpoint equations against an immutable accepted native history. For each attempted duration Δt, the three FE blocks are displacement increment (Δt/2)v in metres, pressure divided by the shear modulus G, and midpoint Bernstein phase. The pressure test is the negative divergence of the displacement. The mechanical residual uses native material area weights in m² and stage deviatoric stress divided by G. The phase test includes local cohesive drive, AT1 fracture and both DG face traces. Mechanical and phase residuals keep their existing physical normalizations. Only the accepted solve installs the endpoint tensors, slip and age.

```prm
subsection Solver parameters
  set Growing fault linear solver = auto
end
```

Use `direct` or `distributed Krylov` to force a choice on the same grid. Both need separate ASPECT velocity and pressure blocks. The global nonlinear scheme remains `single Advection, iterated Newton Stokes` with `midpoint fault phase` as the phase method.

## Measured comparisons

The one-field nine-strip seed passed its direct/Krylov and rank-layout comparisons at 0, 5, 10 and 15 ms, including all accepted Bernstein patches. On two ranks the maximum absolute differences were 2.16e−8 Pa in native stress, 1.87e−9 Pa in fixed-gauge pressure, 2.86e−15 m/s in strip rate, 1.83e−8 rad in strip orientation, and 1.81e−16 J/m in prescribed work. Every formation flag agreed. The direct solver reproduced the pre-change native and FE fields exactly. Its largest ledger difference was 5.20e−15 J/m in stored energy change. The independent frozen four-field nine-strip audit also passed all three clocks; final integrated slip was 1.69302306477e−4 m². Two deliberately rejected solved attempts matched the clean accepted coefficients, native history and ledgers at all three positive clocks. Direct continuation of a Krylov checkpoint passed the physics checks from generations 01 and 03.

| Two ranks, first physical step | Cells | Bordered rows | Direct time | Krylov time | Peak RSS, rank 0 / rank 1 (KiB), direct | Peak RSS, rank 0 / rank 1 (KiB), Krylov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed, 5 ms | 32 | 648 | 1.10 s | 6.39 s | 228656 / 220044 | 224216 / 223432 |
| Refined seed, 5 ms | 128 | 2445 | 45.66 s | 88.92 s | 287776 / 268480 | 253824 / 254008 |
| Prestressed granite disk, 7.5 µs | 738 | 13800 | 103.67 s | 11.85 s | 597580 / 325016 | 365144 / 361328 |

The 4,000-row cutoff keeps both affordable seed controls on direct and moves the granite off the root factorization. The seed required 66 and 243 working-set passes including continuity and subsequent Newton solves. Granite took 29 passes and 3,629 Arnoldi iterations. Its maximum true relative Krylov residual was 1.62e−13. At the granite endpoint every physical comparison passed: maximum absolute native stress difference 3.28e−7 Pa, slip rate difference 8.96e−20 m/s, prescribed-work difference 1.00e−15 J/m. Section angles and formation flags were identical. The measured points bracket the choice; the crossover also depends on working-set changes, number of ranks and local factorization cost.

**One independent-start comparison remains outside its scientific tolerance.** The loaded two-rank remesh reproduces historical direct fields and passes the independent native transfer check. Direct and Krylov agree through 15 ms when resumed from the same 5 ms parent. From independent starts, the first different operation is the continuity correction, with maximum discrepancies of 1.38e−18 m in displacement increment and 1.58e−16 in scaled pressure. At 5 ms, strip 14's accepted angle differs by 1.56553e−7 rad, exceeding the original 1.49048e−7 rad allowance. Later native normal stresses exceed tolerance in cell `25_0:`. The [operator capture](OPERATOR.md), [matched restart and angle-only sensitivity control](REFINED.md) and [strict failures](remesh-strict.txt) retain the evidence. References and tolerances have been preserved.

## Operator and storage

For each frozen trial, write the physical increment as x and the strip resistance increment in Pa as f. The derivative has block rows [A B] and [C I]. The signed local resistance solve has already zeroed the strip residual, so f = −Cx and the condensed physical action is Ax − B(Cx). Both derivatives include the current strip response. In particular a phase perturbation can change the integrated free rate and mobility on a different owner's stress-test row. Prescribed displacements, a physical pressure datum (or one fixed pressure coefficient), and the current phase bounds are affine lifts in this same operator. Hanging-node shape interpolation applies to trial and test functions, including both strip borders. The independent probe compares a free directional difference of the residual, the explicit bordered action and the applied distributed action.

The small direct solver gathers the bordered tangent on rank zero. The distributed solver exchanges sparse row contributions to their owners, stores the two strip couplings on physical-row owners and reduces one vector of strip moments per operator application. Each positive-duration attempt constructs fresh ownership, ghost maps, hanging constraints and stage vectors on the current mesh, including after retry or restart. The three-block initial stage, lower and upper obstacles, lumped phase mass, residual and search direction have owned entries and locally relevant ghosts. Each linearization sets up its local bulk matrix, both strip borders and block preconditioners. Only a working-set change rebuilds the restricted phase inverse within that linearization. The velocity inverse uses local incomplete factorization and the ASPECT block Schur preconditioner. Its pressure mass carries the stage factor 1/(2B), with Maxwell relaxation B. Each change in bound membership rebuilds a restricted positive SIPG fracture-plus-mass preconditioner with subdomain ILU(2). FGMRES starts from the preceding feasible correction when this improves its residual. If its computed residual misses the tolerance, residual polishing can widen the Krylov space from 70 to 280 and then up to 700 directions. The largest ownership partition sets a 64 MiB target for the two families of basis vectors. If the three vectors required by a single Arnoldi direction exceed that target, the solver retains one direction and still enforces the same convergence check. Bulk matrices, maps and other work vectors require additional memory. The code reapplies the constrained operator to verify the actual residual. A failed Krylov solve goes to the simulator's nonlinear failure policy. Neither solver decides when to publish history.

A checkpoint still gathers native material records on rank zero. Resume reads the existing global archive before filtering to cells owned on the new partition. AMR uses cell-attached records. The benchmark's assembled direct oracle also replicates a small matrix on its explicit test path. Neither operation is part of a distributed correction, mask update, continuity projection or line search. To preserve the direct reference at roundoff, native residuals and DG stiffness contributions use fused multiply-add. Direction sampling reads one cell-local array of stage coefficients in basis order. Both layouts therefore evaluate the same point predictor. The local element and native-point cache and the sparse matrix used by the local incomplete factorization remain significant per-rank allocations.

## Replay

The pre-turn recorder in `preturn/` replays the historical nested obstacle solve.
Use its matching installed SDK, which provides `assemble_stage(x, tangent, publish)`
and `solve_linearized_obstacle`. The current growing solver supplies explicit phase
correction rows from its nonlinear step. Its stage assembly can be traced with
the [stage-count replay](../shared-fault-newton/trace-growing.sh).

From the worktree root, use a Release build with the matching benchmark plugin. These commands reproduce the configurations using the existing local dependency installation. Each ASPECT launch uses a fresh directory. The comparison script expands includes and preserves each effective input, log and wall-clock milestones. Each rank's accepted-history output reports its own peak RSS.

```sh
B=$PWD/build-growing-krylov
I=$B/install
MPI=/opt/openmpi/5.0.6/bin/mpiexec
EXE=$I/bin/aspect-release
PLUGIN=$B/operator/plugin/libgrowing_fault_checks.release.so
REC=refactoring/phase-field-fault/results/growing-krylov
cmake -S . -B build-6b/release -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_BUILD_TYPE=Release \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DASPECT_INSTALL_EXAMPLES=ON -DCMAKE_INSTALL_PREFIX="$I"
cmake --build build-6b/release --target aspect -j4
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -P build-6b/release/cmake_install.cmake
cmake -S benchmarks/growing_fault -B "$B/operator/plugin" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$B/operator/plugin" -j2
MPIEXEC="$MPI" bash "$REC/qualify_seed.sh" "$EXE" "$PLUGIN" "$B/verified"
python3 benchmarks/growing_fault/check_midpoint_correction.py "$EXE" "$PLUGIN" "$B/operator/qualified" --ranks 1 2 --mpiexec "$MPI"
python3 benchmarks/growing_fault/compare.py build-5a-repair/donor-two/output "$B/verified/lifecycle/principal/output"
```

The reference executable was preserved in the earlier unified-stress install. Its SHA-256 is `336239682179167dfb7789dc3cf9c35389b44db129a1b7f61ddbc4c47bdbd7fe`. Its growing equations and solver sources match the reviewed `a58cd87ef` baseline. The following command omits the new solver parameter and uses the public one-field input.

```sh
python3 benchmarks/growing_fault/check_midpoint_solvers.py run build-unified-stress/install/bin/aspect-release \
  "$B/baseline/seed-r2" --solver previous --mpiexec "$MPI"
python3 benchmarks/growing_fault/check_midpoint_solvers.py compare "$B/baseline/seed-r2/output" "$B/verified/direct-r2/output"
```

## Bounded granite startup

The 48-strip disk input runs one positive step to 7.5 µs from the production granite prestress. For a server pilot, copy the installed inputs together to an empty run directory. The included material, phase, wall velocity and RSF parameters match the previously measured 48-strip specimen. Use the server's MPI launcher and matching installed Release executable. This example has no external plugin.

```sh
mkdir granite-startup
for deck in granite_krylov_startup granite_prestress_disk_60us granite_prestress_uniform_60us granite_fault_growth; do
  cp "$I/benchmarks/granite_fault_growth/$deck.prm" granite-startup/
done
(cd granite-startup && "$MPI" -np 2 "$EXE" granite_krylov_startup.prm)
```

On the tested machine, MPI numerical threads were limited with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `DEAL_II_NUM_THREADS=1`. The native exporter includes rank zero and all other owners in its accepted-step memory reports. Local timing includes assembly, nonlinear iterations and accepted output. The separately reported linear setup includes matrix and strip data for the current linearization. The solve time includes active-set passes and their restricted phase preconditioners. The direct solver reports both its largest intermediate bordered residual (the strip row is scaled by G) and the condensed residual of the returned free correction. These diagnostics use different denominators.

## Reading the figure and tables

`solver-comparison.png` shows the accepted signed slip rates along the nine-strip seed at 5, 10 and 15 ms. Lines are the direct solver and open circles are the independently advanced Krylov solution. The right panel pairs the two-rank first-step times at 648, 2,445 and 13,800 bordered unknowns. The last pair is the adaptive granite startup, with different physics and working-set demands from the seed. Compare the two methods within each pair. Local runs shared a workstation; these elapsed times establish a useful range for automatic selection, rather than cluster scaling.

Regenerate the figure from the committed `rates.csv` and `steps.csv`, or rebuild those tables from the accepted ASPECT exports. The second command also reads the native exporter’s per-rank peak RSS.

```sh
python3 "$REC/measure.py"
python3 "$REC/measure.py" "$B/verified/"{direct-r1,krylov-r1,direct-r2,krylov-r2,direct16,krylov16,remesh-direct,remesh-krylov,granite-direct,granite-auto}
```

### Executable identity

The timing and matched field runs above used installed Release SHA-256 `8080953439d774832cb6830b4a3e8b983ac4e1b880fe1752f609190985549654`. The final source also allows the minimum FGMRES basis on a partition too large to fit even three vectors in the 64 MiB target. This branch requires over 2.79 million owned physical rows on one process. The final executable SHA-256 was `7e7e80c64a5e9747f67eb333b343226dc52555ee57679fa2b3b40ef60e286716`. Both executables use exactly the same basis dimensions on the measured meshes. The final binary repeated all eight manufactured matrix/correction checks, the pressure-datum remesh, and the 3,262 unit assertions. The two public seed solver runs (26 accepted CSVs each) and the standalone granite input (12 accepted CSVs) reproduced the earlier executable byte for byte. The matching installed test plugin SHA-256 was `df2aeb0da820158880b684eab4e6dac50b84196bf4e7b4732d82e90e97a4b814`. See FINAL_TESTS.md for the hashes and commands for each test.

The two-rank seed and granite replays on the final binary used the usual driver and the four-file standalone recipe above. To compare an entire accepted history directory byte for byte from the worktree root, use:

```sh
python3 - <<'PY'
from pathlib import Path
b=Path('build-growing-krylov')
for name, output in [('direct-r2', b/'release-check/direct-r2/output'),
                     ('krylov-r2', b/'release-check/krylov-r2/output'),
                     ('granite-auto', b/'standalone/output-granite-krylov-startup')]:
    reference=b/'verified'/name/'output'
    files=sorted(p.name for p in reference.glob('*.csv'))
    assert files and files == sorted(p.name for p in output.glob('*.csv'))
    for filename in files:
        assert (reference/filename).read_bytes() == (output/filename).read_bytes(), filename
    print(name,len(files))
PY
```
