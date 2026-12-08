# Growing Newton, DG publication and formed-band comparison

The structural numerical baseline is commit 2, `2f55cc2ba5c19d4cf2abf5939d85565e36c9b0c0`. Its Release executable SHA-256 is `7a713b17981e7eb42b61a59ee8cc8b4c68fcab0a525481c9356ef71362b40c48`. The growing benchmark library digest is `d339c7cb6157974d0e0f191c2f293d263eaca623018d8a12c2f62a396237f60c` and the formed-band library digest is `8006e68b6cbdfd37fc0d3cac5f6152f129e941dce815cfe92ce876536728b817`. The tests used one computational thread per process. Serial work used CPU 3 and the two MPI ranks used CPUs 3 and 6. Each comparison holds the executable's input, linear solver and MPI layout fixed.

Run the following from the worktree root. Each snapshot has a Release executable in `prefix/bin` and its own matching libraries in `plugins`. The GDB checks use Linux x86-64 Release entry symbols and never change solver data. Supply a fresh results destination for each invocation.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib:${LD_LIBRARY_PATH:-}
export OMPI_MCA_accelerator=null
r=refactoring/phase-field-fault/results/fault-timing-publication
w=$PWD/build-fault-timing
mpi=$w/mpi-growing
taskset -c 3 "$r/replay-growing.sh" "$w/fix2" "$mpi" "$w/replay2"
taskset -c 3 "$r/replay-growing.sh" "$w/entry3" "$mpi" "$w/replay3" "$w/replay2"
taskset -c 3 "$r/replay-growing.sh" "$w/publication4" "$mpi" "$w/replay4" "$w/replay2"
```

## Newton and acceptance

The nine-strip seed has scaled mechanical tolerance 1e−9 and mass-projected phase tolerance 1e−7 on the final plane map. The terminal state is checked after exhausting the correction allowance.

| Accepted clock | Corrections | Full prescribed solves | Last fraction tried on each direction | Final mechanics / projected phase |
|---|---:|---:|---|---|
| 5 ms | 3 | 5 | 1/64, 1, 1/16, 1, 1 | 7.99786e−13 / 1.41772e−11 |
| 10 ms | 3 | 4 | 1/32, 1, 1, 1 | 1.10400e−14 / 2.84628e−12 |
| 15 ms | 5 | 8 | 1/2, 1/8, 1, 1/256, 1, 1/256, 1, 1 | 3.14947e−12 / 1.01871e−9 |

The driver starts each direction at 1 and halves on backtracking. A physical direction can be superseded by a positive-model direction. Each clock also required one continuity solve. With one correction permitted, the `1e-7` phase fixture reached 1.686128278e−12 / 0 and accepted. The `1e-4` fixture returned 9.62799e−9 / 0 and wrote no endpoint. Allowing two corrections gave 6.340837258e−16 / 0. With ASPECT cutback enabled the latter problem accepted 1.25 ms at 3.562824530e−10 / 0 after rejecting 5 and 2.5 ms. The final-plane fixture changed its terminal mechanical norm from 3.16862e−11 to 1.60154e−10 and rejected at 1e−10.

The live GDB stacks on commits 3 and 4 reached `Simulator<2>::solve_timestep` → `Simulator<2>::solve_coupled_fault_newton` → `GrowingFault::advance_midpoint` → `GrowingFault::solve_midpoint` → `FaultNewton::iterate`.

The growing replays of commits 3 and 4 each matched all 370 accepted native, DG, section and work files from commit 2 byte for byte on identical backends and layouts, including the 88 seed files, 66 lifecycle records and 28 formed-band records. All 115 ordered three-step seed events and 12 last-correction events matched, including fractions, plane changes, assemblies, true linear residuals and convergence outcomes. The two candidate executable SHA-256 digests were `6da5be8091e8a3c655ba101da1a7950a2de946704be7e98d52b65aaedb547e68` and `183b4db758847db0eb7d97201d4cae1f934e84aab6e806bae6ed247ce9581313`, respectively. The Python fracture-energy reconstruction visits a hash-based cell collection. Different Python hash seeds produced a 1.78e−15 J/m difference in its printed first fracture-energy increment over identical exported files. The replay fixes `PYTHONHASHSEED=0` for this postprocessing command.

## Accepted fields and work

On the 8×4 seed, the independent reference reconstructs signed RSF force, midpoint stress and the unprojected endpoint from the returned velocity, transported parent and phase. It projects each cell's endpoint using a native-area-weighted DGQ2 mass solve. It checks all 864 DG xx, yy and xy coefficients at each clock against the exported coefficients, and the reconstructed native tensor including plane-strain zz against the exported points. The coefficient tolerance is 1e−6 Pa plus 1e−7 relative. At 5, 10 and 15 ms the maximum coefficient defects were 4.55e−13, 1.85e−12 and 1.42e−12 Pa. Independently integrating the projected minus unprojected energy density, including zz and twice the xy product, gives −1.05471113728e−6 and −1.27509694353e−5 J/m at 10 and 15 ms. The maximum absolute ledger discrepancy over the three clocks was 8.03e−18 J/m, within 1e−15 J/m plus 1e−10 relative.

Across direct and distributed Krylov and one and two ranks, the first-interval independent signed slip-rate reconstruction differed by at most 5.71e−27 m/s. The signed RSF resistance error was at most 1.43e−14 Pa and work-adjoint error at most 4.89e−27 J/m. The 4×4 formed band recovered mature and growing rates of 1.0008532329789759 and 0.8938403169432224 m/s at 25 ms, within 4e−10 m/s of the respective independent rates. At 50 ms the growing section had 0.03079934677510424 m mean cumulative slip, 8.619902269199038 s mean age, and 0.023429830591745197 J/m cohesive energy.

The two-rank lifecycle check compared every accepted field, native point, section and ledger entry at 5, 10 and 15 ms with clean values, using its existing 1e−12 absolute and relative tolerances. Restoring the 5 ms checkpoint reproduced both remaining endpoints. The retry trajectory solved and discarded one 9.55 ms interval, then repeated a 5 ms interval at identical duration. The one-rank debugger replay records the actual growing endpoint handler, DG publisher and each section's rate/age update.

| Attempt | Endpoint handler entries | DG publisher entries | Individual age updates |
|---|---:|---:|---:|
| Physical initialization, zero duration | 1 | 1 (early return) | 0 |
| Each accepted positive step at 5, 10 and 15 ms | 1 | 1 | 9, IDs 0–8 once each |
| Rejected 9.55 ms attempt from the 5 ms parent | 0 | 0 | 0 |
| Rejected 5 ms attempt from that same parent | 0 | 0 | 0 |

The one-correction fixture independently checks zero-duration publication with nonuniform initial shear $\tau_{xy}=100xy$ Pa. All 864 nodal stress coefficients matched the prescribed xx, yy and xy functions exactly. All eight section ages remained 10 s and cumulative slip remained zero.

The nine-strip loaded seed also checks finite true free-row residuals, signed bound reactions and physical tangents for both backends and rank layouts. The older strict two-rank direct comparison against Increment 1 remains at 10 ms, native zz on cell `0_0:`, point 29. Its difference was −2.635e−6 Pa for a 1.103e−6 Pa budget. That comparison has a different numerical baseline.
