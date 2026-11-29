# Initial stress at the mechanics quadrature points

The Release runs used one MPI rank and one numerical thread. The initial composition plugin supplies distinct Cartesian components in Pa in the field order `phase_field, stress_yy, stress_xy, stress_xx`. The final mesh resolves its piecewise quadratic yy profile. At the fine native points the coarse interpolation of yy differs by up to 0.01248575 Pa. This distinguishes re-evaluation on the refined mesh from prolongation of the coarse initial polynomial.

| Source and clock | Cells | Points | Maximum component error (Pa) |
|---|---:|---:|---:|
| Mature parent entering initialization Stokes solve, 0 s | 4 | 36 | 8.88e−15 |
| Growing native stress before adaptive refinement, 0 s | 1 | 144 | 3.55e−15 |
| Growing native stress after adaptive refinement, 0 s | 4 | 288 | 5.33e−15 |
| Growing published native tensor, 0 s | 4 | 288 | 5.33e−15 |
| Growing transported parent of first physical solve, 0.001 s | 4 | 288 | 5.33e−15 |
| Growing pre-refinement output with coarse solve skipped, 0 s | 1 | 144 | 3.55e−15 |
| Same skipped-solver run, first physical parent at 0.001 s | 4 | 288 | 5.33e−15 |

The mature case uses one initial global refinement under its fixed-mesh contract. The probe samples the production endpoint stress after preparing the parent and before the Stokes solve. At the sample it supplies zero slip weight and zero velocity gradient to isolate the incoming stress; the independent answer includes the initialization relaxation factor exp(−G Δt/η). All three growing comparisons on the fine mesh gave errors of 1.33e−15, 1.33e−15, 5.33e−15 and 1.55e−15 Pa for xx, yy, xy and zz. Cohesive strain remained exactly zero. Both formulations and the extra skipped-solver configuration accepted the first physical step. The finite normal inputs 1e308 and 1e308 Pa were rejected during initial setup because the reconstructed zz overflowed.

The pre-change executable at `6e30a69b1` has the same production tree as the reviewed `d59b4e5f4`. Its growing calculation supplied 0 Pa at the first native xx point, where the initialized field gives −3.983391463809254 Pa. Its mature parent matched within 8.88e−15 Pa. During repair, a run with both `Skip solvers on initial refinement = true` and `Run postprocessors on initial refinement = true` reached the ordinary growing history writer before the first solve and found no native records. In `760c4bbd3` the material binds these records when ASPECT completes composition initialization. The same test now reads the 144 coarse points before any solve. A physical retry clears the candidate and a checkpoint continuation restores the archived point and strip data.

From the repository root, using a fresh destination under `build-stress-inputs/initial`:

```bash
P="$PWD/build-stress-inputs/install"
W="$PWD/build-stress-inputs/initial"
S=benchmarks/growing_fault/stress_initialization
cmake -S "$S" -B "$W/probe" -DAspect_DIR="$P/lib/cmake/Aspect"
cmake --build "$W/probe" --parallel 1
python3 "$S/check.py" "$P/bin/aspect" "$W/probe/libinitial_fault_stress.release.so" "$W/final-760c4bbd3"
```

The analytic checker uses independent expressions at each recorded physical position. The native out-of-plane comparison uses zz = −(xx + yy). The cell and point counts are checked on every grid. The first incorrect observation ends the comparison. The old executable and its matching probe can be exercised separately:

```bash
OLD="$PWD/build-formed-mechanics/install"
git diff --exit-code 6e30a69b1 d59b4e5f4 -- source include
cmake -S "$S" -B "$W/probe-before" -DAspect_DIR="$OLD/lib/cmake/Aspect"
cmake --build "$W/probe-before" --parallel 1
python3 "$S/check.py" "$OLD/bin/aspect" "$W/probe-before/libinitial_fault_stress.release.so" "$W/baseline-refinement"
```

## Loaded remesh, retry and checkpoint

The ordinary positive-phase growing specimen started with (15, −8, 30) Pa, a prescribed zero incoming stress and 16 material strips. It refined from 32 to 77 active cells after accepting 5 ms. The first accepted frame contains 2,304 native points and the refined frames each contain 3,384. The clean run accepted 5, 10 and 15 ms in three transports. Retrying twice from the 5 ms parent took five transports. The retry's nodal coefficients, native tensors, phase, cohesive history, signed slip and strip records matched the clean output exactly at all three clocks. All energy and work entries also matched exactly; the 10 ms clock differed by −1.73e−18 s. Resuming checkpoint 02 took two transports and matched every keyed column of the clean 10 and 15 ms frames exactly. The tracked checker retained its absolute and relative tolerances of 1e−12.

The independent remesh check recovered the old Q2 stress polynomial from the physical samples on each refined parent. It predicted the new child stresses to 7.46e−14 Pa; replacing the parent by a constant gives 0.194801 Pa error. The largest stress integral change across a cell/strip intersection was 3.33e−16 Pa m². The maximum phase change at corresponding physical points was 1.17e−15 and both stored signed and absolute shear moments passed. This run used one rank; it exercised cell subdivision on that owner.

```bash
cmake -S "$P/benchmarks/growing_fault" -B "$W/growing-plugin" -DAspect_DIR="$P/lib/cmake/Aspect"
cmake --build "$W/growing-plugin" --parallel 1
python3 refactoring/phase-field-fault/results/transport-all-faults/lifecycle.py \
  "$P/bin/aspect" "$W/growing-plugin/libgrowing_fault_checks.release.so" "$W/remesh-lifecycle" \
  --positive --remesh --ranks 1
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmarks/granite_fault_growth/check_remesh_history.py \
  "$W/remesh-lifecycle/clean/output" --ranks 1 > "$W/remesh-history.json"
```
