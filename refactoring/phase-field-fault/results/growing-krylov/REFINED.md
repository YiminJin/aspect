# Refined growing faults on two ranks

## References and physical tests

The historical coefficient, point, section, friction-pressure and balance CSVs at the first 7.5 µs granite endpoint were reproduced byte for byte with the previous direct executable. The original adaptive granite archive is in `build-granite-local-two-step/output-granite-local-disk-15us`. The historical solver was the rank-zero UMFPACK solve. The comparison for this assignment forces direct and distributed solves in the same installed executable on the same physical specimen.

The granite input keeps the 48 strips, 31.25 mm fine cells, native initial shear of 52,500,004.2031734 Pa, AT1, the two driving walls and the 7.5 µs interval. The initial disk refinement goes from 72 to 288 to 738 cells before the first physical solve. This gives 6,302 velocity, 808 pressure, 3,151 temperature and 6,642 phase DoFs. The correction acts on velocity, pressure, phase and 48 strip resistances, giving 13,800 bordered unknowns. The native observer samples 31,536 material points. Temperature is outside the correction.

The independent transfer test uses a smaller loaded 18-strip fault. After the 5 ms endpoint a quadratic prescribed wall velocity has built a spatially varying stress. For every old cell intersecting a strip, the test independently sums the native tensor and slip integrals before refinement and over that cell's descendants. It also checks first moments of stress and cohesive strain and the independently recovered affine tensor at child points. The two accepted Bernstein phase polynomials are restricted to each child. The zero-duration fracture-energy difference is compared to separate face integration of the change in DG jump penalty. The run then solves on the repartitioned mesh at 10 and 15 ms.

## Resource measurements and scientific comparison

The distributed-solver code in `5ba7b6355` was tested with the installed Release executable of SHA-256 `8080953439d774832cb6830b4a3e8b983ac4e1b880fe1752f609190985549654`. On the 32-to-77-cell remesh, final direct reproduces every historical native point, FE coefficient and strip row at all four clocks exactly. The maximum change in the energy-change column is 1.87e−14 J/m.

**Eight strict comparisons remain open for the independently started remesh trajectories.** At 5 ms the first differing material direction is ID 13, +2.83087e−8 rad (inside its budget). ID 14 selects −0.49047549772989707 rad by direct and −0.49047534117701597 by Krylov, differing by +1.56553e−7 rad against a 1.49048e−7 rad allowance. Both mark the strip formed and retain these directions at 10 and 15 ms. The first out-of-budget stress is at 10 ms, native `(25_0:, 180)`: direct xx −3.487076276020296 Pa, Krylov xx −3.487074439538068 Pa, difference +1.83648e−6 Pa, allowance 1.34871e−6 Pa. At 10 ms the strict native xx and yy checks fail, and at 15 ms xx, yy and zz fail. All strip state, FE fields and work columns other than that angle pass their original budgets. `remesh-strict.txt` retains the literal checker output at each clock. No benchmark tolerance or direction rule was changed.

The independent transfer check passes for both trajectories. Each moves 12 cells between owners while retaining 18 material IDs, ages and pressure stations. The direct/Krylov phase-restriction defects are 7.29e−16 / 7.91e−16. Across both trajectories the maximum native tensor affine-reconstruction error is 2.71e−13 Pa; replacing stress by a parent cell average would give an 8.724 Pa error. The direct and Krylov fracture-energy jumps are 1.7304430540081954 and 1.7304430540081972 J/m. Independent face quadrature gives 1.730443054008221 and 1.730443054008218 J/m respectively.

**The common-parent and angle-only tests both pass all original budgets.** With the same accepted 5 ms checkpoint, direct and distributed continuations differ by at most 5.30e−11 Pa in stress, 1.59e−16 m/s in slip rate and 2.09e−17 J/m in wall work at 10 and 15 ms. In the separate sensitivity experiment, replace just the four differing 5 ms directions in the direct state with those from the Krylov run, then continue with direct. The first failing 10 ms xx difference drops from +1.83648e−6 to −6.70206e−8 Pa at the same physical point. Over all native samples at 15 ms the maximum xx difference drops from 1.76392e−5 to 3.57507e−7 Pa. This establishes that the first angular choices account for the out-of-budget later stresses on this specimen. The independent fresh-start comparison retains all eight failures.

**Granite passed both comparisons at 7.5 µs.** The final direct reproduces the historical physical rows exactly (energy change differs by 2.21e−12 J/m). Against this same-build direct run, the largest distributed differences were 3.28e−7 Pa in native stress, 8.39e−7 Pa in FE pressure, 1.94e−15 in native phase, 8.96e−20 m/s in signed strip rate and 9.99e−16 J/m in wall work. Both report the same formed flags and angles. The direct and automatic runs used 29 working-set passes (1 for continuity, 27 for the initial coupled correction, 1 for the last). Krylov took 3,629 Arnoldi iterations across those passes; maximum true relative residual 1.62e−13. Starting at the first physical header, direct took 103.67 s and Krylov 11.85 s. Peak RSS (rank 0, rank 1) was (597,580, 325,016) KiB for direct and (365,144, 361,328) KiB for Krylov. Independent local checks shared the machine. These are bounded workstation measurements. On the smaller 657-unknown system both used 68 active-set passes at the first step, and direct was faster (2.05 s vs 6.09 s).

Each timestep's correction count, active-set passes, Krylov iterations, independently recomputed residual, setup time, solve time and the two peak RSS values are recorded in the accompanying `steps.csv`. The step time spans the timestep header to publication of native history. Timings include the configured observers. Native output and the checkpoints remain available in the run directories. The two rank measurements on this workstation establish a local cost and memory tradeoff.

The automatic selector also switched backends within one ordinary two-rank run. The 16 × 8 loaded fixture accepted 5 ms using direct with 2,445 bordered unknowns. Refinement moved 52 cells between owners and increased the mesh from 128 to 308 cells. At 10 ms it accepted using distributed Krylov with 5,797 bordered unknowns. The independent transfer check measured a phase defect of 9.99e−16, a maximum affine tensor defect of 1.99e−13 Pa and a fracture-energy increase of 1.32373932359486 J/m against 1.32373932359502 J/m from face quadrature. The 10 ms solve took 638 active-set passes and 132,535 FGMRES iterations, reaching a maximum true relative residual of 1.573e−13. ASPECT measured 106 s for the complete two-step run. Of those passes, 635 belonged to one obstacle correction.

## Reproducing the experiments

Use a fresh directory for each ordinary simulation. From the worktree root, the installed checker writes the flattened parameter file, launch log, accepted native frames and clocked operation trace into that directory. The granite case needs the installed production executable alone. Its standalone parameter file is `benchmarks/granite_fault_growth/granite_krylov_startup.prm`. The installed solver checker expands that same input. The loaded remesh uses a benchmark plugin to observe the pre-transfer and post-transfer fields.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
D=$PWD/build-growing-krylov
I=$D/install
T=$D/verified
MPI=/opt/openmpi/5.0.6/bin/mpiexec
B=$I/benchmarks/growing_fault/check_midpoint_solvers.py
P=$D/operator/plugin/libgrowing_fault_checks.release.so
R=$I/benchmarks/granite_fault_growth/check_remesh_history.py
# To rebuild the benchmark observation plugin from an installation in a new directory:
# cmake -S "$I/benchmarks/growing_fault" -B "$D/replay-plugin" -DAspect_DIR="$I/lib/cmake/Aspect"
# cmake --build "$D/replay-plugin" -j2
# P=$D/replay-plugin/libgrowing_fault_checks.release.so
python3 -Bu "$B" run "$I/bin/aspect-release" "$T/remesh-direct" --case remesh --solver direct --plugin "$P" --mpiexec "$MPI"
python3 -Bu "$B" run "$I/bin/aspect-release" "$T/remesh-krylov" --case remesh --solver 'distributed Krylov' --plugin "$P" --mpiexec "$MPI"
for method in direct krylov; do
  python3 -Bu "$R" "$T/remesh-$method/output" --ranks 2 > "$T/remesh-$method/transfer.json"
done
python3 -Bu "$B" run "$I/bin/aspect-release" "$T/granite-direct" --case granite --solver direct --steps 1 --mpiexec "$MPI"
python3 -Bu "$B" run "$I/bin/aspect-release" "$T/granite-auto" --case granite --solver auto --steps 1 --mpiexec "$MPI"
python3 -Bu "$B" compare "$T/granite-direct/output" "$T/granite-auto/output"
python3 -Bu "$B" compare "$T/remesh-direct/output" "$T/remesh-krylov/output"
```

To isolate differences inherited from the first direction selection, start both solvers from one copy of the **same accepted post-remesh checkpoint**. Slot 02 holds the 5 ms accepted state and the next solve clock of 10 ms. ASPECT restores the repartitioned native history and the field bases from those checkpoint files. Use the ordinary checker on exactly the two frames written by these continuations.

```sh
for method in direct krylov; do
  C=$T/remesh-parent-$method
  mkdir -p "$C/output/restart"
  cp -a "$T/remesh-direct/output/restart/02" "$C/output/restart/"
  printf '02\n' > "$C/output/restart/last_good_checkpoint.txt"
  cp "$T/remesh-$method/input.prm" "$C/input.prm"
  printf '\nset Resume computation = true\nset Output directory = %s/output\n' "$C" >> "$C/input.prm"
  "$MPI" -np 2 "$I/bin/aspect-release" "$C/input.prm" > "$C/log" 2>&1
done
python3 -Bu "$B" compare "$T/remesh-parent-direct/output" "$T/remesh-parent-krylov/output" --from-step 2
python3 -Bu "$B" compare "$T/remesh-direct/output" "$T/remesh-parent-direct/output" --from-step 2
```

The angle-only control copies the same slot, reads and verifies the 18 direct angles by material ID against that checkpoint, and substitutes the corresponding 5 ms Krylov angles **in memory** just before the next physical solve. It keeps the direct parent stress, phase, slip, friction state, strip IDs and formed flags. This measures the stress sensitivity to angles already selected at 5 ms. The control has its own directory and external DSO. No production hook or stored reference is modified.

```sh
A=$PWD/refactoring/phase-field-fault/results/growing-krylov/angle-control
cmake -S "$A" -B "$D/replay-angle-plugin" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$D/replay-angle-plugin" -j1
python3 -Bu "$A/replay.py" "$I/bin/aspect-release" "$P" "$D/replay-angle-plugin/libswap_saved_angles.release.so" \
  "$T/remesh-direct" "$T/remesh-krylov" "$T/remesh-angle-only" --mpiexec "$MPI"
```

An additional 16 × 8 variant of the same loaded remesh exercises automatic reselection during a physical run. Only the starting grid, output path and end clock differ from the small auto case.

```sh
C=$T/auto-remesh
mkdir "$C"
PYTHONPATH="$I/benchmarks/growing_fault" python3 -B - "$C" "$P" <<'PY'
from check_midpoint_solvers import CASES, parameter_text
from pathlib import Path
import sys
c = Path(sys.argv[1])
(c/'input.prm').write_text(parameter_text(CASES['remesh']) + f"""
set End time = 0.01
set Output directory = {c}/output
set Additional shared libraries = {sys.argv[2]}
subsection Geometry model
  subsection Box
    set X repetitions = 16
    set Y repetitions = 8
  end
end
subsection Solver parameters
  set Growing fault linear solver = auto
end
""")
PY
"$MPI" -np 2 "$I/bin/aspect-release" "$C/input.prm" > "$C/log" 2>&1
python3 -Bu "$R" "$C/output" --ranks 2
```
