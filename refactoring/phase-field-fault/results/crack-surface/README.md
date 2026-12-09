# Crack-surface rows and cohesive onset

The implementation baseline was `bd37324db87174f1d8470dfca4326980371e5a76`. Commit `6fa4f53bb` repairs the archive checker, `39775e132` implements the common surface operator, and `98efe49bf` enables CZM in the fault. Commit `a11ce68b6` moves the section-rate integrals into growing mechanics. Commit `b708a2665` preserves the installed geometry-validation entry point. The nonuniform direct and Krylov cases passed through 15 ms on one and two MPI ranks. The seed responds to the number of accepted steps during its initial relaxation. The measured spatial evolution qualifies the discrete equations over this interval. Propagation speed, mesh convergence and a material traction–separation curve remain unqualified.

## Equations and owners

`FaultStageSystem::assemble_stage` evaluates mechanics and the signed resistance against the accepted incoming state. Its stage unknowns are displacement $h u$, scaled pressure $p/G$, and midpoint Bernstein phase $d_m$, with $h=\Delta t/2$. The irreversible interval is $d_0\le d_m\le(1+d_0)/2$. The returned endpoint is $d_1=2d_m-d_0$. The material publishes it after the repeat decision. The plane selector, its physical sampling radius of $2\ell$, the native mechanics integration and the time integrator use the baseline implementations.

For $\alpha(d)=a d+b d^2$, the phase-field module now owns the complete surface equations on the two-dimensional DG space. Let $m_i=\int N_i\,dA$, $M_{ij}=\int N_i N_j\,dA$, and $H$ be the symmetric interior penalty gradient matrix including $2\ell^2$. Each owner integrates its test rows with neighboring trial traces, including coarse/fine interfaces. The normalized residual and its stage derivative are $a m+(2bM+H)d_m$ and $2bM+H$. The coupled row subtracts the mechanically supplied driving load before classification. In physical units $E_h(d)=K_f[a m^T d+d^T(2bM+H)d/2]$ in J/m, where $K_f=G_c/(c_0\ell)$ is in Pa. The common operator supplies both the endpoint ledger and the energy difference from the incoming coefficients.

For AT1 the local stage tangent vanishes and its matrix is empty. For CZM the physical derivative adds $-2M$. For AT2 it adds $+2M$. The projected predictor and alternative search system both use $H+\mathrm{diag}(m)$. The free-phase Krylov preconditioner restricts that positive metric to the free rows. Bound projection continues to scale the original physical residual by $m_i$. The ordinary reporter measures the broken cell-gradient energy. The midpoint solver and its AMR reference include the interface work.

Read the normal call path and operator in the following files. The old AT1 header remains a compatibility include. Material calibration and restart identity live with the strip material.

```text
source/simulator/solver/growing_fault_step.cc
source/simulator/solver/phase_field_fault_assembly.cc
include/aspect/phase_field/fracture_rows.h
source/phase_field/fracture_rows.cc
source/material_model/phase_field_fault/strip_material_history.cc
benchmarks/growing_fault/growing_seed_czm.prm
```

## Transport archive check

The comparison now requires the expected step numbers, clocks and durations for each case. It checks retry decisions, substep counts, termination or the intended rejection, accepted rank shards and physical component identities. The mature, constraint and scalar suites recovered all 54, 6 and 58 expected publications. The five checkpoint path comparisons also passed. With both clean logs truncated, the first case found an empty attempt list where steps 0, 1, 2 were required. Removing the spatial output family from both clean directories failed on missing `spatial-0`.

```sh
checker=refactoring/phase-field-fault/results/stress-history/trace_compare.py
old="$PWD/build-history-handoff/A"
new="$PWD/build-history-handoff/B"
python3 -B "$checker" "$old" "$new"
for negative in log family; do
  scratch=$(mktemp -d)
  for side in A B; do
    input="$PWD/build-history-handoff/$side/mature-transport/clean"
    case_dir="$scratch/$side/mature-transport/clean"
    mkdir -p "$case_dir"
    cp -as "$input/output" "$case_dir/output"
    if test "$negative" = log; then
      touch "$case_dir/run.log"
    else
      ln -s "$input/run.log" "$case_dir/run.log"
      rm "$case_dir/output/spatial-0"
    fi
  done
  if python3 -B "$checker" "$scratch/A" "$scratch/B"; then exit 1; fi
done
```

## Build and numerical layout

The preserved pre-increment Release executable and SDK are in the B snapshot from the preceding handoff. The surface-only admission snapshot was saved before enabling CZM in growing mechanics. The later fault executable and plugin were also preserved before the independent section-reduction move. GCC 12.4.0, deal.II 9.6.2 and Open MPI 5.0.6 were used throughout. The local launcher pins one thread per rank on cores 8 and 10. Benchmarks use fresh directories. The solver and diagnostic code were built through the configured Release checkout and its plugin SDK. The complete ordinary unit suite passed 3,525 assertions in 86 test cases.

```sh
source build-pressure-velocity/env-bulk.sh
w="$PWD/build-crack-czm"
release="$PWD/build-maxwell-curve/release"
mkdir -p "$w"
cmake -S . -B "$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$release" --target aspect.exe.release -j2
cmake -S benchmarks/growing_fault -B "$w/growing" -DAspect_DIR="$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/growing" -j1
mkdir "$w/unit"
(cd "$w/unit" && "$release/aspect-release" --test)
```

The locally preserved Release executables have the following SHA-256 digests. The incremental build retained a configure-time revision banner, so use the digest to identify a replay binary.

| Executable | SHA-256 |
|---|---|
| Pre-increment transport baseline | `3fcebaa09496e10b181f4ec02e927f6bc0acecb790f3382d88a493f43cbf5e25` |
| Generic surface operator, before fault admission | `79ab31c38bbde65f3c1652af132056ca78af4da10d658826326412a60f20b79f` |
| CZM fault, before the section reduction moved | `dbe58ddcc7e6745ffa6b1346e96304565662ab89da7f71da95ce600532b60d50` |
| Final SDK-compatible Release | `762867a8d9d1ed668d067854a585b1a8adf92ddcc5f1c5f96306d0b653f12f40` |

## Independent surface equations

The unit-square fixture has 17 DGQ2 Bernstein cells and 153 independent test rows. It has eight coarse/fine face pieces, four of which cross the two-rank partition. The seven-point physical Gauss reference finds each face from rectangle intersections. It integrates each side's test and trial traces at the same physical points, including the two consistency terms and the penalty. The reference applies natural exterior flux. Its mesh search, Bernstein basis evaluation and crack-density polynomials are independent of the C++ implementation.

The row probe holds the incoming coefficients fixed, uses a discontinuous manufactured phase in the interior of the bounds, and perturbs the stage by ±10⁻⁴ times a nonuniform direction. At both endpoints it evaluates the full discrete energy in J/m. The following maxima cover both rank layouts. Rows and tangent actions are normalized by Kf and have units m². The midpoint identity column includes both the difference of the two endpoint energies and the separately accumulated ledger change.

| Geometry | Residual error (m²) | Tangent action error (m²) | Centered tangent error (m²) | Endpoint energy error (J/m) | Midpoint identity error (J/m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AT1 | 1.67e−15 | 1.34e−15 | 5.82e−12 | 2.28e−13 | 2.90e−13 |
| CZM | 1.53e−15 | 2.67e−15 | 9.40e−12 | 1.21e−13 | 9.60e−14 |
| AT2 | 1.81e−15 | 1.78e−15 | 6.47e−12 | 3.06e−13 | 3.47e−13 |

The residual and tangent budgets are 1.01e−11 m², and centered differencing allows 2.02e−9 m². Energy checks use 1e−12 times the larger of one J/m and the endpoint magnitude. On the same unit square, subtracting the exact continuous gradient terms for d=(1+x)/4 and v=q=x recovered the local energy, tested residual and tested tangent. The three results were (3/8, 1/2, 0) for AT1, (29/48, 7/12, −2/3) for CZM and (7/48, 5/12, 2/3) for AT2, all within 1.4e−14 of their analytic integrals.

Dropping a hanging subface changes its maximum absolute action by 0.621 m². The two private CZM variants both failed the original tangent check at row zero on both layouts. Omitting −2M gave −0.002839973845 m² and lumping it gave −0.003186292549 m², against the independent −0.003786123540 m² and a 1.00833e−11 m² budget. The largest defects anywhere on the mesh were 0.004794354 and 0.009229950 m² respectively. The standalone phase-field energy reporter also passed its ordinary affine, validation and rank-local rejection checks. On the two-rank affine AT2 case it measured 2.333333333333333 J/m local and 0.1562500000000001 J/m gradient, with eight owned cells per rank.

At 5 ms the AT1 material's loaded-remesh fixture went from 32 to 77 cells. Twelve cells migrated on the two-rank layout. Reconstructing the two accepted Bernstein polynomials from native point samples and independently integrating the full functional gave 6.54571350249 J/m before transfer and 8.27615655650 J/m after. On both layouts the largest error was below 3.74e−14 J/m. The independent change in the face penalty was 1.73044305400822 J/m. Each clean trajectory accepted three positive steps with zero repeats.

The following commands use the preserved Stage 2 executable, growing checks DSO and one numerical thread per rank. The AMR exporter tests all three laws on the same FE mesh. The standalone surface-energy driver uses the simple material.

```sh
source build-pressure-velocity/env-bulk.sh
d="$PWD/build-crack-czm/rows"
bin="$d/bin/aspect-release"
plugin="$d/bin/libgrowing_fault_checks.release.so"
mkdir -p "$d/bin"
cp build-crack-czm/aspect-surface "$bin"
cp build-crack-czm/surface-plugin/libgrowing_fault_checks.release.so "$plugin"
for n in 1 2; do
  dir="$d/r$n"
  mkdir "$dir"
  cat > "$dir/run.prm" <<PRM
include $PWD/benchmarks/growing_fault/hanging_faces.prm
set Additional shared libraries = $plugin
set Output directory = output
PRM
  (cd "$dir" && "$mpi" -np "$n" "$bin" run.prm >log 2>&1)
  python3 -B benchmarks/granite_fault_growth/check_fracture_rows.py "$dir/output" --ranks "$n" > "$dir/rows.json"
  taskset -c 8 python3 -Bu refactoring/phase-field-fault/results/transport-all-faults/lifecycle.py \
    "$bin" "$plugin" "$d/remesh-$n" --remesh --clean-only --ranks "$n" --mpiexec "$mpi" > "$d/remesh-$n.log"
  taskset -c 8 python3 -Bu benchmarks/granite_fault_growth/check_remesh_history.py \
    "$d/remesh-$n/clean/output" --ranks "$n" > "$d/remesh-$n.json"
done
taskset -c 8 python3 -Bu benchmarks/phase_field_surface_energy/check.py "$bin" "$d/energy-1"
taskset -c 8 python3 -Bu benchmarks/phase_field_surface_energy/check.py "$bin" "$d/energy-2" --mpi "$mpi"
```

The final growing implementation also ran the same loaded-remesh input with CZM selected, using one MPI rank. The three 5 ms attempts were all accepted. They used 7, 6 and 3 prescribed-row solves, including 1, 2 and 1 positive directions. At the 5 ms refinement the full CZM fracture energy increased from 8.040310617163602 to 9.325584223510729 J/m. The independent endpoint discrepancies were 3.20e−14 and 3.74e−14 J/m. The independently integrated change in the face penalty was 1.285273606347144 J/m, compared with the observed mesh-transfer energy change of 1.285273606347127 J/m.

```sh
source build-pressure-velocity/env-bulk.sh
dir="$PWD/build-crack-czm/rows/remesh-CZM-1"
bin="$PWD/build-maxwell-curve/release/aspect-release"
plugin="$PWD/build-crack-czm/growing/libgrowing_fault_checks.release.so"
mkdir "$dir"
cp benchmarks/growing_fault/{growing_seed,loaded_remesh}.prm "$dir"
cat > "$dir/run.prm" <<PRM
include loaded_remesh.prm
set Additional shared libraries = $plugin
set Output directory = output
subsection Phase field
  set Crack geometry = CZM
end
PRM
(cd "$dir" && taskset -c 8 "$bin" run.prm >log 2>&1)
taskset -c 8 python3 -Bu benchmarks/granite_fault_growth/check_remesh_history.py "$dir/output" --ranks 1
```

## Frozen cohesive CZM storage

On the imposed uniform frozen patch, CZM cohesion was 112.83791670955125 Pa, compared with 86.60254037844386 Pa in the AT1 patch. Their ratio is sqrt(2·(8/3)/π), which preserves m=4 at the same G, Gc and ℓ. This preserves the independent scalar midpoint reference for mechanical response. On both rank layouts all 144 phase coefficients kept their initial values and all four planes stayed horizontal. Uniform d=0.2 on the unit square gives E=100(2·0.2−0.2²)/(π·0.25)=45.83662361046586 J/m. All three endpoint energies agreed within 2.80e−12 J/m and every phase-work entry was zero. The 50 ms step's midpoint excess was 0.09042675894 Pa, compared with 0.03137254902 Pa with cleared incoming strain. At 75 ms both layouts retained 0.000137876442045 J/m of recoverable shear storage and 0.0025 m slip. Every positive attempt converged with one correction and zero retries.

```sh
source build-pressure-velocity/env-bulk.sh
w="$PWD/build-crack-czm"
d="$w/rows/frozen-czm"
b="$PWD/benchmarks/growing_fault/formed_reduction"
cmake -S benchmarks/fixed_fault/bulk_stokes_patch -B "$w/bulk" -DAspect_DIR="$PWD/build-maxwell-curve/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/bulk" -j1
mkdir -p "$d/input"
cp "$b"/{common.prm,growing.prm,frozen_trial.py} "$d/input"
sed -i 's/set Crack geometry = AT1/set Crack geometry = CZM/' "$d/input/common.prm"
sed -i 's/set Cohesion = 86.60254037844386/set Cohesion = 112.83791670955125/' "$d/input/growing.prm"
PYTHONPATH="$d/input:$b" taskset -c 8 python3 -Bu - "$PWD/build-maxwell-curve/release/aspect-release" "$w/bulk/libbulk_stokes_patch.release.so" "$w/growing/libgrowing_fault_checks.release.so" "$d" "$mpi" <<'PY'
import sys
from math import pi
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from frozen_trial import run
from check_frozen_trial import measure, table, fields, compare
binary, bulk, growing, work, mpi = sys.argv[1:]
args = SimpleNamespace(aspect=Path(binary), plugin=Path(bulk), dashpot_plugin=Path(growing), work=Path(work), mpiexec=mpi)
for n in (1,2):
    run(args, f'imposed-{n}', 'growing', ranks=n, prescribed=True)
    out = args.work/f'imposed-{n}/output'
    initial = fields(out, 0)[7]
    print(measure(out, mature=False, imposed=True))
    for step in (1,2,3):
        np.testing.assert_array_equal(fields(out, step)[7], initial)
        book = table(out/f'balance-{step:04}.csv')[0]
        np.testing.assert_allclose(book['fracture'], 144/pi, atol=(144/pi)*1e-12, rtol=0)
        assert book['phase_work'] == 0.
compare(args.work/'imposed-1/output', args.work/'imposed-2/output')
PY
```
## Homogeneous intact onset in the physical phase rows

On a 2 × 1 m Cartesian mesh with 8 × 4 cells, the probe samples all 36 Bernstein rows of four interior cells. Each cell and all its face neighbors have zero incoming phase. The native incoming stress and cohesive strain also vanish. At the first positive attempt a read-only physical assembly uses affine shear displacements on this patch, preserves the prescribed zero wall values and leaves the phase equal to its accepted parent. A zero-impedance dashpot removes frictional traction. With G = 10⁶ Pa, η = 10⁸ Pa s and h = 2.5 ms this gives f = Gγ/(1+hG/η). No crack-density or material helper enters the independent reference.

For each row the checker multiplies the physical solver's normalized residual by Kf and divides by the analytic integral of its Bernstein test function, cell area/9. The expected lower-obstacle reaction density is Kf α′(0) [1−(f/c)²], with c = 1000 Pa, Gc = 24 J/m² and ℓ = 0.25 m. A positive reaction holds the intact lower bound. A negative reaction requires release. The absolute comparison tolerance is 2e−11 Pa. Both layouts produced the following values.

| f (Pa) | AT1 reaction (Pa) | CZM reaction (Pa) |
|---:|---:|---:|
| 990 | +0.7164 | +1.21619841313 |
| 1000 | −1.80e−14 to +2.70e−14 | −2.29e−14 to +4.58e−14 |
| ±1010 | −0.7236 | −1.22842151276 |

Over all rows and loads the largest errors against the analytic curve were 6.20e−14 Pa for AT1 and 9.75e−14 Pa for CZM. Omitting the factor α′(0) = 2 from CZM's material calibration gives a reaction of +30.5577490736 Pa at f = c and an erroneous threshold of 1414.21356237 Pa. The probe discards all four trial assemblies. The unforced ordinary path subsequently accepted one 5 ms step on each layout, with no retries. AT1 took two linear solves, CZM zero. This patch checks the physical force for homogeneous onset. The separate growing case exercises bound release and accepted evolution.

```sh
source build-pressure-velocity/env-bulk.sh
d="$PWD/build-crack-czm"
taskset -c 8 python3 -Bu benchmarks/growing_fault/check_intact_onset.py \
  "$PWD/build-maxwell-curve/release/aspect-release" "$d/growing/libgrowing_fault_checks.release.so" \
  "$d/onset" --mpiexec "$mpi" --ranks 1 2
```

## Nonuniform evolution and timestep comparison

The oblique seed uses the ordinary 8 × 4 box, nine material strips, RSF, and the original 30° seed and velocity loading. The change from the AT1 example is the geometry name. The coarse and fine runs reach a common 15 ms endpoint. At each positive attempt the benchmark reads the actual returned velocity, pressure and phase before acceptance, and reassembles the physical reaction on the staged planes. Each rank records its original phase rows by cell and local Bernstein index. A separate script reconstructs the projected KKT residual, irreversibility, selected status, both physical endpoint energies, and the midpoint surface work from seven-point cell and face quadrature. It checks the physical combined phase work against the ledger. At the third step the centered directional check differentiates the coupled rows with the incoming state and returned plane map fixed.

The initial 5 ms CZM trajectory released 42 of 288 coefficients to the interior and raised the largest endpoint coefficient by 0.1395318973. The other 246 were lower-bound rows, with signed physical reactions from +0.01636974319 to +1.574457998 J/m. No upper bound was active. At 15 ms the maximum accumulated coefficient increase was 0.2056397794 and the full fracture energy was 8.04038859328516 J/m.

| Quantity, maximum across both backends and layouts | AT1, 5 ms | CZM, 5 ms | CZM, 2.5 ms |
| --- | ---: | ---: | ---: |
| Physical mechanical residual, tolerance 1e−9 | 3.15e−12 | 2.63e−12 | 5.07e−12 |
| Projected phase residual, tolerance 1e−7 | 1.02e−9 | 1.50e−9 | 5.19e−9 |
| Free-row signed reaction magnitude (J/m) | 2.83e−10 | 3.52e−10 | 1.23e−9 |
| Endpoint fracture energy error (J/m) | 5.42e−14 | 1.04e−13 | 9.42e−14 |
| Fracture change minus midpoint work (J/m) | 1.26e−14 | 4.63e−15 | 5.10e−15 |

All 106 same-backend, same-rank AT1 physical CSV files matched the pre-increment counterparts byte for byte in both the generic-operator and CZM-enabled runs. They include accepted phase/stress and native history, phase decisions and signed reactions, the pressure stations and every ledger column. All printed Newton iterates, backtracks, plane changes and linear-solve counts matched. The existing physical cross-backend and cross-rank comparisons passed for both laws on each tested timestep. The ordinary centered tangent checks stayed inside the original relative budget of 2e−5.

| Law and step | Newton prescribed solves per accepted interval | All reported backend solves, direct / Krylov | Coupled-solve seconds, direct (1 / 2 ranks) | Coupled-solve seconds, Krylov (1 / 2 ranks) |
| --- | --- | ---: | ---: | ---: |
| Baseline AT1, 5 ms | 5, 4, 8 | 20 / 19 | 1.93 / 1.42 | 1.23 / 0.877 |
| Enabled build AT1, 5 ms | 5, 4, 8 | 20 / 19 | 1.62 / 1.20 | 1.02 / 0.663 |
| CZM, 5 ms | 5, 4, 4 | 16 / 15 | 1.27 / 1.91 | 1.61 / 0.553 |
| CZM, 2.5 ms | 4, 3, 3, 4, 8, 2 | 30 / 29 | 3.96 / 1.79 | 2.71 / 1.13 |

All rows in the cost table cover the same 15 ms with zero retries. The backend totals include continuity projection when it calls the linear solver. Times are individual local Release measurements with other comparison jobs sometimes active. The counts provide the repeatable cost comparison.

Halving the step changed the maximum accumulated coefficient increase at 15 ms to 0.2056432840, but the two spatial fields differed by up to 0.03963086437 at that clock. At 5 ms the largest matched-time difference was already 0.10706678076 on cell `0_0:`, local coefficient 8. That coefficient stayed at 0.11961524227 on the first step of *both* runs and reached 0.22668202303 on the second 2.5 ms step. Across all coefficients the first computed CZM endpoints differed by at most 5.10e−13, despite their different physical clocks. Independent quadrature gives a minimum initial surface reaction density of −1555.72 Pa. The prescribed nonequilibrium seed drives an initial obstacle adjustment even without a mechanical driving force. AT1 has the same effect on this mesh (initial minimum −1867.76 Pa, one full step versus two half steps differs by 0.11683206 at 5 ms). These trajectories establish admissible discrete evolution and a consistent energy ledger. Timestep-independent propagation has yet to be demonstrated.

![CZM damage growth during equal 15 ms intervals](czm-evolution.png)

The left panel shows the maximum increase of a DG Bernstein coefficient from its initial value. The maps show the corresponding physical phase change evaluated inside each cell at 15 ms. Positions are in metres. The two plotted runs use direct factorization on one rank.

The first CZM tangent probe aborted on step three after the production solver converged (mechanics 5.21e−19, projected phase 1.42e−14). The old probe reconstructed the *incoming* plane, then interpreted the solver's accepted turn as a second turn. Initializing the probe with the staged section angles allows the same check to re-evaluate selection and differentiate the returned rows. The direct one-rank relative tangent error then measured 3.58e−10. The production selector and acceptance tolerances were unchanged.

### Reproduce the ordinary cases

For each historical SDK, compile the returned-rows observer from the final benchmark source as a single DSO with the standard plugin setup. The final growing plugin already includes this observer. Use the recorded prefixes below, or substitute a fresh absolute output root and the binaries from the matching revision.

```sh
source build-pressure-velocity/env-bulk.sh
w="$PWD/build-crack-czm"
old="$PWD/build-history-handoff/B"
release="$PWD/build-maxwell-curve/release"
runner=benchmarks/granite_fault_growth/check_surface_evolution.py
mkdir -p "$w/probe-src"
cat > "$w/probe-src/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(PhaseRows)
add_library(returned_phase_rows SHARED "${SOURCE_ROOT}/benchmarks/growing_fault/returned_phase_rows.cc")
ASPECT_SETUP_PLUGIN(returned_phase_rows)
CMAKE
for side in before after; do
  sdk="$release"
  if test "$side" = before; then sdk="$old/sdk"; fi
  cmake -S "$w/probe-src" -B "$w/probe-$side" -DAspect_DIR="$sdk" -DSOURCE_ROOT="$PWD" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$w/probe-$side" -j1
done
for n in 1 2; do
  for solver in direct 'distributed Krylov'; do
    name="${solver%% *}-$n"
    opts=(--ranks "$n" --solver "$solver" --mpiexec "$mpi")
    taskset -c 8 python3 -B "$runner" "$old/prefix/bin/aspect-release" "$old/growing/libgrowing_fault_checks.release.so" \
      "$w/old/$name" --law AT1 --recorder "$w/probe-before/libreturned_phase_rows.release.so" "${opts[@]}"
    taskset -c 8 python3 -B "$runner" "$w/aspect-surface" "$w/surface-plugin/libgrowing_fault_checks.release.so" \
      "$w/surface/$name" --law AT1 --recorder "$w/probe-after/libreturned_phase_rows.release.so" "${opts[@]}"
    bin="$w/pre-move/bin/aspect-release"
    lib="$w/pre-move/libgrowing_fault_checks.release.so"
    taskset -c 8 python3 -B "$runner" "$bin" "$lib" "$w/final-at1/$name" --law AT1 "${opts[@]}"
    for dt in .005 .0025; do
      taskset -c 8 python3 -B "$runner" "$bin" "$lib" "$w/growth/$dt/$name" --law CZM --dt "$dt" "${opts[@]}"
    done
  done
done
taskset -c 8 python3 -B "$runner" "$bin" "$lib" "$w/at1-small" --law AT1 --dt .0025 --solver direct --ranks 1
r=refactoring/phase-field-fault/results/crack-surface
python3 -B "$r/compare_evolution.py" "$w" "$r/czm-evolution.png"
```

### Manufactured CZM correction and the full-step decrease assertion

All 24 manufactured prescribed-row checks and the physical and search tangent checks passed for CZM. The supplemental combined test applies a constant artificial load chosen to prescribe two signed reactions at its target. This test takes a full physical Newton correction, clamps it to the phase bounds, and requires immediate merit decrease. The extra CZM run fails that assertion on both backends and both rank layouts. The following replay uses the same incoming state, initial iterate, prescribed rows, target load and planes. Quantities g/m below use the manufactured, shifted physical residual and the positive Bernstein test-function integral.

| First physical correction | Maximum projected phase residual | Free mechanics residual | Initially free phase coefficients clipped |
|---|---:|---:|---:|
| CZM starting iterate | 0.02373299986 | 9.613e−10 | 0 |
| Full CZM, α = 1 | 0.08209987754 | 2.096e−9 | 13 |
| CZM, α = 1/2 | 0.03746413967 | 9.566e−10 | 12 |
| CZM, α = 1/4 | 0.01786799443 | 7.546e−10 | 7 |
| CZM, α = 1/16 | 0.02224968737 | 9.012e−10 | 0 |
| Full AT1, same initial fields | 0.003787278523 | 3.739e−12 | 0 |

At α = 1 the **first ascending phase row exceeding the old global maximum** is global 357, cell `0_0:`, Bernstein basis 6. Its bounds are [0, 0.5], its stage coefficient moves from 0.2 to 0.199856866456, and g/m changes from −0.0001211154964 to −0.0376565978169. The **largest defect** is on global 362, cell `1_0:`, basis 2, with bounds [0.092820323028, 0.546410161514]. Its stage moves from 0.274256258422 to 0.273975096431 and g/m from zero to −0.0820998775422. Both rows remain interior. The first free row actually clipped is global 369, cell `2_0:`, basis 0. From 0.005312296349 its raw trial is 0.005168563012 and its lower bound is 0.005287428535.

On row 362 the assembled coupled linear action gives (g + Jδ)/m = 2.18e−17 for the unconstrained direction. Substituting the **actual clamped increment** in the same Jacobian gives −0.0820998775360, within 6.3e−12 of the reassembled nonlinear result. The 13 clamped coefficients change other free rows through the coupled tangent. With the same CZM parent, phase equation and degradation calibration, adding back +2M only to the scratch search tangent cancels the concave density curvature and yields zero clipped free coefficients and projected residual 0.003776026487 at full step. The H + diag(m) search matrix also yields zero clips and 0.003842392547. These are direction diagnostics. The physical tangent used for CZM retains −2M.

The quarter step satisfies the driver’s sufficient-decrease criterion at the original physical tangent. Scaled merit falls from 237329.999 to 178679.944. One-rank direct and two-rank Krylov reproduce the same clipped count, worst physical row and projected norms to the displayed precision. This isolates a full-step assumption in the artificial-load test. The ordinary driver halves trial steps and reevaluates physical equilibrium. The qualified loaded growth trajectories used that driver. This targeted replay covers the first correction of the manufactured trajectory.

To reproduce the assertion with the unmodified checker, copy these three inputs into a fresh directory, change the copied geometry to CZM, and run against the final Release executable and matching growing checks DSO. The assertion exits with failure after the first updated iterate.

```sh
source build-pressure-velocity/env-bulk.sh
w="$PWD/build-crack-czm"
in="$w/correction-input-replay"
mkdir "$in"
cp benchmarks/growing_fault/{check_newton_correction.py,parameter_file.py,growing_seed.prm} "$in/"
sed -i 's/set Crack geometry = AT1/set Crack geometry = CZM/' "$in/growing_seed.prm"
taskset -c 8 python3 -B "$in/check_newton_correction.py" "$PWD/build-maxwell-curve/release/aspect-release" \
  "$w/growing/libgrowing_fault_checks.release.so" "$w/corrections-czm-replay" --ranks 1 2 --mpiexec "$mpi"
```

For the row replay the scratch probe replaces the first unconditional update in `check_combined_newton`. It forms xt = clamp(x + αδ) on phase rows, adds the original target load to `assemble_stage(xt, residual)`, and applies the initial bordered tangent to both δ and xt − x. The saved probe, per-law/rank CSVs and analysis inputs are in the build directory.

```text
build-crack-czm/correction-diagnosis/probe.patch
build-crack-czm/correction-diagnosis/run_curvature.py
build-crack-czm/correction-diagnosis/curvature/CZM-direct-1/output/row-trials-0.csv
```

### Fault-law admission, AMR and restart

The strip material calibrates the existing cohesive degradation at zero strain history. The homogeneous phase equation in Pa is $K_f\alpha'(0)-mf^2/(2G)=0$, hence $m=2G K_f\alpha'(0)/c^2$. The positive-slope check belongs here. The selectable finite-width mesh criterion separately calls the crack law's compact profile half-width. Its band and sector padding use $2\ell$ for AT1 and $\pi\ell/2$ for CZM. The mechanical direction-score disk has radius $2\ell$ for both.

The startup check on one rank measured the AT2 local, gradient and total energy as 2.333333333333334, 0.1562499999999999 and 2.489583333333334 J/m. These match 7/3, 5/32 and 239/96 J/m respectively. The growing material diagnosed AT2's zero intact slope at positive cohesion. The independent mesh criterion diagnosed its infinite support. Neither rejection published native history. CZM reached 5 ms in three nonlinear corrections with physical mechanical residual 2.71e−14 and projected phase residual 1.40e−10. The existing misplaced-seed case identified the unresolved anchor. The two-rank finite-seed controls reached maximum seed edges 0.25 and 0.125 m on 288 and 735 cells, each with 34 physical strips.

The current writer stores the crack-law name with a version-4 transported growing checkpoint. The version-3 writer admitted only AT1. With the accepted checkpoint at 5 ms, the current reader reproduced every 10 ms endpoint from a genuine baseline AT1 writer, a current AT1 writer and a current CZM writer. For each continuation all five published tables were byte-identical to its own uninterrupted control (2,144 cell-local FE coefficient rows, 4,968 native quadrature records, nine strip records, nine pressure stations and one balance row). The matched-signature control used $G=10^6$ Pa, $G_c=26.6666666667$ J/m², $\ell=0.25$ m, AT1 strength 1000 Pa and CZM strength 1302.9400317411198 Pa. Both produce the same double-precision magnitude, 80.000000000100002, with the other stored physical parameters fixed. Legacy AT1 → CZM, named AT1 → CZM and named CZM → AT1 each rejected before the next publication and named both laws.

Commands are from the worktree root with one numerical thread per process. The geometry checker reads its fixtures relative to a Release installation prefix. A copy of the final executable and symlinks to the matching input and data directories provided that layout locally.

```sh
source build-pressure-velocity/env-bulk.sh
stage="$PWD/build-crack-czm/material"
mkdir -p "$stage/prefix/bin"
cp build-maxwell-curve/release/aspect-release "$stage/prefix/bin/aspect-release"
ln -s "$PWD/benchmarks" "$stage/prefix/benchmarks"
ln -s "$PWD/data" "$stage/prefix/data"
taskset -c 9 python3 -Bu benchmarks/growing_fault/check_crack_restart.py \
  "$stage/prefix/bin/aspect-release" "$PWD/build-history-handoff/B/prefix/bin/aspect-release" "$stage/restarts"
OMPI_MCA_hwloc_default_binding_policy=none taskset -c 9,11 python3 -Bu \
  benchmarks/granite_fault_growth/amr/check_startup_geometry.py "$stage/prefix/bin/aspect-release" "$stage/startup"
for pair in legacy-AT1:resume-legacy named-AT1:resume-AT1 named-CZM:resume-CZM; do
  left="$stage/restarts/${pair%:*}/output"
  right="$stage/restarts/${pair#*:}/output"
  for f in "$left"/{fields-0002-r0,points-0002-r0,sections-0002,friction-pressure-0002,balance-0002}.csv; do
    cmp "$f" "$right/${f##*/}"
  done
done
```

The post-move executable at `a11ce68b6` also read all three restart formats with two MPI ranks, one thread per rank. Fresh runs published 0, 5 and 10 ms, and each continuation from 5 ms published only the 10 ms endpoint. Every rank contributed 1,072 FE coefficient rows and 2,484 native quadrature records. For each of the three reader/writer pairs (baseline v3 AT1, current v4 AT1 and current v4 CZM), all seven same-layout files were byte-identical to the uninterrupted endpoint, including the nine sections, nine pressure stations and complete energy ledger. Each matched-signature cross-law refusal (v3 AT1 → CZM, v4 AT1 → CZM, v4 CZM → AT1) identified the two laws and produced zero physical publications. The checker validates the exact file set, nonempty rank shards and positive endpoint clocks.

```sh
source build-pressure-velocity/env-bulk.sh
taskset -c 8 python3 -Bu benchmarks/growing_fault/check_crack_restart.py \
  "$PWD/build-maxwell-curve/release/aspect-release" \
  "$PWD/build-history-handoff/B/prefix/bin/aspect-release" \
  "$PWD/build-crack-czm/material/two-rank" --ranks 2 --mpiexec "$mpi"
```

The installed-consumer functional controls covered the canonical and legacy parameter location, all four conflict diagnostics, the renamed phase field and the AT2 refusal. Changing $G_c$ from 26.6666666667 to 40 J/m² gave 5 ms fracture energies 6.545712633853 and 9.818568950768 J/m. The nonuniform CZM input reached 5 ms. Both growing forward/reverse stateless dashpot runs passed the independent native transfer, signed rate and returned-tangent checks. Their decoder verified the v4 law name and empty friction state. The mature interior stateless decoder also passed.

The subsequent mature-label assertion in the historical state-free script still fails on both the baseline and candidate. At 12.5 ms, vertex 0 has slip 0.0023898437500000005 m and rate 0.1911875 m/s. The fixture expects 0.0023859375 m and 0.190875 m/s with a 2e−12 absolute budget. The physical midpoint equation is $20 V=3.85-(0.02+t_m)$ in Pa with $t_m=0.00625$ s. The fixture evaluates it at $t=0.0125$ s. The two builds' published labels are byte-identical at both steps. In a private control the first endpoint carried to the incoming boundary is $2(0.02+0.00625)-0=0.0525$ Pa. The stock fixture supplies 0.0325 Pa. Using 0.0525 Pa recovers the uniform independently expected 25 ms rate 0.1905625 m/s and accumulated slip 0.004771875 m in both builds within 2e−12. The prescribed mature equations and the historical assertion are unchanged by this increment.

```sh
g="$PWD/build-crack-czm/growing/libgrowing_fault_checks.release.so"
e="$stage/prefix/bin/aspect-release"
taskset -c 9 python3 -Bu benchmarks/growing_fault/check_physical_inputs.py "$e" "$g" "$stage/functional" functional
taskset -c 9 python3 -Bu benchmarks/growing_fault/check_state_free.py "$e" "$g" "$stage/state-free" --ranks 1
# The last command reproduces the historical mature endpoint assertion.
m="$stage/state-free/mature"
b="$PWD/build-history-handoff/B"
for side in base current; do
  exe="$e"
  lib="$g"
  if test "$side" = base; then exe="$b/prefix/bin/aspect-release"; lib="$b/growing/libgrowing_fault_checks.release.so"; fi
  for mode in stock midpoint; do
    dir="$stage/mature-$side-$mode"
    mkdir "$dir"
    sed -e "s|$m/output|$dir/output|g" -e "s|$g|$lib|g" "$m/input.prm" > "$dir/case.prm"
    if test "$mode" = midpoint; then sed -i 's/y==0,.0325/y==0,.0525/' "$dir/case.prm"; fi
    (cd "$dir" && taskset -c 9 "$exe" case.prm > log 2>&1)
  done
done
for step in 00001 00002; do
  cmp "$stage/mature-base-stock/output/fault-labels-$step.txt" "$m/output/fault-labels-$step.txt"
  cmp "$stage/mature-base-midpoint/output/fault-labels-$step.txt" "$stage/mature-current-midpoint/output/fault-labels-$step.txt"
done
```

The examples-on CMake install rules delivered the growing and granite benchmark sources, inputs and runners, including the new restart check. The headers component delivered both fracture-row include paths. An external build of the installed growing checks DSO consumed headers from the installed SDK and compiled all eleven plugin translation units. An installed ordinary 5 ms CZM case selected the linear dashpot, used the decoder on the actual v4 checkpoint and reached its accepted endpoint in four corrections. Two independent consumer translation units compiled the complete phase row type through the owning and compatibility include paths. The component-only check configured a separate prefix and installed the example sources locally, avoiding compilation of unrelated ASPECT examples.

```sh
m="$PWD/build-crack-czm/material"
b="$m/install-build"
i="$m/installed"
cmake -S . -B "$b" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
  -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_INSTALL_PREFIX="$i" -DCMAKE_BUILD_TYPE=Release \
  -DASPECT_INSTALL_EXAMPLES=ON -DASPECT_USE_TPETRA=OFF
cmake --install "$b" --component includes
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -DCMAKE_INSTALL_COMPONENT=examples -P "$b/cmake_install.cmake"
mkdir -p "$i/lib/cmake/Aspect" "$i/bin"
cp "$b/forinstall/AspectConfig.cmake" "$b/AspectConfigVersion.cmake" "$i/lib/cmake/Aspect/"
cp "$m/prefix/bin/aspect-release" "$i/bin/"
cmake -S "$i/benchmarks/growing_fault" -B "$m/installed-growing" -DAspect_DIR="$i/lib/cmake/Aspect" \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$m/installed-growing" -j1
```

The final SDK replay at `b708a2665` refreshed the installed headers. A shared library compiled two translation units, one for each include path. On loading, each called the existing public `FractureRows::require_supported_geometry` for AT1, CZM and AT2. The ordinary CZM example loaded the shared library and reproduced all 18 physical CSV tables through 15 ms byte for byte. Native history occupied 112 bytes per quadrature point at every publication. The independent hanging-face check on the final executable reproduced both previously recorded one- and two-rank result files byte for byte. Its full serial unit suite passed all 3,525 assertions in 86 cases.

```sh
source build-pressure-velocity/env-bulk.sh
w="$PWD/build-crack-czm"
sdk="$w/material/installed/lib/cmake/Aspect"
bin="$PWD/build-maxwell-curve/release/aspect-release"
cmake --install "$w/material/install-build" --component includes
cmake -S "$w/sdk-client-src" -B "$w/sdk-client" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build "$w/sdk-client" -j2
dir="$w/api-ordinary"
mkdir -p "$dir"
cp benchmarks/growing_fault/{growing_seed,growing_seed_czm}.prm "$dir/"
printf 'include growing_seed_czm.prm\nset Additional shared libraries = %s\n' \
  "$w/sdk-client/libsurface_api.release.so" > "$dir/case.prm"
(cd "$dir" && taskset -c 8 "$bin" case.prm > run.log 2>&1)
for f in "$w"/ordinary/output-growing-seed-czm/*.csv; do
  cmp "$f" "$dir/output-growing-seed-czm/${f##*/}"
done
```

## Section rate and mobility ownership

The signed cohesive strip equation is V = V_free − M f. At each material quadrature point the midpoint solver sums V_free = Σ(Aq/L)r_free and M = Σ(Aq/L)μ. The free engineering shear rate is in 1/s and the point mobility is in 1/(Pa s). Physical area Aq (m²) divided by the current strip arclength L (m) converts these to m/s and m/(Pa s). Each integral is summed over MPI in that order. Geometry still determines the sections, arclength, plane and quadrature. The coupled stage uses the reduced quantities to solve for resistance f (Pa). The constitutive root and its derivatives retain their existing implementation.

The declaration and definitions of SectionTransfer now live with its sole production caller, FaultStageSystem::assemble_stage. The signed-work unit includes the solver header directly. The symbol names and data layout are preserved. SDK consumers constructing this reduction must include its owning solver header. Re-exporting it from the former geometry header would create a geometry-to-solver include cycle.

```text
include/aspect/simulator/solver/phase_field_fault_assembly.h
source/simulator/solver/phase_field_fault_assembly.cc
unit_tests/material_sections.cc
```

The test reverses both imposed wall velocity components on the ordinary AT1 growing seed. At every accepted clock it reconstructs each of the nine strip rates from the increment of the signed native shear inventory, V = Σ Aq (γ₁−γ₀)/(L Δt). It compares the friction ledger Df to both Δt Σ L f V and Σ Aq f (γ₁−γ₀). The first step also checks the half-step rate-and-state law, full-step slip/age publication, and signed work against the existing conditioning-dependent roundoff budgets. The two-rank oblique-strip unit perturbs a single native point on the other rank and tests equality of the strip and native work to 1e−13.

Commands used one worker thread per MPI rank and fresh output directories. The pre-move uniform result uses 98efe49bf. The built-in growing fault history writes every compared table.

```sh
source build-pressure-velocity/env-bulk.sh
d="$PWD/build-crack-czm"
r=refactoring/phase-field-fault/results/crack-surface
before="$d/pre-move/bin/aspect-release"
after="$PWD/build-maxwell-curve/release/aspect-release"
filter='Material sections preserve the signed work of an oblique distributed strip'
for revision in before after; do
  if [ "$revision" = before ]; then bin="$before"; else bin="$after"; fi
  u="$d/section-$revision-unit"
  mkdir "$u"
  (cd "$u" && taskset -c 8 "$bin" --test "$filter") >"$u/serial.log"
  (cd "$u" && "$mpi" -np 2 "$bin" --test "$filter") >"$u/mpi.log"
done
taskset -c 8 python3 -Bu "$r/section_rates.py" "$before" "$d/section-before" "$mpi"
taskset -c 8 python3 -Bu "$r/section_rates.py" "$after" "$d/section-after" "$mpi" --baseline "$d/section-before"
```

| Wall load | MPI ranks | Max strip-rate error (m/s) | Max work error (J/m) | 15 ms ΣL V (m²/s) | 15 ms friction work (J/m) | Identical tables |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 1 | 3.47e−18 | 6.94e−18 | +0.0259794590854 | 0.0187394772263 | 18 |
| Reversed | 1 | 3.47e−18 | 1.04e−17 | −0.0259786643532 | 0.0187388189049 | 18 |
| Forward | 2 | 3.47e−18 | 8.67e−19 | +0.0259794590854 | 0.0187394772263 | 26 |
| Reversed | 2 | 3.47e−18 | 3.47e−18 | −0.0259786643532 | 0.0187388189049 | 26 |

The residual comparison sampled all nine section rates in each of three intervals for every sign and layout. It allowed 1e−11 m/s for the rate and 2e−12 J/m for work, alongside the separate first-step roundoff checks. All 88 accepted tables matched the pre-move executable byte for byte. Every run took [5,4,8] prescribed solves and [10,5,20] backtracks, changed the plane once in the first interval, and had zero retries. Before and after, the filtered unit passed 75 serial assertions and 43 assertions per process on two ranks.

A separate two-rank CZM Krylov replay after the move reproduced the 32 accepted CSV files of its pre-move trajectory exactly. It reached 15 ms in 15 reported backend solves without a retry.

The source-ownership change is commit `a11ce68b6`. The section type remains in the GrowingFault namespace. Its owning declaration is now in the stage assembly header. External code that constructs the accumulator must include that header.
