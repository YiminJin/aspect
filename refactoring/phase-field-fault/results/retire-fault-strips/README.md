# Retirement of seed-partition fault mechanics

The comparison revision and last runnable growing-seed/granite tree is `9299265e07d9fa5aa887342dbc34794657e27db2`. The branch is `experiment/nodal-cohesive-friction`. Commit `15011e70e` detached the nodal fixture, `318a04561` removed the discretization and its compiled and installed callers, and `3a006f864` completed the installed-example and mature archive controls. Historical reports remain at their original revisions.

The stock material still runs mature traces. Midpoint cohesive mechanics requires a registered coupled material implementing `PrescribedCohesiveCurve` with frozen damage production. The loaded benchmark supplies a straight interior curve. The production solver has no default seed geometry. Autonomous tip advance, granite runs, prospective direction, partition-based pressure, specialized mesh marking and refine-and-repeat are suspended. The signed curve law is qualified here for prescribed positive compression and rate strengthening. For its equations, material units, age convention and call path see the implementation guide.

## Baseline and build

The saved C1 Release executable and nodal plugin were the matched pre-deletion pair. The binary stamp is `dd57397bd` because the implementation was built before committing the C1 sources. The baseline report at the reviewed SHA records its verification. We checked the detached input with that pair before deletion. The pilot supplies the same load, mesh, half-step, pressure, damage and solver settings. Its eleven stationary physical CSVs matched the reviewed output byte for byte. The two independent output roots were `/tmp/retire-strips/baseline` and `/tmp/retire-strips/candidate`. Reviewed C1 outputs already present in `/tmp/pre-c-removal/c1` were also used as comparison files.

| Artifact (SHA-256) | Executable | Nodal plugin |
|---|---|---|
| Pre-deletion | ef92b13c3278adbe83954a6de448839608b16b18d111653f25fb6a6180e3e2c2 | 197ac855b1ea49afccae5f509b94050bffc003c78ff292431bf60fffdff8bd25 |
| Matched-layout candidate | 66fc3715d850e1d0cdfeccee6b682a83c0b2d7cf2998a068b1a2fc195697dd2a | 9307facba7608889b08673883789417b17b91b20f816d79443d0c9c935381a7b |
| Fresh build and installed SDK | b2ee8fcf1ba0a2569602f810fa8637d9c2a3a730331f10f55d364ae68550d018 | 1b79e4ff53ac8384ef3e063b7f44c0091353cd711cf85445c1b2b1c9b4ae98f3 |

GCC 12.4, deal.II 9.6.2, Trilinos 14.2, p4est 2.8.7 and Open MPI 5.0.6. Release, one thread per rank. A fresh build with examples and full CTest discovery passed **3,233 assertions in 79 cases**. The old suite contained 3,561 assertions in 88 cases. Fifteen standalone plugins compiled against the installed headers, including the external resistance, nodal pilot, Picard, mature Newton, layered column, bulk patch, DG and fracture observers. The installed executable and plugin reproduced the eleven stationary physical files. Five Maxwell/cohesive point tests moved into their own unit file. Signed aging, derivative, mature geometry and ordinary fracture tests survive. The three retired CTests were `growing_fault`, `growing_fault_phase_prediction` and `growing_fault_startup_retry`. Their seed, working-set prediction and growth-startup assertions require the deleted model.

## Signed curve and history lifetime

On a 64 × 32 mesh the material sees 3,000 Pa compression at 96 stations. Each 10 ms run uses the six-point Cartesian rule per dimension, Q1 nodal slip and one thread per rank. The table gives values on one rank. The physical gates give the same pass/fail classifications on two ranks.

| Fixture | Corrections / rejections | FGMRES iterations, 1 / 2 ranks | Accepted work (J/m) | Rigid / recovered peak error (Pa) |
|---|---|---|---:|---|
| Stationary signed, either sense | 1 / 0 | 2100 / 1400 | 0.361818915980 | 0.045220 / 0.069738 |
| Stationary dashpot | 1 / 0 | 2100 / 1400 | 0.402238337329 | 0.073791 / 0.114574 |
| Stationary signed, forced repeat (one rank) | 2 / 1 | 4200 / — | 0.361818915980 | 0.045220 / 0.069738 |
| Translating signed | 1 / 0 | 1400 / 1400 | 0.360443366723 | **680.831268 / 752.691620** |
| Translating dashpot | 1 / 0 | 1400 / 1400 | 0.400525605012 | **675.675058 / 745.558700** |

At stationary positive loading the four rates were −0.04548958, +0.09290895, −0.03502152 and −0.02207123 m/s. Reversing the loading reversed the signed rates. The stationary plus native and nodal work differed by less than 4e−16 J/m. The independent resolved continuum result was 0.361798777913 J/m. At relative perturbation 1e−5 the signed curve tangent error was 3.00e−11, and the condensed momentum action error was 5.64e−12. Freezing the stage-age derivative gave 0.0264782 relative error. The separate horizontal/oblique nodal area-to-line operator recovered the 2 W/m work identity on one and two ranks. All operator CSV columns except measured wall time were identical to their same-layout baselines.

The individual serial/parallel physical files for the signed cases (11/17 each), dashpot (9/15 each), and small 16 × 8 direct and distributed Krylov runs (11/17 for **each** backend) matched the pre-deletion files byte for byte on the corresponding layout. The direct solver and Krylov were each compared to their own baseline. For the small serial case the direct/Krylov final mechanical residuals were 3.13402e−17 / 3.16039e−17 and the two projected phase residuals were both zero.

* The repeated signed trial published the same node/station histories, DG fields, native tensors and frictional work as the clean 10 ms interval.
* On one rank a candidate checkpoint and a checkpoint written by the baseline resumed to the uninterrupted 20 ms result. We compared native tensors, DG stress, nodal slip, all 96 station ages, balance and time. The old adiabatic dashpot archive also continued to the identical candidate endpoint. Its auxiliary pressure record begins with the profile definition. The new reader accepts that definition from the old record and the new writer stores only that definition. Continuation from a new checkpoint using an older executable was outside the comparison.
* Ordinary refinement from 128 to 512 cells **after the first accepted step** transferred the cell histories and preserved all 23 exported CSVs through 30 ms against the same refined baseline. Initial refinement separately matched 14 files. The RSF controller reached 20 ms with 11 accepted steps and six rejections, with all 71 files identical. Each incoming age equalled the preceding accepted age at the same station. Independent exponential aging gave a maximum midpoint/endpoint defect of 2.78e−17 s.
* Independent one-/two-rank runs exercised ownership and reduction. Continuations used the writer's rank layout. Restart across a changed rank count is unqualified by this run.

A genuine pre-deletion seed checkpoint at 5 ms was passed to a curve reader and to a mature interior reader with matching mesh/field metadata. Both failed with “Retired partition-based fault checkpoints cannot be resumed.” Fresh stock seeds with either value of `Fix cohesive phase` reached the missing-provider diagnostic before creating history. The supplied curve with unfrozen production reached the separate freeze diagnostic. A deck containing the deleted width parameter failed in the parameter reader. The external weighted law with weights 20 and 40 reproduced the 30,000 Pa s/m dashpot fields, node output and work exactly.

## Open physical gates

At 6 m/s translation, the signed knot row is the free x-momentum row 3856 in cell `457_0:`. The slip and Maxwell terms were −17.6537328205 and +17.6648517657 Pa m, against −17.0361852278 and +17.0361852278 Pa m. Both exceed their 0.3407237046 Pa m budgets. Their signed sum +0.0111189452 Pa m passes. The dashpot slip term was −17.6597295561 Pa m. Both laws exceed the 600 Pa peak stress budget at the rigid midpoint and at recovery. Signed published peak error was 504.174113 Pa. The old and new moving stress, rate, work and gate tables match on their respective layouts.

The separate one-/two-rank signed component discrepancies were 1.13519e−8 Pa in zz (5 samples) and 2.60474e−8 Pa in xy (29 samples). For the dashpot they were 1.15647e−8 Pa (4) and 2.57921e−8 Pa (28). The tolerance is 1e−8 Pa plus 3e−11 relative. The adjacent CSVs give the signed readings, locations and original budgets. The original signed spatial figure and receiver substitutions remain in the signed-RSF report. Replacing the arriving fields there with exact midpoint values reduced the rigid maximum to 0.02948 Pa. This cleanup supplies no transport correction.

## Mature regressions and independent controls

Eight of twelve affected CTests passed. These were the stress spin and transport tests, all four explicit DG controls, the reporter-free phase model and the AT2 surface-energy test. All four remaining failures were replayed with the reviewed executable and matching test plugins. The layered inputs originally stopped at the required viscosity parameter. The fixture now supplies its 10 Pa s homogeneous value. Its virtual material law still evaluates 5.5 + 4.5 tanh(y/0.35) Pa s in the layered case. The table reports results with the same input on both builds.

| Control | First mismatch |
|---|---|
| `fixed_fault` | At 12.5 ms, cell `0_1:0`, Q3 point 0 at (0.05635083, 0.05635083) m, accepted xx was −1.3781249727e−5 Pa. The homogeneous reference expects zero. Old and new first samples coincide. |
| `stationary_fault` | Initialization, first label speed, 0.096611664914 m/s versus frozen snapshot 0.096652914518 m/s. Old and new label records are byte-identical at all three clocks. |
| `layered_moving_fault` | At 25 ms, label 0 age and slip satisfy their equations, and the Eulerian viscosity matches. Maxwell memory is 0.0145904932420 Pa m versus the checker's exponential endpoint-viscosity prediction 0.0145868602639 Pa m. The mature solver uses the implicit midpoint update at the midpoint location. |
| `layered_fault_traction_step` and installed layered review | First positive-step relative Stokes residual 0.00150223 exceeds the fixture threshold 0.001. The control does not reach the intended first-iteration projection veto. The second residual was 1.45276e−8 in both executables. |

The installed entry point passed its independent fault-free AT1, AT2 and CZM checks, mature ridge, signed cohesive and 3-D DG checks, then returned failure on that same layered veto. The installed prescribed curved mature example ran to 25 ms with five label records. The state-free mature two-vertex archive read seven fields per vertex and recovered the exact endpoint on restart. The mature Picard full, damped, blocked and repeated corrections passed against the independent dense solve on both layouts. The initialized mature Cartesian stress passed at 36 points to 8.88e−15 Pa. The independent AT1/CZM/AT2 SIPG fracture operator passed on 17 cells, eight hanging subfaces, four across ranks in parallel, with matrix error 2.67e−15 or less.

The additional mature bulk Stokes patch matched the independent uniform/ridge residual and derivative entries to 1.31e−15 in physical row units (Pa m or m²/s). Maximum candidate/pre-deletion row difference was 2.23e−16. The accepted-stress gate still fails. Its first coefficient is the lower-left cell at (0,0) m, 25 ms. Expected xx is 15/17 = 0.8823529411764706 Pa. The old value is 0.88235293995392117 and the candidate value is 0.88235293995392028 Pa. The gate is 2e−10 Pa plus 2e−11 relative. Native incoming xx agrees with the affine parent to 5.65e−15 Pa. The largest uniform-case accepted xx defect, +0.00545105476 Pa, is at the upper left inlet. The checker compares the untransported Maxwell endpoint to the published endpoint after the outgoing DG half-step. Changing only the inlet **after** the midpoint to the recovered uniform stress reduced the maximum to 0.000881172 Pa. A +1 Pa outgoing inlet pulse raised the upper-left xx by 0.02988 Pa and left the measured native parent unchanged. The old mixed observer required three optional-index dereferences to compile against the reviewed headers, all in its retired branch. The mature inputs and physical references were preserved.

## Residual dependencies

The installed executable and all 15 standalone plugins have zero symbols matching the removed semantic names. The tracked source, headers, tests and benchmarks have zero uses of `MaterialSections`, `SectionTransfer`, `SectionRoot`, `SectionHistory`, `SectionPressures`, `accepted_graph`, `staged_sections`, `solve_strip`, `prospective_planes`, `target_strip_width`, `StripMaterialHistory` or `fit_strip_patch`. The four old checkpoint keys in the material reader exist to reject incompatible files.

| Live fault-related text match | Meaning |
|---|---|
| Reconstructed fault `phase_profile.h` and `material_fault_trace.cc` | Finite normal band, nearest segment and Q1 weights on mature geometry. |
| Mature `curved_trace` documentation and input, `midpoint_patch/patch.cc` | Finite support of the prescribed DG phase and Q8 projector. |
| Mature `phase_ridge/moments.py` and `run.py` | Independent integration of stress moments where a segment's normal band cuts a cell, and association of DG support. |
| Layered `check.py` and `check_review.py` | Boundary clearance and deformation of a finite material band. |
| External-law parameter test | Supplies the literal retired parameter “Target strip width” and expects a parser failure. |
| Stand-alone fracture checker | English “strip off” describes subtracting the continuous gradient. |

Mature section algebra still denotes Q1 vertex force balance. The legacy public postprocessor name dispatches to native cohesive output. The legacy mature-restart script refers to a plugin inside its explicitly supplied **old** installation when it creates the old archive. Current comparisons use a supported law provider and the stored mature records. Historical results and scripts under the refactoring record remain pinned. Unrelated VOF stencil strip sums, Lustre striping and string processing have separate owners.

## Reproduction

Run from the worktree root. The commands below use the toolchain and paths of this comparison. Choose empty destinations for new runs. On this installation deal.II uses a separate Open MPI shared library, so the executable link includes it explicitly.

```sh
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
w=$(mktemp -d /tmp/fault-retirement.XXXXXXXX)
b=$w/release
i=$w/install
cmake -S . -B "$b" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
  -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_BUILD_TYPE=Release -DASPECT_UNITY_BUILD=ON \
  -DASPECT_RUN_ALL_TESTS=ON -DASPECT_INSTALL_EXAMPLES=ON -DCMAKE_INSTALL_PREFIX="$i"
cmake --build "$b" --target aspect explicit_dg_compositions -j4
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -P "$b/cmake_install.cmake"
cmake -P "$b/benchmarks/explicit_dg_transport/cmake_install.cmake"
exe=$i/bin/aspect-release
"$exe" --test
for p in growing_fault/nodal_friction growing_fault/parameter_compatibility fixed_fault/bulk_stokes_patch \
  fixed_fault/picard_section fixed_fault/phase_ridge layered_moving_fault explicit_dg_transport \
  fixed_fault/midpoint_patch fixed_fault/curved_trace phase_field_surface_energy/fracture_rows \
  fixed_fault/stress_initialization fixed_fault/coupled_newton fixed_fault/stress_translation \
  fixed_fault/strain_rate_output fixed_fault/transfer_work; do
  cmake -S "$i/benchmarks/$p" -B "$w/plugins/$p" -DAspect_DIR="$i/lib/cmake/Aspect" \
    -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
  cmake --build "$w/plugins/$p" -j2
  cp "$w/plugins/$p/"*.release.so "$i/benchmarks/$p/"
done
ctest --test-dir "$b/tests" --output-on-failure -j1 \
  -R '^(fixed_fault|stationary_fault|layered_moving_fault|layered_fault_traction_step|phase_field_model_without_reporter|dg_stress_transport|dg_stress_spin_order|explicit_dg_phase|explicit_dg_phase_statistics|explicit_dg_compositions|explicit_dg_slabs|postprocess/phase_field_surface_energy_at2)$'
bash "$i/benchmarks/verify_phase_field_fault.sh" "$w/installed" mpirun
```

Run the matrix below separately from those two nonzero status codes. The signed replay preserves its expected nonzero exit after writing the translating gate measurements and receiver diagnostics. The plot command reproduces the spatial figure for the stationary matched field. The compiled old pair below can also be replaced by a Release build and matching plugin of the pinned SHA.

```sh
r=$PWD/refactoring/phase-field-fault/results
p=$i/benchmarks/growing_fault/nodal_friction
lib=$p/libnodal_pilot.release.so
old=/tmp/pre-c-removal/c1
oldexe=$old/bin/aspect-verified
oldlib=$old/nodal/libnodal_pilot.release.so
python3 "$r/signed-rsf-45/replay.py" "$exe" "$lib" "$w/signed" "$w/measures"
python3 "$r/signed-rsf-45/plot.py" "$w/signed/plus" "$w/signed-traction-age.png"
python3 "$r/retire-fault-strips/replay_history.py" "$oldexe" "$oldlib" "$exe" "$lib" "$w/lifetime"
for tier in baseline candidate; do
  if [ "$tier" = baseline ]; then x=$oldexe; law=$oldlib; else x=$exe; law=$lib; fi
  for n in 1 2; do
    for solver in direct 'distributed Krylov'; do
      python3 "$p/run.py" "$x" "$law" "$w/$tier/$solver-$n" --mode signed-rsf --cells 16 --speed 0 --ranks "$n" --solver "$solver"
    done
    python3 "$p/run.py" "$x" "$law" "$w/$tier/operator-$n" --mode operator --ranks "$n"
    python3 "$p/run.py" "$x" "$law" "$w/$tier/mirror-$n" --mode signed-rsf --cells 64 --speed 0 --sense -1 --ranks "$n"
    for v in 0 6; do
      python3 "$p/run.py" "$x" "$law" "$w/$tier/dashpot-$v-$n" --mode finite-slip --cells 64 --speed "$v" --ranks "$n"
    done
  done
done
e=$i/benchmarks/growing_fault/parameter_compatibility
python3 "$e/check.py" "$exe" "$e/libfault_parameter_probe.release.so" "$lib" "$w/sdk"
f=$i/benchmarks/fixed_fault
python3 "$f/picard_section/check.py" "$exe" "$f/picard_section/libpicard_section.release.so" "$w/picard" --ranks 1 2
python3 "$f/bulk_stokes_patch/run.py" "$exe" "$f/bulk_stokes_patch/libbulk_stokes_patch.release.so" "$w/bulk" --ranks 1 2
mkdir "$w/curved"
(cd "$w/curved" && ASPECT_SOURCE_DIR="$i" "$exe" "$f/curved_mature/curved_mature.prm")
fr=$i/benchmarks/phase_field_surface_energy/fracture_rows
for n in 1 2; do
  d=$w/fracture-$n
  mkdir "$d"
  cp "$fr/hanging.prm" "$d/case.prm"
  echo "set Additional shared libraries = $fr/libfracture_rows.release.so, $lib" >> "$d/case.prm"
  echo "set Output directory = $d/output" >> "$d/case.prm"
  ASPECT_SOURCE_DIR="$i" mpirun -np "$n" "$exe" "$d/case.prm"
  python3 "$fr/check.py" "$d/output" --step 0 --ranks "$n"
done
```

To reproduce the obsolete checkpoint control, run the pinned `benchmarks/growing_fault/growing_seed.prm` with `Steps between checkpoint = 1` and copy its accepted restart directory to each new case. Use the current curve base with its supplied plugin, or the mature fixed input with surface pressure 200 Pa, a fixed interior trace from (.5,.1) to (.5,.9) m, fitting disabled and four explicit DG fields of types stress, stress, stress and phase field. Set `Resume computation = true`. The original ASPECT metadata must match far enough to call the material reader.

The older mature controls and the moving spatial accuracy gates need separate review. The experimental branch has no autonomous cohesive-growth production path.
