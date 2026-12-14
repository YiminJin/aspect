# Reproduction and operator coverage

## Reviewed state

Started on `experiment/nodal-cohesive-friction` at `77d4e19bfd38098d9591141a8b4788db0d74ce20`, matching the brief. Tracked tree and index clean. Preserved all 114 pre-existing untracked files, including the supplied brief and Python script. SHA-256 of `git status --porcelain -uall` at entry was `61f0c8485dc86f5fd9c58e9dc46e1a4c13821213e5ef73f04fbd491cc26e9543`. No uncommitted source or input changes used. No modifications to the solver, production tolerances, inputs, references or manuscript.

The [retained SDK](../equation-contracts/REPRODUCE.md) is ASPECT 3.1.0 Release, deal.II 9.6.2, Trilinos 14.2.0, Open MPI 5.0.6, GCC 12.4.0. The configured banner still says b67c17095. The SDK includes b350de655. Checked the changes through the reviewed commit in the sources, headers, unit tests and pilot. The Stage 4C build script recompiles the affected unity objects including both Newton callers and tests and links into scratch. The resulting SHA-256 matches the [overnight build](../overnight-4b-to-6/4c/README.md). The existing pilot and private plugin use /usr/bin/g++ 16.2.1. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. One or two local MPI ranks, one numerical thread per rank, sequential builds and dense solves.

| Artifact | SHA-256 |
|---|---|
| SDK executable | `4ee001a8d58b7de829f53a5a3e606e6c19734e45d73d9a9e58d564441b5a39c9` |
| Tested executable | `45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a` |
| libnodal_pilot.release.so | `59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f` |
| probe.cc | `a10bb5425fae611c03f097faa085e9858a248a57ae815fb43807f9d4f13305f7` |
| libfracture_rows.release.so, first run | `606d0043d8f4c06fe3db0578c0214202fccb926cb3096e545c3f1ceead2a9d99` |
| Same source, fresh build including extra work trial | `489ba77ef69a221c0621e891ab2a4ccec5432e3747239e29c3b1bb35efb1568d` |
| Final verification build under recheck | `93a706915caed8f5ad25fcadba59fddb724a91ad4a207fc131e07ad3cbefdea0` |
| Supplied stage7_reference.py | `51860038ac153ad2c6b77b481f8b6220b056eabf06bbf45ac2aefdc237669ba1` |

The scratch path is embedded in the plugin's exception strings. The first two builds used `/tmp/stage7-77d4e19bf/src/probe.cc` and the corresponding `repeat/src/probe.cc`. Moving the build changes the binary hash. The first two builds reproduced every common CSV row byte for byte. A third run of verify.sh reproduced all 25 CSVs, companion output and the plot byte for byte.

## Commands

Use Bash from the worktree root with the configured build and pilot above. Choose a fresh directory each time. The source executable and installed plugins stay untouched.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset ASPECT_GENERATE_REFERENCE_OUTPUT
d=$PWD/refactoring/phase-field-fault
g=$d/results/first-activation
b=$PWD/build-handoff/build
w=$(mktemp -d /tmp/stage7-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
python3 -B "$d/results/overnight-4b-to-6/4c/build.py" "$b" "$w/final" > "$w/build.log" 2>&1
(cd "$w/final" && ./aspect-release --test > "$w/unit.log" 2>&1)
(cd "$w/final" && mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' > "$w/focused.log" 2>&1)
bash "$g/verify.sh" "$w"
cp "$g/probe.cc" "$w/format.cc"
astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
cmp "$w/format.cc" "$g/probe.cc"
git diff --check 77d4e19bfd38098d9591141a8b4788db0d74ce20 HEAD
~~~

Normal suite passed 3490 assertions in 86 cases. The two-rank filter passed 12 cases with 222 and 223 assertions. AStyle 2.04 left the probe unchanged. [verify.sh](verify.sh) builds a scratch copy with the existing fracture-row plugin CMake recipe, runs [run.sh](run.sh) in assembly mode, checks the point, uniform and frozen cases, solves the released cases, replays them, then checks exact momentum and plots. If the author's optional script is present it is run separately and [compared](compare.py) only after the solves. Its recorded [stdout](companion.txt) is retained here. The independent calculations run without it. All numerical outputs go to `$w/tables`, with raw input, rank exports and logs kept under `$w`. To regenerate the figure alone from committed data use `python3 -B "$g/plot.py"`.

The sweep records expected failures so later tests can finish. This separate check of exact admissibility exits **1** on the reviewed implementation.

~~~bash
awk -F, 'NR>1 && !$2 {print "Intact guard admitted nonzero a =", $1; failed=1} END {exit failed}' "$w/tables/invalid.csv"
~~~

[Unscaled equilibrium](equilibration.csv) and [unsuccessful initial guesses](iterations.csv) are reproduced automatically. The full numerical trajectories in the latter are capped at 50 evaluations. The [independent point test](intact.py) also requires rejection of the ordinary nonzero strain.

## Where the executable enters

1. Normal positive-duration cohesive mechanics goes from [Simulator<2>::solve_coupled_fault_newton](../../../../source/simulator/solver_schemes.cc) to [advance_step and solve_cohesive_mechanics](../../../../source/simulator/solver/growing_fault_step.cc). [CohesiveFaultSystem::assemble](../../../../source/simulator/solver/phase_field_fault_assembly.cc) gathers bulk projections at the stage, solves the curve balance and assembles the response. The Newton driver supplies bounds through `prescribed_newton_increments`. The material requires [Fix cohesive phase](../../../../source/material_model/phase_field_fault.cc) for this route. Assembly makes the bounds coincide. Recovery uses the physical row pairing and reflected endpoints. `stage_cohesive_endpoint` stages history, then the material's post-accept signal calls [accept_endpoint](../../../../source/material_model/phase_field_fault/cohesive_curve_history.cc).
2. The [probe](probe.cc) runs as a postprocessor on the pilot's initialization mesh at time zero only. The pilot provides the cell layout and phase FE space. It supplies none of the test's loads or trial history. Periodicity is imposed by taking the invariant x mode. Along-strike jumps and fluxes vanish identically. The pilot's original velocity boundary data do not drive the section. No positive-duration Simulator growth step, nonlinear callback, pressure transport, production recovery or production acceptance is claimed.
3. Read [CohesiveMaxwell](../../../../include/aspect/material_model/rheology/cohesive_maxwell.h) and its [implementation](../../../../source/material_model/rheology/cohesive_maxwell.cc) first. The probe calls the real response, derivative, energy and underlying [degradation](../../../../include/aspect/phase_field/degradation.h). Uniform Newton and nonuniform replay both use actual [FractureRows and projected gradient](../../../../include/aspect/phase_field/fracture_rows.h). The frozen R calculation is independent and has no production growth law.
4. For the nonuniform replay, only order, prestress, parent and midpoint coefficients and the Q2 gradient are supplied. A privately specified horizontal segment from (0,.5) to (2,.5) m with projection radius 1 m covers the whole section. The ordinary [pilot](../../../../benchmarks/growing_fault/nodal_friction/loaded.cc) uses a different inclined curve and .105 m width. Copying that mask would omit candidate points. In the ordinary assembly an inactive foot means zero resistance. On our plane `MaterialFaultTrace::project` returned every foot active, with ξ=x/2 and zero reported maximum coordinate error. No phase-dependent mask. The free first pass builds real [NodalCohesiveTransfer](../../../../include/aspect/reconstructed_fault/nodal_cohesive_transfer.h) moments, sums across MPI and applies the signed linear inverse (M+βK)⁻¹. A second pass evaluates the actual βV at the feet. The pilot's friction model and nonlinear station solver are outside this test.
5. [Replay checks](replay.py) independently integrate each original 2D row before replacement, its restriction, projected gradients, work, signed rate and stored energy. All 30 combinations cover uniform, released ramp, reversal, frozen ramp and a work trial on 8, 16, 32 transverse cells at one and two ranks. Each rank has nonzero rate contribution. At 32 cells both ranks contribute 4096 newly active upper samples each. Largest original and restricted residual differences are 3.14e−16 m² and 1.36e−14 m in the normalized rows. Largest projected gradient for converged inputs is 5.22e−12. Largest surface and cohesive energy differences are 1.43e−13 and 2.75e−15 J/m². Reintegrating at order 20 changes the comparison to at most 9.84e−13 m in the restricted row and 8.54e−12 J/m² in spring energy. This higher-order evaluation holds the solved gradient and phase fixed. Separate order changes in the [coupled solves](RELEASE.md) resolve both fields again.
