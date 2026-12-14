# Reproduce Stage 2

## Provenance

The reviewed and actual starting revision was `29b7b503726b9737b186c48d421b6aac61c9b37b` on `YiminJin/aspect`, branch `experiment/nodal-cohesive-friction`. Tracked files were clean. The 108 pre-existing untracked entries included the assignment and were left out. Commit `e35a1e2c6274c0437e8fcda47d88f616d51ac1ef` contains the common FE equations, exact patch and independent profile checks. This revision adds the smooth tests, production replay, tables and review material. Neither changes production sources or inputs.

The recorded environment used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. One thread per process, serial FE study, one and two MPI ranks for production replays and focused tests, at most four local workers. The [Stage 1 build](../transverse-mechanics/REPRODUCE.md) used the final [phase and history Release tree](../phase-handoff-and-history/REPRODUCE.md), configured at `b67c17095` and rebuilt through `b350de655`. The banner still shows the configuration revision. No production source changed from the latter through the measured start. ASPECT 3.1.0, GCC 12.4.0, deal.II 9.6-local and Open MPI 5.0.6. SHA-256 fingerprints follow.

| File | SHA-256 |
|---|---|
| Retained Release executable | `4ee001a8d58b7de829f53a5a3e606e6c19734e45d73d9a9e58d564441b5a39c9` |
| Private Stage 2 executable | `7e590f918f8ee81255858d365ff3be8bc7c98688006c324c982c495737da7a0e` |

## Commands

Run Bash from the repository root. The original scratch directory was `build-stationary-sections`. Use a fresh directory for each run. Allow about 1 GB for the private link and intermediate fields. Only the tables and figures are needed to review results. The independent calculations also run without ASPECT. The environment paths below refer to the measurement machine.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
base=$PWD/refactoring/phase-field-fault/results
one=$base/transverse-mechanics
g=$base/stationary-sections
export PYTHONPATH=$one:$g
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
w=$PWD/build-stationary-sections-replay
mkdir "$w"
git rev-parse HEAD
git status --porcelain -uall
python3 -B "$one/check.py" "$one/raw" > "$w/stage-1.log"
grep 'paired work' "$w/stage-1.log"
~~~

The saved Stage 1 check was run before extending the fixture and repeated in the final run. For both layouts the maximum paired work error was 3.46944695e−17 J/m here. The checker sorts by layer then arclength and compares a NumPy dot product of area and point work with the sum of two nodal works. The previously reported NumPy 2.3.5 value 4.16e−17 J/m is also inside the original budget. No reproducible failure or tolerance adjustment.

~~~bash
set -eu
out=$w/final
mkdir -p "$out/tables"
python3 -B "$one/check.py" "$one/raw" > "$out/stage-1.log"
python3 -B "$g/checks.py" "$out/tables"
python3 -B "$g/profiles.py" "$out/tables"
python3 -Bu "$g/experiment.py" "$out/runs" pilot uniform axes width extra joint stiffness > "$out/run.log" 2>&1 || { tail -15 "$out/run.log"; exit 1; }
tail -3 "$out/run.log"
python3 -B "$g/compare.py" "$out/runs" "$out/tables"
python3 -B "$g/figures.py" "$out/tables" "$out"
~~~

The initial pilot can also run in isolation with `python3 -B "$g/experiment.py" "$w/pilot" pilot`. To regenerate plots without the solver, use `python3 -B "$g/figures.py" "$g/tables" "$w"`. The checked-in tables preserve the measured results. Reruns write elsewhere.

### Production operator check

Use the Release tree above, including original unity objects, compilation database and Unix Makefiles link command. Only if building from scratch, substitute these paths and commands before the private link. The recorded executable was reused. A different revision string or build path can change fingerprints.

~~~bash
b=$w/build
sdk=$b
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$b" -j3
~~~

Use the Stage 1 private linker unchanged. It compiles the new test and the existing linear dashpot with the ASPECT flags and links them into a separate executable. No external pilot plugin is loaded.

~~~bash
mkdir -p "$w/src"
cp "$one/build.py" "$g/probe.cc" "$w/src/"
python3 -B "$w/src/build.py" "$b" "$w/link" > "$w/compile.log" 2>&1
sha256sum "$sdk/aspect-release" "$w/link/probe"
set -eu
out=$w/final
for n in 1 2; do
  mkdir "$out/production-$n"
  cp "$out/runs/L.txt" "$out/runs/R0.txt" "$out/production-$n/"
  (cd "$out/production-$n" && mpirun -np "$n" "$w/link/probe" --test 'Stationary sections*' > test.log 2>&1)
  (cd "$out" && mpirun -np "$n" "$sdk/aspect-release" --test '*cohesive*,*mature*,*signed*' > "unit-$n.log" 2>&1)
  grep 'All tests passed' "$out/unit-$n.log" "$out/production-$n/test.log"
done
python3 -B "$g/production.py" "$out"
cp "$out/production.csv" "$out/tables/"
~~~

The input is the wave pilot at step 8, midpoint .9375 s, with a nonzero native parent. L and R0 supply **their own** previous stress, point gradients, phase and 2,048 area weights. Invert the unit-scale profile with $\phi=2H_0/(1+2H_0+\sqrt{1+8H_0})$. The horizontal trace has eight segments and nine open vertices. Projection uses the actual trace in an extended box for the interior cohesive curve and a spanning box for the mature profile. The test maps the last vertex to the first on both rows and columns. Every rank reads the same file and owns indices congruent to its rank modulo the communicator size. Sum the owned bulk contributions once, keep the consistent line mass replicated and write vertex outputs only on rank zero.

- L supplies no line solution to C++. `CohesiveMaxwell::response` takes the actual full deviatoric increments and native stress and strain, first at zero resistance. `NodalCohesiveTransfer::add/sum` provides the free load and mobility. After periodic identification `inverse_rate_operator` solves the registered linear impedance system. Re-evaluate at interpolated traction. Compare the full midpoint tensor, rate, strain, area moments and both powers to the independent FE calculation.
- R0 supplies the converged positive rates. `restore_completed_integrals` receives the computed integral at every vertex, then `sample` evaluates the profile. The stage predictor uses `FaultMaxwellStress::trial_stress`. `SectionBalance::add_point` calls the actual mature law and `BulkPoint::mechanical_shear/add_balance`. Check the unmasked signed rows and each periodic column of `rate_tangent`, including the sign against centered residual actions at three amplitudes. Fixed parent and gradients, zero lift, zero background shear and 1 Pa dummy compression ignored by the dashpot. Dropping the virtual profile weight produced a .18031 Pa m residual, above the negative control minimum of 1e−4 Pa m.
- No production FE ray integration, contact determination, pressure coupling, active-set iteration, Stokes solve, transport or acceptance is asserted by this replay. There is no production R implementation. The fixed-frame experiment holds the native parent immutable during the solve, checks the returned state and advances it once. The [existing implementation guide](../../IMPLEMENTATION.md) remains authoritative for supported routes.

Maximum absolute discrepancies across layouts, with $10^{-12}+10^{-11}|x_*|$ per comparison, were

| Check | Error |
|---|---:|
| L free load and mobility | 1.67e−16 m²/s and 7.78e−16 m²/(Pa s) |
| L vertex speed and point rate | 2.64e−16 m/s and 4.17e−16 s⁻¹ |
| L recoverable strain and stress components | 4.17e−17 and 2.78e−16 Pa |
| L native and line power against .10768633813 W/m | 0 and 4.17e−17 W/m |
| R0 physical equilibrium and negative derivative | below 4e−16 Pa m and 4.45e−16 Pa s |
| R0 centered action, largest at 1/1024 m/s | 2.38e−14 Pa s |
| Largest difference between layouts | 7.78e−16 m²/(Pa s) in L mobility |

The focused ASPECT filter passed 255 assertions in 16 cases on one rank and 332 in 16 per rank on two. The private input and registration test passed five assertions per rank. The physical comparisons are in the Python checker. All measured production operations agreed with their own equations. The exploratory pilot initially saved just the maximum integrated recoverable slip. Before the comparison sweeps this was replaced by the full sampled line field. The final run reproduced every array in the 95 four-time comparison archives and both nonuniform replay reference archives exactly. Time columns in the run log are machine dependent.

## Discrete solve and verification

The smooth box is $[0,8]\times[-1,1]$ m, periodic in $x$ with the straight trace at $z=0$. The patch has length 2 m and two 1 m layers. Match both periodic endpoints in the basis. Q2 velocities vanish at the lower wall, with prescribed horizontal velocity and zero normal velocity at the upper wall. Use continuous Q1 pressure with lower-left coefficient zero. Both components of the interior velocity remain unknown. Parameters are $G=10$ Pa, $\eta=10$ Pa s, $\beta=1$ Pa s/m. No positive rate floor in the FE study. The [theory note](PROPOSED_THEORY.md) gives the tensor and endpoint convention.

For test velocity $v$, pressure $p$ and pressure test $r$, solve

$$
\int_\Omega [\tau_m:D(v)-p\,\mathrm{div}\,v] \,dA =
\int_\Omega b\cdot v\,dA+\int_{z=0} j v_x\,ds,
\qquad -\int_\Omega r\,\mathrm{div}\,u\,dA=0.
$$

The wave velocity is imposed by sampling the physical wall profile at Q2 nodes. $j=-.04$ Pa only in the forced patch. The smooth thickness profile is $H=m(1.5/w)(1-(z/w)^2)_+^2$ with $w$ in metres. Integrate positive support split at both edges. All prescribed knots also split the along-strike quadrature. Only $H>0$ contributes to a ratio containing $1/H$. The measured normal integral is used consistently in the law and energy ledger. The maximum relative discrepancy from the analytic integral is 4.17e−16. The tested line mass has positive eigenvalues, condition number 3 and positive load at every node. Because the profile is constant along strike, the normalized area test Gram matrix equals the same line mass.

Let $S u=\partial_z u_x+\partial_x u_z$ and let $A$ denote diagonal area weights. `System` eliminates only point rates. It solves a sparse coupled system for both components of velocity, pressure and signed Q1 speeds. For L, multiply the slip moment equation by $-\beta$. The shear block is $\kappa S^T A(1-F) S$, the velocity-to-line block transposed is $\beta S^T A F N$, and the line diagonal block is $-\beta(M+\beta N^T A F N/\kappa)$. For R these blocks are $\kappa S^T A S$, $-\kappa S^T A\chi N$ and $(\beta+\kappa/I)M+\kappa N^T A\chi^2 N$. Here the matrix $N$ maps vertices to samples. R0 drops the spring contributions on both sides. The normal, pressure and constraint operators are identical. L0 uses the active indicator instead of $F$ solely to test rank and load compatibility.

The test-only SuperLU factorization uses symmetric minimum-degree ordering and a .02 diagonal pivot threshold to limit fill on the indefinite system. This is a numerical ordering and pivot choice. No damping, regularization, least-squares selection or production tolerance change was used. Reuse one factor per fixed run. Estimate a 1-norm condition indicator of the free matrix with `onenormest` and solves in both directions. It depends on pressure gauge, scaling and units. It is neither an error estimate nor the condition of the continuum problem.

At every step `physical_rows` reconstructs weak stress and pressure rows before essential-row replacement, recomputes line tests by separate normal and tangential sums and checks the redundant continuity test. `check_action` also applies the weak equations to a non-solenoidal test vector using independent tensor contractions. `check_step` checks the two physical midpoint updates, local traction or restricted shape, inventory, reactions, pressure work, external power, both dissipations and line pairing. Smooth runs reject a nonfinite check or an absolute equation defect above 1e−9 in its SI unit. Exact patch comparisons have the tighter tolerances in [measurements](MEASUREMENTS.md). Projection, traction and energy measurements use native quadrature and pre-update histories. No FE projection or transport between steps.

### Cases, resource use and uncertainty

| Label | Bulk cells | Line elements | $\Delta t$ (s) | Gauss order per direction | Half-width (m) |
|---|---|---:|---:|---:|---:|
| pilot | 16 × 8 | 8 | 1/8 | 4 | .5 |
| fine | 64 × 32 | 32 | 1/32 | 5 | .5 |
| bulk1, bulk2 | 16 × 8, 32 × 16 | 32 | 1/32 | 5 | .5 |
| line1, line2 | 64 × 32 | 8, 16 | 1/32 | 5 | .5 |
| time1, time2 | 64 × 32 | 32 | 1/8, 1/16 | 5 | .5 |
| quad1, quad2 | 64 × 32 | 32 | 1/32 | 3, 4 | .5 |
| z64, joint | 64 × 64 | 32, 64 | 1/32, 1/64 | 5 | .5 |
| narrow | 64 × 64 | 32 | 1/32 | 5 | .25 |
| m1, m4, m16, m64 | 32 × 16 | 16 | 1/16 | 5 | .5 |

The narrow controls change only bulk to 32 × 32, line to 16, timestep to 1/16 or order to 4. Each primary band has eight elements per half-width. The upper-wall wavelength is 8 m and the localized forcing scales are about .51 m along strike and .25 m normal to it, versus fine cell sizes .125 and .0625 m. Order 5 integrates the degree-eight squared profile exactly. The rational mobility was checked by successive orders. No Cartesian parameter product was run.

The final 95 smooth trajectories used 4,976 direct solves in about 131 s summed elapsed time including setup, checks and field output. The 18,784-unknown wave pair took 1.60 and 1.56 s for 2 simulated seconds. The largest system had 37,248 unknowns, 36,735 free. Condition indicators reached 5.00e7. Maximum absolute linear residual was 2.61e−15. Physical free momentum, continuity including the pinned test and signed line row errors were at most 2.39e−15 Pa m, 1.67e−15 m²/s and 4.82e−15 Pa m. L line moments are multiplied by $\beta$. The maximum tensor or recoverable evolution defect was 8.38e−14 s⁻¹, local traction defect 6.67e−16 Pa and net force defect 7.13e−13 Pa m. No rejected steps or nonlinear corrections occur in this linear experiment.

For sampling, replay each FE gradient at fixed extra integration points throughout the trajectory with the same local recurrence. These histories never feed back. The common grid uses 64 equal panels in each direction with two Gauss points in $x$ and three in $z$. It splits every mesh, line and support edge. Rates and velocity are centered between adjacent stages at .5, 1 and 1.5 s. The last two stages extrapolate by half a step at 2 s. End stresses, strains, cumulative slip and work are actual endpoints. All-step peak gaps use the original staggered times without extrapolation. Section probes use exact horizontal FE evaluation at fixed $x$ and the native normal quadrature.

Use spatial RMS over the line for speed, accumulated slip and integrated recoverable slip. Use the whole box for stress, horizontal velocity, slip rate and recoverable shear, and only active area for cohesive traction. Energies and work are native totals divided by 8 m. At each of the four matched times take the norm of the **field difference**. For each observable use the maximum over those times. Repeat for successive levels of each axis and each law. Sum the two laws' last changes across four directions, with no Richardson factor. The additional normal and joint checks are kept separate. The scales for dimensionless comparisons are .30 m/s, .30 m, 1.5 Pa, $.30/(2w)$ for rates or strain in the corresponding SI units, and $.28125=G(.30\,{\rm m})^2/(2I)$ J/m² at $I=1.6$ m. Near zero use absolute gaps.

### Reading the tables

All are under `tables/`. Smooth tables retain eleven significant digits. Comparisons and assertions precede rounding.

| Table | Content |
|---|---|
| `patch.csv`, `perturbed.csv`, `rank.csv` | Exact controls, endpoint sign reversal and SVD compatibility. `internal` is velocity, `missing` the absolute work defect if the plane force is omitted. |
| `runs.csv` | One row per smooth trajectory. Mesh, costs, conditioning, equation maxima, extrema, uniform reference discrepancies. `peak_negative` is the magnitude of the negative part, `peak_counter` the largest mean opposing section slip. `peak_absolute` uses the integral of the absolute point rate. `peak_U` uses the largest integrated endpoint shear magnitude. |
| `sections.csv`, `profile.csv` | Sampled sections over time and both profiles at .984375 s. `mid` and `end` are physical times. Traction is active only where $H>0$. `prescribed` in the profile is $\chi V_{\rm int}$. |
| `walls.csv`, `ledger.csv` | Unreplaced wall rows at .984375 s in Pa m and complete step ledger in J/m. `top,bottom` are tangential resultants. `native` is integrated friction work. `constraint` is absolute reaction work. |
| `clocks.csv`, `peaks.csv` | RMS magnitudes and gaps at common times, then peak gaps and times over all steps. |
| `refinement.csv`, `uncertainty.csv` | Per-law changes, change in the paired difference and new gap. Summed last changes, physical scales and gap-to-change ratios. |
| `stiffness.csv` | Maximum matched-time field differences from R0 at the same resolution. The negative and absolute rates, energies and condition indicators are in `runs.csv`. |
| `production.csv` | Independent production replay discrepancies and one-versus-two-rank differences. |
| `cutoff.csv`, `shapes.csv`, `boundary.csv` | Pole, bounded moments and Q1-weighted interior and exterior contributions. Boundary support in m, squared weight dimensionless, rate in m²/s, shear in Pa m and power in W/m. |

Run the final source checks from the repository root.

~~~bash
/opt/astyle/2.04/bin/astyle --options=contrib/utilities/astyle.rc --suffix=none "$g/probe.cc"
git diff --check 29b7b5037
~~~
