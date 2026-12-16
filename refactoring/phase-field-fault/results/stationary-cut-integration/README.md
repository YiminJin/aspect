# Stationary elastic cuts in ordinary ASPECT

Run the supplied 30° example with the normal Release executable and a compiled benchmark plugin. It finishes a load, hold, veto, retry and unload in 16 accepted steps. The **first limitation is timestep accuracy**. These deliberately coarse steps make rejection observable. In Stage 13B the fixed comparison grid underestimated work by 6.21% relative to subdividing each accepted interval 32 ways. Revisit temporal convergence before using either coarse trajectory for physical predictions.

~~~text
benchmarks/growing_fault/stationary_cuts/README.md
benchmarks/growing_fault/stationary_cuts/stationary.prm
refactoring/phase-field-fault/results/stationary-cut-integration/REPRODUCE.md
~~~

**Recommendation.** Move this stationary implementation to qualification on its stated domain. Keep the transported nodal default and separate storage-free mature R0. This exercise does not establish general grid convergence, accuracy through a fast transient or production scaling. There is no support here for growing, translating, rotating, relaxing, curved, boundary-touching or adaptive cuts.

## Which clock did the solver use?

D = 0.9765625 ms. The hold spans 8D to 9D. All paths end at 13D = 12.6953125 ms. Durations and work below use the ASPECT clock. A veto leaves the cumulative ledger unchanged.

| Trace and driver | Cuts / samples | Accepted / vetoed | Work J/m | Peak final slip µm |
|---|---:|---:|---:|---:|
| 30° on the archived accepted times | 352 / 5,184 | 15 / 0 | 3.1340490921 | 0.5535036551 |
| 30° ordinary fault RSF, direct | 352 / 5,184 | 16 / 1 | 3.1410407513 | 0.5547347133 |
| Same, distributed Krylov | 352 / 5,184 | 16 / 1 | 3.1410407513 | 0.5547347133 |
| 0° ordinary fault RSF | 96 / 768 | 13 / 0 | 0.1493780892 | 0.0304378426 |
| 30°, direct effect 0.014 | 352 / 5,184 | 16 / 1 | 2.8686860474 | 0.5017857127 |

The 15 intervals are exactly the accepted serial endpoints in the 13B attempts table with knots snapped. Its historical driver vetoed the first proposal and retried at 0.62400275 ms (0.21612297 slip distances). The fixed replay only schedules accepted intervals. It has no veto. The ordinary manager used 0.25, 0.85 proposal safety, 35% growth, maximum and initial duration D, no log-age cap and the existing 0.90 retry. The first hold reached 0.332561887566 slip distances. Retrying at 0.660708790500 ms gave 0.228427956154. This accounts for the work difference. Rotating the input turns the force and initial data while the square walls stay fixed.

The reduced calculation preceded integration. The first eight durations agree. At the first veto the unperturbed reduced prediction is 0.332561887406. This changes the retry by 3.19×10⁻¹³ s and the maximum subsequent endpoint difference reaches 1.80×10⁻¹² s. Replaying the actual times, including the discarded proposal, separates this clock effect from the solver residual below. No limiter or acceptance tolerance was changed in production.

![Travel fraction, cumulative work and distributed action error](stationary.png)

Left and center show the active part of the interval. Symbols use step endpoints and the shading marks the hold. The red cross is excluded from cumulative work. Right shows centered differences at the veto, with age held fixed only in the two dashed negative controls. Use `python3 refactoring/phase-field-fault/results/stationary-cut-integration/figure.py` to regenerate the figure.

## Equations, measures and state

The unit square has 16 × 16 affine Q2/Q1 cells, 2,210 free mechanical rows, homogeneous velocity walls and π = p/G pinned at the lower left. The straight interior band has length 0.75 m and half width 0.0625 m. The supplied profile is d = 0.25 inside and zero outside. With G = 80/3 GPa, Kf = 60 kPa, AT1 and strength 85 MPa, the existing degradation gives

$$
 H = \frac{2 G K_f}{\mathrm{strength}^2}\frac{d(1+d)}{(1-d)^2},
 \qquad F=\frac{H}{1+H}.
$$

The uniform shear prestress τ₀ = 95 MPa and a₀ = Hτ₀/G give zero initial inventory. In SI the benchmark prescribes θ₀ = 1 + 0.4 sin(10π(s+0.375)/0.75) seconds. Coordinates s,r are relative to the center along the tangent and its counterclockwise normal. The independent body force is β(t) r exp[−½((r/0.08)²+(s/0.24)²)] times the tangent. Its coefficient is 2.46×10¹⁰ N/m⁴ times piecewise linear amplitudes 0, 0.9, 1, 1, 0 at 0, 4, 8, 9, 13 D. Gravity is zero. The gravity and generic material right-hand-side interfaces do not supply a prescribed whole-cell body load at both absolute times of this coupled operator. The provider supplies the function and its checkpoint parameters. Host FEValues evaluates it on all cells, including the intact region.

Take h = Δt/2, z = h uₘ, γ(w) = 2 t·ε(w)n. All displacement-like quantities are in m. The signed A response is the configured asinh law with radiation damping and constant compression of 70 MPa. It uses θ(h) = θₙ exp(−x) + h(1−exp(−x))/x, x = h|V|/Dc, with the continuous limit at rest. At each cut

$$
 B_i z=\int F\gamma(z)\,dr,\quad c_i=\int F/G\,dr,\quad
 d_i=\int [F(\tau/G+a)-a]\,dr,\quad h V_i+c_i f_i=d_i+B_i z,\quad f_i=R(V_i,\theta(h)).
$$

L returns hq = F[(τ−f)/G + a + γ(z)]−a for every native point. Relative to the balanced prestress the weak momentum equation is intact plane strain on Uₙ+z and absolute πₘ, less the band integral of (aₙ−a₀+hq)γ(test), less the whole-cell load divided by G. Continuity tests −div z. Frozen phase coefficients have identical lower and upper bounds. The prescribed sharp profile supplies the stiffness independently of the DG cell averages. All phase energy increments, KKT and both transport contributions are zero.

Whole-cell tensor Q8 integrates the load, elasticity and pressure coupling. Projected vertex events and the two edges define tangential Q8 panels. Normal Q4 pieces stop at faces. The physical area ds dr is mapped once through FEValues and checked against the geometric measure. Only dr enters the normal moments. The cut index, segment and point number are physical identities. The shifted polynomial unit test integrates a nonconstant cell-local moment over 43 cut cells and checks 0.014553844050034044 m² from independent clipped polygons and triangle quadrature. The largest sample coordinate or weight difference from the independent layout was 5.56×10⁻¹⁶ m.

For ρ = Rᵥ + Rθ ∂ᵥθ(h), the derivative of resistance with respect to free half-displacement is kᵢ = ρ/(h+cᵢρ). The existing identity border takes P = Bᵀ diag(ds)/G and Q = −diag(kᵢ)B. The direct backend factors the bordered matrix and the distributed backend applies the condensed action

$$
 A-PQ=K_0-\int F\,\gamma\otimes\gamma\,dA+B^\top\mathrm{diag}(ds_i k_i/G)B .
$$

Each rank contributes only its owned cells. The section reductions exchange binary128 moments as bytes and sum by rank. A partition of cut indices solves once per cut and evaluation, communicates the wide return, and agrees on local failures before the next collective. Section integrals, ages, stress, native strain and travel, station slip and travel, and cumulative work stay wide. The FE system, constraints, mapped shapes and saved U and π are binary64. The age and rate views for the existing controller and the diagnostic projections are binary64. No rounded view initializes a new return. Checkpoints store the wide records without a real-type conversion. Their byte representation needs a compatible architecture and ASPECT archive format. The physical key covers the Cartesian lines, material vertices, profile, sample rule, initial values, loading signature, crack law, mechanical and resistance parameters. Changing owners rebinds local records by cell.

M recovers Uₑ = Uₙ+2z, πₑ = 2πₘ−πₙ and fₑ = 2f−d/c. A separate endpoint residual uses the endpoint load and line reaction. Native stress advances by 2G(γ(z)−hq), recoverable and signed shear by 2hq, and absolute shear by 2|hq|. Cut slip and travel advance by Δt V and Δt |V|. Endpoint age uses θ(Δt) from the original parent. Dissipation is Δt Σ ds f V once. Independent area work integrates 2hq f. Energy replaces the intact oriented shear square by the recovered one and adds G(a²−a₀²)/(2H) inside the band. At the ordinary final time the work input of 3.15102209 J/m balances 3.14104075 J/m friction and 0.00998149 J/m remaining storage within the accumulated residual.

## Verification

The observer uses public interfaces. It reads the provisional and accepted material records before the timestep decision, reassembles at the published midpoint velocity and pressure, and applies the real distributed tangent. It neither selects a correction nor commits a state. Run directories retain physical-order temporary arrays and full-precision material byte strings. Only the compact evidence and figure enter Git. Uninstrumented runs gave identical accepted ledgers.

**First discrepancy.** The initial ordinary attempt missed the veto. The first unloaded-iterate residual norm was 4.60851×10⁻⁵ m instead of 4.95526×10⁻⁵ m. The body force evaluation and velocity tests used different tensor point orderings. Pairing them in the same FEValues loop fixed the very first free momentum rows. The final free load error is ≤1.77×10⁻¹⁹ m, prestress ≤1.09×10⁻¹⁹ m. The largest row difference from independent reassembly is 1.87×10⁻¹⁸ m. No change was made to the law, clock or gates.

| Maximum over tested candidates, including vetoes | Measured | Limit |
|---|---:|---:|
| Free midpoint ℓ², m | 7.48e−14 | 1e−13 |
| Free endpoint ℓ², m | 1.09e−13 | 2e−12 |
| Local shear balance, s⁻¹ | 4.93e−33 | 1e−14 |
| Normal rate balance, m/s | 2.35e−33 | 1e−14 |
| Inventory against d+2(Bz−hV) and c fₑ, m | 6.01e−37 | 1e−18 |
| Area minus line work, J/m | 1.43e−30 | 1e−11 max(1e−12, abs(work)) per step |
| Energy imbalance, J/m | 1.53e−7 | 1e−5 |
| Energy unexplained by mixed residual work, J/m | 1.26e−10 | 1e−7 |

The reduced solver independently eliminates the bulk in µm and MPa. Its largest section error was 9.21×10⁻¹² µm against 10⁻¹¹. First solve unperturbed, then apply the measured signed mixed residual through the independent bulk inverse with the preceding endpoint continuity offset. The largest propagated displacement shift was 1.84×10⁻¹⁴ m. The energy comparison uses −2G(z·Rᵤ−πₘ·Rₚ). The arithmetic allowances alone cover the unperturbed discrepancies.

| Maximum absolute error | Unperturbed | With residual propagation | Arithmetic allowance |
|---|---:|---:|---:|
| Endpoint displacement, m | 1.67e−14 | 4.15e−17 | 1e−12 |
| Midpoint velocity, m/s | 1.91e−10 | 1.75e−14 | 1e−6 |
| Midpoint / endpoint pressure, Pa | 0.00982 / 0.0156 | 0.00059 / 0.00059 | 1 |
| Midpoint / endpoint resistance, Pa | 0.0112 / 0.0226 | 1.90e−5 / 1.98e−5 | 1 |
| Slip rate, m/s | 1.87e−12 | 7.73e−15 | 1e−6 |
| Age at either time, s | 9.96e−10 | 4.4e−12 | 1e−7 |
| Cut slip or travel, m | 1.83e−15 | 1.1e−17 | 1e−12 |
| Native stress, Pa | 0.0285 | 1.12e−5 | 1 |
| Native signed / absolute shear | 1.35e−13 / 3.96e−13 | 1.75e−16 / 2.24e−16 | 1e−12 |
| Cumulative work, J/m | 3.85e−9 | 2.79e−11 | 1e−6 |
| Storage, J/m | 5.62e−7 | 2.61e−10 | 1e−6 |

**Action and cancellation.** At the discarded hold, 96 cuts span two ranks. Centered residual differences against the consumed Krylov action reach 1.76×10⁻¹¹ on all 2,210 free rows and 2.74×10⁻⁹ on the 1,065 disjoint receiving rows at ε = 10⁻⁴. With the partial speed slope alone these become 2.68×10⁻⁵ and 0.0101. Independent elimination agrees to 1.10×10⁻¹⁵ and 3.20×10⁻¹⁵. The intact and pointwise terms on the disjoint rows are exactly zero. Dropping the first segment of the most active cut at the veto changes work by 0.0236923 J/m against a 1.91×10⁻¹¹ J/m budget. The separate Stage 12B near-rest fixture gives 2.1283354106254×10⁻¹² J/m and area minus line 1.17×10⁻³¹ J/m. Rounding the native rate before forming its product raises the error to 4.69×10⁻¹⁸ J/m, above the 2.13×10⁻²³ gate.

**Transactions.** A full-direction perturbation gives 1.91×10⁻⁵ m of residual. Discarding nonlinear probes and recovering again leaves the parent, staged candidate and repeated recovery byte-identical. Ordinary Newton took no backtracks. The clean short-step control matches all 16 accepted histories and midpoint fields exactly. A snapshot before the proposal at 9D contains the 8D accepted material state. All three restarts recovered that parent exactly. One to one repeated all nine remaining candidates byte for byte. One to two and two to one kept decisions with clock shifts below 9×10⁻¹⁷ s. Across all comparisons including Krylov the maximum clock shift was 3.20×10⁻¹⁵ s, endpoint pressure difference 0.00616 Pa and work difference 6.62×10⁻¹² J/m. A changed direct effect failed checkpoint validation. Fresh finite viscosity, phase growth, adaptation, moving walls and a boundary-crossing band were rejected.

**Public output.** The independent whole-cell stress check uses Simpson integration of Q2 displacement gradients, the plane-strain deviator and the area mean native shear correction. Mesh IDs are Morton ordered in this example. The permutation is checked at every native coordinate before comparing the 17 frames. All four DG fields were constant in each cell to the tested tolerances. Peak errors were 3.89×10⁻¹⁶ in phase and 2.69×10⁻⁷ Pa in stress. Accepted point and station tables matched candidate arrays exactly. At rest, subtracting two nearly equal cumulative binary128 work values can lose the tiniest step. The exporter comparison uses the per-step work gate and separately checks the direct step integral.

## Cost and linear solves

The full interval is 12.6953125 ms. The first two runs omit the measurement plugin. One numerical thread per rank. Wall time includes initialization, output, restart creation and shared laptop contention. CPU is summed across ranks, memory is the largest per-rank high-water mark. One/two-rank results here are correctness checks. Wall time varied substantially between concurrent runs.

| Run | Ranks | Newton corrections | Backend calls | Extra linear refinements | FGMRES iterations | Max true delivered relative residual | Wall s | CPU s | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary direct | 1 | 28 | 45 | 21 | 0 | 3.33e−13 | 33.49 | 26.67 | 309 |
| Ordinary Krylov | 2 | 28 | 28 | 0 | 1,457 | 1.56e−13 | 51.97 | 19.55 | 270 |
| Audited direct | 2 | 28 | 45 | 15 | 0 | 6.57e−13 | 33.03 | 31.75 | 298 |
| Fixed comparison, direct | 1 | 25 | 40 | 18 | 0 | 2.66e−13 | 31.49 | 28.56 | 308 |
| Clean shorter interval sequence, direct | 1 | 26 | 42 | 20 | 0 | 3.33e−13 | 33.63 | 29.63 | 309 |

The direct backend also factors for the zero continuity projection on each attempt. The existing correction solver refines when the true condensed free-row check requires it. The unpolished bordered defect can be much larger for small right-hand sides. Every delivered correction met 8×10⁻¹³. The veto cost two Newton corrections. No additional solver, global matrix replica or acceptance rule was introduced. Layout and section communication remain replicated by cut, native point state is local, and the direct factorization and checkpoint collection remain centralized. No scaling claim follows.

## Short reading order and ownership

Start at `Simulator::solve_coupled_fault_newton` → `GrowingFault::advance_step` → `solve_cohesive_mechanics` → `CohesiveFaultSystem::assemble` → `solve_prescribed_rows`. ASPECT retains scheduling and `post_accept_timestep`. `FaultNewton::iterate` still chooses the trial fraction and calls the same fixed-row backends. There is no dispatch change in Simulator. These two files give the data contract and its mechanical use.

~~~text
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/simulator/solver/stationary_cut_assembly.cc
~~~

1. The provider gives fixed physical data. `StationaryCuts` builds the fitted rule independently of the constitutive law. `StationaryLayout` maps it to the fixed mesh, checks support and binds checkpoint data. Changing angle requires only input. A new admissible damage law changes the material calibration, with no geometry dependency.

~~~text
benchmarks/growing_fault/stationary_cuts/loading.cc
include/aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h
include/aspect/reconstructed_fault/stationary_cuts.h
source/reconstructed_fault/stationary_cuts.cc
source/material_model/phase_field_fault/stationary_cut_history.cc
~~~

2. `CohesiveCurveHistory` owns the immutable parent, trial and publication. The resistance owner uses the configured signed coefficients. `PhaseFieldFault::timestep_rates` reads actual cut rates with their matching controller ages. The nodal observer and vertex moment check remain on the transported route. The stationary check uses integrated normal rates. The optional output writes accepted data.

~~~text
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/rheology/rate_and_state_friction.cc
source/material_model/phase_field_fault.cc
source/postprocess/growing_fault_history.cc
~~~

3. The ordinary coupled system owns scaling, whole-cell FEValues, pressure terms, constraints, residual norms and field publication. `cache_cut_shapes` and `assemble_stationary` supply only the fixed-band mechanics. The closest ASPECT facilities are the Stokes strain-work contraction and Q2/Q1 mixed FE operators. The normal return spans cells and ranks so a local material evaluation cannot assemble the border or publish history. No production type refers to the square, station count or load constants.

~~~text
source/simulator/solver/growing_fault_step.cc
include/aspect/simulator/solver/phase_field_fault_assembly.h
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver/fault_stage_linear_solver.cc
unit_tests/stationary_cuts.cc
~~~

## Provenance and branch checks

Starting branch `experiment/nodal-cohesive-friction`, HEAD `b12d9dcf89d61646dd37be580f002e1c0000ff12`. No tracked changes. The original 143 untracked entries were inventoried and preserved. The SHA256 of the initial short status with all untracked files was `f3b58aa060b502176ae4c7e2fef7addc3189517d7360b427a292f02deb6843cc`. The initial fresh build compiled the baseline sources with the binary128 configuration probe and four empty future translation units so that the same ordinary CMake build could be used incrementally. No generated ASPECT source or dispatch overlay was used. A separate fresh build of the completed implementation disabled quadmath. The flags and commands are in the reproduction document.

Release ASPECT 3.1.0, GCC 12.4, CMake 4.4.4, Open MPI 5.0.6, deal.II 9.6.2 (32-bit indices, AVX), Trilinos 14.2.0, p4est 2.8.7 and World Builder 1.1.1. Independent checks used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. The build was configured before the final commits. The executable's embedded revision identifies that configure step. Binary SHA256 values distinguish the actual builds.

| Artifact | SHA256 |
|---|---|
| Pinned reference | `7f2519e2e67339d620e8e027559daf759791a9764de018d4260a85a6db3da04f` |
| First integrated candidate for branch controls | `6b8e64a02d829e7d45d3cbc453ae114d7daa5a405e4a920511d7f3a593c3c251` |
| Final executable | `dae667f731e68af7905fb883ad4987b839c9b341fc33e0a93135668ec1876495` |
| Final example plugin | `2dcb0b81436f7540524339b868a7b46a4f5fefc8a3411aca060fda5b160660a7` |
| Measurement plugin | `9b56a7aed1ee56d54c8e8633699cd16ffb44a4a2c003d395f75ee100635e0a03` |
| Capability off | `f814a56d3970ab373b059ba7edcba6e3242a0e97c74577f3365e6c440fd411da` |

- `--validate` and the full unit suites passed. Baseline 3,490 assertions in 86 cases, final 3,506 in 88, capability off 3,495 in 87. The latter diagnosed the missing binary128 capability on selection. Geometry and law unit tests include the shifted polynomial, rest, both signs including 10⁻²⁵ m/s, and finite differences of the total force derivative.
- Scoped CTest 12/13, feature-off 4/4, ordinary comparisons 0/5 on both baseline and final. All six failing diffs match bytewise after replacing only the run directory. `pressure_constraint` reproduces 76.1249075 vs 76.1249063. The other failures are `ascii_data_boundary_velocity_residual_shell`, `heat_flux_map`, `prescribed_solution_velocity_function_box`, `simple_shear_output_the_mobility` and `viscoelastic_stress_postprocessor`. Original reference files are unchanged.
- Both mature Newton drivers, pressure one/two ranks, pressure lifecycle and stage pressure, hanging midpoint, projection moments, thermal, observation and stress checks passed. The installed-example controls exercised layered faults, phase energy, ridge, pressure, signed curve and scalar slabs. The initial staged prefix omitted the scalar library. Supplying it restored that group. The final complete seven-group driver passed in a fresh staged prefix.
- Fresh pinned and final legacy Newton replays agreed on all 314 CSVs. 310 were byte-identical and four differed only in timings. The same nonlinear decisions and statistics passed, including direct and Krylov, both slip senses, signed continuation from the pre-change checkpoint, exhausted-correction rollback, and mature retry versus clean. The mature 60 s Newton case took 38 corrections and 421 Stokes iterations.
- The older physical-fields archive remains compiler sensitive. GCC 12 evaluates the last vertex x as 1.1786854249492382 m versus 1.1786854249492380 m in that file. Its exact vertex check fails. Rebuilding the pilot with the earlier GCC 16 compiler cleared that check. The old restart still failed the bitwise node comparison, including 1103.9180908028825 vs 1103.9180908028827 Pa at the first node. The two failures also occurred on the pinned executable. Both clean and resumed GCC 16 node files match their pinned counterparts exactly. No compatibility gate was relaxed.
- The legacy translating profile at 6 m/s still fails its rigid stage and recovered stress maxima (680.831 and 752.692 Pa against 600 Pa), slip and Maxwell knot terms. This build did not reproduce the extra two-rank stress failures expected by the historical controls script, so that script also exits nonzero. Pinned and integrated metric files match on both ranks except elapsed time. This limitation is outside fixed kinematics.
- The checkout's AStyle 2.04 settings were applied to the changed C++ files with unrelated formatting retained. The scoped diff was checked. Full unfiltered CTest, multi-node or large-mesh timing, mixed-endian restart, BP3, granite, moving geometry and general phase evolution were outside this check.

## Local review sequence

| Commit | Scope |
|---|---|
| `274da73ed` | Independent clock predictions and fixed-grid input before production changes |
| `123eb3ec7` | Fitted geometry, signed resistance arithmetic, build probe and unit checks |
| `eb170e5c0` | Stationary history, checkpoint, controller and existing bordered FE system |
| `2f5ecb680` | Accepted output, benchmark provider, time limiter and runnable input |
| `8c8ea3860` | Independent replay, action and transaction checks, figure and compact evidence |

The documentation commit follows these increments. The detailed commands include both attempted historical replays and the matched baseline repeat. Start with the totals, then inspect any individual conservative gate, propagated comparison, rank change or performance count directly.

~~~text
refactoring/phase-field-fault/results/stationary-cut-integration/data/totals.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/attempts.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/gates.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/replay.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/equivalence.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/actions.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/tangent.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/cancellation.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/publication.csv
refactoring/phase-field-fault/results/stationary-cut-integration/data/cost.csv
~~~
