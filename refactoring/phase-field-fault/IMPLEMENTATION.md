# Phase-field fault implementation in ASPECT 3.1.0

This experimental branch supports a prescribed mature frictional trace, frozen straight cohesive curves, finite-seed growth on a prescribed stationary horizontal guide, and phase-field operations independent of a fault. Autonomous direction selection remains outside the supported models. Revision `9299265e07d9fa5aa887342dbc34794657e27db2` retains the historical growing-seed and granite inputs, their run scripts and the solver that can read their checkpoints.

## Grow a finite seed on a supplied guide

The ordinary Simulator can advance both ends of a finite AT1 seed during
loading and at fixed wall displacement. Build the supplied example plugin
and run the Release ramp or ramp-and-hold input.
The plugin supplies the initial obstacle, a line, ages, strike integration
breaks, zero body force and all physical targets. ASPECT handles proposals, event
repeats and publication. The two equilibria and each virgin-row search
run inside the coupled Newton path. Keep the mesh stationary, square and
uniform with Q2/Q1 plane strain, Bernstein DG2 phase and signed rate and
state under constant compression. Select `stationary elastic cuts` and
`Fix cohesive phase = false` with this provider. The finite-seed deck
documents wall scaling, the clock, checkpoints and units.

StationaryBand::Seed evaluates the applied shear and its interval slope.
The Simulator checks the prescribed midpoint wall velocity against the
lift. An interval ending at the ramp corner moves the walls. The next
interval has zero prescribed motion. The hold must be declared before
preparation. A ramp-only restart retains its original schedule.
StationaryGrowth owns both accepted equilibria, the section histories,
DG coefficients, target cursor, work and pending permissions.
The solution displays midpoint velocity and pressure, endpoint phase and
mean endpoint stresses. The finite box uses physical ordered arrays on
each rank and distributed cell assembly. On the conforming stationary mesh,
a failed prescribed correction can be retried by differencing nearly
identical phase columns or retaining the direct update in the precision
of the state. Both recoveries retain the original residual limit.

The 8 µs ramp passes the independent comparison. The extended study
tests 36 × 24 and 48 × 32 meshes through 44 µs and a separate time
refinement. Both ends pass 2.50ℓ after the walls stop. The primary
calculation fails a 1 Pa comparison of endpoint resistance and spring
traction on seven common clocks. Small capacities amplify sensitivity
to the release time. Use the full direct results for the passage
decision, with the resolution and comparison limits in the review.
The distributed Krylov checks cover short entry windows. Changing
geometry and moving sections remain open.

```text
benchmarks/growing_fault/finite_seed/README.md
benchmarks/growing_fault/finite_seed/seed.prm
benchmarks/growing_fault/finite_seed/hold.prm
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/simulator/solver/stationary_growth.cc
refactoring/phase-field-fault/results/aspect-first-growth/README.md
refactoring/phase-field-fault/results/aspect-first-growth/EQUATIONS.md
refactoring/phase-field-fault/results/aspect-sustained-growth/README.md
refactoring/phase-field-fault/results/aspect-sustained-growth/VERIFICATION.md
```

### Test a first activation on a prescribed bend

The later studies qualify short experiments separately from the
original straight hold above. Stage 20B.3 tests a solved interior low
and time resolution. Stage 20C.1 constructs stationary normal sections.
Stage 20C.2 combines them in a private Release executable with the
ordinary Simulator and the same signed return. Installed growth still
requires the horizontal provider. Use the private build and fresh disk
instructions below to reproduce the bend. The extra record sets the
slope and quadrature orders only in that executable.

Read the public stationary pair above, then the private geometry and
the five-source patch. For curved sections the set of rays through a
cell controls permission. An independent clock begins only on positive
outgoing capacity. The first event passes matched equilibrium, history,
work and cold replay checks. Stage 20C.3 resolves the independent grazing
coordinates by using the actual binary edges and both face distances.
The nominal 15.625 ns ceiling still changes membership. Refined free
partitions agree on the first 196 labels. The endpoint force can
alternate when a coefficient stops growing, and its uncertainty can
reverse small phase reactions. Keep the prescribed bend limited to the
bounded experiments. Stage 20C.4 tests coupled TR-BDF2 on the
independent Cartesian FE equations. It retains the first 196 keys
and resolves the two changes of movement separately. Both ordinary
and locally split trajectories fail the required half-margin test.
On two still-held rows, exchanging the new forces from two solved
histories reverses the normalized sign despite less than 0.009 Pa
force discrepancy. Both actual states pass their own inequalities.
The stage stops before a private ASPECT port. No curved production
restart, direction selection or time-integrator change is approved.

Stage 20C.5 retains that boundary. Two fine, shifted comparisons on
the independent plane resolve about 16 ps of simultaneous growth
at both tips. The common input for the free test is conditional.
The last incoming rate difference is 2.23e−5 m/s against 1e−8 m/s.
Depth-four retries still miss the magnitude or the movement status
at cessation. The fully coupled and force-only rules can disagree
even when the next equilibria agree. Neither rule has been changed
in ASPECT.

Stage 20C.11 tests nonlinear recovery and spatial refinement
on the same prescribed bends. The only new solver operation
is a private FE initial guess. The 20C.10 `hold_fe.solve` calls
`Continuation.advance`, which submits a pair to `Coupled.trial`.
After a cycle `ObservedNewton` can supply a bracketed and
damped displacement, pressure and phase guess. A fresh solve
retains the old obstacle, material origins, times and signs.
`Observations.accept` checks the resulting pair and ledger.
The private ASPECT binary uses its own native pair through
`CohesiveFaultSystem::solve_stationary_growth`, `Growth::TR::run`,
`probe` and `locate`. It contains no new recovery logic.

The growth evidence uses connected phase, travel, signed slip
and work measured with physical arclength weights. Permission
grants depend on the cells touched by the section normals.
Counting newly permitted sections is insufficient to infer a
sliding event. Local clock accuracy, retry policy and a choice
of path remain open. No production setting changes.

~~~text
refactoring/phase-field-fault/results/aspect-curved-recovery/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-recovery/RUN.md
refactoring/phase-field-fault/results/aspect-curved-recovery/cycling.py
refactoring/phase-field-fault/results/aspect-curved-recovery/recheck.py
refactoring/phase-field-fault/results/aspect-curved-recovery/measure_paths.py
refactoring/phase-field-fault/results/aspect-curved-recovery/projection.py
refactoring/phase-field-fault/results/aspect-curved-recovery/readback.py
~~~

Stage 20C.10 closes the ramp at 8 µs and holds the same wall
displacement. The private ASPECT replay consumes the 7.40 µs
native checkpoint. Its coupled pair uses the seed's interval
velocity for all three wall powers, including the incoming value
at the corner. The independent FE solver restores its own pair,
grant and work on each time grid. The mesh study rebuilds the
seed and all sections from rest. These are local verification
experiments with the stationary prescribed guide. Production
settings and the earlier adverse timing tests remain unchanged.

Read the private wall work patch and the independent balance
first. The measurement code distinguishes fresh motion on
already active and newly born sections and restricts the DG
phase to the guide. Keep the entrance test separate from the
accuracy of instantaneous rate and traction.

~~~text
refactoring/phase-field-fault/results/aspect-curved-hold/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-hold/RUN.md
refactoring/phase-field-fault/results/aspect-curved-hold/wall.patch
refactoring/phase-field-fault/results/aspect-curved-hold/work_balance.py
refactoring/phase-field-fault/results/aspect-curved-hold/measures.py
refactoring/phase-field-fault/results/aspect-curved-hold/front.py
~~~

Stage 20C.9 continues the same private calculation from each
solver's own committed state at 5.75 µs. The earlier native run
imported the corrected FE state at 5.71875 µs and advanced its
own physical fields from that point. The unchanged guide has
its seed edges at |s| = 83.3333 mm and bend entrances at 93.75 mm.
A station belongs to the live support when its capacity is positive.
Measure sliding separately by integrating signed rate and absolute
rate from that time or the station's later origin. Neither a positive
capacity nor a count of sections measures the distance traveled.
Use the actual sampled arclength and the sum of ds separately.
The verified observations show entry into both bends on the fixed
mesh. Pointwise time accuracy still fails. The earlier startup
failure and production capabilities are unchanged.

The independent continuation reuses the coupled solve and the
uncondensed audits. The private ASPECT replay reads one native
checkpoint and a series of times. Its small instrumentation patch
retains distinct records for every grant and the opening work.
The comparison checks every material origin, both signs of each
bracket, all held and moving rows, per-area work and both wall and
material ledgers. The figure and reproduction commands are in the
review package.

~~~text
refactoring/phase-field-fault/results/aspect-curved-spread/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-spread/RUN.md
refactoring/phase-field-fault/results/aspect-curved-spread/advance.py
refactoring/phase-field-fault/results/aspect-curved-spread/records.patch
refactoring/phase-field-fault/results/aspect-curved-spread/native_audit.py
~~~

Stage 20C.8 compares the independent calculation with a private
one-rank ASPECT build on the 36 × 24 rising guide. The ordinary
stationary growth call supplies the FE system. The private replay
owns a separate committed pair and disposable trial pairs. It uses
the same native equilibrium and direct correction at both TR-BDF2
stages. The implicit-age section equation is in trbdf2.h and the
permission, retry and publication path in replay.h. This hook
exists only in the experiment patch.

The loaded implementation checks pass through first activation at
5.75 µs on nominal 32 and 64. The relaxed seed fails a strict
relative reaction test at zero load, within the absolute physical
KKT tolerance. Retain the failed temporal qualification of loading.
Neither the integrator nor the scheduling and restart mechanisms of
the installed solver changed.

~~~text
refactoring/phase-field-fault/results/aspect-curved-replay/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-replay/RUN.md
refactoring/phase-field-fault/results/aspect-curved-replay/trbdf2.h
refactoring/phase-field-fault/results/aspect-curved-replay/replay.h
refactoring/phase-field-fault/results/aspect-curved-replay/replay.patch
~~~

Stage 20C.7 tests step doubling in the independent FE experiment.
Loading still fails the proposed rate target. Testing every step
reduced the worst discrepancy from 90.82 to 1.656 allowances against
the finest aligned window. Screening on motion changes missed large
errors on steps with unchanged motion flags. Replays on identical
short grids reproduced the effect of inherited switch timing.
The conditional continuation to 5.75 µs confirmed first activation
with overlapping growth at both tips. The two published stage tests
still fail. Keep the existing production methods and tolerances.

~~~text
refactoring/phase-field-fault/results/aspect-curved-loading/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-loading/METHOD.md
refactoring/phase-field-fault/results/aspect-curved-loading/RUN.md
~~~

Stage 20C.6 confirms first activation on two independently loaded
36 × 24 FE planes through 5.75 µs. The finest local timing check
gives 16.27–16.37 ps of simultaneous growth on the refined free
inputs. A common four-piece rollback with a bounded warning recovers
growth on matched spans and passes subsequent reaction checks.
One shifted stop bracket widens from 32 to 64 before narrowing
again at 128 and 256. The published stage comparisons still
fail on the main set. The refined inputs
agree at handoff within 3.46e−9 m/s while differing by 7.00e−6 m/s
inside the ramp. The alternative rate scales and interval test
remain research diagnostics. Keep a private ASPECT comparison on
hold. The native ASPECT solvers and their supported inputs are
unchanged.

~~~text
refactoring/phase-field-fault/results/aspect-local-time-control/README.md
refactoring/phase-field-fault/results/aspect-curved-quadrature/GUIDE.md
refactoring/phase-field-fault/results/aspect-curved-entry/entry.h
refactoring/phase-field-fault/results/aspect-curved-entry/geometry.cc
refactoring/phase-field-fault/results/aspect-curved-entry/entry.patch
refactoring/phase-field-fault/results/aspect-curved-entry/README.md
refactoring/phase-field-fault/results/aspect-curved-entry/RUN.md
refactoring/phase-field-fault/results/aspect-curved-activation/README.md
refactoring/phase-field-fault/results/aspect-curved-activation/RUN.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/README.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/RUN.md
refactoring/phase-field-fault/results/aspect-curved-timing/README.md
refactoring/phase-field-fault/results/aspect-curved-timing/RUN.md
refactoring/phase-field-fault/results/aspect-curved-overnight/README.md
refactoring/phase-field-fault/results/aspect-curved-overnight/METHOD.md
refactoring/phase-field-fault/results/aspect-curved-overnight/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-overnight/ACTIVATION.md
refactoring/phase-field-fault/results/aspect-curved-overnight/RUN.md
~~~

## Run the frozen stationary elastic cuts

For a fixed, straight, interior cohesive band, follow the normal example. It builds one benchmark library against an ordinary Release executable. The same input can exercise either linear backend. The first limitation is temporal resolution. The coarse slip budget deliberately triggers a veto during the hold.

```text
benchmarks/growing_fault/stationary_cuts/README.md
benchmarks/growing_fault/stationary_cuts/stationary.prm
refactoring/phase-field-fault/results/stationary-cut-integration/README.md
refactoring/phase-field-fault/results/stationary-cut-weakening/README.md
refactoring/phase-field-fault/results/stationary-cut-weakening/CONTRACT.md
```

Select `Cohesive integration = stationary elastic cuts` in `Material model / Phase field fault`. Keep `Fix cohesive phase = true`, choose `signed curve rate and state` with constant positive compression, and omit viscosity. The selection requires binary128 section arithmetic. CMake probes the compiler and libquadmath and supports an explicit `-DASPECT_WITH_QUADMATH=OFF` for builds without this capability. The stationary path requires the fixed Cartesian product grid, 2D plane strain, Q2/Q1 with homogeneous velocity walls, zero gravity and a fixed pressure datum. It rejects adaptation, movement, finite relaxation and damage production. Use the prescribed phase strictly inside (0,1) in the band. Each fitted cut carries an age initialized by physical position. Use the provider's `stationary_band()` for this profile, the balanced initial shear, whole-domain body force and its physical signature.

The full cells integrate the intact elasticity and loads at tensor Q8. Projected mesh events and band-edge intersections define tangential Q8 panels. Each normal is split at faces for Q4 in each piece. Mechanics evaluates the sharp band only there. For a half-step h the state uses z = h times midpoint velocity and absolute midpoint pressure divided by G. The existing cohesive Newton system eliminates one signed scalar return per cut and uses the coupled border on both backends. The material stages endpoint displacement and pressure, native shear stress, recoverable and cumulative shear, station age, slip, travel and work. The midpoint age and the full-step age both start at the same accepted age. The ordinary timestep manager sees the collocated rates. Publication follows all vetoes. No transport occurs on either half step.

ASPECT's velocity and pressure remain midpoint quantities. The endpoint DG stress and prescribed DG Bernstein phase coefficients are cell averages for inspection. Frozen bounds coincide. The opt-in `phase field fault history` postprocessor writes native oriented shear stress and strain at fitted points and a separate cut table. The versioned stationary archive preserves the wide material values and rebinds them by physical layout and cell identity when MPI ownership changes. Reuse the same binary format, geometry, law and loading. The example's first snapshot contains the accepted state at 8D, while the ASPECT clock already identifies the next proposal.

For stationary cuts, start independent runs with `Evolution effect = 0.010` and `Direct effect` equal to 0.0137 (strengthening), 0.010 (neutral) or 0.009 (weakening). The last two require

    c σ b < (1 − F) Dc,    c = Fw/G.

Here σ is the prescribed positive compression (Pa), b is the evolution effect, Dc is slip distance (m), F is the uniform inelastic shear fraction, w is the **full** sharp width (m) and G is shear modulus (Pa). The stationary history checks the bound after building the interior band. It ensures uniqueness even on trials beyond the accepted travel limit. The local return still checks the actual denominator h+cρ with ρ the derivative including aging. The earlier strengthening route retains its own admission rules. The three cases are verified on the 30° square. Mesh convergence of the transient remains open, particularly at the long edges.

The default `transported nodal` integration retains both half-step transports even when damage production is frozen. Transported signed rate and state still requires a>b. The following 45° example uses that existing path. Mature R0 remains storage-free.

## Extrude a solved section on a fixed Cartesian box

Stage 15E verifies an invariant AT1 profile in a linked test. Stage 15F supplies it to the ordinary stationary assembly through the verification material `extruded section`. The existing sharp benchmark still selects the interior band above. Only a stationary provider returning an immutable `StationaryBand::section` may span both side walls. The two endpoints must run left to right through the horizontal center of the box. There are eight stations in each x column, with ordered Q4 points in every normal cell including intact flanks. Adjacent columns may slide differently.

Keep the normal rule, previous and current Bernstein DGQ2 coefficients, stress and shear histories in SectionNumber. StationarySection::initialize checks virgin Q2 compatibility, zero-resistance slip and momentum, the integrated weakening bound and the original unfrozen phase rows. Only then may the caller retain the section as a fixed reference. Displacements start relative to that reference. Slip and travel retain the values accumulated during elastic loading. For neutral or weakening friction on this aligned grid the bound is `(σ b / Dc) ∑ dr H/G < 1` on every station, with `H = F/(1−F)`. The Q8×4 shear square agrees with the intact Q8×8 measure on these affine Q2 cells.

StationaryReference supplies the native fraction, reference stress and recoverable shear for the stationary response. StationaryMoments integrates the signed return data. StationaryState stores the accepted fields, samples and stations. Its archive checks the physical reference on repartition. An intact sample carries stress and phase drive with zero slip and spring energy. The stationary sharp archive retains its existing format. Cell means serve inspection only.

The reference load now uses each sample's stress in the original free tests. Its work enters relative bulk storage. Output carries the Bernstein phase coefficients and diagnostic mean stress. Keep the same section, including the previous obstacle and sampling rule, on restart. The verification plugin alone reads the ordered fixture. The strip remains frozen even where the unfrozen phase test would release. Its endpoint-speed warning is an offline diagnostic. ASPECT continues to use the accepted midpoint rate for the travel check. See the verification replay for the precise geometry, time range and mesh sensitivity.

```text
include/aspect/material_model/phase_field_fault/stationary_section.h
source/material_model/phase_field_fault/stationary_section.cc
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/simulator/solver/stationary_cut_assembly.cc
refactoring/phase-field-fault/results/matched-stationary-transfer/README.md
refactoring/phase-field-fault/results/overnight-matched-sliding/README.md
refactoring/phase-field-fault/results/overnight-matched-sliding/strip.prm
refactoring/phase-field-fault/results/overnight-matched-sliding/verify.sh
```

The Stage 16A verification library attaches to the frozen run before acceptance. It uses the same section, native points, assembled bulk and DG operators, signed return and prescribed-row solver. Only its private states solve the irreversible phase obstacle and re-equilibrate the endpoint. The stationary production route still requires frozen phase.

```text
refactoring/phase-field-fault/results/first-coupled-damage-increment/CONTRACT.md
refactoring/phase-field-fault/results/first-coupled-damage-increment/first_damage.cc
refactoring/phase-field-fault/results/first-coupled-damage-increment/README.md
```

Stage 16B continues that private calculation through the first 10 nm of added travel. The shared strip defines the physical stages and the Newton checks. The finite-slip driver stores native checkpoints and restores each control from the same evolving endpoint. A separate mixed calculation in SI units retains explicit station reactions. Its event times can be replayed in ASPECT without importing any of its fields.

```text
refactoring/phase-field-fault/results/first-coupled-damage-increment/strip.h
refactoring/phase-field-fault/results/first-finite-slip-damage/finite_slip.cc
refactoring/phase-field-fault/results/first-finite-slip-damage/mixed_path.py
refactoring/phase-field-fault/results/first-finite-slip-damage/README.md
```

Stages 16C and 16D extend the same private strip. The resolved schedule takes the accepted 3.75D state through one characteristic slip distance. Only the final shortened pair supplies the native endpoint for a new fork. The fixed-force test restores this endpoint twice, evolves or freezes its phase and keeps both station histories active. The independent reference evaluates the DG jumps before applying the penalty. The strip clocks and fixed-force experiment remain private. The finite-seed example above uses successive obstacles on a full two-dimensional grid.

```text
refactoring/phase-field-fault/results/first-state-distance/CONTRACT.md
refactoring/phase-field-fault/results/first-state-distance/README.md
refactoring/phase-field-fault/results/first-state-distance/VERIFICATION.md
refactoring/phase-field-fault/results/fixed-load-damage-feedback/README.md
```

The paired 16D hold remains a regression for the straight strip. Its standalone check reads the archived tables or a new comparison directory. Stage 17A studies an annulus separately. A family of cuts needs a physical length per label and a specified slip measure with its work-conjugate return. On a straight strip all three tested measures coincide. The annulus study leaves the production geometry and law unchanged.

```text
refactoring/phase-field-fault/results/fixed-load-damage-feedback/regression.py
refactoring/phase-field-fault/results/curved-section-measures/README.md
refactoring/phase-field-fault/results/curved-section-measures/DERIVATION.md
```

Stage 17B keeps the same material points and physical line measure while varying the annular compliance. The section history can remain identical under two profiles with opposite local rates on part of the band. The centroid is a diagnostic. For these standalone paths the displacement solve rebuilds the midpoint and endpoint responses and tracks the mechanical exchange from the imposed compliance change.

```text
refactoring/phase-field-fault/results/asymmetric-section-softening/README.md
refactoring/phase-field-fault/results/asymmetric-section-softening/DERIVATION.md
refactoring/phase-field-fault/results/asymmetric-section-softening/displacement.py
```

The 17C and 17D standalone studies distinguish an instantaneous geometric shear measurement from a material history. A face measurement generally includes a tangential derivative of normal velocity. A current cut can exchange rock with neighbouring cuts even if the support is fixed. Its change in recoverable shear includes this flux. The straight stationary history assumes fixed membership. The manufactured transport tests leave the production state and algorithms unchanged.

```text
refactoring/phase-field-fault/results/curved-section-kinematics/README.md
refactoring/phase-field-fault/results/material-section-transport/README.md
refactoring/phase-field-fault/results/material-section-transport/VERIFICATION.md
```

## Read the stationary 45° finite-slip case

The benchmark material implements `PrescribedCohesiveCurve`. Its input selects `midpoint fault phase`, `Fix cohesive phase = true` and either a linear impedance or the signed curve rate-and-state law. The setup check requires the top-level material to supply the geometry before allocating native history. The stock fault material has no such geometry. To change slip sense in the signed verification, pass `--sense -1` to the runner. It reverses the imposed load and initial conjugate consistently.

A fresh curve starts at ASPECT's physical start time in seconds. A restart binds the provider and station identities at the saved accepted time. Keep the same ordered vertex indices throughout motion. At each requested time the vertices must lie strictly inside the box and advance along one straight line. The line may change orientation. The history carries Cartesian strain and projects the arriving increment onto the receiving plane. A model that rotates stored shear with a moving frame would require an additional constitutive rule. Signed resistance requires prescribed constant compression. A pressure-independent linear impedance does not sample compression.

```sh
p="$prefix/benchmarks/growing_fault/nodal_friction"
python3 "$p/run.py" "$prefix/bin/aspect-release" "$p/libnodal_pilot.release.so" "$run/plus" --mode signed-rsf --cells 64 --speed 0
python3 "$p/check_finite_slip.py" "$run/plus" 0 "$run/check" --rsf
```

1. The Simulator selects coupled mechanics after the incoming transport leg. For half-duration $h=\Delta t/2$, native Maxwell stress and recoverable cohesive strain enter the stage from the same accepted parcel as damage. The curve provider supplies the ordered material vertices at midpoint.
2. In [CohesiveFaultSystem::assemble](../../source/simulator/solver/phase_field_fault_assembly.cc#L450), `gather_bulk_contributions` projects each owned quadrature point once. It accumulates free shear moments $b$ and mobility $K$ with physical area weights, then sums them across ranks. `solve_curve_balance` solves $MV+Kf=b$ (m²/s) and $Mf=Q(V)$ (Pa m) with the consistent Q1 line mass $M$. `assemble_bulk_response` returns traction through the saved feet and assembles the requested rows. `finish_residual` completes reductions and norms. Only recovery calls `finish_endpoint_recovery` to check the provisional endpoint.
3. The [Newton unknowns](../../include/aspect/simulator/solver/phase_field_fault_assembly.h) are $h$ times midpoint velocity (m), midpoint pressure divided by $G$, and midpoint Bernstein damage coefficients. Frozen production fixes both phase bounds to incoming transported damage. Mechanics still evolves slip, stress and cohesive strain. The return check verifies the physical mechanical and projected phase residuals and compares recovered native slip moments to the nodal moment solution. Native friction work equals $2h f^T M V$ in J/m.
4. The material stages the outgoing histories and advances the law once on acceptance. It reconstructs native histories on Cartesian quadrature and fits a phase-weighted affine field on each parent cell during ordinary refinement. A repeat starts from the accepted state. The v1 curve checkpoint binds vertex identity, station ages, native tensors and time. A separate accepted-balance record restores work when available. The check rejects retired partition-based fault archives on both supported routes.

The distributed correction solves the condensed, lifted system with flexible GMRES. Its block Schur preconditioner uses ASPECT’s inexact BiCGStab velocity solve with a local ILU preconditioner and a 5% inner relative residual target. The full free-row residual is recomputed after Arnoldi and again after restoring the prescribed increments, with an acceptance tolerance of $8\times10^{-13}$ in scaled stage units.

### Working equations for fixed-frame sections

These are the [matched mechanical checks](results/equation-contracts/MECHANICS.md). Take a straight section, uniform material, zero lift and a positive duration. At $t_n+h$ use the incoming parcel values (subscript $n$) throughout the solve. Let $P=\mathrm{sym}(s\otimes n)$ with unit tangent and normal, $P:P=1/2$, $h=\Delta t/2$ (s), $B=(1+hG/\eta)^{-1}$ and $\kappa=GBh$ (Pa s). The material Maxwell update with shear modulus $G$ (Pa) and viscosity $\eta$ (Pa s) is

$$
\tau^*=B\tau_n+2\kappa\,\mathrm{dev}_3 D(u_m),\quad T=\tau^*:P,\quad
\tau_m=\tau^*-2\kappa qP,\quad t=\tau_m:P,\quad \tau_{end}=2\tau_m-\tau_n .
$$

Here $q$ is engineering shear rate (1/s). Include $zz$ in stress contractions. With physical pressure $p_m$ (Pa), the momentum row is $\int (\tau_m:D(v)-p_m\nabla\cdot v)\,dA$ minus applied work, with continuity $-\int r\nabla\cdot u_m\,dA$. For a fixed parent use $\delta\tau_m=2\kappa(\mathrm{dev}_3D(\delta u)-P\delta q)$. The cohesive assembly uses $hu_m,p_m/G$ and divides momentum by $G$. Mature Stokes moves the known stress offset to the load. Keep physical signs when undoing scaling and forming corrections.

**L, finite stiffness.** Freeze damage production and carry phase with the rock. At native points [CohesiveMaxwell](../../source/material_model/rheology/cohesive_maxwell.cc) uses $H=1/g(\phi)-1$, $F=H/(1+H)$ and dimensionless Cartesian strain $A$, with $a=2A:P$. For $0<H<\infty$,

$$
q=F(T-f)/\kappa-(1-F)a_n/h,\quad a_m=B(a_n+hq),\quad
t-f=G a_m/H,\quad A_{end}=2A_m-A_n .
$$

Keep the compensated evaluation near balance. Intact material requires zero $A$ and has zero slip and storage. Stored energy density is $G A:A/H$ (J/m³), equal to $Ga^2/(2H)$ for $A=aP$. Bulk and spring losses per second per volume are $\tau_m:\tau_m/(2\eta)$ and $2G^2 A_m:A_m/(\eta H)$. A single section slip loses information about stored energy.

With Q1 column $N$ at the same foot, [NodalCohesiveTransfer](../../include/aspect/reconstructed_fault/nodal_cohesive_transfer.h) uses line mass $M=\int NN^T ds$ (m), $MV=\int Nq\,dA$ and $f=N^T f_{\rm nodes}$ (Pa). Thus the rate row is $MV-b+K f_{\rm nodes}=0$ (m²/s), where $b$ uses $q$ at zero resistance and $K=\int NN^T F/\kappa\,dA$. The resistance row is $M f_{\rm nodes}-Q(V)=0$ (Pa m), with $Q,Q'$ [evaluated at stations](#follow-a-trial-through-acceptance). At fixed phase use $\delta q=F(\delta T-\delta f)/\kappa$ and $M\delta f_{\rm nodes}=Q'\delta V$. The assembly eliminates this response. Neither a pointwise transverse identity nor uniform $t$ follows. Counter-slip is allowed.

**R0, prescribed mature trace.** Initialize without a spring, spring loss or $A$. Use finite normalized $\chi$ (1/m), $q=\chi N^TV$ and $\delta q=\chi N^T\delta V$. Use the [actual force row, lift and constraints](#read-a-mature-section-row) and [trace geometry](#prescribe-a-curved-mature-fault-and-its-slip-sense). At each foot evaluate resistance with positive speed (m/s), midpoint **vertex** ages and positive compression. Resolved compression is background plus $p_m-n\cdot\tau^*n$ with the selected filter where applicable, or use the prescribed stage datum. Keep the corresponding pressure, stress and age derivatives. The load subtracts the slip stress at speed relative to the lift. Physical friction uses the full speed.

For $f=\beta N^TV$ with $\beta$ in Pa s/m the friction power $\int f q\,dA$ is $\beta V^TMV$ for L. R0 uses $\int NN^T\chi\,dA$ in place of $M$ unless the discrete masses agree. This is W per metre out of plane. Total slip power uses $t$ in place of $f$. See [recovery and publication](#follow-the-stress-from-convergence-to-acceptance) for the second leg, veto and restart.

**Limits.** Uniform resolved shear is a special solution. Finite R is a [research comparison](results/stationary-sections/PROPOSED_THEORY.md). There is no conversion from loaded L to R0. The moving sharp case fails verification. New or lost support, unknown inflow, rock crossing fixed spatial damage and rotation of stored shear remain open.

### Follow a trial through acceptance

Start at [Simulator::solve_coupled_fault_newton](../../source/simulator/solver_schemes.cc#L861). For a supplied curve follow [advance_step](../../source/simulator/solver/growing_fault_step.cc#L475) into [solve_cohesive_mechanics](../../source/simulator/solver/growing_fault_step.cc#L251). Read its [callbacks](../../include/aspect/simulator/solver/fault_newton.h#L41) alongside the [shared Newton loop](../../source/simulator/solver/fault_newton.cc#L66).

1. The cohesive system initializes the midpoint fields and restores continuity. `evaluate_initial` assembles the signed equations once at the starting fields. It requests a Jacobian if corrections are allowed. `finish_residual` supplies the free scaled velocity and pressure row norm and the maximum absolute projected phase gradient. `ConvergenceTest` pairs them with the nonlinear tolerance and $10^{-7}$ respectively.
2. `compute_direction` classifies rows and requests one prescribed-row solve. `line_search` asks `evaluate_trial` to try the full correction. If that fails, the half step starts from the same retained fields and transported parent. The cohesive search requires convergence or strict sufficient decrease and allows twelve halvings.
3. `save_best_trial` preserves qualifying fields before another direction can overwrite them. Only evolving phase can use a predicted first direction or a positive phase alternative. The latter may follow a failed direction or a nonconverged fraction below one half when eligible. The supplied curve fixes phase. `install_next_iterate` updates the Newton fields. The shared loop retains the two errors of that selected trial by value. It reports and checks them even on the last permitted correction. A residual-only trial needs a new linearization only if another correction follows. The returned count measures installed corrections.
4. `assemble(fields, Mode::endpoint_recovery)` recovers history and work over the full interval. Both errors and [recovered slip moments](../../source/simulator/solver/growing_fault_step.cc#L225) are checked before provisional handoff. Recovery stays inside the same-duration retry scope for a failed working-set hint. The [matched replay and callback tests](results/fault-solver-readability/README.md) distinguish installation from timestep acceptance.

- **Mature Newton.** [solve_mature_fault_newton](../../source/simulator/solver/mature_fault_newton.cc#L62) pairs the constrained bulk Stokes norm and normalized free section force error with separate targets. The mature `SectionBalance` holds the signed force equation and tangent. The cohesive `Balance` records errors, energies and work. Mature Newton uses one direction, up to twenty-four halvings and allows equality at the threshold. It retains the trial residuals with their Stokes load. If the search fails, it restores the previous fields, rates and load.
- **Mature Picard.** ASPECT calls `FaultStokesCoupling::prepare_iteration` and `check_convergence` separately. Both mature routes use positive vertex speeds and `at_midpoint`, then return the slip contribution to Stokes.

- **Trial traction.** `CohesiveCurveHistory::initialize_native_history` calls `FaultResistance::initialize` before restoring state. For nonlinear laws `NodalCohesiveTransfer::integrate_resistance` takes the ordered `curve_stations` and forms $Q=\int N R(N^T V)\,ds$ and $Q'=\int N R' N^T\,ds$ once on each rank. The current segment length supplies the measure. `CurveRateState::at_signed_rate` uses accepted station age and differentiates through half a step of aging. A constant `linear_impedance` gives $f=\eta V$ directly.
- **Timestep prediction.** `PhaseFieldFault::timestep_rates` calls `FaultResistance::curve_material_rates` for the accepted and completed vertex fields. `FaultRSF::execute` can predict the endpoint age and `determine_reaction` can request a repeat. Installing a Newton guess leaves history unchanged.

### Follow the stress from convergence to acceptance

At the first owned stress composition, [Simulator::assemble_and_solve_composition](../../source/simulator/solver_schemes.cc#L286) calls [PhaseFieldFault::prepare_stress_history_for_attempt](../../source/material_model/phase_field_fault.cc#L112) once for all three components. For $h=\Delta t/2$, the first leg uses the accepted velocity from $t_n$ to $t_n+h$. The midpoint parent stays fixed through trial evaluations. Both routes carry Cartesian deviatoric stress in Pa, ordered xx, yy, xy in unconstrained nodal DGQ2. In plane strain $\tau_{zz}=-(\tau_{xx}+\tau_{yy})$.

- **Mature Newton and Picard** converge in [solve_mature_fault_newton](../../source/simulator/solver/mature_fault_newton.cc#L62) and [check_convergence](../../source/simulator/solver/fault_stokes_coupling.cc#L105), respectively. [FaultStokesCoupling::recover_endpoint](../../source/simulator/solver/fault_stokes_coupling.cc#L771) measures midpoint tractions first. In the midpoint frame $\tau_{end}=2\tau_m-T$ uses the transported, half-rotated parent $T$ of that same material point. A boundary-spanning trace projects the full response with Q8 or the local cut rule. An interior trace reuses the converged DG stage and parent coefficients. The remaining rotation uses the old velocity gradient minus the slip gradient at parent rates relative to the reference speed. The recovery signal sees **rotated, untransported** coefficients. [PhaseFieldFault::stage_transported_endpoint](../../source/material_model/phase_field_fault.cc#L172) advects them over the second half-step, then pairs the retained interior phase with the endpoint trace and stages Maxwell memory.
- **Signed cohesive Newton** starts from [transport_accepted_to_midpoint](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L1078). [solve_cohesive_mechanics](../../source/simulator/solver/growing_fault_step.cc#L419) recovers the native Cartesian Maxwell endpoint at midpoint locations and gives the curve provider a pending sample before transport changes those fields. [advance_step](../../source/simulator/solver/growing_fault_step.cc#L534) hands the trial history and diagnostics to the material. [transport_trial_to_endpoint](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L1101) projects stress relative to the first native sample, with a Q3 mass rule even at native order two. It advects stress and mobile strain together and reconstructs native history with the unresolved strain contribution. The bounded phase travels with frozen production. Projection and transport contribute separately to the energy change in J/m.
- **Both routes** use [Transport::advect_stress](../../source/simulator/solver/dg_transport.cc#L547) with the accepted velocity for both legs. [write_fault_stress_fields](../../include/aspect/material_model/phase_field_fault/stress_fields.h#L17) completes the private endpoint blocks collectively. Only after the [Simulator repeat decision](../../source/simulator/core.cc#L2513) does the [material acceptance callback](../../source/material_model/phase_field_fault.cc#L219) copy stress and phase into the solution and invoke [accept_step](../../source/simulator/solver/fault_stokes_coupling.cc#L866) or [accept_endpoint](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L96). Mature ages belong to vertices, signed ages to material stations. Initialization retains the initial fields with zero elapsed time. A repeat rebuilds from accepted history.

**Two phase times on a mature interior trace.** For transported phase the material prepares $T(t_n,h,\phi_n)$ for the profile and [parent rotation](../../source/simulator/solver/fault_stokes_coupling.cc#L169). Independently the ordinary composition sweep computes $T(t_n,2h,\phi_n)$ from the same accepted field and velocity. After all composition signals, the [handoff](../../source/simulator/solver_schemes.cc#L466) exchanges their ghosted phase blocks. The working solution and its subsequent linearization expose the midpoint to Picard assembly, returned-field checks and recovery. The material's private `attempt_fields` retains the full step for the endpoint profile and acceptance. Only the moving trace takes two half steps. A fixed interior trace permits static or transported phase. A retry rebuilds from the accepted fields and labels.

**Cohesive strain on either transport leg.** The incoming source is accepted history. The outgoing source is the recovered trial at midpoint locations. Each call to [project_mobile_strain](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L907) starts a fresh leg. For $F=C/(1+C)>0$, it projects $Z=A/F$ onto DGQ2 and stores $r=Z-P_h Z$ at the native points. Intact rock requires $A=0$. [Advection](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L1028) returns full Cartesian stress and replaces the mobile field in place with $\Delta(P_h Z)$. The [receiver loop](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L952) reduces the source and inlet bounds over MPI and looks up the departure with the accepted velocity. At [one receiver](../../source/material_model/phase_field_fault/cohesive_curve_history.cc#L856), only $\Delta(P_h Z)+r_{departure}-r_{local}$ is projected onto the receiving shear plane. The material rescales the native strain for the arriving fraction, adds the projected contribution and limits $a/C$ where finite. The positive and negative shear inventories come from the donor. Exterior donors supply zero inventory and remainder. The DG flux supplies the prescribed inlet strain. [Independent checks and limitations](results/phase-handoff-and-history/README.md)

With section recording enabled, the mature solver samples the converged midpoint before endpoint recovery. A successful compression record and its contact messages stay private until the material accepts the corresponding rates. The timestamp identifies the endpoint, so the physical sample time is the timestamp minus half the recorded duration. Step zero measures inside acceptance. Rejected contact is reported immediately. Retrying clears the pending observation and preserves the last accepted record.

Read the shared iteration and its callers first, then follow the stage, resistance and history operations.

```text
source/simulator/solver_schemes.cc
include/aspect/simulator/solver/fault_newton.h
source/simulator/solver/fault_newton.cc
source/simulator/solver/growing_fault_step.cc
source/simulator/solver/mature_fault_newton.cc
include/aspect/simulator/solver/phase_field_fault_assembly.h
source/simulator/solver/phase_field_fault_assembly.cc
include/aspect/material_model/rheology/fault_resistance.h
source/material_model/rheology/fault_resistance.cc
source/material_model/phase_field_fault.cc
source/time_stepping/fault_rsf.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/rheology/rate_and_state_friction.cc
include/aspect/reconstructed_fault/material_fault_trace.h
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
source/simulator/solver/fault_stage_linear_solver.cc
```

The independently frozen [signed-RSF gates](results/signed-rsf-45/GATES.md) and [moving stress analysis](results/signed-rsf-45/README.md) apply. Translating sharp profiles still exceed the stress tolerance.

### Signed resistance and material identity

For the signed pilot, `Initial curve vertex ages` are in seconds, `Radiation damping` is in Pa s/m and `Prescribed fault compression` is positive in Pa. Each of the three Q1 elements carries 32 material stations. The element and its reference coordinate identify a station through translation and refinement. The law uses the Q1-interpolated signed speed and the exact half-step age, and differentiates both the traction and its age dependence. Acceptance updates the full-step age once. A dashpot instead supplies its constant impedance. The mature material advances each vertex age to the same physical half-step using its own trial rate. The stock law interpolates these ages in seconds and BP3 interpolates their logarithms. Picard and coupled Newton use the resulting pointwise traction. The Picard section solve removes prescribed increments, retains their signed physical reactions, and applies the 0.9 speed-floor safeguard.

### Read a mature section row

At a supported Q8 point let $D_q$ be the pre-slip driving shear including background, $v_q$ the Q1 trial speed and $v_{\rm ref,q}$ the rate already carried by the loading lift. With the stage viscosity $\kappa_q$ (Pa s) and density $\chi_q$ (1/m), mechanical shear in Pa is $\tau_q=D_q-\kappa_q\chi_q(v_q-v_{\rm ref,q})$. The resistance $T_q$ includes damping once. For $w_{iq}=JxW_q\chi_q N_i(q)$ (m in plane strain), [SectionBalance](../../source/simulator/solver/fault_section_balance.cc) forms

$$
R_i=\sum_q w_{iq}(\tau_q-T_q),\qquad
S_i=\sum_q w_{iq}\max(|D_q|,|T_q|),\qquad
K_{ij}=-\partial R_i/\partial V_j .
$$

The signed row and scale have units Pa m and the tangent has units Pa s. Both solvers check the complete reduced rows and bands before masking. Free rows use $\max_i |R_i|/S_i$. Prescribed rates can carry a signed reaction. Newton holds a vertex at the minimum speed only while its residual is nonpositive. Picard uses its separate fraction safeguard. Only resolved-pressure Newton needs the compression derivative. Picard also checks returned rates and interior projections before taking maxima.

With finite nonnegative weights a positive scale implies participation. For a zero scale the ranks sum $M_i=\sum_q w_{iq}$ from the retained points. A zero measure identifies missing support. A positive measure establishes participation only, with no guarantee of invertibility. Either zero-scale case still rejects the attempt, including on constrained rows. The diagnostic gives the vertex, $M_i$, $R_i$ and $S_i$. No absolute tolerance or force floor is applied.

The third accepted traction array contains the consistent Q1 projection of converged mechanical shear in Pa. Its mass moments equal $\sum_q w_{iq}\tau_q$. Recovery stages the observation and only final acceptance publishes it. See the [analytic, mixed-row and retry checks](results/mature-section-balance/README.md).

### Reproduce the layered mature load

In the installed layered example the material evaluates $\eta(y)=5.5+4.5\tanh(y/0.35)$ Pa s. The column supplies velocities on the sides and bottom, traction on top and incoming physical stress. Set `Postprocess / Layered background / Wall velocity contrast = 1` to halve the 2 m/s contrast at fixed mean speed. The two wall speeds become 1.5 and 2.5 m/s. At the first positive step the independent midpoint shear traction falls from 0.0303778888722 to 0.0151889444361 Pa. The projection-veto input applies a localized load after initialization. A bulk-converged solve with consistent rates must still repeat when the returned stress projection changes by more than 0.4.

### Prescribe a curved mature fault and its slip sense

The [installed curved example](../../benchmarks/fixed_fault/curved_mature/curved_mature.prm)
extends the homogeneous Maxwell/RSF box. Edit the [ordered vertex file](../../benchmarks/fixed_fault/curved_mature/vertices.txt)
to prescribe both the physical curve and the initial phase ridge, including
the two endpoints on the box. The example selects these settings:

```text
subsection Material model
  subsection Phase field fault
    set Fault geometry = boundary spanning
    set Fault vertex file = $ASPECT_SOURCE_DIR/benchmarks/fixed_fault/curved_mature/vertices.txt
    set Fit trace to phase = false
    set Mature slip sense = opposite tangent
  end
end
subsection Initial composition model
  set List of model names = fault polyline Gaussian
  subsection Fault polyline Gaussian
    set Background phase = 0.03
    set Peak phase = 0.35
    set Gaussian width = 0.15
  end
end
```

During ordinary composition initialization, this model reads the coordinates
from the same `Fault vertex file` parameter. At each physical interpolation
point it sets the named phase to 0.03 + 0.32 exp[−(d/0.15 m)²]. Here d is the
minimum distance to the finite segments, including their ends. The 0.15 m
width describes the initial Gaussian. The separate `Profile half width`
controls mechanical admission, and the fracture functional owns its length
scale. After startup ASPECT holds the DG phase field. The [installed instructions](../../benchmarks/fixed_fault/curved_mature/README.md)
show how to change one vertex in a local copy.

On each segment, let **t** point along increasing ID and let **n** be its
counterclockwise normal. The default `along tangent` gives ε = +1.
`opposite tangent` gives ε = −1. The positive-normal side slides relative to
the negative-normal side in direction ε**t**. Reversing vertex order reverses
both frame vectors and preserves their dyad. The background shear in Pa is
measured in the selected sense. Speed and accumulated distance are positive
in either sense. A positive speed on the right-dipping example therefore
produces up-dip relative motion for the chosen setting.

The box face of each endpoint follows its incident edge. At a corner the
incident edge selects the face with the largest normal component; a tie selects
the lower coordinate axis. Unequal edges and changes of dip are allowed.
A segment admits a point whose perpendicular foot falls between its vertices
and inside its normal support. At an overlap only the closest admitted
segment supplies the weight. A point outside every segment's normal strip
receives zero slip load, even close to a sharp bend. Ray normalization still
integrates the whole in-box normal at each along-segment station. Consequently
there is no global unit-integral claim across overlapping or uncovered fans.
The [figure and independent checks](results/mature-release/README.md) show the
size of this effect in the small box.

Use normal ASPECT checkpointing for a boundary-spanning or interior mature
trace. The material saves the ordered accepted positions, radii, speeds, slip
distances, persistent shear, Maxwell memory and resistance-law state. A
separate physical identity records the input vertices, box, initial support,
fit and motion choices, and slip sense. Identical input coordinates can be
read from a different path. ASPECT restores the bulk FE histories and clock.
The material rebuilds the segment frames when it restores the accepted
positions. After mesh and solution transfer it recomputes the normal
profile on the restored phase. Only a fresh straight seed
runs the fit. Older mature interior checkpoints retain their original
along-tangent convention and law-specific readers. Archives lacking a
prescribed seed identity cannot verify the original vertex coordinates.
Resuming a boundary-spanning trace requires a checkpoint written with its
accepted labels and physical trace identity.


### A phase independent of faults

The simulator parameters own one immutable `SurfaceEnergyModel`. The reporter reads it when enabled. The midpoint assembler obtains the same instance from the simulator parameters with reporting disabled. For phase $d$ in $[0,1]$, the local and gradient densities are $G_c\alpha(d)/(c_0\ell)$ and $G_c\ell|\nabla d|^2/c_0$. The pairs $(\alpha,c_0)$ are $(d,8/3)$ for AT1, $(d^2,2)$ for AT2 and $(2d-d^2,\pi)$ for CZM. The reporter integrates the broken FE gradient over owned cells and sums over MPI. A collective range check admits 64 machine epsilons at the ends, using admitted values as sampled. It reports J/m out of plane in 2-D and J in 3-D. For the discrete growing balance use the midpoint ledger, which includes interior SIPG face work. Its phase operator uses the selected geometry for both the midpoint first variation and endpoint energy. [Configuration owner](../../include/aspect/phase_field/surface_energy_model.h) · [Three laws](../../source/phase_field/crack_geometry.cc) · [Reporter](../../source/postprocess/phase_field_surface_energy.cc) · [Midpoint fracture operator](../../source/phase_field/fracture_rows.cc)

Explicit material advection uses the accepted velocity. Its volume action on a test $v$ is $\int_K s(u\cdot\nabla v+v\,\mathrm{div}\,u)$, with outward upwind flux subtracted before the cell mass inverse. Each SSPRK3 substep exchanges current-stage coefficients and samples inflow at $t,t+h,t+h/2$. The interior speed bounds every substep. Bounded phase also enforces the cell mean-loss bound and scales about the mapped mean to enclose the whole polynomial after each stage. Signed tracers and the batched plane-strain stress adapter share the spatial action. [Per-field dispatch and inflow](../../source/simulator/solver/explicit_composition.cc) · [Stage assembly and MPI exchange](../../source/simulator/solver/dg_transport.cc) · [Bernstein enclosure](../../include/aspect/phase_field/bernstein_bounds.h)

### Prescribed curved-trace comparison

The [quarter-circle experiment](../../benchmarks/fixed_fault/curved_trace/README.md) exercises the ordinary mature forward slip stress and reverse nodal loading with a local tangent. On a prescribed smooth fault, analytic endpoint tangents allow a cubic to cover material missed by a polyline's finite normal fans. The [accuracy and cost measurements](results/curved-trace-pilot/README.md) quantify this difference against continuum work and individual nodal loads. The production mature trace uses the prescribed segments. Autonomous cohesive tip geometry is a future design task.

### From bulk work to mature label rates and back to Stokes

For physical duration $\Delta t$ the fault material rotates the transported deviatoric parent to the spatial tensor $T$ (Pa). Set $h=\Delta t/2$, $B=1/(1+hG/\eta)$ and $\kappa=BhG$. The stage response is $\tau_m=BT+2\kappa D$, with the plane-strain deviatoric symmetric velocity gradient and the signed, distributed fault shear included in $D$ (s⁻¹). Bulk momentum uses $\tau_m-p_m I$. Section balance uses this stage traction and the trial midpoint frictional age. The mature specialization stores zero recoverable cohesive shear. At the midpoint the material recovers $2\tau_m-T$, projects it, applies the remaining half-spin and transports it to the endpoint. Acceptance publishes the resulting stress and advances slip and age once. Step zero uses half the positive initialization interval to define the mechanics coefficients while physical time, slip, age and accepted stress stay at their initial values.

The mature Newton and Picard solves apply velocity, interior and pressure prescriptions at the physical midpoint. The external traction function uses this same clock. The bulk solver scales its pressure unknown and accounts for the boundary lift before eliminating constrained rows. A retry repeats these operations with the new duration and the same accepted history. Adiabatic friction samples the stage column at the projected foot. Dynamic surface pressure or temperature uses the separate hydrostatic stage integration described above.

With balanced loading the Stokes field is the velocity correction. Bulk and surface strain-rate outputs and the top-boundary strain-rate residual and statistics form the symmetric gradient of the physical velocity before computing components, invariants or averages. The wall plugin may supply its analytic spatial derivative through `FaultLoadingVelocityGradient`. Existing mature simple-shear providers contribute their reference speed times the transfer density and the validated signed slip dyad. The divergence-free lift leaves volumetric strain rate unchanged. [Written-array and derivative checks](results/fault-timing-publication/strain.md).

### Physical velocity and endpoint stress in ASPECT

The BP3 common input keeps temperature static. When temperature is a field, ordinary continuous and DG temperature transport, stabilization, outflow classification and heat flux use physical velocities. For each FE extraction at $x$, `FaultLoadingReference::add_velocity` adds the stationary analytic $u_{ref}(x)$ in m/s to the selected correction. This preserves the caller's current, old or older time level. The thermal material inputs also recover physical strain rate. Prescribed boundary velocities already include the lift. The mesh velocity adjustment stays with ASPECT. Stokes still solves for the correction and uses reference-relative slip and spin.

Boundary velocity statistics and both mobility norms use physical samples. Boundary residuals are observations minus modeled velocity in the selected units. A match on one plateau can give a zero minimum alongside a nonzero RMS over the whole top boundary.

For either a mature fault or a prescribed cohesive curve, add `visualization` to the postprocessor list and select the following variable. Keep other compatible entries as needed.

```text
subsection Postprocess
  subsection Visualization
    set List of output variables = named additional outputs
  end
end
```

The five scalar outputs are in Pa. The named-output interface leaves the file's unit attributes empty. The accepted DGQ2 compositions give tension-positive deviatoric `fault_tau_xx`, `fault_tau_yy` and `fault_tau_xy`. At each visualization point `fault_tau_zz` is $-(\tau_{xx}+\tau_{yy})$ and `fault_tau_magnitude` is $\sqrt{(\tau_{xx}^2+\tau_{yy}^2+\tau_{zz}^2+2\tau_{xy}^2)/2}$. At step zero these describe the initial state. Positive steps show the accepted endpoint after outgoing transport. Keep the two cell traces separate across a DG jump. For cohesive material-point samples use `phase field fault history`. The DG projection can differ appreciably from the native field.

Fault runs selecting `stress`, `shear stress` or `stress second invariant` receive a diagnostic during visualization setup, including when selected by `all`. Their viscous formulas with ASPECT elasticity disabled omit stored shear. No pressure enters the named outputs. Computing total stress would require pressure at a matching time. [Operator checks, thermal profile and limits](results/physical-fields/README.md).


1. A Q1 material label retains its index when it moves. Adjacent labels orient each segment and its slip frame. A straight boundary-spanning seed may be fitted once to the ridge of the initial FE phase. Interior seeds use their prescribed vertices. On initialization or rebinding, the profile integrates $H=m d(1+d)/(1-d)^2$ along the in-box normals and projects the integrals to the labels. The normalized weight $\chi$ has units of inverse length. A finite association width must cover significant weight. Interior checkpoint records store its evolved radius at each vertex. Zero radii designate full in-box normal rays. A restart must use the saved convention. The mature normalized transfer requires a resolved finite normal integral below the degradation pole at $d=1$. [Trace and fit](../../include/aspect/reconstructed_fault/material_fault_trace.h) · [Ray quadrature and normalization](../../source/reconstructed_fault/phase_profile.cc)
2. At Q8 bulk points, interpolate the trial speed $v_q=\sum N_j(q)V_j$. The resolved option uses background compression plus dynamic pressure less normal deviatoric stress. The prescribed option evaluates the ASPECT adiabat at the material projection. The signed driving shear is the persistent background shear plus $\varepsilon\,t\cdot\tau n$. The force balance is tested with $N_i\chi\,dA$. For each incident vertex $j$, form $A_j=\theta^n_j e^{-V_jh/D_c}-(D_c/V_j)\operatorname{expm1}(-V_jh/D_c)$. The age at the foot is $I(A)$, using the law's spatial interpolation. For resistance $T(v,\theta,\sigma_n)$ at fixed compression, the negative rate derivative contributes $N_i\chi[(\kappa\chi+T_v)N_j+T_\theta(\partial I/\partial A_j)(\partial A_j/\partial V_j)]\,dA$, with pointwise stage viscosity $\kappa=hG/(1+hG/\eta)$ in Pa s, where $h=\Delta t/2$. Sum all three Q1 bands across MPI. The age derivatives can make the two off-diagonals unequal. Adjacent-row pivoting solves for the free rate increments. Geometry, bulk iterate and projection defect stay fixed during this section Newton solve. [Section sampling and convergence veto](../../source/simulator/solver/fault_stokes_coupling.cc) · [Signed rows and tangent bands](../../source/simulator/solver/fault_section_balance.cc) · [Constitutive response contract](../../include/aspect/material_model/rheology/fault_resistance.h)
3. The slip gradient relative to the loading lift is $\chi(v_q-v_{\rm ref,q})\varepsilon\,t\otimes n$. The implicit plane-strain deviatoric stress and the material offset form the complete physical stress. The offset includes relaxed memory and $-2\kappa\,\mathrm{sym}(\chi(v_q-v_{\rm ref,q})\varepsilon\,t\otimes n)$. For a boundary-spanning trace, the coupling projects the signed slip stress into cell-local DGQ2 with the same Q8 measure as the section rows. Ordinary Q3 Stokes assembly subtracts the contraction of this load and the relaxed parent stress with the symmetric velocity test gradient. On the supported affine Q2 cells the resulting slip work equals the reverse section work. The provisional endpoint retains the pointwise constitutive stress and its cut-cell projection before the outgoing leg. For interior mechanics, transport precedes rotation by accepted bulk-minus-slip spin, then relaxation. Picard compares the returned Q8 projected moments with the assembled moments. Accepted DG xx, yy, xy are physical stresses in Pa. [Maxwell coefficient and DG outputs](../../source/material_model/phase_field_fault.cc) · [Weak load](../../source/simulator/assemblers/fault_stress.cc)


## Verification and restart

### Current regression checks

Use a fresh destination for each invocation. Run with one thread per rank, unset `ASPECT_GENERATE_REFERENCE_OUTPUT` and keep comparison enabled. In an installation with examples, the following command reports every failed group and exits unsuccessfully if any group fails.

```bash
bash "$prefix/benchmarks/verify_phase_field_fault.sh" "$run"
```

This runs the layered projection veto and material history, fault-free energy on one and two ranks, a free mature ridge, mechanical pressure sampling, the zero-translation signed cohesive curve and explicit DG slabs. The pressure observer stores the mechanical trace before outgoing transport and pairs it with accepted vertex rates and ages.

For a solver edit also run the full unit suite, the 13 scoped CTests, both coupled Newton drivers, pressure lifecycle and stage tests, hanging-node actions and signed retry/restart checks. The [test cleanup commands](results/test-cleanup/REPRODUCE.md) give the filters, plugin builds, data roots and commands. Read the [test inventory and limits](results/test-cleanup/README.md) before interpreting a failure. The public fixed-state bulk Stokes patch remains available.

The [physical fields checks](results/physical-fields/REPRODUCE.md) use matched Release plugins and a fresh run directory. Run `run.py` followed by `temperature.py` for direct one/two-rank thermal actions including interior faces, inflow, drift, SUPG and constraints. Run `observations.py` and `stress.py` in their generation and verification modes for velocity, mobility, heat flux, pressure shifts and accepted DG stress. Their [equations, tolerances and figure](results/physical-fields/README.md) distinguish the thermal action from a comparison of written fields.

### Archive and open failures

Use the exponential stationary archive only for the former update. The ordinary regression compares the three clocks in `stationary-midpoint`, generated by an independent Q2/Q1 solve. The layered command-line donor comparison retains its historical fixed-age equations. For historical finite-slip comparisons use the archived revision above. Current layered mechanics are checked by the shared section solve, accepted label updates and installed review.

The original 8 m/s translated shear fails at the upper Picard row before the first bulk solve. The driver checks that rejection and the separate Newton result. Its positive control uses 0.1 m/s and the actual DG inlet. The sharp translating signed profile still exceeds stress, term and rank budgets. The five ordinary failures and `pressure_constraint` reproduce on clean 3.1.0 in the recorded environment. They remain visible in CTest.

### Accepted state

The cohesive timestep controller interpolates accepted vertex rates and, when available, trial rates to the same material stations that own RSF ages. Before native history is initialized it returns an empty prediction. The dashpot carries no constitutive age. Mature trace projection integrates over a finite geometric band with closest-segment ownership and Q1 interpolation.
