# Stage 1 · Transverse mechanics of a prescribed fault

**One recoverable slip is exact on this fixed, finite profile when the resolved midpoint shear is uniform and the incoming recoverable shear follows the normalized compliance.** Uniform shear alone recovers the midpoint strain shape but can hide incompatible endpoint history. Under a 0.04 Pa shear jump the two laws give identical section speed and stresses, yet different local rates, stored energy and external work. At exactly zero cohesive stiffness the local wall problem loses uniqueness and the jump problem has no solution. Retaining a prescribed rate shape gives a different, determinate problem.

L denotes the implemented local cohesive law in the scalar experiment. R denotes the **proposed** restriction $a=\chi U,\ q=\chi V$ with stiffness $G/I$. The mature rows tested here retain the rate restriction and have **zero** cohesive storage. These are three distinct statements about mechanics. Stage 1 changes no law or solver.

## What differs first

[Derivation and exact ranks](DERIVATION.md) · [Commands, operator details and controls](REPRODUCE.md) · [Exact sections](sections.csv)

Two 1 m layers, fixed frame, $\Delta t=0.5$ s, $\chi=(.25,.75)$ m⁻¹, $f=\beta V$ with $\beta=1$ Pa s/m. Exact systems at unit compliance scaling, rounded for display. The first two loads prescribe wall speed 0.30 m/s. The last fixes both gradients.

| Load | $V$ (m/s) | $t_1,t_2$ (Pa) | $q_1,q_2$ (s⁻¹) | $g_1$ (s⁻¹) | Work (J/m²) |
|---|---:|---:|---:|---:|---:|
| Wall L, R | .200000 | .340000, .340000 | .050000, .150000 | .100 | .051000 |
| Force L | .204000 | .316000, .356000 | .036000, .168000 | .074 | .051920 |
| Force R | .204000 | .316000, .356000 | .051000, .153000 | .089 | .051620 |
| Held L | .192308 | .386154, .309231 | .076923, .115385 | .150 | .052154 |
| Held R | .181818 | .449091, .267273 | .045455, .136364 | .150 | .053727 |

**First disagreement.** At the forced R solution the local equations $t_i-f-Ga_{m,i}/H_i=0$ have defects **−.030 and +.010 Pa**. Their $\chi$-weighted integral vanishes. L instead develops unequal cohesive tractions and a different internal velocity. The same force of −.04 Pa therefore does .00030 J/m² more work in L. At 64 times the compliance, the excess endpoint storage reaches .01536 J/m². Separately, projecting the perturbed wall parent erases $1/150000$ J/m² at each endpoint even though both energy changes agree.

![Midpoint shear rates in two layers under three loads](rates.png)

*Exact standalone solutions. Top panels show local rates at unit scale along the transverse coordinate measured from the fixed wall. Shading marks layer 2. Bottom panels give both layer rates at $m=1,4,16,64$ on a logarithmic horizontal axis. Lines between markers guide the eye. The vertical ranges differ. The negative rate under force is signed local counter-slip with positive integrated velocity.*

## From equations to the current branch

The read-only manuscript snapshot (project `pf_rsf`, updated 2026-12-13 04:41:56 UTC) uses normalized slip kinematics in §2.1 (`eq:l chi`), negligible transverse stress variation and normalized excess compliance in §2.2 (`assump:isostress`, `eq:chi`), and $GU^2/(2I)$ at fixed phase in §2.3. The mature profile supplies kinematics without a cohesive spring. L shares resistance at a foot, permits different local stresses and stores the full local energy. R enforces the shape and section energy but permits a work-free reaction. **Neither an interpolated resistance nor a prescribed shape enforces isostress.** The calculations test resolved shear only.

Here $P=\mathrm{sym}(s\otimes n)$ in the physical plane, $N$ is the two-entry Q1 basis at a projected foot, $A$ a bulk area weight, $M=\int NN^T ds$ the consistent line mass, $H=1/g_{\rm degradation}-1$, $I=\int H\,dz$, $F=H/(1+H)$ and $h=\Delta t/2$. Unless marked otherwise, quantities refer to the physical midpoint in the current frame. Integrals in 2D are per metre out of plane.

| Quantity and measure | Signed cohesive curve | Mature trace |
|---|---|---|
| Phase $\phi\in[0,1]$, dimensionless bulk field | `CohesiveFaultSystem::gather_bulk_contributions` uses incoming transported phase, frozen at both bounds. `CohesiveCurveHistory` retains native values. | `PhaseFieldFault::retain_endpoint_phase_and_install_midpoint` separates transported times. `FaultPhaseProfile::initialize/sample` projects in-domain normal integrals onto Q1 and samples $H/(N^T I)$ in m⁻¹ on the ordinary active profile. |
| Local engineering slip rate $q$ (s⁻¹) | `CohesiveMaxwell::response` returns $F(T-f)/\kappa-(1-F)a_n/h$ at each bulk point. | `FaultPhaseProfile::slip_gradient` uses $\chi(N^TV-V_{\rm ref})$ for the relative contribution, with slip sense in the dyad. The experiment sets the lift to zero. |
| Vertex speed $V$ (m/s), slip increment $2hV$ (m) | `NodalCohesiveTransfer::add/sum` and `solve_curve_balance` give $MV=\sum A N q=b-Kf$ (m²/s). Signed vertex fields belong to `CohesiveCurveHistory`. | `BulkPoint::add_balance` tests $\sum A\chi N(t-f)$ (Pa m). No line mass inversion for $V$. `accept_section_rates` retains the material vertex update. |
| Recoverable shear $a=2(A_c:P)$, dimensionless | `response` gives $a_m=B(a_n+hq)$. Native Cartesian $A_c$ belongs to `CohesiveCurveHistory`. | Absent. The mature law sets cohesive traction and storage to zero. |
| Resolved shear $t$ (Pa) on the signed plane | `FaultMaxwellStress` and `response` give $\tau_m:P=T-\kappa q$. Native stress and accepted DG fields follow the material. | `BulkPoint::mechanical_shear` subtracts the slip term from the predictor including label background shear. `recover_endpoint` stages the DG stress. |
| Resistance $f$ (Pa) | `solve_curve_balance` uses $f=\beta V$ or $Mf=\int N R(N^TV)\,ds$ on the current line. `assemble_bulk_response` returns $N^Tf$. | `SectionBalance::add_point` calls `at_midpoint` at the bulk foot. The free signed residual is driving minus resistance. |
| Normal compression (Pa), positive in compression | Prescribed for signed nonlinear resistance in `integrate_resistance`. | `PhaseFieldFault::normal_compression` uses the stage adiabat at the trace or $\sigma_b+p-\tau_{nn}$ with the selected filtering. The dashpot ignores it. |
| RSF age $\theta$ (s), $\dot\theta=1-\lvert V\rvert\theta/D_c$ | `CurveRateState::at_signed_rate` advances each material station at interpolated speed magnitude for $h$. | `RateStateHistory::at_midpoint` advances each vertex at its own speed for $h$, then interpolates seconds or, for BP3, log age. Both RSF routes own accepted ages and advance once over $2h$. |
| Stored energy at endpoints (J/m³) | `assemble_bulk_response` and `cohesive_energy` use $\tau:\tau/(4G)+G A_c:A_c/H$ at native points. Frozen phase can store shear. | Maxwell stress only. The test derives bulk energy from shear. |
| Work over $2h$ (J/m) | `finish_endpoint_recovery` pairs $2h f^T M V$ with $2h\sum A (N^T f) q$. The accepted balance is held by the curve history. | `projected_slip_stress` and `add_balance` pair bulk slip stress with the same $\chi$-weighted tests. Here friction work is $2h\sum A f\chi N^TV$. |

## Measured evidence and limits

`Simulator::solve_coupled_fault_newton` dispatches to `advance_step → solve_cohesive_mechanics` or `solve_mature_fault_newton`. They share `FaultNewton::iterate`. Their residuals, constraints and histories differ. Mature Picard enters separately through `solve_stokes_by_picard_iteration`. The [call trace and test boundaries](REPRODUCE.md#production-call-trace) identify recovery and publication.

| Evidence | Results, with maximum absolute operator errors over one and two ranks |
|---|---|
| Standalone, exact fractions (serial) | 24 finite systems match all 312 supplied quantities. Two history cases and six zero-stiffness systems checked separately. Every solvable case balances work exactly. |
| ASPECT local law and transfer, 21 inputs per layout | $V$ 2.22e−16 m/s, $q$ 2.22e−16 s⁻¹, $t$ 1.67e−16 Pa, $a_m$ 5.55e−17, bulk moment 1.39e−16 m²/s, friction work pairing 3.47e−17 J/m. |
| ASPECT mature balance, 11 inputs per layout | Force 4.86e−17 Pa m, stored negative derivative 1.11e−16 Pa s, power pairing 1.39e−17 W/m. Measured rows give the held root .240000 m/s within 8.33e−17 m/s. |
| Sensitivity and ownership | Largest centered derivative errors 2.40e−14 m for local speed and 7.11e−15 Pa s for mature force. Largest rank difference 4.44e−16 Pa in endpoint shear. All three deliberately wrong calculations failed their comparisons. |

All measured operations met $10^{-12}+10^{-11}\lvert x_*\rvert$ in the stated SI units. At the **finite** R held root $2/11$ m/s, each mature row is **+.06545454545 Pa m**. This is the omitted cohesive traction integrated against the vertex test. The probe supplies gradients, frame, parent, normal integrals and compression. Existing signed and Picard coupled controls passed their expected outcomes. The manufactured global Stokes solve remains untested.

## Decision left to the author

Does a resolved finite-width section keep shear variations and history deviations small enough for the intended observables? Persistent counter-slip, excess energy or changed work above discretization error would favor **local** history. Small, converged deviations across representative loads would favor testing **one recoverable slip**. A physically prescribed shape and independently negligible cohesive storage would support a **storage-free prescribed fault**. The current evidence selects no law and establishes no solver equivalence.

The next FE comparison should match geometry, compression, material, rate space, quadrature and resistance. Measure transverse physical shear, cohesive traction, $q-\chi V$, $a-\chi U$, local stress, integrated rate and slip, reaction work, energy and losses under equilibrated, along-fault and end loads. Compare with mesh, curve-spacing, quadrature and timestep errors separately at fixed width before varying width. Check support, uniqueness, conditioning, no-slip, counter-slip and cost. Three questions remain open even after this fixed test.

- A changing profile adds $U D_t\chi$ to $D_t(\chi U)$ and requires a transport and work balance for the moving measure.
- At an ideal unit-peak AT1 ridge, $H$ grows as inverse squared normal distance. The integral diverges. This bounded example cannot justify normalizing such a profile.
- Boundary truncation changes the available slip and work. Account for the exterior contribution when prescribed and do not infer unknown exterior data.
