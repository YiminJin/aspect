# Stage 10B · First entry and frictional age

**The continuous line space can reverse a supported physical row.** At 95 MPa the stationary side should open locally. Returning the resistance from the neighboring ramp changes the normalized drive from 1.249135 to 0.871876. The unilateral decision reverses on the original Bernstein rows. The actual supplied-curve route fixes both bounds together, so **no production active-set change occurs**. One line bisection restores the sign at the fixed location. A test following the front retains the reversed sign through all eight line meshes.

**The 42 MPa gap in uniform formation stress survives both aging starts. The large difference in hold strengthening does not.** After 100 s at 125 MPa, A gains 4.922587 MPa if its clock runs from formation, 0.00078024 MPa if it waits for 0.5 nm of travel. B has yet to form and gains zero. The remaining small shift is numerically resolved in the reduced model. These experiments cannot select a physical aging start or a new friction law.

Keep L and the growth freeze. Keep M for reduced tests. Before coupling entry, give an intact or sticking section the admissible reaction of its law and resolve the interface between sliding and stationary support in **both** transfers. Keep compatible history recovery and the coupled endpoint solve for their own reviews.

## 1 · Where the spatial error enters

![Return projection, rate transfer, row signs and leakage](front.png)

*The shaded interval is the original phase test. A shows the prescribed ramp and B uses a separate step input. C and D use only the ramp. The local resistance rises on a scale far below the display resolution. The fixed test spans [5/8,7/8] m. The following test spans [1−3h/8,1−h/8] m, where h is the line element length in metres. All nodal overshoots are retained.*

### What the actual code permits

The normal Simulator dispatch `solve_coupled_fault_newton` calls `GrowingFault::advance_step` for this route. `CohesiveFaultSystem` gathers the free rate and mobility at owned native points, solves the signed curve balance and evaluates the bulk stress and phase contribution with the interpolated reaction. `FractureRows` supplies volume, gradient and both face terms. The Newton driver classifies original rows with argument d−R/(Kf mass) in physical units. Fixed rows take precedence.

- The supplied Cartesian curve has straight ordered interior vertices. `MaterialFaultTrace::project` chooses a segment foot within its tangential extent up to roundoff and inside its normal radius. An active projection wins over an inactive candidate. There is no damage or speed gate. Outside, the gather contributes nothing and bulk evaluation uses f=0. A phase test can still exist there.
- `NodalCohesiveTransfer` builds M on the whole line and sums owned bulk load b and mobility C over MPI. At nonzero duration the equations are MV+Cf=b and Mf=Q(V) with Q=∫N R(NᵀV,θ) ds. The isolated experiments prescribe V or the physical q with MV=∫Nq dA. They apply the actual consistent mass inverse twice where needed. The replicated return uses four panels of eight Gauss stations per element. No support, rate or force clipping.
- All intervals have material age stations in the supplied pilot. `CohesiveCurveHistory::accept_endpoint` advances them from interpolated rates, including stationary ones. This differs from having an unformed state without a clock. The production reader enforces fixed phase. On an intact row the bounds are [0,0]. The private comparison also evaluates the projected gradient with [0,½], the ordinary midpoint obstacle if growth were allowed.
- This is a **C++ operator replay** inside an ASPECT postprocessor on a zero-duration simple box. It uses actual geometry, mass operations, signed kernels, point response and derivatives, surface rows and projection, with independent native quadrature loops. The forcing is manufactured. There is no coupled fault timestep, reconstructed DG stress, reflected endpoint, transported state or application trajectory. Simulator evidence here consists of the call path, enforced constraints, host runs and existing regression cases.

### Matched controls and work

Translate line coordinate x by +.125 m in a 2.25 m × 1 m box, y=.5 m, normal radius .5 m. Native integration uses 8×8 points per Cartesian cell, 9, 18 or 72 cells along strike and four across. Unit out-of-plane thickness. On the intact plateau use d=a_shear=0 and native shear 95 MPa. The elastic point evaluation uses one second as a normalization with zero increment, independent of duration. Separately check the prescribed forcing on a compatible mobile point at d=.25 with a_shear=H(95 MPa−f)/G and engineering strain rate q(1+H)/H at fixed f. Neither check advances a history.

For P=70 MPa, a=.0137, μ₀=.75, V₀=Dc/1 s=1 μm/s, ηr=4.2031734×10⁶ Pa s/m and θ=1 s, V*=3.35571165×10⁻³⁰ m/s. R=P a asinh(V/V*)+ηr V. The ordinary growing-law reader rejected b=.0156 for the required rate-strengthening condition and admitted b=.0100. We used the private signed kernel for .0156. **All paired zero-duration outputs agreed exactly**, including the drive and speed actions. At rest R′=2.85781408×10³⁵ Pa s/m. The log-age factor is zero at this state, while ∂R/∂θ=P b V/(θ hypot(V,V*)) depends on b. At 2 μm/s and 0.1 s of age evolution the two tractions are 53.060987 and 53.098231 MPa, respectively. Neither the weakening evolution nor B is an ordinary supported input.

| Input on two unit elements | V nodes (μm/s) | f nodes (MPa) | Fixed drive |
|---|---|---|---:|
| Prescribed ramp | 0, 0, 1 | −12.527730, 25.055460, 65.503016 | .871876 |
| Step, both maps | −.25, .50, 1.25 | −41.981565, 68.662941, 44.393462 | .408867 |
| Reversed step | .25, −.50, −1.25 | 41.981565, −68.662941, −44.393462 | 2.565363 |
| Constant | 1, 1, 1 | 52.500004 everywhere | .250000 |

The following pairs are left and right integrals in W/m. The first column uses station quadrature, the second the two linear fields and the third the supplied bulk q, integrated through the section. All totals equal VᵀMf on matching measures.

| Input | V_h R | V_h f_h | q f_h | Total |
|---|---:|---:|---:|---:|
| Ramp | 0 / 26.010248 | 0 / 26.010248 | 0 / 26.010248 | 26.010248 |
| Either step sign | 10.676562 / 45.851640 | 8.582868 / 47.945334 | 0 / 56.528202 | 56.528202 |
| Constant | 52.500004 / 52.500004 | same | same | 105.000008 |

The step produces nonzero station power on a side with zero bulk rate. The integral of the negative part of V_h f_h is −.00135449 W/m. Total work conservation leaves local signs unconstrained. Independent split nodes at x=1 give zero left rate and force, a constant 1 μm/s and 52.500004 MPa on the right for the step, and total 52.500004 W/m. For the ramp the split retains total 26.010248 and eliminates the left force.

Changing variable to asinh(V/V*) at a front and using 96 then 160 points changed nodal forces by at most 5.90×10⁻⁵ Pa. The ramp gives (−12.525625, 25.051250, 65.505129) MPa, 26.010251 W/m and drive .871933. The step gives 56.523062 W/m and drive .411647. A first transformed rule lost a nearly constant panel when the two transformed endpoints rounded together. Use direct Gauss integration for comparable same-sign endpoints. The discrepancy with the four-panel result is quadrature sensitivity, far too small to explain the reversal.

The actual forward work is bᵀf. Sampling V_h f_h instead on a cut bulk cell replaces M by a different quadrature mass. On nine cells the latter gives −.007286 W/m difference for the coarse ramp. At h=.125 m the same bulk grid even perturbs a constant forward field by .03458 μm/s. Aligned 18 and 72 cell grids reduce that projection error below 1.3×10⁻¹⁵ μm/s. The step work at h=.125 m changes from 53.343559 to 53.374284 W/m. All actual comparisons used the same physical sample locations as their independent calculations.

### Physical decision and mesh dependence

The middle Bernstein polynomial 2ξ(1−ξ), constant through the thickness, has mass 1/12 m². Its three transverse coefficients per cell have the same sign on the original mesh. With G=80/3 GPa, GII=10,000 J/m², ℓ=.0625 m, Kf=60 kPa, c=85 MPa, m=2GKf/c², the intact mobility vanishes but H′(0)=m. The unreplaced row is Kf∫N[1−((95−f_h)/85)²] dA in consistent stress units. All gradient and jump terms vanish here. Negative releases the lower bound. Refined cells restrict the same polynomial exactly. A weighted sum on refined meshes is a test of that functional, with individual coefficients classified separately.

| Geometry at h=1 m | Row mass inside | Drive | Raw row (J/m) | Private lower test | Actual frozen |
|---|---:|---:|---:|---|---|
| Shared line [0,2] | 1/12 | .871876 | +640.621 | retain | fixed |
| Independent left [0,1] with split right | 1/12 | 1.249135 | −1245.675 | release | fixed |
| Only sliding [1,2] | 0 | 1.249135 | −1245.675 | outside curve | fixed |

The third test has a bulk row without a stationary curve interval. The second has an eligible stationary interval. Only the first shares its vertex with the sliding element. The forward step is unnecessary to produce the sign change.

| h (m) | Max stationary magnitude (MPa) | Left absolute integral (MPa m) | Fixed drive | Following drive |
|---:|---:|---:|---:|---:|
|1|25.0555|10.4398|.871876|.871876|
|.5|24.7771|6.6859|1.029022|.846557|
|.25|24.4480|3.5134|1.327351|.849032|
|.125|24.1156|1.7404|1.255304|.853935|
|.03125|23.4509|.4231|1.249133|.863811|
|.0078125|22.7862|.1028|1.249135|.873745|

Independently varying the test width with h=1 reduces the drive from .871876 to .682824 as the phase interval approaches the front and narrows by 32. With that narrow test fixed, h=1/128 gives 1.321831. The full matrix is retained. The observed large amplitude near the shared vertex does not establish a nonzero asymptote at arbitrarily fine spacing. The continuous asinh law has an extremely small linear range.

The 384 one- and two-rank comparisons give maximum work defect 7.54×10⁻¹³ W/m, raw error 1.10×10⁻¹¹ J/m, sampled f error 5.22×10⁻⁸ Pa and sampled tangent-action error 4.31×10⁻⁹ Pa. For δq the forward action is the same linear solve. For the return it is M⁻¹∫NNᵀR′ ds δV, followed by the derivative of the full quadratic drive. Fourth-order one-sided differences at .002 times V or V* on the resting side gave relative force error ≤1.60×10⁻¹⁰ and absolute drive error ≤1.82×10⁻¹². At t=c and uniform zero rate the projected lower action for directions ±V* is min(0,±2R′(0)V*/c), verified within 7.11×10⁻¹³.

## 2 · Which reaction enters the first variation

For fresh d=εw, a_shear=εβ, w≥0, β=0 off positive w, use one signed section reaction λ∈[−F,F]. With H=m d(1+d)/(1−d)² and c²=2GKf/m, the order-ε coefficient per unit area is

~~~text
Kf ∫w dz + min_β {∫[G β²/(2 m w) − t β] dz + F |∫β dz|}.
~~~

Replace the absolute-value term by its support function. Minimization gives β=m w(t−λ)/G. The maximizing λ is the weighted mean of t projected onto [−F,F]. Thus the coefficient is Kf∫w dz times 1−drive, with

~~~text
drive = [Var_w(t) + max(0, |mean_w(t)|−F)²] / c².
~~~

This directional selection does not give a unique zero-mobility multiplier independent of w. Local subtraction of separate bounds destroys the variance contribution. At fixed positive duration a regular velocity contribution vanishes to first order for finite age. The surface gradient and face quadratics start at second order on a fresh plateau. A smooth f(V) at rest contributes a potential of order ε² for fixed duration, even though its coefficient can be large.

**Independent primal test.** On equal-volume pieces of a 1 m section minimize over the admissible β and an epigraph variable bounding both signs of the net integral. No mean or reaction formula is used in the objective. Include the exact elastic increment G ε²β²(1+1/H)/2 at fixed total strain, linear prestress work, static potential and ηr(ε∫β dz)²/(2Δt). At ε=0 evaluate the limiting coefficient directly. The finite-amplitude test isolates the local elastic and friction terms. Its static potential plus damping deliberately isolates the cusp. A separate test below includes the full smooth curve.

| t (MPa) | w | F (MPa) | Common drive | Separate clipping |
|---|---|---:|---:|---:|
| ±100 | 1,1 | 0 | 1.384083 | 1.384083 |
| ±100 | 1,0 or 0,1 | 42 | .465606 | .465606 |
| ±100 | 1,1 | 42 | 1.384083 | .465606 |
| ±100 | 1,.25 | 42 | .930657 | .465606 |
| 95,95 or both reversed | 1,1 | 42 | .388789 | .388789 |
| 55,130 | 1,1 | 42 | .547612 | .547612 |
| 20,−10 | .5,1 | 42 | .027682 | 0 |
| 130,−65,95 | 1,.5,.2 | 42 | 1.142300 | .697765 |
| 42,42 / 127,127 | 1,1 | 42 | 0 / 1 | 0 / 1 |

Both singleton directions are subcritical. Their sum releases the obstacle with zero net slip but nonzero opposing local shears. Rescaling both weights by 10⁻⁶ preserves the normalized answer. Across 13 directions, both F values and Δt=1, .01, .0001 s, maximum errors at ε=.01, 10⁻⁵, 10⁻⁸ and zero are .05765, 5.71×10⁻⁵, 5.71×10⁻⁸ and 2.45×10⁻¹⁵. All 312 primal minimizations succeeded.

**Zero and vanishing mobility.** For uniform 30 and 95 MPa solve V=C(t−f) with C=H/[(1+H)GΔt] for unit thickness, Δt=.001 or 1 s. At C=0, V=0, A has f=0 and B admits the whole interval. At positive C below the bound B sticks with f=t. Above it B tends to +42 MPa. At θ=1 s integrate the full fixed-age traction curve with respect to rate to evaluate the potential. For A at 95 MPa and ε=10⁻²⁸, normalized gains are 1.161832 and 1.248542 in order of increasing duration. At ε=10⁻⁴⁰ both agree with 1.249135, B gives .388789. Taking a fixed small increment as the directional limit can be misleading because V* is so small.

A fresh point in an already sliding section inherits the solved f. A mobile neighbor with unit thickness and H=1 gives f=±52.500004 MPa at ±1 μm/s. A fresh 95 MPa point then sees drives .250000 and 3.011246. On existing damage use the full history-dependent volume, surface, face and bound equations. The first variation above applies only to fresh entry.

## 3 · Elastic section and clock experiments

![Hold comparisons for two friction laws and two starts of aging](holds.png)

*Each reference peak is differenced against its own uninterrupted 500 MPa/s ramp. A shows 100 s holds. B enlarges delayed A at 125 MPa and compares both numerical methods on logarithmic axes. The 0.5 nm label means that the formed station remains at age 1 s until that much absolute travel. The holds leave all mechanical initial data unchanged.*

### Resolved reaction and limits

Use the positive centered Stage 9B section, u=cU/GII, x=z/ℓ, g(d)=d(1+d)/(1−d)², r=(1−D)/√(1+D). Uniform elastic equilibrium eliminates local shear via a_shear=H c r/G. The first integral is dₓ²=d−r²g(d), with d=0 and dₓ=0 at the support edge. Set d=D cos²φ. Then

~~~text
dx/dφ = 2√(1+D)(1−d) / √(3−D−(1+D)d)
u = (3/2) r ∫₀^{π/2} g(d) (dx/dφ) dφ,     U = (10000/85) u μm.
~~~

The free row 1−2dₓₓ−r²g′(d) vanishes and the intact exterior reaction 1−r² is nonnegative. The small-amplitude limit is u∼π√3 D/4. A 32-point rule supplies M with a degree-six least-squares fit of (1−r)/U over 32 positive samples through D=.008, anchored by r(0)=1. Over 12 independent check slips through U=1 μm the fit differs by ≤1.89×10⁻¹⁴ MPa, 32 to 64 point storage changes by ≤1.07×10⁻¹⁴ J/m² and the free-row error is ≤6.67×10⁻¹⁶. Differentiating the profile at fixed x on 257 angles per sample gives nonnegative growth and advancing support. Thus nondecreasing U on this branch is consistent with phase irreversibility. No phase is evolved independently of equilibrium here.

**Independent DGQ2 check and failures.** Solve the dimensionless Stage 9B stationary problem at these slips with the previous accepted coefficients as lower bounds, zero outer phase, both face traces, and the original projected (<5×10⁻¹⁰), free and lower-sign (10⁻¹⁰) tests on the unreplaced rows. The archived row units use c₀=1000 Pa and GII₀=1 J/m². Compare dimensionless r, then convert differences back with 85 MPa. Starting from the small-amplitude cosine profile, 31 of 36 solves passed the row checks.

- At .01 pm on 1,024 cells the initial reaction is 1000.000002294 Pa. Row 1537 has projected defect 4.87×10⁻⁹ and intact rows have small negative residuals. The free set expands, the reaction falls to 950.433 Pa, and row 838 has raw error 9.44×10⁻⁵ J/m². The next classification loses the free set. The same failure occurs at .1 pm and on 128 cells through 1 pm. These are failed starts. They were excluded from history.
- At .01 pm on 2,048 cells the initial guess passes the absolute row tests but gives r=1.0000000000125 instead of .9999999999063. Even the sign of softening is unresolved. Only this mesh resolves .1 pm. **1 pm (10⁻⁶ μm) is the first jointly resolved sample** on 1,024 and 2,048 cells. From there through 1 μm the worst reaction disagreement with the first integral is 1.12×10⁻⁸ MPa on these two meshes. The maximum dimensionless projected error there is 6.59×10⁻¹¹ and the maximum free-row error is 5.06×10⁻¹¹ J/m².
- Below 1 pm use the anchored continuum interpolation and the independent first integral. This includes entry into the A hold at 125 MPa at just .00385 pm. The resolved timing of this idealized clock experiment gives no FE resolution claim for that initial motion.

### Equilibrium and events

Use MPa, μm and seconds. K=1.445 MPa/μm and ηr=4.2031734×10⁻⁶ MPa s/μm. Start at S=t=U=0 without age. On the intact uniform section locate the first zero of the directional coefficient inside the ramp. That gives S=t=85 MPa for A and 127 MPa for B. Assign age 1 s there, or 1+42/Ṡ s for the older B control. The later clock sensitivity keeps age at 1 s from formation until cumulative ∫|V|dt=.0005 μm. Each ramp begins loading from zero and ends at U=1 μm.

After formation t=S−KU=85r+f. For A invert R at the current θ. For B use f=t−85r and V=0 when |f|≤42r. Outside the interval solve the positive sliding branch with the larger of 42r and the asinh friction, plus radiation. Here V*=2 exp(−.75/a)θ^(−b/a) μm/s, a=.0137, b=.0156. All loading histories stay on the positive branch. The separate arrest control stays above the negative edge. Reversal of an already damaged section would require solving with its actual lower obstacle.

**M** solves the scalar midpoint equation in log speed, Uₘ=Uₙ+hVₘ/2, U₁=Uₙ+hVₘ. With x=s|Vₘ|/Dc use θ(s)=θₙ exp(−x)+s(1−exp(−x))/x at h/2 and h from the same immutable parent, with the continuous rest limit and the chosen start of aging. Recompute V₁ and equilibrium at the actual endpoint. Check raw shear balance at both times, monotone branch membership, positive age and absolute travel. Split at corners, first formation, the B floor exit, delayed activation and final slip. Locate rate, travel and peak events by resolving partial steps. For positive ramps the peak condition is V=Ṡ/K. During holds ṫ=−KV.

**Independent reference.** Evolve D, θ, absolute travel and work integrals with DOP853 using Ḋ=V/(dU/dD), differentiating the first integral inside quadrature. Invert sliding in radiation stress and test the admissible interval directly. Resolve events by continuous output, including the peak and corners. Refine from 16 to 48 points and relative tolerance 2×10⁻⁹ to 2×10⁻¹² with component-scaled absolute tolerances. Cap ramp steps at 1 MPa and hold steps at a tenth of the duration. A first B crossover test compared nearly equal friction stresses and moved by up to 5.1×10⁻¹⁶ s between runs. Instead solve for excess above the static floor equal to radiation at the crossover rate, rationalizing 1−r and using a scaled time coordinate. B with age 1 s leaves its floor in 1.478×10⁻¹³ s on the fast ramp and 7.388×10⁻¹² s on the slow ramp. The two methods agree there within 4×10⁻²⁵ s. These tiny times describe a constitutive transition in the continuum model.

### Separate events and hold effects

Uninterrupted reference results. All stress columns are **actual traction** in MPa. The first rate is instantaneous. The third event is 10 nm of slip. The final two columns are seconds from initial loading. All event times and locked stresses are retained in the tables accompanying this report.

| MPa/s | Law and clock | Formation | 1 nm/s | 10 nm | Peak | Peak time | Stop time |
|---:|---|---:|---:|---:|---:|---:|---:|
|500|A formation|85|130.971510|139.177427|142.133513|.285947|.286819|
|500|B formation|127|130.883909|139.091028|142.047767|.285776|.286648|
|500|B older|127|130.971510|139.177430|142.133513|.285947|.286819|
|500|A delayed|85|130.875461|139.071760|142.028567|.285738|.286609|
|500|B delayed|127|130.875461|139.071764|142.028567|.285738|.286609|
|10|A formation|85|132.790920|137.296018|140.314685|14.116906|14.159970|
|10|B formation|127|131.263042|135.954452|139.138190|14.002760|14.044392|
|10|B older|127|132.790920|137.296043|140.314686|14.116906|14.159970|
|10|A delayed|85|130.875386|135.523686|138.810169|13.971963|14.012683|
|10|B delayed|127|130.875388|135.523561|138.809942|13.971942|14.012662|

Peak changes in MPa relative to the same law, clock and ramp without interruption. All holds use the 500 MPa/s ramp.

| S (MPa) | Hold (s) | A formation | B formation | B older | A delayed | B delayed |
|---:|---:|---:|---:|---:|---:|---:|
|80|100|0|0|0|0|0|
|125|1|.700012|0|0|.000004981|0|
|125|10|2.511844|0|0|.000051647|0|
|125|100|4.922587|0|0|.000780240|0|
|129|100|4.922128|5.006958|4.922128|4.986852|4.986849|

At 125 MPa A travels .007278 nm during 100 s with the formation clock, aging from 1.0800 to 101.0799 s. Its instantaneous speed falls from 2.001×10⁻⁶ to 1.139×10⁻⁸ μm/s. With delay it travels .218371 nm and remains at age 1 s through the hold. At 129 MPa A and B travel .470408 and .481642 nm with the formation clock. Under delay they travel .979108 and .979142 nm, crossing the threshold about 3.53 s into the hold. All formed holding sections creep. A stationary wall alone supplies no retention rule.

**Arrest and restart.** A separate B section starts from U=.2 μm, θ=3.7 s, S=130 MPa. Unload to 125 at 10 MPa/s, hold 100 s and reload. The M control finds the arrest inside the first .5 s step at .29486544 s and restart inside reloading at 100.70513456 s. Both have S=127.051346 MPa. Through stick U=.200004790 μm is unchanged and age increases from 3.99485 to 104.40512 s. This is a test of the graph and event handling on a coarse step. Four deliberately discarded trials crossing the rate event and serialized formation restarts at the 129 MPa schedules matched all clean M outputs exactly. Unformed holds accumulate no age or travel. No ASPECT checkpoint is involved.

### Uncertainty and work

M step ceilings use ΔS≤p MPa on ramps and h≤p θₙ on holds with p below. The direct column measures the error in the delayed 125 MPa, 100 s difference of peaks. Maxima cover 35 schedules per level.

| p | Accepted M steps | Max peak error (MPa) | Max shift error (MPa) | Small shift (MPa) | Direct error (MPa) |
|---:|---:|---:|---:|---:|---:|
|.1|13,361|4.19e−4|1.49e−5|.000791772|1.15e−5|
|.05|26,640|1.05e−4|1.30e−6|.000780104|1.36e−7|
|.025|53,220|2.62e−5|2.21e−7|.000780216|2.36e−8|
|.0125|106,368|6.56e−6|4.41e−8|.000780244|4.48e−9|
|Tight reference| | | |.000780240| |

No ordinary M rejections. Worst original shear defect 4.62×10⁻¹⁴ MPa. Finest errors for rate and travel event traction are 6.13×10⁻⁹ and 7.56×10⁻⁶ MPa, peak time 1.80×10⁻⁷ s, end age 1.29×10⁻⁶ s and hold travel 7.54×10⁻⁹ μm. Tightening the independent reference moves the small shift by 8.56×10⁻¹¹ MPa. Adding that change, the absolute change between the two finest M shifts and the finest direct error gives an empirical uncertainty below 3.4×10⁻⁸ MPa. Even adding the two separate maximum peak errors at the finest level gives only 1.32×10⁻⁵ MPa. These estimates apply to time integration of this elastic branch. They exclude model uncertainty and spatial leakage.

For wall offset S/K integrate t dS/K. Subtract the bulk energy t²/(2K), cohesive work ∫85r dU, friction ∫(f−ηrV)V dt and damping ∫ηrV²dt. All are J/m². M uses midpoint power. The reference computes external work as S²/(2K)−∫U dS and integrates internal work independently. At U=1 μm the first-integral spring plus surface energy is 84.603927452 J/m².

| A, 125 MPa, 100 s, formation clock | External | Cohesive | Friction | Damping |
|---|---:|---:|---:|---:|
| Reference |7612.313575|84.60392745|62.14732487|.001281544|
| Finest M |7612.314187|84.60392741|62.14731450|.001281511|
| Max absolute error, all finest cases |.000614|4.43e−8|1.05e−5|3.25e−8|

Here the last M mean and instantaneous rates are 655.383 and 658.545 μm/s. Only the former enters the step work and travel. The maximum absolute ledger residual is 3.79×10⁻¹⁰ J/m² for M and 2.71×10⁻¹² for the tight reference. Small ledger errors alone cannot establish time accuracy.

## Review boundary

1. A continuous Q1 line with a shared vertex cannot represent both sides of a jump. Qualify a matching split or locally discontinuous rate and reaction space, consistent measures, work and tangent at entry. The split is a private control with a known front. Choosing how to locate an evolving front and carry station identity remains open.
2. Keep one signed reaction per section. B would require an admissible rest interval and complementarity or equivalent local elimination, with the joint directional test at zero mobility. Enforcing a single zero reaction there or clipping each material point independently would change the onset criterion. The experiments select neither B nor a clock. An unformed state, a formed sticking state and the optional travel delay require distinct history semantics.
3. Keep only independent histories in M and solve endpoint equilibrium. The stationary section eliminates all fields except U and θ with travel for event accounting. This elimination has no demonstrated generalization to moving, viscous or nonuniform loading. The next engineering review is compatible stress and cohesive strain storage and recovery, followed separately by coupled endpoint equilibrium with independent time checks. Neither is implemented here.
