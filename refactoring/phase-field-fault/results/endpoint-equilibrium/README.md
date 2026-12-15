# Stage 9D · Compatible endpoints and accepted history

**Choose M for the next focused prototype. Neither method is ready for production.** Solving compatibility at each physical endpoint eliminates the Stage 9C oscillation before unloading. With resistance, M requires fewer implicit solves at matched accuracy. It needs a timestep test for travel, age and work and a resolution limit for finite Maxwell relaxation. There is a separate publication problem. Even a compatible zero-velocity hold acquires local motion when stress alone is projected. During genuine advection both boundary exchange and reconstruction matter. Keep L, native history, the existing transfer pair and the production growth freeze. No A/B decision or historical pulse diagnosis follows.

![Hold motion and work on the stationary section](holds.png)

*2,048 central cells. A gives total station travel over four steps of a 1 s wall hold after a 1 s ramp and one unloading step. Its vertical scale is linear below 1 nm and logarithmic above. B uses absolute elastic work errors, with signs given below. C and D use a single refined signed hold entry with the original Stage 9C wall and compliance. Dashed lines are independent ODE integrals. The script and exact commands are in the run record.*

## 1 · What is solved

Straight plane, invariant along strike, SI, zero reference lift, fixed frame and projection. G=10⁶ Pa, GII=1 J/m², c=1,000 Pa, ℓ=1/32 m, Kf=12 Pa, m=24. The wall separation L is .5 m, including two intact .125 m flanks. Integrate across z and report work and energy per fault area. The 9C symmetric DGQ2 Bernstein phase uses both face traces, eight Gauss points per cell and zero outer traces. Start with that velocity space's independently equilibrated u=2.4 state. u=cU/GII, U=∫a dz, hence u equals U in mm here. No rotation, advection, viscosity or damping in the elastic calculation.

At each requested load, with H=24d(1+d)/(1−d)², solve

~~~text
⟨p⟩=1,  ⟨ξp⟩=0,   (1+H)p affine in ξ on each cell,   J=∫Hp dz
t=f+pGU/J,  a=HpU/J,    T=f+GU/J,   Δ=U+LT/G
R=Kf(mass+Kd)−∫N H′(d)(t−f)²/(2G) dz.
~~~

K is the SIPG action including the 2ℓ² factor, penalty 90/Δz. Kf multiplies the full rows. Use each preceding physical phase as the next lower obstacle, upper 1, staying strictly below the singular state. Check the original free rows, lower signs and mass-scaled projection before replacement. The only fixed rows are the outer walls. Stage 9B fields furnish guesses. Endpoint differences give physical strain and stress increments. Trial stages remain private. Nothing overwrites the incoming strain.

In the shear restriction there are two affine strain coefficients per cell and one reaction, with two equilibrium moments per cell and one prescribed integral. Pressure and normal velocity decouple, with zero divergence and zero pressure work. Under slip control choose U. Under wall control and f=0 choose Δ and solve T=GΔ/(L+J). The derivative of J is b=∫NH′p² dz by the two moments. Differentiate both local moments and include T²bbᵀ/(GJ) for fixed slip at zero friction, changing J in the denominator to L+J under wall control. For prescribed U with uniform friction the effective traction T−f controls phase.

For finite common ω=G/η, add the Maxwell equations. With P:P=1/2, A=aP and Z=τ/(2G)+A,

~~~text
Ż=dev₃ D(v)−ωZ,    a=F(2Z:P−f/G),    F=H/(1+H),    τ=2G(Z−aP)
q=ȧ+ωa,           U=Πa,    V=Πq,     U̇=V−Π(ωa).
~~~

Here Πr=M_line⁻¹∫Nr dA uses the same active feet as the work adjoint. These identities eliminate dependent variables. In a mixed formulation per implicit stage, take one displacement increment per free velocity DoF, one pressure per independent pressure test, one phase coefficient per unconstrained DG test and two nodal fields V and f. Momentum, continuity, phase complementarity, projected U evolution and M_line f=∫NR ds give the same number of rows. Remove pressure null modes, impose traces and recover reactions from constrained rows. Substitute Zᵢ=Zₙ+dev₃ ε(wᵢ)−hΣ AᵢⱼωⱼZⱼ. A separate end equilibrium uses the end weights. At fixed imposed U, V follows from the evolution and Δ is an output. In the elastic frictionless limit solve the load constraint directly. In the invariant resistive wall problem only one nonlinear scalar speed per implicit stage remains after eliminating age, U and the field at fixed d. Changes of frame, measure or support would require additional terms.

**M** uses Uₘ=Uₙ+hVₘ/2, U₁=Uₙ+hVₘ in the elastic slab. Evaluate θ(s)=θₙ exp(−x)+s(1−exp(−x))/x with x=s|Vₘ|/Dc at h/2 and h from one parent, using the continuous limit at zero. Recompute V₁ by inversion at U₁, Δ₁ and θ₁ and recover the endpoint fields. **TR** starts with the instantaneous rate at the switch and uses γ=2−√2, α=γ/2, b=1/[2(2−γ)]. The first stage uses αh(kₙ+kγ), the final increment h[b(kₙ+kγ)+αk₁] on both slip and age. No phase rate enters either method. Intermediate equilibrium constrains subsequent damage. At intact d, F=0, F′=24 and Y=24(t−f)²/(2G). The uniform free-row derivative at onset is 504 Pa per unit d. One-sided projected derivatives with respect to trial shear are 0 and −.002 Pa⁻¹. The tests include these switches and zero mobile fraction.

### Power and the discrete ledger

Contract the bulk equation with τ and the local shear equation with Ga/H. Differentiating Ga²/(2H) gives the additional −Y ḋ. Summation using weak equilibrium and consistent curve work leaves

~~~text
T Δ̇ = Ḃ + Ṡ + Γ̇ + fV + 2ω(B+S) − Rᵀḋ
B = ∫τ:τ/(4G) dz,       S = ∫Ga²/(2H) dz
Γ = Kf [massᵀd + dᵀKd/2].
~~~

S vanishes in intact rock. B includes the flanks and, for plane strain, zz. The face contribution to Γ is Kf ℓ²Σ(90[d]²/Δz−(d′₋+d′₊)[d]). Rᵀδd is recorded separately. At fixed d the two elastic terms reduce together to G[(Δ−U)²/L+U²/J]/2. The spring fraction of the second term is ∫Hp² dz/J. The remainder belongs to the bulk stress fluctuations.

Report signed residual W−δ(B+S+Γ)−D. Integrate D directly from fV and both viscous powers. At fixed d expand quadratic storage at the final weighted increment and subtract it from the weighted stage gradients dotted with k. The residual is h²/2 times Σᵢⱼ(bᵢAᵢⱼ+bⱼAⱼᵢ−bᵢbⱼ) kᵢᵀE″kⱼ. Both U and Δ enter that Hessian. Maximum disagreement 2.50×10⁻¹⁶ J/m² on fixed steps. M gives zero to roundoff. A negative value can mean overestimated friction work.

## 2 · Elastic tests

Ramp u to 3 over 1 s. Fork into U and Δ control using actual Δend. Unload to half over 1 s, then hold for 1 s. For each of 12 mesh and ramp pairs, test one and two unload steps plus a directly equilibrated entry, and 4, 8 and 16 hold steps. The identical rate-independent equations allow shared prefixes. **All 216 combinations gave zero integrated local change and zero line travel** at the reported precision, below 1 pm each. No failed retention. The first and final growth endpoints have zero constitutive defect in the reduced evaluation. At six increments the old reflection already gives .003468 engineering shear error on step one and .029630 at the end.

| Central cells | End T (Pa) | J (m) | Max point deviation from T (Pa) |
|---:|---:|---:|---:|
|128|25.804228|116.260018|4.4262|
|1,024|23.362296|128.412034|.18215|
|2,048|23.359916|128.425119|.04801|
|4,096|23.359765|128.425948|.01216|

The coarse section can be quiet while spatially inaccurate. The sum of the 1,024 and 4,096 changes from 2,048 is .00254 Pa in T and .01392 m in J. These are empirical sensitivities. All 12 comparisons to the archive agree within 9.56×10⁻¹³ Pa and 5.24×10⁻¹² m. Worst projected residual 4.24×10⁻¹⁰, raw free row 5.70×10⁻¹³ J/m², wrong sign zero, stress moment 2.56×10⁻¹⁵ Pa. Summed absolute obstacle work ≤3.51×10⁻¹⁴ J/m².

**Assembled FE check.** Independently mesh the flanks and share Q2 displacement nodes. Solve DᵀWt=0 on interior nodes for t=G(τₙ:P/G+aₙ+Dw)/(1+H₁). Set the upper wall increment or use the last row for the U integral. Across 16 first, last and first-hold comparisons, largest stress discrepancy 1.12×10⁻¹² Pa on the first step, site 55127 on 4,096 cells. Largest a discrepancy 1.99×10⁻¹⁵ at site 32807 on the last step. Maximum work difference 1.44×10⁻¹⁷ J/m². Indices start at zero.

**Tangent.** Two phase directions on the free set plus opening an intact edge coefficient, with forward differences at binding rows. Direct subtraction of large DG residuals gave a worst 1.98×10⁻⁸ J/m² at perturbation 10⁻⁶, folded wall-hold row 6071 on 4,096 cells. Repeating with the linear surface increment and differenced nonlinear drives gave 3.36×10⁻¹² there. At 10⁻⁵ the worst increment error was 8.90×10⁻¹² on the first 128-cell step, row 191. Dropping the reaction derivative gave 1.32 there. Both direct and increment measurements are retained.

| Ramp steps | Endpoint trapezoid | Simpson plus host | Old midpoint | Newton corrections |
|---:|---:|---:|---:|---:|
|6|+4.279e−5|+5.384e−8|−3.022e−5|7|
|12|+1.070e−5|+3.464e−9|−5.936e−6|13|
|24|+2.675e−6|+2.052e−10|−1.375e−6|26|
|48|+6.688e−7|−4.714e−13|−3.367e−7|52|
|96|+1.672e−7|−1.336e−11|−8.376e−8|148|

Residuals in J/m², 2,048 cells. Trapezoidal T dΔ converges at order two. Simpson on T dU plus L δ(T²)/(2G) starts near fourth order and becomes sensitive to the discrete solve. Do not infer exact work. The first and last endpoint runs took .47 and 3.24 s locally.

**Incompatible controls.** The old six-step wall case gives −88.02171 nm signed and 77.91606 μm absolute local first change. Excess energy 7.86441×10⁻⁶ J/m² persists. One θ=.75 hold removes 8/9, inducing −29.34 nm net slip in four steps. Separately, ±.01 strain in two adjacent equal cells preserves the integral and weak balance while adding 2.92392×10⁻⁷ J/m². Reflection preserves that excess with 4.883 μm of local motion and negligible net slip. No checkpoint conversion is implied.

## 3 · Evolving station state

Use f=250,000 V in Pa or the existing signed A with compression 200 Pa, μ₀=.06, direct effect .015, evolution effect .01, V₀=.0001 m/s, Dc=.001 m, no damping. The preexisting signed station starts at 10 s. At fixed d the stage equation is

~~~text
G[(Δ−U)/L − U/J] = f(V,θ)
f = 3 asinh[(V/.0002) exp((.06+.01 ln(.1 θ))/.015)] Pa.
~~~

Solve in V by bracketing between zero and the zero-strength speed. The endpoint law uses the actual updated age. A uniform signed load depends on the line integral. Local q can take both signs during growth. Neither its absolute integral nor the endpoint rate replaces the quadrature of station speed. At fixed profile a=(Hp/J)U, so local absolute quadrature is ∫|Hp/J| dz times weighted absolute speed. A separate column integrates absolute increments. The original J and wall controls use a compatible shape at that J to isolate the integrators.

**Independent references.** The dashpot time constant is 250000/[G(1/L+1/J)], about .1245 s. For wall slope w the particular solution is J(Δ−wτ)/(L+J). The transient decays as exp(−t/τ). Radau with explicitly inverted resistance differs by ≤7.80×10⁻¹⁶ m from that solution. For signed A, changing relative tolerance from 10⁻⁹ to 10⁻¹¹ changed travel by ≤1.18×10⁻¹⁶ m, friction work by ≤3.44×10⁻¹⁴ J/m² and age by ≤1.58×10⁻¹⁰ s. Comparing 20 common-entry and 40 paired records with the independent archive gives differences ≤5.64×10⁻¹⁸ m travel, 7.22×10⁻¹⁶ J/m² work and 1.51×10⁻¹³ s age.

### Sharp start

Original J=128.92169886552686 m, Δend=.00301989515566147 m. The identical signed hold entry has U=.0015125013121106894 m and θ=1.9253445841168995 s. Positive and negative columns give magnitudes. Variation is Σ|δU|. Travel and variation are in μm, friction work and residual in μJ/m².

| Method | Steps | Positive | Negative | Travel | Variation | Friction work | Residual | Final age (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Reference|adaptive|0|8.382154|8.382154|8.382154|70.61750|≈0|2.90877003|
|M|4|2.13711|10.52665|12.66376|12.66376|70.61752|≈0|2.89897707|
|M|64|0|8.38246|8.38246|8.38246|70.61750|≈0|2.90879027|
|M|1,024|0|8.38216|8.38216|8.38216|70.61750|≈0|2.90877018|
|TR|4|129.15376|137.53199|266.68575|20.39060|4213.57676|−4142.95932|2.44074584|
|TR|64|0|8.38717|8.38717|8.38717|140.20994|−69.59242|2.90919609|
|TR|1,024|0|8.38216|8.38216|8.38216|70.89841|−.28091|2.90877046|

The first disagreement is visible immediately. At four steps M's first mean is −42.107 μm/s and its instantaneous endpoint is +20.122 μm/s. TR gives −50.364 and +98.562 μm/s. TR's four-step net is −8.37822 μm despite excessive weighted travel. Its initial rate receives finite quadrature weight during very fast relaxation. On the new compatible common-entry control TR needs further refinement. Its friction-work relative error is .0238% at 4,096 and .00589% at 8,192 steps.

**Isolate the unload.** Starting at the original ramp end, four unload and four hold steps give M +8.32368 μm net during the hold, 12.56919 μm travel and 2.869154 s final age. At 16 steps per interval travel falls to 2.11122 μm. The common-entry 16-step value is 8.38510 μm. Unload accuracy matters even for a nearly constant final slip. Fixed-count tables vary unload with a 1,024-step hold, vary hold from the common entry, and refine both. The largest scalar balance error is 5.12×10⁻¹³ Pa.

### Compatible growth and reversal

For all five ramp counts on both resolved meshes solve the obstacle at the actual M or TR stage and end loads, V=.0006 m/s. Use each law's own end traction and wall. In the uniform case the effective reaction separates from resistance. Compare ∫T dU+L δ(T²)/(2G) at the method's stages with changes of all three storages and ∫fV dt. At 2,048 cells and six steps M ends at age 6.24009697 s and T=39.792068 Pa, TR at 6.23897638 s and 39.791709 Pa. At 96 steps TR age error is −4.34×10⁻⁶ s. Work errors decrease at order two, from approximately −2.14×10⁻⁵ to −8.36×10⁻⁸ J/m² for M and +2.08×10⁻⁵ to +8.11×10⁻⁸ for TR. Maximum local compatibility error 3.26×10⁻¹⁹. All projected gradients were below 5×10⁻¹⁰.

**Prescribed freezing is consequential.** At fixed d the drive scales with U². The maximum |U| over the parent, stages and endpoints gives the worst retention test on that discrete path. Of 200 new paired unloads 130 fail it. All 16 adaptive unloads across both profiles and laws fail. Every sampled hold passes in these scalar sweeps. A coarse method can miss the increase entirely. For the compatible 2,048-cell signed path the refined frozen calculation reaches a negative center row of −9.77×10⁻⁶ J/m². Even after the wall reverses, positive line velocity continues.

**Test with growth enabled privately.** For the first 1/1024 s of signed unloading, alternate the implicit speed equation with a fresh physical obstacle solve at its U, always from the appropriate lower bound. Require equilibrium with the updated J to 10⁻¹⁰ Pa. First failure on 1,024 cells, M, U=.00300016091358 m, interpolated static guess. After 60 evaluations a lower row 1940 still gave −3.24845×10⁻⁷ J/m² while free rows passed. Starting at the accepted phase solved that same trial in two corrections. The failed trace is preserved.

Independently tabulate the increasing equilibrium reaction in slip, interpolate it cubically, integrate the inverted ODE with DOP853 and split at the zero-speed event. Solve again at the actual peak, then use Radau and verify retention on the decreasing branch. At 2,048 cells the peak is .500374 μm above the ramp end after 5.124675 ms. Maximum damage increases by 6.20×10⁻⁵ and J reaches 128.692146 m. Doubling the table intervals from 8 to 16 and tightening the tolerance changed the reversal time by less than 10⁻¹⁴ s. Changing from 1,024 to 2,048 cells changed it by 6.7 ns. The reaction at the peak differs from the interpolation by 5.3×10⁻¹¹ Pa. The resulting hold gives 8.382093 μm, 70.61696 μJ/m² and 2.90878321 s. These numbers describe this monotone branch only.

| First 1/1024 s | Travel (nm) | Friction work (μJ/m²) |
|---|---:|---:|
|Independent|334.68268|4.995472|
|M, 1 step|323.34797|4.7366|
|M, 32 steps|334.67157|4.995212|
|TR, 1 step|357.39419|5.4678|
|TR, 32 steps|334.70387|4.995917|

The 2,048-cell nested trajectories pass the .1% doubling test at 16 M or 32 TR substeps. This check includes local absolute shear, damage, work and age. Actual friction-work errors .0209% and .00890%. The short growing comparison and split ODE reference give evidence beyond prescribed freezing. A general unconstrained time path in ASPECT remains open.

### Cost and reversibility

For each scalar attempt compute a full step and two half steps from equal immutable parents. Check positivity, stage balance, signed increments, both travel directions, age, external and friction work and the work residual. Accept only the half-step pair. Stop at loading switches. The controller uses interval scales and a tighter displacement scale during signed unloading to protect the sharp entry. Relative targets for travel and friction work were .1% then .01%, age 10⁻⁵ then 10⁻⁶. Both methods pass at both budgets against the independent signed references. The controller is a private accuracy experiment. Free-growth failures remain flagged on the frozen controls.

For matched cost take the maximum of the travel and work relative errors and 100 times the age relative error over **both** signed intervals after the compatible ramp. Sweep local budgets, pair similar measured errors and time three repetitions. The matching budgets are .001 for M and .0001 for TR.

| Method | Measured score | Accepted half steps | Rejected attempts | Implicit scalar solves | Residual calls | Median seconds |
|---|---:|---:|---:|---:|---:|---:|
|M|1.400e−5|1,752|20|2,688|45,926|.093|
|TR|1.434e−5|5,792|27|17,538|309,657|.630|

These are stationary scalar costs with trial and error estimation included. M also uses one explicit endpoint inversion per trial. The comparison excludes FE solves and reference generation. Full-system production cost cannot be inferred from these times. An overlong TR trial from positive age is rejected. On the sharp hold the .25 s trial fails the local test. Recomputing the shorter accepted substep from the untouched parent gives an identical clean result. Serializing U, age and wall and continuing also gives identical states. The real C++ probe discards a separate trial law copy. The full Simulator restart is a different test below.

### Finite Maxwell check

Homogeneous plane strain, d=.2, fixed walls, η=G/ω, dashpot resistance. Let z=2Z:P, F=H/(1+H), z₀=.0004. The three normal components start at (.0002,−.00007,−.00013) and relax exponentially. With k=G/(250000 LF), z=z₀ exp(−ωt) and U=exp(−ωt)[LFz₀+(U₀−LFz₀)exp(−kt)]. Test U₀=LFz₀ and .75 LFz₀. For the balanced initial value V=0 despite decreasing U. The integrated q moment δU+ωhΣbᵢUᵢ matches weighted speed to 3.59×10⁻¹⁹ m.

At ω=1 s⁻¹ the maximum absolute z or U errors decrease at order two on refinement, with final z errors 1.87×10⁻¹⁰ for M and 9.08×10⁻¹¹ for TR at 256 steps. Both converge to friction work .00202247 J/m² in the unbalanced case. At hω=100 the measured homogeneous amplification is −.960784 for M and −.044059 for TR versus exp(−100). TR tends to zero but the one-step unbalanced energy residual is −4.914 J/m². M closes the quadratic budget even while nearly reversing the state. The imaginary-axis TR magnitude test also passes. Neither scheme should take unresolved relaxation steps on the strength of its energy or stability property alone.

## 4 · Actual operators and published history

### C++ endpoint replay

The ordinary Simulator enters the cohesive solve through `advance_step`. Bulk gather evaluates zero-resistance `CohesiveMaxwell::response` at native points, accumulating the free rate and F/(GBhₘ) against the curve feet with hₘ half the step and B the Maxwell relaxation factor. The curve solve uses the consistent mass and resistance moments. `assemble_bulk_response` evaluates the resisted point and currently calls `MaxwellStageCoefficients::endpoint` on both tensors. That function reflects about the stage. `finish_endpoint_recovery` forms the signed line history and checks the projected increment. The material stages a transported trial. Only `accept_endpoint` publishes that trial and advances each frictional station from interpolated rates. A candidate must keep stage rates for integration separate from endpoint rates for prediction, and must avoid a second age update.

In the private initialization postprocessor, 14 cases on each of one and two ranks exercise the actual fracture rows, degradation, constitutive response, projection, mass, signed resistance solve and work pair. Both ranks contribute. The inputs are from the independent 128-cell Q2 solution. For elastic M, use the half increment and half duration to obtain the midpoint, solve the line equation and advance a trial copy of station age once. Evaluate its endpoint traction at the independently supplied instantaneous speed with duration zero. At full displacement increment and full duration the elastic point response gives the algebraic endpoint and the mean local rate. Use the endpoint phase, its physical upper bound and preceding stage lower bound. A reflected-strain negative control misses by up to .00444. The C++ replay checks a supplied end speed and displacement. It does not solve a new global endpoint system in ASPECT.

| Largest error over 28 cases | Value |
|---|---:|
|Physical phase row, signed first unload|4.67×10⁻¹³ J/m²|
|Projected phase gradient, elastic last load|5.98×10⁻¹¹|
|Endpoint stress, signed last load|4.12×10⁻¹¹ Pa|
|Endpoint engineering shear|1.37×10⁻¹⁶|
|Projected mean speed|8.46×10⁻¹⁸ m/s|
|Line resistance|3.13×10⁻¹³ Pa|
|Station age|8.89×10⁻¹⁵ s|
|Paired friction power|2.05×10⁻¹⁶ W/m²|

### Full frozen Simulator

The private Release executable records the source and receiving fields at identical native sites on both legs. The provider injects the original Stage 9C or new compatible Q2 unloading endpoint at step zero. The solver then takes two .25 s frozen steps in the 2×256 box. The stationary control uses zero transport duration and keeps native stress. Projection alone uses zero duration but ordinary DG stress injection and recovery. Normal publication uses both actual half-step transports. All retain the production midpoint mechanics. The original second normal step export is byte-identical to Stage 9C.

| Parent and path | First raw δU (nm) | Second raw δU (nm) | Second accepted δU (nm) | First ∫abs(δa) dz (nm) |
|---|---:|---:|---:|---:|
|Original, stationary|−5.092140|+5.092140|+5.092140|22,266.85|
|Original, projection only|−5.092143|+5.092137|+5.092137|22,265.92|
|Original, normal|−5.092143|+4.459171|−169.186376|22,265.92|
|Compatible, stationary|<10⁻⁹|<10⁻⁹|<10⁻⁹|<10⁻⁹|
|Compatible, projection only|−.00000256|−.00000346|−.00000346|3.81924|
|Compatible, normal|−.00000256|−.00000346|−.00000346|3.81924|

**First incompatible operation on the compatible path.** Native stress is not generally DGQ2. Projecting t while retaining a changes stress by up to .85345 Pa on 128 cells. Both zero-velocity legs preserve A and the inventories. The projected stress itself round-trips to about 10⁻¹³ Pa, but the first mechanical evaluation sees incompatible variables. With zero Newton corrections it predicts δa=2(Ht_projected/G−a)/(1+H). An independent L² projection gives 3.81924025 nm local variation and −2.56052×10⁻¹⁵ m net, reproducing the observation. Projecting the first outgoing stress removes 1.185×10⁻⁹ J/m² of bulk storage. The two-step local total is 7.616 nm. Separate projection calculations give two-step totals 17.27, 2.162 and .270 pm on 1,024, 2,048 and 4,096 cells. The last clears 1 pm for two steps only. No fine-grid full Simulator claim follows.

**First moving discrepancy.** On the original second step, measured incoming transport, raw mechanical increment and outgoing transport are −86.84876, +4.45917 and −86.79679 nm. Their sum explains the −169.18638 nm accepted change. The two normalized Q1 moments agree to rounding on each leg. The signed inventory increases only 4.45855 nm. Absolute inventory grows 22.26769 μm. Across all cases the three-part ledger closes within 3.02×10⁻²¹ m.

The curve length and quadrature measure are fixed. Peak tangential velocity is 12.046 μm/s and peak transverse velocity below 7×10⁻¹⁴ m/s. The signed volume correction per leg is below 10⁻²² m. Boundary composition and incoming cohesive strain are zero. Integrate the departing strips independently using the old velocity trace, extrapolated native polynomials, four points through the strip and 8 to 128 points per transverse cell. Direct shear exchange at order 128 predicts −90.02339 and −90.02246 nm. Last quadrature change below .0012 nm. This estimate assumes invariant translation over a leg. Along-strike speed spread below 1.84×10⁻¹² m/s supports it. **Most of the change is genuine outflow.** The remaining differences of +3.175 and +3.226 nm exceed that quadrature change.

| Measured reconstruction contribution (nm) | Incoming | Outgoing |
|---|---:|---:|
|Change of F acting on source a/F|−.2713|−.2774|
|DG increment of mobile shear times arriving F|−90.1234|−90.1158|
|Native remainder times arriving F|≈0|+.00063|
|Remaining change after plane projection and conjugate bound|+3.5459|+3.5958|

The integral of F falls by 10.115 and 10.171 nm. Positive phase support measured at the sites grows by .00781 and .00586 m even while integrated phase decreases. The most negative independently reconstructed frozen raw phase rows at the second transported midpoint are −1.403×10⁻⁴ J/m for the original elastic parent and −9.91×10⁻⁵ J/m for the signed parent. These are two-dimensional rows per out-of-plane length. Both fail the hypothetical free-growth test. Motionless controls pass it.

The signed inventory has a distinct sampling error. A .125 s departure strip is only about 1.54 μm wide. The nearest native site is 155.12 μm from the side. No departing characteristic at those sites sees the zero exterior. Direct strip integration predicts about **+29.32 nm** signed inventory change per leg from loss of negative inventory. Native pullback gives effectively zero on entry and −.00063 nm on exit. This is a boundary-resolution finding for the chosen Eulerian integral. It is separate from material station travel and from a front moving along strike.

**Acceptance tests.** The signed Simulator control publishes age 2.12413046 s and then 2.35600230 s, agreeing with one aging update at each actual rate. Original elastic, compatible elastic and signed restart exports all match their uninterrupted second step byte for byte. These are injected frozen histories. Neither candidate performed production growth or a full production retry. The private rejected trials and normal restart tests cover different links.

**Review decision.** Endpoint compatibility, quiet stationary mechanics, refined short coupled growth, measured work convergence and reversible private trials pass. Consistent publication across projection and transport remains open. First isolate a compatible stress and strain representation and its energy accounting. Any transfer change needs its own review. Preserve the separate Stage 10B spatial-transfer question.
