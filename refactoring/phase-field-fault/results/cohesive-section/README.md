# Stage 9B · Elastic cohesive section

**The centered DGQ2 section follows the finite elastic branch under prescribed recoverable slip.** All ten specified states pass the accuracy targets at 2,048 cells, including the narrowest test. The shear distribution changes much faster than the damage profile. Even with exact isostress, a model that apportions the positive slip increment by the current positive compliance alone misses local unloading.

**Recommendation.** Keep the production growth freeze. For a reduced history with normalized compliance χ=H/∫H, retain the change of shape in δa=χ δU+U δχ, or evolve local shear. Test any proposed transient from compatible equilibrium with an explicit load history. The equilibrium evidence does not select the post-cohesive law or qualify a time integrator.

![Stationary FE section, wall curves, work and redistribution](section.png)

*Middle width, ℓ=31.25 mm. A shows reaction against integrated shear, with independent finite continuum values and the retained-damage return line. B adds intact elastic host displacement. Dotted segments are the intact response. Increasing U first decreases the long slab's wall offset. C compares trapezoidal work with surface plus spring energy. D shows dimensionless engineering shear, its first crossover (vertical dots), unloading (shading) and phase on a wider axis. All curves stop before complete damage. Reproduction commands and the data map are in the companion run record.*

## 1 · Test FE equilibrium

The test uses the static simple-shear plane of the brief, uniform along strike. G=10⁶ Pa, GII=1 J/m², c=1000 Pa and Lc=1 m. There is no imposed wall force, viscosity, transport, friction, pressure work, body force, rotation or evolving geometry. U is recoverable slip in metres, u=cU/GII, r=t/c, x=z/ℓ and D=max d. Here u has the numerical value of U in mm. Phase is zero at ±4ℓ. Reflection imposes symmetry only. There is no width, center value or external center reaction. The pre-comparison contract gives the physical residual and its derivative.

* On each open cell use a quadratic Bernstein basis, both traces at a face, symmetric interior penalty and eight Gauss points. Fold the full rows for the solve and verify **all original rows**. Kf=3GII/(8ℓ), m=2GKf/c². Eliminate a by minimizing Ga²/(2H) with U=∫a dz. H=m d(1+d)/(1−d)² and t=GU/∫H. At d=0 set a=0 exactly and use Y=m t²/(2G). Traction is the uniform reaction. This is the exact elastic limit.
* The bound is the last accepted coefficient vector. On free rows require R=0, at the lower bound R≥0. Stop strictly below 1. The projected test is d−clip(d−R/(Kf M),lower,1), with M=∫N dz. Only exterior wall rows are prescribed. During iteration a positive diagonally scaled residual step classifies the free set. A sparse bordered Newton solve includes δt=−t δ∫H/∫H. Shorten a correction before reaching 1 and project onto the lower bound. No step publishes a failed iterate.
* Centered derivative actions at perturbation 10⁻⁵ gave maximum absolute errors 1.33×10⁻¹¹ before continuation and 1.56×10⁻¹¹ J/m² on four loaded states. Freezing the reaction gave errors 0.0159–0.0651 and 0.192–4.86, respectively. The initial derivative checks preceded interpretation of failed starts.
* At first load the true lower bound is zero. A compact polynomial guess proportional to [1−(x/w)²]₊² gets six amplitude updates by t/c₀, with c₀=√(2GKf/m) from the intact drive. Above 512 cells, interpolate only this first solved 128-cell guess. Widths w=1.4 and 1.9 give the same resolved branch. Subsequent guesses extrapolate the last two accepted states in u. No continuum solution enters the FE iterations.
* **Failed guesses retained.** With the original unscaled w=1.4 guess, u=.05 converged. Reuse at .10 doubled the reaction to 1894.966 Pa on 128 cells. Intact row 1 had R=−.0202414 J/m², projected error 1. The active set opened intact exterior rows, then returned to the same state after five iterations. Reuse failed on all four initial grids. An unscaled broad w=2.1 start also failed, as did the smaller initial .025 step on 64 cells. Scaling only the guess and using secant prediction removed these failures without altering the obstacle, equations or tests. This gives evidence for a particular branch and initialization. It does not establish convergence from arbitrary guesses or global minimality.
* All 1,999 accepted steps of the 15 main paths passed the original-row checks with no retries. Worst projected error 4.67×10⁻¹⁰, free and center errors ≤5.97×10⁻¹² J/m², minimum lower reaction +4.76×10⁻⁸ J/m². No coefficient decreased. On the primary path, cumulative ∑Rₖ·(dₖ−dₖ₋₁)=+1.54×10⁻¹³ J/m², sum of absolute products 3.07×10⁻¹². Bound rows do zero work. Across paths the latter sum stayed below 1.21×10⁻¹¹.
* External work uses actual ΔU and endpoint-average traction, starting with the one-sided virgin reaction c₀. Storage is integrated separately as ∫Ga²/(2H) over positive support and Kf∫(d+ℓ²d_z²) dz plus Kfℓ²∑[90[d]²/Δz−(d′₋+d′₊)[d]], with [d]=d₋−d₊. This agrees with the matrix quadratic form. No host storage enters fixed-U work.

### Finite states and accuracy

Primary full grid Δz/ℓ=0.00390625, continuation cap .025. The column ρ is Δz/[ℓ(1−D)], x₅₀ encloses half the integrated shear in |x|≤x₅₀. Energies and work per area are in J/m². The last column is the finite continuum work.

| u | D | r | ρ | x₅₀ | Surface | Spring | Work | Continuum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|.05|.035736|.947483|.0041|.469693|.024979|.023687|.048671|.048666|
|.20|.132649|.814980|.0045|.439518|.098945|.081498|.180460|.180443|
|.50|.293777|.620886|.0055|.383671|.238799|.155221|.394050|.394020|
|1|.502382|.405981|.0078|.299571|.443766|.202991|.646796|.646756|
|1.8|.743656|.194130|.0152|.180100|.704599|.174717|.879363|.879316|
|2.4|.873737|.092241|.0309|.100070|.852687|.110689|.963425|.963375|
|2.55|.900527|.072155|.0393|.081406|.883683|.091998|.975731|.975681|
|2.87|.950156|.035693|.0784|.043874|.941488|.051219|.992759|.992707|
|3.05|.973284|.019019|.1462|.024596|.968584|.029004|.997641|.997588|
|3.20|.989422|.007500|.3693|.010147|.987547|.012000|.999601|.999547|

**Continuum comparison only.** After solving, substitute d=D cos²θ into P=d−r²H/m with r=(1−D)/√(1+D). Then dx/dθ=2√(1+D)(1−d)/√(3−D−(1+D)d). Invert the integrated slip for D at each measured u. The 96 and 192 point rules agree within 3×10⁻¹⁴ in r, x₅₀ and work. The independent continuum ledger 1.5∫P dx+ru over one half agrees with the two-sided surface plus ru/2. The supplied companion also passes. These quadratures are predictions, separate from the FE data.

The estimates below sum absolute changes from the primary case to 1,024 and 4,096 cells, a center inside a cell (2,049), order 12, step caps .05 and .0125, the second start and the continuum order change, plus 10⁻¹². These are empirical sensitivity estimates, without an assumed convergence order. Entries are maxima over the ten loads. Mesh and step columns show the two changes separately.

| Observable | Error | Mesh 1024 / 4096 | Shifted center | Quadrature | Steps .05 / .0125 | Start | Summed estimate |
|---|---:|---:|---:|---:|---:|---:|---:|
| r |2.83e−6|4.87e−5 / 2.65e−6|1.49e−8|3.8e−15|1.19e−11 / 1.16e−11|3.9e−15|5.14e−5|
| Work |5.40e−5|1.73e−6 / 1.04e−7|1.76e−9|1.5e−15|1.61e−4 / 4.04e−5|1.0e−15|2.04e−4|
| Surface + spring |1.05e−7|1.64e−6 / 9.77e−8|1.90e−10|1.2e−16|0 / 0|1.2e−16|1.73e−6|
| x₅₀ |4.34e−6|7.09e−5 / 4.08e−6|4.82e−7|3.7e−15|6.91e−12 / 5.96e−12|9.5e−15|7.53e−5|

**Pass.** Both r and work clear .01 absolute. Maximum relative radius error .043%, estimate .742%, below 5% even at u=3.2. D error ≤4.0×10⁻⁶ with estimate 7.34×10⁻⁵. Separate surface and spring errors ≤4.52×10⁻⁶, estimates ≤8.21×10⁻⁵. The peak is found from both traces and any interior polynomial maximum. Its location stays within 1.2×10⁻¹⁶ of zero in x under the grid shift.

At u=3.2 the finite continuum value is .999546736. Missing work to one is .000453264. FE storage gives .000453160 missing. Trapezoidal work gives .000399343 missing, improving to .000439701 at cap .0125. The work-storage discrepancy falls from 2.15×10⁻⁴ to 5.38×10⁻⁵ to 1.35×10⁻⁵ as the cap halves. **The limits** u→3π/(2√2)=3.332162 and W→1 are consistent with the trend and the companion integration. They remain analytical endpoints. No FE state at d=1 or beyond was tested.

### Where resolution fails

For x₅₀ integrate the solved shear with order 20, locate the first quartile of the full distribution and split the cut cell. The following errors are relative to the continuum at fixed u. Bold cases fail the radius target.

| Cells | Δz/ℓ | ρ at 3.2 | x₅₀ at 3.2 | Error at 2.87 | At 3.05 | At 3.2 |
|---:|---:|---:|---:|---:|---:|---:|
|64|.125|30.58|.004642|**14.32%**|**28.31%**|**54.24%**|
|128|.0625|4.434|.015306|2.63%|**16.57%**|**50.91%**|
|256|.03125|2.306|.013730|.15%|2.67%|**35.37%**|
|512|.015625|1.362|.011116|.008%|.16%|**9.60%**|
|1024|.0078125|.734|.010218|.001%|.008%|.74%|
|2048|.00390625|.369|.010147|<.001%|.001%|.043%|
|4096|.001953125|.185|.010143|<.001%|<.001%|.003%|

**Two distinct errors.** Reintegrating the final 64-cell order-8 field at its original reaction changes u by +.0704221 at order 80 and changes center row 96 by .06511 J/m². Orders 40 and 80 agree to 10⁻¹⁰. The order-12 solve on that grid required one bisection at u=3.15 and its final frozen defect is +.08504. The reported coarse radii are diagnostic only. At 128 cells the order-12 slip defect is below 10⁻¹³ while the radius still misses by about half. Thus accurate quadrature alone cannot repair the spatial representation. At 2,048 cells the order-80 change is 2.0×10⁻¹⁴ in u and 1.7×10⁻¹⁵ J/m² in the largest row. Monitor both Δz/ℓ and resolution of ℓ(1−D).

### Matched peaks, support and local unloading

**Pass.** Bracket each peak on each computed path, then repeat fixed-U solves from the same preceding lower bound, varying only U to find the target. Each main bracket took six evaluations, from u=2.525 and 2.85 respectively. Both final center residual magnitudes are below 2×10⁻¹⁵ J/m². The comparison uncertainties use the same FE changes as above plus 10⁻⁸ for reference rounding.

| D | u FE / reference | r FE / reference | x₅₀ FE / reference | ρ | Surface | Spring | Incremental work |
|---:|---:|---:|---:|---:|---:|---:|---:|
|.90|2.54692362 / 2.54692356|.072547617 / .072547625|.081782449 / .08178244|.03906|.88307139|.09238662|.97550876|
|.95|2.86887745 / 2.86887735|.035805741 / .035805744|.043998644 / .04399864|.07813|.94130588|.05136114|.99271917|

Estimated changes are below 1.38×10⁻⁶ in u, 6.4×10⁻⁸ in r, 1.20×10⁻⁷ in x₅₀ and .00020 in work. Half-slip radii in the middle section are 2.556 and 1.375 mm. In contrast the integrated phase ∫d dx rises from 1.300611 to 1.323556. Over the ten finite states the maximum moment error is 7.05×10⁻⁷, estimate 1.26×10⁻⁵.

Support is half the total length of open cells with at least one strictly positive coefficient, in x. The maximum jump is the largest absolute difference of interior face traces. On the primary grid the half-support reads 2.000 at both matched peaks and the jumps are 7.20×10⁻⁹ and 1.85×10⁻⁸, respectively. Continuum B=1.998692 and 1.999680. Across the ten loads the largest support error is .00252 with estimated sensitivity .00871. **Unresolved** at this grid scale are the minute edge advance and any secondary positive shear change near that edge. A finer or shifted grid detects at most 1.2×10⁻¹⁰ positive slip beyond the principal loss region. No inference about the sign at every outer point is needed.

Integrate the difference in shear at fixed z over both sides, splitting sign changes within cells. The inner region ends at the first change to unloading. The outer integral retains both signs. Gains are given in units of GII/c=1 mm.

| Quantity | FE | Companion | Change estimate |
|---|---:|---:|---:|
| First crossover in x |.076251521|.076251498|6.40e−7|
| Inner gain |+.751716336|+.751716278|8.35e−7|
| Outer change |−.429762502|−.429762485|9.44e−7|
| Net |+.321953833|+.321953794|1.15e−6|

The net differs from the actual slip increase by 1.6×10⁻¹⁵ or less on the primary grid. At the center, a increases from .297735 to .636769. At z=3.125 mm, d increases from .861861 to .891057 while a falls from .146415 to .122003. At z=7.8125 mm, a falls from .035879 to .020204. Thus the loss is physical within the static model. Over the ten sampled profiles the largest absolute point discrepancies from the first integral are 4.0×10⁻⁶ in d and .00122 in a.

**Width control passes.** Repeating the entire branch at ℓ=1/16 and 1/64 m with m=12 and 48 gives identical normalized observables at the sampled slips and peaks to printed precision. The middle case has m=24. With m incorrectly left at 24 on doubling ℓ, c₀ falls to 707.107 Pa. At u=.05 the wrong r=.680482 versus .947483. The wrong path agrees with r=(1−D)/√(2(1+D)) to 10⁻⁵. This deliberately fails the nominal calibration comparison.

**Retained-damage control passes.** Unload from u=1.8 to zero in four equal decrements, then reverse them. On 512, 1,024 and 2,048 cells the obstacle kept all coefficients exactly fixed with zero obstacle work. The middle-width primary path follows r/u=.107849876, including proportional return to the previous maximum. It recovers .17471680 J/m² (mesh change below 5×10⁻⁸), retains .70459889 J/m² of surface energy and closes the loop within 10⁻¹⁵ J/m². At zero slip the radius is undefined.

## 2 · Actual C++ operators

**Pass for static replay.** A private initialization postprocessor on an 8×128 Cartesian DGQ2 box (width and height .25 m) reads six 128-cell states at u=.05, 1, 1.8, 2.55, 2.87 and 3.2. The ordinary ASPECT postprocessor call supplies FE and MPI access. The probe calls FractureRows for the original surface rows and energy change. It uses the actual straight MaterialFaultTrace projection at 2×8 points per cell and CohesiveMaxwell for stress, shear, drive and spring storage. Test code integrates the resulting Y against each Bernstein test and checks every unreplaced row and projection against the independent one-dimensional field. Each transverse row occurs 24 times. Remove its strike factor .25/24 and restore Kf for the physical row comparison.

With P₁₂=P₂₁=½ the compatible parent has σ=2tP and A=aP, hence 2A:P=a. Zero strain increment and resistance, η=∞ and API half-duration .25 give parent weight exactly 1. The local force is (1+H)t. The stage must preserve stress and a, give zero rate and Y=H′t²/(2G) including at d=0. Geometry covers the full box. At every point positive parent and returned shear coincide with positive phase. Intact shear and its energy are zero. The same support length and full area are recovered independently.

Maximum over one and two MPI ranks, 9,216 owned rows per complete case, 110,592 row comparisons in all. Surface and loaded errors ≤4.37×10⁻¹³ J/m², projected difference ≤5.59×10⁻¹¹, actual projected maximum 1.01×10⁻¹⁰ or smaller. Face contributions reach 8.80×10⁻⁵ J/m² in magnitude. Energy error ≤9.66×10⁻¹³ J/m², change error ≤1.66×10⁻¹³, spring error ≤1.06×10⁻¹⁵, slip error ≤6.73×10⁻¹⁷ m. Stress error ≤6.03×10⁻¹³ Pa, shear error ≤1.12×10⁻¹⁶, rate ≤1.70×10⁻¹⁸ s⁻¹ and |δY|/(1 Pa+Y)≤8.95×10⁻¹⁵. These meet the contract even where coarse spatial resolution fails. There is **no production solver evidence for a growth step** in this replay.

## 3 · Loading stability

### Fixed walls

**Pass for both signs.** Independent small fixed-slip solves at u=.01,.005,.0025,.00125 on 256–2,048 cells give dr/du=−1.102653 by linear extrapolation of the last two secants. The preceding pair differs by 1.36×10⁻⁵ and successive mesh estimates by less than 10⁻⁸. The prediction is −2√3/π=−1.102658. Thus λ₀≈.906903±.000012 versus π/(2√3)=.906900.

Integrate total engineering shear t/G+a across the section and t/G through the remaining intact host. With zero phase beyond the band this gives v=cΔ/GII=u+λr for L=.5 and 2 m, λ=L/Lc. The initial slopes dv/du are +.44867 and −1.20531 within .00003. The short slab advances monotonically. On the long slab v first drops from 2 to about 1.73895 at u≈.575 before rising. The .05, .025 and .0125 caps give minima at .55, .575 and .575 with v changing by less than .00028. Treat u to within .025 here.

Independently set Δ=L·c/G and perturb phase by ε(1+cos(√3 x))/2 for |x|<b₀=π/√3, zero elsewhere. At these fixed walls solve t=GΔ/(L+∫H dz). Integrate the surface and spring contributions plus L(t²−c²)/(2G) for the host change. With ε from .01 down to .0000125, extrapolate 2C(ε/2)−C(ε), where C is the energy difference divided by GII ε².

| λ | FE branch direction | Direct perturbation limit | (9b₀/16)(λ₀/λ−1) |
|---:|---|---:|---:|
|.5|forward|+.830288684|+.830288683|
|2|backward|−.557624437|−.557624436|

Last amplitude changes below 1.6×10⁻⁹, spread over Gauss orders 16, 32 and 64 below 8×10⁻¹⁰. Allow 3×10⁻⁹ combined. The negative direction at λ=2 rules out local intact stability at this displacement. Increasing wall offset cannot continuously trace the backward part. Failure to do so would not by itself diagnose an incorrect phase equation. The positive result at .5 is directional, without a general stability proof.

### Natural-boundary uniform patch

**Pass.** With imposed γ=cT/G, shear balance gives a=Gγ/(G+G/H) for d>0. Evaluate the two minimized elastic terms plus Kf d relative to intact. For every trial d use the quadratic strain scaling to find the strain at equality, then bracket a zero of the minimized energy derivative 1−G(a/H)²H′/(2Kf) on this equality curve. Verify stationarity, equality and higher energy at both adjacent phases. No irreversible step is instructed to choose a global minimum.

| m | ℓ (m) | d at tie | T at tie | Intact derivative at tie | Leading term at T=1 |
|---:|---:|---:|---:|---:|---:|
|.4429065744|1.693359|.66498716|.60161057|+.638065|−2.55709343 d²|
|1|.75|.41421356|.81046545|+.343146|−2 d²|
|2|.375|.15470054|.96343304|+.071797|−d²|
|3|.25|—|—|—|+4 d³|
|6|.125|—|—|—|+3 d²|
|12|.0625|—|—|—|+9 d²|

The 64 and 257 point bracket searches over [10⁻⁵,.99999] and the predictions 2/√(1+m)−1, √(4√(1+m)−4−m) agree to 10⁻¹³ for m<3. No positive interior tie was found for m≥3. At each finite tie and separately at T=.99,1,1.01, the one-sided difference extrapolations agree with 1−T² to 4×10⁻⁹. Last change below 3.9×10⁻⁷. At threshold the measured coefficients agree within 3.3×10⁻⁸, last change below 3.3×10⁻⁶. The positive cubic at m=3 distinguishes the zero quadratic from instability.

Historical SI control only, with G=26666666667 Pa, Kf=60000 Pa, ℓ=.0625 m and m=.4429065744. GII=10000 J/m² and c=85 MPa. The uniform tie at 51.136898 MPa leaves a positive local intact derivative. This establishes neither rupture stress nor specimen behavior.

**Scope.** No friction or age initialization, pressure dependence, free orientation, moving support, loaded history conversion, dynamic qualification or application rerun. Production equations, acceptance gates, growth freeze, tests and manuscript are unchanged.
