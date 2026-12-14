# What needs transverse resolution?

## 8C · From a wall load to the first physical row

[Slab solve](slab.py) on −.5≤z≤.5 m, invariant along strike. Prescribe u=0 below, W=.00253333333333333 m/s above and zero normal motion. Pressure is constant with zero work. The pilot supplies only the initialization mesh and FE space for the C++ replay. Use tₙ=200 Pa and aₙ=0 initially. The three tangential forces are zero, −1600 Pa/m throughout, and −600/ℓ Pa/m inside |z|<ℓ. W and force stay fixed as duration changes. The signed resistance f=βV, β=10⁵ Pa s/m, applies throughout. Here V is solved.

Let Aᵢ be the two local gradient modes 1 and ξ on each interval. Integrating the gradient from the fixed lower wall gives a continuous Q2 velocity. For each trial set h=Δt/2, B=1/(1+hG/η), κ=GBh, Fₘ=H/(1+H). The mechanical equations in the constant along-strike mode are

~~~text
∫ Aᵢ [t − t_top − ∫_z^.5 b(s) ds] dz = 0,    ∫g dz = W
Z = B(tₙ+Gaₙ) + κg − βV,     aₘ = Fₘ Z/G,    q = (aₘ/B−aₙ)/h
t = B tₙ + κ(g−q),           V = ∫q dz .
~~~

Combine the constant moment with the wall and projection constraints to eliminate t_top. Invert the local two-by-two gradient blocks at constant and unit V and solve the remaining scalar equation. The [checks](onset.py) then reconstruct the velocity and integrate the original Q2 nodal tests against t and b, both wall reactions and the body work. The stress profiles in the assignment enter only as comparisons. The initial continuum solution has mean 400 Pa, V=.00133333333333 m/s and f=133.333333333 Pa. At 1024 support cells the worst deviations across the 15 cases are 1.45e−9 Pa, 4.67e−15 m/s and 4.67e−10 Pa. Both nonuniform loads permit counter-slip where t<f. At the narrowest fixed-gradient width even the lower support edge is above f.

**Seed and surface.** With m=24 m/ℓ, invert the Lorentz relation for φ from H=F(z/ℓ)/ℓ. A cell's Bernstein coefficients are the endpoint values and the middle coefficient 2φ(center)−[φ(left)+φ(right)]/2. These are nonnegative, continuous at the endpoints, ≤.035132, and identically zero on exterior cells. No renormalization of this FE seed. Natural AT1 boundaries, Kf=6/ℓ Pa and the [Stage 7 SIPG convention](../first-activation/RELEASE.md#work-and-obstacle-pairing) apply, including flux and penalty 90·2ℓ²/cell width. The sparse stiffness matches the Stage 7 matrix rescaled by ℓ² on the small grids.

For y=F/24=φ(1+φ)/(1−φ)² write h₁=dy/dφ and h₂=d²y/dφ². Then φₓₓ=(yₓₓ−h₂φₓ²)/h₁≤5/16 on support with zero edge flux. The minimum surface derivative is .375 from inside. [Discrete minima](seed.csv) with 8, 32, 128, 512 and 1024 cells across 2ℓ are .55131, .41941, .38602, .37775 and .37637. There is no initial relaxation at zero drive. The integrated H error falls from 4.20e−5 to 1.51e−13 m. The largest sampled phase interpolation error falls from 1.15e−4 to about 6e−11. [Sampling the exact seed](sampled.csv) separately at 128 support cells and changing quadrature from 8 to 12 isolates representation and integration effects.

### Same-state comparisons

For every initial L field use U=∫aₘ dz and the realized I=∫H dz. The [computed excess](onset.csv) integrates Gaₘ²/(2H) and subtracts GU²/(2I), both at midpoint. The local equilibrium aₘ=H(t−f)/G proves this equals I Varχ(t)/(2G), verified to 1e−13 J/m². The scaled density has second moment 1/7. For t=400+Ax on support the standard deviation is A/√7. Hence the fixed-gradient excess falls by four per halving and the concentrated excess is constant. This compares one state with its own projection.

| ℓ m | Fixed A Pa | Fixed excess J/m² | Fixed Y_L/Kf | Concentrated excess J/m² | Concentrated Y_L/Kf |
|---:|---:|---:|---:|---:|---:|
|.25|400|.01142857|1.502222|.02571429|1.502222|
|.125|200|.00285714|.642222|.02571429|1.502222|
|.0625|100|.00071429|.347222|.02571429|1.502222|
|.03125|50|.00017857|.233472|.02571429|1.502222|
|.015625|25|.00004464|.185035|.02571429|1.502222|

Here the initially flat point is z=1.5ℓ. Both uniform L and R storage in every family give .142222. With c²=500000 Pa² the difference is (t−t̄)(t+t̄−2f)/c². On the fixed-gradient path t−t̄=2400ℓ Pa at that point, giving a linear leading term and a quadratic correction. Under concentration the derivative grows as 600/ℓ, outside the bounded-gradient hypothesis. A varying shape may also do work beyond the R storage derivative.

[Resolution changes](slab_resolution.csv) use 512→1024 support cells, so h_mesh/ℓ halves independently of ℓ. Worst absolute errors and absolute last changes are respectively 1.84e−12 and 2.75e−11 J/m² for excess, 4.33e−12 and 7.35e−11 for the L ratio, 1.21e−12 and 1.57e−11 for R. Direct stress traces are harder. The inner edge extrapolation has maximum error .0505 Pa and last change .150 Pa. The weighted standard deviation has error .000454 Pa and change .00136 Pa, including the zero-variance case. At ℓ=1/64 m, concentrated, the inner trace gives 599.9495 Pa and the largest Gauss sample 599.9321 Pa. Even the exact affine stress sampled there misses the edge by .02327 Pa. Independently balancing each exterior interval with the actual wall reaction gives all edge amplitudes to 2.38e−9 Pa. At 128 support cells changing quadrature changed the direct edge amplitude by ≤1.54e−12 Pa and exact-seed sampling changed it by ≤.0153 Pa.

**Preserved discrepancy.** At ℓ=1/32 m on 4096 slab cells the fixed-load reaction check initially missed zero by −6.71e−10 Pa. The double dot product on the constant body load alone gave −1600.000000000672 Pa. The [raw balance column](onset.csv) preserves this and larger-grid misses. Re-summing the same weights in extended precision gives ≤5.69e−13 Pa across all cases under the original 1e−10 absolute test. The largest interior momentum residual is 6.40e−12 Pa.

### Actual normalized rows

With the [private probe](probe.cc), use a horizontal segment covering the whole 2 × 1 m rectangle, support radius 1 m. Every physical foot must be active. Neither the pilot's narrower mask nor zero resistance on the intact plateau is used. Accumulate the real free rate and mobility, solve the signed line problem, insert the actual point drives into the unreplaced [fracture rows](../../../../include/aspect/phase_field/fracture_rows.h) and evaluate the actual projected gradient. [Row checks](slab_check.py) compare each owned row, including all faces, to the transverse integral before aggregation. The initial data are frozen for this check only.

For the middle Bernstein test on the flat interval starting at 1.5ℓ, the test-weighted mean of (t−f)² equals its value at the center plus slope² times cell width²/20. Thus the row is 1 minus that mean divided by c². It need not equal one minus the point sample. At 64 slab cells the [actual rows](slab_replay.csv) are

| ℓ m | Load | Flat interval row | Smallest row anywhere | Projected maximum |
|---:|---|---:|---:|---:|
|.25|uniform|.857778|.277381|0|
|.25|fixed|−.545931|−1.249015|.5|
|.25|concentrated|−.502223|−1.048649|.5|
|.125|uniform|.857777|.323154|0|
|.125|fixed|+.329059|−1.249033|.5|
|.125|concentrated|−.502238|−.962051|.5|

On refinement the fixed-load minimum approaches −1.27556 at the upper wall, even when the moving probe is stable. With concentration the minimum approaches −1.12722 on the last interior seed cell's right test at z=ℓ. The stored minimum location is the left coordinate of the cell and the zero-based Bernstein index. In 24 initial replays the maximum normalized row error was 3.47e−12. Both ranks contributed. The positive zero-drive derivative and the signs above were checked before releasing L.

## Coupled follow-up and unresolved timing

[Private driver](advance.py) uses ℓ=.25 m and 32, 64, 128 slab cells. At every iterate re-solve mechanics on the same immutable parent. Differentiate the projected gradient moments and line equation for δg and δV and include both the variation of Fₘ′ and of Z in δY. Solve the free physical rows with lower Dₙ and upper (1+Dₙ)/2 on each midpoint coefficient. Acceptance checks the unclipped residual, reactions, both time levels, projection, work and tangent. Publish 2m−n together for phase coefficients, point stress and engineering strain. Keep each subsequent parent at its own Gauss points. No advection or geometry change.

| Cells | One-step uniform growth | Concentrated corrections | Max projected | Free rows | Min lower reaction J/m² | d₊ at wall | V m/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
|32|0|4|1.38e−10|34|.00631|.0382374|.00194896|
|64|0|4|2.61e−10|70|.00345|.0380296|.00194941|
|128|0|6|2.97e−12|142|.00376|.0380511|.00194938|

All [186 stages](advance.csv) met the 5e−10 iteration target and 1e−8 verification criterion with no healing or saturation. [Iterations](iterations.csv) include the initial violations. In the [centered tangent sweep](actions.csv) four double-precision differences at ε=10⁻⁴ missed the check. First at 128 cells, 8 steps, step 8, row 375, error 1.21238e−10 versus 1.20595e−10. Smaller ε worsens the stiff-row subtraction. Extended precision for the perturbed coordinates and residual integration, using the same double local block inverses and same ε and allowance, gave ≤2.16e−12 over all actions. [24 endpoint replays](accepted_replay.csv) include the shorter retry-free histories on one and two ranks, with actual maximum projected gradient 2.62e−10 and normalized row error 3.46e−12. Production growth and acceptance remain disabled.

For one step and 128 cells under concentration, wall plus body work is 1.11060+.425325 J/m². Bulk, cohesive and fracture changes are .522511, .311749 and .217763. Bulk, cohesive and signed line losses are .158307, .133021 and .190003. Compute the [Stage 7 identity](../first-activation/RELEASE.md#work-and-obstacle-pairing) at true endpoints, with ∫[(t−f)Δa−Δe_c−YΔd] dz and Kf times the unreplaced residual paired with the **full** phase increment. The physical defect +.00257354 J/m² is the compliance remainder to displayed precision. Obstacle work is 1.77e−14 J/m². Maximum corrected defect over all stages is 1.94e−13 J/m². The numerical remainder is kept separate from losses.

![Phase trajectory and alternating endpoint imbalance](clock.png)

**Same .5 s clock.** At 128 cells, 1, 2, 4, 8 and 16 equal steps under concentration give wall endpoints .03805, .06245, .05453, .04913 and .05085. Cumulative remainders are +.00257, .00310, .00309, .00228 and .00233 J/m². Signed slip changes from .000975 to .001040 m, while absolute slip grows from .00126 to .00692 m. No temporal convergence claim follows. With v=1−4z² define R(t)=∫(t v′−b v) dz. The prescribed initial constant stress gives +1100 Pa for this body load. Each solved stage has R(tₘ)=0 to 1.69e−12 Pa. Reflection and fixed b imply R(t₊)=−R(tₙ) exactly. Opposite-signed body work and increasing peak gradients accompany this undamped mode. Changing the initial stress or ramping the load would define a different transient. Keep this issue separate from first variation. A temporally qualified comparison needs compatible initial equilibrium and a specified load history.

The uniform control has a different effect. Later times can drive small changes **inside** the seed. Before growth with I=1 in SI, put S=t+GU and R=GU. Then Ṡ=GW−S, Ṙ=10S−21R. The minimum normalized surface-to-drive-factor ratio is .375 at the inner edge. Indeed (1−2φₓₓ)/h₁ ≥ (h₁−.625)/h₁² ≥ .375 since 1≤h₁<5/3 here. The independent [uniform calculation](clock_check.py) gives R²/500000=.375 at .411201 s. The last stage of four steps samples .4375 s. At 128 cells the edge test there has surface .39711 and drive .40862, unlike the single midpoint drive .14217. The cumulative change at 16 steps on 128 cells is about 5.01e−7 m. Time refinement uses accepted history throughout. This is separate from damage at the initially flat point.

## 8D · A material history at exact isostress

[History check](moving.py) uses H=F(x)[1+u(1+x)]/ℓ, I=1+u in SI, U=.001 m, λ=1/s and V=λU. H and inverted phase are nondecreasing everywhere. Sample each half of the band at orders 8 and 24, reconstruct H from phase, normalize numerically and difference a=HU/I at fixed z. Use a fourth-order right difference at zero, centered extrapolation at .5 s and a left difference at 1 s. [Perturbation sweep](differences.csv) uses .01 to .00001 s. The compatible local test uses f=100 Pa and t=f+GU/I, independent of the wall problem.

The extra rate is Uχ̇=UF(x)x/[ℓ(1+u)²] in these units. [Integrated results](moving.csv) for every width give signed magnitude ≤8.57e−16 m/s but absolute integrals .0003125, .00013888889 and .000078125 m/s, with maximum error 7.57e−15. Omitting this term passes net slip yet fails the local evolution by these same L¹ errors. Keeping q=χV instead requires the source sₐ=Uχ̇ in ȧ+λa=q+sₐ.

For each virtual stress and its reversal choose common f=t̄−GU/I to make the shape reaction r=t−f−Ga/H orthogonal to χ. With no source, ∫r q dz equals the extra power ∫t Uχ̇ dz. With the restricted rate, ∫r χV dz vanishes and the source charge −∫(Ga/H)sₐ dz also vanishes, despite local exchange. [Signed powers](powers.csv) agree with ±UA/[7(1+u)²] to 2.21e−12 W/m². At time zero the fixed-gradient power decreases from .0571429 to .00357143 W/m², concentrated power stays .0857143 W/m² and uniform power vanishes. Only the uniform compatible history is a local solution without reactions.

[Compliance ledger](balances.csv) follows the [local power identity](../moving-profiles/BALANCE.md#local-identity-and-signs). Over 0 to 1 s the true spring change is −.25 J/m². Integrating the independently differenced history gives ∫(t−f)q=.69314718 J/m², spring loss .69314718 and compliance charge ∫Ga² Ḣ/(2H²)=+.25. In the source alternative the absolute source charge integrates to .1171875 J/m² even though its signed sum vanishes. The maximum local energy error is 4.61e−12 J/m³, the integrated defect ≤2.69e−14 J/m². This tests a kinematic counterexample. No transfer mechanism or damage law has been selected.
