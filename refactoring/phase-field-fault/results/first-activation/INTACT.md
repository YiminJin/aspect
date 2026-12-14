# First shear from an intact parent

## Point response

Take SI units with G=10⁶ Pa, η=10⁶ Pa s, b=12, h=Δt/2, B=1/(1+hG/η), κ=GBh. Resolve shear using P=sym(s⊗n), P:P=1/2, A=aP, τ=2tP and strain increment hgP. Thus t=τ:P, a=2A:P and g is engineering shear rate. The local variables for a fixed plane are

~~~text
H = b d(1+d)/(1−d)²,  F = H/(1+H)
T = B tₙ + κg,   Z = T−f+GB aₙ
aₘ = F(dₘ) Z/G,   q = (aₘ/B−aₙ)/h,   tₘ = T−κq,   Y = F′(dₘ) Z²/(2G).
~~~

Here f is the signed resistance in Pa and q has units s⁻¹. At dₙ=0 the only admissible aₙ is exactly zero. Bulk stress remains a state variable. For 0<d<1 and this parent, vary a in G(1+1/H)a²/2−(T−f)a at fixed T,f. Its unique stationary point is a*=F(T−f)/G, with second derivative G(1+1/H)>0 and minimum −F(T−f)²/(2G). Hence a*/H=(tₘ−f)/G tends to (T−f)/G, spring storage Ga*²/(2H) tends to zero as b d(T−f)²/(2G), and the negative right derivative of the minimum is **b(T−f)²/(2G)**. Varying d along a fixed zero strain gives zero storage derivative and misses the induced slip. This argument eliminates one local unknown. The spatial step solves a variational inequality with mechanical equilibrium.

[Point values](points.csv) use the real stable [CohesiveMaxwell](../../../../source/material_model/rheology/cohesive_maxwell.cc) with f=125 Pa. At T=900, −900, 125 and 0 Pa the intact drives are 3.60375, 6.30375, 0 and .09375 Pa. At dₘ=0, aₘ=q=0, tₘ=T and storage is zero. All six phases through .02, including 10⁻¹², agree with independent scalar elimination. Nonzero tiny strain, rate, storage and a/H were checked relatively with zero absolute allowance. The ratio is undefined at zero and omitted there. The [negative one-sided difference](right.csv) evaluates both quadratic terms and the linear term at a*, giving maximum absolute error 5.68e−11 Pa at 10⁻¹².

For the mixed direction (δg,δd,δf)=(.001 s⁻¹,.17,70 Pa), δZ=130 Pa. Differentiate FZ/G and F′Z²/(2G), including F″. The C++ increment derivative equals δaₘ because the parent stays fixed. Analytic actions agreed at all 24 points. [Centered actions](tangents.csv) at .001 and .02 with ε=2e−6 used at most .073 of the allowance 1e−10 + 1e−9 times the action magnitude. The surrounding ε values show truncation and cancellation.

**Failed guard.** [Two invalid inputs](invalid.csv) isolate a defect in `CohesiveMaxwell::cohesive_energy` at phase zero. The guard `cohesive_strain.norm() == 0.` throws for 10⁻⁶P but accepts 10⁻²⁰⁰P. The off-diagonal component 5×10⁻²⁰¹ is representable. Squaring it underflows in the norm. This violates exact admissibility independently of any Newton tolerance. The [probe](probe.cc) catches the exception to preserve both results and continue. No valid trial needed such a state. Check each independent tensor component against zero in a separately reviewed fix. The response takes a stage phase, so validating an incoming pair belongs wherever its own phase is available.

## Natural uniform obstacle

The AT1 length is .25 m, toughness 2 J/m², Kf=3 Pa. With dₙ≤dₘ≤(1+dₙ)/2 the normalized constant physical row is 1−Y/Kf. On the lower obstacle this must be nonnegative, in the interior zero. The derivative F′=b(1+3d)(1−d)/[(1−d)²+b d(1+d)]² decreases here. The independent scalar solve brackets the root. The C++ solve evaluates the point and assembles **all** natural-boundary fracture rows at every Newton iterate on 16 × 8 cells. It solves the constant mode by the integrated residual divided by area and checks the maximum individual projected gradient below 2e−12. Endpoints are 2m−n for each of d,a,t. The two implementations compare stages and ends at every common step.

With tₙ=200 Pa and f=0, the first .5 s step crosses at |T|=707.106781187 Pa. Set g=(T−160)/200000. [Ratios](onset.csv) 0, .8 and .999999 stayed intact. At 1 C++ returned zero and scalar roundoff gave dₘ=9.27e−18. The tie has zero reaction. At 1.000001 d₊≈1.11111e−7. At 1.6, g=.003672135955 s⁻¹ gave

| dₘ | aₘ | q s⁻¹ | tₘ Pa | d₊ | a₊ | t₊ Pa | spring J/m³ |
|---:|---:|---:|---:|---:|---:|---:|---:|
|.0288536736392|.000245217567284|.00122608783642|649.209624|.0577073472783|.000490435135|1098.419247|.145789715|

Reversing both signed inputs reversed a,t,q and preserved phase and work. [Uniform C++ history](uniform_cpp.csv) also records a solved .5 s veto and two .25 s steps. The private C++ caller discards the first returned State and publishes by assignment only after the shorter solve. All reported retry values were identical to a clean pair from the same parent. This tests reconstruction and reflection in the driver. Simulator veto and restart are outside this check.

## Resolving the event

The two shear equations imply Sₘ=tₘ+Gaₘ=B(Sₙ+hGg), independent of q. In continuous time S=ηg+(200−ηg) exp(−Gt/η). It reaches the threshold at .157883081779 s. Solving F′(d)S²/(2G)=Kf at .5 s gives d=.123021537078, t=496.313881 Pa, a=.00106986516 and spring energy .265494466 J/m³. Rate, starting state and final time are held fixed at every refinement.

| Steps | First violating lower trial, s | First positive end, s | Final d | t Pa | Spring J/m³ | ΣR_c J/m³ |
|---:|---:|---:|---:|---:|---:|---:|
|1|.25|.5|.05770735|1098.419|.145790|−5.16548e−4|
|2|.375|.5|.16693067|138.137|.305076|−1.04349e−2|
|4|.1875|.25|.10839471|622.591|.246184|−1.08210e−3|
|16|.171875|.1875|.12232769|502.352|.264620|−4.29118e−5|
|64|.16015625|.1640625|.12378249|489.867|.266411|−4.69236e−6|
|1024|.15795898|.15820313|.12295478|496.931|.265389|−3.18157e−8|

The first two-step midpoint at .125 s is still below threshold. The next is at .375 s and the entire phase increment is reflected from zero there. A single midpoint at .25 s gives much less growth. The sampled event and endpoint reflection explain why phase errors change sign and even increase from 16 to 32 to 64 steps. The envelope contracts to an error of −6.68e−5. Inferring a growth rate or a smooth convergence order from the coarse pair would be misleading.

[All time histories](time.csv) use the independently calculated [work terms](RELEASE.md#work-and-obstacle-pairing), per volume for a constant field. On one step the physical defect is −.000516547511201 J/m³. Resolving the compliance remainder closes the identity. The FE comparison covers 127 steps across seven resolutions through 64. Only the scalar solve continues to 1024. Against the supplied script the largest phase and accumulated remainder differences over the eleven endpoints are 3.14e−15 and 1.71e−16 J/m³, respectively.
