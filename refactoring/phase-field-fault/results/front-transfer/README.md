# Stage 10D · A front inside a line element

**Keep the growth freeze.** Local transverse integration with its work adjoint preserves stationary native columns for the prescribed ramp. It also puts a single solved reaction on every receiver of a sliding section. **The measured method fails as a general transfer to fixed material stations.** Two different physical fronts give the same input samples but opposite decisions between columns. There is a second limitation for nearly cancelling, prescribed local rates. A residual of order 10⁻²² m/s can reverse a fresh row. In the corresponding positive-mobility balance the reaction falls below 4.1×10⁻¹¹ Pa.

Stage 10C keeps L and signed A as development choices. A has no static interval. These results concern space, without calibrating birth age or choosing an alternative friction law. Keep M for independent histories. No time integration of the mechanical system was needed here.

![Stationary test as a front moves through a unit element](drive.png)

*The middle Bernstein test spans [5z/8,7z/8] m. A drive above one releases a free lower variation. A shows the two Q1 projections on a single element. B shows the column values extended over their integration lengths, with the presence of a native sample in the test marked separately. An empty test has no native decision. A point below threshold in B is a failure of the extension. These are stationary configurations at prescribed offsets. No material has been advected.*

## 1 · Controls and exact split

Use x along strike in metres, q signed engineering shear rate in s⁻¹, V=∫q dy in m/s, compression 70 MPa and t=95 MPa on an intact plateau. The fixed-age law is

~~~text
V* = 2 V₀ exp[−(.75 + b log(θ V₀/Dc))/.0137]
R = 70 MPa × .0137 asinh(V/V*) + ηr V
R′ = 959000 Pa / hypot(V,V*) + ηr.
~~~

V₀=1 μm/s, Dc=1 μm, ηr=4.2031734×10⁶ Pa s/m. At θ=1 s the scientific b=.0156 and the admitted b=.0100 give identical forces and speed derivatives. The ordinary reader still rejects .0156. We reran both Stage 10B reader controls and used the private weakening kernel with zero duration. The new C++ unit-age checks also compare both coefficient sets directly. Variable-age tests use .0156 only.

For positive middle Bernstein test N and constant transverse weight, let ⟨·⟩ be the normalized test average. The unreplaced physical row per unit out-of-plane length is Kf ∫N dA (1−D), D=⟨((t−f)/c)²⟩, with c=85 MPa and Kf=60 kPa. At d=0 and zero recoverable shear the mobility vanishes while H′(0)=2GKf/c². Gradients and jumps vanish on the plateau. The positive loading threshold at fixed transferred force is ⟨f⟩+√(c²−Var(f)). This is an effective onset for the prescribed field. The admissible lower variation is released for negative residual. The actual supplied curve imposes equal bounds, so none of these signs changes a production decision.

**Two unit elements.** All 384 Stage 10B comparisons and the independent tables reproduced exactly. For the ramp the shared Q1 return retains the stationary row at drive .871876, raw +640.621 J/m. Duplicating the shared endpoint for both maps gives 1.249135, −1245.675 J/m. For the step the shared forward solve gives (−.25,.50,1.25) μm/s. Reversing the step reverses the speeds and tractions. Both signs give 56.528202 W/m paired versus 52.500004 W/m physically. A constant gives 105.000008 W/m. On the same two panels the local candidate restores the step and both signs to integration precision. Ramp power is 26.010251398 W/m at order 96, against 26.010251401 analytically.

**One discontinuous linear element.** For Q=max(0,x−z) μm/s, integrate the two moments of Q only on [z,1]. With M=[[2,1],[1,2]]/6 the result is (1−z)²[−z,1+z] μm/s. The sign error is present before returning resistance. For the return use the mean and first moment of R of that affine rate. At 70-digit precision the primitives of the asinh factor and its product with V are

~~~text
V asinh(V/s) − B,    [(2V²+s²) asinh(V/s) − VB]/4,
s = V*, B = hypot(V,s).
~~~

Add the polynomial damping integrals and solve the same mass system. Independently transform to asinh coordinates at 160 Gauss points. Over 99 cuts the maximum force and work differences are 6.57×10⁻⁵ Pa and 1.60×10⁻¹¹ W/m. At z=10⁻¹⁰ the forward linear solve loses 1.8×10⁻⁶ relatively on the tiny left coefficient, 1.80×10⁻²² m/s absolutely. We retain that error and use the analytic coefficients in the return reference.

| z=.75 m, unit thickness | Drive | Raw (J/m) | Power (W/m) |
|---|---:|---:|---:|
| Unsplit, exact moments | .628190792 | +1394.285 | 2.255301569 |
| Unsplit, 4×8 stations | .614412403 | +1445.953 | 2.255343204 |
| Known split, exact moments | 1.249134948 | −934.256 | 1.584095138 |
| Known split, 32 columns per side | 1.249134948 | −934.256 | 1.584095124 |
| Eight native columns, no supplied front | 1.249134948 | −934.256 | 1.527606437 |

Here V=(−.046875,.109375) μm/s, f=(−42.578783,82.601326) MPa on the unsplit element. Paired work is exact on the matching measure even though physical power is overestimated by 42.4% and the apparent onset is 112.673 MPa. A positive damage variation at rest is incorrectly suppressed at 71 of the 99 sampled cuts. Supplying the front creates two independent blocks in **both** directions. The left receives zero rate and force, the affine right rate is reproduced, and the integrated work is exact. A Q1 projection of nonlinear resistance can still have pointwise error on the right. The local split diagnostic also checks each sampled force.

## 2 · One measured candidate

For an aligned Cartesian stack, group all active bulk points at the same horizontal Gauss abscissa i. Its line weight lᵢ is the physical horizontal cell width times the reference weight. Aᵢⱼ is the native area and aᵢⱼ=Aᵢⱼ/lᵢ is transverse length. For active columns

~~~text
Vᵢ = Σⱼ aᵢⱼ qᵢⱼ,       fᵢⱼ = R(Vᵢ,θᵢ)
Σᵢⱼ Aᵢⱼ δqᵢⱼ fᵢⱼ = Σᵢ lᵢ (T δq)ᵢ Rᵢ.
~~~

Set the transfer to zero outside geometric support. There is no shared along-strike unknown or state-dependent split in this rule. Geometry fixes T. A stationary column needs no tolerance. Opposed layers retain their individual signed rates. A zero crossing by itself creates no new interface or history. This construction uses matching transverse stacks and a straight trace. Heterogeneous cell widths through the thickness, hanging interfaces and oblique or curved stacks are unqualified.

A separate query between samples needs a choice. Assign consecutive intervals of lengths lᵢ in order and query the containing column, taking the left value at an exact boundary. This choice preserves constants and integrates the discrete line measure exactly. Intersect intervals with line elements for length accounting. The front estimate in a ramp is the boundary after the last zero column. Only discrete q and geometry enter. Exact splits and solver inputs are separate controls. A label lookup changes discontinuously when a boundary passes it.

### Resolution

On [0,1] sweep .05 to .95 in .01 increments plus four offsets at each end down to 10⁻¹⁰ m. For every native sample in a stationary test, the drive is exactly local to integration accuracy. The first failure in the .05–.95 series at order eight occurs at .07 m. The inferred front .050614 m leaves part of the test on the sliding side. The extension gives drive .617248 and onset 114.162 MPa. There is no native site inside this test.

| Columns per unit panel | Max location error (m) | Empty tests | Wrong query signs | Max power error (W/m) |
|---:|---:|---:|---:|---:|
|4|.1600|57|21|.45378|
|8|.0900|33|11|.12884|
|16|.04527|12|5|.03212|
|32|.02301|3|3|.00841|

Next fix the physical front at X=0 on [−1,1] m and shift the grid so its relative coordinate in one element is z. Q=±max(0,X) μm/s. Use eight native abscissas per cell, thickness .8 m. The fixed test is [−.1875,−.0625] m and the following one is [−3zh/8,−zh/8] m. Heterogeneous column ages are tested separately. These thresholds refer to the off-grid reconstruction of the stationary test.

| Equal line and bulk pitch h (m) | Max front error (m) | Fixed onset, positive (MPa) | Following max onset, positive (MPa) | Following min onset, reversed (MPa) |
|---:|---:|---:|---:|---:|
|1|.0900|85–89.363|133.741|36.259|
|.5|.0450|85|133.077|36.923|
|.25|.0225|85|132.412|37.588|
|.125|.01125|85|131.747|38.253|
|.03125|.0028125|85|130.418|39.582|

No fixed-test reversal. The positive following test loses the sign at 11 of 99 offsets on **every** pitch. The reversed field always releases at 95 MPa but can lower the apparent threshold by almost 49 MPa. Across both signs there are 33 unsampled following tests per sign and pitch. No wrong sign is counted as a native row failure in this series. Maximum physical power error falls from .12884 to .0001174 W/m. No asymptotic result follows for the shrinking test.

Refine just the line from 1 to 1/32 m with the same bulk points. Maximum front error stays .01727 m and the power error stays .002870 W/m. The overlap construction recovers individual segment lengths to rounding. Assigning each whole weight to the segment containing its abscissa misses as much as .05839 m. Refining only the bulk over the same pitches at four offsets reduces maximum front error from .06866 to .002458 m. Changing only Gauss order from 1 to 32 at 1/3 m bulk pitch reduces it from .08333 to .005858 m, with nonmonotone intermediate changes.

### Indistinguishable data

At order eight two neighboring sites lie at .408283 and .591717 m. Start a linear rise to 1 μm/s at either .426626 or .573374 m, with rise width .014675 m. Supply slip only in the upper half. The sampled arrays, geometry and fixed parent can agree exactly. Between the sites the two physical fields differ. The lower quarter remains virgin and sees one common reaction from above. On [.518343,.555030] m the two raw rows are **+137.576 and −45.700 J/m**. The measured query gives +137.576 for both. An existing contact in the gap initially at 1 s would travel .25 μm or zero in .25 s, ending at 1 or 1.25 s. Both are assigned .25 μm and 1 s. This ambiguity repeats through 32 cells when the hidden interval shrinks with the gap.

This is a counterexample for methods supplied only these native samples. It does not imply that two distinct Q2 polynomials coincide at eight sites. A richer resolved along-strike field, independent boundary information or additional native samples could distinguish the physical profiles. A new quadrature point cannot supply its own physical history.

## 3 · C++ receivers, virtual work and section balance

The host is an ASPECT zero-duration simple-material box, 1.5 m × .8 m, using 12, 24 and 48 cells horizontally and four vertically, discontinuous quadratic phase and 8×8 native quadrature. The straight interior line spans one metre from x=.25 m at mid-height. Coordinates below subtract this offset. The 3, 5 and 9 segment meshes include knots inside bulk cells. Normal support reaches both walls. The edge control includes only [.75,1] m. Both ranks contribute to the complete line. They sum disjoint native entries before deterministic pairing of opposite layers. This is a small replicated test implementation.

**First injection.** Instead of deriving the bulk rate from a global mechanical iterate, the isolated tests supply q directly at the native rule. The coupled test supplies the phase and a manufactured shear predictor, then calls the actual local material response for free and resisted rates. At mobile points use a compatible initially unloaded elastic state, G=80/3 GPa, d=.25. On the right, X>.7389 m, apply ±(55+3X−6) and ±(55+3X+6) MPa to the two upper .2 m layers respectively. Elsewhere d=0. One second normalizes strain increments and mobility. Friction duration is zero. No stress projection, reflection or transport. The private curve elimination solves, at each column,

~~~text
q = q_free − μ f,      μ = [H/(1+H)]/(G × 1 s)
b = T q_free,          C = T μ
V + C R(V,θ) = b,      f = R(V,θ)
δV = (δb − f δC)/(1+C R′),     δf = R′ δV.
~~~

Here H=m d(1+d)/(1−d)² and m=2G Kf/c². Bracket the signed speed between zero and b, safeguarding Newton with bisection. The analytic response at C=0 needs no inverse mobility. The independent calculation uses exact transverse moments and solves in traction by Brent's method. At fixed parent, geometry and mobility the virtual perturbation is 10⁻⁶ cos(7X+5y) s⁻¹. Its integral is available analytically. We also tested unstructured signed perturbations independently. The C++ action uses the derivative of the solved reaction and is checked by centered fourth-order differences in load, scaled near rest with V*.

The original intact Bernstein tests are on [.25,.375] m through the whole section and [.875,1] m through the bottom .2 m. Use native 95 MPa shear and zero recoverable shear for these virgin tests. They are separated from mobile cells by intact material, so intact surface assembly supplies the correct volume, gradient and face actions. The private probe combines actual `FractureRows` and `CohesiveMaxwell` actions and classifies individual rows before summing the test. Other forced-field cases use the same intact test as a diagnostic.

| Test | Drive | Raw (J/m) | Unilateral | Frozen |
|---|---:|---:|---|---|
| Left, both signs |1.249135|−498.270|Release|Fixed|
| Fresh bottom, positive sliding |.219371|+390.314|Retain|Fixed|
| Fresh bottom, reversed sliding |3.122019|−1061.009|Release|Fixed|
| Left of support edge |1.249135|−498.270|No supported section|Fixed|

On 256 columns, the reaction ranges from zero to +55.26293 MPa, or −55.26293 to zero on reversal. One of the mobile layers shears backwards. Integrated absolute bulk rate is 4.62005×10⁻⁶ m²/s. The virgin receiver has no mobility but feels the solved section reaction. A separate arrested control with equal and opposite local rates gives zero net rate, force and station motion with integral of absolute rate 10⁻⁶ m²/s. A C++ step from zero to 10⁻³⁸ m/s returns exactly zero on one side and .002857814 Pa on the other. The independent variable-age test extends down to 10⁻⁶⁰ m/s. No rate floor is used.

| Native columns | Corrections across positive solve | Paired power (W/m) | Physical error (W/m) | Max station travel (μm) | Max trial age error (s) |
|---:|---:|---:|---:|---:|---:|
|64|103|105.000183|−1.773320|2.02295|.003664|
|128|207|106.407874|−.365629|2.01775|.001397|
|256|406|106.349893|−.423610|2.02202|.000805|

The independent spatial integral is 106.773503 W/m, estimated quadrature error 1.2×10⁻¹² W/m. The abrupt mobility boundary causes nonmonotone integration error. At most seven scalar corrections per column, no failed roots. Across 54 ordinary one- and two-rank comparisons the worst original balance defect is 1.63×10⁻¹⁸ m/s. Maximum force and raw-row errors are 1.57×10⁻⁷ Pa and 1.82×10⁻¹² J/m. Actual and virtual work defects are ≤3.56×10⁻¹³ and 3.65×10⁻¹⁴ W/m. Maximum relative directional error is 2.41×10⁻¹⁰. The 12 cancellation controls below are accounted for separately.

**Changes of support.** T is fixed within each evaluation. For a continuous ramp entering a receiver, measure the front displacement in units giving V* change of velocity. The left and right actions at first motion are −959000 and 0 Pa per unit displacement in that coordinate. For a hard geometric endpoint crossing a nonzero sample the two limiting reactions are 0 and 52.398963 MPa. There is a jump and no single derivative. Within each branch the center-site actions are 0 and −319667.928 Pa per unit perturbation. Fourth-order one-sided checks at dimensionless step .002 give maximum relative error below 5.0×10⁻¹¹. No derivative through a changed contact ledger is assumed.

**Conditioning.** With area and length norms the nonzero singular values of W_l^(1/2) T W_b^(−1/2) are √(.8 m) even for a cut of 10⁻¹³ m. The length-weight ratio reaches 3.58×10¹³. The full map has a transverse nullspace. This condition number of one on its range gives no relative bound near cancellation. In contrast two unscaled split Q1 mass blocks have condition 3 max(z,1−z)/min(z,1−z). Scaling each block by its own length gives three. Constant velocity, force, work and random virtual work pass the exact split even on the small cuts. Multiplying the return by thickness again fails the virtual check.

### Failure at a vanishing signed sum

Take ζ=2y/.8−1 in the upper half and prescribe q=10⁻⁶(ζ²−1/3)/.4 s⁻¹ there, zero below. This Q2 field integrates to zero. In double precision the first column of the 12-cell replay gives +1.19114×10⁻²² m/s. The law correctly returns +17.3369 MPa for that input. V*=3.356×10⁻³⁰ m/s at one second. Only 5.67×10⁻²⁶ m/s is needed for 10 MPa, enough to bring this 95 MPa row to threshold.

- The returned field spans 17.2534–17.3501 MPa. The bottom raw row on 12 cells changes from −124.567 to **+82.605 J/m**. Reversing q reverses the reaction and gives −373.347 J/m. All six positive controls reverse the physical sign. The discrete paired power is about 2×10⁻¹⁵ W/m while virtual work is about −.448 W/m for the positive case, versus zero physically.
- Relative to accurate summation of the same exported weighted products, 896 force comparisons per sign across both rank layouts fail the original tolerance. A rate difference of at most 3.33×10⁻²³ m/s changes the force by up to .2553 MPa. More accurate summation alone still gives the wrong sign, +83.966 J/m on 12 cells. Input representation and product rounding have already perturbed the moment.
- Feeding the very same residual as b into the positive-mobility equation with C=2.96205×10⁻¹² m/(Pa s) gives at most 4.08×10⁻¹¹ Pa and restores the row. Independent linearization at rest agrees with the tiny root. A prescribed net rate and a free load are physically distinct. This is no evidence of a failed production Newton step. Tolerance clipping would erase legitimate tiny motion. A resolved common reaction and an error bound on the signed moment are required.

## 4 · Fixed material histories

The C++ variable-age controls keep the same 32 material labels throughout, one reference segment with the Stage 10B four-panel rule. Use θ=1+X seconds, linearly interpolated from the fixed ages and continued affinely at the ends. This field is representable. It exercises nonuniform friction at changing integration locations. The column pitch and geometry vertices never define a new contact. From the accepted parent, apply the exact constant-speed aging update to a copy only, with x=.25 s × abs(V)/Dc, θ₁=θ₀ exp(−x)+.25 s × (1−exp(−x))/x and travel .25 s × abs(V). Use the continuous limit at rest. No independent age increments at temporary sites.

Independent tests use 129 fixed labels on [0,1]. Across changed panel counts and diagnostic splits, stored age changes by exactly zero. At arrest the hypothetical increment is +.25 s for existing sites. A separate sparse ledger retains only its original 103 formed labels. No missing age is initialized. Formation itself is outside these spatial tests.

| Field, eight points per panel | One panel | Eight panels | 64 panels |
|---|---:|---:|---:|
|Smooth positive Q2, max query rate error (μm/s)|.132708|.020011|.002570|
|Same, max trial age error (s)|.045812|.007014|.000901|
|Smooth zero crossing, false travel at center (nm)|22.9293|.62047|.07756|
|Separated patches, falsely moving labels|10|2|0|

Smooth positive power already agrees within 4.26×10⁻¹¹ W/m on one panel. Off-grid lookup is much less accurate. The smooth rate V=(X−.5) μm/s needs no new boundary, yet the constant extension can assign the zero-speed label a large traction. Two separated rest patches with both slip signs give up to .25 μm of false travel and .3606 s age error on one panel. Known splits at the patch boundaries recover physical work within 2.2×10⁻¹⁴ W/m and all trial ages exactly. A first implementation accumulated lengths across panels. A label precisely on a known .5 m knot received the wrong side in five of seven tiny-step tests. Anchoring query intervals at each actual cell boundary removes that indexing error without moving or resetting the label. This fix does not resolve missing subcell information.

## Recommendation

Keep the column work pair as a private reference where Cartesian receivers already coincide. It avoids the shared-node leakage and needs only scalar balances at fixed bulk predictors. Do **not** adopt the piecewise constant extension for material history or free entry. Resolving the front requires evidence between columns, for example resolving the underlying bulk transition and testing a reconstruction against fixed labels. Additional line nodes alone leave the inputs unchanged. A station's accepted existence must remain independent of that reconstruction. Keep the signed section reaction in the mechanical balance, including at newly participating points, and test cancellation before using a postprocessed net rate for resistance. No growth change, history publication redesign, age calibration or global endpoint implementation is supported by this study. Compatible stress and strain storage remains Stage 11.
