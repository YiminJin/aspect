# Matched sections and the work of a changing shape

## What was solved

Take the x-constant periodic mode of a 2 × 1 m rectangle. The line is at y=.5 m. All integrals here are per metre along the line and unit out-of-plane thickness. The shear dyad is P = sym(eₓ⊗eᵧ). Thus A = aP and τ = 2tP in simple shear. Normal velocity and divergence vanish, pressure is constant with gauge zero, and pressure power is zero. There is no advective step. [Section.evaluate](section.py) solves the wall problem for both laws. Its inputs are the two specified wall speeds and the body force. The stress target appears only in [verification](frozen.py).

For the [intact-limit material](INTACT.md), use z=y−.5 m, tₙ=200 Pa, aₙ=0, Δt=.5 s and β=10⁵ Pa s/m. The seed is max(1−4|z|,0)²/16 and r=clamp(8z−1,0,1), with z in metres. The lower wall is fixed. For Δ=0 and 600 Pa prescribe upper wall speeds .0014620054391117042 and .0024050851362321656 m/s respectively. Apply bₓ=−8Δ Pa/m (Δ numeric in Pa) only on .125<z<.25. Use zero normal velocities, natural phase boundaries and the same signed resistance across the entire section.

For transverse interval width l, the velocity gradient has modes 1 and ξ on each interval (−1 ≤ ξ ≤ 1). Their primitive from the lower wall is the continuous Q2 velocity. Let L denote the upper wall traction in the first equation and V the signed line speed. Test with both gradient modes p and impose the upper velocity W separately.

~~~text
∫ p(z)[t(z) − L − ∫_z^.5 bₓ(s) ds] dz = 0,     ∫ g dz = W.
T = B tₙ + κ g,   t = T − κ q,   f = β V.
L law   q = F(T−f)/κ,   V = ∫ q dz.
R law   q = χV,   χ = H/I,  I = ∫ H dz,   ∫ χ t dz = βV + κV/I.
~~~

Here aₙ=0 and aₘ=Bhq. In the code `top` is the traction multiplier. The other wall reaction is obtained by testing the lower-wall Q2 velocity shape. The independent check assembles continuous nodal Q2 velocity rows directly against t and bₓ, including wall reactions. Body power uses the reconstructed primitive. Both laws use identical quadrature. On a symmetric line the Q1 line mass divided by the trace length is [[2,1],[1,2]]/6, so projection of x-constant q gives two equal nodal rates. The C++ transfer checks both individually. The 1D solve uses a multiplier in units of rate (L/κ). Unscaled cell moments originally missed 1e−10 Pa at 128 cells, test 66, z=−.2421875 m, by giving 2.5981e−10 Pa. Dividing local equations by cell width before the solve yields a peak 5.97e−13 Pa under the **original** nodal test. [Both results](equilibration.csv) are reproducible.

For aligned intervals the seed coefficients are (u₀²,u₀u₁,u₁²), u=max(1−4|z|,0)/4 at the two ends. The coefficients reproduce the continuous seed exactly. In the interior d″=2 m⁻², at zero the derivative jumps by −1 m⁻¹. Consequently 1−2ℓ²d″ gives .75 within the smooth seed, 1 outside and a positive cusp measure of strength .125 m. The [unloaded rows](stationary.csv) have minimum 2.25 Pa and Γ=.0390625 J/m². Every lower row is admissible, including interface contributions.

## Projection versus restriction

For the exact continuum solution equilibrium implies t′=−bₓ. The wall condition and signed line equation fix the integration constant. Put J=∫H Δr dz. Integrating L gives κV=I(t₀−βV)+J, with t₀=κ(W−V)+B tₙ−5Δ/16. Projection of R gives the same scalar equation. Thus t₀=400 Pa for the given W, I=.140185029616224 m and V=I t̄/(κ+βI). This is a check after solving. The actual Q2 values on a finite grid need not coincide. Equality of the averages gives no pointwise isostress constraint.

| 256 cells | t̄ Pa | Range on support Pa | Stress RMS error Pa | RMS q−χV s⁻¹ | Peak local imbalance Pa | Spring at endpoint J/m² |
|---|---:|---:|---:|---:|---:|---:|
| Uniform L |400|.0197|.00401|8.51e−9|<1e−12|.039175|
| Uniform R |400|.0372|.00542|0|.0247|.039175|
| Ramp L |408.51844|599.62|.00428|2.206e−5|<1e−12|.041411|
| Ramp R |408.51844|599.64|.00553|0|591.10|.040861|

The rms uses the full unit thickness. The shear ranges sample positive support at Gauss points, so they approach 600 Pa from below. [Frozen results](frozen.csv) separate the discrete line residual V−∫q, the point residual r=t−f−Gaₘ/H and ∫χr. The latter vanishes for R. The former point residual is the shape constraint reaction. In L the rate discrepancy is exactly H(t−t̄)/κ for this parent. Replacing the compatible L endpoint by a normalized shape at equal net shear would remove 2I Varχ(t)/G=.00054977 J/m² on the ramp. The factor 2 follows from reflection with aₙ=0. This variance and the reaction are resolved effects. Both upper wall works approach 1.20254 J/m², while body work differs (−.34470 L, −.34539 R). The bulk and spring loss, endpoint storage and line work are independently calculated for both. The restricted spring loss agrees upon integration because ∫χr=0 at frozen shape.

Over all frozen cases the absolute rate projection error was at most 4.34e−19 m/s. The physical defect was below 3.84e−15 J/m², the integrated compliance remainder below 6.31e−17 J/m² and obstacle work exactly zero. These [work checks](RELEASE.md#work-and-obstacle-pairing) use the endpoint energy in the actual transverse field.

## Which row moves first?

On any open flat upper cell the one-sided L drive is 6(t−f)²/G. For R, at fixed U=BhV differentiate the **normalized** energy GU²/(2I), which gives 6G(U/I)² there. At Δ=0 both approach .8383562 Pa. The uniform control does not activate. At Δ=600 Pa, V=.000267585136232 m/s and f=26.7585136 Pa. At 256 cells the physical row per test integral is −2.68319395 Pa (L) and +2.12555613 Pa (R storage). Between 128 and 256 cells the two Y values change by less than 4e−8 Pa each. [Order variation](orders.csv) confirms the separation. Reversing all mechanical inputs reverses tractions and rates and leaves Y unchanged. Using the mean in L instead gives about .87444 Pa and misses activation.

For the [load scan](threshold.csv) vary Δ and interpolate W with the same factor Δ/600. Each frozen residual is quadratic in the factor. Solve each row's first positive zero and re-solve the mechanics on both sides at ±1 ppm. With 8, 16, 32, 128 and 256 cells the first L instability is at Δ=312.79, 272.02, 254.54, 242.58 and 240.67 Pa. At 256 it is the right Bernstein test on [.24609375,.25] m. Its coefficient is initially zero but its test overlaps the smooth seed with the smaller surface term. The adjacent flat region crosses at 333.618 Pa. R storage stays stable throughout 0–600 Pa. Extrapolating the manufactured affine data far beyond that interval gives its first zero near the central cusp (about 10380 Pa at 256, two symmetric rows). That extrapolation describes a frozen candidate derivative only.

## Power when χ changes

Use λ=G/η, t_c=Ga/H on support, r=t−f−t_c and ȧ+λa=q+sₐ. There is no flow across these boundaries. The product rule gives

~~~text
t q = f q + ė_c + 2λ e_c + Ga² Ḣ/(2H²) + r q − t_c sₐ .
~~~

With a=χU, U̇+λU=V and ∫χ=1, prescribing q=χV requires **sₐ=Uχ̇**. Its integral vanishes. The spring traction GU/I is then constant, so ∫t_c sₐ also vanishes under this particular redistribution assumption. If sₐ=0, compatibility gives q=χV+Uχ̇. Then ∫r q contains U∫r χ̇ even when ∫χr=0. Uniform f makes ∫f Uχ̇ vanish. The two alternatives have different local rates or require a distinct transfer. A nonzero reaction work needs its own physical account.

Perturb the middle Bernstein test on [.3125,.375] m at 16 cells by ε≥0. Its mass is 1/48 m, δI=.25 m per unit ε. Rebuild χ and a at fixed U using the perturbed H everywhere. [One-sided energy differences](variation.csv) at 1e−10 give .874304034 Pa on the discrete ramp. The two integrated contributions to Uδχ are +9.54324e−5 and −9.54324e−5 m per unit ε. Taking the continuous right extension t_c=GU/I into the new support, the additional reaction work is **+.0564500 J/m² per unit ε**, or 2.70960 Pa per test integral. In the uniform case the corresponding density is .000162 Pa on this finite mesh and tends to zero with the shear error. The ramp term is comparable to the activation margin. Its disposition as exchange, storage or dissipation requires a model. The positive R row above is conditional on using the storage derivative alone.
