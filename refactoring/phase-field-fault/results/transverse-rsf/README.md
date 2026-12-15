# Can one regularized fault develop several frictional histories?

**Yes, if local ages evolve independently.** At exactly normalized mean speed, a one-part-per-million age perturbation gives speeds 1.91804 and .08196 nm/s after eight years without a restoring spring. With the historical profile's elastic stiffness the split is still 1.90397 and .09603 nm/s on a symmetric grid missing the center. Both tests keep the physical mean at 1 nm/s. A single section history removes this internal degree of freedom and still allows signed local redistribution.

**Keep one age for each identified, formed section.** The reduced test below preserves along-strike variation on oblique grids. It does not resolve contact identity, formation age, signed cancellation near zero or transfer to unsampled material stations. No growth, mechanics, acceptance or modeling decision changes here.

**August BP3 remains a separate question.** The stored restoring increment is measurable. There is also a startup discrepancy in the meaning of the stored cohesive force. At the sampled location the historical state was far from steady sliding. See `AUGUST.md` for the pressure and version discrepancy, measurements and first inconsistent row. There is no basis here for assigning the run's behavior to one mechanism.

![Speed histories, concentration and obstacle measure](sliding.png)

*Fixed positive inelastic speed, frozen geometry, no relaxation. A shows opposite ages on the half-shifted grid. B shows the separate zero-seed run at z=0 and 400 m. A and B use 12.5 m spacing. The dark lines in B and C show the imposed speed and its time integral. C samples the center or the closest negative point. D separates the error from using one sampled peak everywhere from the extra effect of a varying obstacle field. The extension length in the fixed-length control is 35.36 km.*

## 1 · Difference mode

Use the weakening constants in the supplied note and [SEAS BP3 specification](https://strike.scec.org/cvws/seas/download/SEAS_BP3.pdf). Take a=.010, b=.015, Dc=.008 m, p=50 MPa, U=10⁻⁹ m/s, V₀=10⁻⁶ m/s, μ₀=.6, ηᵣ=2670×3464/2 Pa s/m and 365.25 days per year. R=ap asinh(X)+ηᵣV with X=V exp[(μ₀+b log(θV₀/Dc))/a]/(2V₀). Integration starts at θ=(1±10⁻⁶)Dc/U. These data isolate the difference mode.

At steady sliding the log slopes A=500000.00462444 Pa and B=750000 Pa include radiation in A. Centered differences at 10⁻³, 10⁻⁴ and 10⁻⁵ in log variables agree within .00022 Pa. Write x,y,z for the normalized half differences in speed, age and slip. The common stress eliminates x=−(By+K Dc z)/A. In time u=tU/Dc the remaining rows are y′=−y−x and z′=x. The characteristic polynomial is

~~~text
r² + (A−B+K Dc)r/A + K Dc/A.
~~~

Numerical linearization of the **nonlinear** rate inversion and difference evolution agrees in polynomial coefficients within 10⁻⁹. This application of the [spring-slider stability criterion](https://doi.org/10.1029/JB088iB12p10359) gives Kc=31.24999942 MPa/m, a marginal oscillatory pair at Kc, growth at smaller positive K and damping above it. At K=0 the slip offset is neutral and the growing speed has e-folding time .5070094 yr. At fixed shear the same first-order odd mode leaves the mean unchanged. The nonlinear experiments impose the mean.

| K/Kc | x at year 8 | Max difference from refined supplied solver | Supplied solver step change |
|---:|---:|---:|---:|
| 0 | .918044303 | 9.25×10⁻¹² | 2.69×10⁻¹¹ |
| .5 | −6.20857×10⁻⁵ | 2.85×10⁻¹⁵ | 3.26×10⁻¹⁵ |
| 1 | −1.42222×10⁻⁶ | 5.02×10⁻¹⁶ | 3.67×10⁻¹⁶ |
| 2 | 4.76538×10⁻¹⁰ | 2.25×10⁻¹⁶ | 2.04×10⁻¹⁶ |

`checks.py` compares all 801 common output times. The supplied script uses a bracketed two-layer traction difference and DOP853 with ceilings .1 and .05 in u. The stack uses simultaneous inverse friction and an embedded RK45 here. Reversing the seed swaps the layers within 10⁻⁸ U. The zero seed stays exactly uniform. At K=0 the year 1 log growth agrees with B/A−1 converted to years within 10⁻⁷. The .5 Kc result illustrates why the sign of the final contrast alone cannot measure stability.

## 2 · What each stack measures

See `CONTRACT.md` for the equations and `profiles.py` for the actual columns. The imposed velocity is the integral of **inelastic** shear rate. For each point define α=χ Δz, W=Σα and nominal speed Vb=U/W. No measured W is rescaled away. Start from age Dc/Vb and zero accumulated slip. In the eight-year test multiply age by 1+10⁻⁶ sign(z) so the weighted seed is zero. A center node remains unperturbed. For the shared law the projected perturbation vanishes. In the separate 32-year run all initial ages are equal within a stack. Every point moves in the positive direction.

At each stage `sliding.balance` enforces one shear T=Rᵢ+Kᵢsᵢ and ΣαᵢVᵢ=U. It inverts sinh in scaled variables, normalizing the exponentials and iterating the radiation and negative-exponential terms. It rejects arguments below 10 or unresolved iterations. This is a diagnostic for the positive high-compression range only. A direct asinh substitution checks the result. Use the complete Kᵢsᵢ for work. Only a common spring offset can be removed in a difference equation.

| Law in data | Density χ in m⁻¹ | Restoring stiffness in Pa/m | Age |
|---|---|---|---|
| free | H/I | 0 | independent, isolation control |
| exact | H/I | G/I | independent |
| obstacle | H/I(ψ) | G/I(ψ) | independent |
| shared | one unit-weight section | G/I | single |
| Fei-CZM | (1−g)Γ on the identical CZM samples | GgΓ | independent |
| Fei | (1−g)Γ on the unit AT1 profile | GgΓ | independent |

In the exact and shared rows I=ΣH Δz over participating sites. The shared spring here follows from common traction, elastic compatibility and uniform initial offsets. There is no requirement that local q always have a fixed shape. The free row suppresses storage to isolate the age mechanism.

### Results at matched time

The rate diagnostic is max over mirrored pairs of |V(−z)−V(z)|/(2Vb). Fit its logarithm over the first year at .01 yr intervals. Values below use the half shift at 12.5 m spacing. The center sample is −6.25 m, the flank +393.75 m. Initial common ages differ between rows when W differs.

| Law | W | Early slope (yr⁻¹) | Odd amplitude at 8 yr | Center / flank speeds at 8 yr (nm/s) |
|---|---:|---:|---:|---:|
| free | 1 | 1.97235 | .91804 | 1.9180 / .08196 |
| exact | 1 | 1.9469 | .90397 | 1.9040 / .09603 |
| obstacle | 1.02896 | 1.8938 | 4.0945 | 7.9739 / .00893 |
| shared | 1 | absent | 0 | 1 / 1 |
| Fei-CZM | .85426 | 2.8265 | 39.357 | 92.144 / .000724 |
| Fei | .96368 | 2.2990 | 20.856 | 43.285 / .001170 |

Spatially varying K immediately drives **even** redistribution too. The fitted slopes there describe a transient about a changing background. They have no interpretation as uniform steady eigenvalues. Sampling the center puts a finite quadrature weight at the unseeded point. On that grid the eight-year Fei odd amplitude is only 5.72×10⁻⁷ while its center moves at 42.61 nm/s. Small odd amplitude can coexist with enormous center-to-flank variation.

In the long control S=1.0098432 m (126.23 Dc) at year 32. Here the grid samples z=0 and 400 m with h=12.5 m.

| Law | Speeds (nm/s) | Ages (s) | Local slips (m) | T (MPa) | ∫T dS (MJ/m²) |
|---|---:|---:|---:|---:|---:|
| exact and shared | 1 / 1 | 8.00×10⁶ / 8.00×10⁶ | 1.00984 / 1.00984 | 31.913 | 32.133 |
| obstacle | 7.934 / .00557 | 1.01×10⁶ / 6.98×10⁸ | 7.035 / .1108 | 32.506 | 32.166 |
| Fei-CZM | 94.81 / .000107 | 8.44×10⁴ / 9.59×10⁸ | 90.17 / .0374 | 30.826 | 31.066 |
| Fei | 42.66 / .000111 | 1.88×10⁵ / 9.39×10⁸ | 39.92 / .0485 | 30.789 | 31.160 |

With exact normalization and zero seed, independent uniform ages reproduce the shared result. Holding the obstacle K uniform while retaining its nonunit W also preserves equality in that control. Spatial stiffness variation can seed redistribution even without the odd perturbation. Conversely the exactly normalized perturbed stack proves that obstacle error is unnecessary for a split.

## 3 · Profiles, normalization and work

**Historical column.** Use the material constants in `AUGUST.md`. With α(d)=d(2−d), H=m d(1+d)/(1−d)² and m=10.19865, reconstruct the stationary CZM profile by ℓ²d′²=α(d)−α(.9)H(d)/H(.9). Substituting d=.9 cos²β removes both endpoint singularities. The half support is 622.438 m. Direct angle quadrature gives full I=173849.3552 m, versus 173849.3554 m integrating the interpolated profile in z. Cutting at d=.01 gives 173845.4273 m and the old logit table at .9 gives 173838.0551 m. The full elastic scale G/I=.1842975 MPa/m is well below the steady Kc. H can be large, so I exceeds the physical strip width.

Use P1 obstacle values on nodes z=(j+offset)h with h=800/n m, n=16,32,64 and offset zero or one half. The half domain is 8 km, shortened by half a cell at both ends on the shifted grid. Use zero flux, consistent mass and κₙ=2h²×10⁶ for square background cells. The column idealizes the transverse direction, with no along-strike variation, particle interpolation or mesh grading. At active samples d>.01, integrate with lengths h. Reconstruct the August table with 100 logit heights over [.01,.99] and 1000 profile points.

The obstacle solve checks primal feasibility, reaction sign and zero residual off contact. With a unit central obstacle and unit diffusion length on [−1,1], the free solution cosh(1−|z|)/cosh(1) gives maximum errors 3.22×10⁻⁴ through 5.02×10⁻⁶ over three halvings. A constant violates the free reaction equation. A linear ramp gives zero discrete bending penalty at all resolutions. Neither smoothness condition identifies a single age.

The normalization error has two scales. On the shifted grid at h=50 m, using the true peak with sampled H gives W=.97942, using the missed peak everywhere gives 1.23704 and solving the obstacle gives 1.23756. At h=3.125 m the corresponding numbers are 1.00004, 1.00111 and 1.12368. The diffusion length shrinks with h. Keeping it at 35.36 km gives 1.00452 at that finest spacing. Halving the outer extent at fixed ratio gives 1.09228. Thus refining the original ratio does not just improve peak sampling.

**Published local update.** Use the [Fei et al. in-plane equations](https://arxiv.org/abs/2503.06576v1), Eqs. 6, 10, 18–20, 26, 30, 32–33, 50 and Appendix A, with the [publication identified in the note](https://doi.org/10.1002/nag.70416). The comparison uses the fixed-direction, fixed-compression elastic specialization. No claim is made about their rupture examples. Use their functional forms with the stack material constants, n=2 and the shape choice 20 from the horizontal fault example. Here m=3Gc/(8ℓHt), Ht=cohesion²/(2G), g=(1−d)²/[(1−d)²+md(1+20d)] and Γ=3(d/ℓ+ℓd′²)/8. The cross-control uses the historical d and its first integral. The other test uses d=(1−|z|/(2ℓ))² inside |z|<2ℓ, zero outside, taking the common one-sided value of d′² at the cusp.

The independent increment check forms matrix shear, subtracts GΓΔs to get interface shear, then mixes them with g. The recovered stiffness agrees with GgΓ to 2×10⁻⁶ Pa/m for 1 cm slip. Using GΓ alone misses by over 50 MPa/m. For the AT1 profile ∫Γ dz=1 analytically, while ∫(1−g)Γ dz=.96374035 by direct quadrature. At 6.25 m, W=.963771 and .963725. Uniform local speed therefore represents only 96.374% of that speed across the band in the continuum.

Under bounded shear and bounded interface resistance, Kᵢ>0 bounds unidirectional sᵢ. With an imposed positive inelastic speed on a finite grid where every Kᵢ>0, shear must eventually grow since S≤T Σαᵢ/Kᵢ for positive R. An AT1 sample at the center has K=0. Missing it gives minimum K=.001915, .000472 and .000117 MPa/m as h halves. These limits are not interchangeable. Near-center slip with the center sampled grows from 10.06 to 20.01 to 39.92 m at year 32. The shifted values are 5.40, 10.37 and 20.32 m. There is **no resolved pointwise center history** on these meshes. That finding does not by itself predict a finite-duration rupture error.

**Balance.** For total shear T and local slip sᵢ, the elastic and inelastic checks use

~~~text
S = Σαᵢsᵢ = U time
Dwall = S + L(T−Tinitial)/G
∫T dS = Σαᵢ∫Rᵢ dsᵢ + ΣαᵢKᵢsᵢ²/2
∫T dDwall = ∫T dS + L(T²−Tinitial²)/(2G).
~~~

Use L=16 km including the elastic exterior. The wall moves in response to shear changes and can unload or reverse while every local slip increases. For Fei recover matrix shear from R and GΓs, then integrate its change divided by G. At 32 years in the centered AT1 test, 39.92 m of local slip, .54586 m of wall motion and 1.00984 m of inelastic slip describe the same solution. The wall work is 16.66 MJ/m² versus 31.16 MJ/m² inelastic work. The difference is elastic unloading.

Across 72 primary runs the largest direct traction defect was 2.54×10⁻⁵ Pa, mean speed error 7.33×10⁻¹⁴ relative, slip error 1.00×10⁻¹⁴ m and elastic-subtracted wall defect 2.39×10⁻¹³ m. The inelastic work balance closed within 2.87×10⁻⁷ J/m². Direct trapezoidal wall work from .01 yr output agreed within 1.83×10⁻⁸ relative. Guards of 10⁻⁴ Pa, 10⁻¹¹ relative speed, 10⁻¹⁰ m, 10⁻⁴ J/m² and 10⁻⁶ relative wall work allow floating-point and output quadrature error well below the observed model differences.

## 4 · Numerical uncertainty

The main comparison integrates continuous ageing with DOP853. In units Dc/Vb, use ceiling .25 and relative tolerance 10⁻¹¹, with absolute tolerance 10⁻⁶ times that value on dimensionless departures and work. At n=64 repeat every case at (.5,10⁻¹⁰) and (.125,10⁻¹²). Compare every site every .01 yr. `temporal.csv` includes the largest coarse discrepancy, 1.451×10⁻⁵ U in centered long Fei-CZM near year 2.20, above the 10⁻⁵ U comparison target. The next difference there fell to 7.13×10⁻⁷ U. The largest changes over **all** fine comparisons were 1.18×10⁻⁶ U, 7.98×10⁻⁷ relative age, 1.15×10⁻¹⁰ m local slip, .591 Pa and .000115 J/m². These are measured differences, without a rigorous bound on the continuous solution.

`appendix.py` separately implements the published backward-Euler age (θₙ+Δt)/(1+VΔt/Dc) and positive-slip stress update. It solves all log speeds and common shear by Newton with the age derivative, using the full matrix/interface mixture. At n=16 with the odd seed, 128, 256, 512 and 1024 steps per year give maximum speed errors .623, .312, .156 and .0783 U on center and .802, .406, .203 and .101 U shifted, sampled 32 times per year. The errors halve as expected. At 1024 steps per year the endpoint errors are only 2.06×10⁻⁵ and 2.60×10⁻⁵ U, yet peak-in-time shear errors remain 5.19 and 4.11 kPa. The time-continuous results above isolate the constitutive mechanism. A coarse backward-Euler trajectory would need its own temporal qualification.

## 5 · Reduced section verification

![Signed rate and grid convergence](rotation.png)

*The shaded strip is stationary in the exact signed rate. The right panel shows the range of sampled RMS errors across four angles and two offsets per spacing. The reference line is proportional to h².*

Use s∈[−2,2] m and |z|≤Z=.5 m. In metres, let Vₑ=U sign(s) sin⁴(π max(|s|−.5,0)/1.5), r=z/Z and

~~~text
q = Vₑ[1+.4(r²−1/3)]/(2Z) + Ur/Z
w = [1+.6 r cos(s)]/(2Z)
f = 30 MPa [1+.4 sin(1.3s)].
~~~

Thus ∫q dz=Vₑ and ∫w dz=1 independently. Interpolate q on Cartesian Q1 nodes. `sections.reduced` cuts the rotated strip at two Gauss stations per along-strike interval h. Split each normal at grid faces and integrate with two points per segment, exact for the quadratic restriction. T maps nodal rates to normal integrals. M is diagonal with entries ∫w dz and D holds along-strike lengths. For arbitrary station tests ψ the equation ψᵀD(MV−Tq)=0 gives V=M⁻¹Tq. Use its work-adjoint load TᵀM⁻¹Df on the Cartesian nodes. Check directly interpolated virtual work for both a random nodal variation and the manufactured field.

For 0°, 23°, 45° and 67° and grid shifts (0,0) and (.37,−.259) cells, h=1/4 through 1/64 m gave last orders 1.9976–1.9993. At the finest spacing RMS error was at most 1.67×10⁻⁴ nm/s. The lifted rate has zero transverse spread. The largest normalized weak defect was 1.95×10⁻¹⁵. The locally zero field gives exactly zero inside the stationary patch outside the interpolation stencil of the edges. With opposing shear the plateau residual reaches 8.33×10⁻¹⁶ U. No signed threshold or age update should be inferred from its sign.

Maximum discrete virtual-work defect was 2.09×10⁻¹⁶ W/m. Against independent adaptive integration of fVₑ the finest absolute error was below 4×10⁻⁷ W/m. Incorrectly weighting q again by 2Zw changes the work by .02182 W/m. Pointwise wV−q remains nonzero. The tolerance on the paired identity is 10⁻¹⁴ W/m, much smaller than either quadrature or wrong-measure errors.

As a negative control, enforce the exact normal derivative in every continuous bilinear cell of an 8×8 grid. The nullity is nine on axis and two at every tested oblique angle. Obliquity eliminates the bilinear coefficient, and continuity across both grid directions then matches the remaining affine functions of s. The best nodal relative error on a cosine wave is .918–.937 obliquely versus 4.2×10⁻¹⁶ aligned. This is locking. The reduced space avoids it for these complete straight cuts.

The current ASPECT route enters `CohesiveFaultSystem::assemble` from the Simulator's coupled midpoint solve. It gathers bulk quadrature moments, solves the Q1 curve balance, returns traction to the stored projection feet and recovers endpoint histories. The material publishes the accepted history. The independent cut calculation tests a different spatial operator. It exercises neither this assembled route nor distributed reduction. It supplies no interpolation rule between material stations. Stage 10D's unresolved spatial and signed-cancellation issues still apply. The mature prescribed route is untouched.

## Reproduce

Baseline `2a81420f38b97dcdedd246a29bfd099b6aba1a45` with no tracked edits. The author-supplied note and shooting script were already untracked and remain unchanged. Their SHA256 digests in that order are `c5fd0643daf661e2a06d61025da9638da90bccb65a13d18383960775b85ea743` and `e2072492edf0153ad042b420511f3fab73620f89d60a1c71844ddb1a77adbb75`. The script must be present in its supplied location. Use a fresh output directory. Omit the final argument when the private archive is unavailable.

~~~sh
p=refactoring/phase-field-fault/results/transverse-rsf
out=$(mktemp -d)
time bash "$p/run.sh" "$out/review" "$HOME/Documents/tmp/aspect/pf_rsf/bp3"
for file in "$p"/*.csv "$p"/*.png "$p"/*.txt; do cmp "$file" "$out/review/$(basename "$file")"; done
~~~

Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 and optional VTK 9.6.2. The runner uses one local process at a time and one numerical thread, no MPI, no ASPECT build. Full replay with archival extraction took 78.84 s. The 72 primary histories used 450,105 right-hand-side evaluations. Figures and tables reproduced byte for byte on this host. Compare numerically across different environments.

Read `sliding.py` and `profiles.py` together for the stack and `sections.py` for the transfer. `stacks.csv` stores endpoints, extrema, growth and closure. `history.csv` contains quarter-year records for n=64. `two_layers.csv` saves every fifth comparison sample. `normalization.csv` separates offset and diffusion effects. `temporal.csv` and `appendix.csv` record time errors and discrete correction counts. `sections.csv` and `rate_*.csv` supply the rotation figure. The archived distributions are separate in `august.txt`. No production class or interface was added.
