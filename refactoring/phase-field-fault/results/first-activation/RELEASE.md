# One coupled local step

## Equations and checks

[The section](SECTIONS.md) uses a fixed plane, zero incoming cohesive shear and 200 Pa incoming bulk shear. The wall and body inputs are identical to the frozen tests. At every trial in [release.py](release.py), [Section.evaluate](section.py) reconstructs H and F, solves the Q2 velocity moments, wall constraint and signed line equation, then integrates the new drive. In the invariant mode let Pᵢ now denote a transverse Bernstein function, mᵢ=∫Pᵢ dz, K the SIPG stiffness with coefficient k=2ℓ², and D the midpoint phase coefficients.

~~~text
rᵢ = mᵢ + (KD)ᵢ − ∫Pᵢ F′(dₘ)(T−βV)²/(2G Kf) dz
lower = Dₙ,   upper = (1+Dₙ)/2
pᵢ = Dᵢ − clip(Dᵢ−rᵢ/mᵢ, lowerᵢ, upperᵢ)
~~~

Physical rows are Kf rᵢ. On 8, 16 and 32 transverse cells, m,K come from actual C++ fracture rows summed over x and divided by 2 m. Each agrees with the independent cell and face matrices. On 64, 128 and 256 cells the same operator is assembled analytically. For the free rows differentiate mechanical equilibrium at fixed parent. The local rate source at fixed g,V is F′(T−βV)δd/κ. Project it into the gradient and line equations, hold W fixed and solve for δg and δV. The phase load derivative contains both F″(T−βV)²δd and 2F′(T−βV)(κδg−βδV), divided by 2G. The bound classification uses a local stiffness scale only to propose a step. The independent test always uses p above and the physical residual before row replacement.

The Stage 6 iteration target is max |p| < 5e−10, with a separate 1e−8 verification limit. The driver recomputes the full Q2 nodal momentum residual, wall reactions, line and point equations, work and bound signs before returning an endpoint. It requires absolute free residuals below 1e−10 J/m² and lower reactions ≥−1e−10 J/m². The accepted parent coefficients are read-only. Both the midpoint coefficients and their reflection satisfy the obstacles, the minimum accepted increment is exactly zero, and all endpoints stay below one. Positivity of the basis transfers these bounds to every point. No accepted upper rows.

[Centered actions](actions.csv) preserve the active set and recompute mechanics on both sides. At ε=10⁻⁴, maximum error over all normalized rows and meshes was 8.18e−10 against 1e−10 + 1e−9 times a free action norm of 4.35–4.74. Even the smallest error from freezing Y was .00147. The ε sweep also shows loss of precision at smaller ε in the stiff fine-grid rows.

## Release result

With uniform loading every coefficient remained at its incoming value, despite nonzero rate in the old support. With the ramp the first changing interval moved into the seed and every open upper plateau cell acquired positive phase. Reversing all signed inputs on 8, 16 and 32 cells reversed V and preserved phase. Values below use eight transverse Gauss points per cell. Slip is Δt ∫q dz and absolute slip is Δt ∫|q| dz. Energy and work are J/m².

| Cells | First changing cell left edge m | Peak d₊ at wall | ∫Δd m | V mm/s | Slip mm | Absolute mm | ΔΓ | Wall + body | ΣR_c |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|8|.125|.335405|.0675424|1.640768|.820384|.846468|.264068|.891597|−.013005|
|16|.125|.335102|.0675985|1.642890|.821445|.847636|.264491|.891733|−.013062|
|32|.09375|.334892|.0679612|1.645320|.822660|.849348|.264533|.891650|−.013057|
|64|.109375|.334913|.0679087|1.645054|.822527|.849145|.264533|.891661|−.013058|
|128|.1015625|.334910|.0679150|1.645093|.822546|.849172|.264533|.891659|−.013058|
|256|.10546875|.334908|.0679188|1.645116|.822558|.849189|.264533|.891658|−.013058|

[All solves](released.csv) include orders 3, 4, 6, 8, 12 at 8, 32 and 128 cells. On 8 cells the 3 to 12 change in wall phase is 6.33e−6 and in storage about 1.09e−5 J/m². On 128 cells the phase difference is below 1e−9. The absolute rate has a kink at shear reversal. At 8 cells even orders 8 and 12 differ by 2.66e−8 m in absolute slip. Signed slip agrees there within 1e−12 m. Counter-slip in the old band accounts for the gap between the two integrals.

[Support](support.csv) uses the exact incoming zero cells. A nonnegative quadratic Bernstein polynomial is positive on the open cell if any coefficient is positive. Every loaded mesh adds .25 m to the original .5 m support. The lower .25 m stays intact. For thresholds from 10⁻⁹ through .01 the detected new length in those same initially zero cells is unchanged. At 256 cells the length with a phase increment above threshold decreases from .39453125 m at zero to .35293 m at .01. Thresholds are postprocessing only. The peak is a wall response to a manufactured load.

At 256 cells, 301 free and 467 lower rows gave max |p|=8.79e−11, max free physical residual 3.44e−13 J/m² and minimum lower reaction .00078759 J/m². Over all accepted cases the largest momentum, point-force and rate projection errors were 1.14e−12 Pa, 9.10e−13 Pa and 2.39e−18 m/s.

### A point through private acceptance

The upper sample at z=.4999224411 m starts with (d,a,t)=(0,0,200 Pa). At midpoint (d,a,t)=(.1674538502,.00189535839,724.51654 Pa), q=.009476792 s⁻¹, f=164.51158 Pa and Y=4.89874 Pa. After checks the private driver returns (.3349077004,.00379071678,1249.03308 Pa). Its spring and bulk energies are .59240525 and .78004181 J/m³ and its local remainder is −.11021124 J/m³. The lower sample at −.4999224411 m has exactly zero d,a,q throughout, f=164.51158 Pa, and ends at 48.98772 Pa. [Both traces](native.csv) retain the actual Gauss coordinates. No seeding, neighbor transfer or storage reset occurs.

## Work and obstacle pairing

For each L point e_b=τ:τ/(4G)=t²/(2G), e_c=Ga²/(2H) on support and zero for the exact intact pair. Endpoint densities use the reflected fields at their own phases. With [the same measures as momentum](section.py), the work test is

~~~text
Γ(d) = Kf { ∫(d+ℓ²d′²) dz + k Σfaces [45 [d]²/l − {d′}[d]] }
W_obs = Kf rᵀ(D₊−Dₙ) = ΔΓ − ∫Yₘ Δd dz
R_c = (tₘ−f) Δa − Δe_c − Yₘ Δd
W = Δt (t_top W_top + ∫ bₓ uₘ dz)
D_b = Δt ∫τₘ:τₘ/(2η) dz,  D_c = Δt (G/η)∫(tₘ−f)aₘ dz
W_f = Δt ∫ f q dz = Δt β Vᵀ M V per unit line length
W − ΔE_b − ΔE_c − ΔΓ − D_b − D_c − W_f = ∫R_c dz − W_obs .
~~~

Here l is cell width, [d] is left minus right, braces denote the mean trace. The direct polynomial energy integral includes both face terms. The last identity follows by using Δa=Δt(q−Gaₘ/η) and the midpoint bulk update in the weak power equation. Zero normal speed and divergence give zero pressure work. At 256 cells the upper and lower reactions are +724.49386 and −124.49386 Pa, balancing −600 Pa integrated body force. The stationary lower wall does no work. The signed velocity under the body load changes with release, making body work positive here.

| Wall | Body | ΔE_b | ΔE_c | ΔΓ | D_b | D_c | W_f |
|---:|---:|---:|---:|---:|---:|---:|---:|
|.87123471|.02042352|.20957029|.11906531|.26453331|.08359196|.09263513|.13532031|

The physical defect is **−.0130580794265 J/m²**. The separately integrated changing-compliance remainder is −.0130580794247, the residual pairing −1.99e−13 and the corrected defect −2.01e−12 J/m². At fixed duration this remainder persists under spatial refinement. [Uniform time refinement](INTACT.md) demonstrates its time dependence. It is a discretization term and should be reported separately from losses.

The production diagnostic uses `solution_value(fields,i)−lower[i]`, where the phase value is already 2D−Dₙ. [Replay](replay.csv) also includes a deliberately unconverged but admissible ramp trial with a continuous .16 max(z,0) midpoint increment. At 32 cells the C++ row pairing is −.03476049 J/m². A midpoint-only pairing would give −.01738024. Both ranks and the independent energy difference confirm the full increment. This trial and the frozen ramp deliberately fail the free obstacle test.

## Discrepancies and limits

* [Starting guesses](starts.csv) from the exact parent converged in 5, 5, 7, 11, 19 and 35 corrections. At 256 cells a prolonged increment took two corrections with the same exact parent. Successful guesses and independent rank assemblies differed by at most 1.37e−11 in midpoint coefficients. The fine-grid difficulty mentioned in the brief did not recur on this parent start. This does not prove uniqueness.
* A discontinuous guess with increment .16 max(z_left,0) on all three cell coefficients stalled on 8 and 16 cells. At 8 cells the initial .02 jump gives row 14 a normalized residual of −1.752 m. The next iterate has a .5 jump, row 17 alternates between bounds with residuals near ±44.5 m, and max |p| remains .5. The interface penalty and clipping dominate. The analogous .01 jump on 16 cells also led to bound cycling. [All 50 evaluations](iterations.csv) are retained. No upper-clipped trial was published. Using the same linear ramp continuously at the three control coordinates converged in four and five corrections. This private iteration is sensitive to the starting guess.
* [Common frozen problems](matched.csv) agree with the supplied script at order ten within 1.47e−18 m/s in V, 3.47e−14 Pa in Y and 9.8e−15 Pa in stress RMS. The largest RMS difference using order eight is 5.98e−12 Pa. All comparisons happen after the independent solves.
* For release, the companion uses continuous P1 nodal bounds, piecewise linear incoming phase and exact momentum. [Space differences](spaces.csv) at 256 cells are +8.03e−7 in wall phase and +2.40e−8 m/s in V relative to its rounded output. To separate causes, [eliminate velocity](condensed.py) with C=κW+B tₙ−5Δ/16, V=∫H(C+Δr) dz/[κ+(κ+β)I], t=C+Δr−κV. Differentiate this quotient and solve the **same DGQ2 obstacle** with Y=H′(t−βV)²/(2G). [Result](condensed.csv) at 256 cells changes wall phase by 9.93e−11 and V by 2.44e−12 m/s from the Q2 velocity solve. The larger discrepancy remains with the phase space and its parent representation. Even in the uniform control the P1 interpolation of the convex seed overestimates compliance, giving a speed gap decreasing about fourfold per doubling. No reference values were adopted as solution data.
