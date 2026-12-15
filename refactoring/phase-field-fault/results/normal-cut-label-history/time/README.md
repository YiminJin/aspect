# Time error with fixed spatial operators

**Carry station elastic history in this test.** At 55 MPa the polynomial rule gives only 666.79 J/m mechanical work but 12,982.72 J/m from its off-grid station returns in its own time limit. The station rule gives 668.05 and 666.08 J/m. The two measures should be kept separate. The second number never enters the energy ledger. A station inventory test below pinpoints the source of the difference. Time refinement alone cannot repair the polynomial rule at this spatial resolution.

![Peak speeds, signed slip errors and their refinement](time.png)

*Figure 1. A and B show the semidiscrete time limits on the same velocity scale. The curves use 0.25 ms output spacing. Peaks in the tables additionally use the integrators’ accepted times and local maximization. C compares the two 32-step results at cut 31 against their respective time limits. Positive signed slip can have alternating error. D shows the largest slip error at any mechanical cut and accepted endpoint. This study fixes the 16-column bulk mesh, Q4 × Q4 quadrature and 256 labels on eight edges.*

## Independent calculation

The author’s review script and assignment give the equations to challenge. These tests use the existing Stage 12 independent elastic factorization and load. They reconstruct the mechanical response from native shear gradients, form the station interpolation by Lagrange products and evolve **total** station reaction for the station rule. They do not import the author’s review script. The two rules share both the mechanical operator and the linear age sampling matrix P. Each advances its own single station age array and feeds it back through P. The only change is the parent used in the station return.

* With D the diagonal of cut lengths and λ the imposed multiplier, set z=A⁻¹(pλ−Bf) in cumulative displacement units. Eliminating z gives U−U₀=Lλ−Sf. Here L=G D⁻¹ BᵀA⁻¹p and S=c Id + G D⁻¹ BᵀA⁻¹B. The code applies the bulk response once to the load and each unit opposing reaction, then integrates F(γ−f/G) over the band. It checks weighted symmetry and positive definiteness of DS. Pressure is in the mixed solve with the same gauge. The branch’s shear stress and strain use engineering conventions.
* Differentiation gives S ḟ=L λ̇−V. At the midpoint solve S(fₘ−fₙ)+hVₘ=L(λₘ−λₙ) and set fₑ=2fₘ−fₙ. Sample the incoming age by P before the exact half-duration aging update. For the station increment, J acts only on c(fₘ−fₙ)+hVₘ. This is a quadratic in x in each cell for this fixed band. Add c times either the station’s previous reaction or Jfₙ. Solve the scalar signed return at the label’s own incoming age. Publish the endpoint age with the same signed midpoint speed, using its magnitude in aging.
* Thus the station stage force is Jfₘ + (fℓ,ₙ−Jfₙ) + (h/c)(JVₘ−Vℓ,ₘ). The middle term vanishes in the polynomial rule. The final term can reduce a large extrapolation at finite h. As h→0 the polynomial rule imposes fℓ=Jf, while the station rule satisfies c ḟℓ=J(c ḟ+V)−Vℓ. In both time limits, use the instantaneous inverse signed law at the current physical age. Log age is a numerical coordinate. The load slope switches exactly at 0.25 s.
* Use MPa, µm, s and m for reaction, travel, time and spatial quadrature. D and the label quadrature integrate their respective works in J/m. The stored energy increment equals (K λ²−2λ LᵀD f+fᵀDS f)/2 with K=G pᵀ A⁻¹p. The mechanical external work rate is λ(K λ̇−LᵀD ḟ). Their difference integrates the mechanical dissipation fᵀDV only. Recover native absolute travel by integrating the magnitude of the local cohesive shear rate through depth. Taking the absolute value of integrated V would lose redistribution.
* In `replay.csv` the 32-step polynomial run matches the Stage 12B archive at all cuts and endpoints to 0.00883 Pa, 7.11×10⁻¹³ m/s, 1.11×10⁻¹⁰ s and 1.01×10⁻⁸ µm in force, rate, sampled age and signed slip. `omission.csv` erases the station history correction before each proposal. The resulting age and force arrays reproduce the polynomial trajectory exactly. The omitted update changes the 32-step station trajectory by up to 1.228 s in age and 0.1144 MPa in mechanical reaction.

## Time references and peaks

BDF at relative tolerances 10⁻⁷ and 2×10⁻⁹ and Radau at 10⁻⁸ all finish separately on each half interval. Absolute tolerances are 0.02 times relative tolerances in the stated coordinates. The analytic Jacobian agrees with centered differences to relative error below 8.1×10⁻¹⁰ at the test state. The fine BDF trajectory is each rule’s time reference. Max differences on 1,024 common positive times between Radau and fine BDF across all four problems are 1.02×10⁻⁶ µm slip, 1.01×10⁻⁶ MPa force, 2.84×10⁻⁷ s age and 5.03×10⁻⁶ µm native absolute travel. The largest difference in **station** signed travel is 0.00127 µm. `uncertainty.csv` includes the coarse BDF differences. Absolute travel and work use Q4 Gauss time integration of dense trajectories split at accepted and requested times. These cross-checks estimate numerical uncertainty, without supplying a continuum reference.

| MPa | Parent | Peak cut (mm/s) | Peak station (mm/s) | Peak contributing station (mm/s) | Mechanical work (J/m) | Station work (J/m) | Station inventory defect (µm) |
|---:|---|---:|---:|---:|---:|---:|---:|
|55|Polynomial|1.4850|973.284|665.149|666.792|12982.723|25753.528|
|55|Station|1.2338|1.2439|1.2439|668.050|666.077|9.18×10⁻⁷|
|110|Polynomial|2.5465|1122.540|809.077|3325.429|52425.504|22682.500|
|110|Station|2.5030|2.5319|2.5319|3324.063|3326.608|1.62×10⁻⁶|

The station inventory diagnostic in `limit.csv` is max |c(fℓ−Jf)−J∫V dt+∫Vℓ dt|. A compatible station satisfies this identity directly. The polynomial closure discards this component of the history, so the large defect is an observed consequence of that closure. On the cuts, independent time integration of V agrees with elastic equilibrium within 1.09×10⁻⁶ µm for fine BDF and the energy defect stays below 2.29×10⁻⁵ J/m.

* `peaks.csv` reports each peak’s actual four weights and cut forces. At 55 MPa the largest polynomial station speed occurs at x=0.68796535 m, t=0.23069633 s. Weights (1.464, −0.713, 0.347, −0.098) extrapolate from (56.84, 42.82, 25.54, 14.15) MPa to 60.16 MPa at age 1.027 µs. This station has zero weight at every cut. At 1,024 midpoint steps the peak occurs at the same station. Jfₘ=60.149 MPa but the finite-step term contributes −5.013 MPa. Peak speed is only 19.269 mm/s and max station |V| dt/Dc is 9.41, versus 0.618 on the cuts.
* Station 106 at x=0.43524767 m peaks at t=0.22868055 s. Weights (−0.0462, 0.1651, −0.3559, 1.2371) applied to (17.84, 28.90, 44.99, 57.26) MPa give 58.768 MPa at age 1.503 µs. Its weight 0.343114 at cut 19 reduces sampled age from the other station’s 0.91392 s to 0.60034 s. At **fixed** reaction that raises instantaneous speed from 0.15288 to 0.20771 mm/s. This sensitivity holds other inputs fixed. It does not simulate a different feedback history.
* The station rule peaks at station 170, x=0.62274767 m, t=0.1407668 s. Its history term reduces Jf=55.7112 MPa to 55.6996 MPa. Its age 5.521 ms has weight 0.343114 at cut 31. Sampled age there is 4.700 ms. The corresponding fixed-reaction speed is 1.232 mm/s versus 1.320 mm/s without this contribution. The largest cut speed occurs slightly earlier at that same cut. These are mesh-specific results.

## Midpoint error and bounded rejection

At x=0.62066051 m the signed slip errors at steps 9–12 are (−3.608, +4.740, −1.604, +1.297) µm for the polynomial rule and (−3.585, +4.750, −1.601, +1.314) µm for the station rule. The signed slips themselves at those times remain positive and increasing. The incremental equilibrium discrepancy at this cut is below 4×10⁻¹³ µm over those four steps. A small mechanical residual does not bound this transient time error.

| Uniform steps at 55 MPa | Peak slip error, polynomial (µm) | Peak slip error, station (µm) | Station RMS slip error (µm) | Station RMS age error (s) |
|---:|---:|---:|---:|---:|
|32|4.740|4.750|0.5650|0.02652|
|64|2.359|1.964|0.1462|0.01079|
|128|1.312|0.4783|0.04656|0.002633|
|256|0.6505|0.1210|0.01308|0.000654|
|512|0.4716|0.05893|0.003605|0.000160|
|1024|0.3087|0.02952|0.001153|0.0000392|

Here “station” identifies the rule. Slip denotes the mechanical U−U₀. `errors.csv` compares each result with **its own** fine BDF at matching accepted endpoints. Peak means the maximum absolute difference over space and time. RMS uses physical line weights on each set and dt weights over endpoint samples. `end_rms` is spatial RMS at the last accepted time. U and signed travel agree to the recorded numerical precision. The table also distinguishes absolute native travel, signed and absolute station travel, force and work. `cut31.csv` gives local slip, the signed error and equilibrium check. `steps.csv` retains local balance, work, energy, timing and both resolution indicators. At 110 MPa even 1,024 steps give peak U errors of 0.5830 and 0.07972 µm.

The private **reduced** controller discards a complete proposal when max |Vₘ| dt/Dc exceeds its limit, then retries the same immutable parent. The next dt is multiplied by 0.85 times the ratio of limit to observed travel with factors bounded between 0.1 and 1.35. Intervals stop at the load corner or final time. All attempted step sizes, indicators, correction counts and outcomes are in the compressed proposal tables. A separate 8,192-attempt cost bound stops the 55 MPa polynomial run limited at both cuts and stations to 0.25 Dc after 8,185 accepts and 7 rejects at t=0.148168 s. Errors for that row cover only this prefix. The station rule reaches 0.5 s in 458 accepts and 6 rejects. The cut-only indicator does not protect all stations.

`ceiling.csv` repeats the station experiment with independent duration ceilings. At 0.25 Dc a ceiling of 0.5/32 s leaves peak slip error 0.2865 µm near t=0.4993 s during unloading. Reducing the ceiling to 0.5/512 s yields 0.01915 µm in 806 accepted and three rejected attempts. Reducing the cap to 0.10 Dc at this latter ceiling yields 0.00770 µm in 1,438 accepted and seven rejected attempts. A bound on slip alone can miss rapid variation in small velocities. A next test should check this joint control in the full system before considering an integrator change.

## Reproduce

From the ASPECT root, choose a fresh directory for the numerical outputs. The scripts require NumPy, SciPy and Matplotlib. The adaptive files use local scratch between stages. The implementation reads only its own freshly generated dense trajectories.

```bash
g=refactoring/phase-field-fault/results/normal-cut-label-history/time
bash "$g/verify.sh" /tmp/rf12c-time-fresh
MPLBACKEND=Agg python3 "$g/figure.py"
```

One CPU worker and one numerical thread. `adaptive_cost.csv` gives accepted adaptive intervals, evaluations, factorization counts and costs. SciPy does not expose a rejected-step count here. The midpoint work tables include all proposed attempts and count condensed cut Newton solves, excluding the single bulk factorization shared by trajectories. Peak RSS is the process high-water mark, including retained earlier results. CPU time for the 1,024-step 55 MPa midpoint solve was 0.50 s for polynomial and 0.44 s for station. This comparison measures small dense systems. Full solver costs belong to the Simulator experiment.
