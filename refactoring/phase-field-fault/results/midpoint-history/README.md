# Stage 9C · Does the local shear history stay at rest?

**No, even from compatible initial data.** Growth can leave an incompatible endpoint. The local midpoint field can then be exactly equilibrated at every hold while the endpoint error reverses sign, without decaying. Under slip control the integrated rate vanishes to rounding. Under wall control the signed line rate also alternates. The signed increment can cancel over two steps while material stations accumulate travel.

**Recommendation.** Keep L and the production freeze. Matched time refinement reduces the error on this smooth ramp, but refining only the hold makes cumulative travel worse. A converged energy balance or a small signed sum cannot qualify the history. Check the endpoint error and integrated station speed on the intended loading history. The private damping control removes energy and induces slip. It needs a separate scientific decision. No integrator change or A/B selection follows here.

![Signed increment, near-center shear and line travel](hold.png)

*Stationary Q2 slab, 2,048 cells across 8ℓ. A and B use Δu=.1, one unloading step and four hold steps. Wall and slip errors nearly coincide in B. Error is the signed percentage relative to equilibrium at the nearest Gauss point to the center. The red curves use θ=.75 once, then midpoint. C shows ∑|V|Δt for a 1 s wall hold with four steps or with the ramp step duration. Logarithmic axes in C. Reproduction and data definitions are in the run record.*

The pre-comparison contract flags more than 1 pm of cumulative line travel or 1 pm of integrated local change in a quiet control. For age the comparison scale is 10⁻⁸ relative, about 29 ns at the refined final age. These thresholds test whether motion can be distinguished from numerical noise. Application accuracy requires a separate physical budget.

## 1 · Compatible start and measured equations

G=10⁶ Pa, GII=1 J/m², c=1,000 Pa, ℓ=1/32 m, Kf=12 Pa, m=24. The central .25 m has the Stage 9B symmetric DGQ2 Bernstein phase with zero end traces, both DG traces at interior faces and order-8 Gauss points. The rest of the .5 m slab is intact. Material coordinates are fixed. No friction, viscosity, rotation, advection, body force or damping in this first test. U=∫a dz is recoverable engineering shear integrated over the section, u=cU/GII equals U in mm.

The reduced calculation reads the actual Stage 9B phase at u=2.4, recomputes its t=GU/I and a=Ht/G at those same points and verifies all phase rows. I=∫H dz and H=m d(1+d)/(1−d)². The Q2 calculation first re-solves that initial state in its own velocity space. Across the main starts, maximum weak stress moment error was 7.1×10⁻¹⁵ Pa, local compatibility error zero and projected phase error ≤2.01×10⁻¹⁰. Intact points have a=0. The supplied script runs separately and never supplies the measured trajectory.

Ramp u from 2.4 to 3 over 1 s, then fork the exact same history. Unload linearly over 1 s to Uend/2 or Δend/2 where Δend=Uend+L Tend/G uses the actual endpoint reaction. Hold the chosen variable for 1 s. At each arithmetic midpoint minimize the elastic response subject to that one control. The phase equation is

~~~text
R = Kf(∫N dz + Kd) − ∫N Y dz,       Y = H′(d) t²/(2G)
K = 2ℓ² times the SIPG gradient action, penalty 90/Δz.
dₙ ≤ dₘ ≤ (1+dₙ)/2,                 d₁ = 2dₘ−dₙ < 1.
~~~

The immutable accepted endpoint supplies the lower bound. Stage 9B snapshots supply guesses only after initialization. Before every reflection check original free rows, bound signs and mass-scaled projection, excluding prescribed walls. A retained-phase trial is accepted only when those tests pass. Failed retention is investigated with the full phase solve below. The 44 main ramps gave projected error ≤4.92×10⁻¹⁰, free residual ≤2.70×10⁻¹² J/m² and zero wrong-sign residual. Cumulative obstacle work per ramp was below 9.72×10⁻¹⁴ J/m² in magnitude. The private solver uses the Stage 9B bordered Newton correction and no changed production tolerance.

### The spatial test

In invariant simple shear the only velocity component is tangential. Continuous Q2 on the transverse mesh has cell derivatives in span{1,ξ} with one prescribed integral for fixed walls. Incompressibility is automatic. The stress must have the moments of a constant T against these two tests in every cell. This does not impose pointwise isostress. Define K₀=1/(1+H). Solve the two moment equations for the affine C with ⟨K₀C⟩=1 and ⟨ξK₀C⟩=0. Write p=K₀C. For frictionless mechanics,

~~~text
t = T p,       a = H t/G,       J = ∫H p dz.
T = GU/J under slip control,     T = GΔ/(L+J) under wall control.
~~~

The total strain is TC/G and is affine at the compatible start. Each reflected increment remains in the derivative space. Differentiate both cell moments before changing T. The derivative of J is b=∫NH′p² dz by the moment equations. For fixed U add T² bbᵀ/(GJ) to the fixed-T phase tangent, replacing J by L+J for wall control. With p=1 this reduces to Stage 9B. Two direction shapes and both controls gave action errors below 1.83×10⁻¹¹ J/m² at centered perturbation 10⁻⁵. Omitting the reaction derivative gave errors above 2.15 J/m².

An independent global assembly shares the continuous Q2 nodes, meshes both intact flanks and sets both displacement increments to zero on the hold. It solves

~~~text
∫v′ [tₙ+G(aₙ+δγ)]/(1+Hₘ) dz = 0,    δγ = derivative of half-step displacement.
~~~

For Δu=.1 on 128, 512, 1,024 and 2,048 cells it reproduces the first hold stress to 10⁻¹⁰ Pa and shear to 10⁻¹⁰, with independent signed slip agreement within 10⁻¹³ m. The additional projected-parent run tests the effect of representing stress in DGQ2. On the coarse grid this changes the first predicted wall increment from −5.092140 to −5.091721 nm. The Q2 ramp's maximum midpoint stress spread relative to its weak reaction falls from 4.533 Pa to .540, .156, .0405 and .0102 Pa at 128, 512, 1,024, 2,048 and 4,096 cells. The corresponding endpoint spreads are 4.595, .596, .179, .0468 and .0118 Pa.

## 2 · Reflection, timing and resolution

The elastic predictor is tₙ+Gδγ. Subtract G times the slip strain, using δγ=(tₘ−tₙ)/G+(aₘ−aₙ). The measured update computes that slip strain from the predictor and incoming a, then recovers stress and shear. For fixed d the exact equilibrium uses a*=HpU/J or HpΔ/(L+J) in its own test space. Reflection about that midpoint gives e₁=−eₙ for e=a−a*. The one-step wall unload therefore predicts first ΔU=2L(Uend−J Tend/G)/(L+J). For U control ΔU=0. Both identities pass. A control initialized directly at the hold equilibrium stays still for four steps in both spaces.

**First mismatch with rest.** On the 2,048-cell Q2 path at Δu=.1, the very first reflected growth endpoint already has max |a−Ht/G|=.003468 and ∫|a−Ht/G|dz=14.033 μm. At ramp end they reach .029630 and 39.156 μm. The equilibrium midpoint and converged phase rows cannot enforce nonlinear endpoint compatibility. No initial imbalance or velocity projection is needed to produce this.

| Δu | Reduced wall ΔU (nm) | Q2 wall ΔU (nm) | Reduced ∫abs(δa) dz (μm) | Q2 ∫abs(δa) dz (μm) | Q2 center error after first hold |
|---:|---:|---:|---:|---:|---:|
|.1|−88.02618|−88.02171|77.93124|77.91606|−5.209%|
|.05|−22.24862|−22.24703|19.96326|19.96570|−1.416%|
|.025|−5.57747|−5.57702|5.02104|5.02167|−.363%|
|.0125|−1.39533|−1.39521|1.25707|1.25723|−.0913%|
|.00625|−.348891|−.348862|.314378|.314418|−.0229%|

**Pass for resolved integral predictions.** The first four reduced comparisons on 1,024 and 2,048 cells agree with the supplied output to 4.45×10⁻¹⁷ m signed and 3.40×10⁻¹⁴ m absolute-local. The fifth is an extra refinement. For the primary 2,048-cell values sum the absolute changes to 1,024 and 4,096 (allowing growth on unload), the larger relative order-8/12 change measured at .1 and .0125 and a 10⁻¹³ m floor. The largest estimated relative sensitivities are .111% signed and .109% local for the reduction, .241% and .264% for Q2. These are empirical. The near-center point is more sensitive than the integrals, e.g. −5.312% versus −5.209% on 1,024 versus 2,048 Q2 cells. The nearest Gauss point moves with resolution.

* **Controlled U.** Signed change below 3.2×10⁻²⁰ m per primary hold step despite 77.92 μm of local change at Δu=.1 on Q2. Under U control the stress oscillation moves the walls. Under wall control the walls do no hold work.
* **Separate unload.** Two or four equal unload substeps reverse the first sign relative to one step with the same magnitude. Fixed-phase equilibrium varies linearly with the target. Splitting unload preserves the alternating amplitude and changes its parity.
* **Separate hold.** At Δu=.1 the Q2 line travels .3521, .7042 and 1.4083 μm for 4, 8 and 16 steps during the same second. Local variation totals 311.66, 623.33 and 1,246.66 μm. The four-step net is zero. The error survives repeated holds, so decreasing the hold timestep alone increases |V|.
* **Matched refinement.** For 6, 12, 24, 48 and 96 ramp and hold steps, Q2 line travel falls through 528.13, 266.96, 133.85, 66.97 and 33.49 nm. The last local total is still 30.18 μm. Step error decreases approximately quadratically with the ramp increment. Integrated absolute travel decreases roughly linearly under joint refinement. Even the finest tested path exceeds the quiet-control floor.

### Obstacle failures

**Retention is conditional.** The first coarse failure at Δu=.025 on 128 Q2 cells was wall unload row 96 at |x|=2. The last midpoint residual was 5.08×10⁻¹⁷ J/m². Reflection took the coefficient from 1.6534×10⁻⁷ through 1.8304×10⁻⁷ to 2.0074×10⁻⁷. On unload the surface row +3.229×10⁻⁷ minus drive 2.923×10⁻⁶ gave −2.600×10⁻⁶ J/m². The phase solve added 3.14×10⁻⁷ maximum damage in one correction.

At 1,024 and 2,048 cells the tested frictionless unloads and holds pass the lower obstacle. At 4,096 cells the edge resolves additional activity. For the .1 reduced ramp the first offending wall-unload row 9213 at |x|=1.998047 gives −6.776×10⁻⁵ J/m². A fresh solve from that parent adds up to 8.57×10⁻⁸ damage in 17 corrections and 1.16×10⁻⁸ more on the first hold. That hold gives −88.02775 nm. The corresponding Q2 value is −88.02747 nm. The reflected phase actually changes an active-set decision in the private growth solve. An exact fixed-d identity cannot be claimed there. The edge increments are small and grid dependent. Their continuum significance remains unresolved.

Secondary histories preserve the companion's 60-evaluation failures from 1.8 to 3.2 at midpoint u=3.15 and 3.175 and at the immediate 3.2 hold after .025 increments. With 2.4 to 3.2 at .1, the unchanged unload fails at row 3182 and the full phase solve takes 19 corrections. These are separate from the successful main ramp and the time update.

## 3 · Energy and a private damping control

All energies and work are per fault area in J/m². B=∫t²/(2G) dz includes both intact flanks, S=∫Ga²/(2H) dz uses each endpoint's own H, and F is the Stage 9B surface energy including faces. With δ denoting the full increment and f the signed line resistance,

~~~text
C = ∫[(tₘ−f)δa − Yₘδd] dz − δS
O = Rₘᵀ δd
Tₘ δΔ − δ(B+S+F) − f δU = C − O .
~~~

This follows from weak equilibrium, midpoint differentiation of the quadratic bulk and surface terms and testing the physical phase rows. For Δu=.1 the Q2 ramp wall work is .03114234 and the discrepancy is −3.02222×10⁻⁵, accounted for by the compliance remainder within 10⁻¹⁰. At .05, .025, .0125 and .00625 the discrepancies are −5.936×10⁻⁶, −1.375×10⁻⁶, −3.367×10⁻⁷ and −8.376×10⁻⁸. A small energy discrepancy does not imply small local rates.

At the coarsest primary Q2 ramp end, T=23.3583 Pa, Δ=3.011679 mm. Unloading at Tₘ=17.4527 Pa leaves T=11.5471 Pa. The wall hold has Tₘ=11.6351 Pa and alternates between 11.7232 and 11.5471 Pa. B alternates between 3.436×10⁻⁵ and 3.333×10⁻⁵ while S alternates between .00873383 and .00873486. F=.961626. Total storage stays constant and the local absolute inventory grows. That inventory is neither frictional dissipation nor station travel.

**Private control only.** On the first hold replace midpoint by θ=.75, enforcing the same held target at the weighted stage. Error is multiplied by 1−1/θ=−1/3. Subsequent midpoint steps preserve its remaining amplitude. At fixed walls quadratic excess energy falls by 8/9. Of 7.86441×10⁻⁶ excess the step loses 6.99059×10⁻⁶, including 1.72174×10⁻⁹ in bulk. The added bulk loss is (2θ−1)∫(δt)²/(2G) dz and the spring loss is in C. The first increment is −58.6811 nm and four-step net −29.3406 nm, with 146.70 nm line travel. The control trades artificial energy loss and induced slip for partial decay. It is not a strain reset.

## 4 · Resistance and actual consumers

After the elastic checks, use a linear dashpot with η=250,000 Pa s/m, then the existing signed A law with compression 200 Pa, μ₀=.06, direct effect .015, evolution effect .01, V₀=.0001 m/s, Dc=.001 m, age 10 s and zero radiation damping. These are illustrative controls. My first standalone coefficients inherited evolution effect .02 from the pilot. The Simulator correctly rejected them at the rate-strengthening guard. That set is excluded from the results. The accepted coefficients were rerun through both routes.

Recompute each incoming stress as t=Tp+f using the imposed ramp rate .0006 m/s, with a=H(t−f)/G. During the U ramp the same effective phase equations hold, with fresh midpoint age and total reaction for each law. From its own actual end Δ prescribe frozen phase, unload and hold over 1 s each. These frozen controls do not qualify freely evolving frictional damage. Some finer unloads violate a free-growth sign, with minimum row −.000857 J/m².

At fixed phase, solve the scalar balance below at each physical midpoint. In the Q2 space use J and the same p with t=f+pGUₘ/J. The signed line rate is constant along this plane.

~~~text
Uₘ = Uₙ + V Δt/2
G [(Δₘ−Uₘ)/L − Uₘ/J] = f(V, ageₘ)
age(h) = ageₙ exp(−x) + h (1−exp(−x))/x,    x=|V| h/Dc .
~~~

Use the continuous limit at zero and evaluate h=Δt/2 and Δt from the same parent. The pure shape term a−(Hp/J)U flips exactly at fixed d. Its integral is zero, so it cannot itself force the uniform line law. The wall constraint can transmit a signed error. Positive resistance also produces real relaxation. To separate them, refine the scalar equation both from the same ramp endpoint and from the **identical unload endpoint**. The dashpot has exact exponential time constant η/[G(1/L+1/J)], about .125 s. Its refined entry and final U agree with that solution to 10⁻¹⁰ m.

Q2, 2,048 cells, Δu=.1. The count is per 1 s unload and per 1 s hold. Travel is ∑|V|Δt during the hold. The same-entry columns refine only the hold.

| Law | Count | Travel (μm) | Same-entry travel (μm) | Final age (s) | Same-entry age (s) | Hold friction work |
|---|---:|---:|---:|---:|---:|---:|
| Linear |4|192.172|191.367|—|—|.036787|
| Linear |16|191.305|191.295|—|—|.036760|
| Linear |64|191.282|191.282|—|—|.036755|
| Signed A |4|12.5692|8.31686|2.869154|2.878751|6.952e−5|
| Signed A |16|2.11122|2.11093|2.910429|2.910430|4.486e−6|
| Signed A |64|8.38318|8.38287|2.910212|2.910192|7.063e−5|

Refining both intervals to 4,096 steps each gives 191.281 μm linear and 8.38216 μm signed, final signed age 2.908773 s. The age difference between 2,048 and 4,096 is ≤9.06×10⁻⁶ s and travel change ≤4.92×10⁻¹² m. Same-entry references use 1,024 and 2,048 steps, changes ≤1.17×10⁻⁷ s and 1.93×10⁻¹² m. Mesh changes between 1,024 and 2,048 cells at counts 4 and 64 are ≤2.47×10⁻⁷ s and 9.22×10⁻¹¹ m. These are sensitivity estimates, not rigorous bounds.

**Consequences.** The coarse signed hold starts with +10.4464 μm, ends with a negative increment, and has +8.32368 μm net. The final age differs from the same-entry reference by .00960 s, far above numerical uncertainty. At count 16 the large travel error is primarily inherited from unloading. Refining just the ramp to .0125 reduces the fixed-d shape error from 38.960 to .629 μm, yet the four-step signed age remains 2.86938 s. Resolving growth alone is insufficient. Neither the entire relaxation signal nor the entire age discrepancy can be attributed to the undamped local shape mode.

### C++ replay and publication

1. The material prepares the transported parent. The coupled system projects native quadrature contributions, solves MV+Kf=b for curve rates (K here denotes line mobility), then passes the interpolated resistance to CohesiveMaxwell. In `assemble_bulk_response` the local parent supplies σ=2tP, A=aP, P₁₂=½. The independent half-increment multiplies P. With elastic weight one, the local rate is 2(aₘ−aₙ)/Δt. Recovery reflects both tensors and phase and adds Δt times the signed and absolute **local** rates to the respective inventories. The work comparison uses the endpoint's own phase.
2. The postprocessor replays the real phase rows, point response, endpoint function, transfer and resistance integration on 128 cells. Each layout covers 28 cases with 9,216 phase rows each, across initial and late ramp, unload and successive hold states. Across one and two ranks the largest errors are 6.33×10⁻¹¹ Pa endpoint stress, 2.84×10⁻¹⁶ shear, 4.58×10⁻¹³ J/m² physical row, 5.87×10⁻¹¹ projected gradient, 1.10×10⁻¹² J/m² surface storage and 3.40×10⁻¹⁸ J/m² compliance remainder. Rate, resistance and accepted station age errors are below 8.76×10⁻¹⁸ m/s, 1.74×10⁻¹² Pa and 8.89×10⁻¹⁵ s. **Pass for operator agreement.** The coarse grid is deliberately diagnostic and underresolves the final shear concentration.
3. In the production route `finish_endpoint_recovery` publishes candidate vertex rates, tractions and signed vertex slip increments. `check_recovered_slip_moments` tests differences of signed inventories against MV. Absolute shear is transported, serialized and reported. It does not set friction or age. The material stages the candidate, projects stress to DGQ2 and transports native history. Only the accepted-step signal calls `accept_endpoint`. That call interpolates vertex rates to material stations and advances each age once. `timestep_rates` also supplies parent and candidate rates to the optional RSF controller, which checks slip and age budgets. No adaptive controller decision was exercised here.
4. **Frozen Simulator evidence.** A private provider injects the preceding unloading endpoint at step zero and prescribes both side traces from the Q2 solution. Top and bottom are fixed. This is an actual frozen hold, without a production growth step. The 128-cell central section plus intact flanks uses 2×256 cells. Initial stress is projected into DGQ2, changing point values by up to .906 Pa. Viscosity 10¹⁰⁰ Pa s makes the computed weight exactly one. A strictly interior straight curve leaves 10⁻¹⁴ m at each end, all integration points active. No geometric motion.
5. First frictionless step, no transport substeps. The raw and published increments are −5.092143 nm versus −5.092140 nm in the independent coarse Q2 solve. Accepted absolute inventory grows 22.26592 μm. The second raw increment is +4.45917 nm versus +5.09214 nm. The Simulator now takes transport substeps, unlike the stationary calculation. The largest native shear differences on entry and outgoing transport are .0004532 and .0004537. Relative to the transported incoming state the published recoverable increment is −82.338 nm. From accepted parent to published endpoint the integrated recoverable shear changes by **−169.186 nm**, signed inventory by +4.45855 nm and absolute inventory by +22.26769 μm. The vertex-slip total is −.632972 nm. **The second published endpoint fails stationary equivalence.** The discrepancy is visible across transport and stress projection. This test does not apportion it between boundary inflow, transport and reconstruction. Restart at the intervening checkpoint reproduces the second point and line export byte for byte.
6. A separate actual signed hold starts from its own projected unloading state. V=41.5318 μm/s, f=6.20320 Pa. The first signed travel is 10.38295 μm versus 25.0634 μm integrated absolute local change. The published station age advances from 1.894998 to 2.124130 s, matching the signed-speed calculation. At rest it would reach 2.144998 s. This tests physical consumption of V. It does not identify all of that difference as a time error.

**Scope remaining.** Preserve the second-step mismatch for a transport-specific comparison. Keep the next Stage 10B spatial transfer investigation separate. These results neither select a friction model nor establish a cause of any historical granite pulse.
