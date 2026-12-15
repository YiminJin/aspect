# Stage 12D · One physical midpoint age field

**Keep the station midpoint rule for the fixed elastic band.** Interpolating the actual station ages restores second-order mechanical slip in both peak and line-and-time RMS norms at 55 and 110 MPa. For the 55 MPa fixture start with a joint 0.25 Dc limit and 0.5/512 s ceiling. This pair beats the old 0.10 Dc run on peak slip at about 59% of its CPU cost. Spend the extra time for 0.10 Dc when peak age, RMS slip or final unloading matters.

**Strongest counterexample.** Even with a 0.10 Dc travel limit, loosening the ceiling to 0.5/32 s leaves a 0.03728 µm peak error near the end with the new rule. At 16 fixed steps both rules miss by over 7 µm. The age change cannot replace time resolution.

**Remaining limitation.** Once time is resolved, the conspicuous discrepancy here is spatial. A Q4 reaction polynomial jumps 6.624 MPa where two independently evolved passive stations differ by only 0.097 MPa. Test cut quadrature, station sampling and bulk resolution independently at matched times before using off-grid forces. This result gives no continuum accuracy guarantee and does not qualify the method for BP3, growing faults or general Maxwell history.

## What changed in the private Simulator

This is the fixed horizontal elastic band, N=16 with eight edges, 48 mechanical cuts (Q4 × Q4) and 256 material stations except where explicitly varied. The load multiplier is 8 min(t,0.5−t) in seconds, so the nominal 55 and 110 MPa amplitudes have multipliers 0, 2, 0 at 0, 0.25, 0.5 s. Pressure datum, frozen phase, homogeneous walls, B=1, L, signed A, M, arithmetic tails and the cold velocity guess are inherited. Each material station has one age and an accepted difference d=I−U in metres. R0 is separate.

The Simulator coordinates the ordinary trial and retry. The private growing-fault assembly evaluates native points at each Newton or search displacement z=h u, h=Δt/2. With F=H/(1+H), c=∫F/G dy, g=∫F (∂y zₓ+∂x zᵧ) dy, the local equations in SI are

    hW + cℓ R(W, A_h(θ,W)) = dℓ + gℓ
    hV + c  R(V, T)        = d  + g
    T_old = A_h(Pθ,V)               T_new = P A_h(θ,W).

P samples linearly with constant end continuation. A_s=θ exp(−x)+s(1−exp(−x))/x, x=s|v|/Dc, with the continuous limit at zero and Dc=1 µm. R in Pa is 959000 asinh[500000 v exp((0.75+0.01 log(T/1 s))/0.0137)]+4203173.4 v for numerical v in m/s. Age is positive in seconds. Speeds and resistance are signed. Only the true cut force supplies the bulk correction, endpoint and work. In the new cut return the age duration is zero after sampling the physical midpoint. The capacity still uses h. The retained legacy double-precision diagnostic is excluded from all decisions.

Read the derivative and the assembly transformation together. The native direct solver already supports a force identity row per cut. The new cross-cell entries go there. No outer fixed point or new force unknown is needed. The station result is reused at endpoint recovery. Only the material acceptance hook swaps the pending dℓ+2gℓ−2hW and publishes A_{2h}(θ,W), with the same signed W. The old control solves the stations only at recovery. The trial captures V and W before diagnostic reassembly. The time stepping plugin reads those arrays at execute and selects repeat or advance at determine_reaction. The initial call returns the ceiling without consulting a nonexistent trial. The final call processes the last candidate and leaves a positive proposal for ASPECT's end-time query.

```text
refactoring/phase-field-fault/results/normal-cut-midpoint-age/CONTRACT.md
refactoring/phase-field-fault/results/normal-cut-midpoint-age/midpoint.h
refactoring/phase-field-fault/results/normal-cut-midpoint-age/assemble.py
refactoring/phase-field-fault/results/normal-cut-midpoint-age/controller.cc
refactoring/phase-field-fault/results/normal-cut-label-history/stations.h
refactoring/phase-field-fault/results/normal-cut-label-history/build.py
refactoring/phase-field-fault/results/normal-cut-signed-work/arithmetic.h
```

### Why the ages differ

At fixed rates A_h=θ+h−h θ |v|/Dc+O(h²). Since P1=1,

    (T_old − T_new)/h = [P(θ |W|) − (Pθ)|V|]/Dc + O(h).

The leading term vanishes when |V| equals the local θ-weighted mean of |W|. This includes rest, matching constant magnitudes and collocation with matching histories. For the same parent a linear average of positive speeds gave −0.145133 and an average across opposite signs gave +2.93159. Simultaneous sign reversal leaves the difference unchanged. Both methods approach Pθ on this fixed mesh.

At x=0.4418394903 m, t=0.2080078125 s the new 4,096-step solution gives incoming ages 0.608304 and 0.00319283 s with left weight 0.399229. The instantaneous V=403.212 µm/s and W=(245.457,621.937) µm/s give **−37.891704**. With these fixed rates, ΔT/h went from −27.6622 at h=2⁻¹⁰ s to −37.8800, −37.89152 and −37.89169 at 2⁻²⁰, 2⁻²⁶ and 2⁻³⁰ s. At 2⁻²⁰ the remaining 0.01168 exceeded the 10⁻⁴ slope check, so we extended the series. With the actual coupled midpoint rates recomputed from that same accepted parent, ΔT was −2.24276 ms at 2⁻¹⁴ s. At 2⁻²⁶ s measured ΔT/h was −37.89142 against −37.89160 from the two new trial speeds. The remainder fell from 4.350×10⁻¹¹ to 2.719×10⁻¹² s on the last fourfold reduction.

The first aging derivative diagnostic used δv=10⁻⁵ max(1,|v|) in µm/s. It crossed the cusp at station 12 with W=9.75×10⁻²⁵ µm/s, giving an absolute discrepancy 0.001571 s²/µm at h=2⁻¹⁰ s. The archived naive columns retain this counterexample. Centered 80-digit differences with δv=10⁻⁵ |v| away from zero pass the same 10⁻⁹ check on both branches. At exact rest the symmetric derivative is zero. The one-sided derivatives there differ.

## Independent fixed-space calculation

The Stage 12C static elimination of Q2/Q1 with the pressure gauge supplies S, Lₚ, c, J and P. Forces are now in MPa and displacement and integrated slip in µm. Using f for cut and b for station reaction, the independent residuals are

    p = S(fₘ−fₙ)+hV−Lₚ(λₘ−λₙ)
    q = c(bₘ−bₙ)+hW−J[c(fₘ−fₙ)+hV].

J interpolates integrated strain increments only. No step reconstructs the station parent from J fₙ. The mixed Newton solve eliminates the log-speed increments from the two residuals, retaining a dense correction in f. End forces equal twice the stage minus the accepted force. The reduced solve starts from zero force and prescribed station ages, independent of the FE solution. It uses the Stage 12C return only for large-step initialization. The supplied comparison is never imported.

The common ODE on each mesh has S ḟ=Lₚ λ̇−V, c ḃ=J(c ḟ+V)−W and θ̇=1−θ |W|/Dc, with instantaneous inverse signed resistance. BDF at relative tolerance 10⁻¹⁰ and Radau at 10⁻⁹ restart at the corner. Gauss integration of the dense trajectories splits at accepted integrator times and query times, using Q4 and Q6 respectively. Maximum BDF/Radau signed slip differences at 4,096 times were 5.64×10⁻⁸ and 8.54×10⁻⁸ µm at 55 and 110 MPa, at most 8.56×10⁻⁸ µm on the matched meshes. These are numerical sensitivity estimates. Errors below compare against BDF on the same mesh. Peak is the largest absolute error over endpoints and sites. RMS weights each endpoint by its accepted Δt and each site by its physical line weight, normalized by time and length.

### Slip error on fixed meshes

Each entry is peak / weighted RMS in µm. Orders use log₂ of the ratio on the last two grids. The full tables include all intermediate orders and extremum coordinates and times.

| Load and age | 512 | 1,024 | 2,048 | 4,096 | Last orders |
|---|---:|---:|---:|---:|---:|
| 55 old | .058926 / .003605 | .029524 / .001153 | .014758 / .000465 | .007380 / .000218 | 1.000 / 1.093 |
| 55 new | .017029 / .003267 | .004259 / .000819 | .001061 / .000205 | .000265 / .000051 | 1.999 / 2.000 |
| 110 old | .160614 / .011182 | .079716 / .004053 | .039751 / .001794 | .019857 / .000871 | 1.001 / 1.043 |
| 110 new | .086599 / .009235 | .021252 / .002343 | .005337 / .000587 | .001333 / .000147 | 2.002 / 2.000 |
| 55 collocated, both | .017660 / .003294 | .004321 / .000826 | .001080 / .000206 | .000270 / .000052 | 2.001 / 2.000 |
| 110 collocated, both | .095208 / .009335 | .024839 / .002367 | .006164 / .000593 | .001544 / .000148 | 1.997 / 2.000 |

On the 4,096-step offset mesh the old maxima at x=0.441839 m occur at 0.207764 and 0.452637 s. The new peaks at 55 and 110 MPa move to (0.620661 m, 0.143188 s) and (0.566839 m, 0.383545 s). The N=32 Q8 / 192-station collocated peaks lie at 0.500620 m at 0.144653 and 0.388062 s. Collocation removes the difference between rules to 1.84×10⁻¹² µm across the discrete solves.

**The bias is visible without comparing maxima at different points.** Holding x=0.44183949 m, t=0.2080078125 s and the spatial mesh fixed, old minus new slip is +0.060275, +0.029755, +0.014801 and +0.007384 µm. Against the common reference the new signed error there is −0.0013494, −0.0003385, −0.0000847 and −0.0000212 µm. The old rule underestimates the stage age locally and permits more slip. The control, fixed-parent expansion and disappearance of the shift at collocation support the age-sampling explanation.

The large coarse error has a different signature. At x=0.620661 m in steps 9–12 of 32, the old errors are −3.585, +4.750, −1.601 and +1.314 µm. The new errors are −3.586, +4.753, −1.599 and +1.314 µm. Rates remain positive. Both calculations underresolve acceleration.

![Time refinement and accepted-time comparison](time.png)

*Figure 1. Upper panels show endpoint slip errors under uniform refinement. Lower panels separate alternating errors at one cut from the maximum absolute error at each accepted Simulator endpoint. The latter uses the duration ceiling 0.5/512 s. Run the review step below to regenerate both figures.*

## Simulator evidence

Hold history, phase, geometry and compression fixed. Differentiate only in free z and pressure directions. The station solve supplies W′=gℓ′/[h+cℓ(Rᵥ+Rₜ Aᵥ)] using the station partials. Each sampled Aᵥ W′ feeds T′. The instantaneous cut derivative f′=(Rᵥ g′+h Rₜ T′)/(h+c Rᵥ) uses its own partials. The cross term therefore has a negative sign in the force identity row. The direct bordered solver sums locally owned gradient contributions. This test uses its full-row import and the fixed Cartesian geometry. It does not qualify a distributed iterative backend, arbitrary phase variations, lifted wall velocities or moving geometry.

### Tangent and acceptance controls

Centered perturbations of amplitude 10⁻⁴ through 10⁻⁶ use the same converged candidate and physical parent, a sine direction on free velocity and pressure rows, fixed phase and the original pressure datum. At 10⁻⁶ the 256-station single-rank residual errors relative to the maximum difference in each row group are 1.01×10⁻¹⁰ momentum, 8.56×10⁻¹¹ continuity and 3.31×10⁻¹⁰ phase before bound elimination. Deleting only T′ raises momentum error to 0.0118 and phase error to 0.109. Continuity is unchanged.

The 256-station layout happens to sample inside each cut's own element. Reducing to 64 stations places 16 interpolants across a boundary. On three ranks 32 cuts are split, including ten of those 16. On that intersection the relative force action error falls from 2.66×10⁻⁶ at perturbation 10⁻⁴ to 2.71×10⁻¹⁰ at 10⁻⁶. Deleting T′ leaves 0.120. The split momentum error is 1.05×10⁻¹⁰ versus 0.00815 with the term removed. The original tests require relative error below 10⁻⁸ in all three groups and omitted error above 10⁻³ except continuity. At identical Q8 cut and material coordinates the four-step Simulator runs agree through 0.5 s to 1.20×10⁻¹² µm/s, 9.25×10⁻¹³ MPa endpoint force and 9.55×10⁻¹⁵ s age.

The native signed-work gate rejects both missing weight and wrong reaction. Mean-preserving redistribution passes work but fails local rate balance on one and three ranks. The injected nonfinite check stops before publication. These five expected failures are retained in the attempts table. A forced 0.25 s repeat matches the clean 0.125 s first step exactly. The serial two-step restart is identical. One to two ranks, and the direct one to three rank split, have zero physical entries outside 10⁻¹⁰+10⁻⁹|reference|. All 3,490 assertions in 86 unit cases pass. On two ranks the two mature R0 startup profiles through 1 s, compression and mesh compare byte for byte with Stage 12C.

The controller starts at the ceiling. With r=Δt max(max|V|,max|W|)/Dc, the next proposal is the smaller of the ceiling and the current duration times min(1.35,max(0.1,0.85 cap/r)), with factor 1.35 at rest. The harness permits 35 percent growth. Crossing the cap repeats from the same parent. A repeat clips at the corner or end measured from the original start. We compare the two pre-diagnostic arrays with the controller maxima and with the accepted cut and station exports. For every attempt we also compare the input ages and both parts of d bitwise with the last accepted arrays. Independent checks use the actual duration, interpolated age, local law, endpoint inventory and pointwise native signed and absolute increments. Only the native cut work enters the balance. Absolute travel applies the absolute value locally before integration through depth.

At cap 0.25 the new run first rejects step 135 after 134 acceptances. Reloading the checkpoint for step 136 reproduces a rejected 0.782951 ms trial, including the original rates. All 24 common accepted steps 136–159 reproduce exactly. The short restart ends at 0.1385 s after a clipped last duration. Two ranks reproduce the two repeat decisions and the four common unclipped endpoints through step 139, with maximum differences 1.56×10⁻¹⁵ s in age and 7.40×10⁻²⁰ m in d. Starting at that same checkpoint with the inherited projected vertex rates instead admits 0.280377 Dc at a reported 0.215247 Dc. Four of its five acceptances exceed the true cap, reaching 0.304169 Dc. This disqualifies projected rates for this decision.

### Accuracy and cost through 0.5 s

The matched 16-step 55 MPa control reproduced the Stage 12C accepted record byte for byte. Both methods peak at a sampled time of 0.171875 s there, well after the actual 0.140618 s cut maximum. All four adaptive runs use the 0.9765625 ms ceiling. Each trial starts with the same cold guess. Errors refer to actual accepted Simulator endpoints evaluated against the common BDF solution. The reduced replay takes the actual duration sequence and no physical fields from ASPECT.

| Rule | Accept / reject | Newton corrections | Direct solves | Wall s | CPU s | Peak / RMS slip error µm |
|---|---:|---:|---:|---:|---:|---:|
| Old uniform | 16 / 0 | 31 | 47 | 28.3 | 13.0 | 7.44940 / 1.20836 |
| New uniform | 16 / 0 | 31 | 47 | 27.6 | 14.2 | 7.45492 / 1.29052 |
| Old 0.25 | 806 / 3 | 1,298 | 2,107 | 1,601.7 | 572.0 | .019147 / .001529 |
| New 0.25 | 816 / 3 | 1,316 | 2,135 | 1,671.6 | 634.3 | .005359 / .000948 |
| Old 0.10 | 1,438 / 7 | 2,570 | 4,015 | 2,282.4 | 1,076.3 | .007700 / .000531 |
| New 0.10 | 1,438 / 7 | 2,570 | 4,015 | 2,389.6 | 1,184.0 | .002483 / .000498 |

The session server restarted during the 0.10 pair and interrupted the launcher wrappers. Both ASPECT processes and the one-rank timers continued uninterrupted. The launcher exit codes are unavailable for this pair. Their wall times are measured inside MPI, excluding launch. Both logs explicitly terminate at end time and the final records and all intermediate attempts pass the same checks. The 7,200 s outer timeout was no longer enforced after the interruption. Both completed well within it.

Costs include every attempted projection and Newton solve. The direct UMFPACK path has no Krylov iterations. Six corrections per trajectory at 0.25 and fourteen at 0.10 belong to discarded steps. There were zero backtracks and zero inner failures. At 0.10 even the correction counts agree, with 2,176 versus 2,123 residual polishes. The new station evaluations and derivative assembly are included in the measured 10.9% and 10.0% CPU increases at the two caps. This is an end-to-end comparison, with no isolated timing claim for the Jacobian. Maximum per-rank RSS was 300 MiB on these six runs. The tightest approach to the linear threshold was the old 0.10 run at 7.99786×10⁻¹³ against 8×10⁻¹³. The largest final mechanical norm was 9.64×10⁻¹⁴ against 10⁻¹³, with zero projected phase residual. The maximum point balance error was below 10⁻¹⁴ s⁻¹. Signed-work defects were below 8×10⁻⁸ of the existing gate on the four adaptive paths.

All accepted travel ratios were at most 0.249470 and 0.098341 respectively. The new 0.25 trajectory required a 14.067 µs step to land exactly at t=0.25 s, followed by growth limited to 1.35. The old trajectory landed with 383.65 µs. This alignment accounts for the extra steps, with no increase in rejected attempts. At 0.10 both land on step 1,171. Station maxima dominate at 1,380 of 1,438 accepted new steps. Four rejections occur in acceleration and three near the end of unloading in both 0.10 runs.

| Rule | Peak reaction error kPa | Peak age error ms | Native absolute µm | Station signed / absolute µm | Late slip µm | Final work J/m | Peak energy error J/m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old 0.25 | 18.703 | 2.9382 | .019164 | .005355 / .009335 | .003881 | 667.9747 | .04267 |
| New 0.25 | 5.294 | 2.9384 | .006881 | .005361 / .006893 | .002435 | 667.9985 | .02766 |
| Old 0.10 | 7.521 | 1.6875 | .007709 | .002485 / .004111 | .001566 | 668.0199 | .01429 |
| New 0.10 | 2.459 | 1.6876 | .004105 | .002486 / .004122 | .001594 | 668.0206 | .01448 |

Travel columns give peak absolute errors in the indicated signed or absolute quantity. Late slip uses endpoints from 0.45 s onward. The BDF work is 668.04994 J/m. At 0.10 the new rule slightly increases late slip, station travel and peak stored-energy errors. The peak mechanical gain at that cap is 3.10-fold while the RMS improvement is just 6.3%. Tightening the cap is more effective for age. The new 0.25 run costs less than the old 0.10 run and wins on peak slip, while the latter wins on RMS and age.

The BDF cut and station peaks are 1.233781 and 1.243863 mm/s at 0.14061775 and 0.14076680 s. Radau shifts each time by less than 0.4 ns. Both rules give sampled maxima at 0.1405765 and 0.1407483 s at 0.25, then 0.1406490 and 0.1407858 s at 0.10. Thus the cut timing error drops from 41 to 31 µs, and the station error changes sign at about 19 µs. These are actual midpoint samples. New cut peaks are 1.233993 and 1.233810 mm/s in order of decreasing cap.

Replaying each adaptive grid independently gives peak FE discrepancies below 1.53×10⁻¹⁰ µm signed slip, 6.19×10⁻⁹ µm native absolute travel, 2.95×10⁻⁸ MPa reaction and 4.03×10⁻¹¹ s age. Running the reduced controller freely reproduces every accept/repeat decision, with maximum proposal time drift 7.77×10⁻¹¹ s. The four adaptive peak slip errors agree with the supplied comparison within 4×10⁻⁹ µm. Independently reintegrated free momentum residuals at the midpoint and endpoint were below 3.49×10⁻¹⁴ and 6.97×10⁻¹⁴ in the scaled weak rows. External work minus stored energy change and friction work stays within 1.40×10⁻⁸ J/m. The Q2 displacement contraction at stations agrees within 1.59×10⁻²² m. The control and coupled solve errors are far below the observed changes under time refinement.

The cheap ceiling control confirms the need for both limits. At ceiling 0.5/32 s even the 0.25 Dc controller leaves 0.28650 and 0.04164 µm peak slip errors near t=0.4993 s. Tightening travel to 0.10 there leaves 0.13326 and 0.03728 µm near 0.498 s. A small midpoint speed can conceal fast variation. There is no evidence here for changing the integrator or weakening any gate.

## One-sided spatial check

Two passive systems use the active BDF path with zero feedback. We recover the quadratic integrated strain increment I from c f + Lₚλ−Sf by Legendre projection and integrate passive slip u and log age from zero slip and each site's own initial age. The passive reaction is (I−u)/c. Fitting I with the entire cut polynomial instead changed it by at most 6.7×10⁻¹³ µm. A copy at the native cuts prescribed the dense active age Pθ recovers the active force within 2.83×10⁻⁹ MPa. Thus the difference at identical abscissae with own ages isolates sampling and subsequent history at fixed driving strain.

At t=0.23046875 s, 55 MPa, x=0.6875 m ± 1 nm, values below are left, right, then right minus left. I is cumulative from zero load.

| Rule | Polynomial MPa | Passive MPa | Integrated shear µm |
|---|---|---|---|
| Q4 | 53.95874, 60.58280, +6.62406 | 53.86008, 53.95717, +0.09710 | 58.73508, 57.54383, −1.19125 |
| Q8 | 53.87917, 53.36516, −0.51401 | 53.85985, 53.93998, +0.08013 | 58.73068, 57.62792, −1.10275 |

![One-sided reaction profiles](space.png)

*Figure 2. The two neighboring cells and a zoom at the interface. Each side ends 1 nm from the edge. The load, active station spacing, N and time are fixed. The active trajectory is recomputed for each integration rule.*

Right-cell moments are means of f Pₖ on the cell mapped to [−1,1], in MPa. No factor 2k+1 is applied.

| Active rule | Force samples | P₀ | P₁ | P₂ |
|---|---|---:|---:|---:|
| Q4 | mechanical | 34.613053 | −8.308307 | 0.285938 |
| Q4 | passive at cuts | 34.614235 | −8.309325 | 0.286662 |
| Q4 | passive Q24 | 34.465127 | −8.153721 | 0.120712 |
| Q4 | passive Q48 | 34.465130 | −8.153722 | 0.120708 |
| Q8 | mechanical | 34.496996 | −8.193030 | 0.131625 |
| Q8 | passive at cuts | 34.462664 | −8.159944 | 0.100992 |
| Q8 | passive Q24 | 34.469277 | −8.168853 | 0.113799 |
| Q8 | passive Q48 | 34.469286 | −8.168859 | 0.113800 |

At Q4 the mean changes by +0.00118 MPa from age sampling and −0.14911 MPa from refining passive quadrature. At Q8 the changes are −0.03433 and +0.00662 MPa. The largest point difference at native abscissae rises from 0.00680 to 0.69251 MPa. Q8 alone does not resolve the station interpolation. Q24 to Q48 changes every reported moment by less than 9×10⁻⁶ MPa. Tightening both time solves from 2×10⁻⁸ to 10⁻¹⁰ moves each jump by under 7×10⁻⁷ MPa. The integrated shear still has different traces because a Q2 displacement need not have a continuous gradient. These comparisons isolate spatial sensitivity on the discrete band. They cannot identify the continuum traction.

## Reproduction and scope

Reviewed HEAD was `5f6d314780e6e9013d92ebe9efae2c6114831f0d` on `experiment/nodal-cohesive-friction`. There were no tracked differences and 137 pre-existing untracked files. The initial full porcelain status had SHA-256 `7e493e05603501e3399fe321707973f2f5e022d32abc3fa0dd61578a0959c448`. The supplied comparison was present under the singular name in the assignment, SHA-256 `77bff0a6722698a3d508b961dbf68c5d5125d60de083812980cfc56657b6d1a4`. We ran it with --full from scratch and retained the console output. Its results are independent comparisons. All four time reference pairs and the passive tests run without it.

The executable uses ASPECT 3.1.0 Release, deal.II 9.6.2, Trilinos 14.2, p4est 2.8.7, GCC 12.4.0, libquadmath and Open MPI 5.0.6. The private fixture plugin built with system GNU C++ 16.2.1. The inherited configure banner b67c17095 identifies the SDK. Unit 53 was rebuilt privately against the final Stage 12C cache (unchanged 18 and 22). The compiler reported an unused age parameter in the inherited station rate callback, which now returns the earlier trial. Executable SHA-256 hashes are `e5ab37492d55fb69efa24c64c90165d9fda9a9348f9a57a7c772cc3a79855072` for the cache and `d57d9b925e96f32747ae494f45f9841165647753aaf6e2a0d044130442515712` for the private trial. The plugin hash is `e11c39939035d875ad2c285543b0e85c691c54720a68b6c223d7d8318faab874`.

Use a fresh scratch destination at the checkout root with the existing Stage 12 Release SDK, pilot plugin and Python environment (NumPy, SciPy, mpmath, Matplotlib). The default rebuilds the private dependencies. The second invocation is an alternative using the local cache. It mirrors the recorded inputs with a new output path.

```sh
g=refactoring/phase-field-fault/results/normal-cut-midpoint-age
bash "$g/verify.sh" /tmp/stage12d-fresh

STAGE12C=/tmp/rf12c-bcf9bb892/updated \
PRIOR_RUN=/tmp/rf12c-bcf9bb892/experiment \
PRIOR_BP=/tmp/rf12c-bcf9bb892/bp \
bash "$g/verify.sh" /tmp/stage12d-cached
```

The measured run used /tmp/rf12d-5f6d31478. Run groups were started separately. The default script schedules sequentially. The recorded pairs ran concurrently, one rank per trajectory and one numerical thread per rank, with up to four local numerical workers including reference and control jobs. The three-rank split, two-rank restarts and two-rank R0 test are separately identified. Elapsed times include competition on a single available core. Compare summed rank CPU seconds for work and treat timing differences as single-run estimates. Each FE trajectory has a 7,200 s wall budget and a bound of 4,096 attempts. Checkpoints at multiples of 136 steps, full FE files and candidate arrays remain in scratch. The case generator refuses to reuse a run directory.

The following commands recheck completed scratch data and regenerate the figures. The reduced stage is required before review to provide dense solutions.

```sh
g=refactoring/phase-field-fault/results/normal-cut-midpoint-age
bash "$g/verify.sh" /tmp/rf12d-5f6d31478 review
python3 "$g/figure.py" /tmp/rf12d-5f6d31478/measure
git diff --check 5f6d31478 HEAD
git diff --name-only 5f6d31478 HEAD
```

The archived data correspond to scratch measure outputs. The attempt file uses (case, attempt) for identity across rejected steps. The hash is the first 16 hex digits of SHA-256 over the complete pre-diagnostic binary64 record, including incoming age and both parts of each accepted d when present. Endpoints and durations retain round-trip precision. The endpoint file reports each time's worst slip site. The replay table gives absolute maxima of FE minus independent discrete fields in µm, µm/s, MPa, s and J/m. The accuracy table gives FE minus common continuous-time reference with the same units. The fields table uses SI. The publication comparisons use the Stage 12B field-specific exports and report the number outside the inherited comparison threshold, excluding the nonphysical trailing part alone.

```text
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/temporal.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/uncertainty.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/parent.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/attempts.csv.gz
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/endpoints.csv.gz
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/accuracy.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/replay.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/cost.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/fields.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/forces.csv
refactoring/phase-field-fault/results/normal-cut-midpoint-age/data/moments.csv
```

Local commits `0d0f2def8` and `8aa700bea` contain the private trial and independent studies. Commit `c0e97f430` contains the Simulator audit, controls, figures and reproduction driver. Only this result directory and the working record change. The earlier baselines, production solver and acceptance policy are untouched.
