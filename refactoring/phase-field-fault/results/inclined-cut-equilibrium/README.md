# Stage 13B · Coupled equilibrium on a stationary inclined fault

**Proceed to a small, opt-in Stage 14 implementation of fixed elastic cuts in the existing cohesive solver.** The private Simulator solved the mixed problem through ramp, rejection, retry and unloading. The independent elimination reproduced the fields, native history and work. The clean retry and same-rank restart matched bit for bit. The two-rank runs exercised 96 split cuts and both directions of changed ownership.

**Strongest failed control.** Removing one normal segment from the area work on the first hold left 1.88534119 J/m against 1.90903351 J/m on the line. The defect was 1.24 billion times the allowed 1.91×10⁻¹¹ J/m. The Simulator aborted before publication, with the ramp state intact. Omitting the age derivative also failed decisively on the block connecting the two ranks.

**Limits.** The 0.25 travel cap exercises rejection. It underestimates work by **6.21%** and peak slip by **6.02%** relative to 32 subdivisions of each accepted interval. Closing the energy ledger at these coarse times gives no temporal guarantee. This is one smooth synthetic load and one fixed mesh. The private matrix and history are replicated, the factorization runs on rank zero and the checkpoint requires the same build format. No evidence here qualifies mesh convergence, production scaling, moving or curved cuts, adaptation, damage growth, finite relaxation, variable compression or BP3. R0 and ordinary ASPECT source remain unchanged.

```text
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/equilibrium.png
```

**Figure.** A shows attempts at their actual midpoints in ms with the hold shaded. B perturbs disjoint FE supports across two ranks at the rejected solution. C advances independent passive Q16 histories on every accepted Simulator increment and samples the independent Q16 solve at the same locations. D splits the 15 accepted intervals in the reduced model. Q8 and Q16 overlap at this scale. The dashed line in D comes from a separate adaptive clock.

## Problem and ownership

The unit square has 16 × 16 affine cells, zero Q2 velocity on all four walls and Q1 pressure pinned at (0,0). The 30° tangent and its counterclockwise normal define (s,r) about the center. The band spans |s| ≤ 0.375 m, |r| ≤ 0.0625 m. Fitted tangential Q8 and normal Q4 give 352 material cuts, 1,296 segments and 5,184 native points. Use the Stage 13A elastic calibration G = 80/3 GPa, H = 2G(60,000)/(85 MPa)² times 0.25×1.25/0.75² and F = H/(1+H). Uniform balanced initial shear τ₀ = 95 MPa and a₀ = H τ₀/G give d₀ = 0. Each cut starts at θ = 1 + 0.4 sin(10π(s+0.375)/0.75) seconds.

The whole-square body density in N/m³ is β r exp[−((r/0.08)²+(s/0.24)²)/2] t. Interpolate β/(2.46×10¹⁰ Pa/m²) through 0, 0.9, 1, 1, 0 at 0, 4, 8, 9, 13 times D = 0.9765625 ms. The complete cells use tensor Q8 independently of the band. All 1,922 free displacement and 288 free pressure entries are solved. The matrix includes 257 constrained identities, 2,467 rows in total and 120,297 allocated entries. There is no prescribed motion in the interior.

The contract gives the scaled weak form, units and comparison budget. In brief, at h = Δt/2 solve for z = h uₘ and πₘ = pₘ/G. Momentum uses cumulative displacement Uₙ+z. Continuity uses z. With Bᵢz = ∫Fγ(z)dr, γ = 2 t·ε·n, cᵢ = ∫F/G dr and dᵢ = ∫[F(τ/G+a)−a]dr, use one collocated return per cut per evaluation on each rank.

    hV + cf = d + Bz                             f = R(V,A_h(θ,V))
    A_h = θ exp(−x) + h (1−exp(−x))/x           x = h |V| / Dc
    R = 959000 asinh[500000 V exp((0.75+0.01 log(T/1 s))/0.0137)] + 4203173.4 V
    hq = F[(τ−f)/G + a + γ(z)] − a

Here V is signed in m/s, T positive in seconds, Dc = 10⁻⁶ m, compression 70 MPa and R in Pa. Use the continuous age limit and symmetric speed derivative at rest. The scalar branch requires h+cρ > 0 with ρ = Rᵥ+R_T A_h,ᵥ. Native hq contributes once through the shear correction −∫(a−a₀+hq)γ(test) dA. The tangent subtracts the local F-weighted shear product and adds Bᵀ diag(ds ρ/[G(h+cρ)]) B over entire cuts. The collocated second return is only a diagnostic.

At the endpoint use Uₑ = Uₙ+2z, πₑ = 2πₘ−πₙ, fₑ = 2f−d/c and check equilibrium using the positive line column, separately from the native midpoint scatter. The material advances native τ by 2G(γ(z)−hq), a by 2hq, signed and absolute shear by 2hq and 2|hq|, cut slip and travel by Δt V and Δt |V| and θ by the full-duration age map. Native stress here is the oriented shear component. The intact bulk response comes from U. The energy check replaces the intact shear square in the band by τ²/(2G) + G a²/(2H), relative to the initial state. Work per out-of-plane metre is Δt ∑ds fV counted once. A fixed phase contributes no energy increment.

### Private call path

1. A scratch copy of `Simulator::solve_single_advection_iterated_newton_stokes` dispatches after static advection through `MechanicalStep::solve`. The private material uses the Simulator's mapping, FE, DoFHandler, locally owned cells and distributed solution. The grid caches full-cell and irregular FEValues data by physical location, uses ASPECT strain and pressure work and builds the full cut sparsity. The irregular samples never enter the Cartesian history interpolator.
2. `Attempt::evaluate` rebuilds from a const parent at every trial. `FaultNewton::iterate` calls the residual, direction, line search and installation callbacks. UMFPACK on rank zero and a direction broadcast solve the actual mixed Jacobian. A fresh multiply checks Jδ+R. The direct backend has no Krylov iterations. The phase test is inactive. All directions took the full fraction, so no backtracking was required. The separate derivative sweep also evaluates 20 off-solution trials.
3. `InclinedBand::solve` writes midpoint velocity and pressure into ASPECT's trial vector and retains a provisional endpoint. `CutTravel::execute` reads converged speeds. With r* = Δt max|V|/Dc, veto above 0.25 and propose min(D, Δt clip(0.85×0.25/r*, 0.1, 1.35)), using maximum growth at rest. Clip to the next knot from the appropriate parent. The time stepping manager returns `repeat_step` or `advance` to `Simulator::run`. Only `post_accept_timestep` moves the material candidate into the accepted state. A rejected ASPECT trial vector can still exist. Every new attempt initializes its own z and pressure from zero motion and the accepted pressure, recomputes h, and ignores that vector.
4. ASPECT's material save/load carries an invariant layout followed by the accepted endpoint only. Canonical Q2 pairs and Q1 use x-fast order. Cut, segment and Gauss position identify the samples. The 248,832 layout bytes include ray, physical cell, s, ds, r and dr. Reload checks them exactly before restoring the 368,432 state bytes. Owners contribute native updates once, followed by replication. Binary128 covers section arithmetic and material histories. FE fields, cumulative work and energy use binary64.

Read the public Newton callback contract and the private evaluate/recover pair first.

```text
include/aspect/simulator/solver/fault_newton.h
source/simulator/solver/fault_newton.cc
source/simulator/solver_schemes.cc
source/simulator/core.cc
source/simulator/checkpoint_restart.cc
refactoring/phase-field-fault/results/inclined-cut-equilibrium/CONTRACT.md
refactoring/phase-field-fault/results/inclined-cut-equilibrium/equilibrium.h
refactoring/phase-field-fault/results/inclined-cut-equilibrium/recovery.h
refactoring/phase-field-fault/results/inclined-cut-equilibrium/material.cc
refactoring/phase-field-fault/results/inclined-cut-equilibrium/grid.h
refactoring/phase-field-fault/results/inclined-cut-equilibrium/derivative.h
```

## Simulator results

The 12.6953125 ms path took 15 accepted steps, one veto, 27 direct corrections and 79 evaluations including the probes. The ramp checkpoint is taken after step 8. ASPECT's startup step is numbered zero, so the deck requests checkpoint cadence 9. Each restart resumes before the same attempted hold. The clean run prescribes the successful duration at 8D without making the long attempt.

| Serial attempt | Δt ms | r* | Corrections | Midpoint ℓ² m | Endpoint ℓ² m | Candidate work increment J/m | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| 8 | 0.9765625 | 0.168302 | 2 | 5.50e−14 | 1.08e−13 | 0.93913643 | publish |
| 9 | 0.9765625 | 0.33256189 | 2 | 3.24e−18 | 1.08e−13 | 1.90903351 | discard |
| 10 | 0.62400275 | 0.21612297 | 2 | 3.23e−18 | 1.08e−13 | 1.23503205 | publish |
| 11 | 0.35255975 | 0.11635333 | 2 | 3.30e−18 | 1.08e−13 | 0.67372822 | publish at 9D |
| 16 | 0.94376248 | 2.83e−24 | 1 | 7.60e−19 | 8.72e−14 | 4.83e−24 | publish at 13D |

At cut 188 (s = 0.0253286 m) both attempts start at 7.8125 ms and θ = 0.530269412 s with 1.20347338 J/m cumulative work. Midpoint ages are 0.449486382 and 0.476250927 s. The rejected endpoint age 0.381078642 s is discarded. The retry publishes 0.427765425 s. The state hashes before both attempts equal the saved ramp hash `94ec61cdac76ee1f4398b1e76999007d3339c73c562e77c68b0516e443fb1b8c`. The accepted final work is 3.13404909208 J/m, maximum absolute slip 0.553503655 µm and minimum age 0.3658916 s.

| Path vs uninterrupted serial | Common attempts | Max Δtime s | Max Δf Pa | Max Δage s | Max Δslip m | Max Δwork J/m |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 15 | 0 | 0 | 0 | 0 | 0 |
| 1 → 1 | 8 | 0 | 0 | 0 | 0 | 0 |
| 2 throughout | 16 | 7.81e−17 | 1.20e−6 | 9.99e−15 | 2.09e−20 | 7.55e−14 |
| 1 → 2 | 8 | 2.08e−17 | 3.20e−7 | 4.11e−15 | 4.98e−21 | 2.58e−14 |
| 2 → 1 | 8 | 1.56e−16 | 2.33e−6 | 1.34e−14 | 2.80e−20 | 1.07e−13 |

The first restored parent matches the checkpoint source byte for byte in each direction. Both zero rows also match entire trial and candidate records, including the short retry. Across owners the largest displacement, pressure, native shear stress and absolute native travel differences are 9.41×10⁻¹⁸ m, 8.40×10⁻⁶ Pa, 3.34×10⁻⁶ Pa and 1.98×10⁻¹⁷ strain. Rank reductions change low bits and thus the suggested clock. Every accept/reject decision agrees. The aligned 12D private regression reproduced both archived accepted records exactly, with 3 and 4 corrections and free residuals 1.48×10⁻¹⁴ and 8.46×10⁻¹⁹.

### Tangent and conservation

For the failed hold, center differences around the converged mixed vector with the parent fixed. Directions have 10⁻⁵ m displacement and 10⁻⁴ scaled pressure amplitudes. The second direction perturbs only degrees of freedom supported entirely on rank 1 and reads only rows supported entirely on rank 0. The bulk stencil cannot connect these supports. The peak cross action is 6.37×10⁻⁷ m. In serial use the horizontal midline as the partition.

| Two ranks, ε | Mixed relative error | Cross relative error | Cross omitting age | Cut force relative error, mixed |
|---|---:|---:|---:|---:|
| 10⁻³ | 1.34e−8 | 4.21e−7 | 0.02191 | 9.35e−7 |
| 10⁻⁴ | 1.34e−10 | 4.22e−9 | 0.02191 | 9.35e−9 |
| 10⁻⁵ | 4.35e−10 | 4.06e−10 | 0.02191 | 9.35e−11 |
| 10⁻⁶ | 3.21e−9 | 2.72e−9 | 0.02191 | 9.66e−13 |
| 10⁻⁷ | 3.39e−8 | 5.54e−8 | 0.02191 | 1.95e−12 |

The 10⁻⁸ action criterion is reached on both paths before subtraction loses accuracy. Omitting age on the full direction gives 3.37×10⁻⁴ at ε = 10⁻⁵. The normalized bilinear symmetry difference rounds to zero. For the collocated P = I, W = V test the two-return maxima are 1.66×10⁻³⁵ m/s, 2.14×10⁻²⁵ Pa and 7.81×10⁻³³ s. Speed and force derivative errors normalized by max(1,|derivative|) stay below 2.16×10⁻³¹ and 9.0×10⁻³³.

| Maximum over regular runs, including vetoes | Observed | Gate |
|---|---:|---:|
| True free midpoint ℓ² m | 5.50e−14 | 1e−13 |
| True free endpoint ℓ² m | 1.09e−13 | 2e−12 |
| Direct defect ℓ² m | 4.65e−19 | 8e−13 |
| Local shear rate s⁻¹ | 3.74e−33 | 1e−14 |
| Integrated rate m/s | 1.38e−33 | 1e−14 |
| Reconstructed d vs update and c fₑ, m | 5.77e−37 | 1e−18 |
| Wide area minus line J/m | 1.07e−30 | 1e−11 max(1e−12,abs(work)) on each attempt |
| External minus storage change minus friction J/m | 3.65e−8 | 1e−5 |

The last check includes the actual residual. For example the largest serial error at attempt 14 is −3.64×10⁻⁸ J/m. Independently assembling −2G(z·Rᵤ−πₘ·Rₚ) leaves at most 6.61×10⁻¹¹ J/m unexplained over all attempts. The accepted sum gives 3.14398546 J/m external, 0.009936398 J/m final storage and 3.13404909 J/m friction. The largest storage is 13,071 J/m. Positive ages, finite fields, pressure datum and the work and row gates are checked on provisional results. The endpoint carries the preceding defect through the recurrence 2Rₘ−Rₙ, with continuity evaluated incrementally. A small midpoint norm alone would miss this effect.

Two diagnostic discrepancies were isolated and retained. First, multiplying Δt and ds in binary64 before widening produces −1.80×10⁻¹⁸ J/m area minus line on the first non-dyadic retry. Forming the weight in the existing binary128 arithmetic gives 1.07×10⁻³⁰ J/m. The early product remains a separate column. Second, adding the previous pressure to the already absolute midpoint pressure first raises the passive Q16 norm on step 2 from 3.79×10⁻¹⁸ to 4.07×10⁻⁵ m, reaching 1.81×10⁻⁴ m later. Only displacement is incremental. This control has no effect on the pressure-free band term. Both corrections were checked by rerunning the comparison. No acceptance threshold changed.

## Independent discrete solution

The supplied Python calculation ran from the root. It reports 15 accepts, one veto, a largest scaled equilibrium component of 1.71×10⁻¹² µm, energy defect 6.22×10⁻¹¹ J/m and a successful clean replay. The separate implementation here assembles its own matrix and force. Both use the prior Python geometry and scalar friction functions, so they share that mathematical input. There is no standalone C++ trajectory in these results.

In SI write K = K₀−∫Fγ⊗γ dA, Dₛ = diag(ds) and x = (U,π). Eliminate all free Q2/Q1 rows,

    Kx = β l − BᵀDₛ f/G
    S = diag(c) + B K⁻¹ Bᵀ Dₛ/G
    S(fₘ−fₙ) + hVₘ = B K⁻¹ l (βₘ−βₙ).

The independent implementation uses µm, MPa, seconds, polynomial Q3 stiffness, Q8 body force, a sparse factorization and dense signed speed Newton corrections. DₛS passes Cholesky and its maximum asymmetry is 2.34×10⁻¹⁸ in these units. The fixed-grid replay takes only Simulator times and decisions as input to the unperturbed solve. Attempt 9 branches from step 8 and is discarded. Native shear increments follow F(γ(ΔU)−Δf/G), with absolute values accumulated separately. Comparisons use the origin pressure gauge, every free entry, every cut and all native samples.

Independent sample positions and measures agree within 3.20×10⁻¹⁶ m. The unit load has 1.50×10⁻¹⁵ relative difference and changing the Python force from Q8 to Q12 gives 1.15×10⁻¹⁵. Directly reassembling the two residuals on the exported fields gives maximum component differences 1.73×10⁻¹⁸ and 1.79×10⁻¹⁸ m. Using the stage traction at the endpoint instead gives up to 9.87×10⁻⁶ m in norm. Reversing the correction gives 6.30×10⁻⁵ m.

**Separating solver error.** Use the measured signed free residual as an extra right-hand side in a second replay. Convert the incremental continuity defect to the absolute one with the previous endpoint divergence, solve K eₘ = R and carry eₑ = 2eₘ−eₙ. The reduced right-hand side gains B(eₘ−eₙ). No parameter is fitted. Differences in work grow from 6.41×10⁻¹⁴ J/m on step 6 to 1.16×10⁻¹¹ on step 7 and peak on step 8 when Newton stops at 5.50×10⁻¹⁴ m. The propagated replay accounts for that increase. Even the unperturbed peaks fit the arithmetic allowances fixed in the contract.

| Peak absolute difference, 16 attempts | Unperturbed | With measured residual |
|---|---:|---:|
| U m / uₘ m/s | 1.42e−14 / 7.98e−11 | 3.63e−17 / 9.25e−15 |
| Midpoint / endpoint pressure Pa | 0.00760 / 0.0150 | 0.000478 / 0.000478 |
| Midpoint / endpoint reaction Pa | 0.00973 / 0.0226 | 9.79e−6 / 9.87e−6 |
| Cut speed m/s | 1.86e−12 | 3.08e−15 |
| Midpoint / endpoint age s | 8.69e−10 / 9.95e−10 | 1.01e−12 / 1.01e−12 |
| Slip / travel m | 1.82e−15 / 1.82e−15 | 2.65e−18 / 2.65e−18 |
| Native τ Pa / a strain | 0.0285 / 1.34e−13 | 1.08e−5 / 8.52e−17 |
| Signed / absolute native strain | 1.34e−13 / 3.96e−13 | 8.53e−17 / 1.72e−16 |
| Band correction component m | 1.10e−15 | 2.43e−18 |
| Cumulative work / storage J/m | 3.84e−9 / 5.03e−7 | 5.58e−12 / 1.93e−10 |

### Spatial and temporal uncertainty

Passive Q8, Q16 and Q24 reintegration starts at the physical sinusoidal age of each new cut. Prescribe every accepted Q2 half-increment, solve each scalar problem by signed bisection and advance those histories without feedback. Relative norms below stack free components over the 15 accepted times. The denominator is the corresponding baseline norm. A separate reduced solve recomputes motion at every order.

| Quantity | Q8 repeat vs Simulator | Q16 vs Q8 | Q24 vs Q16 |
|---|---:|---:|---:|
| Passive band correction, relative to Simulator | 1.06e−14 | 2.56e−14 | 2.21e−14 |
| Independently solved displacement, relative to reduced Q8 | — | 3.71e−14 | 3.88e−14 |

The passive Q16 difference uses the actual Simulator Q8 correction, with maximum vector norm 8.63×10⁻¹⁹ m against a largest correction of 3.15×10⁻⁵ m. The Q16 full residual peaks at 5.50×10⁻¹⁴ m. The Q16–Q24 differences are comparable to Q8–Q16, so these data cannot resolve further improvement. The supplied script's 7.52×10⁻¹⁴ relative Q16 motion also lies near this floor. Q4 gives 1.98×10⁻¹⁰. At common Q16 locations, advancing the solved Q8 path gives peak differences of 1.87×10⁻¹² µm slip, 7.17×10⁻¹³ s age, 2.74×10⁻⁹ µm/s speed and 1.11×10⁻⁵ Pa midpoint reaction versus the Q16 solve. Using the Simulator trajectory gives 1.82×10⁻⁹ µm slip. Comparing the separate maxima 0.553503657 and 0.553548957 µm would confuse sampling position with motion error.

| Reduced Q8 schedule | Accepted / veto | Work J/m | Peak final slip µm | Min final age s |
|---|---:|---:|---:|---:|
| Fresh cap 0.25 | 15 / 1 | 3.13404910 | 0.553503657 | 0.365892 |
| Fresh cap 0.10 | 26 / 2 | 3.29925254 | 0.581726508 | — |
| Fresh cap 0.25, ceiling D/4 | 52 / 0 | 3.28400218 | 0.579161634 | — |
| Fresh cap 0.25, ceiling D/8 | 104 / 0 | 3.32354716 | 0.585919366 | — |
| Each accepted interval ×1 | 15 / — | 3.13404910 | 0.553503657 | 0.365892 |
| ×2 | 30 / — | 3.26429128 | 0.575822959 | 0.358174 |
| ×4 | 60 / — | 3.31880244 | 0.585115554 | 0.354998 |
| ×8 | 120 / — | 3.33573680 | 0.587991017 | 0.354021 |
| ×16 | 240 / — | 3.34025155 | 0.588756547 | 0.353762 |
| ×32 | 480 / — | 3.34139942 | 0.588951106 | 0.353696 |

The independent clock gives r* = 0.3325618874 then 0.2161229742 on a 0.624002746884 ms retry. Its final work differs by 5.1×10⁻¹¹ J/m from the fixed replay on the actual clock. The supplied observations reproduce to their displayed precision. Q16 repeats all six subdivisions with work within 3×10⁻¹² J/m of Q8. All fixed steps meet the 10⁻¹¹ µm section residual test. The last work increase is 0.00114787 J/m, with observed order 1.976 over ×8, ×16 and ×32. Assuming second-order continuation gives about 3.34178 J/m with an estimated remaining ×32 error of 0.00038 J/m. This is a time discretization estimate on the fixed mesh. The corresponding change in bulk motion from ×1 to ×32 is only 7.59×10⁻⁶ relative. The slip and work errors govern temporal resolution here. No fine Simulator sweep was used.

## Cost and provenance

Wall time includes MPI launch, startup, diagnostics, checkpoints and teardown. CPU sums user and system time for ASPECT children. Memory is the largest rank high-water mark. All jobs ran locally with one numerical thread per rank, at most four workers and one writer of the pilot evidence. The pilot explicitly times the setup and numerical collectives including waiting and wide merging. Bytes sum the array lengths per rank for Allreduce, Allgather and broadcast. They exclude protocol overhead, the reporting gather and ASPECT's own communication.

| Run | Wall s | CPU s | Peak MiB | Direct solves | Collectives | Payload bytes | Max rank collective s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 rank | 7.53 | 4.26 | 253.2 | 27 | 0 | 0 | 0 |
| Clean | 4.42 | 3.16 | 253.3 | 25 | 0 | 0 | 0 |
| 2 ranks | 8.63 | 7.50 | 235.1 | 27 | 289 | 15,976,072 | 0.788 |
| 1 → 1 | 4.22 | 2.96 | 254.0 | 14 | 0 | 0 | 0 |
| 1 → 2 | 6.38 | 5.16 | 237.0 | 14 | 170 | 12,194,136 | 0.421 |
| 2 → 1 | 4.17 | 2.95 | 254.4 | 14 | 0 | 0 | 0 |

These are diagnostic runs. In a second build, one and two ranks took 10.09 and 20.96 s wall, 4.49 and 7.83 s CPU. An independent reduced job overlapped part of the rerun. The numerical records and field bytes reproduced across builds for each rank layout. The timed driver took 10.0 s for preparation including the supplied reference, 122.3 s for the private build, 75.8 s for all Simulator cases including the aligned regression and expected failure, and 54.4 s for Python checks and plotting. No parallel speedup claim follows.

Reviewed and actual starting HEAD `d52e6077d12d7eeb70b577fd4d404cffb241e900` on `experiment/nodal-cohesive-friction`. No tracked local changes. The initial 142 untracked entries were preserved (SHA-256 of `git status --short -uall` was `be32ccca2de8cae240aec7a9920cba80564c0326cd41230d618b0624241cbe38`). Local commits `d02b45309` for the contract and elimination, `3822a7dd5` for the private Simulator and `86f94da71` for the independent comparison, controls and archived data. The last documentation commit adds this review and the working record. Scope is confined to this result directory and STATUS.

ASPECT 3.1.0 Release, deal.II 9.6.2, Trilinos 14.2, p4est 2.8.7, GCC 12.4.0, libquadmath and Open MPI 5.0.6. The inherited SDK configure banner `b67c17095` predates the source baseline. The build uses the Stage 12D private cache for units 0, 18, 22, 52 and 53, recompiles unit 54 with the scratch dispatch and relinks the SDK. There is no source, header or unit test change from the 12D baseline `5f6d31478` through the reviewed head. The compiler warned about a possible use after delete in inherited Kokkos/Desul headers during the optimized unity build. The inclined plugin built without warnings. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1 and Matplotlib 3.11.2.

| Artifact | SHA-256 |
|---|---|
| Author's singular-name Python check | `f92c22441d5b82e5af058106396579bc2fb3a3a1c8ab4be5e2acc7aaee41aa28` |
| 12D private executable | `d57d9b925e96f32747ae494f45f9841165647753aaf6e2a0d044130442515712` |
| First private dispatch | `e8b376547c49c5fd3916f6d6fc98ba5e55c2bb4da8aa91befbde08dc879b3f81` |
| Fresh dispatch in recheck | `502b7988ec7f44b545e6565677abba9e1c501325f3302bd33f3b6893047a5cd4` |
| Inclined plugin, both builds | `d60f52ce02faa5c25ed4f177486783d10061b2fa3b7a028e0ed9ae8cd5c50b50` |

### Reproduction

Start at the checkout root with the Release SDK and its compile and link files. Supply a fresh destination. The first command reproduces the recorded full rerun with a new output path. Omitting STAGE12D asks the earlier scripts to build their private dependencies. The supplied script is optional and ran here. The review command for existing raw data rechecks every gate without rebuilding. The figure alone needs only the archived tables.

```sh
g=refactoring/phase-field-fault/results/inclined-cut-equilibrium
STAGE12D=/tmp/rf12d-5f6d31478/simulator bash "$g/verify.sh" /tmp/stage13b-fresh
bash "$g/verify.sh" /tmp/rf13b-d52e6077d/recheck review
python3 "$g/figure.py" "$g/data"
git diff --check d52e6077d HEAD
git diff --exit-code 5f6d31478 d52e6077d -- source include unit_tests
git diff --name-only d52e6077d HEAD
git diff --exit-code d52e6077d HEAD -- . ":(exclude)$g/**" ':(exclude)refactoring/phase-field-fault/STATUS.md'
```

The first run used the same stages separately under `/tmp/rf13b-d52e6077d`, with a rebuilt plugin under `final`. The complete second invocation used `/tmp/rf13b-d52e6077d/recheck`. The archived costs and attempt timing columns use the first corrected run. The second cost table preserves wall-time variability. Cases use new directories. The corrupt case must fail with the specific work assertion. The checkout's AStyle 2.04 configuration was applied only to the new C++ files.

Read attempts by case and attempt number. A veto has a provisional cumulative balance, excluded from the next parent. History follows a fixed cut and native sample selected on the failed hold. Transactions compare complete raw records before conversion for display. Derivatives include both full and restricted directions. Replay alternates the independent and residual-perturbed paths. All Simulator quantities are SI, with pressure scaled by G only where labeled. Reduced adaptive and refinement tables use µm, MPa, seconds and J/m. The profile uses metres for s.

```text
refactoring/phase-field-fault/results/inclined-cut-equilibrium/verify.sh
refactoring/phase-field-fault/results/inclined-cut-equilibrium/band.prm
refactoring/phase-field-fault/results/inclined-cut-equilibrium/reduced.py
refactoring/phase-field-fault/results/inclined-cut-equilibrium/compare.py
refactoring/phase-field-fault/results/inclined-cut-equilibrium/space.py
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/supplied.txt
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/attempts.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/history.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/transactions.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/derivatives.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/rows.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/replay.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/passive.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/motion.csv
refactoring/phase-field-fault/results/inclined-cut-equilibrium/data/refinement.csv
```

## Smallest Stage 14 recommendation

Use the existing `solve_coupled_fault_newton` → `GrowingFault::advance_step` → `solve_cohesive_mechanics` → `CohesiveFaultSystem::assemble` path for one explicitly selected stationary straight, prescribed, frozen, elastic L/A/M case. Keep the current Newton, linear backend, acceptance signal and time stepping manager. Attach the fitted geometry, physical measures, cut gradients and cross-cell sparsity to the cohesive FE operator. Use the resistance owner's signed midpoint partials and one age per collocated cut. Extend `CohesiveCurveHistory` with stationary sample identities and an accepted checkpoint payload separate from Cartesian transfer. Reject incompatible layouts during restore. A change from horizontal to inclined should change only geometry inputs and cached integration, leaving the local law and Newton driver intact.

The first unverified link is that ordinary constrained cohesive assembly and history path. The pilot bypasses it via the private dispatch. Carry over the independent force as a test input, the disjoint-support tangent check, the signed work control, rejected/clean retry and repartitioned restart. Keep the ordinary defaults, mature R0 and precision unchanged. Leave the private dispatch, replicated direct solver, fixed indices and synthetic forcing constants in the experiment. Require a separate time-accuracy study before selecting application timesteps. Stop here for scientific review.
