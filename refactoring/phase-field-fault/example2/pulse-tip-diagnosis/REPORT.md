# Where the right-going granite pulse faded

**Rapid slip stopped between strip 31 and strip 32, the first centre inside the taper.** At closest approach, their signed rates were +0.98730 and +0.0039351 m/s at the same midpoint, a factor of 251. Strip 32's own maximum over the continuation was **+0.00468164 m/s**. The furthest interpolated 0.01 m/s crossing lay 0.193 mm short of its centre. The stations are 31.25 mm apart. That small distance reflects interpolation between a very fast station and a much slower one.

**The first intact material still had a substantial energy deficit.** At shutdown the least costly admissible increase of a strip-36 Bernstein coefficient had a physical residual of **+3.44829 J/m**. Drive supplied 3.06212 J/m of the 6.51042 J/m fracture cost. The deficit continued to close slightly over the final seven measured steps. Strip 36 stayed unformed and the upper bound on phase anywhere ahead of the seed stayed zero in all 735 accepted outputs.

## Where each strip peaked

Rates refer to the physical midpoint of each accepted interval. Slip is the endpoint difference from parent 2583 through 3318, checked independently by summing rate times duration. The peaks occur at different times.

| Strip | Centre (m) | Peak rate (m/s) | Peak midpoint (ms) | Step | Accumulated slip (µm) | Initial centreline phase |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.953125 | 1.03475 | 100.126747 | 2636 | 36.1378 | 0.95000 |
| 31 | 0.984375 | 0.993887 | 100.193792 | 2918 | 39.9695 | 0.95000 |
| 32 | 1.015625 | 0.00468164 | 100.175954 | 2846 | 0.583023 | 0.72734 |
| 33 | 1.046875 | 0.000678201 | 100.299868 | 3318 | 0.107459 | 0.37109 |
| 34 | 1.078125 | 0.0000969551 | 100.299868 | 3318 | 0.0147379 | 0.13359 |
| 35 | 1.109375 | 0.00000763339 | 100.299868 | 3318 | 0.00117497 | 0.01484 |

The incoming pulse was still concentrated on strips 29–30 at step 2584. Its right-hand 0.01 m/s edge reached x = 1.015432 m at step 2914 (100.193065 ms). Its 0.1 m/s edge reached x = 1.012590 m four steps later. Strip 31 fell from 0.100784 to 0.099053 m/s across steps 3133–3134. Only left-hand strips 0, 5 and 6 remained above 0.1 m/s at 3134, and only 0 and 5 at shutdown. The final right-hand 0.01 m/s crossing was at 1.008316 m. Both threshold edges are instantaneous and can recede.

## Why the rates separated

The 0.125 m quadratic taper starts at x = 1.000 m. The six centreline phase values in the table persisted at the three requested endpoints. The strip mechanics integrate over the whole cell area belonging to each strip. At each native quadrature point the midpoint phase φ gives the fraction

```text
χ = m φ(1+φ) / [m φ(1+φ) + (1−φ)²],    m = 0.4429065744.
W = ∫χ dA/L,    M = W/(G B h),    V = V_free − M R.
```

Here L is the current physical strip length, h is the half-duration, B is the Maxwell relaxation factor, M is mobility, and R is signed RSF resistance including radiation damping. W has units of metres. At closest approach W on strips 30–35 was 83.438, 83.430, 62.516, 24.600, 6.504 and 0.772 mm respectively. The native Bernstein phase changed slightly off the centreline on strips 30 and 31. The weight on strips 32–35 stayed at its baseline value at the sampled steps.

The pre-event control was step 12 at the 2.099036 ms midpoint. The fraction-weighted mean returned shear on 31 and 32 was 52.5744 MPa on each. Their ages were 0.999909 s and their speeds were both about 1.081 µm/s, despite a 25% difference in W. Effective normal compression was the prescribed 70 MPa on every strip. The solver samples the adiabatic pressure for friction.

At the incoming step 2584 the weighted mean resolved shear **rose** across 31→32 from 57.010 to 57.605 MPa. At shutdown it rose from 53.362 to 56.539 MPa. But the unnormalized shear integral ∫χτ dA/L **fell** from 4.756 to 3.601 MPa m at 2584 and from 4.452 to 3.535 MPa m at 3318. The narrowed phase weight therefore reduced that shear contribution by 24.3% and 20.6% on those frames, even though the mean shear stress was higher farther into the taper. This integral describes returned shear. The free-rate projection also contains the transported cohesive strain.

At closest approach strip 31 had weakened to a midpoint state age of **1.324 µs**, while strip 32 retained **54.844 ms**. Friction alone rose from 50.956 to 57.268 MPa across the pair. Radiation damping fell from 4.150 to 0.01654 MPa. Total resistance therefore rose from **55.106 to 57.284 MPa**. In the large-argument regime of the implemented asinh law, the age difference contributed +11.610 MPa, the direct speed dependence −5.299 MPa, and the damping difference −4.133 MPa. The friction coefficients and effective compression were identical on both strips.

One can recover the equivalent driving traction of the scalar strip equation, T = V_free/M = R + V/M, from the saved midpoint rate, stage mobility and stage-aged resistance. At 2914, T rose from 55.135 to 57.285 MPa, while the excess T−R fell from **28.891 to 0.154 kPa**. This reduction and the 25.1% mobility loss account for the simultaneous 251-fold drop in rate. T includes the transported parent contribution. The individual returned Cauchy shear and its weighted integral at 2914 require the missing native midpoint tensors. This balance supports joint geometric attenuation and a strong state contrast. It cannot apportion a causal percentage to either one, because slip, stress and aging evolved together.

## How close strip 36 came

For the converged midpoint stage the cost of increasing coefficient i, tested by its DGQ2 Bernstein shape Nᵢ, is

```text
Rᵢ = Kf ∫Nᵢ dA + Kf (H b)ᵢ − ∫Nᵢ Y dA      [J/m of out-of-plane thickness].
```

The first term is the AT1 cost, the second includes bulk-gradient and interior-penalty face terms, and Y is the local mechanical drive. The recorder reads the assembled physical residual after MPI accumulation, before the projected-gradient stopping check. A positive residual at the irreversibility lower bound means increasing that coefficient raises the energy. A negative residual would favor damage. This is a derivative per unit coefficient increment.

Across all four ranks, the expanded recorder checked 198 movable rows on 22 cells intersecting strip 36, including the complete support of basis functions on cells spanning a strip edge. At shutdown the minimum occurred on the cell starting at (1.125, 0.34375) m, local coefficient 6 of cell 57_2:22. Its Bernstein test has area centroid **(1.1328125, 0.3671875) m**. The strip was eligible for formation, the cell intersected the direction-search disk, the coefficient and lower bound were zero, and the upper stage bound was 0.5. Gradient and face contributions on the minimizing row summed to zero. Its neighbor above the centreline gave +3.44829274 J/m, compared with +3.44829247 below.

At pre-event step 12 the minimum was +4.01968931 J/m on local row 8 of the same cell, with drive 2.49072735 J/m. Following the later minimizing row 6 at that early clock gives +4.01969335 J/m. The historical recorder covered 18 centreline-adjacent rows on two ranks. Its minima on row 6 were +3.65422 at 208, +3.58940 at 1560 and +3.52221 J/m at 2583. The full-strip incoming replay at 2584 gave +3.52206 J/m. The compact table of historical rows includes every distinct diagnostic frame found on the earlier production segments and their archived samples.

The nearest directly verified stage to 2914 was **2710 at 100.142761 ms**, 50.30 µs before closest approach. Its minimum was **+3.50337 J/m** (3.00705 J/m drive). The measured mean resolved shears on 31 and 32 there were 56.460 and 57.511 MPa. The nearest native-field estimate after closest approach was 3120, 57.26 µs later. Only compact rates, state and phase survive at 2914. A direct replay from 2583 to 2914 had taken 1,702 s on the production layout, beyond the 15-minute recovery allowance. The magnitude of the tip deficit and the separate returned shear at the closest-approach midpoint remain unmeasured.

At step 3120 a saved Q2 visualization of the native DG stress and velocity supplies an independent estimate of **+3.45483 J/m** on row 6. At 3312 the actual returned residual was +3.448477 J/m, decreasing on each of the next six steps to +3.448292. Thus even at shutdown **53.0% of the local fracture cost remained uncovered**. The last measurements show a slow decrease, with no measured near-zero excursion or rebound. The missing closest-approach residual precludes a continuous bound on the unobserved interval.

## Recovery and verification

The ordinary coupled solver calls MidpointSystem::assemble_stage on the final plane map. Its strip equation integrates native free rate and mobility with dA/L, returns one signed resistance per strip, and evaluates CohesiveMaxwell::response on each native point. The shear in the mechanics table is ∫χ(σ:t⊗n) dA / ∫χ dA. Phase on the axis is the maximum of the adjacent DG traces at the strip centre. W uses the six-by-six strip quadrature and the mean of the two endpoint phase polynomials. RSF uses exact aging over h from the accepted parent with the solved |V|; the damping coefficient is 4.2031734 MPa s/m. The reconstructed W, M, resistance and equivalent free traction agree with direct recorder output at the replay clocks to relative tolerance 5e−8. The detailed table gives each term across all six strips; blank shear entries mark unavailable measurements.

In the intact strip φ, cohesive strain, and strip resistance are zero. There Y = m τ²/(2G). The step-3120 reconstruction uses the saved endpoint DG stress and midpoint velocity gradient to invert the intact midpoint Maxwell relation, then integrates each Bernstein test using the actual substrip quadrature. It also checks zero phase on the intact side and vanishing phase and normal derivative at the taper face. The check against all 198 directly assembled rows at 12 gave a maximum net-cost difference of 8.19e−7 J/m. The 18 independently archived drives at step 1601 agreed within 1.68e−7 J/m. The visualization stores Float32 fields and is an estimate. Its error checks use actual frames at other clocks.

The smallest source pair to review is the midpoint residual and the local constitutive response. The former owns the quadrature and the residual assembly. The latter owns the mapping from transported parent, phase and resistance to stress, rate and drive. RateStateHistory stores the accepted ages. StripMaterialHistory owns the material sections and publishes their formation state on acceptance.

```text
source/simulator/solver/midpoint_fault.cc
source/material_model/rheology/cohesive_maxwell.cc
source/material_model/rheology/rate_and_state_friction.cc
source/simulator/solver/midpoint_direction.cc
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/stage.inc
```

The physical parent checkpoints were 11, 2583 and 3311. The verification compares all 48 rates, clocks, formation flags, slip, age, angles and native phase coefficients by cell geometry against the accepted archive before using a replay's diagnostic rows. The final generation of the production run holds pending step 3319. The bounded replays used copies of preceding generations and one measurement-only addition to a private Release executable. They took 12 min 18 s combined. All 135 replay endpoints matched the archived clocks exactly. Maximum absolute differences were 7.22e−15 m/s in rate and 2.29e−14 in native phase. The checks used the previously qualified same-equation tolerances.

## One next experiment

Run a **paired, bounded taper-resolution test through 100.35 ms**. Continue the present coarse control from 100.30 ms. For the refined member start from the same physical initial conditions, halve the 31.25 mm strip spacing and the local cell width at the taper and first intact material, and resolve the 0.125 m taper with eight strips. Keep the 1.125 m seed tip, phase profile, phase length scale, fracture energy, cohesion, prestress, friction, damping, and timestep budgets fixed. Preserve the prestress and age initialization on the new sections.

Compare crossing positions and rates at common physical locations and clocks, including a saved native frame at closest approach in each run. Record the least intact-row cost **divided by that row's AT1 cost**, and the fixed-location residual per test area. Raw J/m per Bernstein coefficient scales with cell area. Persistent attenuation near the same x and a substantial positive normalized deficit on both meshes would support taper-controlled fading on this specimen. A front that advances appreciably on the finer mesh would implicate under-resolution. The additional 50 µs tests whether the falling cost recovers, remains substantially positive, or reaches zero with phase advance. A negative assembled cost on a movable coefficient that remains at zero would instead call for checking the obstacle solve.

**Figure.** The upper panels show all six signed midpoint histories and spatial profiles with both thresholds. Dots mark strip centres, and the dashed spatial line marks the taper start. The lower panels show total resistance and the least measured physical damage cost. The vertical dotted line marks step 2914, where the native residual is unavailable. Points across gaps represent separate measurements.

```text
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/pulse-tip.png
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/peaks.csv
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/mechanics.csv
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/tip-balance.csv
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/historical-tip.csv
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/native-3120.csv
refactoring/phase-field-fault/example2/pulse-tip-diagnosis/replay-checks.csv
```

Reproduce the figure and tables from the retained files, from the worktree root.

```sh
d=refactoring/phase-field-fault/example2/pulse-tip-diagnosis
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python3 -B "$d/native_tip.py" && python3 -B "$d/extract.py"
```

The private build and replay commands used on a fresh scratch destination were

```sh
python3 -B "$d/replay.py" build
timeout 890s python3 -B "$d/replay.py" shutdown pre incoming
```
