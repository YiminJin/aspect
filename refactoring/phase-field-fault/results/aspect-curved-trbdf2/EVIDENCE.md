# Evidence for the curved activation decision

## Method and entry

The pre-comparison contract fixes the weak form, return, derivative,
ages, recovery, powers and bounds. All new trajectories use the
independent Cartesian FE program in Python with sparse direct
factorizations. The previous ASPECT histories serve as controls.
The normal Simulator route would go through
`solve_coupled_fault_newton`, `advance_step`, `solve_stationary_growth`
and `Growth::attempt`. The independent test uses `Run.advance`,
`Coupled.trial` and two complete `stage_state` solves. The phase bound
comes from the previous physical equilibrium. The immutable accepted
parent supplies all history. The age derivative enters both section
borders. No new production caller, installation, restart format or
parameter exists. The instruction to qualify FE first rules out the
private ASPECT, pending ASPECT restart and two-rank tests in this stage.

**The two clocks must agree on which sections exist.** Each accepted
pair has identical positive membership at both solves. The 27 independent
search records retain rejection, low, high, repeated signs, tied rows
3689/4086, the 196 grants and the internal check. The maximum
bracket width relative to the rejected duration was 1.000004e−6
(limit 2e−6). The smallest positive low was 9.98e−14, above the
largest independent spread of 9.28e−17. The low keeps exactly 64
stations. Only the outgoing positive solution forms 1056–1153 and
1218–1315. The next blocked reactions stay positive. Two deliberately
unused permissions retain zero age and no finite origin. A veto, a
smaller retry, a cold pending restore and restores after steps 1 and
12 reproduce the physical results. These are FE tests.

On the outgoing branch, at a smooth entry with zero incoming moment,
differentiating `U=D−Cf` gives `V+ + C′+ f(V+,1 s) = D′+`.
On the last four halvings tested (512–4096 subdivisions), peak C, D
and U scale as step squared. Peak V and f scale linearly. At 4096,
the internal and endpoint maxima of |D|/elapsed time are 1.2854e−33
and 2.1944e−33 m/s. The corresponding |V| maxima are 2.5709e−33
and 4.3888e−33 m/s. The forces still reach 62.98 and 107.51 Pa.
This supports zero right-limit rate for this branch down to the
resolved scale. A finite signed low cannot prove the exact limit.
A between-stage activation would invalidate the pair and require
localization. None occurred. The inherited 64 rates come directly
from their accepted equilibria.

| History | Permission time (µs) | Key 1217 slip increment (m) | Increment since low (m) |
|---|---:|---:|---:|
| Fixed pending, 32 | 5.737624577642 | 8.526493e−11 | 8.526493e−11 |
| Separate TR ramp and low, 32 | 5.737496581051 | 8.514949e−11 | 8.514949e−11 |
| Free 32 | 5.737621747847 | 3.397211e−10 | 1.352232e−10 |
| Free 64 | 5.737621747902 | 3.397211e−10 | 1.352232e−10 |
| Free shifted 64 | 5.737621747902 | 3.397211e−10 | 1.352232e−10 |
| TR from zero, free 32 | 5.737496562421 | 3.393070e−10 | 1.364487e−10 |
| TR from zero, shifted 32 | 5.737496562421 | 3.393070e−10 | 1.364487e−10 |

The 100-pair TR ramp from zero uses the original pre-entry loading.
Its free event is 0.12519 ns earlier. Comparing the two free 32
starts gives 0.122% difference in the full increment and 0.898%
since low. Comparing their endpoint histories at common wall clocks
also gives **7.002 kPa and 8.78e−4 m/s**, outside the temporal
budgets. The parents at 5.71875 µs already differ. Those cross-history
substitutions can reverse signs and remain in the tables. Treating
them as a refinement of the short integrator would conflate inherited
error and local error. The two fixed 32 histories, aligned by elapsed
time from their respective lows, differ by 4.56 kPa and 8.18e−4 m/s
over both stages. Their absolute wall clocks differ. Pre-entry accuracy
remains a separate uncertainty.

## Refinement and signed histories

`e,s` denote fixed uniform and half-shifted partitions. `u,v` denote
free search on uniform and shifted subdivisions of each 15.625 ns
interval from 5.71875 to 5.75 µs. A `t` prefix repeats the experiment
with the independently integrated ramp. After detecting a change in
actual positive phase increments across the incoming, internal and
endpoint states, `-4` and `-7` discard the complete trial and solve
both halves recursively to that maximum depth. No switch time is
input. Every detected trial records both increments and all three
unreplaced reactions. New permissions remain provisional through
rejection. The controller can miss transient changes between samples.
The finer histories and pair replays explicitly test that risk here.

The table uses all common **endpoints** within four clock ulps.
The peak columns compare the individual peak magnitudes of each
new key over the whole interval. Maxima are then taken over keys.
The current rate column includes the 64 inherited rates. Early misses
come from 1217 or 1154. The 20C.3 comparison used the new keys.

| Comparison | Midpoint f (Pa) | TR f (Pa) | Midpoint peak gap (Pa) | TR peak gap (Pa) | TR rate (m/s) |
|---|---:|---:|---:|---:|---:|
| e16/e32 | 198786 | 8.34 | 16942 | 1.311 | 2.58e−9 |
| e32/e64 | 90998 | 138.78 | 88861 | 1.070 | 6.38e−10 |
| e64/s64 | 28449 | 0.0043 | 26320 | 0.542 | 1.59e−12 |
| u16/u32 | 651788 | 132.56 | 39368 | 0.663 | 1.87e−8 |
| u32/v32 | 346099 | 0.0829 | 271221 | 0.348 | 5.04e−11 |
| u32/u64 | — | 3.23 | — | 0.058 | 4.53e−9 |
| u32-4/u64-4 | — | 9.43 | — | 0.058 | 4.53e−9 |

Some shifted pairs share very few physical endpoints. Independent
145, 291 and 579-pair grids also target the nominal internal and
endpoint clocks. Their origins are found afresh. The two internal
times adjacent to the free event and the actual low are checked by
nine extra probes per reference set from the preceding independently
accepted states. No force interpolation was used.

| Candidate / reference | Common g error (Pa) | Common e error (Pa) | g rate error (m/s) | e rate error (m/s) |
|---|---:|---:|---:|---:|
| e32 / fixed | 147.5 | 135.7 | 7.32e−10 | 7.44e−10 |
| s32 / fixed | 391.1 | 9.23 | 6.98e−10 | 7.13e−10 |
| u32 / free64 | 363.6 | 4.30 | 5.62e−9 | 5.83e−9 |
| u64 / free64 | 40.6 | 4.50 | 1.28e−9 | 1.31e−9 |
| v64 / free64 | 371.7 | 9.06 | 1.22e−9 | 1.25e−9 |

The g-only maximum samples a shorter horizon. For u32, comparing it
directly to the final reference envelope gives a 7023 Pa gap, versus
6.53 Pa over both stages and 364 Pa at shared internal clocks.
All three measurements are retained. On key 1304 the e16 midpoint
endpoint reaches 107835 Pa. TR-BDF2 reaches 1.68 Pa internally and
1.48 Pa at endpoints, finishing at 0.000537 Pa. Small sign reversals
persist. In the free 32 comparison against 64 the largest newborn
rate difference is 1.91e−34 m/s. The maximum newborn absolute speed
is 5.86e−28 m/s. The two symmetry-related established peaks on
1185/1186 differ by at most 1e−12 m/s. Their value near 4.19 m/s
dominates every reported maximum. The local split detector uses
phase movement, never a rate cutoff. Its decisions can change near
cessation even with reliable reported speeds.

## Phase sensitivity determines the decision

At fixed displacement and phase, use `x = R(f_self−f_other)/(1+H)`.
The normalized change on row i is the signed sum of
`−W N_i H′ x(2τ+x)/(2G mass_i)`. Sum before taking absolute values.
Both directions use their own fields. The original signs and the
alternate fully solved statuses accompany each result. An additional
assembly over all 2394 touched rows checks the grouped formula to
2.30e−20. Of 5850 directional swaps the minimum subsequent blocked
margin exceeds 0.394. Away from the four tip rows the worst held
fraction is 0.00113 for new forces alone or 0.0191 with established
forces included.

| Clock (µs) | Receiving case and row | Perturbation | Held fraction |
|---|---|---|---:|
| 5.742961809784 | u32 g, 3689 | local reference | 0.617 |
| 5.742940865829 | v64 g, 3689 | local reference | 5.175 |
| 5.742928315838 | e32-4 g, 3689 | local reference | 1.020 |
| 5.742923846642 | refined e64-4, 3689 | coarse g | 1.000 |
| 5.742906026006 | e32-7 e, 3768 | independently refined e | 1.091 |

For v64 the change of +2.95308e−9 on row 4086 is the signed sum
of terms with absolute sum 6.77735e−7. The largest contributors are
1228, 1229, 1227 and 1220. The opposite tip sees their reflections
through `k ↦ 2371−k`. The adverse release comparison instead has
leading keys 1228, 1227, 1223 and 1229 on 3768. All 196 signed
terms are saved, including 1222, 1304, 1067 and both sides. The
free depth-four trials reduce the fraction to 0.0838 or less against
the local reference at 32 and 0.0243 at 64. That success does not
extend to both fixed-parent tests.

Release is bracketed by the last held and first positive sample.
For cessation the bracket includes the **whole last moving
increment** up to first observed hold. These are resolution
estimates. Positive motion over an interval cannot fix the
instantaneous velocity at its end.

| History | 4007 and 3768 release (ns) | 3689 and 4086 stop (ns) |
|---|---|---|
| Fixed, two local histories | 5742.90613674–5742.90616567 | 5742.92240209–5742.92250085 |
| Free, local reference | 5742.90387304–5742.90433584 | 5742.91992188–5742.92103917 |
| TR ramp, free 32 depth 7 | 5742.78259277–5742.78482737 | 5742.79785156–5742.80166626 |

The last two fixed refinements start at the same time from different
accepted states. They independently agree on both brackets. The
representative adverse sample in the decision record precedes even
the lower release estimate by 111 fs. The reactions differ by only
7.02e−14 when **all fields** change together. Substitution isolates
a 2.26e−11 change. Coordinated displacement and force errors cancel
in equilibrium. A further held sample at 5.742906095837 µs has
7.83e−12 on 3768 and −1.48e−11 after substitution. Immediately
after cessation the same two fine histories have a fraction above
43 on 3689, with a margin only 5.19e−13. This near-tolerance case
is included. The earlier release witness is better separated from
the algebraic tolerance.

For e64-4 the internal positive increment on 3689 is 8.99e−37.
A 16-way replay to its exact clock from the **same** parent has
already stopped. Substituting the coarse force removes essentially
all of the 1.240e−10 refined margin, leaving −2.1e−16, within
algebraic uncertainty. The endpoint is held on both paths. Treat
this sample as a timing effect. The two release
reactions in the decision record both reverse beyond tolerance under
substitution with both actual masks held. No accepted state has a
negative reaction beyond its permitted tolerance.

## Algebraic and physical checks

At the ten fixed masks tested (two stages each on four activation
pairs and on pre-entry ramp step 86), the worst best-centered
directional action error is 2.28e−10. Separate return and age
derivative errors reach about 1.2e−12 and 1.9e−12 at their best
steps. On ramp step 86 the complete bordered tangent reaches
4.95e−14 and 6.79e−14. Freezing the age derivative leaves
1.58e−6 and 1.76e−6. Reversing the border sign leaves about 0.15.

The 7548 accepted stage audits below include the diagnostic short
branches. The 200 incoming ramp stages and four stages leading
to the separate low pass the original checks as well.

| Maximum on short trajectories | Result | Limit |
|---|---:|---:|
| Mixed and divergence residuals | 1.76e−21 and 4.07e−23 | 1e−13 each |
| Reassembled normalized phase discrepancy | 1.38e−16 | 1e−12 |
| Worst KKT ratio to original row tolerance | 0.955 | 1 |
| Normalized section equation | 9.28e−15 | 1e−11 |
| Signed law (Pa) | 1.82e−12 | 1e−4 |
| Slip in direct and BDF forms (m) | 1.65e−24 and 3.31e−24 | 1e−15 |
| BDF age (s) | 2.17e−19 | 1e−13 |
| Point variation | 1.06e−22 | 1e−15 |
| Excursion and weakening ratio | 0.00240 and 0.0417 | 0.43 and 1 |
| Reaction versus resultant work (J/m) | 3.65e−14 | 1e−9 |
| Polarized identity residual (J/m) | 1.24e−11 | 1e−9 |

In the obstacle experiment seven endpoint re-solves using the
parent bound reached the iteration limit. Retaining these failures,
repeat **all** selected comparisons from the converged endpoint
as an initial guess for the relaxed problem. Its original rows
pass against the alternative bound. On u16 the alternative heals
by 2.020e−33 from the internal phase. On e32 the force changes by
773.75 Pa. Here tiny phase coefficients create material on exclusive
rays. Retain the irreversible intermediate bound.

## Integrated quantities

The audit uses actual wall and reaction power, both stored elastic
terms, fracture, signed obstacle contribution and the physical
losses. The signed estimate of numerical dissipation is the negative
raw balance less the obstacle term. Its sign near resolution is
uncertain. On u32 the raw defect is −4.200e−11 J/m, the obstacle
term −2.28e−19 J/m and the numerical term +4.200e−11 J/m. On u64
the raw defect is −1.447e−11 J/m and on free64 −6.366e−12 J/m.
The last value is comparable to per-step identity roundoff. The
alternative integration independently reconstructs the wall lift
and integrates instantaneous powers by physical-time trapezoids
on the refined paths.

| Free trajectory | External (J/m) | Friction (J/m) | Radiation (J/m) |
|---|---:|---:|---:|
| u32 | 264.362641747566 | 0.0462360764325 | 0.124393185611 |
| u64 | 264.362641747603 | 0.0462360764369 | 0.124393185649 |
| free64 TR quadrature | 264.362641747614 | 0.0462360764382 | 0.124393185661 |
| free64 trapezoids, 580 points | 264.362641747612 | 0.0462360764381 | 0.124393185659 |
| free64 trapezoids, 1159 points | 264.362641747614 | 0.0462360764382 | 0.124393185662 |

The fixed independent 291-point values are 66.173074752276,
0.0115600545518 and 0.0311117422761 J/m. The largest travel
disagreement against the 1159-point integral is 8.58e−19 m overall
and 3.15e−41 m on the new set. Newborn physical losses there are
6.7994e−33 J/m friction and 1.481e−59 J/m radiation. On u64 newborn
age ends near 1.000000012378 s, with maximum travel 1.368e−36 m.
On e32 those numbers are 1.0000000078125 s and 1.834e−37 m.
Between u32 and u64 the largest all-key age difference is
2.00e−11 s and absolute travel difference 3.81e−17 m. New ages
agree to a binary64 ulp in the portable traces. Physical tests use
extended precision before trace conversion.

## Scalar controls

Both original smooth methods give error ratios between 3.9 and 4.1
at the final halving. At the growing scalar scale midpoint still
exceeds 20 MPa peak error at 1024 steps and TR-BDF2 reaches
0.000769 Pa. The 96 scale, 100 schedule and 24 mistiming records,
hold log, all 36 section rows and seven affine rows reproduce the
companion results. A separate BDF-form calculation adds 210 schedules.
Its uniform 64-step peak errors are in Pa. Only these manufactured
tests may insert the known corner at 0.65.

| Key | C maximum (m/Pa) | Internal | Endpoint | Half-shifted endpoint | Exact split endpoint |
|---|---:|---:|---:|---:|---:|
|1218|3.104e−45|1785|4955|2844|231.3|
|1222|1.570e−45|159.2|3813|1706|167.9|
|1223|1.212e−45|311.0|3348|1326|140.3|
|1228|3.405e−46|874.0|1406|257.6|45.07|
|1229|1.535e−46|573.1|707.8|75.47|20.54|
|1304|2.393e−51|0.01219|0.01219|0.0003425|0.0003225|

For 1222 the successive endpoint orders from 8 through 128 are
−0.22, 0.75, 1.45 and 1.63 on equal schedules, and 2.08, 1.94,
1.49 and 1.77 with the corner inserted. Moving that split early
or late by one tenth of a step gives 1229 or 1837 Pa at 64.
Moving it late by one hundredth gives 171 Pa. Uniform 65 gives
3354 Pa. There is no uniform second-order claim through this corner.

The zero-drive rest state has zero slip, variation and losses.
For ±100 kPa incoming holds, force errors at 128 steps are
28.49 Pa internally and 29.06 Pa at endpoints against DOP853.
In the Stage 9D sharp hold the four-step TR run reverses spuriously,
travels 266.69 µm and loses 0.004214 J/m². At 8192 steps travel is
8.38215424 µm and loss 7.06217e−5 J/m², against Radau values
8.38215419 µm and 7.06175e−5 J/m². These controls test the cost of
underresolution. Feeding the old native one-step newborn diagnostic
to TR would give 1.680 nm travel and 0.01145 J/m² loss on the
companion hold. No candidate uses that history.

## Cost and bounded failures

Times exclude the separate physical audit. A correction uses one
UMFPACK factorization and two backsolves including linear refinement.
The runs use one numerical thread each and up to four concurrent
processes. These wall measurements include competing laptop loads.

| Run | Accepted / evaluated pairs | Corrections and factors | Factor CPU (s) | Wall (s) |
|---|---:|---:|---:|---:|
| e8-4 | 12 / 16 | 148 | 8.4 | 16.6 |
| e16 | 16 / 16 | 128 | 7.4 | 15.4 |
| e32 | 32 / 32 | 198 | 12.0 | 26.7 |
| e32-4 | 36 / 40 | 262 | 16.0 | 35.7 |
| e32-7 | 42 / 52 | 319 | 20.7 | 46.5 |
| e64 | 64 / 64 | 389 | 24.1 | 55.8 |
| u8-4 | 22 / 33 | 193 | 11.1 | 24.6 |
| u16 | 33 / 39 | 160 | 9.5 | 23.9 |
| u32 | 65 / 70 | 298 | 15.7 | 39.0 |
| u32-4 | 72 / 84 | 397 | 23.6 | 55.0 |
| u64 | 129 / 134 | 477 | 28.7 | 76.4 |
| u64-4 | 137 / 150 | 576 | 34.1 | 86.9 |
| free64 | 579 / 584 | 1931 | 124.0 | 329.4 |

The two 16-pair fixed comparisons have a 156 Pa common-endpoint
gap and 1.06e−8 m/s rate gap. A similar wall cost also pairs u8-4
with u16. The 20C.3 FE midpoint runs used 296 factors and about
35.6 s on e32, 428 and 44.1 s on u32. There is no cost comparison
at fully qualified accuracy because the reaction test fails.
Across all 59 measured series, 3776 accepted and 4068 evaluated
pairs required 17859 factors, 1080.7 factor CPU seconds and 2648.1
summed wall seconds. Of 292 extra pairs, 147 are discarded local
split trials. The remainder cover 27 rejected entry proposals,
bracket searches and repeated probes. Peak process RSS was
1014728 KiB. The separate 100-pair incoming ramp used 421 factors
and 18.12 factor CPU seconds.

With the original initial iterate e8, u8 and te16 cycled and
stopped at 60 iterations. The first e8 failure is step 8, g,
5.745032572209645 µs. Row 4086 at its lower bound has normalized
reaction −0.007995. A correction adds 1.3634e−32, giving +0.001727.
The next correction removes 1.4517e−32 and the pivot returns to
the bound. A small residual on the remaining rows cannot justify
acceptance. Predicting from the last physical increment for the
initial Newton iterate avoids the cycle on these trajectories.
The original KKT gates, pivot and residual equations remain in force.
The adverse trials, including seven relaxed-bound failures, are
retained. This evidence supports a test predictor only.
