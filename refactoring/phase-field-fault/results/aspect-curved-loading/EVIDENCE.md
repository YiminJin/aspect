# Stage 20C.7 review

1. **Did the estimator find the dangerous steps in time? Only some.**
   Step doubling caught the archived switch and corrected it before
   publication. The movement screen missed 16 proposals above one on
   its own trajectory. Even checking every step, a full step and two
   halves agreed to 0.00685 while the retained first stage was about
   1.03 allowances away from independent refinements.
2. **Did independent checks meet the provisional local target? No.**
   Checking every proposal reduced the worst discrepancy against the
   finest aligned window from 90.82 to **1.656**, with 24 excesses at
   1,100 observations. Against the shifted control the maximum was
   **1.563**. Both maxima were at 5.349462023 µs on 1154. The reference
   spread there was 0.0932. Reintegrating from two different incoming
   states on identical grids reproduced the discrepancy.
3. **Did activation change? The first-growth conclusion is unchanged.**
   At nominal 64 correction advanced the formation clock by 0.0140 ps.
   Both tips retained a positive interval of simultaneous growth.
   All eight candidate comparisons passed the matched-interval test.
   **Both published stage tests failed in all eight.** One shifted
   fine reference itself missed a small positive final increment on
   each tip, reproduced for each input. Keep the activation conclusion
   conditional on interval and resolution.

**Decision for review.** Keep the compact failures as regression tests.
Do not promote the screen, the 0.25 safety rule, either relative scale
or the interval test to production. A decision on allowable local
error during changes of the phase constraints is needed before a
broader campaign. An endpoint-only target would still fail. Reducing
the local safety factor alone has no demonstrated ability to control
the effect of an earlier history on the timing of the next switch.

## What was tested

All paths use the independent 36 × 24 Cartesian FE equations and the
prescribed curve at c6fee518c. No production ASPECT run, tolerance
change, prolonged growth or blanket 512 ramp. The prospective plan
was committed at 102472917 before scoring the new rule. The method
and exact reproduction commands accompany this report.

For each of the 64 established keys the provisional allowance is
$10^{-8}+10^{-4}\max(|V_1|,|V_2|)$ in m/s. Ratios use the local
absolute difference over this allowance. The tighter score uses
$10^{-5}$ in the second term. Retain the original absolute
$10^{-8}$ m/s test, the newborn absolute limit and 822 Pa separately.
A clock counts once if any key fails. Each column takes its own
maximum. Times below are in µs except where specified. The figures
and tables use comparisons at the same physical time, including fresh
endpoint solves to internal-stage times.

~~~text
refactoring/phase-field-fault/results/aspect-curved-loading/loading.png
~~~

**Figure.** A shows each method at its own accepted stages against the
aligned 512 window. Purple is the aligned 512 versus shifted 256 spread
on the union of these clocks. Lines join measurements for display only.
B compares the retained first internal stage and final endpoint against
two placements from a common state. The finest two levels stop at the
internal stage. C shows the release and stop brackets on one tip in ps
relative to 5.7428 µs. The horizontal segment between brackets is the
lower bound for simultaneous growth. The other tip has the same bracket
times. The final two rows use the corrected input.

## Controls and one-step causality

All 125 prior hashes and the ordinary 258,826-stage verifier passed.
The three previous compact tests reproduced. The 256*/selective
comparison again gives groups of **3, 19, 5, 13, 4** among 13,741
common times, all controlled by 1154 or 1217. Each group begins after
a motion change. At 43 of the 44 excesses the motion flags already agree.

From 5.255859375, split the next 244.140625 ps and then take the
identical 48 whole steps. There are 97 matched samples including both
stages of the continuation. The 32-piece comparator has finite error.

| First pieces vs 32 | Initial ratio | Last time above one after the first endpoint | At +11.719 ns |
|---|---:|---:|---:|
| 1 | 8.657 | 7.324 ns | 0.274 |
| 2 | 0.760 | None | 0.0249 |
| 8 | 0.654 | None | 0.0199 |

Against (32,1), splitting the first interval gives 0.7137 after two
intervals. Splitting only the second gives 8.1427. All movement bits
on the compared tails match. The externally supplied episode tables
reproduced byte for byte. Against the supplied binary traces the
largest rate and traction differences were 8.89×10⁻¹⁶ m/s and
3.73×10⁻⁹ Pa or less. Motion, positive support and times matched.
All 7,243 flipped reaction signs were on moving rows, where the
equation requires zero within tolerance. Last-bit differences can
exchange symmetric controlling keys. Newton factor counts agree.

One whole step versus two halves gave 7.8979, 76.100 Pa and
2.027×10⁻⁶ m/s. Adaptive replay took 28 complete solves, 136
factorizations and 25.18 s to keep 12 steps, reaching depth five.
Against two independent 128 placements it scored 0.1307 and 0.1282.
Those placements differ by 0.00249. The original absolute test still
fails at 3.35×10⁻⁸ m/s. Forcing a late notification discarded the
stale successor. The corrected predecessor and recomputed successor
matched separate restart solves in every state and reaction array.

## Histories and window

Two independent prefixes from zero used 1,248 aligned and 2,577
shifted steps, reaching knot 81 at 4.875. At the 81 original knots
there were six mixed failures, all on knots 31–36. The largest
was 9.569 on 1155 at 0.500. The absolute test failed at 52 knots.
This is useful evidence against qualifying the whole ramp by a
late window. The prefixes differ on arrival by 0.00641 mixed,
0.05796 tight, 1.449 Pa and 7.072×10⁻⁷ m/s, with identical moving
rows. For the six knots ending at 81 the worst mixed discrepancy
was 0.0226. The two lead intervals 82–83 also passed the mixed test.
That buffer suffices to examine this episode. The independently
evolved control still carries its incoming discrepancy.

The uncorrected, screened, every-step and aligned reference paths
share the aligned arrival. The shifted reference carries its own
history. Each validation path independently bisects on row changes.
The 128 and 256 densities were specified first. After seeing that a
retained adaptive step can be finer than the 128 comparator, a third
integration used density 512 only on intervals 82–86, 4.875–5.500.
The separate resolution record documents this addition. **The frozen
controller failed the window.** No adaptive-from-zero qualification
was claimed. The remaining loading and activation comparison starts
conditionally at knot 81.

| Method | Reference | Samples | Above one | Worst mixed | Tight | Max ΔV, m/s | Max Δf, Pa |
|---|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 512 | 320 | 76 | 90.818 | 750.45 | 5.4732e−5 | 931.40 |
| Screen | 512 | 606 | 167 | 35.482 | 297.49 | 2.8969e−5 | 368.24 |
| Every step | 128 | 1100 | 114 | 2.769 | 23.10 | 2.0610e−6 | 28.55 |
| Every step | 256 shifted | 1100 | 32 | 1.563 | 13.56 | 1.0459e−6 | 16.95 |
| Every step | 512 | 1100 | 24 | 1.656 | 14.37 | 1.1625e−6 | 17.96 |
| 128 | 256 shifted | 1264 | 76 | 1.978 | 16.50 | 1.8423e−6 | 20.39 |
| 512 | 256 shifted | 1264 | 0 | 0.592 | 4.92 | 7.0659e−7 | 6.08 |

The uncorrected maximum was at 5.296875 on 1217, the screened one
at 5.30078125 on 1154. Both corrected trajectories passed traction.
The first 128 comparison peaked at 5.298828125 where reference
resolution matters. The two finer references disagree most at
5.297994577 on 1154. At 5.349462023 they agree much more closely.
This spread is a sensitivity estimate, without a certified error bound.

On the every-step versus 512 comparison the worst retained endpoint
was **1.628** at 5.349487305 on 1217. The absolute and tighter tests
failed at 1,052 and 259 clocks. The largest absolute speed gap occurred
at 5.423828125 on 1156. The largest gap in instantaneous global peak
speed was only 6.71×10⁻⁸ m/s. The maxima of the per-key speed and
traction peak differences within individual knots were 4.37×10⁻⁷ m/s
and 72.01 Pa. The worst slip and age differences at matched clocks were
3.34×10⁻¹⁴ m and 2.64×10⁻⁸ s. No established rate sign disagreed.
The relative change in excursion ceiling stayed below 1.64×10⁻⁸.
The largest external, frictional and radiation work differences within
a knot were 4.41×10⁻⁹, 8.45×10⁻⁹ and 1.03×10⁻⁸ J/m.

## Why a step can pass and still matter

**Screening.** The screen had 12 flagged base proposals and 23 further
scheduled checks. Three flags cost a check without requiring a retry.
Nine lookbacks caught two failed predecessors and discarded both stale
successors. Among 116 remaining unpaired steps, 20 shadow checks
exceeded safety and **16 exceeded one**. Even on the different
every-step path 17 of 125 unscheduled quiet proposals exceeded one.
In a separate early test on knots 30–31 there were 20 flagged checks
among 22 including recursive trials and only seven retries. A quiet
first-knot test had no excess. Noise and post-switch transients both
limit what a movement bit can predict.

Three short examples isolate different causes.

* **A quiet successor.** From 5.296875 the whole step and halves to
  5.30078125 differ by 28.038 on 1154 with no movement change in the
  whole trial. Against a shifted 32-piece computation the whole step
  gives 22.23 at g and 35.45 at e. Two halves still give 7.43 at e.
  The aligned and shifted controls differ by 0.00053 at e. A check
  restricted to a switch and its predecessor misses this successor.
* **Accidental agreement from one parent.** At 5.172607421875 the
  244.140625 ps proposal and its halves differ by only 0.006848.
  Motion changes are grouped in the first stage on coarse grids.
  At 128 shifted pieces the release of 3691 and the stop of 3690
  appear in consecutive increments. At the retained first internal
  stage 5.172678929, four aligned pieces suggest 0.0021 while four
  shifted pieces give 1.0053. Aligned and shifted 128, 256, 512 and
  1024 give respectively (1.0134, 1.0104), (1.0141, 1.0291),
  (1.0283, 1.0291) and **(1.0335, 1.0300)**. At 256 the endpoints
  score 0.9745 and 0.9889. The two latest placements and change
  of level support a modest local g failure. Across full histories
  at this g the ratios are 1.0135 aligned and 0.9612 shifted. The
  0.0523 reference spread straddles the decision. This distinction
  matters even though the local check has a clear outcome.
* **Inherited switch timing.** At 5.349462023 the accepted history
  gap was +9.7983×10⁻⁷ m/s on 1154. The terminal full-versus-halves
  check was 0.0984. Restore the last exact shared endpoint at
  5.34912109375 and carry **both** states on each of four identical
  short grids, 32 and 64 aligned and shifted. Their discrepancies
  remain 1.697–1.704. On the aligned 64 grid the signed difference
  from the two incoming states is +1.00691×10⁻⁶ m/s. Replacing the
  short suffixes changes this by −2.6111×10⁻⁸ and −9.76×10⁻¹⁰ m/s
  to recover the observed gap. Row 3690 releases by 5.349449163 in
  the every-step path, while the aligned reference remains held until
  at least 5.349454490. The discrepancy is sensitive to inherited
  timing even with the same sequence of subsequent timesteps. This
  experiment does not isolate one earlier constitutive variable.

## Cost including discarded work

A solve here is a complete two-stage coupled TR-BDF2 trial. The direct
linear solver reports Newton factorizations. Metered seconds include
the physical observer, trial rejection and state output, with up to
four concurrent single-thread processes. Counts below cover 82–86.

| History | Retained | Solves | Discarded or diagnostic | Factors | Seconds | Retained step range, ps |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 160 | 160 | 0 | 1,021 | 143.1 | 3906 |
| Screen including shadows | 303 | 747 | 444 | 4,079 | 650.9 | 3.81–3906 |
| Every step | 550 | 1,055 | 505 | 5,575 | 921.3 | 3.81–1953 |
| 128 aligned | 733 | 826 | 93 | 3,872 | 667.3 | 7.63–977 |
| 256 shifted | 1,380 | 1,475 | 95 | 6,136 | 1245.3 | 3.81–488 |
| 512 aligned | 2,651 | 2,742 | 91 | 11,319 | 2308.5 | 1.91–244 |

The every-step rule checked 390 proposals including recursion and
rejected 115. Of those, 58 lay below one and 51 changed the final
carried answer by less than both requested limits. The screen made
150 actual checks and rejected 53, with corresponding counts 22 and
20. These counts measure conservative work. The exact number of
unnecessary retries cannot be inferred from a finite comparator.
Both reached depth nine with no subdivision stall. The 116 extra
shadow checks cost 232 solves, 1,202 factors and 191.3 s. Subtraction
estimates 515 solves, 2,877 factors and roughly 460 s for screening
without instrumentation, including predecessor checks. It saves work
but misses dangerous steps. The every-step rule costs 6.4 times the
uncorrected window by elapsed time and still fails qualification.

The metered FE campaign used **28,540 pairs**, 104,330 factorizations
and 22,730 summed single-worker seconds. Highest process peak was
1,301,076 KiB. These totals include the independent replays,
searches and discarded work. They exclude interpreter and plane
initialization, offline analysis, earlier archive verification and
duplicate smoke runs. One initial baseline invocation lacked the
legacy environment variable `prev`. Two optional control processes
terminated with signal 15 and were repeated in full. Only completed
repetitions enter the comparison. Separate receipts cover **56,710
stages**. These include all loading trials. The remaining 185 pairs
are activation search and discarded trials counted by the 20C.6
driver under its existing checks. Worst physical KKT usage was
0.959904. The maximum absolute signed energy closure error across
audits was below 8.1×10⁻²⁸ J/m. No physical acceptance threshold
changed.

## Through the handoff

For the continuation through 5.71875 the every-step path retained 112
of 168 solves in 172.9 s. Against the shifted path all 224 sampled
times pass both mixed scales, with maxima 0.0234 and 0.233. All 224
fail the old absolute test. At the handoff the mixed ratio is 0.00482
and the absolute maxima are 2.291×10⁻⁷ m/s, 2.317 Pa, 9.81×10⁻¹³ m
in slip and 2.11×10⁻⁸ s in age. Against the aligned continuation the
corresponding rate and traction differences are 7.03×10⁻⁸ m/s and
0.312 Pa. The small handoff ratios do not erase the earlier misses.

## Formation and activation through 5.75

Each path searched separately, retaining 64 established keys and
forming the same 196 new keys. Support width was 0.0418769071042 m.
Origins below are granted low times. Retries include formation.
Both tips had exactly one release and one stop. There was no extra
switch on another row after formation.

| Incoming state and nominal grid | Origin, µs | Retained / attempts | Factors | Seconds | Overlap bracket, ps |
|---|---:|---:|---:|---:|---:|
| Uncorrected 64 | 5.737498957406 | 154 / 183 | 676 | 151.8 | 11.444–21.369 |
| Every step 64 | 5.737498943395 | 154 / 183 | 676 | 152.7 | 11.444–21.344 |
| Shifted 64 | 5.737498935486 | 154 / 183 | 676 | 152.4 | 11.444–21.329 |
| Every step 32 | 5.737498943412 | 90 / 117 | 498 | 105.4 | 10.790–23.627 |
| Shifted 32 | 5.737498935503 | 90 / 117 | 498 | 101.8 | 10.790–23.612 |

Both depth-four pilots used to place the references had zero lower
overlap bound and fail that test. With the fixed four-piece retry,
release, stop and overlap brackets each narrow from 32 to 64 on
both sides and again from 64 to either fine reference. The stop
width contracts by only 0.048 ps in the first comparison. The
reference placements have no shared local endpoints in their 83
samples per grid and a 0.2492 ps maximum spacing. Their combined
overlap range is **16.047–16.588 ps**. It includes the 20C.6
higher-resolution estimate. The stop bracket at nominal 64 on the
uncorrected input is 0.0253 ps wider than on the corrected one.
The corrected bracket is itself 0.0145 ps wider than on the shifted
input. The start of the final adjustment is the same. Its duration
depends on the earlier solution.

### Separate verdicts

Compare two nominal grids, two input histories and two independent
post-handoff references. Each 64 comparison covers 307 of 308
observations, each 32 comparison 179 of 180. As in 20C.6, the
different origin clocks are assessed through the formation records,
without subtracting states at unequal origins.

| Test | Passes | Detail |
|---|---:|---|
| Original fixed-field traction substitution | 0 / 8 | Reverse usage up to 1.583 against a 0.5 limit |
| Coupled stage comparison | 0 / 8 | Two motion conflicts per comparison, one per tip |
| Matched growth and held reactions | 8 / 8 | 400 linked row spans, no missing or spurious positive increment |

At nominal 64 on the corrected input, row 3689 grows by 2.254×10⁻³⁶
from 5.742797852 to 5.742802725. The aligned fine path has already
stopped at the last sample. On an uninterrupted path through both
clocks it grows by 2.291×10⁻³⁶. The fixed-field reverse usage is
1.159. The subsequent first fully held normalized reactions are
4.112×10⁻¹⁰ and 5.361×10⁻¹⁰. The largest first-hold or following
reaction ratio across both tips is 0.304, below 0.5. Two further
whole steps and the final holds were checked. All three verdicts
measure different properties.

Across these eight comparisons, maximum traction and local speed
gaps are 16.98 Pa and 3.674×10⁻¹⁰ m/s. The maximum newborn rate
gap is 7.525×10⁻³⁴ m/s or less. Individual peak traction and speed
gaps are at most 7.38 Pa and 3.674×10⁻¹⁰ m/s. Formation origins
differ by at most 2.29×10⁻¹⁷ s, slip by 5.51×10⁻¹⁷ m and age by
3.13×10⁻¹¹ s. Relative errors of the established slip increments
over activation and since formation are below 3.36×10⁻⁹. External
work and radiation discrepancies are below 5.17×10⁻¹¹ J/m.

### Reference uncertainty and cross-history checks

* Separate probes suggested tiny positive growth on each apparently
  held tip. Replaying the entire stop suffix on common stage clocks
  removes those apparent misses between the nominal-64 histories.
  All 280 row observations have equal motion and all held ratios
  are below 0.00584.
* The **shifted fine activation grid** has a real unresolved final
  increment at its own native resolution. It records zero from
  5.742802165325 to 5.742802268515 on 3689 and 4086. Two independent
  linked trajectories at both 8 and 16 subdivisions of the local
  0.25 ps ceiling give positive growth. At 16 the range is
  5.274–5.279×10⁻⁴¹ on the corrected input and 2.153–2.157×10⁻⁴¹ on
  the shifted input. The aligned grid has no corresponding linked
  miss. Thus the fine grid used as a comparator is itself fallible.
  This does not change the sign of the much longer candidate spans.
* Directly comparing uncorrected and corrected inputs at nominal 64
  gives maximum local and per-key peak rate gaps 2.632×10⁻⁷ and
  2.462×10⁻⁷ m/s. The global peak changes by 2.120×10⁻⁷ m/s near
  4.188262 m/s at the end. Traction, slip and age differ by at most
  5.97 Pa, 1.16×10⁻¹³ m and 3.05×10⁻⁸ s. Signed differences
  (uncorrected minus corrected) in external, frictional and radiation
  work are −2.31×10⁻⁹, −6.64×10⁻⁹ and +1.31×10⁻⁸ J/m. The maximum
  newborn gap is 3.18×10⁻³³ m/s. The local mixed score is 0.00826.
* Corrected versus independently shifted at nominal 64 gives
  2.29×10⁻⁷ m/s, 5.97 Pa, 9.82×10⁻¹³ m, 2.11×10⁻⁸ s and 0.00460
  mixed. The absolute rate comparison fails between histories in
  both cases. The two-way substitution counts are 44 and 38, while
  actual coupled motion agrees on the observed clocks. The excursion
  ceiling changes by less than 1.78×10⁻¹⁴ s in either comparison.
  No new step restriction or activation decision was introduced.

The numerical conclusion is limited to this first activation. Local
rates at moving constraints and individual final increments still
require an accuracy decision. Stable support, ordering and integral
outputs alone cannot supply one.
