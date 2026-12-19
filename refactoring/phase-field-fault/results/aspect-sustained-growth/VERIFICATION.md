# Stage 20B verification record

## Scope and controls

All time values in the text use microseconds unless stated otherwise.
Read EQUATIONS.md for the state, work sign, stage measures and tolerances.
The independent calculations use the full neutral plane from preparation
through the hold. The Python jobs reconstructed the states after ASPECT
wrote them. They supplied neither the release sets nor any incoming state
to the forward calculations.

* The four earlier manifests and the Stage 19D check passed, including
  1,154 accepted stages, 1,350 searches and 79 control attempts. The full
  neutral chain digests and source locations matched for A, B and C.
  Level 1 has 106 ramp and 288 hold targets. Level 2 selects 11 early
  base intervals for splitting, giving 205 ramp and 576 hold targets.
* The 36 × 24 and 48 × 32 meshes use 304 and 384 ordered strike
  addresses with 29,184 and 49,152 independently located section samples.
  The coarse cells 13 and 22 have split panels. On the finer grid all
  breaks are faces. The area differences from 0.375 m² are
  \(5.44\,10^{-17}\) and \(2.30\,10^{-17}\) m². A plain double dot on
  the second grid gave \(1.128\,10^{-13}\) m², failing the \(10^{-14}\)
  check. Summing the original weights in long double localized this to
  the audit reduction. The normalized virtual-work transpose discrepancies
  were \(1.06\,10^{-18}\) and \(3.93\,10^{-19}\). Each grid has its own
  initial constrained minimization.
* The hold prefix matches the 20A direct ramp exactly in 10,292,724 native
  values and all 108 work entries. The 200 ns cap is independent of the
  125 ns clock test. With the old executable two spurious increments of
  \(8.47032947\,10^{-22}\) s account for \(1.69406589\,10^{-21}\) s.
  With the exact cap the controller repeated 12 clipped proposals and
  localized two grants. All accepted data and high witnesses agree
  exactly with 20A. The discarded proposal for the first grant ends one
  ulp earlier. Its traction difference is below \(8\,10^{-9}\) Pa. The
  shortest accepted interval is now 7.76485 ns. See the separate
  66.93454 ps physical release at the other end of the experiment.
* At the corner the boundary function gives \(384.375y\) m/s on the
  interval ending at 8 and zero immediately afterwards. The independent
  output probe compares the full field, including the increment of the
  mixed correction. The maximum discrepancies in midpoint velocity,
  midpoint pressure and endpoint phase are \(1.84\,10^{-14}\) m/s,
  \(4.51\,10^{-10}\) Pa and \(6.89\,10^{-18}\). The deliberately continued
  old velocity was rejected. The ordinary output comparison and the
  independent mixed and reaction checks test different operations.
* The pre-entry one-sided tangent discrepancy decreased from
  \(2.587\,10^{-7}\) to \(2.624\,10^{-9}\) when the probe was reduced.
  The fine checks on both sides of the corner were below \(2.22\,10^{-11}\).
  The signed resistance checks include zero, both signs and positive slopes.
  The raw test tables include every direction and both perturbations.
* A v1 pending-grant restart with its original schedule passed through
  step 89. Appending the hold to it was rejected. Changing the v2 schedule
  or changing its final shear separately was rejected. An imposed limit
  of three nonlinear corrections forced seven failed attempts before
  accepting a 0.9765625 ns interval from the corner. It gave identical
  work and 107,624 identical native values to a clean solve at that
  duration. The collective veto on both grant and outgoing step kept
  the complete parent unchanged. The rejected candidate and its later
  accepted repeat were identical.
* Three launcher interruptions coincided with a laptop suspend and
  resume. All three latest checkpoint slots were partial. Repeating
  A399, B517 and C225 from their preceding complete native checkpoints
  recovered respectively 399,678, 120,424 and 195,888 identical values
  including any high and discarded witnesses and identical work. These
  counts compare decoded values. Native extended-precision padding can
  differ. Retain the original slots and the separate recovery copies.
  No grant, clock or energy was copied into a restarted simulation by
  the offline checker.

## What changes at the ramp corner

The two ramp events in A leave 112 formed stations at 8. Station 184
moves from 0.945580140 to 1.075259763 µm in the first hold step.
The first hold grant at 10.455523072 releases columns 11 and 24.
There are still 112 clocks on that pair and 128 at 10.5. At 11 the
slip at 184 is 2.981043794 µm. The 25 accepted hold increments consume
no wall work. The changes in rock, spring and fracture energy in J/m
are −71.1212037, +39.6693731 and +20.4688650. Friction and radiation
consume 4.10471913 and 6.87727036 J/m. The signed defect is
+0.000976106 J/m. These are the signs and magnitudes of the independent
three-microsecond control.

At 8 the wall displacement is continuous. The subsequent fall of the
rock energy supplies storage and dissipation. A fixed displacement
constrains the boundary velocity. The evolving section correction changes
the reaction through the signed slip integral. Independent 1 MPa virtual
shears on every hold stage test that reaction even though the actual
boundary displacement increment vanishes.

## Failure isolation and recovery

1. In A at the proposed midpoint 11.1875 the true condensed residual
   reached \(1.3941\,10^{-8}\) after three polishes. The stationary
   failure diagnostic reported free phase row 3671. The algebraic
   diagnostic reported solver row 9950. They refer to different tests.
   In C the corresponding first failure at 1.9375 was
   \(1.07188\,10^{-9}\) with free phase row 7076. Right differences
   between scaled trial columns sharing a strike factor gave
   \(8.22224\,10^{-14}\) and \(8.61633\,10^{-14}\) at the original
   durations. Both prefixes through A134 and C58 were restored exactly.
2. At 43.75006693454 the old time search exhausted 60 refinements.
   Sixteen probes fell on the same two adjacent clocks. The positive
   minimum is \(4.60\,10^{-14}\), followed immediately by
   \(-1.45\,10^{-14}\). After the search recognized adjacency, the
   ordinary repeated proposal rechecked the low and a new negative high
   with the original tie and relative-width limits. Columns 7 and 28
   added no clocks until the outgoing pair. The full 43.875 target
   stayed pending. The incoming step spans 9,877,794,652 ulps even
   though the final bracket reached single-ulp resolution.
3. In the outgoing solve the initial attempt and three more attempts
   failed the original free-row limit. The accepted split sequence was
   43.7578752511, 43.875, 43.8752441406 and 43.9376220703. At step 404
   the standard bounded recovery stopped after exhausting its retries.
   All four accepted pilot pairs pass both the independent physical
   checks and the same-parent solutions at those durations. At the
   shared 43.875 endpoint the split and unsplit trajectories differ by
   as much as 0.06667 m/s and 1.25874 MPa at station 64, while the
   largest slip change is only \(4.26\,10^{-11}\) m at station 237.
   The short first interval affects a newly released station. Local
   instantaneous rates and resistances can depend strongly on step
   placement. The normal A result uses the original schedule.
4. The stored free system reproduces the residual floor with a separate
   factorization. Keeping the increment in the stationary field precision
   resolved the loss of accuracy. From exactly the same native grant,
   both one and two direct ranks took the original intervals to 43.875
   and 44. The mathematical explanation and the two residual checks are
   in EQUATIONS.md. There is no tolerance or constitutive change.
5. The time refinement provided a second test of that recovery. B2
   accepted five extra pieces after 43.75, reaching 43.8037281036,
   with 25 failed attempts through exhaustion at 790. From its last
   common parent, 784, the corrected build accepted all four nominal
   intervals through 44. Rechecking the four A0 and one C0 early
   cutbacks, plus four A2 and five B2 late pieces, gave zero over-limit
   discrepancies in 28 independently re-solved stages. These alternate
   grids are excluded from the nominal comparison. The final build
   repeated both early recoveries at the original durations and matched
   all 114,024 A and 162,096 C native values and work exactly.
6. A later C launcher stopped during the write following 365. It had
   recorded a complete physical pair but only part of the mesh file in
   slot 46. Restoring slot 45 at 39.25 and repeating to 39.375 matched
   all 221,232 values and the work entry. No numerical stop was logged.
   The interrupted state is retained for diagnosis. The offline checker
   was restarted separately from preparation. RUN.md distinguishes the
   original partial checks from the final audits.

7. The original C continuation from 364 reached a distinct combination
   at step 390. At 42.375 the failed endpoint reported free phase row
   6819 with reaction magnitude \(7.11291\,10^{-13}\) J/m. The minimum
   effective length was \(3.2244\,10^{-23}\) m. The condensed residual
   was \(5.93416\,10^{-8}\), then \(1.84774\,10^{-12}\) in difference
   coordinates. Each had already used three double polishes. The
   original branch (C3) cut back, accepting four pieces to 42.36328125
   with seven failed attempts before I stopped this superseded trial.
   All four accepted pieces independently pass at their durations.
   The revised run restored all 229,680 native values from step 389.
   Retaining the increment in long double in the difference basis
   reached \(3.31703\,10^{-15}\) after one polish. The original 125 ns
   interval then passed with 15 corrections and 20 prescribed solves.
   Independently repeating from the same parent gives maximum
   differences \(4.65\,10^{-11}\) in d, \(7.18\,10^{-14}\) m/s in
   V and 0.00108 Pa in f. The original neutral reference also agrees
   on this pair.

## A failed comparison at shared physical times

The direct and independent integrations choose their own entry brackets.
We compare the event clocks within \(10^{-12}\) s and test both sets of
virgin rows. Field comparisons call clocks shared only within four
binary64 ulps. Time differences at genuine localized events are retained.
At changed durations the checker independently solves the same problem
from the actual parent with its own incoming permissions. It compares
cumulative work at common endpoints and sums subintervals between
successive common endpoints. There is no temporal interpolation across
a release.

The first hold event illustrates why these tests matter. The two low
clocks are 15.534 fs apart. Their rock energies differ by
\(2.82107\,10^{-7}\) J/m at that event and by \(1.14753\,10^{-11}\) J/m
at the shared 10.5 endpoint. The early sensitivity control starts at
the same neutral pre-grant state. The different clock alone explains
the local resistance change at address 184 to within \(2\,10^{-8}\) Pa.

**A fails the 1 Pa test for two quantities.** The first failure is
step 352, endpoint 38, one step after entry in columns 8 and 27. The
resistance f differs by 3.106774886 Pa at address 231, x = 0.187086353 m.
The maximum difference in the spring traction \(\tau=T_{xy}-f\) is
3.106774939 Pa on the same normal cut. The section was already formed
at 30.52676725. The free trajectories disagree beyond 1 Pa in both
quantities for seven consecutive endpoints through 38.75. Their signs
alternate. At 38.875 the f difference is 0.96818 Pa. All 14 exceptions
remain in the comparison. The maximum common-time error in total
shear stress is only \(1.044\,10^{-4}\) Pa.

The native and neutral low clocks for step 351 are 37.87722961543548
and 37.87722958443085. Re-solving from the same independent state at
step 350, changing only this 31.00463 fs time difference and continuing
both solutions on their common targets, gives −3.106774288 Pa at 38.
The unexplained part is −\(5.98\,10^{-7}\) Pa. At this address
\(C_2=1.39321\,10^{-17}\) m/Pa. The three terms of the endpoint
difference equation in EQUATIONS.md are +0.875692 Pa from the drive,
−0.059285 Pa from C, and −3.923181 Pa from a
\(+5.46582\,10^{-17}\) m inventory change. Their sum closes to
\(1.11\,10^{-13}\) Pa. An endpoint inventory difference that passes
the slip test can therefore fail the separate resistance test.

B's corresponding grant differs by 21.286 fs. At the first shared
endpoint the same diagnostic reproduces +0.06664381 of +0.06664415 Pa.
Temporal placement, the low capacity and the endpoint recovery together
explain the observed sensitivity. No field was replaced by a replay
value. Same-parent agreement and passing work tests leave the failing
common-clock test in force.

## Cold restores and alternate linear solve

All restore tests compare the native pair including both masks, ordered
station history, old birth origins, work, queued target and any pending
grant. The metadata at the corner and at a grant describe the following
proposal. The material time comes from the checkpointed pair. Direct
one-to-two-rank replays from 108, 128 and 399 reached respectively
8.25, 10.75 and 44 with no changed masks and a worst f difference
of \(1.13\,10^{-8}\) Pa. The grant at 128 and the very short incoming
interval at 399 exercise distinct pending states. All later endpoints
and midpoint fields pass, including first outgoing slip and work.
A separate three-step replay from 203 reproduced the complete native
parent for the Krylov window exactly.

Both solvers start from the same accepted physical parent at 20.125.
The window includes the grant at 20.153726345, the first outgoing pair
at 20.25 and the next step to 20.375. Both accept three increments
after one localization repeat. The condensed free residual limit is
\(8\,10^{-13}\). The independent phase reaction ratio must be below
one, the projected residual below \(5\,10^{-10}\).

| Method | Ranks | Newton corrections | Prescribed solves | Krylov iterations | Max true residual | Max reaction ratio | Max projection | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 1 | 117 | 155 | 0 | 3.095e−14 | 0.056110 | 1.347e−14 | 156.34 |
| Krylov | 2 | 118 | 156 | 72,794 | 2.548e−13 | 0.056111 | 1.347e−14 | 592.69 |

All six stages have identical masks and the same release membership.
Maximum absolute differences are \(2.38\,10^{-8}\) Pa in resistance,
\(8.27\,10^{-24}\) m in slip, \(6.66\,10^{-16}\) m/s in rate and
\(3.58\,10^{-18}\) in phase. The two-rank process took 593.74 s
and 1,136.09 CPU s including launch and shutdown. The Krylov window
takes 3.79 times the direct wall time. This tests distributed execution
on one window. A scaling claim would require more evidence.

## Propagation, formation and sampling

Distances below are positive distances from the center divided by
\(\ell=0.0625\) m. Each section observation is made independently on
the two ends. Starting at the center, restrict the DG polynomial to
the guide and retain the connected part above the chosen threshold
on both traces. Crossing a marker additionally requires signed slip
of at least 0.01 µm and accumulated travel of at least 1 µm there.
The passage table records the last failing and first passing accepted
times for every constituent and their intersection. The test checks
that a passing intersection stays true through the last observation.

The station immediately outward from 2.50 is 83 on the left and 220
on the right of A and B. On C it is 111 and 272. Times of the first
successful tests are the same on the two sides to the shown precision.
The capacity time is the first accepted endpoint with a positive
station capacity. The grant is the subsequent birth clock's origin.

| Run and sample | Grant | Positive capacity | Slip ≥ 0.01 µm | Travel ≥ 1 µm | Trace ≥ 0.002 | Trace ≥ 0.020 and joint |
|---|---:|---:|---:|---:|---:|---:|
| A outward | 20.153726 | 20.2500 | 24.8750 | 37.5000 | 31.0000 | 40.3750 |
| A interpolated | 20.153726 | 20.2500 | 24.3750 | 36.8750 | 31.0000 | 40.3750 |
| B outward | 20.158549 | 20.1875 | 24.8750 | 37.4375 | 30.9375 | 40.3125 |
| B interpolated | 20.158549 | 20.1875 | 24.3125 | 36.8125 | 30.9375 | 40.3125 |
| C outward | 25.185557 | 25.2500 | 27.6250 | 36.6250 | 30.3750 | 39.8750 |
| C interpolated | 16.811309 | 16.8750 | 27.5000 | 36.5000 | 30.3750 | 39.8750 |

In A at 20.25 the outward slip is only \(1.177\,10^{-31}\) µm.
At joint passage it is 1.961545 µm. The marker lies between stations.
For the interpolated observation the table gives the first contributing
grant and capacity. An unformed neighbor contributes zero slip and
travel. On C the marker is on a cell face, so the inner neighbor forms
much sooner. Both contributing stations first exist at 25.25. The
`full` event records this separately. No interpolated age is used
as physical input. The outward station is 2.53057244 lengths out on
the coarse mesh and 2.50496377 on the fine mesh. Part of the apparent
slip difference for this convention is due to its location on a strong
gradient. Interpolation compares the same x on both grids.

From 28 to 40 the longitudinal gain exceeds widening across the center
at both levels. Left and right measurements agree at the precision of
this table. At 0.002 the transverse extent is stationary on this interval.

| Run | Along at 0.020 | Across at 0.020 | Excess at 0.020 | Excess at 0.002 |
|---|---:|---:|---:|---:|
| A | 0.521473 | 0.040309 | 0.481164 | 0.493733 |
| B | 0.521476 | 0.040309 | 0.481167 | 0.493741 |
| C | 0.535316 | 0.042419 | 0.492897 | 0.545939 |

A and B start from the same relaxed field. C relaxes the same physical
obstacle on its own mesh. Its initial fracture energy is 114.400548
versus 113.408345 J/m, and its initial extent at 0.020 is 1.041713
versus 1.046420. At 0.002 these extents are 1.218789 and 1.269011.
The initial station count is 80 versus 64. All have center phase 0.20,
zero displacement and slip, zero initial loading and 1 s ages. At 8,
C already has 25.250590 µm center slip versus 25.142482 for A.
Changes seen on the hold include the influence of preparation and
the ramp.

## Physical equations and independent histories through 44 µs

All 1,592 accepted increments and 3,184 stages pass the physical tests.
The initial constrained equilibria were checked separately. There were
7, 7 and 9 localized entries in A, B and C, including 5, 5 and 6 during
the hold. All grant sets, high witnesses, stationary identities, queues
and origins matched. Each permission is consumed only on the following
positive pair. The numbers of live stations at 44 are 192, 192 and 224.
There is one connected interior support on every stage. The outer layer
remains untouched and all fixed exterior reactions retain positive margin.

| Independent stage test | A | B | C | Limit |
|---|---:|---:|---:|---:|
| Mixed momentum residual | 1.12e−18 | 1.86e−18 | 1.45e−18 | <1e−13 |
| Divergence | 2.40e−21 | 2.40e−21 | 4.07e−23 | <1e−13 |
| Pressure gauge (Pa) | 8.40e−10 | 8.40e−10 | 2.45e−10 | <1e−5 |
| Phase reaction ratio | 0.9562 | 0.9433 | 0.9539 | <1 |
| Projected phase residual | 2.30e−13 | 2.27e−13 | 3.06e−13 | <5e−10 |
| Normalized native DG row error | 1.03e−14 | 1.03e−14 | 2.69e−15 | <1e−12 |
| Min exterior margin | 0.01785 | 0.01785 | 0.01528 | >0 |
| Inventory error (m) | 2.77e−20 | 2.77e−20 | 1.87e−20 | <1e−15 |
| Relative uncondensed error | 6.33e−14 | 6.33e−14 | 1.83e−14 | <1e−11 |
| Relative C error | 1.27e−13 | 1.27e−13 | 3.65e−14 | <1e−11 |
| Min C (m/Pa) | 1.44e−49 | 1.37e−50 | 6.60e−52 | >0 |
| Signed-law error (Pa) | 2.15e−7 | 2.14e−7 | 2.15e−7 | <1e−4 |
| Min slope (Pa s/m) | 4.216e6 | 4.219e6 | 4.217e6 | >0 |
| Weakening bound | 0.1566 | 0.1566 | 0.1622 | <1 |
| Half-step travel / D_c | 0.2791 | 0.1398 | 0.2773 | ≤0.43 |
| Age error (s) | 1.26e−19 | 1.22e−19 | 1.29e−19 | <1e−13 |
| Wall work error (J/m) | 3.38e−12 | 1.70e−12 | 3.67e−13 | <1e−9 |
| Virtual shear work error (J/m) | 3.17e−12 | 3.18e−12 | 1.76e−12 | <1e−9 |
| Polarization residual (J/m) | 8.92e−13 | 9.23e−13 | 9.64e−13 | <1e−9 |

C's smallest capacity occurs in the midpoint of step 305 at address 96,
31.999290756. The largest projected residual occurs at C84 midpoint.
The signed and absolute travel updates and local variation pass with
maximum errors of \(3.31\,10^{-24}\) m and \(1.91\,10^{-21}\)
respectively. No small-capacity floor is used. The raw excursion
maxima are 100.89, 81.08 and 65.22. Restriction to existing moving
stations gives 19.36, 6.30 and 22.37. Under the original rule the
moving threshold of one applies only above 0.250001 µs divided by
schedule refinement. The actual maxima are 0.125, 0.0625 and 0.125 µs.
These excursions warn against inferring resolved instantaneous rates
from finite passage.

| Comparison maximum | A | B | C | Limit |
|---|---:|---:|---:|---:|
| Grant low clock (s) | 3.11e−14 | 2.43e−14 | 1.85e−14 | 1e−12 |
| Grant high clock (s) | 1.25e−13 | 6.26e−14 | 1.25e−13 | 1e−12 |
| Common phase | 1.04e−11 | 2.76e−13 | 1.64e−10 | 1e−7 |
| Common rate (m/s) | 5.40e−7 | 8.98e−9 | 9.91e−9 | 1e−6 |
| Common slip and travel (m) | 1.78e−16 | 9.82e−18 | 5.74e−17 | 1e−11 |
| Common age (s) | 1.72e−10 | 9.81e−12 | 4.94e−11 | 1e−7 |
| Common f and τ (Pa) | **3.10678** | 0.22949 | 0.23628 | 1 |
| Common pressure (Pa) | 4.74e−5 | 8.84e−6 | 0.00761 | 1 |
| Event replay f (Pa) | 2.25e−6 | 1.03e−6 | 1.74e−6 | 1 |
| Shared-interval work or defect (J/m) | 2.76e−11 | 1.68e−11 | 2.47e−11 | 1e−9 |
| Cumulative work, defect or current storage (J/m) | 8.25e−11 | 3.10e−11 | 1.30e−10 | 1e−9 |

Tables round values for reading. The full comparisons include exact
indices, locations in m, stages and clocks. The independent active sets
differ on 86, 348 and 62 row-stage pairs. All associated increments
have magnitude below \(3.0\,10^{-17}\), with mass-normalized reactions
below \(2.68\,10^{-13}\). The full rows are retained. These are
near-zero classifications. Cold restoration itself preserves masks
exactly. Separate records retain 54, 66 and 92 over-limit differences
at nonmatching clocks. Every comparison on the corresponding event
replays and every shared-interval energy test passes. Only the A
endpoint discrepancy above fails the free-running comparison.

## Where the energy goes

All entries are changes from 8 to 44 in J/m. Wall work is exactly zero
on every hold increment. The cumulative ramp work stays unchanged.
The negative rock term supplies the spring, fracture and dissipation
terms. The signed defect has the sign convention of EQUATIONS.md.
The last column sums absolute incremental defects.

| Run | Rock | Spring | Fracture | Friction | Radiation | ΣD | Σabs(D) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | −936.409802 | 339.430707 | 456.294879 | 53.673447 | 87.009793 | +0.00097517 | 0.00114814 |
| B | −936.407555 | 339.425779 | 456.296317 | 53.673224 | 87.012015 | +0.00022060 | 0.00026363 |
| C | −967.391277 | 347.709125 | 471.577723 | 55.484326 | 92.619378 | +0.00072394 | 0.00089697 |

The much smaller polarization residual tests the discrete identity.
Temporal refinement reduces the signed and absolute integration
defects on the hold by 77.38% and 77.04%. A at 11 already has a
positive defect of 0.00097611 J/m. Later increments of both signs
partly cancel. The absolute measure retains this variation.

## Time and space sensitivity

The two ends and both station conventions reproduce every neutral
joint bracket in README.md. B narrows both widths from 125 to 62.5 ns.
Its interval at 2.25 shares A's upper bound, and at 2.50 it shares A's
lower bound. Thus a 62.5 ns change in the reported upper bound does
not resolve a physical arrival shift. C shifts both bounds earlier by
375 ns at 2.25 and 500 ns at 2.50. Those brackets are disjoint from A.
The 2.75 trace is still short on both sides even though slip and travel
already exceed their thresholds. Both passage tests and this negative
control survive refinement.

Values are at 44 except for the maxima over the history and the terms
marked hold, which accumulate over 8–44. Percentages use the absolute
A value as denominator. The refinement table gives signed and absolute
differences and percentages at 0, 8, 11, 28, 40 and 44 for scalars and
both tips, as well as the changes in the passage brackets. Peak rates
are maxima of absolute station rates at each integration's own stages.
They are diagnostics of the sampled histories.

| Observable | A | B | B change % | C | C change % |
|---|---:|---:|---:|---:|---:|
| Distance at 0.020 / ℓ | 2.713621 | 2.713642 | +0.00076 | 2.741878 | +1.041 |
| Outward slip and travel at 2.50ℓ (µm) | 4.009203 | 4.009434 | +0.00575 | 4.698870 | +17.202 |
| Interpolated slip and travel at 2.50ℓ (µm) | 4.410210 | 4.410452 | +0.00550 | 4.767100 | +8.092 |
| Center phase, minimum trace | 0.339966 | 0.339969 | +0.00104 | 0.346054 | +1.791 |
| Center slip (µm) | 86.83430 | 86.83544 | +0.00131 | 88.78110 | +2.242 |
| Center age (µs) | 0.268366 | 0.268315 | −0.0191 | 0.261850 | −2.428 |
| Center rate (m/s) | 3.77750 | 3.77756 | +0.00142 | 3.86901 | +2.422 |
| Center f (MPa) | 20.20614 | 20.20634 | +0.00103 | 20.59040 | +1.902 |
| Peak midpoint rate (m/s) | 4.46521 | 4.47384 | +0.1934 | 4.45814 | −0.1582 |
| Peak endpoint rate (m/s) | 4.48266 | 4.48253 | −0.00289 | 4.46487 | −0.3969 |
| Fracture storage (J/m) | 462.3800 | 462.3895 | +0.00165 | 477.9309 | +2.873 |
| Hold friction (J/m) | 53.67345 | 53.67322 | −0.00042 | 55.48433 | +3.374 |
| Hold radiation (J/m) | 87.00979 | 87.01201 | +0.00255 | 92.61938 | +6.447 |

At the shared 2.50ℓ location the absolute changes are +0.000242407
and +0.356891 µm. The difference between the 17.20% and 8.09% mesh
comparisons quantifies sensitivity to the observation convention.
The 8.09% at fixed position remains a substantial discretization
effect. Refining the mesh changes the relaxed seed, bulk solution
and quadrature stations together. No single mechanism or convergence
order can be inferred from these two meshes.

## Computational cost and resource limits

These are measured totals over each retained trajectory including entry
proposals and their probes. Each used one rank, one numerical thread and
direct solves. The ramp, hold, entry and outgoing breakdowns and all
trial durations are in the cost and attempt tables. Physical advancement
adds only accepted durations. The time stamps are cumulative on rank
zero within each process, differenced per attempt and restarted at zero
for a new process. These totals exclude separately listed discarded
pilots, offline work and final process shutdown. Overlapping jobs mean
their sum differs from elapsed time on the laptop.

| Run | Accepted / attempts | Localization repeats | Extra probe pairs | Newton corrections | Prescribed solves | Rejected directions | Largest passing residual | Wall s | CPU s | Wall / CPU s per µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 401 / 408 | 7 | 107 | 3,363 | 4,182 | 12 | 7.904e−13 | 4,610 | 4,591 | 104.8 / 104.4 |
| B | 788 / 795 | 7 | 64 | 5,522 | 6,618 | 28 | 5.755e−13 | 7,502 | 7,471 | 170.5 / 169.8 |
| C | 403 / 412 | 9 | 98 | 3,694 | 4,653 | 22 | 7.418e−13 | 9,053 | 9,014 | 205.8 / 204.9 |

The true residual is the condensed free-row check. The bordered
diagnostic can be larger. A rejected direction contributes a solve
but never a Newton update. A direct polish reuses a factorization.
There are 41, 94 and 77 polishes. The shortest physical intervals
are 66.93 ps, 1.911 ns and 1.418 ns. Rejected localization proposals
cost 915, 524 and 1,636 s. The ordinary hold steps alone account for
3,121, 5,987 and 5,995 s. The hold grant and outgoing totals are
926 + 75, 542 + 64 and 1,368 + 139 s. The nearly coincident last
A grant explains much of its localization work.

A consumed 488 s to 8, 790 s to 11, 2,337 s to 28 and 3,816 s to 40.
Extrapolating the initial hold alone gives roughly 4,110 s to 44,
underestimating the actual tail. B consumed 909 and 1,465 s to 8 and
11. C consumed 1,552 and 2,383 s. The measured direct setup and solve
times are 2,726 + 907, 4,351 + 1,433 and 5,224 + 2,083 s. Setup dominates.
The rank-zero gathered sparse matrix and factorization, the replicated
physical stage fields, station records and search data limit scale.
The practical qualification here is a small fixed box with direct
factorization.

The final launcher peaks are 623,288, 624,004 and 920,512 KiB.
Earlier segments include 629,308, 629,092 and 938,500 KiB respectively.
Some terminated launchers have no peak sample. The logical retained
run-directory sizes are 774, 1,488 and 1,364 MB including the final
checkpoint rings and linked native prefixes. They are neither bytes
written over all checkpoint rotations nor additive disk usage under
hard links. Compressed primary archives are 143, 275 and 234 MB.
Every tar stream was compared with its source before acceptance.

The separate discarded-attempt ledger includes 12 A0, one C0, 24 A2,
25 B2 and seven C3 solve failures. Successful split increments from
those pilots are listed too. Together with repeated work after
interruptions these segments add 1,559 measured seconds excluding
the deliberate rejection test. Incomplete attempts without an
end-of-attempt reading have blank times. The exhausted A1 search
alone made 61 pairs and 428 prescribed solves and took about 507 s
by the launcher minus the last completed reading. Blank entries do
not imply zero work.

## Regression coverage

The example decks validate. The 80040508a unextended ramp again matched
the archived values and work exactly in 108 increments, with 536
corrections and 608 prescribed solves in 522.72 s including launch.
The exact-cap control reached the same 108 accepted states in 122
attempts with 620 corrections and 703 prescribed solves. The cap
repetitions cost actual solves. Full ramp and pending v1 restore,
corner fields and masks, both new rank changes, late pending replay,
deliberate veto and bounded rejection controls are recorded separately.

Both the early and 80040508a regression sets give 3,592 assertions in 89
unit cases, the Stage 16D hold on both meshes and branches, frozen
stationary direct and Krylov runs, the matched strip holds and loading
case, installed examples, mature and transported checks and the history
checks passing. CTest is not green. The scoped selection gives 12/13,
the five previously failing ordinary selections 0/5 and the feature-off
selection 4/4. The six numerical difference reports agree with the
retained baseline before run-specific path text. No reference output
changed. The differences are the shell residual boundary velocity,
heat flux map, prescribed velocity function box, pressure constraint,
simple shear mobility and viscoelastic stress postprocessor tests.
The final comparison log lists each exact CTest name and length.
The repository formatter was applied to scratch copies of touched C++
files. No unrelated upstream reformatting was introduced.

The final f5dfc25d5 change applies only after both the original and
differenced stationary direct directions have failed. None of the
retained earlier steps reached that branch. The cases were continued
from verified checkpoints at each affected step. This was not a full
second campaign from zero on the final binary. The last build again
passed both input validations, 3,592 unit assertions and the 16D
regression. All three CTest selections finished with the same results.
The outer launcher ended with status 143 after the final CTest summary,
before recording its wrapper status. Rerunning the difference comparison
on the complete reports confirmed all six baseline matches.
