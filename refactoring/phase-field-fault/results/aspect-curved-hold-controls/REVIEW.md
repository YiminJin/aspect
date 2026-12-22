# Verification, unresolved errors and cost

## What was replayed

The study starts at dab77b871ec49893bb1ee7956c43b94a3416d750.
The SHA-256 of the 294-entry input manifest is
ea18c6f90babb1c5f36e9c9d7a0f7350f7c9d8ba887656d19ae2366036d7ec58.
The original seven private patches match the 20C.10 hashes. A separate
manifest lists 59 FE modules from the private library. The new audit
patch is applied to a separate copy for the controls. No ramp, native
ASPECT run or production interface is part of this study.

* On each clock, the committed stage and endpoint of ramp block 45
  reproduce every field included in the compact start of block 01,
  including sign bits. The pending set is empty. All 572 live sections
  have positive incoming speed. Replaying three pairs through the
  original solver on each clock gives exact equality of all 12 stage
  records, shared station histories and 93,312 DG coefficient values.
  The remaining coupled results are the original archived A.
* The ramp endpoint contributes 5.399430 / 2.236517 J/m to the
  final ramp pair on the coarse / nested clock. Carrying the inward
  wall velocity through the first accepted hold quadrature would
  add 6.517688 / 3.817973 J/m of spurious work. The measured wall
  work is zero, including at the first internal stage. A and B keep
  the incoming slip rate. Using it also in C would give false first
  increments of 2.47625 / 1.45055 nm at the fastest section and
  0.004567 / 0.002675 J/m of specimen loss.
* A and B have 441 / 866 accepted pairs each, through 44 µs.
  Of these, 424 / 849 endpoints were requested. Each of the 17
  extra low endpoints per clock in A grants permission only. The
  first positive capacity and nonzero age occur at the following
  internal stage. B uses those lows as extra observations. There
  are 636 later births per bend in A and none in B or C.
  The old and eventual A sets agree by identity across clocks.
  No new pair failed acceptance in either control.

## Fixed phase

The two evaluations of available energy start from each clock's own
state. Direct strain and storage integration is compared with signed
section work using the zero-resistance static solution. All entries
are J/m.

| Clock | Mechanical at stop | Minimum | Difference | Half work | Difference less half work |
|---|---:|---:|---:|---:|---:|
| Coarse | 47173.7449452951 | 47167.7127217295 | 6.03222356565939 | 6.03222356565954 | −1.51e−13 |
| Nested | 47173.7449454881 | 47167.7127218877 | 6.03222360040376 | 6.03222360040400 | −2.36e−13 |

The tolerance was 10⁻⁹ J/m. Dropping ds gives 2332.44 with wrong units.
Reversing the sign misses by 12.0644 J/m. The minimum displacement
and pressure Gram pivots were 1.30787 and 1.88147 × 10⁻⁵. The scaled
reduced stiffness eigenvalues ranged from 0.90276057 to 1 within
roundoff. Its inverse action on the actual load matches the observed
change to 2.83 × 10⁻²⁰ in the scaled variables. With the lift unchanged,
the relaxed momentum and divergence maxima were below 3.61 × 10⁻²¹
and 8.05 × 10⁻²³. The scaled wall reaction check was below 2.45 × 10⁻¹².

In B, at every g and e, the energy above the static minimum equals
available energy less cumulative loss less the signed work residual.
The smallest energy above the minimum was 0.27336908 / 0.27336988 J/m.
The smallest allowance remaining after losses was 0.27316847 /
0.27331433 J/m. There was no overshoot, even without an allowance for
numerical energy supply. The latter equals minus the work residual
since the phase is fixed. The largest single-stage magnitude was
8.68 × 10⁻⁶ J/m. At 44 µs the coarse whole-specimen losses were
137.861901 / 5.759055 J/m for A / B, with residuals −6.87 × 10⁻⁴ /
−2.01 × 10⁻⁴ J/m. The nested residual magnitudes are smaller for both.

The free phase equation would already drive damage in B at the first g.
On both clocks 460 admissible rows are below minus their row tolerances.
The minimum occurs at DG row 3674. The raw residual is −0.0355771 /
−0.0239941 J/m and the mass-normalized residual is −0.0122954 /
−0.00829236. At 44 µs the nested minimum is −0.460037 at row 3085,
with 556 rows below tolerance. Equality holds on every coefficient.
The constrained phase does zero work and has zero fracture increment.

| B check over both main trajectories | Largest absolute value | Limit |
|---|---:|---:|
| Mixed tangent relative residual | 9.66e−15 | 8e−13 |
| Scaled momentum | 2.00e−18 | 1e−13 |
| Weak divergence | 7.66e−23 | 1e−13 |
| Mean pressure test | 1.48e−10 | 1e−5 |
| Relative section equation | 2.05e−15 | 1e−11 |
| Signed law (Pa) | 1.37e−12 | 1e−4 |
| Age (s) | 2.17e−19 | 1e−13 |
| Integrated shear inventory (m) | 1.40e−19 | 1e−15 |
| Polarized energy identity (J/m) | 2.18e−14 | 1e−9 |

The maximum stage slip parameter was 0.037104 against 0.43.
The smallest effective rate derivative exceeded 4.22 × 10⁶ Pa s/m.
The original full Newton correction with frozen rows was run separately
for the first pair of blocks 01, 08, 17 and 23 on both clocks, plus
the second pair of nested block 01. Over those 18 stages the largest
discrepancies against the cached mixed solve were 1.52 × 10⁻¹⁷ m/s,
6.55 × 10⁻¹¹ Pa, 5.43 × 10⁻²⁰ s and 1.62 × 10⁻²⁷ m in rate, force,
age and either slip or travel.

## Locked slip

Reassembling the incoming displacement and shear at zero outgoing
rate gives maximum phase violation divided by tolerance of 0.0004231 /
0.0004849. Recovering the reaction as \((D-U_8)/C\) changes the
incoming traction by less than 1.88 × 10⁻⁷ Pa. The largest reaction
is 23.16725 MPa. The locked system therefore supports a finite reaction
without adding slip work.

The warm trajectories cover three pairs through 8.0046875 / 8.00247779 µs.
Neither needed a Newton correction. In a fresh process on each clock,
restore the first constrained pair and perturb displacement DOF 1388 by
10 nm and phase coefficient 3725 by 10⁻⁵ for the next g guess. Five
corrections on each clock recover the second and third pairs. The
endpoint differs from the warm result by at most 2.43 × 10⁻²¹ m in
displacement and 1.02 × 10⁻⁸ Pa in reaction. The phase change is zero.
The phase violation ratio remains below 0.00649, the virgin margin
above 0.06209 and the identity defect below 1.29 × 10⁻¹⁴ J/m.
Travel, integrated slip, all work totals and section work match the
ramp exactly. Zero rate and increasing age hold at both stages. This
satisfies the short stationary check and ends C.

## What fails under time refinement

There are 831 exactly shared times after the stop, 424 coarse endpoints
and 407 coarse g observations. The pointwise tests cover the same
572 original sections, including the smallest positive capacities.
Each count is the number of times with at least one failure. The two
main histories include inherited differences at the ramp endpoint.

| Path | Rate failures at 10⁻⁸ m/s | Worst gap (m/s) | Traction failures at 822 Pa | Worst gap (Pa) |
|---|---:|---:|---:|---:|
| A | 831 | 0.00054472 | 72 | 45364 |
| B | 831 | 0.00642939 | 831 | 657841 |

At the first shared observation, 8.000915291 µs, the first failing
rate keys are 913 in A and 903 in B. Traction fails at key 900 on
both. At 8.0015625 µs B has its largest rate error at key 989 and
largest traction error at key 1471, x = 125.668142 mm. At key 1471
the signed rates are 3.11 × 10⁻¹⁹ / 9.30 × 10⁻¹⁶ m/s. Evaluating the
law at these rates gives 2.132742 / 2.790583 MPa. Changing age alone
at the nested rate accounts for only 5.51 × 10⁻⁷ Pa of the difference.

For that section \(C\) is about 3.497 × 10⁻²⁶ m/Pa. Independently
solving the full system gives
\(C(f_8-f)=\Delta U-\Delta D\) to 3.32 × 10⁻³⁴ m. The slip changes
are 5.636793 / 3.339659 × 10⁻²⁰ m, dominated by the first incoming
quadrature contributions of 5.636793 / 3.339353 × 10⁻²⁰ m. The
changes in D are about 4.66 × 10⁻²⁴ m. The tiny compliance turns
the difference in slip into a large force difference. This section's
weighted loss by 44 µs is only 1.25 × 10⁻¹⁷ / 9.10 × 10⁻¹⁸ J/m.
No section was excluded on this basis.

A separate refinement starts **both** paths from exactly the same
coarse ramp pair and ends at 8.0046875 µs. Each subdivision makes
the preceding g and e times its endpoints. Reuse the original nested
A windows and solve B independently.

| Pairs | A minus B mean on old bends at 8.000915291 µs (nm) | At 8.0046875 µs (nm) |
|---:|---:|---:|
| 3 | 0.026233 | 0.360272 |
| 6 | 0.028138 | 0.362274 |
| 12 | 0.029489 | 0.362678 |
| 24 | 0.029810 | 0.362775 |

The early slip difference persists. At the last endpoint the largest
pointwise B differences from 12 to 24 pairs are still 7.34 × 10⁻⁵ m/s
and 126170 Pa. Over the full main histories, the maximum change of the
original bends' A minus B mean is 0.469 nm and that of their loss
difference is 0.000362 J/m. Between 13 and 44 µs the computed rate
increase in A exceeds 10⁻⁸ m/s on all 251.392 mm of old sections.
The decrease in B exceeds that threshold on 248.043 mm. The remaining
3.348 mm also slow down numerically. The evidence supports renewed
sliding in the original groups. Pointwise force estimates at small
capacity would require a separate resolution study.

## Independent review and failed checks

The read-only review uses the archived arrays and NumPy without the
FE or comparison modules. It reconstructs the fitted Gauss panels
and arclength weights from the abscissae and guide slope for 2372
sections. The largest weight difference is 8.58 × 10⁻¹⁸ m. Starting
with the actual ramp inventories it integrates the trapezoid stage
and uses the BDF extrapolation to reconstruct the endpoint. Across
5228 stages the maximum discrepancy in slip or travel is below
1.20 × 10⁻²² m, age below 2.08 × 10⁻¹⁷ s and group loss below
1.30 × 10⁻¹⁴ J/m. It verifies the mean, speed, total and active
lengths by group, the fixed-phase bound and locked restart. The
52 closed B and C blocks preserve all packed section values and
sign bits. The figure reproduced byte for byte from the retained
series. A second early A replay gave identical decompressed stage
tables. The gzip timestamps differ.

Two failed checks preceded the final reductions. Their logs are retained
alongside the passing reruns.

1. The initial sparse checkout omitted the nested time integration
   dependency that supplies the Python section module. Import failed
   before solving. Including the transitive Python sources fixed this.
2. The first interim table reduction compared the last group in a list
   with the full B ledger. At the first coarse g that group contained
   just the bends, with 0.000067342 J/m against 0.007542812 J/m for
   the specimen. Selecting the whole group by name restores agreement.
   The independent review repeats the wrong selection as a negative
   check. No physical state, ledger or tolerance was changed.

## Resource use

One low-priority worker on CPU 20 with one numerical thread, no MPI
and no overlapping tests. After the requested removal of the thermal
pause, the resource monitor still checked swap activity, available RAM
and disk, with pause thresholds of any swap traffic, below 4500 MiB
available RAM or below 900 MiB free disk. No swap activity or resource
pause occurred during the controls. Times are measured seconds for
the indicated Python processes. RSS is the peak in KiB.

| Work | Pairs | Corrections or factorizations | Wall | CPU | Peak RSS |
|---|---:|---|---:|---:|---:|
| Early A replay, both | 6 | 24 full | 17.98 | 17.76 | 991912 |
| B coarse, 36 µs | 441 | 1113 reduced | 581.06 | 572.64 | 1067400 |
| B nested, 36 µs | 866 | 2012 reduced | 1125.08 | 1108.43 | 1050560 |
| C warm, both | 6 | 0 | 13.65 | 13.49 | 910764 |
| C cold, both | 4 | 10 full | 13.67 | 13.51 | 992692 |
| B subdivisions, additional | 42 | 84 reduced | 57.10 | 56.36 | 1027964 |
| Full B comparison | 9 | 20 full | 17.10 | 16.88 | 908424 |
| Main table reduction | — | — | 23.46 | 23.21 | 919384 |
| Final independent group review | — | — | 9.39 | 9.28 | 163216 |

Each full B trajectory uses one mixed factorization, 572 response
right-hand sides, two static solves and two mixed backsolves per
Newton correction. The displacement and constraint positivity tests
use separate factorizations. B cost 16.14 / 31.25 wall seconds per
simulated µs, including the stage audits. These are selected process
costs. They exclude pre-run waiting, setup, interim and repeated checks,
plotting and archiving. The verification logs give the repeat runs and
failed checks. Their resource tuples end with cumulative swap pages,
available MiB and free disk MiB. The first two entries were disabled.
