# Independent challenges and remaining limits

This is an independent verification pass. It uses a second
calculation on the serialized fields. It is not a claim of
external peer review. The comparison data are frozen after
each solve. Review programs have separate output destinations.
All times below refer to accepted states unless labelled as
a rejected witness or failed attempt.

## 1 · Could a failed step be contributing to the advance?

The nominal window starts with the earlier 39 µs restart.
The 40 µs pair is reached by rerunning its nine steps.
`origin.py` verifies the earlier stage and window openings.
`prefix.py` then checks the last accepted state, permission,
station histories and the raw pre-pivot records of the
failure. The guard's regular-path recorder exception left
the previous seven pairs and ledger intact. The next process
reproduced the failure before attempting a new guess.

The retry holds the stage equation, lower obstacle, duration,
permission and material base fixed. Review the stage construction
in the preceding experiment's prepared `stages.py` and the
private subclass `ObservedNewton` here. It never writes a
converged solution. The separate observational stream owns
the commit. The field and pivot records distinguish a
positive reaction on the obstacle from a residual on a
moving coefficient. In particular, on a zero-crossing bound
iteration the final reported free residual may have dropped
the offending row. The next classification must see that row
again. An initial guess that solves just that scalar equation
can still fail the coupled test.

The two archived 48 × 32 trials and the separate 11.29 µs
pilot reproduced both physical stages exactly, including
signed zeros, the scalar fractions and factor counts. The
time split in the old 11.3 µs history gives different
admissible solutions. The split changes the stage basis in
time. Comparing the recovered g to the newly inserted
endpoint, the maximum rate gap is 8.66e−6 m/s and traction
gap 5.78 kPa. At their common 11.3 µs endpoint the gaps
are 7.34e−6 m/s and 14.22 kPa. Both comparisons give zero
differences in motion and material membership. Same-parent
solver tests and different time partitions answer different
questions.

Six veto controls compare the new result with a separate
cold solve from the same checkpoint. Four discard a shorter
proposal on an ordinary neighboring step. The other two
discard the entire recovered request and submit that exact
target again. The latter repeat 94 failed e factorizations
and the associated recovery at 40.25 µs, or 85 failed g and
90 failed e factorizations plus recovery near 10.67 µs.
Discarded losses of 0.193999543 and 0.063019274 J/m never
enter cumulative work. Neither the previous pair nor the
section ledgers nor the pending set changes. The repeated
requests match the cold results exactly, including the
history fields and stage observations. This tests a live
solver after rejection, in addition to a cold start.

## 2 · Could loss of significance at a nearly virgin section explain the result?

`local_return.py` directly integrates the projected shear and
the section compliance. It bisects the physical signed-rate
equation, independently of the asinh coordinate used by the
solver. This is a fixed-field check using the inherited
high-precision geometry. The input set consists of 220
section observations of keys 287 and 2084, including g and e
in every regular and shifted window and both incoming-field
controls. The largest relative discrepancies in C and D are
below 1.36e−16 and 1.20e−16. The maximum rate discrepancy
relative to the larger absolute value is below 5.89e−11
and the maximum absolute traction gap is below 1.51e−8 Pa.
There is no reversal in the sign of the recomputed rate.
Changing the normal integration from order 6 to 12 changes
traction by less than 5e−11 Pa here.

An additional 440 checks cover adjacent keys 288, 289, 2082
and 2083. The relative C and D gaps stay below 4.03e−16 and
5.08e−16. The maximum relative V and absolute f discrepancies
are 2.01e−14 and 1.54e−9 Pa. None of the 660 checks changes
the sign at order 6 or 12. At 40.3125 µs the 6-pair shifted
history gives \(D-U_*=-2.0142\,10^{-32}\) m on key 287 and
the 12-pair shifted history gives \(+1.7923\,10^{-30}\) m.
Their tiny signed rates are −2.66e−25 and +4.38e−23 m/s.
The opposite traction signs therefore follow from the
different integrated bases and projected shear.

The sign can also be checked without any root finder. Write
\(h=\alpha\Delta t>0\), \(w=h|V|/D_c\), let \(U_*,\theta_*\)
be the known TR-BDF2 terms and write \(X\) for the argument
of asinh evaluated at \((\theta_*+h)/(1+w)\). For fixed
positive compliance and fixed stage fields the derivative of
the signed residual \(U_*+hV+Cf-D\) is

\[
 h+C\left[\eta+\sigma a
 \frac{X/V}{\sqrt{1+X^2}}
 \left(1-\frac{b}{a}\frac{w}{1+w}\right)\right].
\]

Take the continuous limit at zero rate. Over the independent
bisection interval \(0\le w\le0.43\), the last parenthesis
exceeds 0.65. The derivative is positive and the residual at
zero is \(U_*-D\). Since the ends bracket zero, the unique rate
in this interval must have the sign of \(D-U_*\). This argument
requires the same mixed fields, phase and history base. All
three can change with the time partition.

This challenges the local solve and the integration of those
particular moments. It does not repeat the global Newton
solve at higher quadrature order. A tiny compliance can
be genuine and still make the magnitude of traction depend
strongly on the trajectory of a tiny phase coefficient.
A small residual in metres does not bound the resulting
stress error in Pa.

## 3 · Could the permission be an artificial measure of advance?

`projection.py` uses the prescribed analytic graph and the
grid spacing, with no access to the solver's cell-to-section
table or profile transfer. It reconstructs the initial coverage
from positive cells at the wall stop. It takes the tied cell
identities, predicts the entire newly incident station set and
compares that result to the grant. This is a check of which
sections are involved conditional on the measured ties. It
does not predict the time of a tie. The uncondensed phase
observations and low/high witnesses test the timing decision
separately.

`readback.py` imports no experiment code. It rebuilds both
sides of the phase contours from the serialized coefficients,
tests all incident faces at first-passing markers, and checks
the marker slip and travel conditions at every endpoint. Its
formula for the e increment is the two-step BDF difference.
The primary path integrates three rates with TR-BDF2 weights.
It also rechecks positivity of age, the signed law, kinematic
balance, the incremental and accumulated station losses, the
permission consumed at g, zero wall work and the energy ledger.
The energy telescope alone is a consistency test. The separate
work quadrature and force checks are essential.

The first readback process ended with status 143 after the
seventh of eight histories, with no failed scientific
assertion in its log. A new full pass completed all eight.
A display-script call initially passed three mappings to
`dict.update`. Splitting the update into three calls changed
only reduction of the existing signals. The original logs
are retained. The fourth large 48-grid timing in the decision
record was corrected after comparing actual key lists with
the sparse live-count progress output.

## 4 · What remains of the failed native comparison?

The old native time-prescribed comparison **still fails**.
The row check rebuilt both solvers' low and high fields,
including the independent-search case, and reproduced the
saved signed table byte for byte. At 28.594595315583 µs,
row 4761 has normalized solved margins 5.34520e−13 in
ASPECT and 1.82117e−13 in FE. Their relative difference
is 1.935032. The reassembled value is 1.939614. Both
exceed the 0.5 bound. The high witnesses are negative
near −1.893e−8. The endpoint KKT tests pass and the
same rows 3014 and 4761 grant the same 24 sections.
The independent search changes the recorded low by about
1.03e−18 s. A matching decision cannot repair the failed
relative comparison. The restart chain goes through the
free-search 29 µs endpoint and the native 31 µs pair.

## 5 · Why did the new native history fail?

**First refused sample.** Internal stage of pair 15 at
34.5927517785585 µs. The full equilibrium reconstruction
encounters a 1.278397258e−11 relative error in section 420,
and 1950 fails as well. The run begins at 33 µs. Rechecking
each stage of the first 14 pairs, including the two rejected
requests and both sets of witnesses, succeeds. Rows 3329
and 4446 admit sections 420–431 and 1940–1951 at the last
low. Those two rows also provide the only positive phase
coefficients on the two offending segments at the failed g.

**Cold reproduction.** The native archive after pair 14
is written immediately after the balance, state move and
pending grant. The restart compares 988,610 values with the
parent and 1,003,656 with the refused pair, including signed
zeros. All match. The opening work and ledger entries for the
refused request agree exactly. The physical assertion fails
again. No part of the 35 µs committed file is a restart source.

**Independent geometry.** Recompute the moments on the
serialized primitive fields with 65 decimal digits. The chart
uses the given binary vertices, joins and slope, recreating
the station rule before performing any evaluation of damage.
At order 6 the relative equation errors are 1.27708e−11
and 1.15919e−11. The independent Cartesian compliances agree
with these reference compliances within 2.68e−14 and 7.36e−16,
respectively. The native errors remain above the limit. The
drive inferred from the reported U, C and f has nearly the
same relative error as C. The precise signed solves at fixed
fields change f by −2.136 and +1.954 µPa. Doubling the normal
order changes C by less than 2e−38 relatively on these two
cuts at this stage. That result concerns extremely small,
smooth integrands over these two short intervals only.

**Which operation matters?** In cell 369 the only positive
coefficient multiplies \(u^2v^2\). In cell 494 it multiplies
\((1-u)^2(1-v)^2\). The contributing normal intervals are
12.064 and 60.520 µm long, respectively, in cells of width
20.833 mm. Both lengths, products of face distances and
quadrature weights enter C. A small perturbation of a foot
changes where the normal intersects a vertical face. The
resulting relative error is magnified when the contributing
interval ends close to a corner.

For a controlled substitution, keep the 65-digit damage
coefficients and evaluate the compliance on the indicated
sample data. The comparison is \(C_{\rm test}/C_{65}-1\).
All entries are signed and scaled by \(10^{11}\).

| Changed input | 420 | 1950 |
|---|---:|---:|
| Round the exact foot once to nearest binary64, then reclip | +2.26315 | +1.34347 |
| Use ASPECT's foot, then reclip precisely | +2.26315 | −1.99580 |
| Replace the two unit coordinates only | +2.08542 | −1.97528 |
| Replace the line and metric factors only | +0.51544 | −0.40406 |
| Reconstruct all sample factors from the native export | +2.60086 | −2.37933 |
| Reported native C | +2.60086 | −2.37932 |

There is an independent scaling check. With z measured from
one end of a corner interval of length L, the two small face
distances are proportional to z and \(L-z\). At this small
damage F is linear to leading order. At fixed angle and slowly
varying J the determining integral is

\[
  \int_0^L z^2(L-z)^2\,dz = L^5/30.
\]

Using only the measured change of clipped length in
\((L_{\rm measured}/L_{65})^5-1\) predicts +2.26313e−11
and −1.99572e−11. The full reclip with the observed foot gives
+2.26315e−11 and −1.99580e−11. The leading mechanism accounts
for the signs and magnitudes without invoking a rate singularity.

The exported foot shifts are +3.750e−18 and +1.659e−17 m.
Already the nearest double alone can exceed the limit. One
should test the precision of panel subdivision, distances
to faces and integration weights together before deciding
on a remedy. Computing a single complement more accurately
cannot resolve the error on row 3329. The native footprint
is the one used by the private experiment. This finding
does not diagnose an unrelated production geometry provider.

The full reconstruction of C from the **exported** rule is
within 3.90e−16 relatively on all 24 new sections. A separate
Cartesian evaluation on those samples gives a maximum relative
section-equation error of 6.97e−15 and capacity error of
6.26e−16 over the live set of all eight excluded stages. This
isolates the mismatch between the sampled geometries. It
does not replace the independent rule or pass the failed trials.

**Two tests of consequence.** Rounding the final unit
coordinates and weights to binary64 after clipping in high
precision gives a worst relative C discrepancy of 1.89e−12
on the 24 new sections. Rounding both distances to the two
opposite faces independently reduces that maximum to 2.08e−16.
These are local contractions at fixed fields. They leave open
the cost and accuracy of a coupled implementation.

The two failed keys weigh 6.544 µm together. Their instantaneous
friction plus radiation power totals 9.55e−18 W/m on the refused
g. With both precise forces substituted and all other fields
fixed, the largest change of a normalized held reaction is
3.18e−17. The smallest held reaction is 4.51e−5. The virgin
minimum remains 0.04175 on 3886 and 3889. No held sign changes.
The reassembled constrained phase ratio remains 0.0452 or less.
This test measures only the direct effect of the two forces.
The complete response to a changed geometry, and any later
motion on that response, remain untested.

### Partial-interval comparison

One comparison assertion initially failed on net movement
because the old scoring routine reduces its last movement
mask through the end of its input array. Its two inputs
previously always had a common final time. The refused native
block ends the usable trajectory earlier. The two full-field
frames have their final **shared** time at 34.5 µs. The FE
input continued to 35 µs and the native prefix to the low at
34.547145906 µs. Restrict both independent mask inputs to the
same last common time and repeat the unmodified comparison
on every shared observation. This resolves the counter
mismatch with zero differing net movements. The original
scoring error and the independent physical failure have
separate logs. The latter is unaffected.

## 6 · Why can a change of guess still fail?

In the extra test at 11.291421356 µs use the incoming mixed
and damage fields, starting from the same 11.279289322 µs
parent. The original extrapolation includes the increment
between the preceding g and e. The new initial fields omit
this increment. After 60 iterations the last bracket on
row 3786 is [−0.226525823, +0.008428825] J/m. Its zero is
at fraction 0.1107276442. With the original predictor the
corresponding numbers are [−0.223283189, +0.011616228]
and 0.05754675085. Both segments respect the obstacle.

The scalar seed on the new segment has a maximum scaled
defect of 1.7340e10 on row 4743. After six decreasing
corrections, row 4746 still has reaction −0.00226759422 J/m
on the obstacle. This is 3.26534e9 times its tolerance.
Classification would release it. The stiff-ray pivot
repeatedly removes it while other coefficients share the
same rays. None of the 17 lengths on the seventh search
improves this maximum. The original extrapolation's recovered
g instead moves row 4746 to 5.75622e−6. Its residual is
below 5e−19 J/m at that evaluation.

The fresh solve from the stalled guess returns to the first
predictor's cycle on 3786. The sum of the failed and seed
work is 91 + 7 + 89 factorizations. The very small mixed
defect and the small final **restricted** residual omit a
large alternating phase reaction. This is a genuine failure
of this initial-guess strategy. Compare only the accepted
states. The sign, lower bound and convergence threshold
remain in force on every retry.

### Controlled change of the search direction

Keep the same incoming start, first 60 iterates, last two
mixed and phase fields, 12 scalar probes and initial merit.
Change one operation in forming the seed. Solve for all
classified free rows at once and still remove any rows whose
correction would violate the bound. Keep the ordinary pivot
in the subsequent fresh Newton solves. Seven full steps
now strictly reduce the merit to 0.000508. The fresh solve
recovers g. The incoming start also cycles at e and its
scalar seed suffices there. Both stages then pass on a new
evaluation of the pair. Total cost is 185 factors, against
92 for the original extrapolation. The maximum discrepancies
against that independent solution are 4.29e−17 m/s and
1.21e−7 Pa. Both held ratios and substituted ratios stay
below 2.81e−13 and the two phase motion masks agree.

The comparison implicates the interaction of starting
fields and a restricted correction. The first two-cycle
alone cannot predict success. This one change of direction
only tests a local diagnostic. Removing the pivot in a
general solver would require tests for rank loss and bad
conditioning on shared stiff rays. No such change has been
made or recommended.

## 7 · Do distinct starts reproduce the compliance on each field?

Check the largest relative C discrepancy at every common
stage of the 16 successful extra starts. Four maxima exceed
the scale \(10^{-11}\) used to test the native integration
on **one fixed field**. Here the different starting guesses
can change the final phase within tolerance. Separate those
effects first.

| Time (µs) | Key | C (m/Pa) | Signed change (m/Pa) | Relative gap |
|---|---:|---:|---:|---:|
| 10.750000 | 1533 | 4.009e−37 | −4.643e−48 | 1.158e−11 |
| 40.073223 | 305 | 4.475e−42 | +2.091e−52 | 4.673e−11 |
| 40.125000 | 2070 | 7.163e−40 | +4.202e−50 | 5.866e−11 |
| 40.292893 | 1958 | 1.664e−30 | +3.587e−40 | 2.155e−10 |

The high-precision calculation repeats the two moments and
signed law at each implicated section and at the location
of the maximum traction gap. It uses both physical stages
and both sets of converged fields. All 32 reconstructions
agree within 8.44e−17 relatively for C, 9.10e−17 for D
and 8.46e−10 Pa for traction. No sign changes. For an
independent check of the actual difference, integrate the
derivative on the first field against the measured change
in phase,

\[
 \delta C=\frac{1}{G} I\!\left(
   R\frac{H'(d)}{(1+H(d))^2}\,\delta d\right).
\]

This accounts for all four changes within 2.14e−15 of the
magnitude of each increment. Here the small field difference
explains the compliance gap. The largest absolute traction
change at the last time is 2.04e−5 Pa on section 2081. No
motion, eligibility or held-sign decision differs. This test
gives a different diagnosis from that of the two refused
ASPECT cuts, where the fields are identical and changing
the sampled geometry changes the answer.

## 8 · What happens on the nested clock after the last large grant?

The 48 × 32 history approached an additional cycle at the
**endpoint** of its first request after 43.625 µs. The
first uninstrumented attempt took 92 factorizations and
returned a mixed maximum of 7.03104e−24 and a free phase
defect of 0.0327312 J/m. The cold attempt from the complete
accepted pair repeats both numbers and the cost. The recorded
last two pre-pivot maxima occur on 6578 and 7245, respectively.
The last ratio is 6.28439e10. At row 7245 the bracket goes
from +0.00755994 to −0.0327312 J/m. The segment has phase
values of 2.48281e−26 and 5.39640e−27. The latter is the
lower obstacle. Sixteen probes put the zero at a fraction
of 0.9357959974, with phase 6.64399e−27. The full scaled
defect at that probe is 0.2432. The search used no damped
correction. The scalar probe itself is never a parent.

A new pair took eight factorizations. The next five used
13, 17, 15, 17 and 16. Neither request list nor physical
clock changed. The restarted comparison checks equality
including signed zeros across the full pair, the remaining
times, the carried work and both equations at the limit.
The original attempt has the exception maxima. Only the cold
attempt has the full per-pivot record. Restart at the common
43.625 µs endpoint preserves the intervening motion counts.

### Fine-grid clock versus the local signed solve

At the recovered endpoint and the worst fine-grid traction
gap, select the maximum rate and traction keys separately.
Repeat both physical stages on the parent of each clock
using the independent 65-digit calculation. The resulting
16 returns have no sign discrepancy. The maximum relative
C and D errors are 1.248e−12 and 1.177e−12, respectively.
The largest rate and traction discrepancies on **fixed**
fields are 1.885e−11 m/s and 7.972e−5 Pa, on a very
different scale from the difference between trajectories.
Doubling the normal order changes these tractions by
at most 1.37e−11 Pa.

| Time (µs) | Key | Clock | C (m/Pa) | V (m/s) | Traction (MPa) |
|---|---:|---|---:|---:|---:|
| 39.448223 | 3328 | nominal | 3.23722e−43 | −1.20779e−27 | −0.540797 |
| 39.448223 | 3328 | nested | 2.15411e−43 | −6.43451e−30 | −0.115582 |
| 43.698223 | 550 | nominal | 2.40729e−22 | 5.86294e−7 | 4.456113 |
| 43.698223 | 550 | nested | 2.34566e−22 | 9.74784e−7 | 4.497905 |

Both observations compare nominal g with nested e. The
first difference is concentrated at extremely small
compliance. The second has rates of order 1 µm/s. Neither
local signed solve explains away the temporal discrepancy.

## 9 · Coverage of the independent pass

The second physical assembly covers **2,094 accepted FE
stages and 318 witness stages** from the new runs. This
counts repeated controls and includes both pieces of the
last cold continuation. It omits no new accepted FE stage.
There are 53 localized permissions across these runs, each
with six additional stages checked. The original longer
proposal and both bracketing requests remain distinct from
the accepted history. No held sign is opposed in the
reassembled records. There are zero discrepancies in the
tied rows on accepted stages or witnesses. Maximum scaled
phase violations are 0.951074 on solved rows and 0.951025
or less on reassembly, both below one. The mixed momentum
maximum is 1.369e−18 or less.

A separate history calculation reads ten trajectories, with
5,089 pairs, 186 permissions and 896 contour comparisons.
Those counts include shared prefixes. The maximum contour
difference is below 5.14e−15 m. The independent energy
telescope closes within 7.11e−15 J/m. The largest normalized
section equation defect is below 4.794e−12. The corresponding
maximum signed law error is below 2.16e−10 Pa. These numbers
exclude the refused ASPECT request and successors.

The signal test uses rates directly from each stored g and
e and differences of cumulative station losses divided by
the full step duration. It reproduces the number of strict
peaks near every grant and also reports three other time
windows. The row test reads the actual coefficients, checks
monotonicity, and reconstructs both the last stage increment
and the net increment between common times. Every differing
row identity on both grids agrees with the mixed comparison.
In particular, the 32 coefficients at 27.323223 µs carry a
lasting increment difference despite agreeing on motion at
the sample. Neither an unchanged final support nor matching
grants establishes local integration accuracy.
