# Verification record

## What ran

The stage is a standalone Python finite-element experiment. No ASPECT
process or production parameter file was invoked. The private driver
constructs the full mapped Taylor–Hood Q2/Q1 box with DGQ2 Bernstein
phase. The material labels own their resistance, age, slip and travel.
The frozen 19B driver calls its trial solver for the midpoint and
endpoint, locates first entries from one accepted parent and calls the
uncondensed physical audit before saving the pair. The next attempt
restores the endpoint, pending release mask and remaining absolute
targets. Original base and donor directories were read-only inputs.

The single changed runtime quantity is the gradient of the virtual wall
test at each of two quadrature rules. The local factory supplies it via
the private Domain subclass. The original pressure gauge, Cartesian
stress recovery, projected shear return, work gate and energy identity
consume it. The diagnostic factory is installed once by importing the
archive module, including for the array worker. This leaves all 19B
source and checksums intact. Read these entry points in order.

~~~text
refactoring/phase-field-fault/results/curved-centroid-audit/campaign.py
refactoring/phase-field-fault/results/curved-centroid-audit/archive.py
refactoring/phase-field-fault/results/curved-centroid-audit/wall.py
refactoring/phase-field-fault/results/prescribed-curved-growth/propagate.py
refactoring/phase-field-fault/results/prescribed-curved-growth/operators.py
refactoring/phase-field-fault/results/prescribed-curved-growth/physical.py
refactoring/phase-field-fault/results/curved-centroid-audit/work.py
~~~

## Discrepancies and discriminating checks

**Rejected shifted flat.** On the unmodified solver step 49 goes
from .750 to .875 µs. Its resultant work is 150.03845394 J/m. In J/m
the original exception gives −1.47401917e−9 for resultant minus
nodal reaction, above the 1e−9 limit. The absolute polarized identity
gap is 4.294e−14. The saved parent and proposal are unchanged.

| Same states, independently contracted | J/m |
|---|---:|
| Resultant minus original nodal test | −1.47402457e−9 |
| Omitted interpolation remainder | −1.47435415e−9 |
| Resultant minus corrected test | +3.34940e−13 |
| Resultant minus alternate homogeneous test | +2.37310e−15 |
| Corrected minus nodal minus remainder | −5.36e−15 |
| Corrected minus separate stress action | −5.51e−15 |

Independent contraction orders account for the few femtojoules per
metre of difference. With β = 0 the interpolation remainder vanishes
to roundoff. The positive warped bend would have failed at the same
step (−2.76823e−9 J/m). Both shifted flat signs and the bent mirror
pair passed .875 µs with the exact lift. The corrected flat rerun
matched every stored array, physical field, bound mask, clock and
pending target on the common 48-step prefix, start and rejected step.
The first full ramp took 108 accepted steps, 588 corrections, 36.79 CPU
s and 71.22 elapsed s while sharing the CPU with checks. The peak
corrected gap there was 3.26e−12 J/m or less. The hold adds no wall
work. The audit continues to check the independent energy identity.

**Face convention.** At ±.25, .50 and .75 ℓ on unwarped flat grid 4,
always using the higher-index cell at both ends pairs opposite traces.
This caused an artificial difference up to .00105114 in drive divided
by $K_f$ even though the band integrals were symmetric. Selecting
the cells approached from inside on both sides, or from outside on
both, reduces the maximum below 5e−16, including shifted strike grid
4s. The coordinate never moves. The face challenge retains all three
choices. Exact interval roots also pass an isolated quadratic gap, two
intervals separated by a jump and a missing-marker control.

**Weak row.** An early independent evaluation first formed GZ in
binary64. At a grid-3 replay sample the recombination differed by
.001049 of a row tolerance, exceeding the additional .001 check.
The physical row passed. Form GZ in extended precision before
subtracting the resistance and multiply the penalty by the jump before
the quadrature weight. These changes belong to the independent check.
The native row and all physical thresholds are unchanged.

**Clipping and registration.** The primary integration uses physical z,
including the reflected interface set. The reference integrates in ρ.
The six projected controls use the original lengths even on the shifted
strike mesh. The compact even projection through solver DG nodes gives a
normal-centroid bias of at most .003198 mm. Projecting an even transverse
quadratic with known .020 edges gives a maximum normal midpoint error
below .006784 mm. Both enter their respective thresholds. The original
Cartesian tests retain the physical even-field and quadratic profile
biases. For the .020 normal test include the largest jump between the
two strike traces and test both traces separately. The two adjacent
traces are ordered in increasing computational ξ. A missing level or
ambiguous interval cannot pass. A sampled ridge stays descriptive.

**Rejected search.** The two 10 × 6 bends each rejected step 314
proposed from 33.250 to 33.375 µs. At the endpoint a four-iteration
cycle was detected after 17 iterations. The largest free phase residuals
were −.06536 J/m on rows 3653 and 3971, column 9 spanning −3 to
−2.667 ℓ, with mixed residuals 3.02e−13. Both lie far outside the
Newton criteria. In this column the scaled compliance ranged from
1.93e−12 to 1.10e−8 m across the 9.31e−10 m pivot switch. This
localizes a search difficulty without attributing it solely to that
switch. The nominal archive had already recorded exhaustion on the same
proposal. Reloading each rejected state recovers the failed row and
unchanged split parent. Both ordinary 62.5 ns intervals then pass,
with phase ratios .1902/.1908 and .1937/.2179. The retries resolve
the search failures. Neither interval is physically censored.

The decision script's first import of a generically named helper
resolved to an earlier stage module on the shared Python path. The
certificate reader now has a stage-specific module name. The original
operators and user environment need no changes. The tests reject a
missing signed control, missing split or high-order flat, nonfinite
measurement, equality at the strict threshold, a wrong mirror name,
truncated stages and a failed mirror field.

## Combined checks

Archived native hashes were verified before use and again at reduction.
The projected quadrant input SHA-256 is
`97c18f4ebbc0ae364fd7ba9fa827df837519e48855d2e3cc6bd2b0894fa78396`.
The original checksum manifest SHA-256 is
`d75bbe55294a4b90a9489c6d78dc2d14087fe5a87d548d227a8806540f11a623`.
The new tag is `19B.2-exact-lift-v1`. The native table records each
manifest hash plus the initial, prepared, accepted, bracket and failed
chains. The original 3_p_0 archive reaches 40 µs on step 369. The
supplied postprocessing values and 33.375 µs rejection agree. The
archive was observed without a fresh primary solve.

* Across 29 histories including four reflected flats, target indices
  and interpolation fractions match exactly. At 40, 44 µs and 70 µm,
  the largest independent area-mass and centroid differences were
  4.52e−12 mm² and 2.98e−13 mm, respectively, versus 1e−5 mm requested.
  Over all observations the two integration orders changed y by at most
  4.37e−13 mm and normal offset by 1.11e−13 mm. Both sums closed to
  3.82e−13 mm. The fixed-foot variance identity error was below
  5.21e−14 mm. The largest occupied-cell bound was 129.65 mm against
  ±187.5 mm. Every reflected point remains available. Even at a limit
  the bound $|2Y-y|\le(3+2\cdot .106667)\ell$ leaves over 49 mm to a wall.
* The pointwise drive split closes to 6.53e−16 in units of $K_f$.
  Opposite-warp mirror terms reverse within 4.36e−13 and lower/upper
  drive swaps within 1.70e−12. The probes through .75 ℓ cover positive,
  moving phase on both sides at all sampled stages. The separately
  sampled outer offsets show active bounds. Instantaneous shear Z and
  A from tensor shape derivatives agree with native quadrature within
  8.68e−19 and 1.27e−19. The 348 sampled full weak rows (12 stage vectors
  per history) differ from direct recovery by at most 7.67e−6 of a row
  tolerance. The largest reconstructed violation ratio is .96361.
* The transverse 8-to-16 change in native station means is below
  4.36e−13 mm. Reintegrated signed inventory agrees within 8.66e−18 m.
  Clipping a band by the native-label indicator alone can change D's
  physical y by .1711 mm in the Cartesian window and .0296 mm for
  complete sections. With resolved strike integration, D agrees within
  2.94e−13 mm. Across the clipped comparisons the 6-to-9 change stays
  below 2.65e−13 mm and the cubic versus full f interpolation change
  below .000771 mm. These observer checks do not replace evolution.
* Thirteen mirror comparisons pass including the two self-reflected
  split flat controls. Maximum phase, birth-time, age, rate, pressure
  and resistance differences were 1.41e−10, 1.57e−14 s, 1.72e−9 s,
  5.23e−9 m/s, .00351 Pa and .0423 Pa. For the 118 newly localized
  release events (264 tied rows), the maximum bracket fraction was
  1.01e−6 or less, maximum normalized low reaction 1.919e−9 and
  largest high-side positive roundoff 3.08e−15 or less. All released
  labels have positive capacity, correct birth and positive age.

The original physical checks ran on all 12,848 new stages. Quantities
below are maxima rounded up. Row and projection normalizations are
the ones in the 19B plan.

| Gate | Observed | Limit |
|---|---:|---:|
| Momentum / divergence | 1.46e−18 / 1.85e−21 | 1e−13 |
| Mean pressure (Pa) | 8.41e−9 | 1e−5 |
| Complementary row ratio | .95517 | 1 |
| Projection | 3.06e−13 | 5e−10 |
| Inventory (m) | 3.63e−19 | 1e−15 |
| Local absolute increment / travel error | 4.18e−19 / 3.31e−24 m | 1e−15 in respective units |
| Signed resistance (Pa) | 3.93e−7 | 1e−4 |
| Age (s) | 5.42e−20 | 1e−13 |
| Weakening bound / half travel over Dc | .16217 / .27927 | 1 / .43 |
| Reaction work (J/m) | 3.54e−12 | 1e−9 |
| Polarized identity (J/m) | 1.31e−11 | 1e−9 |

The minimum normalized exterior reaction was .015246. One connected
positive-cell component, no exterior activity, irreversible Bernstein
coefficients and unchanged established birth times throughout. The
largest obsolete work gap was 5.06e−7 J/m. Alternate homogeneous
virtual work agreed within 3.01e−13 J/m. Interpolation remainder
additivity closed within 9.63e−14 J/m.

## Resources

One long solver at a time, single-thread BLAS and no MPI. The short
pilots and postprocessing overlapped, with at most four single-thread
local workers. Despite the visible affinity mask, simultaneous pilot
CPU/elapsed times indicated approximately one effective CPU. No
cluster use. The 16 new paths to 44 µs took 6,424 accepted steps,
two retries, 1,193 entry probes, 15,238 stage calls, 67,582 Newton
iterations and 66,251 direct corrections, including 59,892 inversion
corrections. No Krylov iteration. Durations span 4.61e−11 to 1.25e−7 s.
The solver invocations cost 7,629.34 CPU s and 8,318.38 summed elapsed
s. Measured single-case verification adds 319.23 CPU s, excluding
cross-case and archived analysis. Peak recorded solver memory was
537.04 MiB. Compressed native files occupy about 2.71 GB. The cost
table sums the last cumulative record of each restart invocation.

| Representative case | Steps | Retries | Corrections | CPU s |
|---|---:|---:|---:|---:|
| 3 split flat | 401 | 0 | 4,033 | 347.0 |
| 3 positive, β +1 | 400 | 0 | 3,767 | 295.8 |
| 3 positive, 10 × 6 | 401 | 1 | 3,865 | 391.0 |
| 4 flat, β +1 | 403 | 0 | 4,790 | 724.4 |
| 4 positive, β +1 | 403 | 0 | 4,590 | 703.7 |
| 4 positive, β −1 | 403 | 0 | 4,644 | 713.0 |

These finite experiments qualify a discrete stationary research
calculation. Production integration, continuum convergence, guide
selection and transport of pre-existing histories remain outside it.
