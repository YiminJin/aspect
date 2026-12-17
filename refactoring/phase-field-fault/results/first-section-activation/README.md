# Stage 18A · Leaving exactly zero mobility

**Split the step at the first loss of intact admissibility.** The unsplit
Stage 16 update has no admissible endpoint on the specified crossing. After
the split, the centered DGQ2 section continues from zero with the original
two equilibrium solves, without injected damage, compliance or travel.

| Question | Verdict and scope |
|---|---|
| Intact admissibility | Analytical and discrete. The directional test reaches zero at 30 ms, 85 MPa. A touch can remain intact. Continued loading makes the intact state inadmissible. |
| Post-event continuation | Verified in this uniform-stress restriction of local L, irreversible AT1, signed A and endpoint M. A right-hand birth age of 1 s and the centered branch are choices. |
| Resolution | The scaled calculation resolves a mathematical positive branch immediately. Even 10 ms later the predicted slip at N = 70 MPa is only 5.80 × 10⁻³¹ m. Use a separate observable such as the 10 nm marker to assess resolved motion. |
| Fixed finite seed | Ready for a bounded Stage 18B experiment. No finite-tip rule, along-strike coupling, choice between A and B, physical birth clock or production growth support follows from this test. |

![Intact row, post-event slip, scaled profile and step refinement](data/activation.png)

*The unsplit ramp crosses the intact row between midpoint and endpoint (A).
Regular DGQ2 endpoints on the finest time grids are shown in B. The dots mark
the continuous 10 nm crossings against trial shear S. The zero-slip branch is
absent on this log scale. C samples a coarse numerical profile at u = 5 × 10⁻²⁷
with the analytic one-sided shape. D compares slip at 40 ms on 128 cells.
The dashed guide has slope two. Units of S are MPa and U is in metres here.*

## What failed before the split

At the midpoint 80 MPa, the normalized intact row is +0.11418685.
The prescribed path gives zero midpoint rate, so the endpoint must retain zero
slip. At 90 MPa the intact row is −0.12110727 (−18.923 J/m² per movable
coefficient on 64 cells). Any nonzero admissible profile has positive
integrated H and hence zero effective cohesive traction at that slip.
Contracting the resulting surface rows with the profile gives a strictly
positive number, violating complementarity. The integrated phase itself
provides the strict inequality even when gradient energy vanishes.

The proof and weak form are in the equation record. A separate 16-point
physical assembly gave +263.744 and +9771.75 J/m² on smooth and discontinuous
directions at zero effective traction. All nine unsplit tests failed the
sign condition, including ε = 10⁻¹¹ MPa in the asymmetric shrinking interval.
There the endpoint row is −3.68 × 10⁻¹¹ J/m². An ordinary absolute nonlinear
row tolerance could hide the contradiction. The event uses the sign of the
unreplaced row, with the intact stress difference factored.

## Which history is accepted

The scalar loading device starts at S = T = 70 MPa. The first zero is bracketed
on the proposed linear segment by the minimum movable row divided by its
test mass and Kf. The selected root is representable exactly in these tests.
The elastic interval contributes **804.498269896 J/m²**. Equality commits
zero slip, travel, resistance, shear A and phase with no clock. A 1 s hold
at equality and return to 70 MPa leaves the section unformed and returns
all incremental work.

* Crossing fractions ⅓, ½, ¾ and a step boundary gave the same first endpoint
  at S = 85.0625 MPa, with one clock start and one phase update. Waiting .25 s
  or 100 s at S = 80 MPa changed only the physical schedule. The two pressures
  were tested separately.
* Each rejected trial reached S = 85.125 MPa privately. Retrying to 85.0625
  from the unchanged root matched the clean history exactly. Saving and
  restoring at equality and again at the first formed endpoint gave the
  same next endpoint, including both coefficient arrays and counters.
  The second update did not restart the clock. Checkpoints use the independent
  state of this verification driver. Native stresses and A follow algebraically.
* Solving only **one** active step from 85 to 90 MPa located onset exactly
  but yielded 2.70 × 10⁻¹³ µm instead of .0577664 µm at N = 6 MPa.
  At 70 MPa compression it gave 2.25 × 10⁻³¹ m instead of 5.80 × 10⁻³¹ m.
  A successful split alone gives no integration accuracy.

## Independent reference and clocks

The continuous calculation evolves peak phase D and age in S, using
\(dD/dS=V/[500\,dU(D)/dD]\) from the Stage 10B continuum first integral.
It inverts in radiation stress, integrates work independently and finds the
10 nm crossing by continuous interpolation. It uses no DG rows, midpoint
age formula or traction fit. Changing the Gauss order 16 → 48, DOP853
relative tolerance 2 × 10⁻⁹ → 2 × 10⁻¹² and ceiling .25 → .0625 MPa changed
slip by at most 3.41 × 10⁻¹² relative, speed by 2.41 × 10⁻¹² and marker shear
by 2.0 × 10⁻¹³ MPa. These are observed sensitivities. Component absolute
tolerances scale down to resolve the early radiation integral.

At S = 90 MPa, 40 ms after the start, the speed is instantaneous at the endpoint.

| N (MPa) | Method | U (m) | V (m/s) | Age (s) | T (MPa) |
|---:|---|---:|---:|---:|---:|
| 6 | Continuous | 5.77663955e−8 | 2.89017693e−4 | .953319182 | 89.91652756 |
| 6 | DGQ2, 15.625 µs | 5.77494830e−8 | 2.89050233e−4 | .953335308 | 89.91655200 |
| 70 | Continuous | 5.79629464e−31 | 3.04880871e−28 | 1.010000000 | 90 to roundoff |
| 70 | DGQ2, 62.5 µs | 5.79603932e−31 | 3.04880871e−28 | 1.010000000 | 90 to roundoff |

For N = 70 MPa, integrating \(2e^{-.75/a}(1+t)^{-b/a}\sinh(500t/(70a))\)
in µm/s over the .01 s since formation gave 5.79629464255 × 10⁻³¹ m.
The quadrature error estimate is 6.44 × 10⁻⁴⁵ m. Slip and endpoint speed
agree with the continuous solve within 2 × 10⁻¹⁴ relative. In this estimate
the slip feedback, radiation and age depletion are negligible. The supplied
independent pilot reproduced both continuous rows to its printed precision.
The 6 MPa case is a positive numerical control without calibration.

At N = 70 MPa, the predicted device drop is about 8.4 × 10⁻²⁵ MPa and
\(1-\rho\) about 5.4 × 10⁻²⁷. Even extended precision cannot resolve that
loss by subtracting tractions near 85 MPa. The scaled p remains order one.
Net slip this small is a formal continuum diagnostic, far below atomic
lengths. It cannot establish detectable motion, the validity of friction at
these speeds, or the time when an actual fault becomes observable.

### First 10 nm, measured from the loaded starting state

| N (MPa) | Continuous time (ms) | Trial S (MPa) | Actual T (MPa) | Finest DGQ2 T (MPa) | Lateness (ns) |
|---:|---:|---:|---:|---:|---:|
| 6 | 39.68296654 | 89.84148327 | **89.82703327** | 89.82706308 | 59.62 |
| 70 | 138.38375403 | 139.19187702 | **139.17742702** | 139.17746917 | 84.31 |

Here S − T = .01445 MPa. Each marker search re-solved shortened steps from
the same parent without modifying the regular trajectory. The errors below
use matched **physical clocks** on 128 cells. Each column halves Δt.

| N (MPa) | End S (MPa) | Quantity | Initial Δt (µs) | Δt | Δt/2 | Δt/4 | Δt/8 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 6 | 90 | relative slip error | 125 | −.01861 | −.004677 | −.001171 | −.0002928 |
| 6 | 90 | relative speed error | 125 | .007185 | .001801 | .0004504 | .0001126 |
| 6 | 90 | age error (µs) | 125 | 1026 | 257.6 | 64.48 | 16.13 |
| 70 | 90 | relative slip error | 500 | −.002814 | −.0007045 | −.0001762 | −.00004405 |
| 70 | 139.25 | relative slip error | 500 | −.002822 | −.0007064 | −.0001767 | −.00004417 |
| 70 | 139.25 | relative speed error | 500 | −1.39e−5 | −3.49e−6 | −8.73e−7 | −2.19e−7 |
| 70 | 139.25 | age error (µs) | 500 | 32.94 | 8.247 | 2.063 | .516 |

The additional 39 ms and 130 ms samples also approach second order in slip.
At 138.5 ms the fine FE state has 10.624603 nm slip and 5.542210 µm/s
speed. The largest relative discrepancies against the actual Stage 10B
midpoint calculation on the same 70 MPa grids with 128 cells were
4.02 × 10⁻¹⁰ in U and 8.04 × 10⁻¹⁰ in V. Both calculations use the same
exact age update for a constant trial rate. The fit for p agrees with the
continuous reference within 4.83 × 10⁻¹³ at the sampled states.

## DGQ2 verification and spatial uncertainty

The numerical branch is even about the center. Reflection folds the solve
only. The outer traces are fixed, both center traces are tested, and every
interior coefficient can enter the active set. Each trial alternates a
bracketed aged rate solve at fixed p with a sparse bordered Newton solve
for normalized phase and p at fixed slip. The final friction test uses
the updated p. The endpoint solves again with the actual midpoint obstacle.
Only Newton iterates are projected. The lower bound in a positive solve
is the previous physical coefficient divided by the new u. The cosine
predictor has no role in the committed intact state.

With the coarsest time grid fixed and 32, 64, 128 and 256 total cells,
the 6 MPa slip at 40 ms was 56.68913, 56.69042, 56.69134 and 56.69134 nm.
The 128 to 256 difference was 1.14 × 10⁻⁶ nm. The equivalent difference
at 70 MPa and 138.5 ms was 3.93 × 10⁻⁹ nm. The temporal error dominates
on these grids. The more sensitive independent spatial tests use fixed U.

| Total cells | p error at 0⁺ | Max sampled y error at 0⁺ | Half support / ℓ at 0⁺ | p error at 57.7664 nm |
|---:|---:|---:|---:|---:|
| 32 | −1.79e−4 | 2.13e−3 | 1.75 | −1.81e−4 |
| 64 | −7.48e−5 | 7.06e−4 | 1.875 | −7.46e−5 |
| 128 | −1.00e−7 | 3.63e−6 | 1.8125 | −1.01e−7 |
| 512 | −1.57e−9 | 8.88e−7 | 1.8125 | −2.39e−9 |
| 2048 | −9.72e−10 | 9.20e−7 | 1.8125 | −1.58e−9 |

The limit has p = 1.10265779084, peak y = .735105194 and half support
1.81379936 ℓ. The 70 MPa tiny-slip test gives the same scaled profile to
roundoff. Support counts the outer faces of cells with positive coefficients.
Its edge can stay on a mesh face over several refinements. At 2048 cells
the edge moved to 1.81640625 ℓ by 10 nm. No final width was supplied.
A separate nonzero lower bound outside the free profile was retained exactly
at 2 × 10⁻⁸ with positive reaction. Removing it returned zero there.

**Fine-grid limitation.** A separate limit test to 8192 cells found a
5.76 × 10⁻⁸ shape error but a growing +5.24 × 10⁻⁹ p error. To isolate
the discrepancy, test the limit equation with y. With B the dimensionless
SIPG gradient energy, \(p=(3\int y^2-B)/\int y\). Integrating B from
linear derivatives, jumps and both traces on the same solution gave a
p error of −1.99 × 10⁻¹¹. The inherited double-precision matrix contraction
differs from this energy by −7.02 × 10⁻⁹. This accounts for the p shift to
2.31 × 10⁻¹³. The 1536 and 3072 grids have much less cancellation error.
The original matrix and its results are retained. The 2048 comparison
does not justify arbitrary further convergence in p.

* The scaled tangent includes the normalization and p column. At a centered
  difference step 10⁻⁴ the largest action error was 7.03 × 10⁻¹².
  Freezing p gave at least .0383. Omitting faces gave 178.6 J/m² error
  at u = .000493 on the discontinuous test. Holding age fixed in the
  rate derivative gave 6.51% error at 290 µm/s. The aged action agreed
  within 3.59 × 10⁻⁹ relative at a 10⁻⁴ relative perturbation.
* Through 2048 cells the independent SI row assembly differed from the
  rescaled solved rows by at most 3.25 × 10⁻¹² J/m². Changing 8 to 16
  quadrature points shifted p by at most 2.65 × 10⁻¹⁴. At 10 and 57.7664 nm
  the ordinary Stage 9B solve on the same lower obstacles agreed within
  2.09 × 10⁻¹⁵ in coefficients and 2.24 × 10⁻¹⁰ MPa in effective traction
  after conversion from the original dimensionless calibration.
* At tiny slip, direct subtraction of the SI volume terms loses the sign.
  Across regular steps the minimum native lower reaction was −1.38 × 10⁻¹³
  J/m² to rounding. The minimum **scaled** lower reaction was +.5135.
  Treat the former as a cancellation diagnostic. On this branch positivity
  is resolved by the independently tested scaled rows.

## Inventories and work

For example, on the last 6 MPa step the midpoint speed is 279.8725 µm/s.
The endpoint speed is 289.0502 µm/s. Both increments below use the former.

| Stage | g (m) | C (m/Pa) | I/G (m/Pa) | g − C f (m) |
|---|---:|---:|---:|---:|
| Midpoint | 5.43011e−9 | 6.53947e−16 | 6.54023e−16 | 2.18650e−9 |
| Endpoint | 7.74600e−9 | 6.79692e−16 | 6.79773e−16 | 4.37301e−9 |

Replacing C by I/G in the last endpoint inventory gives a 4.05 × 10⁻¹³ m
defect. The correct formula gives 2.76 × 10⁻²² m. At least 144 intact
Gauss points remained on every regular positive stage. Their shear vanishes
exactly while the common f enters their phase drive. Signed slip equalled
station travel throughout. The integrated two-substep local variation also
agreed within 2 × 10⁻¹⁰ relative. The minimum \(1+{\cal C}R'_m/h\)
was 1.0000459 and the largest \(Nb I/(GD_c)\) was .000137. These are
fixed-profile checks only.

| Regular-stage check | Worst magnitude | Test limit |
|---|---:|---:|
| Scaled free or wrong-sign row per mass | 1.90e−12 | 2e−10 |
| Normalization | 1.9997e−14 | 2e−14 |
| Physical free or wrong-sign row (J/m²) | 2.53e−13 | 1e−10 |
| Mass-scaled phase projection | 1.32e−15 | 5e−10 |
| Integrated compatibility (m) | 1.02e−21 | 1e−15 |
| Relative to the increment | 1.25e−12 | 2e−10 |
| Signed resistance balance (MPa) | 2.41e−12 | 1e−10 |
| Product identity (J/m²) | 1.93e−14 | 1e−9 |

All energies below are J/m² from the loaded start. Device is the change
in device storage. Slip work is evaluated before cancellation of large
elastic terms. Defect is slip work less both storages, friction and damping.

| N, final S (MPa) | Wall | Device | Slip work | Spring | Surface | Friction | Radiation | Defect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6, 90 | 1107.26118 | 1102.07139 | 5.18979 | 2.45303 | 2.45435 | .282375 | 3.740e−5 | −2.46e−10 |
| 70, 90 | 1107.26644 | 1107.26644 | 5.163e−23 | 2.463e−23 | 2.463e−23 | 2.367e−24 | 3.752e−52 | −1.71e−38 |
| 70, 139.25 | 5014.02527 | 5012.55607 | 1.46920 | .451501 | .451546 | .566150 | 1.236e−7 | −2.42e−13 |

At 6 MPa the integration defect shrank from −1.38 × 10⁻⁸ to −2.46 × 10⁻¹⁰
J/m² under three halvings. At 70 MPa and 139.25 MPa it fell in magnitude
from 1.51 × 10⁻¹¹ to 2.42 × 10⁻¹³. The full wall ledger after subtracting
the measured defect closed within 3.00 × 10⁻¹² J/m² at all reported
states. The early macroscopic subtraction cannot validate the tiny slip work.

## Reproduction and review

Reviewed and actual base `dc0a0d74beff0e69ea0ad7d086d997c2d9620494` on
`experiment/nodal-cohesive-friction`, YiminJin/aspect. Tracked baseline clean,
170 pre-existing untracked paths including the assignment and optional pilot.
All calculations are private and stationary. There was no ASPECT execution,
change to production equations or defaults, or mechanical-state transport.

~~~bash
p=refactoring/phase-field-fault/results/first-section-activation
bash "$p/verify.sh"
~~~

The command runs all checks and regenerates the figure in a new build directory.
It then compares the 14 CSV files and PNG byte for byte against the archive.
The saved and reloaded native arrays stay in the fresh build directory.
The repeat passed in 30.56 s elapsed, 29.98 s user, 132920 KiB peak RSS
on one local worker with one numerical thread, Python 3.14.7, NumPy 2.5.3,
SciPy 1.18.1 and Matplotlib 3.11.2. Byte identity is environment dependent.
The regular grids used 5346 steps, 11247 obstacle solves, 3840 sparse
corrections and no rejected steps. The 105 shortened marker trials and
deliberate discards are separate. No scaled solver failure occurred.

Optional independent comparison run separately, supplied by the author.

~~~bash
python3 refactoring/phase-field-fault/stage18a_scaled_entry.py
~~~

Read the equations first, then `pre_event`, `trial` and `inventory` for
publication, `Obstacle.system` and `solve` for the phase rows, and `integrate`
for the independent reference. The archived stage and comparison tables
use MPa, µm, seconds and J/m² unless marked otherwise. The cap is a trial
stress increment in MPa. Physical times include the pre-event interval.
The 10B origin is shifted by 70/500 s when comparing times. The stage
inventory columns use metres and m/Pa.

~~~text
refactoring/phase-field-fault/results/first-section-activation/EQUATIONS.md
refactoring/phase-field-fault/results/first-section-activation/ramp.py
refactoring/phase-field-fault/results/first-section-activation/obstacle.py
refactoring/phase-field-fault/results/first-section-activation/continuous.py
refactoring/phase-field-fault/results/first-section-activation/data/stages.csv
refactoring/phase-field-fault/results/first-section-activation/data/comparison.csv
refactoring/phase-field-fault/results/first-section-activation/data/resolution.csv
~~~

**Next experiment.** Use a fixed straight path with a relaxed finite seed
and a genuinely intact ligament. First require arrest under independently
subcritical loading without age or mobility leakage into the ligament.
Then drive an independently supercritical control and resolve the first
violating variation including the neighbouring gradients and face terms.
Compare its location and time, work and post-entry slip with independent
refinements. The scalar 85 MPa trigger derived here is specific to uniform
intact rock without neighbouring drive. Mechanical-state transport stays deferred.
