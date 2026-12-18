# Stage 18F · Birth age changes near-front growth

A decade down from 1 s gives **more** absolute travel and phase
gain at the same near-axis slip. A decade up gives **less**.
The differences are already present at 60 µm and grow through
70 µm. All 21 numerical pilot entries agree to the printed precision.

## 6 × 4, nominal grid 3

Travel is accumulated from formation. Phase gain is integrated
relative to the relaxed seed. Time is elapsed since the end of
the ramp. The last three rows subtract the 60 µm values.

| Core slip (µm) | Birth (s) | Hold (µs) | Point (µm) | Mean (µm) | Gain (mm²) |
|---|---:|---:|---:|---:|---:|
|60|.1|26.7683|2.33279|2.56105|60.680|
|60|1|26.9241|2.12436|2.35352|56.002|
|60|10|27.0810|1.92434|2.15295|51.445|
|65|.1|28.8822|3.31352|3.55776|83.525|
|65|1|29.0541|3.05949|3.30514|77.990|
|65|10|29.2281|2.80672|3.05308|72.392|
|70|.1|30.7303|4.40110|4.65765|108.333|
|70|1|30.9147|4.10124|4.36070|101.941|
|70|10|31.1022|3.80082|4.06314|95.456|
|60→70|.1|3.9621|2.06831|2.09660|47.653|
|60→70|1|3.9906|1.97688|2.00719|45.939|
|60→70|10|4.0211|1.87648|1.91019|44.012|

At 70 µm the .1 s contrasts are +.29986 µm (+7.31%),
+.29695 µm (+6.81%) and +6.392 mm² (+6.27%). The 10 s contrasts
are −.30043 µm (−7.33%), −.29757 µm (−6.82%) and −6.485 mm²
(−6.36%). Increment effects alone are +4.62%, +4.45%, +3.73%
and −5.08%, −4.83%, −4.20%. The timing shifts at 70 µm are
−.1844 and +.1874 µs.

## Numerical qualification

Use grids 3, 4, 4s, 5 and both halved schedules on 3 and 4. The
788 common knots include endpoints. Percent ranges are over the
whole interval and all six variants. The maximum paired range
compares variants **at the same slip**. Travel units are µm and
phase integral units mm².

| Birth (s) | Quantity | Worst own spread | Paired effect | Max paired range | Increment contrast range |
|---|---|---:|---:|---:|---:|
|.1|Point|2.204%|+7.16 to +9.86%|.01991|+.09143 to +.09965|
|.1|Mean|2.277%|+6.68 to +8.91%|.01868|+.08941 to +.09791|
|.1|Gain|2.191%|+6.15 to +8.45%|.430|+1.714 to +1.928|
|1|Point|1.728%|—|—|—|
|1|Mean|1.797%|—|—|—|
|1|Gain|1.727%|—|—|—|
|10|Point|1.854%|−9.47 to −7.12%|.02448|−.11219 to −.10036|
|10|Mean|1.675%|−8.61 to −6.65%|.02381|−.10902 to −.09697|
|10|Gain|1.648%|−8.23 to −6.20%|.552|−2.194 to −1.926|

All six paired signs clear the twice-range test throughout, also
for increments. The .1 s **absolute amplitudes fail** the 2%
screen near 60 µm, with worst point spread at 60.773 µm and
mean and gain at 60. At 65 and 70 the largest spreads across
the three quantities and ages are 1.913% and 1.286%. The largest
increment spread is .986%. Point age at 70 varies by 4.67%,
3.77% and 2.81% respectively. An accurate travel difference does
not imply 2% accuracy in the clock.

Largest absolute changes at 70 µm over ages and applicable pairs,
using the second measurement as denominator for single changes

| Variation | Own amplitude (%) | Paired point (µm) | Paired mean (µm) | Paired gain (mm²) |
|---|---:|---:|---:|---:|
|Adjacent grids|1.098|.02186|.02214|.486|
|4 to 4s|.435|.01825|.01884|.411|
|Halving from preparation|.00107|.000063|.000056|.00121|
|Registration at .01 ℓ|.0620|.000098|.000098|.00177|
|Shortened solve on 3|.00160|.000029|.000030|.00057|

Halving checks integration along the whole computed history.
Shortening checks only the last interpolation. At fixed +24 µs
nominal point travel is 1.4113, 1.2401 and 1.0805 µm and at +32
it is 5.3004, 4.8267 and 4.3638 µm. The respective worst spreads
are 14.66% and 11.99%. These comparisons mix amplitude and timing.

## Why the effect is localized

At 70 µm the surviving initial contribution as a fraction of
observed age spans .006–1.95% at 1.5 ℓ and 99.82–100% at 2.25 ℓ
across the six discretizations and three ages. At 1.75 ℓ it spans
7.56–8.01%, 55.5–56.8% and 95.0–95.4% by increasing birth age.
Even the wake retains 74–77% on the oldest path at 60 µm.

Grid 3, 70 µm. Each triple gives .1, 1 and 10 s in order.
Friction excludes radiation. The last columns give low and high
shifts relative to the unit control in kPa.

| Site (ℓ) | Age (µs) | Signed speed (m/s) | Friction (MPa) | Direct replay (kPa) | Coupled (kPa) |
|---|---|---|---|---|---|
|1.50|.631 / .641 / .664|1.668 / 1.643 / 1.617|4.3413 / 4.3417 / 4.3436|−.107 / +1.060|−.368 / +1.904|
|1.75|.885 / 1.917 / 18.387|1.318 / 1.301 / 1.271|4.3536 / 4.4205 / 4.6248|−62.76 / +164.18|−66.89 / +204.36|
|2.25|1250 / 16838 / 227075|.657 / .626 / .594|4.9737 / 5.2132 / 5.4525|−215.40 / +215.51|−239.49 / +239.27|

At 2.25 ℓ the coupled shifts exceed the fixed-path bound because
the entire trajectory changes. On grid 3 both neighbors at
2.19724 and 2.25426 ℓ formed at 10.248, 10.455 and 10.630 µs
total time respectively. Their unit-path ages are .00817 and
.01754 s. Interpolating age and then applying friction would change
the resistance. The replay holds both local velocities and travels
fixed and preserves the prepared seed.

## Whole specimen over 60–70 µm

All entries are J/m out of plane, with zero wall work. Bulk and
spring are stored changes. Dissipations are positive. Rounded
columns omit digits used for the work defect.

| Birth (s) | Bulk | Spring | AT1 | Friction | Radiation | Defect |
|---|---:|---:|---:|---:|---:|---:|
|.1|−158.634|50.188|82.518|9.036|16.893|−1.80e−5|
|1|−157.235|49.781|81.811|9.020|16.623|−1.83e−5|
|10|−155.637|49.309|81.003|9.003|16.322|−1.75e−5|

## Positions, local width and direction

On 6 × 4 grid 3 at 70 µm, the .002 strike lengths are
2.88215, 2.85777 and 2.83459 ℓ, and the .020 lengths are
2.45342, 2.42970 and 2.40563 ℓ. Normal lengths are 2.13508,
2.13673 and 2.13841 ℓ at .002 and 1.78219, 1.78393 and
1.78575 ℓ at .020. Both strike shifts at 70 have resolved
signs over all six variants. Changes in the strike **increments**
fail that sign test. On the 60–70 interval every box and age
passes the directional test at both levels. Minimum $D$ is
.1660 ℓ and the largest spread .03224 ℓ, giving a .10 ℓ gate.

Across all boxes the worst single-age axis enclosure is .03766 ℓ.
The paired native enclosures give at most .03784 ℓ for .020
strike and .00293 ℓ for either normal length. At .002 along
strike the native enclosure alone reaches .05418 ℓ. On subintervals
of .01 µm the largest observed absolute shift is .045046 ℓ,
at 61.17 µm on grid 3, 6 × 4, 10 s. The tightened upper bound
over all boxes is .04532 ℓ. Thus each **matched perturbation
versus 1 s** stays below .05 ℓ on the axes.

The local normal half-width at 2.25 ℓ behaves differently. On
6 × 4 at 60 µm both traces exceed .020 for .1 s, while the other
two ages have not reached this level there. The .1 s width spans
.09246–.14724 ℓ across the six variants. Its spread exceeds .05 ℓ
and the paired sign fails the twice-range test. At 65 µm the
two traces give resolved shifts of +.0533 to +.0568 ℓ and
−.0702 to −.0635 ℓ. At 70 both are below .046 ℓ in magnitude.
An axial location screen cannot establish uniform insensitivity
of a contour close to first passage.

Grid 4 puts the 2.25 ℓ marker between two different releases.
The neighbors at 2.24504 and 2.25496 ℓ formed at 10.010 and
16.250 µs on .1 s, 10.197 and 16.811 on 1 s, and 10.384 and
17.392 on 10 s. At 70 µm the unit-path neighbors carry
.01605 and .01819 s, with signed rates .633 and .621 m/s.
All contributing neighbors in the 60 and 70 µm tables are live.
Using the eight-node cell interpolant instead of the linear strip
observer changes the 6 × 4 mean by at most .192%, .149% and
.121% at 60, 65 and 70 µm respectively.

## What the walls change

All five boxes resolve the paired signs and exceed the 2% effect
size throughout 60–70 µm. Across boxes and numerical variants the
amplitude effects range from +5.99 to +9.86% and −9.47 to −6.08%.
Increment effects range from +3.59 to +5.12% and −5.68 to −3.97%.
The grid 3 versus 4 own point spread for 10 s **fails** at
9 × 8 (2.00218%, 61.935 µm) and 12 × 8 (2.07008%, 61.624 µm).
8 × 4 is marginal at 1.99978%. The four other boxes have only
two grids and no separate time or alignment repeat.

Each cell below gives grid 3 / grid 4 for the larger box's paired
effect minus the smaller box's, at 70 µm. The final column uses
the change in the point percentage, in percentage points.

| Wall move | Birth (s) | Point (nm) | Mean (nm) | Gain (mm²) | Point (pp) |
|---|---:|---:|---:|---:|---:|
|W 6→8, H 4|.1|13.67 / 13.84|13.34 / 14.09|.237 / .272|−.129 / −.135|
|W 6→8, H 4|10|−13.48 / −13.23|−13.97 / −13.12|−.263 / −.234|.134 / .156|
|H 4→6, W 6|.1|−10.20 / −9.56|−10.10 / −9.51|−.195 / −.184|−.049 / −.026|
|H 4→6, W 6|10|10.38 / 10.16|10.33 / 10.17|.217 / .206|.053 / .038|
|W 9→12, H 8|.1|6.14 / 6.27|6.02 / 6.54|.107 / .128|−.067 / −.069|
|W 9→12, H 8|10|−6.08 / −6.08|−6.02 / −6.07|−.105 / −.108|.068 / .075|

All 18 physical interaction signs pass the repeated-grid test
throughout the interval. Increasing W increases the magnitude
of the physical contrast. Increasing H reduces it in the tested
small box. Normalization also changes the denominator. The
conservative envelope of all normalized interactions lies within
±.267 percentage points. This leaves a substantial age effect
even where the absolute specimen response is wall sensitive.
No claim of exterior convergence follows.

**Recommended decision.** Keep birth age an open physical input
and test competing initial-state laws against independently
measured incremental near-front slip at matched core slip in a
known specimen, with the wake as a control. Use the strip gain
as a second observation if available. These synthetic curves
cannot identify an age. The evidence is limited to prescribed
stationary planes, the tested walls, load and slip interval.
