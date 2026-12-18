# The second slip measurement separates the two controlled inputs

**Yes, within the observed numerical ranges and subject to measurement
precision.** At matched near-front growth a persistent reduction in
friction leaves more slip in the wake than a younger initial age.
A persistent increase leaves less than an older initial age.
The effect is below 2% but survives the prespecified refinement,
sampling and matching checks. It does not identify the physical cause
of any laboratory observation.

## Match first, withhold the wake

Use positive-strike **increments** from 60 to 70 µm signed core
slip on the hold. M is mean travel over 2–2.5 ℓ. W is travel at
1.50 ℓ. I changes birth age on new labels. P changes their persistent
reference coefficient. Prepared labels always start at 1 s with
coefficient .75. Minus and plus refer to the .1 and 10 s targets.

Nominal 6 × 4 grid 3, all entries in nm except z. The last column
was opened after the offsets were frozen.

| Case | Birth age (s) | z | M | W |
|---|---:|---:|---:|---:|
|Shared control|1|0|2007.188|5644.217|
|I−|.1|0|2096.604|5695.674|
|P at equal initial resistance|1|−1|2125.845|5781.658|
|P− matched|1|−.7535620764495026|2095.958|5747.446|
|I+|10|0|1910.187|5595.924|
|P at equal initial resistance|1|+1|1894.707|5510.188|
|P+ matched|1|+.8623726292831555|1909.925|5528.444|

Both targets were strictly bracketed. The first interpolations gave
−.646 and −.262 nm residuals (−.0322% and −.0131% of the control).
Both passed the 2.007 nm limit. No further fit was made.
All 15 pilot comparisons agree to their quoted precision.

## Transfer across numerical variants

$E=M_P-M_I$, $D=W_P-W_I$, $C=D-sE$ in nm. Corrected values
diagnose leakage from the imperfect match. They are never used to
change an offset. A suffix h halves the full schedule.

| Grid | E− | D− | C− | E+ | D+ | C+ |
|---|---:|---:|---:|---:|---:|---:|
|3|−.646|51.77|52.52|−.262|−67.48|−67.17|
|4|2.547|61.11|58.31|−3.351|−81.37|−77.74|
|4s|−5.528|45.84|51.63|3.662|−61.40|−65.26|
|3h|−.620|51.78|52.50|−.286|−67.49|−67.15|
|5|−6.310|43.85|50.51|4.246|−59.03|−63.57|
|4h|2.578|61.15|58.31|−3.385|−81.39|−77.72|

**The .1% match itself does not transfer** to 4, 4s, 5 or 4h for
either sign. E spans 8.888 nm and 7.631 nm respectively. Nevertheless
the primary raw signal is at least 6.58 and 13.0 times the largest
respective leakage estimate (6.66 and 4.54 nm).

| Test | Minimum magnitude (nm) | Twice observed range (nm) | Sign |
|---|---:|---:|---|
|D−|43.85|34.59|positive|
|C−|50.51|15.61|positive|
|D+|59.03|44.72|negative|
|C+|63.57|28.35|negative|

Relative to the matched grid's control W the raw differences span
+.775 to +1.082% and −1.441 to −1.044%. Secants s span 1.047–1.163
and 1.053–1.191. Their denominators have magnitudes 88.77–99.65 nm
and 97.25–112.37 nm. On grid 3, slopes from zero to fit, zero to
outer, and fit to outer are 1.16289 / 1.15830 / 1.14468 and
1.19031 / 1.19157 / 1.19962. Even the smallest local denominator
has magnitude 15.22 nm. Across those choices C differs by less
than .012 nm and .003 nm respectively. Substituting each of
these three grid-3 slopes in turn across all six variants
preserves the corrected sign test on both sides.

Largest absolute changes in the 60–70 increments, in nm.
The first two columns per observable are within-model changes.
The third is the change in the signed P minus I contrast.

| Variation | M I | M P | E | W I | W P | D |
|---|---:|---:|---:|---:|---:|---:|
|Adjacent grids|13.109|17.519|8.857|13.580|21.483|22.340|
|4 to 4s|5.610|13.684|8.075|5.530|17.214|19.967|
|Schedule halving|.060|.029|.033|.058|.026|.032|
|Fixed .01 ℓ registration|.551|.545|.028|.195|.199|.019|

The alternate wake window gives raw differences +44.10 to +61.43
and −79.70 to −58.04 nm. Both raw and corrected signs pass for
the point and window under both registrations. Signed slip and
absolute travel increments agree at the exported precision.
There is no detectable reversal in these observations.

## Measurement uncertainty on the 6 × 4 specimen

| Target | I wake range (nm) | P wake range (nm) | Raw gap (nm) | Corrected gap (nm) |
|---|---:|---:|---:|---:|
|.1 s|5695.66–5707.75|5747.44–5759.31|39.69|40.41|
|10 s|5595.91–5609.50|5528.11–5549.62|46.30|50.84|

For the raw envelopes, independent equal expansion on each side
requires a bounded error per W increment strictly below **19.846
and 23.149 nm** respectively (rounded limiting values). Correcting
the match increases both gaps. Including uncertainty in M as
well, equal error limits on both increments become about 9.18 and
10.57 nm using the largest same-grid secants. Including the larger
local bracket slope for the positive target lowers the latter to
10.52 nm. These are first-order, empirical separation limits.
If each increment is formed by subtracting two bounded-error
readings, their worst-case errors add. Registration errors, noise
and physical uncertainty must fit within the budget. No laboratory
precision is assumed.

## Why the wake matters

On nominal grid 3 both wake labels, 35 and 36 (zero-based), at
1.46943 and 1.53057 ℓ, are new and form at 5.736849 µs total time.
They cross equality of surviving age and aging source at the
following **native** times, in µs. The two labels have equal
observation weights.

| Case | Left | Right |
|---|---:|---:|
|I−|29.215|30.942|
|P−|32.054|33.612|
|I+|35.132|36.600|
|P+|32.851|34.458|

Grid 4 samples labels 47 and 48 at 1.49504 and 1.50496 ℓ.
They form at 1.79418 and 6.99846–7.02848 µs. Each contributing
wake label is live and new on every primary path. The window has
zero seed weight even on grid 5 where the relaxed edge is 1.4 ℓ.
Never infer a birth or equality time from an average of the clocks.

At 70 µm on grid 3 the entries below are I / P. Clock values are
physical ages in µs. Fractions are surviving initial age divided
by actual age, evaluated **before** averaging. The two right
columns give P minus I friction excluding radiation, in kPa,
first on the unchanged unit trajectory and then with full feedback.

| Sign, site (ℓ) | Age (µs) | Fraction | Speed (m/s) | Friction (MPa) | Replay | Coupled |
|---|---|---|---|---|---:|---:|
|−, 1.50|.631 / .626|.000086 / .00084|1.668 / 1.681|4.341 / 4.179|−162.30|−162.47|
|+, 1.50|.664 / .660|.01888 / .00201|1.617 / 1.600|4.344 / 4.528|184.80|184.48|
|−, 1.75|.885 / 1.520|.07682 / .44125|1.318 / 1.338|4.354 / 4.240|−99.65|−113.81|
|+, 1.75|18.387 / 2.584|.94601 / .63571|1.271 / 1.260|4.625 / 4.630|21.68|5.62|
|−, 2.25|1250 / 13039|.99822 / .99983|.657 / .658|4.974 / 5.031|52.99|57.14|
|+, 2.25|227075 / 22191|.99999 / .99988|.594 / .592|5.452 / 5.420|−29.65|−32.01|

At 1.50 ℓ the direct I changes are only −.107 and +1.060 kPa.
The persistent shifts remain −162.41 and +185.86 kPa. At 2.25 ℓ
the initial term still dominates. The equal-initial-resistance
P replay at z = ±1 changes friction there by ±215.522 kPa,
close to I's −215.400 and +215.510 kPa. Matched z differs from
±1 because the increment depends on the entire history.

## Secondary observables and spread failures

Over the first and second halves, nominal-registration D ranges
are +22.64–31.93 and +21.22–29.22 nm for the younger target,
−43.38 to −30.91 and −38.01 to −28.12 nm for the older one.
At 1.75 ℓ the full-interval differences are +40.77–55.64 and
−30.08 to −14.09 nm. The older contrast there misses the
twice-range test. At 2.25 ℓ and for strip phase gain, both
full-interval contrasts change sign across variants. Grid 3
gain differences are +.1600% and −.1273% of the control.
Neither computed resistance nor phase is needed as a measurement.

The 1,312 common knots from 60 to 70 µm give these **failed**
absolute-level spreads above 2% on 6 × 4.

| Model | Mean | Point at 2.25 ℓ | Gain |
|---|---:|---:|---:|
|I−|2.277%|2.204%|2.191%|
|P−|2.338%|2.276%|2.255%|
|P+|passes|2.023%|passes|

Between 65 and 70 µm the P− mean and point still fail at
2.049% and 2.013%. For the 60–65 increments, I+ point and
P+ mean and point fail (2.068%, 2.029%, 2.194%). All screened
60–70 and 65–70 amplitude increments pass. The largest axial
spread enclosure is .03991 ℓ or less. At 70 µm the absolute
paired axial shifts are below .00614 ℓ and the changes in the
60–70 axial increments below .00245 ℓ. These statements apply
to the two connected axis levels only.

## Wider specimen at the original strain

With no refitting, matched contrasts on 8 × 4 are as follows
(all differences in nm).

| Grid | E− | D− | C− | E+ | D+ | C+ |
|---|---:|---:|---:|---:|---:|---:|
|3|−1.108|51.35|52.59|−.291|−67.36|−67.02|
|4|2.191|60.30|57.93|−3.497|−80.70|−76.92|

The original .1% match passes on grid 3 and fails on grid 4.
Raw, corrected, fixed-registration and window signs still pass.
The smaller of the raw and corrected prediction gaps is 48.67 nm
on the younger side and 65.33 nm on the older side, corresponding
to limiting W errors of 24.34 and 32.66 nm with M exact. The
P+ point level over 60–70 misses the amplitude screen at 2.1445%.
All axial enclosures are within .03426 ℓ. This specimen has
only two grids. Its ranges are conditional on the known walls.
Do not pool absolute wake levels from different geometries.

## Decision

**Two kinematic measurements can separate these controlled
hypotheses at the tested precision.** Record the positive-strip
mean over 2–2.5 ℓ and wake slip at 1.50 ℓ, synchronized to the
first 60 and 70 µm crossings of the signed core signal during
the prescribed hold. Keep the ramp, compression, walls, preparation,
orientation and length scales known. With monotone slip the signed
increments suffice here. Otherwise accumulated travel needs the
intervening rate history. Aim below the stricter uncertainty
budget and establish actual measurement errors independently.
Independent reference-friction calibration would further reduce
ambiguity. This test selects neither a physical age nor a friction
law. It establishes no result for a free path or an isolated fault.
