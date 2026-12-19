# Endpoint qualification and counterexample

## A permission moves across the next target

The most discriminating test restores A397 at 43.625 µs. The two algorithms
use their own states at that time. Within each algorithm the parent is
identical. In ASPECT this includes the actual compressed checkpoint and
the already scheduled 125 ns proposal. The cap causes a real repeat of
that proposal on the unmodified parent. This repeat costs a solve.

A single inserted target at 43.6875 µs suffices. Both algorithms predict
the following change in the minimum normalized unformed reaction on
proposing 43.75 µs. Values use independently integrated rows on the saved
ASPECT fields. The four tied rows are 3635, 3822, 3953 and 4140.
On row 3635 the signed terms are

| Interval to 43.75 µs | Mass | Penalty | Both fluxes | Mechanical term subtracted | Residual |
|---|---:|---:|---:|---:|---:|
| 125 ns | 1 | −0.0230697003 | −0.0133665473 | 0.9625482354 | +0.0010155170 |
| Two halves | 1 | −0.0260339865 | −0.0129920214 | 0.9625482755 | −0.0015742834 |

The latter row belongs to the **discarded** proposal. Its phase is still
fixed at zero in the column. Only the adjacent column has a nonzero trace.
The change in surface derivative is −0.00258976031. The change from the
mechanical term is −4.01 × 10⁻⁸. The largest individual neighbor term
comes from coefficient 3642, which changes from 5.299425 to 5.865313
in units of \(10^{-6}\) of phase. Its contribution changes by −0.00161346.
Thus the change reaches the permission through damage in the adjacent
cell. The instantaneous resistance of a nonexistent station cannot cause
this loss. The experiment does not isolate a single force sample as the
cause of the neighbor's entire history.

ASPECT re-localizes to 43.7319192320175 µs in the split case, 18.1477025 ns
earlier than A's 43.7500669345401 µs. The independent value is
43.7319192320174 µs. The permitted columns are always 7 and 28. At the
accepted clock 43.75 µs there are 176 live stations in A and 192 after the
split. On the latter path the first positive pair has already occurred.
No age, phase or inventory is installed by granting permission itself.

| Number \(n\) of nominal subdivisions of the preceding interval | Uniform permission (µs) | Shifted permission (µs) |
|---:|---:|---:|
| 1 | 43.750066934540 | 43.731919232017 |
| 2 | 43.731919232017 | 43.741657226203 |
| 4 | 43.733519166375 | 43.736313869067 |
| 8 | 43.738528919911 | 43.738386991370 |
| 16 | 43.739211246552 | 43.739206853583 |
| 32 | 43.739208128702 | 43.739209070581 |
| 64 | 43.739209239907 | 43.739209429797 |
| 128 | 43.739209519644 | 43.739209561158 |

These are free searches of the coupled FE reference from A397. The
shifted grid has half intervals at both ends, so shifted 1 equals uniform 2.
The first four refined uniform prefixes come from runs which also subdivide
later steps. The permission already occurs inside the prefix. Refinement
changes its time by −3.118, +1.111 and +0.280 ps over the last three
doublings of uniform resolution. The last two shifted changes are +0.359
and +0.131 ps. The final shift changes the answer by 0.042 ps. The four
finest results span 0.322 ps. Every one is more than 10.79 ns before
43.75 µs. This is a local estimate conditional on A397. The earlier
history also matters. It must not be interpreted as the uncertainty of
the full D history.

ASPECT with 32 pieces gives 43.7392081287024 µs, agreeing with the
independent search to within 7 × 10⁻²⁰ s. Agreement on this scale still
does not ensure that a recomputed low is on the same side of zero.

The same change in the prior interval matters for already active material.
At 43.75 µs station 64 changes from 6.472111 MPa and 227.944 mm/s to
5.664754 MPa and 61.487 mm/s on splitting in two. With 128 uniform pieces
it gives 5.124116 MPa and 1.810 mm/s. At the split endpoint the newly
created columns have maximum phase \(2.62\,10^{-33}\), compliance
\(2.91\,10^{-46}\) m/Pa and slip \(2.42\,10^{-38}\) m. Permission changes
the model state well before appreciable local opening of the phase
profile or measurable slip. The right connected 0.020 length changes
from 2.698496945 to 2.698496596 in units of ℓ. The 0.002 length changes
from 3.14125285 to 3.14116904.

With just that one inserted time and the nominal schedule thereafter,
by 44 µs both variants have 192 live stations. Fixed 2.50ℓ slip is
4.410209638 versus 4.410209131 µm. The 0.020 fronts are 2.713620848
and 2.713620930ℓ. Both remain short of 2.75ℓ. The endpoint at 64 is
still sensitive, 5.727691 versus 5.336306 MPa. The evidence establishes
a permission difference and a local field difference. It does not
establish a reversal of the connected passage decision.

## Separate lower-sign failure on the additional native replays

For the split, eight-part and 32-part histories the low, re-evaluated on the same
ASPECT state, is very close to zero. Row 4140 in column 28 is decisive.
The other three tied rows are positive. The following table gives the
normalized low at that row in units of \(10^{-15}\). Details of the
polynomial integration are in the methods note.

| A397 to target | Stored native | Independent field reconstruction | Exact square moments | With exported cut data |
|---|---:|---:|---:|---:|
| 125 ns, original A at A399 | +45.976 | +44.098 | +44.127 | +45.985 |
| Two halves | +1.5392 | −0.3384 | −0.3090 | +1.5484 |
| Eight equal | +1.2470 | −0.6311 | −0.6016 | +1.2558 |
| 32 equal | +1.6507 | −0.2274 | −0.1978 | +1.6595 |

Two halves occur in both the isolated and continued replays. The shared
prefix counts as one physical example. They are separately checked runs.
This gives four strict sign failures in three distinct states. Both implementations'
own searches retain nonnegative lows, negative highs and identical repeated
margins. Both independent evaluations of the native state with ideal square
geometry give the opposite low sign. The original tracebacks are retained.

The sampled mass of this test differs from the ideal square by
−1.988 × 10⁻¹⁵ relative. Substituting archived integration data and the
native calibration recovers the stored low within \(10^{-17}\) on these
three states. Using rounded \(G\) in the exact integral alone changes the
result by less than \(2\,10^{-18}\). This localizes a cancellation between
mass, face terms and a mechanical load of order one. It does not expose an
error in the analytical face sign. Exact moments check only the stored
state. They cannot certify an exact continuum event time.

The native containing widths are 23.67, 2.68 and 3.83 fs respectively.
The reissued highs are 62.5, 15.625 and 11.719 fs above the low. For
32 pieces the search width is 0.9804 × 10⁻⁶ of the attempted 3.90625 ns
interval. On repeat the original algorithm uses 10⁻⁶ of the remaining
11.71875 ns to the queued target. Both checks are explicit. The observed
local slopes obtained from those reissued margins are about −8.56 × 10⁴,
−1.00 × 10⁵ and −9.24 × 10⁴ s⁻¹. The \(1.85\,10^{-15}\) difference from exact moments
corresponds to about \(2\,10^{-20}\) s on those slopes, roughly three
binary64 spacings. This sensitivity estimate gives no guaranteed
bound on the exact root. The physical sign at that last numerical low
is unresolved. That uncertainty is far too small to explain the two
different signs of order \(10^{-3}\) at the target. No value has been
clipped, shifted or counted as passing by proximity to zero.

## Why the archived 1 Pa comparison failed

The historical comparison is unchanged. Its evidence verifier passes
and its strict verifier exits 1 with exactly seven A endpoint resistance
failures and seven spring-traction failures at 352–358. The clean rerun
matches all 45,472,890 saved step values, 791,768 high values and 791,768
discarded values and has a byte-identical work ledger. The original and
clean native A histories both pass against the new independent integration.

The old reference and ASPECT A351 lows differ by 31.0046293 fs. Perturbing
only the search clock on the same parent reproduces the archived control
table byte for byte. At 38 µs and 231, ASPECT minus old FE resistance is
−3.106774886 Pa. The clock change predicts −3.106774288 Pa, leaving
−0.000000598 Pa. With \(C_2=1.393211525\,10^{-17}\) m/Pa, the three
terms in the endpoint identity are +0.875692, −0.059285 and −3.923181 Pa.
The signed inventory change is \(+5.466\,10^{-17}\) m. The observed
sensitivity is −0.1002 Pa/fs. This control explains the discrepancy.
The test of independent trajectories uses no substituted parent or clock.

The new independent A351 low differs from ASPECT by \(1.3553\,10^{-19}\)
s. These remain different event clocks under the four-ulp definition.
The 38 µs endpoints are shared. At A399 the two algorithms reach the
same binary64 low. The incoming step from 43.75 µs is **66.934540 ps**. The native search reaches adjacent doubles there.
Its final high is \(6.7763\,10^{-21}\) s above the low. A fresh negative
witness on repeat is \(1.25\,10^{-13}\) s above the low.

Additional bisections apply the full FE solve to each solver's own
pre-grant state. The first widths below 1 fs are 0.931323 and 0.931316 fs.
For the second event that intermediate bracket still has a normalized
low above \(2\,10^{-9}\). It cannot be used as a grant. Tightening further
reaches adjacent clocks at both events. The final values below are signed
normalized minima. Repeating each probe gives exactly the same result.

| Event | Source of pre-grant fields | Low (µs) | Low margin | High margin |
|---|---|---:|---:|---:|
| A351 | Independent | 37.87722961543538 | +3.01e−16 | −2.80e−16 |
| A351 | ASPECT | 37.87722961543550 | +3.17e−16 | −2.65e−17 |
| A399 | Independent | 43.75006693454013 | +4.22e−14 | −1.90e−14 |
| A399 | ASPECT | 43.75006693454013 | +5.18e−14 | −8.73e−15 |

The tied rows are 3644, 3813, 3962 and 4131 at the first event and
3635, 3822, 3953 and 4140 at the second. The bisections test local
sensitivity to precision. Their roots do not reset the free runs.
Even for a fixed search tolerance there can be differences of a few
spacings from evaluation order near zero. The independent grant algorithm
also repeats the low from the incoming state before acceptance.

## Why the large endpoint differences remain

The scalar return gives the following response when the incoming
inventory alone is perturbed. The derivative includes both radiation and
the exact midpoint age derivative. Each central difference solves twice.

| Target (µs) | Station | \(h\) (ns) | \(C_m f'_m\) (ns) | Predicted gain | Measured gain, \(10^{-14}\) m |
|---:|---:|---:|---:|---:|---:|
| 38 | 231 | 61.3852 | 0.860222 | −0.97236032444 | −0.97236032431 |
| 43.875 | 64 | 62.4665 | 0.481820 | −0.98469158468 | −0.98469158466 |

The gain is near −1. This locally stiff return can retain an alternating
inventory error across successive midpoint steps. An independent reduced
calculation with prescribed piecewise linear drive and compliance through
the three ASPECT samples at 231 gives 5.616311, 4.671182, 4.788840,
5.019334, 5.102391 and 5.102748 MPa for 1 to 32 pieces by doubling.
Radau gives 5.10274848 MPa at two tolerances. The fully coupled result
near 5.11308 MPa differs because the load, compliance, field and obstacles
respond. Reduced-model values never enter the coupled tests.

### Fixed grant and initial step subdivision

Station 231 is at \(+2.993381643\ell\). Its mirror is 72. Both already
had age at 30.52676725 µs. In the first window 64 and 239
(\(\mp3.326714976\ell\)) are new. Those same two are pre-existing in
the second window, when 56 and 247 (\(\mp3.660048309\ell\)) are new.
All reported force changes concern material present in both solutions.
The pending columns define the new group.

The cells give endpoint resistance in MPa, instantaneous endpoint rate
and last substep midpoint rate in mm/s. The midpoint changes its physical
time as the partition changes. The elapsed-time averages below avoid
treating those midpoints as common times.

| Pieces | 38 µs, station 231 | 43.875 µs, station 64 |
|---:|---:|---:|
| 1 | 5.616311 / 52.9074 / 1.30571 | 4.434441 / 0.000451 / 2.08601 |
| 2 | 4.770685 / 0.02692 / 2.00067 | 5.772557 / 81.6037 / 1.37184 |
| 4 | 5.016891 / 0.52460 / 1.81183 | 5.412220 / 21.7412 / 1.44009 |
| 8 | 5.105423 / 1.46767 / 1.63186 | 5.172425 / 3.05690 / 1.73984 |
| 16 | 5.113083 / 1.60015 / 1.59919 | 5.128980 / 1.91072 / 1.90767 |
| 32 | 5.113083 / 1.60015 / 1.59967 | 5.128945 / 1.90997 / 1.90902 |
| 64 | 5.113083 / 1.60015 / 1.59991 | 5.128947 / 1.91003 / 1.90956 |
| 128 | 5.113083 / 1.60015 / 1.60003 | 5.128950 / 1.91009 / 1.90986 |

At 231, from one to two pieces the spring traction nearest the guide
changes from 77.42447 to 78.27007 MPa and compliance from 1.39321 to
1.41525 in units of \(10^{-17}\) m/Pa. At 64 in the second window
these change from 79.00942 to 77.67136 MPa and from 1.26023 to 1.24401.
The mirrors agree to the displayed precision. For nominal timing at the
first target, newly live 64 has 0.16587 MPa and \(1.27\,10^{-47}\) m/Pa.
At the second, newly live 56 has 0.28862 MPa and \(7.62\,10^{-47}\) m/Pa.
Such small capacities are retained. The very small velocities of this
new group would make rate ratios misleading.

### Does the coupled inventory itself alternate?

Two pieces minus one, followed by nominal targets. All entries below
are differences at shared endpoints, with the complete initial grant
state fixed. Inventory changes are in pm and the signed terms in MPa.

| Time (µs) | Station | ΔU | ΔB/C | −f₁ ΔC/C | −ΔU/C | Δf |
|---:|---:|---:|---:|---:|---:|---:|
| 38 | 231 | +29.01 | +1.292 | −0.087 | −2.050 | −0.846 |
| 38.125 | 231 | −26.87 | −0.953 | +0.054 | +1.621 | +0.722 |
| 38.25 | 231 | +25.14 | +0.853 | −0.054 | −1.275 | −0.476 |
| 38.75 | 231 | +19.76 | +0.267 | −0.017 | −0.512 | −0.262 |
| 38.875 | 231 | −18.30 | −0.206 | +0.013 | +0.420 | +0.227 |
| 39.25 | 231 | +14.10 | +0.077 | −0.005 | −0.213 | −0.141 |
| 43.875 | 64 | −29.45 | −1.087 | +0.058 | +2.367 | +1.338 |
| 44 | 64 | +30.33 | +0.887 | −0.061 | −1.938 | −1.112 |

The inventory itself alternates. Its first-window amplitude roughly halves
over 1.25 µs. The drive response cancels part of it. In the second window
there are only two common observations and no demonstrated inventory
decay. The quotient identity is checked on every common live station,
including all the small positive compliances.

### Effect on damage and irreversible history

Worst absolute differences over the two windows for the same two-piece
perturbation, with signs at one extremal address. All occur at 38 or
43.875 µs. The traction and velocity maxima can fall on either mirror.

| Field | First window | Second window |
|---|---:|---:|
| Resistance on existing stations (MPa) | −0.84563 at 231 | +1.33812 at 64 |
| Maximum absolute change on new stations (MPa) | 0.08790 at 71 | 0.20880 at 247 |
| Spring traction (MPa) | +0.84563 at 72 | −1.33812 at 64 |
| Instantaneous speed change (mm/s) | −52.880 at 72 | +81.603 at 239 |
| Signed slip and travel (pm) | −44.56 at 74 | +88.22 at 237 |
| Age (µs) | +43.03 at 74 | −85.47 at 237 |
| Phase coefficient | −2.001e−6 at 4126 | +4.710e−6 at 3964 |
| Pointwise drive (J/m³) | +1094 at 231 | −1741 at 64 |
| Normalized mechanical load | +0.001971 at 3651 | +0.002617 at 3951 |
| Normalized total reaction | −0.002040 at 3327 | −0.002617 at 3951 |
| Different lower masks, midpoint / endpoint | 0 / 4 | 8 / 12 |

The variable in the phase load is \(H'(d)\tau^2/(2G)\). The changed
spring traction acts directly on this term. The DG face contribution can
then transmit irreversible changes to nearby unformed cells. Counts are
differences of numerical active sets. At the first shared target the
endpoints have different midpoint obstacles. A mask change alone would
not establish a change in physical damage.

### Continued refinement and partition sensitivity

The table reports worst changes over shared nominal targets through 39.25
or 44 µs. Signs mean the second partition minus the first, at the position
of largest magnitude for that quantity. Peak positions can change.
For a shift, nominal size is unchanged and half steps are inserted at
the ends of each target interval. Phase differences are over all Bernstein
coefficients. The mask column is the maximum number of differing endpoint
rows. These are discretization comparisons. The matched-code 1 Pa bound
does not apply between levels.

| Window | Comparison | Existing f (Pa) | New f (Pa) | Δphase | Δtravel (pm) | Masks |
|---|---|---:|---:|---:|---:|---:|
| 351 | Whole 16 → 32 | +474 | −1615 | +1.46e−8 | +0.636 | 4 |
| 351 | Whole 32 → 64 | +86.0 | −414 | +3.44e−9 | +0.071 | 2 |
| 351 | Whole 64 → shifted 64 | −3.45 | −194 | +7.61e−10 | +0.036 | 1 |
| 351 | First only 64 → 128 | +11.57 | −89.95 | +1.67e−10 | +0.001 | 0 |
| 399 | Whole 16 → 32 | −35.4 | −1245 | −9.92e−10 | −0.033 | 0 |
| 399 | Whole 32 → 64 | +4.41 | −300 | −1.58e−9 | −0.057 | 4 |
| 399 | Whole 64 → shifted 64 | +5.69 | −162 | −2.13e−9 | −0.084 | 4 |
| 399 | First only 64 → 128 | +4.91 | −85.1 | −1.81e−9 | −0.070 | 4 |

At the first target the range over whole 32, whole 64 and shifted 64 is
5.11308325–5.11308333 MPa at 231 and 5.12894472–5.12895090 MPa at 64
in the later window. At 39.25 µs the corresponding range at 231 is
5.33474518–5.33476231 MPa. At 44 µs it is 5.12947411–5.12947453 MPa
at 64. The old-station differences can change sign, and the second
window's phase and mask sensitivities do not decrease monotonically.
The finest spreads describe these histories. They are not guaranteed
upper bounds or a claim of convergence order.

Subdividing only the first interval 64 times, then using nominal steps,
still differs from whole-window 64 by up to 189,170 Pa on older stations
in the first window and 5,640 Pa in the second. New stations differ by
93,906 and 2,367 Pa. A very fine first step alone is insufficient.
The 64-part shifted and uniform comparisons give maximum rate changes
of 0.000590 and 0.001099 mm/s, respectively for the two windows.

Starting at A350 or A398 allows a new search. Every tested partition
through 32 preserves the event within its first subinterval. Starting
one further accepted step back changes the result. From A349 the first
event moves from 37.8772296154 to 37.8789514793, 37.8900816902,
37.8930568947 and 37.8930910427 µs for 2, 4, 8 and 16. These are
substantial integration changes even though the search brackets
themselves are narrow. The stronger A397 counterexample crosses a
target, as shown above.

For windows extended from 39.25 µs to 44 µs on nominal timing, the next
permission stays on the original side of 43.75 µs. The full set of these
next-event times spans 63.13 fs. Whole 64 and shifted 64 move the next
permission about +54.12 fs from the independent nominal result. This
small later change is distinct from the 10.79 ns shift obtained by
refining the interval immediately preceding that permission.

### Integrated changes on identical durations

These comparisons include the unchanged pre-grant prefix back to 37.75
or 43.625 µs. All entries use the true midpoint increments. The first
window spans 1.5 µs and the second 0.375 µs. Signed slip and travel
increments agree at the displayed precision at these two stations.

| Station and interval end | Partition | Slip (nm) | Mean speed (mm/s) | Age change (ms) | Friction (J/m) | Radiation (J/m) |
|---|---|---:|---:|---:|---:|---:|
| 231 at 39.25 | Nominal | 4.444910 | 2.96327 | −4.43057 | 3.796373 | 7.683360 |
| 231 at 39.25 | First split | 4.459009 | 2.97267 | −4.44460 | 3.796372 | 7.683355 |
| 231 at 39.25 | Whole 64 | 4.606715 | 3.07114 | −4.59154 | 3.796380 | 7.683273 |
| 64 at 44 | Nominal | 0.653757 | 1.74335 | −0.65281 | 1.382197 | 3.750581 |
| 64 at 44 | First split | 0.684091 | 1.82424 | −0.68311 | 1.382195 | 3.750570 |
| 64 at 44 | Whole 64 | 0.668996 | 1.78399 | −0.66803 | 1.382195 | 3.750551 |

The first-station slip increment increases by 3.64% with whole 64. The
second increases by 2.33%. The global dissipations change much less.
The signed / absolute defects fall from −9.525e−6 / 9.525e−6 to
−7.762e−7 / 7.770e−7 J/m and from −5.887e−6 / 5.887e−6 to
−1.887e−6 / 1.888e−6 J/m. The unchanged prefix contributes to both
values. The full local histories also include both core and marker
observations, phase increments, instantaneous rates and virgin minima.

## Integrated growth and spatial sensitivity

The following physical comparisons use A, B and D on the same 36 × 24
mesh. C at nominal A timing is the separate 48 × 32 spatial test. A and D
are independently reconstructed in this assignment. The historical B and
C results are retained from 20B and checked against its manifests.

### Connected passage

The table gives last failure and first sustained success in µs. Both
tips give the same brackets. Evaluating at fixed physical distance and
at the first outward station also gives the same brackets here. The
individual slip histories differ materially between those observations.

| Schedule | Nominal hold (ns) | ±2.25ℓ | ±2.50ℓ | ±2.75ℓ |
|---|---:|---|---|---|
| A | 125 | (35.125, 35.25] | (40.25, 40.375] | Fails at 44 |
| B | 62.5 | (35.1875, 35.25] | (40.25, 40.3125] | Fails at 44 |
| D | 31.25 | (35.21875, 35.25] | (40.25, 40.28125] | Fails at 44 |
| C, space check | 125 | (34.75, 34.875] | (39.75, 39.875] | Fails at 44 |

Final signed slip and travel agree to the precision shown in µm.
Values within each cell give fixed then outward measurements. These are
spatial observations of the accepted endpoints. The solver never uses
their interpolated fields.

| Schedule | 2.25ℓ | 2.50ℓ | 2.75ℓ |
|---|---:|---:|---:|
| A | 8.489362 / 8.402395 | 4.410210 / 4.009203 | 1.850153 / 1.475066 |
| B | 8.489705 / 8.402736 | 4.410452 / 4.009434 | 1.850310 / 1.475209 |
| D | 8.489769 / 8.402800 | 4.410500 / 4.009480 | 1.850344 / 1.475240 |
| C, space check | 9.030285 / 8.928187 | 4.767100 / 4.698870 | 2.050701 / 2.010585 |

At 2.50ℓ the fixed-location differences B−A and D−B are +0.00024241
and +0.00004747 µm. The full D−A change is +0.00657%. The separate
C−A change is +0.356891 µm or +8.09%. For outward stations the mesh
change is about 17.20%. Changing station identity mixes spatial
displacement of the observation with the field difference. These numbers
show a much smaller temporal sensitivity of integrated slip at this location.
Two meshes do not demonstrate spatial convergence.

The reason for the negative observation at 2.75ℓ is the two-trace 0.020
test. The final slip and travel there already exceed their bounds.
At 44 µs the 0.020 lengths in units of ℓ are 2.713621, 2.713642 and
2.713646 for A, B and D and 2.741878 for C. At 0.002 the corresponding
values are 3.154704, 3.154688, 3.154693 and 3.182278. The sign of the
second temporal change at 0.002 reverses. A statement of monotone temporal
convergence for both traces would be too strong.

Between 28 and 40 µs the increments of connected length exceed those of
transverse half-width at both levels on both tips. Numbers are in ℓ.

| Run | Length, 0.020 | Half-width, 0.020 | Excess | Length, 0.002 | Half-width, 0.002 |
|---|---:|---:|---:|---:|---:|
| A | 0.521473 | 0.040309 | 0.481164 | 0.493733 | 0 |
| B | 0.521476 | 0.040309 | 0.481167 | 0.493741 | 0 |
| D | 0.521476 | 0.040303 | 0.481173 | 0.493742 | 0 |
| C | 0.535316 | 0.042419 | 0.492897 | 0.545939 | 0 |

### Center values and work

| Run | Minimum central phase | Center slip (µm) | Age (µs) | Endpoint V (m/s) | f (MPa) |
|---|---:|---:|---:|---:|---:|
| A | 0.33996579 | 86.83430 | 0.268366 | 3.777504 | 20.20614 |
| B | 0.33996933 | 86.83544 | 0.268315 | 3.777558 | 20.20634 |
| D | 0.33997003 | 86.83567 | 0.268303 | 3.777568 | 20.20638 |
| C | 0.34605422 | 88.78110 | 0.261850 | 3.869006 | 20.59040 |

The fixed-wall interval from 8 to 44 µs has **zero wall work**. Numbers
are energy changes and dissipation in J/m. The absolute column is the
sum of the absolute per-step defects. Rounding the large terms to the
precision of this table would obscure the small signed balance.

| Run | Bulk | Spring | Fracture | Friction | Radiation | Signed defect | Absolute |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | −936.40980 | 339.43071 | 456.29488 | 53.67345 | 87.00979 | 9.752e−4 | 1.148e−3 |
| B | −936.40756 | 339.42578 | 456.29632 | 53.67322 | 87.01201 | 2.206e−4 | 2.636e−4 |
| D | −936.40736 | 339.42492 | 456.29678 | 53.67320 | 87.01240 | 6.721e−5 | 7.846e−5 |
| C | −967.39128 | 347.70913 | 471.57772 | 55.48433 | 92.61938 | 7.239e−4 | 8.970e−4 |

The full preparation-to-44 µs signed / absolute defects are 0.00222569 /
0.00239866 for A, 0.00053918 / 0.00058221 for B and 0.00015963 /
0.00017088 J/m for D. Decay of the defect under refinement supports the
integrated balance. It cannot be used as an endpoint resolution test.

## Free histories on the 36 × 24 mesh

At 231 and 64 the cells below give the native signed endpoint resistance
(MPa), endpoint speed (mm/s) and midpoint rate over the last incoming
interval (mm/s). The midpoints have different clocks. None of these
four-ulp endpoint observations uses temporal interpolation.

| Station | Time (µs) | A | B | D |
|---:|---:|---:|---:|---:|
| 231 | 38 | 5.61631 / 52.907 / 1.306 | 5.02358 / 0.568 / 1.680 | 5.11392 / 1.615 / 1.594 |
| 231 | 38.125 | 4.69059 / 0.010 / 1.879 | 5.04854 / 0.762 / 1.688 | 5.11477 / 1.631 / 1.621 |
| 231 | 38.25 | 5.26429 / 7.465 / 1.630 | 4.79853 / 0.038 / 2.575 | 5.22469 / 5.182 / 2.003 |
| 64 | 43.75 | 6.47211 / 227.944 / 1.390 | 5.10094 / 1.394 / 2.205 | 5.14948 / 2.392 / 1.673 |
| 64 | 43.875 | 4.43444 / 0.000451 / 2.086 | 5.10242 / 1.418 / 1.938 | 5.14874 / 2.373 / 1.859 |
| 64 | 44 | 5.72769 / 73.090 / 1.663 | 5.11439 / 1.624 / 1.934 | 5.13987 / 2.155 / 1.891 |

The sign of B−A resistance at 231 goes negative, positive, negative.
A finer full history does not converge uniformly to the solution of a
local refinement conditioned on A. At 38.25 µs D−B is +0.42616 MPa at
the mirror 72. The D speed at 231 is still more than twice the 2.41 mm/s
of the 32-part continued calculation from A351 at that clock.
These runs have different incoming states, ages and release times.
The same-mesh comparison affords no sub-Pa temporal accuracy claim.

| Window including previous target | Finer minus coarser | Worst Δf (MPa), station | Max absolute Δd | Max absolute ΔU (nm) |
|---|---|---:|---:|---:|
| 37.875–39.25 µs | B−A | +1.18384 at 72 | 8.45e−6 | 0.947 |
| 37.875–39.25 µs | D−B | +0.42616 at 72 | 1.62e−6 | 0.198 |
| 43.75–44 µs | B−A | −1.37117 at 239 | 4.92e−6 | 1.141 |
| 43.75–44 µs | D−B | −0.07356 at 247 | 7.05e−7 | 0.230 |

The last two permissions occur at 37.877229615 and 43.750066935 µs in A,
37.889627109 and 43.740998850 µs in B, and 37.892636103 and
43.737682662 µs in D. Successive changes are +12.397 and +3.009 ns
for the first, −9.068 and −3.316 ns for the second. At 43.75 µs
B and D have already consumed the grant while A is still before it.
These are a full-history counterpart to the controlled A397 test.
D differs from the most refined local uniform time by about −1.53 ns.
All three have seven entries by 44 µs. The worst closure of the signed
endpoint difference identity over all shared positive capacities was
\(4.75\,10^{-6}\) Pa across schedules, \(1.24\,10^{-5}\) Pa in the
native windows and \(3.33\,10^{-8}\) Pa in the independent windows.

## Coverage and original acceptance criteria

A and D each start from their own preparation in both solvers. ASPECT D
has 256 base ramp intervals, with the first 22 split eight ways, giving
410 actual targets followed by 1,152 hold targets. The v2 archive reader
compared all 1,562 binary64 values. The corner was accepted at 412.
The first hold pair at 413 covers 8 to 8.03125 µs at 82 MPa at both
stages, with zero change in wall work. A has 106 ramp and 288 hold
targets. The first D preparation also checked 29,184 addresses and the
work transpose, with relative discrepancy \(1.06\,10^{-18}\).
The load, masks, both equilibria, inventory, age, travel, active
constraints and per-stage physical tests use the actual physical times.

Field coverage excludes the separately checked zero-time pair. Each
shared-clock test includes every common sample. Both independent codes
enter a new grant from their own incoming histories. A same-parent solve
at the native duration checks the equations where clocks differ.
Only common clocks qualify the independent fields.

| Comparison | Shared midpoints | Shared ends | Worst f (Pa) | Worst τ (Pa) | Over 1 Pa, f / τ |
|---|---:|---:|---:|---:|---:|
| A, historical | 391/401 | 395/401 | 3.106775 | 3.106775 | 7 / 7 |
| A, new reference | 395/401 | 398/401 | 1.31011e−5 | 1.31622e−5 | 0 / 0 |
| D, new reference | 1561/1569 | 1564/1569 | 3.03715e−6 | 3.09433e−6 | 0 / 0 |
| First window, five ASPECT replays | 79/110 | 83/110 | ≤1.311e−5 | ≤1.317e−5 | 0 / 0 |
| Second window, nine ASPECT replays | 113/119 | 115/119 | ≤1.311e−5 | ≤1.317e−5 | 0 / 0 |

Both historical A maxima occur at 352 end, station 231 and section
sample 22119 at \((0.18708635,0.12644650)\) m. The new A extrema are
at 352 end, 231 and sample 17255 at \((0.18708635,0.04311316)\) m.
D extrema are at 1554 end, 64 and sample 19520 at
\((-0.20791969,0.08477983)\) m. Tables give locations for every field.
The new A comparison adds endpoint 88, both stages of 128, midpoint 129,
both stages of 399 and midpoint 400. There are no lost clocks.
Differences at nonshared clocks are kept separately. The largest
discrepancies of the low and reissued high times against free FE are
0.000136 and 125.001 fs for A, 0.000116 and 31.251 fs for D, all below
1,000 fs. The original native A351 search bracket width was 0.98037 fs.
The reissued negative witness is 125 fs above the accepted low.

An initial work export widened the short decimal spelling of the FE time
before comparison. This excluded A128 even though its actual binary
times differ by exactly four ulps. The original export is retained.
The audited work table now reuses the in-memory clock decision and
independently verifies coverage. At that point the largest absolute
difference was \(4.42\,10^{-12}\) J/m or less. Over the full histories
the maximum cumulative discrepancy is \(2.89\,10^{-11}\) J/m in A
and \(2.91\,10^{-11}\) J/m in D. For interval sums the largest are
\(3.32\,10^{-11}\) and \(4.98\,10^{-11}\) J/m, including the sums over
intervening unshared events. The bound is \(10^{-9}\) J/m. The two
free codes' work and physical references are separate from the
archived, lower-precision reference.

### Physical bounds

Worst magnitudes over both positive stages except where explicitly
identified as minima. Phase and mixed tests refer to reconstructed
physical rows, including the uncondensed inventory. The pressure
gauge is a separate scalar.

| Check | A | D | Criterion |
|---|---:|---:|---:|
| Momentum | 1.12e−18 | 1.91e−18 | <1e−13 |
| Divergence | 2.40e−21 | 2.40e−21 | <1e−13 |
| Pressure gauge (Pa) | 8.40e−10 | 8.40e−10 | <1e−5 |
| Phase violation / tolerance | 0.9562 | 0.9648 | <1 |
| Projected phase residual | 2.30e−13 | 2.32e−13 | <5e−10 |
| Normalized row reconstruction | 1.03e−14 | 1.03e−14 | <1e−12 |
| Minimum exterior margin | 0.01785 | 0.01785 | >0 |
| Slip inventory (m) | 2.77e−20 | 2.77e−20 | <1e−15 |
| Relative section equation | 6.32e−14 | 6.32e−14 | <1e−11 |
| Relative capacity | 1.26e−13 | 1.26e−13 | <1e−11 |
| Transfer | 8.61e−17 | 8.62e−17 | <1e−11 |
| Minimum capacity (m/Pa) | 1.44e−49 | 2.21e−51 | >0 |
| Minimum return slope (Pa s/m) | 4.216e6 | 4.220e6 | >0 |
| Signed law (Pa) | 2.14e−7 | 2.20e−7 | <1e−4 |
| Maximum age increment ratio | 0.2791 | 0.06997 | ≤0.43 |
| Age error (s) | 1.25e−19 | 1.28e−19 | <1e−13 |
| Slip or travel update (m) | 3.31e−24 | 3.31e−24 | <1e−15 |
| Local variation | 1.59e−21 | 1.06e−21 | <1e−15 |
| Work polarization identity (J/m) | 8.92e−13 | 8.91e−13 | <1e−9 |
| Wall work error (J/m) | 3.38e−12 | 8.50e−13 | <1e−9 |
| Virtual / line work (J/m) | 3.17e−12 / 5.58e−13 | 3.17e−12 / 5.58e−13 | <1e−9 |

For each run, 28 additional witness stages include both stages of the
negative high and discarded proposal at each of seven events. A lost
unformed reaction is required on a negative endpoint. The worst
restricted-set phase ratios are 0.7472 and 0.7465. Their polarization
identity discrepancies are below \(5.8\,10^{-13}\) J/m. Every grant
preserves the unformed state at the low, keeps the loading target queued
and is consumed by the next positive pair. The nominal runs' original
sign, width, tie intersection, repeat and birth checks pass. In particular
D1560 has a native minimum of \(+1.9873\,10^{-15}\), a recovered minimum
of \(+1.0971\,10^{-16}\) and an exact polynomial value of
\(+1.3901\,10^{-16}\). This one passes with little sign margin.

Mask comparisons record 102 A and 384 D different binary classifications,
including unmatched clocks. The largest movement on such a row was
\(2.99\,10^{-17}\) or \(3.16\,10^{-17}\), respectively. Both are below
the existing \(10^{-12}\) movement criterion. All positive-stage masks
also reproduce their own exact obstacle equality. These matched-code
differences are distinct from partition-dependent mask changes.

## Runtime, recovery and regressions

Run A is a clean, uninterrupted Release simulation. D starts clean, then
resumes once after status 143 during a checkpoint write. The previous
retained B and C are historical composite histories. Window calculations
are cold restarts. The additional library acts only on proposals. Each
job uses one local rank and one numerical thread. No more than four
local workers ran together. Timings include competing work. Per-run
times below sum attempt timers, including rejected proposals. Direct
solves use UMFPACK. Krylov iterations are zero.

| ASPECT | Positive pairs | Attempts | Pair evaluations | Newton corrections | Prescribed solves | Failed directions | Polishes | Wall (s) | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 401 | 408 | 515 | 3363 | 4182 | 12 | 41 | 4795.6 | 4778.5 |
| B, retained | 788 | 795 | 859 | 5522 | 6618 | 28 | 94 | 7502.2 | 7470.6 |
| D | 1569 | 1576 | 1618 | 9672 | 11303 | 54 | 184 | 12794.6 | 12744.6 |
| 14 distinct local replays | 229 | 245 | 347 | 2860 | 3669 | 103 | 475 | 4631.7 | 4616.3 |

A and D have seven rejected full proposals each for entry localization.
No automatic timestep halving occurred. The nominal hold sizes are 125
and 31.25 ns. The shortest positive steps are 0.066935 ns in A and
1.39921 ns in D. A's rejected proposals cost 951.2 s, D's 329.6 s.
The attempt cost per simulated µs is 109.0, 170.5 and 290.8 s for
A, B and D. Peak launcher records are 627736 KiB for A and 649764 KiB
for the resumed D process. The interrupted process has no terminal RSS
record. The local replay maximum is 629288 KiB. The window attempts
include six entry repeats and ten additional repeats to honor inserted
targets. The first outgoing 32-piece replay at A399 alone used 42
rejected linear directions. Their cost matters even when no physical
step is rejected.

For A and D the accepted maximum true condensed residuals are 7.904e−13
and 7.546e−13 against 8e−13. Maximum bordered residuals are 7.081e−12
and 1.599e−11. The largest failed condensed directions reached 1.585e−7
and 8.550e−8. Each was replaced by a passing solve before use. Failed
directions do not count as physical advances or timestep cuts.

D's first launch completed the 1307 dump while writing slot 28. The
last validated slot was 27 at 1306, 35.84375 µs, cursor 1301, 160 live
stations and no pending entry. The restored pair and the repeated 1307
pair each matched 126,824 values exactly, with all six ledger entries
unchanged. The excluded attempt cost 7.925 s wall and 7.902 s CPU,
one pair, six corrections and seven solves. Count that work in addition
to D's table row. The incomplete slot remains isolated. The verified
checkpoint sets are A349–352, A397–400, D1370–1373 and D1558–1561.
The terminal checkpoints are A401 and D1569. The online corner checks
and extra saved states are recorded alongside these.

One complete extra copy of the two-piece upstream ASPECT replay has
an empty external timer log. Its in-process record gives 298.963 s
wall and 298.205 s CPU, 21 pairs, 175 corrections and 231 solves.
It is excluded from the distinct replay row. The repeat matches all
964,574 step values plus 133,224 values each in the high and discarded
stages, and the entire work ledger. No missing external timer or peak
memory value was inferred.

The free independent integrations took 679.8 and 1995.6 s elapsed
(676.4 and 1985.9 CPU seconds), with 4103 and 11284 corrections,
95 and 47 extra search probes and no cutbacks. The 67 coupled FE
windows used 6362 requested intervals plus 47 grants, 745 search
probes, 66,439 corrections, zero halving retries and 13,358.9 summed
wall seconds (13,293.5 CPU seconds). Peak memory was 420580 KiB for
the independent windows and 424728 KiB for the full D reference.
Times of separate jobs overlap. They do not measure total elapsed
overnight time.

The 20B manifests, evidence check and expected strict failure were
rechecked after the runs. Its earlier regression record is unchanged.
It reported 3592 assertions in 89 unit cases passing, 12/13 scoped
CTest selections, 0/5 in the pre-existing failing selection and 4/4
feature-off. The six existing differences concern shell residual
boundary velocity, heat flux map, prescribed velocity function box,
pressure constraint, simple shear mobility and viscoelastic stress
postprocessing. Those suites were not rerun here. This assignment changes
no production code or expected output. Its four new strict failures
are the additional lower-sign reconstructions documented above.
