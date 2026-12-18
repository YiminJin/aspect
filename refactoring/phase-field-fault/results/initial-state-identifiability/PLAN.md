# Stage 18G · Prespecified two-observation test

Clean tracked base c04a52b5d94a911d293ba68afc41db67a9462db6
on experiment/nodal-cohesive-friction. Preserve the 18F stationary
82/6 MPa experiment, disk, 8 µs ramp, 32 µs hold, low-parent releases,
mixed solve, phase inequalities, clocks, work and acceptance checks.
No production changes. New private histories only. Check identities,
input masks, hashes, native fields, probes, split and restart.

Hold every prepared label at its original initialization. On newly
formed labels compare I (birth age .1, 1, 10 s) to P (unit birth and
persistent coefficient .75 + .0156 ln(10) z). Test local inversion,
slope, the effective-age identity at rest, reversal and hold, and
unchanged fields before formation. Start with P at 0 and ±1 on
6 × 4 grid 3. Choose each offset using only M, added mean absolute
travel on [2,2.5] ℓ between signed core slip 60 and 70 µm. Interpolate
in the bracket with zero. Stop at |E| ≤ .001 M0, E = MP − MI.
Allow at most two further bracketed trials. Freeze both values
before reading withheld results. No refitting.

Primary W is added absolute travel at 1.50 ℓ over the same interval.
Use 18F endpoint interpolation and adjacent live labels. Check signed
slip, the [1.45,1.55] ℓ mean, seed mixing and fixed .01 ℓ registration.
Keep both halves, sites 1.75 and 2.25 ℓ, phase gain, axial lengths,
and actual and replayed clock and resistance diagnostics separate.
Check native B = Q passages with the midpoint step speed.

Repeat on 4, 4s, halved 3, then 5 and halved 4 as affordable. If
resolved repeat on 8 × 4 grids 3 and 4 with the same strain. Compare
like with like. For each sign require the same sign with minimum
magnitude above twice the numerical range separately for D = WP − WI
and D − sE, s = (WP − W0)/(MP − M0). Require both directions to agree,
check bracket slopes and require minimum |D| > twice maximum |sE|.
Repeat the test with fixed registration and the wake window.
Keep numerical signs separate from the 2% amplitude and .05 ℓ
position screens. For measurement uncertainty expand both predicted
wake ranges by a common absolute error. Half the positive gap is
the limiting error per prediction. Also propagate matching error
through |s| and report the effects of overlapping ranges.

Four single-thread workers maximum. Use fresh timings to target
two hours with a three-hour ceiling. No push. No fit to synthetic
data can determine the physical mechanism.
