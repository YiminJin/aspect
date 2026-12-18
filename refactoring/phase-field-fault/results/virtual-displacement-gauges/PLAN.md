# Stage 18H · Prespecified virtual gauges

Tracked clean base 326577c45ac538269db515e56aa0a11472ed689a,
YiminJin/aspect experiment/nodal-cohesive-friction. Read 18G and
its linked controls without modification. Check native identity,
ordered hashes, geometry, events, stages and final time. Use a
fresh private root. No changes to mechanics, clocks or gates.

First reproduce the internal 60–70 µm observations. Test total
Q2 tangential jumps at h/ℓ = 1 (primary), .5, 1.5 and 4 (fixed
wall) with translation, shear, clipped quadrature, traces, normal
gradients and native shear partitions. Check the supplied unit
increments. Keep signed changes and mark damage at the gauges.

Compare the old pairs both at the original crossings and at the
first increasing hold crossings of the affine-subtracted axis jump
at h = ℓ, 9558.08136 and 12194.42729 nm on every path. Report missing
or ambiguous crossings. For the new fit use only the latter trigger
and positive 2–2.5 ℓ strip mean increment at h = ℓ on grid 3.
Check archived fitted, zero and outer offsets first. Require
|P − I| ≤ .001 times the unit increment. Otherwise take a secant
in the narrowest sign-changing bracket, at most two fully coupled
trials per side. Stop if unbracketed. Freeze first successes before
opening the 1.50 ℓ wake or its 1.45–1.55 ℓ window. Audit fresh paths
with 18G and repeat frozen values on 4, 4s and 3h as time permits.
Use all available 6 × 4 and separate 8 × 4 transfers of the old pairs.

For each sign and observer require consistent raw D and corrected
D − sE signs, minima above twice their respective ranges and
min |D| > 2 max |sE|. E is the strip residual, s the same-grid P
secant from zero. Check bracket sensitivity and both absolute gaps.
Keep unmatched comparisons explicit. Perturb both trigger levels
by all four sign pairs at 1, 5 and 10 nm. Propagate the signed
change in W − sM per path at fixed slope and bound simultaneous
strip and wake errors using the smaller gap. No precision assumption
or physical calibration. Retain 1 s as the next reference input.

Up to four single-thread workers. Aim for 30–60 minutes, stop
within 90. No push or further parameter search.
