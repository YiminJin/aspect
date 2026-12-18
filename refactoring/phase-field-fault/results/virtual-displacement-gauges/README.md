# Stage 18H · Virtual displacement gauges

**The proposed measurements do not resolve initial age versus
persistent friction under the Stage 18G tests.** All 43 native
histories were available. No new solve was needed.

The first measurement is the signed change in mean tangential
displacement difference over 2–2.5 ℓ. The second samples the wake
at 1.50 ℓ. Both use points at ±ℓ across the prescribed plane.
Start and end at 9.55808136 and 12.19442729 µm of affine-subtracted
axis displacement difference on the hold.

On the six 6 × 4 paths per input, the original offsets pass the
strip tolerance. On nominal grid 3 even zero offset and the outer
candidate pass on each side. The wake differences below keep
their signs but fail the raw spread and matching leakage tests.

| Initial age target | Persistent minus initial wake (nm) | After strip correction (nm) | Corrected absolute ranges |
|---|---:|---:|---|
|0.1 s|−3.098 to −1.988|−1.247 to −1.083|0.108 nm gap|
|10 s|+1.888 to +3.115|+1.383 to +1.563|0.329 nm overlap|

At the original slip crossings the displacement strip misses
the match on every path. Changing the trigger reverses the raw
wake contrast. The wider box and the alternative spacings do
not establish separation for both signs on the primary specimen.
This is a result for two virtual measurements on a known 2-D
specimen. The physical mechanism and actual measurement errors
remain unknown. Retain **1 s** as an explicit reference input
for subsequent prescribed-geometry growth tests.

## Review

~~~text
refactoring/phase-field-fault/results/virtual-displacement-gauges/RESULTS.md
refactoring/phase-field-fault/results/virtual-displacement-gauges/VERIFICATION.md
refactoring/phase-field-fault/results/virtual-displacement-gauges/data/gauges.png
~~~

The figure compares nominal internal travel and signed gauge
increments (A), the range over six discretizations before and
after displacement registration (B), and the separate model
predictions in nm (C, D). Points can coincide. Shading marks
overlap with the corrected persistent prediction.

From the worktree root, check the compact record and redraw,
or replay from the original read-only archives in a fresh build.

~~~sh
h=refactoring/phase-field-fault/results/virtual-displacement-gauges
python3 "$h/check_exports.py" "$h/data"
MPLBACKEND=Agg python3 "$h/figure.py" "$h/data" "$(mktemp -d)"
bash "$h/verify.sh" "$PWD/build-18g-c04a52b5d"
~~~
