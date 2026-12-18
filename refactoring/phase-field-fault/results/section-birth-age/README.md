# Stage 18F · Does a newly formed section remember its initial age?

**Yes for near-front amplitudes.** At 70 µm signed core slip,
changing only post-preparation ages from 1 s to .1 or 10 s
changes nominal 6 × 4 point travel by about +.30 or −.30 µm.
The distinction continues growing between 60 and 70 µm.
The .1 s absolute trajectory misses the 2% spread screen near
60 µm. These calculations cannot select a physical birth age.

Start with the measurements and exceptions, then the equations,
audit and reproduction record. The first commit fixes the plan.

~~~text
refactoring/phase-field-fault/results/section-birth-age/RESULTS.md
refactoring/phase-field-fault/results/section-birth-age/METHOD.md
refactoring/phase-field-fault/results/section-birth-age/VERIFICATION.md
refactoring/phase-field-fault/results/section-birth-age/PLAN.md
~~~

**Figures.** The first shows nominal grid 3 and envelopes of six
discretizations above the individual paired contrasts on 6 × 4.
The two lower rows have separate vertical scales, with the column
units throughout. The second shows contrasts of contrasts at
70 µm. A positive value means that the signed age effect increased
on moving the specified wall. Use the printed half-dimensions in ℓ.

~~~text
refactoring/phase-field-fault/results/section-birth-age/data/histories.png
refactoring/phase-field-fault/results/section-birth-age/data/walls.png
~~~

From the worktree root, check the small exports and regenerate
the figures without native histories

~~~sh
f=refactoring/phase-field-fault/results/section-birth-age
python3 "$f/check_exports.py" "$f/data"
MPLBACKEND=Agg python3 "$f/figures.py" "$f/data" "$(mktemp -d)"
~~~

Private Python experiment, no production change. All new native
evidence including preemption overlaps and forced rejections stays in

~~~text
build-18f-71d094f04
~~~
