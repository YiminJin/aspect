# Stage 20C.5 · coupled timing at first curved growth

**Keep the first activation and the evidence for simultaneous
growth. Defer a private ASPECT comparison and sustained growth.**
The independent 2D model forms the same 196 keys over
0.0418769071041652 m from 64 established keys on every complete
entry path. Two independently sampled refinements resolve a short
overlap without searching for each coefficient’s stopping time.

| Matched input | Coarser envelope (ps) | Finest envelope (ps) |
|---|---:|---:|
| Pending permission |14.14–17.17|15.85–16.84|
| Free permission, targeted 8 loading |13.78–17.72|15.88–16.67|

These are within-trajectory bounds followed by a hull across
placements. The free timing remains conditional. The two finest
loading histories differ by **2.23e−5 m/s** on established key 1179
at handoff, against 1e−8 m/s. The error persists through the short
window. Earlier loading also shifts a previously unflagged release
of four existing coefficients. Refining only that release changes
the later permission by less than 2e−19 s.

**Both strict tests fail.** All six 64 / depth-four candidates
fail against both fine placements. The pending path can include
motion after the independently bracketed stop. The free aligned
path instead gives two positive held reactions differing by a
factor of 9.65. Scalar tolerances alone would pass these matched-input
tests. Deeper retries sometimes improve timing and still leave poor
first-hold reactions.

**For scientific review.** The finest paired histories pass the
sampled coupled test for each parent. The pending pair fails the
force-only rule inside the stop interval. A separate still-held
control reverses sign under a force swap while the compensating
phase change restores the margin in the complete equilibrium.
There is no independent force lag on this solve path. Retain the
original adverse result and both tests pending a decision about
assessing an interval of motion at a single clock.

![Loading error, grouped timing, cessation reactions and signed force sensitivity](timing.png)

*At left, the maximum incoming rate gap at original knots and the
pending cessation observations on row 3689. Grey marks the fixed
fine stop envelope. At right, duration estimates for each placement
and the row 3768 comparison with other16. The middle bar holds the
fields fixed and changes the newborn forces. The outer bars use
complete equilibria. The label 64 / 8 denotes local replay to depth
eight. Reproduce this figure from the portable tables with the
command in the run record.*

**Next experiment.** Qualify the incoming history against the rate
criterion first. Test selective refinement around the high-error
loading intervals with independent end-to-end checks. For the
subsequent group, replay the preceding moving interval as well as
the interval which first holds. No change to the laws, tolerances,
production driver or accepted scope is proposed here.

## Review files

~~~text
refactoring/phase-field-fault/results/aspect-curved-timing/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-timing/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-timing/METHOD.md
refactoring/phase-field-fault/results/aspect-curved-timing/RUN.md
refactoring/phase-field-fault/results/aspect-curved-timing/failing_pair.py
refactoring/phase-field-fault/results/aspect-curved-timing/verify.py
refactoring/phase-field-fault/results/aspect-curved-timing/data/tip_exceptions.csv.gz
refactoring/phase-field-fault/results/aspect-curved-timing/data/neighbor_exceptions.csv.gz
~~~
