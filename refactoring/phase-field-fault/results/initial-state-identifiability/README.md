# Stage 18G · Can two slip observations distinguish the inputs?

**Yes in this controlled comparison, given sufficient precision.**
Match added mean travel over 2–2.5 ℓ. Then measure added wake
slip at 1.50 ℓ over the same 60–70 µm of signed near-axis slip.
For the 6 × 4 specimen, the persistent-coefficient prediction
minus the initial-age prediction is +43.85 to +61.15 nm for the
.1 s target and −81.39 to −59.03 nm for the 10 s target.

The frozen match itself misses the .1% limit on several repeats.
Both signs survive the leakage correction, sampling checks and
the 8 × 4 transfer. With the strip increment known exactly, the
smaller wake separation permits less than 19.85 nm symmetric
error per prediction. With equal bounded errors in both increments,
the smaller first-order limit is about 9.18 nm. These limits describe
the observed numerical envelopes. They cannot select a physical age
or justify adding a production friction parameter.

Read the decision, equations, limitations, commands and costs in

~~~text
refactoring/phase-field-fault/results/initial-state-identifiability/RESULTS.md
refactoring/phase-field-fault/results/initial-state-identifiability/METHOD.md
refactoring/phase-field-fault/results/initial-state-identifiability/VERIFICATION.md
refactoring/phase-field-fault/results/initial-state-identifiability/PLAN.md
~~~

**Figures.** The first compares absolute increments in nm for the
six primary discretizations. Horizontal bars span the observed
ranges, with grid 3 marked by diamonds. The second shows signed
residuals in nm on every grid for both specimens. Squares show
the linear correction for imperfect matching. No refitting.

~~~text
refactoring/phase-field-fault/results/initial-state-identifiability/data/increments.png
refactoring/phase-field-fault/results/initial-state-identifiability/data/residuals.png
~~~

Check the compact exports and regenerate the figures from the
worktree root without the native histories

~~~sh
g=refactoring/phase-field-fault/results/initial-state-identifiability
python3 "$g/check_tables.py" "$g/data"
MPLBACKEND=Agg python3 "$g/figure.py" "$g/data" "$(mktemp -d)"
~~~
