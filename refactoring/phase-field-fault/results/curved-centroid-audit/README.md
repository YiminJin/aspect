# Stage 19B.2 · A negative height has two sources

**Recommend a controlled online reproduction of the known curve in
19C.** The fixed window can reverse the sign even for exactly centered
damage. A smaller within-section imbalance also survives the numerical
controls. There is no evidence here for choosing a free direction or
moving an established material section.

At 40 µs on grid 3 the rising right branch gives −4.1553 mm. The
even part of the actual solution alone gives −2.6801 mm. A projected
symmetric tapered control gives −2.4818 mm. Across both tips and all
nine signed pairs the oriented mean normal offset is −1.6382 to
−1.4936 mm against a .3743 mm threshold. The normal .020 midpoint
passes at 2 and 2.25 ℓ. Its 2.40 ℓ displacement remains unresolved
and the 2.50 ℓ marker is missing at that time. All four pass at 44 µs.

Sixteen new Python finite-element histories reached 44 µs. The original
stage thresholds hold with the corrected affine wall test. Two
higher-order Newton searches needed the ordinary split retry. All
mirror checks, finite passage and preferential extension tests pass.
The reference code and native states are preserved. No ASPECT
executable was run. Production code and Stage 19C are untouched.

## Reading order

The scientific comparison, derivation, verification and commands are
in the following files.

~~~text
refactoring/phase-field-fault/results/curved-centroid-audit/RESULTS.md
refactoring/phase-field-fault/results/curved-centroid-audit/EQUATIONS.md
refactoring/phase-field-fault/results/curved-centroid-audit/VERIFICATION.md
refactoring/phase-field-fault/results/curved-centroid-audit/RUN.md
~~~

**Figure 1.** The grid-3 rising right tip at 40 µs. Physical axes in
mm, dimensionless phase. A vertical cut and the normal with the same
nominal abscissa sample different feet. Panel C shows the y coordinates
of their .020 interval midpoints.

~~~text
refactoring/phase-field-fault/results/curved-centroid-audit/data/cuts.png
~~~

**Figure 2.** The same tip and time. A compares two even controls
with the solution using complete sections and the Cartesian window.
B compares signed half-differences (circles) with matched flat shifts
(open squares). Both orientations use the same mesh warp within a pair.

~~~text
refactoring/phase-field-fault/results/curved-centroid-audit/data/controls.png
~~~

Start with the aggregate thresholds, signed pairs, decomposition,
paired drive and rejected-work replay. Full-precision per-run
diagnostics and native states remain in ignored scratch.

~~~text
refactoring/phase-field-fault/results/curved-centroid-audit/data/tests.csv
refactoring/phase-field-fault/results/curved-centroid-audit/data/pairs.csv
refactoring/phase-field-fault/results/curved-centroid-audit/data/parts.csv
refactoring/phase-field-fault/results/curved-centroid-audit/data/drive.csv
refactoring/phase-field-fault/results/curved-centroid-audit/data/replay.csv
build-19b2-6d0726bff
~~~
