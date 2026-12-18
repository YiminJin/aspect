# Stage 19 · Fixed normal sections through a prescribed bend

This private stationary plane-strain experiment closes Stage 18 with
the 1 s clock as an input. The continuation supplies possible orientations
in intact rock. The disk supplies the only initial damage. See RESULTS.md
for the separate decisions on finite passage, extension, centroid and
contour response. This is a finite box at accelerated loading, without a
direction-selection or contact law.

Read PLAN.md, EQUATIONS.md and VERIFICATION.md first. In code start
at `propagate.advance` → `attempt` → `Mechanics.trial` →
`physical.audit`. `Domain` owns the FE operators. `Chart` maps
the permanent labels. Native 18D State and snapshots retain both
stages and the next event mask. Unchanged 18B resistance, age and
18D schedule are imported via `chart.py`. No production interface
or ASPECT parameter changes. Stage 19C is outside this study.

## Local reproduction

Use the branch root. Full environment and commands are in RUN.md.
The working directory for this campaign is ignored. Keep reruns
separate.

~~~text
build-19-aa6b59673
refactoring/phase-field-fault/results/prescribed-curved-growth/RUN.md
refactoring/phase-field-fault/results/prescribed-curved-growth/RESULTS.md
refactoring/phase-field-fault/results/prescribed-curved-growth/VERIFICATION.md
~~~

Case names are grid, sign (f, p, m for 0, +.08, −.08), β and optional
modifier. 3h halves the time schedule, 4s changes strike alignment
on grid 4. The unsplit flat rule is the default at β = 0. The suffix
`split` splits it at the guide joins, `q` uses 10 × 6, `weak` and
`strong` denote 30/6 and 82/70 MPa. The suffix `ref` in tables
identifies the old reflected quadrant.

## Reading the data

CSVs in `data` use SI except for named display units below. Missing
passage times are right censored at the stop. Missing heights mean
the contour is absent. The zero recorded for an inactive clock is
a sentinel. The sign of a side labels the tip. Distances along or
across are positive outward, while physical heights retain sign.

* `samples` gives actual times in µs, bracket step and interpolation
  fraction (column alpha), the core slip and marker slips and travel
  in µm, s = projected extent, r = transverse extent, arc and sampled
  x and y component extents in ℓ. The suffix 8 or 16 counts
  subdivisions. Mean travel is in µm, gain in m². `matched` gives
  differences from the specified flat controls at common times
  and core slips. `direction` and `extension` give the 28–40 µs
  test and its spread.
* `passages` gives the two endpoints in µs for each test.
  Coordinates are in ℓ. Slip and travel are in µm. The test named
  `exact` uses the joint test with interpolated station data.
  `progress` summarizes these results, with 44 µs widths in mm.
  `events` gives native lower and upper localized times in s, row
  indices, proposal and probe counts. `release` gives individual
  normalized reactions and first midpoint capacity.
* `centroid` reports positive added mass in m² and height in mm.
  `profiles` reports physical heights, widths and guide in mm.
  `pairs` gives both signs at common β, flat differences and signed
  half-differences. `steering` uses both sides with positive-right
  orientation, in mm. Use the completeness flag before interpreting
  the empirical threshold. A sampled ridge has no pass classification.
* `stress` records outward station position in ℓ, nearest foot
  quadrature offset in mm, signed rate in m/s, age in s, slip
  and travel in µm and stresses in MPa. `normal` is deviatoric,
  `pressure` is centered, `sigma_nn` is their difference.
  `support` compares Cartesian ridges with actual owners. `line`
  gives signed inventory in µm, heights in mm, energy corrections and
  fU per unit section length and out-of-plane thickness in J/m².
* `physical` contains accepted maxima, minimum exterior and intact
  margins, minimum C, endpoint stored energies and accumulated work
  in J/m. `defect` is the signed total physical time defect while
  `identity` is the largest algebraic gap. `cost` sums the last
  record of each invocation. Its factor time includes analysis.
  `budgets` gives cumulative costs at first entry and 16 µs.
  `retries` lists actual rejected proposals.
* `native` gives SHA-256 of concatenated binary SHA-256 digests
  in filename order within each group (including for singletons).
  State equality is tested by array comparison. Archive hashes
  identify the retained bytes, which can depend on floating-point
  representation and packaging. `suffix` covers the old 40–44 µs
  continuation. `checksums.sha256` covers the public review files.
