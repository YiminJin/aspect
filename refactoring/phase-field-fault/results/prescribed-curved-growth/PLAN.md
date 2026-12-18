# 19A–B · Prescribed orientations, free damage extent

Clean tracked base aa6b596736b412115089f8a95866374585f0a706 on
YiminJin/aspect experiment/nodal-cohesive-friction. Close 18H
without identifying a law. No moving cuts. Use the specified
0.75 × 0.50 m walls, stationary disk, physical obstacle relaxation,
82/6 MPa, explicit 1 s initial and birth ages, unchanged 18D
schedule and 44 µs absolute stop. Private full-domain solver.
No production changes, external submission or push.

1. Derive and check unique chart, signs, area, lengths, J-weighted
   section measurement and adjoint, rigid and affine lifts, intact
   rows, asymmetric modes and wrong return. Target 1e−11 scaled
   algebra error. Test both stage tangents by converging differences
   including feasible entry and the zero-inventory limit. Compare
   quadrature and pressure rank. Use 8 × 4 fault/phase, 8 × 8 mixed,
   split at guide joins except the original flat control. SIP uses
   90 times the average inverse physical normal width.
2. Full grid 3 unsplit flat to 16, 24, 40 and 44 µs. Compare the
   old reflected fields, clocks, events, energy and passage. Verify
   pending release, ties, rejection and cold restart. Check unseeded
   peak and hold, seeded rest and 30/6 to 16, compare 82/70 where
   available. Require the original physical gates on every path.
   Normalize phase by Kf times physical test mass. Use row tolerance
   1e−10/3 times the smaller of nominal strike width and local
   normal-to-strike-face width, projection <5e−10, mixed <1e−13,
   inventories and travel <1e−15 m, age <1e−13 s, law <1e−4 Pa,
   work identity <1e−9 J/m, positive slope and exterior reactions,
   untouched exterior layers, no islands, half slip ≤.43 Dc and
   curved weakening bound <1. Preserve first failures. Bracket
   from one parent, low normalized row in [0,2e−9), width <2e−6
   of proposal. Jointly release genuinely tied columns only.
3. If A passes, positive grid 3 gate at 8, 16, 24 µs with .002
   past 1.75 ℓ and 10 nm at 24. Check warnings before extending
   to 44. Solve negative separately and verify reflection. Compare
   both tips at 1.75, 2.25, 2.40 and 2.50 ℓ. Require connected
   .020, 10 nm signed and Dc travel at the first outward station
   by 40 µs at 2.25 and 44 µs at 2.50. Keep .002, exact coordinates,
   width, arclength, Cartesian observations and misses. Compare
   28–40 longitudinal minus transverse increments at both levels
   against twice max(.05 ℓ, observed numerical spread). Also compare
   at common signed slip 60, 65 and 70 µm.
4. Prioritize 4, 3h, 4s, flat and bent transverse mesh controls
   β = ±1 and a finer sensitivity check subject to measured cost.
   Use both signed centroids of added phase in the fixed Cartesian
   windows and matched flat shifts. At 40 µs require consistent
   paired signs, opposite ends, mirror and min |half difference|
   > twice (full numerical range including alignment, timing and
   chart changes + maximum false flat shift + observation error).
   Bound observation error by quadrature change and manufactured
   bias. Check 44 µs and 70 µm. Test contour midpoints separately.
   Missing controls leave steering unresolved.
5. Start serial. Measure full costs at first entry and 16 µs,
   alarm at 500/1000 steps, review at 1.5 times, stalls or 10× cost.
   Up to four single-thread processes. Aim for two hours locally.
   If over budget retain checkpoints, test restart and prepare a
   dry-run server array. Stop before 19C.
