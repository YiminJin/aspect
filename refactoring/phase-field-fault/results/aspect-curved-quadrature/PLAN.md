# Stage 20C.1 verification plan

Pinned at 980517855dc4d6ebf6a4562b486bc079209e8318. Dedicated Release
build and plugin. Test only the spatial transfer on the initial, fixed
Cartesian mesh. No accepted state, timestep, phase solve, material labels
or solver changes. The signal after initial state setup gives us actual
owned active cells and ASPECT's Q2/Q1 and Bernstein DG2 system. Use all
rows including walls and pressure datum as probes, without constraints.

## Contract and controls

Use the 19D graph, upward normals, ell = 0.0625 m, alpha = 0, ±0.08,
36 × 24 and 48 × 32 square cells. Prove monotonicity, reject a fold.
Compare the direct horizontal StationaryCuts rule with a clipped rule.
Split at joins and x faces, then also at inverse images of all vertices.
Try Q8, Q6 and Q4 on bent panels with Q8 on flats. Vary normal order
independently of strike order, starting with Q4. Increase either if
necessary. Keep the unsplit curved control even if the total area passes.
Test exact vertex, nearby sliver, vertical, horizontal and two DG traces.
Compare an appended prefix and a different continuation with a full build.
Preserve panel endpoints, order and Gauss index in each station key.
Check sorted keys, cell ownership and point multiplicity, cell moments,
rows and both works after reordering and a cold start on one and two ranks.

Use physical W = ws wz J, inventory I(a) = sum wz a/J, resistance R = 1/J².
Check each ray's signed limits, moments and logarithmic I(1), the arc,
and each cell's 1, x, y, xy moments and nine basis integrals. Test pressure
coordinates and constants, rigid motion, shear, unequal extension and Q2
gradients against Cartesian polynomials. Keep the mesh, mixed action,
DG mass, faces and all manufactured Cartesian coefficients fixed.
Test a discontinuous impulse and asymmetric data. Check signed station work
sum ws f I(delta A) against sum W R f delta A and smooth independent
integrals. Deliberately omit a metric factor and use a global tangent.
Compare -G sum W A delta Z in Q2 rows and virtual work using
Z = 2 t.epsilon(u).n. At d = obstacle = f = 0, compare the signed phase
load -Kf sum W N (G Z / c)² and margins against fixed mass Kf h²/9.
Use Kf = 60 kPa, S = 82 MPa, c = 85 MPa, G = 80/3 GPa, u = (Sy/G,0).
Retain the first discrepancy, the interior count and row 411. Never fit
a mass to the mechanical samples.

## Limits set before measurement

All norms below are maxima of absolute defects divided by the indicated
positive scales, including at zero and under cancellation.

* Keys, occupancy, counts and prefix data must match exactly. Fixed-rule
  numerical comparisons, mapped coordinates, gradients, arc, ray checks,
  transpose and integrated works must be within 1e-11. Use metres scaled
  by box width or depth, first moments by length times the corresponding
  extent, inventory by depth times the field amplitude, weights by the
  corresponding cell or panel scale, unit coordinates and dimensionless
  basis/gradient checks by one. Check positive weights and determinants
  separately. Use area times 1 MPa times 1e-3 for force work in J/m and
  area times G times 1e-3 times a unit virtual strain for mechanical work.
* Require 1e-10 on cell areas, moments, and basis masses using h² times
  the corresponding coordinate scales (1 m per factor) and h²/9 for
  the basis. Use G h times 1e-3 for a mechanical row in N/m and require
  1e-10 against independent integration. Use Kf h²/9 for a phase row.
  No negative margins. Require the analytic lower bound 1-(82/85)² to
  within 1e-9 and every normalized phase row within 1e-9 of reference.
  Same-rule comparisons of these rows retain the tighter 1e-11 limit.
* Independently integrate inside Cartesian cells, splitting at guide
  joins and evaluating the inverse at each physical point. Double-check
  order, exact moments and a separate smooth normal integral. Target
  reference changes below 1e-12 on the same scales. Report failures,
  including which check limits each cheaper rule. No claim about event
  signs near zero.
* Record rule sizes, peak memory, construction, FE, accumulation and MPI
  times, one numerical thread per rank. Compare the cheapest passing rule
  with Q8 × Q4 and the horizontal control. Integration count alone does
  not authorize a number of persistent friction unknowns.
