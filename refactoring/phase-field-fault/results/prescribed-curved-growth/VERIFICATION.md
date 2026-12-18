# Stage 19A verification and measurement protocol

## What was checked

The frozen plan precedes the curved runs. The mixed and phase operators
in `operators.py` share a single physical chart in `chart.py`. A single
station array follows a section from bottom to top. The coefficient
columns stay whole even where a quadrature interval splits. The disk
obstacle and its relaxation use the actual mesh. `propagate.py` calls
`mechanics.py` twice per interval via `trial`. Only a passing
`physical.audit` publishes the endpoint, its two stage records, the
pending releases and remaining absolute targets. The parent is immutable.
There are no changes to the ASPECT call path.

The checks below refer to CSVs in `data`. SI unless marked otherwise.
A prepared or newly released section starts at 1 s, independently of
coordinates and load. This choice carries forward the Stage 18H decision.
A clock is absent in intact columns. The incoming, midpoint and endpoint
phase constraints use the actual preceding lower bound, including the
midpoint as obstacle for the endpoint. An active bound must have a
nonnegative reaction within the row tolerance. A moving coefficient must
annul that row. The tolerance in J/m is $10^{-10}/3$ times the minimum
of nominal strike width and sampled physical strike-face normal width
in metres. Normalize complementary projections by the AT1 linear
mass per test function. The frozen limits are listed in PLAN.md.

* **Geometry and power.** All nine (α, β) charts on grid 3.
  The analytic global bound is in EQUATIONS.md. The smallest sampled J
  was .59875. The largest foot, area, arc and normal-length errors
  were 8.33e−17 m, 7.24e−18 m², 6.67e−16 m and 1.00e−15 m.
  Inverse gradients on exact Cartesian lifts agreed within 2.23e−16.
  Rigid, extension, shear, divergence, wall and transpose checks passed.
  Each full pressure Gram matrix had one null mode to 1.52e−19
  and the next eigenvalue above 9e−7. The omitted pressure equation
  and the physical mean are checked after each solve. The relative
  work error was at most 4.09e−15. Omitting $J^{-2}$ gave .00827
  on the bends. Cancellation and independent $J^{-3}$ compliance
  errors stayed below 4.81e−15 and 6.67e−16.
* **Tangent.** `variations.py` changes displacement, pressure, phase,
  rate and resistance in the bent zone. It evaluates the original
  equations with separate Cartesian and phase actions and integrates
  the aging source by Gauss quadrature. It also compares a fresh
  condensed residual with the actual Newton blocks. At perturbations
  .1 and .0001 the midpoint mixed relative error falls from 3.42e−6
  to 4.04e−12, phase from 7.34e−8 to 7.33e−14, station balance from
  1.09e−4 to 1.10e−10 and condensed action from 1.76e−6 to 4.96e−12.
  Both stages show the second-order range then roundoff. See `tangent`
  for separate pressure and signed-law errors. The one-sided entry in
  column starting at $2\ell$, row 5080, gives a constrained reaction
  67.500764 MPa. At coefficient 1e−13 the capacity was 5.93e−28 m/Pa,
  relative reaction error 1.42e−16 and variation error 8.28e−12 J/m.
  Its constrained velocity test cancels opposite local motions.
* **Quadrature.** On fixed, discontinuous coefficients use both
  consistency terms and mapped penalty. From 8 × 4 to 12 × 10 the
  separate gradient and face forms change by 1.53e−9 and 5.43e−8,
  and the station work by 6.32e−6 on scale 21.28. At 8 × 8 the last
  difference is 5.25e−11. Counts 304, 380, 456 retain every actual
  station. The unsplit flat twin has 288. See `quadrature`.
* **Controls.** No unseeded entry on either sign or flat. Tested
  all 7776 rows at the ramp and hold stages with the analytic stress.
  Smallest margin .06934256. A relaxed seed held to 44 µs at zero
  shear keeps all coefficients and zero slip, its 64 clocks age
  normally. These analytic paths use the corner and end, with the
  monotone ramp bound between. At 16 µs on 30/6 the largest
  coefficient increase was .001415, clocks 64 → 64, peak travel
  10.695007 µm and fracture gain .015918 J/m. On 82/70 these were
  .001692, 64 → 80, 11.934918 µm and .013360 J/m. Both agree with
  18B to 8.34e−12 ℓ on the traces and 3.37e−15 J/m on the gain.
  A comparison first multiplied that old energy by four again.
  Its .047754 J/m discrepancy is exactly three old gains. The 18B
  evaluator already applies the full-box factor. The tiny release
  on 82/70 is distinct from finite passage.

## Flat reproduction

Verified SHA-256 chains of the four native prefixes against the 18G
register. Continued with the original quadrant driver from 40 to 44 µs.
Reflected the two displacement components with opposite parities,
pressure odd in both coordinates, phase and station fields even.
The full unsplit solve used no reduction. Grid 3 starts with 400
positive coefficients, support through $1.33333\ell$, 8 columns,
obstacle energy 113.41361638 J/m and relaxed energy 113.40834482 J/m.
Compared both stages of every step with equal clock masks and
individual histories. Through step 401 maxima were 1.24e−14 in phase,
9.03e−19 m in displacement correction, 1.62e−6 Pa in centered pressure,
1.44e−18 s in time and birth, 7.77e−14 s in age, 1.69e−18 m in slip
and travel, 4.29e−17 in local variation, 8.76e−5 Pa in resistance
and 1.16e−11 m/s in rate. The gauge shift is applied before comparison.
See `flat` for paired stored energies and `flat_max` for field maxima.
The sampled energies agree to 4e−11 J/m. On all endpoints and both tips
the largest trace difference was 5.69e−14 ℓ and the largest finite
passage bracket discrepancy was 1.44e−12 µs (`flat_passage`).

| µs | Full .020 tip / ℓ | First positive slip, µm |
|---:|---:|---:|
| 16 | 1.606864 | 38.517710 |
| 24 | 1.834226 | 44.885483 |
| 40 | 2.485345 | 73.197739 |
| 44 | 2.713621 | 86.834298 |

All four straight grids reproduce the quoted upper times and step counts
at 1.75, 2.25 and 2.50 ℓ and miss 2.75 ℓ by 44 µs. The full grid 3
work defect summed to +.00222537 J/m. The largest identity gap was
1.302e−11 J/m and the wall reaction discrepancy 3.36e−12 J/m.
Smallest exterior reaction divided by physical mass was .017854.
There were no physical rejections on the full flat path.

## Formation, retries and sparse corrections

The minimum normalized reaction runs over every allowed intact row at
both stages. A negative trial brackets loss of admissibility with
all stations of the old columns solved again at each proposed time.
Accept the lower state only, with the pending column mask. A tie must
attain the minimum on both sides to 1e−12 in normalized units. Test
the full outgoing obstacle problem and individual birth ledger. The
bracket is a numerical uncertainty interval. At some upper ends the
individual tied reactions have mixed signs of order 1e−14, even when
the minimum has crossed. `release` retains these signs. For the first
and last primary entries probe both sides at up to .001 of the proposal
from the identical parent. The four tied flat rows then all change sign.

For this independent test hold the station forces fixed, zero on the
candidate. For a one-sided unit coefficient v let ΔF denote the change
in F, $w=Z-Rf/G$, $b=B^TW\Delta Fw$ and
$K_t=K-B^TW(F+\Delta F)B$. Completing the square after re-equilibration
gives the exact energy change
$t\Gamma'v+t^2v^T\Gamma''v/2-G(w^TW\Delta Fw+b^TK_t^{-1}b)/2$.
Use forward quotients at 2e−6, 1e−6 and 5e−7 with two extrapolations.
Require agreement within 1e−10 normalized and opposite signs.
The last flat bracket at 43.75006693 µs used 32 probes. Its wider
independent signs are +.000383 and −.000269. No capacity cutoff.

Cold replay reproduces the first bracket, outgoing fields and clocks.
Discard a converged released trial and split its duration. Compare
each half after cold restore with an independent in-memory solve and
repeat the physical audit. A changed birth age must fail restoration.
Reaching a time target by resuming from the preceding native target
exercises the same production of intermediate records. On an audit
failure the driver saves both the failing trial and parent and stops.

SuperLU solves the baseline. The optional sparse UMFPACK route has
separate symbolic and factor timing. Both apply a residual correction.
On the displayed centrally symmetric geometry the admissible
corrections under central inversion have odd Cartesian displacements,
even scalar pressure, phase and station reactions. Project the
bordered system by those lifts only for symmetric free and station
masks. Normalize paired reaction columns by √2 so their negative
identity block is unchanged. Keep the central pressure freedom and
zero odd central correction. Fall back to full corrections after five
iterations or for asymmetry. Never restrict the residual, tie search,
accepted history or diagnostics. Repeating flat step 200 from its
native parent took 1.93, 1.15 and .62 CPU s with SuperLU, UMFPACK
and restricted UMFPACK. Largest phase difference 2.41e−17 over the
three replay intervals. The first released step used full corrections.
See `linear-3_f_0`. These comparisons test this branch of equilibria,
without proving uniqueness against symmetry-breaking perturbations.
