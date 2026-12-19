# Verification and failure record

## Load, branch and tangent

The contract in EQUATIONS.md is tested in the full rectangle. The
entry path is `evolve.advance → attempt → Steering.trial →
Mechanics.stage → Steering.evaluate`. The stages share the existing
active-set and bordered solver. The local resistance inversion checks
the age-dependent slope. Displacements are corrections in m and the
pressure coordinate is scaled by G. Recovery rebuilds both displacement
gradients, uses total pressure in Pa and tests all mixed rows again.
The uncondensed checks precede the atomic pair of native stages.
The child manifest binds the dose to its verified parent. No public
header, Simulator interface or mature-fault code changed.

* Symbolic differentiation of both displacement components gives
  zero divergence and both equilibrium rows with compression-positive
  pressure. Direct integration gives zero mean pressure, net force,
  torque and mixed work and the two boundary actions in EQUATIONS.md.
  The intact flat maximum is bounded by $82+4/\sqrt{3}$ MPa.
  Where the orientation changes, the norm of the two-component
  projection vector is bounded by
  $\sqrt{(82+4/\sqrt{3})^2+(2\times3.64)^2}<85$ MPa.
* A separate full Taylor–Hood solve with SuperLU, both signs and zero,
  used seven actual integration grids. Peak shear on positive grids
  3 and 4 at +2 was 84.309326 and 84.309067 MPa. Minimum normalized
  phase reactions were .01630748 and .01622410. Every intact row
  stayed positive. Phase, inventory, resistance, rate and clocks
  remained absent. Peak discrete pressure error on those grids fell
  from 19.76 to 11.84 kPa. Peak projected error increased from 2.59
  to 3.29 kPa at the sampled points. There is no monotonic pointwise
  convergence claim. The energy error there fell from 4.76e−6 to
  1.82e−6 J/m. The largest gauge defect of all patches was 7.21e−9 Pa.
* Omitting the diagonal projection changes the intact field by up
  to 0.587 MPa. Omitting the mixed load would leave up to 8.06e−7
  in the scaled rows (limit 1e−13). Omitting P work loses up to
  82.314 J/m on the auxiliary ramps, 2.63022 J/m in the cold test
  with S constant. Both the original and halved durations of a
  simultaneous ramp, hold and artificial unloading passed on β=1
  and 10 × 6. Independent subtracted tests agreed in individual and
  total work within 5.71e−14 J/m. Polarized closure was within
  5.12e−15 J/m on those probes.
* At fixed history the centered differences use four perturbations
  from .01 to .00001, all mixed unknowns, a patch of free coefficients
  and the unreplaced reactions on fixed coefficients. The restricted
  and unrestricted actions agree after deleting pinned increments.
  Both station denominators, both panels and pressure participate.
  See the separate errors in the tangent table. The one-sided first
  entry is checked by minimizing elastic energy at fixed f on each
  side of the crossing. This challenges a different derivative from
  the smooth tangent.
* The 16 frozen half-section drive averages agree within 4.94e−7
  against 2e−5 requested. At ξ/ℓ=2.2542554 and |z|=.25 ℓ, the
  added upper-minus-lower projected shear is +.698975 MPa versus
  +.675084 MPa for the old return. The frozen +2 mean drive is
  −.00044792. This evaluation keeps the old FE correction, d and f.

The first zero replay failed **exact equality** at 28.0625 µs. The
original solver reproduced the same restore. An extended event clock
multiplied by zero promoted the added zero mode before the old
binary64 strain sum. Peak changes were 5.95e−18 in the mixed vector,
9.19e−18 in phase and 3.32e−9 Pa in f. Returning a binary64 zero
restored exact equality through all 131 intervals including stages,
remaining targets and releases. The rejected comparison is in the
scratch roundoff directory. Full parent rechecks include both stages,
masks, previous accepted state, all physical rows and input hashes.

At 30 µs on positive flat, discard a full computed proposal and
retry from the native parent. Both stages, flags and future times
are identical to the cold continuation. Opposite-sign restore fails
the case check. The initial event gradient test uses signed probes
on the same incoming parent. The rising right entry is at
31.44966075 µs and the opposite entry at 32.50222754 µs. At the first
entry the energy slopes at the wider probes are +1.12955e−5 and
−1.12961e−5. The direct normalized row differs by 4.4e−19 or less.
Close brackets are checked using all intact allowed rows on both sides,
including the next clock and positive outgoing capacity. Central
inversion is disabled on every signed branch. Mirrored queues and
birth masks are checked exactly. Localized event times can differ
within the retained clock tolerance. Stress is checked at physical
sample times. Both stages of every interval enter the state comparison.

## Observers and uncertainty

The horizontal line is parameterized by signed foot abscissa, split
at actual crossing faces, and mapped back to physical x. Both DG
endpoint traces enter. Monotone ξ and ρ bound the first exit by
restricted Bernstein rectangles. Independent bracket searches use
8 and 32 subdivisions followed by scalar root isolation. Report
ambiguity if the number of crossings changes or the first exit differs
by more than 1e−7 mm. A gap ends the connected component even if
there is a later island. Manufactured centered and shifted ellipses,
a jump and island, missing center and missing exit are tested.
The neutral replay gave 149.783611 and 151.560924 mm with F changing
from −.623107 to −.888656 mm. An early contraction transposed two
indices and failed the ellipse check before use.

Fixed x profiles split at mapped faces and retain all vertical
intervals. For a coincident vertical face the conservative minimum of
both traces supplies the main center. Use the largest shift across
both one-sided traces and 64 versus 256 subdivisions per piece.
The shifted manufactured centers are checked within .0001 mm each.
The extrema use actual point lower bounds and outward monotonic
coordinate bounds on recursively restricted phase cells. Their y
ranges include all possible competitors within .005 mm of the extreme.
Angle is the arctangent of center difference divided by positive
outward separation on either end.

For B, propagate both horizontal root errors and a 1e−8 mm
manufactured allowance per F. For a secant add both center errors.
For registration take the larger of the whole accepted bracket change
in F and the discrepancy from interpolating the DG field. Interpolation
creates observations only. For phase moments add the 6 versus 12
integration difference and the conservative .0032 mm 19B.2 manufactured
allowance. Opposite-load halves propagate half the sum of the two errors.
Include neutral error again in common and individual changes. Add
both operands for load–bend differences. The sign tests use millimetres
and the strict threshold from PLAN.md. They are separate for each
side, field, height, level and registration.

The B window uses $2\ell\le |x|\le2.5\ell, |y|\le3\ell$.
The complete section comparison uses $2\ell\le|\xi|\le2.5\ell$
and $|z|\le3\ell$. Exact clipped phase moments retain the 19B.2
even/odd split and physical and equal measures. Common-field comparisons
use native station integration along the guide. New normal quadrature
at orders 8 and 16 replays **every** saved half increment from 28 µs.
No interpolation of f between material labels. A draft sampler used
continuous node ordering for DG phase. It gave a spurious 5.095 mm
offset and a 12.55 µm slip discrepancy on the old 40 µs state. Using
cell-contiguous coefficients restored −1.49350 mm on the native
station rule and 1.13e−18 m slip discrepancy. The direct point
contraction now cross-checks d and A at each observation. Exact-foot
and nearest material moving probes are separate. The guide only
enters their registration.

## Independent comparisons and safeguards

For vertical reflection let $R=\mathrm{diag}(1,-1)$. Changing the
signs of α, β and P maps $u$ to $-Ru$, p to −p and total stress to
$-R\sigma R^T$. Reorient the normal upward. Signed shear, A, f, V
and all scalar histories then agree at mapped points. Inverting
both coordinates instead exchanges the ends at fixed α,β and
opposite P. Displacement changes sign and pressure and stress agree.
Reconstruct total nodal displacement including both lifts and recover
all three physical stress components from Cartesian derivatives.
Compare both transformations on independent solves. The state and
remaining-queue checks include the incoming stages. Direct stress
sampling at target endpoints includes the 28 µs state.

At perturbation 1e−4, maximum relative directional errors across
midpoint and endpoint are 7.43e−12 on the mixed and free system
and 6.49e−14 on the unreplaced constrained reactions. The errors
on the free system fall by about two orders from 1e−2 to 1e−3
before roundoff becomes important. The equality check after pinning
increments uses 1e−15 absolute tolerance.

The offline negative tests inject nonfinite data, unsupported
intersections, samples past the horizon, equality at each strict
physical bound, excessive half travel, a zero wall margin, corrupted
mirror measurements, missing controls, invalid controls and duplicate
comparisons. One draft aggregator could silently replace a duplicate
through a dictionary assignment. The injected duplicate detected it.
It now rejects the repeated key before accumulating ranges. The
flat 28 µs certificate is retained even though a new zero continuation
also exists. All raw advances are re-differenced, the primary B
comparisons and propagated errors reconstructed, angles recovered
from secants, and the signs checked against extrema, false signals,
observation errors and control coverage. Failed sign tests stay zero.

The activation split uses the native label support and J⁻² times
physical area weights, giving ds dz/J. It checks that all previously
formed clocks retain their birth, new births occur on or after the
branch, accumulated local variation never decreases and inactive
support has zero A. The signed integral agrees separately with
integrated station slip within 1e−15 m² on either end of both groups.
Only checks on this native rule establish inventory. Refined observer
rules independently assess centroid sensitivity.

## Exterior loss and failed iterations

There were **14 physical stops**. Never include the failing midpoint
or endpoint in a response. The normalized exterior reaction on the
untouched limiting cell is the AT1 surface term (one) minus test-weighted
mean squared stress divided by c². The intact bound on the imposed
polynomial does not bound the coupled stress as the interior changes.

| ±2 MPa group | Paths | Last accepted (µs) | First failed stage (µs) | Exterior reaction at that stage | Absolute x, y in ℓ |
|---|---:|---:|---|---|---|
| Grid 3 | 6 | 43.875 | midpoint 43.9375 | −5.22e−5 to −3.55e−6 | 6, 1 |
| Grid 4 | 4 | 43.250 | midpoint 43.3125 | −5.16e−5 to −2.03e−5 | 6, 1.125 |
| Grid 3 half step | 4 | 43.875 | endpoint 43.9375 | −5.25e−5 to −3.86e−6 | 6, 1 |

For example the grid 4 rising +2 branch reaches row 8643 at
(−6,1.125) ℓ. Its RMS shear changes from 84.99305 to 85.00219 MPa
and normalized reaction from +.00016345 to −.00005159. The untouched
boundary and small mixed residual persist on that rejected stage.
The grid 3 +2 counterpart first fails on row 4860 at (−6,1) ℓ.
The half step reproduces the same loss at that physical time.
Halving a rejected interval to pass the wall would hide the failure.
All failed states are stored separately, along with both stage
checks, the last accepted state and the row locations.

Two independent numerical difficulties recur under sign reflection.
These are failures of the search on recently activated columns.
Near-zero compliance makes the endpoint inventory sensitive. The
phase residual is already large at the failed iterate even when the
mixed residual is small. The observation alone cannot assign a
unique mathematical cause.

| Positive guide, ±2 | Original interval in µs | Cycle length | + row | + row ratio | + mixed | + max column compliance m/Pa | Cold failed / split corrections |
|---|---|---:|---:|---:|---:|---:|---:|
| Grid 4 | 33.500–33.625 | 5 | 7665 | 3.07e10 | 5.72e−17 | 4.48e−22 | 97 / 52 |
| Grid 3 half step | 32.6875–32.7500 | 2 | 4446 | 3.15e10 | 2.91e−14 | 1.89e−19 | 121 / 31 |

The labels at these columns had first entered at 32.59377 and
31.44704 µs. Both signs trigger a subdivision at each of these
intervals. Cold +2 probes with cycle detection disabled exhaust
the full Newton iteration allowance. Replaying both halves from
the retained parent restores identical accepted stages and the
original target. The two extra investigations cost 43.25 and
21.06 CPU seconds. No physical tolerance or phase constraint changed.

## Accepted portions

The table covers the split-flat zero replay and the 27 signed children,
including every accepted midpoint and endpoint through the individual
horizon. Values are rounded outwards.

| Check | Maximum | Limit |
|---|---:|---:|
| Scaled momentum, divergence | 1.13e−18, 1.43e−20 | each <1e−13 |
| Mean pressure error (Pa) | 1.92e−8 | <1e−5 |
| Phase row ratio | .954 | <1 |
| Phase projection | 3.02e−13 | <5e−10 |
| Resistance error (Pa) | 3.50e−7 | <1e−4 |
| Age error (s) | 5.43e−20 | <1e−13 |
| Inventory, local variation (m) | 3.67e−19, 4.13e−19 | each <1e−15 |
| Slip, absolute travel (m) | 3.31e−24, 3.31e−24 | each <1e−15 |
| Weakening bound | .169 | <1 |
| Half travel / Dc | .266 | ≤.43 |
| Polarized work residual (J/m) | 6.07e−12 | <1e−9 |
| Individual and total wall work differences (J/m) | 4.41e−14 | <1e−9 |

Positive resistance slopes, positive live compliance, irreversible
coefficients, correct birth and retention, zero inactive inventory,
one connected support and untouched exterior cells were checked every
step. Minimum accepted exterior margin was .00016318, minimum live
compliance 5.29e−52 m/Pa. The recomputed inactive minimum can be
−5.38e−17 **inside** at entry. The largest recomputed high-side
event minimum for a selected row is +4.69e−16. These are roundoff
relative to the original 1e−12 tie tolerance. No finite exterior
loss was admitted. Full AT1 term recombination differed by less than
7.71e−6 of one row tolerance on the diagnostic stages.

The shear load S does zero work in all children. The load P supplies
20.294–20.303 J/m at 1 MPa magnitude and 81.550–81.584 J/m at 2.
Friction and radiation are nonnegative. The signed cumulative defect
of the ±2 prefixes ranges from −1.187e−4 to −2.922e−5 J/m. This
physical defect is retained in the polarized identity. Opposite local
changes can cancel even when the net inventory is accurate. The
maximum integral of absolute change minus absolute integrated change
in a stage relative to its parent was 9.18e−8 m. That test includes
all labels. It differs from both instantaneous |A| cancellation and
the two-half cancellation in the diagnostic window.

## Cost and coverage

The full-domain timing pilot factored 32 identical grid 3 mixed
matrices per configuration. One, two and four workers achieved
25.43, 24.35 and 24.13 factorizations/s in total. Multiple simultaneous
solves did not improve throughput here. Evolution used one long-index
UMFPACK process, with independent observations overlapped where useful.
All jobs used one thread. No MPI or Krylov steps. The half-step and
spatial controls use the same physics as the main paths.

| Grid 3 split flat from 28 µs | Accepted steps | Corrections | CPU s | Wall s |
|---|---:|---:|---:|---:|
| +2 to 32 | 33 | 503 | 67.47 | 68.55 |
| −2 to 32 | 33 | 503 | 66.74 | 72.43 |
| +2 to 34 | 49 | 680 | 92.82 | 99.11 |
| −2 to 34 | 49 | 680 | 91.02 | 97.11 |

The positive pilot sums three invocations split at 30 and 32 µs.
Times include restoration and probing. Keep solver corrections
separate from nonlinear iterations. Sparse solves include the
bordered corrections and work on rejected and localization attempts.

| Newly computed histories | Count | Accepted steps | Numerical retries | Event probes | Corrections | CPU s | Sum of elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grid 3 signed including q and warps | 17 | 2018 | 0 | 689 | 33045 | 4918 | 5549 |
| Grid 4 signed | 6 | 776 | 2 | 244 | 13700 | 4278 | 4412 |
| Grid 3 half step signed | 4 | 1036 | 2 | 170 | 13084 | 1913 | 1986 |
| Split-flat zero continuation | 1 | 131 | 0 | 56 | 1732 | 173 | 184 |
| Missing full-domain neutral histories | 2 | 1191 | 0 | 147 | 11012 | 1368 | 1446 |

The signed paths consumed 11,109 CPU s for 53,196 iterations,
59,829 full corrections and 3,830 accepted steps. Factorization
accounted for 7,988 CPU s. All signed corrections used the whole
rectangle. Their shortest accepted interval was 5.93e−11 s during
localization, versus nominal .125 or .0625 µs. Peak process RSS
was 880,636 KiB including prior observation work in the same
sensitivity process. The final grid 4 ±1 pair took 773 and 792 CPU s
and 2,579 corrections each. The table includes evolution, failed
proposals and the pilot once. Separate probes, reductions, preparation
checks and plots are outside those totals. Summed process elapsed times
can overlap. No CPU time for reused histories is charged here.

Three weak pivot diagnostics occurred on the zero replay, minimum
reciprocal condition estimate 6.36e−13. The signed minimum was
1.49e−12, above the 1e−12 diagnostic. Conditioning is monitored
separately from acceptance. The 144 signed event rows correspond
to 120 brackets including the paired flat entries. Maximum relative
width was 1.01e−6 or less. Twenty mirrors (13 central and 7 vertical)
compare 5,788 stage pairs. All target queues and mapped permissions
match, so a forced common schedule was unnecessary. Maximum differences
include 2.49e−14 s in localized time or birth, 2.70e−9 s in age,
2.87e−10 in d, 2.81e−8 m/s in V, 7.46e−14 m in slip,
.00744 Pa in pressure, .269 Pa in f and 1.02e−5 Pa in sampled
projected stress. The mirror check includes localized times that
differ slightly. The much tighter resistance and age gates above
compare each solution to its own equations at its actual stage time.

There are 7,200 paired horizontal measurements with no missed or
ambiguous first exits or extra intervals. Four .002 exits are jumps on
neutral warped flats at 42 µs. Missing vertical intersections remain
in the raw records. Of 518 diagnostic stages, 20 have a midpoint
different from its neutral comparator. Their unmatched neutral
changes are omitted. All comparison registrations were attained.
The two additional flat references were integrated on their own
meshes and have distinct certificates. The 12 other neutral histories
used here came from verified full-domain archives.

The compact checker verified 28 new continuation manifests and
their parent links, all 20 mirror comparisons, and 6,496 grouped
sign decisions from 1,492 within-discretization comparisons. A
successful check means the reported decision follows the rule,
including unresolved outcomes. All 14 outstanding array inputs
passed the dry check twice and again after reduction.
