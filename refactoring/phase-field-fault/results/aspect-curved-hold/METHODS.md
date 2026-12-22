# What the hold tests

The baseline is 5feebe184f537285e8cdf46016ea3e97047dfa79. All
changes here are private benchmark files. The growing stationary
solver, the prescribed guide, the material and the ordinary simulator
defaults are unchanged. The ASPECT result refers to the single-rank
private replay of the actual coupled finite-element system. The
simulator builds that system and runs its original short wrapper
step. The wrapper clock is separate from physical time in this test.

## Loading and physical stages

In the 0.75 m by 0.50 m box use a Q2 displacement correction with zero
wall trace, Q1 pressure with the lower-left datum, and Bernstein DG2
phase. The affine displacement in metres is

\[
  u_{\rm lift}=(S(t)y/G,0),\qquad G=80/3\ {\rm GPa},\quad
  S=82\ {\rm MPa}\min(t/(8\ \mu{\rm s}),1).
\]

The imposed value of S is the intact elastic shear associated with the
lift. The actual wall reaction evolves. The compression in the signed
friction law stays at 6 MPa. The calculation retains the 20C.9
equations, including reciprocal area and inventory measures, the
stationary prescribed guide and full cuts. In the notation of 20C.2,

\[
 Z=Bu_h+(S/G)\cos 2\vartheta,\quad
 A=F(Z-Rf/G),\quad U=I(A)=D-Cf,\quad
 C=I(FR)/G,\quad D=I(FZ).
\]

Here \(Bv=2t\cdot\epsilon(v)n\), \(R=J^{-2}\), \(I(a)=\sum w_z a/J\)
and \(F=H/(1+H)\), \(H=(2GK_f/c^2)d(1+d)/(1-d)^2\) with
\(K_f=60\) kPa and \(c=85\) MPa. Bulk quadrature uses \(w_s w_z J\).
C is section compliance in m/Pa. D and U are displacements in m.
The unscaled phase reaction is the variation of AT1 minus the
integral of \(N H'(d)\tau^2/(2G)\), with \(\tau=G(Z-A)-Rf\).
Keep the original interior penalty, \(G_c=10^4\) J/m², exterior zero
layer and coefficient constraints \(0\le d_n\le d_g\le d_e<1\).
The local constitutive parameters in SI are

\[
 f=\eta V+\sigma a\operatorname{asinh}\left[
   \frac{V}{2V_0}\exp\frac{0.75+b\log(V_0\theta/D_c)}{a}\right],
\quad (\eta,a,b)=(4203173.4,0.0137,0.0156),
\quad D_c=1\ \mu{\rm m},\ V_0=1\ \mu{\rm m/s}.
\]

For a TR-BDF2 pair, \(\gamma=2-\sqrt{2},\ \alpha=\gamma/2,\
\beta=1/[2(2-\gamma)]\). At \(g=n+\gamma\Delta t\) use
\(\Delta t(\alpha,\alpha)\) on n and g. At \(e=n+\Delta t\)
use \(\Delta t(\beta,\beta,\alpha)\) on n, g and e. Apply these
integrals to \(V,\,1-|V|\theta/D_c,\,|V|\) for signed slip in m,
age in s and travel in m. Positive capacity defines existence.
A strict negative virgin reaction rejects a candidate. Rebuild
the bracket from the unchanged parent. The common tied rows on
the low and high define the permitted union by cell incidence.
At the low no new material history is created. The first positive
solve uses right limits of one second and zero incoming velocity,
slip and travel. The origin is that low's time. A subsequent
positive endpoint preserves the exact same membership and birth
times. Only acceptance publishes the pair, integrated histories,
work and any permission for the next solve.

### Audit of the corner

* Neither code may step across 8 µs. Native equilibrium already
  used the seed's capped shear at each stage. The 20C.8 header
  used the wrapper's constant rate for wall power. In the private
  copy the seed's physical interval slope now multiplies **all**
  three resultants, even at the incoming endpoint of the first hold.
  The driver also checks the reported powers, partial work,
  prescribed work and cumulative work. The original slope in
  the problem constructor checks the wrapper velocity.
* The independent coupled solve uses the capped shear in both
  the residual and the stored state. Separate physical checks
  impose 82 MPa after the corner and zero interval work. The
  single-stage native power comparator observes g and e only,
  so an observation at exactly 8 µs there closes the ramp.
* The reaction is checked twice. One evaluation uses the exterior
  virtual displacement. The other is the volume integral
  \(R_w=|\Omega| S-G\sum W A\cos 2\vartheta\), conjugate to S/G.
  The work code independently reintegrates the stored line
  histories and evaluates the effect of leaving the loading rate
  on for the incoming term alone. These are negative controls.
  Zero work by itself would hide an erroneous reaction.

For each stage use the weights above on the powers
\((R_w\dot S/G,(f-\eta V)V,\eta V^2)\), with the latter two integrated
in arclength. In J/m the signed defect is
\[
 r=W_{\rm wall}-\Delta(E_{\rm bulk}+E_{\rm spring}+E_{\rm AT1})
      -W_{\rm fric}-W_{\rm rad}.
\]
Compare against the polarized identity on n–g and g–e. Its terms
are wall work minus trapezoidal wall work, trapezoidal section
work minus both losses, and
\(\sum W\tau_l\tau_r(H_r-H_l)/(2G)-\Delta E_{\rm AT1}\).
Report \(O=\sum r_{d,r}\cdot(d_r-d_l)\) for the obstacle and
\(N=-r-O\) for the signed numerical remainder. At fixed displacement, the balance is
\[
 -\Delta E_{\rm bulk}+O+N=\Delta E_{\rm spring}+
 \Delta E_{\rm AT1}+W_{\rm fric}+W_{\rm rad}.
\]
A positive N adds numerical energy to the supply. Exact
reconstruction of the identity alone cannot establish small N.
The budget adds only endpoint increments. Test the partial
increments as well.

## Observation conventions

Distances are outward from the centre, evaluated separately on
each side. Put \(\ell=62.5\) mm. The bend starts at
\(x_b=1.5\ell\) and ends at \(4\ell\). With \(l=4\ell-x_b\),
\(z=\mathrm{clip}((|x|-x_b)/l,0,1)\),
\(y=\mathrm{sign}(x)16(0.08)l z^3(1/3-z/2+z^2/5)\).
Integrate \(\sqrt{1+y'^2}\) for s, splitting at the joins.
Only the geometry is rotated when observing the negative side.

* Restrict each intersected DG2 polynomial to the actual curve.
  Its degree is at most 12. Search all monotone pieces up to
  the first loss of the component containing the centre, including
  both incident traces on a face. At a mesh-aligned bend entrance
  include the isolated trace in the lower cell too. Compare with
  independent Bernstein-hull subdivision, a manufactured interior
  crossing and deliberate gaps. Repeat at 0.010, 0.0125, 0.015,
  0.0175 and 0.020. Widening is the connected distance from the
  centre along x = 0 with both traces, in the same units.
* At each station use travel since 5.75 µs or later birth, and
  separately subtract its own value at 8 µs for fresh signed slip,
  travel and dissipated work per area. A later birth has zero
  prehistory. Partition bend work, signed motion and passing lengths
  between sections with positive capacity at the corner and sections
  born later. Fresh phase is the increase of the minimum actual
  guide trace. Slip rate is instantaneous. No decaying quantity
  is inferred from accumulated travel. First threshold hits have
  the previous observation as a lower time bracket. Hits present
  at the corner are left censored in the hold tables.
* For each level list the outermost passing station and its next
  neighbour, the connected passing prefix and its first miss, and
  the sum of quadrature weights of **all** passing stations. They
  can differ on a contiguous set and even more so across a gap.
  Counts are especially sensitive to short panels near a join.
* For 20B joint passage use the connected 0.020 front at the given
  marker, lifetime signed slip at least 10 nm and lifetime travel
  at least 1 µm. No reset at either observation origin. As in
  20B, observe the first outward station and linear interpolation
  at each marker in x. Use accepted endpoints for the primary time
  brackets. Record g separately, and check incident traces at an
  exact mesh-line contact as a sensitivity. These measurements
  prescribe neither a rupture law nor a change to the solve.
* As an additional observation, intersect the passing stations
  with the set of later births inside each bend. For these stations
  all signed slip and travel are fresh. Track the first overlap,
  the length by quadrature and the first and last actual stations.
  Reports of new sliding and of longitudinal advance can both be
  true before either front includes a new passing station.

## Resolution and time tests

The nominal mesh has 36 × 24 cells. The independent 48 × 32 system
rebuilds the Cartesian basis, constraint maps, surface operator, cut
intersections, reciprocal weights, station addresses and the relaxed
AT1 seed. On both grids sample \(0.2[1-(r/0.078125)^2]_+^2\)
at the physical Bernstein coefficient positions. Check the integrated
area of 0.375 m² and the zero-load obstacle residual. No phase,
permission or material state crosses grids. The support edge is a
discrete consequence of this seed and of which rays touch positive
cells. It need not equal the physical radius.

The nominal curved quadrature uses six Gauss points in strike
per panel and six along each normal span. Flats retain the original
eight and four. Break panels at mesh vertices projected on the guide,
and split normals at faces. A change to the curved Gauss order
also changes the material sample locations. Compare physical
positions, interpolation and integrated lengths, never station
numbers across grids. Regenerate the higher-order trajectory from
rest, with no interpolation of histories.

Every nested test takes full TR-BDF2 pairs ending at the original
g and e times. A nested endpoint can therefore be compared directly
with an original internal stage. When the solves independently
insert lows, score the exact common physical times only. Also
displace a clock by half a nominal interval in bounded windows and
nest **that** shifted partition. Restart a window using an endpoint
and its incoming internal stage, lower rows, permission and work.
Check that the unshifted baseline repeats the actual original states.
No accepted state is manufactured at an intermediate time.

The original traction test is a maximum absolute difference below
822 Pa. The original rate limit is \(10^{-8}\) m/s. The two
additional scores divide \(|\Delta V|\) by \(10^{-8}+\epsilon
\max(|V_1|,|V_2|)\) on seed stations only, with \(\epsilon=10^{-4}\)
and \(10^{-5}\). Everywhere else the absolute denominator remains.
Keep every station and both stages, including very low capacities.
Report instantaneous changes of active status and net increments
since the previous common observation. Count changes of motion
per coefficient between observations, including a pause and restart
that the endpoints alone would miss. A smooth span has no change
of row motion on either grid.

For jointly held rows use the gap divided by the smaller positive
margin, on both the solved and independently reconstructed rows.
A nonpositive tested margin fails. Also replace the entire post-seed
traction vector in each direction at fixed phase and displacement.
Use the reaction difference from
\(\Delta\tau(2\tau+\Delta\tau)\) and retain sign reversals.
The ratio limit is 0.5. None of these temporal or substitution
scores is used to relax a physical stopping criterion.

## Diagnosing a Newton cycle

The physical phase test uses every eligible coefficient and the
virgin gate. The last linear correction solves a subset. A row
removed during a pivot can have a large reaction even when the
printed norm for the correction is tiny. Record the worst free
reaction **before** the pivot and the rows whose status changes.
First change only the target list, repeating the accepted prefix.
A failed first pair publishes no step and preserves the complete
incoming pair.

For the 48 × 32 extension there is a separate, bounded test of
the initial iterate. Run the original predictor until its original
Newton limit. Let the last two pre-pivot trial corrections and
phase fields be `(u0,d0)` and `(u1,d1)`. Among rows free in both
trials with a sign change and nonzero movement, take the largest
reaction change divided by the row tolerance. Keep fixed the
parent, the stage time, the TR-BDF2 history base, the obstacle
and the permitted set. Test a new starting point

\[
 (u,d)=(u_0,d_0)+a\big((u_1,d_1)-(u_0,d_0)\big).
\]

Compare a half, the linear secant fraction and a scalar zero of
that one reaction along the line, obtained by Brent's method.
The zero is just a way to choose a guess. It does not set the
row's phase, its status, its reaction tolerance or a history.
Start a fresh pair and apply the usual Newton criterion, pivots,
gate, stage checks and work checks with no exception. At most
one new guess per failed proposal is attempted in the first
test. If g recovers and e separately fails, the second test
permits one guess per distinct stage. On that last attempt
recompute both stages from n with their respective initial
iterates. In that case the factor count of the intermediate
attempt appears once as retry work and once as failed work
in the guess table. Use block costs for totals.
The individual table lists failed and retry factorizations and
the scalar probe count. Block costs include both attempts.
There is no retry of this kind in ASPECT or in the nominal FE
runs.

## Separating clock error from history at the largest traction gap

Use the exact common endpoint at 40 µs following the two
independently located formations. Denote the accepted coarse and
nested parents there by \(p\) and \(q\). Each is a complete
physical restart with its own cumulative work. Write \(f_h(p)\)
for total signed resistance at a later shared observation on
the original schedule, and \(f_b(p)\) on the schedule with
each original g promoted to an endpoint. Evaluate

\[
 f_h(p)-f_b(q)
 = [f_h(p)-f_b(p)] + [f_b(p)-f_b(q)] .
\]

The first difference changes the local clock alone. The second
keeps that clock and varies the incoming history. This split
is ordered. It does not assign a causal effect to a particular
earlier grant. The baseline replay must reproduce the original
full physical pairs exactly. Check every shared observation,
repeat the bisection and displace the schedule by one half-step.
Select **both** sides of the guide, taking the union of all
stations with opposite rate signs or an absolute discrepancy
of at least 0.1 MPa in the original comparison. This selection
only localizes the anomaly. The complete error tests still
include every station.

For the signed constitutive evaluation at those stations, change
V first at fixed coarse age. Then change age at fixed nested V.
Verify both tractions from V and age directly. The work comparison
uses the actual station measures and differences of the cumulative
friction and radiation ledgers over the entire window. A large
traction gap cannot by itself establish a large work error.

## When the held-row comparison fails

Native acceptance and cross-solver agreement are different
tests. The prescribed-time comparison requires exactly equal
birth clocks, support and motion, the physical field and ledger
checks, consistent held signs, and all four half-margin ratios
below 0.5. A failure of either row comparison remains a failure
even when both physical solves pass. In the review package the
negative control must reproduce a failure on the recorded low
and tied row. Its records are excluded from the continued
trajectory. The independent check reconstructs both low and high
pairs from their real parents and the signed AT1 variation on
each tied row. It also repeats the traction substitutions and
the full comparison at the failed instant.

For the independent search give ASPECT the original 16 targets
from 27 to 29 µs. Let it veto, bracket and grant with its own
state. Compare all actual times before computing any gaps.
Test the common serialized prefix exactly and preserve unequal
clocks. Subsequently use this native restart with its own
material histories. At common times in the following interval
compute the field and work checks, the original error scores
and both motion masks. Keep the maximum birth-clock discrepancy
on every row. This is a separate-history comparison. It cannot
repair the failure at a prescribed time by substituting a more
favourable comparison.

## Resolving a small section compliance

For the largest relative native compliance residual, use the
stored pair and the *individual* native cut coordinates and
area weights. Reconstruct each normal segment on the same cell
edges at 65 digits. Sum \(C=\sum (w_z/J)R F/G\) at three orders.
When substituting the exported area per arclength \(w_z J\),
first form the line weight \((w_z J)R\). The additional \(R\)
in the compliance formula still applies. Substitute each local
coordinate separately, then the area, then all three together.
This distinguishes sensitivity to geometry rounding from
insufficient normal quadrature without fitting a correction.
