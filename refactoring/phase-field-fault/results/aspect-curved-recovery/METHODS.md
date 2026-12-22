# What the recovery tests

The reference is the local 20C.10 experiment at
dab77b871ec49893bb1ee7956c43b94a3416d750. Its methods fix
the equations used here. All changes are private diagnostics.
The question is whether two independent pressure and displacement
solutions and two phase histories make the same decision about
advance after the walls stop. Agreement on advance has much less
content than pointwise convergence.

## One physical attempt

Retain Q2 displacement with zero correction on the walls, Q1
pressure and Bernstein DG2 phase with the original penalty and
AT1 surface variation. The factorization eliminates the lower-left
pressure coordinate. For the physical residual recover nodal
pressure in Pa with its volume mean removed, then check every
divergence row including the one omitted from the solve. On the
0.75 × 0.50 m box hold the affine lift at \(S/G\), \(S=82\)
MPa after 8 µs. All three wall velocities in every hold pair
are zero. The pressure convention, shear modulus \(G=80/3\)
GPa, length \(\ell=62.5\) mm, frictional compression 6 MPa,
\(D_c=1\) µm, radial obstacle and prescribed guide are
unchanged. Use the same cuts, including all sections with
positive compliance no matter how small.

Write \(R=J^{-2}\), \(I(a)=\sum_z w_z a/J\), and
\(F=H/(1+H)\) using the 20C.10 degradation law. Section
slip in metres is \(U=D-Cf\), with \(D=I(FZ)\),
\(C=I(FR)/G\) in m/Pa and \(Z\) the projected total shear
strain. \(f\) is signed friction plus radiation in Pa. The
weak displacement equation subtracts the shear contribution
of \(A=F(Z-Rf/G)\) from the elastic force. The phase row
in J/m is the AT1 variation minus
\(\sum w_s w_z J N_i H'(d) [G(Z-A)-Rf]^2/(2G)\).
All reductions use physical arclength weights \(w_s\).

At each accepted endpoint n, keep the entire incoming pair,
all section identities and birth times, the work and cumulative
local variation, and the pending permission. For an interval
\(\Delta t\), solve at \(g=n+(2-\sqrt{2})\Delta t\) and
\(e=n+\Delta t\). Use the original TR-BDF2 weights
\(\alpha=1-1/\sqrt{2}\), \(\beta=1/(2\sqrt{2})\).
Multiply \((\alpha,\alpha)\) on n and g or
\((\beta,\beta,\alpha)\) on n, g and e by \(\Delta t\).
Integrate \(V, |V|, 1-|V|\theta/D_c\) for signed slip,
travel and age. The same weights apply to each loss power.
Use the original right limits of zero rate and one second
of age at birth. No history exists at zero compliance.

At either stage the phase lower bound is the preceding
physical phase, so \(d_n\le d_g\le d_e<1\). A held row must
have a nonnegative reaction up to its local tolerance. A
moving row must have zero reaction to that tolerance. The
virgin sign test remains strict. A negative virgin margin
vetoes the proposal. Locate the two-sided event bracket
from n and grant sections using the original tied rows.
Publish only a complete, physically checked pair. Verify
the power identity including the signed obstacle and numerical
terms at g and e. Update the cumulative ledger only at e.

## Numerical path under test

The continuation and station return are the earlier FE
experiment's `Continuation.advance` and `Coupled.trial`.
`ObservedNewton` instruments the existing predictor, pivot
and direct constrained corrections. Record signed restricted
reactions before changes from the preceding free set, before
the stiff-ray pivot, and before removing rows that would
cross the obstacle. Preserve the pre-pivot maximum and the
two designated row and section histories independently.
Full uncondensed checks after the solve include all virgin
rows, even those outside the restricted Newton operator.

Run the original solve to the original 60-iteration limit.
Check the alternating free sets over the last four iterates.
Among rows free in both of the last two iterates, changing
in d and bracketing zero, select the largest reaction change
in local tolerance units. On the segment between the two
mixed fields and phase vectors, recompute the signed row
with a fixed stage history base and solve for its zero by
Brent's method. The two fields are guesses. The scalar
zero has no role in the physical convergence test.

On the two late failures the old scalar start alone cycles
again. In the safeguarded experiment, try up to twelve
corrections before handing the candidate to a **fresh**
coupled pair. Reuse the same bordered mixed correction with
the actual phase tangent and the same constrained pivots.
The initial-guess merit is the maximum of the mixed defect
divided by \(2\,10^{-18}\) and the phase defect divided by
each row's existing tolerance. Use the absolute reaction
on moving rows and the negative part on held rows. Count
every permitted row even after a pivot. Test successive
halvings from one through \(2^{-16}\) for strict decrease
with \(d_\mathrm{lower}\le d<1\). Stop at the first failed
search, a merit below 0.5, or the iteration cap. These are
bounds on guess construction only. Neither descent nor
a small merit accepts the stage. A pair is allowed at most
one new guess per distinct stage. Rebuild g before retrying
e. Count seed factorizations with all other factorizations,
record scalar probes, trial step lengths and failed searches
separately, and retain the actual alternating iterates.

One diagnostic control on a stalled incoming-field start
uses all classified free rows for the initial search direction,
including rows sharing stiff rays. This changes only the
candidate initial guess. It still reassembles after each
bound crossing and uses the same merit and search limits. The
fresh two-stage solve still applies every original pivot.

The independent challenges use the incoming mixed and phase
fields at both stages, or reverse the segment and choose a
different bracketed row where available. On a pair without
a cycle all predictor modes use the same equations. No
permission, active set, rate, friction or age is copied from
a rejected proposal. Compare the complete accepted pair,
pending keys, cumulative work totals, section work arrays and
all stage records in separate cold and forced-veto processes.

## What can be compared

A change of the initial fields at the *same* parent and requested
time leaves the discrete problem unchanged. Compare both stages,
including individual virgin signs and ties, changing phase rows,
absolute signed stress components, pointwise history and each
material ledger. The stopping test still belongs to the 20C.10
solver. Require the reassembled momentum and divergence
maxima below \(10^{-13}\) in the original scaled mixed units,
the pressure mean below \(10^{-5}\) Pa, phase projection below
\(5\,10^{-10}\), and solved-to-rebuilt normalized row difference
below \(10^{-12}\). The slip, travel and inventory limits are
\(10^{-15}\) m, age \(10^{-13}\) s, the signed law \(10^{-4}\) Pa,
the relative section equation \(10^{-11}\), and the energy
identity \(10^{-9}\) J/m. These physical tests apply on top of
the restricted Newton convergence test. The safeguarded step
is a candidate for a diagnostic retry
on that reference FE implementation. This experiment gives no
general convergence or uniqueness theorem.

A change of partition changes both the history base and the
irreversible lower bound of later stages. Preserve these changes.
Record every common binary time, including a g on one clock matched
to e on the other. Do not interpolate time or equate independently
inserted events. Distinguish the last increment at each clock from
the net change over a shared span. Count row switches inside that
span. The same 27 target times after 40.625 µs apply to all five
histories. From that point on each history localizes its own new
permissions.

The physical tests, including the signed law, uncondensed mixed
equations, boundary resultants, section return, raw and rebuilt
KKT ratios, are those of the pinned private FE experiment. The law
uses \(H=2GK_f d(1+d)/(c^2(1-d)^2)\) with \(K_f=60\) kPa,
\(c=85\) MPa and \(G_c=10^4\) J/m² in AT1. The radiation coefficient
is 4,203,173.4 Pa s/m. Add \(\sigma a\,\mathrm{asinh}
[(V/(2 V_0))\exp((0.75+b\log(V_0\theta/D_c))/a)]\)
to radiation traction, using \(a=0.0137\), \(b=0.0156\) and
\(V_0=1\) µm/s. Check the mixed residual below
\(2\,10^{-18}\), the pre-pivot free phase ratio below 0.96,
and both physical KKT ratios below 1. A virgin sign failure
vetoes an otherwise converged pair. Require the original common
tied set within \(10^{-12}\) on mass-normalized rows and the low
margin to exceed the solved-to-rebuilt spread. The low/high width
must be below \(2\,10^{-6}\) of the proposed duration.
`recheck.py` forms the veto set again from the cell-to-section
incidence and uses the upstream experiment's independent Cartesian
reassembly. `prefix.py` compares signed pre-pivot changes against
the earlier saved failures. At e it obtains the failed regular
pair's g mask from the repeated identical e obstacle. The failed
trial never contributed a g observation to the accepted records.

The inherited accuracy comparisons are distinct from these
admissibility tests. Keep the 822 Pa traction test, the
\(10^{-8}\) m/s rate test, both seed-only variants, the 1 ns
birth-time comparison and the half-margin tests. For positive
held values x and y the diagnostic is \(|x-y|/\min(x,y)\).
Nonpositive denominators fail. Test both assembled versions
and replace the post-seed forces alone in each phase equation.
Track changes in the actual motion, eligible keys and passages.
Report failures even when the following decisions agree.

For an additional relative-rate diagnostic take the larger
absolute rate at each key as scale, with zero discrepancy for two
zero rates. Quote both the pointwise maximum and
\(\sum w_s|\Delta V|/\sum w_s\max(|V_A|,|V_B|)\).
Use the entire fault, the bends, and sections with 10 nm or 1 µm
of fresh travel on **both** paths. Report the support length.
These subsets do not affect a solve or the absolute tests.

## Spatial observations

Follow the independent runs on the same prescribed curve in
the 0.75 by 0.50 m specimen. Its slope on either bend is
\(1.28z^2(1-z)^2\) for \(z=(|x|-1.5\ell)/(2.5\ell)\)
between 0 and 1, zero elsewhere. Count physical lengths by
arclength, including the Jacobian of this graph. The seed radius
is 78.125 mm. Cell widths are 20.833333 and 15.625 mm. Retain
the two six-point quadrature choices of the original experiment.
The quadrature nodes and material keys change with this mesh.
The spatial test compares the resulting discretizations, without
separating all three sources of error. The 48 × 32 nominal and
nested histories have their own ramp and hold parents at 13 µs.

For each side take the first loss of the connected component
from the origin along the guide and along the transverse axis.
Use thresholds 0.010, 0.0125, 0.015, 0.0175 and 0.020. Test
both incident face traces, including the isolated pieces at joins.
Continue neither across a gap nor through isolated islands. The
reported radius is one-sided. `faces.csv.gz` stores the separate
transverse traces at x = 0 and every incident marker value.
The 20B joint test retains the 0.020 reach, positive signed slip
of at least 10 nm and cumulative travel of at least 1 µm at each
fixed Cartesian abscissa. Report the outward sample and linear
interpolation between the two bracketing stations in x. Also
test whether the minimum incident phase itself reaches threshold
at a DG face. Use endpoint brackets for passage. Check the
intervening g samples separately. Fresh travel and frictional
work start at the stop for existing material or at subsequent
birth. Count later-born bend sections with their own lengths
and histories on each side.

An eligibility jump is the total weight of **new** keys granted
at the low of a localized bracket on one side. Check it against
the exact keys consumed at g of the subsequent pair. Keep that
jump separate from the change in connected arclength, point slip
or an event at a fixed physical marker. Evaluate specimen and bend
peak |V| on every accepted stage. Divide the full pair losses by
its actual duration and place the mean power at the interval
centre. The peak diagnostic uses strict local maxima on the
recorded samples. A ±0.25 µs neighborhood is a descriptive
window of two nominal late steps on either side. Record the
closest peak separately. Examine fixed-station records and the
actual newly permitted keys through the next 0.25, 1 and 2 µs
and at the final endpoint. Short records are right-censored.

## Independent challenges

* Recompute the signed phase coefficients and the other Cartesian
  equations in the failure windows from the saved physical fields.
  Check exact restart equivalence of the two older 48 × 32
  scalar experiments, including the trial factors on each side
  of a failed stage. Distinguish the split-clock result at
  11.30 µs from a new start on the original request.
* On sections 287 and 2084 form the two section moments C and D
  directly from the tensor-product Q2 derivatives and Bernstein
  phase restriction, using the old high-precision chart for
  cell subdivision. Use 65 digits and round the stored solution
  into that arithmetic exactly. Rebuild the two TR-BDF2 bases
  from the actual previous endpoint and g. At fixed displacement
  and damage bisect the signed equation
  \(U_*+\alpha\Delta t V+C f(V,\theta(V))-D=0\).
  Record interval width, residual and traction. Repeat the
  transverse rule at order 12 as a sensitivity diagnostic only.
  This test uses the original discrete field, including its
  rounding error. It cannot establish the uniqueness of that
  coupled field.
* Independently predict each jump without a cell-to-station
  incidence table. At absolute Cartesian ordinate y, the x
  coordinate of a normal from foot q is
  \(q-H'(q)(y-H(q))\), where H here denotes the signed height
  of the guide. This increases strictly in q in the specimen.
  At fixed q it is affine in y. The minimum and maximum feet
  over a cell therefore occur at corners. Project the four
  corners, take their interval, form the union with the preceding
  coverage and subtract the old union. Compare all keys and the
  physical length from this construction with each permission.
  The initial cover uses the cells with a nonzero phase at
  8 µs. Later additions use only the cells of the tied rows.
* A separate readback imports no solver or earlier measurement
  module. It reconstructs stored floating-point values and both
  clocks. It verifies the physical restrictions by Chebyshev
  interpolation at interior points on each smooth guide piece,
  then brackets roots between derivative zeros. This avoids
  borrowing the original polynomial coefficient calculations.
  At faces it evaluates every incident DG value. Test the
  markers at every endpoint and the contours at passage, event
  and block endpoints. Check the age, signed rate, travel,
  friction, radiation and station losses with the two-step
  BDF equation at e. Check the telescoping energy balance.
  A separate check of the actual work quadrature remains
  necessary because the raw balance includes the numerical
  defect by definition.

## Independent clocks at a grant

Match the entire set of new keys on each side and the tied
phase rows. Compare event times only on an identical spatial
grid. For brackets \([l_A,h_A]\) and \([l_B,h_B]\) the possible
difference B minus A lies in \([l_B-h_A,h_B-l_A]\), conditional
on these two trajectories. Record each width in seconds and
the difference of lows. This localizes a discrete sign change.
It does not bound the integration error of either history. The
ratio of independently located low margins describes how close
each search ended to zero. Use the common-time accuracy test
only where the two time arguments actually match.

The rate tables distinguish the full guide from
\(1.5\ell<|x|<4\ell\) and from the two fresh-travel subsets.
Straight guide extensions beyond 4ℓ have zero compliance across
the recorded histories. Their geometric weights are excluded
from the bend length. Test this directly on the full live set.
