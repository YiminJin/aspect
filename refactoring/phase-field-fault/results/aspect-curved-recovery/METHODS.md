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
pressure with the original point gauge, Bernstein DG2 phase
with the original penalty and AT1 surface variation. On the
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

The independent challenges use the incoming mixed and phase
fields at both stages, or reverse the segment and choose a
different bracketed row where available. On a pair without
a cycle all predictor modes use the same equations. No
permission, active set, rate, friction or age is copied from
a rejected proposal. Compare the complete accepted pair,
pending keys, cumulative work totals, section work arrays and
all stage records in separate cold and forced-veto processes.
