# Displacement hold and stationary section returns

The discrete problem and units are those of the Stage 20A equations.
The domain is the full \(0.75\times0.50\) m Cartesian box. The supplied
guide is horizontal and traverses all columns. The following statements
also specify the additional tests made here.

## Time and load

The finite seed material provider supplies \(r=S_*/T\) in Pa/s,
\(T=8\,\mu s,\ S_*=82\) MPa, duration of hold and the entire ordered target
array. There is no body force or additional spatial load. The fixed
normal compression in the signed law is 6 MPa. The growth seed evaluates
\(S(t)=r\min(t,T)\) including preparation. The displacement is

\[
 u(t) = u_h(t) + S(t)(y,0)/G,\qquad G=(80/3)\ {\rm GPa}.
\]

The correction vanishes on all walls. Its Q2 coefficients and a pinned
Q1 pressure divided by \(G\) are stored at each equilibrium. For parent
time \(n\), end \(e\), \(h=(e-n)/2\), the midpoint \(m=n+h\) has

\[
 h v_m = u_{h,m}-u_{h,n}+h r_{ne}(y,0)/G,\qquad
 r_{ne}=r\ \ (e\le T),\quad r_{ne}=0\ \ (n\ge T).
\]

This is the exact first difference of the affine part on either
interval. Taking a slope avoids loss of precision when the subinterval
is short. The seed requires T among the targets. No attempted endpoint
beyond the current target is admitted. Every search probe belongs to
the same affine interval. S is evaluated independently at both stage
clocks. The input function in m/s is sampled at the physical midpoint
by the existing stage boundary mechanism. Each constrained value is
checked against the analytic lift with the original ramp as the scale
even at rest. The pressure pin remains zero. The output vector has
midpoint velocity and pressure and endpoint DG phase. Comparisons of
pressure fields use the physical Q1 mean shift.

## Equations held fixed

Use intact Q8 by Q8 terms in the mixed equations, with the deviatoric
elastic stress, Q1 incompressibility and physical shear correction
\(-G A\) integrated by the Q8 strike and Q4 transverse rules. For a
horizontal section write \(Z=\partial_y u_x+\partial_x u_y\),
\(H=m_d d(1+d)/(1-d)^2\) with the existing material calibration \(m_d\),
\(F=H/(1+H)\), \(A=F(Z-f/G)\), \(T_{xy}=G(Z-A)\),
\(\tau=T_{xy}-f\). With the actual split panel measure \(ds\) and
normal quadrature integral \(I\),

\[
 C=I(F)/G,\qquad U=I(A)=I(FZ)-Cf,\qquad U_m=U_n+hV_m,\quad U_e=U_n+2hV_m .
\]

The signed asinh friction resistance plus radiation uses the station
age at m. At time offset \(z\) its age is
\(\theta_n\exp(-kz)+\int_0^z\exp(-kq)\,dq\), \(k=|V_m|/D_c\).
A new station receives 1 s at its origin. The independent endpoint
equilibrium recovers f from the prescribed inventory. Its instantaneous
rate inverts the signed law at endpoint age. Travel increases by
\(2h|V_m|\), and the local variation accumulates the absolute changes
of A on the two legs separately. Compression stays prescribed. Neither
the affine component nor the reaction supplies the fault shear directly.

The AT1 SIP first variation includes the full jumps and both consistency
terms. Subtract the drive \(H'(d)\tau^2/(2G)\) with the DG test function.
Enforce the old phase as the midpoint lower obstacle and the midpoint
as the end obstacle, with \(d<1\), exterior rows fixed separately.
Preparation uses the disk obstacle. The online solve and offline
reconstruction independently test all admissible intact rows including
both traces. A bracket requires a low minimum in \([0,2\,10^{-9})\)
after mass normalization, a negative high and relative width below
\(2\,10^{-6}\). Intersect the two sets within \(10^{-12}\) of their
respective minimum. A repeated proposal recalculates the test at its
actual time. The grant supplies no history. The following accepted
positive pair adds one clock per new address, originating at the grant.
The original nominal target remains queued.

## Physical work

The shear lift gives \(Q=S|\Omega|-G\sum ds\,U\) in N, equivalent to J/m
per unit virtual shear strain. The wall increment in J/m is
\((S_e-S_n)(Q_n+Q_e)/(2G)\). Test Q by integrating stress against
the affine test and independent extensions of the same boundary motion,
also using a virtual 1 MPa increment at fixed displacement. Test the
cumulative wall work for exact constancy on the hold. Relative to rock,
spring and fracture storage \(E_b,E_s,E_d\), the signed defect is

\[
 D = W-\Delta(E_b+E_s+E_d)
     -\sum ds\,(f_m-\eta V_m)\Delta U-\sum ds\,\eta V_m\Delta U .
\]
Its independent polarization is
\[
 \sum ds\,[(f_n+f_e)/2-f_m]\Delta U
 +\sum ds\,I[\tau_n\tau_e(H_e-H_n)]/(2G)-\Delta E_d .
\]

The difference must be below \(10^{-9}\) J/m at each increment.
The signed sum of D and sum of absolute D measure temporal error
separately. The ledger counts each accepted pair once.

## Clocks, failure and publication

The provider requests the difference from the next indexed target.
When that difference rounds above the exact timestep cap, a capped
proposal can land a few units in the last place short. Differences
between adjacent positive clocks of comparable size are exact by
Sterbenz's lemma. Rounding a cap, adding it to the start, and rounding
the indexed target each cost at most one unit of the target clock.
Four units also cover crossing a binade boundary. On a capped proposal
with no physical release, no localization request and no consumed
target, repeat using target minus start. Require a strictly longer
duration and exact round trip. The shortfall bound has no effect on
the target order, grant conditions or physical minimum timestep.
The controller permits return to the nominal grid after a true short
event via the existing relative increase parameter.

ASPECT's ordinary failure strategy and repeat plugin implement bounded
halving for a recoverable solve failure, earlier midpoint loss or
overlap. A failure has no accepted material endpoint. The material
rebuilds each attempt from the prior accepted history. Only
post_accept_timestep publishes fields, clocks, permissions, cumulative
work and the next target together. Physical stops remain errors.
A ramp ending on its last target uses the original v1 signature.
The hold uses v2 with the corner time in addition to the rate,
physical seed, panel and quadrature data, station coordinates and
the complete schedule. The proposal clock in checkpoint metadata
can be ahead of the accepted time.

## A loss of precision in a phase correction

At 11.1875 µs in A, column 11 had just acquired positive phase on
the two sides of a DG face. Normal integration gives nearly parallel
border columns to free Bernstein functions with the same strike
factor as capacity tends to zero. The original direct solve satisfied
a small bordered residual but failed the condensed residual. Reusing
the factorization for three defect corrections left row 9950 at
\(4.632\,10^{-31}\) against a \(4.036\,10^{-35}\) norm budget.
Repeated time subdivision encountered the same cancellation.

Keep the Stage 20A row and column scales, fixed set, matrix and
acceptance tests. On failure only, group free phase columns whose
scaling is controlled by the station border and whose strike polynomial
and cell column coincide. Use the first as pivot p. In scaled variables
substitute \(z_p=y_p-\sum_{j\ne p}y_j\), \(z_j=y_j\) in that group.
Right multiplication replaces each nonpivot column by its difference
from the pivot. Form these differences before the matrix acts on the
correction. All equations and right-hand sides stay in their original
row coordinates, including the homogeneous border equation. The
condensed residual is therefore evaluated in the original test space
with the same norm budget. The transformation has determinant one.
Undo it before testing obstacle crossings and taking the Newton update.
No reflection or equality between traces is imposed. Fixed increments
on this route are zero and excluded from the change of variables.
The direct factorization or Krylov solver remains the existing one.
The direct solver can also retain the increment at higher precision
if the difference coordinates alone do not meet the residual limit.
Exhaustion of the available corrections propagates to the usual
collective rejection path.

## A bracket with no interior floating-point clock

The last primary slip permission falls only 66.93454013 ps after the
43.75 µs target. That interval spans 9,877,794,652 floating-point
time increments. It is a real interval. Near its end, the normalized
virgin reaction changes sign between adjacent representable times.
The converged low has a reaction of about \(4.60\,10^{-14}\) and
the next double gives \(-1.45\,10^{-14}\). No further bisection can
reach the optional numerical aim \(0\le a<8\,10^{-15}\) in this bracket.
In this case the search stops refining the time. The same physical
grant conditions apply, including a new low and high test on the
actual repeated proposal. A missing low, an inadequate physical
bracket or an empty tie intersection is still an error. The closely
spaced release and the capped-clock control exercise different paths.

## Sensitivity to the time of a grant

Compare two admissible integrations of the same equations. Their first
different duration ends on the two independently localized low clocks.
Hold the incoming state and release membership fixed, solve the two
outgoing increments to the shared target, then continue each solution
with common targets. For \(B=I(FZ)\), \(C>0\), the endpoint resistance
satisfies \(Cf=B-U\). The following difference is exact, including
both changes in the coefficients of the endpoint problem.

\[
 f_2-f_1 = \frac{B_2-B_1}{C_2}
           - f_1\frac{C_2-C_1}{C_2}
           - \frac{U_2-U_1}{C_2}.
\]

A minute change of inventory at small C can affect the recovered
resistance even with accurate slip. Evaluate each term using the two
separate solutions. A small remainder against the observed difference
locates the effect. It does not waive the original field comparison.

## Precision of the delivered linear increment

The first attempted outgoing midpoint after the last grant in A is
at 43.8125334673 µs. Exactly one free phase row in each new column
has its scale set by the station border. The two physical indices are
3953 and 4140. No pair shares a strike factor in the same column.
The earlier phase difference transformation has no work here. The
large terms in the residual after refinement are in the older, smooth
interior phase. The scaled free load has norm \(2.1995862\,10^{-22}\).
Even the norm of the scaled direction is about \(2.29\,10^{-17}\).
The original UMFPACK result failed the condensed test at
\(1.48502\,10^{-12}\) after three polishes. Repeated physical cutbacks
eventually exhausted ASPECT's retry budget.

For the rank-zero direct factorization write the assembled Jacobian
as \([K,B;C,I]\), where C in this paragraph denotes a border block.
For the stationary homogeneous fixed increments the checked residual
is \(g=r+(K-BC)z\) on the free set. Each polish solves the same
bordered equations with right-hand side \((-g,0)\), yielding the
physical part \(\delta z\). The initial solution and each individual
factor solve are in double precision. Ordinarily one stores
\(z\gets\mathrm{fl}_{64}(z+\delta z)\). A small correction to a
smooth mode can be lost in that sum. Repeating a solve with the
same accumulation produced no reliable reduction. SuperLU on the
exported matrix, independent of UMFPACK, reproduced a floor of
\(1.51\,10^{-12}\). Retaining the sum in long double gave
\(2.61\,10^{-15}\) on the first polish. A diagnostic trial with
columns summed along shared traces had a residual of about
\(1.03\,10^{-12}\) after mapping back to the original equations.
That trial does not meet the requested limit.

For a failed direct correction with no group of stiff phase columns,
keep the sum in the precision of the stationary field. Evaluate the
unmasked condensed residual using this same vector before broadcasting
it, undoing the existing diagonal scaling and applying the step.
All ranks have the complete stationary arrays on this conforming
grid. There is no cast back to double between the check and the
Newton update. The release factorization library, prescribed rows,
three-polish cap and \(8\,10^{-13}\) criterion are unchanged.
The first recovery took one polish with relative residual
\(2.75711\,10^{-15}\). The original, rejected direction remains in
the solver log. The two-rank Krylov method uses its existing correction
space. Transported and frozen problems still consume the ordinary
double-precision correction with hanging values distributed as before.

## Coexisting loss of precision

On the finer mesh a single linearization at the endpoint 42.375 µs
requires both operations. The badly separated columns describe the
section normal integral. Differencing them does not ensure that a
small subsequent correction to a smooth component is representable
in double precision. On a failed direct solve keep the original order
of operations. If a group exists, first try its column differences and
check the uncondensed border action in the original row coordinates.
If that fails the same condensed residual limit, retain the increment
with the existing extended-precision accumulation in the current
basis. Undo the column differences once, after this check. When there
is no group the direct retry uses extended precision in the original
coordinates. The distributed backend never enters the direct path.
A failed last direction triggers the existing bounded failure handling.
No previously successful correction invokes an additional solve.

## Reading the implementation

The normal call starts in Simulator's coupled fault Newton dispatch.
GrowingFault::advance_step selects the stationary cohesive system.
CohesiveFaultSystem::solve_stationary_growth calls Growth::attempt
and then Growth::balance_pair. StationaryBand::Seed owns the load and
its affine interval slope. StationaryGrowth owns the two equilibria,
irreversible history, pending permissions, work and accepted target
index. The checkpoint validator uses the same load as the solve.

~~~text
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/simulator/solver/stationary_growth.cc
source/material_model/phase_field_fault/stationary_growth.cc
source/simulator/solver/fault_stage_linear_solver.cc
~~~

The benchmark's FiniteSeed material provider supplies the physical
data. SeedLoading uses the ordinary time-stepping plugin's proposal
and repeat operations. A second time manager is unnecessary. The
existing boundary velocity function prescribes the constrained data
but cannot by itself specify the accepted lift, intermediate probe
loads or restart identity. The existing checkpoint and post-accept
hooks handle publication. The implementation changes only the example
and the branch's fault-specific code. No release Simulator control flow,
generic ASPECT assembly, elasticity model or solver default changed.

~~~text
benchmarks/growing_fault/finite_seed/loading.cc
benchmarks/growing_fault/finite_seed/seed.prm
benchmarks/growing_fault/finite_seed/hold.prm
~~~

For a schedule change, B alters the provider input without changing
the constitutive response or the Newton driver. C changes the box
repetitions alone. The normal direct and distributed linear routes
still consume caller-supplied prescribed rows. The direct refinement
uses a separate return type because a double distributed vector cannot
retain the small corrections. Only the conforming stationary caller
uses this operation. An ordinary transported or frozen correction
still follows its original hanging-node distribution path.
