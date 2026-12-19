# Discrete problem and measurements

## Accepted state and units

Use the same ordinary straight-guide, stationary elastic experiment as
20B.2. The initial ramp ended at 8 µs. Every window holds the prescribed
shear at 82 MPa with zero boundary velocity. The geometry, intact Q2/Q1
mixed equations, discontinuous quadratic Bernstein phase, AT1 functional,
penalty and both fluxes, quadrature and material constants are unchanged.
The 36 × 24 mesh has 304 possible material stations and 29,184 section
samples. Distances are in m, times in s, work per unit out-of-plane
length in J/m, and stresses in Pa. Connected lengths use
\(\ell=0.0625\) m. Section indices start at zero.

A parent includes the endpoint fields, phase obstacle, material identities,
origins, resistance, signed slip \(U\), travel, local history and age, plus
the target cursor and pending permissions. The checkpoint metadata's time
is the next proposal. The material payload holds the actual physical
endpoint. Verify both and the full target vector before choosing a restart.
The independent state is the full-plane FE solver's corresponding saved
state. Both codes use the same discretization and separate accepted fields.
All changes of timestep **within** a code use the very same starting state.

For \(h=\Delta t/2\), \(H=m d(1+d)/(1-d)^2,\ F=H/(1+H)\),
engineering shear strain \(Z\), and section integral \(I\) in m, write
\(B=I(FZ), C=I(F)/G\). At a live station \(C>0\). The two equilibria obey

\[
 h V_m+C_m f(V_m,\theta_m)=B_m-U_n,\qquad
 U_e=U_n+2hV_m,\qquad f_e=(B_e-U_e)/C_e .
\]

The signed resistance includes radiation,
\(f=Na\,\mathrm{asinh}(V \exp[(0.75+b\ln\theta)/a]/(2\,10^{-6}))+\eta V\)
with numerical inputs in SI, \(N=6\) MPa, \(a=0.0137,\ b=0.0156\),
\(\eta=4203173.4\) Pa s/m. For \(q=|V_m|/D_c,\ D_c=1\) µm,
\(\theta(s)=\theta_n e^{-qs}+\int_0^s e^{-qx}\,dx\) at \(s=h,2h\).
The limit at zero rate is \(\theta_n+s\). Travel advances by \(2h|V_m|\).
Endpoint velocity is the inverse-law diagnostic. Slip integration uses
the midpoint velocity. The local strain is \(A=F(Z-f/G)\), bulk shear
\(T=G(Z-A)\), spring shear \(\tau=T-f\).

At each stage the mass-normalized residual is

\[
 r_i=\left(\partial_i E_{\rm AT1}^{\rm DG}
 -\int N_i H'(d)\tau^2/(2G)\,d\Omega\right)/M_i .
\]

The obstacles are \(d_n\le d_m\le d_e\le1\). On an interior coefficient
the residual is zero for motion and nonnegative at the lower obstacle,
within the original physical tolerances. The upper obstacle is inactive
here. An unformed column is held intact until entry. Its surface term
is one plus both consistency fluxes and the trace penalty. Off-column
entries isolate the neighboring variation. Once a column forms, same-column
terms also contribute. No computed residual is adjusted.

## From proposal to publication

ASPECT calls the coupled stationary growth solve for each proposal.
`Growth::attempt` solves both stages. On loss of intact admissibility
it finds a low and a high, intersects the sets within \(10^{-12}\) of
each minimum, and returns a retry duration. `SeedLoading` requests a
repeat. The existing test cap can request an earlier endpoint, including
a repeat of the first proposal already in a checkpoint. The original
target stays queued. The Simulator requests the material handoff through
`post_accept_timestep` only on acceptance. `CohesiveCurveHistory::accept_endpoint`
rejects a pending retry and moves converged state once. A grant is a
permission at the accepted low. The next positive pair adds the new
stations at that origin with initial age 1 s. Rejected trials do not
charge work, consume a permission or change a bound on the accepted state.

First read the state contract and the search implementation. The following
files also locate the Simulator handoff, material owner, scheduler and
test-only cap.

~~~text
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/simulator/solver/stationary_growth.cc
source/simulator/core.cc
source/material_model/phase_field_fault.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
benchmarks/growing_fault/finite_seed/loading.cc
refactoring/phase-field-fault/results/aspect-endpoint-resolution/partition.cc
~~~

## Solved interior bounds

Only the private diagnostic executable changes the retry request. First run
the ordinary search and check both probes. From the identical parent solve
both again. Given normalized minima \(a\ge0>b\) at \(\ell_t,r_t\), aim
for \(a_*=10^{-13}\). If \(a<a_*/2\), evaluate

\[
 t_*=\min\left(\mathrm{nextafter}(\ell_t,t_n),
       \mathrm{fl}\left[\ell_t-(a_*-a)(r_t-\ell_t)/(a-b)\right]\right).
\]

Otherwise reuse the clock. **Solve** at that representable time, require
an admissible midpoint and \(a_*/2\le r_{\min}<2\,10^{-9}\), and check
the original negative high and ties. Require the width divided by the
attempted interval to be below \(2\,10^{-6}\). The Simulator's fresh
attempt re-solves the low and reissues a negative high up to \(10^{-6}\)
of the queued remaining interval later. Apply the same width limit using
that queued interval for the reissue. Compare the repeated fields as
numbers, excluding arbitrary padding of extended-precision values.
There is no fallback that would accept an inconsistent sign.

At each late-entry probe four evaluations use the **same** physical
state. Read the native row, assemble the independent FE row, integrate
the Q2 polynomial with rational moments on an intact column, and sample
that polynomial using the exported cut coordinates and weights. The last
two use the existing polynomial check. A tie tests proximity to a minimum.
Only the minimum must turn negative on the high side. This distinction
matters when the gap is a few floating-point spacings. The spread among
evaluations and repeat differences estimates numerical uncertainty for
these rows. It cannot bound errors on arbitrary new geometry.

## Independent local control

The independent solver uses the original free search, including the
positive-pair constraint. It targets \(2\,10^{-15}\) in normalized
reaction and a gap of at most \(5\,10^{-18}\) s or adjacent clocks.
It repeats the low from its own parent. The independent controller does
not use the diagnostic ASPECT search.

Start each comparison with no pending permission. A path takes one, two or
four equal proposed subintervals. At an earlier permission it processes
the grant and integrates the remainder to the queued target, with all
subsequent history private to that path. Require an identical endpoint
clock, live set and ordered groups of columns. A mismatch rejects the
trial even in the decision-only control. The continuous controller checks
the frozen tolerances in the selection record. The event indicator is
evaluated on **every** attempt. The phase maximum spans the initially
unformed columns and their adjacent columns. The surface and total
reaction maxima include all initially unformed interior rows. The spring
stress and signed increment comparisons use every station live on both
paths. A missing station has no assigned age, velocity or resistance.
The absolute slip floor protects near-zero increments. Report changes
of lower masks separately, including the actual endpoint motion on rows
that differ. A mask can change when motion is extremely small.

Every test logs the branch timings, estimates, decisions and costs.
Every rejection starts from the same parent. Check the in-memory field
hash before and after each path. Save the selected state and ledger only
after the decision. A clean independent run bypasses all estimator trials
and checks every saved array, including masks, queue and high, plus the
complete audit, event and search tables. Counts and timers are excluded
from physical equality. ASPECT replays absolute proposed times selected
offline. It searches for permissions itself. No ASPECT estimator cost
is measured here.

## Error and cost definitions

* The fine grid uses 3.90625 ns throughout each window. The shifted grid
  uses half steps at both ends of **each nominal interval** and full steps
  inside. Both keep all nominal times. Comparisons at the nominal targets
  use actual endpoints. The two-reference envelope is a sensitivity
  measure, with no extrapolation across active-set changes.
* The slip score is \(100(U_e-U_n-\Delta U_{\rm ref})/|\Delta U_{\rm ref}|\).
  Use station 231 in the early windows and 64 in the late windows.
  The merged comparison gives signed errors against both references.
  The engineering test uses the larger absolute value for each observable.
  The quiet interval has no slip or time score. Peak and terminal changes
  of the other fields use the uniform fine grid. A peak scans nominal
  endpoints and every applicable station, sample or row. The terminal
  value measures what remains at the last endpoint. It need not have
  the same maximizing location. The other-station extrema exclude the
  focus and its reflected partner.
* Track connected lengths from the center along both directions of the
  guide and transverse axis at \(d=0.020,0.002\). At 2.25, 2.50 and
  2.75 lengths \(\ell\), test the 0.020 connected trace, signed slip
  at least 0.01 µm and travel at least 1 µm simultaneously. Keep fixed
  interpolation and the first outward station separate. The observations
  in these windows cannot identify a passage outside them.
* One pair evaluation solves a coupled midpoint and endpoint. An accepted
  grid costs one per accepted piece plus one discarded overshoot per
  entry and the search probes. Add all unselected paths at every
  controller decision, including trials at accepted decisions. A rejected
  **decision** is distinct from a discarded path or a physical search
  retry. Wall time for independent integration includes its physical
  audits. Discarded-path timers cover branch execution, with initialization
  and bookkeeping left in the total. Native attempt timers include direct
  solves and all rejected attempts. Launch-to-exit time and peak resident
  memory are also recorded. Corrections in the two implementations need
  not have the same cost.
