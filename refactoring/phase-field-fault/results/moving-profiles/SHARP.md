# Sharp 45° signed translation

## Result and scope

The solver accepted both 10 ms runs. Each original physical checker
exited **1**. The stress-recovery shell control exited **0** because it
requires the known failures. Four physical gates failed on each layout,
plus two component comparisons for MPI. The stationary positive, mirror
and same-duration veto controls passed before translation. The two
stateless dashpots had work defects below 2e−16 J/m. No gate changed.

| Observable | One rank | Two ranks | Frozen bound |
|---|---:|---:|---:|
| Incoming peak / support RMS, Pa | 184.125 / 35.625 | 184.125 / 35.625 | 600 / 200 |
| Rigid midpoint, Pa | **680.831** / 63.392 | **680.831** / 63.392 | 600 / 200 |
| Recovered endpoint at midpoint sites, Pa | **752.692** / 71.592 | **752.692** / 71.592 | 600 / 200 |
| Published endpoint, Pa | 504.174 / 70.059 | 504.174 / 70.059 | 600 / 200 |
| Knot slip, Pa m | **−17.653733** | **−17.653733** | −17.036185 ± .340724 |
| Knot Maxwell, Pa m | **17.664852** | **17.664852** | 17.036185 ± .340724 |
| Knot sum, Pa m | .011119 | .011119 | 0 ± .340724 |

## Clock, owners and replay

Start from `Simulator<2>::solve_coupled_fault_newton` in
`source/simulator/solver_schemes.cc`. It dispatches to
`GrowingFault::advance_step`. The Simulator owns attempts and acceptance.
In `source/material_model/phase_field_fault.cc`, `PhaseFieldFault`
prepares the parent through `prepare_stress_history_for_attempt`,
stages the second leg through `stage_transported_endpoint` and publishes
the private fields and `accept_endpoint` in `post_accept_timestep`.
Read `include/aspect/material_model/phase_field_fault/cohesive_curve_history.h`
and its paired implementation first. `CohesiveCurveHistory` owns the
accepted native tensor history, signed and absolute shear, vertex
slips and the pending trial. The material's resistance law holds the
accepted ages at 96 stations. The phase and physical stress DG fields
travel in the Simulator solution. The frozen phase choice excludes
spontaneous production. The prescribed curve translates with the rock.
At a veto the solved trial is discarded. A new duration rebuilds the
parent from the same accepted physical data.

1. `transport_accepted_to_midpoint` uses the accepted 6 m/s velocity
   over 5 ms. The DG SSPRK3 operator in `source/simulator/solver/dg_transport.cc`
   moves bounded Bernstein phase, Cartesian stress and the resolved
   $Z=A/F$ companion. The first 30 mm shift is .96 cell. $H$ here is
   excess compliance, $80\phi(1+\phi)/(1-\phi)^2$ to the input precision.
   The benchmark Python constant `run.H` is the **half-duration** $h$.
2. For every native point reconstruct the increment
   $\Delta Z=\Delta P_h Z+r_{\rm donor}-r_{\rm local}$, with residual
   $r=Z-P_h Z$. The receiving plane sees $2\Delta Z:P$.
   The code rescales the site's old Cartesian A by the ratio of fractions
   when supported, adds $F_1(2\Delta Z:P)P$, then limits $a/H$ to the
   global source interval. At an intact site start the reconstruction
   with zero local strain. On this plane $a=A_{yy}-A_{xx}$.
   `production/record.inc` records xx, yy, xy, with zz given by zero
   trace and the other components zero in plane strain. The independently
   computed Z, plane component and limiter correction accompany these
   values in `diagnostics/receivers.csv`. The loaded sample and maximum
   correction are included as well as the first and worst failures.
3. `CohesiveFaultSystem::gather_bulk_contributions` assembles local
   free rates and mobilities. `NodalCohesiveTransfer` sums them and
   solves $M V+K f=b$, $M f=Q(V)$ with the signed station law.
   `CohesiveMaxwell::response` evaluates the local midpoint.
   The pilot's rigid evaluation has zero gradient. The solved response
   includes the computed gradient. Both use $G=10^6$ Pa, $\eta=10^8$
   Pa s, $B=(1+hG/\eta)^{-1}$, fixed compression 3000 Pa and the
   prescribed station rule. The solved endpoint is reflected about
   the transported parent at these same sites.
4. `transport_trial_to_endpoint` projects the reflected stress onto DGQ2
   and moves it through the second 30 mm, again transporting the phase,
   resolved mobile increment and native remainder. Only acceptance
   publishes the endpoint. The private observer matched every original
   pilot CSV byte for byte within each layout.

## Where the discrepancy enters

`diagnostics/errors.csv` reports extrema separately in SI. The represented
initial phase, stress and a agree with the analytic source to 9.37e−17,
3.01e−11 Pa and 3.47e−17. The first significant error is already in
the **incoming DG translation**. The unbounded stress has 184.125 Pa
peak error. An unbounded replay of phase has peak error .00036825 and
minimum −.00012114, so simply disabling bounds is inadmissible.
Scaling each Bernstein polynomial about its mean to enforce its
subdivided hull amplifies the local error in a newly occupied cell.

| Native site | First over 600 Pa in x,y order | Largest rigid error |
|---|---:|---:|
| Global cell / point | 472_0: / 5 | 496_0: / 0 |
| x, y in m | .876055164, .342694836 | .876055164, .376055164 |
| Exact / free DG / bounded phase | .00355979 / .00347193 / .00177147 | same |
| Exact / computed parent, Pa | 4280.022 / 4236.090 | same |
| Exact / computed Z shear | −.00671539 / −.00660839 | −.00637063 / −.00626917 |
| Exact / computed a | −.00150094 / −.00082411 | −.00142388 / −.00078180 |
| Rate error, s⁻¹ | −.144225 | −.144960 |
| Rigid error, Pa | +677.158 | +680.831 |

In the strong-form replay of the first cell, the first substantial
bound correction occurs at substep 1, stage 3. The polynomial has
negative samples. The value at point 5 changes from 9.568e−6 to
1.845e−6 at fixed cell mean 4.369e−7. At substep 10, stage 3 it changes
from .00261821 to .00177147. Those values are mirrored at the worst
point. The two sites have different projected resistance. At the first
receiver local A is zero. The resolved increment is −.00660999, donor
remainder +.000001599 and local remainder zero. The arriving F is
.124706. Neither receiver triggers the **shear** limiter. That limiter
acts elsewhere on 164 incoming and 9 outgoing points above 1e−12.

Independently, `mobile.py` uses Legendre moments and the upwind weak
form. With moments $u_0,u_1,u_2$, incoming trace $l$ and right trace $r$,
the dimensionless Euler increment divided by Courant number is
$(l-r,3(2u_0-r-l),5(2u_1+l-r))$. Use the three SSPRK convex combinations,
a tensor Bernstein hull on sixteenths, and direct polynomial evaluation
of the degree-five native remainder at the departure. The second check
in `production/refine.py` differentiates the polynomial and lifts the
upwind jump. Both give the same bounded phase. On both actual legs and
layouts the largest discrete phase discrepancy is below 1.6e−16, native
a below 1.4e−16, stress projection below 1.82e−10 Pa, transported stress
below 4.4e−11 Pa and both slip inventories below 1.6e−16. The original
station and work checks still apply. The independent reconstruction
of reflected stress from published Q2 gradients, resolved plane and
signed accumulated shear differs by at most 8.53e−9 Pa.

## Interactions at identical receivers

`diagnostics/parents.csv` replaces phase P, resolved stress T and local
engineering strain A. Keep curve, rule, compression, seeded ages and
signed law fixed. The first column below holds the original rigid
traction and hence the entire station response fixed. The second
re-solves the identical 96-station balance for each parent with the
same incoming ages. Its trial rates and therefore midpoint ages may
change. This distinction accounts for the different all-exact peaks.

| Replaced | Frozen traction peak, Pa | Same law peak, Pa |
|---|---:|---:|
| None | 680.831 | 680.831 |
| P | 831.868 | 831.938 |
| T | 719.283 | 719.284 |
| PT | 854.041 | 854.113 |
| A | 483.234 | 482.909 |
| PA | 109.285 | 108.762 |
| TA | 458.241 | 457.914 |
| PTA | 1.9714 | .029477 |

Hybrids are sensitivities only. P and PT alone leave 1,194 loaded
intact points. For a compatible intervention, remultiply the mobile
result by exact receiving F before shear limiting. The same-law peak
falls to 142.84 Pa. Supplying exact mobile content on known support
but retaining the computed F leaves 669.71 Pa. Removing only the
shear limiter leaves 680.81 Pa. Thus the phase error and its effect
on a dominate this peak. The same calculation cannot identify a unique
physical law through a changing support.

## Force and refinement

At cell 457_0:, row 3856 the unit x bubble is $16u(1-u)v(1-v)$ in local
unit coordinates. Integrate $GBh q\,\partial_x b$ and
$-B t_n\,\partial_x b$ separately, splitting at Cartesian spline breaks
and $x+y=.03+.613+.197+\sqrt{2}s_i$. Check again by integrating
$-GBh b\,\partial_x q$, using the zero bubble trace. Orders 4, 6, 10
agree within 3e−13 Pa m. Direct order-six native evaluation with the
exact continuum rate gives −17.03618523 and +17.03618523 Pa m.
Re-solving with exact parents at native quadrature gives −17.03621689
and +17.03618523 Pa m. The remaining row is −3.17e−5 Pa m. Neither
the test gradient nor line integration explains the measured pair.

Refine **only** the incoming translation and rigid solve. Keep 5 ms,
30 mm, order six, physical lobes, line and RSF rule fixed. Crop to
$[.5,1.5]\times[.25,.75]$ m with zero content and the known background
stress outside. Check the original extrema, RMS and both forces against
the full production run before refining. The knot bubble changes
physical size with the grid. Recompute its split reference and 2%
budget at each size.

| Equivalent grid | Substeps | Peak phase error | Parent Pa | Peak a error | Rigid peak / RMS Pa | Absolute slip / Maxwell error vs budget, Pa m |
|---|---:|---:|---:|---:|---:|---:|
| 64 × 32 | 10 | .0017883 | 184.12 | .001101 | 680.83 / 63.39 | .618 / .629 vs .341 |
| 64 × 32 | 20 | .0017750 | 181.51 | .001092 | 676.03 / 63.06 | .635 / .622 vs .341 |
| 64 × 32 | 40 | .0017672 | 181.17 | .001088 | 672.52 / 62.87 | .637 / .622 vs .341 |
| 128 × 64 | 40 | .0001959 | 58.11 | .000120 | 77.98 / 9.59 | .265 / .216 vs .252 |
| 256 × 128 | 40 | .0000384 | 19.20 | .0000353 | 22.71 / 2.25 | .070 / .048 vs .099 |

At 128 the slip term still fails despite the low stress peak. The finest
row qualifies this **replay only**. No refined coupled recovery or rank
claim follows. Next compare a conservative, bounded translation
integrating upstream polynomials on shifted overlaps against the same
receiver and work gates, including exact transported phase and mobile
content as separate controls. Preserve mapped means and check new
support explicitly. There is no evidence for loosening a tolerance.

## Recovery, transport and energy

The nonzero equilibrium gradient changes the recovered endpoint. At
the worst site the solved rate error is −.15427 s⁻¹ and the reflected
stress error is +752.692 Pa. The stress projection alone changes
individual xx samples by up to 90.86 Pa. The maximum resolved error is
786.24 Pa after projection, 504.17 Pa after outgoing transport.
The published strain error reaches .001383. Each stored slip inventory
has .001594 maximum error against the exact translated trajectory.

`diagnostics/storage.csv` uses the native tensor norm including zz and
both off-diagonal entries. The independent AT1 calculation includes the
gradient, both internal traces, consistency fluxes and the penalty
$10(2+1)^2$ on each shared square-cell face. Use $G_c=26.6666666667$
J/m² and $\ell=.25$ m here. Below are one-rank inventories in J/m.

| Site | Bulk | Cohesive | Crack surface |
|---|---:|---:|---:|
| Accepted | 6.84263423 | .48905446 | .04587654 |
| Incoming | 6.84244859 | .48663700 | .04763756 |
| Reflected | 6.71771343 | .24966304 | .04763756 |
| Projected | 6.71771087 | .24966304 | .04763756 |
| Published | 6.71751473 | .25059524 | .05307062 |

Wall reactions do 1.60e−12 J/m, pressure contributes 1.17e−16, and
body and phase sources are zero. Native relaxation losses are .001249915
and .000015832, friction .360443367 and the constitutive step defect
−3.87e−12 J/m. Evaluate face storage flux at all SSPRK stages with
weights (1,1,4)/6. The only nonzero boundary content is background
stress. Inflow and outflow each carry .093759375 on the first leg.
On the second, inflow is .093759375 and outflow .093740626 J/m.
Subtract net inflow from inventory change. The stress projection costs
2.5654e−6 J/m. The two shear limiter changes are −.00138834 and
−.000004378 J/m. The remaining numerical transport changes including
the surface inventory are +.00054626 and +.00615475 J/m. These are
measured defects of translation. They have no assigned physical sink
or source. The imposed geometric profile would translate without any
surface change in the continuum.

## MPI and veto

Key every row by global cell and native point, verify the unique owner
against all four independently written shards and follow the same
receiver on each leg. Each of the two ranks owns 36,864 points.
The incoming observer records agree bit for bit between layouts.
`diagnostics/sums.csv` reconstructs each rank's first free load and
mobility from its own inputs before reduction. Both reductions equal
the sum of the parts on all 16 evaluations. The first global differences
from serial are 7.37e−18 m²/s in load and 1.06e−22 in mobility. The
rigid trial rate differs by 6.66e−16 s⁻¹. The linear solves take 59
and 60 Krylov iterations. Identical inputs exclude the incoming
transport as the cause of the MPI failures. The available evidence
does not isolate any one reduction as the cause of the solver
roundoff. Compare a common correction vector on both partitions
before changing any convergence criterion.

| MPI stage | zz peak Pa / violations | xy peak Pa / violations |
|---|---:|---:|
| Reflected native | 1.582e−8 / 9 | 3.192e−8 / 33 |
| DG projection | 1.527e−8 / 9 | 3.141e−8 / 33 |
| Published | 1.142e−8 / 6 | 2.595e−8 / 30 |

The original tolerance is 1e−8 Pa plus 3e−11 relative. First published
violations are cell 1_0: points 2 and 1 respectively. The largest are
points 12 and 23. Use `mpi.csv` for the intermediate tensor comparison
and `published-ranks.csv` for the frozen check.

The private plugin vetoed the solved 10 ms attempt and requested 5 ms.
Cap the clean run by end time only. The fixture uses maximum first
step to build the physical parent, which must remain 10 ms. Compare
the rejected input, both retried leg files, accepted points, returned
response, ages, vertices and work to the clean run. All matched exactly.
The vetoed trial was different. Both 5 ms solves took two corrections
and 118 Krylov iterations with final residual 3.11338e−16. The veto
case then finished the remaining 5 ms. Only the first accepted step
enters the retry comparison.
