# Experiment and observations

All changes are private. The numerical specification is the Stage 18B
derivation with the direct surface residual and sparse bordered correction
from 18C. The following files are the active equation references.

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
refactoring/phase-field-fault/results/directional-seed-growth/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/RETURN.md
~~~

## State, loads and ownership

The calculation is quasistatic plane strain. Use the reflected quadrant
of a rectangle with prescribed affine displacement $(Sr/G,0)$ on its
outer walls, strike s and normal r. S is nominal shear in the intact
twin. $S=S_{\max}\min(t/T,1)$, followed by 32 µs at fixed displacement.
N is the prescribed positive compression in signed friction. Half-box
sizes, seed lengths and all reported contours are in units of
$\ell=.0625$ m. Keep $G=80/3$ GPa, $G_c=10$ kJ/m², AT1 with $c_0=8/3$,
$K_f=3G_c/(8\ell)$, cohesion 85 MPa, $D_c=1$ µm, $a=.0137$, $b=.0156$,
$\mu_0=.75$, $V_0=1$ µm/s and $\eta=4203173.4$ Pa s/m.

Use Q2 displacement and Q1 pressure corrections with odd pressure
symmetries, Bernstein DGQ2 phase, 8 strike by 4 normal Gauss points
per cell for the evolving integrals, and the same stationary labels.
Grid n has n cells per ℓ in both directions. Grid 4s adds two strike
cells over the original half-width. The preparation obstacle on control
points is $.20[1-(r^2+\max(|s|-a_s,0)^2)/(1.25\ell)^2]_+^2$.
Use $a_s=0$ for disks and $2\ell$ for the long seed. Relax the AT1
obstacle at zero time and shear, then retain the relaxed coefficients
as the first lower bound. Existing sections start with age 1 s and zero
inventories. A section first formed after a localized crossing receives
age 1 s at the right side of that crossing. Zero age denotes absence.

In the private advance loop, Case owns the physical schedule and identity.
Plane owns the relaxed obstacle and the original surface rows. Bordered
uses the retained two-stage System with sparse LU. A trial rebuilds
physical history from State. With $Z=S/G+Bq$ and full normal integral
$I=2\int_{r\ge0}$, local L uses $H=(2GK_f/(85\,\mathrm{MPa})^2)
d(1+d)/(1-d)^2$, $F=H/(1+H)$, $A=F(Z-f/G)$, $U=IA$ and
$\tau=(GZ-f)/(1+H)$. A in this equation is inelastic shear.
At each stage solve mixed equilibrium $Kq=B^T W A$ with quadrant
weights W, and the irreversible complementary rows

$$0\le d-d_{\mathrm{previous}}\ \perp\
\Gamma_Q'-P^T W H'(Pd)\tau^2/(2G)\ge0.$$

Here P evaluates the coefficient field. Use $Pd$ in all point laws.
The endpoint bound is the solved midpoint. Keep the same symmetric
interior penalty including both consistency terms. At the midpoint
solve $hV_m+(IF_m/G)f_m=I(F_mZ_m)-U_n$, $h=\Delta t/2$,
with the exact age at h and signed A including radiation. The endpoint
solves compatibility with $U_n+2hV_m$ and updated coefficients.
The endpoint speed inverts friction at the endpoint age. Only the
midpoint speed advances slip, travel and the clock. At each stage record
also the absolute local change in A since the preceding stage.

The full-slab energies and both evaluations of the work defect are
those of 18B. Tabulate bulk elastic energy, recoverable shear
$\int I(H\tau^2)/(2G)\,ds$, global AT1 relative to preparation, wall
input and the positive midpoint friction and radiation channels in J/m.
On a hold the input vanishes exactly. Energy closure checks the algebra.
The defect itself includes quadrature and phase evolution.

## Stepping and recovery

The key is T in µs, grid n, peak MPa, compression MPa, time refinement,
width, height, extra strike cells, straight half-length and hold in µs.
The checkpoint also stores the disk parameters and schedule identity.
Use SI times and fields internally. The queue splits at T. The first
two ramps use the old below-7 MPa refinement based on each nominal
interval's left load. On longer ramps split explicitly at 7 MPa, use
uniform grids within each panel of PLAN, rounding the number of intervals
up before global halving. Retain the old 8 µs histories only after checking
the prepared case, 16 µs parent join, physical clocks, both stages and
original gates. Their original solver and step counts are documented in
18B and 18C. The fresh 8 µs reproduction uses direct rows throughout.

For $X=(f-\eta V)/(Na)$ record $|X_m-X_n|+|X_e-X_m|$ at all stations
and separately on previously formed stations traveling at least 1 nm
this step. On steps above the nominal late ceiling of .25 µs divided
by refinement, bisect for a moving-station excursion above 1. This
numerical trigger is a cost choice for slow loading. Newly formed and
microscopic stations remain in the recorded maxima and every physical
test. Reject any half-step traveling more than .43 state distances or
any other failed physical gate under the original tolerances. Clocks
refine independently of the nonlinear iteration. The guard challenge
uses a separate diagnostic entry point.

On a crossing of the minimum originally intact row use the constrained
parent to bracket the first release. Retain both sides, publishing the
admissible side and one pending column. If another release threatens on
the first outgoing step, subdivide with the first release still pending.
Record both the rejected proposal when available and the new queue.
Only the latter, with the unchanged parent and pending column, is suitable
for resuming a subdivision. A failed physical audit preserves both native
states and terminates the comparison. No solver step is accepted from
the postprocessor. Replay the moving free rows and the entry probes by
independent Bernstein moments and extrapolated re-equilibrated energy
differences. Repeat sign tests at a distance .001 of the original interval
to distinguish contact roundoff from a wrong direction.

## Observations

At each accepted endpoint use the first connected component at the origin
on each axis, stopping at a jump below the level or the first open gap
within a quadratic. At faces a target requires both traces. Cross-check
the strike root by polynomial roots, and count 4-connected components on
2D samples including both sides of each DG face with 8 and 16 subintervals
per cell at reported snapshots. Also check the support cells at every
stage. Sampling finite superlevels is a resolution check. It cannot
exclude a sub-sample island. Formation uses the actual pending-release
clock, reported with the first positive bracket. For slip and travel use
the first station on or to the right of a target. For fixed coordinates
use linear interpolation between two live neighbors, with reflection at
zero. There is no motion of the labels. For phase increase $g=d-d_0$
report $\int s^2g/\int r^2g$ and its mass fraction at $|s|$ beyond
the relaxed support. The reference for g is the relaxed obstacle.

Bracket the **first** near-axis station's increasing signed slip. Report
its load and branch. Interpolate coefficients and section data, including
the already evaluated storage density, linearly in that bracket. Re-solve
one milestone with a shortened step from the same native parent. Age
comparisons require clocks at both ends on both paths. Compare full-slab
absolute weighted norms and maxima, and divide L2 differences by the norm
of the second field for relative errors. For new sections restrict to
$|s|$ beyond the prepared end, including zero extensions of slip and
storage. Use both normal traces at fixed strike sections.

For spatial uncertainty compare fields on the common subdivision of both
meshes using Q3 per direction for squared biquadratic differences. Use
Q2 on common line panels of the linear station interpolants inside the
sample range, with a four-way common live mask for ages. Report both
single-path differences and the change of the **paired contrast**
$(A-B)_{\mathrm{coarse}}-(A-B)_{\mathrm{fine}}$, normalized by the
second ramp on the second discretization. Correlated mesh errors may
cancel strongly. These changes are empirical sensitivities, with no
assumed convergence order. Treat the larger box as a separate physical
boundary sensitivity. A matched-slip comparison across a loading and
a held state also changes the applied strain.
