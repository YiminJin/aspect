# What is being compared

The scientific model, spatial operators, step acceptance and test tolerances
are those of 20A and 20B. The production executable and finite seed library
are unchanged. A, B and D share the 36 × 24 grid, 304 ordered cuts,
29,184 section samples, split strike panels and full vertical sections.
C uses 48 × 32 with 384 cuts. The guide is straight and stationary.
\(\ell=0.0625\,{\rm m}\), \(G=2.6666667\,10^{10}\,{\rm Pa}\) (rounded),
\(D_c=10^{-6}\,{\rm m}\), \(N=6\,{\rm MPa}\), and birth age is 1 s.
The prescribed shear load is \(82\min(t/8\,\mu{\rm s},1)\) MPa. Boundary
velocity is zero on every interval after the corner. All work is per unit
out-of-plane length in J/m. The earlier equations and verification notes
give the detailed spatial forms.

## Immutable parent and free clocks

The independent calculation constructs the intact mixed space, cut quadrature,
DG operator and constrained zero-load phase independently. It uses the full
two-dimensional 19C operators at zero perturbation, with no symmetry reduction.
The steering amplitude is identically zero. Refinement is an integer in the
actual case identity, scheduler, ramp, hold, increment checks, stopping bound
and checkpoint reader. At level 4 the 256 ramp intervals include 22 split into
eight, giving 410 targets. Another 1,152 hold targets are indexed in
microseconds, with no cumulative addition of the 31.25 ns timestep.

For every proposed end time, compute both equilibria from the same accepted
parent. The independent search follows the minimum reaction divided by the
row mass on the eligible unformed columns. It brackets a loss from above,
interpolates to a small positive reaction and probes the opposite side. Aim
for \(2\,10^{-15}\) in normalized reaction and a gap at most \(5\,10^{-18}\) s.
Stop also at adjacent binary64 times. Always require
\(0\le r_{\rm low}<2\,10^{-9}\), \(r_{\rm high}<0\), relative width
below \(2\,10^{-6}\), an admissible midpoint and a nonempty intersection
of the two sets of rows within \(10^{-12}\) of their respective minima.
Recompute the shortened pair from the same parent, verify the signs and
ties again, and keep the nominal target queued. The accepted low contains
no new material. Exactly the next accepted positive pair must activate the
pending columns. Both stages record birth at the parent's time. The low,
the negative witness, the discarded proposal, failed directions and accepted
pairs have distinct records.

The ASPECT search emits its actual probes to the log. On a shortened attempt
it solves again at the low time and generates another negative witness, up
to one millionth of the remaining interval to the queued loading target
above that time. A test cap can shorten the attempted interval. The
search width bound uses the attempted interval, the reissued high uses
the queued target, exactly as in the original algorithm. This second high
serves the sign and tie check. Search precision comes from the actual final
bounding probes. Separate bisections vary the width down to adjacent clocks
from both pre-grant states, using the independent FE equations. They do not
supply data to either free trajectory.

## Local response and the phase equation

With \(h=\Delta t/2\), \(H(d)=m d(1+d)/(1-d)^2\),
\(F=H/(1+H)\), shear strain \(Z\), and section integral \(I\) in metres,
set \(C=I(F)/G\) (m/Pa) and \(B=I(FZ)\) (m). This scalar \(B\) is
unrelated to the run label. The section solves

\[
 hV_m+C_m f(V_m,\theta_m)=B_m-U_n,\qquad
 U_e=U_n+2hV_m,\qquad f_e=(B_e-U_e)/C_e .
\]

The signed law is
\(f=N a\,{\rm asinh}[V\exp((0.75+b\ln\theta)/a)/(2\,10^{-6})]+\eta V\)
in SI, with \(a=0.0137,\ b=0.0156,\ \eta=4203173.4\) Pa s/m.
At fixed \(V_m\), with \(q=|V_m|/D_c\), the age at elapsed time \(s\)
is \(\theta_n e^{-qs}+\int_0^s e^{-qx}\,dx\). Use \(s=h,2h\);
the incoming clock defaults to 1 s only at birth. Travel advances by
\(2h|V_m|\). The inverse law evaluated at endpoint force and age gives an
instantaneous velocity. Only the midpoint velocity advances these histories.

Hold midpoint drive, compliance and incoming age fixed. Define
\(M=h\theta_n e^{-qh}+\int_0^h x e^{-qx}\,dx\) and
\(V_* = 2\,10^{-6}\exp[-(0.75+b\ln\theta_m)/a]\).
Then \(V_m\theta'_m=-q M\). Implicit differentiation gives

\[
 f'_m=\eta+N(a-bqM/\theta_m)/\sqrt{V_m^2+V_*^2},
 \qquad
 \partial U_e/\partial U_n=(C_m f'_m-h)/(C_m f'_m+h).
\]

The derivative test integrates the moment and re-solves a scalar equation
in signed velocity at perturbed incoming inventories. A second reduced
calculation prescribes piecewise linear \(B,C\) through three independently
recovered ASPECT samples. Radau advances the continuous inventory and age
on each side of the interpolation knot. Neither diagnostic advances phase.
For the actual coupled comparison, subtracting two positive-capacity
endpoint equations gives

\[
 \delta f_e=\delta B_e/C_{e,2}-f_{e,1}\delta C_e/C_{e,2}
            -\delta U_e/C_{e,2}.
\]

Report all three terms independently. Where a station does not yet exist
there is no age or force comparison. The bulk and spring shear stresses
are \(T=G(Z-A)\), \(\tau=T-f\), with \(A=F(Z-f/G)\).
Thus an endpoint force perturbation enters the actual projected damage
equation through the square of the spring stress,

\[
 R_i = \partial_i E_{\rm AT1}^{\rm DG}
       -\int N_i H'(d)\tau^2/(2G)\,d\Omega .
\]

At each stage the phase lies between the previous obstacle and one, with
nonnegative reaction at the obstacle and zero reaction on moving rows.
The endpoint obstacle is the midpoint. Virgin reactions also determine
the next permission. The tables separate pointwise driving energy density
(J/m³), row-integrated driving force divided by mass, normalized total
reaction, motion of the phase coefficients and changes of active rows.
The reported local trace sample is the nearest negative-side normal
quadrature point. Extrema scan both sides and every sample.

## What the verification covers

* Compare localized event times within \(10^{-12}\) s. Field equality uses
  at most four binary64 ulps of the larger physical time, stage by stage.
  No time interpolation. Compare work increments on common intervals,
  sums over intermediate accepted pieces and cumulative work from
  preparation. A same-parent replay at a different duration is diagnostic.
  Use the original bounds on every common clock, including 1 Pa on each
  of \(f,\tau,T,p\). Differences across time discretizations are reported
  in physical units.
* Check the physical Q2 correction and Q1 gauge, both components of
  momentum, every divergence row, two-sided DG surface terms, active
  rows, signed law, age, slip, travel, integrated inventory, local variation,
  transfer, positive capacity and slope, birth identity, reactions and
  both virtual works. A high or discarded trial may have lost virgin
  admissibility. On these trials enforce complementarity on the permitted
  set and report the unformed margins separately.
* The signed work defect is external work less changes of bulk, spring
  and fracture energy and less friction and radiation. Its independent
  polarization uses the average of old and endpoint force minus midpoint
  force times slip, plus the product of old and endpoint spring stresses
  times the compliance-law increment divided by \(2G\), less fracture
  increment. Accumulate signed and absolute defects separately. Require
  the polarization identity and ledger to \(10^{-9}\) J/m and exact zero
  hold wall work. The physical defect itself need not vanish at finite step.
* The original direct solver tests each condensed free residual against
  \(8\,10^{-13}\). Record failed directions and require a fresh passing
  direction before accepting a correction. Keep the separate bordered
  residual, solves, polishes, time and peak resident memory. All hosts
  are local, one rank, one numerical thread per job.
* Measure connected lengths on both independent DG traces from the
  center. A joint passage needs the 0.020 trace, signed slip at least
  0.01 µm and travel at least 1 µm. Also report 0.002. Sample the first
  outward address and a linear spatial observation at each fixed marker.
  Record the last failure and first sustained success or the final
  failure with an open upper end. No interpolated state enters the law.

## Independent check at the last permission

At rows 3635, 3822, 3953 and 4140 the unformed column is entirely intact.
The two columns are 7 and 28 (zero based). The sole nonzero neighbor lies
toward the center. On a square of side \(a_c=1/48\) m use local coordinates
\(x,y\) on the unit interval. The test is \(N_i(x)N_j(y)\) with each factor
a quadratic Bernstein polynomial. Let \(D_k\) and \(I_k\) be the neighbor's
edge and next interior coefficients in tangential order. The mass-normalized
row is

\[
  1 + 162\sum_{k=0}^2\left(\int_0^1 N_j N_k\,dy\right)
        (-90 D_k + 2 D_k - I_k)
    - 9\int_0^1\!\!\int_0^1 N_i N_j (T/85\,{\rm MPa})^2\,dx\,dy.
\]

The mass is \(60\,000\,a_c^2/9\) J/m. The face multiplier is
\(18\ell^2/a_c^2\). The first neighbor term is the penalty. The other two
come from the two normal derivative fluxes. There is no local phase gradient
or active fault force in this column. Use
\(T=82\,{\rm MPa}+G(\partial_y u_x+\partial_x u_y)/a_c\), where \(u\) is
the displacement correction and the derivatives are in unit coordinates.
The squared stress times the test has degree at most six in each variable.

For a diagnostic independent of both quadrature implementations, expand
the nine Q2 nodal polynomials and integrate using monomial moments
\(1/(p+1)\). Convert the stored binary coefficients to rationals exactly.
Evaluate at \(G=80\,{\rm GPa}/3\) and at the input's binary64 modulus.
This isolates evaluation of the row on a given state. It gives no extra
precision to the equilibrium solution, material inputs, times or mesh.
The original sign tests remain in force for all replays, including cases
where the two ways of evaluating a near-zero low disagree.

As a separate diagnostic, substitute the archived ASPECT unit coordinates
and products of strike and normal weights, reconstruct Q2 derivatives from
the saved displacements, and evaluate the calibrated row again. Use the
binary64 Bernstein products, width and calibration from the production
input, and extended accumulation. This is an evaluation on the same native
state with sampled geometry. It does not call ASPECT. The table gives the
relative error in the weighted test mass versus the ideal square, and the
change of the residual compared to the native result. The gradient used
for this check is computed on the uniform square independently of deal.II.
