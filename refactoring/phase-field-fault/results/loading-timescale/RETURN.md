# Fixed phase at the two long-seed stops

## What the two sufficient tests prove

Use the **discrete** Stage 18B normal integral I, material stations and
positive quadrature weights. Assume finite $0\le d<1$ fixed throughout
the return, fixed labels, compression $N>0$, positive incoming clocks
at formed stations and homogeneous displacement increments at the walls.
Zero-capacity stations are inactive and removed. At midstep $h=\Delta t/2$
put $v=|V|,\ x=hv/D_c$. The exact clock is

$$
\theta_h=\theta_n e^{-x}+h\int_0^1 e^{-sx}\,ds,\qquad
p=-v\partial_v\log\theta_h=
x\frac{\theta_n e^{-x}+h\int_0^1 s e^{-sx}\,ds}{\theta_h}.
$$

The fraction is an average of numbers in [0,1], including the atom
at 1. Hence $0\le p\le x$. The traction is odd, with even derivative
for nonzero signed speeds. For $Z=v \exp[(\mu_0+b\log(\theta_h V_0/D_c))/a]/(2V_0)$,

$$
\rho=R_h'(V)=\eta+\frac{N}{v}\frac{Z}{\sqrt{1+Z^2}}(a-bp)
\ \ge\ \eta-\frac{Nbh}{D_c}.
$$

Bound the negative term separately using $Z/\sqrt{1+Z^2}\le1$.
The clock has a cusp at rest. Traction there has a two-sided derivative
$\eta+Na\exp[(\mu_0+b\log((\theta_n+h)V_0/D_c))/a]/(2V_0)$.
Both terms in the bound have units Pa s/m. With $h=31.25$ ns and
$N=6$ MPa the lower bound is 4,200,248.4 Pa s/m. At prescribed shear
field, $C=IF/G$ in m/Pa, the scalar inventory derivative is $h+C\rho$
in seconds. A positive lower bound gives a unique root for every drive
by monotonicity and unbounded range. The estimate includes trial speeds,
independently of the travel guard. The original estimate discards η.

## Coupling through the mixed equations

Write $Bq$ for quadrant engineering shear, $W$ for area weights and $D$
for the diagonal of positive strike weights. Work on displacements
satisfying discrete incompressibility. Equivalently take the displacement
response of the mixed solve, with pressure fixed by odd symmetry on both
axes. Never order the indefinite mixed matrix as a positive matrix.
For $K=K_0-B^T W F B,\ L=I F B$, a variation in station traction gives
$\delta q=-K^{-1}L^T D\,\delta f/(2G)$. The factor 2 accounts for reflection
in the full normal integral. Hence $\delta U=-S\delta f$ with

$$S=C+L K^{-1}L^TD/(2G),\qquad C\preceq_D S\preceq_D \mathrm{diag}(IH/G).$$

Indeed $K[z,z]\ge\int_Q(1-F)(Bz)^2$ since the shear energy is part of
the nonnegative deviatoric energy, and $F<1$ and the walls remove null
displacements. The affine Q2 shear product is integrated exactly. Apply
weighted Cauchy–Schwarz to each normal integral of $F Bz$ with factors
$F/\sqrt{1-F}$ and $\sqrt{1-F}Bz$, then to their weighted strike sum.
The squared dual norm of $L^TDy$ is bounded by
$2 y^T D\,\mathrm{diag}(I(F^2/(1-F)))y$. Add C and use
$F+F^2/(1-F)=H$. The D order means ordinary symmetric order after
similarity by $\sqrt D$.

After eliminating the mixed field, multiply $hV+S R_h(V)=g$ by
$S^{-1}$. The D-symmetric derivative is bounded below by

$$hS^{-1}+\mathrm{diag}(\rho)
\succeq_D \left(\frac{hG}{\max IH}-\frac{Nbh}{D_c}+\eta\right)1.$$

The old strict test $Nb\max IH/(GD_c)<1$ suffices even discarding η,
including for each scalar inventory since $C\le IH/G$. The positive
damped scalar bound alone also suffices here. In either case the
transformed residual is continuous, strongly monotone and coercive in
finite dimension, so it has exactly one zero. Failure of an inequality
has no converse. A negative scalar lower bound need not imply failure of
the older test.

At **fixed endpoint phase**, $V_m$ is already given. Solve the linear
compatibility equation for $f_e$ using positive S and then invert the
strictly increasing signed law at fixed positive endpoint age. Tiny
capacity can still cause poor conditioning. Compatibility at a genuinely
unformed station requires zero inventory there. No scalar estimate proves
existence of an admissible phase, uniqueness across active sets, convergence
of Newton or stability of a physical time trajectory. The moving-row test
below is local to a chosen solution. No extrapolation to evolving labels.

For the diagnostic only, require the positive damped bound on the
midpoint and perform the fixed-phase checks above. Preserve the old
quantity at both stages. The endpoint uses the separate compatibility
argument. Limit this test to 38.8125–38.875 µs. Keep both official stops
under the unmodified 18C audit.

## Numerical challenge

The replay uses the two tracked Stage 18C native parent/rejected pairs.
The original trial reproduces all arrays exactly and fails its original
audit in both cases. The 8 × 6 grid 3 wall test is row 209 at
$(s,r)=(8,0)\ell$, zero-based cell (normal 0, strike 23), local
Bernstein index (0,2). The scaled margin is +.00058753635 at 24.625,
+.00027988736 at the midpoint and **−.00002783973** at 24.750 µs.
Direct and independent Bernstein moments give −8.05547670627e−5 and
−8.05547670625e−5 J/m. The weakening measure is .21410. Neither
continuation nor a new wall condition is justified by a friction bound.

In the 14 × 8 grid 2 case the same wall margin remains +.0124280 at
38.875 µs. The original weakening measure is .9957061 in the parent,
.9988757 at the midpoint and **1.0020537** at the endpoint. Preserve
this stop. The diagnostic repeats **only this last interval** as 1, 2
and 4 steps. Use the same pressure-constrained solve, reaction and
complementarity tests, exact ages, both inventories, wall signs,
travel limit and energy checks. All 128 stations with capacity remain
live, including tiny entries. No release or change of label occurs.

* For all active speeds, their negatives and zero, evaluate age and p
  by independent 24-point integration. Compare with the slope returned
  by the inverse solver. The largest relative difference across all
  probes is 9.36e−13. Centered differences at a relative perturbation
  of 1e−5 times the hypotenuse of speed and inverse-law velocity scale
  give relative errors below 3.39e−11 for traction and 3.36e−11 for
  inventory. On the original midpoint the minimum slope is
  4,209,876.36 Pa s/m and minimum $h+C\rho$ is 3.12519e−8 s. The
  endpoint slope test uses h = 0 at the already updated age.
* Solve for every column of S, using the odd-symmetry pressure
  restriction. Relative mixed residual, divergence and D reciprocity
  errors stay below 1.18e−15, 1.54e−16 and 2.10e−16 respectively.
  The lower and upper inequalities after diagonal normalization hold
  to 1e−13. A signed 0.1 MPa sinusoidal load perturbation with fresh
  mixed equilibrium checks $-\partial U/\partial f$ to 1.72e−13
  relative maximum error.
* A first unscaled symmetric eigensolve gave **−1.1833e23** on the
  original midpoint. The table retains this failure. The smallest
  compliance is 7.74e−47 m/Pa, and $hS^{-1}+\mathrm{diag}(\rho)$
  has entries up to 4.04e38 Pa s/m. Even roundoff at that norm
  exceeds the physical lower bound by many orders. Rebuild $S^{-1}$
  through the C-normalized positive matrix. Scale the transformed
  derivative by the inverse square roots of its diagonal on both sides.
  This congruence preserves inertia. Cholesky succeeds at all 14 stages,
  with normalized minimum eigenvalue at least .99873. Recover the
  dimensional minimum from the largest eigenvalue of the unscaled
  inverse, 4,213,152.7 Pa s/m at the original midpoint. This agrees
  in sign with the analytical lower bound. Do not use a direct
  smallest eigenvalue at the original dynamic range.
* Separately keep the mixed, station and free phase blocks of the
  uncondensed tangent, adding $-D G h/(2\rho)$ to the multiplier
  block at midpoint. Eliminate the multiplier and then the mixed
  correction. On the original pair the free phase Schur matrices have
  ranks 393 and 394 at a 1e−12 relative cutoff, zero negative
  eigenvalues and diagonal-scaled condition numbers 1368.54 and
  1368.64. No bound ties within the original row tolerance. Across
  refinements the smallest bound reaction is .00637 J/m and largest
  free residual 8.96e−15 J/m against 1.042e−12. A feasible moving
  direction with a divergence-compatible mixed perturbation gives
  relative FD errors at most 2.99e−8 at relative step .001. The
  bordered solve applied to the independent action gives residual
  below 2.20e−15 relative. This is a local check of the selected face,
  including the one extra moving row near the end.

| Steps | End core slip (µm) | Max Δd vs one | Max ΔU (m) | Max Δage (s) | Total defect (J/m) |
|---:|---:|---:|---:|---:|---:|
| 1 | 210.583727520 | 0 | 0 | 0 | −3.28949e−6 |
| 2 | 210.583727290 | 1.93e−7 | 1.30e−11 | 1.28e−5 | −2.48944e−7 |
| 4 | 210.583727231 | 1.76e−7 | 1.65e−11 | 8.92e−6 | −2.57043e−7 |

On the one-step replay the bulk releases 20.94040 J/m. Recoverable
shear increases by 1.46970, AT1 by 8.74903, friction consumes 1.29697
and radiation 9.42470 J/m. No wall input. The largest work identity
error over all replays is 5.33e−12 J/m. Maximum travel ratio .27748.
The changes of the small defect and pointwise fields are not uniformly
monotone. There is no demonstrated time order here. The damped bound
supports a fixed-phase return over the interval rejected by the old
sufficient test. No physical instability or global continuation through
a changing phase follows from this local result.

The diagnostic development record includes a duplicate output key
and an initial multiplier-block index error caught by the negative
diagonal check. The latter was resolved by permuting the actual mixed,
station, phase ordering before condensation. All tables use the
verified ordering.
