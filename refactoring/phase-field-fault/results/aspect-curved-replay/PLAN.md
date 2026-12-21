# Stage 20C.8 implementation contract before comparison

Start from 22a1241fa565f903daada570742bb3b6ece18929. The ordinary
20C.7 verifier and 98 checksums passed. Strict loading, original
and coupled failed as required. Interval and relaxed scale passed.
Build the unmodified private 20C.2 entry control and rerun its rising
manufactured action and one ordinary step first. Use at most four
workers, one rank per native job and one numerical thread per worker.

## What is under test

* On the finite seed example, Simulator::solve_coupled_fault_newton
  calls GrowingFault::advance_step and CohesiveFaultSystem's
  solve_stationary_growth. At the first nonzero solve an opt-in private
  harness reuses that system's fixed mixed elements, material coefficients,
  fracture stiffness, constraints and cut data. Problem::bind_elements
  maps deal.II shapes to physical rows. Equilibrium::evaluate and
  linearization supply FaultNewton::iterate with original residuals and
  the bordered tangent. solve_prescribed_rows applies the direct correction.
  Time enters through physical loads, predictors, stage bases and the
  obstacle. The affine lift has zero interior rows. The outer Simulator
  interval supplies no increment to the replay.
* Retain the two SectionEquilibrium records of StationaryGrowth in a
  private committed material history. Its midpoint slot stores the TR
  stage. A probe owns a disposable pair. Publish only after both solves,
  permission and physical checks. Verify a veto against a clean replay
  and a fresh process from a serialized pair including work. Keep this
  independent of installed restart formats and the production time loop.
* First verify both imported stages. Require exact physical row and
  station identity including zero walls, pressure pin, physical units,
  normal order, every stored history value, support, ages and origins.
  Reassemble old reactions, point shear and compliance from native FE
  fields and given **incoming** resistance. No target force, speed, row
  mask or decision for the next solve. Check equilibrium before use.
  Use binary64 physical clocks, mesh data and sparse factors, x86 long
  double physical state and history (64 significand bits). Preserve
  these bits at interchange. Independent Python uses the corrected
  20C.3 face distances from the exported binary box, regenerated
  quadrature, Cartesian assembly, extended state and UMFPACK.

## SI equations

Use the 36 × 24 rising guide, amplitude 0.08, Q6 × Q6 on the bend,
Q8 × Q4 on flats. With Q2 correction zero at walls, Q1 pressure/G
pinned at lower left, Cartesian Bernstein DG2, exterior zero and
symmetric interior penalties, retain the 20C.2 mixed and fracture forms.
$G=80/3$ GPa, $S(t)=82$ MPa times $t/(8\,\mu s)$.
$Bv=2t\cdot\epsilon(v)n$, $Z=Bu+(S/G)\cos(2\vartheta)$,
$R=J^{-2}$, $W=w_s w_z J$, $I(X)=\sum w_z X/J$.
With the original rational compliance $H$ and $F=H/(1+H)$,
$\tau=(GZ-Rf)/(1+H)$, $A=H\tau/G$, solve
$K(u,p)-B^T W A=0$, including divergence, and
$r=\Gamma_d-N^TW H'\tau^2/(2G)$ in J/m. At each stage moving rows
have zero reaction, held rows nonnegative. Require $d_n\le d_g\le d_e<1$.

Let $\gamma=2-\sqrt2,\ \alpha=\gamma/2,\ \beta=1/[2(2-\gamma)]$,
$h=\alpha\Delta t$. For $y=(U,\theta,L)$ (m, s, m) and
$k=(V,1-|V|\theta/D_c,|V|)$, use $y=\bar y+hk$ at both stages.
At $t_n+\gamma\Delta t$ use $\bar y=y_n+hk_n$. At the endpoint
use $\bar y=y_n+\beta\Delta t(k_n+k_g)$. Require a positive age
base. With $z=h|V|/D_c$, $\theta=(\bar\theta+h)/(1+z)$,
$v_*=2V_0\exp[-(\mu_0+b\log(\theta V_0/D_c))/a]$,
$f=\sigma a\,\mathrm{asinh}(V/v_*)+\eta V$ in Pa, solve
$hV+Cf=I(FZ)-\bar U$, $C=I(FR)/G$ in m/Pa. Use the existing
condensation with denominator $G(C+h/f')$, where
$f'=\eta+\sigma(a-bz/(1+z))/\mathrm{hypot}(V,v_*)$.
Check the derivative by centered differences and omit age as a
negative control. Require positive slope, $z\le0.43$ and
$\sigma b I(HR)/(GD_c)<1$. Only positive capacity creates a station.
Its right limit at the solved low is 1 s and zero rate, force and slip.

Add point variation on each successive span. Integrate wall power
$\dot S(S|\Omega|-G\sum W A\cos 2\vartheta)/G$ and arclength sums
of $(f-\eta V)V$ and $\eta V^2$ in W/m with weights
$\Delta t(\alpha,\alpha)$ or $\Delta t(\beta,\beta,\alpha)$.
Only the latter advances cumulative work. Start incremental ledgers at
zero at the supplied checkpoint. Check the independent wall reactions,
polarized energy identity, stored terms and BDF history form.

## Gates and order

1. Freeze the complete 20C.2 entry_limits and 20C.4 physical checks.
   Native free mechanical residual below $2\,10^{-18}$, phase ratio
   below 0.96. Independent mixed residual below $10^{-13}$, gauge
   below $10^{-5}$ Pa, KKT ratio below 1 (normalized tolerance
   $2.4\,10^{-13}$), row reassembly below $10^{-12}$ normalized,
   capacity and section residual below $10^{-11}$ relative, inventory,
   slip, travel and variation below $10^{-15}$, age below $10^{-13}$ s,
   law below $10^{-4}$ Pa and work checks below $10^{-9}$ J/m.
2. Compare quiet loading, both full and two half proposals for the
   archived alias and missed successor, and the two incoming histories
   on the same 32-piece suffix. Keep every stage. Exact clocks, support
   and origins on matched grids. Compare displacement and slip histories
   within $10^{-11}$ m, phase, local fields and age within $10^{-7}$,
   pressure after removing mean, normal and shear stresses and section
   force within 1 Pa, speed within $10^{-6}$ m/s, energies within
   $10^{-9}$ J/m. Track every movement, sign and reaction discrepancy.
   Apply both half-margin tests to joint holds (new-force substitutions
   both ways and actual normalized reaction gap over smaller positive
   reaction). Require matching movement on identical grids. Keep
   failures visible independently of norm agreement.
3. Only after compact agreement, take the 20C.7 corrected checkpoint
   at 5.71875 µs. Regenerate the independent nominal 32 bounded
   four-piece trajectory and then 64 if feasible. Replay its clocks
   through 5.75 µs. Independently gate native permission with a
   nonnegative low below $2\,10^{-9}$, negative high, relative width
   below $2\,10^{-6}$, common ties within $10^{-12}$, stable signs
   and internal stage. Run independent free localization, compare
   within 1 ps and label unequal clocks separately. Test 64 established
   and 196 new keys, release before stop, positive lower overlap on
   both tips, matched growth spans and fully held reactions.
4. Retain separate temporal gates of 822 Pa, $10^{-8}$ m/s and
   $10^{-8}+\epsilon\max |V|$ with $\epsilon=10^{-4},10^{-5}$ only
   on established keys, 1 ns timing and 1% established slip. No
   qualification of loading or the controller from matched runs.
   Rank all held eligible rows with $0<r_e<r_g$ by
   $(t_e-t_g)r_e/(r_g-r_e)$. Forecast over the next observed span
   and over each compact suffix, audit release misses and false
   warnings, and separate fracture and drive. No use in scheduling.
   Stop on unresolved import or equation errors. Preserve archives.
