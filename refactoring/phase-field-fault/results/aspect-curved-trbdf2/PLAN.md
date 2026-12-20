# Stage 20C.4 · pre-comparison contract

Local baseline 179e47b105cf57e5847e2568cd4dfb940eda62a0. No changes to
20C.2, 20C.3, production, the supplied programs or their archives. At
most four concurrent workers with one numerical thread each. Use scratch
under /tmp. Bound each solve at 60 Newton iterations, each search at
60 trials and each local change at a finite bisection depth. Limit
continuations to 7.8125 ns from a solved low or to 5.75 µs from
5.71875 µs. Only the pre-entry history may start earlier. First test
independent FE. Only a qualified FE candidate permits a private ASPECT
test. No sustained growth.

## Coupled stages in SI

Use the unchanged rising guide, Cartesian 36 × 24 Q2 displacement
with prescribed shear lift on all walls, Q1 pressure with one pin
and mean removed for comparisons, Bernstein DG2 AT1 and SIP terms,
exterior zero, 6 by 6 bend, 8 by 4 flats. Use the corrected independent
map with $W=w_s w_z J$, $I(X)=\sum w_z X/J$, $R=1/J^2$.
Reuse 20C.2's stationary equations including $H(d)$, signed asinh law
and linear ramp $S(t)=82\,{\rm MPa}\,t/(8\,\mu s)$. At each actual time
solve the full mixed weak form
$K(u,p)-B^T W A=0$ in scaled units, with $Bv=2t\cdot\epsilon(v)n$,
$Z=B u_h+(S/G)\cos 2\vartheta$, $F=H/(1+H)$,
$\tau=(GZ-R f)/(1+H)$, $A=H\tau/G$ and reactions
$r=\Gamma_d-N^T W H'\tau^2/(2G)$ on **all** rows.
$D=I(FZ), U=I(A)$ are metres, $C=I(FR)/G$ is m/Pa, $f$ is Pa.
Require $d_n\le d_g\le d_e<1$, zero free reaction and nonnegative
held reaction. Phase has no BDF extrapolation. Also attempt the endpoint
with lower bound $d_n$ near switches solely to measure the effect of
the intermediate obstacle. Record any healing relative to $g$.

For $y=(U,\theta)$ and $k=(V,1-|V|\theta/D_c)$, set
$\gamma=2-\sqrt 2$, $a=\gamma/2$, $b=1/[2(2-\gamma)]$,
$B_t=1/[\gamma(2-\gamma)]$, $h=a\,dt$. At $t_g=t_n+\gamma dt$
use base $\bar y=y_n+h k_n$, then at $t_e=t_n+dt$ use
$\bar y=y_n+b\,dt(k_n+k_g)$. Each solve uses $y=\bar y+h k$,
so $b=aB_t$ gives the independent endpoint check
$y_e=B_t y_g+(1-B_t)y_n+h k_e$. The endpoint rate is implicit.
Require $\bar\theta>0$. With $z=h|V|/D_c$,

$$
\theta=(\bar\theta+h)/(1+z),\quad
\partial_V\theta=-\theta h\,{\rm sign}(V)/[D_c(1+z)],\quad
hV+Cf(V,\theta)=D-\bar U.
$$

With friction coefficients $a_f,b_f$, reference speed
$v_* =2V_0\exp[-(\mu_0+b_f\log(\theta V_0/D_c))/a_f]$,
the complete slope is
$f'=\eta+\sigma(a_f-b_f z/(1+z))/\sqrt{V^2+v_*^2}$,
continuous at zero despite the age cusp. Require $z\le0.43$,
positive slope and $\sigma b_f I(HR)/(G D_c)<1$. The negative part
of $Cf'$ is bounded by $h\sigma b_f C/D_c$ so the full return
remains monotone under that weakening bound. Check all incoming
and stage age numerators separately. At fixed history and masks
$\delta A|_f=F B\delta u+H'(1-F)\tau N\delta d/G$,
$\delta(f/G)=I(\delta A|_f)/[G(C+h/f')]$.
Use this denominator in the original symmetric border at both stages.
Differentiate the assembled action by centered differences at several
sizes and omit age dependence as an adverse control.

## Entry, acceptance and clock

Use one method for every section. For inherited stations take the
incoming equilibrium rate. Start with 64 sections before permission,
including a new TR ramp from zero. Never feed the old oscillatory
endpoint into a candidate. For a virgin section there is no incoming
state. At first contact $V_+ + C'_+ f(V_+,1)=D'_+$. A smooth
quadratic opening of the moments gives zero. In this coupled test
the limiting rows start at zero reaction. An order-one resisting
force of the loading sign would remove their incipient drive.
Test the regular branch $f=O(dt)$, $U,C,D=O(dt^2)$ by shrinking
the step from the solved low. Use the zero right limit only if
supported. An unused slot has no age or rate. A positive outgoing
section gets the low time as origin and 1 s initial age. No floor or
birth tolerance. Reject and localize an inconsistent stage entry.

At either stage reassemble original rows including neighbors. Search
from the same parent, preserving the old 20C.2 low, high, tie,
spread and width checks, then repeat. No field, clock, variation,
work or permission is published during trials. Exercise veto and cold
replay. Only a complete accepted pair publishes. Accumulate variation
by $|A_g-A_n|+|A_e-A_g|$. Integrate absolute travel, friction
$(f-\eta V)V$ and radiation $\eta V^2$ with weights $dt(b,b,a)$
on $n,g,e$ and $h(1,1)$ at the intermediate time.

## Power and independent check

Write $Q=S|\Omega|-G\sum W A\cos(2\vartheta)$ and separately
integrate wall reactions. Use $W_T=\Delta S\,\sum_i w_i Q_i/G$
with $(b,b,a)$ for the whole linear ramp interval and trapezoidal
weights to the internal stage using its own load difference.
Let $L_T$ be the two integrated physical losses with arclength.
The signed raw defect is $W_T-\Delta(E_b+E_s+\Gamma)-L_T$
in J/m. Polarize the mechanical quadratic forms between successive
equilibria, once on $n,g$ and once on $g,e$. With $W_{ij}$ the
two-point trapezoidal wall work and bars denoting arithmetic means,
the independently predicted defect is

$$
W_T-\sum W_{ij}+
\sum_{ij}\left[\sum_s w_s\bar f_{ij}\Delta U+
\sum W\tau_i\tau_j\Delta H/(2G)-\Delta\Gamma\right]-L_T .
$$

Use zero **moment** at an absent key and zero right-limit resistance
only on the verified branch. In each phase term separate
$-r_j^T\Delta d$ from the polarization remainder using the end drive.
Compare raw defect, signed numerical loss (negative defect after
separating obstacle work), physical losses, stored terms and identity
residual separately. Also compare against independently refined
wall and loss integrals. Test nonnegative losses on reversal and hold.

## Decision

Retain the 20C.2 physical and algebraic gates and the 20C.3 822 Pa,
1e−8 m/s, 1 ns, 1% established-slip and half-positive-margin tests.
Compare 8,16,32 and shifted schedules, refine further as needed, and
use rollback and local splitting on detected changes of moving rows.
Use actual increment signs and original reactions. Distinguish release
from cessation, sample both sides, never prescribe switch times in FE.
Compare a similar-cost uniform grid. Include all keys, signed common
times, internal stages, individual peaks, age, travel, work, derivatives,
and both directions of held reaction substitution. Determine support
and origins independently, checking the 196-key prediction and
0.0418769071041652 m. Record unresolved comparisons and failed trials.
A failed temporal, physical or phase decision blocks the port.

~~~text
refactoring/phase-field-fault/results/aspect-curved-entry/EQUATIONS.md
refactoring/phase-field-fault/results/aspect-curved-entry/entry_limits.py
refactoring/phase-field-fault/results/aspect-curved-activation/PLAN.md
~~~
