# Stationary directional growth experiment

Private verification on the fixed, straight plane. The discrete specification,
units and material constants are unchanged from the Stage 18B derivation.

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
~~~

## State, preparation and loading

Use metres, seconds, Pa and J/m of out-of-plane thickness. Keep ℓ = .0625 m,
G = 80/3 GPa, Gc = 10 kJ/m², Kf = 3 Gc/(8ℓ), strength 85 MPa and
η = 4203173.4 Pa s/m. On the four walls set displacement to (Sr/G,0).
S ramps linearly to 30 or 82 MPa over 8 µs, then stays constant for 32 µs.
S describes the nominal shear of the intact twin. N = 6 or 70 MPa is the
prescribed positive compression used in the friction law. Solve the mirrored
quadrant with the Stage 18B symmetries. The tips are mirror images.
Use mixed continuous Q2/Q1, discontinuous Bernstein Q2 phase, 8 × 4 Gauss
points per cell in strike and normal coordinates, and the same mixed
operators. Every strike Gauss point is a fixed material station.

Use the coefficient obstacle

$$d_0=.20[1-(\max(|s|-a_s,0)^2+r^2)/(1.25\ell)^2]_+^2$$

at Bernstein control positions. The disk has $a_s=0$, the extended seed
$a_s=2\ell$. Relax at zero load and elapsed time. Initial energy is the
relaxed AT1 functional. Retain the relaxed obstacle as the first lower
bound, with zero mechanical fields and inventories. At every new time
the solved preceding stage supplies the irreversible bound. No trace
length is supplied to the solve. The compliance probe freezes the prepared
phase and prescribes $f=0$ under a nominal 1 MPa load, solving mixed
equilibrium for the displacement and pressure corrections. Report both
the first station's slip and $\int U\,ds$ per Pa. This diagnostic measures
elastic response with the resistance removed. No clock advances in it.

## Equations and accepted histories

Let $q=(u,p/G)$ be the mixed correction, $Z=S/G+Bq$ the total engineering
shear and $I$ the full normal integral (twice the quadrant integral).
With $m=2G K_f/(85\,10^6)^2$, local L and signed resistance A give

$$H=m\,d(1+d)/(1-d)^2,\quad F=H/(1+H),\quad A=F(Z-f/G),\quad
\tau=(GZ-f)/(1+H),\quad t=G(Z-A).$$

Here $A$ in a formula is signed inelastic shear. $f$ is common to a
section. With $C=IF/G$ and $g=I(FZ)-U_n$, solve
$hV_m+C_m f_m=g_m$ at $h=\Delta t/2$. At the endpoint solve
$C_e f_e=g_e-\Delta t V_m$ with the updated fields. Both stages also solve

$$Kq=B^TW A,\qquad
0\le d-d_{\rm prev}\ \perp\
\Gamma'_Q-P^TW H'(d)\tau^2/(2G)\ge0.$$

$W$ holds quadrant weights, $P$ evaluates the Bernstein field, and
$K$ includes the scaled pressure and incompressibility rows. $\Gamma_Q$
integrates $K_f(d+\ell^2|\nabla d|^2)$ with symmetric interior penalty,
both face consistency terms and penalty $90/h_\perp$. The bound is on
coefficients, including the midpoint bound at the endpoint. The original
exterior zero trace, support separation and $d<1$ apply.

At elapsed $x=h,\Delta t$ the station age is
$\theta_n e^{-z}+x(1-e^{-z})/z$, $z=x|V_m|/D_c$ with the continuous
limit at zero. Use $D_c=1$ µm, $V_0=1$ µm/s, $a=.0137$, $b=.0156$,
$\mu_0=.75$. The resistance is
$f=Na\,\mathrm{asinh}[(V/(2V_0))\exp((\mu_0+b\log(\theta V_0/D_c))/a)]+\eta V$.
At the endpoint $V_e$ inverts this formula at solved $f_e,\theta_e$.
Only $V_m$ transports signed slip $U=IA$ and travel, by $xV_m$ and
$x|V_m|$ from the same parent. Accumulate $|\Delta A|$ separately over
both half steps. Keep the spatially resolved variation even when shear
changes cancel through the section. An unformed station has no clock.
On an existing seed initialize at 1 s. A new positive column gives eight
simultaneous clocks starting at 1 s on the right side of the entry time.
An intact column at the last admissible root still has no clock.

At every accepted stage the Stage 18B independent reconstruction checks
both inventories, displacements and divergence, phase on **all** original
movable rows, exterior margins, ages by integrating the source, signed
friction, dissipation and monotone histories. Preserve the bounds
$h|V_m|/D_c\le .43$ and $N b\,IH/(GD_c)<1$.
Check work per full slab. During the hold wall work is exactly zero.
With $E=E_b+E_c+\Gamma$, the bulk elastic, recoverable cohesive and full
AT1 energies, the discrete defect is

$$W_{\rm wall}-\Delta E-\int f_m\Delta U\,ds
=\int[(f_n+f_e)/2-f_m]\Delta U\,ds
+\int\tau_n\tau_e\Delta H/(2G)-\Delta\Gamma.$$

Check equality of the two evaluations separately from the magnitude of
this time quadrature error. Station friction and radiation are respectively
$(f_m-\eta V_m)\Delta U$ and $\eta V_m\Delta U$. Cohesive storage is
$I(H\tau^2)/(2G)$. Each is J/m² before strike integration. Integrate with
the actual strike weights, doubling for reflection. Keep AT1 global with
each interior face counted once. No local toughness is estimated.

## Numerical controls

The private driver calls the Stage 18B trial and entry routines.
A parent at 16 µs must match the archived physical samples, station
membership, inventory, step count and time before continuation. Fresh
ramps keep the original early subdivisions. The nominal 64 and 128
ceilings are 125 and 62.5 ns, with eight subdivisions below 7 MPa in the
ramp and additional event splits. A violated virgin column triggers a
constrained replay to either side of the first loss of the inequality.
Publish the admissible side with the pending release and original target
time. If a second event threatens while a release is pending, halve from
the same parent and carry the release. Bracketing with the first column
silently clamped would change the physical branch. Check both stages
before publication. The first discarded trial and the outgoing step are
also repeated, including a native reload. Bound flags are numerical data
and cannot substitute for release status.

The original incremental surface evaluation used the prepared gradient
plus $L(d-d_{\rm base})$. The large penalty and consistency entries can
lose accuracy before cancellation. Form gradients and trace differences
before weighting, using extended precision for the residual. Keep the
same assembled tangent. The independent row probe differentiates the
energy using exact one-dimensional Bernstein moments

$$M=\tfrac1{30}\begin{pmatrix}6&3&1\\3&4&3\\1&3&6\end{pmatrix},\qquad
K_1=\tfrac13\begin{pmatrix}4&-2&-2\\-2&4&-2\\-2&-2&4\end{pmatrix}.$$

For each face use the outward jump from the probed cell, both mean slopes
and the mass moment along that face. The derivative of a one-sided test
enters the **mean** with half its full slope. Differentiate the reduced
mechanical term as $-G F'(d)(Z-f/G)^2/2$ at fixed multipliers, with the
specified nonpolynomial quadrature. The second check re-equilibrates the
mixed system for feasible positive coefficient probes of $10^{-6}$ and
$5\,10^{-7}$, then extrapolates the energy difference quotient. It checks
the derivative scale. Near a zero crossing the finite difference cannot
generally certify the sign of a residual at roundoff.

For the same free rows, write $J$ for the Newton matrix at fixed reaction
and $Q_j$ for the original quadrant weighted sum of
$(FB,H'(1-F)\tau P/G)$ in station $j$. Scale its row by
$[w^s_j G(C_j+h/R'_j)/2]^{-1/2}$, giving $D_j$. The midpoint slope
includes age dependence. Omit $h/R'_j$ at prescribed endpoint slip.
Solving with blocks $[J,D^T;D,-I]$ and auxiliary right-hand side zero
gives the original $J+D^TD$ after elimination. Eliminate individual rows
with maximum absolute entry above one first, then use the same column
scaling and sparse LU with one residual correction. This private
factorization reduces fill. It changes no physical residual, tolerance,
history or stage equation.

## Measuring the response

Trace the line from the core. In each cell find the first downward
threshold crossing of the quadratic, testing an interior minimum even
when both ends pass. Check both DG traces at a face. An earlier gap
terminates the connected component. Cross-check the principal axial
lengths with the previous polynomial root routine. Test a manufactured
interior gap and a falling jump. At a target use the first accepted
**endpoint** bracket, preserving the traces before and after. Travel and
signed 10 nm slip use the first station on or to the right. Optional
interpolation at the geometric coordinate uses only two live neighbors.
The matched center-slip comparison uses full endpoint pairs bracketing
the specified slip at the innermost station.

For phase gain $\delta d$ also record the fraction outside the relaxed
ends and $\sqrt{\int s^2\delta d/\int r^2\delta d}$, without assigning
face energy to a subdomain. Count islands by four-neighbor connectivity
of cells with positive phase coefficients. Also check for separated
positive strike columns and use the gap to the outermost positive cell
in both directions. These tests do not certify arbitrary two-dimensional
superlevel topology. The finite contour tests are line tests.

For the local replays take the first finite targets and the largest
positive $(V_e-V_n)/\Delta t$ over stations after 16 µs in the indicated
path. Use the same pre-window parent at all refinements, retain event
splits and compare at a common final time. The inverse coordinate
$X=(f-\eta V)/(Na)$ is measured by $|X_m-X_n|+|X_e-X_m|$.
A global maximum can include switching on a new section, where zero is
only a storage convention on the unformed side. Changing a short event
step can change the maximum derivative even with close integrated work.
