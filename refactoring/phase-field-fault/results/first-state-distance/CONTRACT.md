# The stationary continuation and its clocks

Use the 16A and 16B strip, donor and discrete equations throughout. These calculations live entirely in the private test driver. The ordinary ASPECT material, time controller, solver, frozen step and history publication are unchanged.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/CONTRACT.md
refactoring/phase-field-fault/results/first-finite-slip-damage/CONTRACT.md
~~~

## State and load

The body force is the original Q8 vector times $\beta(q)$, piecewise linear through $(0,0),(4,.9),(8,1),(9,1),(13,0)$. Here $q=t/D$, $D=1/1024$ s. No ramp step straddles a corner. A hold uses $\beta(q_*)$ for both stages at every elapsed time. The incremental wall data stay zero. All other inputs are those of 16A. The pressure at the bottom left fixes the gauge.

A restart contains the Q2 displacement, scaled Q1 pressure, Bernstein increments above the wide donor, station ages, slip, travel, rates and reactions, pointwise shear stress $t$, shear $A$ and accumulated variation. The C++ checkpoint keeps the preceding midpoint and step length only to predict the next iterate. The SI reference reconstructs native stress and shear from the original donor and the total fields. It uses independent station unknowns. The private C++ path eliminates the station reaction at fixed bulk fields. Neither passes fields to the other.

Use $h=D(q_1-q_0)/2$, $D_c=10^{-6}$ m, $G=80/3$ GPa, $N=70$ MPa and $\eta_r=4203173.4$ Pa s/m. The donor's approximately 48.45 µm of inherited shear is excluded from travel. At both stages the free mechanical tests on the strip enforce

\[
 K_0 u+C^T(p/G)+B_\gamma^T w[t_0/G-(A-A_0)]-\beta l=0,\qquad Cu=0 .
\]

Here $l$ is the peak force vector divided by $G$, $w=ds\,dr$ and $B_\gamma u$ is engineering shear. With $H=m d(1+d)/(1-d)^2$, $F=H/(1+H)$,
$y=t_0/G+A_0+B_\gamma u-f/G$, the local L equations are $A=Fy$, $t-f=G y/(1+H)$. Reject a coefficient at or above one. Require positive $\int F\,dr$ on every cut. In weakening require $N b_{\rm rs}\int H\,dr/(G D_c)<1$ on each trial. This sufficient frozen-phase check does not determine the stability of the free phase problem.

The midpoint enforces $\int(A_m-A_n)\,dr=hV_m$ with smooth signed A

\[
 f=N a\operatorname{asinh}(V/V_*)+\eta_r V,\qquad
 V_*=2V_0\exp[-(\mu_0+b_{\rm rs}\ln(\Theta V_0/D_c))/a].
\]

Use $V_0=10^{-6}$ m/s, $\mu_0=.75$, $b_{\rm rs}=.010$ and $a=.009$ or $.0137$. Evaluate $\Theta(h)=\Theta_n e^{-z}+h(1-e^{-z})/z$ at $z=h|V_m|/D_c$ including its derivative. At zero take the continuous limit. Endpoint M enforces $\int(A_e-A_n)\,dr=2hV_m$. Report the instantaneous inverse at $f_e,\Theta(2h)$ without using that speed in the integral. Signed slip and travel add $2hV_m$ and $2h|V_m|$ respectively. Each point's variation adds $|A_m-A_n|+|A_e-A_m|$. A locked control prescribes zero integrated increment and advances age at rest.

At each physical stage use the previous physical stage as lower obstacle, $d_n\le d_m\le d_e$. The two outer traces remain intact. On every other coefficient the AT1 SIPG variation less $\int N_i H'(d)(t-f)^2/(2G)\,ds\,dr$ vanishes on moving rows and is nonnegative at the bound. Equality-frozen controls retain the actual raw drive. A guessed active set carries no history. Re-evaluate intact rows too. At a new fork freeze the field present there. Explicit extrapolation never permits healing. A trial's tangent or maximum guard value has no veto over a subsequent fresh attempt.

## Checks and observations

For the independent SI inverse, the upper speed bracket at positive $h$ is $\min(|f|/\eta_r,aD_c/(2b_{\rm rs}h))$. At this cap the age derivative still gives a positive resistance slope. Failure to cover a requested force leaves the predictor uncertified. Never expand the bracket on that basis.

For each cut compare two paths $c,b$ at identical clocks, starting from a common state. With $C_c=\int F_c\,dr/G$,

\[
 C_c(f_c-f_b)=\int F_c B_\gamma(u_c-u_b)\,dr
       +\int(F_c-F_b)y_b\,dr-(\Delta U_c-\Delta U_b).
\]

Use signed slip here. Divide the three lengths by $C_c$ for the contributions in Pa. The two paths can both change traction and compliance. For positive speeds define $L(x)=x+\ln[-\operatorname{expm1}(-2x)]-\ln2$, $Z=f/(Na)$ and $X=(f-\eta_r V)/(Na)$. Separate
$\Delta\ln V=\Delta L(Z)+\Delta[L(X)-L(Z)]-(b_{\rm rs}/a)\Delta\ln\Theta$.
This exact identity describes one trajectory. Use the paired controls to test suppression of a mechanism.

Recompute the 16A product rule. With endpoint force work $W=G(\beta_n+\beta_e)l^T(u_e-u_n)/2$, friction $Q=\int f_m\,2hV_m\,ds$, $\tau=t-f$ and total storage plus fracture $E$,

\[
 W-\Delta E-Q =
 \int[(f_n+f_e)/2-f_m]\,2hV_m\,ds
 + \int \tau_n\tau_e(H_e-H_n)/(2G)\,ds\,dr-\Delta\Gamma .
\]

Check the difference of the two sides against $10^{-9}$ J/m. The left side alone is the finite-step defect. Direct polarization of the quadratic surface energy resolves small paired changes. Keep actual internal deformation in $W$ during holds.

The positive member of a symmetric peak pair defines a persistent station. Report the moving maximum independently. Compare meshes also at $s=0.01270834516$ m, $r=0.001084872565$ m relative to the center. Evaluate the Bernstein field there and interpolate station observations in the same column with degree seven and with linear interpolation. Normal stress-profile samples use the four transverse points in the cell. These observations have no role in loading, history, event detection or acceptance.
