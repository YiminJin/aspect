# Two-layer section at a physical midpoint

## Fixed profile and sign conventions

Take the tangent along positive $x$, the normal along positive $z$ from layer 1 to layer 2, and fix the lower wall. All fields are constant along strike until the affine test. Use physical signed shear $t=\tau:P$ with $P=\mathrm{sym}(s\otimes n)$ and $P:P=1/2$. The shear stress tensor is $2tP$. Total strain rate, slip strain rate and recoverable strain are $gP,qP,aP$. Thus $a=2(A:P)$ and shear power density is $tg$. Subscripts $n,m,+$ indicate incoming, physical midpoint and endpoint. Stress without a subscript is at the midpoint.

Write $\langle x\rangle=\sum_i d_i x_i$, with both $d_i=1$ m. This is an integral, so $V=\langle q\rangle$ is a velocity and $U=\langle a\rangle$ a distance. Use $G=10$ Pa, $\eta=10$ Pa s, $\Delta t=2h=0.5$ s, $B=(1+hG/\eta)^{-1}=0.8$, $\kappa=GBh=2$ Pa s and $f=\beta V$ with $\beta=1$ Pa s/m. Stress starts at 0.30 Pa in each layer. The common compatible parent has $a_n=(0.005,0.015)$ and $U_n=0.02$ m. No transport, rotation, normal coupling, reference lift, phase or age evolution enters the section.

For $\phi=(1/3,1/2)$, take $H=m\phi(1+\phi)/(1-\phi)^2=m(1,3)$, $m=1/\epsilon$, $I=\langle H\rangle=4m$ metres and $\chi=H/I=(1/4,3/4)$ per metre. Here $m$ is the dimensionless compliance multiplier. Write $F=H/(1+H)$. The active layers have finite positive $H$ until the separate zero-stiffness problem. The two layers have identical elastic and viscous parameters and see **one** resistance at a given foot. Neither rate nor local shear is constrained positive on the signed route.

## What can be reduced?

Both finite laws use

$$
T=B t_n+\kappa g,\qquad t=T-\kappa q,\qquad
a_m=B(a_n+h q),\qquad U_m=B(U_n+hV).
$$

Recover $t_+=2t-t_n$ and $a_+=2a_m-a_n$. A common predictor fixes $T$, while a common wall speed fixes only $\langle g\rangle$.

**L, the local law.** At each layer $t-f=G a_m/H$. Substitution gives $(H+1)\kappa q=H(T-f)-GBa_n$, so

$$
q=F(T-f)/\kappa-(1-F)a_n/h,\qquad
a_m=F(T-f+GBa_n)/G.
$$

The free rate uses $f=0$. Its positive mobility against resistance is $-\partial q/\partial f=F/\kappa$. The factor $F$ governs this response even though the normalized **compliance** uses $H$. Multiplying the point balance by $H$ and integrating gives $\bar t=\langle\chi t\rangle=f+GU_m/I$. Subtract $\chi U_m$ from $a_m=H(t-f)/G$ and use the update to obtain exactly

$$
q-\chi V=\frac{H}{\kappa}(t-\bar t)-\frac{a_n-\chi U_n}{h}.
$$

This uses common $G,B,h,f$, fixed frame, weights and profile, a finite nonzero $I$, and the same transverse measure for both integrals. It is a pointwise section identity. A discrete line projection alone does not imply it at every bulk point.

**R, a candidate restriction.** Represent $a=\chi U$ at every stage and impose $q=\chi V$. The compatible update preserves this subspace. For fixed profile, a virtual velocity $\delta V$ does work at rate $\langle t\,\delta q\rangle=\bar t\,\delta V$. The cohesive traction conjugate to $U$ is $\partial_U[GU^2/(2I)]=GU/I$. Thus

$$
(\bar t-f-GU_m/I)\,\delta V=0,\qquad
r=t-f-Ga_m/H=t-\bar t,\qquad
\langle r\delta q\rangle=0 .
$$

The constraint can carry $r\ne0$. This is distinct from the external internal-plane force that does work on the bulk. At a held predictor the two roots are

$$
V_L=\frac{\langle FT/\kappa-(1-F)a_n/h\rangle}{1+\beta\langle F\rangle/\kappa},
\qquad
V_R=\frac{\langle\chi T\rangle-GBU_n/I}{\beta+\kappa\langle\chi^2\rangle+\kappa/I}.
$$

**Equivalence.** With common $f$, uniform resolved shear in L is equivalent to uniform cohesive traction and to $a_m=\chi U_m$. A compatible parent then also gives $q=\chi V$ and $a_+=\chi U_+$. Conversely R solves all local equations if its reaction vanishes. With the same bulk equations and unique solution, stress, gradients, rates, compatible history, work and energy then agree. This checks one shear component, without establishing full tensor isostress. A common friction field alone guarantees none of the transverse uniformity. For approximate equality one must bound the **amplified** shear deviation and the history term separately.

## Energy and incompatible history

At any stage the zero-integral deviation $e=a-\chi U$ satisfies

$$
E_c=\frac{G}{2}\left\langle\frac{a^2}{H}\right\rangle
=\frac{GU^2}{2I}+\frac{G}{2}\left\langle\frac{e^2}{H}\right\rangle .
$$

The cross term is proportional to $\langle e\rangle=0$. Projection at fixed $U$ drops the second term. This is an inventory change even if a test of **changes** in energy passes.

Under wall loading at $m=1$, perturb L to $(0.006,0.014)$. R can start only from the projected parent. Both give $V=0.2$ m/s and $t=0.34$ Pa, but L has $(q_1,q_2)=(0.046,0.154)$ and $(g_1,g_2)=(0.096,0.204)$ in s⁻¹. The initial deviation $(0.001,-0.001)$ requires a rate correction $-e_n/h$. It vanishes at midpoint, then **reverses sign** at the endpoint because $e_+=2e_m-e_n$. Both midpoint strains are $(0.014,0.042)$. L ends at $(0.022,0.070)$ and projected R at $(0.023,0.069)$. The initial and final excess are each $1/150000$ J/m², and the midpoint excess is zero. Neither the total slip nor the identical work of 0.051 J/m² detects this lost history.

## Work including both applied tractions

The midpoint rules imply $(t_+-t_n)/\Delta t=G(g-q-t/\eta)$ and $(a_+-a_n)/\Delta t=q-Ga_m/\eta$. Multiply by $t/G$ and $Ga_m/H$, respectively. The left sides are exact differences of quadratic energies per unit time. In L the remaining term is $(t-Ga_m/H)q=fq$. In R the extra $rq$ integrates to zero. With $E_b=\langle t^2/(2G)\rangle$ evaluated at each endpoint,

$$
\Delta t\langle tg\rangle=\Delta E_b+\Delta E_c+
\Delta t\left[\langle t^2/\eta\rangle+
\left\langle G^2a_m^2/(\eta H)\right\rangle+f V\right].
$$

Independently, the top traction is $t_2$ at speed $W=\langle g\rangle$ and the force per area **on the material** is $t_1-t_2$ at speed $d_1 g_1$. The lower reaction $-t_1$ is stationary. Thus $W_{\rm ext}=\Delta t[t_2 W+(t_1-t_2)d_1g_1]$. Held gradients determine the three reactions, with no independent stress-jump constraint. The program checks both equalities separately, including a representative of the singular family when one exists.

Unit compliance scale, J/m² per step. The first row applies to both laws with the compatible parent.

| Load | Top | Internal | Total | $\Delta E_b$ | $\Delta E_c$ | Viscous | Cohesive relaxation | Friction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wall | .051 | 0 | .051 | .00544 | .01008 | .01156 | .00392 | .02000 |
| Force L | .0534 | −.00148 | .05192 | .0049984 | .0106912 | .0113296 | .0040928 | .020808 |
| Force R | .0534 | −.00178 | .05162 | .0049984 | .0104512 | .0113296 | .0040328 | .020808 |

## Bulk equilibrium and the compliance sweep

For $W=0.30$ m/s and $J=t_2-t_1$ equal to 0 or 0.04 Pa, sum the two bulk equations and use the jump. With numerical values in SI units this gives

$$
t_{1,2}=0.54-V\mp J/2,\qquad
\bar t=0.54-V+J/4,\qquad
V=\frac{0.54+J/4-0.04\epsilon}{2+0.5\epsilon}.
$$

These relations use only the **integrated** law shared by L and R. Under the internal force at $m=1$, R has common cohesive traction 0.142 Pa. L requires 0.112 and 0.152 Pa. Inserting R into L leaves $(-0.030,+0.010)$ Pa at the first two local equations. This reaction is invisible to virtual section slip. The exact identity instead gives $q_L-q_R=m(-0.015,+0.015)$ s⁻¹ for compatible parents at this jump. The same difference in $g$ preserves both stresses. The force acts at different velocities, so L receives $0.00030m$ J/m² more work. The extra endpoint energy is $0.00024m$ and the extra relaxation $0.00006m$ J/m². The local history deviations grow as $m$ even though their stiffness falls as $1/m$.

| Force, $m$ | Common $V$ (m/s) | $q_L$ (s⁻¹) | $q_R$ (s⁻¹) | $E_{c,+}$ L / R (J/m²) |
|---:|---:|---:|---:|---:|
| 1 | .204000 | .036000, .168000 | .051000, .153000 | .0111912 / .0109512 |
| 4 | .254118 | .003529, .250588 | .063529, .190588 | .0049961 / .0040361 |
| 16 | .269538 | −.172615, .442154 | .067385, .202154 | .0049615 / .0011215 |
| 64 | .273619 | −.891595, 1.165214 | .068405, .205214 | .0156481 / .0002881 |

Wall storage at the endpoint decreases from .01058 to .00027870 J/m² in both models. With $g_1=g_2=0.15$ s⁻¹, both see $T_i=0.54$ Pa. At $m=1$ the internal reactions are $+1/13$ Pa (L) and $+2/11$ Pa (R). Neither equals the applied force of the previous load. Held endpoint storage decreases from .01077172 to .00035150 J/m² in L and .00897339 to .00022595 J/m² in R over the sweep. Both held profiles stay bounded, but their limiting rates differ.

## Set the stiffness exactly to zero

Use columns $(g_1,g_2,q_1,q_2,t_1,t_2,V)$ and eliminate the auxiliary history. L now requires $t_i=f$ in **both** layers. R retains $\chi$ as a prescribed shape, imposes $q=\chi V$ and requires only $\bar t=f$. No evaluation of an infinite $H$, or ratio of infinities, enters the zero equations. The rank pairs are coefficient and augmented ranks.

| Load | L at zero | R at zero |
|---|---|---|
| Wall | 6/6. $V=.27$, both $t=.27$, arbitrary $q_1$, $q_2=.27-q_1$ | 7/7. $V=.27$, $q=(.0675,.2025)$, both $t=.27$ |
| Force | 6/7. $t_2=t_1$ contradicts $J=.04$ | 7/7. $V=.275$, $q=(.06875,.20625)$, $t=(.245,.285)$ |
| Held | 7/7. $V=.27$, $q=(.135,.135)$, both $t=.27$ | 7/7. $V=.24$, $q=(.06,.18)$, $t=(.42,.18)$ |

Rates, speeds and stresses are in s⁻¹, m/s and Pa. For the first two L matrices a null direction in SI coordinates is $(1,-1,1,-1,0,0,0)$. The wall solution selected in the CSV is the compatible positive-stiffness limit. The zero equations alone cannot select it. Under the force, the finite L section speed tends to .275 m/s while the local gradients, rates and energy diverge. There is no corresponding L solution at zero. With held gradients L loses the profile dependence and remains determinate. R retains its kinematic constraint in all three cases. These distinctions preclude using a large finite compliance alone to validate a storage-free law.
