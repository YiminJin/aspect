# Stage 17D · Material shear and transport through a cut

## Fixed geometry, moving parcels

Use one periodic length $L=2\pi/k$, $k=100$ m⁻¹, $w=.01$ m, $|z|\le w$. The flat strip has $J=1$. In the annulus $R=.1$ m, $s=R\theta$, $J=1+z/R$ is between .9 and 1.1. Repeat the periodic sector ten times for the full circle. A physical section of length ds has area $J\,dz\,ds$. The selected instantaneous measurement and its return are $\int q/J\,dz$ and $f/J^2$ as tested in 17C. This specifies no resistance in the transport experiment.

Use rock labels $(S,Z)$ and the prescribed motion
$$
s=S+\Gamma(t)Z \pmod L,\qquad z=Z,\qquad
\Gamma=.25\sin(2\pi t/P),\qquad P=\pi/2\ \mathrm{s}.
$$

The map preserves $ds\,dz$ and physical area because z is fixed. The trace $Z=0$ is stationary. A material line $S=S_0$ joins different current sections when $\Gamma\ne0$. At $t=0,P/2$ the two sets coincide instantaneously, but $\dot\Gamma=+1,-1$ s⁻¹. The coordinate speed is $u=\dot\Gamma z$ (m/s) and the physical components are $v_m=Ju,v_n=0$. With 17C the engineering shear rate is $J\dot\Gamma$. Its bulk part is $J\dot\Gamma-q$. The imposed motion alone says nothing about fault sliding.

For this manufactured problem a is a dimensionless scalar recoverable shear in the fixed flat frame or a carried local polar frame. A dot following rock gives $D_t a=\partial_t a+u\partial_s a=q$. Use $G=80/3$ GPa, $\xi=z/w$, $h=(1-\xi^2)^2$ on support, $H=1.5h$, with $h=H=a=q=e_c=0$ outside. H is materially constant. No point enters or leaves support. The in-plane strain, stress, mechanical equilibrium, phase evolution and friction law have not been solved.

## Balances

Write $M=\int a/J\,dz$ (m) for the current inventory and $E=\int J e_c\,dz$ (J/m²) with $e_c=Ga^2/(2H)$ on support. Since $u,J$ are independent of s,

$$
\begin{aligned}
\partial_t M+\partial_s F_M &=V,&
F_M&=\int u a/J\,dz,& V&=\int q/J\,dz,\\
\partial_t E+\partial_s F_E &=P_a,&
F_E&=\int J u e_c\,dz,& P_a&=\int J(Ga/H)q\,dz.
\end{aligned}
$$

$F_M$ has units m²/s. $F_E$ has units W/m of thickness. The fluxes use $v_m a/J^2$ and $v_m e_c$, respectively. The area integral of shear uses **J** and obeys a separate balance with $Jq$. A change of M contains a flux divergence even if the material rate is zero. The local source work $P_a$ has units W/m² and can have either sign. It is prescribed spring loading, separate from frictional dissipation. Periodicity removes all flux divergences only in the full integrals.

## Two indistinguishable initial section inventories

Take $\sigma=\pm1$, $A=10^{-3}$ and prescribe

$$
a=h[\sigma A J \xi\sin(k(s-\Gamma z))+b(t)],\qquad
q=h b'(t),\qquad b=b_* \sin^2(\pi t/P).
$$

The optional J factor in the annulus cancels only in the transport part of M. Use $b_*=0$ for the transport controls and $10^{-4},-5\times10^{-5}$ for signed sources. Opposite signs of initial shear give identical initial E pointwise along the line and $M=0$. With $K=\int h/J\,dz$ and $D(g)=\int_{-1}^1 \xi h\sin(g\xi)d\xi$,

$$
M=-\sigma A w\cos(ks)D(\Gamma)+K b,\qquad
V=K b',\qquad
\partial_t M=V-\sigma A w\dot\Gamma\cos(ks) D'(\Gamma).
$$

Here $kw=1$. At zero tilt $D'(0)=\int \xi^2(1-\xi^2)^2d\xi=16/105$ so the apparent rates are $\mp(16/105) A k w^2\dot\Gamma\cos(ks)$. At the origin these are ∓1.52380952 µm/s. For the no-source control the transported contribution to M integrated on **one material line** with its original $dZ/J$ stays zero. This is a material bookkeeping check. Integrating on the tilted line with its new physical length would be a different measurement.

Over a full physical length $\mathcal L$ (one straight period or the full circle) the signed integral, physical shear inventory and spring energy are

$$
\mathcal L K b,\qquad
\mathcal L b\int J h\,dz,\qquad
\mathcal E=\frac{\mathcal L G}{2H_*}
\int J h\left(\tfrac12 A^2 J^2\xi^2+b^2\right)dz,\quad H_*=1.5 .
$$

The source work since the start equals the $b^2$ term. Its net value after reversal is zero. Testing the whole history is essential.

## Station clocks

Use trace stations with positive nonconstant initial age $\Theta_0=2+.3\cos(kS)+.2\sin(2kS)$ s. For each physical station the signed increment is $Kb$ and travel $\ell$ is $K|b|$ on the rise, $K(2|b_*|-|b|)$ after the turn. For $D_c=1$ µm the exact integrating factor gives

$$
\Theta(t)=\Theta_0 e^{-\ell(t)/D_c}+
\int_0^t \exp[-(\ell(t)-\ell(\tau))/D_c]\,d\tau.
$$

At rest this gives $\Theta_0+t$. A passive chart change has zero duration. No age belongs to a mechanical quadrature ID. To test the incorrect choice $|\partial_t M|$ at rest, $D'(g)>0$ for $|g|\le.25$, so the false travel over the excursion equals $4 A w|\cos(ks)|D(.25)$. The sign of the false rate reverses but its age effect does not. This diagnostic is isolated from the actual station update.

## Conservative discretization

At each fixed z sample, use a periodic grid of fixed s locations spaced by $\Delta s$. Transport the scalar and energy density as separate arrays with conservative Lax–Wendroff flux
$$
F_{i+1/2}=\tfrac12 u_*[(1+\nu)y_i+(1-\nu)y_{i+1}],\qquad
u_*=z\Delta\Gamma/\Delta t,\quad \nu=u_*\Delta t/\Delta s.
$$

Update by minus the flux difference times $\Delta t/\Delta s$. Integrate the actual face fluxes in z using the two different weights above. Split $h b'(t_m)\Delta t$ equally before and after advection. Each half injection $\delta a$ supplies $G(a+\delta a/2)\delta a/H$ to the energy equation. This computes the work from the source and the shear at that injection. The independent energy array never supplies a. Compare its transport, physical flux and balance with characteristics **and** with storage recovered from the updated shear. The two discrete energies need not coincide.

Compute the station slip increment from $\Delta M+\Delta t\,\delta_s F_M$ and check it against the independent source integral. Advance travel by the absolute increment and age from the same parent using the exact constant-speed formula on each step. The deliberately wrong copy uses $\Delta M$ alone. Compare both to the continuous clocks. These tests assume a supplied uniform-in-s source rate for the physical stations. They do not define an age-mixing rule.

### Why a separate energy solve can fail positivity

Write $\mathcal A$ for one transport stencil at fixed z and $c=G/(2H)$. The energy error relative to recovered storage is $d_e=e_{\rm aux}-ca^2$. The two source injections leave this difference unchanged by the quadratic product rule. Through advection,

$$
d_e^+=\mathcal A d_e+c[\mathcal A(a^2)-(\mathcal A a)^2].
$$

The weights on the left, center and right values are $\nu(\nu+1)/2$, $1-\nu^2$ and $\nu(\nu-1)/2$. At nonzero subunit Courant number one is negative. The bracket is a signed variance and need not be nonnegative. Thus the conservative energy array can become negative where the recovered shear is small. This diagnostic has no feedback on slip or age. A separate check uses the nonnegative stored field and computes an energy flux from the predicted face shear, $u_*c\,a_{\rm face}^2$, before integrating with J. The resulting storage balance is tested for convergence rather than algebraic equality.

## Earlier station inventory

For the flat fixed-frame elastic example let $F=H/(1+H)$, $\tau$ the oriented bulk stress and $r=F(\tau/G+a)-a$. In the earlier stationary setting $d=I-U=\int r\,dz$ satisfied a local increment from integrated strain and slip. In the manufactured moving case, for a fixed normal and u independent of s,

$$
\partial_t\int r\,dz
=\int [(D_t F)(\tau/G+a)+F D_t(\tau/G+a)-q]\,dz
-\partial_s\int u r\,dz .
$$

Here $D_tF=0$. The formula shows the additional flux even before changes in support, constraints or reference metric. It does not supply an evolution law for $\tau$. In particular the present scalar experiment cannot qualify a replacement for d in the mechanical solve. Transporting a material integral and freshly integrating a current cut are different operations. The example only identifies a necessary distinction.
