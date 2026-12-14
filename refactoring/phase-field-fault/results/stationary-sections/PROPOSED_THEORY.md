# Proposed stationary theory for review

This note maps the Stage 1 manuscript reading (§§2.1–2.3) to this experiment. It proposes no change to accepted theory. The fixed frame, finite active support, constant moduli and stationary normal measure are essential here.

## §2.1 · Definition of slip and a possible kinematic restriction

Let $x$ increase along the trace and $z$ point toward the moving wall. Write $P=\mathrm{sym}(s\otimes n)$, $P:P=1/2$. The symmetric local slip gradient is $qP$ with engineering rate $q$ in s⁻¹. Brackets denote transverse integration, $\langle b\rangle=\int b\,dz$. Define $V_{\rm int}=\langle q\rangle$ (m/s) and $U_{\rm int}=\langle a\rangle$ (m) for local recoverable engineering shear $a$. The integrated total slip is the time integral of the slip rate. It differs from $U_{\rm int}$ when the spring relaxes.

Let $H=m\phi(1+\phi)/(1-\phi)^2$, $I=\langle H\rangle$, $\chi=H/I$ and $F=H/(1+H)$. Assume $0<I<\infty$. The restriction $q=\chi V_h$ is an extra kinematic assumption. The local curve instead determines the Q1 line field by

$$
M V=\int_\Omega N q\,dA,\quad M=\int_\Gamma NN^T ds,\quad V_h=N^T V.
$$

The line residual tests the projection of $V_{\rm int}$. It can vanish with $V_{\rm int}\ne V_h$. The projection correction in $q-\chi V_h$ is $+\chi(V_{\rm int}-V_h)$. `NodalCohesiveTransfer::add` accumulates area moments and `inverse_rate_operator` uses the consistent line mass. `FaultPhaseProfile::sample` and `slip_gradient` implement the prescribed mature shape with the selected slip sense and lift. The manufactured lift is zero.

## §2.2 · Point traction versus section traction

For timestep $\Delta t=2h$, $B=(1+hG/\eta)^{-1}$ and $\kappa=GBh$, the physical midpoint predictor is $\tau^*=B\tau_n+2\kappa\,\mathrm{dev}_3D(u)$. Put $T=\tau^*:P$, $\tau_m=\tau^*-2\kappa qP$, $t=\tau_m:P$, $f=\beta V_h$. Compression, spin, transport and age do not enter this experiment. All active points at one foot see the same signed $f$.

**Local L.** For $H>0$, require $a_m=B(a_n+hq)$ and $t-f=Ga_m/H$. Elimination gives

$$
q=F(T-f)/\kappa-(1-F)a_n/h .
$$

`CohesiveMaxwell::response` implements this point law with a cancellation-resistant split. `CohesiveFaultSystem::gather_bulk_contributions` accumulates free rates and mobility $F/\kappa$. `solve_curve_balance` solves the line equation and `assemble_bulk_response` returns the resistance to the same feet. The periodic seam here is test geometry. In intact material $q=a=0$ with no division by $H$.

With $\bar t=\langle\chi t\rangle$, multiplying the point law by $H$ and integrating gives $\bar t=f+GU_{{\rm int},m}/I$. Subtract its pointwise contribution from the local equation to obtain

$$
q-\chi V_{\rm int}=
  H(t-\bar t)/\kappa-(a_n-\chi U_{{\rm int},n})/h .
$$

Uniform resolved shear in L implies uniform cohesive traction because $f$ is shared. It gives the midpoint strain shape. The rate shape additionally needs compatible incoming history. With uniform shear an incompatible deviation $e_n=a_n-\chi U_n$ gives $e_m=0$, hence $e_{n+1}=-e_n$. In the patch $|e_1|=.001$ at every endpoint, while $|q_1-\chi_1 V|$ grows from .004 to .016 s⁻¹ as the step falls from .5 to .125 s. This is reflection of algebraically inconsistent data by the midpoint rule. It establishes no physical decay time.

**Candidate R.** Impose $q=\chi V_h$, $a=\chi U_h$, $U_m=B(U_n+hV)$. A virtual increment $\delta q=\chi N^T\delta V$ yields

$$
\int_\Omega N\chi t\,dA = M(\beta V+GU_m/I)
$$

for this constant $I$. The reaction $t-f-Ga_m/H$ need only annihilate the discrete virtual slips. Uniform bulk shear is a separate hypothesis. At the forced patch it is violated, and R carries a reaction of $(-.030,+.010)$ Pa even though its integrated speed and two resolved stresses equal those of L.

**Storage-free alternatives.** R0 retains the rate shape and drops the spring from inception. `FaultStokesCoupling::BulkPoint::mechanical_shear` and `add_balance` use this structure with a second $\chi$ in the virtual test. Equivalence here is limited to positive trial speeds above the floor, the same profile measure, zero lift and the linear dashpot. L0 instead sets $t=f$ throughout active material. The wall patch allows a mode that increases both $g$ and $q$ by one below the interface and decreases both by one above it. The interface force does work on this mode. A singular consistent system and an incompatible load therefore occur in the same space. Neither predicts the unique R0 redistribution.

## §2.3 · Energy retained and energy lost by projection

Since $\langle a-\chi U_{\rm int}\rangle=0$,

$$
\frac{G}{2}\left\langle\frac{a^2}{H}\right\rangle
=\frac{G U_{\rm int}^2}{2I}
 +\frac{G}{2}\left\langle\frac{(a-\chi U_{\rm int})^2}{H}\right\rangle .
$$

The first term is the section energy. The second is the exact inventory lost in projecting one local state at the same $U_{\rm int}$. The energy difference between **two solved trajectories** also includes the change in their integrated recoverable slips. `CohesiveMaxwell::cohesive_energy` and native curve history keep local energy. At the perturbed patch the projection loses $1/150000$ J/m² at both ends despite equal changes. Under the wave the excess persists after spatial refinement.

For $\tau_+=2\tau_m-\tau_n$, $a_+=2a_m-a_n$, the conjugate rates satisfy

$$
\frac{\tau_+-\tau_n}{2G\Delta t}+\frac{\tau_m}{2\eta}=\mathrm{dev}_3D(u)-qP,\qquad
\frac{a_+-a_n}{\Delta t}+\frac{G}{\eta}a_m=q.
$$

Contract the first with $\tau_m$, multiply the second by $Ga_m/H$, and integrate. Pressure work vanishes by weak continuity. The signed line law gives $\int f q\,dA=\beta V^TMV$ in both finite formulations. The tested R reaction does no total work. Thus per metre out of plane,

$$
W_{\rm wall}+W_{\rm plane}+W_{\rm body}
=\Delta\int_\Omega\left(\frac{\tau:\tau}{4G}+\frac{Ga^2}{2H}\right)dA
+\Delta t\left[\int_\Omega\left(\frac{\tau_m:\tau_m}{2\eta}+
\frac{G^2a_m^2}{\eta H}\right)dA+\beta V^TMV\right].
$$

Use the complete plane-strain tensor, including the out-of-plane normal component. `finish_endpoint_recovery` checks the signed pairing in production. This experiment checks all terms independently in its own FE equations. For R0 omit cohesive terms. Both candidate balances can close while their external works differ.

Any extension to a changing profile needs $D_t(\chi U)=\chi D_t U+U D_t\chi$ and a balance for the moving measure. A unit-peak pole or an incomplete section needs a physical normalization and boundary prescription. None is selected here.
