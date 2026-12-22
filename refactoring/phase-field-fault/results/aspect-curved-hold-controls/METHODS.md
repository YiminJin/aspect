# Controls on the displacement hold

The reference is the independent 20C.10 Python finite element experiment at
dab77b871ec49893bb1ee7956c43b94a3416d750. This is a numerical control
on that formulation. The ASPECT simulator and its input format are unchanged.

## Fork and equations

The two ramps have different histories. For each, restore the internal
stage, endpoint, two sets of damage reactions, pending set, point
variation, all section histories and both work ledgers from block 45.
Use the compact start of hold block 01 only as a check. Do not integrate
another loading step. The old physical time is exactly \(8\,\mu s\).
The first step starts at the stop. Its left-hand state closes the ramp
at \(\dot S=82\ {\rm MPa}/(8\,\mu s)\). For the last ramp pair
\(W_e-(\beta/\alpha)W_g=\alpha\Delta t R_e\dot S/G\) isolates this
term without the preceding displacement. In the hold \(\dot S=0\)
even at the incoming point. The reaction stays finite.

Use the original 36 × 24 Cartesian box, mixed Q2 displacement correction
with homogeneous trace and Q1 pressure with one datum. Restore the
mean-free pressure for testing. The lift is \((Sy/G,0)\) with
\(G=80/3\) GPa and \(S=82\) MPa. The phase is Bernstein DG2.
Keep the fitted strike panels and face-split full normal cuts of 20C.10,
six by six on the bends and eight by four on flats. Write \(w\) for
the area weights \(ds\,w_zJ\), \(I(q)=\sum w_z q/J\) on a section
and \(R=J^{-2}\). Thus \(w R=ds\,w_z/J\). Put
\(Bv=2t\cdot\epsilon(v)n\), \(Z=Bu+(S/G)\cos(2\vartheta)\),
\(H=(2GK_f/c^2)d(1+d)/(1-d)^2\), \(F=H/(1+H)\), \(K_f=60\)
kPa and \(c=85\) MPa. The shear field \(A\), section slip \(U\) in m
and total resisting traction \(f\) in Pa obey

\[
 A=F(Z-Rf/G),\quad \tau=G(Z-A)-Rf,\qquad
 U=I(A)=D-Cf,\quad D=I(FZ),\quad C=I(FR)/G.
\]

Here \(C\) has units m/Pa. Capacity is positive precisely where \(C>0\).
The mixed residual, divided by \(G\), is \(K u-B^T w A\), including
the pressure and weak incompressibility rows. The damage residual in J/m is
\(r_d=\partial E_{\rm AT1}/\partial d-N^T w H'\tau^2/(2G)\).
Keep the interior penalty, zero exterior layer, \(G_c=10^4\) J/m²
and irreversible coefficient bounds \(0\le d_n\le d_g\le d_e<1\)
where damage is free. The true residual test includes the blocked
virgin cells. Equality reactions can have either sign.

At \(g=n+\gamma\Delta t\) and \(e=n+\Delta t\), use
\(\gamma=2-\sqrt2\), \(\alpha=\gamma/2\), \(\beta=1/[2(2-\gamma)]\).
Integrate \(V, |V|, 1-|V|\theta/D_c\) with \(\Delta t(\alpha,\alpha)\)
and \(\Delta t(\beta,\beta,\alpha)\) for signed slip, travel and age.
Use the original implicit signed law at 6 MPa compression,

\[
 f=\eta V+\sigma a\,{\rm asinh}\left(\frac{V}{2V_0}
   e^{[0.75+b\log(V_0\theta/D_c)]/a}\right)
\]

with \(\eta=4203173.4\) Pa s/m, \(a=.0137\), \(b=.0156\),
\(D_c=1\) µm and \(V_0=1\) µm/s. Only an accepted e commits
the pair, work and histories. Both stages use the same incoming state.

* **A** reads the archived coupled path and replays its first three
  pairs on each clock. A permission at a located low carries no new
  age. The following positive stage establishes the material identity
  and uses the low's time as the origin and an initial age of one second.
* **B** replaces the entire phase test by \(d=d_8\). The full residual
  is still reassembled. A negative row beyond the original tolerance
  measures suppressed driving at this constrained state. It gives no
  direct prediction of a damage increment. All A endpoints, including
  each low, are observation times in B. The latter cause no grants.
* **C** prescribes \(U=U_8\) separately on every section, with zero
  initial inventory if a section forms. The reaction is
  \(f=(D-U_8)/C\) on positive capacities. The point field A remains
  free and the full damage obstacle and virgin check apply. The
  right-hand limit has \(V=0\) at the stop, also for the first incoming
  power and age terms. Advance age at rest. Preserve the earlier
  travel and losses. The cold solve rereads the first accepted pair
  and perturbs one displacement by 10 nm and a positive phase
  coefficient by \(10^{-5}\) in the next initial iterate only.

## Relaxed reference and B corrections

The independent static calculation minimizes the sum of intact elastic
energy and the correction \(G\sum w[A^2-2ZA+A^2/H]/2\) at fixed d
and wall displacement. Set A to zero at \(H=0\). Eliminating A with
zero section force gives \(A=FZ\). Assemble \(M=K-B^T w F B\)
and solve for the mixed field from the affine lift alone. Check positive
pivots of an unpivoted symmetric factorization of the displacement
block and the pressure constraint Gram matrix with the datum removed.
The mixed matrix itself is indefinite. Reintegrate the intact Q2
energy from the strains and the cohesive storage as \(G A^2/(2H)\)
and compare to the archived energy definitions.

With \(Q=\sqrt{ds/(GC)}\,I(FB)\) on live sections, the response of
\(\sqrt{ds/(GC)}(U_* - U)\) to \(\sqrt{ds\,GC}\,f/G\) is
\(I_{\rm id}+QM^{-1}Q^T\). The eigenvalues of its inverse test
positive reduced stiffness after scaling. In particular,
\(\partial E_{\rm mech}/\partial U_i=-ds_i f_i\). Integrating this
linear relation to zero resistance yields

\[
 E_8-E_*=\tfrac12\sum_i ds_i f_{8,i}(U_{*,i}-U_{8,i}).
\]

Both sides have units J/m out of plane. Zero resistance is used
only in this static test. B retains the original local return and
Newton stopping criterion. Reuse the same mixed factorization for
its changing tangent \(M+Q^T{\rm diag}(GC/L)Q\) with
\(L=G(C+\alpha\Delta t/f')\) and \(f'\) the effective derivative
including the age change. Solve the small positive system
\({\rm diag}(L/(GC))+QM^{-1}Q^T\) at every correction. Check
the relative residual in the original mixed tangent.

## Observations

Sum the powers \((f-\eta V)V\) and \(\eta V^2\) with physical
arclength weights at the same stages as the history. Subtract the
actual ramp ledgers. At the hold the signed work residual is bulk
release minus spring gain, fracture gain and both losses. The
numerical supply is minus this residual minus obstacle work.
In B the obstacle and fracture increments vanish. Check the
polarized identity on both subintervals and the energy bound also
at g. The cumulative budget adds only e increments.

Use the section keys with positive capacity at the stop, split into
birth at time zero, remaining flat sections and each bend starting
at \(|x|=93.75\) mm. Means use the sum of ds in each fixed group.
Later births use their separate eventual group through 44 µs, zero
contribution before membership, and an additional instantaneous
active length. Speed is the instantaneous maximum absolute V.
Compare exact shared times on the two histories including g when
available. This clock comparison includes inherited ramp differences.
