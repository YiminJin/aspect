# Stage 20C.2 · first curved material entry

Plan before new measurements, on the integration branch at
f95f048a03e1d5473fdfb43abd83b8fdf6b4f1ff. Require the merged
20B.3 strict replay and 20C.1 static checks to pass first. Keep the
archived 20B.2 failures visible. Use test-only code with the ordinary
Simulator, the finite seed input, signed section solver and Newton
corrections. No change to installed algorithms or acceptance.

* Geometry owns fixed, increasing section identities and offsets.
  On the 36 × 24 Cartesian mesh, use vertex-split 20C.1 normals,
  Q6 × Q6 on the bends and Q8 × Q4 on the flats. Compare the rising
  guide with independent cell clipping and inverse-map integration.
  Vary normal and strike orders separately, repeat prefix, flat and
  opposite-bend tests. Require matching hit identities, strict positive
  capacities for a single positive coefficient and normalized bubble
  errors below $10^{-12}$ at Q6 normal. Retain Q4 and column failures.
* For $Z=2t\cdot\epsilon n$ including $(S/G)\cos 2\theta$, use
  $W=w_s w_z J$, $R=J^{-2}$, $I(a)=\sum w_z a/J$,
  $A=F(Z-Rf/G)$, $F=H/(1+H)$, $\tau=G A/H$ by continuous extension.
  Keep Cartesian mixed and AT1 SIP operators. Subtract $B^TWA$ and
  $N^T W H'\tau^2/(2G)$ from the scaled mixed and physical fracture
  residuals. For $h=\Delta t/2$, $C=I(FR)/G$ in m/Pa, solve
  $hV+C f=I(FZ)-U_n$ with exact midpoint age, then $I(A)=U_n+2hV$.
  Check both condensed derivatives with finite differences including
  the identity border, denominator $G(C+h/f')$ or $GC$, mixed support,
  signed work and wall reactions against independent FE sums. Use
  $Q=S|\Omega|-G\sum W A\cos 2\theta$ and $\Delta S\bar Q/G$.
* The material owns the relaxed disk, both accepted stages, absolute
  and signed slip, age and local variation. Retain 1 s initial ages and
  the 8 µs affine ramp. Block every interior coefficient with any
  unpermitted section, including neighbor fluxes in reactions. Issue
  pending permission for the union of tied supports minus live keys.
  Publish new clocks only for positive outgoing capacity, with the
  accepted low as origin. Retry from the immutable parent. Check
  restart at permission, one and two ranks where feasible.
* Keep the 20A and 20B.3 limits. Mixed solve $2\,10^{-18}$, independent
  mixed rows below $10^{-13}$, phase $10^{-10}\Delta x/3$ J/m, Newton
  ratio below .96, positive slopes, $\sigma b I(HR)/(GD_c)<1$,
  $h|V|\le.43D_c$. Check inventory below $10^{-15}$ m, law below
  $10^{-4}$ Pa, age below $10^{-13}$ s, work and storage within
  $10^{-9}$ J/m. Compare matched fields within 1 Pa, $10^{-6}$ m/s,
  $10^{-11}$ m and $10^{-7}$ in phase, A and age. Compare independent
  localization within 1 ps. Require solved normalized low in
  $[0,2\,10^{-9})$, negative high, width below $2\,10^{-6}$ of
  the interval, common ties at $10^{-12}$ and stable midpoint.
  Measure repeated and independently reconstructed signs before
  trusting the experimental interior target. Stop on unresolved signs.
* From the fresh ramp use local 15.625 ns or shorter intervals before
  entry and at least two positive intervals after it. Compare shorter
  and shifted grids from the same parent, without prescribing entry.
  Preselect the **rightmost initially formed flat foot** for signed slip
  increment over the common window. Targets are 1 ns for timing and
  1% for this established increment. Give absolute errors for first
  slip. Compare independently initialized rules at common physical
  points. Do not transfer histories.
* Start with one rank and one numerical thread. At most four local
  workers total. Time preparation, correction and search, count points,
  returns, rejected attempts, solves and peak memory. Check the first
  step before extending. Budget one primary fresh prefix through the
  first event, short replays and independent checks, within 8 GiB of
  new run data and 4 GiB RSS per single-rank job. Reassess at 2 hours
  per prefix or on loss of isolation. Preserve the smallest verified
  result if direct integration becomes prohibitive. No sustained run.
