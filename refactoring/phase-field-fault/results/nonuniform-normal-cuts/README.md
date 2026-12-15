# Straight nonuniform fault in the global Newton solve

**Recommendation.** Retain normal cuts as the leading private formulation for a formed, stationary band. The cut solution recovered the traction and the damage sign immediately on both sides of the front. The eight-edge nodal space sustained a reaction of almost 6 MPa inside the stationary interval even on the finest bulk mesh. Refining the nodal space itself helps. The cut work check still rejects a valid very slow step, and some shrinking tests that straddle onset remain unresolved. Address the work cancellation before extending support.

Baseline `97730956671a997d652648c1549ee46dcbdb0762`. All changes live with this experiment. Explicit geometry, local cohesive mechanics L, signed resistance A, endpoint equilibrium M and the independent storage-free mature R0 route retain their meanings. No installed source, production parameter, convergence test or acceptance threshold changed. Only the stationary elastic, straight Cartesian, frozen-phase case was exercised. The large loading scale is a manufactured test of the discretization.

![FE fields, spatial resolution, activation margins and work](comparison.png)

*The same 0.25 s step from the same physical parent. A and B show signed velocity and reaction at common physical coordinates. C uses the accepted 32-column nodal control at the original input tolerance. D compares action error with the absolute continuum action, with one as the resolution boundary. E measures mechanical work against a separately reintegrated line integral of the solved fields. F compares the interpolated accepted age field to the continuous solution. Rebuild the figure from the archived tables with the last command below.*

## What the experiment resolves

The 110 MPa loading scale produces a peak midpoint rate around 0.415 mm/s. The primary series fixes eight collinear material edges, 256 station ages and four mechanical points per bulk column. Errors are RMS over the same 0.75 m line at separately integrated coordinates. Here N is the number of bulk columns per metre.

|N|Cut rate error (µm/s)|Nodal rate error (µm/s)|Cut reaction error (kPa)|Nodal reaction error (kPa)|Cut age error (ms)|Nodal age error (ms)|
|---:|---:|---:|---:|---:|---:|---:|
|16|1.509|40.92|185.95|5,173|16.37|169.5|
|32|0.202|40.96|30.31|5,114|13.75|170.5|
|48|0.0716|40.95|8.68|5,127|13.63|170.3|
|64|0.0330|40.96|3.20|5,116|13.58|170.5|

The 32-column nodal comparison uses the benchmark input tolerance of 10⁻⁹. A separate 10⁻¹³ diagnostic failed there. The independently solved discrete system gives 5,114.23 kPa and 40.9635 µm/s. Both cut tolerances returned the same fields there. The other rows use 10⁻¹³ on both routes. A second 55 MPa sweep reduced cut traction error from 118.9 to 1.92 kPa and rate error from 0.373 to 0.00890 µm/s. At N=16 the weaker load produced a nodal Newton failure with eight edges and a work rejection with four. We retained those trials.

**Which spatial error dominates?** At N=64 the maximum sampled reaction on the stationary left interval was 5.45 kPa for cuts and 5.98 MPa for the eight-edge space. The latter satisfied its weak equations. At N=16 the independent simultaneous nodal solution reduced RMS reaction error from 28.30 to 17.18, 11.25, 5.17 and 1.95 MPa for 1, 2, 4, 8 and 16 edges with 32 labels per edge. Only the eight-edge case in that series passed the Simulator. This is evidence about the tested spaces. The limiting error under continued graph refinement remains open.

**Mechanical integration.** The normal rule stays Q4. Changing tangential order leaves mesh, graph and label locations fixed. At N=32 the absolute difference between paired cut work and reintegration of the returned FE solution was 0.7584, 0.07175, 0.03817 and 0.00536 J/m for Q4, Q6, Q8 and Q12. At N=16 both routes accepted all four orders. The cut differences there were 1.066, 0.653, 0.550 and 0.116 J/m. Nodal differences were 0.00470, 0.0171, 0.0134 and 0.00709 J/m. Small integral errors can coexist with large local traction errors. For instance the N=64 nodal RMS pointwise law mismatch was 18.63 MPa. The nodal weak law and mass pairing close to numerical accuracy.

**Station spacing.** On the same eight edges the private control varies Q8 panels per edge. The baseline uses four. Material labels remain fixed during a run. The nodal law integrates resistance with the material rule, so changing this rule also changes its resistance moments. The cut mechanics uses the reconstructed age at its own abscissae.

|Stations|N=32 cut RMS endpoint age error (ms)|RMS reaction error from incoming age interpolation alone (Pa)|Station work minus reintegrated cut work (J/m)|N=16 nodal outcome|
|---:|---:|---:|---:|---|
|64|37.06|304.5|+1.2415|accepted|
|128|22.43|102.7|+0.1938|Newton failure|
|256|13.75|51.1|−0.00074|accepted|
|512|3.48|4.17|+0.00013|accepted|
|1,024|1.29|1.65|−0.00071|Newton failure|

These are separate work estimates. An accidental small difference at 256 labels is insufficient evidence of age convergence. At N=16 the age error still reached 9.58 ms with 1,024 stations. Redistributing equal counts of labels over 2, 4 or 16 edges instead of eight preserved cut fields, reactions, rates, ages and native histories within the matched-data gate. A combined N=48, Q8, 512-label run gave 8.79 kPa, 0.0707 µm/s and 3.39 ms. The mechanical, station and reintegrated works were 1191.3677, 1191.3661 and 1191.3712 J/m versus 1191.4014 J/m for the continuum.

## Damage immediately beside the front

Signed A has no finite yield threshold. We distinguish the rising support edge at x=0.313 m, the first crossing of 1 µm/s (0.420424 m for the stronger load) and the zero of the virgin damage variation (0.365280 m). No threshold enters the solve.

On each side we use [x−w,x] and [x,x+w] with fixed w=12.5 mm and shrinking w=0.1/N m. The latter shrinks from 6.25 to 1.5625 mm. The strip is virgin rock at y between 0 and 62.5 mm. For local rectangle coordinates u,v use the positive test T=2u(1−u)2v(1−v). The first variation per unit thickness is

$$
D = K_f \int T \left[1-\left(\frac{95\,\mathrm{MPa}+G\gamma-f}{85\,\mathrm{MPa}}\right)^2\right]\,dA .
$$

The frozen bounds coincide. Their projected residual vanishes. Negative raw D would favor damage on a free lower bound. The continuous perturbation shear vanishes in this strip. We retain the FE perturbation when evaluating the returned result. We split the integration at mesh, graph and age knots and compare Q6 with Q16 in x. Q4 in y suffices. The largest change for the principal cut tests was 8.42×10⁻¹⁰ J/m. A sign is resolved here when the physical margin exceeds the measured absolute field error plus the quadrature change. This criterion requires a known reference. It supplies no error bound for an unknown fault.

* Both cut loads gave **96/96 resolved one-sided signs** across three locations, two spans, two sides and four meshes. The accepted nodal comparisons got all 32 support and reference-speed signs right. They missed the left sign at the damage zero on all four meshes for both widths. All 16 nodal zero-adjacent margins were smaller than the measured error.
* We also repeated the earlier adverse test with the center just 0.0005 w to the right of the damage zero. Both widths straddle the zero. Only 6/8 fixed and 1/8 shrinking cut tests resolved the margin. All had the expected sign. At N=64 on the strong load the shrinking error was 2.20×10⁻⁵ J/m against a physical margin of 1.53×10⁻⁵ J/m. The quadrature change was 7.70×10⁻¹⁷ J/m. Mesh alignment and the shrinking margin matter here.
* These arbitrary-width tests evaluate the solved FE fields at fresh points. We also reassembled the actual unmasked interior Bernstein row on every cell of the virgin strip at the mechanical quadrature, with maximum difference 4.64×10⁻¹⁴ J/m.

Strong load at N=64, in J/m. The first four rows meet the damage zero exactly at one edge.

|Test|Continuum|Cut|Nodal|
|---|---:|---:|---:|
|Fixed left|−0.346067|−0.345963|+0.675230|
|Fixed right|+0.403672|+0.403572|+1.315956|
|Shrinking left|−0.005835|−0.005810|+0.120354|
|Shrinking right|+0.005948|+0.005965|+0.130365|
|Shrinking straddle|+0.00001535|+0.00003738|+0.125377|

## Equations and ownership

The ordinary Simulator starts the coupled midpoint fault step. `solve_cohesive_mechanics` creates `CohesiveFaultSystem`. The private build changes its assembly inside the actual residual, line search, linearization and endpoint evaluations. The existing direct bordered solve, prescribed rows, convergence tests and acceptance logic run on the returned matrix and vectors. There is one Simulator per process. The scratch column arrays are reset on each evaluation. These are the smallest files to inspect for the local return, the global insertion and the independent row checks.

```text
refactoring/phase-field-fault/results/nonuniform-normal-cuts/normal_cut.h
refactoring/phase-field-fault/results/nonuniform-normal-cuts/build_experiment.py
refactoring/phase-field-fault/results/nonuniform-normal-cuts/audit.py
```

The fixture sets an explicit interior horizontal graph on [0.125,0.875] m at y=0.25 m in a 1 by 0.5 m box. The band has constant d=0.25 within 62.5 mm on both sides, and d=0 elsewhere. Mesh lines coincide with its boundaries. AT1 has fracture energy 5,000 J/m², length 0.03125 m and density scale 60 kPa. The shear modulus is 80/3 GPa. An initial uniform 95 MPa shear and compatible cohesive strain give zero reaction. The step is elastic to working precision, with B=1. Material points stay fixed. Native histories supply the next trial directly and the projected DG stress is an observer. This deliberately isolates the mechanical and history questions from advection.

### Independent load

For h=0.125 s let z=h u be the midpoint displacement increment, p the normal shape described below and S the loading scale. Set

$$
z=(\psi_y,-\psi_x),\qquad \psi=(S/G)\Phi(x)p(y),\qquad
\gamma=z_{x,y}+z_{y,x}.
$$

The quintic ramp $10r^3-15r^4+6r^5$ with clipped argument rises over [0.313,0.533] m and reverses over [0.6,0.8] m. With $a=1/16$ m, $r=|y-0.25|$ and $r\le a$, take $p=r^2/2-a^2/6$. Continue by a cubic matching value and slope to zero at $3a$, then zero. This gives zero wall velocity, zero divergence, zero reference pressure and zero average p in the band. Hence $b=C S\Phi$. For the initial age $1+0.4\sin(10\pi(x-0.125)/0.75)$ seconds solve the signed balance by log-speed bisection. Supply only the integrated weak load of the stress increment

$$
\Delta \sigma_{xx}=-\Delta\sigma_{yy}=2 S \Phi' p',\qquad
\Delta\sigma_{xy}=(1-F)G\gamma+F f .
$$

The load factor is $8\min(t,0.5-t)$ for time t in seconds on this two-step test. The manufactured field is the reference for the first 0.25 s step. The second exercises unloading and publication. No interior velocity, pressure, reaction or slip is prescribed. The pilot with unsplit Q32 on each smooth piece missed up to 2.70×10⁻¹¹ m in one scaled load row for S=110 MPa. In the reported runs we used 30 subdivisions per ramp with Q24. Reintegrating with 38 and Q36 changed any load row by at most 8.14×10⁻¹⁹ m. The finite-element solver receives only 18 velocity moments per cell.

### Paired cuts and tangent

For each physical tangential Gauss point all owned vertical Q4 subintervals contribute once. Divide the bulk weight by ds to obtain the normal length. Reduce b and C over ranks before returning the reaction. With engineering cohesive shear $a_n$, parent resolved stress $t_n$ and $F=H/(1+H)$ from the contract,

$$
q = \frac{F(t_n/G+\gamma-f/G)-(1-F)a_n}{h},\quad
b=\int q|_{f=0}\,dy,\quad C=\int\frac{F}{Gh}\,dy,\quad V+C f=b.
$$

V is in m/s and f in Pa. Use the existing A response $f=R(V,\theta_n,h)$ with a=0.0137, b=0.01, reference friction 0.75, 70 MPa compression, $V_0=10^{-6}$ m/s, $D_c=10^{-6}$ m and damping 4,203,173.4 Pa s/m. The age follows $\dot\theta=1-|V|\theta/D_c$ with the trial rate held constant. The derivative includes the midpoint age response. The private bracket relies on the monotone signed response of this parameter set.

The border has one identity row per cut. The column is the bulk residual derivative with respect to f, including the raw damage row. The row imposes

$$
\delta f = \frac{R'}{1+C R'}\int \delta q|_f\,dy .
$$

Area work and $2h\sum ds\,V f$ use the same samples. The nodal comparator retains $M V+K f=b_N$ and $M f=Q(V)$ in the existing consistent line basis. The cut path still exports Q1 moments for the existing slip-moment check and vertex observer. These outputs never supply the cut law or the accepted station ages. The comparison exercises the direct solver only.

### Accepted history and endpoint M

Material ages are piecewise linear between ordered stations with constant continuation at the tips. For each material label interpolate b and C within its column and evaluate a new signed return at the label's own incoming age. At step one the free load is at most quadratic in x. In later steps interpolation of the nonpolynomial native history is a numerical approximation. We verified the second step against the same discrete reconstruction in a different basis. Its convergence under extended loading remains open.

At the end of the elastic step solve the inventory equation from the converged displacement, old native tensors and target $U_e=U_n+2h V$. With shear plane P, set

$$
Z=\sigma_n/(2G)+A_n+2\,\mathrm{dev}\,\varepsilon(z),\quad
a_e=F(2Z:P-f_e/G),\quad
\int(a_e-a_n)\,dy=2hV,\quad
\sigma_e=2G(Z-a_e P).
$$

Use the line moments for nodal inventory. In this fixed, linear elastic fixture with linearly varying load the endpoint displacement increment is twice the midpoint one. Independently reassembled endpoint momentum verifies that specialization. It gives no general reflection rule for coupled transport or finite relaxation.

Solve the instantaneous signed resistance at the reconstructed endpoint age with zero further advance. On the cut path the private C++ diagnostic solves this per cut. On the nodal path the independent verifier solves $Q(V_e;\theta_e,0)=M f_e$ separately. The material advances signed and absolute shear with the stage rates and publishes age only once on acceptance. Endpoint rates can be very large under the manufactured endpoint load. For N=64 the cut peak instant was 10.55 m/s versus 0.414 mm/s at midpoint. Using the former for the step would introduce a 2.64 m inventory error. The test makes no claim about time resolution for such an acceleration.

## Verification and limitations

* The independent Q2/Q1 assembly recovered free momentum, continuity, raw phase, work, native shear, station ages and endpoint inventory. Across accepted 10⁻¹³ first-step cases the maximum free residual norm was 6.86×10⁻¹⁴, continuity row 6.32×10⁻²¹ m² and endpoint momentum row 3.65×10⁻¹⁴ m. Maximum absolute native stress error was 1.38×10⁻⁶ Pa, against stresses of order 10⁸ Pa. The energy difference between external work and storage change plus friction stayed below 5.68×10⁻⁷ J/m. The original-tolerance nodal case gave 0.02244 J/m. Matched signed cut returns passed 10⁻¹⁰ absolute plus 10⁻⁹ relative in SI units.
* Centered differences of the actual condensed Jacobian used the same immutable parent, admissible free displacements and pressure, and zero phase direction. At perturbation 10⁻⁵ the strong-load relative errors in momentum, continuity and unreplaced phase were 1.68×10⁻¹¹, 1.66×10⁻¹¹ and 7.89×10⁻¹¹. Removing the border gave 3.06% and 22.87% errors in momentum and phase. The weak-load momentum difference fell quadratically over the first three perturbations. This checks the frozen subspace only.
* The independent elastic solver eliminates the bulk first. Writing $A z+B f=L$ with pressure included, it obtains $M V+S f=b_*$ with $S=K+(G/h)B^T A^{-1}B$. It solves $(M S^{-1}M)V+Q(V)=M S^{-1}b_*$ with independent assembly, diagonal scaling and a 75-digit surface calculation when needed. The largest reduced residual was 4.57×10⁻⁸ Pa m. At N=64 it matched the accepted nodal reaction to 0.00058 Pa. The independent solve is a reference only. It uses double-precision FE blocks.
* Seven nodal jobs failed Newton. The inner consistent solve repeatedly failed during the line search. At 128 stations the extended solution has opposite signed neighboring rates near −3.11×10⁻¹⁰ and +1.31×10⁻¹⁰ m/s. At zero-based station 123 the weighted rate is −1.539×10⁻²⁹ m/s. The recorded double interpolation gives zero, losing 1.948 MPa locally and 11,660 Pa m in the weak law. Endpoint moments can also fail after rate rounding. Exact cancellations depend on quadrature coordinates and summation order. This identifies an ill-conditioned representation. It cannot by itself explain every failed iteration. The stalled N=32 solve had an independently representable midpoint root.
* The four work failures comprise the 55 MPa half step from rest, its repeat after discarding a full step, and two coarse nodal cases. The cut half step has a maximum free rate 4.085×10⁻⁴ m/s and returned signal 6.755×10⁻¹⁸ m/s. Re-solving those free data at 70 digits gave 6.96×10⁻¹⁵ relative rate error and the same line work, 2.12834×10⁻¹² J/m. Summing the small native residual rates gave 2.13582×10⁻¹² J/m. The 7.48×10⁻¹⁵ J/m difference exceeds the 2.13×10⁻²³ J/m allowance. This is a real rejection of a valid state. No gate was relaxed.
* The stronger case passed a forced full-step rejection followed by a 0.125 s retry. All seven recorded groups matched a clean short step exactly. Reload of the first endpoint gave an identical second step. One to two ranks, including changed partition on restart, stayed below 0.029 of the comparison allowance. Midpoint ages, instantaneous rates and signed inventory are tested separately. The two-rank check uses one numerical thread per rank.
* The private executable passed all 3,490 assertions in 86 cases. The baseline and candidate mature BP3 crop at 60° matched byte for byte in five profiles, compression and mesh through 9,686.470258 s on two ranks. R0 acquires no cut data or storage.

## Effort and acceptance

The final 56 jobs gave 45 successful runs, seven Newton failures and four signed-work rejections. The two rejected slow cut jobs share a physical state. These counts include diagnostics and retries. They cannot estimate failure probabilities. UMFPACK was used throughout, so there are no Krylov iterations. Each successful primary case includes the continuity projection and one factorization per Newton correction. Phase has coincident bounds and zero projected residual. The independent raw phase actions above remain nonzero. The phase tolerance is 10⁻⁷ and the linear condensed target is 8×10⁻¹³.

|Route, N|Corrections / solves|Backtracks|Free norm at exit|Max final condensed relative residual|CPU s / 0.25 s|Peak MiB|Outcome|
|---|---:|---:|---:|---:|---:|---:|---|
|Cut 16|3 / 4|0|1.39e−17|3.42e−16|1.55|277|accepted|
|Cut 32|3 / 4|0|2.70e−14|4.80e−14|5.71|485|accepted|
|Cut 48|3 / 4|0|6.85e−14|1.96e−15|19.61|939|accepted|
|Cut 64|3 / 4|0|5.08e−14|2.91e−15|55.73|1,592|accepted|
|Nodal 16|9 / 10|20|9.90e−19|7.30e−13|3.38|278|accepted|
|Nodal 32|18 / 19|64|9.63e−11|1.80e−15|31.57 spent|495|failed at 10⁻¹³|
|Nodal 32 control|6 / 7|7|8.79e−10|1.60e−15|11.06|485|accepted at 10⁻⁹|
|Nodal 48|4 / 5|3|2.44e−14|4.37e−15|28.93|1,021|accepted|
|Nodal 64|11 / 12|33|1.80e−15|1.89e−13|153.44|1,488|accepted|

Corrections here count directions attempted. Up to four independent one-rank jobs shared the host. Wall times include process startup and contention. CPU seconds include local assembly, the solve and text diagnostics. RSS is per rank. The first 64-column nodal pilot reached the 480 s wall limit at correction 9 with free norm 9.87×10⁻⁶. Its rank was stopped after launcher timeout. The final job repeated that trajectory, then converged in 193.45 s wall time with less competition. The 64-column cut took 181.23 s wall time. Equal meshes give quite different accuracy, so the table cannot establish a speedup at matched error.

## How to reproduce and review

The worktree contains only sources, summaries and a figure. Use the same local GCC 12.4, Open MPI 5.0.6 and Release handoff SDK. Python requires NumPy, SciPy, Matplotlib and mpmath. Run the following commands at the worktree root with a new scratch path. The build driver recompiles the affected unity units in scratch. No installed source is overwritten.

```bash
g=refactoring/phase-field-fault/results/nonuniform-normal-cuts
w=/tmp/nonuniform-normal-cut-replay
bash "$g/verify.sh" "$w" build_experiment controls
bash "$g/verify.sh" "$w" mechanics
bash "$g/verify.sh" "$w" review
python3 "$g/figure.py"
```

The measured run used `/tmp/rf12-977309566` with the final data in its `suite` subdirectory. The base, history object and material plugin were reused between exploratory and final runs. The final independent case groups were scheduled as slots became available. A separate fresh rebuild of all three private units and the formatted plugin against the same base reproduced the 16-column cut directional test and the eight-edge nodal comparison byte for byte in all compared numerical exports. In `run.sha256` the first 19 paths are relative to the scratch root and the two handoff libraries are worktree-relative. Build hashes are specific to the scratch paths. The history build warns about unused transport arguments in the stationary control.

The review runner checks all three refinement axes, the segmentation substitution, tangent controls, frozen rows, accepted ages, timing, rollback, partition changes and resolved signs. Full observations survive in the scratch directories. A run with no accepted state can still have exported pre-gate rows. Use `accepted` and `status` when reading the tables.

|Evidence in this directory|Meaning|
|---|---|
|`cost.csv`, `trajectory.csv`, `work.csv`|Every job, Newton iterates and work checks including discarded attempts|
|`equations.csv`, `matched.csv`, `tangent.csv`|Independent global assembly, signed returns at the recorded b and C, and condensed derivatives. Balance and law columns are m/s and Pa for cuts, m²/s and Pa m for nodal moments.|
|`endpoint.csv`, `publication.csv`|Native inventories, instantaneous checks, retries and restart differences. Each group’s normalized comparison uses the SI allowance component by component.|
|`accuracy.csv`, `curves.csv`, `damage.csv`, `signs.csv`|Field norms, plotted samples, all 546 front variations and the predefined primary series. The reported integration change uses two orders on the split intervals.|
|`condensed.csv`, `rounding.csv`|Bulk-first solutions including failed jobs. Solve residuals precede rate rounding. The law columns recompute the equations after conversion to double. The last inner ratio uses the last failed inner evaluation, even when a subsequent outer trial succeeded.|
|`load.csv`, `cancellation.csv`|Load pilot, refined integration and high-precision work investigation|

**Next decision.** Keep the work gate. Test a cancellation-resistant native work evaluation against the slow, unchanged parent and the existing physical energy ledger. Retain both front widths, especially the straddling case. This evidence covers one fixed elastic geometry. It leaves moving support, growth, finite Maxwell relaxation, distributed Krylov performance and the time resolution of evolving station histories open.
