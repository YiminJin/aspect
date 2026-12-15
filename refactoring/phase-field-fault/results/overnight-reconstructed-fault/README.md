# Stage 11 · Morning review of reconstructed fault mechanics

| Problem | Previous result | Private change and measured result | First unverified link | Review status |
|---|---|---|---|---|
| A · Quiet elastic fault | Stress projection changed a point by 0.85345 Pa and produced 7.616 nm of absolute local shear in 0.5 s | Retaining the native pair gave 3.92×10⁻¹⁹ m. Rebuilding both fields through Z gave 5.40×10⁻¹⁹ m | General off-site reconstruction of arbitrary histories | Ready for the stationary case |
| A · Signed endpoint | A numerically balanced midpoint alone does not supply an endpoint reaction | Solve the independent inventory at the end load. Maximum point error 7.59×10⁻¹⁰ Pa in six real steps on two grids with a private solenoidal guess | Nonuniform endpoint equilibrium and finite Maxwell evolution | Ready for the invariant elastic section |
| B · Neighboring friction | Unsplit drive 0.628191 at a stationary receiver, local value 1.249135. The column extension missed 11/99 signs | Integrate normal cuts and return the same force with physical weights. At N=128, 0/2,000 point signs wrong, 1,992 resolved by the mesh comparison. Three of eight shrinking tests still wrong | Full spatial Newton assembly with these cuts and sufficient history resolution | Operator ready. Shrinking tests unresolved |
| B · Material ages | Unchanged samples can hide an off-grid transition | Read-only probes between labels left all accepted age files identical. A withheld age can differ by 1.22 s on the fine mesh | Adequacy of the fixed station spacing through a sharp transient | Lifetime verified. Spatial accuracy open |
| C · Cancellation | Prescribing 1.208×10⁻²² m/s gives 17.35 MPa | Free scalar balance matched 80-decimal roots within 3.27×10⁻¹³ Pa at measured moments. Original unrounded loads left up to 1.60×10⁻⁸ Pa error | Point arithmetic near exact cancellation | Matched equations pass. Absolute ideal-zero check fails |
| C · Mixed consistent line | On two ranks two mixed solves returned success with a wrong derivative | Eliminating the immobile row passed all five mixed cases on both layouts. Both reduced solves retained 6.61 MPa at the middle of an immobile segment | Spatial model choice remains even with an accurate solve | Solver diagnosis ready. Projection leakage remains |
| D · Combined Simulator | One correction passed mechanics but missed the second stress comparison by 2.18× | Native storage, endpoint solve and material-station lookups with a second correction gave 9.65×10⁻¹² Pa. Restart and shorter retry matched exactly | The general cut return is still separate from the global mechanical solve | Conditional pass with tighter diagnostic input |
| D · Motion and MPI | Old transport included real outflow. The 45° comparison failed at 9 zz and 32 xy published sites | Affine translation matched four nonzero strip exchanges. Per-cell pressure accumulation alone removed the 45° failures | General transport and more partitions. Direct near-zero projection still fails | Narrow controls ready |
| R0 · Mature BP3 | Reference crop reached 9,686.470 s | Same profiles, compression, work, iteration counts and restart on the private build. The unrelated pressure regression failed identically on both builds | The crop excludes the junction and a cycle | Preserved for this regression |

**Recommendation.** Retain compatible native endpoint data as the control. Review a local mechanical return on normal cuts before generalizing the consistent line solve. Spatial projection spreads the traction even when both line equations are solved accurately. Keep the 32 existing ages in the current test. The evidence does not yet justify arbitrary off-grid age accuracy.

All code here is private. Installed sources, parameters, acceptance tests, references, checkpoints and growth freeze are unchanged. All tests use supplied, connected traces. There is no propagation experiment.

![Compatible stationary histories, integrated and instantaneous rates and translation](endpoint.png)

**Figure 1.** A shows the incoming shear defect in one physical column. B totals the absolute change from incoming to published strain for two 0.25 s quiet steps, with the 1 pm target marked. C distinguishes the signed midpoint rates used to integrate slip from endpoint rates at their actual times. D compares the cumulative change of the recoverable shear integral with independently integrated boundary strips. Both mechanical intervals have zero wall work under rigid translation. Run the `review` group below to regenerate both figures.

## A · State, equilibrium and publication

### Derivation and independent section solve

In a fixed shear frame, $P:P=1/2$, $A=aP$, $t=\tau:P$ (Pa), $Z=\tau/(2G)+A$, $Y=2Z:P=t/G+a$. The transport remainder in the existing implementation uses $A/F$. It is a different variable. For $0\le d\le1$, compute $F$ and $g=1-F$ separately using numerators $24d(1+d)$ and $(1-d)^2$ over their sum. $H=F/g$ where finite. With reaction $f$,

$$a=F(Y-f/G),\qquad t=gGY+Ff,\qquad \tau=2G(Z-YP)+2tP.$$

The virgin point has $a=0$. At $d=1$ the formulas give $t=f$ without evaluating infinite $H$. A fully singular equilibrium cell still needs a separate constraint. Reversing $f$ at the same $Y,d$ changes $a$ by $2Ff/G$. In the nonuniform test the maximum change is 8.30×10⁻⁶. Thus $Z,d$ alone are insufficient.

For the consistent trace, let $N$ be the column of line shapes at each active projected foot and $M=\int NN^T ds$. Define $M U=\int N a\,dA$ in m². Insert $f=N^T f_{\rm nodes}$ into the equation for $a$ on exactly those active bulk sites to obtain

$$K_f f_{\rm nodes}=\int NFY\,dA-MU,\qquad K_f=\int NN^T F/G\,dA.$$

Here $G$ is local. $K_f$ is positive definite only if no nonzero line mode vanishes on all mobile samples. A retained reaction can reconstruct the fields with $Z,d$. Its inventory must agree with the independently advanced one. Given $U$, the reaction is algebraically redundant only with adequate rank, conditioning and accurate moments.

`inventory.csv` uses three formed 1 m segments, variable $G$, Q8 in both directions and both signs. Full support gave rank 4, condition 4.38 and 9.59×10⁻¹⁴ Pa error. Losing the first segment gave rank 3, empty support rank 0. Uniformly reducing mobility retained rank, while a 10⁻¹⁵ contrast gave condition 3.48×10¹⁴ and 0.655 Pa error. The separate extreme stress scaling test lost 59.4 Pa by subtraction, still 0.754 Pa with the native shifted moment $\int N(Ft/G-ga)\,dA$. No pseudoinverse or zero completion is used. Retain the original friction and equilibrium constraints on such supports.

The independent C++ driver solves an elastic slab with $L=0.5$ m and $G=10^6$ Pa. There are 128 or 256 cells in the central 0.25 m, twice that count through the slab. At fixed phase the two Q2 stress moments require an affine $p(\xi)$ on each cell with normalized Q8 moments $\langle g p\rangle=1,\ \langle\xi g p\rangle=0$. For wall displacement $W$ and $U=\int a\,dz$,

$$J=\int F p\,dz,\quad Y=f/G+pU/J,\quad f=G[(W-U)/L-U/J].$$

Use $h=\Delta t/2$. Solve this last equation for the midpoint rate $V$ with $U_m=U_n+hV$, the midpoint wall displacement, and $f_m=R(V,\theta(V,h))$. In SI units the slab uses $R=3\,\mathrm{asinh}[(V/0.0002)\exp((0.06+0.01\log(0.1\theta))/0.015)]$. Both ages are computed from the same accepted parent,

$$x=|V|s/D_c,\qquad \theta(V,s)=\theta_n e^{-x}+s(1-e^{-x})/x,\qquad D_c=0.001\ \mathrm{m},$$

with the continuous rest value. Advance $U_e=U_n+\Delta t V$ and $\theta_e=\theta(V,\Delta t)$. Re-solve equilibrium at $W_e,U_e$ and invert $R$ at $\theta_e$ without advancing time. For the frictionless control set $f=0$ and determine $U$ from the wall. The only restart coordinates for this reduced problem are $U,\theta,W$ and the fixed material profile.

`slab.h` and `slab.cc` solve the six 0.25 s increments (hold twice, −10 µm, hold, +10 µm, hold) and their reversal. `endpoint_check.py` compares with the independent Stage 9D M solution. Across the two grids, quiet, signed and reversed paths the largest stress difference was 1.12×10⁻¹³ Pa, weak moment 4.73×10⁻¹³ Pa, inventory difference 2.17×10⁻¹⁹ m and raw phase action difference 2.62×10⁻¹⁶. The energy check uses $\int t^2/(2G)\,dz$ and $\int Ga^2/(2H)\,dz$ separately, zero spring energy at a virgin site. Their changes plus $\Delta t Vf_m$ matched midpoint wall work within 2.33×10⁻¹⁷ J/m². Repeated binary reads of affine coefficients (64 per endpoint) reproduced Q8 and five off-rule points within 1.12×10⁻¹³ and 4.10×10⁻¹⁴ Pa. This exact representation relies on the invariant Q2 shear field.

### Real stationary Simulator steps

Read the following in order. The first three are installed callers and owners, the last three the smallest private solution and injection points.

```text
source/simulator/solver_schemes.cc
source/simulator/solver/phase_field_fault_assembly.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
refactoring/phase-field-fault/results/overnight-reconstructed-fault/slab.h
refactoring/phase-field-fault/results/overnight-reconstructed-fault/recovery.h
refactoring/phase-field-fault/results/overnight-reconstructed-fault/combine.py
```

The Simulator dispatches `GrowingFault::advance_step`. Incoming transport reads accepted parcels. `CohesiveFaultSystem::assemble` builds the mechanical trial and solves the line balance. Only endpoint recovery prepares publication. Outgoing transport acts on this trial. The `PhaseFieldFault` post-accept signal publishes the fields and calls `CohesiveCurveHistory::accept_endpoint`. The trial rates are cleared at the next attempt, even on retry. This test scratch vector assumes one Simulator per process.

**First failure.** On the compatible parent, at $(0.000155118,0.248085654)$ m, the DGQ2 representation already changed 11.305594 to 12.159043 Pa on initialization, prior to relaxation. The cohesive strain survived. Initial bulk storage changed by −2.96323×10⁻¹⁰ J/m². The first zero-velocity mechanical evaluation needed no Newton correction but reflected the incompatibility, $\delta a=2(Ht_{\rm DG}/G-a)/(1+H)$. It gave −2.56×10⁻¹⁵ m net and 3.81924 nm absolute change. Outgoing projection lost a further 1.18504×10⁻⁹ J/m². Step two added 3.79635 nm. These are elastic results with zero transport. The older incompatible native parent itself alternated −5.09214 and +5.09214 nm with 22.27 µm local change on step one. It also reloaded exactly. See `projection.csv` and the byte-reproduced Stage 9D `legs`, `publication` and `exchange` tables.

`build.py` retains the native pair as authoritative under stationary transport. The frictionless Z variant reconstructs at native points on every read. In the latter the two mechanical steps alone gave 3.74×10⁻¹⁹ m, rising to 5.40×10⁻¹⁹ m after publication. Worst point and weak errors were 2.07×10⁻¹³ and 3.62×10⁻¹² Pa. The signed control checkpoints the sufficient native pair using the existing serializer. No general coefficient compression or new restart format is implied.

**Signed trial.** The real test has one segment, two horizontal elements, Q8×Q8 native sites and a 15.625 mm width. The independently solved Q2 side traces enforce invariance at the sides. Interior fields, pressure and both mechanical vertex rates are solved. This is a restricted boundary-value experiment. The private recovery forms $Z_e=\tau_n/(2G)+A_n+2\Delta\epsilon_m$ with elastic stage factor $B=1$. It solves the constant line moment for $f_e$ around $f_m$ with $U_e=U_n+2hV_m$. The measured stage rate supplies the age increment. The endpoint velocity follows from the inverse signed law. No endpoint speed is imposed on the trial. An endpoint force datum is available in the trial log and implicit in the native pair. The stored vertex tractions still report the mechanical stage.

The optional lookup evaluates the FE strain increment at each material x by polynomial evaluation from Q8 abscissae. The invariant native transverse parent and phase supply each normal rule. The actual Maxwell free response and signed balance supply trial rates. Only the material labels receive a full-duration update. The global mechanical return here remains the consistent trace. This distinction matters when interpreting the results for nonuniform slip.

| Two-step control | Max stress error at original input (Pa) | At tighter input (Pa) | Tighter maximum age error (s) |
|---|---:|---:|---:|
| DG stress and ordinary lookup | 0.85546 | 0.85546 | 5.06×10⁻¹² |
| DG stress and station solve | 0.85546 | 0.85546 | 9.35×10⁻¹² |
| Native pair alone | 2.87×10⁻⁸ | 1.05×10⁻¹¹ | 3.38×10⁻¹⁴ |
| Native pair and endpoint equilibrium | 2.87×10⁻⁸ | 9.62×10⁻¹² | 3.42×10⁻¹⁴ |
| Native pair, equilibrium and station solve | 2.87×10⁻⁸ | 9.65×10⁻¹² | 5.33×10⁻¹⁵ |

Here the compatible native parent, fixed phase and linear elastic equilibrium make reflection of the solved stage algebraically equivalent to the endpoint reconstruction. Storage alone cannot establish that identity beyond this case. The resistive hold is physical. On step one $V_m=-46.123$ µm/s, $f_m=-6.537$ Pa, $V_e=+26.451$ µm/s and $f_e=+5.044$ Pa. The step dissipated 7.54×10⁻⁵ J/m². No zero-slip target applies.

With the original 10⁻⁹ nonlinear input, the second mechanical residual was 4.58×10⁻¹⁶ after one correction. The stress and station force missed the independent $10^{-10}+10^{-9}|x_{\rm ref}|$ SI gate by factors 2.177 and 1.865. Changing only the existing input to 10⁻¹⁷ in the `audit-` runs gave two corrections and a second residual of 5.66×10⁻²¹. Gate ratios fell to 0.000863 and 0.000918. The larger internal 10⁻⁷ Pa sanity check alone would have hidden this. Two combined serial steps took 8.61 and 10.79 s respectively in the first series, including output. In the fresh replay the corresponding times were 6.94 and 9.14 s with child peaks of 502,836 and 504,756 KiB. The projection controls took 6.88 and 9.25 s. No tolerances were relaxed.

Both settings passed restart from step one, reversal checks and one/two-rank comparisons on physical coordinates. A solved 0.25 s trial was explicitly rejected. The two accepted 0.125 s steps and all material age files matched a clean pair byte for byte. The rejected trial and first retry saw the identical inventory. `simulator.csv` records attempts, times, solves, true residuals, force and work gaps, separate storage, signed and absolute changes, unmodified Bernstein rows and projected residual. Timings and memory in this file come from the fresh replay. Empty fields denote unavailable measurements or inactive operations.

**Refined trajectory.** With 256 central cells the original continuity projection failed before the first mechanical solve. Direct, distributed and direct with four horizontal cells gave 2.57, 6.30 and 1.89×10⁻¹² against 8×10⁻¹³. For this rectangle only, `lift.py` uses the Q2 end moments $(u_0+2u_m)/6,(2u_m+u_1)/6$. Removing an interior midpoint value and adding it to the two vertices preserves assembled continuous Q1 moments on a uniform grid. Identical side traces allow this non-equilibrium initial guess in the interior. The continuity residual became 1.51×10⁻²³ m² at scale 2.64×10⁻⁷ m² with initial mechanics 0.00414. The distributed backend cleared continuity but failed correction two at 8.04592×10⁻¹³. The private direct path used the same 64-epsilon continuity test as the distributed path before deciding whether to project.

| Central cells and solver | Accepted | Linear calls | Completed Krylov iterations | Max final linear residual | Wall s | Child peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| 128 direct, ordinary guess | 6 | 16 | — | 6.79×10⁻¹³ | 28.75 | 1,306,684 |
| 128 distributed, new guess | 6 | 12 | 7,076 | 1.59×10⁻¹³ | 54.81 | 459,796 |
| 128 direct, new guess | 6 | 12 | — | 3.48×10⁻¹⁵ | 21.53 | 510,968 |
| 256 direct, new guess | 6 | 12 | — | 1.34×10⁻¹⁴ | 44.28 | 771,472 |

`limits.csv` includes the failed attempts. Peak RSS can include compilation when a plugin and a solve share a launcher. `cycles.csv` records each accepted result. The largest weak error was 8.19×10⁻¹¹ Pa, line error 1.49×10⁻¹⁷ m, raw midpoint phase action difference 2.41×10⁻¹⁴, station force gap 5.54×10⁻¹² Pa and work defect 2.29×10⁻¹⁶ J/m². Both integrated shears and stress survived the fixed transport legs bitwise. Cohesive strain differed by at most one ULP, including one incoming 6.94×10⁻¹⁸ change. Each grid has its own equilibrium compliance at the same initial inventory and wall. This is a matched discrete check, without a temporal convergence claim.

## B · Signed section transfer and material age

![Angular refinement, reversal and projection leakage](sections.png)

**Figure 2.** A uses the 95 MPa virgin receiver at 23° and shift 0.37. Its free lower-bound decision changes at a 10 MPa positive reaction. B shows the worst bracketed distance over four angles and two shifts. C follows 32 labels during a prescribed sequence with two rest intervals. D compares the consistent projected reaction and the same signed law at the line iterate for mixed case 2. Only the projected reaction enters those consistent mechanical rows.

### Failed controls and the C++ operator

The Stage 10D unsplit, ambiguous, translated and cancellation tables reproduced byte for byte, as did the transverse section table. The known split restores 1.249135 at the stationary point. An unchanged set of eight samples can represent two ramps requiring opposite off-grid decisions. Extending columns as constants missed 11 of 99 signs. Strong Q1 normal constraints on the 8×8 grid gave best relative nodal errors of 4.16×10⁻¹⁶ on axis, 0.9183 at 23° and 67°, and 0.9371 at 45°. These controls rule out inferring a transition from those fixed samples.

For the straight trace use physical arc length $ds$ and normal distance $dz$. At each line point $i$, $V_i=\sum_j w_{ij}q_{ij}$ in m/s with $w_{ij}$ in m. The adjoint returns $f_i$ to each cut point, since for arbitrary $\delta q$

$$\sum_i l_i f_i\delta V_i=\sum_{ij}l_i w_{ij} f_i\delta q_{ij}.$$

The same weights integrate actual power. The mechanical test contracts the returned stress with an FE test strain. For fixed geometry and phase, $\delta f=R'\delta b/(1+CR')$ includes the midpoint age derivative. The derivative of the elastic weak action uses $2G(\delta\epsilon-\delta a P)$. This is an assembled action and its tangent on the owned cut points, without a global cut-based Newton solve.

`probe.cc` and `cuts.h` run as an ASPECT postprocessor with real cell ownership, explicit projected feet, deal.II FE shapes and actual material responses. They manufacture nodal fields on the real mesh. They do not read an evolved nonuniform Simulator history. The 1 m connected trace lies in a 2 m square. Its normal interval [−0.4,0.4] m is split at every cell boundary. Each owned subinterval contributes exactly once. The Q1 phase samples $0.25\,\mathrm{clamp}((z-0.05)/0.1,0,1)$. The lower Q1 prestress reaches 95 MPa below −0.16 m. Its support is disjoint from damage, allowing a compatible zero-strain, zero-reaction parent. The tangent displacement nodes sample

$$u_t=(58\ \mathrm{MPa}/G)\max(z,0)\,S((s-p)/0.18),\quad S(r)=3r^2-2r^3$$

with the argument clamped to [0,1], plus signed reversal and test variations. The Q2 gradient is symmetrized and made deviatoric. $G=80/3$ GPa, compression 70 MPa, $h=0.125$ s, $a_{\rm RSF}=0.0137$, $b_{\rm RSF}=0.010$, $D_c=1$ µm. Each connected initial age is $1+0.25s$ seconds using s in metres. Affine continuation beyond the outer labels is used only with this affine initial field. Outside the trace there is no active query. No extrapolation across gaps was tested.

The probe integrates the signed free load and mobility, solves for one reaction and reevaluates the local response everywhere, including the virgin part of the section. Opposite local rates are retained. Original double moments with a 5×10⁻¹⁵ relative scalar stop missed the work comparison by 1.63×. Long-double accumulation before the double MPI reduction and an 8×10⁻¹⁶ scalar stop gave worst matched work, virtual work and rank ratios 0.222, 2.65×10⁻⁶ and 0.139. The maximum absolute power difference before line weighting was 4.37×10⁻¹¹ W/m². Fixed-geometry central differences at 0.0005 and 0.00025 with extrapolation, plus one-sided changes at rest, gave maximum errors 7.29×10⁻⁵ Pa in force, 3.59×10⁻¹² in normalized drive, 8.86×10⁻⁹ in the weak action and 2.25×10⁻¹⁵ m/s in rate.

### What mesh and integration refinement resolve

`cut_reference.py` independently reconstructs the FE fields on rescaled transverse cuts with a log-speed root. `cuts.csv` separates matched roots, the same Q8 fields, Q24 checks and continuous loading. There are 9,784 queries per grid per layout at 0°, 23°, 45° and 67°, at shifts 0 and 0.37. The matched scalar-root ratio stayed below 1.82×10⁻⁵. Independent FE evaluation exceeded the matched gate near zero, with a worst ratio 10.90. See C for that discrepancy.

The physical fixed crossing is 0.418539341 m at $p=0.371$ m. The moving crossing is $p=0.452460659$ m at $s=0.5$ m. The original linear interpolation in `cuts.csv` gave 37.91 µm for the finest moving error. `crossings.csv` instead subdivides the measured FE sign bracket twice into 256 intervals, with half ranges of 7.63 nm fixed and 38.15 nm moving. Both ranks agreed on every bracket sign. The table uses these refined measurements.

| N per side | Max fixed error (mm) | Max moving error (mm) | Max force on physically stopped section (MPa) | Wrong / 2,000 | Resolved from two meshes | Max physical power error at 64 panels (W/m) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4.2663 | 4.9292 | 2.467 | 20 | — | 215.28 |
| 32 | 0.70086 | 0.75507 | 0.5741 | 2 | 1,852 | 36.40 |
| 64 | 0.09344 | 0.05883 | 0.1710 | 0 | 1,968 | 5.74 |
| 128 | 0.01217 | 0.00947 | 0.03541 | 0 | 1,992 | 2.17 |

For each adjacent mesh pair the diagnostic marks points where the fine free margin exceeds the maximum change in drive across all sampled sites and orientations. It uses no continuum values to classify them. Every marked sign agreed with the continuum. This is an empirical uncertainty estimate, never a rule for accepting growth.

Physical reference power is 1,901.9335 W/m and force 29.21233 MN/m. Increasing line integration from 4 to 64 four-point panels reduced the pure physical power quadrature error from 46.55 to 0.107 W/m. At N=128 the total force error with 64 panels was at most 284 N/m. At the separate normal-order samples, Q2 to Q16 differed by 392 kPa on the coarsest grid, Q8 to Q16 by 1.55×10⁻⁵ Pa. Refining the normal rule cannot repair the spatial field. On the shifted 23° grid at N=128 the open-interval query at s=0.5 m gave 46.6674 MPa, 0.4852 nm travel and 1.37439 s trial age.

**Raw decisions.** The virgin interior Bernstein test integrates $60{,}000[1-((95\,\mathrm{MPa}-f)/85\,\mathrm{MPa})^2]$ against the original shape and physical area. Negative means release for a free lower bound. The weighted effective positive onset is $\bar f+\sqrt{(85\,\mathrm{MPa})^2-\mathrm{var}(f)}$. The real frozen bounds coincide, so the replacement residual is zero. All 96 Cartesian cell signs on N≥32 agreed at line order 12. Three margins were below the measured common error envelope including line refinement. At N=128 the worst raw error was 7.20×10⁻⁵ J/m and onset error 1.83 kPa.

The rotated fixed test had 0/64 wrong signs. Shrinking the span to $0.2/N$ m while approaching the threshold from the retention side gave 29/64 wrong signs with 1 and 2 mm samples. `narrow.py` split the integral at projected vertices and strip intersections. At N=128 the Q4 to Q12 change was at most 8.58×10⁻¹⁶ J/m. The physical margin was 4.92×10⁻⁶ J/m and measured field error up to 4.45×10⁻⁵ J/m. Three of eight shrinking signs were still wrong. Holding 12.5 mm fixed instead resolved all eight on that mesh.

**History.** `sequence.csv` uses eight prescribed free-load states at 23° with arrest and reversal. Only the 32 fixed material ages advance. The minimum age rose from 0.01320 through 0.26320 to 0.51320 s at rest. At N=128 the maximum matched age error was 2.23×10⁻¹⁵ s. Against continuous loading the peak age and accumulated travel errors were 0.001337 s and 0.168 µm. `between.csv` interleaves 31 read-only queries using the same current parent before every update. All actual station records and age files remained identical. A separate leave-one-out diagnostic kept the measured load and mobility at each interior label and interpolated its age from its neighbors. At N=128 it missed by up to 1.223 s and 16.24 kPa with no sampled sign changes. This measures sensitivity to missing information. The true age between labels remains unobserved.

## C · Cancellation versus projection

### Scalar law and high precision

Fix age in the Stage 10D signed law ($a_{\rm RSF}=0.0137$, $b_{\rm RSF}=0.0156$). Prescribing $V=\pm1.2076836943\times10^{-22}$ m/s yields ±17.35010 MPa. A true prescribed 10⁻³⁸ m/s still produces 0.0028578 Pa. In a free section $V+C f=b$, $f=R(V)$, $C$ has units m/(Pa s). Monotonicity and $R(0)=0$ imply $C|f|\le|b|$ and $C|\delta f|\le|\delta b|$ at fixed positive $C$. For computed states add the absolute residuals to the right. For two capacities also include $|\delta C|\,|f_{\rm ref}|$. At $C=0$ solve $V=b$ directly. The entirely virgin free control has $b=0$.

For stage duration $h$ and relaxation factor $B$, the resolved predictor $T$ gives

$$\mu=\frac{F}{GBh},\qquad q_{\rm free}=\mu(T-GBa_n/H),\qquad C=\sum w\mu.$$

For compatible $a_n=H_n(t_n-f_n)/G$, $0<H_n\le H$, the absolute free moment is bounded by $\sum w\mu(|T|+B|t_n-f_n|)$. The code uses the material's stable point response. The check evaluates this finite-$H$ identity independently. The virgin term contributes zero. The test spans $B=1,1/2$ for a one-second material stage. It does not extend the elastic endpoint scheme to finite Maxwell relaxation.

`cancellation.h` generates compatible ±95 MPa parents and a quadratic perturbation $\pm[30\,\mathrm{MPa}(\xi^2-1/3)+\mathrm{offset}]$ over 0.4 m. `scalar_check.py` solves the original and rounded moments in 80-decimal arithmetic. Both signs, offsets 0, 10⁻⁷ and 10³ Pa and eight mobilities give 96 cases per layout. The elastic positive zero-offset series reduced $C$ from 2.96×10⁻¹² to 6.64×10⁻⁴² as damage fell from 0.25 to 10⁻³⁰. Absolute free load fell from 2.25×10⁻⁵ to 5.05×10⁻³⁵ m/s and its spurious signed remainder from 2.75×10⁻²⁰ to 5.68×10⁻⁵⁰ m/s. The signed error scales down with mobility, with considerable variation in its ratio.

| Maximum absolute contribution (m/s) | Magnitude |
|---|---:|
| Rounded quadrature nodes and weights | 8.75×10⁻²³ |
| Stored parent and strain input | 1.59×10⁻²⁰ |
| Point response arithmetic | 2.43×10⁻²⁰ |
| Serial accumulation | 8.45×10⁻²² |
| MPI order | 4.24×10⁻²² |
| Scalar balance residual | 1.72×10⁻²⁵ |

Maxima occur at different states. The worst total load error was 4.05×10⁻²⁰ m/s. The remaining ideal-force discrepancy exceeds the 10⁻¹⁰ Pa absolute criterion at some near-rest states. There is no clipping or sticking threshold.

**Independent oblique check.** The first different quantity in 18 small signed cases was the cut integral of the FE directional derivative. `oblique_precision.py` recomputes the geometry, polynomials and integrals directly and by parts. Eight of nine distinct cuts cancel below 10⁻⁸⁵ m/s despite opposing contributions up to 3.57×10⁻⁶ m/s. At N=32, 23°, shift 0.37, s=0.309308449 m, the discrete load genuinely equals −2.36423×10⁻¹⁵ m/s, producing −0.0001384 Pa where the physical reference is at rest. More precise summation alone cannot restore the physical field there.

### Consistent coupled line

The actual `NodalCohesiveTransfer` assembles $MV+Kf=b,\ Mf=Q(V)$ on three unit segments, with $K=\int NN^T\mu\,dA$ and the existing composite line rule for $Q$. The first segment in the mixed test has zero mobility. The manufactured target is $(-u/2,u,\pm0.5\times10^{-6},\pm10^{-6})$ m/s for $u=0,\pm10^{-28},\pm10^{-23}$. `matrix_check.py` solves **all four** physical rates and their tangent independently with the measured rounded right hand side and mobility. No scalar inequality is applied to this matrix.

* All-virgin and uniform mobile controls passed. The stock solver returned failure in all five serial mixed cases and three paired cases. On two ranks the ±10⁻²³ cases returned success with residual 2.01×10⁻¹⁶ against 2.60×10⁻¹⁶. For the specified load derivative the first nodal reaction slope was −3.339×10⁹ Pa versus −5.607×10⁷ Pa independently at that very iterate.
* The private reformulation eliminates the exact immobile row $2V_0+V_1=0$, scales $V_1=2\times10^{-6}\exp(-0.75/0.0137)\sinh y$ and measures the fast rates in µm/s. The perturbation has $\delta b_0=0$. No rates are pinned. Both layouts passed all scaled mixed cases with maximum balance residual 4.97×10⁻¹⁹, law residual 2.36×10⁻⁸ on the force moments, reaction error 1.48×10⁻⁷ Pa, and relative directional difference 3.07×10⁻¹¹ using perturbations ±10⁻⁵ and ±5×10⁻⁶. Global power defect $|V^T(Mf-Q)|$ stayed below 9.56×10⁻¹⁵ W/m.
* **Elimination alone suffices in this fixture.** Keeping all remaining unknowns in m/s, with the same initial rates, passed all ten mixed runs with maximum relative derivative difference 5.31×10⁻¹¹. This took 11, 15 or 25 evaluations (mean 18.2) versus 11 each with scaling. In case 4 the full Jacobian has infinity-norm condition 4.72×10¹⁷. At the stock two-rank iterate the exact slow rate derivative is 1.50×10⁻²¹ m/s. Independently rounding the Jacobian once and solving it directly gave a constraint defect $2\delta V_0+\delta V_1=-1.36\times10^{-19}$ m/s and −4.86×10¹⁰ Pa. Imposing the row exactly on the same rounded data recovered −5.607×10⁷ Pa. See `tangent.csv` for these fixed-iterate tests. The unscaled reduced solve is the simpler control for this known immobile row. A general trace may have no such row.
* The accurately projected midpoint force in case 2 remains 6.607224 MPa at a speed of order 10⁻⁴³ m/s. In case 4 the 8.3835 MPa projection and 13.631 MPa signed-law value at the same midpoint fall on opposite sides of 10 MPa. With the whole $4x(1-x)$ test the projected and sampled force rows are **both negative**, −2,481 and −3,678 J/m per unit transverse width. A point decision cannot stand in for the integrated row. These diagnostics compare the same $R$ on the solved line iterate before and after projection.

**Consumer audit.** In `phase_field_fault_assembly.cc` the point response and damage row consume the interpolated solved traction. Endpoint recovery copies the solved vertex rates and tractions. The accepted history serializes those stage tractions and the nodal friction benchmark writes them. The resistance law advances material ages from rates at acceptance. The private instantaneous endpoint diagnostic is distinct. No path here feeds a rounded sum of final resisted rates back through RSF.

## D · Rigid translation and rank dependence

**Motion.** Stage 9D's original second step combined two outflows (−86.849 and −86.797 nm) with +4.459 nm mechanical change to give −169.186 nm. A zero-change criterion would discard real exchange. That general transport path has not been repaired.

`translate.py` uses a different, compatible parent under real stationary mechanics and a privately implemented exact affine departure on either side. At $u_x=10$ µm/s, each of the four half steps translates 1.25 µm. On $0\le x\le W$, set $d(x,y)=d_0(y)(0.999-0.001x/W)$, $t=t_0(y)$, $a=Ht/G$. The inlet continues that polynomial. The two accumulated shears start at $a_0$ times the taper and twice its magnitude. They are translated separately from recoverable strain. The horizontal Bernstein rows move by their measured slope. The equilibrium reconstruction uses $Y=t/(Gg)$ only for this bounded case with $g>10^{-6}$. Stress is constant along the characteristics. This replaces the general remap for this manufactured solution.

`translation_check.py` integrates the departure strips at orders 8 and 16. The first incoming shear contributions were 115.731 and 111.716 nm, a net +4.01505 nm. Across all four legs the shear balance error stayed below 5.27×10⁻¹⁸ m, phase mass error 2.85×10⁻¹⁶ m, absolute inventory error 3.44×10⁻¹⁷ m and total energy defect 1.46×10⁻¹⁶ J/m². The two mechanical changes were at most 1.74×10⁻¹⁹ m in absolute local shear. `motion.csv` retains every incoming, mechanical and outgoing change, wall work, bulk, spring and surface contributions. Both rank layouts returned identical physical arrays.

The ordinary direct factorization attempted to project a nearly solenoidal guess. Row 6 ended at 2.39456×10⁻³⁵ against a 1.87863×10⁻³⁵ budget. The final relative residual was 3.79669×10⁻¹⁰ against 8×10⁻¹³. The existing distributed continuity check accepted the initial guess. Mechanics residuals 2.07×10⁻²⁰ and 6.22×10⁻²⁰ required zero corrections. The two-step runs took 7.83 s on one and 5.43 s on two ranks. The direct failure remains recorded.

**45° Stage 4B control.** `rank_load.py` locates each constrained row by a physical cell quadrature point and local shape before the first Krylov normalization. Initial fields, arriving tensors, fixed lift and phase loads match. Of 16,770 velocity and 2,145 pressure rows, 323 and 32 loads differed by at most 5.42×10⁻²⁰. The first differing cell has coarse ID 341, first site $(0.969805164,0.001055164)$ m, shapes 9 and 11. The coordinates identify a cell by its first integration site. The independent solves took one correction each, 60 and 59 FGMRES iterations and final true relative residuals 1.41×10⁻¹³ and 1.29×10⁻¹³.

| Intervention | Recovered zz / xy failures | Published zz / xy failures | Peak published zz / xy (Pa) |
|---|---:|---:|---:|
| Original independent solves | 9 / 34 | 9 / 32 | 1.53×10⁻⁸ / 3.17×10⁻⁸ |
| Common correction, diagnostic | 0 / 0 | 0 / 0 | 7.28×10⁻¹² / 0 |
| Same constrained load, independent solves | 0 / 0 | 0 / 0 | 1.92×10⁻⁹ / 1.43×10⁻⁹ |
| Pressure accumulated once per cell | 0 / 0 | 0 / 0 | 1.64×10⁻⁹ / 1.47×10⁻⁹ |

The original stress rank gate is $10^{-8}+3\times10^{-11}|x|$. The pressure-only change removed the 32 pressure differences while retaining the 323 velocity differences. Both-block local accumulation passed too. `load.csv` records the incoming load **before** the serial-load substitution and `tensors.csv` separates recovery, DG projection and transport. The experiment isolates a sufficient source of amplification in this fixture. It provides no general guarantee of partition independence.

## R0 · Existing mature path and regressions

The 60° balanced BP3 startup crop uses the public plugin and fresh initial conditions. It excludes the 40 km junction. The baseline and combined candidate both completed initialization and four positive free steps (1,755.46, 2,140.40, 2,609.41 and 3,181.20 s) with zero cuts. Initialization needed 1 Newton correction and 24 Krylov iterations. Each positive step used 4 and 156. Final bulk and section residuals were 3.95×10⁻¹⁰ and 1.15×10⁻¹⁴ against 5.48×10⁻⁵ and 10⁻¹². Free final peak rate was 3.520×10⁻¹⁰ m/s, maximum slip 5.217 µm and minimum age 17,678.67 s.

`bp.sh` compares candidate profiles and raw compression files byte for byte to the corresponding fresh baseline for free, serial, restarted, mixed creep, fully prescribed and two timestep-ceiling cases. Split and uninterrupted profiles matched. The observer's native tensor samples are shared after these comparisons. It reconstructs the physical compression, lift, filtered normal stress, midpoint ages, independent section force and work at 101,704 sites. Omitting the lift would change shear by up to 2.82 kPa. Mixed and prescribed final constraint work was −85.65 and −240.79 J/m. The maximum free force ratio 2.83×10⁻¹³ and work defect 1.94×10⁻¹⁰ J/m passed 10⁻¹² and 2×10⁻⁷ J/m. Every non-timing column of `mature.csv` matched, including the final free minimum native band compression of 49,998,757.92 Pa.

Two interleaved free-crop repeats per executable used two ranks, one numerical thread per rank. Baseline 17.30 and 16.05 s at 303,940 and 304,180 KiB. Candidate 15.70 and 16.25 s at 304,536 and 304,672 KiB. Peak RSS is the maximum for a launcher child. It excludes any sum over ranks. The second series gave 16.50 and 16.30 s for baseline, 16.70 and 17.36 s for candidate. Timing order reversed. Across the four repeats per build the mean times were 16.54 and 16.50 s. The short timings do not establish a speedup. The candidate is private to the cohesive route, so only the unchanged mature calculation runs in this comparison.

Serial units passed 3,490 assertions in 86 cases. The two-rank signed/cohesive subset passed 12 cases per rank (222 and 223 assertions). All five additional control groups passed (Newton, hanging, stage, closure and prescribed). Scoped CTest passed 12/13, including fault-disabled controls. **pressure_constraint failed** on statistics row 20, columns 13 and 14. Minimum and average pressure differ from the checked-in values by 2.5×10⁻⁶ and 2.0×10⁻⁶ Pa. A separate unmodified Release run returned the identical normalized statistics and reference files. The failure remains open on this SDK.

## Reproduction and review order

**Baseline.** The reviewed and actual starting commit was `86b6503099526048b9cd4eb30cd03d613df7778e` on `experiment/nodal-cohesive-friction`. No staged or tracked edits. The 131 pre-existing untracked entries included the assignment. The initial porcelain digest and resource snapshot are in `PROGRESS.md`. There was no compatible-history directory. Nothing here needs the optional August archive or an untracked oracle.

This host has Linux x86-64, ASPECT 3.1.0 Release, deal.II 9.6.2 (32-bit indices, AVX), Trilinos 14.2.0, p4est 2.8.7, GCC 12.4.0, Open MPI 5.0.6, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1 and Matplotlib 3.11.2. The matched SDK banner contains its older configure-time revision `b67c17095`. The release objects were reused from Stage 10D. The installed source, headers, tests, unit tests and benchmarks were unchanged from `77d4e19bf` through the reviewed base. Use the actual hashes, including the baseline `45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a`. Relink hashes can differ with scratch paths.

**Clean command from the worktree root.** Provide an absent destination with about 6 GiB free, the handoff SDK and the existing BP3, pilot and hanging-node fixtures. The normal driver uses the tracked Stage 4C release relink. `STAGE11_RELEASE_DIR` may specify a directory of matched objects and executable instead. Use a local MPI environment with socket access. The script fixes one numerical thread per process and makes fresh checkpoints.

```bash
bash refactoring/phase-field-fault/results/overnight-reconstructed-fault/verify.sh /tmp/rf11-review-clean
```

The grouped sequence is `prepare endpoint combined cycles prior sections between narrow crossings motion partitions mature regress review`. The file `completed` records successful groups. A group can be passed after the scratch path once its prerequisites exist and its output directory is still absent. `measure` contains the tables and figures. Raw runs and binaries stay in scratch. The original pressure mismatch and named linear failures are recorded adverse outcomes. In particular, a completed driver does not turn those into passing tests.

**Smallest useful repeat for the remaining spatial question.** Reuse the prepared Release and coupled binary, Stage 10D deck and C++ probe. On a clean destination the following command rebuilds their prerequisites. It also repeats the stationary publication checks.

```bash
bash refactoring/phase-field-fault/results/overnight-reconstructed-fault/verify.sh /tmp/rf11-spatial-next prepare endpoint combined prior sections between narrow crossings
```

Review the table first, then the two figures, `projection.csv`, `simulator.csv`, `cycles.csv`, `crossings.csv`, `between.csv`, `matrix.csv` and `tangent.csv`. The material and geometry calls behind them are easiest to inspect here.

```text
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
refactoring/phase-field-fault/results/overnight-reconstructed-fault/probe.cc
refactoring/phase-field-fault/results/overnight-reconstructed-fault/cuts.h
refactoring/phase-field-fault/results/overnight-reconstructed-fault/cancellation.h
refactoring/phase-field-fault/results/overnight-reconstructed-fault/verify.sh
```

### Local commits

| Commit | Evidence |
|---|---|
| `b2eeec08e` | Independent solved section and contract |
| `2e2ab5063` | Private Simulator histories, equilibrium, station lookup, restart and retry |
| `e8d44d850` | FE normal cuts, weak return, signs and work |
| `38c22e289` | Signed scalar and mixed consistent equations |
| `dd1495fff` | Oblique high-precision checks and evolving material ages |
| `ce9a9e217` | Manufactured rigid translation and departure strips |
| `b261f1877` | Partitioned loads, tensor comparison and pressure accumulation |
| `2e397603c` | Signed six-step Simulator refinement and linear controls |
| `0c40c566a` | Shrinking receiver with resolved integration |
| `36f8411dd` | Read-only queries during nonuniform history evolution |
| `3a24ced66` | Integrated mixed-line row and power |
| `242f2337b` | Nested FE crossing measurement and mesh-only error estimate |
| `d4803a5e2` | Exact row elimination and tangent conditioning |
| `122a0e379` | Grouped verification, BP3 controls, costs and figures |

### Audit trail

The first measurements used `/tmp/rf11-86b650309`. Its `builds.sha256` paths are relative to that scratch root except for the two handoff plugins, which are worktree-relative. The second run reused exactly those Release objects. These are the grouped commands from the worktree root. The supplemental groups were added during the run. The second set of identities is in `replay.sha256` relative to the replay root, with `final-sections` pointing to the final probe run and handoff libraries relative to the worktree.

```bash
g=refactoring/phase-field-fault/results/overnight-reconstructed-fault
w=/tmp/rf11-86b650309
r=/tmp/rf11-replay-2e397603c
STAGE11_RELEASE_DIR="$w/bp/final" bash "$g/verify.sh" "$r" prepare endpoint combined cycles prior sections motion partitions mature regress
bash "$g/verify.sh" "$r" narrow crossings between
bash "$g/verify.sh" "$r" review
```

After adding plain elimination, the final section suite was rebuilt against the matched second executable and the fresh Stage 10D deck. The following block uses a separate absent destination. It exercises the final C++ probe without creating another physical restart.

```bash
s=/tmp/rf11-fixed-driver
mkdir "$s" "$s/measure"
ln -s "$r"/{10d,combined} "$s/"
sha256sum "$g/verify.sh" > "$s/driver.sha256"
bash "$g/verify.sh" "$s" sections between narrow crossings
sha256sum -c "$s/driver.sha256"
```

In a preliminary supplemental pass the shell read a changed tail of the driver after all four section groups completed. The process returned 2. The separate run above used a fixed script (SHA-256 `72265af13c8f49cf783663b5822702fe9a7883e61851d4ac362c9a22836dcf1b`) and exited 0. All 16 numerical files, including the plot samples, matched the preliminary outputs exactly. The late plain-elimination control leaves the original scalar and matrix records byte-identical. The full second trajectory series also matched the first in all 42 short-run and 24 six-step rows after removing wall time and memory. The 45° load and tensor tables matched exactly.

The earlier long shell invocation also read the edited tail after recording `regress`. It attempted to create the existing baseline directory again and exited 1. No prior outputs were replaced. The separate `review` invocation exited 0. All groups completed. Comparison of the final evidence from these runs reproduced all 27 CSV files apart from timing and memory, both figures byte for byte and the same pressure discrepancies in all four normalized statistics comparisons. These results are from grouped execution. The full default command was not run uninterrupted after the last edit.

The final driver also rebuilt the four Release unity objects in an absent scratch directory without the optional cached Release directory. All four objects and the executable matched byte for byte. The independent controls and units passed again. The commands were

```bash
bash "$g/verify.sh" /tmp/rf11-prepare-final prepare
bash "$g/verify.sh" /tmp/rf11-prepare-final prior
```

The six standalone C++ files match AStyle 2.04 with the checkout options and a single trailing newline. All shell drivers passed `bash -n`. The final checks from the repository root are

```bash
base=86b6503099526048b9cd4eb30cd03d613df7778e
git diff --check "$base" HEAD
git diff --exit-code "$base" HEAD -- source include unit_tests tests benchmarks
git status --porcelain -uall | diff -u /tmp/rf11-86b650309/status -
git log --oneline "$base"..HEAD
```

The scoped diff passed whitespace checks. Only this results directory and the working record changed. The 131 unrelated untracked files remain outside the commits. No jobs remain running and no commits were pushed.

### Remaining scientific decision and next implementation step

**Should the next private nonuniform mechanical solve enforce section balance directly at line quadrature points with the paired normal-cut return?** I recommend this test. The mixed consistent projection transfers a finite reaction into an immobile interval even after exact row elimination. The cut operator substantially reduced this error with mesh refinement. Those observations justify a coupled comparison. They leave the general spatial discretization and age resolution open.

The smallest next implementation is one connected straight, frozen segment with a nonuniform load and a compatible native parent. Assemble the verified cut action and its directional derivative in the actual global Newton rows. Keep the existing material labels fixed during the trial, query them separately, compare station work with independently refined mechanical quadrature and rerun the rollback and restart checks. Assess resolution by changing the supplied segmentation between fresh runs. Keep the mature R0 route separate. No extension to formation, arbitrary moving support, contact networks, AMR or a full earthquake cycle follows from these experiments.
