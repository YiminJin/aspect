# Stage 17A · Verification record

## Scope and replay

Started from `6888de86c2c92d9779f93787bdcdd1c59c1ee6c4` on `experiment/nodal-cohesive-friction`, clean tracked tree. The 164 pre-existing untracked entries include the assignment. The initial individual-file status has SHA-256 `f2365da6b08bed91fdf6186950bc91d5c8466be70007c230149b9c93ceec89ad`. No ASPECT solve, production edits, manuscript, new geometry extractor or checkpoint conversion. No cluster or network use.

From the checkout root, with Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2, run

~~~bash
a=refactoring/phase-field-fault/results/curved-section-measures
bash "$a/verify.sh"
~~~

The script checks 16D, computes the kinematics, solves the radial problems, runs strengthening then weakening and renders the figure in a fresh ignored directory. One serial process at a time, one numerical thread, no MPI. The final repeat took 7.27 s wall time, 7.01 s user time and 93,680 KiB peak resident memory. All CSVs and the PNG reproduced byte for byte here. Use the numerical checks across machines. The raw residuals depend on floating-point evaluation. The following are the comparison and plot-only commands on this machine.

~~~bash
a=refactoring/phase-field-fault/results/curved-section-measures
diff -qr "$a/data" build-17a-GUwZUBqt/data
MPLBACKEND=Agg python3 "$a/figure.py" build-17a-GUwZUBqt/data
~~~

The normal straight-strip path inspected was `Simulator<2>::solve_coupled_fault_newton` → `GrowingFault::advance_step` → `CohesiveFaultSystem::assemble` → `assemble_stationary`. It gathers `StationaryMoments` using dr, solves a signed scalar return with the accepted station age and applies the correction with physical area weights ds dr. The material's `CohesiveCurveHistory::accept_endpoint` publishes the trial. On a flat strip all three weights are one. These tests exercise a separate one-dimensional FE operator. Curved ASPECT assembly, reconstructed ownership, transport, frame changes, MPI and publication on a moving curve remain untested.

~~~text
source/simulator/solver_schemes.cc
source/simulator/solver/growing_fault_step.cc
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver/stationary_cut_assembly.cc
source/material_model/phase_field_fault/stationary_cut_history.cc
source/material_model/rheology/rate_and_state_friction.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
~~~

The retained 16D check independently verifies the quarter-integrated travel and age recurrence, opposite trends, phase freezing and work ledger in the original tables. Reprocessed the existing 16D exports in a separate destination and checked them against the committed benchmark. A negative control changed the last frozen speed from .026495702182 to .030495702182 m/s and was rejected at the fourth quarter. The original 16D full runner invokes this comparison after its unrounded field checks. The saved native parent and the hold copy both retain digest `81bf2c41ef3a27d53db09df56717b88127c91a5d6856a748f71aee77457be884`.

~~~bash
h=refactoring/phase-field-fault/results/fixed-load-damage-feedback
python3 "$h/regression.py"
python3 "$h/compare.py" build-16cd-57cebf044/direct build-17a-6888de86c/hold
python3 "$h/regression.py" build-17a-6888de86c/hold
~~~

## Kinematics and work

The independent rate reference integrates monomial moments. For the reciprocal it sums 32 terms with the normalized tail bounded by $.2^{32}/.8<5.4\times10^{-23}$. Profiles in units of $q_0=1$ s⁻¹ are $(1-x^2)^2$, that field times $1+.75x$, $x(1-x^2)$ and the latter plus $10^{-9}(1-x^2)^2$. The last two have normalized plain integrals 0 and $1.06667\times10^{-9}$. All errors use $\int|q|\,dr$ as scale. Rigid rotation and a quadratic angular velocity test the polar gradient, including subtraction of bulk rotation. The latter has .8 rad/s total angular difference and .105672874 rad/s from the prescribed biased fault shear.

| w/R | Odd, area | Odd, rotation | Symmetric, rotation minus plain | Biased, rotation minus plain |
|---:|---:|---:|---:|---:|
| .2 | .05333333 | −.05426847 | .00617802 | −.01698955 |
| .1 | .02666667 | −.02678159 | .00152891 | −.00993793 |
| .05 | .01333333 | −.01334764 | .00038127 | −.00533778 |
| .025 | .00666667 | −.00666845 | .00009525 | −.00276248 |

Entries are in units of $q_0w$. Width stays fixed. The exact flat case gives the same rate for all k. At fixed geometry the maximum normalized rotational quadrature errors at orders 4, 6, 8, 12 and 20 were $4.83\times10^{-5}$, $5.12\times10^{-9}$, $5.37\times10^{-13}$, $1.05\times10^{-15}$ and $2.71\times10^{-15}$. The final check requires $10^{-13}$ to allow summation error. Plain and area profiles integrate to roundoff by order four.

For three unequal angle intervals with mixed signs of reaction, a transfer matrix and a separate physical area evaluation agree to $2.3\times10^{-8}$ Pa pointwise and $5\times10^{-11}$ W/m in virtual work. The test uses the independently evaluated area $r\,dr\,d\theta$ and acts on arbitrary shear directions. The rotation row gives −90,866.95 W/m. Uniform return gives −78,049.26 W/m against the absolute scale 225,190.93 W/m. That control must fail by at least 1% of the scale. The arbitrary virtual power is allowed to be negative.

In the flat test, translating the asymmetric profile by 5 mm in the complete 40 mm interval moved its centroid 5 mm and changed H at a marked point from 1.5 to .6328125. The translated shear integral stayed 15.771429 mm/s. Shifting just the origin by 3.7 mm left even the material point unchanged. Increasing H on the original support skewed toward the positive side moved the centroid .20408 mm and raised the integral to 21.988571 mm/s. These are imposed profiles.

The annular reference-length test uses the biased shear and a local return compatible with weakening A at age 1 s for each baseline. It preserves the instantaneous local fields when changing radius by 5%. The angle labels and walls do not move. Total shear at the reference changes from 58 to 52.60771 MPa and total torque remains 3.644247 MN per unit thickness. The power of the rotational choice is 387,632.40 W/m before and after. At unchanged age the law minus the required reaction is +2.78038, −.03290 and +5.46074 MPa for plain, area and rotation respectively. The separate constant-rate 50 µs age test holds each kinematic speed prescribed. It does not advance an annulus in equilibrium.

## Radial displacement and multiplier

The half-width w is .01 m, walls $R\pm2w$, $H=1.5(1-x^2)^2$ on support and zero outside. This frozen profile is prescribed independently of AT1. The analytical solution uses the exact full-wall bulk integral and adaptive quadrature for the dimensionless compliance moments. The radial discretization uses continuous cubics with Gauss 8 per element and fitted support edges. It solves unit outer load and unit resistance with one factorization. It never enforces the known radial stress shape. Local shear and stress follow from mapped displacement gradients. Test the locked multiplier and the independent nonzero reaction $f=.6T_R$ at $T_R=58$ MPa. Integrate the analytical displacement separately with Gauss 12 on each nodal interval.

| Cells per w | Max nodal y error (m) | Max T error (Pa) | Max a error | Bulk error (J/m) | Spring error (J/m) |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.24e−8 | 1.42e6 | 2.33e−5 | .0187 | .0429 |
| 4 | 1.08e−9 | 2.82e5 | 2.24e−6 | 3.46e−4 | 7.70e−4 |
| 8 | 8.07e−11 | 4.39e4 | 2.22e−7 | 5.65e−6 | 1.25e−5 |
| 16 | 5.57e−12 | 6.07e3 | 2.43e−8 | 8.91e−8 | 1.96e−7 |
| 32 | 3.68e−13 | 795 | 2.88e−9 | 1.07e−9 | 3.12e−9 |

Maxima span both controls and all radii. Local errors sample the quadrature points. The finest-grid checks require $10^{-12}$ m, 1 kPa, $5\times10^{-9}$ in shear and $10^{-6}$ J/m in each energy. These resolve the smallest reported locking effect while allowing the lower pointwise accuracy of displacement derivatives. The largest measured locked slip is $6.24\times10^{-20}$ m. Loading proportionally from zero gives maximum wall-work discrepancy $5.70\times10^{-10}$ J/m. The relative wall torque and independent directional power errors are below $3.46\times10^{-13}$. The endpoint locked spring energies at .1 are .91894, 3.66173 and $1.77\times10^{-12}$ J/m, respectively. The rotational value tends to zero. Tiny negative remaining compliance estimates arise from subtracting close compliances. The independent square is nonnegative.

## Signed loading and reversal

Fix the inner wall and prescribe $Y=R\Delta\alpha=100$ µm $\sin(2\pi t/P)$ with $P=2$ ms. The actual tangential displacement at the outer wall is $J_oY$. Use exactly the same wall history at a given R for all three measures and both laws. Varying R keeps the amplitude of Y fixed, so the angle amplitude is .001 rad at R = .1 m. All displacement, stress, signed slip and travel histories start at zero, with age 1 s. Use the Stage 16 scales $G=80/3$ GPa, compression $N=70$ MPa, $D_c=1$ µm, $V_0=1$ µm/s, $\mu_0=.75$, $b_\mathrm{rs}=.010$, $\eta_r=4203173.4$ Pa s/m. Use $a_\mathrm{rs}=.0137$ then .009. The local frame, material points, H and line measure are fixed, with no transport or Maxwell relaxation.

The continuum reference inverts the full two-by-two compliance matrix and solves signed A at instantaneous age. A bracketed solve gives the fraction of resistance carried before radiation damping. DOP853 advances signed slip and travel in units of $D_c$, log age relative to 1 s, and separate scaled wall and friction work integrals with the smooth wall drive. Recompute both storage terms from the compliance integrals. Repeat all 24 cases with relative tolerance $2\times10^{-10}$ then $2\times10^{-12}$, absolute tolerance .01 times each, maximum step $P/64$. Locate zero crossings by the sign of $f$. At .1 there is a downward crossing just before midcycle and an upward one near the end. The weakening extrema sampled at 513 times range from +24.08 to +25.17 mm/s and −54.78 to −52.89 mm/s. The downward crossing is a sign change during a very low speed interval. It does not time the peak.

At $w/R=.1$ the FE calculation uses its own measured wall compliance and coupling. For the three choices, $S N b_\mathrm{rs}/D_c$ is .30676, .30681 and .30881 respectively. The positive slope bound derived for prescribed wall motion holds, including weakening. Each step requires one scalar bracketed root in $\operatorname{asinh}(V/V_*(\Theta_n))$. Use the exact positive age at the trial half time, the arithmetic mean of the prescribed wall endpoints and the same incoming slip throughout the solve. Rebuild full-step age from the accepted parent. Recover both tractions at endpoint equilibrium M. The endpoint rate for comparison comes from the instantaneous law at that equilibrium. The shear increments, slip, travel and work use the integrated midpoint motion. The largest absolute engineering strain was .003586, below .005. Maximum travel per step was .2141 $D_c$ at 512 steps and .02675 $D_c$ at 4,096 steps. All roots converged. These bounds refer to this frozen wall-controlled system.

### Uncertainty at w/R = .1

Maximum absolute errors over six combinations of law and measure, 32 cells per w, against the tight continuous solution at 65 common physical times. Torque is per metre of thickness (N m/m). The last column compares a linear interpolation of the downward endpoint reaction crossing with the continuous event. These are sampled errors and a separate localization error.

| Steps | Step (µs) | Slip (nm) | Travel (nm) | Age (µs) | Torque (N) | Rate (mm/s) | Crossing (ns) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 3.90625 | 2.745 | 3.714 | 804.6 | 105.9 | .2128 | 5.600 |
| 1024 | 1.953125 | .6835 | .9260 | 201.1 | 26.37 | .0529 | 1.383 |
| 2048 | .9765625 | .1707 | .2313 | 50.26 | 6.586 | .01321 | .3432 |
| 4096 | .48828125 | .04267 | .05782 | 12.57 | 1.646 | .00330 | .08412 |

| Steps | Friction (J/m) | Bulk (J/m) | Spring (J/m) | Wall (J/m) |
|---:|---:|---:|---:|---:|
| 512 | .1341 | .09469 | .004311 | .07196 |
| 1024 | .03343 | .02358 | .001073 | .01799 |
| 2048 | .008352 | .005890 | .0002679 | .004498 |
| 4096 | .002088 | .001472 | .00006696 | .001124 |

Each halving reduced every common-time error by a factor between 3.5 and 4.5, including resistance. This includes interpolation of the wall motion. At the **end** of the weakening cycle the largest fine-step errors are .0265 nm of travel and 5.21 ns of age, compared with minimum differences between definitions of 174.85 nm and 32.51 µs. The differences in the histories are resolved.

* At 4,096 steps changing from 16 to 32 cells per w changes travel, age, torque and friction work by at most $3.63\times10^{-15}$ m, $2.42\times10^{-10}$ s, $8.27\times10^{-5}$ N and $1.23\times10^{-7}$ J/m.
* At the same common times the tighter ODE tolerance changes these by at most $5.27\times10^{-15}$ m, $2.04\times10^{-10}$ s, $1.98\times10^{-4}$ N and $1.72\times10^{-7}$ J/m. The largest reference energy defect was $5.20\times10^{-11}$ J/m here and $5.00\times10^{-10}$ J/m across all radii.

### Work and arithmetic

The FE midpoint residual and the integrated local shear increment minus the slip increment were bounded by $1.02\times10^{-20}$ and $1.79\times10^{-20}$ m against $10^{-15}$ m. Every step had $f_m V_m\ge0$. Local and section work differed by at most $6.78\times10^{-13}$ J/m. The largest step and cumulative budget defects were $3.66\times10^{-12}$ and $2.74\times10^{-10}$ J/m respectively against $10^{-9}$ J/m. This is discrete energy closure. The time discretization errors in the individual terms above are larger.

| Weakening endpoint, continuum | Wall work (J/m) | Bulk (J/m) | Spring (J/m) | Friction (J/m) | Torque (N) |
|---|---:|---:|---:|---:|---:|
| Plain | 326.97397 | 3.53346 | 9.52872 | 313.91179 | 165170 |
| Area | 311.85456 | 3.21667 | 8.74474 | 299.89314 | 157592 |
| Rotation | 318.21101 | 3.36061 | 9.03812 | 305.81228 | 161079 |

**A failed work check is retained.** The uncorrected displacement solve exceeded the cumulative tolerance on some meshes. At 32 cells per w, 512 steps, weakening and rotational slip, Gauss 8 gave $5.483\times10^{-9}$ J/m with literal R = .1 versus $2.513\times10^{-10}$ J/m at the adjacent floating-point value .01/.1. Gauss 12 at the latter radius gave $1.898\times10^{-9}$ J/m. The sensitivity to one rounding step and the lack of systematic improvement with integration order pointed to cancellation in the nodal equilibrium and wall reaction. Evaluating the weak residual with the gradient and transpose in extended precision and applying one correction with the same sparse LU reduced the three results to $5.22\times10^{-11}$, $2.35\times10^{-10}$ and $6.32\times10^{-11}$ J/m. Endpoint slip changed by less than $3.1\times10^{-17}$ m. Both variants are recomputed in the replay. No tolerance changed.

### Local redistribution

On the first loading leg differentiate the continuum response at .25 ms. With $A=C_B+C_j$,

$$
\dot f=(L\dot Y-V_k)/S,\qquad
\dot T_R=(\dot Y+C_x\dot f)/A,\qquad
q=\frac{H}{G}\left(\frac{\dot T_R}{J^2}-\frac{k\dot f}{J}\right).
$$

Gauss 24 recovers the section rate within $10^{-15}$ m/s and the section power within $10^{-7}$ W/m². At $x=-.5,+.5$ in weakening with uniform resistance, q is +.45937 and −.40682 s⁻¹. Local power is +19.94 and −17.66 MW/m³, yet the area integral per reference length is positive at $2.37\times10^{-5}$ W/m². At 4,096 steps and 32 cells per w the sums of negative contributions alone over the cycle are −35.114 J/m for plain and −71.109 J/m for area. These opposing motions have a continuum explanation.

For rotational slip $C_x=C_k=C_j$ and $q=HV_k/(GJ^2 C_j)$, which has the section sign everywhere on support. At 512 weakening steps the corresponding negative sums decrease from $-1.33\times10^{-4}$ through $-1.58\times10^{-5}$ to $-1.86\times10^{-6}$ J/m on 8, 16 and 32 cells per w. The displacement discretization approximates the radial stress distribution. The small negative part here is consistent with the discretization error. Pointwise dissipation as a physical requirement would distinguish the models in this annulus. The measured positive total alone cannot justify imposing that extra requirement.

### Varying radius

| w/R | Weakening travel, plain (µm) | Area (µm) | Rotation (µm) |
|---:|---:|---:|---:|
| .2 | 6.66e−8 | 2.97e−8 | 3.18e−8 |
| .1 | 8.92439 | 8.50905 | 8.68390 |
| .05 | 15.45712 | 15.37399 | 15.42467 |
| .025 | 16.97188 | 16.95083 | 16.96451 |

These are continuous-time results. At .2 the large bulk compliance leaves very little sliding and no second crossing in the weakening cycle. The change of R also changes the wall response. Use the prescribed shear moments to infer the geometric orders and the matched wall tests to quantify the consequences for sliding. No convergence order for a general curved fault follows from this radius series.

## Reading the evidence

The moving-profile work identity supplies the spring convention and the sign of exchange with changing H. The earlier bend had a 3.97675% scalar transfer shortfall, largely due to overlap. The annulus has unique rays and complete coverage. The differences here persist without that loss. Stage 12C motivates retaining station history. Stage 13A separates physical area integration from the line transfer. The last two studies supply the scales and the future straight-strip control.

~~~text
refactoring/phase-field-fault/results/moving-profiles/BALANCE.md
refactoring/phase-field-fault/results/mature-release/bend-slip.md
refactoring/phase-field-fault/results/normal-cut-label-history/README.md
refactoring/phase-field-fault/results/inclined-cut-operator/CONTRACT.md
refactoring/phase-field-fault/results/first-state-distance/CONTRACT.md
refactoring/phase-field-fault/results/fixed-load-damage-feedback/README.md
~~~

The files below give the kinematics, independent continuum and displacement operators, and the two time integrators with their comparisons.

~~~text
refactoring/phase-field-fault/results/curved-section-measures/kinematics.py
refactoring/phase-field-fault/results/curved-section-measures/sections.py
refactoring/phase-field-fault/results/curved-section-measures/radial.py
refactoring/phase-field-fault/results/curved-section-measures/sliding.py
refactoring/phase-field-fault/results/curved-section-measures/compare.py
~~~

The tables use SI. The first group contains kinematics and the wrong-return control. The next group gives field errors and the locking square. The remaining tables give reference endpoints, sampled paths, independent error comparisons, work checks and the local power probe. In the work tables `corrected=False` preserves the unrefined linear solve.

~~~text
refactoring/phase-field-fault/results/curved-section-measures/data/rates.csv
refactoring/phase-field-fault/results/curved-section-measures/data/quadrature.csv
refactoring/phase-field-fault/results/curved-section-measures/data/virtual_work.csv
refactoring/phase-field-fault/results/curved-section-measures/data/straight.csv
refactoring/phase-field-fault/results/curved-section-measures/data/radius.csv
refactoring/phase-field-fault/results/curved-section-measures/data/radial.csv
refactoring/phase-field-fault/results/curved-section-measures/data/constraints.csv
refactoring/phase-field-fault/results/curved-section-measures/data/reference.csv
refactoring/phase-field-fault/results/curved-section-measures/data/cycle.csv
refactoring/phase-field-fault/results/curved-section-measures/data/pulses.csv
refactoring/phase-field-fault/results/curved-section-measures/data/discrete.csv
refactoring/phase-field-fault/results/curved-section-measures/data/tolerance.csv
refactoring/phase-field-fault/results/curved-section-measures/data/time_errors.csv
refactoring/phase-field-fault/results/curved-section-measures/data/mesh_errors.csv
refactoring/phase-field-fault/results/curved-section-measures/data/balance.csv
refactoring/phase-field-fault/results/curved-section-measures/data/arithmetic.csv
refactoring/phase-field-fault/results/curved-section-measures/data/redistribution.csv
~~~
