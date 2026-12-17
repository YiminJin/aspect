# Stage 17B · Verification record

## Baseline and replay

Started at `013414c616116c5da32d4b3d1ecd54c914f8b131` on `experiment/nodal-cohesive-friction` with clean tracked files. The 166 existing untracked entries include the assignment and optional pilot. The initial individual-file status has SHA-256 `18655022d012d0b1a774888718d166fe0c761e5995d336f7092ed9b30e668808`. The derivation preceded the code. The pilot was unnecessary. All computations were standalone with one local worker, one numerical thread, no MPI. No ASPECT or cluster runs, manuscript edits, production changes or history remap.

From the checkout root run

~~~bash
b=refactoring/phase-field-fault/results/asymmetric-section-softening
bash "$b/verify.sh"
~~~

The runner uses fresh output directories and checks the retained 16D regression, then 17A, then 17B. The complete repeat took 12.55 s wall time, 12.05 s user time and 126,588 KiB peak resident memory on this machine with Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. The two figure and table sets each reproduced byte for byte here. Use the numerical assertions for other environments. These are the comparison commands with the two destinations printed in the final repeat, followed by commands to regenerate just 17B in another fresh directory.

~~~bash
a=refactoring/phase-field-fault/results/curved-section-measures
b=refactoring/phase-field-fault/results/asymmetric-section-softening
diff -qr "$a/data" build-17a-Innp7xVd/data
diff -qr "$b/data" build-17b-buuKoo1s/data
out=$(mktemp -d "$PWD/build-17b-XXXXXXXX")
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 "$b/study.py" "$out/data"
python3 "$b/figure.py" "$out/data"
diff -qr "$b/data" "$out/data"
~~~

The 17A analytical annulus and moving-profile energy identity supply the sign and units. The two 17A starting records have SHA-256 `ba148173278584ce065c5250a756eae75dfc2f8dfe945e609a39240456a078ff` and `d8fa66280e4d1093d9c4abc5d83cc9806319489836cbcc40c46f9971de052480` respectively.

~~~text
refactoring/phase-field-fault/results/curved-section-measures/DERIVATION.md
refactoring/phase-field-fault/results/curved-section-measures/VERIFICATION.md
refactoring/phase-field-fault/results/moving-profiles/BALANCE.md
refactoring/phase-field-fault/results/curved-section-measures/data/cycle.csv
refactoring/phase-field-fault/results/curved-section-measures/data/discrete.csv
~~~

## Recovered parent at 0.59375 ms

Use the weakening branch at $w/R=.1$. Read the full-precision archive, keeping signed U, absolute travel and age separately. The first two coincide to this point in the cycle. Work integrals below start at zero for the **hold**, retaining all incoming elastic energy. Divide the 17A energies by $2\pi R$ to compare J/m². Torque is still for the complete ring in N m/m.

| Record | Y (µm) | U and travel (µm) | Age (s) | V (µm/s) | $T_R$ (MPa) | f (MPa) |
|---|---:|---:|---:|---:|---:|---:|
| Rotation, continuum | 95.6940335732 | 2.2548210845 | .1050583827 | 79.9334501 | 57.4090522 | 53.6832211 |
| Rotation, numerical | 95.6940335732 | 2.2548135281 | .1050591755 | 79.9349524 | 57.4090568 | 53.6832382 |
| Area, continuum | 95.6940335732 | 2.2111558395 | .1097423148 | 79.3097378 | 57.3119279 | 53.7088166 |
| Area, numerical | 95.6940335732 | 2.2111483388 | .1097431368 | 79.3112313 | 57.3119325 | 53.7088337 |

The numerical rotation start differs by −7.5564 pm in U, +.79275 µs in age and +.0015023 µm/s in rate. To isolate hold errors, initialize all main grids from the continuum parent and equilibrate at its Y and U. Local $T$ and a are solved anew at each physical point. Maximum initial errors for rotation follow.

| Cells per w | Stress (Pa) | Shear (dimensionless) | Resistance (Pa) | Rate (m/s) |
|---:|---:|---:|---:|---:|
| 3 | 40501 | 5.10e−7 | 23.39 | 2.97e−9 |
| 9 | 1916 | 1.44e−8 | .03476 | 4.41e−12 |
| 27 | 76.02 | 4.92e−10 | 4.83e−5 | 6.12e−15 |

Separately replay each physical path from its own numerical parent on the original 32 cells per w with Gauss 8. This is the 17A standalone FE state. Reconstitute the original local fields with its nodal displacement operator and compare with the new basis at the same points. Over both measures the numerical parent reconstruction changed stress by at most $3.37\times10^{-5}$ Pa, shear by $3.39\times10^{-16}$ and rate by $2.81\times10^{-16}$ m/s. These are reconstruction differences, distinct from the incoming history mismatch. During the rotation replay changing only the initial data in the continuous solver changes sampled rate by up to .001832 µm/s. Integration error from the numerical parent on the original mesh at 256 steps is below .000000263 µm/s. The two softening paths still agree to $1.62\times10^{-16}$ m/s there.

## Independent solutions

**Continuous reference.** Integrate $C_B$ through the flanks and band. Integrate the three band moments independently for the prescribed base and the coefficient of the ramp, with Gauss 32. Invert the full two-traction system even for rotation. Invert A by a root in signed physical velocity at the instantaneous age. DOP853 advances U and travel in units of $D_c$, age in s, friction and exchange in J/m². Include the analytic derivative of the polynomial ramp in all three compliance moments. Compare the two-traction result against the rotational reduction, including the integral of local q. The observed mean offset is −.0429665411890.

Repeat with Gauss 12, relative tolerance $2\times10^{-9}$ and step ceiling $P/4$, compared with $2\times10^{-12}$ and $P/16$. Absolute tolerances are .01 times the relative values in the indicated variables. At 17 common clocks, the largest variations over the five cases were $1.53\times10^{-20}$ m in slip or travel, $1.68\times10^{-15}$ s in age, $1.06\times10^{-17}$ m/s in rate, $2.80\times10^{-9}$ N in torque and $4.83\times10^{-11}$ J/m² in any energy or work. The reference budgets closed within $4\times10^{-12}$ J/m². These are sensitivity estimates at the tested scales.

**Displacement solve.** Assemble the weak form in the derivation with the first three Legendre polynomials for each displacement derivative, including both flanks. Each step makes two new assemblies and solves two unit load columns at each assembly. Recover station tractions from the measured response. Use the 17A aged midpoint scalar solve and exact constant-rate age update. Rebuild endpoint equilibrium with the new H. Odd cell counts and Gauss 9 place the two fixed probes at interior points. Centered differences around 25 µs use the two neighbouring accepted shear fields at matching material radii. The analytic local rate never enters the FE calculation.

Across 32 runs there were no failed scalar solves or rejected steps. The largest $SNb_{\rm rs}/D_c$ was .31945 or less. The smallest slope bound valid throughout a stage was $1.90996\times10^{-6}$ s. Peak engineering strain was .003364 or less and travel per step stayed below .000324 $D_c$. The test limits .005 and .001 check the small-strain and short-step regime of this study. They do not define a production acceptance policy.

## Separating the errors

The 5,456 steps used 10,944 profile assemblies including the starts. All comparisons of histories below take maximum absolute errors at 17 physical times spaced by 3.125 µs. They do not imply a supremum in continuous time. The following are rotation errors against the continuous reference at 27 cells per w, taking the maximum over fixed, uniform and asymmetric profiles. Travel was checked independently and had the same error as signed slip because every increment was positive.

| Steps | Step (µs) | U (pm) | Age (ns) | V (µm/s) | Torque (N) | Friction (J/m²) | Exchange (J/m²) | Bulk (J/m²) | Spring (J/m²) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3.125 | .3010 | 31.57 | 6.79e−5 | .01162 | 1.64e−5 | 3.76e−4 | 1.73e−5 | 1.10e−6 |
| 32 | 1.5625 | .07525 | 7.891 | 1.70e−5 | .002905 | 4.09e−6 | 9.40e−5 | 4.32e−6 | 2.74e−7 |
| 64 | .78125 | .01881 | 1.973 | 4.24e−6 | .000726 | 1.02e−6 | 2.35e−5 | 1.08e−6 | 6.85e−8 |
| 128 | .390625 | .004703 | .4932 | 1.05e−6 | .000182 | 2.56e−7 | 5.87e−6 | 2.70e−7 | 1.71e−8 |
| 256 | .1953125 | .001176 | .1233 | 2.58e−7 | .0000454 | 6.40e−8 | 1.47e−6 | 6.76e−8 | 4.27e−9 |

The code requires the second-order error ratio within 10% for U, travel, age, friction, exchange and the cumulative budget on each softening path. The fixed profile has identically zero exchange. For spatial refinement compare **asymmetric versus uniform** at the same 256 steps. Differences between these definitions in the rotational problem should vanish. Common integration errors largely cancel.

| Cells per w | U (m) | V (m/s) | Age (s) | Torque (N) | Bulk (J/m²) | Spring (J/m²) | Friction (J/m²) | Exchange (J/m²) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3.92e−15 | 1.61e−10 | 4.10e−10 | .000199 | 1.21e−6 | 1.51e−7 | 2.13e−7 | 1.15e−6 |
| 9 | 6.96e−18 | 2.87e−13 | 7.28e−13 | 3.48e−7 | 2.29e−9 | 1.32e−10 | 3.79e−10 | 2.04e−9 |
| 27 | 7.62e−21 | 4.22e−16 | 1.03e−15 | 1.63e−8 | 2.27e−11 | 5.15e−13 | 5.32e−13 | 2.87e−12 |

The computed compliance mismatch stayed below $2.1\times10^{-28}$ m/Pa. On the fine grid a moving origin changed the radial coordinate x recovered at the same material points by at most $1.56\times10^{-15}$. Both passive copies preserved H, shear, centered q, U, travel, age and rate to recorded precision. The largest sampled stress difference was $4.48\times10^{-8}$ Pa. The largest energy difference was $4.55\times10^{-13}$ J/m².

### Material signs at 25 µs

| Steps, 27 cells per w | q at −5 mm (s⁻¹) | q at +5 mm (s⁻¹) | Max q error (s⁻¹) | Negative integral (W/m²) | Net (W/m²) |
|---:|---:|---:|---:|---:|---:|
| 16 | −.079820 | .087097 | 4.51e−4 | −24558.02 | 4908.02 |
| 32 | −.080153 | .087421 | 1.13e−4 | −24663.28 | 4907.86 |
| 64 | −.080236 | .087501 | 2.85e−5 | −24689.60 | 4907.81 |
| 128 | −.080257 | .087522 | 7.51e−6 | −24696.18 | 4907.80 |
| 256 | −.080262 | .087527 | 2.37e−6 | −24697.82 | 4907.80 |
| Continuum | −.080263 | .087528 | — | −24698.48 | 4907.80 |

Maximum q error is over every supported quadrature point at that time. At 256 steps the asymmetric values on 3, 9, 27 cells per w were $1.13\times10^{-3}$, $3.04\times10^{-5}$, $2.37\times10^{-6}$ s⁻¹. The uniform values were $5.83\times10^{-4}$, $1.52\times10^{-5}$, $5.00\times10^{-7}$ s⁻¹. The 256-step checks allow $3\times10^{-6}$ s⁻¹ over the full band, $2\times10^{-6}$ s⁻¹ at the probes. This resolves even the smaller positive probe of .004329 s⁻¹. At q near zero a pointwise sign should be read with the absolute error.

The inner and outer asymmetric reaction powers are −4.78162 and +4.26849 MW/m³. The uniform values are +.31503 and +.21110 MW/m³. Integrate the negative part in the reference by splitting at the sign root ($x=-.0712161$ here), applying Gauss 16 on the negative interval and adaptive quadrature over time. The FE solve sums negative contributions before cancellation. The resulting negative work was −.78965031 versus −.78965756 J/m² over the entire asymmetric hold. The uniform and fixed controls had zero negative work at this resolution. Net friction remained positive every step.

The straight-limit test holds the instantaneous U and V fixed, varying only $w/R$. Centered changes of independently normalized strain agree with the sign formula within $10^{-9}$ s⁻¹. At zero curvature the two asymmetric rates are −.080207 and +.089834 s⁻¹. This is a local limit, separate from a new physical loading history. The centroid test differentiates the deliberately rescaled slip using adjacent solved fields. The 256-step spurious drift and apparent speed were 46.03132 and 137.34457 µm/s. Each is within .001 µm/s of the product-rule result.

## Storage, exchange and deliberate failures

All entries are per physical reference length and thickness. The wall angle is constant. Storage changes and cumulative works are in J/m².

| Law and profile | Final speed (µm/s) | Added slip (nm) | Final age (s) | Δ bulk | Δ spring | Friction | Exchange |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rotation fixed | 79.10549 | 3.97590 | .10469141 | −.228248 | +.014827 | .213421 | 0 |
| Rotation asymmetric | 103.51833 | 4.57537 | .10462868 | −.262661 | −.175539 | .246016 | .192184 |
| Rotation uniform | 103.51833 | 4.57537 | .10462868 | −.262661 | −.175539 | .246016 | .192184 |
| Area asymmetric | 91.36128 | 4.26606 | .10932504 | −.605749 | +.084638 | .229319 | .291792 |
| Area uniform | 101.47377 | 4.51042 | .10929833 | −.801611 | +.100324 | .242620 | .458667 |

* Local exchange $X_H$ from the measured spring field differed from $(U_m/C_m)^2\dot C_m/2$ by at most .0418, .0000702 and $9.87\times10^{-8}$ W/m² for rotation on 3, 9 and 27 cells per w respectively. Neither calculation sets the total work from the storage defect.
* Omitting exchange leaves −.19218405 J/m² on the fine asymmetric rotational path. Restoring the midpoint exchange gives $+1.46825\times10^{-6}$ J/m². The maximum cumulative mismatch on rotation for 16 to 256 steps falls as $3.76\times10^{-4},9.40\times10^{-5},2.35\times10^{-5},5.87\times10^{-6},1.47\times10^{-6}$ J/m². For the area cases the largest mismatch falls from $5.60\times10^{-5}$ at 64 to $3.50\times10^{-6}$ at 256. The fine-step test uses $5\times10^{-6}$ J/m², below .003% of the least nonzero exchange. This checks temporal accuracy independently of the exact endpoint identity.
* Reflecting the reaction from the midpoint instead of solving endpoint equilibrium would miss f by as much as 979 Pa at 16 steps and 4.065 Pa at 256 on the asymmetric rotation path. The fixed control gives less than $2\times10^{-8}$ Pa and its cumulative work error stays below $2\times10^{-12}$ J/m². The reflected reaction was never used for evolution.
* The largest weak row residual normalized by cell length was $4.33\times10^{-8}$ Pa against $10^{-5}$ Pa. The scalar residual and measured slip increment error were below $6.78\times10^{-21}$ and $1.75\times10^{-19}$ m against $10^{-15}$ m. Local and section reaction work differed by at most $9.38\times10^{-12}$ J/m² per step. The independent two-endpoint identity closed to $3.12\times10^{-11}$ J/m² against $10^{-9}$ J/m². These absolute checks allow for cancellation at storage around 2,686 J/m². No unexpected verification failure or adjustment to the ramp occurred.

In the area control both ramps end at $C=6.34145248\times10^{-13}$ m/Pa. In the same units of $10^{-13}$ m/Pa, $(C_x,C_k)$ ends at (6.30473007, 6.30428571) versus (6.29612170, 6.28711004). The resulting speed difference already reaches 4.718 µm/s at mid-hold. The largest area velocity error at 256 steps on the main grid is below $2.42\times10^{-7}$ µm/s. A change of the slip measure changes the response even with the same prescribed C.

## Reading the implementation

`study` drives the comparison. Read `Equilibrium` and `Fields` for assembly and reconstruction and `solve` for the step. The standalone FE branch reuses the 17A `Response` elimination and `midpoint`, `age_after` and `instantaneous` routines. The reference independently builds the continuous solution. The pose of a chart only affects the FE evaluation of physical coordinates. The tables record SI units. In the pairs and probes, zero cells and zero steps indicate the continuous calculation. In the errors, `inherited` compares two continuous holds from the two parents, `native_integration` compares the numerical replay with the continuous hold from its own parent.

~~~text
refactoring/phase-field-fault/results/asymmetric-section-softening/study.py
refactoring/phase-field-fault/results/asymmetric-section-softening/displacement.py
refactoring/phase-field-fault/results/asymmetric-section-softening/reference.py
refactoring/phase-field-fault/results/asymmetric-section-softening/diagnostics.py
refactoring/phase-field-fault/results/asymmetric-section-softening/problem.py
refactoring/phase-field-fault/results/asymmetric-section-softening/data/starts.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/moments.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/histories.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/errors.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/pairs.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/charts.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/checks.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/probes.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/centers.csv
refactoring/phase-field-fault/results/asymmetric-section-softening/data/straight.csv
~~~

The corresponding production straight-strip route is `Simulator<2>::solve_coupled_fault_newton` → `GrowingFault::advance_step` → `CohesiveFaultSystem::assemble` → `assemble_stationary`. The cut operation collects accepted histories with dr, solves station returns, assembles with ds dr and stages endpoint fields. The material publishes through `CohesiveCurveHistory::accept_endpoint`. The ordinary declarations and closest implementation are below. The separate annulus cannot qualify a curved FE/MPI transfer, evolving phase or history publication in ASPECT.

~~~text
include/aspect/simulator/solver/phase_field_fault_assembly.h
source/simulator/solver/stationary_cut_assembly.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
~~~

For the proposed next geometry check, rigid translation at 1 mm/s along Cartesian x and angle $\pi/2$ gave $R[\Omega]=.416667$ mm/s despite zero shear. The normal-velocity correction in the derivation recovers this value within $10^{-17}$ m/s. A patch with independent tangential and normal gradients and nonzero shear remains to be tested.
