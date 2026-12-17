# Stages 17C and 17D · Replay and Stage 17D uncertainty

The starting revision was `c6da1c58aeb3af81d6d688de326399e15fe369f7` on `experiment/nodal-cohesive-friction` with a clean tracked tree. The initial status listed 168 untracked entries, including the assignment, SHA-256 `879789059237de23569bd68a4a271563ad770ee9296ca6e4df1201e760bf8d0c`. Stage 17D follows 17C at `c4225321ff824944c07e91471e8dafb11360c4c8`. No production, reconstruction, manuscript, friction or phase changes. No ASPECT solve. One single-threaded local worker, no MPI. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2.

~~~bash
e=refactoring/phase-field-fault/results
bash "$e/asymmetric-section-softening/verify.sh"
bash "$e/curved-section-kinematics/verify.sh"
bash "$e/material-section-transport/verify.sh"
~~~

The first command includes 16D and 17A. The earlier checks passed. The fresh standalone 17C and 17D repeats took 5.34 and 4.39 s wall time, 5.09 and 4.16 s user time, with 110,052 and 125,504 KiB peak resident memory respectively. These commands compare the recorded destinations. All matched byte for byte here, including the auxiliary positivity failures. Scripts print a fresh destination for each run.

~~~bash
e=refactoring/phase-field-fault/results
diff -qr "$e/curved-section-measures/data" build-17a-SV7Mq9Y0/data
diff -qr "$e/asymmetric-section-softening/data" build-17b-zCelNqI0/data
diff -qr "$e/curved-section-kinematics/data" build-17c-THBj4Wse/data
diff -qr "$e/material-section-transport/data" build-17d-FqtUyRCO/data
~~~

## Identities and clocks tested

The passive control reorders 31 material stations in the periodic reporting coordinate $s+.27\sin(ks)/k+.23L$, moves the transverse origin by .37w and restores the physical measures. Separate material points use 64 line positions and 16 transverse Gauss points. Signed slip starts at $.3+.2\sin(kS)$ µm and travel at $3+.2\cos(kS)$ µm. During rigid carriage the physical translation is .173L in .4 s. The station clock advances by .4 s, while the passive control has zero duration. In both tests all sorted indices changed. Maximum changes after following the IDs were $8.89\times10^{-16}$ s in age, $4.24\times10^{-22}$ m in either history and $4.34\times10^{-19}$ in parcel shear. The area-integrated energy difference was below $4\times10^{-17}$ J/m. Comparing the same fixed grid index across carriage instead produced a shear mismatch of .0004174.

The excursion tests use collocated trace labels and fixed mechanical s samples to isolate transport. The clocks belong to the labels. The parcels supplying the shear at each $z\ne0$ can change. At 17 common times over 1.57079633 s, sample the transported fields from the inverse map and follow the original material lines independently. Direct transverse Gauss orders 32 and 48 differ by at most $4.88\times10^{-21}$ m in M and $5.33\times10^{-14}$ J/m² in E. The first development comparison attempted to subtract arrays at different transverse nodes. It stopped on a dimension mismatch. The field comparison now samples the exact function at the numerical material positions. The higher-order rule remains independent for the integrals.

For both tilt directions and both geometries, centered time differences at zero tilt approach the closed-form apparent rates. The 512-subdivision time and space checks have respective maximum errors $3.91\times10^{-11}$ and $3.83\times10^{-11}$ m/s. Separately differentiate both inventories in time and both physical fluxes in space using fourth-order stencils with spacings P/8192 and L/8192. Over the seven cases the largest balance defects were $6.53\times10^{-18}$ m/s and $3.31\times10^{-11}$ W/m². In the annulus omitting the rotational and area metrics changed the inventory by up to .154 µm and the energy flux by .00476 W/m. With rotational weighting the annular transport part matches the flat result by design. The area-weighted energy does not.

## Conservative comparisons

42 runs used 7,072 steps with Courant number below .5. The main sequence has n cuts per wavelength and n steps with transverse Gauss 12. The characteristic comparison uses all s points at the 17 clocks for inventories and histories, and every right face at every time midpoint for fluxes. Signed and absolute increments use the two face fluxes. Age is positive and updated with the stable exponential constant-speed formula. The independent reference uses the travel integrating factor, with separate integration across reversals. All reported errors are absolute.

| Flat positive initial field, no source | Peak M error (nm) | Energy inventory error (J/m²) | Final shear error | Storage loss (J/m) | False travel (µm) | False age (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2.401 | .01217 | 1.57e−8 | 5.11e−5 | 1.508944 | 1.313382 |
| 64 | .5991 | .003281 | 1.98e−9 | 6.43e−6 | 1.516133 | 1.307453 |
| 128 | .1496 | .0008475 | 2.48e−10 | 8.06e−7 | 1.517928 | 1.305978 |
| 256 | .03736 | .0002151 | 3.10e−11 | 1.01e−7 | 1.518377 | 1.305610 |
| Exact return | 0 | 0 | 0 | 0 | 1.518526 | 1.305488 |

The energy inventory column here measures the separate energy equation. Storage loss uses the nonnegative energy recovered from shear. All no-source runs held the true travel below $5.34\times10^{-20}$ m and age error below $1.04\times10^{-13}$ s. Opposite initial signs reverse the apparent signed rates and agree in false travel and age. The current normal returns to its original membership, which cannot undo spurious absolute travel.

| Flat source +.0001, n | Slip error (nm) | Travel error (nm) | Age error (µs) | Source work error (J/m) | Shear flux error (m²/s) | Energy flux error (W/m) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1.715 | 3.431 | 1994 | 1.92e−4 | 9.61e−11 | 3.86e−4 |
| 64 | .4285 | .8570 | 498.7 | 4.79e−5 | 2.41e−11 | 9.47e−5 |
| 128 | .1071 | .2142 | 124.7 | 1.20e−5 | 6.03e−12 | 2.33e−5 |
| 256 | .02677 | .05355 | 31.17 | 2.99e−6 | 1.51e−12 | 5.78e−6 |

With 256 steps and 32, 64, 128 and 256 cuts, the flat positive-source M errors are 2.433, .619, .164 and .053 nm. Holding 128 cuts and using 64, 128, 256 and 512 steps gives age errors 499, 125, 31.2 and 7.79 µs. The M error approaches a spatial floor around .155 nm. Changing the 256-cut, 256-step transverse order from 6 to 12 to 24 gives energy flux errors $5.786,5.781,5.781$ in units of $10^{-6}$ W/m. The tests use independent time and spatial sequences for both the flat and annular positive source.

At the finest matched resolution across all seven cases, the maximum errors in the global signed inventory and physical integrated shear were $1.69\times10^{-11}$ m² or less. Peak local shear error was $4.42\times10^{-9}$ and the final error below $3.29\times10^{-11}$. The largest time-integrated source work error was $2.992\times10^{-5}$ J/m on the full annulus. Total spring energies initially and after exact reversal are .42552789 J/m for one straight period and 4.29783173 J/m for the full circle. Numerical net source work was below $4.8\times10^{-16}$ J/m. These results exercise signed source work as well as pure transport.

The rate recovered from the corrected change agreed with the independently integrated midpoint source within $1.51\times10^{-17}$ m/s. The largest discrete cut balance residuals were $1.88\times10^{-21}$ m and $1.18\times10^{-14}$ J/m². The separate energy update closed globally within $2.34\times10^{-15}$ J/m. Absolute limits of $10^{-17}$ m, $10^{-11}$ J/m² and $10^{-11}$ J/m allow for summation and cancellation. The fine-grid comparison requires M and travel errors below .1 nm and age errors below 50 µs against a micrometre-scale signal and a second-scale clock. Simultaneous refinement reduced all inventory and face flux errors by factors between 3 and 5. With a source the slip, travel, age and work ratios fell between 3.8 and 4.2.

## Failed auxiliary positivity check

The conservative energy array failed endpoint positivity in **26 of 42** calculations, all with a source. The first negative record for each run is retained. No value was clipped or used to advance a, travel or age. In the 256-cut, 256-step flat positive-source run the first failing endpoint was 0.0981747704 s, at zero-based cut 1 and z = 3.678315 mm. The shear was $-8.13826\times10^{-8}$. In J/m³ the transported energy was $-8.07927\times10^{-5}$, the recovered energy $+7.87371\times10^{-5}$ and the characteristic energy $+8.07531\times10^{-5}$. The stencil identity in the derivation predicts a difference of $-1.59530\times10^{-4}$ J/m³. The maximum discrepancy in this prediction over all updates was $2.10\times10^{-12}$ J/m³.

For the positive flat source, minima were −.3695, −.1674, −.03996, −.01214 J/m³ at n = 32, 64, 128, 256. On the annulus they were −.5867, −.1621, −.04178, −.01280. The conservative update is **unsuitable as a positivity-preserving energy evolution**. Global conservation alone would have missed this failure.

Independently reconstruct $Ga^2/(2H)$ at each point and use the predicted face shear to calculate energy flux. For the flat positive source its local balance defect per second falls from .0114 through .00277 and .000679 to .000168 W/m². The corresponding recovered flux errors fall from .000229 to .00000353 W/m. Across the seven fine runs the maximum recovered local energy error was below .000098 J/m², its global budget discrepancy below $1.03\times10^{-6}$ J/m. This leaves a measured numerical storage loss on reversal. A transport method for a physical state would need independent bounds on that loss.

## Scope and evidence

The ordinary route inspected was `Simulator<2>::solve_coupled_fault_newton` → `GrowingFault::advance_step` → `CohesiveFaultSystem::assemble_stationary` through the assembly dispatch. Accepted native moments feed the cut solves. Their work uses physical cut weights. The station and native trials are published by the material on acceptance. Read `StationaryState::Station` and `Native::inventory` alongside the assembly and acceptance routines. The standalone experiments do not exercise production tensor transport, projected phase, MPI, rejection or publication.

~~~text
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/simulator/solver/stationary_cut_assembly.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
refactoring/phase-field-fault/results/inclined-cut-operator/CONTRACT.md
refactoring/phase-field-fault/results/normal-cut-label-history/CONTRACT.md
refactoring/phase-field-fault/results/normal-cut-midpoint-age/CONTRACT.md
refactoring/phase-field-fault/results/moving-profiles/BALANCE.md
refactoring/phase-field-fault/results/moving-profiles/ENTRY.md
~~~

The refinement table gives maximum absolute errors except for the explicitly signed endpoints, diagnostic ages and travel, minima and Courant numbers. The flux table samples both physical fluxes at $s=L/8$, local rates and divergences at the origin, and maximum residuals across 64 locations. The histories use the origin for local quantities. The numerical origin is the same physical trace station throughout.

~~~text
refactoring/phase-field-fault/results/material-section-transport/characteristics.py
refactoring/phase-field-fault/results/material-section-transport/transport.py
refactoring/phase-field-fault/results/material-section-transport/controls.py
refactoring/phase-field-fault/results/material-section-transport/study.py
refactoring/phase-field-fault/results/material-section-transport/data/carriage.csv
refactoring/phase-field-fault/results/material-section-transport/data/zero_tilt.csv
refactoring/phase-field-fault/results/material-section-transport/data/flux.csv
refactoring/phase-field-fault/results/material-section-transport/data/history.csv
refactoring/phase-field-fault/results/material-section-transport/data/endpoints.csv
refactoring/phase-field-fault/results/material-section-transport/data/refinement.csv
refactoring/phase-field-fault/results/material-section-transport/data/first_negative.csv
~~~
