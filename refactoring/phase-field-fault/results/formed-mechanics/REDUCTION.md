# A formed fault under the same loading

The straight fault gives different physical responses with frozen phase and geometry. At the first midpoint the growing solve stores recoverable shear and carries **0.701051229 Pa** more traction than its frictional resistance. The mature section transmits its full shear traction to friction. Both independently assembled momentum actions, rates and age updates agree with their respective equations. The same storage term is measurable on subsequent steps, when the incoming strip records already carry recoverable strain.

![Measured fault speed and traction excess in the uniform control, and spatial refinement on the compact ridge](formed-reduction.png)

**Figure.** Left: speeds from the 3.125 ms calculation plotted at their physical evaluation clocks. Center: integral of shear traction from the unconstrained momentum row divided by the square's area, minus the independently integrated resistance on the one-metre fault. Right: mean rate in the step ending at 25 ms for a compact AT1 ridge under a spatially varying drive. The strips evaluate this last rate at 18.75 ms and the mature vertices at 25 ms on each of the three meshes. Source data and the plotting command appear below.

## Initial state and ordinary solver entries

The unit square has a straight horizontal trace at y = 0.5 m, five positive-x mature vertices and four 0.25 m growing strips with normal +y. Both routes use G = 100 Pa, η = 20 Pa s, physical adiabatic compression 2 Pa and identical RSF parameters. The growing pressure gauge is pinned to zero. The closed mature box uses volume normalization. Neither gauge enters friction. Initial native stress (xx, yy, xy) is (4, 4, 8) Pa, with zz = −8 Pa; age is 10 s, slip is zero, and the growing recoverable tensor A is zero. This is a spring with zero *excess* traction initially, compatible with a positive instantaneous friction speed at 8 Pa. Both routes prescribe the same tensor on inflow. Their phase-dependent excess compliance is calibrated with m = 4.

The mature solver equilibrates velocity and rate at the initialization clock using a 10 µs Maxwell interval. Its accepted stress, age and slip at that clock remain the specified initial state. The growing entry initializes native tensors and reports zero for the rate of the interval just completed, which has zero duration. It does not use that initial reported rate for its midpoint root. To remove a difference in the incoming transport velocity the fixture writes the spatially equilibrated mature velocity coefficients and installs them **once**, at the growing time-zero acceptance signal, before either path advects stress. It checks equality of the actual physical velocity, strain rate, stress and phase by cell and quadrature point, and of the initial age and slip. There is no further fixture override. At the first mechanical assembly the production seed initialization marks all four contiguous strips formed. Every observed assembly has four formed and zero eligible strips. Every physical endpoint retains the initial phase and geometry. The growing phase residual and active-set equations remain in the solve.

The smallest editable inputs are under `benchmarks/growing_fault/formed_reduction/`. Both specify `Model name = phase field fault`. The mature input selects static phase and a boundary-spanning trace. The growing input selects `midpoint fault phase` and places the tip at (1, 0.5) m. Logs are checked for the actual mature coupled Newton and growing midpoint solves.

## Uniform sliding and the recoverable traction

Take φ = 0.2, the same unit normal width on each route, and wall velocity (0.01(y−0.5), 0) m/s. Then H = 1.5, the normalized mature profile is 1 m⁻¹, and both label and strip bases represent a constant speed exactly. The test displacement is (y, 0) m. It extracts physical shear work before imposing the velocity constraints. On the mature route the probe applies the ordinary Q3 Stokes matrix to the returned fields and subtracts the material RHS. On the growing route it reconstructs (h u, p/G, φₕ) from the returned solution, calls the native midpoint residual and multiplies the velocity action by G. The probe separately reads the parent delivered by SSPRK3. Q8 integration of the accepted DG stress checks the mature action and the recovered midpoint action on the unit area.

| First 25 ms interval | Mature | Growing |
|---|---:|---:|
| Momentum action (Pa m²), at 25 / 12.5 ms | 5.226623293 | 6.489599627 |
| Resistance at that stage (Pa) | 5.226623293 | 5.788548398 |
| Solved speed (m/s) | 0.788537096 | 0.893840317 |
| Accepted slip (m) | 0.0197134274 | 0.0223460079 |
| Accepted age (s) | 9.085155967 | 8.966510435 |
| Accepted shear stress (Pa) | 5.226623293 | 4.979199254 |
| Frictional power per unit thickness (W/m) | 4.121386355 | 5.174037935 |
| Recoverable cohesive energy (J/m) | — | 0.014744185 |

At fixed phase and orientation, a = 2A:P is engineering cohesive shear and P = sym(t ⊗ n). The growing equation gives τₕ:P − f = G aₕ/H with aₕ = B(a₀ + h r), B = 1/(1+hG/η). The local shear rate r in s⁻¹ equals V divided by the 1 m width in this control. With a₀ = 0, the independently solved V gives 0.701051229 Pa of excess traction. The second step, with an accepted formed parent, has incoming engineering shear integral 0.0210302224 m². Its measured momentum action is 4.300443399 Pa m², resistance 2.715697 Pa, and recoverable cohesive energy 0.023429831 J/m. The checker recovers the excess on **every uniform step** from the arithmetic mean of the transported and endpoint cohesive shear tensors, independently of the output traction and friction. Dropping G aₕ/H would remove that traction while the spring contains energy. Its continuous relaxation equation and energy are derived in `CONSTITUTIVE.md`.

The uniform first-step oracle solves RSF separately by bracketing a scalar root. It includes the endpoint exponential factor and accepted elastic spin for the mature stress, and rational factor and independently integrated half-step age for the growing stress. The tolerance is 4 × 10⁻¹⁰ in speed or traction. Across the four independent first-step roots on the final build, the largest speed errors were 4.87 × 10⁻¹⁴ m/s (mature) and 3.07 × 10⁻¹³ m/s (growing). The largest discrepancy in predicted storage traction was 2.10 × 10⁻¹³ Pa on the 0.70 Pa signal. A negative replay set only the second step’s incoming cohesive shear moment to zero. The checker rejected the resulting 0.70100741 Pa error at its 4 × 10⁻¹⁰ Pa gate. The slip-work checks pair the Q1 line speed and interpolated age with RSF on each segment and integrate the same power throughout the bulk with H/∫H dn. For strips they compare the signed increment in persistent native shear, weighted by native area and resistance, to Δt ∑ L V f and the ledger. This comparison includes the unit thickness and physical strip lengths.

## Time, space and intact relaxation

The time series uses the same 4² mesh and four strips throughout. For a common-clock rate comparison the growing midpoint values bracketing 25 ms are linearly interpolated there. The final slip is the actual accepted state at 50 ms.

| Δt (ms) | V at 25 ms, mature / growing (m/s) | Slip at 50 ms, mature / growing (m) |
|---:|---:|---:|
| 25 | 0.788537 / 0.615987 | 0.0316257 / 0.0307994 |
| 12.5 | 0.753661 / 0.542311 | 0.0344593 / 0.0302364 |
| 6.25 | 0.732958 / 0.527021 | 0.0360548 / 0.0301037 |
| 3.125 | 0.721575 / 0.523356 | 0.0369059 / 0.0300710 |

At the smallest timestep the speed separation at 25 ms is 0.198219 m/s, compared with changes over the last halving of 0.01138 and 0.00366 m/s. The measured slip separation at 50 ms is 0.006835 m. Exponential versus rational relaxation, evaluation of age at the endpoint's parent versus the midpoint, and mature elastic spin also affect a finite step. The independently recovered same-stage traction excess isolates the material term without assigning the entire difference between evolving solutions to it.

The second control has the compact quadratic AT1 shape φ = 0.2 max(1−|y−0.5|/0.25,0)². The prescribed peak stays below the degradation pole. The scale is chosen deliberately: away from the cusp inside the support, 1 − 2ℓ² φ″ = 0.2 with ℓ = 0.25 m. This gives the lower irreversibility bound a positive margin against driving while retaining the compact quadratic AT1 shape. It is a fixed initial profile, rather than a measurement of an unconstrained stress-free minimizer. The cusp and both support boundaries lie on mesh faces. Independent split-normal integration gives ∫H dn = 0.195910590360 m. A stream-function-derived wall field uₓ = [0.01+0.04(x−0.5)](y−0.5), uᵧ = −0.02(y−0.5)², perturbs the solution along the fault while respecting flux compatibility. The timestep remains 12.5 ms and the trace and strip discretizations remain fixed.

| Mesh | Final interval mean speed, mature / growing (m/s) | Final along-fault range, mature / growing (m/s) | Accepted mean shear at 25 ms, mature / growing (Pa) |
|---|---:|---:|---:|
| 4² | 0.446455 / 0.071282 | 0.068073 / 0.002603 | 5.672352 / 6.221951 |
| 8² | 0.463757 / 0.072534 | 0.084525 / 0.004148 | 5.633279 / 6.218704 |
| 16² | 0.465517 / 0.072678 | 0.086238 / 0.004558 | 5.629365 / 6.218334 |

Even on the coarsest grid the Q8 normal integral differs from the 48-point-per-half-ridge control by only 2.1 × 10⁻¹² m. The last refinement changes the two mean speeds by 0.001761 and 0.000144 m/s. The larger interval-rate separation persists with increasing bulk resolution. The trace and strip bases are different spatial representations. These spatial comparisons do not establish an interpolation rate for the label discretization.

For intact relaxation, the compact ridge remains but the initially prestressed rock has xy = 0. The walls translate rigidly at 0.01 m/s. Both solves verify their strain rates at every Q8 sample and check xx on the points with φ = 0 against 4 exp(−5 Δt) and 4(1−2.5 Δt)/(1+2.5 Δt) Pa, respectively.

| One-step duration (ms) | Measured mean xx, mature / growing (Pa) | Growing absolute error against exponential (Pa) |
|---:|---:|---:|
| 50 | 3.115203132 / 3.111111111 | 0.004092021 |
| 25 | 3.529987610 / 3.529411765 | 0.000575846 |
| 12.5 | 3.757652251 / 3.757575758 | 0.000076494 |

The decreasing one-step defect has ratios 7.11 and 7.53, approaching eight as expected for the local error of a second-order midpoint update. The other experiment's finite stored traction survives the continuous-time limit.

## Reproduce

Start at the root of the current worktree. Use fresh run destinations. The probe builds against each executable's own installation. A suite run launches 20 ordinary serial calculations, each with one numerical thread. The checker verifies 78 solver records at 39 paired physical endpoints. Time-zero records are checked separately. The committed CSV is a fresh measurement from the transport-on revision `c9b57c8cb`.

```sh
D=benchmarks/growing_fault/formed_reduction
R=refactoring/phase-field-fault/results/formed-mechanics
W=$PWD/build-formed-mechanics
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
# The first prefix is the transport-on baseline. Repeat with the final prefix.
prefix=$PWD/build-fault-parcel/install
name=baseline
cmake -S "$D" -B "$W/plugin-$name" -DAspect_DIR="$prefix/lib/cmake/Aspect"
cmake --build "$W/plugin-$name" -j1
python3 "$D/run.py" "$prefix/bin/aspect-release" "$W/plugin-$name/libformed_reduction.release.so" "$W/replay-$name" --suite
python3 -O "$D/check.py" "$W/replay-$name" "$W/$name-measures.csv" --reference "$R/formed-transport-on.csv"
prefix=$W/install
name=candidate
cmake -S "$D" -B "$W/plugin-$name" -DAspect_DIR="$prefix/lib/cmake/Aspect"
cmake --build "$W/plugin-$name" -j1
python3 "$D/run.py" "$prefix/bin/aspect-release" "$W/plugin-$name/libformed_reduction.release.so" "$W/replay-$name" --suite --ridge-solver direct
python3 -O "$D/check.py" "$W/replay-$name" "$W/$name-measures.csv" --reference "$R/formed-transport-on.csv"
python3 "$D/plot.py" "$W/$name-measures.csv" "$W/formed-reduction.png"
```

## Strict 16² Krylov control and matched-parent replay

The automatic 16² run uses distributed Krylov with 4,775 bordered unknowns. At the transport-on revision and after the frame/RSF extraction it accepted both 12.5 ms steps. With the common Maxwell functions at `cdba46c6a`, the automatically selected solver accepted the first step. On the next attempt the continuity projection `restore_continuity → solve_linearized_obstacle → MidpointKrylov::solve` stopped **before the first physical Newton iteration**, at a normalized true residual of 1.19561 × 10⁻¹² against 8 × 10⁻¹³. This failure is retained. The fixed-backend spatial comparison uses the supported direct solver for all three grids and leaves its controls and tolerances unchanged.

The first detected change is in the matched mature startup velocity: the two versions' maximum coefficient difference is 1.91513 × 10⁻¹⁵ m/s. Swapping just this file reproduced the sensitivity. The first step's continuity projection took 348 iterations with the baseline parent and 510 with the candidate parent on either binary. These are lifts of an already discretely divergence-free field, with reported free velocity residual around 10⁻³¹ after that correction. The parent-swap tests below hold compression, phase, history, wall velocity, mesh, stage duration and tolerances fixed.

| Growing binary | Mature velocity provenance | Continuity projection at start of step 2 |
|---|---|---|
| After frame/RSF extraction | Transport-on | Pass, 4.07244 × 10⁻¹³ |
| After frame/RSF extraction | Candidate Maxwell extraction | Reject, free-row residual 9.66766 × 10⁻¹³ |
| Initial Maxwell extraction (cdba46c6a) | Transport-on | Pass, 2.66362 × 10⁻¹³ |
| Initial Maxwell extraction (cdba46c6a) | Candidate Maxwell extraction | Reject, true residual 1.19561 × 10⁻¹² |
| Final time-weighted tangent (6e30a69b1) | Transport-on | Pass, 4.07244 × 10⁻¹³ |
| Final time-weighted tangent (6e30a69b1) | Candidate Maxwell extraction | Reject, free-row residual 9.66766 × 10⁻¹³ |

The velocity coefficients on `6e30a69b1` are identical to those on `cdba46c6a`. With the *same* parent, the final and pre-Maxwell binaries give the same Krylov iteration counts and residuals. The final accepted strip and native records from the old-parent replay agree byte for byte with the transport-on run at 25 ms. The final direct solve with its own matched velocity differs from the automatic transport-on comparison by at most 4.58 × 10⁻¹⁶ m/s in strip speed, 4.00 × 10⁻¹⁵ Pa in strip resistance, 6.94 × 10⁻¹⁸ m in accumulated slip and 2.49 × 10⁻¹⁴ Pa in native shear stress.

On the intermediate `cdba46c6a` executable the direct run with its own matched velocity completed both steps; the greatest strip-speed, resistance and age differences against the passing automatic transport-on result at 25 ms were 2.23 × 10⁻¹⁶ m/s, 2.00 × 10⁻¹⁵ Pa and zero seconds, respectively. Krylov using the baseline parent on the candidate binary gave 1.39 × 10⁻¹⁶ m/s and 1.23 × 10⁻¹⁵ Pa. The velocity substitution diagnoses the stopping test. All main comparisons use each run pair's own common physical input.

To reproduce the two candidate-binary controls, run the baseline and candidate suites above. The second command made ASPECT exit nonzero on the reviewed installation.

```sh
python3 "$D/replay_lift.py" "$W/install/bin/aspect-release" "$W/plugin-candidate/libformed_reduction.release.so" \
    "$W/replay-candidate/ridge-16" "$W/replay-baseline/ridge-16/mature/initial-velocity.txt" "$W/lift-old-parent"
python3 "$D/replay_lift.py" "$W/install/bin/aspect-release" "$W/plugin-candidate/libformed_reduction.release.so" \
    "$W/replay-candidate/ridge-16" "$W/replay-candidate/ridge-16/mature/initial-velocity.txt" "$W/lift-new-parent"
```

Both original runs and the swapped-parent controls use one rank and one thread. The separate MPI parcel, loaded remesh, granite and restart controls are recorded in the accompanying working record. This specimen directly measures the local assemblers and the physical post-accept outputs; its serial parent transfer is specific to the verification fixture.

All 78 recorded observables after the frame/RSF extraction matched the transport-on measurements exactly. The entire 20-run direct-refinement suite was repeated after the time-weighted tangent change at `6e30a69b1`; all 78 records passed. Across the completed candidate suite, maximum absolute differences against the transport-on rows were 1.62 × 10⁻¹² m/s in mean rate, 8.09 × 10⁻¹⁴ m in slip, 4.06 × 10⁻¹² s in age, 7.19 × 10⁻¹² Pa in accepted shear stress and 3.60 × 10⁻¹² Pa m² in assembled work. The greatest resistance change was 3.04 × 10⁻¹¹ Pa near zero speed in the rigid-translation control. The scientific figure regenerated from the final output is byte-identical (SHA-256 `1c124ca6db6881f10aa5917ed0155c6a9bcbae0be9d6eb4af4a60aba61a6e0bf`).
