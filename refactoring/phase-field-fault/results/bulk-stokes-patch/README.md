# Common physical Stokes rows on a straight stationary fault

The reviewed tip was `db04ed52c0f44d591e4666a6eba09de7d50a01c2` on `pf-rsf`. The archived publication-4 executable and the matching build-tree executable both have SHA-256 `183b4db758847db0eb7d97201d4cae1f934e84aab6e806bae6ed247ce9581313`. The archived manifest verifies the binary and its original plugins. The new observation plugin has SHA-256 `8e9711d0ac71633007eff4f805e1d45859a43b4b9f3f6f4cc31be1910c95cf1a`. Earlier stage-pressure and publication comparisons use their original commit-2 numerical reference. [Structural qualification](../fault-timing-publication/README.md)

## Measured rows and endpoint

Both operators used the same physical trial velocity and pressure at 12.5 ms and the same transported parent. The ordinary timestep ended at 25 ms. Each layout exercised 659 physical rows, including 128 wall reactions and one pressure-datum row, and all 1,728 accepted DG stress coefficients. On two ranks each rank owned 32 cells, 2,048 mature or 1,440 growing native samples, and nonzero slip work. The CPU layout was one thread per MPI rank. The independent row and power budget was 2e−11 absolute plus 2e−11 relative, and the endpoint budget was 2e−10 Pa absolute plus 2e−11 relative. These budgets were set before the first comparison. [Test equations, quadratures, inputs and replay commands](../../../../benchmarks/fixed_fault/bulk_stokes_patch/README.md)

Maximum absolute errors over both phase profiles and both prescribed-slip probes follow. Momentum residuals and velocity reactions are in Pa m. The reference continuity residual vanishes for the trial field. Its largest measured magnitude was 5.67e−18 m²/s, while its directional derivative is nonzero. DG endpoint errors use the actual accepted step.

| Route | MPI ranks | Free momentum | Wall reaction | Momentum tangent (Pa m) | Continuity tangent (m²/s) | DG endpoint (Pa) |
|---|---:|---:|---:|---:|---:|---:|
| Mature | 1 | 1.34e−15 | 8.43e−16 | 3.71e−16 | 2.60e−18 | 5.02e−12 |
| Growing | 1 | 4.28e−16 | 3.61e−16 | 4.06e−16 | 5.20e−18 | 1.53e−14 |
| Mature | 2 | 1.26e−15 | 6.52e−16 | 3.71e−16 | 2.60e−18 | 5.05e−12 |
| Growing | 2 | 2.30e−16 | 1.87e−16 | 4.06e−16 | 5.20e−18 | 4.83e−14 |

On mature free rows, the condensed ASPECT matrix and affine RHS scatter agreed with the uneliminated cell sum within 5.31e−16. On growing rows the centered tangent defect at steps 1e−3 and 1e−4 was at most 2.42e−12 Pa m. Across both routes, full-slip native endpoint errors were at most 2.95e−14 Pa. Ordinary publication used 0.04 m/s on the uniform profile and 1e−30 m/s on the ridge. The finite-slip ridge residual and endpoint were evaluated as trials at 0.04 m/s. The accepted velocity, equilibrium pressure and unchanged phase were checked at every DG support point.

Representative two-rank ridge rows illustrate the signs and scales. The applied slip load has sign R₀−Rᵥ. The entries below use the residual sign A x−b.

| Row and location (m) | Zero-slip residual | Mature residual at V | Growing residual at V | Tangent at fixed V |
|---|---:|---:|---:|---:|
| Free x-momentum (0.1875, 0.4375), Pa m | +0.00135416667 | +0.03651478224 | +0.03083852437 | −0.00035403050 |
| Wall y-momentum (0, 0.5), Pa m | −0.02974366830 | −0.00603575613 | −0.00980660886 | −0.00644914216 |
| Free continuity (0.25, 0.375), m²/s | 0 to roundoff | 0 to roundoff | 0 to roundoff | +0.00078125000 |
| Datum continuity (0, 0), m²/s | 0 to roundoff | 0 to roundoff | 0 to roundoff | +0.00001302083 |

The deliberate offline variant uses endpoint stress in the stage momentum integral. On the uniform one-rank control, the first failing free row in physical component/x/y order is ASPECT row **17**, y-momentum at **(0.0625, 0.0625) m**. The correct value is −0.002620506535947704 Pa m. The variant gives −0.002497957516339855 Pa m, a signed defect of **+0.000122549019607849 Pa m** against 2.00524e−11 Pa m allowed. Run the benchmark with `--inspect` to reproduce it from saved rows.

## Transfer weight and quadrature

With a uniform profile, the maximum mature–growing residual difference at V = 0.04 m/s was 1.36e−15 Pa m. The ridge concentrates the mature excess-compliance density more narrowly than the growing mobility density. For the free x-momentum row at (0.1875, 0.4375) m, the measured mature minus growing residual was **+0.00567625787 Pa m**. The independent continuum densities give +0.00567625644 Pa m. Mature Q8 minus its continuum integral gives −2.10091e−12 Pa m. Growing cut Q6 minus its continuum integral gives −1.43230e−9 Pa m. Adding the first quadrature error and subtracting the second accounts for the measured difference. Across the entire mesh the Q24-to-Q32 changes were at most 6.25e−17 Pa m. Every row passed its own discrete reference.

The cell [1/4, 3/8] × [3/8, 1/2] m crosses the first transfer boundary. The growing split assigns 0.0104166666667 m² to the first section, the geometric area 1/96 m². The mature Q8 load rule assigns 0.0106459670576 m² by point membership. With constant along-trace speed the knot changes the attributed area even on the uniform control. On the ridge the mature and growing applied powers were 0.0282352941174 and 0.0282352941176 W/m respectively, against 0.0282352941176471 W/m analytically.

![Transverse shear density and nodal x-momentum residual differences](transfer.png)

**Figure.** Two-rank ridge at V = 0.04 m/s. Lines show independently integrated continuum profiles and symbols show bulk quadrature samples of engineering shear rate divided by V. The right panel gives the signed mature minus growing x-momentum residual at each Q2 support point. Both integrate to the same slip power within budget. Recreate the figure with the benchmark's `plot.py` command.

## Ownership and next production change

| Responsibility in `mature_fault_stokes.cc` at `db04ed52c` | Existing owner and boundary |
|---|---|
| `Simulator::prepare_mature_stokes_stage` samples midpoint boundary conditions, scales pressure, applies the velocity lift and builds constraints and sparsity. | Simulator's Stokes stage preparation owns this beside `compute_stage_stokes_constraints`. The material supplies its pressure-datum requirement. ASPECT owns retries and the positive-step acceptance decision. |
| `prepare_parent`, `sample_bulk`, `project_traction`, and the slip and interior-response projections connect bulk fields to material stations. | `MaterialFaultTrace` and `FaultPhaseProfile` own the foot, plane, interpolation and normal measure. `FaultStokesCoupling` owns distributed FE sampling, filtering, DG moments and their transpose action. The fault material owns the transported stress and its local Maxwell law. Keep collective operations outside pointwise evaluation. |
| `accept_step` projects endpoint stress, optionally projects station tractions and publishes rates. | The fault material's existing acceptance subscriber coordinates history and age. Its mature coupling supplies endpoint projection coefficients to `MaterialModel::write_fault_stress_fields`. Growing supplies coefficients from its native `StripMaterialHistory`. The DG writer owns the shared field scatter. |
| `BulkPoint::add_balance`, `linearize_newton`, `bulk_to_fault`, `add_slip_rhs`, and Picard `solve_rates` implement the mature Q1 section balance. | The section operator in `FaultStokesCoupling` owns rate and bulk derivatives, projected friction compression and the fixed-row inverse. The Picard callbacks own the convergence recheck and admissibility damping. |

The qualification uses constant G and η, zero gravity, fixed geometry and phase, zero stage spin and uniform resolved shear. Ordinary ASPECT assembly reproduces the intact effective-viscosity term 2κ dev D, the pressure gradient in weak form, incompressible continuity, and the weak load of B times the transported parent. The last term enters through the existing fault stress output and load assembler. The ordinary velocity block needs ASPECT's plane-strain divergence correction. In a growing band, cohesive storage, phase-dependent native slip, its differentiated section traction and the phase rows still require the growing constitutive response and its native measure. The prescribed-rate substitution exercises the existing resistance interface. Generalizing the slip space, age clock or objective rotation would change the scientific comparison.

**Next production change.** Within `FaultStokesCoupling::solve_rates`, use the existing `factor_section_matrix` and `solve_factored_section` for the Picard Q1 increment. That routine currently repeats their forward elimination and back substitution after MPI reduction and prescribed-row elimination. Keep the row scales, zero prescribed increments, floor damping and failure path at their current call sites. Protect the change with a Picard case containing a prescribed vertex and adjoining free vertices with nonzero off-diagonal entries. Compare the free increment with a dense independent solve, check the prescribed reaction and compare the accepted rates and tractions on one and two ranks. Exercise a floor-limited correction through the existing Picard failure/recovery path. The mixed file can retain its present name while these responsibilities coexist.

The archived executable also passed its ordinary unit suite (83 cases and 3,459 assertions) in a fresh working directory using `aspect-release --test`.

The earlier coarse mixed-wall mature startup exhausted the line search after 42 corrections and 597 assemblies on the shared driver. The historical strict growing Increment 1 comparison first differed in native zz at 10 ms, cell `0_0:`, quadrature point 29, by −2.635e−6 Pa against 1.103e−6 Pa allowed. Both observations retain their original baselines and reproducers. [Mature startup](../shared-fault-newton/mature-coupling.md) · [Growing primary comparison](../combined-newton/primary-sensitivity.md)
