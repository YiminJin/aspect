# Which fields do ASPECT consumers see?

Read-only assessment at `7f3645cb8`. All four inputs below ran with one MPI rank and one thread. No general ASPECT consumer was edited. Line references refer to that revision.

## Measured effects

| Input and consumer | Independent physical value | Observed |
|---|---|---|
| Balanced shear, advected temperature, interior plateau after 10⁷ s | ΔT = +0.0025 K | 0 K in both continuous and DG fields |
| Same shear, initially uniform 300 K, right DG inflow at 310 K | Initial integrated advective source +3.125 × 10⁻⁷ K m²/s | All exported values still 300 K after 10⁷ s |
| Matching velocity observations on part of the top wall | Data minus model is zero there | Residual vector has magnitude 5.00 × 10⁻¹⁰ m/s. The reported minimum over the whole top is also 5.00 × 10⁻¹⁰ m/s |
| Stationary uniform prestress at initialization | Tension-positive τxy = +8 Pa, compression-positive output xy = −8 Pa | Stored and named xy both +8 Pa. Generic stress and shear xy both 0 Pa |
| Same prestress, plane-strain deviatoric invariant | 8 Pa | Generic output 1.15470052 Pa |

**Reproduce from the repository root.** Use the matching Release SDK, private balanced-loading plugin and environment from the correctness record. Choose an unused destination. The script uses the existing balanced input and bulk patch. It changes the selected physical fields and output requests through ordinary parameter files. The analysis uses NumPy, VTK Python and Matplotlib.

```bash
g=refactoring/phase-field-fault/results/fault-correctness
w=$PWD/build-fault-correctness
bash "$g/consumers.sh" "$w/final" "$w/one/compression/libbp3_qd.release.so" "$w/consumer-faces"
MPLBACKEND=Agg python3 -B "$g/fields.py" "$w/consumer-faces"
```

```text
benchmarks/fixed_fault/midpoint_age/balanced.prm
benchmarks/fixed_fault/bulk_stokes_patch/common.prm
benchmarks/fixed_fault/bulk_stokes_patch/mature.prm
refactoring/phase-field-fault/results/fault-correctness/consumers.sh
refactoring/phase-field-fault/results/fault-correctness/fields.py
refactoring/phase-field-fault/results/fault-correctness/temperature.png
```

**Figure 1.** Temperature change in millikelvin along y = 62.5 m after 10⁷ s on the 128 × 4 mesh. Blue uses the initial physical velocity and the exact characteristic for simple shear. Red uses the exported DG temperature difference. The analytic plateau value follows independently from the prescribed speed and dip. The graph omits the outermost points where characteristics can cross the box wall.

## Stored velocity and physical motion

Balanced loading supplies a steady reference shear `u₀(x)` through `FaultLoadingReference`. Stokes stores `w = u − u₀` in the FE velocity block. The prescribed velocity constraints subtract the lift (Simulator core, lines 1475 and 1573). The mature Maxwell operator pairs this correction with slip relative to reference speed. Adding the lift inside that operator, changing the stored vector globally or adding it again to the following corrected consumers would count the reference twice.

- Velocity visualization and velocity statistics use `w + u₀`. Measured maximum speed was 5 × 10⁻¹⁰ m/s. The plateau vector was (−2.5, 4.330127) × 10⁻¹⁰ m/s and the shear layer had nonzero strain rate.
- By inspection, the convection timestep, the specialized explicit DG stress and phase transport at cells and faces, and material trace motion recover physical velocity. The trace deformation, strain-rate magnitude, tensor, surface tensor and boundary strain-rate residual operations use `PhysicalVelocityGradient`. It adds the analytic gradient or the signed shear dyad times the density. A correct gradient alone does not supply the advecting velocity.
- This discrepancy requires a nonzero lift. The usual BP3 common input uses static temperature. Selecting `Temperature method = field` on the same balanced mechanics reaches the ordinary transport code. The mature configuration requires the three DG stresses and one phase field. A generic extra passive composition is not part of that input contract.

```text
include/aspect/reconstructed_fault/loading_reference.h
source/simulator/core.cc
source/reconstructed_fault/material_fault_trace.cc
source/simulator/solver/dg_transport.cc
source/time_stepping/convection_time_step.cc
source/postprocess/velocity_statistics.cc
source/postprocess/visualization.cc
source/postprocess/visualization/strain_rate.cc
source/postprocess/visualization/strain_rate_tensor.cc
source/postprocess/visualization/surface_strain_rate_tensor.cc
source/postprocess/boundary_strain_rate_residual_statistics.cc
source/postprocess/visualization/boundary_strain_rate_residual.cc
```

### Temperature, faces and stabilization

The ordinary temperature sweep precedes the Stokes solve. The balanced patch has zero correction, constant 50 MPa compression, zero thermal conductivity and no heat source. For `T = 300 K + x (1 K/m)`, the interior equation is `∂tT = −u·∇T`. The plateau value follows by multiplying −uₓ by the duration and the gradient. Velocity is constant along a simple-shear characteristic. The plateau check uses 140 ≤ x < 175 m and 30 < y < 100 m. For a separate DG run, uniform initial temperature eliminates the volume gradient and interior jumps. The prescribed right-wall temperature gives `−∫(u·n)(310−300) ds = 125 × 2.5 × 10⁻¹⁰ × 10` in K m²/s. Conductive penalty vanishes. This is an initial forcing check, independent of time truncation. The observed zero change misses both signals.

The cell and face evaluations in Simulator assembly (978, 1112) extract raw velocities. The advection assembler uses them in the volume term (162), the old/older residual (283), boundary upwinding (949), ordinary interior faces (1213) and coarse/fine faces (1444, 1567). In particular a raw zero makes the right face appear to have no inflow. Mesh velocity subtraction must still occur exactly once after physical sampling wherever applicable.

Source-only follow-up covers the SUPG dependence on the stream direction and the entropy viscosity calculation. Local speeds (186), the global maximum from `get_maximal_velocity` (309), face flow ratios (433–447), field histories and material inputs (521–571), and streamline scaling (647–659) can all see the correction. The two volume runs and right-wall test do not independently isolate interior jumps, subfaces or each stabilization. Use a piecewise constant discontinuity normal to the plateau velocity and compare the two opposite face loads, including a split face. Check the old/older residual and maximum speed on a mesh resolving the plateau. For heat flux maps, compare the advective contribution with ρcₚT u·n when that term is enabled. These cases were traced only.

A bounded repair would reconstruct the chosen physical velocity at point extraction for current and historical temperature samples, including face and subface reinitializations, scratch data for stabilization and the associated maximum. Keep it conditional on the reference and leave specialized DG transport and Stokes unknowns alone. Include a feature-off heat transport control.

```text
source/simulator/assembly.cc
source/simulator/assemblers/advection.cc
source/simulator/entropy_viscosity.cc
source/simulator/helper_functions.cc
source/postprocess/heat_flux_map.cc
```

### Boundary data and other velocity consumers

The residual statistics read `get_solution()` at boundary quadrature points (142–161). The visualization reads raw components at surface points (86). The constant ASCII vector equals the plate velocity only on the positive plateau. There the observed residual is the data vector itself, and elsewhere the physical mismatch can be nonzero. The top maximum, minimum and RMS were all 5 × 10⁻¹⁰ m/s. The minimum should be zero because part of the top matches. Sample `w + u₀` in m/s before differencing, preserving the existing sign and year conversion. Apply the same plateau check to generic boundary velocity statistics and any mobilities formed from raw velocity norms before qualifying those diagnostics. These latter consumers were inspected only.

```text
source/postprocess/boundary_velocity_residual_statistics.cc
source/postprocess/visualization/boundary_velocity_residual.cc
source/postprocess/velocity_boundary_statistics.cc
source/postprocess/mobility_statistics.cc
```

## Maxwell stress and the viscous reconstruction

The stationary mature patch holds zero velocity with a uniform initial shear of 8 Pa and a normal traction fixing p = 2 Pa. At zero elapsed time the accepted physical stress remains the parent. The named `fault_tau_xy` reads its DG composition. With xx = yy = zz = 0, `sqrt(τ:τ/2) = 8 Pa` because the shear enters twice. The mature Stokes weak form uses the effective stage viscosity and a separate `FaultStressOffset` load for memory and slip. The cohesive route has native accepted tensors and projected DG storage. Its native history output is the physical reference for resolved samples.

Ordinary ASPECT elasticity is disabled in fault runs. Generic stress uses compression-positive `pI − 2ηD` and shear uses the viscous part. Neither sees the stored Maxwell shear in this example. The generic invariant applies a three-dimensional deviator operation to the in-plane pressure tensor, giving 2/√3 Pa here. The independent shear check avoids pressure and sign ambiguity. It also discriminates at initialization without combining a midpoint pressure with an endpoint stress.

By inspection, surface stress, principal stresses and maximum horizontal compression merit the same check wherever their material requirements are satisfied. For uniform pure shear, the principal deviatoric stresses should be ±8 Pa in-plane and the surface shear magnitude 8 Pa. A stress residual requiring viscoplastic outputs is not a generic fault diagnostic. Dynamic topography, viscous dissipation and shear heating need separate weak-form and energy checks if selected. For example compare boundary traction with the full stage tensor, and compare integrated work with stored-energy change plus dissipation on a relaxing Maxwell element. Simply substituting endpoint stress into a viscous heating formula cannot establish that balance. These are source-only risks, with no measured claim about their numerical errors.

Keep a separate diagnostic change bounded to explicit fault-aware endpoint deviatoric components and invariants, with documented signs and plane-strain zz. Reuse the accepted DG fields or label native cohesive samples explicitly. Point users selecting incompatible generic outputs to those alternatives. Any total-stress or traction output must first specify a common physical time and pressure convention. No change to general postprocessors, input eligibility, heating or transport is included here.

```text
source/material_model/phase_field_fault.cc
source/simulator/assemblers/fault_stress.cc
source/postprocess/growing_fault_history.cc
source/postprocess/visualization/stress.cc
source/postprocess/visualization/shear_stress.cc
source/postprocess/visualization/stress_second_invariant.cc
source/postprocess/visualization/surface_stress.cc
source/postprocess/visualization/principal_stress.cc
source/postprocess/visualization/maximum_horizontal_compressive_stress.cc
source/postprocess/dynamic_topography.cc
source/postprocess/viscous_dissipation_statistics.cc
source/heating_model/shear_heating.cc
```
