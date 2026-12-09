# Phase-field fault implementation in ASPECT 3.1.0

Initial and incoming fault stresses use the ordinary composition managers for both formulations.
Set `stress_xx`, `stress_yy` and `stress_xy` in Pa in their declared field slots. On a fresh start,
native growing history samples the initialized DG fields after each startup mesh pass. On a restart
it restores accepted native history. During a physical attempt the field stage uses the accepted
rock velocity to select the incoming boundary trace point by point. See the
[composition examples](../../doc/sphinx/user/methods/compositional-fields.md) and the
[package and physical checks](results/stress-composition-inputs/README.md).

Start with the **field method** and the **material model** in the parameter file. A passive phase field can be measured or transported on its own. One fault material supports two formulations. On an existing curve it solves for slip speed at the material vertices. For a growing seed it solves phase, mechanics and signed strip resistance in one midpoint problem. Each formulation retains its historical friction defaults and can use prescribed adiabatic pressure. The [parameter reference](../../doc/sphinx/parameters/Material_20model.md) gives the material defaults. The [working record](STATUS.md#increment-6b) gives the installed commands, measurements and reference comparisons.

The [source-order mechanics map](results/formed-mechanics/README.md) identifies the common tensor advance, oriented slip, Maxwell loading, traction and RSF slope. For a straight mature band the normalized section row balances friction against the resolved traction. A growing strip retains recoverable cohesive strain even at fixed phase. Its [constitutive equation and energy](results/formed-mechanics/CONSTITUTIVE.md) give a finite excess traction during sliding. The mature and growing entries therefore represent different formed material when the cohesive compliance is finite.

## Where the equations and state live

### Read the stationary 45° finite-slip case

1. Start at [Simulator::solve_coupled_fault_newton](../../source/simulator/solver_schemes.cc#L859). The midpoint phase field selects [GrowingFault::advance_step](../../source/simulator/solver/growing_fault_step.cc#L481), including when damage production is frozen. The [stationary pilot](../../benchmarks/growing_fault/nodal_friction/run.py) uses `--mode finite-slip --cells 64 --speed 0`. Its [LoadedNodalFault adapter](../../benchmarks/growing_fault/nodal_friction/loaded.cc#L11) supplies the straight interior curve and dashpot impedance through [PrescribedCohesiveCurve](../../include/aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h).
2. Follow [FaultStageSystem::assemble_stage](../../source/simulator/solver/phase_field_fault_assembly.cc#L516) from the arriving bulk quadrature histories (damage, stress in Pa and dimensionless recoverable cohesive strain) and trial displacement increment, pressure and phase. At the midpoint [MaterialFaultTrace::project](../../source/reconstructed_fault/material_fault_trace.cc#L436) supplies a segment and Q1 coordinate for each admitted bulk point.
3. [NodalCohesiveTransfer](../../include/aspect/reconstructed_fault/nodal_cohesive_transfer.h) integrates the free shear-rate and mobility moments over owned bulk **area** and builds the consistent mass on curve **arclength**. After the MPI sum the [stage assembly](../../source/simulator/solver/phase_field_fault_assembly.cc#L589) solves `(M + η_d K)V = b`. The material nodes carry signed speed V in m/s and force density f = η_d V in Pa. The same two shape weights interpolate f back to each bulk point.
4. Read [CohesiveMaxwell::response](../../source/material_model/rheology/cohesive_maxwell.cc#L24) with that interpolated traction. The returned stress enters the momentum test-gradient integral and its derivative in [assemble_stage](../../source/simulator/solver/phase_field_fault_assembly.cc#L748). The effective stage stress uses the transported parent and half-duration h. Even at frozen damage a cohesive point can store strain. The [phase functional and fracture rows](../../source/phase_field/fracture_rows.cc) remain usable independently of the curve.
5. On convergence [the nonlinear stage](../../source/simulator/solver/growing_fault_step.cc#L316) reassembles the candidate, checks the nodal moments, then stages the recovered bulk state. [PhaseFieldFault::stage_transported_endpoint](../../source/material_model/phase_field_fault.cc#L163) and its [post_accept_timestep callback](../../source/material_model/phase_field_fault.cc#L204) carry it to endpoint coordinates and publish the endpoint DG fields at acceptance. [StripMaterialHistory::accept_endpoint](../../source/material_model/phase_field_fault/strip_material_history.cc#L153) installs the native candidate and ledger once. The pilot stages its nodal rates and advances its slip observer on the same acceptance signal.

**Other routes.** Without the prescribed cohesive curve, the same midpoint assembly integrates by section and solves [one signed resistance root per strip](../../source/simulator/solver/phase_field_fault_assembly.cc#L601), with stage-aged RSF when selected. For prescribed-trace Stokes the Simulator instead uses [FaultStokesCoupling](../../source/simulator/solver/fault_stokes_coupling.cc) with the positive-speed, fixed-age traction solve and [section balance](../../source/simulator/solver/fault_section_balance.cc). The current nodal dashpot has no age. C1 proposes a third location for data, material integration stations *along* the line. An age at such a station needs the speed interpolated there from adjacent nodes.

**C1 timestep dependency.** [PhaseFieldFault::timestep_rates](../../source/material_model/phase_field_fault.cc#L70) pairs the selected law with accepted and, when available, completed rates. [FaultRSF::execute](../../source/time_stepping/fault_rsf.cc#L28) uses that same index for local slip resolution, accepted age, predicted endpoint age and the next step or retry limit. Its reaction hook returns the retry before acceptance. The other direct consumer is the [Picard section test adapter](../../benchmarks/fixed_fault/picard_section/probe.cc), which uses the law reference for observation. For ordinary strips the indices are sections and [accept_endpoint](../../source/material_model/phase_field_fault/strip_material_history.cc#L153) advances each law state with its signed midpoint rate for the accepted duration. Prescribed-trace Stokes uses positive vertex speeds and [accept_section_rates](../../source/material_model/phase_field_fault.cc#L934) advances vertex ages after acceptance. The nodal pilot skips strip age updates. For C1, supply the parent and completed Q1-interpolated speed at each material line station to the controller and commit the law there once per accepted step. Matching array lengths alone cannot certify matching material identities.

| Responsibility | Entry point |
| --- | --- |
| Surface energy and irreversibility | The [crack law](../../include/aspect/phase_field/crack_geometry.h) defines the functional. The DGQ2 fracture rows assemble the cell density, its consistent stage tangent, and the SIPG face and volume contribution in two dimensions. Neither needs a fault trace or a resistance law. |
| Reconstructed geometry and transfer | The [mature trace](../../include/aspect/reconstructed_fault/material_fault_trace.h) provides projection and Q1 interpolation. The [material sections](../../include/aspect/reconstructed_fault/material_sections.h) provide strip membership, quadrature and arclength. The growing stage assembles the free-rate and mobility integrals on those sections. |
| Local material response | The [resistance interface](../../include/aspect/material_model/rheology/fault_resistance.h) dispatches to a selected law. The [RSF implementation](../../source/material_model/rheology/rate_and_state_friction.cc) evaluates traction and advances its own age on acceptance. The [growth criterion](../../include/aspect/material_model/phase_field_fault/growth_criterion.h) evaluates candidate plane scores from quadrature moments and a supplied resistance response. |
| Coupled equations and timestep | After the field stages, the [coupled fault entry](../../source/simulator/solver_schemes.cc) selects the [growing nonlinear step](../../source/simulator/solver/growing_fault_step.cc) or the [mature solver](../../source/simulator/solver/mature_fault_newton.cc) for coupled Newton on a prescribed trace. The [growing stage assembly](../../source/simulator/solver/phase_field_fault_assembly.cc) supplies the physical residual and tangent. The [mature section balance](../../source/simulator/solver/fault_section_balance.cc) supplies the Q1 force rows for both mature solvers. The [mature Stokes coupling](../../source/simulator/solver/fault_stokes_coupling.cc) projects the section loads and accepted stress. The simulator controls retries and acceptance. The material owns accepted history. |

The [physical Stokes row comparison](results/bulk-stokes-patch/README.md) identifies the shared intact plane-strain Maxwell and pressure terms. On a straight formed strip at fixed speed, the mature excess-compliance density and the growing cohesive mobility density can give different nodal loads at equal integrated power.

Growing momentum and native shear history use one dimensionless slip increment at the midpoint.
With transported cohesive shear $a_n=2E_n^c:P$, predictor shear $t$, signed resistance $f$,
traction remainder $r$ (Pa), and mobile fraction $F$, this increment is
$s=F(t-f+r)/G-(1-F)Ba_n$. The point rate is $s/(Bh)$ in s⁻¹.
The constitutive update evaluates the difference using the common denominator of the mobile
and locked fractions, then adds the low traction remainder. The material retains the full tensors
for endpoint stress and cohesive energy. The [signed point, restart and varying-profile checks](results/cohesive-slip/README.md)
measure how each formulation transfers a prescribed speed to the bulk.

Mature Picard and coupled Newton use the same Q1 section tridiagonal factorization and substitution. Picard eliminates zero prescribed-rate increments, solves for the free increments, and applies its 0.9 speed-floor safeguard to the whole correction. The original prescribed force row gives the signed reaction. [Physical rows and measured Picard corrections](../../benchmarks/fixed_fault/picard_section/README.md)

## Run the two poster examples

Start with an ASPECT Release installation containing the examples and plugin SDK. Set
`prefix` to its absolute path in your shell. For the build and SDK check see
the [configured-prefix example](results/iposter/installed-review-checks.md). Configure
ASPECT with `-DCMAKE_INSTALL_PREFIX` set to the intended destination and
`-DASPECT_INSTALL_EXAMPLES=ON` before installing.
Both examples write accepted output in a fresh directory. Distances are in metres
and times in seconds.

```sh
: "${prefix:?Set prefix to your selected ASPECT installation}"
aspect=$prefix/bin/aspect-release
growing=$prefix/benchmarks/growing_fault
layered=$prefix/benchmarks/layered_moving_fault
export ASPECT_SOURCE_DIR="$prefix"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=$(mktemp -d /tmp/aspect-fault-examples.XXXXXXXX)
mkdir "$run/seed" "$run/layered"
cp "$growing/growing_seed.prm" "$run/seed/"
(cd "$run/seed" && mpirun -np 2 "$aspect" growing_seed.prm)
```

To archive a runnable experiment, save the input you passed to ASPECT, its
included parameter files, vertex tables and any pressure data, with their
relative paths and the installation and plugin identities. The output
`parameters.prm` records the expanded configuration. It includes defaults
from both fault formulations. Reading it as input makes those inactive
settings explicit and triggers the material's conflict checks.

**Change frictional pressure in the growing seed.** In `Adiabatic conditions model /
Function`, edit `set Function constants = p0=200, dp_dz=0`. Using `dp_dz=50`
adds 50 Pa per metre of depth below the top face. The consumed pressure and
signed rate by strip are in `friction-pressure-0001.csv`. At 5 ms strip 0,
at a depth of 0.967005 m, sees 248.350247 Pa and slips at 2.86411e−15 m/s.
With the default constant 200 Pa it slips at 7.34745e−14 m/s. The native
deviatoric stress in Pa is in `output-growing-seed/points-0001-r*.csv`.
Read xx, yy, zz and xy by cell and native quadrature index. Positive normal
stress denotes tension. The work and energy terms are in `balance-0001.csv`
in J/m of out-of-plane thickness. The three named DGQ2 stress fields store
the accepted Cartesian tensor. The native point files evaluate this tensor
at the strip quadrature, with zz = −(xx + yy).

The initial phase and all four walls use the same frame. To change its angle
α counterclockwise from +x or its center, set `xc,yc,tx,ty` in **both**
`Initial composition model / Function` and `Boundary velocity model / Function`.
Use `(tx,ty) = (cos α,sin α)`, set `Material model / Phase field fault / Seed tangent angle` in degrees
and set `Forward seed tip` to the center plus 0.5 m times that tangent. The
phase tapers forward from the center and across its normal. The walls impose
extension along the seed and simple shear across it. The rates in s⁻¹ are
`extension=0.003, shear=0.020`. Both velocity components rotate with this seed.
The 20° and 30° growing seeds have friction stations inside the 2 × 1 m domain.
At 45° with this center the first strip has no in-box station for adiabatic pressure.

**Change the load across the viscosity transition.** Build the layered
benchmark provider against the same SDK as the executable. Its ordered input
table is installed beside the parameter file. The `ASPECT_SOURCE_DIR` setting
above lets an external run locate that table under the installation prefix.

```sh
cmake -S "$layered" -B "$run/layered-plugin" -DAspect_DIR="$prefix/lib/cmake/Aspect"
cmake --build "$run/layered-plugin" -j 1
cp "$layered/layered.prm" "$run/layered/input.prm"
echo "set Additional shared libraries = $run/layered-plugin/liblayered_moving_fault.release.so" >> "$run/layered/input.prm"
(cd "$run/layered" && "$aspect" input.prm)
```

Set `Postprocess / Layered background / Wall velocity contrast = 1` in
the layered input to halve the default 2 m/s shear loading. Leave
`Translation = 2` to keep the mean wall motion fixed. The plugin's
`layered mature fault` material supplies η(y) = 5.5 + 4.5 tanh(y/0.35) Pa s.
Its `layered background` column supplies the horizontal velocity on the sides
and bottom, the horizontal traction on top, and the incoming stress for
physical transport. The upper and lower ends of the side walls then move at
2.5 and 1.5 m/s. At 12.5 ms the top shear traction falls from 0.06072736 to
0.03036368 Pa. The selected top provider prescribes the accepted column value
recorded in `layered-background.csv`. Follow each material ID in
`material-2-surface-0.csv` at 25 ms. The accepted spatial stress is sampled
in `material-2-rank0.csv` in Pa.

The vertex table gives position, age and persistent background shear by ID.
At fixed phase, changing `Degradation magnitude` scales the excess compliance
and its normal integral by the same factor. The ratio returning slip to Stokes
is invariant. For vertex 9, increasing the magnitude from 50 to 200 changed
the initial raw integral from 11.74481 to 46.97924 m. The largest sampled
normalized weight stayed at 3.40482 m⁻¹.

Generate both high-resolution PNGs and vector PDFs from these runs. The
[poster captions and plotting details](results/iposter/README.md) give the
angle convention, observation windows and measured vertex displacements.

```sh
export MPLBACKEND=Agg
python3 "$growing/plot_seed.py" "$run/seed/output-growing-seed" "$run/figures"
python3 "$layered/plot_layers.py" "$run/layered/output-layered-moving-fault" "$run/figures"
```

## Select the fault calculation

The two inputs below use the built-in `Material model / Model name = phase field fault`. The layered example above uses its benchmark specialization of the mature material.

| Input | Physical choice | Accepted output |
|---|---|---|
| [Mature trace](../../benchmarks/fixed_fault/mature_trace.prm) | `Fault geometry = boundary spanning` and a static phase. A prescribed interior curve can instead use `fixed interior` with static or transported phase, or `advected interior` with transported phase and physical stress. | `mature fault statistics` writes `fault-labels-NNNNN.txt`. Read `fault_tau_xx`, `fault_tau_yy` and `fault_tau_xy` from the named additional visualization outputs. The older `fixed fault statistics` selector produces the same files. |
| [Growing seed](../../benchmarks/growing_fault/growing_seed.prm) | `Compositional field methods = midpoint fault phase` on one `phase field` selects the irreversible strip solve with the configured AT1 or CZM geometry. Set the seed tip, tangent, cohesion, Maxwell modulus and viscosity under `Material model / Phase field fault`. This example takes friction pressure from the ASPECT adiabatic profile. | The built-in `phase field fault history` postprocessor writes the accepted native tensors in `points-NNNN-rR.csv`, one strip table per clock, and the physical-step work ledger. |

ASPECT's ordinary factory constructs `MaterialModel::PhaseFieldFault` for both inputs. In `parse_parameters()` the material finds the composition named by `Phase field / Phase composition` and reads its already resolved method. A mature geometry declaration or vertex source conflicts with midpoint selection. Growing seed and prescribed-compression controls require that selection. Older mature files keep the original `automatic` inference of geometry from the phase role. [Material registration and selection](../../source/material_model/phase_field_fault.cc)

Both formulations require the box's `zero topography` initial model. The
trace normal integrals use the box faces, and the growing graph uses those
faces to locate the stations where friction samples adiabatic pressure.
A separately registered material that inherits the parser supports the
mature trace, including spatial viscosity overrides. To support growing
strips, its parameter reader must opt into the homogeneous midpoint Maxwell
response. [Material extension contract](../../include/aspect/material_model/phase_field_fault.h)

At the first fault stress field the Simulator calls `PhaseFieldFault::prepare_stress_history_for_attempt()`. The fault material transports accepted DG stress to the midpoint with the accepted physical velocity and stage-time boundary values. Growing strips carry bounded damage, the DG projection of cohesive strain per mobile fraction, its native remainder and signed/absolute shear inventories. The arriving Bernstein damage supplies the midpoint obstacle. Frozen growth gives zero material damage production. A mature interior fault samples its midpoint phase and geometry during mechanics. Its ordinary full-duration composition result supplies its endpoint phase. The mature stress parent rotates by half an interval of accepted bulk-minus-slip spin before the full-duration midpoint Maxwell update.

After convergence the Simulator calls `stage_transported_endpoint()`. The material projects the locally recovered tensor at midpoint receivers, applies the remaining mature spin and advances the provisional history over the second half-interval with the same accepted velocity. Boundary values use the outgoing leg’s own stage times. Slip, law state, endpoint fields and material identities publish together after the repeat decision. A zero-duration step initializes its spatial fields without either transfer. Growing stores both DG and native endpoint values, stage friction work and distinct transport/projection energy changes. On restart the material rebuilds native rules on the restored mesh. The inclined moving pilot still misses its spatial budgets. The ordinary growing seed’s section cuts also retain their known material-motion limitation. [Stage and endpoint measurements](results/shared-midpoint-transport/README.md)

On the growing outgoing leg, the source is the pair of incoming parcel damage and damage produced over the full mechanical interval, both at midpoint coordinates. The second component is the recovered phase less the incoming phase. Both travel with the same accepted velocity, upwind face flux and SSPRK3 stage times. The boundary supplies its prescribed reservoir damage and zero new mechanical production. Each stage preserves both cell means during limiting: inherited damage bounds the remaining room for nonnegative production. The material publishes their sum. An independent frozen run from the same parent therefore provides the outgoing lower bound, including on cells crossing the growing front. [Ordering, boundary-flux and spatial-accuracy checks](results/ordered-damage-and-spatial-accuracy/README.md)


The stress transport comparison covers the solver grouping (`3db08e6d9`), its section header (`3d3a8e41f`), and the material entry point (`1dfc0db0b`). The one- and two-rank paired runs cover the prescribed trace, receiving cohesive strain and frozen storage. Both the remeshed cohesive run and the mature checkpoint continuation reproduced the accepted fields across the ownership change. The handoff contains the commands, retry counts and unit fixture qualifications.

```text
refactoring/phase-field-fault/results/stress-history/README.md
```

To change the shared RSF law, edit [the rheology](../../source/material_model/rheology/rate_and_state_friction.cc). To change a strip-history restart field, edit its [record definition](../../include/aspect/material_model/phase_field_fault/strip_material_history.h) and the archive writer and compatible readers above. To change the initial phase profile on the prescribed curve, edit [the polyline initial-composition plugin](../../source/initial_composition/fault_polyline_gaussian.cc). It also runs with an ordinary background material.

### Change the material response

Write all fault-material settings in `Material model / Phase field fault` on either route. This line doubles the growing seed’s shear modulus. With the 50 Pa/m pressure gradient, the accepted shear stress at the first native point increases from 75.9788626 to 151.9540527 Pa at 5 ms. The [measured field and replay](STATUS.md#assignment-a--public-fault-settings-and-accepted-output) use the same seed, velocity and adiabatic profile for both runs.

```text
subsection Material model
  subsection Phase field fault
    set Shear modulus = 2e6
  end
end
```

Specify Maxwell `Viscosity` in Pa s under `Material model / Phase field fault`. Both routes require this value. When migrating an omitted historical fault viscosity, use 5e24 on a prescribed trace or 1e8 on the old growing selector. Simple-model viscosity alone was ignored on that growing selector. On older public inputs that used Simple viscosity for the fault, move the effective value into the fault subsection. The default shear moduli remain 1e10 and 1e6 Pa respectively. Use the same subsection for `Friction normal stress` and the selected law's coefficients. Phase energy, compositional fields, Stokes parameters and thermal background properties keep their ordinary ASPECT owners.

For an already formed cohesive band on a fixed mesh, keep the `midpoint fault phase` composition method and set `Material model / Phase field fault / Fix cohesive phase = true`. Give every material strip an established seed plane. The midpoint phase bounds both equal the transported incoming coefficient. The material still transports and publishes recoverable shear, signed slip and physical stress. The default value `false` permits phase growth. The [frozen cohesive trial](results/frozen-cohesive/README.md) measures the reaction and compares this choice to a storage-free prescribed mature trace.

For growing strips, set `Seed tangent angle` in degrees counterclockwise from +x and `Forward seed tip` in Cartesian metres. `Target strip width` is the maximum material-strip spacing in metres, independent of later refinement. `Section quadrature order` gives Gauss points per subinterval in each direction. `Cohesion` is the cohesive strength in Pa. On a fresh start the initial composition model supplies Cartesian `stress_xx`, `stress_yy` and `stress_xy` in Pa for the native and DG representations. Plane strain supplies zz = −(xx + yy). Restart restores the DG stress and compatible native history. The seed geometry and cohesion inputs belong to `Material model / Phase field fault`. ASPECT's adiabatic pressure profile and the `Phase field` fracture functional retain their own subsections.

`Phase field / Phase composition` names the physical phase read by both fault materials and the surface-energy reporter. Its default is `phase_field`. To call it `damage`, change the composition name in both places. Both fault formulations require the three named stress fields with method `explicit DG SSPRK3`. Explicit fixed geometry supports the same static DGQ2 phase with either the generic or phase-field role. For moving phase the phase-field role with SSPRK3 selects bounded Bernstein transport.

Set `Fault vertex file = mature_vertices.txt` inside `Material model / Phase field fault`. The [example table](../../benchmarks/fixed_fault/mature_vertices.txt) starts with `id x_m y_m`. IDs are consecutive integers beginning at zero. Positions in metres define an ordered, open curve. The tangent points from each ID to the next. Set `Fit trace to phase = false` to keep those positions for a curved seed. The optional fit requires a straight boundary-spanning seed. Optional named columns `initial_age_s` and `background_shear_Pa` can appear in either order. Comments start with `#`. ASPECT reads the file once on rank zero and distributes it. Relative filenames use the run directory.

The example table is equivalent to these inline entries in the mature material subsection.

```text
set Fault vertices = .5,0; .5,.5; .5,1
set Initial label ages = 10,11,12
set Initial label shear tractions = 3.85,3.80,3.75
```

Supply each vertex quantity once. Without a per-ID value, `Initial age` in seconds and `Background shear traction` in Pa give uniform values. A per-ID shear replaces the scalar and participates in every subsequent balance. A stateless law rejects initial ages. At fixed mature phase the degradation magnitude scales the raw normal integral and local excess compliance together, so the normalized slip weight is invariant.

Set `Resistance law = rate and state` in the public material subsection to select RSF. The default law and its route-specific default coefficients reproduce historical inputs. To add a law, implement `FaultResistance`, declare its inputs with the ordinary ASPECT parameter handler and register its declaration and constructor once. It provides positive-speed traction at fixed incoming state for the mature trace and the signed stage root for the growing strip. Ages in seconds and opaque checkpoint state have separate accessors. The [dashpot plugin](../../benchmarks/growing_fault/linear_resistance.cc) exercises both contracts and has empty constitutive history.

The declaration callback runs once in the canonical subsection. Its constructor reads the same entries and receives the physical route. RSF uses an empty optional numeric entry to select an omitted value at construction. Prescribed-trace/coupled defaults are 1/10 s for initial age, 0.01/0.015 for direct effect, 0.015/0.02 for evolution effect, 1e−6/0.001 m/s for reference speed and 0/1000 Pa s/m for damping. Route-specific SDK ranges are checked at construction. The [external dashpot](../../benchmarks/growing_fault/parameter_compatibility/weighted_dashpot.cc) declares its nested weights through the ordinary parameter handler.

For a mature trace, `Initial slip rate` (m/s) seeds the vertices before the first Stokes solve. RSF uses `Reference speed` in its constitutive law. Omitting the initial rate uses the historical reference-speed input, or its mature default of 1e−6 m/s, including for historical stateless runs. An explicit initial rate makes the two choices independent.

### Prescribe a curved mature fault and its slip sense

The [installed curved example](../../benchmarks/fixed_fault/curved_mature/curved_mature.prm)
extends the homogeneous Maxwell/RSF box. Edit the [ordered vertex file](../../benchmarks/fixed_fault/curved_mature/vertices.txt)
to prescribe both the physical curve and the initial phase ridge, including
the two endpoints on the box. The example selects these settings:

```text
subsection Material model
  subsection Phase field fault
    set Fault geometry = boundary spanning
    set Fault vertex file = $ASPECT_SOURCE_DIR/benchmarks/fixed_fault/curved_mature/vertices.txt
    set Fit trace to phase = false
    set Mature slip sense = opposite tangent
  end
end
subsection Initial composition model
  set List of model names = fault polyline Gaussian
  subsection Fault polyline Gaussian
    set Background phase = 0.03
    set Peak phase = 0.35
    set Gaussian width = 0.15
  end
end
```

During ordinary composition initialization, this model reads the coordinates
from the same `Fault vertex file` parameter. At each physical interpolation
point it sets the named phase to 0.03 + 0.32 exp[−(d/0.15 m)²]. Here d is the
minimum distance to the finite segments, including their ends. The 0.15 m
width describes the initial Gaussian. The separate `Profile half width`
controls mechanical admission, and the fracture functional owns its length
scale. After startup ASPECT holds the DG phase field. The [installed instructions](../../benchmarks/fixed_fault/curved_mature/README.md)
show how to change one vertex in a local copy.

On each segment, let **t** point along increasing ID and let **n** be its
counterclockwise normal. The default `along tangent` gives ε = +1.
`opposite tangent` gives ε = −1. The positive-normal side slides relative to
the negative-normal side in direction ε**t**. Reversing vertex order reverses
both frame vectors and preserves their dyad. The background shear in Pa is
measured in the selected sense. Speed and accumulated distance are positive
in either sense. A positive speed on the right-dipping example therefore
produces up-dip relative motion for the chosen setting.

The box face of each endpoint follows its incident edge. At a corner the
incident edge selects the face with the largest normal component; a tie selects
the lower coordinate axis. Unequal edges and changes of dip are allowed.
A segment admits a point whose perpendicular foot falls between its vertices
and inside its normal support. At an overlap only the closest admitted
segment supplies the weight. A point outside every segment's normal strip
receives zero slip load, even close to a sharp bend. Ray normalization still
integrates the whole in-box normal at each along-segment station. Consequently
there is no global unit-integral claim across overlapping or uncovered fans.
The [figure and independent checks](results/mature-release/README.md) show the
size of this effect in the small box.

Use normal ASPECT checkpointing for a boundary-spanning or interior mature
trace. The material saves the ordered accepted positions, radii, speeds, slip
distances, persistent shear, Maxwell memory and resistance-law state. A
separate physical identity records the input vertices, box, initial support,
fit and motion choices, and slip sense. Identical input coordinates can be
read from a different path. ASPECT restores the bulk FE histories and clock.
The material rebuilds the segment frames when it restores the accepted
positions. After mesh and solution transfer it recomputes the normal
profile on the restored phase. Only a fresh straight seed
runs the fit. Older mature interior checkpoints retain their original
along-tangent convention and law-specific readers. Archives lacking a
prescribed seed identity cannot verify the original vertex coordinates.
Resuming a boundary-spanning trace requires a checkpoint written with its
accepted labels and physical trace identity.

### Select CZM for a growing seed

In the oblique seed example, set `Crack geometry = CZM` under `Phase field`. The material keeps the input cohesion $c$ in Pa as the intact homogeneous onset strength. With $K_f=G_c/(c_0\ell)$ it chooses $m=2G K_f\alpha'(0)/c^2$. The midpoint mechanics retains the existing degradation and resistance laws. The CZM local tangent is $-2M$ for the consistent Bernstein mass matrix. The projected search and Krylov preconditioner use the positive lumped mass plus the SIPG gradient matrix. The AMR band follows the profile half-width $\pi\ell/2$ for CZM and $2\ell$ for AT1. The direction search uses radius $2\ell$ for both. AT2 has zero intact slope and an infinite stationary profile, so the positive-strength fault and finite-width marker each diagnose that choice.

To run the CZM example from an installation, copy both input files into a fresh directory. The three-step run writes its native history and work ledger there.

```sh
run=$(mktemp -d)
cp "$prefix/benchmarks/growing_fault/"{growing_seed,growing_seed_czm}.prm "$run/"
(cd "$run" && "$prefix/bin/aspect-release" growing_seed_czm.prm)
```

The same solver advances fixed and evolving cohesive phase. Growing checkpoints carry the name of the crack geometry. Older supported checkpoints imply AT1. Onset and short nonuniform discrete evolution are qualified. A traction–separation curve, mesh-converged propagation speed and specimen-scale softening require separate evidence.

```text
benchmarks/growing_fault/growing_seed_czm.prm
include/aspect/phase_field/fracture_rows.h
source/phase_field/fracture_rows.cc
source/simulator/solver/phase_field_fault_assembly.cc
```

## Use ASPECT's adiabatic pressure for friction

Run `aspect adiabatic_pressure.prm` beside the installed nine-strip input. To change the depth gradient in Pa/m, edit `dp_dz`. To recover the constant 200 Pa experiment, set it to zero.

```text
subsection Material model
  subsection Phase field fault
    set Friction normal stress = adiabatic pressure
  end
end
subsection Adiabatic conditions model
  set Model name = function
  subsection Function
    set Variable names = depth
    set Function constants = p0=200, dp_dz=50
    set Function expression = 293; p0 + dp_dz*depth; 1
  end
end
```

Positive compression is the complete ASPECT reference pressure at the fault in Pa. Geometry supplies depth in metres. The pressure lookup for both formulations is prepared once per attempt at $t_1-\Delta t/2$ in seconds. It is sampled at the physical fault locations throughout the friction residual, linearization, direction choice and signed-work evaluation. A repeated attempt rebuilds the lookup. A zero-duration initialization samples its physical start time. At fixed geometry neither a perturbation of the Stokes pressure unknown nor a change to normal deviatoric stress enters this friction derivative.

For a computed hydrostatic profile, set `Use surface condition function = true` and supply pressure and temperature in `Compute profile / Surface condition function`. ASPECT evaluates both surface data at the requested clock, converting to years when configured. The separate midpoint column uses ASPECT's ordinary downward hydrostatic integration, including the material density, thermal expansion, heat capacity and gravity. Endpoint postprocessors continue to see the ordinary column. For zero gravity and $p_s(t)=100+20t+400t^2$ Pa with $t$ in seconds, the 0–0.1 s attempt uses 102 Pa for friction and reports 106 Pa at the endpoint. A retry ending at 0.05 s uses 100.75 Pa. [Stage-pressure and friction checks](../../benchmarks/fixed_fault/phase_ridge/check_stage_pressure.py)

A static depth function or ASCII data retains its ordinary pressure lookup. With `Use surface condition function = false`, ASPECT integrates the reference table at initialization and retains that table, including if the gravity model later changes. With updates enabled, supported gravity fields are spatial. These include the built-in vertical, radial, ASCII and time-independent function fields, and external position-only gravity providers. A time-dependent gravity function, tidal potential or external gravity plugin with undetermined Simulator-state dependence lacks an explicit stage gravity evaluator. A time variable in the depth-only pressure function or reference-composition function is also diagnosed because ASPECT does not advance those parser clocks. Omit a fault-only compression scalar when selecting the adiabat. The Stokes pressure has its own datum.

* **Mature trace.** The section solver projects each supported Q8 bulk point onto its current segment and samples pressure at the foot. Advection moves that sampling location before solving the next attempt. The default `resolved normal traction` still adds background compression, solved pressure and the negative normal component of deviatoric stress. It requires a traction-anchored pressure. The prescribed closure also supports a closed velocity box with bulk pressure normalization.
* **Growing strips.** Each signed root uses the pressure at the arclength midpoint of the in-box portion of its represented fault. Behind the seed tip the graph follows the seed. Beyond it the graph connects contiguous accepted formed stations using the arriving angle, then continues with its last slope through prospective strips. The box cuts the two end intervals. All nine roots enter the bulk response. An empty intersection or nonpositive pressure at a consumed station gives an input diagnostic. Locations and pressures are fixed for the attempt, including the prospective score, return to the bulk and work ledger. A cutback rebuilds them from the same accepted parent. In `phase field fault history`, `friction-pressure-NNNN.csv` gives the actual consumed pressure and accepted rate at each material ID.
* **Restart.** Existing records without adiabatic metadata retain their historical closure. For a function the checkpoint identifies the variables, constants and pressure expression. Equivalent text written differently can require starting a new run. For ASCII data or a static computed profile it checks the pressure table. Accepted sampling points and pressures survive a growing restart even after a front turns. The existing format requires `Use surface condition function = false` for a computed profile at checkpoint write and comparison, including when the configured surface expression would happen to be constant. Dynamic computed profiles are qualified for in-memory retry. A new trajectory with those inputs starts from initial conditions.

![Measured compression and accepted slip rate versus physical depth](results/interface-c1/pressure-depth.png)

## Change fault compression in the small growing example

Run `aspect prescribed_compression.prm` from a writable copy of the installed `benchmarks/growing_fault` directory, including its four-field reference input. The [small input](../../benchmarks/growing_fault/prescribed_compression.prm) includes the four-field nine-strip case on a 2 m by 1 m box and stops at 5 ms. It clears the inherited legacy setting `set Surface pressure = 200`. Choose `prescribed constant` and set the normal compression used to calculate friction.

```text
subsection Material model
  subsection Phase field fault
    set Friction normal stress = prescribed constant
    set Prescribed fault compression = 250  # Pa, positive in compression
  end
end
```

Use 200 Pa to reproduce the original experiment. Both spellings may appear if their values agree. The signed strip resistance, the search over prospective slip planes and the admissible step duration use the prescribed compression. The separate Stokes pressure datum fixes the additive constant in the Q1 pressure field. With the mature default, the normal traction comes from the local stress, pressure and background compression.

### Read stress at an accepted endpoint

* **Growing fault.** Select `phase field fault history` (historically `growing fault history`) in `Postprocess / List of postprocessors`. In the output directory, `points-0001-r0.csv` contains the first accepted physical step on rank zero. Read all rank files for that step using `cell,q` as the key. The spatial deviatoric stresses are `tauxx,tauyy,tauzz,tauxy`, in Pa. The positive sign denotes tension for a normal component and traction along +x on a +y face for xy. The frame time in seconds is in `balance-0001.csv`. The static compositions named `tau_*` in the frozen fixture are independent of these tensors. A successful rewrite of a frame removes obsolete rank shards for that clock. File creation, final writes and closes are checked collectively; the error names the file and writer rank.
* **Mature fault.** Select `visualization` and its `named additional outputs`. Read `fault_tau_xx`, `fault_tau_yy` and `fault_tau_xy` in the endpoint solution file. They are the three accepted in-plane deviatoric DG stresses with the same sign and units. The [homogeneous input](../../benchmarks/fixed_fault/fixed_fault.prm) applies a time-dependent shear traction at the physical midpoint of each interval.
* Keep `Enable elasticity = false` on both routes. The ordinary visualization variable `stress` computes the compression-positive viscous estimate $pI-2\eta\epsilon(u)$ for these incompressible models. The fault outputs above include the material's Maxwell and slip history. Engineering total stress is $\sigma=\tau-pI$ using pressure and deviatoric stress at the same time. Both formulations solve pressure at the midpoint and publish deviatoric stress at the endpoint.

## Follow one accepted step

| Input and ordinary caller | State entering the attempt | Trial and publication |
| --- | --- | --- |
| [3-D scalar slabs](../../benchmarks/explicit_dg_transport/slabs.prm), single advection | ASPECT owns the old FE block and old Q2 velocity. The resolved per-field method selects the operation and the field role selects the basis. | The composition switch advances the selected candidate once. Its implicit companion uses the ordinary matrix. ASPECT rotates time levels after acceptance. |
| [Stationary mature fault](../../benchmarks/fixed_fault/stationary.prm), single advection / iterated Stokes | The material owns the replicated ordered trace, its slip, rate and normal integrals, the resistance law's state, and the accepted spatial stress in three DGQ2 fields. Both half-intervals transport the tensor with the accepted rock velocity. | Picard obtains its first section rates from the stage predictor when contact is closed. A finite opening in that initial predictor triggers a bulk equilibration with the incoming or prescribed rates. Every returned Stokes solution must satisfy positive compression and section convergence. With static phase, a boundary-spanning trace also supports coupled Newton. It tests both residuals on each returned bulk/rate pair. After the repeat decision the material commits stress, slip and law state together. |
| [Moving mature fault](../../benchmarks/layered_moving_fault/layered.prm), single advection / iterated Stokes | Same material identities and DG history. The accepted velocity transports the phase, vertices and stress parent. | Picard binds the midpoint trace to its half-step phase and projects the Maxwell response. Endpoint geometry uses the ordinary full-step phase. The returned projection and rates can veto bulk convergence. The converged pair is retained for joint publication. |
| [Growing fault](../../benchmarks/growing_fault/onecut.prm), single advection / iterated Newton Stokes | ASPECT owns the old FE fields. The material owns local native point tensors and signed shear inventory, replicated strip slip, plane, formed flag, rate and resistance, and optional law state by material ID. | Ordinary temperature and companion fields advance. The composition switch defers the single midpoint phase to the coupled solver. A completed attempt stages a candidate. The material installs it and advances law history only on acceptance. |

Both Picard entry points call `solve_stokes_by_picard_iteration()`. Look for `prepare_stokes_picard_iteration` before assembly and `check_stokes_picard_convergence` after the solve. The BP3 production input sets `Nonlinear solver scheme = single Advection, iterated Newton Stokes`. Each attempted timestep runs one temperature and composition stage. BP3 holds temperature and phase fixed. Its three fields of type `stress` select `explicit DG SSPRK3`. The field stage advances the tensor with the accepted rock velocity, then prepares a rotated parent for every nonlinear evaluation. The Maxwell initialization interval does not advance this spatial clock. Both positive-duration fault Newton solves enter the same [correction loop](../../source/simulator/solver/fault_newton.cc) from [the ordinary ASPECT scheme](../../source/simulator/solver_schemes.cc).

The Simulator records the applicable fault material after parsing the nonlinear scheme and validating the field methods. After the ordinary temperature and composition stages, `solve_single_advection_iterated_newton_stokes` calls `solve_coupled_fault_newton` for both formulations.

* Its mature branch prepares the stage Stokes constraints and load, then calls [the mature equations](../../source/simulator/solver/mature_fault_newton.cc). They test the scaled bulk and free section norms. The condensed Stokes right-hand side includes the section imbalance, and the recovered nodal rate uses the same imbalance even for zero bulk correction. Trial rates obey prescribed values and the floor. A trial installs physical fields and rebuilds the ordinary Stokes load. A shorter trial starts at the retained Newton iterate. Exhausting the fractions restores that iterate and its load before control returns to ASPECT.
* `GrowingFault::advance_step` limits the initial phase at startup. At positive duration [the growing equations](../../source/simulator/solver/growing_fault_step.cc) classify the Bernstein coefficients, supply the fixed-row direction, and project phase at each trial. A heavily damped physical direction can compete with a positive phase direction. A change of prospective planes requests another residual at the same fields. On the final planes, fresh candidate recovery checks mechanics, projected phase and signed section inventory.

[The shared interface](../../include/aspect/simulator/solver/fault_newton.h) takes both physical residuals with their own targets. The driver counts accepted corrections, starts each search at unit length, halves on rejection, and selects the best admissible trial. It checks the fields reached by the last allowed correction. Mature allows 24 halvings and equality at the sufficient-decrease threshold. Growing allows 12 halvings and requires strict decrease unless both residuals converge. The common entry installs the growing phase and mechanical fields, or the mature pressure-normalized Stokes blocks. It records the final iteration count and emits one successful `post_nonlinear_solver` signal. The respective linear solvers keep their existing per-solve notifications. Mature Picard, including interior seeds, and ordinary non-fault defect correction follow their existing ASPECT entries.

[The attempted interval](../../include/aspect/time_stepping/step_interval.h) takes its endpoint and explicit duration from ASPECT. The Stokes stage uses endpoint minus half the duration, and DG inflow starts at endpoint minus the duration. A repeat rebuilds from the accepted parent with the duration selected by ASPECT, including a repeat at the same duration. A checkpoint resumes with the serialized clock, step size and accepted fields. [The Simulator repeat decision](../../source/simulator/core.cc) gates the material's `post_accept_timestep` publication and endpoint postprocessing. [Qualification and before/after traces](results/shared-fault-newton/README.md).

After a converged solve, [the Simulator requests endpoint transport](../../source/simulator/core.cc#L2306). The material prepares endpoint DG fields and native history before the timestep manager examines the attempted step. If the step is accepted, [the Simulator emits the acceptance signal](../../source/simulator/core.cc#L2516). The [material subscriber](../../source/material_model/phase_field_fault.cc#L204) copies the prepared endpoint fields and promotes the native candidate or finalizes the prescribed trace. At zero duration the initialized DG coefficients are already the physical stress and the cumulative age and slip increments are zero. Postprocessing, history shifts and checkpoint output see the accepted fields.

Both delegates stream cell-local xx, yy and xy coefficients in Pa through [`write_fault_stress_fields`](../../include/aspect/material_model/phase_field_fault/stress_fields.h). It assigns owned compositional DoFs, compresses the three vectors with insert semantics and installs those blocks. The [mature delegate](../../source/simulator/solver/fault_stokes_coupling.cc) owns cut-cell projection and recovery of interior endpoint moments. The [growing material history](../../source/material_model/phase_field_fault/strip_material_history.cc) owns constant-preserving projection, reconstructs native zz as −(xx+yy), and accounts for the resulting storage change. [Physical equations, structural comparisons and replay commands](results/fault-timing-publication/README.md).

Growing midpoint mechanics uses ASPECT's cell pressure–velocity coupling on
its native strip-split quadrature. The signed block is
$B_{ij}=-\int q_i\,\nabla\!\cdot v_j\,dA$. With stage fields $hu$ and $p/G$,
multiply the native momentum row by $G$ for Pa m and divide the native
continuity row by $h$ for m²/s. The residual and its derivative use the same
cell entries, including contributions to prescribed masters on hanging faces.
[Physical row checks, constraints and cost](results/pressure-velocity/README.md)

### A phase independent of faults

The simulator parameters own one immutable `SurfaceEnergyModel`. The reporter reads it when enabled. The midpoint assembler obtains the same instance from the simulator parameters with reporting disabled. For phase $d$ in $[0,1]$, the local and gradient densities are $G_c\alpha(d)/(c_0\ell)$ and $G_c\ell|\nabla d|^2/c_0$. The pairs $(\alpha,c_0)$ are $(d,8/3)$ for AT1, $(d^2,2)$ for AT2 and $(2d-d^2,\pi)$ for CZM. The reporter integrates the broken FE gradient over owned cells and sums over MPI. A collective range check admits 64 machine epsilons at the ends, using admitted values as sampled. It reports J/m out of plane in 2-D and J in 3-D. For the discrete growing balance use the midpoint ledger, which includes interior SIPG face work. Its phase operator uses the selected geometry for both the midpoint first variation and endpoint energy. [Configuration owner](../../include/aspect/phase_field/surface_energy_model.h) · [Three laws](../../source/phase_field/crack_geometry.cc) · [Reporter](../../source/postprocess/phase_field_surface_energy.cc) · [Midpoint fracture operator](../../source/phase_field/fracture_rows.cc)

Explicit material advection uses the accepted velocity. Its volume action on a test $v$ is $\int_K s(u\cdot\nabla v+v\,\mathrm{div}\,u)$, with outward upwind flux subtracted before the cell mass inverse. Each SSPRK3 substep exchanges current-stage coefficients and samples inflow at $t,t+h,t+h/2$. The interior speed bounds every substep. Bounded phase also enforces the cell mean-loss bound and scales about the mapped mean to enclose the whole polynomial after each stage. Signed tracers and the batched plane-strain stress adapter share the spatial action. [Per-field dispatch and inflow](../../source/simulator/solver/explicit_composition.cc) · [Stage assembly and MPI exchange](../../source/simulator/solver/dg_transport.cc) · [Bernstein enclosure](../../include/aspect/phase_field/bernstein_bounds.h)

### Prescribed curved-trace comparison

The [quarter-circle experiment](../../benchmarks/fixed_fault/curved_trace/README.md) exercises the ordinary mature forward slip stress and reverse nodal loading with a local tangent. On a prescribed smooth fault, analytic endpoint tangents allow a cubic to cover material missed by a polyline's finite normal fans. The [accuracy and cost measurements](results/curved-trace-pilot/README.md) quantify this difference against continuum work and individual nodal loads. The production mature geometry and growing strip solve retain their existing representations. For growth, first verify how the tip supplies tangents and how its finite-width transfer survives rejection and restart, then compare slip spaces on that geometry.

### From bulk work to mature label rates and back to Stokes

For physical duration $\Delta t$ the fault material rotates the transported deviatoric parent to the spatial tensor $T$ (Pa). Set $h=\Delta t/2$, $B=1/(1+hG/\eta)$ and $\kappa=BhG$. The stage response is $\tau_m=BT+2\kappa D$, with the plane-strain deviatoric symmetric velocity gradient and the signed, distributed fault shear included in $D$ (s⁻¹). Bulk momentum uses $\tau_m-p_m I$. Section balance uses the same stage traction with the incoming frictional age. The mature specialization stores zero recoverable cohesive shear. At the midpoint the material recovers $2\tau_m-T$, projects it, applies the remaining half-spin and transports it to the endpoint. Acceptance publishes the resulting stress and advances slip and age once. Step zero uses half the positive initialization interval to define the mechanics coefficients while physical time, slip, age and accepted stress stay at their initial values.

The mature Newton and Picard solves apply velocity, interior and pressure prescriptions at the physical midpoint. The external traction function uses this same clock. The bulk solver scales its pressure unknown and accounts for the boundary lift before eliminating constrained rows. A retry repeats these operations with the new duration and the same accepted history. Adiabatic friction samples the stage column at the projected foot. Dynamic surface pressure or temperature uses the separate hydrostatic stage integration described above.

With balanced loading the Stokes field is the velocity correction. Bulk and surface strain-rate outputs and the top-boundary strain-rate residual and statistics form the symmetric gradient of the physical velocity before computing components, invariants or averages. The wall plugin may supply its analytic spatial derivative through `FaultLoadingVelocityGradient`. Existing mature simple-shear providers contribute their reference speed times the transfer density and the validated signed slip dyad. The divergence-free lift leaves volumetric strain rate unchanged. [Written-array and derivative checks](results/fault-timing-publication/strain.md).


1. A Q1 material label retains its index when it moves. Adjacent labels orient each segment and its slip frame. A straight boundary-spanning seed may be fitted once to the ridge of the initial FE phase. Interior seeds use their prescribed vertices. On initialization or rebinding, the profile integrates $H=m d(1+d)/(1-d)^2$ along the in-box normals and projects the integrals to the labels. The normalized weight $\chi$ has units of inverse length. A finite association width must cover significant weight. Interior checkpoint records store its evolved radius at each vertex. Zero radii designate full in-box normal rays. A restart must use the saved convention. The mature normalized transfer requires a resolved finite normal integral below the degradation pole at $d=1$. [Trace and fit](../../include/aspect/reconstructed_fault/material_fault_trace.h) · [Ray quadrature and normalization](../../source/reconstructed_fault/phase_profile.cc)
2. At Q8 bulk points, interpolate the trial speed $V=\sum N_jV_j$. The resolved option uses background compression plus dynamic pressure less normal deviatoric stress. The prescribed option evaluates the ASPECT adiabat at the material projection. The signed driving shear is the persistent background shear plus $\varepsilon\,t\cdot\tau n$. At fixed incoming age the force balance is tested with $N_i\chi\,dA$. The negative rate derivative contributes $N_iN_j\chi(\kappa\chi + R')\,dA$, with pointwise stage viscosity $\kappa=hG/(1+hG/\eta)$ in Pa s, where $h=\Delta t/2$. Sum the Q1 bands across MPI and solve for all label speeds. Geometry, bulk iterate and projection defect stay fixed during this section Newton solve. [Section sampling, bands and convergence veto](../../source/simulator/solver/fault_stokes_coupling.cc) · [Constitutive response contract](../../include/aspect/material_model/rheology/fault_resistance.h)
3. The kinematic return is $\chi V\varepsilon\,t\otimes n$. The implicit plane-strain deviatoric stress and the material offset form the complete physical stress. The offset includes relaxed memory and $-2\kappa\,\mathrm{sym}(\chi V\varepsilon\,t\otimes n)$. For a boundary-spanning trace, the coupling projects the signed slip stress into cell-local DGQ2 with the same Q8 measure as the section rows. Ordinary Q3 Stokes assembly subtracts the contraction of this load and the relaxed parent stress with the symmetric velocity test gradient. On the supported affine Q2 cells the resulting slip work equals the reverse section work. The provisional endpoint retains the pointwise constitutive stress and its cut-cell projection before the outgoing leg. For interior mechanics, transport precedes rotation by accepted bulk-minus-slip spin, then relaxation. Picard compares the returned Q8 projected moments with the assembled moments. Accepted DG xx, yy, xy are physical stresses in Pa. [Maxwell coefficient and DG outputs](../../source/material_model/phase_field_fault.cc) · [Weak load](../../source/simulator/assemblers/fault_stress.cc)

### From native points to a growing strip

Fixed strips partition the mesh using the seed direction. A cut cell's chord rule assigns each native point to a material strip. Mechanics and slip transfer use physical area divided by strip arclength. With $h=\Delta t/2$, the plane-strain predictor is $B(\tau_{\mathrm{arr}}+2G\,\mathrm{dev}\,\varepsilon(a))$, $B=(1+hG/\eta)^{-1}$, where $\tau_{\mathrm{arr}}$ is the Cartesian deviator carried to this point, including its out-of-plane component. Each whole strip solves $V=V_{free}-M f(V,\theta_h)$ for a **signed** root. Rate, resistance and frictional work use that root. A separate check uses the representable native increments and diagnoses an unresolved transfer sign before advancing history. A state-free law supplies the same resistance/slope contract with empty history. [Strip rules](../../source/reconstructed_fault/material_sections.cc) · [Local response](../../source/material_model/rheology/cohesive_maxwell.cc) · [Material and checkpoints](../../source/material_model/phase_field_fault/strip_material_history.cc)

At the first physical step the forward seed tip must lie in the mesh. The initialized phase must have local support along the incoming seed tangent immediately behind the tip. The phase can taper to zero at the tip or end on an MPI partition face.

For a prescribed wall function, the displacement unknown on a constrained Q2 velocity component is $h v_D(t_n+h)$ in metres, where $h=\Delta t/2$ and $t_n$ is the accepted parent clock. A repeated attempt evaluates the function again with its own $h$. The growth solver supports the ordinary velocity function (including ASPECT's year conversion) and zero velocity.

At the midpoint the solver assembles mechanics, continuity, strip borders and the irreversible Bernstein phase obstacle. The force variation is $f' (\delta V_{free}-f\,\delta M)/(1+M f')$. Only the prospective direction score uses the accepted front's localized kernel. Each candidate resistance uses the mobile area $AF$ over the full strip. The raw and centered direction moments share the disk weight $A k C^2$, where the degradation law evaluates $C=(1-\phi)^2/[m\phi(1+\phi)+(1-\phi)^2]$ directly, including when the mobile fraction rounds to one. A changed plane triggers reassembly and a formed plane retains its direction. The final residual, phase KKT check and ledger use the accepted map. At midpoint coordinates the provisional endpoint phase uses twice its stage value less its incoming value. Endpoint tensors use twice their stage values less their transported parents. The outgoing leg carries projected DGQ2 stress and the recovered native history to their endpoint receivers. The ledger records both transport and projection changes in stored energy. The midpoint can equilibrate while its extrapolated endpoint still has downhill phase directions. [Coupled solve and return](../../source/simulator/solver/growing_fault_step.cc) · [Prospective direction](../../source/simulator/solver/fault_growth_direction.cc) · [Discrete endpoint evidence](results/strip18/intervals.json)

The simulator asks its velocity and prescribed-solution managers for data at $t_n+h$, in seconds, and builds a fresh constraint object from static constraints, wall interpolation, interior prescriptions and finally the explicit-time signal. A prescribed-solution plugin evaluates its indicator and value on that clock. A plugin which adds a pressure datum or overrides a wall value registers `post_constraints_creation_at_time` and uses its time argument. This signal also runs at the ordinary ASPECT clock. An endpoint-only hook or velocity plugin gives a diagnostic on an explicit-stage request. Function walls share their ordinary coordinate, vector-basis and unit conversions and keep a separate stage clock. The field adapter scales velocity by $h$ and pressure by $1/G$. A missing physical datum selects one independent Q1 coefficient as a zero gauge.

The native operator caches mapped quadrature and shapes for one attempt. Its homogeneous deal.II constraints reconstruct dependent coefficients and transform the test and trial shapes, including both strip borders. The growing equations choose the fixed rows. The shared Newton driver selects the trial fraction. Both backends require the norm of the condensed, lifted free equations to be within $8\times10^{-13}$ of the largest of the free residual, affine load and their sum (absolute for zero scale). The direct backend can reuse its factorization to correct roundoff. Its independently scaled bordered residual is reported for diagnosis. A numerical trial failure on an owned cell is shared before entering the next strip reduction. Invalid accepted material history preserves its rank and cell diagnostic.

The final plane map must pass fresh finite mechanical and projected-phase tests before the material can stage an endpoint. Candidate recovery uses the residual and the rounded native endpoint, including the low part of strip traction needed to verify signed slip and work. Tangent evaluation is requested only for a linearization. The selected resistance law receives its compression, half-duration and applicable full-step slip budget. Its registered growing rate-and-state implementation supplies algorithm choice and work counters. ASPECT stages velocity and pressure at the midpoint and publishes phase and native history at the endpoint after timestep acceptance.


For a frozen parent, stage and plane map, `FaultStageSystem::solve_prescribed_rows` takes prescribed **increments** on independent stage rows owned by each rank. The wall lift is in metres, pressure uses $p/G$, and a phase lift is the chosen stage bound minus the current Bernstein coefficient. Both backends solve $J_{FF}d_F=-r_F-J_{FC}c$ with $d_C=c$ and can return $r+Jd$ on the original rows. The direct solver factors the bordered matrix on rank zero. FGMRES eliminates the strip equation including the lift. The growing formulation classifies all owned phase coefficients from the physical projection argument $q-g/m$ at once. Exact lower and upper ties impose their corresponding bound, including coincident bounds. The line search clips phase to the admissible interval and re-evaluates mechanics and projected phase on the same prospective planes. When a physical Newton direction fails or needs more than one halving, the driver compares it with a bounded positive phase correction lifted through the mechanical and strip equations. A provisional first direction may use an accepted numerical hint. Only a fresh physical residual can certify the returned state. Continuity restoration prescribes zero increments for every phase coefficient and measures the returned weak divergence on all independent pressure tests, including the datum.

## Choosing a supported configuration

| Choice in the parameter file | Supported scope and boundary conditions |
| --- | --- |
| `Phase field` | The four settings also accept their legacy location `Postprocess / Phase field surface energy`. Explicitly setting both locations requires agreement. Defaults are `Crack geometry = AT1`, `Phase composition = phase_field`, `Fracture energy = 1` J/m² and `Length scale = 1` m. Positive toughness and length are required by consumers. Select `phase field surface energy` in the postprocessor list to report all three columns. AT1, CZM and AT2 are qualified for this phase-only functional and the discrete DGQ2 surface rows. |
| `Compositional fields / Compositional field methods` | Default `field` is implicit. Select `explicit DG SSPRK3` independently per signed generic/chemical tracer or bounded `phase field`. Use discontinuous degree two, Q2 velocity, a fixed conforming nonperiodic Cartesian box, and single advection in 2-D or 3-D. Incoming DG composition uses the boundary composition manager at each SSPRK3 stage time. Selected rows must be unconstrained and have zero reaction. Splitting, melt, native elasticity and the ordinary composition limiter are excluded. [Mixed example and settings](../../doc/sphinx/user/methods/compositional-fields.md) |
| Mature `Material model / Model name = phase field fault` | Select `explicit DG SSPRK3` for the three nodal DGQ2 fields of type `stress` named `stress_xx`, `stress_yy` and `stress_xy`, plus a fourth DGQ2 composition named by `Phase field / Phase composition` (default `phase_field`). Use plane strain, block AMG, a fixed box with zero initial topography, incompressible continuity and elasticity off. Select `single Advection, iterated Stokes` for Picard or `single Advection, iterated Newton Stokes` for coupled Newton. The coupled Newton option uses a static boundary-spanning fault with the viscosity-weighted pressure mass preconditioner. For resolved friction set `Pressure normalization = no`. Supply a physical normal-traction datum or one prescribed midpoint pressure coefficient in a closed velocity box. Closed-fault compression must be positive. The single-lithology Simple model supplies thermal properties and density. |
| `Material model / Phase field fault / Fault geometry` | `boundary spanning` uses static phase. `fixed interior` holds the vertices fixed with static or transported phase. For either explicit geometry, static phase uses nodal DGQ2 with type `generic` or `phase field`. Transported phase requires type `phase field` and method `explicit DG SSPRK3` for bounded Bernstein DGQ2. An interior seed uses ordered material vertices and `Fit trace to phase = false`. `advected interior` requires transported phase. All mature geometries transport stress. The legacy default `automatic` infers boundary-spanning geometry from type `generic` and advected interior geometry from type `phase field`. |
| Mature trace support and history | `Profile half width = 0` means the full current normal cross-section. A finite interior width deforms with the material. Exterior stress order is xx, yy, xy in Pa, time in seconds. The initialization interval (s) supplies the Maxwell coefficient at clock zero. Per-label ages (s) and initial shear tractions (Pa) follow vertex order. |
| `phase field fault` with `midpoint fault phase` | Use one DGQ2 `phase field` with `midpoint fault phase`, configured AT1 or CZM energy and the single-advection / iterated Newton Stokes scheme. Set positive `Material model / Phase field fault / Prescribed fault compression` in Pa or select the shared adiabatic profile. Use `Pressure normalization = no`, fully prescribed flux-compatible wall velocity and at most one simple pressure datum. Requires a nondeforming 2-D Q2/Q1 nonperiodic Cartesian box, separate velocity and pressure blocks, homogeneous incompressible continuity, zero gravity at native points and elasticity off. Observe only accepted endpoints. The three nodal DGQ2 stress fields take the `explicit DG SSPRK3` method. The material owns their physical endpoint, the recoverable cohesive strain and the strip law state. Adaptive refinement supports hanging faces. The seed tangent angle is measured counterclockwise from x in degrees. The forward tip is in metres, cohesion in Pa and viscosity in Pa s. |
| `Discretization / Stabilization parameters / Phase discontinuous penalty` | Dimensionless multiplier in the growing phase's symmetric interior penalty. An empty setting inherits the existing temperature `Discontinuous penalty` (default 10). The discrete fracture ledger includes both the flux and squared-jump terms. Use the independent surface-energy reporter for the volume terms alone. The checkpoint stores the effective phase value. |
| `Solver parameters / Stokes solver parameters / Stokes solver type` | Mature mechanics uses ASPECT block AMG. For growth, block AMG and block GMG both provide separate velocity and pressure blocks. For growth, `Solver parameters / Growing fault linear solver` selects the midpoint linear correction. With `direct`, rank zero factors the bordered matrix using UMFPACK. With `distributed Krylov`, each rank owns bulk rows and the solver eliminates strip increments collectively. The default `auto` selects direct through a bordered size of 4000 and Krylov above it. The ordinary direct Stokes layout combines velocity and pressure and is rejected. Startup identifies the effective solver. |
| `Solver parameters / Growing fault friction solver` | `safeguarded Newton` (default) and `lagged state` solve the same signed rate-and-state equation at the midpoint of each growing strip. An active RSF slip budget bounds the speed. Both return the derivative including the midpoint age response to the coupled mechanical solve. A restart may switch methods. Growing resistance plugins retain their own local algorithms with the default setting. |
| Retry and restart | A retry reconstructs all trial history from the accepted parent. Boundary-spanning and interior mature runs restore accepted geometry and history, and rebuild the derived profile on the restored FE phase. Growing runs restore same-version DG stress with native strip and point history. Start native-only growing inputs fresh after adding the three transported stress fields. The growing reader reconstructs native rules after mesh restoration and checks the mesh, parameters and law before observers run. Composition checkpoints compare the basis per named field. Known legacy nodal discretizations can continue as nodal. An ambiguous pre-metadata 2-D phase needs evidence of the saved selection. [Checkpoint reader](../../source/simulator/checkpoint_restart.cc) · [Basis and lifecycle controls](STATUS.md#increment-6a) |

The [material parameters](../../doc/sphinx/parameters/Material_20model.md), [composition choices](../../doc/sphinx/parameters/Compositional_20fields.md) and [postprocessor parameters](../../doc/sphinx/parameters/Postprocess.md) list the exact spellings and defaults. The layered rheology, prescribed-rate specimen and linear resistance control are benchmark plugins. RSF is the default on both production routes.

## Qualification by paper example

| Example | Implemented and exercised | Scientific evidence still required |
| --- | --- | --- |
| 1 · Mature dipping fault | The solved 60° fitted AT1 trace has a corrected 38-label history. A prescribed right-dipping trace now reproduces both signs of the coupled work and thrust-side motion and continues from its own checkpoint. The layered translating seed exercises transported phase, stress, return work and nonuniform RSF. These small SI boxes qualify transfer and time levels. | Elastic BP3-type 30°, 60° and 90° curves, stations along dip, free-surface intersection and slip-induced normal traction. Compare the lower-crustal rheologies at common 60° loading. |
| 2 · Single forward front | Two-rank nine-strip native endpoints and coarse/fine 18-strip schedules qualify the implemented stage law. The strict donor comparison retains four angle failures inherited from the first strip-15 turn. | Timestep-converged **physical front advance** at matched clocks. The 5–10 ms coarse/fine windows give added fracture energies of 5.55047/15.04138 µJ/m with no additional strip forming. [Phase increments](results/strip18/phase-increments.png) · [Direction score and off-peak control](results/strip18/peak.json) |
| 3 · Regional megathrust | A prescribed curved trace retains its contacts, segment frames, slip sense and history on restart. The mature path consumes EOS density in ordinary Stokes assembly. Small-box controls cover resolved normal traction, density isolation and adiabatic compression at the current fault position. | An equilibrated gravity column with the fault evaluator, regional temperature and density, pressure/stress reference, then a gravity-loaded transect and station comparison. The growing solver requires zero gravity. |

For an installed run, build with `ASPECT_INSTALL_EXAMPLES=ON`, then invoke `bash PREFIX/benchmarks/verify_phase_field_fault.sh NEW_DIRECTORY MPIEXEC` outside the checkout. It uses the installed executable, examples, observers and stationary reference. The checkers use Python with NumPy, Matplotlib and a local two-rank Open MPI launcher. The [working record](STATUS.md#increment-6b) gives the scoped build, independent donor comparison and resource protocol. The [verification guide](VERIFICATION.md) specifies the frozen clocks, units, budgets and expected failures.

## Solver ownership

| Responsibility | Normal caller and implementation |
|---|---|
| Nonlinear step, phase bounds, final plane check | The Simulator's coupled-fault entry calls `GrowingFault::advance_step`. The growing step supplies trial, correction and recovery callbacks to the shared `FaultNewton::iterate`. [Growing step](../../source/simulator/solver/growing_fault_step.cc) |
| Physical trial equations | `FaultStageSystem::assemble_stage` assembles momentum, continuity, phase and the strip derivatives on the native cell measure. It calls the ordinary Stokes viscous work operation on 3-D deviators with coefficient $B$ for $hu$. [Stage assembly](../../source/simulator/solver/phase_field_fault_assembly.cc) |
| Fixed-row linear solves | The nonlinear step supplies the prescribed row increments. Start at `FaultStageSystem::solve_prescribed_rows` in the [stage linear solver](../../source/simulator/solver/fault_stage_linear_solver.cc) for the direct factorization, distributed Krylov solve, and recovery of physical row reactions. |
| Mature stage constraints | The Simulator builds and installs the midpoint pressure and velocity lifts beside its explicit-time Stokes constraints. [Stage preparation](../../source/simulator/core.cc) |
| Mature section balance and projections | Picard and mature Newton use the same Q1 section assembly and tridiagonal products. Newton consumes `FaultStokesCoupling::SectionLinearization`. The fault Stokes coupling samples and projects bulk stress, assembles its Stokes load and publishes accepted endpoint moments. [Coupling and section interface](../../include/aspect/simulator/solver/fault_stokes_coupling.h), [section balance](../../source/simulator/solver/fault_section_balance.cc), [projections](../../source/simulator/solver/fault_stokes_coupling.cc) |

`MaxwellStageCoefficients` supplies implicit-midpoint viscosity and parent weight.
`StepInterval::midpoint()` gives the physical sampling time. Material history
is published at the ASPECT acceptance gate. [Intact Maxwell qualification](results/intact-maxwell/README.md)

### Native history on a prescribed cohesive curve

A prescribed material curve uses frozen damage production. Each owned Cartesian cell supplies tensor Gauss points and weights independently of the curve. The curve projects a point onto a material edge and interpolates the two vertex functions. The native history owner stages the resulting signed vertex rate, traction and slip together with the bulk tensors. A rejected attempt discards the staged endpoint. The curve checkpoint stores vertex positions and histories, the native order, physical parameters and owned-cell records. Refinement transfers one phase-weighted reconstruction per parent cell.

Read StripMaterialHistory::initialize_native_history, FaultStageSystem::assemble_stage, and the growing step's candidate recovery in that order. At the optional RSF timestepper a speed must be interpolated at the same material station as its accepted age. Nodal mechanics has no independent strip root.

| Remaining use of the ordinary growing partition | Physical output | Prerequisite for retirement |
|---|---|---|
| Native cut rules and section transfer | Signed rate, traction, work and strip age at the section's compression | Verify curve projection, conservative return, pressure and history initialization on newly attached segments. |
| Prospective-plane selection and seed-connected graph | Admitted plane, orientation and damage-supported tip | Verify an autonomous curve-based growth direction and attachment law under refinement. |
| Growth-directed refinement, checkpoint and output | Supported damaged region, persistent material identities and restartable native tensors | Transfer material-curve labels and histories across growth and mesh changes, then compare against the ordinary growing route. |

### Experimental signed curve RSF

For a prescribed cohesive curve with frozen damage production, select the registered signed curve rate and state resistance in the canonical fault subsection. Supply Initial curve vertex ages in seconds, the strengthening RSF coefficients, damping in Pa s/m and prescribed positive compression in Pa. The loaded benchmark's run.py generates the signed 45° fixture through ordinary inputs.

CurveRateState initializes 32 material stations per Q1 element and owns their ages through RateStateHistory. Station identity is the material element and its fixed reference coordinate. An assembly interpolates signed speed at each station, evaluates exact half-step aging and integrates both resistance and its total speed derivative. NodalCohesiveTransfer solves the kinematic and resistance rows and supplies the implicit force derivative to the existing momentum border. The accepted material stores nodal slip and promotes each station's full-step age once. FaultRSF timestep selection uses those same station ages and interpolated trial speeds. A linear law advertises its constant impedance to use the closed-form dashpot reduction. Geometry supplies the material curve and the projection.
