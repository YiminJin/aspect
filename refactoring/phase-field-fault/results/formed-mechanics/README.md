# Formed material in the mature and growing fault solvers

The numerical parent for this comparison is `c9b57c8cb90f8b699754a7015eb266dc4aa4a385`. It includes mandatory tensor transport on both paths. `e5c3326ca` predates that change. The question is whether a finite-width, formed and sliding band with frozen phase obeys the same traction law in the two solvers. The [weak forms and energy derivation](CONSTITUTIVE.md) and the [two-solver reduction](REDUCTION.md) use the same positive compression and orientation.

## One physical attempt in source order

| Operation | Shared computation | Mature caller | Growing caller |
|---|---|---|---|
| Carry the accepted rock tensor to the receiving cell | `Transport::advance_fault_stress_fields` calls `advect_stress`, which applies DGQ2 upwinding and SSPRK3 to all components using accepted rock velocity. | `FaultStokesCoupling::prepare_parent` rotates by accepted bulk-minus-slip spin and relaxes. | `StripMaterialHistory::prepare_transported_parent` reconstructs the arriving recoverable strain in the receiving plane. The small-deformation growing law uses its original fixed spatial frame. |
| Choose the oriented plane | `PlanarFaultFrame` constructs the left normal and the dyad from a unit tangent. `sym(t ⊗ n)` has squared norm 1/2. | `MaterialFaultTrace` supplies the segment frame. `FaultPhaseProfile` applies the specified slip sense and normalized band weight. | `MaterialSections` supplies a strip frame at its selected angle in the 3-D plane-strain embedding. |
| Load the rock, subtract accommodated shear, resolve traction | `FaultMaxwellStress::trial_stress`, `stress_after_slip`, `resolved_shear`, `stress_variation`. | `PhaseFieldFault` and `FaultStokesCoupling` sample the shear for section balance and project the returned Q8 slip stress into the ordinary Stokes load. The condensed Newton action uses the deformation and slip variations. | `CohesiveMaxwell::response` and `derivative` use the same tensor operations on the midpoint strain increment and cohesive shear. `MidpointSystem::select_prospective_planes` uses the same bulk predictor. Native area weights enter the momentum row. |
| Evaluate RSF and differentiate it | `RateAndStateFriction` uses `evaluate_fixed_age` for the regularized traction, logarithmic friction slope and compression derivative. The signed root retains its creep-scale arithmetic. | `FaultResistance::at_speed` supplies the positive-speed response at interpolated accepted age. BP3 supplies station-dependent parameters. | `FaultResistance::solve_strip` adds the half-step aging derivative and condenses the signed rate at fixed incoming age. A stateless law supplies its own resistance through the existing interface. |
| Solve and publish | The timestep manager decides whether to repeat before publication. SSPRK3, kernel evaluations, Newton assembly and line search all read the same accepted parent. | The ordinary Picard or Newton solver returns velocity, pressure and label rates. `FaultStokesCoupling::accept_step` installs the accepted stress, slip and constitutive state. | The midpoint solve also varies bounded phase, evaluates its driving force and selects prospective directions. The material's post-accept hook installs endpoint tensors, the strip ledger, direction and accepted constitutive history. |

A growing strip has an area-integrated signed native rate; a mature vertex has a speed tested against a Q1 basis over the normalized band. At fixed geometry the local stress subtraction is shared. The global section residuals implement distinct traction conditions. The additional unknown responsible for this distinction is the recoverable cohesive shear strain. The author decision is whether, and by what energy-consistent law, to transition finite cohesive storage into a purely frictional mature interface. No new solver or input option is needed for the shared operations.

## Reproduce the qualification

Use two separate installations. The following commands start at the worktree root on the system that produced the measurements. The baseline installation and its retained runs are identified in the [mandatory transport record](../transport-all-faults/README.md). For a new machine, reproduce that record from `c9b57c8cb` first. Every output path below should be fresh. The baseline executable and comparison archives are only read.

```sh
export BASELINE=$PWD/build-fault-parcel
export WORK=$PWD/build-formed-mechanics
export PREFIX=$WORK/install
export MPIEXEC=/opt/openmpi/5.0.6/bin/mpiexec
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
R=refactoring/phase-field-fault/results/formed-mechanics
mkdir -p "$WORK"
cmake -S . -B build-6b/release -DDEAL_II_DIR=/opt/dealii/9.6-local \
    -DCMAKE_BUILD_TYPE=Release -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON \
    -DASPECT_INSTALL_EXAMPLES=ON -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build build-6b/release --target aspect -j2
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -P build-6b/release/cmake_install.cmake
bash "$R/requalify.sh" plugins
python3 -B benchmarks/growing_fault/check_midpoint_solvers.py run "$BASELINE/install/bin/aspect-release" \
    "$WORK/transport-baseline-granite-direct" --case granite --solver direct --steps 1 --ranks 2 --mpiexec "$MPIEXEC"
# Emits all three accepted frames; the final frozen pre-transport comparison exits nonzero.
python3 -Bu refactoring/phase-field-fault/results/mature-release/run_curve.py "$BASELINE/install" \
    "$BASELINE/plugins/layered/liblayered_moving_fault.release.so" "$WORK/transport-baseline-curve"
bash "$R/requalify.sh" mature
bash "$R/requalify.sh" growth
bash "$R/requalify.sh" parcel
bash "$R/requalify.sh" granite
bash "$R/requalify.sh" bp3
bash "$R/requalify.sh" ctest
# Runs the matched-parent continuation before comparing the independent backend starts.
bash "$R/requalify.sh" remesh
```

The shared tensor and traction operations add no mesh field, replicated strip vector, stage exchange, global reduction or saved coefficient. The stage still packs 27 DG stress coefficients per 2-D cell, with 27 additional strain coefficients on the growing route. Newton, Picard, direct/Krylov selection and restart formats remain owned by their original solvers. The public geometry, phase methods, pressure, rates, physical inflow and timestep settings are unchanged.

## Packages and source identity

The production checkout for both standalone archives is `6e30a69b1`. The prior transport-on executable was identified by SHA-256 `e81a9c0ab92ec9d401023d6d6377f661591270b0b9e937dbb1ad10d62de8ae20`. Its version banner contains the configure-time hash `e5c3326ca`; it ran the subsequently built mandatory stress stage. The final Release executable identifies `6e30a69b1`, SHA-256 `e92dab6733622d8ab99d1dded3c198358679d38e5a56816268fd9c37a151ddc4`. Neither archive contains a binary. The package README pins the source and the launch instructions build the observer against the chosen installation. The BP3 input, wall loading, 5,776 station rows, plugin source and launcher have their prior bytes. The granite archive has the same three decks, initial tensor, observer source and checkpoint schedule.

```sh
R=refactoring/phase-field-fault/results/formed-mechanics
python3 -B "$R/check_packages.py" "$(git rev-parse 6e30a69b1)"
python3 -B benchmarks/bp3_qd_thrust/stampede3/package.py "$WORK/bp3-regenerated.zip"
python3 -B refactoring/phase-field-fault/results/fault-parcel/package_granite.py "$WORK/granite-regenerated.zip"
cmp "$WORK/bp3-regenerated.zip" "$R/bp3-stampede3.zip"
cmp "$WORK/granite-regenerated.zip" "$R/example2_granite.zip"
```

Read [the growth and formation audit](GROWTH.md) for the fixed-parent tangent, the evolving-phase comparison and accepted strip 11. The [rounding investigation](ROUNDING.md) identifies the two operation-order changes that a normal seed run would miss. The [matched sliding fixture](REDUCTION.md) includes the input, source, figure generator, physical units, time- and space-refinement results, and parent-switch negative controls.

The local stress API is in `include/aspect/material_model/rheology/fault_maxwell.h`. Its nearest release analogue is `Rheology::Elasticity::fill_elastic_outputs`, which uses ASPECT's elasticity history, reaction terms and output conventions. Here the caller supplies the transported tensor and the integrator's deformation and coefficient, and the fault owns its published stress. Both assembled solvers call the shared point operation in production. The branch's midpoint direction code also calls it on prospective planes. No upstream Simulator hunk, elasticity enablement, new timestep hook or specimen-specific production type was required. A different fracture law would change the growing phase and cohesive constitutive rows, and would continue to use the same tensor, orientation and friction operations.

### Installed cases

* **Growing seed and active phase.** At three physical endpoints the two-rank nine-strip run matched the corresponding transport-on native, strip, field and energy tables in every compared value. At 10 ms the independent same-displacement phase substitution changed stress by 8.23253 Pa and strip rate by 8.37666e−5 m/s while the connected mechanical tip stayed fixed. This is a conditional evaluation at the returned bulk iterate. The separate advancing case accepted the formation of strip 11 at 5 ms, with 5.48616e−8 J/m of recoverable energy and +2.04178e−10 J/m of frictional work. The signed RSF, both signs of the stateless law, forward and reverse work, and the one- and two-rank coupled tangent checks are in [GROWTH.md](GROWTH.md).
* **BP3 archive.** SHA-256 `f525597ff944e7c40bd8e74bd1ec1a52d91ee93d158e83ea5ce8db4b0012241b`. The full production deck validated against its installed plugin (SHA-256 `3cca098fca7c94cbde095d32e4a613d25f830121e1f4ae9d69287f0486bd4ed3`). The 1,388-cell two-rank crop started fresh, restored twice and reached 9,687.713629712427 s. At five clocks all 16 IDs and 5,552 native patches per clock met the existing budgets. Age, shear traction, filtered compression, normal integral, bulk velocity and phase matched exactly. Maximum changes in rate, accumulated slip and stored shear were 1.034e−25 m/s, 8.47e−22 m and 1.49e−8 Pa. The correction counts including initialization were 1, 2, 4, 4, 4.
* **Loaded mesh and persistence.** Both backends reproduced their respective 5, 10 and 15 ms reference trajectories exactly. Clean, forced-retry and restored direct endpoints matched. From the same 5 ms checkpoint, direct and Krylov passed at both later endpoints. The strict independent-start difference is recorded in [ROUNDING.md](ROUNDING.md).
* **Adaptive granite archive.** SHA-256 `a72ef1901e32e13be0d5daa018fc1ad02c55aeac6abb84675eee93ab104ea75f`. The extracted compact observer built against the final SDK (SHA-256 `478c9d9d7ff825d979bca05bb343ea9fde87ec7ecdab2e5a7bc60995fd63f4b8`), and all three decks validated. The normal startup used 738 cells, 48 material strips and 13,800 bordered unknowns. At 7.5 µs the automatic and direct runs each reproduced every compared native, section, energy and FE quantity from its own transport-on solver. The peak was +1.000138722255 µm/s on strip 19 and the near-tip rate on strip 35 was +1.000005067856 µm/s. The package resumed the preceding installation's generation 01 to 15 µs and matched all compared values. Changing only the backend gave at most 3.21e−7 Pa in native stress and 8.96e−20 m/s in signed rate, with the two inherited strict DG component failures described in [ROUNDING.md](ROUNDING.md). The [strict output by comparison](strict-comparisons.txt) retains the original tolerances and failing identities. Full-grid BP3 and the long granite production target require server execution.
* **Transport to a receiving cell.** In the mature calculation the assembled load gave −0.29364437004440325 Pa m² against −0.29364437004440386 analytically; keeping the old stress in the cell gives −0.3084580370518121. In the growing two-cell test at 10 ms the assembled work was 29.6815193631 Pa m² and the signed strip rate was +0.00172249993646 m/s, agreeing with independent arriving-stress integration. The stale prediction differs by 0.524098 Pa m², 3.19072e−5 m/s and 0.0493314 rad. The deliberately stale test exited unsuccessfully on these signals. Both rank layouts, carry-through on subsequent steps, incoming stress, accepted DG visualization and the shared stage/halo were exercised.
* **Mature Newton and Picard.** The [installed curve, moving crossing, retry, restart, pre-constraint load and coupled tangent results](MATURE.md) cover both solvers. On the transported-parent control the solved speed was 0.0755989521878976 m/s against 0.0621828412259187 m/s with the stationary parent. The final heated retry matched the clean accepted fields. The public curved run matched the transport-on reference for 5 IDs and 2,304 native points at each of three clocks, with maximum stress difference 5.97e−16 Pa.
* **Release regression suite.** All ten scoped parameter-file CTests passed. The full unit invocation passed 3,282 assertions in 77 cases, including intact relaxation, fixed versus stage-aged friction slopes, and the cohesive storage and phase derivatives. The command uses the previous Release test selection; the stock Debug-vs-Release spelling in the excluded `quick_mpi` reference is documented in the prior release record. No stock or scientific tolerance was edited.

The two archives and reproducibility check are in `ba127acc9`. The specimen and frozen transport-on CSV are in `9cfe2c396`. Its [final report and reproducible figure](REDUCTION.md), [new formation checks](GROWTH.md) and [mature controls](MATURE.md) identify the individual production and test revisions. The strict negative runs remain available independently of the successful comparisons.
