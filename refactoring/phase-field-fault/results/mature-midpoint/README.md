# Mature fault midpoint Maxwell update

The implementation starts at ownership rename commit `73f1fe97d886edf6e5173d0d78312b1982ead968`. The archived solver compared against the manufactured equations has SHA-256 `4701c927997f71a7d53d163c6ca1e381234e0b8cec0a8868ef4952107d8f78fb`. It predates the path-only production renames. Its mature return applied the exponential constant-rate endpoint formula to both the Stokes stage and published stress.

## Equations, clocks and ownership

For a transported, rotated parent $T$ in Pa, $h=\Delta t/2$, $B=(1+hG/\eta)^{-1}$ and $\kappa=BhG$ in Pa s, the new stage is $\tau_m=BT+2\kappa D$. The mature slip contribution to $D$ is $-\chi(V-V_{ref})\varepsilon\,\mathrm{sym}(t\otimes n)$ per second. Both Stokes momentum and Q1 section friction use this stage. Publication after the ASPECT repeat decision recovers $\tau_1=2\tau_m-T$. The slip law uses accepted frictional age during mechanics. A positive physical duration advances the age and signed cumulative slip once. The mature fault has zero recoverable cohesive storage.

Read `include/aspect/material_model/rheology/fault_maxwell.h` for the two coefficients and endpoint, then `source/simulator/solver/fault_stokes_coupling.cc` for the section, projected load and accepted DG mass moments. Growing mechanics calls the same parent weight with its existing half-duration. The immutable parent comes from stress transport and objective rotation for the attempted interval. The initialization interval supplies a finite stage viscosity at physical time zero. Stress publication, slip, spin and age use zero physical duration there.

`Simulator::prepare_mature_stokes_stage` in `source/simulator/solver/fault_stokes_coupling.cc` uses the existing explicit-stage boundary/interior/pressure constraints, changes variables to the scaled Stokes pressure and prescribed velocity lift, and rebuilds sparsity when stage constraints release or couple rows. The ordinary traction assembly in `source/simulator/assemblers/stokes.cc` asks its manager for the Stokes load. The function plugin keeps a separate prepared stage evaluator. Ordinary manager queries retain the ASPECT output clock. A mature traction plugin supplies an explicit-time evaluator or declares a time-independent load. Material evaluation remains local. Section assembly and publication stay with the fault coupling.

## Point and assembled rows

The point test has $G=6$ Pa, $\eta=12$ Pa s, and parent shear 9 Pa. At $\Delta t=2$ s the pure-decay stage and endpoint are 6 and 3 Pa. With $D_{xy}^{bulk}=0.125$ s⁻¹, engineering slip rate +0.75 s⁻¹ gives 4 and −1 Pa. Reversing slip gives 10 and 11 Pa. For pure decay the endpoint amplification is $(1-hG/\eta)/(1+hG/\eta)$. Its magnitude stays below one for positive finite coefficients. Durations longer than two relaxation times alternate the endpoint sign, so a smooth physical relaxation still requires temporal resolution. The driven exact solution is $-6+15\exp(-t/2)$ Pa.

| Steps to 4 s | Endpoint shear error (Pa) | Observed order |
|---:|---:|---:|
| 4 | 0.08602925 | — |
| 8 | 0.02123478 | 2.0184 |
| 16 | 0.00529205 | 2.0045 |
| 32 | 0.00132198 | 2.0011 |

Each manufactured Newton and Picard run on one and two ranks checks 213 independent Stokes rows and 756 coefficients on 28 cells. The stage-row tolerance is $2\times10^{-11}$ Pa m, the DG coefficient tolerance $2\times10^{-10}$ Pa. The [patch derivation and reproducer](../../../../benchmarks/fixed_fault/midpoint_patch/README.md) describe how independent Q5 integrals, constrained pressure and velocity, a mixed bulk/slip tangent, and mass moments are compared with the actual assembled operator and published solution.

| Discriminating case | First failing physical row | Obtained | Required |
|---|---|---:|---:|
| Prior executable, free momentum | x at (0.0625, 0.0625) m, row 16 | −0.02612710323 Pa m | +0.00278742284 Pa m |
| Substitute endpoint in momentum | Same row | +0.00343942901 Pa m | +0.00278742284 Pa m |
| Publish stage | cell `0_2:00`, xx, basis 0 | 0.2000000000 Pa | 0.1000000000 Pa |

The stock transport inputs revealed an additional Picard defect during development. Applying an 8 m/s wall lift to a still-zero interior guess gave $\partial_x u_x=10.66128$ s⁻¹ in cell `0_0:`, Q8 point 23. The resulting trial compressions were −2.29004 and −2.15002 Pa. The closed translating solutions have 4.42857 Pa compression. For this finite opening in the initial predictor, Picard equilibrates the bulk with accepted or prescribed material rates and evaluates friction on the returned Stokes field. When the predictor is already closed, the section-equilibrated first load retains the physical scale of the bulk residual. Starting every case at the incoming rates had stalled a five-label curved boundary-spanning test at a relative residual of 1.04e−11 against its 1e−12 tolerance. Both the subsequent section residual and the physical returned field participate in convergence.

## Replay

From the worktree root with a Release SDK configured for this source, run the command below. Each MPI process uses one computational thread. The replay uses new output directories. The historical binary and baseline native frames are kept separately.

```sh
refactoring/phase-field-fault/results/mature-midpoint/qualify.sh build-maxwell-curve/release build-maxwell-replay /opt/openmpi/5.0.6/bin/mpiexec
```

The checked-in growing lifecycle replay had retained the old `check_midpoint_solvers` import after the file was renamed. Running its `--help` originally failed with `ModuleNotFoundError`. It now invokes `check_linear_backends` and exercises clean, rejected and restarted trajectories.

## Results at the production settings

The final Release executable has SHA-256 `fbd40aaa0fbb591012a6288c5ae8dc662d5005e6e9fa7f2e8991737816399165`. The manufactured patch plugin has SHA-256 `83a29314a2be8e69156056f553468a8a451411eb7ee09f81aaa99e0edc7d4078`. The build used deal.II 9.6, GCC 12.4 and one computational thread per MPI rank. In the four patch runs the maximum stage residual defect was $8.29\times10^{-16}$ Pa m, mixed tangent defect $3.47\times10^{-17}$ Pa m for the prescribed direction, centred-difference defect $1.39\times10^{-13}$ Pa m, and accepted DG coefficient defect $7.58\times10^{-12}$ Pa.

* **Pressure and interior constraints.** With the last free normal face clamped by a time-dependent stage hook, Picard and Newton both recovered the prescribed 0.5 Pa datum at 0.05 s. Both rejected an unanchored closed box and a simultaneous normal-traction and pressure-coefficient datum. A computed column with static surface functions accepted 12.5 ms. Explicit time dependence in either surface pressure or temperature produced a diagnostic before publication. The built-in compute-profile model reconstructs those columns only at ASPECT's endpoint. The existing checkpoint identity rules for time-updated profiles still apply.
* **Rejection and restart.** Five free/prescribed labels and 144 Q3 samples agreed exactly between the uninterrupted run, a checkpoint-only continuation at 25 ms, and a run whose 25 ms attempt was rejected before two 12.5 ms advances. For the physical tensile pulse, the first 12.5–25 ms attempt opened at the 18.75 ms stage. ASPECT cut the interval once. All four accepted snapshots agreed with a clean split to $5.11\times10^{-15}$ maximum absolute difference across exported columns. A sustained 6 Pa tensile load failed before publication. Explicit friction age and imposed rates were checked at every positive accepted time. On the five-station fixed-interior diagonal trace, all 860 native Q8 records at the second positive step were byte-identical across checkpoint continuation.
* **Formed-band comparison.** The 4×4 uniform case ran through 0.05 s. At 0.025 s the independent mature midpoint/RSF solution gives 1.00085323297902 m/s against 1.00085323297898 m/s in the native output. The growing cohesive calculation gives 0.89384031694322 m/s against 0.89384031694296 m/s independently. The two equations retain their respective cohesive storage and age conventions. The separate mixed-wall transport specimen on two very coarse cells reached a relative Picard residual of 1.99e−12 against its 1e−12 limit and exhausted 80 iterations. With the same 0.1 s initialization interval, a separate Newton trial reduced the section residual from 0.00248 to about 0.00181 Pa m before line-search termination. This coarse mixed-wall startup remains outside the qualified cases. Both failures were kept.
* **Growing control.** Three 5 ms steps on the seed used the distributed Krylov backend. At two ranks every compared field, strip, point and ledger entry agreed with the preserved Increment 2/source-review output. The one/two-rank comparison passed its pre-existing tolerances. The growth lifecycle replay checked three accepted transport calls, five calls with two retries, and a two-step checkpoint continuation.
* **Regression suite.** All 3,450 assertions in 82 unit tests passed. The fixed-fault, DG spin-order and DG stress transport CTests passed. The ordinary Cartesian free-surface function traction, ASCII traction and multiple-traction-model CTests also passed. The stock translation regression's observed endpoint error was $1.51\times10^{-14}$ Pa. Coupled Newton still requires an admissible incoming contact for its linearization. The transport-only Newton demonstration with a large initial wall jump supplies its documented pressure guess.
