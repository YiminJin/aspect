# Coupled Newton on a five-vertex dipping mature fault

This is the historical no-advection Newton qualification at `b46834416`. For an exact replay, start the commands below in a checkout of that revision and use its core, benchmark sources and installed inputs together. The current one-line solver selection and commands are in the [global-scheme replay](../mature-newton-scheme/VERIFY.md).

The test uses the ordered polyline, spatially varying age and shear load, prescribed Gaussian phase ridge measured from the polyline and opposite-tangent physical slip sense of the public curved mature example. The unit box has 4 × 4 Q2/Q1 Stokes cells, a 0.2 m normal-traction filter, a 0.005 m/s speed floor and a 12.5 ms physical timestep. Raw and filtered normal traction and shear are recorded at all five material vertices. Every MPI rank owns cells with active fault support.

## What the directional difference measures

Freeze the accepted material state, FE phase and geometry. In physical rock unknowns x = (u,p) and positive speeds V the rock residual is Ax − B V − f; the fault residual r has derivative G δx − K δV. The native section force rows use the two Q1 material basis functions and the local measure JxW χ on Q8, giving units of Pa m. A pressure perturbation is in Pa. In the Stokes matrix the input pressure coefficient is δp divided by ASPECT's pressure scale. The continuity test carries that same scale.

For the finite difference the material fixture stages each admissible trial through set_newton_rates. It calls the physical material evaluation and FaultStressLoad, then adds the plane-strain deviatoric and pressure weak terms evaluated directly on the ordinary Q3 cell quadrature. The analytic rock action multiplies the release StokesIncompressibleTerms and StokesCompressibleStrainRateViscosityTerm element matrices by the physical perturbation in solver units and subtracts the production projected load derivative. Both paths perform constraint scatter and MPI assembly. Fixed wall and body-force terms cancel in the centered and one-sided differences and are omitted from the rock residual used by the probe. The section differences reevaluate the full force rows, including the consistent normal projection and Helmholtz smoothing, through linearize_newton. Only the derivative path calls bulk_to_fault and rate_tangent.

The reference trial has nonuniform positive speeds and nonzero residual. The directions are velocity only, pressure only, slip only and simultaneous changes. A fifth direction recovers δV = K⁻¹(r+G δx) and checks that the observed first variation equals −r. A sixth places the middle vertex at the lower speed bound, tests activation and release under changed pressure, and uses an admissible second-order forward difference there. The other directions use centered differences. Both perturbation sizes are dimensionless fractions multiplying a physical field or speed. With prescribed adiabatic compression a separate pressure-only control requires exactly zero section derivative.

The global momentum and continuity error measures are Euclidean norms of assembled row errors. Fault force uses the largest absolute material row error. Each is compared to its own action scale. The test exercises the ASPECT constrained cell assemblers and the fault coupling used by Newton; the Krylov solve itself is exercised by the endpoint comparisons.

## Replay

Set I to the tested Release install, including examples, and B to a fresh build and result directory outside it. The small fixture, layered observer and existing fixed-fault retry plugin must all be compiled against the matching SDK. The only source in the third library is the stock regression fixture from this checkout.

```sh
ROOT=$PWD
I=$ROOT/build-mature-newton/install
B=$ROOT/build-mature-newton/replay
P=$ROOT/benchmarks/fixed_fault/coupled_newton
mkdir -p "$B/retry-source"
cmake -S "$P" -B "$B/probe" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$B/probe" -j1
cmake -S "$ROOT/benchmarks/layered_moving_fault" -B "$B/layered" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$B/layered" -j1
cp "$ROOT/tests/fixed_fault.cc" "$B/retry-source/"
sed 's/mature_newton_probe/fixed_fault/g' "$P/CMakeLists.txt" > "$B/retry-source/CMakeLists.txt"
cmake -S "$B/retry-source" -B "$B/retry" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$B/retry" -j1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
python3 -Bu "$P/check.py" "$I" "$B/probe/libmature_newton_probe.release.so" \
  "$B/layered/liblayered_moving_fault.release.so" "$B/retry/libfixed_fault.release.so" \
  "$B/cases" --mpiexec /opt/openmpi/5.0.6/bin/mpiexec
python3 refactoring/phase-field-fault/results/mature-newton/plot.py "$B/cases" "$B/coupled-newton.png"
```

## Measured results

The two-rank probe used 963 active Q8 points (466 and 497 on the two owners). Its deliberately off-balance reference had a maximum section imbalance of 0.121841 Pa m. The largest difference between raw and filtered normal compression at a sample was 0.270603 Pa. With prescribed adiabatic pressure the pressure-only section action and its measured change were both exactly zero. The Stokes momentum action for that same direction was 0.356890 Pa m.

At dimensionless step size 0.0001 the two-rank action errors were as follows. The two Stokes columns use assembled Euclidean norms in Pa m. The section columns give the largest absolute material-row action and error in Pa m. The lower-bound row uses a three-point one-sided stencil. The data file also includes the 0.001 perturbations.

| Direction | Momentum error | Continuity error | Section action | Section error |
|---|---:|---:|---:|---:|
| Velocity | 1.86e-13 | 1.19e-12 | 0.0131758 | 4.84e-13 |
| Pressure | 1.64e-13 | 0.00e+00 | 0.16792 | 2.06e-13 |
| Slip | 7.73e-14 | 0.00e+00 | 0.00814448 | 1.38e-12 |
| Velocity, pressure and slip | 1.71e-13 | 1.19e-12 | 0.171994 | 3.27e-12 |
| Recovered slip and rock correction | 1.85e-13 | 1.19e-12 | 0.121841 | 1.53e-10 |
| Vertex at the floor | 1.40e-11 | 0.00e+00 | 0.0957691 | 1.70e-09 |

Starting from exactly the same 12.5 ms Picard checkpoint, Picard and coupled Newton advanced to 25 ms. All five IDs and 144 Q3 samples were compared using the existing absolute 1e−10 and relative 1e−8 endpoint tolerances. Maximum absolute differences were 5.93e−15 m/s in speed, 7.37e−17 m in slip, 6.57e−14 s in age, 7.55e−15 Pa in traction, 9.55e−15 Pa in accepted deviatoric stress, 6.51e−15 m/s in bulk velocity and 4.24e−15 Pa in pressure. Internal shear work against the displacement (y,0) was −3.15931166974e−5 J/m, differing by 7.31e−17 J/m. The Newton endpoint used three corrections in this small case. Its final bulk residual was 7.25e−17 against 7.66e−14 and its scaled section residual was 2.83e−15 against 1e−12. This specimen measures local correctness; it does not estimate BP3 iteration counts or event timing.

Fresh serial and two-rank solutions also agreed at all three clocks. Rejecting the solved 25 ms attempt and retrying at 12.5 ms reproduced every accepted field, rate, age, slip, traction and work value exactly at 0, 12.5 and 25 ms. A separate ordinary calculation initialized all five vertices at a 0.12 m/s floor. IDs 3 and 4 first released at 12.5 ms (0.136583 and 0.151025 m/s). ID 2 released at 25 ms (0.120972 m/s), while IDs 0 and 1 remained at exactly 0.12 m/s. The unsupported interior-geometry and physical-stress-transport selectors both stopped before any endpoint output.

![Picard and Newton endpoint and distributed tangent checks](coupled-newton.png)

**Figure.** Rates at the five material vertices after one step from the shared 12.5 ms parent (left), and errors of the two-rank momentum and fault-row actions relative to their magnitudes at perturbation 0.0001 (right). The floor uses the admissible forward direction. All plotted actions have nonzero denominators.

### Discriminating the two off-diagonal blocks

An isolated copy of the probe omitted the pressure-only direction's rock-to-section derivative and the slip-only direction's section-to-rock derivative. The material evaluations in the residual differences used the unmodified production library. At perturbation 0.001, dropping the first block gave a section-row error of 0.1679204036273349 Pa m; dropping the second gave a momentum error of 0.003161245073022673 Pa m. The checker rejected each direction separately against its zero analytic action and 3e−10 Pa m absolute tolerance.

To reproduce either omission, copy the probe to a scratch source directory and insert the corresponding diagnostic line there. Rebuild it against the same SDK, substitute that plugin path in the serial Jacobian case, and point `actions` at the resulting fresh output.

```sh
# Pressure omission, immediately after "auto rate_action = system.bulk_to_fault(dg);"
# if (name=="pressure") std::fill(rate_action.begin(),rate_action.end(),0.);
# Slip omission, immediately after "system.add_slip_rhs(rate_direction,slip_load);"
# if (name=="slip") slip_load = 0.;
# Run each modified case with its own output directory.
ASPECT_SOURCE_DIR="$I" "$I/bin/aspect-release" "$B/omission/case.prm"
PYTHONPATH="$P" python3 -c 'from pathlib import Path; import sys; from check import actions; actions(Path(sys.argv[1]),False)' "$B/omission/output"
```
