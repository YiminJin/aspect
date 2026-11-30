# Mixed fault rates through the mature solvers

The 1 m square has 16 cells, a uniform phase and five equally spaced stations on a vertical trace. The input gives the material an initial speed of 0.02 m/s. The BP3 extension prescribes 1e−9 m/s from 0.5 m inclusive (IDs 2, 3, 4). The material uses ordinary RSF with a constant adiabatic compression of 5 Pa. One and two MPI ranks ran with one numerical thread each. This small case uses the installed ASPECT executable, the BP3 plugin compiled from the extracted ZIP and test-side observers.

| Measurement | Serial Newton | Two-rank Newton | Serial Picard |
|---|---:|---:|---:|
| First assembled deep speed, m/s | 1e−9 | 1e−9 | 1e−9 |
| Initial accepted ID 1 speed, m/s | 0.189063913157479 | 0.189063913157479 | 0.189063913157366 |
| Largest normalized accepted free residual over three clocks | 3.27e−14 | 3.27e−14 | 3.85e−16 |
| Largest centered tangent defect, Pa m | 7.44e−13 | 8.62e−13 | 7.44e−13 |
| Imposed increments from the mixed tangent solve, m/s | exactly 0 | exactly 0 | exactly 0 |
| Smallest Q8 sample count on one participating rank | 1024 | 512 | 1024 |

At initialization the stress parent is zero and the normalized fault weight is 1/m. With the vertical tangent, along-tangent slip sense and left-facing normal, the material sends `stress_offset_xy = kappa * V / (1 m)` to the ordinary Stokes RHS assembler. The observer reads that assembler’s input at each of its 144 Q3 points. Selecting the first sample by cell and local index keeps the initial assembly distinct from later line-search assemblies. Both solvers gave 9.999999999999999e−10 to 1.0000000000000007e−9 m/s on the deep elements. On the shared element the Newton points matched the linear interpolation between 0.02 and 1e−9 m/s. The first Picard load used newly solved free rates.

At fixed initial bulk iterate, geometry, age, phase and Maxwell coefficient, `K` is the negative derivative of the Q8 section balance. A perturbation of 0.001 m/s at ID 1 gave a last-free action of 0.00162735426421 Pa m, compared with 0.00162735426495 Pa m from a centered difference at fractions ±1e−4. Independent integration of the shared element’s RSF and slip stiffness accounts for 0.000943885445908 Pa m of this action. Omitting it changes the row by more than nine orders of magnitude above the observed difference error. Adding a 1 Pa m imbalance to every prescribed row still gave exactly zero deep corrections.

The accepted free rows balance the Q8 shear and fixed-age friction to the scales in the table. The imposed rows carry reactions from 0.3165 to 0.6481 Pa m across the three clocks. At 0, 12.5 and 25 ms all three prescribed stations match `slip = V t` and the exact aging solution at this speed. Between Newton ranks the maximum observed discrepancies were 5.55e−17 m/s in speed and 1.25e−16 Pa in native stress.

ASPECT wrote checkpoints after each step. Resuming from generation 02 reproduced the uninterrupted 25 ms frame exactly. Independently, rejecting the first 25 ms attempt and retrying at 12.5 ms reproduced all three accepted clocks exactly. These checks cover the five replicated histories, all three reported section tractions and all 144 native samples matched by cell and quadrature point.

## Replay

The following commands use the worktree root as the current directory, the build-tree SDK for the observers, and the installed executable and extracted BP3 extension from the deployment qualification. The driver checks for a fresh destination.

```sh
d=build-prescribed-slip
sdk="$PWD/build-6b/release"
cmake -S benchmarks/fixed_fault/coupled_newton -B "$d/fixtures/probe" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$d/fixtures/probe" -j1
cmake -S benchmarks/layered_moving_fault -B "$d/fixtures/layered" -DAspect_DIR="$sdk"
cmake --build "$d/fixtures/layered" -j1
cmake -S tests -B "$d/fixtures/ctests" -DAspect_DIR="$sdk" -DASPECT_BINARY="$sdk/aspect-release" -DASPECT_RUN_ALL_TESTS=ON
cmake --build "$d/fixtures/ctests" --target fixed_fault -j1
python3 benchmarks/fixed_fault/coupled_newton/check_prescribed.py \
  "$d/install" "$d/fixtures/probe/libmature_newton_probe.release.so" \
  "$d/package/bp3/plugins/libbp3_qd.release.so" "$d/fixtures/layered/liblayered_moving_fault.release.so" \
  "$d/fixtures/ctests/libfixed_fault.release.so" "$d/mixed-replay" --mpiexec /opt/openmpi/5.0.6/bin/mpiexec
```
