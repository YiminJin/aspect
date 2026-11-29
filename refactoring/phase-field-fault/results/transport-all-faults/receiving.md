# Two-slab growing fault

![Receiving slab work, speed and direction](receiving.png)

At 10 ms the left-wall stress ramp has influenced the right-hand slab. Each panel shows the accepted solution or its assembled momentum action, the independent calculation using the arriving stress, and the calculation keeping the old local stress on the same solved bulk/phase iterate. A direction in radians is positive counterclockwise from the horizontal seed. Momentum is signed virtual work per out-of-plane thickness for a displacement test in metres.

On two unit square cells the probe gives the initially accepted rock a uniform velocity (6,0) m/s. The initial Cartesian stress is (15,−8,30) Pa in xx,yy,xy order, with zz = −7 Pa. Incoming xx and xy rise at 50,000 and 30,000 Pa/s, respectively. The test reads ASPECT's returned velocity gradients, phase, native physical positions and areas, and observes the accepted strip directions and rates. The first-step independent P2 upwind action uses the strong derivative with the exact inflow lift (9,−1.5,3). The solver uses one SSPRK3 substep per physical attempt. The exterior matches the initial stress at t=0, then changes within each RK substep. Initial velocity is prescribed only by the test plugin. No native or FE stress history is injected by the probe.

After nonlinear convergence and before history publication, the probe rebuilds the production midpoint operator with the actual returned velocity, pressure, phase and final planes. It samples its assembled momentum vector on the continuous displacement test (0,max(x−1,0)) m. This picks out the right-slab integral of stage shear over area with no pressure term. The independent calculation predicts the shear stress using the Maxwell stage equation, the 3-D deviator of the measured strain, and the signed linear dashpot root from the full receiving strip. A separate direct point sum of the kernel-weighted angle score is maximized over the forward sector. The test also checks the signed slip accumulated from that rate and checks that the transport stage leaves the initial mechanical slip, native cumulative shear, and friction ledger untouched before the first coupled solve.

| Receiving slab at 10 ms | Direct | Independent, arriving | Independent, old local |
|---|---:|---:|---:|
| Momentum action (Pa m²) | 29.6815193631 | 29.6815193631 | 29.1574215267 |
| Signed strip rate (m/s) | 0.00172249993646 | 0.00172249993646 | 0.00169059275510 |
| Material angle (rad) | −0.04751952069 | −0.04751954776 | +0.00181189131 |

With an exterior equal to the initial tensor, the same translating case measures 29.1758369896 Pa m² and 0.00173968918550 m/s. One- and two-rank distributed solves pass the independent comparison. Cells on opposite sides of x=1 m belong to different ranks. Across all four accepted clocks the serial/distributed-layout comparison passes the existing native, FE, strip and balance budgets. The largest native xx difference is 1.64e−8 Pa, the largest signed strip-rate difference 1.52e−12 m/s, and the largest wall-work difference 1.20e−13 J/m. At the ordinary seed solver tolerance of 1e−9, two large, oppositely signed wall reactions gave a first-step net work difference of 1.47e−10 J/m, above its 1.03e−11 J/m comparison budget. This manufactured fixture uses a nonlinear solve tolerance of 1e−12 and retains that comparison budget.

At 20 and 30 ms the test independently projects the previous native recovery strain in each cell, advances the six resolved stress/strain quantities with the measured previous velocity, and adds the transported strain increment in the receiving plane. The old native strain retains its subcell residual. The predicted endpoint strain tensor, measured work, and rate pass at both clocks. At 20 ms the measured rate is −0.00148022282646 m/s and work is 31.4787005592 Pa m². Holding only the old local strain gives −0.00145748733 m/s and 31.4673714 Pa m² on the same solved field. Maximum strain increment projected onto the receiving shear mode is 7.44e−7. The run reports a maximum discarded increment norm of 7.19e−7. At 30 ms the independent and measured rates are 0.00133416710816 m/s and the work is 34.8327719766 Pa m². These Cartesian transfer tests exercise spatial advection only.

## Replay

Run from the worktree root with the final Release installation. Each run directory must be fresh. MPI uses one numerical thread per rank. The Python checkers require NumPy and SciPy. The plotting command also requires Matplotlib.

```sh
I=$PWD/build-fault-parcel/install
P=$PWD/benchmarks/growing_fault/transport
T=$PWD/build-fault-parcel/oracle-replay
mkdir -p "$T"
cmake -S "$P" -B "$T/plugin" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$T/plugin" -j2
V=$T/plugin/libparcel_probe.release.so
A=$I/bin/aspect-release
export MPIEXEC=/opt/openmpi/5.0.6/bin/mpiexec OPENBLAS_NUM_THREADS=1
python3 -B "$P/run.py" "$A" "$V" "$T/direct" --steps 3
python3 -B "$P/run.py" "$A" "$V" "$T/uniform" --uniform
python3 -B "$P/run.py" "$A" "$V" "$T/krylov" --steps 3 --solver 'distributed Krylov'
python3 -B "$P/run.py" "$A" "$V" "$T/mpi" --steps 3 --solver 'distributed Krylov' --ranks 2
python3 -B "$P/compare.py" "$T/krylov/output" "$T/mpi/output"
python3 -B "$P/plot.py" "$T/direct/output" "$T/receiving.png"
```

Negative control (must exit nonzero): `python3 -B "$P/check.py" "$T/direct/output" --stationary-reference`. The 10 ms reference and reported angles are compared within 2e−7 rad, the assembled work within 1e−8 Pa m², and the strip rate within 1e−11 m/s.

## Nine oblique strips and the stateless law

The onecut checker reads the three named stress fields from the FE vector and compares their evaluation to the public native stress. It replays spatial transport using the accepted velocity, prescribed exterior stress and the mapped native samples of recoverable strain. At native points it verifies the cohesive midpoint rate and the signed strain history. The published stress satisfies the bulk Maxwell rate identity with slip projected into DGQ2 on each complete cell. The previous native-only output uses its historical pointwise stress identity. Both paths retain their numerical tolerances. On the 15 ms RSF frame the sum of the three full-interval native shear increments times physical area is 0.00016936797630215438 m². The maximum DG-space Maxwell and native cohesive rate defects are 7.64e−17 and 1.05e−17 /s. The historical principal run also passes its original identities.

Both loading directions of the state-free dashpot pass all three signed roots, force, condensed slope, accepted slip and tensor tests. The positive and negative runs give returned tangent errors of 5.12e−10 and 4.98e−10. Its mature analytic check supplies the matching exterior parent already specified in the mature settings fixture. At 25 ms both material IDs give 0.19025 m/s and 0.0047640625 m. With the earlier zero exterior the two speeds differ from this uniform reference by ±1.72523e−6 m/s. Replaying that same input with the previous Release executable and its SDK plugin reproduces the current label file byte for byte. Both negative provider tests reject their inputs, and the mature state-free interior checkpoint exists.

```sh
B=$PWD/benchmarks/growing_fault
python3 -B "$B/check_history.py" build-fault-parcel/rsf-final/output-growing_fault
python3 -B "$B/check_history.py" build-growing-krylov/lifecycle/principal/output
python3 -B "$B/check_state_free.py" "$A" \
  build-fault-parcel/plugins/growing/libgrowing_fault_checks.release.so "$T/dashpot"
```

## Growing physical stress in visualization

With ordinary VTU visualization at 10 ms, the three tension-positive physical deviatoric stresses are the compositions `stress_xx`, `stress_yy`, and `stress_xy`, in Pa. The mature formulation additionally provides the diagnostic aliases `fault_tau_*`. The growing VTU arrays have the composition names. At the common face (1,0.5) m, the left and right values of shear are 45.1572304 and 32.9348869 Pa. The discontinuous traces remain distinct. Each of the 54 VTU values equals the Float32 rounding of the accepted support coefficient on its own cell. Maximum rounding differences for xx, yy, xy are 6.96e−6, 8.32e−7 and 3.47e−6 Pa. Evaluating the original double-precision patches at the native points gives maximum differences of 7.11e−14, 7.11e−15 and 3.55e−14 Pa from the published native tensors.

With the same Release paths as above and the Python VTK XML reader installed, run:

```sh
python3 -B "$P/run.py" "$A" "$V" "$T/physical-visualization" --steps 1 --visualization
```
