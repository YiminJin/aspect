# Two half-interval transports around fault mechanics

Base `f5de7fe0457d320ceb1df44fd374a2fb5cd59743`, candidate `e550dbace826351e9160e28a1b6d8fca2780f4a1`, local branch `experiment/nodal-cohesive-friction`. The preserved baseline release executable and pilot plugin have SHA-256 digests `1f7a4f1e80ebc9e33523a8cae2cc42996f4fe4abf53a3fedb2d63c3f34f57b88` and `f56cf61df1d1b6227cc0c957294244ae5dc0332c8f44e3c48f6fec21ca8dc623`. Its moving run is recorded in the [original pilot report](../nodal-friction/README.md).

Mature Picard and boundary-spanning Newton pass their physical load and accepted stress checks on one and two ranks. Ordinary growing strips pass the aligned timing, work and incoming parcel tests on both ranks. A separate growth-enabled control finds an endpoint ordering failure after the midpoint obstacle passes. The moving inclined pilot still exceeds the physical release budgets. Stage B remains open.

## History ownership and clocks

The Simulator calls `PhaseFieldFault::prepare_stress_history_for_attempt` during the composition sweep and `stage_transported_endpoint` after a converged solve, before its repeat decision. The material reads the immutable accepted parent. Both transports use the accepted physical rock velocity, including a reference velocity when the stored field is a perturbation. The existing upwind DGQ2/SSPRK3 operator evaluates prescribed inflow at each leg’s own stage times. Ordinary ASPECT compositions keep their full-duration sweep. For a moving mature interior the material retains the ordinary endpoint phase, supplies a distinct half-step phase to Stokes and uses the endpoint phase with the accepted endpoint geometry. Stationary prescribed vertices stay at their specified positions. Step zero performs neither physical transport.

With constant velocity, the incoming history at a midpoint receiver x comes from x−uh. Pressure, weights, resistance and geometry are sampled at the midpoint. The local update spans 2h. At endpoint y the source of the outgoing transport is the full-duration recovered state at y−uh. For mature mechanics let T be the arriving stress rotated by the accepted bulk-minus-slip spin through h. The spatial stage is B T + 2 B h G D, with B = 1/(1+hG/η), and D includes distributed slip. The recovered tensor is twice the stage less T, still in the midpoint frame. Apply the remaining h of spin before transporting it. In pure rotation the two frame changes compose to one full rotation. Mature frictional age and slip advance on the same IDs once at acceptance.

For growing mechanics the first leg carries damage, stress, strain per mobile fraction A/F (F=C/(1+C)), its unresolved native remainder, and positive/negative shear inventories. The midpoint Bernstein lower bound uses this incoming damage. Roundoff-safe zero strain at intact rock and the admissible shear-space projection apply at each receiver. The second leg uses recovered phase, native history and projected DG stress as its sources. Stage friction work, change in stored energy on each transport, and pre-transfer DG projection are observable separately. For the coarse loaded pilot these are respectively +0.348973712, −0.002615780, −0.023206205 and −0.000933608 J/m (incoming and outgoing flux entries include spatial discretization). Zero phase work is independent of these transport changes. The repeat path discards the provisional fields. Only the acceptance signal installs them and advances the friction law.

## Ordinary solver checks

| Route and observable | Independent reference | 1 rank | 2 ranks |
|---|---:|---:|---:|
| Mature Picard momentum action (Pa m²) | −0.303006743225801 | −0.303006743225802 | −0.303006743225801 |
| Mature Newton momentum action (Pa m²) | −0.303006743225801 | −0.303006743225801 | −0.303006743225801 |
| Mature Picard, max DG coefficient error (Pa) | <2e−10 | 6.11e−15 | 5.92e−15 |
| Mature Newton, max DG coefficient error (Pa) | <2e−10 | 3.29e−15 | 2.84e−15 |
| Spin-order patch, midpoint xy (Pa) | 0.052995099646 | 0.052995099646 | 0.052995099646 |
| Free strip y-momentum row 281 (Pa m) | −5.434027777778 | −5.434027777779 | −5.434027777779 |
| Signed strip rate (m/s), step work (J/m) | +0.2, 0.8 | +0.2, 0.8 | +0.2, 0.8 |
| Returned engineering strain | 0.025987654321 | 0.025987654321 | 0.025987654321 |

**Mature load and endpoint.** For dt=0.0125 s, u=8 m/s, the midpoint receiver at x=0.75 m samples 0.70 m. Whole-step departure at 0.65 m changes the incoming diagonal by −0.015 Pa. Both diagonal slopes are 0.3 Pa/m. Contracting the actual right-cell RHS with (x,0) gives −0.5 B Txx. Including the old full rotation as well gives −0.295452176838 Pa m², resolvably outside the 2e−11 Pa m² load tolerance. For the endpoint, the test solves the scalar fault balance independently, recovers each stress component and applies the second half-spin. The outgoing boundary still supplies the specified reservoir. A strong-form Legendre DG calculation integrates that reservoir and all 54 published nodal coefficients independently. In the spatially varying spin patch rotation before arrival predicts 0.052807911198 Pa. Both ranks distinguish that value from the measured one.

**Interior mature Picard.** The accepted 6 m/s velocity moves the three IDs from (−1,0,+1) m by +0.03 m at the stage and +0.06 m at the endpoint. At the fixed probe (0.1,0.125) m, independent phase values 0.188250, 0.188025 and 0.187800 agree to 1e−12. The normal integrals on the moving stations retain 0.20107281062, 0.21443446575 and 0.22836404727 m. Both rank layouts pass the ID, location, phase and weight checks.

**Ordinary aligned strips.** Eight horizontal sections cover 2 m. The manufactured old diagonals are 1000xy Pa with x,y in metres, the shear is 3500 Pa and the frozen phase is 0.1. At the prescribed rigid trial the y-bubble momentum action is −1000(x_center−6h)·4|K|/9 Pa m. The bubble at (0.8125,0.3125) m would receive −5.22569444444 Pa m with whole-step departure. Maximum error over all cell bubbles is 1.56e−12 Pa m, budget 1e−9. The recovered interior shear is 1500 Pa. Incoming rock on the second leg supplies 3500 Pa and the specified strain. Independent upwind Legendre evolution tests both the inlet front and the interior. All signed rates and the native strains pass. Maximum published diagonal error is 3.65e−8 Pa (1e−7 budget).

**Frozen and growing parcels.** In the independent smooth flux test, C=1e−6+(x−1.5)², a=0.01 C, and traction G a/C=10000 Pa. Net storage gain equals the integrated incoming minus outgoing flux of 50 C J/m². The two layouts give the same profile errors to the shown precision.

| Receiver | max damage error | max engineering strain error | max traction error (Pa) | stored gain / exact flux (J/m) |
|---|---:|---:|---:|---:|
| Midpoint, displacement 0.03 m | 1.309e−4 | 1.954e−4 | 3.64e−12 | 3.02203808 / 3.02205000 |
| Endpoint, displacement 0.06 m | 8.081e−5 | 1.200e−4 | 1.37e−10 | 6.08638055 / 6.08640000 |

The native marker is exact within 1e−10 away from the inlet. Its largest endpoint error is 0.00018363 m in the inlet transition after two interpolations. Fracture and slip production vanish in the frozen control. The 16-cell flux measurements use distributed Krylov. The direct solver's auxiliary continuity correction on this fine layout fails its prescribed-row criterion, a limitation also recorded in the earlier parcel study. The 8-cell serial direct control completes with midpoint/endpoint damage errors 0.00020068/0.00026358 and traction errors 5.46e−12/1.36e−9 Pa.

On the translating vertical band the midpoint coefficient change relative to the incoming bound ranges from 0 to 0 for frozen growth and 0 to 0.01279852 for active growth. The full-duration recovery at the midpoint receivers reaches +0.02559704. After the outgoing transport, the maximum growth-enabled minus frozen change is +0.02423041 and the minimum is **−0.00291135**. All 8,576 initial FE records, including the advecting velocity, are identical. The two midpoint fields are ordered and both obey their individual scalar bounds. Transporting them separately with the bounded high-order DG operator loses their pointwise ordering. In the checker’s cell/local sort order the first failure on both ranks is cell `100_0:`, coefficient 0, growing 0.171120429570 and frozen 0.171120443341. The worst coefficient is local 5 of cell `122_0:`, 0.002255677612 versus 0.005167032068. The endpoint comparison remains a failing check. The ordinary seed's eight pressure stations also stay at x=1 m under transverse translation (material location 1.06 m), the existing reason for the separate aligned timing patch. A correction to the transfer of nonnegative damage production must preserve both ordered parcel damage and conservative boundary flux; the midpoint KKT check alone cannot verify it.

## Moving 45° pilot

The 10 ms test and physical budgets are unchanged. Node 0 moves 0.613 → 0.643 → 0.673 m. Its neighboring nodes retain their material IDs. Quadrature for stage moments and work uses midpoint coordinates and volume. Recovered stress at stage coordinates and the published stress at endpoint coordinates each have their own analytic reference. The stage and endpoint fields occupy the same fixed mesh, with different parcels at a given quadrature point.

| Quantity | Reference or maximum error | 32×16, 1 rank | 32×16, 2 ranks | 64×32, 2 ranks |
|---|---:|---:|---:|---:|
| Midpoint centroid (m) | 0.9675 ± 0.001 | 0.96595523 | 0.96595523 | 0.96725868 |
| Endpoint centroid (m) | 0.9975 | 0.99749809 | 0.99749809 | 0.99721907 |
| Free x-bubble (Pa m) | 0 ± 0.01 | +11.005370 | +11.005370 | +2.287676 |
| Max nodal rate error (m/s) | 1e−5 | 0.00373139 | 0.00373139 | 0.00162353 |
| Max recovered stress error (Pa) | 1 | 3595.35 | 3595.35 | 1269.38 |
| Max published stress error (Pa) | 1 | 3273.77 | 3273.77 | 1145.23 |
| Friction work (J/m) | 0.384578237 ± 1e−5 | 0.348973712 | 0.348973712 | 0.368397909 |

| Material node | Reference rate (m/s) | 32×16, either rank layout | 64×32 |
|---|---:|---:|---:|
| 0 | −0.04528471 | −0.04359288 | −0.04445845 |
| 1 | +0.09059270 | +0.08739137 | +0.08896916 |
| 2 | −0.02903339 | −0.02606489 | −0.02767224 |
| 3 | −0.02627290 | −0.02254151 | −0.02526082 |

The first audited mechanics discrepancy is the reference rigid-trial row **1016** in cell `114_0:`, lower left (0.75,0.3125) m. On refinement the knot selects row **3856**, cell `457_0:`, lower left (0.78125,0.3125) m. On the coarse mesh the baseline gave −4.80337 Pa m. Reintegrating exact midpoint histories on the candidate’s identical quadrature gives +1.50e−5 Pa m coarse and −1.36e−5 Pa m fine. The independent dense rate calculation with those histories misses the reference by 5.85e−8 and 1.94e−7 m/s respectively. The discrepancy is already present before Newton, the local update and output projection.

![Signed nodal rates and depth-integrated damage at midpoint versus the analytic translations](comparison.png)

At left the reference and computed signed rates are plotted against material arclength. At right each point integrates the midpoint damage over depth at its Eulerian x coordinate. Both panels use the original 10 ms step. The figure is generated from the complete pilot replay.

**Transport-only controls.** At the coarse positive tent, probe (0.8362931504,0.3728896723) m, exact midpoint damage is 0.03481114, unrestricted upwind DG gives 0.03299694 and the bounded production value is 0.02664409. The reference and transported resolved stresses are 19905.6925 and 18998.5949 Pa. Exact and transported engineering strains are −0.01581991 and −0.01404204. The carried native remainder contributes +6.16e−6 to strain there. Over the mesh, the unrestricted DG phase error is 0.0024872, limiting changes phase by up to 0.0126781, conjugate limiting changes strain by up to 0.0038133 and the native remainder contributes up to 1.86e−5. Signed DG stress error already reaches 1243.61 Pa. An independent modal transfer reproduces the production signed field to 3.73e−11 Pa. Thus the first leg disperses the narrow tents and the phase limiter further changes their amplitudes.

For the outgoing-only experiment the source is independently prescribed from the exact full-duration recovery at its proper midpoint location. On the original mesh the translated tent kinks cross cell interiors; source representation alone costs up to 2077.90 Pa on 32×16, and the outgoing stress error is 2838.97 Pa. Translating the mesh origin by 0.03 m exactly represents the same recovered source (stress input error <9e−11 Pa). One outgoing leg then gives 1243.61 Pa maximum stress error and 0.00515119 strain error. In the actual coarse coupled run, L² projection of the recovered stress changes it locally by up to 762.49 Pa in the interior band; the independently transported projection and the published DG tensor agree within 1.1e−8 Pa there. The corresponding fine figures are 321.03 Pa and 4.8e−11 Pa. These errors have different physical locations and cannot be added as signed corrections.

Halving only dt to 5 ms changes h, B and the manufactured initial stress and cohesive strain consistently. The 32-cell incoming damage/stress/strain errors become 0.010640 / 1104.52 Pa / 0.004804. At 64 cells and 5 ms they are 0.004742 / 311.46 Pa / 0.002081. At the original 10 ms halving cell size improves all coupled error budgets, but the incoming maximum pointwise stress error changes from 1243.61 to 1351.30 Pa at a sharper sampled peak. The reference remains the original moving tent problem. The first spatial correction to investigate is conservative, bound-preserving transport of the damaged band and its conjugate history at the tent kinks. Validate the isolated incoming and outgoing legs before increasing constitutive complexity.

## Acceptance, cost and reproduction

The unit suite passed **3,525 assertions in 86 cases**. Stage A reproduces the four signed moments and 2 W/m on horizontal and inclined curves and on both fractional translations. The deliberately vertical projection gives 75 and 225 Pa on a pair that must give 150 and 150 Pa. The static loaded case passes on both ranks, including its 1 Pa stress budget. The zero-slip moving case produces maximum nodal speed 9.96e−17 m/s, zero phase work and 4.32e−31 J/m friction work. Its centroid shares the coarse spatial error. The repeated loaded run reproduces the clean fields and IDs with one extra full solve.

The mature changed-duration control discards a solved 25 ms attempt and retries at 12.5 ms. Stress, coordinates, slip, rate and frictional age equal the clean run. Same-rank curved restart and retry reproduce all five IDs and 2,304 native samples exactly; cross-rank resumed stress differs by at most 1.82e−15 Pa in the reported continuation. The positive growing control counts 6 tensor transports for three accepted steps, 10 with two repeats, and 4 after checkpoint continuation over the final two steps. Native history, published fields and strip state match the clean trajectory. Direct full-duration DG checks cover positive, negative and zero velocity, jumps and dilatation. A mixed ordinary composition run reproduces its signed and bounded fields, legacy implicit companion and boundary flux; cross-rank discrepancy 1.39e−16. Nonfinite boundary and stage injections fail collectively at the independently expected times.

| Loaded pilot | MPI ranks | Full corrections / repeats | FGMRES iterations | Wall time for 10 ms (s) | Largest rank RSS (KiB) |
|---|---:|---:|---:|---:|---:|
| 32×16 | 1 | 1 / 0 | 469 | 2.08 | 386732 |
| 32×16 | 2 | 1 / 0 | 490 | 1.26 | 311616 |
| 64×32 | 1 | 1 / 0 | 1400 | 15.4 | 820872 |
| 64×32 | 2 | 1 / 0 | 1400 | 8.72 | 553360 |
| 32×16 repeat | 2 | 2 / 1 | 980 | 3.20 | 302076 |

These times include initialization and observers. The 32×16 two-rank incoming and outgoing tensor legs take 11.5 and 13.2 ms (five SSPRK3 substeps apiece); the linear solve takes 0.290 s and reaches a true relative residual of 1.49e−13. At 64×32 these times are 58.4 ms, 69.1 ms (ten substeps each) and 4.73 s, with residual 9.40e−16. The fixed-row tolerance is 8e−13. Physical row, work and rate errors at 64×32 also agree on one and two ranks. The mature first 12.5 ms step takes two Picard Stokes solves or four Newton corrections on either layout. The incoming/outgoing tensor transport alone takes 0.194/0.182 ms for serial Picard and 0.236/0.193 ms for two ranks. Newton gives 0.202/0.185 and 0.209/0.191 ms. The 16×8 aligned strip needs one prescribed linear solve per layout (278/301 FGMRES iterations on one/two ranks). Its tensor-transport legs take 10.60/7.50 ms on one rank and 3.36/3.55 ms on two. Full-stage solve counts exclude independent trial probes. Timings describe these small fixed cases.

### Commands

Run in the worktree root with Python, NumPy and Matplotlib. The measured Release build uses GCC 12.4, deal.II 9.6.2, Trilinos 14.2, Open MPI 5.0.6, the unity build, one deal.II/BLAS/OpenMP thread per rank, at most four concurrent workers. The actual build directory is shown here. The checkout and the installed deal.II toolchain specify the compatible compiler. Set `mpi` to a launcher that accepts both `-np` and `-n`. The local launcher also supplies this host’s Open MPI settings.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ASPECT_SOURCE_DIR="$PWD"
b="$PWD/build-maxwell-curve/release"
mpi="$PWD/build-history-handoff/mpi-trace"
p=refactoring/phase-field-fault/results/shared-midpoint-transport
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DASPECT_UNITY_BUILD=ON \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DDEAL_II_DIR=/opt/dealii/9.6-local
cmake --build "$b" -j4
bash "$p/reproduce.sh" "$b" "$mpi" /tmp/fault-midpoint-fresh
```

Use a fresh output path. The script builds each matching plugin, runs the unit suite, ordinary solvers, retry, checkpoint and composition controls, then runs the complete pilot and isolated spatial and temporal controls. It returns a failure status for the physical gates after recording the diagnostics. The parameter files, probe tables and logs for each run are in that output tree. The compact data here are [coupled runs](coupled.csv), [serial refined run](fine-serial.csv), [nodes](nodes.csv), [spatial errors by material interval](profiles.csv), [Stage A](operator.csv), [individual transport legs](isolation.csv) and [verification output](verification.txt).

For only the reported knot row, after building the plugins use the following commands. The independent checker needs the full pilot replay for the four-node and spatial budget comparisons.

```sh
d=/tmp/fault-midpoint-fresh
exe="$b/aspect-release"
pilot=benchmarks/growing_fault/nodal_friction
python3 -B "$pilot/run.py" "$exe" "$d/nodal/libnodal_pilot.release.so" "$d/knot" --mode moving --cells 32 --mpi "$mpi"
cat "$d/knot/output/knot-momentum.csv"
python3 -B "$pilot/plot.py" "$d/replay" "$d/comparison.png"

# Extra serial refinement and eight-cell direct parcel controls.
python3 -B "$pilot/run.py" "$exe" "$d/nodal/libnodal_pilot.release.so" "$d/fine-serial" --mode moving --cells 64 --mpi "$mpi"
PYTHONPATH="$pilot" python3 -B -c 'import sys; from pathlib import Path; from check import bulk; print(bulk(Path(sys.argv[1]),"moving",64,4.,6.,None)[0])' "$d/fine-serial"
python3 -B "$p/../cohesive-history-transport/translation.py" "$exe" "$d/growing/libgrowing_fault_checks.release.so" "$d/hist/libloaded_parcel.release.so" "$d/direct8" --cells 8 --input-only
"$exe" "$d/direct8/case.prm"
```

For the material contract, start at `include/aspect/material_model/phase_field_fault.h` and `source/material_model/phase_field_fault.cc`. The closest generic ASPECT path is the per-composition sweep; it owns a complete time interval and cannot supply a reacted midpoint source. The shared DG implementation takes an explicit source, start time and duration. Native strain and inventories are owned by `StripMaterialHistory`. The mature Stokes operator retains its own stress rotation and local response. The trial probes and three manufactured geometries live in test or benchmark plugins. Release qualification, moving nonlinear friction, boundary contact and autonomous growth remain for review.
