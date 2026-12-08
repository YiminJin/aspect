# Midpoint source review on the committed Increment 2 solver

The review inspected `40c16a0bc`. The executable used for like-backend comparisons is the committed Increment 2 build, SHA-256 `9de51933f846df27308c842af52cb0e1814a24cc7579f7631a1af98a46f0a163`, from production commit `cefef9c64` and working record `00bfcfc79`. Its matching observer has SHA-256 `d382ca8ec11c7cc5410654e74a607b0d9f92fa42c060dc12e57522b53d634761`. Candidate runs use distinct directories, a release executable and plugins built against the revised headers, GCC 12.4, deal.II 9.6.2, Trilinos 14.2 and Open MPI 5.0.6. Each rank uses one numerical thread. The final candidate executable SHA-256 is `4701c927997f71a7d53d163c6ca1e381234e0b8cec0a8868ef4952107d8f78fb`, the growing test plugin is `62d0b9ebbcd4cd54bb5300471281daad006b32b96f075ffc9c210de86ac436cd` and the wall observer is `2b492866d5dfc2e7d317a0809c94fbd8c9ba3131543a74f8a6437abf6aa1c3c0`.

## Equations, ownership and supported loads

The ordinary Newton Stokes scheme enters `GrowingFault::advance_midpoint`. The driver rebuilds each attempted stage from the same accepted parent and can stage the endpoint only through `PhaseFieldFault::stage_strip_endpoint`. The material publishes native tensors, accumulated slip and resistance history after the ASPECT acceptance decision. Trial quadrature, phase bounds and prospective planes belong to one midpoint attempt. A native quadrature cache is rebuilt for each attempt so mesh, mapping, FE layout and strip quadrature changes cannot carry over stale shapes. The supported growing operator is a stationary 2-D mesh with Q2 velocity, Q1 pressure, DG Bernstein phase, AT1 fracture energy, zero gravity and fully prescribed wall velocity.

The simulator applies a wall at $t_n+h$, then interior prescriptions, then the explicit-time extension signal, where $h=\Delta t/2$. Both the spatial indicator and the value of the interior velocity use the stage time. The compact fields are $hv$ in metres, $p/G$ dimensionless, and midpoint phase $b$. The reported velocity and pressure are stage values. The endpoint phase is $2b-d_n$ and its native tensors are twice the midpoint tensors minus their transported parents. A missing physical pressure datum gives a zero gauge on an independent pressure DoF.

With homogeneous geometric interpolation $P$, the mapped test and trial shapes are $NP$. Thus the physical residual, tangent and strip borders are $P^Tr$, $P^TAP$, $P^TB$ and $CP$. deal.II reconstructs dependent vector entries from the same closed constraints. The matrix is assembled on native material quadrature with a strip reduction across ranks. The standard ASPECT Stokes assembler lacks the phase and strip border rows. Ordinary endpoint interpolation, geometry and MPI partitioners remain with ASPECT and deal.II.

For the bordered linear equation $[A\ B; C\ I]$, the condensed operator is $J=A-BC$. At the delivered correction $d$, both backends check the free rows of $r+Jd$. For prescribed lift $l$, the norm scale is the largest of $\|r_F\|$, $\|(Jl)_F\|$ and $\|(r+Jl)_F\|$. The tolerance is $8\times10^{-13}$, absolute for zero scale. Direct refinement uses the original factorization and zero increments on the prescribed rows. Reactions retain the unmasked physical equation. The separate bordered diagnostic scales strip-force errors by $G$. Finite mechanical and projected-phase norms on the selected final plane map govern nonlinear acceptance. The projected phase row is $b_i-\mathrm{clamp}(b_i-r_i/m_i,d_{n,i},(1+d_{n,i})/2)$, with positive Bernstein mass $m_i$ and tolerance $10^{-7}$.

## Source entry points

```text
source/simulator/solver_schemes.cc
source/simulator/solver/midpoint_fault.cc
include/aspect/simulator/solver/midpoint_system.h
source/simulator/solver/midpoint_system.cc
source/simulator/solver/midpoint_direct.cc
source/simulator/solver/midpoint_krylov.cc
source/simulator/core.cc
include/aspect/simulator_signals.h
include/aspect/material_model/rheology/fault_resistance.h
source/material_model/phase_field_fault.cc
```

The release analogue for wall and interior interpolation is `Simulator::compute_current_constraints`. An ordinary wall model continues to implement `boundary_velocity`. A stage-capable wall implements `boundary_velocity_at_time`; a stage-capable interior model also reevaluates row selection. The optional signal receives time in seconds in the same final prescription position at an endpoint or a stage. An existing endpoint-only hook remains valid for an ordinary simulation. A stage request diagnoses that hook and names the replacement. Every active prescribed-solution plugin must implement the explicit-time interface for a stage request, including a plugin that would affect only a scalar field. The code does not infer stage independence from an endpoint value. Matrix-free constraint builders dispatch the new signal alongside their existing signal.

The fixed-row interface supplies bounds, lifts and reactions to both backends. The local resistance contract receives duration, compression and the applicable full-step slip budget. The growing registered rate-and-state implementation owns its numerical method and counters. Legacy five-argument strip implementations continue through their virtual overrides. The mature stress integrator and mature age choice remain their own scientific increment.

## Constraint clocks, stage units and ordinary Stokes

The committed Increment 2 executable accepts a state that violates a built-in interior velocity ramp in the first 5 ms interval. At $(0.75,0.5)$ m, cell `6_0:`, Q2 velocity-x local shape 3, prescribe $v_x=(t/0.005)/4096$ m/s. The midpoint value is $+0.0001220703125$ m/s. The displacement row requires $+3.0517578125\times10^{-7}$ m. The baseline exports $+0.000244140625$ m/s, giving $+6.103515625\times10^{-7}$ m. With the indicator switching from $x=0.75$ to $x=1.25$ m at 3.75 ms, the baseline prescribes the latter row, cell `18_0:`, shape 3, and returns $+0.0019953816376081642$ m/s at the intended former row. The revised simulator returns $+0.0001220703125$ m/s at $x=0.75$ m for both inputs and leaves $x=1.25$ m free at $-0.0018823465180966602$ m/s. Both runs start from the public growing-seed input with the benchmark linear resistance law. The saved `input.prm` files and FE exports reproduce these rows directly.

The stage regression measures the wall manager before and after alternating explicit-time evaluations. On the left wall at depth 0.75 m, the first midpoint x velocity is $0.0010044921875$ m/s, the sum of a depth function and an external velocity model. The x mask suppresses both y contributions. A hook overrides the independent top-center tangential velocity with $0.0001$ m/s, or $2.5\times10^{-7}$ m of half-step displacement. The interior actuator and its indicator both use the midpoint. A physical datum of 102.5 Pa gives $p/G=0.0001025$ at $G=10^6$ Pa. The ordinary endpoint carries 105 Pa and the other actuator row. The test verifies the prescribed stage lift within $2\times10^{-17}$ m and the published velocity and pressure within $10^{-13}$ m/s and $10^{-10}$ Pa, respectively. A quarter-shell ordinary Stokes case checks radial and azimuthal velocity conversion into Cartesian components for explicit times of 2, 0.25 and 2 years, alternating with ordinary endpoint calls. The stock pressure-constraint test sets row 162 to 100 Pa and reproduces the baseline statistics byte for byte.

At accepted time 5 ms the repeat fixture attempts an endpoint at 15 ms (midpoint 10 ms, datum 110 Pa), followed by two attempts ending at 10 ms (midpoint 7.5 ms, datum 107.5 Pa). Both shorter attempts use the same 5 ms parent. Saved native history and FE fields match the clean 5 and 10 ms endpoints under the $10^{-12}$ absolute plus relative continuation check. Seconds/year inputs satisfy the separate physical frame tolerances. On an earlier variant with decimal ramp coefficients, the tighter identity comparison first differed on cell `0_0:`, stress component 4, local coefficient 2 at 5 ms, by $1.69\times10^{-12}$ Pa against $1.47\times10^{-12}$ Pa. The final conversion fixture uses binary ramp amplitudes. A legacy endpoint-only datum hook produces the explicit-time diagnostic.

## Hanging interface and signed master lifts

The 2 m × 1 m Cartesian specimen refines from 32 to 77 cells over two levels. Its 3,941 FE degrees of freedom include 714 velocity and 98 pressure coefficients. Two ranks share four coarse/fine faces. The physical coarse-face shape polynomials give 32 genuine Q2 quarter-point rows, 16 coincident Q2 fine vertices, eight Q1 midpoint rows and 17 slave/master pairs with different owners. Each Q1 midpoint has weights $(1/2,1/2)$. The test evaluates the uncondensed strain, divergence and pressure test loads at each native point on cells containing a hanging coefficient, scatters them with these independent polynomials, and checks the cached transpose action on each master. Independently, a residual difference checks the physical strip-force increment and the unmasked reaction on the master rows.

For the first cross-rank Q2 quarter-point row, both backends give the same signed displacement. Row 334 is $-4.4878601699\times10^{-6}$ m. Its coarse terms are recorded in global row order.

| Master row | Interpolation weight | Prescribed increment (m) |
| ---: | ---: | ---: |
| 326 | $+3/8$ | $+9.99671416432\times10^{-6}$ |
| 338 | $-1/8$ | $+8.29822619818\times10^{-6}$ |
| 386 | $+3/4$ | $-9.59913294233\times10^{-6}$ |

The maximum reconstruction defect is $1.6941\times10^{-21}$ against $10^{-16}$, across the compact displacement and scaled-pressure coefficients. The native transpose defect is zero against $10^{-11}$; gradients are in inverse metres and pressure test values are dimensionless. The largest absolute strip-border contribution on a displacement master is $4.08449\times10^{-7}$ m. The centered difference of strip resistance agrees with the strip force action to $1.597\times10^{-11}$ relative, and the master reactions agree to $3.315\times10^{-13}$ (direct) and $3.314\times10^{-13}$ (Krylov), against $2\times10^{-5}$. A separate hook writing a nonzero inhomogeneity on dependent geometric row 763 is rejected collectively before stage 1 publication. Earlier fixture variants first omitted the adaptive strip-width setting and then selected a uniform mesh through a depth-based refinement function. Neither passed the topology gate.

Run from the worktree root with matching executables and plugins. Each replay destination must be fresh.

```sh
D=build-midpoint-source-review
R=refactoring/phase-field-fault/results/midpoint-source-review
python3 -B "$R/interior_clock.py" \
  build-combined-newton/final-release/aspect-release \
  build-combined-newton/final-release/plugin/libgrowing_fault_checks.release.so \
  build-6b/release/benchmarks/growing_fault/timestep/libmidpoint_fields.release.so \
  "$D/interior-baseline-replay" --expect-old-endpoint
python3 -B "$R/interior_clock.py" \
  "$D/release/aspect-release" "$D/plugin/libgrowing_fault_checks.release.so" \
  "$D/plugin/timestep/libmidpoint_fields.release.so" "$D/interior-candidate-replay"
python3 -B benchmarks/growing_fault/check_stage_constraints.py \
  "$D/release/aspect-release" "$D/plugin/libgrowing_fault_checks.release.so" \
  "$D/stage-replay" --group stage
python3 -B benchmarks/growing_fault/check_stage_constraints.py \
  "$D/release/aspect-release" "$D/plugin/libgrowing_fault_checks.release.so" \
  "$D/hanging-replay" --group hanging --mpiexec "$PWD/$D/mpi-failure-local"
```

The recorded stage and hanging runs use executable SHA-256 `4701c927997f71a7d53d163c6ca1e381234e0b8cec0a8868ef4952107d8f78fb` and benchmark plugin `62d0b9ebbcd4cd54bb5300471281daad006b32b96f075ffc9c210de86ac436cd`. The final outputs and both sets of interior-clock reproduction inputs are in the following local directories.

```text
build-midpoint-source-review/final-stage
build-midpoint-source-review/final-hanging
build-midpoint-source-review/interior-clock-baseline
build-midpoint-source-review/interior-clock-candidate
```

## Collective rejection and recovery

Two MPI ranks, pinned to cores 8 and 10 with one numerical thread each, attempted the ordinary 5 ms growing-seed interval with ASPECT's `cut timestep size` strategy. The test postprocessor supplied the failed trial once, after preparation of the transported parent. Each reduced run used four nonlinear direction solves and six backtracks. Every reported FE coefficient, native stress and shear inventory, strip value and work-ledger entry matched a fresh 2.5 ms run with the same backend within $10^{-12}$ absolute plus $10^{-12}$ relative.

| First attempt | Backend | Collective result | First publication |
| --- | --- | --- | --- |
| Trial phase outside $[0,1]$ on rank 1, cell `16_0:` | Direct and distributed Krylov | Both ranks received numerical nonconvergence and ASPECT cut the timestep once | 2.5 ms |
| Immutable accepted phase $-1$ at the first point of the same cell | Direct and distributed Krylov | Both ranks received the original material-history error and its owner and cell. ASPECT aborted without a cut | None |
| Underresolved free correction on physical row 351 | Direct | Both ranks received numerical nonconvergence after one factorization and three defect corrections | 2.5 ms |
| Ordinary input prescribing nonzero gravity | Direct | ASPECT reported the unsupported load on both ranks and aborted without a cut | None |

The manufactured free equations are $x+y=-0.13$ and $x+(1+2^{-30})y=0.29$. The exact components are approximately $-4.51\times10^8$ and $4.51\times10^8$. Double precision gives both the same spacing, $5.96046\times10^{-8}$. The sum misses the first right-hand side by at least $4.76837\times10^{-9}$, giving an independent lower bound of $1.50041\times10^{-8}$ on the normalized free residual. The computed first free residual $r_{351}+(Jd)_{351}$ was $4.77303\times10^{-9}$ against the absolute norm budget $2.54244\times10^{-13}$. With an independent prescribed row of $10^6$, the original bordered computation reported zero and the final condensed error was $2.12397\times10^{-8}$. The gate rejected the correction before field publication.

Run from the worktree root with a matching ASPECT release executable and growing-fault benchmark plugin, Python with NumPy and a two-rank MPI launcher. The destination must be fresh. The run recorded above used the local Open MPI wrapper to pin the ranks. A normal Open MPI installation can use `--mpiexec mpirun`.

```sh
python3 benchmarks/growing_fault/check_midpoint_failures.py \
  build-midpoint-source-review/release/aspect-release \
  build-midpoint-source-review/plugin/libgrowing_fault_checks.release.so \
  build-midpoint-source-review/failures \
  --mpiexec "$PWD/build-midpoint-source-review/mpi-failure-local"
```

## Fixed rows, nonlinear limit and accepted fields

Both tangents and all 24 supplied fixed-row systems passed the independent bordered oracle on one and two MPI ranks with both backends. Each manufactured combined solve released three phase rows together. At the ordinary one-correction limit, a 5 ms case passed with mechanical residual $1.68613\times10^{-12}$ and zero projected-phase residual. The case needing a second correction had mechanical residual $9.62799\times10^{-9}$ against $10^{-9}$ and published no endpoint. Giving it two corrections produced $6.34084\times10^{-16}$ at 5 ms. Two cuts produced a 1.25 ms endpoint matching a fresh one-correction run. Reselecting planes 7 and 8 raised the terminal mechanical residual from $3.16862\times10^{-11}$ to $1.60154\times10^{-10}$ and correctly failed the tighter $10^{-10}$ test.

Like-backend comparisons start with the same inputs and compare all accepted clocks, native points, sections, FE coefficients and work. Times below are elapsed wall seconds from the first positive timestep header through the last accepted output, including refinement where requested. Each timing is one two-rank sample. Some revised runs overlapped other verification processes on the same workstation; these interval times do not isolate the constitutive cost. The count includes continuity restoration and all Newton directions. No run rejected a timestep.

| Input and physical interval | Backend | Identical CSV files | Full solves, both builds | Increment 2 / revised (s) | Physical budgets |
|---|---|---:|---:|---:|---|
| Seed, 15 ms | Direct | 26/26 | 20 | 1.63 / 1.30 | Pass |
| Seed, 15 ms | Distributed | 26/26 | 19 | 0.84 / 0.82 | Pass |
| Loaded remesh, 15 ms | Direct | 30/30 | 17 | 2.79 / 2.90 | Pass |
| Loaded remesh, 15 ms | Distributed | 30/30 | 16 | 1.97 / 1.99 | Pass |
| Granite startup, 7.5 µs | Direct | 5/12 | 4 | 12.65 / 15.01 | DG xx and yy differences |
| Granite startup, 7.5 µs | Distributed | 12/12 | 4 | 5.25 / 5.00 | Pass |

On the 13,800-row granite system the direct positive phase direction at iteration zero had a bordered relative residual of $3.76467\times10^{-17}$. The saved Increment 2 condensed diagnostic was $3.99906\times10^{-11}$. Before refinement the first free component individually exceeding the revised norm budget was **stage row 459**, with $r+(A-BC)d=-2.73563\times10^{-20}$ and budget $2.70663\times10^{-20}$. One back substitution using the existing factorization reduced the delivered relative defect to $4.5702\times10^{-16}$. A finite projected phase and mechanical residual led to acceptance after two nonlinear corrections.

The first failing like-backend field comparison is **cell `0_1:0`, DG xx stress, coefficient 1**. At 7.5 µs the saved value was 0.0010309999391129008 Pa and the revised value 0.0010310045532311829 Pa. The difference is $4.61412\times10^{-9}$ Pa against an allowance of $1.041\times10^{-10}$ Pa. This intact cell has zero initial normal stress and zero slip strain. With the stage velocity from each run the discrete normal stress satisfies $\tau_{xx}^{n+1}=4GhB[\partial_x v_x-(\partial_x v_x+\partial_y v_y)/3]$. An independent differentiation of the Q2 velocity at that coefficient reproduces the saved stress within $1.41\times10^{-13}$ Pa and the revised stress within $8.15\times10^{-14}$ Pa. This localizes the difference to the coupled velocity correction. The like-backend stress comparison remains outside its original budget. Both granite runs satisfy their returned-state tests. Native stresses, signed rates and ledger terms pass the physical comparison; the direct prescribed-work difference is $2.22\times10^{-16}$ J/m.

The isolated local constitutive test evaluated the same 4,096 admissible point states with the original eager derivatives and the revised physical return. All 17 physical scalars per point matched byte for byte. Eight alternating pairs of 2,097,152 evaluations on core 12 gave median costs of 43.12 and 26.98 ns/point, a 37.4% reduction for this local operation. Whole-interval timings above also include factorization, residual checks, reductions and output.

```sh
work=build-midpoint-source-review
base=build-combined-newton-final/runs/candidate
exe="$PWD/$work/release/aspect-release"
plugin="$PWD/$work/plugin/libgrowing_fault_checks.release.so"
mpi="$PWD/build-combined-newton-final/mpi-local"
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR="$PWD" OMPI_MCA_accelerator=null
python3 -B benchmarks/growing_fault/check_midpoint_solvers.py run "$exe" "$work/replay-granite" \
  --case granite --solver direct --steps 1 --ranks 2 --mpiexec "$mpi"
python3 -B benchmarks/growing_fault/check_midpoint_solvers.py compare \
  "$base/granite-direct/output" "$work/replay-granite/output"
python3 -B refactoring/phase-field-fault/results/midpoint-source-review/granite_row.py \
  "$base/granite-direct/output" "$work/replay-granite/output"
python3 -B benchmarks/growing_fault/check_midpoint_correction.py "$exe" "$plugin" "$work/replay-correction" --ranks 1 2 --mpiexec "$mpi"
python3 -B benchmarks/growing_fault/check_midpoint_iteration_limit.py "$exe" "$work/replay-limit"
python3 -B refactoring/phase-field-fault/results/midpoint-source-review/point-return/run.py "$work/release" --cpu 12
```

## Wall reaction work with transported stress

For each accepted interval, the wall check integrates $\Delta t\sum_q w_q(\tau_{1/2,q}-p_{1/2,q}I):\nabla v_D$ in J/m over the native mapped quadrature. It builds the Q2 velocity lift from the prescribed midpoint values on the wall, with interior coefficients set to zero, and interpolates Q1 pressure. To recover the midpoint stress it averages the incoming SSPRK3 parcel stress with the published DG endpoint stress. On this fixed-mesh fixture, the Q2 projection retains the stress moments against the velocity test gradients. The test-only post-advection observer records the transported parent before mechanics, keyed by cell and quadrature point. It records the attempted time and duration so a repeated timestep can be checked against its actual accepted interval.

At the clean 10 ms endpoint the prescribed-wall work was 0.004541496759019642 J/m on both the Increment 2 executable and the revised executable. Using the previous accepted stress gave a work error of $1.7037606630\times10^{-8}$ J/m on both. The first changed parent sample in sorted order was cell `0_0:`, quadrature point 0, where $\tau_{xx}$ changed from $-11.93345839328131$ to $-11.93347129897055$ Pa under transport. Both clean runs gave a work error of $2.6021\times10^{-18}$ J/m with the transported parent. After two solved repeats, the corresponding error was zero on the revised executable. The wall displacement differed from the analytic lift by at most $8.68\times10^{-21}$ m across full, half, ramp, year-unit, clean and repeated runs. The incomplete component mask and unsupported clock plugin also produced the expected diagnostics. The retained acceptance bounds are $10^{-12}$ J/m and $10^{-17}$ m.

The following commands build the test observer and run the one-rank comparisons at one numerical thread. Use a fresh destination. The Increment 2 repeat used the same clean input with its matching growing-fault plugin and the wall observer compiled against the archived Increment 2 headers.

```sh
cmake --build build-midpoint-source-review/plugin/timestep -j1
python3 benchmarks/growing_fault/check_wall_clock.py \
  build-midpoint-source-review/release/aspect-release \
  build-midpoint-source-review/plugin/libgrowing_fault_checks.release.so \
  build-midpoint-source-review/wall-transported
```

## Release build and external law substitution

The checkout uses the local MPI-enabled deal.II release and the same explicit MPI link library as the baseline build. Configure a fresh directory for each replay. The benchmark modules use the generated ASPECT package in that directory.

```sh
export PATH="/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH"
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
work=build-midpoint-source-review
cmake -S . -B "$work/release" -DCMAKE_BUILD_TYPE=Release \
  -DDEAL_II_DIR=/opt/dealii/9.6-local -DASPECT_PRECOMPILE_HEADERS=ON -DASPECT_UNITY_BUILD=ON \
  -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$work/release" --target aspect.exe.release -j3
for module in growing_fault growing_fault/timestep growing_fault/parameter_compatibility; do
  case "$module" in
    growing_fault) destination="$work/plugin" ;;
    growing_fault/timestep) destination="$work/plugin/timestep" ;;
    *) destination="$work/weighted-law" ;;
  esac
  cmake -S "benchmarks/$module" -B "$destination" -DAspect_DIR="$PWD/$work/release" \
    -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
  cmake --build "$destination" -j1
done
```

The mature BP3 crop advanced three accepted 1,600 s intervals. All four fault profiles, the mesh export and the startup cuts were byte-identical to the saved Increment 2 control.

The full unit suite passed 3,434 assertions in 81 cases. The supplied-row oracle's worst absolute correction, free residual and reaction differences were $4.703\times10^{-13}$, $2.176\times10^{-15}$ and $2.135\times10^{-14}$ across both backends and MPI layouts. Prescribed-value error was zero. The largest physical directional-derivative relative difference was $6.612\times10^{-11}$.

The 11 ordinary resistance-law policy cases passed. All nine sections of the independent weighted dashpot advanced without an age variable; its maximum $|f-1000V|$ was $1.78\times10^{-15}$ Pa. The external law rejected an unsupported lagged-state algorithm at setup. Four RSF configurations lacking a monotonicity certificate rejected at strip zero. The budgeted registered law and an external override of the historical five-argument virtual solve are also exercised by the unit suite.
