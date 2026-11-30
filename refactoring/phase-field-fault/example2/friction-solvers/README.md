# Growing fault friction solvers

In the granite input, choose the numerical method for the signed midpoint rate of each growing strip with

```text
subsection Solver parameters
  set Growing fault friction solver = safeguarded Newton
end
```

The maintained Example 2 input selects safeguarded Newton. With the same four 1.25 ms increments from a 50 ms checkpoint, Newton needed 2,327 local evaluations and lagged state needed 10,653. In alternating order their wall times were 20.47, 18.91, 18.93 and 18.78 s (Newton, lagged, lagged, Newton). Both needed five global corrections per run. Across the longer accelerating window, Newton also used fewer local evaluations (97,057 versus 497,457) and completed the common interval in 878 versus 890 s on the two processor pairs. The global spatial solve accounts for most of the elapsed time. The 1.25 ms ceiling met the near-tip accuracy target during the first 25 ms on the archived spatial solver configuration.

The other supported value is `lagged state`. A lagged refresh solves a fixed-age scalar equation locally, updates that trial age from the same accepted parent and tests the original stage-aged residual. Both algorithms return the derivative of the stage-aged resistance to the global Newton–Krylov mechanics solve. The spatial linear solver has its own setting. The accepted checkpoint contains physical age, slip and tensor history and can be reopened under either algorithm. Per MPI rank the system stores one additional double per strip for its budget (384 bytes for 48 strips) and three work counters. Iterating the local age uses scalar temporaries.

The shared ASPECT parameter declaration in `source/simulator/parameters.cc` adds the two options beside the growing linear solver. The growing material reads the choice when it configures its law. The simulator's ordinary nonlinear dispatch, MPI reductions, spatial Krylov operator and checkpoint schema retain their previous implementations in production.

## Production path and discriminating tests

1. The growing midpoint system queries the active RSF timestep plugin for each strip's slip-resolution budget. Both direction selection and mechanical assembly use this budget. The controller continues to check slip and log-age change before acceptance. See [policy and external-law controls](policy.md).
2. The signed root, its admissible interval and its condensed derivative are in `source/material_model/rheology/rate_and_state_friction.cc`. The [independent roots and directional differences](operator.md) exercise both signs, a cold root, the zero limits and the endpoint of the bracket.
3. In `source/simulator/solver/midpoint_fault.cc`, `assemble_stage` sends reduced free rate and mobility to `solve_strip`. The returned rate/resistance pair and slope feed the force, native material response and tangent. A missing bracket throws a recoverable nonlinear-solver failure on all ranks. The ordinary post-repeat acceptance path updates native history and computes endpoint age from full-step slip.
4. In the fresh two-rank rollback test, the 5 ms trial failed the admissible-rate test on strip 1. Both algorithms accepted 2.5 ms from that parent. On the second step the controller tried 4.775 ms before accepting 0.596875 ms after three cuts. The rejected and clean trajectories matched by coefficient, native point, strip ID and ledger at 2.5 and 3.096875 ms. Restoring the first accepted checkpoint under the other algorithm passed in both directions against the retained trajectory, including the independent age and slip update. The existing compact AMR test resumed its original 92-cell parent, rejected a trial that exposed four underresolved cells, and matched an independent 128-cell uniform calculation at 2.5 and 5 ms. All ten accepted data tables agreed byte for byte. A supplemental pair independently initialized on different meshes passed at 2.5 ms and differed at 5 ms. In one formed cell, positive phase at roundoff on one mesh and exactly zero on the other activated different branches of the existing cohesive transport. One cell accounts for the 1.21791523425 J/m transport-energy difference. See the [AMR replay and initial interpolation limitation](operator.md#remeshing-and-the-compact-seed-input).
5. The mature BP3 control used the existing prescribed-speed crop, Newton scheme, station file and Release benchmark plugin. An independent pre-change installed executable and the new installed executable each ran the overlap and restarted. All 16 stations' accepted rates and ages agreed exactly at all four clocks, including the final 6505.80257093175 s frame. The Newton iteration indices were 0,1 at initialization and step 1, and 0,1,2,3,4 at each of steps 2 and 3.

### Local replay

Use fresh output directories. The Release build and install in the commands below use the existing local CMake configuration. The BP3 reference and SDK plugin are the retained builds indicated in the working record.

```sh
R=refactoring/phase-field-fault/example2/friction-solvers
D=build-growing-friction
A=$D/install/bin/aspect-release
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake --build build-6b/release --target aspect.exe.release -j3
for component in runtime includes Unspecified; do
  cmake --install build-6b/release --prefix "$PWD/$D/install" --component "$component"
done
"$A" --test
python3 "$R/recovery.py" "$A" "$D/rollback-test"
P=build-prescribed-slip/package/bp3/plugins/libbp3_qd.release.so
REF=$D/bp3-startup-reference
mkdir -p "$REF"
tar -xzf "$R/bp3-startup-reference.tar.gz" -C "$REF"
python3 "$R/bp3.py" build-prescribed-slip/install/bin/aspect-release "$P" "$REF" "$D/bp3-baseline"
python3 "$R/bp3.py" "$A" "$P" "$REF" "$D/bp3-current"
for frame in 0000000 0000001 0000002 0000003; do
  cmp "$D/bp3-baseline/historical-output/fault-profile-$frame.txt" "$D/bp3-current/historical-output/fault-profile-$frame.txt" || exit 1
done
```

The old BP3 binary used here has SHA-256 f5b1c862d069dc08e2c36fa0bf1bd7bf52b45f959f9fa8328f666b57aedb94fb. The new installed binary has SHA-256 7208baaf78442757bb0a370f1f22cadb79b961c242ec3924e284141804f82688. Both existing CMake configurations print the cached revision 294e7bb23 in their banner. The source changes here start from worktree revision 674d7eb3e.

### Granite and coupled verification

The [granite experiment, matched spatial executable, clocks and replay](GRANITE.md) identify the 25 ms reference and the failed stock spatial control. The comparison build's distributed Krylov source agrees byte for byte with the reference SHA-256, 0d7bae740a350f2500642920119dfdb072e159c94f59b7b2df7f625cbed38fee. Its independent executable hash is af37e245934b6b456c090137b1b31d85d644cc394fd1490c63d94f502b2a2ffa.

In the [native work, residual and assembled tangent controls](native.md), the two physical 15 ms seed runs passed the independent energy, KKT and signed work checks. The returned coupled tangent action errors were 4.20e−10 relative with Newton and 4.46e−10 with lagged iteration. In cold creep the signed rates were 1.51442146194e−22 m/s at 49.9987500525 Pa on strip 0. The maximum signed friction-law defect across the nine strips was 2.13e−14 Pa.

The maintained granite input with the selected method passed parameter validation:

```sh
"$A" --validate benchmarks/granite_fault_growth/granite_fault_growth.prm
```

### Restart check on the delivered rapid-slip checkpoint

A fresh extraction of the archived step 207 generation restored the next 1.83085 µs trial. Strip 19 rejected it on the admissible-rate test. The half-step was accepted at 99.8202777676586 ms. The 48-row strip table and both rank-local phase files were byte-identical to the original step 208. To repeat after the granite runs:

```sh
W=build-growing-friction/granite
D=$W/restore-step208
mkdir "$D"
tar -xzf "$R/latest-newton.tar.gz" -C "$D" --strip-components=1
cp "$W/accelerating-newton/base.prm" "$W/accelerating-newton/run.prm" "$D/"
cat >> "$D/run.prm" <<'END_STEP'
subsection Termination criteria
  set Termination criteria = end step
  set End step = 208
end
END_STEP
(cd "$D" && /opt/openmpi/5.0.6/bin/mpiexec -n 2 ../../archive-krylov/aspect-release run.prm > stdout 2>&1)
for f in granite-strips-0208.csv granite-phase-0208-r0.csv granite-phase-0208-r1.csv; do
  cmp "$W/accelerating-newton/output/$f" "$D/output/$f" || exit 1
done
```
