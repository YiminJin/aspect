# Granite continuity predictor on the distributed midpoint solver

The stock control at `2daa2df67` accepted step 5 at 44.325 µs, then exhausted its retries for step 6. At the first 27.36075 µs proposal, the measured relative free-row residual was 1.06701e−12 against 8e−13. All ten unsuccessful attempts returned before the first strip friction evaluation. See `failure.txt` for the stock and instrumented logs.

## Which residual failed

The wall-constrained predictor is a half-displacement $a=h u$, where $h=\Delta t/2$. Its continuity residual is $r_i=-\int q_i\,\mathrm{div}\,a\,dA$ in m². The trial velocity is Q2, the pressure test is continuous Q1, and the cell rule uses the native physical area weights. Hanging rows are folded into their masters. The system constructs the predictor from accepted velocity and the wall data at the attempted midpoint.

In `source/simulator/solver/midpoint_fault.cc`, `solve_midpoint` calls `MidpointSystem::restore_continuity` before assembling coupled mechanics or evaluating friction. The auxiliary Stokes system corrects departures from weak continuity while holding prescribed data fixed. On the failed proposal, the Krylov solver reconstructed the residual of that *correction* after lifting constraints, before adding it to the predictor. Its load scale was **2.32667e−25**, and its absolute free-row norm was **2.48257e−37** in the solver's scaled rows. Velocity, pressure and phase contributed 2.48257e−37, 7.34497e−41 and zero to their respective block norms. Cutting the step also shrank the tiny load used as the denominator.

The repair measures the incoming weak residual on all independent pressure rows, including the gauge row. It scales the norm with the norm of row-wise sums of the absolute divergence contributions on the same quadrature. When the ratio is within 64 double-precision epsilons (1.42e−14), the distributed solver can use its incoming predictor directly. Resolved defects still require the auxiliary solve. The full mechanics, pressure, KKT and publication checks then run. The direct reference path continues to project. The stock true-residual tolerance remains 8e−13 and the inner target remains 1.6e−13. Each measurement uses one temporary stage vector with the existing partition and ghost layout. Skipping a redundant projection avoids assembling its matrix and running FGMRES.

The first wall-driven predictor provided a positive control. Independently integrating the Q2 wall displacement against Q1 tests on the 738 actual VTU cell rectangles, with analytical tensor-product moments and hanging-edge constraints, gave **2.48390451522e−10 m²**. The code printed 2.48390e−10 and measured **3.38804e−25 m² after correction** with Newton friction. On repaired Newton step 6 the incoming defect was **2.04570e−25 m²** against an unsigned assembly scale of **2.09309e−8 m²**. Its ratio was 9.77e−18. Both methods reached steps 6 and 8 at 71.685750 and 223.759534575 µs. `check_startup.py` verifies the need for projection at step 1, the roundoff decision at step 6, and all eight clocks from the published 48-strip tables.

## Measured 25 ms comparison

| Ceiling (ms) | Friction solver | Accepted steps | Full ceiling steps | Global Newton / FGMRES iterations | Local evaluations / lagged refreshes | Wall (s) | Maximum error in near-tip rate increase |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.625 | safeguarded Newton | 50 | 38 | 54 / 62,463 | 26,518 / 0 | 150.07 | 0.15425% |
| 0.625 | lagged state | 50 | 38 | 54 / 63,703 | 84,928 / 21,675 | 149.85 | 0.15425% |
| 1.25 | safeguarded Newton | 31 | 18 | 35 / 40,288 | 16,315 / 0 | 96.37 | 0.30605% |
| 1.25 | lagged state | 31 | 18 | 35 / 41,525 | 56,279 / 14,850 | 96.32 | 0.30605% |

Every run started fresh and finished without retries or local fallbacks. The maximum absolute near-tip rate errors at the two ceilings were 2.235e−6 and 8.393e−6 µm/s. The independent physical comparison interpolates the dense archive at each actual midpoint, with the existing budget of 1% of the increase above 1 µm/s and a floor of 1e−6 µm/s. At the final midpoint of 24.875 ms, strip 35 gave 1.023044010 µm/s at the larger ceiling versus 1.023044289 µm/s in the archive at that clock. Across all 48 strips and accepted intervals the two methods differed by at most 6.29e−19 m/s. The packaged 31-step lagged reference was reproduced within 4.98e−13 µm/s across its near-tip and peak speeds, including the Newton run.

At 25 ms the largest endpoint slip and age differences from the fine reference were 4.06e−12 m and 4.14e−6 s at the larger ceiling. Area-mean DG shear at the common 24.75 ms stress frame differed by +0.061 Pa at 0.625 ms and +0.175 Pa at 1.25 ms. All four runs kept the connected 0.01 and 0.05 contours at 1.112175271 and 1.096323033 m respectively, with zero damaged phase ahead of the initial tip. The 48-strip survey now uses the 1.25 ms ceiling and safeguarded Newton. The 96-strip specimen and fine reference retain their previous schedules. This comparison covers early loading through 25 ms. Rapid slip, extension and arrest need their own temporal qualification.

![Near-tip rate and midpoint-matched error on the repaired production solver](granite-qualification.png)

**Figure.** The upper panel shows strip 35, centered at x = 1.109375 m, accelerating above its initial 1 µm/s. The lower panel resolves each method's difference from the fine-step reference in nm/s. Midpoint rates from the two algorithms overlap at each ceiling. The final plotting command below regenerates the figure and the tables from the actual output.

## Replay

From the worktree root, use a fresh run directory, the supplied lagged test folder and matching Release binaries. `OLD_ASPECT` and `OLD_SDK` identify the unmodified build of `2daa2df67`. For the absolute residual diagnostics apply `diagnostic.patch` to a separate checkout at that revision, rebuild, and run the identical control in another fresh directory. The logging patch only prints the block norms when the original comparison fails.

```sh
root=$PWD
R=$root/refactoring/phase-field-fault/example2/friction-solvers
C=$root/refactoring/phase-field-fault/example2/stock-continuity
P=$root/refactoring/phase-field-fault/example2/example2-granite-lagged
W=$root/build-granite-replay
B=$root/build-6b/release
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cmake --build "$B" --target aspect.exe.release -j4
mkdir -p "$W/stock" "$W/startup"
for name in stock startup; do
  cp "$P"/*.prm "$W/$name/"
  sdk=$B
  if test "$name" = stock; then sdk=$OLD_SDK; fi
  cmake -S "$P/plugins/compact_history" -B "$W/$name/plugins/build" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$W/$name/plugins/build" -j2
done
(cd "$W/stock" && mpiexec -n 2 "$OLD_ASPECT" granite_stock_control.prm > stock.log 2>&1)
# Expected nonzero exit above; inspect the first step-6 failure.
(cd "$W/startup" && mpiexec -n 2 "$B/aspect-release" granite_stock_control.prm &&
                     mpiexec -n 2 "$B/aspect-release" granite_lagged_startup.prm)
python3 "$C/check_startup.py" "$W/startup/output-stock-control" "$W/startup/output-lagged-startup"

python3 "$R/granite.py" build-observer --work "$W/matrix" --aspect-dir "$B"
for method in newton lagged; do
  for cap in 1250 625; do
    ceiling=1.25; if test "$cap" = 625; then ceiling=.625; fi
    python3 "$R/granite.py" run --work "$W/matrix" --binary "$B/aspect-release" \
      --name "$method-$cap" --method "$method" --cap-ms "$ceiling" || exit 1
  done
done
python3 "$C/check_startup.py" --through-25ms --reference "$P/reference-25ms.csv" \
  "$W/matrix/newton-1250/output" "$W/matrix/lagged-1250/output"
MPLCONFIGDIR=/tmp/granite-friction-mpl python3 "$R/qualification.py" "$W/matrix" --dest "$W/report"
```

For this measurement the equally configured 1.25 ms lagged case was launched directly from the supplied `granite_lagged_25ms.prm`. Its fresh output directory `output-lagged-25ms` was linked as `output` for the checker. Two independent two-rank launches used `mpiexec -n 2 --map-by PE-LIST=0,1:ORDERED --bind-to core` (Newton) and `PE-LIST=3,4:ORDERED` (lagged). Wall times include startup, visualization and checkpoint I/O. The dense reference for `qualification.py` is the 3,334-step output under `~/Documents/tmp/pf-rsf/example2_granite/output-granite-observed`; another copy can be passed with `--archive`. The build banner reports its cached configure-time revision. The stock, diagnosed and repaired Release executable SHA-256 values used for these measurements were respectively `7208baaf78442757bb0a370f1f22cadb79b961c242ec3924e284141804f82688`, `6c66539836945196d78af4837e3bb7868c27443926257d26c3a33ccf6c41e5e4` and `eae65856049e48ce8a7622b8031e72c6e040d0a8582c4b6d50fec4ec7c298319`.

## Delivery check

Use core repair `db0e53d93` or a descendant. The standalone archive here has SHA-256 `88f3e7fca4cf82df99af044d77beff8d9c419917b371d81090aa38af2ee4d46c`. From a fresh extraction all three inputs passed Release validation. The extracted observed survey ran on two ranks in 95 s, accepted step 31 at 25 ms and wrote a termination checkpoint. At all 32 clocks including initialization, the six published compact columns agreed exactly with the matched Newton run for all 48 strips. All 64 phase shards were byte-identical. The shipped observer exports time, ID, coordinate, formed flag, signed rate and cumulative slip. The separate qualification observer also exports age and angle. The Release CTests `unit_tests` (3,403 assertions) and `growing_fault` both passed.

```sh
ctest --test-dir "$B" --output-on-failure -R '^(unit_tests|growing_fault)$' -j1
unzip -q "$C/example2_granite.zip" -d "$W/deployment"
cd "$W/deployment/example2_granite"
cmake -S plugins/compact_history -B plugins/build -DAspect_DIR="$B" -DCMAKE_BUILD_TYPE=Release
cmake --build plugins/build -j2
for p in granite_startup.prm granite_growth.prm granite_observed.prm; do "$B/aspect-release" --validate "$p" || exit 1; done
mpiexec -n 2 "$B/aspect-release" granite_observed.prm
```
