# Midpoint pressure in mature and growing friction

The incoming Release executable at `7306e56f6fadf75f8dfc62f7c2db9795f951380b` rejects a mature computed surface-pressure ramp in `FrictionNormalStress::parse`, before the first mechanical row. Growing accepts the input. On the first 0.1 s interval strip 0 samples (0.19112371718429344, 0.032995060375248034) m. For the quadratic ramp the consumed compression was the endpoint 106 Pa, and the signed force was 49.940752585391451 Pa at 1.8456911574278747e−7 m/s. Substituting the correct midpoint 102 Pa in the independent aging-law RSF equation at that same rate gives 48.05620284892823 Pa. The first force defect is 1.8845497364632209 Pa. The analogous linear-ramp defect is 0.48884748271822076 Pa. Static-pressure control rows passed on both routes before the fix.

## Equations and measurements

The physical time argument to the hydrostatic profile is the Simulator endpoint minus half the attempted duration. Its surface function receives seconds, or years when years are selected. The ordinary depth-average postprocessor reads the endpoint table at the same accepted state. At zero gravity every depth has the manufactured surface pressure. The mature depth test uses $g=0.05$ m/s², $T_s=293+100t$ K, and $\rho=1000[1-0.01(T-293)]$ kg/m³. With adiabatic heating off, the column is isothermal, so $p(z,t)=p_s(t)+50(1-t)z$ Pa. This excites the surface-temperature, density and gravity contributions to hydrostatic pressure at the projected material foot.

At every contributing mature Q8 point the test independently projects the point onto the material segment and evaluates the prescribed column there. It then integrates the virtual slip equations with the two Q1 shape functions. The residual is the driving shear minus the midpoint slip-induced bulk shear and RSF resistance, multiplied by the section transfer density, shape value and volume weight. The constitutive reference uses the parent age 10 s for both initialization and the first positive step. Each of the five nodal residuals must be at most 1e−8 of its driving shear scale. Absolute pressure error must be below 8e−12 Pa. Unit pressure and normal-stress perturbations additionally check that the adiabatic closure has zero derivative with respect to both Stokes inputs.

For each of nine growing strips, the test compares the compression passed into the strip calculation, then evaluates signed rate-and-state resistance at the measured signed velocity $V$, independent midpoint pressure and midpoint age. For $x=(\Delta t/2)|V|/D_c$, that age is $\theta_n e^{-x} + (\Delta t/2)(1-e^{-x})/x$. Individual resistance error must stay within 2e−10 Pa and pressure within 2e−12 Pa. Summing the independent resistance times $V$, strip length and duration gives the signed friction work in J/m. The work tolerance is 2e−15 J/m plus 1e−7 relative. Printed endpoint pressures use the ordinary six-digit depth-average output and a 5.1e−4 Pa absolute budget. The mature stage is sampled at 860 Q8 points and the ordinary output at two depths.

## Replay

Use fresh destinations. The SDK is a configured ASPECT Release build with deal.II 9.6 and the plugins are compiled against that build. The pressure controls use one MPI rank and one computational thread. From the ASPECT worktree root, execute

```sh
sdk=$PWD/build-maxwell-curve
exe=$sdk/release/aspect-release
bench=benchmarks/fixed_fault/phase_ridge
work=$PWD/build-fault-timing/pressure-replay
cmake -S "$bench" -B "$sdk/ridge" -DAspect_DIR="$sdk/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$sdk/ridge" -j1
cmake -S tests -B "$sdk/retry" -DAspect_DIR="$sdk/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$sdk/retry" --target fixed_fault -j1
ridge=$sdk/ridge/libphase_ridge.release.so
retry=$sdk/retry/libfixed_fault.release.so
python3 -B "$bench/check_stage_pressure.py" "$exe" "$ridge" "$retry" "$work/timing"
python3 -B "$bench/check_pressure.py" "$exe" "$ridge" "$work/static"
python3 -B "$bench/check_pressure.py" "$exe" "$ridge" "$work/restart" --lifecycle
```

## Observed results

The verified executable has SHA-256 `97730f5413343cc0a6f76cf5806ddbf690e020a5b5cfd801f5bbe9d69fa68f7f`. Each dynamic row below passed on both routes. The pressure pairs are surface values in Pa.

| Physical interval (s) | Surface function | Observed midpoint / endpoint | Mature maximum relative Q1 residual at positive duration | Growing signed work (J/m) |
|---|---|---|---:|---:|
| 0–0.1 | 100 | 100 / 100 | 5.85e−17 | 1.07604132e−5 |
| 0–0.1 | Linear | 101 / 102 | 7.16e−17 | 8.05925467e−6 |
| 0–0.1 | Quadratic | 102 / 106 | 5.57e−17 | 6.05388196e−6 |
| 0–0.1 | Quadratic, input time in years | 102 / 106 | 5.57e−17 | 6.05388196e−6 |
| 0–0.05 | Quadratic, clean | 100.75 / 102 | 2.32e−15 | 2.03459209e−13 |
| 0–0.05 | Quadratic, after one repeat | 100.75 / 102 | 2.32e−15 | 2.03459209e−13 |

All nine strip pressures and the mature zero-gravity samples agreed exactly at the precision of the native outputs. The maximum strip resistance error was 1.42e−14 Pa. The thermal case gave at most 2.84e−14 Pa of error at the mature trace foot. A mature run starting at 0.2 s used 120 Pa in its finite Maxwell initialization and 130 Pa at the following midpoint. Its ordinary endpoint at 0.3 s was 142 Pa. The clean and retried mature runs matched in all native Q8 columns, with at most 1.42e−14 Pa roundoff in shear. The growing clean and retry records passed the existing 1e−12 absolute/relative continuation check, and the pressure files were byte-identical.

Selecting prescribed constant friction at 100 Pa in the growing quadratic deck, while its midpoint adiabat was 102 Pa, gave a maximum resistance error of 1.42e−14 Pa on the nine strips. Independent work was 1.0760413222478498e−5 J/m against 1.0760413222478500e−5 J/m in the ledger. For this substitution set both the global surface pressure datum and `Prescribed fault compression` to 100 Pa and select `Friction normal stress = prescribed constant`.

The pre-existing resolved normal-traction test recovered derivatives +1 with respect to Stokes pressure and −1 with respect to normal stress, within 1e−12. The corresponding derivatives vanished for adiabatic friction. The fixed-interior static function checkpoint continued with byte-identical Q8 samples. A changed pressure slope or closure on resume produced the existing incompatibility diagnostic. The mature fixed and advected trace tests passed with their original tolerances. An external position-only gravity model recovered the stage column to within 2.85e−14 Pa. A computed profile frozen at initialization agreed to within 1.43e−14 Pa even with time-dependent gravity. The ordinary depth-only function provider rejected an explicit clock in its pressure component on both fault routes and identified the unsupported expression. The pre-existing checkpoint contract for computed tables requires surface-function updates to be disabled, including when the selected surface expressions happen to be constant.

The legacy homogeneous dashpot control used the endpoint right-wall traction in its expected result. At the second midpoint, its shear balance gives (3.85 − (0.02 + 0.01875)) / 20 = 0.1905625 m/s. Both the incoming revision and fix 1 returned this rate at both vertices. The corrected check retains its original 2e−12 m/s tolerance.

The incoming discrepancy can be reproduced with the same first command to `check_stage_pressure.py`, using the pinned executable and its matching plugins and adding `--routes growing --cases quadratic`. The verifier reports the actual strip ID, pressure and independent target as soon as they disagree.
