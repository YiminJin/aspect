# Historical BP3 fresh start with the global Newton scheme

The production overlay and the standalone deck select the coupled correction for velocity, pressure and slip rates with one top-level line. A fresh Picard control uses the second spelling.

```text
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
```

```text
set Nonlinear solver scheme = single Advection, iterated Stokes
```

The standalone archive is `bp3-stampede3.zip`, SHA-256 `8b153a2cf3216cc4e184e43aae7b153316f3fc77969015943eff36223aa4a023`. Its README pins core revision `cbff5ed69ea3f4ec297e3f447625272b5cef2b40`. Packaging the same source files twice produced identical archives.

All four BP3 compositions and temperature use their static field methods. Both selections schedule one field stage per attempt. Physical stress evolves through the local Maxwell update with spatial stress transport off. The verified 900 s pilot retains its original Picard input. The preceding historical Newton ZIP, its core installation and its measured crop remain the same-physics reference.

## Measured two-rank crop

The 150 × 50 km production input passed parameter validation with the matching installed extension. The independent vertex check accepted the 5,776 coordinates and initial ages. Against the previous Newton archive, the resolved parameter trees differed only in the top-level scheme and removal of the legacy material selector. The historical vertex table and every plugin and launcher source were byte-identical. The final executable SHA-256 was `de209e7376e0cfa42f077a883790039e7cd187b4756ac71b17cab514dac3efb9`; the DSO built in the extracted package against `build-newton-scheme/install/lib/cmake/Aspect` was `14f50c20045d3a2ead59aa5fd86d16d2f458e6961830c3a41ea8ae060dcb7840`.

The local 1,388-cell crop retained the 3.90625 m finest edge and 16 active material IDs. The startup, resumed startup and resumed production each reported the global Newton scheme, coupled mature Newton and spatial stress transport off. Per-correction log lines and the accepted iteration counts agreed with the previous solver at all five clocks.

| Step | Accepted time (s), both runs | Newton corrections, both runs |
| ---: | ---: | ---: |
| 0 | 0 | 1 |
| 1 | 1755.4596432233723 | 2 |
| 2 | 3896.2184419825326 | 4 |
| 3 | 6506.0380547548175 | 4 |
| 4 | 9687.71362971242 | 4 |

All reported station statistics were byte-identical at all five clocks. The three-segment launcher preserved the expected sparse production cadence. Its independent FE contact and Helmholtz checks recovered slip-density integrals 1.00448–1.00450 and residuals up to 6.45e−6 Pa through step 3. Separate dense restarts from the accepted step-3 parent in each build supplied all 16 ID profiles and 5,552 native quadrilateral patches at every clock, including step 4. The comparison at the original tolerances gave these maximum absolute differences:

| Quantity | Maximum absolute difference |
| --- | ---: |
| Material rate | 1.034e−25 m/s |
| Age, accumulated slip | 0 s, 0 m |
| Section shear | 3.7253e−9 Pa |
| Raw and filtered compression | 0 Pa |
| Native pressure | 0 Pa |
| Native deviatoric stress xx, yy, xy | 1.8627e−9, 6.6056e−12, 1.8627e−9 Pa |
| Native phase and velocity | 0 and 0 m/s |

![Crop peak slip rates and final down-dip rate profiles for the old and new selection](bp3-crop.png)

The points overlie the earlier solver's curve. The left panel labels each accepted peak with its Newton correction count. The right panel compares the rates at every material ID at 9,687.71 s. The test measures early loading on the short fault; the 5,776-station full-grid trajectory and throughput require the server run.

## Picard and Newton from the same BP3 parent

Both solvers restored the candidate's accepted step-3 checkpoint and took 3,181.6755749576027 s to reach 9,687.71362971242 s. The resolved dense-run inputs differed only in the top-level nonlinear solver scheme. At production tolerances (linear 1e−9, nonlinear 1e−8), four Picard iterations and four Newton corrections converged. The 16 station histories, tractions, phase and velocity passed the established comparator. Native pressure and stress exceeded the original pointwise budget of 1e−5 Pa + 2e−6 times the absolute Newton value at 8 pressure, 34 xx, 42 yy and 101 xy patch corners.

At the first failing pressure sample in native patch order, corner 2 of the patch from (95.703125, 119.140625) to (97.65625, 121.09375) m, Picard returned −1.91767799854 Pa and Newton returned −1.91766095161 Pa. The absolute difference was 1.70469e−5 Pa against 1.38353e−5 Pa allowed. Picard's last Stokes solve took zero linear iterations and reported a relative nonlinear residual of 9.86e−10.

Tightening **both** solvers to linear 1e−12 and nonlinear 1e−11 on the same parent, with the same interval, brought all 5,552 native patches and all 16 stations within the original comparison tolerances. Picard took five iterations and Newton four corrections. The tighter Picard and Newton pressures at the first discrepant corner both equalled the original Newton value. Comparing each solver to its own tighter run gave no pressure difference and at most 1.87e−9 Pa stress difference for Newton; Picard reproduced the same 8/34/42/101 pointwise failures. This isolates sensitivity to Picard solve accuracy for the observed endpoint. The production input and the strict comparator are unchanged.

| Maximum absolute Picard–Newton difference | Production tolerances | Tighter solves |
| --- | ---: | ---: |
| Station rate (m/s) | 2.27060e−20 | 1.31315e−23 |
| Age (s) | 1.45519e−10 | 0 |
| Slip (m) | 7.22434e−17 | 4.23516e−20 |
| Station shear (Pa) | 2.46055e−5 | 4.09782e−8 |
| Raw / filtered compression (Pa) | 2.18451e−5 / 5.53578e−6 | 3.72529e−8 / 7.45058e−9 |
| Native velocity (m/s) | 5.55112e−17 | 2.77556e−17 |
| Native pressure (Pa) | 2.44141e−4 | 0 |
| Native stress, each of xx, yy, xy (Pa) | 2.44141e−4 | 6.10352e−5 |

Exact strict-check output for the two endpoint comparisons is retained in `picard-endpoint.txt`. The column maxima include large-amplitude values where the relative contribution to the pointwise budget matters.

## Baseline if the previous crop is unavailable

The existing baseline in `build-mature-newton/package/final-two` can be read directly. On a clean machine, use a separate historical worktree and Release installation. Source revision `b46834416` contains both the historical core and its matching deployment. Within that worktree, install the core using the project's Release build instructions. Set `OLD_PREFIX` to its installation path. From the **current** repository root, recreate the baseline with its historical executable and extension in a fresh directory:

```sh
set -eu
ROOT=$PWD
R=$ROOT/refactoring/phase-field-fault/results
OLD=$ROOT/build-mature-newton/package
mkdir -p "$OLD/final-delivery"
unzip -q "$R/mature-newton/bp3-stampede3.zip" -d "$OLD/final-delivery"
OLD_PKG=$OLD/final-delivery/bp3
cmake -S "$OLD_PKG/plugins" -B "$OLD_PKG/plugins" -DCMAKE_BUILD_TYPE=Release \
  -DAspect_DIR="$OLD_PREFIX/lib/cmake/Aspect"
cmake --build "$OLD_PKG/plugins" -j2
test "$(realpath "$OLD_PKG/plugins/aspect-release")" = "$(realpath "$OLD_PREFIX/bin/aspect-release")"
python3 "$R/bp3-fresh-start/local_launch.py" "$OLD_PKG" "$OLD/final-two" --ranks 2
```

## Reproduce the package and crop locally

Start at the repository root. Use a dedicated installation of the matching Release core and a fresh package and run directory. The source-only deployment builds its extension against that installation. The local adapter uses two MPI ranks and one numerical thread per rank. The same launcher builds the effective input, restores checkpoints and invokes ASPECT. The installation and Slurm commands for Stampede3 are in the ZIP's README.

```sh
set -eu
ROOT=$PWD
I=$ROOT/build-newton-scheme/install
R=$ROOT/refactoring/phase-field-fault/results
REC=$R/mature-newton-scheme
BENCH=$ROOT/benchmarks/bp3_qd_thrust
W=$ROOT/build-newton-scheme/package-replay
OLD=$ROOT/build-mature-newton/package
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$W"
python3 "$BENCH/stampede3/package.py" "$W/reproduced.zip"
cmp "$W/reproduced.zip" "$REC/bp3-stampede3.zip"
unzip -q "$REC/bp3-stampede3.zip" -d "$W"
PKG=$W/bp3
cmake -S "$PKG/plugins" -B "$PKG/plugins" -DAspect_DIR="$I/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release
cmake --build "$PKG/plugins" -j2
cd "$PKG"
test "$(realpath plugins/aspect-release)" = "$(realpath "$I/bin/aspect-release")"
python3 "$BENCH/make_historical_vertices.py" --verify-shipped historical-vertices.txt
./plugins/aspect-release --validate production.prm
unzip -p "$R/mature-newton/bp3-stampede3.zip" bp3/production.prm > "$W/previous.prm"
./plugins/aspect-release --output-json "$W/previous.prm" > "$W/previous.json"
./plugins/aspect-release --output-json production.prm > "$W/production.json"
python3 "$R/bp3-fresh-start/local_launch.py" "$PKG" "$W/two-rank" --ranks 2
python3 "$R/mature-newton/check_package.py" "$R/mature-newton/bp3-stampede3.zip" \
  "$REC/bp3-stampede3.zip" "$W/previous.json" "$W/production.json" "$W/two-rank" \
  --previous-crop "$OLD/final-two"
python3 "$PKG/tools/check_historical.py" "$W/two-rank/historical-output" --through-step 3
```

Production output skips the fourth dense frame. To compare every station and native field through that endpoint, replay one interval from each run's accepted step-3 checkpoint into a private directory with dense output enabled. The comparison uses the existing BP3 per-column tolerances and native-patch ordering.

```sh
python3 "$REC/replay_final.py" "$OLD/final-delivery/bp3" "$OLD/final-two" "$W/baseline-dense"
python3 "$REC/replay_final.py" "$PKG" "$W/two-rank" "$W/new-dense"
python3 "$R/bp3-first-event/compare.py" "$W/baseline-dense/historical-output" \
  "$W/new-dense/historical-output" --through-step 4
python3 "$REC/plot.py" "$W/baseline-dense/historical-output" \
  "$W/new-dense/historical-output" "$W/bp3-crop.png"
```


### Replay the Picard comparison and tolerance refinement

Use the same `PKG`, `R`, `REC` and `W` from the crop commands. The first comparison returns status 1 with the pressure and stress differences recorded above. All four physical solves accept the same step and use the same material and timestep settings.

```sh
python3 "$REC/replay_final.py" "$PKG" "$W/two-rank" "$W/picard-dense" --picard
python3 "$R/bp3-first-event/compare.py" "$W/picard-dense/historical-output" \
  "$W/new-dense/historical-output" --through-step 4
```

Run these commands after inspecting that comparison.

```sh
python3 "$REC/replay_final.py" "$PKG" "$W/two-rank" "$W/picard-tight" --picard --tight-solves
python3 "$REC/replay_final.py" "$PKG" "$W/two-rank" "$W/newton-tight" --tight-solves
python3 "$R/bp3-first-event/compare.py" "$W/picard-tight/historical-output" \
  "$W/newton-tight/historical-output" --through-step 4
```
