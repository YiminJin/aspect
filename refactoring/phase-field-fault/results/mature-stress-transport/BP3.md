# Fresh-start BP3 deployment with transported perturbation stress

The standalone `bp3-stampede3.zip` pins the mature transport core at `1571296ecaaa715ad8f2955119dc928086ecbedd`. Archive SHA-256 is `f4ee1224d182ac7834d38949d48a40f031495d3bf8946680ef36837b5b85822c`. Repackaging the benchmark produced the same bytes. The previous Newton archive (SHA-256 `8b153a2cf3216cc4e184e43aae7b153316f3fc77969015943eff36223aa4a023`) retains the earlier transport-off calculation. Its installed core and outputs provide the comparison below. The historical particle-free donor first-event input at `abbc9b0c0` also specified no transport; see `benchmarks/reconstructed_fault/particle_free/bp3_dg_first_event/parameters.prm` at that revision. Transport changes the physics of incoming rock.

```text
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
subsection Compositional fields
  set Names of fields = fault_stress_xx, fault_stress_yy, fault_stress_xy, phase_field
  set Types of fields = stress, stress, stress, generic
  set Compositional field methods = mature fault stress, mature fault stress, mature fault stress, static
end
subsection Material model
  subsection Phase field fault
    subsection Exterior parent stress
      set Function expression = 0; 0; 0
    end
    set Background compression = 5e7
    set Background shear traction = 26546122.365133367
  end
end
```

At every boundary and stage time the exterior reservoir supplies zero DG perturbation stress (xx, yy, xy in Pa). The prescribed background compression and thrust shear enter the friction calculation separately. The initial DG perturbation is also zero. The 100 s initialization interval supplies the Maxwell response while physical duration is zero. Positive steps transport with the preceding accepted velocity before the spin and Maxwell response. The 20 m filter acts on the resolved normal perturbation.

## Installed measurements

The archive's full-domain parameter file validated against the installed core and its matched plugin. All 5,776 historical vertices and equilibrium ages passed. The installed Release executable had SHA-256 `38aa740729e34d8f4a6ffe484b9e907d6042aa9e8a7b32057d392a42347e4f70` and the extracted package's plugin `e7d42264f1e8888e793d026580e96ac4d02081c9fc9f5bd7459ae3d91ce85e81`. Its build used `build-mature-transport/install/lib/cmake/Aspect` and the executable symlink resolved to `build-mature-transport/install/bin/aspect-release`. All plugin sources, the vertex table, loads, 20 m filter, mesh and stepping policy matched the preceding package. In the effective full-domain settings, the three stress methods changed from static and the obsolete material switch's default changed from false to empty. The previous exterior function default also evaluated to zero; the new input specifies that value explicitly.

A fresh two-rank run accepted step 1, continued from its own checkpoint to step 3, then resumed to step 4 under production output cadence. Dense step 4 was obtained separately from the same step-3 checkpoint. The 1,388-cell crop had 16 material stations. The transported and transport-off runs took 1, 2, 4, 4, 4 Newton corrections, with matching clocks to 7.3e−12 s. Initialization had no transport call. Each physical step used one batched SSPRK3 substep: 0.02607, 0.02635, 0.02725 and 0.02619 wall seconds respectively (maximum across ranks for assembly and all stages). Total measured transport was 0.10587 s. These timings and all accepted clocks are in `timings.csv`.

| Maximum absolute on–off difference over the last frame | Resolved contact crop, 9,687.713630 s | Transition control, 900 s |
| --- | ---: | ---: |
| Fault speed (m/s) | 1.3701e−19 | 4.2434e−22 |
| Slip (m) | 5.3798e−16 | 2.1218e−19 |
| State age (s) | 1.0514e−9 | 9.3132e−10 |
| Section shear (Pa) | 1.8597e−4 | 2.4214e−7 |
| Raw / filtered compression (Pa) | 1.8242e−4 / 3.6448e−5 | 3.7253e−7 / 2.6822e−7 |
| Native pressure (Pa) | 0.0024414 | 1.5259e−5 |
| Native xx / yy / xy perturbation (Pa) | 0.0063477 / 0.0039062 / 0.0097656 | 6.1035e−5 / 6.1035e−5 / 6.1035e−5 |

The crop matched exactly at initialization and step 1, when incoming and accepted DG parent stresses were zero. At step 2 the maximum raw-compression change was 1.036e−6 Pa; it grew to 3.649e−5 Pa at step 3. At the final upper contact raw/filtered compression changed by −4.3355e−5 / −1.0692e−5 Pa and at the lower contact by −1.8242e−4 / −3.6448e−5 Pa. Independent Q8 projection at initialization accounted for the 50 MPa and 26.546122365 MPa backgrounds once (maximum discrepancies 1.99e−6 Pa normal and 7.06e−6 Pa shear). The independent 20 m filter reconstruction stayed within its original 3e−5 Pa budget. The resolved crop's transverse slip-density integrals were 1.00448–1.00450.

The short crop cannot contain BP3's transition. The 13,092-cell, 169-station diagnostic reached both actual material knots on an 18 km-high domain, with unchanged correction counts 2, 2, 3 at 0, 400 and 900 s. One substep per physical interval took 0.2681 and 0.2443 s. At 900 s, the 15 km raw/filtered compression changes were −1.8626e−7 / −2.9802e−8 Pa. At 18 km they were +3.7253e−8 / −1.1176e−7 Pa. Individual xx/yy/xy traces on each adjoining cell are in `transition/locations.csv`. The peak absolute change among the stress traces at 15 km was zero at VTU output precision and at 18 km was 2.84e−5 Pa in xx. The intermediate mesh gives transverse normalization integrals of 1.430 at the upper contact and 0.854 at the base. This is a matched-mesh measurement of the friction transition; the 3.90625 m contact crop supplies the better resolved contact test.

At each accepted clock the extrema screen tests neighboring station triplets throughout the fault for new peaks or troughs of slip rate, shear, raw and filtered compression. Near each contact and transition knot it evaluates each native stress component on the three horizontal and three vertical Q2 nodal lines of every cell touching a box of radius two finest cell widths in x and y. Each in-cell quadratic is solved for an extremum strictly inside the line, retaining both sides of cell interfaces. Across 3,250 tests on the crop and 7,026 on the transition control, **no new local extrema** appeared relative to the transport-off data, even before applying the inherited comparison tolerances. The on-minus-off series has alternating differences near the base and through the transition. These differences remain below the previous station comparison budgets of 2e−4 Pa and 2e−16 m/s; the largest raw difference in the transition run is about 1/537 of that pressure budget. This screens the specified lines and clocks during startup. The result does not assess late interseismic motion or an event on the full grid.

![Changes in fault compression and rate after enabling stress transport](bp3.png)

The top row overlays measured raw compression after subtracting its 50 MPa background. The lower rows show transport-on minus transport-off at all 16 stations in the resolved crop and all 169 in the longer diagnostic. Shading covers the physical 15–18 km down-dip transition. Each column compares matching times on the same grid, with the material age, applied loads, and traction filter held fixed between runs.

**Inflow checks.** An independent reconstruction evaluated accepted Q2 velocity at the eight face Gauss points of each physical boundary cell. The nearest incoming points to the two contacts at the initial physical attempt were x = −0.0775588740 m on the free top (u·n = −2.90578e−12 m/s), and x = 72.6238957861 m on the base (−1.86288e−11 m/s, 0.455112 m from contact). All four faces received rock, with the effective exterior function prescribing zero xx, yy, xy. In a separate run for each contact, the actual parsed exterior xy was made nonfinite only in a 2 mm window around that measured Q8 point. Both were diagnosed on one of two ranks at SSPRK stage 1, t = 0 s, before a physical step was published. Production code evaluated the exterior on the inward parts of both faces. The control logs are summarized in `inflow-probes.txt`.

The maintained 179-station Picard pilot also ran fresh on one and two ranks at 0, 400 and 900 s. The original checker passed the five FE wall samples, 17 reported stations, all clocks and histories, and finite native frames. The maximum wall-velocity error was 2.981e−16 m/s, maximum slip/Dc 6.25001e−5, and maximum absolute log-age change 0.0577659. Final peak slip rate was 1.0000009148e−9 m/s. On two ranks, one SSPRK3 substep at each physical clock took 0.2261 and 0.2195 s. Across both rank layouts the maximum differences were zero in age, 3.092e−20 m in slip and 6.018e−23 m/s in rate. The full 150 × 50 km run, convergence, event behavior and server timing remain for Stampede3.

Across one and two ranks the transition case passed the existing native and station tolerances at 0, 400 and 900 s. Each layout recorded 52,368 native patches and 169 stations per clock. Maximum differences were 1.6544e−24 m/s in speed, 7.4115e−22 m in slip, 2.1607e−7 Pa in raw compression, and 7.4506e−9 Pa in native pressure. The largest stress-component difference was 3.7253e−9 Pa (xx). The per-field maxima are in `transition-ranks.txt`.

The constrained-stress admission guard was the final change in core revision `1571296ec`. Compared separately with transport revision `0e45beecc` on two ranks, every keyed native field and label matched exactly across all five crop frames and all three transition frames. The 900 s pilot matched its preceding two-rank run exactly in age, slip and rate.

## Reproduce locally

Run from the worktree root. `I` and `O` refer to separate installations/outputs; preserve the preceding package. The preceding package record gives its core and fresh/restart procedure, including how to obtain its dense step-4 output. The server instructions remain in the ZIP README: compile the plugin from `$SCRATCH/bp3/plugins/` against the matching core and submit from `$SCRATCH/bp3/`.

```sh
set -eu
ROOT=$PWD
I=$ROOT/build-mature-transport/install
O=$ROOT/build-newton-scheme/package-final
R=$ROOT/refactoring/phase-field-fault/results
REC=$R/mature-stress-transport
W=$ROOT/build-mature-transport/deployment-replay
B=$ROOT/benchmarks/bp3_qd_thrust
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
mkdir "$W"
python3 "$B/stampede3/package.py" "$W/reproduced.zip"
cmp "$W/reproduced.zip" "$REC/bp3-stampede3.zip"
unzip -q "$REC/bp3-stampede3.zip" -d "$W"
PKG=$W/bp3
cmake -S "$PKG/plugins" -B "$PKG/plugins" -DAspect_DIR="$I/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release
cmake --build "$PKG/plugins" -j2
cd "$PKG"
test "$(realpath plugins/aspect-release)" = "$(realpath "$I/bin/aspect-release")"
./plugins/aspect-release --validate production.prm
python3 "$B/make_historical_vertices.py" --verify-shipped historical-vertices.txt
./plugins/aspect-release --output-json production.prm > "$W/production.json"
python3 "$R/bp3-fresh-start/local_launch.py" "$PKG" "$W/two-rank" --ranks 2
python3 "$PKG/tools/check_historical.py" "$W/two-rank/historical-output" --through-step 3
python3 "$R/mature-newton-scheme/replay_final.py" "$PKG" "$W/two-rank" "$W/dense"
python3 "$REC/check_launch.py" "$R/mature-newton-scheme/bp3-stampede3.zip" "$REC/bp3-stampede3.zip" \
  "$O/production.json" "$W/production.json" "$W/two-rank" "$W/timings.csv"
python3 "$REC/bp3_comparison.py" "$O/new-dense/historical-output" "$W/dense/historical-output" "$W/crop"
python3 "$REC/screen_ripples.py" "$O/new-dense/historical-output" "$W/dense/historical-output" "$W/crop/extrema.csv"
python3 "$REC/check_contact_inflow.py" "$W/two-rank" "$W/crop/inflow.csv" "$W/inflow-probes"
```

The standard 125 m-high crop has a 144.338 m fault. A second 18 km-high calculation reaches the two **actual** 15 and 18 km down-dip transition knots. It preserves the depth-dependent RSF, historical AT1 transverse profile, loading, angle and 20 m filter. Its budget uses the historical intermediate 31.25 m finest mesh, 125 m maximum material spacing and fixed 0, 400, 900 s clocks. Generate this diagnostic independently with both installed executables. Each uses two MPI ranks and one thread per rank. Repeat the transition under the guarded build on one rank to test rank identity separately.

```sh
python3 "$REC/transition.py" "$O/bp3" "$W/transition-off"
python3 "$REC/transition.py" "$PKG" "$W/transition-on"
python3 "$REC/bp3_comparison.py" "$W/transition-off/historical-output" \
  "$W/transition-on/historical-output" "$W/transition"
python3 "$REC/screen_ripples.py" "$W/transition-off/historical-output" \
  "$W/transition-on/historical-output" "$W/transition/extrema.csv"
python3 "$PKG/tools/check_historical.py" "$W/transition-on/historical-output" --through-step 2
python3 "$REC/transition.py" "$PKG" "$W/transition-serial" --ranks 1
python3 "$R/bp3-first-event/compare.py" "$W/transition-serial/historical-output" \
  "$W/transition-on/historical-output" --through-step 2
python3 "$REC/plot_bp3.py" "$W/crop" "$W/transition" "$W/bp3.png"
```

The short 900 s Picard pilot has its own geometry, initial conditions and checker.

```sh
mkdir "$W/pilot"
cp "$I"/benchmarks/bp3_qd_thrust/{bp3-common.prm,bp3.prm,pilot.prm,vertices.txt} "$W/pilot/"
ln -s "$PKG/plugins/libbp3_qd.release.so" "$W/pilot/libbp3_qd.release.so"
cd "$W/pilot"
mpiexec -n 2 "$I/bin/aspect-release" pilot.prm
python3 "$I/benchmarks/bp3_qd_thrust/check_pilot.py" output --read-vtu
mkdir "$W/pilot-serial"
cp bp3-common.prm bp3.prm pilot.prm vertices.txt "$W/pilot-serial/"
ln -s "$PKG/plugins/libbp3_qd.release.so" "$W/pilot-serial/libbp3_qd.release.so"
cd "$W/pilot-serial"
"$I/bin/aspect-release" pilot.prm
python3 "$I/benchmarks/bp3_qd_thrust/check_pilot.py" output --read-vtu --mpi-output "$W/pilot/output"
```
