# BP3 bottom-contact fresh-start qualification

Use `bp3-deep-creep-stampede3-bottom-patch.zip` for a bounded fresh server trial. The early basal raw-compression drift fell from +0.30856 to +0.09172 MPa per Julian year. The most negative raw sample moved to the mesh transition, where the 20 m filter reduced a −1,663 Pa departure to −4.15 Pa at 51,200 s. A smaller **new unloading immediately outside the exception** deserves monitoring on the full grid. All raw and filtered compression in the physical crop remained positive. The all-prescribed crop qualifies contact sampling, loading and restart. The free-side evolution at 86.53 years and recovery of the full-grid step-292 failure remain open.

| Time (s) | Basal drift, level 4 / patch (MPa/yr) | Basal raw departure, level 4 / patch (Pa) | Basal filtered departure, level 4 / patch (Pa) |
|---:|---:|---:|---:|
| 3,200 | +0.308558 / +0.091722 | +31.29 / +9.30 | +2.53 / +0.95 |
| 51,200 | +0.308558 / +0.091722 | +500.61 / +148.81 | +40.50 / +15.23 |

Slopes use the 1,600–3,200 s and 3,200–51,200 s intervals. The archived uniform 1.953125 m crop gave +0.07950 MPa/yr early. The previous two-level patch reached +0.03959 with 0.9765625 m basal cells and had its worst unloading at the same height as this patch.

![Raw and friction-used compression against height at two accepted clocks](contact.png)

**Figure.** Minimum and maximum accepted Q8 compression in 2 m height bins, relative to the 50 MPa background. Blue is the deployed level-4 crop and orange is the patch. The dotted line marks the top edge at 46.875 m. The bottom-wedge signal shrinks. The sharper raw minimum just below the edge is pressure dominated. The right-hand panels show the compression used by friction.

## Excursions on common clocks

Each entry below is the signed minimum to maximum in Pa relative to 50 MPa. The edge intervals extend one ordinary band cell (3.90625 m) on each side. The wedge includes active quadrature points whose closest point is the bottom endpoint. The distant band starts at 62.5 m. The tables of individual extrema include the cell, q, both coordinates, the signed pressure perturbation and deviatoric normal contribution.

| Time (s) | Region | Raw level 4 | Raw patch | Filtered level 4 | Filtered patch |
|---:|---|---:|---:|---:|---:|
| 3200 | whole | -66.03 to +154.94 | -103.96 to +86.49 | -0.88 to +2.53 | -0.44 to +0.95 |
| 3200 | wedge | -26.28 to +154.94 | -6.51 to +48.05 | +2.53 to +2.53 | +0.95 to +0.95 |
| 3200 | edge below | -44.70 to +30.88 | -103.96 to +69.91 | -0.75 to +0.06 | -0.44 to -0.04 |
| 3200 | edge above | -46.56 to +31.66 | -28.35 to +86.49 | -0.67 to +0.08 | -0.44 to -0.04 |
| 3200 | outside | -50.67 to +40.52 | -50.37 to +86.49 | -0.67 to +0.28 | -0.44 to +0.29 |
| 3200 | distant | -50.67 to +40.52 | -50.37 to +40.80 | -0.21 to +0.28 | -0.39 to +0.29 |
| 51200 | whole | -1056.43 to +2479.02 | -1663.39 to +1383.83 | -14.05 to +40.50 | -7.06 to +15.23 |
| 51200 | wedge | -420.42 to +2479.02 | -104.20 to +768.86 | +40.50 to +40.50 | +15.23 to +15.23 |
| 51200 | edge below | -715.22 to +494.13 | -1663.39 to +1118.60 | -11.93 to +0.99 | -7.06 to -0.70 |
| 51200 | edge above | -744.91 to +506.53 | -453.65 to +1383.83 | -10.79 to +1.22 | -7.06 to -0.70 |
| 51200 | outside | -810.75 to +648.33 | -805.85 to +1383.83 | -10.79 to +4.49 | -7.06 to +4.68 |
| 51200 | distant | -810.75 to +648.33 | -805.85 to +652.82 | -3.35 to +4.49 | -6.28 to +4.68 |

At 51,200 s the raw minimum is at (44.8831, 44.8831) m. Pressure contributes −1,662.63 Pa and −n·τn contributes −0.77 Pa. The largest positive excursion is just outside at (45.2802, 46.9526) m, +1,383.83 Pa raw and −3.10 Pa filtered. Across 31,936 identical active Q8 positions above the edge, the strongest additional unloading occurs at (31.17244, 46.95256) m. There the raw departure changes from +5.43 to −0.98 Pa early and from +86.83 to −15.70 Pa late. This point would still reject a nonpositive absolute raw compression on the server. In the strip immediately above the edge, the **matched-point** filtered changes range from −0.22 to +0.38 Pa early and −3.48 to +6.13 Pa late. The filter has a tail away from the edge. The surface station's late filtered difference is +0.19 Pa. See `matched-edge.csv`, `stations.csv` and `excursions.csv`.

## What was run

* The historical footprint plugin uses one snapped rectangle for tagging, phase initialization, inventory and the prescribed-contact region. Its lower-wall extension supplies the phase along completed exterior rays. At the three interior interfaces its fine lattice uses the adjacent coarse Q1 trace. The core's existing exterior panel splitter already partitions on the finest startup lattice, including every coarser grid line.
* The measured crop has 2,750 active cells versus 1,388 before. All 1,728 squares in [−7.8125,132.8125] × [0,46.875] m have edge 1.953125 m. The distant band edge is 3.90625 m, with 499 measured support cells and 142 coarser exterior cells. Both contacts passed (444 bottom footprint cells and 162 upper). The checker rejected missing refined coverage, uniform fine spacing in the distant band, and an incorrect rectangle coordinate. Full production bounds are [28,789.0625,28,929.6875] × [0,46.875] m. The full count of approximately 553,449 (552,081 + 1,368) is a planning estimate. Read the server's actual `bp3-mesh.txt` at startup.
* At 43,264 matched lower active Q8 samples, including 8,134 wedge samples, the initialized phase matched the uniformly refined control exactly. At 25,536 distant points it matched level 4 exactly. Maximum slip-density differences relative to the reference peak were 4.06e−5 and 9.13e−5. Relative completed contact-integral differences were 1.58e−6 and 1.11e−9. Independent integration along the completed rays, followed by the consistent station mass solve, reproduced all 16 normal integrals within 0.000430 m (basal integral 12,993.65617 m).
* Physical runs used two MPI ranks and one numerical thread per rank. Every station slipped at exactly 1 nm/s on all 33 accepted clocks from 0 to 51,200 s, with 1,600 s steps. ASPECT reported 15 s wall time for the level-4 recorder, 33 s for the patched recorder, and 47 s for the final extraction's ordinary run (the startup/restart verification shared the laptop). These timings include initialization/output. The 33 public profiles in the ordinary run matched the recorder byte for byte. Replaying the supplied level-4 overlay with the extracted plugin took 16 s and agreed with the level-4 recorder to 3.73e−8 Pa in all 33 profiles. The unpatched crop with the original plugin matched the previous contact study byte for byte through step 2. Comparing clocks 0, 1,600, 3,200 and 51,200 s against the older A-long run gave identical rates, ages and slip and at most 5.30e−7 Pa traction difference.
* The extracted production and crop passed Release validation. The launcher’s step-1 fresh start and checkpoint continuation through step 3 passed the native cuts, clock, history, speed mask and checkpoint checks. Public profiles matched independent uninterrupted output byte for byte. Bottom/middle/top integrated slip densities were 1.001151, 1.004565 and 1.004503. Independent wall component errors were below 2e−17 m/s. The independent 20 m filter check gave a maximum residual of 1.16e−6 Pa.
* The positive physical runs recorded zero raw violations both inside and outside. In a separately relinked test build, only rank 1 supplied each adverse sample. Signed −5 MPa raw just inside (62.53878,46.83622) m passed with 49,999,905.273 Pa filtered. Zero at that point and −1 Pa in the endpoint wedge also passed. The independent filter-matrix column predicted the 9.06913 Pa maximum nodal difference between signed and zero inputs within 1.12e−6 Pa. Just outside at (62.57756,46.95256) m on the same segment, −5 MPa failed before projection. A mixed free/prescribed segment, disabled filter, and NaN raw also failed before projection. A finite −1e15 Pa input with negative filtered compression failed before friction. Each rejection was collective and published no frame. The unmodified old core rejected the new production parameter at input parsing. Unit tests and both layered mature fault CTests passed.
* Normal call path: the BP3 mesh criterion supplies the physical box through `PrescribedContactRegion`. The mature material owns the opt-in. Coupled Newton calls `FaultStokesCoupling::sample_bulk` for its trial velocity/pressure and again for accepted publication. The sample retains its signed resolved compression, including background, for the existing weighted Helmholtz projection. The exception requires a finite value, point membership, both prescribed endpoints and a positive resolved-traction filter length. The ordinary friction-used positivity check still precedes friction. Diagnostics reduce only counts and worst-point data on MPI and label the evaluation as trial, rejected, or accepted. The constitutive equations, projection weights and angular or rate constraints are unchanged.

## Package identities and reproduction

Baseline archive SHA-256 `0bb15dae27748bbcfcedde70799116b5f6684c063a13ae4fd395eb24e979eb5d`. New archive SHA-256 `a274aa6879b07c753b848e7d97b87891d415e1721b313a693145220e869fc36e`. The base is `5cff4b41938c872ccde6847f114936d995f81c43`; apply the included `CORE.patch` to obtain the four core source changes at `3b770593c09d2895ed1c0d1d3af61d0b2c4145b8`. The patch passed `git apply --check` on clean base files and the applied files matched the built sources byte for byte. The extracted plugin used the Release SDK in `build-6b/release`. Local tested binary SHA-256 `ad534121667ed0721c01783dfe55c523ebf20987f9f6973a21a1b4054d7a1a88`; final extracted plugin `plugins/libbp3_qd.release.so` SHA-256 `66dd34d7d6e73dbf681f79117745ae6b627faff93d9f0345f9656e950d8ddeac`.

Of 1,788 effective production entries, exactly three changed:

| Setting | Deployed | Bottom patch |
|---|---|---|
| Mesh refinement / Initial global refinement | 9 | 10 |
| Mesh refinement / BP3 historical footprint / Refine bottom contact | false | true |
| Material model / Phase field fault / Allow filtered prescribed contact closure | false | true |

The 5,776-row station table is byte-identical. Production retains the mature Newton scheme, historical integrated wall motion, 40 km deep-creep cutoff, 20 m filter, original timestep controls and first-event termination. Submit from a new run directory. The archive README gives the base-plus-patch build, plugin build and exact two-node/160-rank launch commands. Compare free rates, shear and raw/filtered traction above the 40 km cutoff at matched clocks through 86.53 years. Inspect both regional counters and the worst-point decomposition in the job log.

Local replay from the worktree root with the configured Release build and Open MPI:

```bash
set -eu
root=$PWD
r=$root/refactoring/phase-field-fault/example1/bottom-patch
old=$root/refactoring/phase-field-fault/example1/prescribed-slip/bp3-deep-creep-stampede3.zip
b=$root/build-6b/release
d=$(mktemp -d)
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake --build "$b" --target aspect.exe.release -j3
ctest --test-dir "$b" -R '^(unit_tests|layered_fault_traction_step|layered_moving_fault)$' --output-on-failure
git diff --binary 5cff4b419..3b770593c >"$d/CORE.patch"
python3 benchmarks/bp3_qd_thrust/stampede3/package.py "$d/rebuilt.zip" \
  --core-revision 5cff4b41938c872ccde6847f114936d995f81c43 --core-patch "$d/CORE.patch"
cmp "$d/rebuilt.zip" "$r/bp3-deep-creep-stampede3-bottom-patch.zip"
unzip -q "$d/rebuilt.zip" -d "$d"
cd "$d/bp3"
cmake -S plugins -B plugins -DCMAKE_BUILD_TYPE=Release -DAspect_DIR="$b"
cmake --build plugins -j3
mpiexec -n 2 ./plugins/aspect-release crop.prm >ordinary.log 2>&1
mv crop-output ordinary-output
python3 "$r/build_probe.py" "$b" "$d/probe"
mpiexec -n 2 "$d/probe/aspect-release" crop.prm >observed.log 2>&1
for p in ordinary-output/fault-profile-*.txt; do cmp "$p" "crop-output/${p##*/}"; done
cp "$r/control.prm" level4.prm
mpiexec -n 2 "$d/probe/aspect-release" level4.prm >level4.log 2>&1
python3 "$r/check_closure.py" "$d/closure" "$PWD" "$d/probe/aspect-release"
python3 "$r/deployment.py" "$PWD" "$old" "$d/check" "$PWD/crop-output"
python3 tools/check_historical.py "$d/check/restart/historical-output" --through-step 3
python3 "$r/measure.py" level4-output crop-output "$root/build-bottom-compression/A-fine/output" "$d/results"
```

The last command plots `results/contact.png` and writes the three CSVs. It uses the archived intermediate uniform-grid Q8 measurements from the preceding bottom-compression experiment. To regenerate that comparison with the same recorder, include `level4.prm` in a new local input, override the global level to 5, end time to 3,200 s and output directory to `uniform-output`, then run the same two-rank probe and pass that output as argument three. The recorder and the point perturbation are qualification tools outside the deployable archive.
