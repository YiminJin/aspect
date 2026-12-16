# Stage 15F morning review · Nonuniform sliding on a solved frozen section

**Ordinary ASPECT reproduces the independently solved stationary problem on both prescribed grids.** There is substantial spatial sensitivity. A correctly converged midpoint can also miss rapid slip. The strip is qualified for the finite-grid verification experiment only. No acceptance rule, tolerance, default input or growth law changed.

| Decision | Evidence | Recommendation |
|---|---|---|
| Transfer and hold | Both obstacles pass, both shear terms balance, no hold corrections. Native variation ≤ 5.43 × 10⁻¹⁹. | Use the matched Q4 section on this aligned slab. Preserve the original wide data. |
| Nonuniform stationary mechanics | 1,144 accepted steps in eight ordinary paths. Worst cumulative work discrepancy from the same-clock mixed equations 8.09 × 10⁻⁹ J/m. | Accept the implementation on these grids at fixed phase. |
| Spatial accuracy | Doubling both directions changes work by 7.13% and 10.06% and peak weakening slip by 21%. | Resolve the normal profile and along-strike sampling further before extrapolating. |
| Time control | The two-step reversal misses 99.98% of travel. In 2D six stations exceed the endpoint screen at a midpoint-accepted step. | Keep the warning in shadow mode. Test a combined rejection and onset-resolution rule before changing acceptance. |
| Phase release | On the first D/16 step 336 coarse and 1,264 fine rows already favor increasing damage. | Begin with one controlled, re-equilibrated increment and the original obstacle. Autonomous growth and general geometry remain open. |

Local commits are `9ca4b625f` for the MPI probe, `f14202b5d` for temporal accuracy, `7996d3d62` for the stationary candidate, `97c00f962` for the independent operator and measured paths, and `9bded7321` for the hold investigation. The review and guide follow in the documentation commit. No push, cluster submission or manuscript edit.

## 1 · Temporal accuracy

The 15E wall regression remains valid as an algebraic test. The original linked driver solves the section and calls the shared signed return and history update. The separate linked wall replay uses the same C++ return at fixed-wall compliance S. Neither runs ASPECT's time controller on the reversal. The accuracy test specifies linear wall motion, restarts the ODE at the turn, and uses instantaneous signed inversion for a continuous reference. The 8192-split result is within 0.00274 J/m² of that reference. The two-step result gives 2.07624 J/m² versus 10848.43976 J/m².

The endpoint pilot recovered 207.952154 of 207.971387 µm with 975 acceptances and 46 rejections. Doubling used 3057 local returns versus 1021, with work errors −0.707 and −0.942 J/m² respectively. Both can miss small near-onset ramps. An endpoint inversion is a diagnostic at an already computed state. Retry from the accepted parent with a bounded reduction. An overshot speed can collapse the next proposed duration. Keep signed midpoint advancement and positive travel.

The separate derivation gives the scalar controls, timing convention, errors and figure. The second file gives the 2D call path, discrete equations, compliance proof, weak tests, hold discrepancy and units.

```text
refactoring/phase-field-fault/results/overnight-matched-sliding/REVERSAL.md
refactoring/phase-field-fault/results/overnight-matched-sliding/FORMULATION.md
```

## 2 · Establish the reference before sliding

For x × y grids of 8 × 32 and 16 × 64, the integrated donors require wall offsets 1.117618628 and 1.117583323 mm respectively. Each starts with signed slip and travel 48.44761593 µm and age 1 s. The original Q4 reaction and its slopes are preserved. The independent 2D normalized obstacle defects against both the previous and the current phase are at most 1.04 × 10⁻¹³. The minimum re-integrated section row is −3.17 × 10⁻¹¹ J/m² or greater. No phase repair was used.

| Grid | Independent max normal / strike load (m) | ASPECT initial free norm (m) | c / upper / largest eigenvalue (µm/MPa) | Weakening bound | Peak locked (MPa) |
|---|---:|---:|---:|---:|---:|
| 8 × 32 | 7.36e−20 / 2.69e−21 | 6.32e−19 | .727872 / .849628 / .836130 | .594739 | 56.228341 |
| 16 × 64 | 3.30e−20 / 1.06e−21 | 7.10e−19 | .727544 / .849652 / .845473 | .594756 | 56.375007 |

The Q8×4 and Q8×8 shear Gram matrices agree to 2.50 × 10⁻¹⁵ relative to their largest entry. Both positive-weight bounds are below one. Doubling the prescribed compression deliberately fails the integrated bound. The 15E linked controls passed ten fixtures, 36 increments and eight rank comparisons, including the added partition with only intact material on one rank.

Two fresh four-step holds advance age to 1.0009765625 s with zero displacement and zero reported slip, travel or phase change. Maximum speed is 1.33 × 10⁻⁴⁴ m/s or less. The native point state is preserved to arithmetic precision. A 55-digit check explains the observed one-ulp stresses, alternating shear and tiny absolute-history accumulation. There is no claim of bitwise stationarity at every point over arbitrary hold lengths.

## 3 · Ordinary ASPECT compared with independent mixed solves

All eight paths below run from transfer to 13D = 0.0126953125 s without a preceding hold. D = 1/1024 s. The clocks D/4, D/8 and D/16 correspond to 244.140625, 122.0703125 and 61.03515625 µs. No main-path veto or backtrack occurred. Work is per out-of-plane metre. Slip is the peak absolute signed increment since transfer. The maximum additional travel agrees at the shown precision. The velocity columns separate the midpoint maximum from the instantaneous endpoint maximum, in µm/s.

| Grid | a | Steps/D | ASPECT work | Mixed work | Slip (µm) | Min final age (s) | Mid / end peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 × 32 | .0137 | 4 | .468397894 | .468397894 | .079462 | .935707 | 47.43 / 47.60 |
| | .0137 | 8 | .474153329 | .474153329 | .080426 | .934809 | 47.51 / 47.60 |
| | .0137 | 16 | .476070821 | .476070821 | .080746 | .934512 | 47.55 / 47.60 |
| 16 × 64 | .0137 | 16 | .510006933 | .510006933 | .093613 | .922626 | 55.23 / 55.29 |
| 8 × 32 | .009 | 4 | 2.228267260 | 2.228267260 | .427821 | .661829 | 309.98 / 320.91 |
| | .009 | 8 | 2.256903203 | 2.256903211 | .433090 | .658372 | 314.93 / 320.52 |
| | .009 | 16 | 2.269290750 | 2.269290751 | .435359 | .656889 | 317.59 / 320.42 |
| 16 × 64 | .009 | 16 | 2.497643528 | 2.497643530 | .526777 | .599906 | 388.10 / 392.27 |

Endpoint peaks occur at 8D. The largest midpoint rates at D/16 occur at 8.03125D. Peak final slip is sampled at x ≈ .487292 and .512708 m on the coarse grid, .493646 and .506354 m on the fine grid. The maximum coordinate mismatch is 1.12 × 10⁻¹⁶ m. Independent station-by-station differences over all eight trajectories stay below 2.30 × 10⁻⁹ µm for slip and travel, 1.55 × 10⁻⁹ s for age, .119 Pa for endpoint resistance, .164 Pa for native stress, 9.26 × 10⁻¹³ for absolute shear, and 3.83 × 10⁻⁶ and 2.03 × 10⁻⁵ µm/s for midpoint and endpoint rate respectively. Single-interval work differs by at most 1.64 × 10⁻⁹ J/m.

| Independent test on actual fields | Maximum | Production check or scale |
|---|---:|---:|
| Original midpoint free norm | 9.68e−14 | 1e−13 |
| Endpoint free norm | 3.86e−13 | 2e−12 |
| All continuity rows including datum test | 2.48e−19 m² | zero prescribed divergence |
| Difference between independently computed and reported midpoint norm | 7.68e−17 | 1e−13 |
| Inventory from binary64 native fields | 5.43e−20 m | 1e−18 m |
| Full storage / body work discrepancy | 3.08e−9 / 3.53e−12 J/m | relative to transfer / per step |
| Body work less storage increment and area dissipation | 3.78e−8 J/m | 1e−5 J/m |

The maximum final linear correction residual after any polishing is 7.87 × 10⁻¹³ relative in the reported condensed free rows (limit 8 × 10⁻¹³). The largest native wide inventory defect was 4.95 × 10⁻³⁷ m or less. The wide area-to-line work discrepancy was below 1.8 × 10⁻³⁰ J/m. Independent subtraction of binary64 native fields gives 1.06 × 10⁻¹⁴ J/m or less. The largest mismatch in the independently reduced station equations on ASPECT fields is 8.63 × 10⁻¹⁴ m. The mixed reference solves those equations to under 2 × 10⁻¹⁸ m. Comparing the original free residual to the configured norm gives the relevant solver test. Individual stress differences in Pa use a different scale.

![Measured slip, reconstructed endpoint speeds, work and frozen phase response.](sliding.png)

*Top panels use the ordinary D/16 histories. In the work panel open circles are ASPECT runs, and the lines extend the independent mixed calculation to D/64. The lower right shows the largest negative part of the dimensionless phase rows in each cell at 9D. All physical locations are in metres.*

### What converges

Relative to the finer work, D/4 → D/8 changes the coarse strengthening and weakening results by 1.214% and 1.269%. D/8 → D/16 gives .403% and .546%. The D/16 → D/64 mixed work differences are .137% and .205% on the small grid and .137% and .199% on the large grid. The 1% target applies to reporting. Matched endpoints do not remove the local rate sensitivity. In weakening, D/8 versus D/16 gives a maximum endpoint-rate difference of .099 µm/s and a maximum difference of 15.49 µm/s between rates averaged over the same intervals.

| Mixed grid at D/16 | Work for .0137 (J/m) | Work for .009 (J/m) |
|---|---:|---:|
| 8 × 32 | .476071 | 2.269291 |
| 16 × 32 | .467926 | 2.231952 |
| 8 × 64 | .518928 | 2.542810 |
| 16 × 64 | .510007 | 2.497644 |

Doubling x alone changes work by −1.71% and −1.65%. Doubling y alone changes it by +9.00% and +12.05%. Normal refinement changes both the transverse donor and bulk resolution. Tangential refinement changes both station positions and the bulk basis. These four calculations isolate directions, without identifying a unique source within either direction.

## 4 · Detect a dangerous accepted step

The maximum midpoint and endpoint travel ratios on the eight requested paths were .07568 and .07835. No warning fired. A shorter weakening run with a ceiling D exposed the difference. At 8D ASPECT accepted a midpoint ratio .110630. The endpoint reconstruction gave .320269, warning at six stations between x = .470346 and .529654 m. The following full step to 9D was rejected by the original midpoint rule at .281543. ASPECT retried at .000780438014 s and finished the interval with .000196124486 s. That later retry leaves the earlier error in the parent.

The second ordinary run uses ASPECT's existing function timestep plugin to cap proposals at D/2 from 7D. Every accepted field up to 7D matches exactly. It gives zero warnings or rejections and uses 29 full solves versus 28 for the first path, including projection. The experimental screen never overrides acceptance.

| Clock | Work at 8D / 9D (J/m) | Slip at 8D / 9D (µm) |
|---|---:|---:|
| ASPECT, D ceiling | .627193 / 2.108868 | .124731 / .405949 |
| ASPECT, D/2 after 7D | .713186 / 2.178360 | .141322 / .418603 |
| Mixed, D/64 after the common coarse history | .745706 / 2.204381 | .147565 / .423286 |
| Mixed, D/64 throughout | .759646 / 2.215730 | .150297 / .425411 |

The 8D error against the same-history comparison falls from 15.9% to 4.4% in work. Halving helps and still leaves a measurable error. The current ASPECT Fault RSF check uses the completed station midpoint rates and the configured .25 travel budget. The strip input disables the optional log-age limit. The .2 log-age test belongs to the separate scalar pilots. The warning here uses the inventory and endpoint age after acceptance in postprocessing. A new rejection policy would require independent onset tests, bounded recovery from the immutable parent and cost at matched physical accuracy.

## 5 · Where freezing matters

At the first loaded D/16 endpoint the minimum row divided by K_f Δx Δr/9 is −.010849 on 8 × 32 and −.011074 on 16 × 64. At the common physical time D/4 it is −.043587 on all three coarse clocks. The holds give zero releasing rows. The immediate response is consistent with the marginal initial obstacle and persists under refinement.

| Weakening path | Scaled minimum at 8D | At 9D | At 13D | Releasing rows at 9D / 13D |
|---|---:|---:|---:|---:|
| 8 × 32, D/4 | −.860167 | −.878266 | −.023035 | 336 / 536 |
| 8 × 32, D/8 | −.860254 | −.878334 | −.023327 | 336 / 536 |
| 8 × 32, D/16 | −.860275 | −.878351 | −.023453 | 336 / 536 |
| 16 × 64, D/16 | −.884233 | −.911144 | −.035409 | 1284 / 1884 |

The largest release is near x = .5 m, r = 0. At 9D the negative rows occur across all columns, in normal cells 13–18 on the small mesh and 27–36 on the large one. On the fine weakening grid, for example, cell (8,31), local Bernstein index (0,2), gives −2.96596 J/m. The independent line minimum is −143.482 J/m². A per-cut sign count cannot stand in for these 2D area tests. No intact coefficient released. The count can rise during unloading as weaker negative rows spread. At 13D 520 of the 536 coarse and 1840 of the 1884 fine weakening rows remain below −10⁻⁶ in scaled units. The minimum is also clock sensitive at unloading. Strengthening gives −.004521, −.004576 and −.004594 on the three coarse clocks and −.006420 on the fine grid.

Complex differentiation of the full 2D potential against a discontinuous tensor test reproduces the row action to 8.63 × 10⁻¹³ J/m at the selected endpoints. Replacing t−fₑ by t alone changes 624 coarse weakening classifications at 8D and 2604 fine ones at 9D.

**Before a controlled update**, use an independently specified incremental problem with dₙ as the irreversibility obstacle. First verify the phase derivative and the coupled response at fixed parent, including the intact limit and face terms. Specify how the evolving local compliance enters stage work and endpoint equilibrium. Compare one small constrained update and a refined replay against independent 2D rows, including KKT reactions, old and new storage, fracture energy, slip work, both travel histories and rollback. Use the first loaded interval. The frozen calculation supplies a driving direction only. It cannot decide the damage increment, propagation criterion, tip treatment or a moving-fault model.

## 6 · Rejection, restart, cost and safeguards

* A test-only veto rejected the full ASPECT step ending at 6D. Retrying from 5.75D at D/8 gave the same 33 accepted steps as the clean continuation through 7D. All four record files match byte for byte, including the initial snapshot. The rejected path used 53 corrections and 87 full solves versus 51 and 84. Both ended at .042280876513 J/m. The rejected proposals in this control and the short weakening run are retained in the rejections table.
* The serial 8D checkpoint of the small strengthening run resumed on two ranks. All 20 remaining endpoints matched by physical cell and station. Maximum differences were zero in phase, 1.89 × 10⁻¹⁵ s in age, 6.78 × 10⁻²¹ m in both counters, 3.29 × 10⁻⁶ Pa in stress, 9.17 × 10⁻¹⁸ in signed shear, 1.59 × 10⁻¹⁷ in absolute shear and 1.11 × 10⁻¹⁴ J/m in cumulative work.
* Ten invalid strip inputs failed before publication. Changes of 10⁻²⁴ to the current phase or previous obstacle failed the checkpoint identity. A reordered rule also failed on resume. Fresh controls rejected changed coordinates, changed weights, reordered or missing samples, incompatible calibration, partial contact and an excessive weakening bound.
* Both builds passed all 3592 assertions in 89 unit cases. Four sharp negative controls passed. The existing 30° run, two-rank continuation, continuation of the earlier archive and all seven initial exports agree byte for byte with the earlier sharp case. Each sharp run retains one rejection. Work is 3.14104075132 J/m. No stored baseline was updated.

| Grid, a, clock | Steps | Corrections / full solves | Refinement solves | Elapsed / CPU (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| 8 × 32, .0137, D/4 | 52 | 72 / 124 | 7 | 89 / 62 | 326 |
| 8 × 32, .0137, D/8 | 104 | 131 / 235 | 13 | 226 / 104 | 307 |
| 8 × 32, .0137, D/16 | 208 | 235 / 443 | 15 | 690 / 300 | 307 |
| 16 × 64, .0137, D/16 | 208 | 230 / 438 | 72 | 2585 / 869 | 647 |
| 8 × 32, .009, D/4 | 52 | 76 / 128 | 9 | 213 / 59 | 307 |
| 8 × 32, .009, D/8 | 104 | 133 / 237 | 14 | 364 / 111 | 306 |
| 8 × 32, .009, D/16 | 208 | 248 / 456 | 15 | 707 / 384 | 307 |
| 16 × 64, .009, D/16 | 208 | 245 / 453 | 90 | 2502 / 899 | 638 |

Full solves include the continuity projection for each attempt and each prescribed Newton correction. UMFPACK factorizations equal the full solve counts here. Refinement counts are residual polishes with the existing factors. This path uses a direct solver. Across 13D, the fine paths have similar correction counts to the coarse D/16 paths with more residual polishing. The study used one local rank for each main path, two for repartition and the MPI checks, one numerical thread per rank and at most four workers total. Several ASPECT processes shared CPU 0 on this Core Ultra 7 165H host, including the two ranks during the strip restart. Elapsed times include contention and accepted diagnostics. CPU and maximum child RSS include validation. These costs characterize a verification run, without a parallel scaling claim. The MPI continuation took 260 s elapsed and 21 s CPU.

## Reproduce or inspect

Run the complete replay from the root. It chooses a fresh directory and builds the comparison revision from a read-only git archive. A first argument can instead name an existing verified sharp-plugin directory at the reviewed revision with the serial output, continued output and first-interval exports. I used the existing control and ran the script's checks in overlapping groups. The script lists them sequentially for reproduction. The optional supplied reference scripts are read only if present. They never populate an ASPECT state.

```bash
t=refactoring/phase-field-fault/results/overnight-matched-sliding
bash "$t/verify.sh"
```

With the retained comparison, the corresponding command is

```bash
bash refactoring/phase-field-fault/results/overnight-matched-sliding/verify.sh build-15e-5cd784c07/plugin
```

To redraw the two figures alone from the committed tables, run

```bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python3 refactoring/phase-field-fault/results/overnight-matched-sliding/figures.py
```

**Provenance.** Reviewed commit `626901131cf05f00be1ee7b8bbdce001520a78aa` on `experiment/nodal-cohesive-friction`. No tracked changes at entry. The original 156 untracked entries including the request and both pilots were preserved. SHA256 digests in order for the starting porcelain status with all untracked paths, assignment, reversal companion and strip companion follow.

```text
c3205b0b7dd51aeeb1d0fbf1b106e81676be22fd36e7bbbe7ccaa59075c72e90
78e1ae9f7fc81f39d0854a5bb53f04a8536bf6a2d0412ea88a5786b8e96ffbff
9f142e18571fbae1caff6e49b4fa15d198e9a7d070ffb8477fd12f3f65e0ff32
b5552df89a9a575d6a46ed3549df8e40300c916eede82d9a61d6167069e2e5cb
```

**Build identity.** ASPECT 3.1.0, GCC 12.4.0, deal.II 9.6.2 (6890ca740b, 32-bit indices), Trilinos 14.2.0, Open MPI 5.0.6, libquadmath, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. Release with unity sources, precompiled headers, `-O1 -fno-unroll-loops -fno-unroll-all-loops`. The first fresh build began on the reviewed tree, then rebuilt the edited sources. It retained the original revision in the banner. A separate empty-directory build on `7996d3d62` reproduced all four accepted-record files of the 52-step 8 × 32 strengthening run, both wide donors and all scalar C++ returns byte for byte. It took 551.79 s including the two plugin builds, one compiler worker. SHA256 for the working and clean executables respectively follow.

```text
14afbeac5ffad2432f35498e5bf9c8e289b361e7519a21cba1194e1553b92405
01f83af6f74006876d922edc66616e9867cbfbd7b8245fb54be0014fc3357d90
```

The actual working, clean replay and read-only sharp comparison locations are

```text
build-15f-626901131
build-15f-626901131/replay
build-15e-5cd784c07/plugin
```

The fresh build and test commands are collected in the replay script. The strip control examples below use the script's environment, a built Release executable and plugin and generated fixtures. Each case requires a fresh destination. Changing the direct effect selects strengthening or weakening without editing the solver. The independent operator test must pass before the weakening replay.

```bash
python3 "$t/mixed.py" "$r/input" "$r/data"
python3 "$t/run.py" "$r" coarse4 --save
python3 "$t/run.py" "$r" resumed --ranks 2 --restart coarse4
python3 "$t/run.py" "$r" weak16 --a .009 --split 16
python3 "$t/run.py" "$r" short --split 1 --a .009 --end 9 --exports
python3 "$t/run.py" "$r" flagged --split 1 --a .009 --end 9 --split-after 7
```

After all cases exist, the following commands rerun the audit and plot generation. The independent scalar and mixed tables also reproduced with freshly generated donors after excluding timings. The checkout formatter produced no C++ differences on the changed files.

```bash
python3 "$t/verify_strip.py" "$r"
python3 "$t/figures.py" "$r"
git diff --check 626901131
```

**Data conventions.** The runs table gives measured costs, limits and solver outcomes. The errors table gives absolute maxima over all accepted times, points and stations. Columns starting with `ref_` compare to the independent mixed solution on the actual accepted clock. Other columns test the physical records directly. The transfer table evaluates both obstacles. The operators and reduced tables include cross refinements. The temporal table compares endpoint quantities at the same time and midpoint rates averaged over the same interval. The intervals table carries individual work increments, accepted step sizes and shadow counts. The stations table uses physical x, with slip and travel relative to transfer. The obstacle table reports raw and scaled minima, zero-based Bernstein indices and releasing counts. In the residual archive each key gives the complete scaled matrices at 4, 8, 9 and 13D with rows 3j+b and columns 3i+a. Drop only the first and last matrix rows for the constrained test. The runs called coarse and fine16 have a = .0137. The weak runs have a = .009. The suffix gives the number of steps per D, with weakFine also at 16.

Within the scratch directory every run retains its input, validation log, run log, cost and accepted output. The observer uses native-endian binary64 snapshots for inspection. The immutable parent, station moments and authoritative archive retain the existing wide precision. The binary records are local verification products. The provider reads only the ordered wide fixture. Replaying the same physical reference is required on restart.
