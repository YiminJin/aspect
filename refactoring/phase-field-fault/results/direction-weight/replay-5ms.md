# Loaded-remesh direction replay at 5 ms

Imposing identical plane choices removed the accepted stress discrepancy on one and two MPI ranks. Imposing the other build’s choices inside either executable reproduced it. These results isolate the selected plane trajectory as the cause of the first-step stress difference. The controls use the original stress tolerance and reference outputs.

## Distance from the local score maximum

Each row holds the decision field, mapped native quadrature, accepted age, midpoint duration, and pressure fixed. Both angles are scored on that same field. For each trial β, the independent calculation solves the signed full-strip rate-and-state equation by 200 bisections, then sums the squared excess traction point by point using the locked fraction calculated from phase. Score loss is S(β*) − S(β). A smaller loss means a better local choice on that field.

The objective uses 64 decimal digits. A concave three-point interpolation around the two proposals refines the peak with half-widths of 0.01, 1e−4, 1e−6, 1e−9, 1e−12 and 1e−14 rad. The last refinement moved each estimate by less than 1e−20 rad. Evaluations at β* ± 1e−14 rad gave strictly lower scores on every captured field. This is a local peak check within the chosen search sector.

Call 3 installed the angles accepted at 5 ms. Call 4 evaluated the same captured quadrature field byte for byte and kept the map. Distances below are in nanoradians. Losses are in units of 10⁻¹⁵ Pa² m². “Old field” is the baseline midpoint field and “new field” is the repaired solver’s midpoint field.

| Ranks | Strip | Field | Peak angle (rad) | Old distance (nrad) | New distance (nrad) | Old loss | New loss |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 13 | old | -0.522375496407 | 2.987 | 80.469 | 0.03368 | 24.45 |
| 1 | 13 | new | -0.522375496580 | 3.160 | 80.296 | 0.0377 | 24.34 |
| 1 | 14 | old | -0.490475424933 | 16.915 | 1.316 | 0.9548 | 0.005782 |
| 1 | 14 | new | -0.490475425130 | 16.717 | 1.514 | 0.9327 | 0.007647 |
| 1 | 15 | old | -0.482973833637 | 48.340 | 15.727 | 2.284 | 0.2418 |
| 1 | 15 | new | -0.482973833531 | 48.234 | 15.622 | 2.274 | 0.2385 |
| 1 | 16 | old | -0.485436782284 | 48.615 | 68.188 | 0.2356 | 0.4634 |
| 1 | 16 | new | -0.485436782093 | 48.806 | 67.997 | 0.2374 | 0.4609 |
| 2 | 13 | old | -0.522375496566 | 36.667 | 32.581 | 5.076 | 4.008 |
| 2 | 13 | new | -0.522375497223 | 37.324 | 31.924 | 5.26 | 3.848 |
| 2 | 14 | old | -0.490475424846 | 1.229 | 20.851 | 0.005044 | 1.451 |
| 2 | 14 | new | -0.490475425134 | 1.518 | 20.563 | 0.007686 | 1.411 |
| 2 | 15 | old | -0.482973833553 | 37.124 | 10.605 | 1.347 | 0.1099 |
| 2 | 15 | new | -0.482973833204 | 37.474 | 10.255 | 1.373 | 0.1028 |
| 2 | 16 | old | -0.485436782276 | 78.120 | 44.911 | 0.6083 | 0.201 |
| 2 | 16 | new | -0.485436781831 | 78.566 | 44.466 | 0.6152 | 0.1971 |

The CSV includes all three updating calls for both rank layouts. Its units are radians and Pa² m², and it includes the two proposed angles, peak, peak score, absolute distances, score losses and local curvature. The repaired angle is closer for strips 14 and 15 on one rank, and for strips 13, 15 and 16 on two ranks. Both captured fields give the same ordering within each rank layout.

```text
refactoring/phase-field-fault/results/direction-weight/local-peaks.csv
```

## Imposed-plane counterfactual

The scratch builds use the old selector and moment function from `d9364255` and the repaired version from `864b03ef7`, respectively. Both run their normal FE assembly, strip root, direction search and update gate. At the return from each selection call, a scratch hook installs the recorded outgoing map and signals a change exactly when the imposed map differs from the incoming one. Incoming angles, eligibility and all 18 installed angles are checked on each rank. This includes strip 17. The schedule comes from the next call’s observed incoming angles and the last accepted section table. Calls 1–3 change the map and call 4 retains it.

Both schedules start from byte-identical physical parents at each rank count. Each schedule used in both executables gives byte-identical captured stage inputs at every decision call and byte-identical 5 ms endpoint field, point, section, pressure and balance CSVs, also matching that schedule’s original unforced run. Each pair passed the existing physical comparison, including the DG stress bound of 1e−12 Pa + 1e−7 |reference stress|.

| MPI ranks | Common old schedule, xx[8] in both builds (Pa) | Common new schedule, xx[8] in both builds (Pa) | Across builds at fixed schedule (Pa) | Switching schedules within either build (Pa) |
|---:|---:|---:|---:|---:|
| 1 | 2.9083436205302711 | 2.9083440746015201 | 0 | +4.54071e−7 |
| 2 | 2.9083434044066983 | 2.9083437076665213 | 0 | +3.03260e−7 |

The schedule switch alone reproduces the original comparator’s first failed row on both layouts, cell `25_0:`, DG xx stress component 4, coefficient 8. Its allowance is 2.9084e−7 Pa. The imposed map varied all eligible strips together, so the attribution applies to their combined effect at 5 ms.

## Reproduction

Use the preserved native captures and ordinary old/new outputs from the direction-weight report. The following commands run from the worktree root, with one thread per MPI rank. Use a fresh work directory for the replay. The original run used `build-direction-replay`. Only the two private executables contain the imposition hook.

```sh
source build-pressure-velocity/env-bulk.sh
d=refactoring/phase-field-fault/results/direction-weight
pin=build-direction-weight
out=$PWD/build-direction-replay-repeat
mkdir "$out"
python3 -B "$d/local_peaks.py" "$pin" "$out/local-peaks.csv"
python3 -B "$d/capture.py" build-maxwell-curve/release "$out/base" --baseline --impose
python3 -B "$d/capture.py" build-maxwell-curve/release "$out/new" --impose
python3 -B "$d/imposed_replay.py" "$pin" "$out" "$mpi"
```
