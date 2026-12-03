# Example 2 granite specimen through accepted step 2363

**Right.** The 0.01 m/s leading edge slowed before it reached the taper. Transit over 93.75 mm increased from 71.22 µs on strips 24→27 to 109.77 µs on 28→31. The corresponding outward speed fell from 1,316 to 854 m/s. The five successive transit estimates were 71.22, 77.09, 86.67, 94.92 and 109.77 µs. The first and last windows have no strip in common. Their timing bounds were [71.04, 71.33] and [109.62, 109.86] µs.

**Left.** The same leading edge slowed after an earlier acceleration. Transit grew from 70.47 µs on strips 13→10 to 116.58 µs on 9→6, corresponding to 1,330 and 804 m/s. The five estimates were 70.47, 78.11, 87.68, 100.13 and 116.58 µs, with disjoint first and last windows and timing bounds of [70.42, 70.70] and [116.58, 116.82] µs. Each sequence describes one spatial trend because successive windows share strips. The bounds describe midpoint sampling resolution on this trajectory.

## Matched comparisons

All four fronts traversed the following two 93.75 mm spans. Both branches use outward distance from strip 19. The earlier span covers 156.25–250.00 mm and the later span covers 218.75–312.50 mm, ending at the farthest distance reached by all four. Each cell gives the interpolated transit, its bracketing range in µs, and the outward speed in m/s. The two spans overlap by 31.25 mm. They cover the start of the sustained late slowdown on the right and include the left leading edge's transition to slowdown.

| Branch | Threshold (m/s) | Earlier span | Later span | Farthest arrival by step 2363 (strip, centre, time) |
|---|---:|---|---|---|
| Right | 0.01 | 24→27 · 71.22 [71.04, 71.33] · 1,316 | 26→29 · 86.67 [86.60, 86.85] · 1,082 | 31 · 0.984375 m · 100.057260 ms |
| Right | 0.1 | 24→27 · 78.99 [78.86, 79.08] · 1,187 | 26→29 · 103.32 [103.20, 103.42] · 907 | 29 · 0.921875 m · 100.065283 ms |
| Left | 0.01 | 14→11 · 73.93 [73.44, 74.14] · 1,268 | 12→9 · 78.11 [78.01, 78.25] · 1,200 | 6 · 0.203125 m · 100.073137 ms |
| Left | 0.1 | 14→11 · 72.23 [72.10, 72.36] · 1,298 | 12→9 · 91.82 [91.62, 91.89] · 1,021 | 8 · 0.265625 m · 100.079245 ms |

Moving the earlier comparison inward to 93.75–187.50 mm gives two disjoint spans at both thresholds. At 0.1 m/s, right 22→25 took 63.14 [63.04, 63.31] µs (1,485 m/s) and left 16→13 took 59.05 [58.90, 59.15] µs (1,588 m/s). Both are faster than their respective later spans in the table. At 0.01 m/s, those same early spans took 94.87 [93.22, 96.23] µs (988 m/s) and 96.30 [95.81, 99.57] µs (974 m/s). The leading edge accelerated between the inner and outer slowdowns. Fitting a single speed change from nucleation would obscure this reversal.

At the outermost distance reached on both sides by the 0.01 m/s edge (281.25–375.00 mm), right 28→31 took 109.77 µs (854 m/s) and left 10→7 took 100.13 [99.99, 100.22] µs (936 m/s). The left leading edge then reached one additional centre, 406.25 mm from strip 19. The left 0.1 m/s front also reached one centre farther than the right. Its last window, 11→8, took 105.91 [105.69, 105.99] µs (885 m/s). On the right, the last 0.01 m/s arrival was 15.625 mm before the taper at 1.000 m. The last formed centre was strip 35 at 1.109375 m.

## History and resolution

The input comprises all 48 original strip rows at each accepted endpoint from initialization to 100.086548638 ms. The last signed rate belongs to the midpoint at 100.086522018 ms. The original calculation used two MPI ranks and one numerical thread per rank. Postprocessing used one Python process and one BLAS thread.

The upstream profile reader loads Newton steps 0–31, the 50 ms parent continuation at 32–52, the accelerating Newton run at 53–209 and the production continuation at 207–1562. Matching steps 207–209 had identical clocks, IDs, positions, formation flags and angles. Rates, ages and slips agreed within the reader's relative tolerance of 1e−12 with zero absolute floor. The largest absolute rate discrepancy was 5.14e−16 m/s. Stage1 steps 1560–1562 matched the production CSVs byte for byte. The step-1943 restart resumed at 1944. Each physical interval was counted once. All 2,363 accepted intervals are present, with no missing frames or strip rows.

For each formed strip, the calculation brackets the first upward crossing of the **signed positive** rate using adjacent solved interval midpoints. Linear interpolation uses the rates at both bracket ends. Strip 19 first crossed 0.01 m/s between the midpoints of steps 169 and 170 (99.725196 ms interpolated). Strips 18 and 20 crossed 2.49 and 7.11 µs later, respectively, within two local sample spacings of strip 19. The brackets for 19 and 18 touch. The short delays near nucleation motivate using windows farther out for the comparison.

Arrival times increase outward on both branches at both thresholds. Each newly crossing strip had its inward neighbor above the threshold at the first above-threshold sample. There were no skipped strips, isolated arrivals, missing-data arrivals or already-above starts. Of the 96 strip–threshold pairs, 48 had bracketed first arrivals, 24 formed-strip rates never reached the threshold, and 24 pairs belonged to unformed strips 36–47. Of 62 candidate windows, 38 were complete and resolved. The remaining 24 lacked a crossing by the cutoff.

For each four-centre window the outward speed is the recorded distance divided by the interpolated transit time. With endpoint arrival brackets [Lᵢ,Uᵢ] and [Lⱼ,Uⱼ], the transit bounds are [Lⱼ−Uᵢ, Uⱼ−Lᵢ]. Reciprocating the bounds gives the speed limits in the window CSV. A nonpositive lower transit would leave the speed unresolved. A separate decimal-arithmetic read of the source rows verified all 48 interpolated crossings, 38 speeds, transit bounds and incomplete-window classifications.

Each threshold tracks a first arrival of rapid slip on a formed strip. At the cutoff the largest local slip rate was 0.945 m/s on strip 29 while the 0.01 m/s edge had already reached strip 31. Phase-field contours measure fault extension independently. The evidence through step 2363 resolves late leading-edge slowdown on both branches. Further reach or arrest requires later accepted samples.

## Figure and reproduction

Figure caption. The first panel shows first upward crossings of the two signed slip-rate thresholds against strip centre, with vertical bars spanning the two bracketing midpoint clocks. The shaded region extends from the start of the right taper to the last formed centre. The second panel shows speed across four consecutive centres against the distance of the window midpoint from strip 19. Bars propagate the arrival brackets to speed. Some bars are smaller than the markers.

```text
refactoring/phase-field-fault/example2/front-speed-2363/front-speed.png
refactoring/phase-field-fault/example2/front-speed-2363/arrivals.csv
refactoring/phase-field-fault/example2/front-speed-2363/windows.csv
```

From the refactor worktree root, regenerate both CSVs and the figure with

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-front-speed-plot python3 refactoring/phase-field-fault/example2/front-speed-2363/analyze.py
```
