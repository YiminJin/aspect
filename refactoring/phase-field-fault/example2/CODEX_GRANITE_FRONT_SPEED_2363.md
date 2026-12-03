# Example 2 — Did the leading edge of the granite slip pulse slow down?

Use the saved 48-strip granite histories through accepted step 2363 inclusive. Measure the outward speed of the 0.01 and 0.1 m/s slip-rate fronts on both sides of the nucleation region. This is postprocessing only. If a simulation is running, leave it running undisturbed. Read completed output through 2363 and write analysis products in a separate Example 2 results directory.

## Reconstruct arrivals

1. Read the original all-strip files (`granite-strips-*.csv` or the equivalent full history). Include the accepted parent history before step 207 since strip 19 was already above 0.01 m/s at that checkpoint. Reuse the existing reader and plot script where possible. Match restart overlaps by accepted time and step, verify the duplicate rows agree, and count each interval once. Record missing frames. The trajectory summary and heat-map image cannot recover all strip rates.
2. Use the signed rate in m/s on formed strips. This event slips in the positive direction on both branches. Left and right describe where the pulse travels. Assign each solved rate to the physical midpoint of its accepted interval using the actual endpoint clocks or logged midpoint. For each strip and threshold, bracket the first upward crossing by the last sample below and the first at or above it. Keep both times and linearly interpolate the crossing inside that bracket. Mark already-above, never-reached, unformed, and missing-data cases separately.
3. Start near strip 19 at x = 0.609375 m. Follow consecutive strip centres toward smaller x on the left and toward strip 35 on the right. Flag nearly simultaneous crossings in the nucleation region, skipped strips, or isolated crossings ahead of the advancing front. Use the space–time histories to decide which crossings belong to the outward pulse. A strip behind the front may slow down after it has crossed.

## Measure over three strip spacings

For each threshold q and every eligible start strip i, take j = i + 3 on the right or j = i − 3 on the left. Each window contains four consecutive strip centres and spans 93.75 mm on this layout. Use the recorded coordinates. Compute the outward speed as |x_j − x_i| / [T_q(j) − T_q(i)], where T_q is the interpolated arrival time in seconds. Report transit time in µs and speed in m/s. Locate the estimate at the midpoint of the window and plot it against outward distance from strip 19.

Retain the time resolution of the measurement. If T_i and T_j are bracketed by [L_i,U_i] and [L_j,U_j], the transit-time range is [L_j − U_i, U_j − L_i]. When the lower bound is zero or negative, flag the speed as unresolved. Exclude windows with missing or disconnected arrivals from the slowdown verdict. Do not extrapolate an arrival beyond step 2363.

## Decide what slowed

- Plot first-arrival time against strip position and the rolling three-spacing speeds against outward distance. Show both thresholds on each branch. Mark the right-hand taper beginning at x = 1.000 m and the last formed centre at x = 1.109375 m. Identify the farthest observed arrival for each branch and threshold. Keep the motion of a local rate peak separate from threshold arrival.
- Compare early and late completed windows beyond nucleation, using non-overlapping spans where available. Report their strip IDs, transit times, speeds and timing bounds. Rolling windows share strips. Group them as one trend. For the two thresholds, make the principal comparison over the same physical span. Compare left and right over matched outward distances, then report any additional reach separately.
- Give a verdict for each branch. A sustained increase in the 0.01 m/s transit time means the measured leading edge slows. If only 0.1 m/s slows, the faster part of the pulse is falling behind its leading edge. If the records or timing bounds cannot distinguish a change, give the last resolved window and say what is uncertain. Use the two thresholds as operational definitions of rapid slip. Fault extension is measured independently by the phase field.

Return one two-panel figure, the arrival and window data as CSVs, the reproducible command, and a four-row summary (left/right × 0.01/0.1 m/s) with the early-to-late comparison. End with a direct answer to whether the leading edge slows on each side.
