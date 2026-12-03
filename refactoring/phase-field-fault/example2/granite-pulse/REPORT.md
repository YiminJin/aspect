# Granite pulse through the last accepted frame

**The fast slip propagated within the seeded fault. Neither measured damage contour advanced into intact granite.** Interior strip 19 reached its first maximum of 0.673201 m/s at 99.853885 ms and subsequently slowed by 87.3%. The strongest rate anywhere in the saved trajectory was 0.956469 m/s on strip 26 at 99.985511 ms. In the final interval strip 11 still carried 0.922706 m/s. The record captures local deceleration and continued sliding elsewhere; whole-fault arrest remains unobserved.

The two-rank run contains 1,355 accepted physical intervals after checkpoint 207. Its **last accepted frame is step 1562 at 99.996190979 ms**, 3.809021 µs before the requested end. The log records a rejected 0.108377 µs proposal on strip 11 at step 1563. ASPECT then began a 0.0541885 µs retry; the log ends at its first midpoint nonlinear iteration. There is no terminal solver diagnostic or 100 ms frame. The most recent completed restart generation is 02, after step 1559 at 99.995928177 ms. Its metadata gives the pending step-1560 clock. Generation 02 is also retained separately in the checkpoint copies.

## What reached the tip

| Event | Rate midpoint (ms) | Strip 19 (m/s) | Strip 35 (µm/s) | Fastest strip and rate (m/s) |
|---|---:|---:|---:|---|
| Incoming checkpoint | 99.818883 | 0.053583 | 1.229892 | 19 · 0.053583 |
| First interior peak | 99.853885 | 0.673201 | 1.278656 | 19 · 0.673201 |
| Largest rate anywhere in this record | 99.985511 | 0.085833 | 2.292256 | 26 · 0.956469 |
| Last accepted interval | 99.996139 | 0.085676 | 2.423622 | 11 · 0.922706 |

The tip-side rate decreased sharply in space. In the final interval strip 32 at x = 1.015625 m carried 1.1522 mm/s, strip 33 carried 0.14773 mm/s, strip 34 carried 0.02473 mm/s, and strip 35 at x = 1.109375 m carried 0.002424 mm/s. Strip 35 nearly doubled its incoming speed but gained only **0.293 nm** of slip over this window (0.000293 Dc). Strip 19 gained **30.510 µm**, or 30.510 Dc. At the final endpoint their total slips were 38.1901 and 0.103927 Dc, respectively, for strips 19 and 35. Here Dc = 1 µm.

All 1,356 frames including the incoming parent retained 36 formed strips. Strip 36 at x = 1.140625 m remained unformed, with zero signed rate and zero accumulated slip. The seed-connected φ = 0.01 front stayed at x = 1.112175271 m and the φ = 0.05 front at x = 1.096323033 m. Both displacements from time zero were zero. At every accepted frame the Bernstein bound on |φ| ahead of x = 1.125 m was zero.

**Damage did develop behind the tip.** The first coefficient change above 1e−12 relative to step 207 occurred at step 966 (99.932654 ms endpoint), after the first strip-19 peak. At the final frame 30 cells had changed above that threshold, all within x = 0.375–0.84375 m and y = 0.34375–0.40625 m. The largest coefficient increase was 0.00050612. The area integral of the phase increase was 2.84492e−6 m², calculated with the exact area/9 mass of each rectangular Q2 Bernstein basis function. This interior damage explains how the phase active set could become expensive while the tip contours remained stationary.

![Midpoint rates, endpoint contour displacements, local phase balance and speed by strip](results/pulse.png)

**Figure.** Blue shows the interior signed rate (left axis) and orange the near-tip signed rate (right axis). Both front-displacement curves overlap at zero. The third panel compares the mechanical drive on the most favorable of 18 phase rows immediately ahead of the tip with that row’s fracture cost. The lower panel shows all 48 strip-speed magnitudes on their actual accepted time intervals; grey is zero. The dashed line marks the initial seed end.


## Why the first intact strip stayed intact

The returned midpoint phase equation was sampled in the two cells immediately ahead of the physical seed, one on each side of y = 0.375 m. Strip 36 was eligible for formation in these replays. Its signed rate and friction resistance were zero. Resolved shear supplied a finite drive for damage even with zero slip. For each clock below, the reported row is the one on which increasing a Bernstein coefficient was most favorable. Values are per unit out-of-plane thickness.

| Step | Rate midpoint (ms) | Mechanical drive (J/m) | Local AT1 cost (J/m) | Gradient and face contribution (J/m) | Cost minus drive (J/m) |
|---:|---:|---:|---:|---:|---:|
| 208 | 99.819820 | 2.85620 | 6.51042 | 0 | +3.65422 |
| 327, strip-19 peak | 99.853885 | 2.85988 | 6.51042 | 0 | +3.65053 |
| 392, falling branch | 99.862655 | 2.86260 | 6.51042 | 0 | +3.64782 |
| 1560, late pulse | 99.995980 | 2.92102 | 6.51042 | 0 | +3.58940 |

The mechanical drive covered 43.9% of the cost at the interior peak and 44.9% late. A positive residual on a coefficient at its lower bound means increasing damage costs energy. The peak native driving density at the late sample was 26.979 kPa against the intact AT1 density of 60 kPa. The independent replay of step 1560 reproduced all 48 production rates exactly and both phase files byte for byte. These are measurements on the sampled rows and clocks. The strip and contour histories cover every accepted clock.

## Timestep and replay evidence

The repaired executable’s first replay matched the archived step-208 clock exactly and reproduced both phase shards byte for byte. The maximum signed rate discrepancy over 48 strips was 4.77e−17 m/s. The 1.25 ms ceiling and both 0.1 slip/age limits were in effect for the production continuation. Actual accepted intervals ranged from 0.05228 to 1.45435 µs, with a median of 0.12323 µs. The maximum observed slip fraction and absolute log-age increment were 0.09999964 and 0.09590702. The two long production log segments record about 7.0 hours inside FGMRES solves alone. Step 1562 took 71 active-set passes in its first linear correction and 7 in its second. The last failed friction bracket was handled by the configured cutback; the reason the process ended during the retry is unrecorded.

The comparison qualifies the observed trajectory at the existing spatial resolution and accepted step sequence. Rapid-pulse convergence under mesh and timestep refinement, extension at later times, and a whole-specimen arrest are open.
