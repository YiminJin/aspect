# Granite taper resolution and intact-tip margin

**Interim measurements.** The paired experiment and historical residual checks are in progress.

## Latest physical observations

| Taper | Last accepted step | Endpoint (ms) | Last midpoint (ms) | Local slip rate (m/s) | Fixed patch deficit | Least eligible deficit |
|---|---:|---:|---:|---:|---:|---:|
| Four strips | 3398 | 100.35000000 | 100.34987126 | 0.015368 | 53.28495% | 52.90717% |
| Eight strips | 13 | 0.25149297 | 0.23167078 | 1.0086e-06 | 61.83922% | 61.83921% |

The deficit is the assembled cost of an incremental phase increase divided by the local AT1 cost. Zero is the threshold. The fixed 31.25 mm square is immediately ahead of the original seed and below its centreline. Its AT1 denominator is 58.59375 J/m on both meshes. The per-row denominators there differ by a factor of four. The eligible minimum is taken over all movable coefficients on cells touching eligible unformed strips.

## Closest approach at each run’s own clock

| Taper | Threshold (m/s) | Step | Midpoint (ms) | Right edge (m) | Distance to initial tip (mm) | Fixed patch deficit | Least eligible deficit |
|---|---:|---:|---:|---:|---:|---:|---:|
| four strips | 0.01 | 2914 | 100.193065 | 1.015432 | 109.568 | pending | pending |
| four strips | 0.1 | 2918 | 100.193792 | 1.012590 | 112.410 | pending | pending |

The eight-strip right branch has no crossing of 0.01 or 0.1 m/s in its recorded interval.

During the 50 µs extension the four-strip edge retreated 11.063 mm. Over the same interval the fixed deficit fell from 53.33776% to 53.28495%. All 80 appended steps retained 36 formed strips.

## Signed rate at common locations

| Taper | x (m) | Peak rate (m/s) | Midpoint of peak (ms) |
|---|---:|---:|---:|
| four strips | 0.953125 | 1.03475 | 100.126747 |
| four strips | 0.984375 | 0.993887 | 100.193792 |
| four strips | 1.015625 | 0.00468164 | 100.175954 |
| four strips | 1.046875 | 0.000709356 | 100.349871 |
| four strips | 1.078125 | 9.92601e-05 | 100.349871 |
| four strips | 1.109375 | 7.79376e-06 | 100.349871 |
| eight strips | 0.953125 | 1.0086e-06 | 0.231671 |
| eight strips | 0.984375 | 1.00859e-06 | 0.231671 |
| eight strips | 1.015625 | 1.00857e-06 | 0.231671 |
| eight strips | 1.046875 | 1.00838e-06 | 0.231671 |
| eight strips | 1.078125 | 1.0075e-06 | 0.231671 |
| eight strips | 1.109375 | 9.9982e-07 | 0.003750 |

## Matched physical clocks

| Clock (ms) | Taper | 0.01 m/s edge (m) | Fixed deficit | Least eligible deficit |
|---:|---|---:|---:|---:|
| 0.231671 | four strips | no bracket | pending | pending |
| 0.231671 | eight strips | no bracket | 61.83922% | 61.83921% |

## Rapid slip at the taper

Local events use the maximum slip-rate magnitude between x = 0.96875 and 1.125 m. An event must reach 0.1 m/s. Its pre-acceleration reference is the lowest local rate between the preceding quiet return (or initial loading) and the 0.01 m/s up-crossing. The last accepted sample below 0.01 m/s also records how far loading had progressed by activation. Peak drive is measured both during rapid slip and over the whole event including its tail. The first subsequent return below 0.01 m/s supplies the post-event reading. The 0.1 m/s down-crossing separately marks the end of rapid slip. An open event has no measured post-event baseline.

| Taper | Event | Landmark | Step | Midpoint (ms) | Fixed deficit | Least eligible deficit | Highest eligible drive / AT1 |
|---|---:|---|---:|---:|---:|---:|---:|
| four strips | 1 | quiet minimum before acceleration | 1 | 0.003750 | pending | pending | pending |
| four strips | 1 | before 0.01 onset | 2120 | 100.057183 | 54.76781% | pending | pending |
| four strips | 1 | first below 0.1 after fast slip | 3134 | 100.260633 | pending | pending | pending |
| four strips | 1 | fixed patch maximum drive | — | — | — | — | — |
| four strips | 1 | eligible maximum drive | — | — | — | — | — |
| four strips | 1 | fixed patch minimum margin | — | — | — | — | — |
| four strips | 1 | eligible minimum margin | — | — | — | — | — |
| four strips | 1 | fixed patch maximum drive during rapid slip | — | — | — | — | — |
| four strips | 1 | eligible maximum drive during rapid slip | — | — | — | — | — |
| four strips | 1 | after subsidence below 0.01 | — | — | — | — | — |
| four strips | 1 | last observed tail | 3398 | 100.349871 | 53.28495% | 52.90717% | 47.09283% |

## Closest approach to damage

| Taper | Test | Minimum observed deficit | Midpoint (ms) | Covered steps |
|---|---|---:|---:|---:|
| four strips | patch | 53.28495% | 100.349871 | 1252 / 3398 |
| four strips | best | 52.90717% | 100.349871 | 80 / 3398 |
| eight strips | patch | 61.83922% | 0.231671 | 13 / 13 |
| eight strips | best | 61.83921% | 0.231671 | 13 / 13 |

Four strips have 0 closed local event(s) and 1 event(s) still above the quiet threshold at the last observation. The trajectory does not supply a sequence of closed event peaks for an event-count estimate.

Eight strips have 0 closed local event(s) and 0 event(s) still above the quiet threshold at the last observation. The trajectory does not supply a sequence of closed event peaks for an event-count estimate.

## Independent force-balance check

The coarse extension had a maximum ahead-of-seed phase bound of 0 and 0 inadmissibly negative lower-bound residuals. Its fixed-patch and most favorable row gradient and face terms were zero. On a nonconstant cell inside the refined taper, the individual volume and face loads reached 19.0249 and 20.6525 J/m. Independent seven-point quadrature reproduced them within 4.4e-14 and 2.6e-12 J/m.

**Figure.** The panels show threshold position, signed rates at fixed physical stations, and both normalized deficits around rapid slip. A gap indicates an unavailable measurement. The CSV histories retain the earlier loading period and the event table also records whole-seed events.

```text
refactoring/phase-field-fault/example2/taper-resolution/results/taper-resolution.png
refactoring/phase-field-fault/example2/taper-resolution/results/events.csv
refactoring/phase-field-fault/example2/taper-resolution/results/closest.csv
refactoring/phase-field-fault/example2/taper-resolution/results/matched-clocks.csv
```
