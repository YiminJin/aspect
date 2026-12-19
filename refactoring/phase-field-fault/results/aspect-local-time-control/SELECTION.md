# Controller settings frozen on A397

The only development interval starts at 43.625 µs in A. Use 32 uniform
pieces per nominal interval and the matching shifted grid for reference.
At 44 µs they give 0.669048800 and 0.669048755 nm of signed slip at 64.
Their single permission occurs at 43.739208129 and 43.739209071 µs.
The continuous trials gave the following results before any held-out solve.

| Factor | Entry (µs) | Slip (nm) | Selected pairs | All pair evaluations | Corrections | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 43.739210407 | 0.669027626 | 45 | 128 | 1030 | 222.3 |
| 2 | 43.739210417 | 0.668944926 | 39 | 116 | 930 | 203.1 |
| 4 | 43.739204482 | 0.668791935 | 33 | 106 | 860 | 192.6 |

Freeze **factor 2** (run label `loose`). It saves 100 corrections against
factor 1. Factor 4 saves another 70 but more than doubles the absolute
slip error and would allow the local timing indicator to exceed the
provisional 1 ns goal. These labels belong only to the comparison.

Compare the same start, end, live set and ordered permissions, accounting
for the remaining duration past any permission. Require the maximum of
the following ratios to be at most one, before and after entry.

* Absolute event time difference divided by 1 ns.
* Maximum change of the phase coefficients at the current front divided
  by 2e−6, and the changes in mass-normalized surface variation and total
  residual on originally unformed rows divided by 4e−4. This includes both
  fluxes and the penalty. Newly formed columns also include volume terms.
* Maximum change of spring shear over all samples of common live stations
  divided by 0.20 MPa.
* For every common live station, absolute difference of signed slip
  increments divided by the larger of 4 pm and 2% of the more resolved
  increment. The final engineering goal remains 1% at the observed station.

Compare one and two pieces. Reject different eligibility or entry order.
On agreement, also compare two and four if a path has an event or the
remaining intact margin is within twice the measured reaction change.
Require both comparisons. Select the most resolved path, never extrapolate.
On rejection halve the interval and start over. Recover one dyadic level
only at aligned endpoints, outside the proximity test and with last
ratio at most 0.25. The decision-only control ignores ratios for acceptance.
The initial factor 1 trial used a seven-level depth cap and reached level
seven. Later trials have a nine-level cap. No cap changes an accepted test.

Apply these settings unchanged to A349, D1370, D1558 and D1306.
Compare 15.625 ns uniform intervals (eight A, two D) as a predetermined
alternative. Also retain nominal, other uniform levels and the decision
control. The fine grid uses 3.90625 ns on both schedules, with a separate
half-step shift in each nominal interval. Keep these engineering choices
distinct from the test-only search for a small positive low.
