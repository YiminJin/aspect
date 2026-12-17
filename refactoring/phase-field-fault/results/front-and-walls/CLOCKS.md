# The front still remembers the 1 s birth condition

All numbers below use the 6 × 4 half-box on nominal grid 3.
The clock advances on live material labels. The spatial observer
is applied only after the nonlinear update. At the first 70 µm
signed core crossing, the 8 and 800 µs ramps have been held for
30.915 and 9.563 µs respectively.

| Ramp (µs) | s/ℓ | Travel (µm) | Age (ms) | B / age (%) | Q (µs) | Mean log age | Friction (MPa) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 8 | 1.50 | 21.3533 | .0006415 | .1297 | .6406 | −14.260 | 4.342 |
| 800 | 1.50 | 20.9801 | .0006457 | .1881 | .6445 | −14.253 | 4.342 |
| 8 | 1.75 | 13.8477 | .001917 | 56.755 | .8291 | −13.213 | 4.421 |
| 800 | 1.75 | 13.5347 | .002329 | 64.099 | .8362 | −13.030 | 4.437 |
| 8 | 2.25 | 4.10124 | 16.8382 | 99.9860 | 2.3603 | −4.1011 | 5.213 |
| 800 | 2.25 | 3.94591 | 19.6849 | 99.9870 | 2.5562 | −3.9458 | 5.226 |
| 8 | 2–2.5 | 4.36070 | 43.1085 | 99.9938 | 2.6716 | −4.3602 | 5.187 |
| 800 | 2–2.5 | 4.20411 | 48.1823 | 99.9943 | 2.7432 | −4.2037 | 5.200 |

Mean log age averages the natural logarithm of native age in seconds.
Friction averages the actual signed resistance after subtracting
radiation. The strip rows use spatial means and the ratio of means.
The point observations recover the pilot fractions on both sides of
the rapid transition from source to birth dominance.

![Surviving birth age and integrated source along strike](data/clocks.png)

At 70 µm the left panel compares age components on a logarithmic
scale and the right shows the share due to the initial condition.
Shading marks the common strike strip. Lines connect samples.
The near-axis station lies outside the plotted window.

## First local travel crossings

All four occur during the fixed-wall hold at nominal engineering
strain .003075. Both DG traces agree at 2.25 ℓ on this grid.
V is the interpolated endpoint speed. Vm is the bracket midpoint
speed used to advance the clock. The last column excludes radiation.

| T (µs) | L / Dc | Hold (µs) | V / Vm (m/s) | Phase | B (ms) | Q (µs) | Age (ms) | Friction (MPa) |
|---:|---:|---:|:---|---:|---:|---:|---:|---:|
| 8 | 1 | 22.900 | .2012 / .2027 | .010109 | 369.242 | 9.492 | 369.251 | 5.410 |
| 800 | 1 | 2.022 | .2134 / .2173 | .010140 | 369.266 | 11.568 | 369.278 | 5.415 |
| 8 | 3 | 28.934 | .4935 / .4937 | .025633 | 50.3977 | 3.557 | 50.4012 | 5.297 |
| 800 | 3 | 7.861 | .5022 / .5031 | .025669 | 50.4714 | 3.783 | 50.4752 | 5.298 |

The same core slip leaves different local travel. Matching that
travel reduces the nominal age difference to .027 ms at 1 Dc
and .074 ms at 3 Dc. These small differences include changes in
how station histories are sampled. They do not isolate a constitutive
effect of ramp duration. Even at fixed local travel, interpolating
an exponential of the travel can change the reported age.

## Separating sampling from integration

At 70 µm the excess of mean survival over survival at mean travel
has the following components, in µs of **age**.

| T (µs) | Site | Temporal | Spatial |
|---:|:---|---:|---:|
| 8 | 2.25 ℓ | 11.03 | 272.69 |
| 800 | 2.25 ℓ | 43.11 | 305.54 |
| 8 | strip | 15.20 | 30,321 |
| 800 | strip | 56.62 | 33,189 |

For example the 8 µs mean strip survival is 43.106 ms. Applying
the exponential after averaging travel gives only 12.77 ms.
Convexity accounts for the sign. At 2.25 ℓ the log of mean age
is −4.0841 for the 8 µs ramp, compared with −4.1011 above.
Neither discrepancy measures the native clock residual.

In the same box at 70 µm, the following absolute percentage changes
use the second observation as denominator. Halving restarts from
preparation. Shortening repeats only the last step from its accepted
parent. The latter tests event sampling, with no change to the
earlier integration error.

| T (µs) | Comparison to nominal | Point travel | Strip mean | Phase integral | Point age |
|---:|:---|---:|---:|---:|---:|
| 8 | half steps | .00073 | .00061 | .00033 | .0449 |
| 8 | fixed .01 ℓ center | .0529 | .0503 | .0485 | .2133 |
| 8 | shortened solve | .00160 | .00152 | .00113 | .0590 |
| 800 | half steps | .00325 | .00316 | .00192 | .1333 |
| 800 | fixed .01 ℓ center | .0554 | .0526 | .0508 | .2099 |
| 800 | shortened solve | .00554 | .00586 | .00456 | .1976 |

Switching from the linear strip observer to clipped cell polynomial
quadrature changes mean travel by .112% and .115% respectively.
The much larger spread of age under mesh refinement limits the
interpretation of its point value. Birth dominance is conditional
on the assumed birth age and the calculated path. No change of
birth age has been tested.
