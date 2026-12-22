# What does continued damage change after the walls stop?

**Continued damage renews sliding on material that was already slipping at
8 µs.** Over the next 36 µs the same 572 sections accumulate **23.1 times**
as much mean slip when damage can evolve (A) as when it is held fixed (B).
They account for **96.7% of the additional friction and radiation**.
Formation of new sections accounts for the remaining 3.3%.

This comparison uses the elastic 36 × 24 calculation of 20C.10. Each
clock starts from its own committed ramp state with the same fixed
wall displacement in A and B. Both retain cohesive storage, friction,
age evolution and radiation. Freezing the phase fixes the distribution
of compliance and the set of sections together. The experiment measures
their combined effect, including stress redistribution from growth
elsewhere. It cannot separate a local change of stiffness from that
redistribution.

![Slip, speed and loss by original section group and later births](controls.png)

**Figure 1.** Fresh signed slip averaged with physical arclength weights
(µm), maximum absolute instantaneous rate (m/s) and integrated friction
plus radiation per metre out of plane (J/m). Lines join nested-clock
endpoints and circles show selected coarse endpoints. The four original
groups have fixed membership and logarithmic axes. Slip and loss start
at zero, omitted on those axes. The bottom row has linear axes and uses
the eventual length of the later sections in A, with zero contribution
until each section forms. B has no such sections. The numbers above the
curves are the nested results at 44 µs.

## Where the extra sliding occurs

Each paired entry gives **A / B** at 44 µs on the nested clock.
The two bends are measured independently. Their rounded values coincide.

| Sections | Count | Length (mm) | Mean slip (µm) | Peak speed (m/s) | Loss (J/m) |
|---|---:|---:|---:|---:|---:|
| Seed | 64 | 166.667 | 54.8865 / 2.90669 | 3.75133 / 0.00069836 | 114.0720 / 5.75225 |
| Flat extension | 16 | 20.833 | 33.8262 / 0.040115 | 2.59060 / 0.00003151 | 7.05095 / 0.005890 |
| Left bend at stop | 246 | 31.946 | 21.4118 / 0.001980 | 2.30697 / 0.00000971 | 6.17067 / 0.0003854 |
| Right bend at stop | 246 | 31.946 | 21.4118 / 0.001980 | 2.30697 / 0.00000971 | 6.17067 / 0.0003854 |
| **All at stop** | **572** | **251.392** | **44.6335 / 1.93089** | **3.75133 / 0.00069836** | **133.4643 / 5.75891** |
| Later on both bends, A only | 1272 | 170.758 | 3.42344 | 1.43385 | 4.39448 |

In A, peak speed on the original sections falls from 4.48249 m/s
to 0.94274 m/s at 17.625 µs and then rises. The original bends turn
earlier. Their sampled minimum is 0.34015 m/s at 12.4793 µs
(0.34017 at 12.50 µs on the coarse clock). Their peak reaches 0.34252,
0.86523 and 2.30697 m/s at 13, 31 and 44 µs. In B the corresponding
bend speeds decay to 8.63 × 10⁻⁵, 1.56 × 10⁻⁵ and 9.71 × 10⁻⁶ m/s.
Each original section in the computed histories is faster at 44 than
at 13 µs in A and slower in B on both clocks. This comparison follows
identities even when the location of the peak moves. Very small changes
at individual sections remain sensitive to time discretization.

## Where the energy comes from

The walls deliver zero work during the hold. All entries below are
whole-specimen changes since 8 µs in J/m on the nested clock. The
residual is bulk release less both storage gains and both losses.

| Path | Time (µs) | Bulk release | Spring gain | Fracture gain | Friction | Radiation | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 13 | 101.98401 | 54.70915 | 32.89216 | 5.86221 | 8.52053 | −3.86e−5 |
| B | 13 | 36.43234 | 30.77988 | 0 | 2.02804 | 3.62447 | −5.47e−5 |
| A | 31 | 386.22026 | 170.99691 | 170.94565 | 21.98199 | 22.29579 | −7.26e−5 |
| B | 31 | 38.18469 | 32.42967 | 0 | 2.12275 | 3.63233 | −5.56e−5 |
| A | 44 | 921.64924 | 334.81571 | 448.97495 | 52.78173 | 85.07704 | −1.93e−4 |
| B | 44 | 38.25804 | 32.49918 | 0 | 2.12658 | 3.63233 | −5.56e−5 |

At fixed phase, minimizing bulk plus spring energy independently
gives **6.032224 J/m available** on either ramp history. B dissipates
95.47% of that amount by 44 µs. The bound holds at every internal
stage and endpoint. With evolving phase, the bulk releases enough
energy to increase both spring storage and fracture energy and still
dissipate **137.85877 J/m**. The original bends alone dissipate
12.34134 J/m, more than twice the entire fixed-phase allowance.

Locking integrated slip instead (C) leaves nonzero reactions. With the
damage obstacle free, both the initial state and the perturbed restart
return a stationary mechanical solution during the short check. Age
advances at rest. This establishes neither uniqueness nor permanent arrest.

## Dependence on the clock

At 44 µs the coarse and nested A minus B differences in mean slip on
the original sections are 42.7032 and 42.7026 µm. Across 831 shared
stage times the largest change in that difference is **0.57 nm**.
The largest change in the corresponding loss difference is **0.00276 J/m**.
The finding survives the change of clock. Individual rates and tractions
fail the pointwise tests, particularly just after the stop on sections
with tiny capacity. The two clocks do not establish precise onset times,
spatial convergence or a sharp-interface limit.

The methods give the equations and acceptance rules. The review records
the failure analysis, verification and costs. The run guide gives the
commands to reproduce the figure, audit the retained histories or rerun
the controls. No ASPECT production code or model was changed.
