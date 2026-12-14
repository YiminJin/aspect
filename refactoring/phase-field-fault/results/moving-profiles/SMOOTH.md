# Standalone checks

Run `bash refactoring/phase-field-fault/results/moving-profiles/standalone.sh /tmp/sections-new`
from the source root with an unused destination. See `BALANCE.md` for
signs and equations. All checks use SI, $G=10$ Pa, $\eta=10$ Pa s,
$\beta=1$ Pa s/m and the exact-control tolerance $10^{-10}$ absolute
plus $10^{-9}$ relative unless a tighter original check applies.

## Material motion

`rigid.csv` shifts the periodic $8\times2$ m box by (.137,.063) m
and back on 41 × 51 points. Each scalar, including phase, both signed
and absolute inventories and the periodic material labels, gets its own
Fourier shift. $H=2+\cos(\pi z)$, $U=.02+.003\cos(\pi x/4)$.
Add either zero or $.001\sin(\pi z)$ to $\chi U$. The positive normal
is checked at the moving zero of the level set. Compare exact spatial
values, inverse shifts and section inventories. Maximum errors are
5.33e−15 in the fields and 6.44e−15 after pullback. Mechanical storage
averages .009515625 and .00951830449 J/m². Replacing the perturbed
history by $\chi U$ loses 2.67949e−6 J/m². Loading, relaxation, friction,
shape work and boundary flux relative to the material box are zero.

`drift.csv` checks equilibrium independently on a translating Stage 2
mesh. Use the compact profile below, a loaded .02 m section, nonuniform
shear stress and the wave wall velocity at full amplitude. Drift both
walls and the coordinate system by .137 m/s for four 1/16 s steps.
Hold the material labels fixed in this coordinate system. The prescribed
velocity shift cancels out of the gradient and the total reaction work.
Test both compatible laws and an odd perturbation $.001zH$ for L.
Match stress, shear, speed, both slip inventories and every energy at
like labels within 1.52e−14. This tests a rigid frame change with active
relaxation. Eulerian transport has a separate production test.
These ledgers use the whole 8 m width, J/m of out-of-plane depth.

## Through-flow

`crossing.csv` uses .4 m/s for .5 s, starting at $a=.005H$.
The positive profile above and $H=3.75(1-z^2)_+^2$ both give $I=4$ m.
The initial cohesive storage is .0005 J/m². Bulk, external work,
pressure, friction and reaction work vanish. Full-section final results
in J/m² follow. Columns are independently integrated.

| Profile and carrier | Storage | Relaxation | Prescribed H | Exchange |
|---|---:|---:|---:|---:|
| Co-moving | .000183940 | .000316060 | 0 | 0 |
| Positive, local a | .000193492 | .000320266 | −.000013757 | 0 |
| Positive, mobile Z | .000185702 | .000316842 | −.000008742 | .000006198 |
| Positive, traction | .000183940 | .000316060 | ≈0 | ≈0 |
| Compact, mobile Z | .000183942 | .000316215 | −.000038323 | .000038166 |
| Compact, traction | .000182365 | .000315554 | −.000002080 | .000004161 |

At fixed spatial faces −.5 and .5 m, positive-profile Z has incoming
.000026555 and outgoing .000037313 J/m². Dropping flux leaves
1.076e−5 J/m². Its partial integral of H is 2.63662 m. Both exterior
pieces are evaluated independently, with the full normalization retained.
At orders 8, 12 and 20 the largest adjacent changes in energy terms
and U are 1.74e−11 then 3.22e−15 or less. `edge.csv` follows the last
supported sample at .9998 m. Local a would carry 18.12 J/m³ with
24582 Pa spring traction there and becomes inadmissible at 1 m. Z and
traction give 6.10e−11 and 2.76e−11 J/m³, with .0451 and .0303 Pa
respectively. Their limiting outgoing energy is zero.

`mobile.csv` independently applies the actual fixed-plane reconstruction
with the prescribed receiver H. Project Z onto Q2, move its resolved
part by upwind SSPRK3, pull back the degree-five native remainder,
multiply by receiving F and apply the global source bounds on $a/H$.
The separate exponential relaxation commutes with this homogeneous map.
Positive-profile raw peak errors fall 1.77e−6 → 1.61e−7 → 1.86e−8 on
16, 32, 64 cells. With the compact zero exterior the donor content
jumps at entry. Native quadrature L¹ errors decrease from 7.79e−5 to
2.20e−5 m. Do not infer pointwise convergence there. The sampled energy
reference at the jump is less accurate than the split integral above.

A uniform initial $a/H=.005$ collapses both bounds to the same value.
Even **exact** mobile transport between $H=1$ and $H=3$ would give
$a=.0075$ before relaxation. The limiter requires .015. The limited
positive-profile peak error persists at .00132. For compact support
the same rule assigns positive shear even to specified unloaded entrants
(.000110 m integrated at 64 cells). The integrated limiter exchange
is small, yet its absolute local contributions sum to 7.90e−5 J/m².
This is a counterexample to extending the existing reconstruction as a
pure Z law through prescribed changes. Such a prescribed stationary
profile with material crossing is a test input to the reconstruction.
The coupled production path transports its phase. An entry law and
energy supply would be needed to authorize that extension.

## Shape at fixed line

`layers.csv` reproduces .001166666667 J/m² for L and .0005 for R at
the swap. R displaces ±.01 locally. The two imposed exchanges are
∓.0005 J/m². Admitting these increments as slip instead would do
−.0004 J/m² of virtual work, missed if the test uses net slip alone.
These are dry algebraic histories. `geometry.csv` also verifies a
4 to 6 m change in I at fixed shape, releasing .000166667 J/m².

The equilibrated test uses Stage 2's periodic Q2/Q1 plane strain
strip and independent Q1 line, lower wall fixed, upper speed
$.30(1+.5\cos(2\pi x/8))\sin^2(\pi t/2)$ m/s. Use
$H=(1.5/w)(1-(z/w)^2)_+^2(1+bz/w)$, $w=.5$ m, $I=1.6$ m.
From **each law's own** 1 s state (.00561979 and .00513333 J/m²)
compare $b=0$ with $b=.5\sin^2(\pi(t-1))$ through 2 s.
The top and bottom reactions in `ledger.csv` are divided by 8 m (Pa).
All work and storage columns use J/m². The surface inventory is separate.
No advection, source load, projection of stored strain or limiting occurs.
The common prefix is stored once per law. `transfer` sums half the
integrated absolute redistribution exchanges, counting each internal
transfer once. `Vint_projection` is the maximum absolute mismatch in m/s.
Signed rate extrema are in s⁻¹.

| At 1.5 s | L fixed | L cycle | R fixed | R cycle |
|---|---:|---:|---:|---:|
| Cohesive J/m² | .01484596 | .01493476 | .01384326 | .01395518 |
| Excess J/m² | .00099660 | .00098312 | ≈0 | ≈0 |
| Bulk J/m² | .05896264 | .05859053 | .06115322 | .06092870 |

L takes up 1.899e−5 J/m² from the prescribed shape over the cycle.
R has zero net exchange but transfers .003559 J/m² internally. Neither
restores the parent. Peak L projection mismatch is .0001134 m/s on
the fine cycle. Every unreplaced physical row, constitutive equation,
constraint work and complete step balance passed. Worst respective
absolute errors over 1,440 solves were 2.26e−15, 1.34e−13, 2.82e−18 and
1.39e−16 in the corresponding SI measures.

`changes.csv` compares the 16 × 8, 32 × 16 and 64 × 32 meshes with
8, 16 and 32 line cells at 1/32 s. Vary time independently at 32 × 16
(16, 32, 64 steps/s) and Gauss order (3, 5, 7) about order 5.
At 1.5 s average adjacent midpoint speeds. Use the common Q1 cuts to
integrate squared differences exactly. Slip is integrated over 1–2 s.
Use adjacent changes as resolution indicators, without claiming exact
continuum error bars.

| Observable | Fine L–R cycle gap | Last space change L / R | Last time change L / R | Last rule change, max |
|---|---:|---:|---:|---:|
| Cohesive J/m² at 1.5 s | 9.80e−4 | 3.27 / 4.81e−6 | 4.08 / 3.14e−6 | 7.82e−10 |
| Bulk J/m² at 1.5 s | 2.34e−3 | 7.82e−6 / 1.04e−5 | 1.41 / 1.53e−5 | 9.03e−10 |
| Mean U m at 1.5 s | 2.53e−7 | 7.22e−6 / 1.14e−5 | 7.04 / 7.04e−6 | 2.65e−10 |
| RMS speed m/s | 1.98e−4 | 8.79 / 9.00e−5 | 6.32 / 6.38e−6 | 1.04e−9 |
| RMS slip m | 2.24e−5 | 6.97 / 7.05e−5 | 7.81 / 7.82e−6 | 3.84e−10 |

The energy differences exceed summed last changes comfortably.
Mean U and slip remain unresolved. Speed is marginal against the sum
(about 1.91e−4 m/s), so avoid a quantitative speed claim. The cycle
versus frozen changes within each law are larger, .00324 and .00354 m/s,
.000835 and .000910 m. These tests do not settle the localized load.
