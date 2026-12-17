# Stage 18C · Directional growth under fixed walls

**The disk develops connected, preferentially longitudinal growth late in
the hold.** The first eight microseconds of the hold are dominated by
widening and extension together. Later, both finite contours pass one
length beyond the original relaxed end, with a growing, still thickening
wake. All three original grids and both larger grid 3 boxes show the late
directional distinction. The box changes timing, amplitude and some target
classifications. The evidence for a developed band or an intrinsic
propagating tip is insufficient.

Base 3a21c338b31cb135b16f6db1c8462bb8d220e9a3, clean tracked files,
branch experiment/nodal-cohesive-friction. Criteria recorded first in
f3d8c3e7a. Private, symmetric fixed-plane calculations only. No production
equation, tolerance, material, manuscript or default changed. All times
below are total µs including the 8 µs ramp. Distances are in ℓ = 62.5 mm.
Loads denote nominal wall shear / prescribed compression in MPa.
Read the discrete equations, acceptance checks and run instructions with
this review.

~~~text
refactoring/phase-field-fault/results/directional-seed-growth/PLAN.md
refactoring/phase-field-fault/results/directional-seed-growth/METHOD.md
refactoring/phase-field-fault/results/directional-seed-growth/VERIFICATION.md
~~~

## Finite advance

At 82/6 in the 6 × 4 half-box, the table gives **first accepted brackets**
for the connected .002 and .020 fronts. Each entry lists the two levels in
that order. The end is the last positive *cell face* after preparation.
The three grids use 18 × 12, 24 × 16 and 26 × 16 cells in the quadrant.
Nominal cadence here is 64 steps per 8 µs.

| Grid | End | End + .25 | End + .50 | End + 1 |
|---|---:|---|---|---|
| 3 | 1.3333 | 8–8.125 / 15.125–15.25 | 10.5–10.625 / 23.875–24 | 26–26.125 / 36.875–37 |
| 4 | 1.2500 | 7.5–7.625 / 12.5–12.625 | 9.125–9.25 / 20.625–20.75 | 22.75–22.875 / 34.75–34.875 |
| 4s | 1.3846 | 8.125–8.25 / 16.625–16.75 | 11.5–11.625 / 25.125–25.25 | 27.25–27.375 / 37.5–37.625 |

On grid 3 the eight stations just past the +1 face (2.3333) start together
at 20.153726. At the first station to the right (2.33995), signed slip
reaches 10 nm at 23.25–23.375 and travel reaches $D_c$ at 33.25–33.375.
The respective local eightfold replay brackets are 23.2656–23.2813 and
33.2969–33.3125. At this face the locally refined .002 and .020 passages
are 26.0781–26.0938 and 36.9688–36.9844. These brackets inherit the
incoming state. A tightly localized first positive coefficient cannot date
finite growth. At +.25 even .10 arrives on all three grids, at +.50 only
through .05, and at +1 only through .020 by 40.

On grid 3 at 30/6 the .002 and .020 half-lengths move less than .0002
from relaxation to 40. At 82/70 a positive column already existed outside
the initial support by 16. Neither principal level passes the original end
by 40. Near-center slip reaches 10.85 and 13.68 µm in the two controls.
The intact twins remain affine with zero phase, slip and clocks, with
normalized margins .87543 and .06934 at 30 and 82 MPa. The seeded
zero-load holds leave phase unchanged.

At 40 the grid 3 strong-minus-weak differences of the two axial lengths
are 1.642 and 1.439. Even measuring relative to each strong grid's own
relaxed end gives spreads below .14 between grids and minimum strong
extensions of 1.56 and 1.12. Both clear twice this spread and the .05
floor. Only grid 3 had the full weak continuation in the original box.
The separate absolute-coordinate check matters since the end moves with
the grid.

| Fixed strike | Grid 3, .002 / .020 | Grid 4, .002 / .020 | Grid 4s, .002 / .020 |
|---|---|---|---|
| 1.75 | 8.875–9 / 20.875–21 | 9.125–9.25 / 20.625–20.75 | 9.125–9.25 / 20.625–20.75 |
| 2.25 | 23.75–23.875 / 35.125–35.25 | 22.75–22.875 / 34.75–34.875 | 22.875–23 / 34.625–34.75 |
| 2.40 | 27.5–27.625 / 38.25–38.375 | 27.875–28 / 37.75–37.875 | 27.875–28 / 37.75–37.875 |
| 2.50 | 30.875–31 / absent | 30.25–30.375 / 39.75–39.875 | 30.25–30.375 / 39.625–39.75 |

Passage of .020 at 2.50 by 40 is **unresolved**. At 2.40 the final
phase is .02597, .02794 and .02813. The native stations are at 2.41241,
2.44069 and 2.40191, with slip 2.863, 2.823 and 3.260 µm. Interpolating
only between live neighbors gives 2.994, 3.255 and 3.282 µm at 2.40,
with ages .05114, .03880 and .03771 s. Spatial slip differences exceed
the 2% goal. Both traces, ages and the individual first passages including
10 nm and one state distance are archived. Blank passages are censored at
the last accepted clock.

## Direction and wake

Grid 3 increments below are ordered **along / across / difference**.
Both axes measure the component containing the core, stopping at the first
gap. The last column uses the smallest late difference over six original
box paths and twice the empirical uncertainty of that difference.

| Level | 8–16 | 16–28 | 28–40 | Late minimum / threshold |
|---|---|---|---|---|
| .002 | .473 / .470 / .003 | .361 / .240 / .121 | .494 / .000 / .494 | .494 / .110 |
| .020 | .383 / .412 / −.029 | .357 / .218 / .139 | .521 / .040 / .481 | .481 / .100 |
| .050 | .301 / .294 / .007 | .351 / .229 / .122 | .531 / .101 / .430 | .430 / .100 |
| .100 | .151 / .134 / .017 | .332 / .239 / .093 | .563 / .190 / .373 | .373 / .100 |

The fine .020 contour moves .386 along and .411 across from 8 to 16,
reproducing the early widening. No level clears the early directional
test. From 16 to 28 the principal minima are .120 and .139, just over .100.
The .10 level misses (.093). Truncating that window at 24 removes even
the principal distinction. From 28 to 40 the maximum time, mesh and
alignment changes in the difference are .000008, .05221, .00260 at .002,
and .000011, .01175, .00029 at .020 (rounded up). Include the grid 3 to
4s spread as well as individual changes. All four levels pass late, also
over 22–34, 24–36, 32–40 and 16–40. This is **mixed over the history**
with a reproducible late preference. These are empirical comparisons,
without a continuum error bound.

![Field and increments](data/evolution.png)

*Grid 3 disk, 82/6. Top shows the actual reflected Bernstein phase at
matched times. Bottom shows increments from preparation or the preceding
column. Equal scales on both axes, crop inside the walls. Cyan and white
are the final .002 and .020 levels for each panel. Dots mark the connected
ends, dotted lines the relaxed support faces. Early gain forms a ring.
Late gain extends along strike and remains substantial inside the core.*

The normal .002 radius at the center stalls near 2.11–2.14, while inner
levels still thicken. Beyond the old end, grid 4 right-trace peak at
1.50 rises from .0620 to .1366 between 28 and 40. The .050 half-width
rises .508 → 1.083. At 1.75 the peak rises .0373 → .09998 and .050 width
0 → .877. At this second location .10 is absent on grids 3 and 4,
present with width .062 on 4s. At 2.00 the fine .020 width grows from
zero to 1.053. These changes are far above .05 at two separated sites.
The wake is developing. No stable band width is established.

![Shape and profiles](data/profiles.png)

*Grid 3, 82/6. Top shows fields at 24 µs with the same end markers and
levels. Below are actual positive-side normal profiles measured .167 and
.417 beyond the respective relaxed ends. Dashed guides denote .020, .050
and .100. The long-seed column ends at 24 µs for the matched comparison.*

## Energy and spatial distribution

Full-slab increments in J/m for the grid 3 disk. Wall work vanishes in
each window. Positive cohesive energy is recoverable. The last column is
the discrete work defect, which is distinct from the residual of the
polarized identity.

| µs | Bulk | Cohesive | AT1 | Friction | Radiation | Defect |
|---|---:|---:|---:|---:|---:|---:|
| 8–16 | −142.57 | 73.81 | 50.32 | 8.17 | 10.28 | 1.03e−3 |
| 16–28 | −179.26 | 74.21 | 86.90 | 10.16 | 7.99 | 2.65e−5 |
| 28–40 | −389.23 | 127.76 | 202.86 | 22.28 | 36.33 | −3.71e−5 |

The fraction of integrated phase gain beyond the relaxed ends rises
.135 → .225 → .321, and the strike/normal RMS radius ratio of the gain
rises 1.038 → 1.198 → 1.734. In the last interval those exterior sections
account for 6.13 J/m of friction, 5.10 of radiation and 43.37 of added
storage. Most work still takes place behind the tips. Grid 4 late
friction and radiation are 23.17 and 39.02 J/m. The finer grid changes
these amplitudes more than 2%. No allocation of AT1 to individual stations
or toughness inference is used.

![Slip and energy](data/work.png)

*Grid 3 positive strike half. Each dot is a material station, curves show
increments over the indicated windows. The two disk runs use the three
main windows. Green covers the long seed's shorter 16–24 interval. The
dotted line marks each relaxed end.*

## Box and seed challenges

Matched remote strain and physical cell widths on grid 3. Each domain has
its own preparation, ramp and hold. The first two length columns show
the axes at 40. Margins use exterior phase rows normalized by the
quadrant row mass. Wall work in J/m was delivered by 8.

| Half-box | .002 along / across | .020 along / across | .020 at end + 1 | Near-center µm | Wall work | Min margin |
|---|---|---|---|---:|---:|---:|
| 6 × 4 | 2.911 / 2.137 | 2.485 / 1.789 | 36.875–37 | 73.20 | 47213 | .0291 |
| 6 × 6 | 2.966 / 2.138 | 2.536 / 1.795 | 36–36.125 | 76.83 | 70852 | .0338 |
| 8 × 6 | 3.074 / 2.135 | 2.614 / 1.797 | 34.875–35 | 80.11 | 94491 | .0423 |

The late .002 / .020 differences increase from .494 / .481 through
.531 / .505 to .616 / .549. Enlarging the box accelerates the response
and changes the .020 decision at 2.50. At near-center slip 70 µm the
three time brackets are 38.875–39, 37.75–37.875 and 36.875–37, and their
.020 half-length brackets are 2.428–2.434, 2.417–2.423 and 2.435–2.441.
Much of the difference at a fixed time tracks progress through the
loading history. The preference survives the aspect change. A positive
wall margin alone would have missed the confinement effect.

On the same 8 × 6 grid add a straight half-length of 2, keeping the caps
and peak unchanged. The relaxed end moves from 1.333 to 3.333. Prepared
AT1 rises from 113.41 to 433.32 J/m. The free-response diagnostic changes
near-center compliance from .4207 to .4258 µm/MPa and integrated compliance
from 2.946e−14 to 1.361e−13 m²/Pa. The 82/6 ramp supplies 94290 J/m
to the longer seed. At 30/6 it adds no station by 40 and the axial .020
level moves less than .0002.

At 82/6 on the long seed the 8–16 differences are .168 / .055 for the
two principal levels and −.022 / −.159 at .050 / .100. From 16 to 24
the .002 and .020 end increments are .501 and .486 against center width
increments .064 and .112. The corresponding disk differences are only
.013 and .071. The long-seed core reaches .396, near-center slip 91.24 µm
and the .050 half-width .642 at end + .25 by 24. At end + 1, 10 nm
arrives at 17.5–17.625, .002 at 19.125–19.25 and one state distance at
23.625–23.75.

**Boundary stop.** At 24.625 the .020 half-length is 4.23754 against
the target 4.33333. At 24.75 the exterior inequality fails at strike
wall row 209 despite three lengths of intact cells. Preserve the preceding
state and reject the full proposal. No later result for that path is used.

### Wider pilot after the wall stop

Use a 14 × 8 half-box with two cells per ℓ for **both** seeds and both
loads. The extra strike clearance targets the failing row. This is a
coarse sensitivity test. Comparing it to grid 3 changes domain and mesh
together. The prepared disk and long seed have ends 1.5 and 3.5, relaxed
energies 111.00 and 428.19 J/m, and integrated compliances 2.901e−14 and
1.350e−13 m²/Pa. The 30/6 controls add no column.

At 82/6 the long seed passes the one-length target at 21.125–21.25
(.002), 26.6875–26.75 (.020), 30.625–30.6875 (.050) and 34.6875–34.75
(.100). The adjacent station passes 10 nm at 20–20.125 and one state
distance at 24.625–24.75. The disk passes the two principal levels at
29.625–29.75 and 37.75–37.875. During 16–28 the long-seed .002 and .020
increments along strike are .927 and .896 against .079 and .156 across.
The corresponding differences .848 and .740 exceed the disk's .085 and
.203. At 3.75 the long-seed .050 half-width rises from zero at 16 to .851
at 28 and 1.056 at 32. The rapid change of the interior remains important.
Only 9.2% of the 16–28 phase gain lies beyond the initial ends. Of 1787.2
J/m released from the bulk, 359.6 goes to cohesive storage, 869.2 to AT1,
102.7 to friction and 455.8 to radiation.

At 38.8125 this path has six intact strike lengths, normalized exterior
margin .01265, peak phase .689 and .020 half-length 5.829. The original
weakening guard $Nb\,IH/(G D_c)<1$ changes from .995706 to .998876 at the
next trial midpoint and **1.002054 at 38.875**. Reject the entire step.
This loss of the sufficient guard cannot by itself establish a physical
instability or a singular Jacobian. The wall margin remains positive.
These two different stops bound what can be said about the elongated
case. Verify the wider box on grid 3 at the same thickness and with
temporal halving through the finite crossings before using its amplitudes.

![Wider pilot](data/wide.png)

*The coarse 14 × 8 comparison at 82/6. Equal-scale fields at matched
clocks and changes in connected lengths since the end of loading.
Points on the right are saved observation clocks. The last long-seed
point shown is 38 µs. Lines connecting observations do not date arrivals.*

## Scientific decision

**Change the loading timescale next.** Retain the disk, both box sizes
and the finite markers. With the stated damping calibration
$c_s=G/(2\eta)=3172$ m/s and $\ell/c_s=19.70$ µs. The 8 µs ramp is only
.406 of that transit, the hold 1.62 and the entire test 2.03. The
quasistatic calculation has no wave propagation. Test whether the late
directional distinction persists with a substantially slower ramp before
changing L, signed A or the phase law. Keep the pressure and strain
history specified independently of the measured response.

The numerical evidence supports a finite late preference in this
symmetric experiment. Timing and amplitude are box sensitive, the
stronger wake is still evolving, and local instantaneous accelerations
remain unresolved. Those peaks require time-resolution work before any
rate interpretation. The larger seed also needs its separate spatial
check and scientific review of the weakening guard before longer runs.
No physical rupture speed, path selection, mechanical-state transport or
change in the signed friction choice is inferred here.
