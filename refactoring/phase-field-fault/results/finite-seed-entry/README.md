# Stage 18B • Can a finite seed enter intact rock?

**Yes over a finite distance on the prescribed plane. Sustained advance
through the predeclared one-length target remains unverified.** The strong
low-compression case continued to form damaged, sliding sections during the
fixed-wall hold. The weak case settled over the tested interval. The intact
twin remained admissible in both. This separates the two histories well
before a decision about propagation or geometry would be justified.

| Question | Evidence and limit |
|---|---|
| First entry | The original spatial inequality changes sign. A split step reintroduces all eight tied stations and satisfies both stage inventories. The entry load is very sensitive to the support face. |
| Bounded adjustment | At 30 MPa wall shear and 6 MPa compression the largest 16 µs displacement of either finite contour is below .006 ℓ. No 10 nm crossing ahead of the old edge. No long-time arrest inference. |
| Resolved connected motion | At 82 MPa and 6 MPa compression both contours separate clearly from the low case. The .002 contour passes +.25 ℓ on every grid and +.50 ℓ on the finer and shifted grids. The .020 level at +.25 ℓ is alignment sensitive. Neither level reaches +1 ℓ. |
| Measurable sliding | At 82 and 6 MPa even the half-length station passes 10 nm on every grid. At 70 MPa compression the same load slides the seed but leaves the monitored ligament below 10 nm. |
| Remaining ambiguity | Continued widening over 8 µs of hold may still be a finite adjustment. A scalar edge can widen under a positive virgin margin. Neither a critical load nor an asymptotic front speed has been identified. |

![Finite seed, connected levels, station slip and fixed-wall work](data/finite-seed.png)

*The plots use four cells per ℓ unless indicated. A shows actual DGQ2
traces, linear below .001 and logarithmic above. The vertical line is the
aligned initial support face, horizontal guides are .002 and .020. In B
circles show three cells per ℓ with the halved step, crosses the shifted
fine grid, both at 82 MPa. The shaded region in B and C is the hold.
C shows 82 MPa station slip on the aligned (solid) and shifted (dashed)
grids at or just beyond the labeled offsets, linear below 5 nm, logarithmic
above. The dotted line marks 10 nm. D compares released elastic energy with
the four destinations of that work. All lines between sampled times are
visual guides.*

## Controls and interpretation

Base b445432c7ff13568a2c775963653f6d83f0610a2 on
experiment/nodal-cohesive-friction. Commit 3f4f00c0d froze the geometry,
pilot, loading, levels and distinctions before the coupled paths.
The static pilot held the virgin columns intact and prescribed
$f=\min(S,6\ {\rm MPa})$ on the existing ones. At 30 MPa three of
four grids had positive outside margins. All were negative at 80 MPa.
The coarsest static continuation failed at 82 MPa in 30 iterations. Its
blank row is retained. This pilot selected a contrast in driving force.
It cannot predict the dynamic resistance or classify a load as supercritical.

In the quarter slab, $n$ counts cells per ℓ. Grid 4s changes the strike
count from 24 to 26, keeping the box, physical obstacle and transverse mesh.
Distances are measured from the seed center in ℓ unless marked as offsets.
All energies include both sides of the plane and both mirrored tips.

| Grid | Prepared core → relaxed AT1 (J/m) | Coefficients raised | Initial positive stations per side | Last face | .002 contour | .020 contour |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 111.00089 → 111.00089 | 0 | 24 | 1.50000 | 1.36111 | 1.06079 |
| 3 | 113.41362 → 113.40834 | 19 | 32 | 1.33333 | 1.26901 | 1.04642 |
| 4 | 114.42612 → 114.40055 | 42 | 40 | 1.25000 | 1.21879 | 1.04171 |
| 4s | 114.56859 → 114.51443 | 49 | 48 | 1.38462 | 1.26160 | 1.05001 |

No physical time, slip, stored shear or frictional work accrued in
preparation. The worst original obstacle error was $1.00\,10^{-14}$ J/m.
The separate 8 µs zero-shear hold left phase and mechanics unchanged.
The prepared sections aged from 1 to 1.000008 s. Intact stations carried
zero phase, capacity, shear, travel and no clock. All controls started
afresh. The unseeded affine twins have normalized margins
$1-(S/c_0)^2$ of .875433 and .069343 at the two loads, independent of
compression. No boundary or pressure mode was released.

## Three distinct events at the tip

The following comparison uses 64 nominal steps per 8 µs and 6 MPa
compression at the strong load. The first column of times is a local
continuation with all existing zeros pinned. Formation refers to the
first **wholly intact** strike column. The last column is an actual
accepted bracket for the first station inside that new column.

| Grid | First coefficient in existing section (µs) | Formation (µs) | S then (MPa) | First station 10 nm (µs) |
|---|---:|---:|---:|---:|
| 2 | 5.29053 | 7.28259 | 74.647 | 7.500–7.625 |
| 3 | 4.18504 | 5.73685 | 58.803 | 6.000–6.125 |
| 4 | 1.33763 | 1.79418 | 18.390 | 3.750–3.875 |
| 4s | 2.31682 | 6.05777 | 62.092 | 6.250–6.375 |

The shifted grid changes the onset substantially. The aligned trend
alone cannot establish a zero-load limit. At the low load grid 4 also
forms a section at 18.207 MPa. Grid 4s releases an existing zero at
23.318 MPa without forming a section. At 70 MPa compression on grid 4,
the first new section at 23.224 MPa even precedes the release inside
an existing column at 72.343 MPa on the strong ramp.

### Original spatial rows

At the first new section the critical coefficient is the left centerline
corner of the virgin cell. Divide by its AT1 mass, giving a unit mass
contribution. Both volume gradients and all transverse face terms vanish
**for this test direction**. The along-strike face terms do not. The
lower sides of the four strong-load brackets give

| Grid | Row (zero based) | Jump penalty | Mean slope × test jump | Test slope × jump | Cohesive term |
|---|---:|---:|---:|---:|---:|
| 2 | 27 | −.138340 | −.082323 | +.001537 | −.780874 |
| 3 | 36 | −.292106 | −.226256 | +.003246 | −.484884 |
| 4 | 45 | −.314281 | −.642204 | +.003492 | −.047007 |
| 4s | 54 | −.252781 | −.208776 | +.002809 | −.541251 |

At earlier row 684 on grid 4 the normalized strike terms are
−.308687, −.258074, +.003430, transverse terms −.220523, −.210725,
+.002450 and drive −.007871. Dropping either face family would change
the release. The uniform 85 MPa and centered-profile argument of Stage
18A cannot decide these rows.

The new column has a unique minimizing row on the quadrant. Positivity
of the Bernstein basis in the open cell makes all eight strike stations
start together. A reflected group forms at the other tip. No isolated
positive cell component developed. Formation can be extremely small.
For example on grid 3 with 128 steps, the first outgoing endpoint has
peak new coefficient $3.97\,10^{-32}$ and peak slip $5.18\,10^{-37}$ m.
These are computed branch values, below meaningful physical resolution.

There is a real cancellation limit in the entry test. For the second
crossing on grid 2 with 128 steps, at 10.895645589 µs, row 36 is
$-2.08\,10^{-17}$ by assembly and $+1.46\,10^{-16}$ by direct decomposition.
The extrapolated energy derivative is $+3.52\,10^{-13}$. Its last sign
is unresolved. Moving the probes outward by 0.001 of the discarded
step from the same parent gives +.000002567 and −.000002566, with
agreement within $3.6\,10^{-13}$ between direct and energy evaluations.
Both the original sides and the independent wider probes are retained.

The positive prepared seed with $U=0$ is an admissible state. A
nonuniform section can also sustain signed cancellation. For example,
on the coarse releasing mode, enforcing zero inventory gives 75.115 MPa
reaction, $2.70\,10^{-8}$ m absolute local variation per unit coefficient
and only $3.70\,10^{-21}$ m signed integral in magnitude. Its phase
row is **positive** (+.781). All such zero-inventory directional rows
at contact are positive. This test supplies no growing zero-slip solution
on the critical mode and no exclusion theorem for other modes. Clock
birth at positive formation is a working convention. Waiting for resolved
slip would change which near-locked stations have aged. No clock was
started at a mere equality and no branch choice between A and B was made.

## How far did the connected part move?

Common 64-step clock, 6 MPa compression. The contour finder follows the
centerline continuously from the core, checking both DG traces and all
quadratic roots. A sublevel gap ends a contour even inside a cell. The
target values are right traces at exact offsets from **each grid's
relaxed support face**. All four grids have zero at +1 ℓ throughout.

| Grid | Low .002 / .020 at 16 µs | Strong at 8 µs | Strong at 12 µs | Strong at 16 µs | Strong d at +.25 / +.50 ℓ, 16 µs |
|---|---|---|---|---|---|
| 2 | 1.3611 / 1.0608 | 1.6506 / 1.2184 | 1.8729 / 1.4622 | 1.9876 / 1.5780 | .01024 / .00170 |
| 3 | 1.2690 / 1.0466 | 1.5832 / 1.2239 | 1.8840 / 1.4742 | 2.0563 / 1.6069 | .02156 / .00810 |
| 4 | 1.2242 / 1.0420 | 1.5985 / 1.2272 | 1.8963 / 1.4792 | 2.0448 / 1.6136 | .02809 / .01214 |
| 4s | 1.2667 / 1.0514 | 1.6007 / 1.2270 | 1.9028 / 1.4803 | 2.0460 / 1.6140 | .01868 / .00638 |

The strong-minus-low distances on grids 3, 4 and 4s span .779–.821 ℓ
for the outer level and .560–.572 ℓ for the inner. The final strong
positions themselves span .0116 and .0071 ℓ. On halving time steps the
largest change in either position at any common sample was .00294 ℓ
or less. The .05 ℓ minimum distinction dominates these empirical spreads.
Both distances exceed twice that value. During 12–16 µs the strong
contours still moved .143–.173 and .132–.135 ℓ on these grids, versus
at most .000049 ℓ at low load. The low case crossed no further finite
target. On the fine aligned grid the strong outer contour advanced
.795 ℓ past the old face, the inner .364 ℓ. The newly positive support
itself reaches 2.25 ℓ, an illustration of why counting cells would
overstate the result. **The one-length test fails.**

At all accepted stages the entire outermost cell layers stayed intact.
Even releasing the constrained exterior trace tests would leave a
normalized margin of at least .05507. The penultimate strike column
margin exceeded .05731. Enlarging the box from 6 × 4 to 8 × 6 in
quadrant lengths changed the strong final contours by +.02690 / +.01436 ℓ
on grid 2 and +.01866 / +.01540 ℓ on grid 3. The coarse +.50 ℓ value
changed from .00170 to .00212, so that marginal classification depends
on the box. On grid 3 the change was .00810 to .00879. Center travel
changed by under 1% there, while AT1 growth changed from 56.40 to
58.78 J/m and half-length travel from .619 to .692 µm. Far-field
compliance matters for amplitudes even though the fixed phase boundary
is inactive and the main distinction survives.

### Motion and age

At 16 µs under 82 MPa, N = 6 MPa, using 128 steps for aligned grids
and 64 for 4s. Report the first positive-strike station beyond the
old face and the station at or immediately to the right of +.50 ℓ.
Each pair is net slip in µm and age in seconds. Accumulated travel
agrees with net slip at the sampled stations to archive precision.

| Grid | Core | First | +.50 ℓ | 10 nm at +.50 ℓ (µs) |
|---|---|---|---|---|
| 2 | 37.576 / 1.235e−6 | 2.969 / .05138 | .0824 / .9209 | 14.0625–14.1250 |
| 3 | 38.518 / 1.063e−6 | 5.468 / .00422 | .6192 / .5384 | 8.1875–8.2500 |
| 4 | 38.745 / 1.055e−6 | 6.960 / .00095 | 1.1935 / .3032 | 8.2500–8.3125 |
| 4s | 38.770 / 1.051e−6 | 4.831 / .00798 | .4985 / .6074 | 9.1250–9.2500 |

These are **different physical stations**. On grids 3, 4 and 4s, sampling
at common $s/\ell=1.50$ by linear interpolation between live stations gives
3.354, 3.409 and 3.417 µm with ages .03707, .03314 and .03379 s.
At 1.75 the results are 1.199, 1.224 and 1.224 µm with ages .30267,
.29425 and .29448 s. The slip spread at 1.75 is about 2.1%, slightly
above the 2% target. Offsets tied to a discrete support face have much
greater spread. Local variation tracks slip closely at the monitored
stations. Over a stage relative to its parent, the largest excess
$I|\Delta A|-|I\Delta A|$ was .454 nm. That maximum was on grid 3
and fell to .233 nm under time halving. On grid 4 it was below .001 nm.
Its magnitude is sensitive to the discretization.
Do not use signed slip to measure pointwise redistribution.

On the low ramp at N = 6 MPa the fine aligned core accumulated 10.731 µm
by 16 µs, but the first new station only 3.17 nm. Increasing N to 70 MPa
at the strong load gives 11.79–11.99 µm core travel, while the original
edge stays intact on grids 2 and 4s. On grid 3 the first new station
reaches only $1.47\,10^{-33}$ m, while grid 4 gives 2.84 nm at age
.99718 s with $d= .000413$ at the old edge. The largest strong-load
contour movement at N = 70 MPa is below .005 ℓ. There is ample core
sliding but very little growth or motion ahead. The high resistance
suppresses local slip and limits effective cohesive driving. The absence
of a remote instability alone would not explain this separation. The
low-load 70 MPa controls had core slip near $5.34\,10^{-22}$ m.

## Accuracy of integration versus localization

The independent 18A time-resolution check gives 57.7664 nm at N = 6 MPa
for the 85–90 MPa control. One and eight steps give $2.70\,10^{-10}$
and 11.638 nm. For constant age, exponential speed and linear frictional
traction, integrating the exponential over a step gives the midpoint
fraction $z/\sinh z$, $z=|\Delta f_{\rm fr}|/(2Na)$. Monitor
$|X_m-X_n|+|X_e-X_m|$, $X=(f-\eta V)/(Na)$. Starting with one proposed
step and halving on violation, caps .2 and .1 took 512 and 1024 steps,
with maxima .119 and .0594 and slips 57.7400 and 57.7598 nm. Errors are
.0457% and .0114%. At 70 MPa the corresponding fractions are .99890
and .99972 of a physically negligible reference. The estimate has no
general error bound.

The 2D runs monitor the same quantity and use independent step refinement.
They do **not** enforce a global argument cap. A new clock is compared
to zero on the incoming side. Excursions reach 65.83 although accepted
midpoint travel over a half-step stays below .280 $D_c$. The root brackets
are at most $1.26\,10^{-13}$ s wide, yet on grid 2 the computed first
entry changes by 1.63 ns from 64 to 128 steps. Tight event location inside
one path cannot establish time convergence.

Grid 3, 82 MPa, N = 6 MPa, common 5.5 µs checkpoint. The table follows
the first newborn station at $s/\ell=1.33995$.

| Steps/µs | Formation (µs) | Slip at 5.875 µs (m) | At 6 µs (nm) | At 6.5 µs (nm) | Age then (s) | Peak column excursion |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 5.737564 | 3.25e−23 | 4.128 | 69.605 | .932763 | 54.10 |
| 16 | 5.737544 | 1.34e−17 | 4.997 | 71.494 | .931002 | 27.59 |
| 32 | 5.737556 | 6.75e−15 | 4.801 | 71.584 | .930918 | 13.89 |
| 64 | 5.737536 | 1.09e−13 | 4.778 | 71.646 | .930861 | 6.97 |
| 128 | 5.737530 | 3.21e−13 | 4.779 | 71.656 | .930852 | 3.49 |

The finest 10 nm bracket is 6.0625–6.0703125 µs. Even this path misses
some initial slip. Replaying **only** 5.8125–5.875 µs from a second common
checkpoint with 8, 32, 160 and 320 subdivisions gives .31409, .48275,
.49740 and .49787 pm. The two finest excursions are .1863 and .1133.
The .094% difference is conditional on the incoming state. These trials
show why the earliest infinitesimal slip and rate are poorly constrained
even when the later finite markers are reproducible.

At +.25 ℓ on grid 2, end-of-ramp slip was 38.69, 39.62 and 39.67 nm
with 64, 128 and 256 steps. The first change of 2.36% misses the target
and the second is .117%. On grids 3 and 4 the 64-to-128 step changes
in travel above 10 nm at the reporting clocks were below 1.50%.
At 70 MPa on grid 3, core slip at 6 µs is still only 1.013, 1.067,
1.081 nm and friction work .00977, .01028, .01042 J/m. Percent differences
for tiny terms can exceed 2% even on the last grid, including radiation
at 2 µs and AT1 growth near cancellation. The low-load radiation at
1 µs also changes by 6% around $9\,10^{-23}$ J/m. Keep these comparisons
separate from late work and resolved slip.

The fine grid half-length 10 nm brackets only touch at 8.25 µs on
the two full histories. A common 7.75 µs restart through 8.5 µs at
8, 16, 32, 64 and 128 steps/µs gives 34.139, 33.755, 33.826, 33.835
and 33.837 nm. The finest bracket is **8.250–8.257813 µs**. The
finest two ages at 8.5 µs are .966732 and .966730 s. Formation of the
column shifts between 7.9253 and 7.9346 µs, well before measurable
slip. The bracket is conditional on the grid and parent.

## Work, checks and failed attempts

Cumulative amounts at 16 µs in J/m, with relaxed preparation removed.
The defect uses unrounded values. The rate-dependent resistance is
split into friction and radiation.

| Grid, steps | S / N (MPa) | Wall | Bulk | Recoverable shear | AT1 | Friction | Radiation | Defect |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4, 64 | 30 / 6 | 6321.925 | 6305.994 | 9.1083 | .01227 | 3.9473 | 2.8632 | 1.71e−6 |
| 2, 256 | 82 / 6 | 47213.839 | 46980.989 | 131.7938 | 52.0111 | 17.6932 | 31.3518 | .000148 |
| 3, 128 | 82 / 6 | 47213.280 | 46968.194 | 136.7961 | 56.4040 | 18.4237 | 33.4623 | .000547 |
| 4, 128 | 82 / 6 | 47213.046 | 46964.914 | 137.8970 | 57.3844 | 18.6127 | 34.2370 | .000591 |
| 4s, 64 | 82 / 6 | 47213.002 | 46964.581 | 138.0520 | 57.4269 | 18.6311 | 34.3089 | .002099 |
| 4, 64 | 82 / 70 | 47276.578 | 47214.906 | 9.7547 | .01037 | 47.5276 | 4.3796 | 5.00e−6 |

No work enters through fixed walls. Grid 4 at 128 steps releases
144.5561 J/m during the strong low-compression hold. Recoverable shear
increases 74.6532, AT1 51.0272, friction consumes 8.2848 and radiation
10.5907 J/m. The hold defect is .000214 J/m. All seven time halvings
give final changes below .010% for the six work and storage quantities
and .023% for measured station travel. Spatial comparisons are less
precise. For example radiation changes by about 2.3% from grid 3 to 4.
The fine and shifted grid results are much closer. The 2% goal is
**not met uniformly** across fields, times and grids.

For the 24 complete histories, 6,501 accepted steps, 35 discarded
crossings and 14 first releases of existing zeros were checked. The
second-lowest virgin margin at contact exceeded .0117. All 70
wider one-sided probes had the expected sign, with magnitudes above
$1.58\,10^{-7}$. Independent feasible variations disagreed with the
direct derivative by at most $3.55\,10^{-13}$ normalized, including the
existing-section tests. In a separate Jacobian check, central differences
of the original residual followed by one condensed solve recovered mixed
and phase increments with relative errors below $2.3\,10^{-12}$ and
$4.6\,10^{-9}$ respectively at perturbation $10^{-4}$.

| Reconstructed quantity, full histories | Maximum | Limit or interpretation |
|---|---:|---|
| Momentum / divergence | 1.93e−18 / 2.70e−23 | 1e−13 in the mixed scaling |
| Phase obstacle | 1.031e−12 J/m | .99344 of the local tolerance at worst |
| Normalized projection | 3.18e−13 | 5e−10 |
| Bound ordering | 0 violations | Parent ≤ midpoint ≤ endpoint < 1 |
| Both inventories and $I A-U$ | 4.75e−19 m | 1e−15 m, relative error ≤ 1.63e−9 above 10 pm per stage |
| Travel / cumulative local shear variation update | 1.66e−24 m / 7.78e−20 | Local variation dimensionless before integration |
| Resistance / age | 1.38e−6 Pa / 5.43e−20 s | 1e−4 Pa / 1e−13 s |
| Work identity | 2.82e−11 J/m | 1e−9 J/m |
| Fixed-profile weakening indicator | .489 | Below 1 |

The separate short replays also passed these gates. All new groups
had a single positive coefficient at their first two stages and a
station defect below $1.54\,10^{-14}$ relative to peak new slip.
The minimum active capacity was $2.27\,10^{-52}$ m/Pa. No floor was
used. A positive reconstructed capacity does not certify sub-resolution
movement.

**Numerical failures are retained.** A first coarse endpoint iteration
at 7.280960–7.312500 µs held the midpoint capacity while doubling the
slip. It approached a negative reaction (−74.0 MPa) and 149.54 MPa
cohesive traction. The dense attempt reported ill-conditioning and
exhausted 60 iterations. Its last working row 683 missed the worst
original violation, −15.156 J/m at row 27. A finer dense trial also
produced conditioning warnings and was discontinued. The sparse
form uses equivalent elimination and predicts the change of capacity
by extrapolating phase and displacement. The predictor is never
accepted without solving the endpoint. A second failure on grid 4 at
8–8.0625 µs alternated nearly parallel directions in a tiny column.
Working row 66 hid a −.08302 J/m violation at row 63. Pivoting one
waiting bound row at a time in this regime resolved the search. Both
retained native parents pass on replay at the same duration, with 12
and 22 corrections and worst phase errors $2.78\,10^{-14}$ and
$1.84\,10^{-13}$ J/m. Neither requires a new physical assumption.

The original coarse 64-step path retained five retries during the
second bracket with secants alone. Both states in each first crossing
and its accepted replay reproduced every field after reload. A separate
clean run of that path reproduced all 3,982 native arrays numerically.
The expanded intact control initially missed the work threshold with a
naive sequential area sum (1.775e−9 J/m error). Extended-precision area
summation agrees with the analytic affine work without changing the
threshold. The hold check likewise uses the extended-precision elapsed
time when testing exact clock equality.

## Reproduce and review

Run at the worktree root. The first command rebuilds the evidence in
a fresh build directory. The last two lines redraw the figure from the
compact archive. The optional supplied Stage 18A cross-check runs when
present. The independent continuous reference and the cap checks are
in the tracked sources.

~~~bash
bash refactoring/phase-field-fault/results/finite-seed-entry/verify.sh
p=refactoring/phase-field-fault/results/finite-seed-entry
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python3 "$p/figure.py" "$p/data"
~~~

Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2
on this checkout, with extended precision in NumPy. No MPI. The measured
paths used single-threaded workers with up to four concurrent solves.
The reproduction script serializes them. Wall times include checkpoint
writes and competition for CPU and exclude preparation and later audits.
No Krylov solve is involved. In total 14,028 stage calls and 27,345
sparse factorizations include bracket trials, restarts and bound pivots.
At 82 / 6 MPa the grid 4 paths took 320 and 425 wall seconds for
174 and 337 accepted steps, 1,734 and 2,528 corrections. The refined
path used 140 user CPU seconds. These are private direct-solve costs,
with no implication for production performance.

Case identifiers are cells per ℓ, added strike cells, compression in
MPa, peak wall shear in MPa, nominal steps per ramp, then optional box
half-dimensions. For nominal steps starting below 7 MPa on the ramp
use eight substeps. Events further subdivide this grid. Use seconds
except columns labeled us, ordinates in ℓ, rates m/s and net slip,
travel and integrated local variation in m. Preparation, controls,
scalar cap, pilot and support tables are separate. The checks table
holds extrema, minimum time steps, number of still-intact stations,
initial energy and costs. In samples, d0–d3 refer to offsets
0, .25, .5 and 1. Station suffixes 0–4 refer to core, .25, .5, 1
and first beyond the support face. Zero age denotes no clock. Blanks
at interpolated positions mean no pair of live neighbors. The profiles
table contains the three Bernstein centerline values per cell. The
halving table gives absolute differences, their times and percentages
relative to the finer result, omitting percentages for slip and travel
at or below 10 nm. In the narrow replay, parts counts subdivisions of
.0625 µs. In the other replays it counts steps per µs.

The call path is the run loop → two constrained or released field stages
→ local section inversion and coupled sparse correction. Entry searches
rebuild from the same parent. The history audit reads the two native states
and recomputes the uncondensed equations. Read the governing equations
first, then the stage solve, the acceptance loop and the independent
directional checks.

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
refactoring/phase-field-fault/results/finite-seed-entry/coupled.py
refactoring/phase-field-fault/results/finite-seed-entry/run.py
refactoring/phase-field-fault/results/finite-seed-entry/verify_history.py
refactoring/phase-field-fault/results/finite-seed-entry/variations.py
~~~

**Smallest next test for review.** Continue only the 82 / 6 MPa fixed-wall
hold from the accepted 16 µs endpoints on grids 3, 4 and 4s, with a
matched time halving. Stop at a further finite-target decision or a
predeclared longer hold limit. Test whether both levels continue into the
old ligament or their movement decays. Keep the material plane and
regularization fixed. This extension, mechanical-state transport and
geometry evolution have not been started.
