# Stage 18E verification record

Baseline 26a68be1e9e9f0c1530493c14695b49a51a78eda,
experiment/nodal-cohesive-friction. Tracked tree clean at entry.
The plan was committed at 5bd804514 before inspecting new paths.
All changes are private measurements or documentation. No change
to the simulator, prescribed geometry, equations, acceptance,
production defaults or previous evidence.

## Paths, steps and acceptance

Twelve prior histories supply 9,111 accepted steps. Five use the
18B/18C parent validation and seven the 18D case identity. Nineteen
new histories supply 9,402 more steps. Check the initial state,
prescribed loading, stage chronology, actual terminal time and
the prior step counts and outcomes on reuse. Record the case SHA256,
first and last file hashes and SHA256 of the ordered concatenated
binary step hashes for every trajectory. Raw hashes identify these
specific files. See below for numerical restart identity.

Use the original schedules. For the 8 µs ramp and hold the nominal
spacing is .125 µs with eight subdivisions on early ramp intervals
starting below 7 MPa. The 800 µs ramp starts with at most .25 µs
through 7 MPa, then uses successively smaller ceilings from 4 to
.25 µs, followed by a .25 µs hold ceiling. Halved paths use the
prior nested schedule from preparation. Entry and split points add
targets. Across all histories accepted steps range from 7.706e−11
to 4e−6 s. No step straddles the load corner.

Reconstruct both stages for every accepted step. Twenty-four 8 µs
paths finish the 32 µs hold. Seven 800 µs paths stop at the exterior.
All 31 reach the requested core-slip markers. The table covers
37,026 accepted stages. Bounds below are rounded outward.

| Quantity | Observed bound | Acceptance |
|:---|---:|---:|
| Mixed momentum / divergence | 1.93e−18 / 1.11e−22 | < 1e−13 |
| Phase violation / row tolerance | .999266 | < 1 |
| Projected phase violation | 3.96e−13 | < 5e−10 |
| Compatibility and signed inventory (m) | 3.67e−19 | < 1e−15 |
| Local shear change error | 3.57e−19 | < 1e−15 |
| Friction (Pa) | 3.94e−7 | < 1e−4 |
| Gauss aging audit (s) | 5.44e−20 | < 1e−13 |
| B + Q error (s) / relative | 1.43e−17 / 1.98e−17 | absolute < 1e−13 |
| Accumulated absolute travel difference (m) | 0 | < 1e−15 |
| Half-step travel / Dc | .429095 | ≤ .43 |
| Original weakening test | .54629 | < 1 |
| Normalized exterior reaction | ≥ .00011670 | > 0 |
| Polarized work identity (J/m) | 6.08e−11 | < 1e−9 |

The row tolerance is $10^{-10}h_s/3$ with $h_s$ in metres.
The intact layers and single positive support component survive at
every accepted stage. Every sampled contour is connected on both
the 8 and 16 subdivision checks at 557 snapshots. Subgrid structure
is outside the test. No negative midpoint velocity occurred in these
paths. A separate rest and reversal control exercises absolute travel.

The prepared obstacle, relaxed coefficients, coordinates, clock
values, support edge and energy agree exactly on corresponding
common windows on each mesh. The largest difference of direct and
matrix AT1 energy is 1.43e−12 J/m or less. Independent strip
quadratures agree within 9.73e−21 m for mean travel and 2.04e−19 m²
for phase gain. All sampled live ages close within 1.45e−18 s.
The 14 shortened 70 µm solves used 168 stage calls and 1,098
corrections. Their slip errors are below 5.66e−19 m and their
largest phase ratio is .815 or less. They remain separate from
the accepted trajectories. Cumulative accounts including the
time-discrete work defect close within 4.62e−14 J/m at the markers.
Every interval classified as held has zero wall work.

## Entry localization and disagreements

All 145 new brackets have one controlling original row, 1,576
probes in total, maximum bracket width 2e−12 s and separation
from the next intact row above .00319 J/m. Each outgoing release
creates eight clocks. The 93 prior births are counted separately.
Both signed tests of every new bracket are retained, including
disagreements inside the very narrow final interval.

| Independent test | Sign disagreements out of 290 | Largest difference from native (J/m) |
|:---|---:|---:|
| Reconstructed shear | 3 | 2.11e−16 |
| Exact AT1 moments with native mechanical quadrature | 11 | 6.86e−16 |
| Extrapolated one-sided energy differences | 46 | 1.09e−12 |

For instance on grid 3, 6 × 6 at 10.368362433 µs, the low side
of step 127 has row 54 equal to +4.34e−18 J/m in the solver,
−1.36e−16 from direct shear and −8.30e−17 from moments. Surface
and driving terms are opposite at 2.728799669636717 J/m. Both
analytic discrepancies are small compared with 6.94e−13 J/m
tolerance. The energy probe alone cannot decide this last sign.

On grid 3, 12 × 8, step 364 high, row 90, the native value is
−2.17e−17 J/m and the original energy probe gives +1.05e−12.
Repeat the positive perturbation at fixed load and multipliers,
solving for the mixed response each time. Use exact AT1 moments
and the rational change of $H_d/(1+H_d)$ in the virgin cell.
Extrapolate two successive one-sided differences. As the smaller
phase perturbation goes from 5e−7 through 2.5e−7 to 1.25e−7 the
absolute discrepancy from the moment derivative falls from
1.05e−12 to 2.62e−13 to 6.57e−14 J/m. At 7.8125e−9 it is
5.96e−16 J/m. Row 54 shows the same initial factor of four.
This localizes the leading energy discrepancy to the finite
perturbation. It leaves the last floating-point sign ambiguous.

Repeat the solves no farther than .001 of the proposed interval
outside each bracket. **All 290 signs agree** across native rows,
direct reconstruction, moments and energy, with smallest moment
and energy magnitudes above 1.61e−6 J/m. These checks support the
crossing and released column. No native branch or tolerance was
changed to resolve a last-bit disagreement.

## Terminal reactions

Every stopped trial was reproduced from its saved parent, including
the bracket search where applicable. Times below are µs into the
hold. Gap is the distance from the positive strike support to the
wall in ℓ. The last column gives the row-weighted RMS shear at the
last accepted endpoint and first failing stage, in MPa.

| Box | Grid | Accepted through | First failure | Row | Gap | RMS |
|:---|:---|---:|:---|---:|---:|:---|
| 6 × 4 | 3 | 19.375 | end 19.488188 | 155 | 2.333 | 84.98546 → 85.00686 |
| 6 × 4 | 3 half | 19.375 | end 19.488612 | 155 | 2.333 | 84.98541 → 85.00688 |
| 6 × 4 | 4 | 18.375 | end 18.500 | 209 | 2.250 | 84.98807 → 85.01182 |
| 6 × 4 | 4s | 18.250 | mid 18.3125 | 227 | 2.308 | 84.99139 → 85.00327 |
| 8 × 4 | 3 | 29.750 | mid 29.8125 | 209 | 2.667 | 84.99504 → 85.00752 |
| 6 × 6 | 3 | 20.500 | mid 20.5625 | 155 | 2.000 | 84.98966 → 85.00169 |
| 8 × 6 | 3 | 24.000 | end 24.125 | 209 | 3.333 | 84.98231 → 85.00589 |

All controlling rows are at the strike wall on the symmetry plane.
For the accepted, private midpoint and private endpoint of all
seven cases, both the cell and surrounding stencil are intact,
the multiplier vanishes, and the surface row reduces to its mass.
Q2 reconstruction with 4 × 4 and 6 × 6 quadrature differs by at most
1.50e−8 Pa. The normalized independent reaction differs from the
native row by less than 6.94e−16. In the nominal 6 × 4 case the
private midpoint is at 84.99616 MPa. Using the **unweighted**
endpoint cell gives 84.80351 MPa, the wrong reaction sign.
This is exterior loss of admissibility while the support is still
well inside. No diagnostic continuation was used.

## Rejections, restarts and raw bytes

The 19 new paths had **125 rejected attempts followed by splits**,
115 for half-step travel and 10 for moving-station excursions.
These all occurred on the two slow paths. There are also the two
terminal wall attempts above. Rebuild the entire target list from
the nominal schedule and entry/split records. Reapply the failed
increment check to each private proposal. Verify the unchanged
parent, pending release and revised queue, including at the two
terminal failures. Both final wall attempts followed travel splits
and had no accepted file at that step. The first queue checker
omitted these last attempts and failed its count assertion. Including
them reproduces all targets, with 47 remaining for 6 × 6 and 10 for
8 × 4. No history was edited. The private digest concatenates binary
SHA256 hashes of retry and split files in order, then the failed
parent and proposal. The new driver runs had no failed free row.
The retained 800 µs 4s history includes the documented 18D rejected
row 56 and subsequent split, and the retained 14 × 8 history uses
the 18D interrupted-run join. Their original evidence is unchanged.

On the 8 µs, 8 × 4 nominal path, deliberately reject the first
outgoing step from 5.733546365 µs with column 4 pending. The
restart queue begins at 5.741773182 and 5.750000 µs. Both halves
match the direct split. Three wrong-case restores are rejected.
Restarting separately at 36.5 µs reproduces the high bracket and
all 29 remaining accepted steps.

Three new local processes received exit 143. The cause of the
signals is unknown. Preserve the prefix and restart from the last
paired audit and counter flush. Only use the separate joined
history after verifying every repeated file.

| T (µs) | Grid | Box | Flushed step | Repeated steps | Final steps |
|---:|---:|:---|---:|---:|---:|
| 8 | 4 | 8 × 4 | 300 | 44 | 370 |
| 8 | 3 | 9 × 8 | 200 | 7 | 368 |
| 8 | 4 | 12 × 6 | 300 | 10 | 371 |

Across the split, late replay and interruptions, **2,511 of 2,511
arrays** match in shape, dtype, exact values and every value bit,
including signed zeros. On this little-endian x87 build there are
10 value bytes in the 16-byte long-double slot. None of the 93
compressed files is byte-identical. Their array-byte differences
are confined to padding. Rerunning the release test and all table
reductions from the measured paths in a second directory reproduced
the CSVs and PNGs byte for byte except for the padding count in
the identity table. That count changed from 24 to 25 for the two
halves. All 54 arrays in those two files match in value bits in
both runs. Raw checkpoint digests are provenance, unsuitable as a
numerical portability criterion.

Two observer development errors (a duplicate case field and an
import resolving to an older checks module) were corrected before
the completed exports. No change to a trajectory was involved.

## Optional independent review archive

CSV only, SHA256
`120adeb9032b8ee315556e07ef7caf81b58c6b697488a31a6d725d83fa535fc4`.
The external review reports NumPy 2.3.5 and SciPy 1.17.0. Here
Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.
The 80 µs comparisons lie outside this stage. Of 456 numerical
comparisons, 67 parsed floats are exactly equal. There are no
external checkpoint arrays to compare bitwise. Representative
maxima below use absolute difference and difference divided by
absolute external value separately.

| Field | Maximum absolute | Maximum scaled |
|:---|---:|---:|
| Box travel (µm) | 6.06e−12 | 2.86e−12 |
| Box age (ms) | 4.79e−10 | 3.03e−12 |
| .020 strike (ℓ) | 4.19e−12 | 1.69e−12 |
| Hold time (µs) | 4.71e−10 | 1.24e−9 |
| Aging source (µs) | 6.12e−9 | 1.07e−9 |
| Normalized wall row | 4.45e−16 | 4.92e−12 |

Acceptance, entry counts and retries agree in the three pilot
checks. Stage calls / corrections here versus external are
846 / 3445 versus 856 / 3491 for 8 × 4, 866 / 3470 versus
882 / 3529 for 6 × 6, and 2152 / 6637 versus 2154 / 6647 for
the 800 µs 6 × 4. The largest correction difference is 59
(1.67% of 3529 to three significant digits). The largest
phase-ratio change is 8.37e−5, and a 1.52e−12 J/m change in the
small polarized-identity residual scales to 8.75%. The solver
work and small residuals differ across builds. Without the
external per-step arrays we cannot identify its first differing
iteration. The primary reported physical contrasts agree.

## Resource use

No MPI or Krylov iterations. Up to four concurrent local Python
processes, one numerical thread each, sharing CPU. Each correction
uses bordered sparse LU with residual correction. The first two
new cases took 98.54 and 117.97 CPU s, supporting the full second
rectangle and both optional slow sides within the four-hour budget.
The nominal 6 × 4 reference cost 89.06 CPU s in 18D. Its 8 µs
ramp plus 32 µs hold used 876 stage calls, 3,541 corrections and
no retries. Reusing that time here does not constitute a fresh
timing comparison.

| New group | Paths | Steps | Entries | Splits | Calls | Corrections | CPU s |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 8 µs, 3 | 6 | 2209 | 37 | 0 | 5318 | 21608 | 1174.43 |
| 8 µs, 3 half | 3 | 2169 | 18 | 0 | 4570 | 17363 | 637.85 |
| 8 µs, 4 | 7 | 2595 | 61 | 0 | 6674 | 29731 | 3060.34 |
| 8 µs, 5 | 1 | 371 | 9 | 0 | 930 | 4203 | 318.18 |
| 800 µs, 3 | 2 | 2058 | 20 | 125 | 4718 | 15566 | 520.63 |
| Total | 19 | 9402 | 145 | 125 | 22210 | 88471 | 5711.43 |

The 12 × 8 grid-4 path alone cost 770.24 CPU s. Process elapsed
times for new solves sum to 21,367.17 s with overlap. The assignment
took about two hours wall time including analysis and writing.
Solver counters exclude preparation, the unflushed duplicate work
from interruptions and separate checks. The recorded audits,
observer passes and entry checks took 358.62, 118.64 and 243.41
CPU s respectively, excluding development reruns, auxiliary
replays and plotting. Entry checker process high-water RSS reached
297,348 KiB. Peak solver RSS was not separately sampled. Native
files and observer work use about 1.7 GiB of private space.

## Reproduction

Run at the worktree root with assertions enabled. This serial
equivalent uses a fresh destination and expects the prior native
roots in 18D, 18B, 18C order.

~~~bash
p=refactoring/phase-field-fault/results/front-and-walls
bash "$p/verify.sh" "$PWD/build-18d-b3d0d5773" \
    "$PWD/build-18b-b445432c7/work" "$PWD/build-18c-3a21c338b/work"
~~~

If those roots are unavailable, the prior reproduction script builds
the upstream parents and extensions in its own fresh root. Use the
first path it prints as `previous`.

~~~bash
bash refactoring/phase-field-fault/results/loading-timescale/verify.sh
bash "$p/verify.sh" "$previous" "$previous/parents" "$previous/extended"
~~~

This rebuild is additional to the measured 18E budget. An
uninterrupted run naturally lacks the three overlap records.
The optional pilot table needs the local review archive. To
regenerate just the figures from the committed tables use

~~~bash
p=refactoring/phase-field-fault/results/front-and-walls
out=$(mktemp -d)
MPLBACKEND=Agg MPLCONFIGDIR="$out" python3 "$p/figures.py" "$p/data" "$out"
~~~

The original local recovery commands used the following pattern,
executed once per interrupted case with the table's flushed step.
The native prefix and the new suffix live in distinct directories.
Run only in a private tree that actually needs that recovery.

~~~bash
a=refactoring/phase-field-fault/results/loading-timescale
r=$PWD/build-18e-26a68be1e
key=8-4-82-6-1-8-4
n=0300
python3 "$a/loading.py" "$r/resumed" "$key" "$r/work/$key-0-0-32/step$n.npz"
python3 "$a/resolve_rows.py" "$r" "$key" --join-resume
~~~

The original evidence is under the following private root.

~~~text
build-18e-26a68be1e
~~~

## Machine-readable tables

All committed CSVs and PNGs share the following directory.

~~~text
refactoring/phase-field-fault/results/front-and-walls/data
~~~

Case keys are ramp µs, grid, peak and compression MPa, schedule
refinement, W, H, extra strike cells, seed extension and hold µs
in that order. The short keys in the contact probe omit the default
final 0, 0, 32. Units are SI except dimensionless coordinates,
lengths and widths in ℓ, explicit µs, and the pilot fields with
units in their names. Tags h, u and x give elapsed hold µs, signed
core µm and signed µm at .01 ℓ respectively. direct70 is a separate
shortened solve, last the last accepted pre-stop point, travelDc
and travel3 the local absolute travel crossings. No sample extends
an unavailable path.

| Tables | Contents |
|:---|:---|
| preparation, audit | Common-window checks, relaxed energy, hashes and stage extrema |
| cost, entry_cost, observation_cost, shortened | New solver counters, verification timings and separate short solves |
| events, rows, contact | New brackets, both sides and wider probes, two perturbation sweeps |
| retries, queues, stop, wall | Private splits, revised targets, first failures, row and independent reaction |
| restart, identity, pilot | Release and suffix checks, byte and value tests, external discrepancies |
| snapshots, energy | Front, support, cumulative accounts and common-interval increments in J/m, mean travel and gain in m and m² |
| sections | Travel L and signed U in m, age components and two interpolation gaps in s, V in m/s, friction excluding radiation in Pa, two log observers |
| wake | Two DG traces, peak phase and normal half-widths. Zero width encodes **absent** |
| passages, fixed | Connected strike and normal levels, trace pairs at both bracket ends, formation and first-label events, separate fixed-site travel and slip brackets |
| arrival_changes | Lower and upper time differences in s from interval subtraction at the four fixed sites, blank if a corner is missing |
| effects, signs | Four corners, six physical differences and repeated-sign and amplitude screens. 0 fails, 1 passes, blank means unavailable or outside the screen |
| direction, distinction | Δs, Δr and D by run, then grouped minimum, range and threshold |
| sensitivity, resolution, interval | Pair changes including registration and quadrature, ranges at individual markers, and the full reference slip-interval test |
| extensions | Fixed-aspect changes and 12 × 8 to 14 × 8. Relative changes here use the second member |

Effects use L225 for point travel, mean for strip travel and gain
for the phase integral. Site suffixes such as 150 or 225 are in
hundredths of ℓ. Friction without a suffix in the energy account
is cumulative dissipation. Width and phase trace names use the
actual dimensionless position. D appears at u70 for the full
55–70 µm interval. Within signs, relative is the largest magnitude
divided by the corresponding starting value across repeats.
No sign decision follows from an unrepeated pair, a prescribed
coordinate or interpolation alone. A nonzero difference may have
a resolved sign yet still be small enough to pass the amplitude
or location target.
