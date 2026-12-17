# Stage 18C · Verification and reproduction

All work is private. The normal ASPECT solver is unchanged. The private
entry point constructs a stationary plane, checks or prepares the parent,
then calls the existing Stage 18B two-stage solver and event bracket.
Plane owns the obstacle and surface variation. Bordered changes the sparse
linear factorization. The stage state owns the physical history. The
advance loop owns trials, pending releases, clock subdivision, the physical
audit and publication. Start with these files and the unchanged equations.

~~~text
refactoring/phase-field-fault/results/directional-seed-growth/advance.py
refactoring/phase-field-fault/results/directional-seed-growth/hold.py
refactoring/phase-field-fault/results/directional-seed-growth/linear.py
refactoring/phase-field-fault/results/finite-seed-entry/coupled.py
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
~~~

## Cancellation control

The unmodified incremental formulation rejects an endpoint at **27.875 µs**
on grid 3 with a 64-step parent at 16 and 128 steps per 8 µs thereafter.
The free coefficient is row 170, zero-based indices (normal cell 1, strike
cell 0, local 2,2), d = .14306911584003. Units in this table are J/m.

| Same rejected state | Row |
|---|---:|
| Solver with prepared gradient plus assembled increment | 6.194303e−13 |
| Independent gradient, jumps and mean traces | 7.339429e−13 |
| Exact Bernstein moments and explicit mechanical derivative | 7.345058e−13 |
| Original acceptance ceiling | 6.944444e−13 |

The review reported 7.351e−13. The last digits differ. The failing clock,
direction of the discrepancy and classification agree. Surface +4.50713894
and drive −4.50713894 almost cancel. Replacing only the surface evaluation
moves the directly reconstructed residual by −1.14321e−13, giving
6.196215e−13. The remaining difference from the actual solver row comes
from the evaluation of the mechanical terms. In the cancellation table,
`incremental` uses that same reconstructed drive. The actual matrix value
is in the final row of the residual history.

Solve again from the unchanged incoming state and duration, with direct
gradients and traces **inside** Newton. The original linear solve and the
bordered solve both require 11 corrections. The latter changes phase
by at most 1.76e−15 from the rejected proposal. Its independent row 170 is
6.19772e−13, the maximum over both stages is 6.24852e−13 and the work
identity error is 5.04e−15 or less. No adjustment after acceptance.
The initial independent moment implementation used the full one-sided
test slope in the average. It disagreed by .00267902 J/m. The corrected
mean has the factor 1/2. A deliberate doubled-slope control retains this
failure.

The fixed-row comparison at 16.125 µs gave identical correction counts
(7, 12, 8, 7 on 3, 4, 4s and the enlarged 3). The largest changes between
the two factorizations were below 4.34e−18 in phase and 1e−22 m in slip.
For example, on grid 4 the reference and bordered solves cost about 1.39
and .47 CPU s. On 4s they cost 1.46 and .35. These are small local timings.
An exploratory elimination of exterior unknowns alone gave a singular
mixed block. It was discarded before the measured runs.

## Gates, ties and failure evidence

Across **17 paths**, 15 reached 40. The two physical stops are reported
below. Values include newly computed stages only, with earlier histories
covered by the Stage 18B record. The first two column labels refer to
the main paths and the separate short replays. Entries are rounded up.

| Maximum error or guard | Main | Replays | Required |
|---|---:|---:|---:|
| Phase inequality or free residual / local tolerance | .99809 | .99701 | < 1 |
| Mass-scaled projection | 3.15e−13 | 3.20e−13 | < 5e−10 |
| Signed inventory, m | 3.81e−19 | 2.55e−19 | < 1e−15 |
| Age, s | 5.43e−20 | 5.43e−20 | < 1e−13 |
| Signed law, Pa | 1.16e−6 | 3.49e−7 | < 1e−4 |
| Travel, m | 6.62e−24 | 3.31e−24 | < 1e−15 |
| Local shear variation | 9.26e−19 | 2.71e−19 | < 1e−15 |
| Work identity, J/m | 7.77e−11 | 1.60e−12 | < 1e−9 |
| Weakening guard | .99571 | .28489 | < 1 |

Every stage also checks bound monotonicity, $d<1$, the original mixed
rows, nonnegative work in each dissipation channel, positive age on live
sections, zero inactive fields, and the exterior rows. The quadrant phase
tolerance is $10^{-10}h_s/3$ in SI. Main momentum and divergence errors are
below 1.96e−18 and 2.65e−22 against 1e−13. Maximum relative inventory
error above 10 pm is below 4.70e−10. Largest accepted main half-step
travel is .42890 state distances or less. No detached positive cell
component, loss of the last intact cell layer or imposed exterior phase
occurred on an accepted step. At 40 the three original strong disks
retain at least 2.66 ℓ of intact strike cells and 1.66 ℓ of normal cells.
Margins at still-virgin columns can approach zero at events.

There were 48 located entries in the computed intervals, each with one
column and eight tied stations, 476 bracket probes. Widths are at most
1.251e−13 s. At the first grid 3 hold release the new midpoint peak
coefficient is 1.85e−32 and the largest signed slip is 3.39e−37 m.
Absolute compatibility at that scale does not resolve an amplitude.
The two event sides have 96 independent moment and feasible energy tests.
Across these and 26 local target or peak rows the largest moment versus
direct discrepancy is below 1.70e−15 J/m. The largest extrapolated energy
difference error is below 2.44e−12 J/m. Energy differences test scale.
They cannot resolve every root sign at the physical residual tolerance.

On 30 sides a residual was within one local tolerance of zero. Evaluate a
wider one-sided trial from the same constrained parent, moving by at most
.001 of the proposed duration. All four sign checks passed there. The
following localized signs differed (J/m). The final column gives the
independent energy derivative on that wider trial.

| Grid 3 case, step and side | Original | Direct | Moments | Wider |
|---|---:|---:|---:|---:|
| 6 × 4 disk, 118 high | −1.95e−18 | −5.92e−17 | +1.95e−17 | −2.15e−5 |
| Square disk, 127 low | +4.34e−18 | −1.36e−16 | −8.30e−17 | +3.38e−5 |
| 8 × 6 long seed, 88 low | +2.17e−18 | −9.00e−18 | −3.19e−16 | +2.07e−4 |

No event was reassigned on the strength of these sub-tolerance signs.
There was no second pending entry. The driver refuses to bracket with a
release pending and would carry that release through subdivision.
The first discarded 20.25 µs proposal, both bracket sides and the
outgoing step replay exactly. Omitting the release gives an inactive
margin −.003586. A full native restart at 20.153726 reproduced **all 161
remaining accepted steps**, every midpoint and endpoint array, both bound
sets, release flags and queued clocks, with two further events.

At 24.75 on the 8 × 6 long seed, the last admissible exterior margin,
trial midpoint and trial endpoint are +.00058754, +.00027989 and
−.00002784. The failing strike wall row is −8.05548e−5 J/m by both
direct evaluation and moments. On the wider long seed it is the
weakening guard that fails at 38.875. Both rejected proposals repeat
exactly from their own native parents. No checkpoint from a rejected
state seeds a continuation.

## Time resolution

For each disk continuation the input label is
`grid-shift-compression-shear-cadence-width-height-half_length`. Shift 2
adds two strike cells. Widths, heights and straight half-lengths are in ℓ.
A trailing 64 on the grid 3 cadence-128 case indicates **conditional**
refinement after 16 only. Both other 128 cases use their own refined
ramps. The two fine meshes, grid 3 and its conditional path are compared
at common clocks. Clocks supplied by previous parents are included in
observations. The 46 common pilot rows through 40 agree to 1.12e−12 ℓ
on .002, .020 and .050 axes and 2.97e−11 J/m on AT1. No 48 µs extension.

For full time halving on grids 3 and 4, 40 µs differences in principal
axial extents are below .000025 ℓ. Near-center slip differs by less than
1 nm. Over recorded 8, 16, 24, 28, 32 and 40 clocks the largest relative
travel change at the specified live stations with at least 10 nm on both
paths is 1.496% at 8 and below .163% thereafter. The corresponding maximum
changes of cumulative friction and radiation are below .014% and .011%.
This does not qualify smaller slips or intermediate pointwise rates.

Use the same parent for duration subdivisions 1, 2, 4, 8 at the first
targets and up to 16 at the maximum positive endpoint acceleration of
each selected path after 16. At 1.75, one state distance of travel is
bracketed by 16.5625–16.578125 and .020 by 20.96875–20.984375. At the
original +.50 position .020 is bracketed by 23.96875–23.984375.
The seven grid 3 marker windows change added travel by less than .070%
and each dissipative work by less than .004% from 1 to 8. The coarse
long-seed +1 brackets narrow to 21.203125–21.21875 and
26.703125–26.71875. Added travel changes by .55% or less there.

Peak positive endpoint differences per second at the **same station**
in each window are in $10^6$ m/s². The final two columns compare the
largest inverse-coordinate excursion at that station and the added
travel over the same interval.

| Case and station in ℓ | 1 | 2 | 4 | 8 | 16 | X, 1 → 16 | Added nm, 1 → 16 |
|---|---:|---:|---:|---:|---:|---|---|
| 3, 2.99338 | 2.188 | .474 | .022 | .033 | .041 | 23.52 → 1.03 | .389 → .372 |
| 4s, 2.97654 | 2.535 | .589 | .870 | 1.144 | 1.604 | 3.32 → 6.73 | 2.656 → 2.637 |
| 4 refined, 2.97458 | 2.931 | .221 | .356 | .456 | .420 | 1.92 → 1.32 | 1.404 → 1.412 |
| Wide long seed, 4.44917 | 7.701 | .575 | .926 | 1.231 | 1.396 | 4.53 → 2.77 | 7.899 → 7.900 |

The largest pilot value occurs on a 1.623 ns split starting at 18 µs,
and the refined grid 4 value on a .243 ns split starting at 37.3125 µs.
The maxima move inside the windows and do not settle. Global inverse
excursions still reach 30.57 on the 4s replay, including entry. Grid 3
has a 4.4% change of sub-nm travel, outside the relative goal. Its peak
endpoint speed drops from .273 to .00144 m/s, while maximum **midpoint**
speed at that station changes from .00147 to .00140 m/s. Endpoint
inversion and event splits make derivative peaks particularly sensitive.
The small net work error cannot certify them. Retain these failures of
rate resolution separately from finite marker passage.

## Cost, scope and recovery

Single process per case, one numerical thread each, up to four workers
locally. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2.
The measured path totals count trials, constrained probes and repeated
steps in each driver, excluding Stage 18B computation, postprocessing
and unsuccessful development runs. Times are CPU seconds. Each correction
uses sparse direct LU, with no Krylov iterations. Parallel wall times
overlap. Main costs in the original box start from 16, including the
conditional refinement. Fresh runs start from relaxation.

| Path | Accepted | Entries | Stage solves | Corrections | CPU s |
|---|---:|---:|---:|---:|---:|
| 3, 64 | 195 | 3 | 474 | 2243 | 59.8 |
| 4, 64 | 196 | 4 | 458 | 2294 | 115.3 |
| 4s, 64 | 196 | 4 | 500 | 2451 | 137.6 |
| 3, 128 conditional | 387 | 3 | 822 | 3720 | 100.7 |
| 3, 128 | 387 | 3 | 824 | 3729 | 101.9 |
| 4, 128 | 388 | 4 | 878 | 4064 | 207.0 |
| All 17 main paths | 5467 | 48 | 12134 | 40530 | 1628.0 |
| 56 short replays | 1043 | 15 | 2468 | 10111 | 445.1 |

The wider long seed required 100 rejected full steps for the unchanged
.43 age guard. Each accepted subdivision satisfied it. The local marker
replays added three retries. These counts exclude event splits and the
two terminal failures. Originally the private loop also stopped after
20 cumulative retries, including successful splits on earlier intervals.
At retry 21 the rejected ratio was .466019 and its accepted half had
.232804. The final driver bounds subdivision by duration on the current
step, retaining the original 1e−13 s lower safeguard. Rerunning from
preparation reproduced all 298 saved steps preceding that stop.

Other retained interruptions were a missing restart import on the first
long-seed attempt and a terminated weak pilot process. Their 88 and 191
saved steps respectively matched every array after fresh reruns. At the
first physical stop the initial driver had flushed diagnostics through
240 of 244 accepted steps. Recomputed the last four plus the rejected
proposal from native data, requiring exact state equality, then rebuilt
the counters from the logged correction count, probes and replay. That
path uses observed process times including startup. The final driver
flushes on physical rejection. The native build tree retains original
logs, trials, all accepted states and unsuccessful calculations locally.

## Reproduction and archive

Run at the repository root. The first command is the serial equivalent
of the measured batches, reusing the verified parent directory. Omit
its argument to regenerate the eight required parent paths with the
Stage 18B driver and independent checks. The script creates a new build
directory and expects the incremental regression to fail on this
platform. Last-bit results, especially localization, may depend on
extended precision and sparse LU. A different rejection requires checking
the printed original residual and the archived pair before comparing.
The optional pilot archive is used only when available.

~~~bash
bash refactoring/phase-field-fault/results/directional-seed-growth/verify.sh \
  "$PWD/build-18b-b445432c7/work"
~~~

To regenerate figures independently of the native runs, replay the
archived failure, or restart from the first bracket in a fresh directory,
use the commands below. The compressed native checkpoint stores both
stage states (time, load, mixed field, phase, resistance, rate, age,
birth, signed slip, travel and local variation), both bound masks, next
release and queued times. Keep the same case metadata. The named resume
operation emits the remaining suffix with fresh step numbering.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONOPTIMIZE
p=refactoring/phase-field-fault/results/directional-seed-growth
q=$(mktemp -d "$PWD/build-18c-review-XXXXXXXX")
export MPLCONFIGDIR="$q/mpl"
cp "$p/data/"{fields.npz,axes.csv,stations.csv} "$q/"
python3 "$p/figure.py" "$q"
PYTHONPATH="$p" python3 -c 'from diagnose import repair,Path,sys
repair(Path(sys.argv[1]),Path(sys.argv[2]))' "$p/data" "$q"
python3 "$p/restart.py" --resume 3-0-6-82-64-6-4-0 "$p/data/step0034.npz" "$q/resume"
~~~

All production paths remain untouched. The verification run used the
same individual commands as the recipe with distinct worker destinations.
The serial wrapper passed shell syntax checking. The repeated reduction,
compressed field arrays and four regenerated figures compared byte for
byte. No repeat of the entire serial computation is included in cost.

~~~text
refactoring/phase-field-fault/results/directional-seed-growth/data
build-18c-3a21c338b/work
build-18c-3a21c338b/local
build-18c-3a21c338b/original
build-18c-3a21c338b/resumed
~~~

Tables are grouped by role. The case key is defined above. Distances and
widths use ℓ. Values are SI except for clocks marked `us`, nominal load
labels in MPa, and the exceptions listed here.

* **axes, direction, uncertainty, energy, matched** give snapshots, window
  differences, measured sensitivity, energy changes and slip-bracketing
  pairs. Window start and end are µs. Extra windows overlap. Never
  sum them all. AT1 in axes is relative to relaxed preparation.
* **passages, traces, wake, stations** give all target tests, face values,
  transverse widths and native station histories. Passage left/right are
  µs and birth is seconds. 002, 020, 050 and 100 are phase in thousandths.
  Unformed station age zero is a sentinel. Station L is travel in m.
* **preparation, intact, halving, pilot_difference** give controls, temporal
  comparisons and differences from the optional archive. Halving changes
  are nominal minus refined. A relative station value requires at least
  10 nm on both histories.
* **checks, events, rows, limits, retries** give physical extrema, entries,
  independent variations, both terminal failures and every rejected age
  increment. Main speed and acceleration summaries use the extension
  after 16. CPU and wall costs are seconds. The cancellation, residual,
  linear, restart and resumed tables cover the control tests.
* **local, local_rows, peaks, replays** cover the short refinements,
  independent moving-row derivatives, midpoint and endpoint rate histories,
  and audit extrema. In local, begin/end use µs, left/right and at use
  seconds. The local column integrates the increment of absolute local
  variation through the section in m.
