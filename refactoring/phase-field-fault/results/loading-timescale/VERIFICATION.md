# Stage 18D verification record

Private Python finite elements, base b3d0d5773ec81d49576bccaf057b58ff10703b1b,
experiment/nodal-cohesive-friction. Clean tracked baseline. The plan was
committed as e45bcf324 before the new histories, the conditional duration
as 67eaffc34 before its run. No production change. No new accepted law.

## Cross-checks before interpreting the histories

* Fresh 8 µs, grid 3, 6 × 4. Direct surface rows and the bordered solve
  from preparation. The 217 reference entries include all earlier
  marker sides, absences, axes, core history and energies at the old
  snapshot times. All agree at table precision. The 144 optional pilot
  comparisons have maximum absolute difference 3.33e−11 or less in their
  respective units when applying the same order of interpolation.
* The eight reused 8 µs histories each passed a join to the tracked
  16 µs parent data and the native state or, for the fresh enlarged
  weak case, a match to preparation. Rechecked all 3769 steps, both
  stages, load at the stage time, clocks, inventories and work. No
  other ramp uses an 8 µs parent. The halved 8 µs history also begins
  at zero and uses the original 18B then 18C implementations.
* Nine original-box relaxed zero and intact affine controls include
  the 30/6 and 82/70 cases. Zero load leaves phase and mechanical
  history unchanged, with the unit aging source on existing clocks.
  The unseeded test checks the mixed field, stress, stored energy and
  the analytic derivative **on every original phase row** including
  the exterior. See the control values in RESULTS.
* At the first fresh release, 5.736849291 µs, column 4 is pending.
  Deliberately discard the first outgoing trial. On restart the target
  list for the tested interval must be [5.743424646, 5.75] µs. The
  previous accepted file has only 5.75 as the next target. The split
  checkpoint preserves the unchanged endpoint and column, and restores
  the revised pair. Both subsequent steps agree exactly array by array,
  including a separate command-line resume (27 arrays per file). Altering
  each of the ten independent case fields once rejects all ten restores.

## Accepted histories and entry signs

Across 27 histories, 19591 steps with two equilibria each, 20 paths
completed the hold and seven reached the stops below. The table covers
all accepted main states, including reused paths. The physical gates
are unchanged. Residuals are maximum absolute values unless normalized.

| Quantity | Observed upper bound | Required |
|---|---:|---:|
| Mixed momentum / divergence | 2.00e−18 / 2.36e−22 | < 1e−13 |
| Phase violation / quadrant row tolerance | .999767 | < 1 |
| Phase projection | 3.20e−13 | < 5e−10 |
| Compatibility and signed inventory, m | 4.72e−19 | < 1e−15 |
| Age, s | 5.44e−20 | < 1e−13 |
| Friction, Pa | 1.38e−6 | < 1e−4 |
| Travel, m | 6.62e−24 | < 1e−15 |
| Local shear variation | 9.07e−19 | < 1e−15 |
| Polarized work identity, J/m | 6.08e−11 | < 1e−9 |
| Half-step travel / Dc | .429095 | ≤ .43 |
| Original weakening measure | .999592 | < 1 |

The phase tolerance is $10^{-10}h_s/3$ in SI with strike cell size
$h_s$. All stages have monotonically nondecreasing coefficients below
one, both outermost cell layers intact and normalized exterior reactions
above 5.78e−5. Positive clocks, zero inactive histories and nonnegative
friction and radiation were checked. Relative inventory error above
10 pm is at most 1.86e−8. The smallest active capacity is 6.60e−52
m/Pa. Across all paths the largest all-station and moving-station
excursions are 65.83 and 57.17. Neither core slip reversal nor detached
positive cell components occurred. All four superlevels have one
sampled component at both 8 and 16 subdivisions per direction in
435 fixed-time and 207 matched-slip snapshots. This does not bound
features below the sampling scale.

The **new** histories contain 127 accepted low brackets, 1251 probes,
maximum width 3.992e−12 s. The smallest gap to the next intact row
exceeds .00175 J/m. One row per bracket, eight clocks on each of the
126 accepted outgoing branches. One release is still pending. There
are no competing row ties within tolerance.

Of 254 tight sides, **one** direct reconstruction, **three** moment
evaluations and **52** one-sided extrapolated energy differences
disagree with the sign of the solver row. These are kept in the
rows table. At the high side for T = 253, row 36 is −4.77e−18 versus
+9.54e−18 J/m using reconstructed shear. The low-side moments change
sign on row 54 of grid 4 at T = 80, and row 45 on both 14 × 8 disks.
All direct and moment discrepancies are below 1.26e−15 J/m, well
inside the original tolerance. The energy difference is less precise,
with disagreement up to 1.09e−12 J/m. It cannot settle these last bits.

Repeat the solves just outside the narrow bracket, at most .001 of
the proposed interval farther away. All 254 signs then agree across
Newton, direct shear, moments and re-equilibrated energy. Even the
smallest absolute moment exceeds 9.09e−7 J/m. Thus the crossing and
chosen branch survive the independent tests. The final sign at floating
point resolution remains ambiguous. On the 36 local windows, final
moving-row moments and direct residuals are below 8.05e−14 J/m, while
extrapolated energy slopes reach 2.26e−12 J/m. The latter serve as
variation checks with the original scaled 2e−8 criterion.

## Cost of the measured trajectories

The 19 new paths use **15822** accepted steps, 357 retries (310 travel,
46 moving-station excursions and one failed row), 34894 stage solves,
95226 Newton corrections and 4459.85 CPU s. Each correction uses one
bordered sparse LU and a residual correction with that factorization.
No Krylov solver or MPI. The sum of process elapsed times is 15118.53 s,
with overlap and competition for CPU. Times exclude preparation, the
earlier histories, overlapping work lost on interruption, separate
checks, analysis and plotting. These costs refer to this private
discretization on this host.

| T, grid 3 | Step range (µs) | Accepted | Retry | Stages | Corrections | CPU s | Elapsed s |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | .002229–.125 | 368 | 0 | 876 | 3541 | 89.1 | 326.5 |
| 8 halved, reused | .001737–.0625 | 723 | 0 | 1554 | 5881 | incomplete | 597.3 |
| 80 | .00000726–.25 | 658 | 7 | 1498 | 4063 | 102.2 | 411.5 |
| 80 halved | .000257–.125 | 1288 | 0 | 2732 | 6396 | 166.7 | 662.9 |
| 800 | .002998–4 | 973 | 32 | 2152 | 6637 | 166.4 | 669.7 |
| 800 halved | .005885–2 | 1876 | 0 | 3902 | 10671 | 268.4 | 1080.8 |
| 253 | .01539–3.953 | 460 | 52 | 1162 | 4398 | 109.0 | 440.5 |

All rows are 82/6 on 6 × 4. Each pair reaches the same end of hold
or last admissible time. Short steps include event remainders.
The reused 8 µs halving combines 336 steps from 18B with 387 from
18C. Its elapsed column sums their historical timings. Only the
18C part has a separate CPU time (101.86 s). That row is excluded
from the 19-path cost totals.
In 14 × 8 the disk took 365.74 CPU s and the long case 924.28 CPU s.

The 36 local replays added 397 accepted steps, 16 entries, six
retries, 1070 stages, 5183 corrections and 127.42 CPU s. Maximum
row ratio .95463, work identity error below 1.78e−11 J/m, inventory
error below 2.75e−19 m. The three exact-slip re-solves added 36
stage calls and 254 corrections. Their worst phase ratio is .815 or
less. All seven original terminal proposals reproduced from their
unchanged parents. The guard replay tables, final reductions and all
five PNGs reproduced byte for byte on a second generation.

## First failures

All reported histories stop before publication on a failed physical
test. Retain the actual candidate, the unchanged parent with its queue
and any high bracket. Replay the first failed trial from that parent
including a possible entry split. The failure table records both stages
and the independent moment of the limiting exterior row in J/m. The
following margins divide by the quadrant AT1 mass scale. Times are
absolute µs. The wall is the strike end on the symmetry axis.

| T | Half-box, grid | Last accepted | First failed stage | Row | Margin before → failed |
|---:|---|---:|---|---:|---:|
| 253 | 6 × 4, 3 | 284.821257 | mid 284.848128 | 155 | +5.787e−5 → −6.193e−5 |
| 800 | 6 × 4, 3 | 819.375 | end 819.488188 | 155 | +3.420e−4 → −1.614e−4 |
| 800 | 6 × 4, 3 halved | 819.375 | end 819.488612 | 155 | +3.433e−4 → −1.620e−4 |
| 800 | 8 × 6, 3 | 824.000 | end 824.125 | 209 | +4.163e−4 → −1.387e−4 |
| 800 | 6 × 4, 4 | 818.375 | end 818.500 | 209 | +2.807e−4 → −2.780e−4 |
| 800 | 6 × 4, 4s | 818.250 | mid 818.3125 | 227 | +2.026e−4 → −7.703e−5 |

The new long seed on the 14 × 8 grid 3 box instead reaches the old
weakening limit at the midpoint, 38.65625 µs. The measure rises
from .9995915 to 1.0027936 with the wall still admissible. The
attempted endpoint is at 38.6875 µs. See RESULTS for the common
mesh comparison.

On the 253 µs path the last low bracket leaves a release pending. The
first outgoing midpoint fails the wall test. No new clocks from that
trial enter the observations. In both grid 3 original-box slow paths
the failed endpoint is itself the low side of an entry search. Both
high sides reproduce too. The older long-seed stops, Schur complement
test, conditioning failure and restricted replays are in RETURN.

### Rejected free row on 4s

The 800 µs shifted path first failed the independent free-row test
during loading. From 705 µs the target was 705.5 µs. At midpoint
705.25 µs (72.288125 MPa), row 56, cell (normal 0, strike 6), local
(0,2), coefficient 5.11735e−6, the opposing surface and drive terms
are approximately ±0.95986444457 J/m. The actual tolerance is
4.80769230769e−13 J/m.

| Evaluation | Row (J/m) |
|---|---:|
| Newton residual | −4.80746139512e−13 |
| Independent shear reconstruction | −4.80781050822e−13 |
| Bernstein moments | −4.81432060016e−13 |
| Energy difference | −1.19671424497e−13 |

The two equivalent shear evaluations $(GZ-f)/(1+H)$ and $G(Z-A)-f$
differ by up to 7.45e−9 Pa. Their residuals straddle the gate under
cancellation. Finite differences cannot certify a residual this small.
The rejection reproduces exactly. Preserve the 571-step prefix and
the rejected pair. Subdivide once, from the same parent with 705.25 µs
as the new **endpoint**, retaining 705.5 µs next. All 397 subsequent
accepted steps pass the unmodified audit until the wall stop above.
The observer combines read-only references to the prefix and retry and
counts the rejection. No correction to published fields or tolerance.

## Temporal accuracy

Common quarter and late ramp fractions and hold snapshots on grid 3,
global halving from the start. Entries are maximum absolute relative
changes in percent, using the refined values. Fixed stations at .25,
1.5, 2.25 and 2.4 ℓ require at least 10 nm on both sides for this
finite comparison. Storage includes both the integral and those sites.

| T | Core slip | Station slip or travel | Station age | Storage | AT1 | Strike .002 / .020 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | .0367 | .357 | .0946 | .508 | .234 | .185 / .0173 |
| 80 | .00236 | 1.602 | .0740 | 1.628 | .0196 | .0519 / .00463 |
| 800 | .000882 | .0129 | .0662 | .0122 | .00600 | .00274 / .000535 |

These observations support the coarser early panels for these finite
quantities. At T = 800 the change in near-axis slip at half load
is 5.60e−13 m. The nominal and halved runs take 388 and
767 steps longer than their respective late ceilings. On those steps
the largest inverse-law excursions among moving stations are .960
and .598. On shorter steps those maxima reach 4.659 and 4.661, with
all-station maxima 24.685 and 24.642. The trigger on coarser steps
does not constrain all rate excursions.

Clock birth at end + 1 moves **4.82, 5.83 and 2.06 ns**
under integration refinement, despite much narrower localized event
brackets. Nominal one-length .020 right brackets remain at 37, 105.25
and 808 µs. That measures agreement to the sampling interval only.

### Conditional replays

Restore the native parent before the chosen window on each nominal
grid 3 path. Subdivide each nominal interval into 1, 2, 4 or 8 pieces,
respect the ramp corner, retain the original gates and localize any new
event again. Clip the window at the last accepted time if needed. The
following 10 nm brackets at end + 1 use µs. The last two columns show
**added** travel at that station in nm, over the identical window.
The a priori 2% goal fails on the nominal 80 and 800 windows.

| T | Nominal | Eighths | 1 → 8 | 4 → 8 change |
|---:|---:|---:|---:|---:|
| 8 | 23.25–23.375 | 23.265625–23.28125 | 6.0855 → 6.0890 | .0022% |
| 80 | 91.5–91.75 | 91.53125–91.5625 | 12.525 → 12.936 | .164% |
| 800 | 795.25–795.5 | 795.3125–795.34375 | 13.982 → 14.512 | .219% |

Select the station and interval by the largest positive endpoint speed
difference divided by elapsed time on each nominal path. At that
station compare the maximum absolute midpoint and endpoint speeds
over the window. Report acceleration in $10^6$ m/s². The test targets
one selected peak per path. It gives no guarantee for other peaks.

| T | Time (µs) | Midpoint m/s, 1 → 8 | Endpoint m/s, 1 → 8 | Acceleration 1 / 2 / 4 / 8 |
|---:|---:|---:|---:|---:|
| 8 | 7.5–7.875 | .07135 → .09841 | .58242 → .10132 | 14.68 / 4.60 / 22.93 / 4.92 |
| 80 | 74.25–75 | .01656 → .01919 | .03910 → .02680 | 2.746 / .197 / .409 / .675 |
| 800 | 814–814.75 | .00528 → .00199 | .36973 → .01467 | 2.958 / 2.958 / .144 / .468 |

At T = 800 the first halving reproduces the adaptive subdivision.
The selected station's largest inverse-friction excursion changes from
24.68 to 5.81 and added travel from .867 to .893 nm. On the 8 µs
window added travel changes from 16.76 to 17.77 nm. Acceleration and
fast local amplitudes remain unresolved. Core windows give more stable
speeds. At 819–819.375 µs, peak midpoint speed rises from 4.59658
to 4.60607 m/s while the endpoint stays at 4.60742 m/s to shown
precision. See RESULTS for the independently timed 2–3 m/s rise.
Work closure alone would miss these differences.

## Reproduction

Run from the worktree root with assertions enabled. Python 3.14.7,
NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 on this host. Use a
new output root every time. The serial recipe takes either no arguments
(rebuild the needed earlier cases) or both retained work directories
(reuse the original 8 µs subset). The measurements used the second
option's component commands in batches of at most four single-threaded
workers. The script was syntax checked. No second end-to-end run of
the serial wrapper or rebuild of the existing archives. The optional
review zip alongside the brief enables the pilot table. Its absence
does not change any trajectory or field comparison.

```bash
p=refactoring/phase-field-fault/results/loading-timescale
bash -n "$p/verify.sh"
bash "$p/verify.sh" build-18b-b445432c7/work build-18c-3a21c338b/work
# Alternative without private parent directories
bash "$p/verify.sh"
```

To exercise short checks without reintegrating the ramps, use the
following commands. The split file deliberately includes just the two
remaining targets of the first outgoing interval. The row check
reconstructs the free-row failure from the compact native pair. It
is sensitive to arithmetic and sparse factorization order.

```bash
p=refactoring/phase-field-fault/results/loading-timescale
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONOPTIMIZE
out=$(mktemp -d "$PWD/build-18d-test-XXXXXXXX")
export MPLCONFIGDIR="$out/mpl"
mkdir "$out/row" "$out/plots"
python3 "$p/loading.py" "$out/resume" 8 "$p/data/split0.npz"
cp "$p/data/row56_parent.npz" "$out/row/failed_parent.npz"
cp "$p/data/row56_failed.npz" "$out/row/failed.npz"
PYTHONPATH="$p" python3 - "$out/row" <<'PY'
from pathlib import Path
import sys
from resolve_rows import Case, failure
case = Case.parse("800-4-82-6-1-6-4-2")
print(failure(case, case.plane(), Path(sys.argv[1])))
PY
python3 "$p/guard.py" "$out"
python3 "$p/figures.py" "$p/data" "$out/plots"
```

### Native storage and restart

The following directories contain the newly computed endpoints and
rejected proposals, the 4s retry, the resumed disk suffix, the joined
observation sources, the interval replays and the initial interrupted
disk prefix respectively.

```text
build-18d-b3d0d5773/work
build-18d-b3d0d5773/retry
build-18d-b3d0d5773/resumed
build-18d-b3d0d5773/recovered
build-18d-b3d0d5773/local
build-18d-b3d0d5773/interrupted
```

Case names read left to right as ramp µs, grid, peak MPa, compression
MPa, temporal refinement, half-width, half-height, extra strike cells,
seed straight half-length and hold µs. The explicit key
`8-3-82-6-1-14-8-0-2-32` selects the long seed. Omitting the zero
before 2 selects a disk with two extra strike cells. A first command
made that error. Retained the shifted disk as extra evidence and ran
both intended cases with explicit keys. The unshifted disk process
ended early with signal 15 for an undetermined reason. A fresh run
reproduced all arrays of the 87 preserved accepted steps. A second
interruption followed step 361. The last complete set of counters and
stage audits covered 300 steps. Replayed the suffix from that checkpoint,
checking every array on the overlapping 61 steps before combining the
first 300 and the repeated suffix. Neither interruption is an equation
failure. The original directories are intact.

For a full native restart use the same environment and the following
pattern. A fresh invocation omits the final argument. Each writes its
own subdirectory. The full case identity and shear are verified before
resuming. The suffix has local step numbering. Its first parent is the
endpoint in the supplied file. Preserve the prefix for cumulative work.
When subdividing, use the newest split file associated with that parent.
Never use a rejected trial or a high-side bracket as accepted data.

```bash
root=build-18d-b3d0d5773
name=800-3-82-6-1-6-4-0-0-32
python3 "$p/loading.py" "$out/suffix" "$name" "$root/work/$name/step0900.npz"
```

This reproduced all 73 subsequent endpoints and midpoints, the last
rejected proposal, its parent and high bracket exactly. The following
is the recovery procedure used for the second disk interruption. Run
only on a new copy of an interrupted root, before a joined history exists.

```bash
name=8-3-82-6-1-14-8-0-0-32
python3 "$p/loading.py" "$root/resumed" "$name" "$root/work/$name/step0300.npz"
python3 "$p/resolve_rows.py" "$root" "$name" --join-resume
python3 "$p/snapshot_fields.py" "$root" "$name"
```

For the recorded independent-row failure the serial recipe calls
`resolve_rows.py` on the original run, before assembling the joined
history. It checks for a reproduced free residual discrepancy, halves
once and never modifies the original run. All stop replays and table
regeneration commands are in the recipe.

### Reading the portable data

Each name below denotes a CSV table in the data directory, except
the named NumPy archives and PNGs. SI units unless labeled. Phase is
dimensionless. Contours and coordinates are in ℓ. Absolute L2 units
are the field unit times m for areas and times √m for lines. Ages are
in seconds, section storage density in J/m² and energies per out-of-plane
length in J/m. Relative errors are fractions. Empty fields are unavailable
or undefined. The signed slip and elapsed hold labels use µm and µs.

```text
refactoring/phase-field-fault/results/loading-timescale/data
```

* **clocks, matched, profiles, history, seed, passages** carry snapshot,
  bracket and finite event values. Tags f are ramp fraction times 10000,
  h elapsed hold, u slip. h0 is the ramp corner. The history for plotting
  is thinned to every eighth accepted endpoint plus the corner and last
  time. Events and maxima use all steps. The passage table distinguishes
  absence through a complete run, a pre-stop observation and censoring.
  Use the birth field for clock creation and the bracket for the first
  positive outgoing solution.
* **direction, distinction, energy, differences, paired, anchor,
  halving, rates, rise** cover the comparisons. Use the complete flag
  in distinction to check availability of all three sensitivities.
  Use live masks for ages. The absolute maximum in differences is at
  quadrature points. The two profile suffixes denote the two traces.
  The fields archive uses 16 pixel centers per cell in the quadrant
  solely for plotting. Quadrature acts on the FE fields themselves.
* **checks, controls, reference, pilot, restart, events, rows, retries,
  cost, local, direct** document the gates, controls, independent
  comparisons, crossings, attempts and replays. **blocked, failures,
  independent** describe reproduced terminal stops, their two stages
  plus parent and the separate free-row rejection. **stops, signed,
  guard, subdivision** cover the archived 18C long-seed challenge.
  The old case keys in these four tables use the 18C convention.
