# Stage 20C.6 morning review

**1. Does first growth survive? Yes, on the independent 36 × 24 plane.**
Both refined histories from zero independently admit the same 196
new sections alongside 64 established ones. The two tips start,
the neighboring rows release, then the first rows hold. Both refined
inputs give 16.27–16.37 ps of simultaneous growth on the finest
local check. This is a temporal result at fixed spatial resolution.

**2. Can a cheap retry recover the growth? Yes, conditionally.**
Use one common grid. Replay the changing intervals and their
predecessors with four pieces and one bounded warning based on the
slowing phase increments. At nominal 32 this costs 90–95 s on the
refined inputs. The four-piece rule passes all 72 matched-interval
comparisons, including four added after the original 68. Its
largest relative error in the final growth increment is 2.13%. Simple bisection,
buffered uniform and ordinary grouped replay each miss the final
growth on at least one tested placement. Two pieces save little at
32 and give a wider timing bracket on refinement in a shifted free
test. The four-piece rule retains growth and subsequent holds over
matched intervals. One shifted pending **stop** bracket widens
even as the overlap bracket narrows. It narrows again on two
finer grids. The rule still fails the published stage tests.
Keep it experimental.

**3. What changes with the established-speed target?** On 13,741
shared loading clocks, tightening ε from 10⁻⁴ to 10⁻⁵ raises the
failure count from 44 to 158. The published absolute test fails
at 8,035. Rescoring leaves all fields and timesteps unchanged.
The two highest inputs agree within 3.46×10⁻⁹ m/s at handoff and
4.38×10⁻⁹ m/s at the activation peak. They differ by 7.00×10⁻⁶ m/s
inside the ramp. Both mixed tests fail during loading. Spending 1021 s instead of
503 s to refine the hardest two intervals reduced the largest rate
gap against a shifted control from 1.17×10⁻⁶ to 4.41×10⁻⁷ m/s.
At their 512 common endpoints the tighter allocation meets the
looser target but still misses its own at 45. The dominant signal
remains the nearly tied 1185/1186 pair.

**4. Proceed to private ASPECT? Hold.** A single 244.14 ps loading
pair versus its two halves from the same saved state needs three
attempts, 16 factorizations and 2.68 s. Its 76.1 Pa traction gap
passes 822 Pa, while its 2.03×10⁻⁶ m/s rate gap fails all three
speed tests. A second compact replay shows that even a 0.25 ps
reference step can miss positive growth. First qualify the
incoming trajectory through phase switches. Separately decide
whether a matched-span growth test and subsequent reaction checks
are appropriate when the exact instantaneous status is unknown.
There is no force lag to repair in this coupled calculation.

## Comparison in physical units

The table uses free entry. A and S are first observed neighboring
release and first observed old-tip hold, in ps relative to
5.742800000 µs. Bounds on simultaneous motion use the entire
preceding uncertainty on each path. The gap column gives the
shortfall in the last positive matched phase increment on 3689.
“Miss” means the entire gain vanished. R is the dimensionless
mass-normalized reaction at the first fully post-stop increment.
4086 is checked independently. W is the external work integrated
from 5.71875 through 5.75 µs. Wall times include rejected work.

| Loading and short rule | Max Δf during / handoff, Pa | Max ΔV during / handoff, m/s | Peak V / signed change, m/s | A → S, ps | Overlap, ps | Growth shortfall | First full R | W, J/m | Wall load + short, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r8 original 64 | 4819 / 153.2 | 9.16e−4 / 2.23e−5 | 4.188264295 / +5.76e−11 | −8.47 → 6.79 | 0–24.20 | 2.205e−36 miss | 1.642e−9 | 264.36263105 | 347 + 123 |
| 256* warning 32 × 2 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261851 / +2.26e−10 | −8.47 → 6.64 | 6.32–24.05 | 1.081e−37 | 4.875e−10 | 264.36263139 | 13978 + 89 |
| 256* warning 32 × 4 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261851 / +2.26e−10 | −12.94 → 6.20 | 10.79–23.61 | 4.342e−38 | 4.183e−10 | 264.36263139 | 13978 + 90 |
| 256* warning 64 × 4 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261851 / +5.71e−11 | −13.59 → 6.16 | 11.44–21.33 | 3.749e−38 | 4.102e−10 | 264.36263139 | 13978 + 135 |
| Selective warning 32 × 4 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261846 / +2.26e−10 | −12.94 → 6.20 | 10.79–23.61 | 4.342e−38 | 4.183e−10 | 264.36263139 | 11122 + 95 |
| Selective warning 64 × 4 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261846 / +5.71e−11 | −13.59 → 6.16 | 11.44–21.33 | 3.749e−38 | 4.102e−10 | 264.36263139 | 11122 + 143 |
| Selective aligned 512 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261846 / −1.78e−15 | −14.08 → 2.36 | 16.19–16.59 | 1.316e−40 | 8.382e−12 | 264.36263139 | 11122 + 878 |
| Selective shifted 512 | 163.7 / 0.0756 | 7.00e−6 / 3.46e−9 | 4.188261846 / +1.78e−15 | −14.03 → 2.27 | 16.05–16.44 | 2.078e−41 miss | 1.176e−11 | 264.36263139 | 11122 + 880 |

Loading columns compare 4/8 or 256*/selective at all native shared
clocks. The star denotes a checked unsplit prefix. Selective uses
up to 512 pieces. Repeated loading costs represent reuse. The r8
loading time comes from the earlier implementation without the new
streamed audits. The largest independent stage-probe gap on the high
inputs is 167.53 Pa. A further local solve against the coarser parent
raises the observed difference to 242.08 Pa. Neither is a global
error bound. Each peak change uses the aligned 512 path on the
**same** input, with shifted 512 as comparator for aligned 512.
The measured r8 peak is about 2.45×10⁻⁶ m/s above the selective one.
Small within-input changes can hide inherited error. Cumulative work
from zero for both refined 64 runs rounds to 24396.600804 J/m.

![Physical loading errors, independent timing intervals, final growth and local step replay](timeline.png)

**Figure.** A–B show common clocks from 4 µs onward, with diamonds at
handoff and dashed lines at 822 Pa and one mixed allowance. C–D show
the aligned observations on each native path, with the shaded event
bands derived solely from fine placements. E compares increments on
the same start and end clocks within each bar pair. F repeats a single
fine pair from the identical pending state. Run `python3 timeline.py`
in this directory to regenerate the figure.

## How to read the evidence

Run the ordinary verifier to check hashes, physical receipts and the
comparisons behind these conclusions. Run the strict modes to ask
whether a particular qualification is met. A reproduced failure is
part of the evidence. The run record gives the exact expected exits,
cost sampling, resume points and a clean re-run sequence. For the
quickest FE test start with the one loading pair. The stop replay
uses one fine pair against eight pieces on the same parent. The
compact replay also covers the older 16/32 loading discrepancy and
the two original stage exceptions.

The FE driver calls the unchanged coupled TR-BDF2 stages. The
observer checks the physical equations before publication.
The grouped driver selects a common time grid, and the interval
comparison reads two completed trajectories. The activation retry rule has no
access to the reference solutions. The files below trace the calculation
from the prior equations through the three compact checks.

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/stages.py
refactoring/phase-field-fault/results/aspect-curved-overnight/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-overnight/EXTENSION.md
refactoring/phase-field-fault/results/aspect-curved-overnight/METHOD.md
refactoring/phase-field-fault/results/aspect-curved-overnight/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-overnight/ACTIVATION.md
refactoring/phase-field-fault/results/aspect-curved-overnight/RUN.md
refactoring/phase-field-fault/results/aspect-curved-overnight/fe_stream.py
refactoring/phase-field-fault/results/aspect-curved-overnight/rollback.py
refactoring/phase-field-fault/results/aspect-curved-overnight/intervals.py
refactoring/phase-field-fault/results/aspect-curved-overnight/verify.py
refactoring/phase-field-fault/results/aspect-curved-overnight/loading_pair.py
refactoring/phase-field-fault/results/aspect-curved-overnight/stop_replay.py
refactoring/phase-field-fault/results/aspect-curved-overnight/compact.py
~~~

### Machine-readable measurements

Each name in the table is a compressed CSV stem in the data
directory. A blank is an unavailable field. Zero is a measurement.
Stages 0 and 1 denote g and e. Indices are zero-based, accepted
pair counts are one-based, and clocks are in seconds. Use the
original decimal strings for extended-precision phase comparisons.
The verifier reads saved increments directly. Subtracting rounded
absolute values can lose digits.

| Stems | Interpretation |
|---|---|
| `review`, `paths`, `physical`, `formation`, `stage` | Main comparison values, totals and solver costs, maxima against physical limits, search brackets and every accepted activation stage. |
| `load_digest`, `load_samples`, `load_peaks`, `load_extrema`, `load_split` | Whole ramp, knots, handoff and peaks, measured clocks, per-key extrema and signed force decomposition. |
| `load_signals`, `load_cost`, `load_controlling`, `load_rows`, `load_changes` | Knot allocation and cumulative budgets, native controlling keys and phase exceptions. |
| `dense`, `lateral`, `anchors`, `held_comparison`, `local`, `one_comparisons` | Independent probes and restarted interval tests, including the single pair. |
| `budget`, `budget_grid`, `budget_cost`, `budget_points` | Local and clock failure categories, diagnostic meshes, work per block and measured gaps. |
| `boxes`, `events`, `switches`, `refined`, `refined_changes` | Reference-only bounds and individual candidate and finer local timing. |
| `pairs`, `halves`, `warnings`, `groups`, `monitors` | Historical whole-pair replay, independent split controls, warnings and actual retry choices. |
| `clocks`, `tips`, `scores`, `peaks`, `extrema`, `reversals`, `screen_scores`, `screen_decisions` | Actual aligned or probed clocks, both stress substitutions, held ratios, summary metrics, signed key observations and the initial sampled comparison. |
| `across_scores`, `across_clocks`, `across_tips`, `common_suffix` | Comparisons across inputs or reference placements, plus the check on one grid through the stop. |
| `tighter`, `linked`, `stop`, `following`, `decisions` | Numerical sensitivity, continuous matched spans, fine-grid failure, subsequent holds and independent verdicts. |
| `reassembly`, `auxiliary`, `recovery`, `scratch` | Rechecked full fields, auxiliary costs, interrupted fine path and raw resume inventory. |

A path name gives its input and time grid. The method record defines
the placement and retry letters. For example, `i512_64a_c4` is the
selective loading, 64 nominal aligned subdivisions, with four pieces
and a bounded collective warning. `i512_q512` uses the same loading
with the shifted 512 reference. The two 512 labels control different
parts of the calculation.

## Review boundary

The calculations on the local branch `experiment/20c6-overnight`
start at a03efb831. The 20C.4 and 20C.5 results remain intact.
Eight end-to-end loading paths, the prefix control, two independent
refined free inputs, both original entry paths, two fine placements
per input and tighter local checks are complete. The comparison
holds the spatial discretization and material model fixed. The
36 × 24 plane is the independent Python FE problem. All 258,826 retained stage checks passed. The 136 controller
trajectories have 64,748 comparisons against the two fine placements.
The only unmatched candidate stages are independently located
permission lows. No production equation, tolerance or acceptance
rule changed.

| Strict option | Question | Result |
|---|---|---|
| `--strict-growth` | Does independent loading preserve formation, branch sequence and positive overlap? | Pass |
| `--strict-handoff` | Do the two highest input histories meet the published speed and force limits at handoff? | Pass |
| `--strict-loading` | Do those same limits hold over the measured loading path? | Fail |
| `--strict-warning` | Does the four-piece rule recover movement with subsequent holds and narrowing timing uncertainty on supplied inputs? | Pass |
| `--strict-economy` | Does the two-piece variant do so? | Fail |
| `--strict-events` | Does every individual release and stop bracket also narrow at each four-piece refinement? | Fail |
| `--strict-original` and `--strict-coupled` | Do the published tests qualify the full calculation? | Both fail |
| `--strict-interval`, `--strict-mixed` and `--strict-tight` | Does the matched-span test qualify the whole calculation at any tested speed scale? | All fail |

The five joint tests also report their short-path and input scores
separately. In particular, changing how growth is scored improves
the short-path verdict without fixing the input discrepancies.
The comparison with the previously published checks requires
scientific review. A command that verifies the evidence exits zero
even when a separate qualification fails.

A full uniform 512 ramp and another complete loading pass at the
local replay spacings were left out of the overnight budget. Higher
factors were used at the influential windows. The final local speed
experiment stops at its last tested knot. Its consequences for the
later permission search have not been measured. The earlier two
independently integrated full histories supply that comparison.
The next numerical test should carry the one-pair loading check
through a small group of phase switches using an error estimate
available from the current state and trial halves. Start upstream of the inherited
discrepancy and use independent off-grid observations to test the
chosen error scale. An author decision on the mixed speed test
and on the interpretation of growth at cessation remains open.
Keep the private ASPECT comparison on hold. This study ends at
5.75 µs and gives no qualification for sustained propagation.
