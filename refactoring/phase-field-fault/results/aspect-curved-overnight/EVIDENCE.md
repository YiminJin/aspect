# Stage 20C.6 measurements

## What was compared

The independent FE solver on the unchanged 36 × 24 plane takes all
steps in this study. Production ASPECT was neither built nor run.
Times below are in µs unless a column says otherwise. Force refers to
section traction in Pa. Phase increments are dimensionless. Reactions
use the original row mass normalization. All gaps are absolute maxima
unless a sign is shown. Each maximum chooses its own key and clock.
A shared clock can match two different stages. Additional endpoint
solves at internal clocks are reported separately.

The baseline hashes, ordinary checks, both expected failing exits and
the four-pair FE replay reproduced. The supplied review results also
reproduced. In the old 4/8 comparison only one of 100 original knots
exceeds 822 Pa, against ten of 331 common clocks. The clusters span
4.1875–4.4375 and 5.28125–5.4375. The worst is 4818.765 Pa on 1156 at
5.40625 with a 9.16247×10⁻⁴ m/s speed discrepancy. At 5.71875 these
maxima have dropped to 153.220 Pa and 2.22926×10⁻⁵ m/s. The 24 tip
exceptions comprise six internal observations, two tips and two
reference placements per observation.

## Loading from zero

| Inputs | Common clocks | Largest Δf, Pa | At µs | Largest ΔV, m/s | Δf at handoff, Pa | ΔV at handoff, m/s | Max usage ε=10⁻⁴ | Max usage ε=10⁻⁵ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 / 32 | 1600 | 2330.93 | 5.2578125 | 2.0111e−4 | 9.4865 | 1.3809e−6 | 237.46 | 1801.0 |
| 32 / 64 | 3200 | 686.23 | 5.296875 | 4.8315e−5 | 2.3681 | 3.4439e−7 | 67.00 | 553.43 |
| 64 / 128* | 4951 | 384.60 | 5.3496094 | 2.3038e−5 | 0.59151 | 8.6050e−8 | 35.34 | 307.07 |
| 128* / 256* | 9902 | 86.51 | 5.3496094 | 9.1460e−6 | 0.14785 | 2.1530e−8 | 7.963 | 69.16 |
| 128* / selective | 17453 | 220.33 | 5.2568359 | 9.5543e−6 | 0.07234 | 1.9003e−8 | 22.76 | 170.63 |
| 256* / selective | 13741 | 163.69 | 5.2563477 | 7.0022e−6 | 0.07557 | 3.4599e−9 | 16.96 | 126.10 |

Each level is a separate evolution. The star marks one piece on
intervals 1–23. An independent unsplit prefix against 32 has maximum
traction change 0.000742 Pa. The selective path has one piece through
22, 64 on 23, then 128, 256 or 512 per interval. The 512 allocation
uses measured movement differences, force or speed from previous
levels, with one interval of leading refinement. There are 512 pieces
in each of 84–86. The two final paths have opposite resolution
advantages on different intervals. Their difference is an empirical
spread. They share the material model, loading breakpoints and initial
conditions. Agreement at handoff does not establish a limit, and the
two columns of mixed usage have no status as acceptance thresholds.

The global **peak speed** is the handoff speed in all loading runs.
The all-key peak tests on the two final inputs give 0.07557 Pa and
3.4599×10⁻⁹ m/s. Taking only the 100 common physical knots gives
0.41446 Pa, 7.5075×10⁻⁸ m/s and mixed usages 0.0120 and 0.1183.
The independent internal probes find **167.53 Pa** at 5.256145404
on 1217 with mixed usages 17.38 and 128.72. Thus even the shared
clock table slightly understates the largest observed mismatch.
The probe does not enter the accepted history. Per-key internal,
endpoint and combined extrema are archived independently.

### Where the discrepancy comes from

* Knots 30–33 on the 16/32 diagnostic were repeated at one tenth
  the nominal nonlinear tolerance. There were 1661 changes of
  movement classification against the original solve. The maximum
  affected reaction magnitude was 2.298×10⁻¹³, inside the original
  normalized row tolerance. The maximum speed, force and phase
  differences were 4.34×10⁻¹⁹ m/s, 9.32×10⁻¹⁰ Pa and 1.46×10⁻¹⁵.
  Do not interpret these small flag changes as resolved physical
  opening or release events.
* In the most refined comparison the jump in original interval
  duration at 49 gives 0.173 Pa and 3.84×10⁻⁸ m/s. Knots 76 and 78
  give 3.48 and 6.10 Pa. Knots 84, 85 and 86 give 13.05, 163.69
  and 4.15 Pa. The corresponding speed maxima in the latter three
  intervals are 3.34×10⁻⁷, 7.00×10⁻⁶ and 5.52×10⁻⁷ m/s.
* At 5.2578125 on the 16/32 grids the movement flags disagree on
  3693, 3758, 4017 and 4082. Restarting both trials from the same
  16-piece parent gives 2330.86 Pa against 2330.93 Pa from independent
  histories. A large discrepancy can be generated within one interval.
  The dense off-grid comparison also finds 611.19 Pa at an internal
  sample at 5.301451457. The native worst speed and force need not
  occur together.
* In the 256*/selective comparison the largest signed traction gap
  at common times is −163.688715 Pa. The signed law gives −163.688876
  Pa from rate and +0.000161 Pa directly from age. At the largest
  speed gap on 1154 at 5.333984375 those terms are +136.78904 and
  +0.00195 Pa. Age contributes about +0.0630 of the +0.0757 Pa gap
  near the end of the ramp. The maximum age difference of 4.30×10⁻⁸ s
  occurs earlier at 1.32421875. The large interior force differences
  are associated with the rate transient near changes of the phase
  constraints. Equal instantaneous flags can coexist with a different
  history of the switch. The direct split leaves the influence of
  earlier age on subsequent rates in the rate term.

### What tightening changes

The two primary histories provide 879,424 established key observations
at 13,741 clocks. The following categories partition them. In the
clock columns a clock belongs to the worst class over its 64 keys.

| Test met | Key observations | Clocks | Max Δf at these clocks, Pa | Max ΔV there, m/s |
|---|---:|---:|---:|---:|
| Absolute | 681530 | 5706 | 0.0761 | 9.98e−9 |
| Both mixed only | 197390 | 7877 | 2.186 | 3.31e−7 |
| ε=10⁻⁴ only | 400 | 114 | 10.62 | 1.11e−6 |
| Neither mixed | 104 | 44 | 163.69 | 7.00e−6 |

Tightening reclassifies 400 key observations and 114 clocks, with
no integration or solver change. In extended solver precision the identity
of the fastest section differs 1894 times. Rounding the section
rates to binary64 for the key histories reduces this count to
1383. In both cases all exchanges are within 1185/1186. The relative excursion ceiling changes by at most 8.92×10⁻⁹.
No tested step changes the excursion decision. The clocks are
prescribed or selected from the original activity and formation
rules. There is no speed-error controller in these trials.
No established sign disagrees on the primary loading comparison.
The largest gap for speeds below 10⁻⁴ m/s is 1.74×10⁻¹¹ m/s.
The maximum differences in slip and travel are 3.22×10⁻¹⁴ m.
These observations support sensitivity testing, with no general
guarantee that a mixed rate target bounds traction near zero.

### Testing economy

The pilot costs 300 attempted pairs, 1169 factorizations and 226.5 s.
The resulting 636-pair grade costs another 477.9 s. Its shifted
0.31 counterpart costs 553.7 s for 736 pairs. They share just the
100 original knots. The maximum traction difference is 71.03 Pa,
and mixed usage 0.604 and 6.00. Independent probes instead find
323.12 Pa and 33.35 looser allowances at internal clocks. Against
the full 64 path the grade has 1006.19 Pa and 104.76 allowances
inside the ramp, and 271.16 Pa and 1.86×10⁻⁵ m/s at handoff.
The inexpensive grade misses the target. No peak location from a
plot is supplied to this algorithm.

| Input | Pairs | Factorizations | Wall s | Stage audits s | Block I/O s | Peak MiB | Numerical J/m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grade | 636 | 2927 | 478 | 140 | 2.75 | 962 | 4.375e−5 |
| Shifted grade | 736 | 3231 | 554 | 165 | 3.04 | 961 | 3.517e−5 |
| 16 | 1600 | 5013 | 1112 | 391 | 2.91 | 964 | 8.310e−6 |
| 32 | 3200 | 8930 | 1971 | 713 | 4.11 | 895 | 2.087e−6 |
| 64 | 6400 | 16938 | 4233 | 1565 | 8.34 | 963 | 5.216e−7 |
| 128* | 9879 | 33302 | 7007 | 2359 | 12.17 | 1016 | 1.298e−7 |
| 256* | 19735 | 64099 | 13978 | 4881 | 36.67 | 1138 | 3.253e−8 |
| Selective | 15318 | 53409 | 11122 | 3771 | 24.06 | 1489 | 1.191e−7 |

No ramp rejects. At the selective handoff the external work is
24132.23817 J/m, friction 6.32021060 J/m and radiation 12.79784071 J/m.
The largest absolute cumulative gaps relative to 256* are 3.62×10⁻⁸,
4.70×10⁻⁸ and 1.27×10⁻⁷ J/m respectively. The numerical term is
larger on the selective path than on 256*, consistent with coarser
integration across much of the smooth ramp. The integrated signed
slip and total travel agree to displayed precision at 1.22420×10⁻⁶ m².
The tables retain their signs and the pointwise variation separately.

### One loading pair from the identical state

Select the most difficult mixed-error window on 128* versus selective.
Carry eight 512 steps from a common state with up to 8192 equivalent
subdivisions, including a shifted control. Repeat for the maximum
speed gap and a high-error interval in the earlier group. Then take
the single 244.140625 ps pair ending at 5.256103515625 from its
actual incoming 512 state. Rows 3694/3757 and their reflections start
moving, while 3693/3758 and their reflections stop. At the common
endpoint the coarse and halved flags already agree. Traction differs
by **76.100 Pa** and speed by **2.027×10⁻⁶ m/s**. The three pairs
require 16 factorizations and 2.68 s with audits. This is a compact
counterexample to using the traction budget as a rate test.

| Pieces vs twice as many | Shared times | Max ΔV, m/s | Max usage 10⁻⁴ | Max usage 10⁻⁵ | First path s |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 2.03e−6 | 7.90 | 58.47 | 0.90 |
| 4 | 4 | 5.56e−7 | 2.19 | 16.1 | 3.40 |
| 8 | 8 | 8.27e−8 | 0.326 | 2.41 | 6.35 |
| 32 | 32 | 4.09e−8 | 0.162 | 1.19 | 23.26 |
| 64 | 64 | 3.47e−8 | 0.137 | 1.01 | 43.47 |
| 128 | 128 | 5.09e−9 | 0.0201 | 0.148 | 76.76 |
| 256 | 256 | 6.13e−9 | 0.0242 | 0.179 | 142.37 |

At the endpoint the 32-piece path is only 1.50×10⁻⁹ m/s from the
shifted 512 path. The 64-piece difference rises to 4.12×10⁻⁸.
The 128, 256 and 512 aligned paths differ from shifted 512 by
7.58, 2.64 and 3.30×10⁻⁹ m/s. Aligned versus shifted **at the same
resolution** gives 1.32×10⁻⁸ for 128, 5.29×10⁻⁹ for 256 and
3.30×10⁻⁹ for 512. Shifted 512 costs 513 attempts, 1033 factors and
323 s. The measured gain is local. One favorable comparison cannot
select a safe global timestep or establish a convergence order.

### All-row exceptions on the best inputs

The masks at the shared clocks include all 7,776 phase coefficients.
In the early region the 9,888 disagreements in movement have reaction
magnitudes below 2.304×10⁻¹³. The 287 remaining positive held ratios
of at least 1/2 in that region illustrate the danger of dividing by
a very small number. The largest ratio is 6535.73 on row 2752.
Phase differs by at most 1.69×10⁻¹⁵ over those early exceptions.
Keep these flags. The data do not resolve their physical signs.

The two later sets of four involve 3693, 3758, 4017 and 4082 at
knot 85. Repeat the complete 488.28125 ps interval on each parent
from its own checkpoint. Use the actual 512 midpoint at two pieces,
and include the original internal clock at eight and above.
The values below are for 3693. The finer entries span aligned and
shifted 128 local subdivisions with the internal observation.

| End, µs | Parent | One-piece R | Two-piece R | Refined R | Last positive increment ends at, µs |
|---:|---|---:|---:|---:|---:|
| 5.25634765625 | 256* | 6.2019e−6 | 1.0655e−5 | 1.2800–1.2843e−5 | 5.25593273–5.25593409 |
| 5.25634765625 | Selective | 6.2018e−6 | 1.0655e−5 | 1.2800–1.2843e−5 | 5.25593273–5.25593409 |
| 5.349609375 | 256* | moving | 1.7361e−7 | 2.9183–2.9337e−7 | 5.34943995–5.34944083 |
| 5.349609375 | Selective | moving | 1.7390e−7 | 2.7617–2.7771e−7 | 5.34944916–5.34945004 |

At the first clock both native histories are held, but their ratio
is 0.718. The one-piece gain of 1.226×10⁻⁹ on the 256* parent
increases to 6.223–6.256×10⁻⁹ on its finer branches. One step from
the other parent produces only 0.92 Pa difference at this clock
against native 256*. The refined local continuation instead differs
from native 256* by as much as **242.08 Pa**. This is a third
comparison, distinct from the shared-clock and independent-probe
results above. At the second clock the native flags differ. Finer
replays hold on both parents. The last positive sample differs
between parents by about 9.2 ps, against within-parent placement
changes of about 0.88 ps. There is an inherited difference as well
as the error introduced on the final interval.

## Free activation with the same algorithm

On the two independently integrated parents, freeze the nominal
64 aligned, bounded four-piece warning. Repeat the formation search
independently. The low clocks are 5.737498935135645 and
5.737498935110666 µs. Their difference of 0.000025 ps is smaller
than the individual search brackets. No event clock is imposed.
All 64 established and 196 new keys and the 0.0418769071041652 m
new width agree. The four earlier releases on 2746, 2755, 5020
and 5029 are present before permission. Newborn 3689 and 4086
first move, 3768 and 4007 release, then 3689 and 4086 stop.
There are no further changes of tip activity in this window.

The earlier four-row release deserves its own comparison. All four
rows change together on each of the 90 free paths. In the original
aligned 64 control the first positive sample is 5.730855905 for
r8 and both refined parents. The wide sampling interval masks a
shift. With the bounded four-piece warning and nominal 64 the r8
release lies in [5.730768531, 5.730770111] and the two refined
releases in [5.730773926, 5.730776160]. With nominal 128 these
bounds narrow to [5.730769321, 5.730770111] and
[5.730773926, 5.730775043]. The separation between the latter
brackets is about 3.81 ps. No release difference between the
two refined parents is resolved at this spacing. The locally fine
512 references target the later tip transitions. Outside that
window they can be coarser than the grouped retries.

The selective trajectory reaches the release observation at
5.742786407471 µs and the first hold at 5.742806155866 µs.
These are 5.28747236 and 5.30722076 ns from its low. In 256* minus
selective order, the release observation shifts by zero and the
hold by +0.0000401 ps on wall clocks. The differences in delays
are −0.0000250 and +0.0000151 ps. The time discretization uncertainty
of either event is much larger. The tighter independent event
brackets are in the activation record.

At 307 of the 308 actual candidate stage clocks, using five
additional solves and keeping the two distinct low states separate,
the largest force and rate gaps are 5.972 Pa and 4.37613×10⁻⁹ m/s.
The force maximum is on newborn 1140 at 5.742807995 µs where a
new endpoint solve on the other path is needed. The maximum newborn
rate gap is 2.44×10⁻³⁴ m/s. On the two aligned 512 continuations
the corresponding all-key differences over 2535 common or probed
clocks are 0.075572 Pa and 4.37613×10⁻⁹ m/s. The shifted paths
give essentially the same result over 2543 clocks. By contrast the
128* input against selective on the fixed 64 controller gives
1.900×10⁻⁸ m/s. The independent input resolution matters even for
the short experiment.

| Quantity | Selective 64, four pieces | 256* minus selective or maximum absolute gap |
|---|---:|---:|
| Peak speed, m/s | 4.18826184619 | +4.3761e−9 |
| Excursion ceiling, s | 3.50530097147e−7 | −3.6625e−16 |
| Established 1217 slip increment, m | 3.3928518470e−10 | +7.6812e−20 |
| Same key from own permission, m | 1.3641538037e−10 | −2.3944e−19 |
| Integrated signed slip, m² | 1.2341181929251e−6 | −1.4885e−15 |
| Integrated travel, m² | 1.2341181929251e−6 | −1.4885e−15 |
| Point variation integral, m² | 1.2341181929251e−6 | −1.4885e−15 |
| External work, J/m | 264.3626313862 | +4.7635e−10 |
| Friction, J/m | 0.04622795120 | +4.8024e−10 |
| Radiation, J/m | 0.124373615 | −4.9524e−11 |
| Numerical term, J/m | 9.743e−12 | +5.848e−16 |

The largest age, slip and travel gaps throughout this window are
2.674×10⁻¹⁰ s, 3.201×10⁻¹⁴ m and 3.201×10⁻¹⁴ m. At the peak,
the solver identifies 1186. At binary64 precision the two rates
coincide on the selective 64 path, so the first maximum is 1185.
The maximum split in that export is 8.89×10⁻¹⁶ m/s over the window. The largest
other established signal peaks at 4.15305 m/s. The nominal maximum
244.14 ps step lies far below the excursion ceiling. Both independent
runs accept 154 pairs after 183 attempts and 676 factorizations.

There are eight opposite key signs on these 307 matched clocks.
The selective 64 path makes 56 sampled reversals, versus 52 on
each fine placement. On these three paths and their 256* counterparts
all reversals are on newborn keys with adjacent magnitudes below
4.0×10⁻³⁵ m/s. The absolute newborn bound applies without any scaling.
Tiny signed changes are retained, even when their effect on total
variation cannot be seen in the rounded integrals. There is no
observed change of dominant signal or step selection.

## Changing the step allocation using the two rate targets

The earlier scoring experiment leaves each integration unchanged.
Here the measured errors also select a new time grid. All 44
loose-target failures occur in intervals 84 and 85, from 5.125 to
5.375 µs. Start at the native state of knot 83. For each of the
512 original 256* steps in these two intervals, choose the smallest
power of two n with measured local use ≤ 0.5 n², then take the
maximum with its immediate neighbors. Use the same 256* parent for
both targets. The control starts from the independently integrated
selective state at that knot. It uses twice the tighter count in
each cell, shifted by 0.31 of the finer spacing, and hits each cell
end exactly. This costs one extra piece per cell. The second-order
allocation is a diagnostic based on the two expensive pilot ramps.
It gives no a priori error guarantee.

| Allocation | Pairs | Factors | Min step, ps | Integration s | Audit within it, s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| ε = 10⁻⁴ | 709 | 2981 | 61.04 | 503 | 154 | 886 |
| ε = 10⁻⁵ | 1278 | 5386 | 30.52 | 1021 | 316 | 965 |
| Shifted control | 3068 | 12825 | 4.73 | 2027 | 621 | 894 |

Costs exclude the original 256* and selective ramps, checkpoint
writes between these local blocks and about 110 s of work lost
during an interrupted block of the tighter trial. Every completed
pair in these blocks was accepted. The columns on the right below
count failing clocks for the absolute test and for each local scale.

| Paths | Clocks | Max Δf, Pa | Max ΔV, m/s | Max usage 10⁻⁴ / 10⁻⁵ | Absolute | 10⁻⁴ | 10⁻⁵ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Looser / tighter | 1055 | 21.03 | 9.470e−7 | 2.185 / 16.14 | 530 | 69 | 182 |
| Looser / shifted | 512 | 23.89 | 1.172e−6 | 2.476 / 18.44 | 512 | 11 | 80 |
| Tighter / shifted | 512 | 8.052 | 4.406e−7 | 0.742 / 6.440 | 512 | 0 | 45 |

Only the first row includes coincident stages inside the original
cells. The two comparisons against the shifted control use precisely
the same 512 endpoints. At 5.349609375 the tighter run has its
largest speed gap on 1154. The direct signed-law contributions there
are +8.05163 Pa from speed and +0.000106 Pa from age. Even with
identical movement flags and velocity signs at every shared clock,
the tighter allocation still misses its own target. It meets the
looser target at these endpoints. At 5.125 the independent inputs already
differ by 1.549×10⁻⁸ m/s on 1185, 0.0663 Pa and 2.812×10⁻¹⁴ m
of slip. At the first shared endpoint the rate gap is 1.547×10⁻⁸
m/s, still on 1185. The absolute failures include that inherited
uncertainty. Local refinement cannot retroactively correct the
incoming state.

Between the two allocations from the **same** parent, the maximum
age gap is 2.586×10⁻⁹ s, slip and travel gaps 2.633×10⁻¹⁵ m and
wall work gap 7.55×10⁻¹¹ J/m. Against the shifted control the tighter
allocation gives 1.873×10⁻⁹ s, 3.126×10⁻¹⁴ m and 3.15×10⁻⁹ J/m.
Its friction, radiation and numerical gaps are at most 4.80×10⁻⁹,
4.59×10⁻⁹ and 2.62×10⁻¹⁰ J/m. The speed budget is much harder to meet
than the traction limit. Neither this local comparison nor the
short-path results certify a full trajectory at either mixed target.

## Independent physical audit and cost accounting

The audit grew from 237,470 to **258,826 stage receipts** as the
additional comparisons finished. The final archive includes
115,054 for loading (eight complete ramps and the prefix control),
56,030 for 150 accepted short histories, 35,202 independent endpoint
probe stages, 756 tighter stages and 51,784 other controls. A probe
also checks its own internal stage. The 750 matched tighter stages
in the activation analysis exclude records that do not have the
same numerical parent and duration. These counts describe retained
stage checks. The time and attempt counters separately charge
rejected trials and search work.

The observer checks both TR-BDF2 stages, reconstructing the weak
residual and mass-normalized phase equation. The archive audit
then repeats every inequality and the endpoint work identities on
the raw receipts. The following table uses the normalization in
the independent stage audit. For KKT the entry is the largest
absolute moving residual or adverse held reaction divided by its
original row tolerance. Positive contact reactions may exceed that
tolerance without violating complementarity.

| Quantity | Maximum | Limit |
|---|---:|---:|
| KKT usage | 0.960015 | 1 |
| Reassembled phase difference | 1.640e−16 | 1e−12 |
| Obstacle projection | 2.305e−13 | 5e−10 |
| Scaled momentum / divergence | 2.000e−18 / 4.070e−23 | 1e−13 each |
| Pressure gauge | 7.130e−11 | 1e−5 |
| Section balance, relative | 1.000e−14 | 1e−11 |
| Slip inventory, m | 1.624e−19 | 1e−15 |
| Signed resistance, Pa | 2.274e−12 | 1e−4 |
| Weakening / excursion | 0.04170 / 0.15221 | 1 / 0.43 |
| Slip / travel update, m | 1.652e−24 / 1.652e−24 | 1e−15 each |
| Point variation | 1.059e−22 | 1e−15 |
| Age update, s | 2.169e−19 | 1e−13 |
| BDF slip / age, m / s | 3.309e−24 / 3.253e−19 | 1e−15 / 1e−13 |
| Wall work / polarized identity, J/m | 2.135e−12 / 5.469e−12 | 1e−9 each |
| Signed remainder, J/m | 9.506e−24 | 1e−18 |

The scan also checks positive live capacity and slope, nonnegative
friction and radiation, admissible wall margins, direct slip,
monotone phase and travel, membership and origins. No reflected
tip flags disagree within a solve. The 502 supplementary reassembly
records have maximum error 2.221×10⁻¹⁶ under a 10⁻¹² limit.
These are within-solve tests. Different temporal paths can each
satisfy them and disagree about a last increment.

| Workload | Accepted pairs | Attempts | Extra | Factors | Elapsed s | Audits s | Block I/O s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eight full ramps | 57504 | 57504 | 0 | 187849 | 40455 | 13984 | 94 | 1489 |
| 150 short paths including the last two | 28015 | 30704 | 2689 | 119590 | 24763 | 7090 | 187 | 1112 |

Use these sums as worker time. The tests ran concurrently on up to
four single-threaded local workers. The audit and I/O columns are
parts of the elapsed times. Independent probes, supplementary
reassemblies, pilots, single-pair and linked comparisons are separate
costs. They are excluded from the candidate's numerical cost and
are recorded separately. The interrupted and repeated work is
identified in the run record. All corrections used direct solves.
