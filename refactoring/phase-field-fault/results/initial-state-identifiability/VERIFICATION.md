# Stage 18G verification and reproduction

Base c04a52b5d94a911d293ba68afc41db67a9462db6 on
experiment/nodal-cohesive-friction, clean tracked files.
Plan e7f69a406 was committed before the new calculations.
The numerical experiments use the private Python drivers with
the earlier solver and acceptance gates. No ASPECT production
code, historical scripts, external files or prior outputs changed.

## Commands

From the worktree root, the serial equivalent of the measured
batches uses the verified native 18F histories. It creates a
new build root and prints its location. Up to four single-thread
workers were used here. Omit the archive argument to solve all
I cases fresh. This alternative was not run as a second campaign.

~~~sh
g=refactoring/phase-field-fault/results/initial-state-identifiability
bash "$g/verify.sh" "$PWD/build-18f-71d094f04"
~~~

The original new native histories, generated drivers, logs, hashes
and restart cases remain under

~~~text
build-18g-c04a52b5d
~~~

The run used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and
Matplotlib 3.11.2. No MPI. Keep Python assertions enabled.
To repeat the small checks and reduction from that run

~~~sh
g=refactoring/phase-field-fault/results/initial-state-identifiability
y=$PWD/build-18g-c04a52b5d
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=$y/mpl PYTHONDONTWRITEBYTECODE=1
python3 "$g/resistance.py" "$y"
python3 "$g/native_identity.py" "$y"
python3 "$g/contact.py" "$y"
python3 "$g/contrast.py" "$y" wide
python3 "$g/check_tables.py" "$y/data"
python3 "$g/figure.py" "$y/data" "$y/data"
~~~

The scripts were exercised in batches. The shell wrapper was syntax
checked. From archived controls, matching used only strip increments,
first with the zero and outer controls, then one trial on each side.
The frozen record preceded withheld observations, numerical repeats
and the 8 × 4 transfer. Primary signs and independent prediction
ranges were evaluated before starting the wider cases.
Recomputing the bracket, both fitted observations, the frozen
record, the independent local and contact checks, the reduction
and figures from saved evidence reproduced the exports byte for
byte. The primary decision table matched its pre-transfer copy.
The integrity checker reports ten .1% transfer misses and ten
failed absolute interval screens (including nested intervals).
These are scientific qualifications, preserved in the exports.

## Reading the implementation

Start at the private case, the matched observable, and the audit.
The actual generated inverse is available beside the native evidence.

~~~text
refactoring/phase-field-fault/results/initial-state-identifiability/hypotheses.py
refactoring/phase-field-fault/results/initial-state-identifiability/match.py
refactoring/phase-field-fault/results/initial-state-identifiability/observations_18g.py
refactoring/phase-field-fault/results/initial-state-identifiability/checkpoints.py
build-18g-c04a52b5d/driver/coupled.py
build-18g-c04a52b5d/driver/verify_history.py
~~~

The 18D queue and 18C bordered correction consume the station
inverse and slope from the private 18B system. The frozen label
classification is a property of this prescribed stationary plane.
There is no new public header, input parameter or persistent
production state.

## Targeted controls

* The zero-offset run matched the unit initialization, 368 pairs of
  stages, six high proposals, releases, targets and flags. Compare
  value bits including signed zero while excluding x87 padding and
  the deliberately different case identity. The archive uses the
  original case hash and SHA-256 chain over ordered checkpoint
  hashes. The older three unit histories with the 18E identity
  are read only as unit cases. Recheck all numerical stages and
  native marker measurements, including the two signed sides of
  every entry. The archive is never a restart into P.
* On grid 3 the common first low parent is at 5.736849291148439 µs
  total time, row 36, column 4, with target 5.75 µs. All comparisons
  use the same-grid common prefix through that parent. Verify both
  inferred incoming ages on every first outgoing interval. On P−
  reproduce the first bracket, outgoing snapshot, then both halves
  after forcing a rejection at the release. The revised first
  target is 5.74342464557422 µs with original target retained.
  Reject mismatched seed age, birth age, hypothesis, adjacent
  binary64 offset and legacy identity. Replay the last step from
  39.875 µs with seven new labels below 1% surviving fraction.
  Fields agree exactly, including when the offset must persist.
* The inverse and its tangent are tested on prepared and new labels,
  at z = −1, 0, +1, including both signs, near rest and rest.
  The centered relative slope error at relative perturbation
  $10^{-5}$ is below $1.95\,10^{-10}$. An independent integrating
  factor and 12-point source quadrature give the compared forces.
  A separate check uses the actual first-release parent and final
  state with native label rates, a 3 µs zero-speed hold and reversal.
  At zero speed both forces vanish, while the source continues
  adding age. An effective age used inside the resistance identity
  is never published to the physical clock.

## Complete stage and entry audit

43 histories reached 40 µs, with all 258 requested markers
(including the registration check). There were no terminal stops,
censored markers, physical retries or pending releases. All 19,432
steps have both stages checked. The 316 releases each created
eight clocks. No seed weight enters the wake window. Of the 258
selected native label histories, 154 cross the equality of
surviving contribution and source. Keep the other 104 unreached.
The only sampled split at .050 is the known 18F halved-grid-3
I+ corner at 70 µm. That secondary topology remains unresolved.
Both principal levels are sampled as single components.

| Test | Observed bound | Gate |
|---|---:|---:|
|Momentum and divergence rows|1.86e−18 and 3.74e−23|each <1e−13|
|Phase violation / tolerance|.99873|<1|
|Projected phase residual|4.00e−13|<5e−10|
|Compatibility and signed inventory|3.70e−19 m|<1e−15 m|
|Absolute travel / local variation error|3.31e−24 m / 1.47e−19|each <1e−15|
|Gauss age / independent B + Q|4.34e−19 / 1.22e−17 s|each <1e−13 s|
|Recovered first input, both stages|8.46e−17 s|<1e−13 s|
|Friction residual|3.94e−7 Pa|<1e−4 Pa|
|Weakening bound|.13334|<1|
|Travel / Dc per half-step|.27935|≤.43|
|Minimum scaled exterior reaction|.02530|>0|
|Wall phase and extra positive components|0|0|
|Polarized work identity|1.89e−11 J/m|<1e−9 J/m|

The 60–70 whole-specimen work defects range from −2.126e−5 to
−4.223e−6 J/m. Independent identity residuals are distinct from
the discrete work defect. All increments on the hold have zero
wall work. For example, nominal P− over 60–70 changes bulk,
spring and AT1 by −158.981, +50.320 and +82.696 J/m. Friction
and radiation dissipate 9.027 and 16.938 J/m. Ledger observations
use full-precision endpoint fractions before rounding.

There are 3,384 localization probes, one controlling row per
release and at least .00736 J/m separation from the next row.
The largest bracket width is below 1.251e−13 s. Preserve the
following opposite signs at the last bracket sides.

| Independent check | Disagreements / 632 | Maximum discrepancy (J/m) |
|---|---:|---:|
|Direct shear|6|2.50e−16|
|AT1 moments|22|7.30e−16|
|One-sided energy extrapolation|118|1.04e−12|

For P+ on halved grid 3 at 10.59994335 µs, step 249 high, column
6, row 54, the native, direct and moment values are −2.39e−17,
−1.02e−16 and +2.30e−17 J/m. The energy probe initially misses
by 1.02e−12 J/m, above the 6.94e−13 row tolerance. With mixed
re-equilibration at fixed multipliers, halving the smaller positive
perturbation from 5e−7 to 2.5e−7 and 1.25e−7 reduces this to
2.55e−13 and 6.38e−14 J/m. At 7.8125e−9 it is 4.31e−16 J/m
or less. The same initial factor of four occurs on P− grid 3
step 88 high and P+ 4s step 141 low. Keep the last-bit signs
ambiguous. At most .001 proposal durations beyond each side,
**all 632 checks agree** including direct, moment and energy
reconstructions. Minimum moment and energy magnitudes exceed
5.77e−6 J/m. No new contact criterion was introduced.

## Costs

| Cases | Steps | Releases | Stage calls | LU corrections | CPU s | Summed elapsed s |
|---|---:|---:|---:|---:|---:|---:|
|19 new|8,435|137|19,760|81,972|3386.95|12583.46|
|24 reused|10,997|179|25,872|107,447|4773.96|18307.09|

Elapsed sums overlap. Historical costs were paid before this
assignment. Nominal grid 3 fresh CPU times were 86.59 s for zero,
88.58 and 86.03 s for the outer offsets, and 85.51 and 83.28 s
for P− and P+. Nominal matched grid 4 took 187.61 and 173.31 s.
Halved grid 4 took 302.07 and 295.54 s. This supported the entire
planned sequence. Timesteps range from 11.71 ps to 125 ns.
On all 43 histories the separate prefix/queue checks, stage audits
and contact probes used 75.33, 311.99 and 305.12 CPU s respectively.
Peak observed process RSS during contact checks was 277,668 KiB.
Native solve peak memory was not instrumented. Ancillary checks,
driver generation and plotting are outside those counters.

## Export guide

The following are table stems in

~~~text
refactoring/phase-field-fault/results/initial-state-identifiability/data
~~~

| Stems | Contents |
|---|---|
|calibration, bracket, fit0.1, fit10.0, frozen, pilot|Matching-only measurements, targets, all attempts, immutable offsets and supplied pilot comparisons|
|paths, audit, restart, probe_cost|Names, input and checkpoint hashes, queue, first release, cost, independent checks and split replay|
|brackets, contact|Both sides of every entry, wider tests and three finite-perturbation sweeps|
|algebra, native_identity, slope|Continuous limits, native label continuations and inverse tests|
|markers, knots, increments|Crossing brackets, topology, signed and absolute fields and whole specimen accounts|
|sites, labels, passages, mechanism|Three-site observations, individual contributing labels, B = Q and replay at fixed unit rates|
|paired, differences, decision_nm, local_slopes, slope_sensitivity|E, D, leakage and corrected signals, repeated tests, range gaps and slope sensitivity|
|changes, ranges, interval|Individual numerical changes, marker spreads and common-knot envelopes|

SI throughout unless indicated. Axial levels and site coordinates
are in ℓ, site codes in hundredths of ℓ. M, W, A, T and F denote
strip mean, wake, alternate wake average, transition and near-front
travel (m), with U prefixes for signed values. G is gain (m²).
R excludes radiation (Pa). Phase and energy rows are J/m out of
plane. B and fraction use actual initial ages in sites and labels.
Replay columns there are shifts in Pa relative to the unit trajectory,
populated only on that trajectory. The comparison table reports E,
D and corrected wake in nm, fraction relative to M0 and percent
relative to the corresponding control increment. In decision_nm
the corrected P ranges subtract sE first. Blank ratios or times
are inapplicable or unreached. Tags u and x denote near-axis and
fixed .01 ℓ registration followed by slip markers in µm. Grid
prefix w selects the 8 × 4 box. The 3h and 4h suffixes denote
half steps, 4s the changed strike alignment.
