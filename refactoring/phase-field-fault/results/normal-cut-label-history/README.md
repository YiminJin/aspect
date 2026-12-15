# Stage 12C · One elastic history at each material station

**Carry the station’s own elastic difference I−U alongside its single age for the fixed, fully formed band.** The strongest counterexample to reconstructing it is a station that contributes to the mechanical solve. At x=0.68988281 m and t=0.326171875 s its signed rate has integrated to **13,438 µm** while the reconstructed inventory has advanced **8.89 µm**. Its maximum age weight at a cut is 0.3842. Time refinement exposes this incompatibility. The most extreme station, with no influence on sampled ages, accumulates a 25,754 µm discrepancy.

**A counterexample to a broader accuracy claim** occurs on the same mesh. Reaction measured at the native cuts looks much better with carried history, but the error over the full line increases from 375 to 384 kPa RMS. A jump of 6.62 MPa remains across x=0.6875 m. Carrying history solves an inventory problem. It leaves the mechanical approximation and time error to be qualified separately.

| 55 MPa, N=16 Q4 × Q4, 256 stations | Reconstruct | Carry |
|---|---:|---:|
| Time-limit peak cut / contributing station speed (mm/s) | 1.485 / 665.15 | 1.234 / 1.244 |
| Mechanical / diagnostic station work (J/m) | 666.79 / 12,982.72 | 668.05 / 666.08 |
| Largest station incompatibility in the time study (µm) | 25,753.53 | 9.18×10⁻⁷ |
| U RMS against finer coupled solution (µm) | 0.436 | 0.394 |
| Mechanical reaction RMS on native cuts (kPa) | 288 | 159 |
| Mechanical reaction RMS on common line (kPa) | 375 | 384 |
| Material reaction RMS on common line (kPa) | 357 | 159 |
| Material age RMS on common line (ms) | 83.15 | 11.20 |
| Integrated signed station rate RMS error (µm) | 1,200 | 0.203 |
| Largest mechanical slip error at 32 steps vs own time reference (µm) | 4.740 | 4.750 |

The comparator is N=64 Q8 × Q4 with 384 collocated stations. Both rules coincide there. The separation between N=32 and 64 collocated references is 0.107 µm in U, 122 kPa in reaction and 20.2 ms in age. This is an uncertainty indicator. The small changes in mechanical RMS and the finest age ranking remain unresolved. Material rate integrals, reaction and age on the original mesh give a much stronger distinction. At N=48 Q8 with 512 stations the reconstructed solution still has a large inventory error despite the smaller age errors. All seven noncollocated pairs support carrying history. Neither reference establishes continuum convergence.

![Signed inventory check and spatial differences](space/spatial.png)

*The upper panel compares signed travel with its elastic inventory at the same station, in mm. The lower panels measure RMS mechanical reaction and age errors on the common line against the collocated reference. The spatial study gives the physical query points, traces 1 nm to either side of element edges, temporal quadrature checks and individual resolution changes.*

## State and feedback

The terms, units and native derivation are in `CONTRACT.md`. The private Simulator follows the original step, Newton assembly and material acceptance path. It solves the Q2/Q1 system with frozen phase, the native elastic parent, L, signed A and endpoint equilibrium M. The pressure gauge stays fixed. The load is the same weak functional times 8 min(t,0.5−t) with t in seconds, evaluated at the mechanical midpoint. All trajectories split at the load corner. The constitutive age uses half duration at the stage and full elapsed time at publication. At fixed speed V, with r=|V|/Dc, θ(s)=θₙ exp(−rs)+(1−exp(−rs))/r with the continuous value θₙ+s at rest. Here Dc=1 µm.

For a mechanical cut the Stage 12B free rate and capacity are b=(dₙ+δI)/h in m/s and C=c/h in m/(Pa s), with d=I−U. The polynomial rule evaluates the cell polynomial through b and C at each station and solves signed A at that station’s own age. The other rule directly evaluates ∂y zₓ+∂x zᵧ at the station x and four normal points per cell. It sums dy F γ over the owned band and gathers all rank contributions. F is constant in x in this fixture. Only at initialization may the station take its parent from another x in that cell. The initial compatible d is analytically zero and 2.77×10⁻²¹ m from the actual encoded prestress and shear. Engineering shear is twice the stored tensor entry. The low part receives the same factor.

At recovery the private code computes the scalar stage from (dₙ+δI)/h and c/h in binary128, with the same signed law as the native cuts. The existing law consumes the binary64 speed. The trial dₑ=dₙ+2δI−2hVₘ is split into a binary64 leading value and a binary64 remainder after subtracting that leading value in wide arithmetic. Two doubles store the physics, a third records the immutable coordinate for validation (6 KiB total at 256 stations per replicated array). Accepted d is reconstructed by wide addition. The material owns the accepted array, the pending array, rollback and checkpoint. The experiment assumes one Simulator per process and an unchanged station layout. A private checkpoint requires this same build format. The stations add no forces to Newton and their work is passive.

The relationship to the time-limit equation is especially important. Writing J for the cell interpolant,

    fℓ,m = J fₘ + (fℓ,n − J fₙ) + (h/c)(J Vₘ − Vℓ,m).

Reconstruction discards the parent difference. At finite step the last term can hide a large extrapolation. At 1,024 steps it subtracts 5.013 MPa at the fastest station, yielding only 19.27 mm/s. As h vanishes it loses that compensation. With carried history c d(fℓ−Jf)/dt=JV−Vℓ. Deleting the history correction at each step in the independent calculation recovers the polynomial trajectory exactly. The time study derives the Schur equations, validates the Jacobian and traces forces, speed, age and the actual age interpolation weights at each peak.

The original recorded-age calculation at x=0.439256625283 m and t=0.203125 s reproduced 0.072678 and 1.301207 s at identical incoming age 1.412348 s. With independent feedback the two 32-step runs have incoming ages 1.412348 and 1.411419 s, midpoint rates 194.352 and 5.984 µm/s and accepted ages 0.072678 and 1.300354 s. Neither run reads the other history.

## Time accuracy

![Time limits, cut 31 and temporal convergence](time/time.png)

*The first panels show cut and station speeds in mm/s on the same space discretization. The lower panels show signed error at cut 31 and peak mechanical slip error across the trace in µm, each relative to its own adaptive time solution.*

At 55 MPa the first four conspicuous errors at cut 31 are −3.608, +4.740, −1.604, +1.297 µm with reconstruction and −3.585, +4.750, −1.601, +1.314 µm with carried history. Slip keeps increasing. Condensed equilibrium closes within 4×10⁻¹³ µm on those steps. At 32 steps the carried rule moves up to 16.93 Dc per step at cuts and 17.05 Dc at stations. BDF and Radau agree within 1.02×10⁻⁶ µm in mechanical slip across both rules and both loads. At 110 MPa the carried rule still has 0.07972 µm peak error at 1,024 steps.

A private midpoint controller checks both point sets and retries from an unchanged parent. With carried history, a 0.25 Dc limit and 0.5/32 s ceiling leave a 0.2865 µm peak error late in unloading. Reducing the ceiling to 0.5/512 s gives 0.01915 µm. Tightening the limit to 0.10 Dc at the latter ceiling gives 0.00770 µm, with 1,438 accepts and 7 rejects. With the polynomial rule, limiting both sets to 0.25 Dc exhausts the 8,192-attempt budget at 0.148168 s. That prefix is explicitly incomplete. Proposal tables include discarded trials. Adaptive BDF and Radau are references only.

**Next bounded test.** Keep this problem and the existing midpoint scheme. Replay the joint 0.25 Dc and 0.10 Dc controls with the 0.5/512 s ceiling in the private Simulator at 55 MPa. Compare U, force, age, peak timing and cost to the carried BDF reference through acceleration and late unloading, with a fixed attempt budget. Check the mixed time and mesh error near the front before promoting any controller. No growth, finite relaxation, moving labels, geometry change or production integrator decision follows here.

## Projection, guards and failed controls

The seven fresh Release controls matched 402 text exports byte for byte against the Stage 12B cache, excluding timing. The two last accepted bundles and the full archived 32-step profiles are checked independently. The newly instrumented warm runs also match both interrupted baselines through the last accepted parent. At t=0.3125 s no physical correction had started.

| MPa | All Q1 rows (m²) | Withheld row (m²) | Free denominator (m²) | Final numerical residual | Final ratio |
|---|---:|---:|---:|---:|---:|
|55|1.350×10⁻²¹|−1.223×10⁻²¹|5.715×10⁻²²|4.941×10⁻³⁴|8.646×10⁻¹³|
|110|1.053×10⁻²¹|+4.256×10⁻²²|9.629×10⁻²²|1.050×10⁻³³|1.091×10⁻¹²|

The last column failed the original 8×10⁻¹³ test after three polishes. The numerator combines rows with different SI dimensions. The zero pressure datum is the lower-left corner (row 1122 in serial). The independent 2-norm condition number of this free projection matrix is 3.37×10⁷. The projection study reconstructs all 13 archived failures, including the effect of cancellation. The actual Simulator denominator is reported for the two reproduced failures. Upper bounds and separately reintegrated free norms are distinguished for the others.

Only the initial velocity guess changes in the cold runs. On these homogeneous walls zero velocity satisfies the prescribed values. Pressure, the datum and phase retain their original initialization. Assemble and solve the same direct projection even with exactly zero right hand side. All Newton, work, acceptance and load timing tests remain active. The incompatible flux control fails the original flux test. A compatible nonzero translation fails the private homogeneous-wall precondition. No history is joined across an interruption.

Every clean cut recovery checks the local rate independently from the point stresses, shear and strain increment, with nonfinite values rejected before the maximum reduction. Opposite changes of ±10⁻⁴ s⁻¹ on equal-weight normal points pass paired work and fail local balance. The injection is independent of the assertion. A NaN in the observer fails explicitly. Dropping a weight and changing the force produce work errors of −0.01247 and −0.005199 J/m against 2.13×10⁻²³ J/m allowed.

The first 48-column run stopped in a new collocation diagnostic after mechanical convergence. Cut 73 had a capacity difference of −3.3391×10⁻²⁷ m/Pa (−3.61×10⁻¹⁵ relative), exceeding the diagnostic’s 10⁻²⁸ absolute threshold. Decimal integration from the exported area, mobility and line length reproduces the difference. Native quadrature uses mapped area/ds, while the observer had assumed exactly wᵧ/N. The final collocated probe uses the native measure and still evaluates Q2 gradients and the parent inventory separately. Off-grid station integration keeps the physical wᵧ/N. The fresh rerun has zero capacity difference and 7.51×10⁻²⁰ m endpoint error. The independent field audit keeps the ideal Cartesian measure and compares both to it. The first failure and its numerical reconstruction are in `initial_measure.txt` and `measure_check.csv`. No tolerance changed.

## Full Simulator results

The private comparison includes 611 accepted steps across 59 cases. There are two discarded trials, two reproduced warm projection failures, and seven intentional failures from work, local balance, NaN and boundary injections. The seven legacy replays add 45 accepts, one discard and two expected projection failures. The initial diagnostic failure is recorded separately. Each of the 13 previously interrupted combinations reaches 0.5 s from the initial state with the cold guess, including the two-rank repeats. Over the corresponding earlier accepted prefixes, maximum changes are 6.42×10⁻¹² m/s cut rate, 0.0358 Pa endpoint reaction and 2.46×10⁻⁹ s station age. The cold controls use the same nonlinear norm limit 10⁻¹³ and linear limit 8×10⁻¹³. The largest final linear ratio on a successful private run is 7.722×10⁻¹³.

**Warm and cold are distinguishable at the export threshold.** The Stage 12B component comparison uses 10⁻¹⁰+10⁻⁹|old| in SI. Across the two eight-step prefixes there are 35 and 4 physical export entries outside that threshold at 55 and 110 MPa respectively. This includes repeated traction values along a cut. Counts exclude solver statistics and the low parts considered in isolation. At 55 MPa step 3, cut 42 gives −6042.665344 and −6042.665320 Pa versus independently condensed −6042.665422 Pa. Two versus three Newton corrections leave 5.15×10⁻¹⁵ and 6.78×10⁻¹⁵ m in the condensed stage equation. At 110 MPa the discrepancy first crosses the export threshold at station 233 in step 3. In step 4, station 92 age errors against independent propagation are 1.66×10⁻¹³ and 5.15×10⁻¹⁰ s. The corresponding mechanical norms are 1.29×10⁻¹⁸ and 1.96×10⁻¹⁴. These differences are consistent with distinct stopping iterates. No equivalence at every component is claimed.

* The direct FE audit covers 598 accepted states including partial warm trajectories. It recomputes native stress, spring, equilibrium, station increments and both works from exported fields. Maximum independently integrated midpoint and endpoint free momentum entries are 3.95×10⁻¹⁴ and 9.10×10⁻¹⁴ in the scaled equations. The maximum cumulative external work less stored energy change and mechanical work is 3.06×10⁻⁷ J/m. Independent condensed trajectories starting at rest agree to 7.94×10⁻¹⁴ m in U, 0.112 Pa in cut reaction, 7.05×10⁻¹² m/s in cut rate and 1.12×10⁻⁸ s in age. These are discretization cross-checks. Much larger errors remain against the adaptive time solutions.
* Independent uniform and varying-depth controls with reversal recover the prescribed signed velocities and the endpoint reflection identity. Full runs also reverse sign. The first-step pairs and four-step N=32 Q8 / 192-station collocation pass the export comparison on physical fields. Maximum collocated age difference is 9.66×10⁻¹⁵ s. The discriminating noncollocated 55 MPa baseline gives gaps of 13.50 and 32.81 µm at 32 and 64 steps. The carried rule stays within 1.09×10⁻¹⁹ m across the paired paths. Maximum direct probe residuals in predictor, capacity and endpoint are 6.64×10⁻²⁰ m, 6.42×10⁻²⁹ m/Pa and 1.33×10⁻¹⁹ m.
* The point guard covers all 611 accepted recoveries and both discarded trials. The largest clean error is 1.57×10⁻³⁴ s⁻¹ against 10⁻¹⁴ s⁻¹. Three ranks own 448, 640 and 448 active-column samples. The formed part spans ranks at 32 of 48 cuts. Both this run and its corrupted counterpart have full coverage. Reintegrating 141 accepted native histories with 60-place decimal arithmetic, including the low parts, uses at most 1.06×10⁻⁸ of the paired work allowance. Cumulative drift stays below 6.76×10⁻³⁰ J/m. The finite-difference momentum checks give best relative errors of 4.91×10⁻¹¹ and 2.63×10⁻¹¹ at 55 and 110 MPa.
* At each amplitude the discarded 0.25 s attempt and its 0.125 s replacement start from the original parent. Accepted inventory, sections and native exports match clean runs byte for byte. The same holds after same-rank checkpoint restoration. Maximum inventory differences are 1.66×10⁻²⁰ m after repartition and 2.99×10⁻²⁰ m on split cuts. Physical exports agree within 0.071 of the comparison threshold. Low parts by themselves differ across ranks. The physical comparison recombines them with their leading values.
* N=16, 32, 48 and 64 at both loads reproduce all 112 prior damage actions at archived precision. All 96 one-sided margins at support, damage zero and reference speed resolve for both fixed 0.0125 m and shrinking 0.1/N m widths. At the zero, fixed straddles resolve 6/8 and shrinking straddles 1/8. The largest raw Bernstein row discrepancy is 2.44×10⁻¹⁴ J/m. The private executable passes 3,490 unit assertions in 86 cases. Both profiles, compression and mesh from the two-rank R0 startup to 1 s match the Stage 12B control byte for byte.

### Work at matched discrete resolutions

The order in each pair is reconstruct / carry. The direct solver has no Krylov iterations. A solve includes each projection or Newton factorization. All these paths reached 0.5 s with zero rejects and zero backtracks.

| MPa | Steps | Newton corrections | Solves | CPU seconds | Peak U time error (µm) |
|---|---:|---:|---:|---:|---:|
|55|16|31 / 31|47 / 47|14.07 / 14.02|7.241 / 7.449|
|55|32|58 / 58|90 / 90|25.59 / 25.75|4.740 / 4.750|
|55|64|112 / 111|176 / 175|50.42 / 52.25|2.359 / 1.964|
|110|16|42 / 42|58 / 58|17.40 / 17.90|9.506 / 9.533|
|110|32|81 / 81|113 / 113|34.02 / 34.22|8.115 / 7.923|

The extra state is justified here. At comparable 32-step time error the CPU difference is under 1% at either load, with about 278 MiB peak RSS. These are single, instrumented runs with concurrent jobs. Both paths pay for the direct probes. They cannot isolate the cost of an optimized implementation. Starting cold does have a measurable iteration cost. At 55 MPa and 32 steps the unmodified warm replay needed 48 corrections and 80 solves, versus 58 and 90 cold. The adaptive reference results further show how expensive the unresolved polynomial peaks can be if stations govern timestep selection.

## Reproduction and evidence

Run at the checkout root with the local Stage 12 Release SDK, plugins, GCC 12.4, libquadmath, Open MPI 5.0.6, NumPy, SciPy, mpmath and Matplotlib. Use a new scratch path. The default driver rebuilds the two earlier private executables. An optional STAGE12B points to a verified Stage 12B candidate directory with its objects, plugins and prior case files. The two archived failed parents and the 32-step profiles are checked even without that cache. The other eleven old raw parents require the cache. Run the following commands separately with distinct destinations.

```bash
g=refactoring/phase-field-fault/results/normal-cut-label-history
bash "$g/verify.sh" /tmp/stage12c-new
STAGE12B=/tmp/rf12b-7fe33af2d/candidate bash "$g/verify.sh" /tmp/stage12c-cached
bash "$g/time/verify.sh" /tmp/stage12c-time
bash "$g/space/cases.sh" /tmp/stage12c-space
```

The first two commands each include the time and spatial studies. The last two reproduce the figures independently. Individual driver stages are `prepare replay build simulator controls reduced review`. Outputs go to scratch. The review reads raw results and emits the tables archived under `simulator`. Compare with the output in `measure`. The supplied script has the singular name shown below. The spatial study uses it when available. The independent time implementation also supports a clean checkout. The alternate spatial path was checked for both N=16 Q4 / 256 trajectories and the 32-step replay. The archived 20 spatial solves used the supplied implementation.

```text
refactoring/phase-field-fault/stage12b_time_check.py
refactoring/phase-field-fault/results/normal-cut-label-history/CONTRACT.md
refactoring/phase-field-fault/results/normal-cut-label-history/stations.h
refactoring/phase-field-fault/results/normal-cut-label-history/build.py
refactoring/phase-field-fault/results/normal-cut-label-history/time/README.md
refactoring/phase-field-fault/results/normal-cut-label-history/space/README.md
refactoring/phase-field-fault/results/normal-cut-label-history/projection/README.md
```

The archived review used scratch `/tmp/rf12c-bcf9bb892`. The checked-out baseline was `bcf9bb8926401dac14801e08f3891a5d2a00804f` on `experiment/nodal-cohesive-friction`, with no tracked changes and 135 untracked files at entry. The initial porcelain status SHA-256 was `2d3d2e653184e96ff0819df11aab1b8bfffd3e2f9dba9a793c027d1513c88de8`. ASPECT 3.1.0 Release uses the handoff build and deal.II 9.6.2. The inherited configure banner reads `b67c17095`. Units 18 and 53 were rebuilt privately and 22 reused. The initial serial build and final build differ only in the mapped probe and the collective norm placement before root logging. The final build ran the refined mesh checks from N=48 at 55 MPa, all strong mesh controls, collocation, MPI, unit and R0 tests. The original N=64 strong job lost its outer timing process. ASPECT finished and all its nontiming text exports matched a fresh fully timed repeat. The tables use the repeat. Each case had one writer and one numerical thread per rank. At most four local numerical workers ran concurrently. Default reproduction is sequential between groups.

| SHA-256 input or executable | Digest |
|---|---|
| supplied reference | `2b29c2dc6c9fa7550fb275a03fe70b59535923b810d861662e5d56dfbe6cb708` |
| Stage 12B | `5d5f0e35eb578d2026a4f710473648ae689a0d8396e6153ec1cecc7966ff0ecd` |
| first serial instrumentation | `264909465023219cdf108133bbb384b2cd32b1ee901f909c697bff8ebe2c729e` |
| final private build | `e5ab37492d55fb69efa24c64c90165d9fda9a9348f9a57a7c772cc3a79855072` |
| operator plugin | `873a561c7c36e314d876a53658390d1f20397b3cb85b4f52c3873c2a5c55619c` |

In the Simulator tables, `cost` and `attempts` give wall time, sum of rank CPU seconds, maximum rank RSS, Newton and linear statistics and actual outcomes. `completed` compares old prefixes. `initialization` gives projection scales and `initial_guess` the discrete sensitivity. `publication` and `comparison` include the low parts and solver counts for transparency. `local` and `coverage` audit rank ownership. `physical` gives maxima of absolute quantities over accepted steps, including cumulative work and energy. `discrete` gives peak and space-time RMS differences against independent elimination with quadrature and duration weights. `native` uses recombined histories. `curves` includes cut 31 and the disputed label. `first`, `rows` and `damage` distinguish first-step field accuracy, raw rows and localized variations. Solver tables use SI. The two reduced studies state their scaled units separately.

Local commits `4922088c0`, `ce841902e`, `3ac8c4bd8`, `951924a21` and `367a39609` contain the contract and projection evidence, time study, private implementation, spatial comparison and Simulator audit respectively. Check whitespace and scope with `git diff --check bcf9bb892 HEAD` and `git diff --name-only bcf9bb892 HEAD`. The scope is this result directory and the working record. Both earlier baselines, all production sources and all acceptance criteria remain unchanged.
