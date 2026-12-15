# Stage 12B · Signed work and the first half second

| Decision | Evidence | Consequence |
|---|---|---|
| Accept the arithmetic repair **for this private experiment** | Same frozen iterate, old defect 7.480×10⁻¹⁵ J/m, new 3.40×10⁻³², allowance 2.128×10⁻²³. Actual clean and shortened steps pass, including published travel. | Retain a complete wide return for the reference. No double-only claim. |
| Keep all work and local checks | Missing weight and wrong reaction fail paired work. A mean-preserving corruption passes work and fails point balance. | Constant traction cannot test redistribution by itself. |
| Keep the spatial conclusion narrow | 96/96 one-sided margins resolved. Only 1/8 shrinking straddles resolved. There are 22 old/new near-zero traction discrepancies at N=64. | No qualification for damage growth or pointwise equivalence to all old outputs. |
| **Investigate evolved history transfer next** | At x = 0.439257 m and t = 0.203125 s the same accepted FE increments and incoming ages give endpoint ages 0.07268 and 1.30121 s depending on how the old reaction is sampled. | Test independent propagation of the off-grid elastic inventory before selecting a history representation. |
| Time accuracy remains open | At 55 MPa the 16 and 32 step works differ by 0.21%, yet final RMS reaction differs by 1.50 MPa. At 110 MPa even the 64-step prefix reaches 15.55 slip distances per step. | No time-convergence claim. Address the direct continuity projection separately. It stopped 13 paths before nonlinear iteration. |
| Bound the performance claim | Three matched two-step pairs, median CPU 3.096 to 3.143 s, 9 factorizations in both. | This includes instrumentation and the old arithmetic for comparison. No production decision. |

## What was checked

The supplied stationary trace runs from (0.125, 0.25) to (0.875, 0.25) m. The parent is native, elastic B=1, in a fixed frame with initially compatible 95 MPa shear to input precision. Phase is 0.25 in the band, zero outside. The actual private Simulator uses Q2/Q1 bulk fields, L, signed A, midpoint age at the material labels and endpoint equilibrium M. The consistent nodal and separate mature R0 routes are controls. The 55 and 110 MPa scales multiply the same manufactured weak load. Its dimensionless multiplier is 8 min(t, 0.5 − t) with t in seconds at the **actual midpoint**, also on retry. Nothing in this study changes production, tolerances, the parent model, the source of age or the baseline.

The discrete contract and units are in `CONTRACT.md`. Read `arithmetic.h` first, then `precision.h` and the insertion points in `private_build.py`. The generated `CohesiveFaultSystem::assemble` still calls the Stage 12 gather, section solve, response, residual and endpoint checks. The material accepts once. No alternate time driver or acceptance rule was used.

### Frozen discrepancy and independent return

The 16-column, eight-edge, Q4 × Q4, 256-label step from rest has dt=0.125 s. The original rejected iterate and the instrumented one have identical field, station and work files. Peak free rate was 4.085162×10⁻⁴ m/s. The separate maximum of |V| was 6.755423×10⁻¹⁸ m/s. The worst cuts by absolute old defect are 26, 30 and 32, zero based. At cut 26, x=0.541874408 m, absolute local work totals 0.149754 J/m and the signed line work is 4.74165×10⁻¹³ J/m. Reintegrating its old rates exactly gives 7.327×10⁻¹⁵ J/m error. This is cancellation of opposing shear at depth.

| Frozen calculation | Bulk (J/m) | Line (J/m) | Bulk minus line (J/m) |
|---|---:|---:|---:|
| Original executable | 2.13581528927e−12 | 2.12833541063e−12 | +7.47988e−15 |
| Exact products of original stored outputs | 2.13575506512e−12 | 2.12833541063e−12 | +7.41965e−15 |
| Independent 100-digit primitive calculation | 2.12833541062540235e−12 | 2.12833541062540235e−12 | −1.86e−99 |
| C++ binary128 replay | 2.12833541062540235e−12 | 2.12833541062540235e−12 | +3.40e−32 |

`capture.py` records all 1,536 active native samples of rank 0 before the gate. `frozen.txt.gz` uses 17 significant digits with binary round trips checked. Its columns in order are k, x, y, area, ℓ, h, G, m, d, incoming cut age, then old stress, old A, trial strain and P (each xx, xy, xz, yy, yz, zz), F, free q, resisted q, f, V, b, C, stage stress xy, slip strain, driving, old signed and old absolute shear. `labels.txt` is x, length, parent age, b, C, V and f. The initial signed and absolute travels vanish.

`uncertainty.py` contracts the actual tensors, reconstructs F and both point coefficients from the primitive inputs, and bisects signed A independently in V. It forms each resisted q and integrates both works before casting. Raising precision from 75 to 100 digits changed any cut bulk work by at most 9.14×10⁻⁷⁵ J/m. The sum of absolute contributions is 13.649846589 J/m. C++ replay errors against that reference are at most 2.04×10⁻⁵⁰ m/s and 7.22×10⁻²⁷ Pa. Starting instead at the old rounded b,C gives 2.12833541062541734×10⁻¹² J/m and maximum old root speed error 4.73×10⁻³² m/s. A good root alone does not close the native ledger.

* `cuts.csv` and `arithmetic.csv` separate input precision, the old point calculation, rounded free data, weights/mobility, moment reduction, force representation and root stopping. Keeping FE strain fixed and using an ideal compatible parent changes b by at most 5.43×10⁻²⁰ m/s. The six signed contributions to the exact-product discrepancy are +6.167, −7.707, +3.524, −5.183, +0.445 and +3.497 in 10⁻¹⁴ J/m. They telescope before rounding. `sum.csv` varies ordering including two depth partitions, compensation and extended accumulation. None repairs the old rates.
* Rounding only f gives −8.75×10⁻¹⁷ J/m error. Rounding only the resisted rates gives +4.69×10⁻¹⁸. For C>0, substitution of f=(b−V)/C gives q=(q₀−μ b/C)+μ V/C. The first term has zero normal mean analytically, but it supplies the local absolute travel. Evaluating both terms in double and retaining each in the sum still gives −5.34×10⁻¹⁴ J/m. We rejected that variant. No measured mean is removed.
* `supplied.txt` reproduces the two-point synthetic V=4.56285205147×10⁻¹⁸ m/s and W=1.56848039269×10⁻¹¹ J/m. Force-only and rate-only rounding errors are 5.659×10⁻¹⁴ and 3.164×10⁻¹⁴ J/m versus 1.568×10⁻²² allowed. The C++ control and independent bracket also agree for reversal, exact rest with mixed signs, 2.26×10⁻³⁷ m/s, unequal mobilities and C=0 (operator only, V=b). See `synthetic.csv` and `replay.csv`.

### Where precision is consumed

Every active normal cut in this experiment uses binary128, including Newton and line search. There is no threshold or fallback. The fixed signed law uses the supplied decimal constants for 70 MPa compression and the derivative including the midpoint age. The old double return is retained for comparison on the same leading inputs. The active point rates use q₀−μ f directly. Both the midpoint stress and spring, the slip load, driving term and the condensed derivative consume this response. Virgin sites keep the finite local law. FE rows, linear solves, label transfer, accepted ages and public diagnostics retain their double interfaces. Only the test geometry and constants in this contract are supported.

For each native point, the endpoint reaction follows the independently doubled predictor and the target inventory. The endpoint shear, stress and both travel integrals are computed before rounding. `tails.h` keeps the trailing doubles of stress xy, A_xy, signed and absolute shear under the material cell ID and native index. They accompany the accepted leading fields, feed the next predictor and are gathered and restored with the private checkpoint. Rejected states never replace the accepted map. No compatibility with old checkpoint formats is implied.

`Sections::integrate` adds native area × actual returned f × actual resisted q × dt independently of the line loop. Local integrals use homogeneous MPI byte transport and rank-ordered addition. The original gate still compares the two resulting double totals using 10⁻¹¹ max(10⁻¹² J/m, |W_line|). `accepted_cuts.csv` preserves the individual cut sums. `attempts.csv` retains the unrounded defect, absolute contributions, rate-only cast and a parallel double calculation at the new iterate. This last comparison uses the new fields and reduction order. The old executable on the frozen input is the baseline above.

| Private path | Accepted steps | Corrections / solves | Last mechanics norm | Work result |
|---|---:|---:|---:|---|
| Slow clean | 1 | 1 / 2 | 7.36e−19 | +1.9513e−32 J/m before cast |
| Slow discard and retry | 1 | 4 / 6 | 7.36e−19 | Identical shortened step |
| 110 MPa clean | 1 | 3 / 4 | 8.73e−19 | +5.8375e−31 J/m before cast |
| 110 MPa discard and retry | 1 | 6 / 8 | 8.73e−19 | Identical shortened step |
| 55 MPa load and unload | 2 | 7 / 9 | 8.26e−19 | Both pass. Restart reproduces step 2 |

The two discarded first attempts had work 13.9826051 and 1190.658873 J/m, identical to the ordinary full steps. Both retries reproduce clean fields, every recorded native point, trailing parts, material stations, accepted ages, signed and absolute travel, inventory, instantaneous response, vertex observer and work bit for bit. So does the one-rank restart. The unchanged mechanics tolerance is 10⁻¹³ unless explicitly testing the 10⁻⁹ input control. Projected phase is zero by construction.

The clean accepted work is 2.1283354106254039×10⁻¹² J/m. With only rounded q its error is +2.031×10⁻¹⁷ J/m. Independent 60-digit reconstruction of work from **accepted signed history differences** gives +1.90×10⁻³² J/m. In 185 accepted states including reversals and split cuts, this independent test used at most 2.24×10⁻⁸ of the original allowance. Cumulative drift stayed below 7.52×10⁻³⁰ J/m, inventory minus integrated signed rate below 7.39×10⁻³⁷ m and local absolute travel error below 1.23×10⁻³⁵. `inventory.csv` also records the leading-only loss. The independently integrated double FE work at slow rest, 2.08137×10⁻¹² J/m, illustrates the limit of starting again at rounded fields. It is unsuitable for the acceptance gate.

Incorrect weight, wrong return (+5 kPa at cut 26), and opposing ±10⁻⁴ s⁻¹ redistribution in symmetric Q4 pairs were injected in isolated recoveries. The first two fail work by 0.012474 and 0.005199 J/m. The third passes work and fails the independent constitutive rearrangement in `Sections::store`. None publish. Independent random virtual rates compare a Q4 depth pushforward at physical x with area work against the actual return. The maximum discrepancy is below 10⁻⁸ W/m. Centered differences at immutable parents give best relative errors at most 4.91×10⁻¹¹ for momentum, 1.58×10⁻¹² for divergence and 3.31×10⁻¹⁰ for raw phase. Dropping the cut derivative leaves at least 0.0306 and 0.2287 in momentum and phase respectively. See `tangent.csv`.

### Partition, equivalence and spatial tests

The first two-rank implementation initialized the common sum with each rank's own partial then added ranks 1 onward. Rank 1 counted itself twice. The three failed attempts in `initial-mpi` exited in MPI with no acceptance. Starting every sum with rank 0 fixed this. The serial controls were repeated with the corrected executable and identical results. Two ranks own whole columns here. Three ranks split all 48 cuts between owners, including 32 cuts with mobile samples on both sides of a partition. The slow step passed in both layouts. Continuing the saved slow endpoint on two ranks through t=0.5 s and changing ranks at the ordinary restart both pass. The maximum normalized discrepancy across physical outputs in the partition/retry tests is 0.071. `publication.csv` also shows differences of trailing parts in isolation. A trailing part changes sign at a rounding boundary and carries meaning only when added to its leading part.

The recorded comparison is |difference| ≤ 10⁻¹⁰ + 10⁻⁹ |reference| in SI. All accepted cut and station returns pass against independent signed bisection at their recorded inputs, maximum fraction 1.99×10⁻⁵ of that limit (`returns.csv`). Comparing against previous successful executions, all native state, FE field and age comparisons pass. **22 traction entries exceed the gate** in the two N=64 cases, up to 1.28×10⁻⁸ Pa. They are retained in `differences.csv`. At the first strong outlier k=33, x=0.2551564 m, Δb=−2.248×10⁻²⁰ m/s, ΔC=0. The near-rest change Δ(b/C)=−3.036×10⁻⁹ Pa explains Δf. Endpoint M additionally satisfies f_e=2f−f_n in exact arithmetic. The recorded binary parent gives f_n=2.990×10⁻⁹ Pa. The old endpoint reconstruction misses this identity by up to 9.66×10⁻⁹ Pa at the flagged sites, the new one by at most 6.34×10⁻¹⁴ Pa including instantaneous inversion. The old and new work measurements remain in the execution ledgers.

The independent FE audit reintegrates Q2/Q1 rows, stresses, inventory and the actual unmasked central Bernstein row in virgin material. Across the first-step audit the raw row discrepancy is at most 3.18×10⁻¹⁴ J/m and peak native stress discrepancy 1.02×10⁻⁶ Pa. `bernstein.csv` reports the actual row at each event's cell separately from the physical-rectangle tests. `equations.csv`, `accuracy.csv` and `damage.csv` retain the field errors, refined quadrature differences, margins, widths, locations and signs. Increasing N=16,32,48,64 with eight edges, 256 stations and Q4 takes RMS reaction error from 118.88 to 1.919 kPa at 55 MPa and 185.95 to 3.198 kPa at 110 MPa. At strong N=32 the paired minus independently reintegrated work changes from +0.7584 J/m (Q4) to −0.03817 (Q8), with the mesh and label rule fixed.

The left support is 0.313 m. The damage zero and 1 µm/s crossing are 0.382037 and 0.494006 m at 55 MPa, 0.365280 and 0.420424 m at 110 MPa. Signed A has no finite sliding threshold. At each event the left and right tests of widths 0.0125 m and 0.1/N m all have the correct sign and |reference| above field error plus quadrature change. Fixed straddles resolve 6/8, shrinking straddles only 1/8 (strong N=48). At strong N=64 the left/right shrinking actions are −0.005810 and +0.005965 J/m. The straddle gives +3.738×10⁻⁵ versus +1.535×10⁻⁵, field error 2.204×10⁻⁵ and quadrature change 6.88×10⁻¹⁷ J/m. Its sign agrees without a resolved margin. The actual cell row there is +0.038880 J/m.

The old consistent nodal failures remain separate. At 55 MPa the four-edge nodal work defect is −1.7971×10⁻¹³ J/m versus 3.371×10⁻¹⁵ allowed, and the eight-edge Newton solve stalls. At strong N=16 the successful nodal control gives 5172.7 kPa RMS. The supplied elimination script compares D=diag(M1), DV+Kf=b_N and a vertex law using interpolated incoming age. At strong N=64, eight edges, the lumped left test gives +0.20418 versus −0.005835 J/m. At 32 edges both signs are correct. This is one eliminated step with 256 labels. No third Simulator solver was added.

## Why the half-second interval is still unresolved

![Work, speed and material-age histories](histories.png)

*Figure 1. A and B join accepted endpoints at fixed N=16, Q4 and 256 labels. Dots show the actual samples. The vertical line is peak loading. The 32-step strong path ends at its last accepted point. C distinguishes speeds at their own physical times. D holds strain increments and incoming ages fixed and checks the evolved section load at each material label. Recreate with the figure command below.*

Here n is the requested subdivision count, dt=0.5/n s. Both works use the native mechanical rule. Speeds are maxima over all columns and accepted times, in m/s. Each complete row starts from the same initial condition. Where one rank failed we report a **separate complete run** on the indicated partition.

| Scale (MPa) | n | Ranks | Last t (s) | Accumulated work (J/m) | Peak midpoint | Peak instant | max \|V\| dt/Dc |
|---|---:|---:|---:|---:|---:|---:|---:|
|55|2|1|0.5|18.615|1.102e−5|9.806|2.75|
|55|4|1|0.5|590.978|4.614e−4|1.352|57.67|
|55|8|2|0.5|671.796|6.924e−4|0.197|43.27|
|55|16|1|0.5|664.064|8.745e−4|0.0237|27.33|
|55|32|1|0.5|665.472|1.084e−3|0.00456|16.93|
|110|2|1|0.5|1190.670|4.183e−4|10.55|104.57|
|110|4|1|0.5|4839.718|1.686e−3|9.05|210.80|
|110|8|3|0.5|3206.103|1.422e−3|2.56|88.86|
|110|16|1|0.5|3408.484|1.380e−3|0.520|43.13|
|110|32|1|0.375|2130.910|1.897e−3|0.0792|29.63|
|110|64|1|0.3046875|2115.283|1.991e−3|0.00481|15.55|

The short 55 MPa 64-step prefix ends at 0.03125 s. The serial eight-step paths both stop after 0.25 s. At 110 MPa the two-rank path stops after 0.4375 s. Comparing common eight-step prefixes across partitions gives maximum endpoint reaction and age differences of 2.22×10⁻⁶ Pa and 1.20×10⁻¹⁴ s. No failed prefix is joined to another run. The short-step response has no assumed exact spatial solution.

* At 55 MPa, 16 versus 32 steps, the first clear separation is during acceleration. At t=0.09375 s maximum age difference is 4.0×10⁻⁹ s, at 0.125 s it is 0.00705 s, and at 0.15625 s it is 1.039 s with a 43.40 J/m work difference. At 0.5 s the RMS differences in U, signed and absolute travel are 1.468, 1.468 and 1.478 µm. RMS age and endpoint reaction differences are 0.01070 s and 1.496 MPa. At 110 MPa, 8 versus 16 steps, the corresponding values are 5.676, 5.676 and 12.149 µm, 0.05098 s and 5.462 MPa.
* At strong peak load the 16→32 and 32→64 RMS reaction differences are 2.729 and 1.189 MPa. The maximum age differences are still 0.421 and 0.430 s. A single converging aggregate is insufficient. `matched.csv` compares at common endpoint times. U is ∫a_e dy. Signed and absolute travel integrate the native accumulated shear components. The f and v columns compare endpoint reaction and instantaneous speed. The mid and V columns compare the preceding step stages, whose physical times differ under subdivision. `profiles.csv.gz` retains the spatial trajectories.
* `trajectory.py` rebuilds the cumulative displacement, endpoint pressure, native equilibrium, bulk and spring storage and external weak work, keeping the original multiplier. In the 289 audited states the largest free midpoint and endpoint rows were 4.07×10⁻¹⁴ and 9.56×10⁻¹⁴ m. Spring equilibrium error stayed below 7.69×10⁻⁸ Pa and inventory error below 5.43×10⁻²⁰ m from the leading doubles. External and storage increments agree with the solver within 1.46×10⁻¹⁰ and 7.57×10⁻¹⁰ J/m. Independent external minus storage change minus dissipation stayed below 1.15×10⁻⁷ J/m. There is no moving phase, transport or finite relaxation here.
* At 55 MPa with 32 steps, mechanical, material-station and separately refined line works are 665.4723, 663.8624 and 663.8646 J/m. The maximum single-step Q6 to Q10 change after splitting at all cell and label boundaries is 8.12×10⁻⁵ J/m. At 110 MPa with 16 steps the three values are 3408.484, 3403.906 and 3404.181 J/m. `evolution.csv` keeps these distinct from paired work at the same mechanical points.

### Separate transfer from integration in time

At four common steps, changing 64→256 then 256→512 labels changes the interpolated final age by 45.2 and 26.9 ms RMS at 55 MPa, 40.4 and 16.1 ms at 110 MPa. At 16 steps, weak 256→512 gives 5.60 ms and 7.76 kPa RMS, strong 64→256 gives 65.5 ms and 20.3 kPa. The other 16-step label paths stopped early. Comparisons use the same fixed eight edges and incoming age function. Different label grids use common physical positions on their piecewise linear reconstructions.

For a compatible elastic parent and constant F in the band, b(x)=C[f_n(x)+G〈γ(x)〉], where the brackets denote the mean through the band. Endpoint M implies f_e=2f_mid−f_n. The degree q−1 interpolation reproduces the actual native b,C at labels to 1.05×10⁻¹⁷ m/s and 1.56×10⁻²⁵ m/(Pa s) in the independent Legendre check. The direct recurrence evaluated back on mechanical cuts recovers b to 3.47×10⁻¹⁸ m/s. These checks use the actual field increments.

For the off-grid diagnostic, start at zero nominal initial reaction and evaluate each solved Q2 strain increment at the label. Propagate its elastic reaction by the above identities using the **recorded parent age on each step** and independent signed inversion. No extra age is fed back. This experiment measures accumulated differences due to how the previous elastic response is represented. It does not supply an exact solution of the coupled continuum system.

At the label in Figure 1D the parent age is 1.41235 s. Interpolation gives b=0.00691729 m/s and V=1.94352×10⁻⁴ m/s. Direct propagation gives 0.00645479 and 5.98341×10⁻⁶ m/s. The 1.229 s difference in the one-step endpoint age is much larger than constitutive roundoff. The original first-step polynomial test cannot see the nonpolynomial prior reaction. See `labels_comparison.csv`. Next, vary mechanical order independently at fixed physical time resolution and compare direct label inventory against a spatially and temporally refined coupled reference. Keep the four-way comparison of discretization, interpolation, elapsed time and accepted-state error explicit. No change to the age clock or adoption of the diagnostic is proposed here.

### Failures and cost

All 13 incomplete candidate cut continuations failed the same direct prescribed-row residual check in `restore_continuity`, before the next physical Newton iteration. On serial step 5 of 8 the incoming continuity norms are 1.35×10⁻²¹ and 1.05×10⁻²¹ m². Three residual polishes still leave relative residuals 8.65×10⁻¹³ and 1.09×10⁻¹² against 8×10⁻¹³. This is a separate obstacle to a reliable time study. Keep the projection test unchanged while isolating its conditioning on near-solenoidal inputs. `projection.csv` gives each failed time, scales and hashes of the last accepted exports. The two compressed `t55-8` and `t110-8` text bundles preserve the serial parents at failure. No later recovery fields existed for these attempts.

`cost.csv` collects 94 fresh executions including the discarded implementation, 68 candidate runs and seven clean relink checks. `attempts.csv` lists all 378 attempted intervals, including the original failures, deliberate errors and partial trajectories. CPU is the sum of rank process user and system seconds, RSS the largest per-rank peak in MiB. Some wall times include contention. Cost is measured per invocation. The 320 accepted candidate cut steps include controls and repetitions. They used 84,384 wide mechanical cut returns including trial evaluations within those steps, zero triggered fallbacks. Counts exclude label queries and post-recovery finite differences. The worst absolute pre-cast work defect divided by its allowance was 2.47×10⁻⁸.

| Workload | Newton corrections | Direct factorizations | CPU s | Peak MiB |
|---|---:|---:|---:|---:|
| Original two-step median |7|9|3.096|296.2|
| Repaired two-step median |7|9|3.143|296.2|
| Slow clean |1|2|0.927|292.5|
| Slow including discard |4|6|2.089|295.9|
| Strong N=64 |3|4|60.21|1594|
| 55 MPa, 16 steps |24|40|11.63|277.7|
| 110 MPa, 16 steps |33|49|15.93|277.6|

The paired timing runs alternate order in fresh single-rank directories. The median elapsed times were 4.335 and 4.377 s. This is insufficient evidence for a significant speed difference. The old return and expensive diagnostics are still present. It would be premature to optimize a switch between precision modes.

## Reproduction and provenance

Reviewed head and starting checkout `7fe33af2de4c829ecb3fa3582226bb69439e9f55`, branch `experiment/nodal-cohesive-friction`. No tracked differences. All 133 original untracked records, including the assignment and supplied script, are preserved. The initial porcelain status SHA-256 was `0105bd543441e24b1de2f5a2727cda5cbf8ba61d4d6232f08b4fa680b3834635`. The fixed Release handoff uses ASPECT 3.1.0, GCC 12.4, deal.II 9.6 and Open MPI 5.0.6, local homogeneous MPI and one numerical thread per rank, at most four workers. The SDK banner `b67c17095` is configure-time metadata. The measured scratch root was `/tmp/rf12b-7fe33af2d`. Stage 12 and production stayed read-only.

The old baseline was rebuilt. Unchanged objects and prior successes were also available from `/tmp/rf12-977309566/suite`, whose generated Stage 12 sources compare byte for byte with the fresh ones. The frozen capture and first experimental links reused that cache. The first serial binary predates the rank initialization fix. The final link repeats slow, retry, history and FD identically. A separate relink against the freshly built baseline reproduced the work, acceptance, native state and age files byte for byte for slow, slow retry, strong clean and retry, history, restart and the three-rank split. SHA-256 prefixes are `de4be8db135b38b7` for the fresh Stage 12 executable, `713c46bcfbf5143d` for the initial private binary, `5d5f0e35eb578d20` for the MPI fix and `92810f610111466a` for the clean relink.

The private executable passed 3,490 assertions in 86 unit cases. Two-rank mature startup gave byte-identical compression, mesh and both profiles through the first step versus the fresh Stage 12 build. The crop excludes the 40 km junction. The separate existing 42 s adaptive BP3 study used incoming vertex age at `37e3076e7` versus midpoint vertex age advanced before interpolation at `bab9acd65`. At a 1 s ceiling the 1 mm/s crossing improved from 1.459 s late to 0.007 s early, 48 accepted steps each, no rejection and four extra midpoint corrections. Peak projected shear error rose from 247 to 608 Pa. The acceleration was concentrated at one vertex. This is archived temporal evidence only. No BP3 acceleration experiment was repeated.

The archived comparison is here.

```text
refactoring/phase-field-fault/results/bp3-adaptive-acceleration/README.md
```

Commit `72b6e51c8` freezes the primitive evidence and independent arithmetic. Commit `df597a3ce` applies the private repair. Commit `f5571fcae` records the verification scripts, figure and tables. Use this command from the worktree root with an absent scratch destination and the local Release SDK and plugins. It builds the baseline, preserves failures, runs the independent tests, links the candidate and recreates the review. The obsolete MPI bug is not reintroduced. Without an existing archive the driver reruns the extra old successful comparisons. The optional author script is read in place.

```bash
g=refactoring/phase-field-fault/results/normal-cut-signed-work
bash "$g/verify.sh" /tmp/rf12b-new
python3 "$g/figure.py" "$g"
git diff --check 7fe33af2d HEAD
git diff --name-only 7fe33af2d HEAD
```

The numerical review can be repeated on the measured directories alone.

```bash
ARCHIVE=/tmp/rf12-977309566/suite bash "$g/verify.sh" /tmp/rf12b-7fe33af2d reference review
```

The scoped diff check passed. The change belongs entirely to this private evidence directory and the working record. No growth, oblique geometry, transport, moving trace, finite Maxwell relaxation or production integration is qualified.
