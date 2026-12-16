# Stage 15A · Resolution of stationary elastic cuts

**Bulk discretization still controls work and slip.** At fixed D/32, going from 64 to 80 cells per side lowers work by 1.36% and sampled maximum slip by 2.06% (change relative to the coarser mesh). Even at fixed positions the slip changes by up to 0.01010 µm. No tested mesh qualifies both quantities at the exploratory 1% level. The largest calculation gives 2.90016 J/m and 0.51450 µm. These are finite-grid measurements. The last changes quantify sensitivity. We have no bound on the remaining mesh error.

The endpoint of maximum reconstructed speed is robust at 8D = 7.8125 ms. Its magnitude still changes. For inexpensive time comparisons on a given mesh use a D/8 ceiling with the original slip cap and exact knots. For spatial comparisons use D/32. Retain the public Q8 panel rule. The cheaper Q4 rule suffices for this reduced study of integrated work. Two adaptive ASPECT cases exceed the strict raw storage comparison. The signed free-row replay explains the excess below. No equations, solver settings in the example, acceptance thresholds, regression files or production code changed.

![Independent time, mesh and phase comparisons and fixed-location slip](resolution.png)

**Figure 1.** A and B use the same work scale. A uses Q8 at N=16 and Q4 at 32. B uses Q4 for both uniform grids and Q8 for the 16 historical endpoints on each mesh. In C, “14” uses those endpoints, “0.10” tightens only the slip cap, “D/4” tightens only the ceiling and “Both” applies both changes. Negative bars indicate excess work. D connects passive probes spaced 5 mm apart in the central 0.26 m. D in time labels is 0.9765625 ms. Regenerate with the figure command below.

## Fixed problem and checks before extension

Reviewed and actual baseline `da04b107235c031468ee9716c42f12ff72a027a1` on `experiment/nodal-cohesive-friction`. Clean tracked tree, 145 pre-existing untracked entries including the assignment and supplied script. Initial `git status --short -uall` SHA-256 `f3e7f42473d8c78c21b3cc04cdc9550b9a5036a17eb8ce816a55714909602fed`. Script SHA-256 `56fc51f8b356f888507b146a2e1e7cdf0f7c9e457088ddacfd411905d23db428`. Preserved earlier evidence. All new trajectories start from fresh histories.

The Stage 14 example and Stage 13B contract define the equations. The unit square has zero velocity walls, pressure datum at the origin, Q2 displacement and Q1 pressure, 2(2N−1)²+(N+1)²−1 free rows. The centered 30° band spans |s| ≤ 0.375 m, |r| ≤ 0.0625 m. Sharp damage 0.25 inside, zero outside, length scale 0.0625 m, G = 80/3 GPa, uniform compatible prestress 95 MPa, initial age 1 + 0.4 sin(10π(s+0.375)/0.75) s. The unchanged tangential body force is proportional to r exp[−((r/0.08)²+(s/0.24)²)/2] with coefficient 2.46×10¹⁰ N/m⁴ times piecewise linear amplitudes 0, 0.9, 1, 1, 0 at 0, 4, 8, 9, 13 D. Whole-cell tensor Q8, fitted tangential panels and Q4 per face-split normal segment. Only panel order varies in the integration test.

In SI, h = Δt/2, z = h uₘ, γ = 2 t·ε n, F = H/(1+H) from the fixed degradation, Bz = ∫Fγ(z) dr, c = ∫F/G dr, K = K₀ − ∫F γ⊗γ dA and P = Bᵀ diag(ds)/G. K₀ includes both pressure blocks with pressure scaled by G. Relative to the balanced initial state, endpoint equilibrium is KX + Pfₑ = βl. Eliminating the bulk increment gives

    (cI + B K⁻¹ P)(fₘ − fₙ) + hV = B K⁻¹ l (βₘ − βₙ)
    fₘ = R(V, A_h(θₙ,V)),   fₑ = 2fₘ − fₙ,   Uₑ = Uₙ + 2z.

Signed A uses a = 0.0137, b = 0.01, Dc = 1 µm, 70 MPa compression and the input radiation damping. A_h is the exact constant-rate aging update. Acceptance advances θ by A_Δt, slip by Δt V, travel by Δt |V|, work by Δt Σ ds fₘV. This elimination requires affine loading within the step. Each passive cut advances its own age, reaction and slip by c(fₘ−fₙ)+hV = Bₚz on the solved bulk field. It contributes no force or weight. No transfer between changing grids.

The supplied script reproduced all nine entries (J/m). Serial times come from accepted Stage 14 serial rows, with no controller in these replays.

| N | Serial times | D/8 | D/16 |
|---:|---:|---:|---:|
| 16 | 3.141041 | 3.323547 | 3.336905 |
| 24 | 3.053345 | 3.230855 | 3.243846 |
| 32 | 2.947193 | 3.118867 | 3.131429 |

The diagonal changes by −0.31%. Refining time first adds 6.24% at 16, then refining the mesh removes 6.16% at D/16. The new model uses the supplied mixed assembly, Stage 13B geometry and scalar returns, and blocked bulk solves. On N=16 Q8 it checks load, condensed operator and response against the original elimination within 10⁻¹³ in scaled units and replays every accepted state (slip <10⁻⁹ µm, age <10⁻⁹ s, reaction <10⁻⁸ MPa, work <10⁻⁹ J/m). For larger studies Newton iterates the diagonally scaled traction correction to relative defect below 10⁻⁶, checking the original section equation below 10⁻¹¹ µm every time. Work and sampled slip agree with the supplied nine runs within 10⁻⁸ J/m and µm. ASPECT replay uses the original dense Newton solve independently of this acceleration.

## Independent time refinement

N=16 Q8. Work increments in J/m use the two ramp segments together, then the hold [8,9]D and unloading [9,13]D. Slip and age are final sampled maximum absolute slip and minimum age. Numeric clocks give steps per D. A cap limits per-step travel divided by Dc.

| Clock | Steps | Ramp | Hold | Unload | Total | Slip µm | Age s | Peak µm/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 14, 0.25 | 16 | 1.20347 | 1.90877 | 0.02879 | 3.14104 | .554735 | .365461 | 357.36 |
| D, 0.10 | 22 | 1.27950 | 1.90368 | 0.07693 | 3.26010 | .575044 | .358440 | 356.02 |
| D/4, 0.10 | 66 | 1.31287 | 1.90145 | 0.11916 | 3.33348 | .587609 | .354151 | 355.42 |
| 1 | 13 | 1.20347 | 1.90903 | 0.00089 | 3.11340 | .549853 | .367175 | 357.36 |
| 2 | 26 | 1.28985 | 1.90304 | 0.02027 | 3.21316 | .566943 | .361244 | 355.83 |
| 4 | 52 | 1.31287 | 1.90145 | 0.06968 | 3.28400 | .579162 | .357031 | 355.42 |
| 8 | 104 | 1.31876 | 1.90104 | 0.10374 | 3.32355 | .585919 | .354725 | 355.32 |
| 16 | 208 | 1.32024 | 1.90094 | 0.11572 | 3.33690 | .588189 | .353954 | 355.29 |
| 32 | 416 | 1.32062 | 1.90092 | 0.11901 | 3.34054 | .588806 | .353745 | 355.29 |
| 64 | 832 | 1.32071 | 1.90091 | 0.11985 | 3.34147 | .588963 | .353692 | 355.29 |
| 128 | 1664 | 1.32073 | 1.90091 | 0.12006 | 3.34171 | .589003 | .353678 | 355.29 |

At every accepted endpoint we compare with a coincident refined endpoint. For irregular grids split each accepted interval into equal parts ≤ D/128. Uniform comparisons use D/128 at N=16 and D/64 at 32. Nested adaptive references give 3.341706–3.341730 J/m. The Stage 14 work and slip deficits are 6.00% and 5.82%. The 0.10 cap alone leaves 2.44% and 2.37%. Both changes leave 0.247% and 0.237% on this particular grid. At 8.25D the ratio 0.08570 exceeds the proposal threshold 0.85 × 0.10. The next step is 0.247948D. A 0.002052D remainder at 9D then restricts early unloading through the 35% growth limit. N=24 never triggers that sequence. Its D/4 trajectory stays uniform. Relying on this accident would bias a mesh comparison.

* **Time settings for totals.** D/4 still misses work and slip by about 1.7% on both 16 and 32. D/8 is the coarsest tested uniform choice below 1% on both. At 16 the largest coincident differences are 0.01816 J/m, 0.003084 µm, 0.001047 s in minimum age and 0.0373 µm/s in endpoint maximum speed. At 32 they are 0.01686, 0.002865, 0.001009 and 0.0325 in the same units. Among 13 fixed positions, age differences reach 0.00184 and 0.00175 s respectively (rounded up). D/4 alone gives a 0.00335 s minimum-age difference and 0.00587 s fixed-position difference at 16.
* **Phase increments.** At 16, D/8 misses 13.6% of unloading work even though the total is close. Use at least D/32 to study unloading (0.88% below D/128, about 0.85% short in maximum slip increment). D/64 reduces those differences to about 0.18%. The small first ramp contributes only 0.0003365 J/m at D/128. The two ramp intervals are preserved separately in the tables.
* **Order and residual uncertainty.** Successive difference ratios on D/16, /32, /64 and /128 at 16 give log₂ ratios 1.97 and 1.99 for total work, final maximum slip and minimum age. N=32 gives 1.97 on /16, /32, /64. On that evidence one third of the last change estimates the finest remaining time error at 16 as 0.000078 J/m, 0.000013 µm and 0.0000045 s, at 32 as 0.00029 J/m, 0.000049 µm and 0.000017 s. No order assigned to adaptive clocks or moving spatial extrema.
* **Speed and timing.** Evaluate R⁻¹(fₑ, θₑ) at the knots separately. At 16 the D/128 endpoint maxima just before, at and just after 8D are 351.400, 355.285 and 355.007 µm/s. All runs put the largest endpoint value at 8D. The finest spacing there is 7.63 µs. This locates a sampled cusp without resolving any possible substep extreme. Even the serial endpoint peak is within 0.59% in time on this mesh. Its largest midpoint sample is only 345.732 at 8.33828D. D/4 gives 351.041 at 8.125D, D/8 gives 353.110 at 8.0625D and D/128 gives 355.146 at 8.00391D. Use knot reconstruction for timing. D/8 is sufficient for a midpoint peak within about 0.62% in amplitude here.

## Space at D/32

Q4 versus Q8 first at 16, 24, 32 and later at 48, with Q4 per normal segment throughout. Across all matched clocks the largest changes were 2.61×10⁻⁷ J/m in work, 5.89×10⁻⁸ µm in fixed-position slip and 2.25×10⁻⁸ s in fixed-position age. Sampled maximum slip moved up to 0.0007324 µm because the sample locations changed. The Q4–Q8 work difference at 48 was about 10⁻¹² J/m. This comparison supports using Q4 for the remaining reduced grids. It does not establish pointwise accuracy between probes.

Q4 panel results below. The last three columns follow the **same** passive cut at s = +0.025 m through its own history. Its rate is reconstructed at 8D. All other slip and age columns are final.

| N | Work J/m | Max slip µm | Min age s | Peak µm/s | Probe slip µm | Probe age s | Probe µm/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
|16|3.34054|.58807|.35372|354.80|.58886|.37186|355.33|
|24|3.24738|.56779|.36857|342.60|.54825|.38708|330.21|
|32|3.13485|.55169|.36989|332.42|.55164|.38579|332.35|
|40|3.05901|.54762|.37703|329.95|.54039|.39010|325.38|
|48|3.00652|.52893|.37938|318.49|.51779|.39891|311.46|
|56|2.96862|.52796|.38337|317.79|.52550|.39588|316.21|
|64|2.94009|.52532|.38568|316.18|.51939|.39828|312.44|
|80|2.90016|.51450|.38855|309.49|.51165|.40134|307.68|

At 80, D/16 → D/32 changes work by +0.003174 J/m and slip by +0.000544 µm. Even using that whole change as a temporal sensitivity scale gives 0.11% each, compared with 0.03993 J/m and 0.01081 µm on the last mesh interval. The near-second-order trend at 16 and 32 suggests about 0.00106 J/m and 0.00018 µm remaining at 80 if it continues there. The 56 → 64 work change alone is only 0.96%, while 40 → 80 changes work by 5.19%. No spatial order inferred.

Both sides contribute. At 16 → 80, work on s < 0 falls from 1.40248 to 1.22013 J/m, work on s > 0 from 1.93806 to 1.68003 J/m. The respective signed slip integrals go from 0.02464 to 0.02147 and 0.03403 to 0.02955 µm·m. Splitting every increment by motion sign gives forward integrals 0.05866 → 0.05102 µm·m and reverse magnitudes below 5×10⁻³⁰ µm·m throughout. No resolved reversal.

From 64 to 80, slip at s = −0.025, 0, +0.025 m changes from 0.31623, 0.45240, 0.51939 to 0.31137, 0.45198, 0.51165 µm. Center-only agreement misses both shoulders. Among 149 positions, the largest slip difference occurs at +0.005 m, the largest age difference is 0.00644 s at −0.005 m. Among 13 tracked stations the largest 8D rate difference is 4.76 µm/s at +0.025 m. The sampled peak falls by 6.69 µm/s. The minimum age change of 0.00286 s is smaller than 1% but the 40 → 80 change is 0.01152 s. Use these spreads when reporting age or peak speed.

### First discrepancy and location

At 4D, before rapid sliding, isolate the elastic predictor by setting slip identically zero and solving (cI+B K⁻¹P)f = B K⁻¹ βl. Check BU = cf on the active cuts and measure BₚU/c on common cuts. The locked solution scales with the first nonzero load. At +0.025 m it already changes from 52.119 MPa at 16 to 51.985 MPa at 80. In the actual D/32 solutions only 0.000334 and 0.000292 J/m have accumulated at 4D. Even the smooth term Bₚ K₀⁻¹ βl/c varies on coarse grids. This term uses the same single full-cell load and pressure constraint and isolates the response before the band correction.

For 64 → 80, RMS changes of that smooth term are 0.00060 MPa in |s| ≤ 0.10 m, 0.00062 in the flanks and 0.00057 near the tips (0.30 < |s| ≤ 0.37 m). With the locked band they grow to 0.01419, 0.01174 and 0.00823 MPa. Within each normal cut split at cell faces and 12 equal physical bin boundaries. Q4 integrates each bin's engineering shear and their mean independently recovers BₚU. The two outermost bins occupy one sixth of the width and account for 56% of squared bin-mean changes in the active patch. They contribute −0.01806 MPa to its mean driving change. The remaining ten bins offset this by +0.00614 MPa. Edge concentration is weaker on coarse grids (8.3% of squared changes for 16 → 32). Interior cancellation matters.

Using equal 5 mm probe weights to locate changes in cumulative work density gives 98.1% of absolute change in the patch and less than 10⁻⁸ of it near the tips on the last interval. This diagnostic estimates −0.03767 J/m across the sampled span versus −0.03993 J/m by full panel integration. Only the latter enters total work. The locked response is sensitive across the band. Rate sensitivity concentrates its work consequence centrally. The edge measurement supports testing transverse resolution, but cannot by itself separate interpolation at the stiffness jump from along-band bulk error.

**Next discriminating experiment.** Keep this square, sharp profile, physical labels, knots and loading. Compare the locked predictor first on meshes refined locally along the two long interfaces versus equal-cost refinement in the patch interior, with the same tip resolution. Track the transverse bins, integrated driving shear and fixed-position differences against a finer interface-fitted elastic reference. Only then repeat the signed D/32 history and full work on those fixed meshes. Defer weakening and growth.

## Ordinary ASPECT

Public input → Simulator iterated Newton → stationary cohesive assembly and linear solve → material candidate → acceptance and published band history. The existing provider supplies the loading, the Simulator controls time and retry, the material owns accepted stress, pressure, displacement and cut histories. For observation only, CMake specializes three hard-coded grid conversions of the archived Stage 14 observer in the scratch build. The public parameter file supplies physics, changing repetitions, first and maximum step, cap and linear backend for this test. Four new validated runs, one rank, distributed Krylov, one thread. The historical direct row is included for context.

| N, ceiling, cap | Accepted / veto | Newton | FGMRES | Wall / CPU s | MiB | Work J/m | Slip µm | Final storage J/m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|16, D, .25 direct|16 / 1|28|–|32 / 31|328|3.141041|.554735|.009981|
|16, D, .10|22 / 2|40|2039|58 / 28|288|3.260098|.575044|.010738|
|16, D/4, .10|66 / 0|103|5276|222 / 75|288|3.333481|.587609|.011220|
|16, D/4, .25|52 / 0|78|4000|176 / 58|287|3.284002|.579162|.010895|
|24, D/4, .10|52 / 0|78|4513|428 / 166|419|3.192392|.558464|.010497|

Costs cover 12.6953125 ms of physical time, including checkpoints and audit I/O. Concurrent runs affect wall time. The last two rows have identical endpoints. The extra N=16 control removes the early unloading bias. N=24 requires the same number of corrections and 13% more iterations. Every new correction used one full solve, no residual polishes or backtracking. True linear residuals reached at most 1.624×10⁻¹³ (ceiling 8×10⁻¹³). Both N=16, D vetoes attempted 8D with travel fractions 0.16830 and 0.11589. Hashes verified unchanged accepted parents on retries, publication only on acceptance, and exact agreement of accepted times with output. All trials including vetoes were replayed.

At 80 the reduced model used 2,808 cuts, 164,768 native points, 139 s setup and 16.1 s for D/32. The full three-clock process reached 1,048 MiB and 168 s. At 48 the D/32 evolution took 10.7 s at Q4 and 29.1 s at Q8. These are comparisons within a test calculation that reuses the same elastic factorization, without Simulator services.

### Independent replay and failures

All 194 trials pass reassembly. The measured and recomputed midpoint and endpoint norms meet 10⁻¹³ and 2×10⁻¹² m. The largest measured norms were 6.08×10⁻¹⁴ and 2.20×10⁻¹³ m. Maximum row discrepancy 1.66×10⁻¹⁸ m, endpoint norm discrepancy 1.16×10⁻¹⁸ m, local residual below 6×10⁻³¹ s⁻¹. Line versus area work used at most 3.32×10⁻⁸ of the gate 10⁻¹¹ max(10⁻¹², |increment|) J/m. Omitting one segment breaks the gate on every attempt. Largest energy imbalance 9.71×10⁻⁹ J/m (guard 10⁻⁵), unexplained after signed residual pairing 1.18×10⁻¹⁰ J/m (guard 10⁻⁷).

Raw unperturbed peak differences across all histories are 2.95×10⁻¹⁴ m displacement, 1.83×10⁻¹⁵ m slip, 0.0575 Pa stress, 9.95×10⁻¹⁰ s age and 3.84×10⁻⁹ J/m work. **Two raw storage comparisons fail the extra Stage 14 screen of 10⁻⁶ J/m.** No other raw screen fails.

| N=16, cap .10 | First attempt | t/D | Midpoint norm m | Endpoint norm m | Storage J/m | ASPECT minus exact J/m | Predicted shift J/m |
|---|---:|---:|---:|---:|---:|---:|---:|
| D |17|9|6.077e−14|2.194e−13|13071.24|−1.033564e−6|−1.033644e−6|
| D/4 |38|9.0027703|5.882e−14|1.315e−13|13053.14|−1.227198e−6|−1.227414e−6|

Only attempt 17 crosses in the first case. Attempts 38–52 and 54 cross in the second. Stage 13B prescribes a separate replay using the measured **signed** free residual on each attempt. Momentum uses the absolute midpoint and continuity uses the increment, so the old continuity defect enters the absolute solve. The independent inverse supplies the midpoint shift. Twice that shift minus the old endpoint shift gives the new endpoint shift and explains the alternating storage differences. There is no fit to energy. The two first-crossing errors fall to 8.00×10⁻¹¹ and 2.16×10⁻¹⁰ J/m. Across all four replays the remaining storage discrepancy is ≤4.08×10⁻¹⁰ J/m. The propagated-error contract passes. This identifies a sensitivity to allowed free-row error at high storage. There is no evidence here for changing the discrete equations or tolerances.

The separate Stage 14 failures remain as recorded there (pressure constraint and five ordinary CTest comparisons, legacy compiler-sensitive vertex and restart comparisons, translating profile checks). Those baseline comparisons were outside this qualification and were not rerun.

## Reproduce and inspect

Run from the source root. The measured runs used scratch `/tmp/rf15a-da04b1072`, a retained Stage 14 Release build and benchmark plugin. For a new build use the Stage 14 reproduction guide through `configure_aspect` and `build_plugin` for the ordinary benchmark, then set `v` below to that build's parent. The recorded ASPECT executable and benchmark library SHA-256 values were `dae667f731e68af7905fb883ad4987b839c9b341fc33e0a93135668ec1876495` and `2dcb0b81436f7540524339b868a7b46a4f5fefc8a3411aca060fda5b160660a7`. GCC 12.4, Open MPI 5.0.6, deal.II 9.6 local build, Python 3.14, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. At most four concurrent single-thread jobs. Commands below serialize them. The supplied external script also needs mpmath. Its table is included so the study can run without the external file.

~~~sh
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
d=refactoring/phase-field-fault
q=$d/results/stationary-cut-qualification
v=/tmp/rf14-b12d9dcf8
b=$v/build
w=$(mktemp -d)
export MPLCONFIGDIR=$w/mpl
if test -f "$d/stationary_refinement.py"; then
  python3 "$d/stationary_refinement.py" > "$w/reference.csv"
  diff -u "$q/data/supplied.csv" "$w/reference.csv"
fi
python3 "$q/study.py" "$w" 16 8 serial 1 2 4 8 16 32 64 128
python3 "$q/study.py" "$w" 24 8 serial 4 8 16 32
python3 "$q/study.py" "$w" 32 8 serial 4 8 16 32
python3 "$q/study.py" "$w" 16 4 8 16 32
python3 "$q/study.py" "$w" 24 4 8 16 32
python3 "$q/study.py" "$w" 32 4 serial 4 8 16 32 64
for cells in 40 48 56 64 80; do
  python3 "$q/study.py" "$w" "$cells" 4 8 16 32
done
python3 "$q/study.py" "$w" 48 8 16 32
cmake -S "$q" -B "$w/audit" -DAspect_DIR="$b" \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/audit" -j1
python3 "$q/simulator.py" "$b/aspect-release" "$v/plugin/libstationary_cuts.release.so" \
  "$w" 16/1 16/4 24/4 16/4/25
python3 "$q/check.py" "$w"/N*
~~~

The last command completed every replay and exited **2** for the two raw storage failures above. A different failure must be investigated independently. Continue collecting the measurements after inspecting the checks.

~~~sh
python3 "$q/matched.py" "$w"
python3 "$q/collect.py" "$w" "$w/tables"
python3 "$q/figure.py" "$w/tables" "$w/resolution.png"
~~~

For just the figure using archived tables, run

~~~sh
python3 refactoring/phase-field-fault/results/stationary-cut-qualification/figure.py
~~~

The N=16 repeat matched phase, passive, locked and time comparisons. Recollection reproduced all physical columns and the plot byte for byte. Timing columns vary. Read `model.py` for elimination and `study.py` for passive histories, knot sampling, elastic loading and cost. `check.py` uses the archived Stage 14 reassembly and Stage 13B replay. `matched.py` constructs nested clocks and `collect.py` computes the spatial diagnostics.

Table key under `data`

* `supplied` records the external run. `runs` records one trajectory per row including signed motion, half-band contributions and both peak definitions. `phases` gives increments ending at the listed knot and extrema attained at that endpoint. `reduced_cost` includes setup and all clocks per process. Clock integers mean D divided by that integer. Suffix `-fine` means nested refinement of an accepted clock.
* `time` gives maxima of absolute differences over all coincident endpoints, including passive differences over the 13 stations. Self-comparisons mark the finest uniform clocks. `trace` retains selected paired N=16 samples including every adaptive endpoint. `integration` reports absolute Q4–Q8 differences.
* `stations` tracks the 13 common positions. `profiles` holds 149 locked 4D measurements and final passive states per grid. `location` reports finer minus coarser diagnostics by region. Edge fraction uses squared changes of bin means. Density fraction uses absolute changes of sampled final work density.
* `cost` covers all ASPECT attempts. `attempts` gives trial clocks, veto flags, work, storage, row norms and energy imbalance. Signed raw and predicted shifts are recorded for accepted endpoints only. `checks` holds per-case maxima and counts of raw storage failures. `errors` reports maximum absolute differences for exact (0) and signed-residual (1) trajectories, including vetoes. Times are seconds unless normalized by D, work and storage J/m, density J/m², passive slip µm, speed µm/s and age s. Simulator field comparisons use SI except for section and inventory columns explicitly marked µm.
