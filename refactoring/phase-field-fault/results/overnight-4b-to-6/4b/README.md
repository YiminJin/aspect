# Two transport legs around a real solve

**Retain as an accuracy experiment.** In the original case the physical checker passes with overlap on each layout separately. The independent two-rank comparison fails. This rules out qualification even here. At equal grid size the timings overlap. The 64-cell overlap run improves the published peak over even 128-cell DG at about a quarter of its time, but that comparison alone misses the recovered peak and MPI errors.

![Stress clocks and transport changes](legs.png)

One rank, original 45° signed RSF, frozen production, 96 material stations, 2 × 1 m Cartesian box, 64 × 32 DGQ2 cells, order six native quadrature, 6 m/s, 10 ms. The left panel uses the analytic reference at each field's own clock. The right panel separates the changes of bulk plus cohesive storage after boundary flux from those of discrete fracture energy, excluding the solve and recovery projection. Regenerate with `python3 "$g/4b/plot.py"`.

## Construction and independent checks

The [private relink](build.py) changes the two calls to advance on the same production path. It measures the actual advecting field in the FE operator, checks the box vertices, checks one owner per global cell, reduces the coefficients once per field and samples the stage exterior at inlet quadrature. For the original pair the velocity spread and transverse component are below 4e−15 m/s. The four passes see 2048 owners each. Phase and mobile inlet are zero, Cartesian normal stresses are −2500.125, +2500.125 Pa, other components zero. The outgoing pass uses the supplied exterior again. A nonuniform velocity fails explicitly. Ignore the inherited DG substep announcement for this private binary. The “Overlap input” records identify the actual operations.

For displacement (k+r) cells, integrate the donor from i−k−1 on [0,r] and i−k on [r,1], against each receiver test, then solve the local mass equation. Both donor integrals and mass include physical area and subinterval width. Three Gauss nodes in each direction integrate these products. The [kernel](translate.inc) applies the existing mean-preserving phase reconstruction. History keeps the existing decomposition of Z=A/F into DG projection and native remainder, signed strain inventory and attainable bounds. The receiver recomputes F, then restores strain. No analytic parent enters the solve. The incoming leg puts this parent at the translated midpoint. The actual correction gives the reflected native trial. Its projected stress and recovered shear feed the second transport, then ordinary acceptance publishes. The independent [reconstruction](verify.py) uses Legendre overlaps, nonperiodic departures, native samples and the full tensor ledger on both legs and both layouts. [Mass and bounds](transport.csv) show absolute phase integral defects below 8e−20 m² and overlap mean changes below 1.4e−17. Enclosures at roundoff down to −2e−16, maximum below .055 for overlap. Largest reconstructed overlap stress defect 1.97e−10 Pa. Instrumented DG CSVs match the stock executable byte for byte.

[Departure regression](departure.py) first reproduced the erroneous 0.3970646748417374 last-cell peak on a four-cell P3 input at −0.96 cell. It is zero after clearing wrapped values at either end. All 18 cases pass, including positive, multi-cell and periodic motion. This repair concerns the Python reference. The coupled experiment admits positive x translation only.

## Physical results

Peak / support RMS in Pa, limits 600 / 200 independently. The arriving and rigid tests refer to the translated incoming history and rigid stage reconstruction. Recovered is the solved reflected trial before the second leg, published is the accepted endpoint.

| Method | Arriving | Rigid | Recovered | Published | Slip / Maxwell (Pa m) |
|---|---:|---:|---:|---:|---:|
| DG |184.125 / 35.625|680.831 / 63.392|752.692 / 71.592|504.174 / 70.059|−17.653733 / 17.664852|
| Overlap |1.194 / .152|124.358 / 9.115|218.282 / 17.125|73.195 / 9.079|−17.008045 / 17.036185|

At 457_0, row 3856, target ∓17.036185228 Pa m, individual budget .340723705 Pa m. DG misses both despite .01112 Pa m net. Overlap net .02814. Stage 4A's prescribed-kinematics and old-source estimates cannot predict the last two peaks. The unchanged checks include rates, force, age, trace and kinematic rows, tangent (overlap 1.03e−8), signed moment (1.74e−17 m²/s), work (.361757464515277 J/m bulk and line, .361753984876374 refined line), restart-independent repeat and original rank thresholds.

[Cases, exits and costs](cases.csv) include both layouts, all clocks, knot terms, work and inventory. Each solves with one correction and zero rejections. Wall seconds cover launch through exit, including diagnostics, excluding Python checking. Memory is maximum rank high water. These are single runs under shared host load.

| Input | DG seconds 1 / 2 | Overlap seconds 1 / 2 | Peak MiB/rank 1 / 2 (approx.) | DG iterations 1 / 2 | Overlap iterations 1 / 2 |
|---|---:|---:|---:|---:|---:|
| 64, 10 ms |11.75 / 7.74|11.57 / 7.10|813 / 530|59 / 60|60 / 59|
| 64, 8 ms at 7.5 m/s |16.27 / 7.30|9.95 / 7.27|813 / 530|59 / 60|59 / 59|
| 128 × 64, 10 ms |52.57 / 33.30|49.28 / 31.88|2562 / 1425|130 / 126|130 / 110|

True relative residuals for standard solves range 9.41e−14 to 1.60e−13. At 8 ms keep the 60 mm shift and recompute Maxwell factor, interior values and ±13.6291 Pa m targets. DG misses recovered (605.61 Pa) and both terms. At 128 cells DG misses slip alone (−12.8680 vs −12.59968 Pa m, 2%). Its recovered peak falls to 92.72 Pa, better than overlap's 136.94. Overlap publishes 39.74 vs 78.59 Pa and passes both terms. Every independent paired comparison still fails zz and xy. No mixed legs were needed to diagnose the physical failures.

## Energy per out-of-plane length

[Full ledger](storage.csv), J/m. Independent rigid profile quadrature gives surface .04587654321 throughout, bulk 6.84263423 → 6.71985645 and cohesive .48904778 → .24876090. This is a continuum comparison with a moving manufactured reference. Native quadrature already starts with .48905446 cohesive. For overlap the recovered bulk is 6.71972423 before the −2.763e−6 projection. The mechanical ledger closes within 4e−12 J/m for both methods.

| Method / leg | Bulk after | Cohesive after | Surface after | Δ all | Limiter contribution | Inlet − outlet |
|---|---:|---:|---:|---:|---:|---:|
| DG in |6.842449|.486637|.04763756|−.00084208|−.00138834|≈0|
| DG out |6.717515|.250595|.05307062|+.00616912|−.00000438|.000018749|
| Overlap in |6.842634|.488918|.04587826|−.00013483|−.00018140|≈0|
| Overlap out |6.719739|.248847|.04588922|+.00007188|−.00000891|.000018750|

Each inlet brings .0937593752 J/m. The ledger uses DG stage face fluxes or the translated donor strip. Subtracting net flux and the limiter isolates the remaining transport change. A rigid continuum translation preserves the surface functional here. Projection, mean-preserving limiting and shifted cell interfaces alter the volume gradients, jumps and consistency terms in the discrete SIPG functional even at conserved mass. This change has no assigned physical dissipation. Refined DG ends at .04608260 and overlap at .0458905. The latter small defect does **not** decrease monotonically. Refined overlap bulk 6.71984, cohesive .248761. Refinement also changes displacement in cell units.

## Partition and retry

At publication, independent corrections miss zz in 9 samples (peak 1.52613e−8 Pa), xy in 32 (3.17056e−8 Pa), first 1_0:/1, against 1e−8 absolute and 3e−11 relative. DG misses 6 and 30. [Earlier internal samples](ranks.csv) have different counts. The common-vector test still solves independently and checks the saved directions, then installs the same serial correction by physical row. Recovered fields match exactly and the original paired checker passes. Tightening only the private linear target from 8e−13 to 4e−15 costs 75 / 70 iterations and reaches 7.19e−16 / 1.10e−15 true residual. The same 9 / 32 failures remain. This localizes sensitivity to forming the independent correction, consistent with Stage 4A's assembly/reduction evidence. It gives no basis to relax the test or increase production iterations.

A solved 10 ms veto followed by a clean 5 ms comparison gives identical accepted observations and both leg records. The subsequent attempt sees a nonuniform advecting field (spread .00439548 m/s) and stops at the guard. No second-step rigid continuation or overlap restart is claimed. Ordinary signed 10 → 20 ms checkpoint and curved mature controls are in 4C. The replicated donor table is suitable for this small test only. Velocity variation, reverse coupled transport, curved cells, AMR and general exterior data remain open.

## Reproduction

Use the root README's environment and scratch variables. The runs here used the source at 37841296e, before the 4C change. Run this block at that revision with this directory's final checker to duplicate the numerical columns. The assignments in the two for loops preserve separate destinations. The paired runner records each real exit and continues for comparison.

~~~bash
export PYTHONPATH=$PWD/benchmarks/growing_fault/nodal_friction:$three/production:$three:$a:$g/4b
python3 -B "$g/4b/departure.py"
bash "$three/production/controls.sh" "$sdk" "$w/prod"
for variant in overlap dg tight; do
  python3 -B "$g/4b/build.py" "$b" "$w/$variant" "$variant"
done
bash "$three/production/short.sh" "$b" "$w"
bash "$g/4b/pair.sh" "$w" overlap ov64
bash "$g/4b/pair.sh" "$w" dg dg64
bash "$g/4b/extra.sh" "$w"
for method in overlap dg; do
  bash "$g/4b/pair.sh" "$w" "$method" "$method-short" --duration .008 --speed 7.5
  bash "$g/4b/pair.sh" "$w" "$method" "$method-fine" --cells 128
done
bash "$g/4b/pair.sh" "$w" tight tighter
mkdir "$w/tables"
python3 -B "$g/4b/verify.py" "$w" "$w/tables"
python3 -B "$g/4b/plot.py"
~~~

The shorter veto runner exits during the following step. The script requires the velocity guard and the first accepted records before comparing those records with the clean run. For the original run the clean comparison was executed separately after seeing that exit.
