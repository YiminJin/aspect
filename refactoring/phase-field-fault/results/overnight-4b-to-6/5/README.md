# BP3-QD balanced 60° contact crop

**Pass for fresh startup and four positive steps.** This short velocity-weakening segment exercises startup only. [crop.py](crop.py) combines the current common and production inputs, uses the shipped historical vertex generator at height 125 m and selects BP3 balanced loading on left, right and bottom. The box is [−62.5,187.5] × [0,125] m. The free surface is present. There are 16 material IDs and 2750 cells. No historical core patch or old checkpoint. The SDK BP3 plugin SHA256 is 1e39cc91d18c3e6ba5b9c9b0b5816c4163d5487c8810b59b01c0f24fc7a5e6c6.

The earlier level-4 recipe failed at construction. The balanced observer calls bottom_patch, which requires twice the finest spacing to equal 3.90625 m. Use the plugin's documented extra pass (level 5) and Refine bottom contact. The resulting basal patch has 1728 cells at 1.953125 m and the ordinary band stays at 3.90625 m. All mesh inventory bad counts are zero. The historical 1388-cell timings and clocks therefore do not apply. The 40 km creep onset leaves this crop free. Separate diagnostic inputs place the onset at ID 10 (96.225 m) or ID 0 to exercise reactions and uniform plate motion. No change to strengths, initial equilibrium ages, damping, gravity, tolerances or acceptance rules.

![Crop histories and closure](crop.png)

Free and prescribed histories at stage and endpoint clocks. Age minus the initial 8000 s and elapsed time isolates the slip term. Gray shading marks prescribed IDs 10–15 at the mixed fourth step. Use `python3 "$g/5/plot.py"`.

## Results

[Steps](steps.csv) include wall seconds for each complete run, iteration counts and rejected attempts. [Profiles](stations.csv) give all 16 stations at each clock for free, mixed and uniform runs. [Minima](compression.csv) keep the native locations including bottom and surface separately. All accepted with zero cuts and no rejected raw or filtered contact records.

| Free step | Accepted s | Δt s | Newton | Stokes iterations | Max rate nm/s |
|---|---:|---:|---:|---:|---:|
| 0 |0|0|1|24|1.00000|
| 1 |1755.460|1755.460|4|156|.85566|
| 2 |3895.861|2140.401|4|156|.63595|
| 3 |6505.269|2609.408|4|156|.47294|
| 4 |9686.470|3181.201|4|156|.35197|

The 100 s initialization interval supplies the mechanical coefficient only. Age and slip do not advance there. Endpoints use the full duration, stress, velocity and closure use the mechanical stage. Two ranks took 17.60 s vs 15.14 s on the SDK, restart after step 2 took 9.24 + 8.58 s. The SDK, uninterrupted relink and split relink have byte-identical station and compression files at all five clocks. Serial took 23.36 s. Maximum serial differences were 2.69e−24 m/s, zero age, 5.51e−21 m slip, 6.79e−7 Pa shear and 1.27e−6 Pa raw compression. These are single timed runs.

[Ceiling comparison](refinement.csv) uses 1600 and 800 s. At 3200 s, maximum age and slip differences are .00196 s and 8.38e−9 m. At the corresponding 2400 s midpoint, comparing the coarse stage with the average of the two bracketing fine stages gives 1.87e−12 m/s, 16.21 Pa shear, 28.96 Pa raw and 8.26 Pa filtered compression. Two levels cannot establish an order.

## Reconstruct the balance

[observe.py](observe.py) recompiled just the affected 4C unity object to observe 101704 native support points per evaluation. All ordinary profile and compression files matched those of the observer byte for byte. [check.py](check.py) uses the tensor before slip to compute the updip shear and normal stress in the 60° frame. It checks raw compression as 50 MPa + p − τnn and driving shear as 26546122.365133367 Pa + s·τn, followed by −κχ(V−Vplate). The updip and normal vectors are (−1/2,√3/2) and (√3/2,1/2). Each κ is the midpoint Maxwell viscosity. The transverse AT1 first integral reduces to dr/dθ = 40(1−φ)/√(1.5−φ) m with φ=.6 cos²θ. Independent Simpson integration gives a maximum density difference 4.70e−9 m⁻¹ from the tabulated profile. The profile integral includes the input degradation scale. Q1 moments with JxW χ give the consistent projection and 20 m Helmholtz closure. The filter stiffness averages the two slopes on vertex planes and vanishes on constant extensions.

At uniform 1 nm/s the slip correction cancels pointwise. Omitting the reference would change the initial peak by 88.46 Pa. An initial diagnostic expecting spatially constant projected shear to .001 Pa found departures up to .0016943 Pa from prestress. The independent tensor contraction explains the entire perturbation including the largest offset at ID 10. In particular the two-rank uniform control itself has nonzero correction stress (1.3533 Pa peak at native points initially). Cancellation of relative slip does not imply a zero FE velocity correction. The direct decomposition checks projected perturbations to 2e−5 Pa and native prestress addition to 2e−8 Pa.

Use the exact aging solution at each vertex at half duration, interpolate **log age** along dip, evaluate the shallow asinh law at the filtered pressure and add 4624440 Pa s/m times speed. Use the full duration for the independent endpoint age and integrate the accepted slip rate once. The largest normalized free-row errors were 1.16e−14 free and 2.83e−13 mixed against 1e−12. Contracting rate with section moments matches signed bulk work. Mixed step 4 gives 7099.611707 J/m mechanical work, 7185.264557 J/m resistance including 9.22e−7 J/m radiation, and −85.652849 J/m fixed-row work (mechanical minus resistance). The imposed actuator supplies the opposite sign. Max work closure error across controls was 1.94e−10 J/m.

| Lowest raw compression | Coordinates m | Accepted s | Pressure Pa | −τnn Pa | Raw Pa |
|---|---|---:|---:|---:|---:|
| Free bulk, bottom |48.03070, .03878|9686.470|−2451.275|1209.191|49998757.916|
| Free station 9 |43.30127, 50|0|−.001383|−.000262|49999999.99835|
| Free surface band, positive steps |47.80169, 121.01619|1755.460|21.219|7.450|50000028.668|
| Mixed bulk, cell 1_5:30032 q56 |35.19503, 39.02372|9685.402|−2505.751|56.859|49997551.108|
| Mixed station 11 |52.92377, 33.33333|9685.402|199.729|−335.610|49999864.119|

The last two rows are the overall minima, stage time 8095.127 s, with station 11 filtered to 50000050.130 Pa. The lowest free projected value after initialization is 50000001.721 Pa at ID 12 (57.73503,25) m on step 1, from +11.613 and −9.893 Pa. The minimum pressure margin is positive before filtering in this short interval. The observer's surface region is the upper 4 m of support. No claim about unsampled points outside the band or later rupture.

## Reproduce

Use the overnight environment and completed 4C build. The final observer includes the three tensor entries added to diagnose the initial offset. The reduced first observer was superseded. Use fresh case names as supplied.

~~~bash
python3 -B "$g/5/crop.py" "$sdk/aspect-release" "$w/bp-ref"
python3 -B "$g/5/observe.py" "$w"
bash "$g/5/run.sh" "$w" serial
bash "$g/5/run.sh" "$w" pairs
mkdir "$w/bp-tables"
python3 -B "$g/5/check.py" "$w" "$w/bp-tables"
python3 -B "$g/5/plot.py"
~~~
