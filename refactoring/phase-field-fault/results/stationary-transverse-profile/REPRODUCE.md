# Reproducing the stationary transverse profile study

The reviewed and actual starting revision was `112a29c4e395bf94886713dd12cf6267852aafd4` on `experiment/nodal-cohesive-friction`. No tracked modifications. The 149 original entries in `git status --short -uall` had SHA-256 `3793375b228ab1323148e0e66dd04f2b5cadc5326b231b5db6b637b420d5ca2d`. Assignment SHA-256 `c5a4f2be69992bb2e96209457086aea091bb6870a181e97e2d8ef4f06f133433`, optional pilot SHA-256 `ba1266a915d8b8bee9120c61bf5e41b18ffdfc488489592ee54e5c8642000c4a`. All new calculations are local reduced tests. No ASPECT build, input, production change or cluster job.

Run in Bash from the repository root. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, gmpy2 2.3.2 with MPFR 4.2.2. Use fresh destinations. The commands are serialized for replay. The measurements used up to four simultaneous workers with one numerical thread each. Wall times include competition from other local work.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONPATH
d=refactoring/phase-field-fault
t=$d/results/stationary-transverse-profile
w=$(mktemp -d /tmp/rf15c-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
~~~

## Optional supplied comparisons

These commands produced the logs used for the full-precision pilot tables. All other checks, including comparisons with the rounded assignment values, run without the external script.

~~~sh
python3 -u "$d/stationary_profile_pilot.py" --control --meshes 32 64 > "$w/control.log"
python3 -u "$d/stationary_profile_pilot.py" --meshes 64 96 --splits 32 128 256 > "$w/pilot-flat.log"
python3 -u "$d/stationary_profile_pilot.py" --smooth --meshes 64 96 --splits 128 256 > "$w/pilot-taper.log"
python3 -u "$d/stationary_profile_pilot.py" --moment --meshes 64 96 --splits 128 --a .009 > "$w/pilot-control.log"
~~~

## Independent calculations

The fitted vertex coordinates are shared with Stage 15B. The block assembly, rotated shear, projected moments and elimination are in this study. Start with the four locked controls. The flat mean is checked against the Stage 15B archive before writing each response. The original sparse mixed system and native equations are checked on a separate four-point panel assembly.

~~~sh
for size in 32 48 64 96; do
  python3 -u "$t/mechanics.py" "$w/matrices" "$size"
done
python3 -u "$t/mechanics.py" "$w/matrices" 64 normal
python3 -u "$t/mechanics.py" "$w/matrices" 64 bulk
for size in 32 48 64 96; do
  python3 -u "$t/transient.py" "$w" base "$size"
done
python3 -u "$t/native.py" "$w"
python3 -u "$t/action.py" "$w"
python3 -u "$t/transient.py" "$w" order 64
python3 -u "$t/transient.py" "$w" peaks 96
python3 -u "$t/transient.py" "$w" wide 64
for size in 64 96; do
  python3 -u "$t/transient.py" "$w" cross "$size"
  python3 -u "$t/mechanics.py" "$w/matrices" "$size" moderate
  python3 -u "$t/transient.py" "$w" moderate "$size"
done
~~~

Each load uses the original tangential scale 0.24 m. For each broader normal scale a common factor fixes the N=64 flat locked mean at 4D. Both meshes use this same factor and every profile sees the same force. The preliminary wide tests at 0.16 and 0.32 m shift the fastest sliding to the ends. Several intervals breach the travel budget. The controlled comparison uses the original scale and 0.10 and 0.12 m, including both 128 and 256 steps per D. Nothing rescales the original forcing.

The additional N=128 refinement was measured one profile per process. The script retains the unrefined Green actions for the reciprocity diagnostic and applies one signed residual correction with unchanged factors. There is no arithmetic symmetrization.

~~~sh
for profile in taper control flat; do
  python3 -u "$t/mechanics.py" "$w/matrices" 128 base "$profile"
done
python3 -u "$t/transient.py" "$w" base 128
python3 -u "$t/transient.py" "$w" peaks 128
python3 -u "$t/replay.py" "$w"
python3 "$t/profiles.py" "$w"
python3 "$t/collect.py" "$w" "$w/data" --companion
python3 "$t/figure.py" "$w/data"
git diff --check 112a29c4e
~~~

Omit `--companion` if the optional script was unavailable. For just the figure, run `python3 refactoring/phase-field-fault/results/stationary-transverse-profile/figure.py`. The default reads committed data. With a directory argument the figure is written beside that data directory.

## Data dictionary

All tables are CSV under the study's data directory. Work and stored energy are J/m out of plane. Site work density is J/m². Lengths for geometry are m, slip is µm, pressure and traction are MPa, age is s and rate is µm/s. S and c use µm/MPa. D is 0.9765625 ms. Tangential and normal quadrature orders count points per column and radial cell respectively. Costs are wall seconds and peak process RSS in MiB. Repeated shared setup times in a single mesh job count once.

* `profiles` gives physical moments, the peak compatible recoverable strain and the initial cohesive energy of the band only. `matrices` gives elastic setup, bounds, spectra, original locked residuals, determinant minima multiplied by N² and costs. `refinement` records the additional reciprocity test. `original` checks the reaction block, weighted inverse and two deliberate errors. `native` records worst step errors, including the area minus line work discrepancy, and total audit cost. `projection` compares cell averages. `tangent` gives the centered perturbation sweep and the incorrect fixed-age tangent.
* `runs` contains all fresh histories. The run ID joins the other tables. `driving` selects J, `feedback` selects S⁻¹. Unequal names mean a hybrid diagnostic. `panel` is tangential order. `rule` selects the baseline, higher radial order, higher bulk order or alternate load scales. `split` is D/Δt. `travel` is the maximum Δt |V|/Dc on active cuts. A one in `exceeds` excludes the clock from accuracy conclusions. `endpoint_s` and `midpoint_s` are along-fault coordinates in metres. `to4D` through `to13D` are incremental phase works. `corrections` counts diagonal corrections over the full history.
* `differences` uses first minus second for work and active extrema. Remaining error columns are absolute maxima. A flag identifies any pair containing an over-budget clock. The three `at25` columns use corresponding quarter-D endpoints, including unloading. `traces` compares left and right at faces. `nonlinear` is the maximum difference between the response to the averaged trace and the average of separately evolved responses. Rate comparisons in this table use peak values. `pilot_elastic` and `pilot_transient` use this study minus the supplied calculations.
* `cartesian` covers archived grid and clock pairs. `weighting` separates sampling and re-equilibration, with equal weights for the 5 mm probes in each region. The central patch is |s|≤0.10 m, tips are 0.325≤|s|≤0.370 m. Left and right denote −25 and +25 mm. `elastic` and `locations` retain the physical readings at N=96. `zones` contains regional passive averages, which never enter total work. `history` samples every D/4.
* `feedback` compares the W-induced inverse norms and changes in 4D driving response. `onset` and `events` concern +25 mm at N=96. The first speed crossing uses 1 µm/s. First differences from the flat history use 0.01 µm for slip and 0.01 s for age as descriptive scales only. Empty entries mean no crossing. Event rates without a midpoint label are reconstructed at the endpoint.

The `fixed_` columns in `runs` use all 167 common positions including the right trace on faces. `locked` compares the central means at equal free-row counts. `faces` records the weakening D/128 checks at 23 aligned sites on each of the three finer meshes. Its two stresses at the time of greatest separation are G times the F-weighted shear strain, computed as fₑ+δₑ/c on each side. The 4D locked readings have no sliding correction. The signed slip and age columns are final values, the rate columns are maxima over all reconstructed endpoints. For the weighting decomposition only, an aligned elastic reading uses the mean of both traces. This distinction matters when friction is active.

## Verification and exceptions

1. **Reference.** All 17 rounded targets pass. Maximum absolute differences from the supplied six elastic controls are 6.12×10⁻¹⁰ MPa. Across 22 transient pairs the maxima are 2.235×10⁻⁸ J/m work, 1.692×10⁻¹⁰ J/m unloading, 1.071×10⁻⁸ µm slip and 5.942×10⁻¹⁰ s age at +25 mm, 3.375×10⁻⁵ µm/s endpoint peak and 4.716×10⁻¹⁰ in travel ratio. There is no material pilot discrepancy. The nonlinear histories reuse the Stage 15B scalar law, Stage 13B load schedule and age update. For independence the native replay solves in signed velocity with 128-bit MPFR precision, using a separate resistance and aging calculation.
2. **Assembly.** At 32 the largest differences against the older Q8 intact assembly and unit load are 2.60×10⁻¹³ and 6.51×10⁻¹⁹ in the µm, MPa calculation. A direct displacement, pressure and reaction solve differs by ≤2.53×10⁻¹¹ MPa from the locked reduction. The largest entry of S S⁻¹−I is 6.88×10⁻¹⁵ or less. Over 172 histories the unscaled section error remains below 2×10⁻¹³ µm. Radial and panel integration use dr and ds separately.
3. **Native ledger.** Each profile has 832 steps at N=32, a=.009 and D/64. At each endpoint solve the original mixed elasticity for the supplied reaction. Independently update local shear and traction from the resulting increment and the last native parent. The largest free ℓ² momentum and continuity norms at midpoint and endpoint are 5.89×10⁻¹⁷ and 7.60×10⁻¹⁷ m, below 10⁻¹³ and 2×10⁻¹². Initial inventory density is within 6.02×10⁻³⁶ microstrain of zero. Maximum normal rate defect is 1.09×10⁻³³ m/s. The native and condensed stored energy differ by ≤9.83×10⁻¹¹ J/m and the incremental energy residual is ≤4.13×10⁻¹⁰ J/m. The line versus area work difference uses ≤3.20×10⁻¹⁰ of the unchanged 10⁻¹¹ max(10⁻¹², |work|) J/m budget. This last test uses high precision to resolve cancellation and gives no guarantee for an ordinary double-precision implementation.
4. **Discriminating tests.** At the first step after 8D the centered tangent error at perturbation 10⁻⁴ µm is ≤1.88×10⁻¹¹ in the full action and ≤1.04×10⁻¹⁰ in the cut action. Freezing age gives ≥9.45×10⁻⁵ in the cut action. With variable B and a flat bulk subtraction the wrong row reaches 5.20 µm for taper and 6.20 µm for control. A flat initial shear gives up to 875 microstrain of local inventory despite a cut integral below 3.3×10⁻¹⁴ µm. At F=0 the intact solve has zero cohesive storage, native increment and normal slip. The inactive inverse is omitted.
5. **Projection.** Stress cell means agree to 5.69×10⁻¹⁴ MPa against direct Q24 normal averaging on the same Q4 cuts. The Q8 control phase mean misses the 10⁻⁶ diagnostic with a 2.901×10⁻⁶ error. Q16 is within 1.22×10⁻¹⁰ of Q24, and Q24 within 1.38×10⁻¹⁴ of Q48. Inverting mean F instead of averaging the pointwise phase gives errors up to 0.01484.
6. **Discrete bound.** The Q4-panel eigenvalue maxima at 32 are 1.141671, 1.297259, 1.206001 µm/MPa for flat, taper and control. The respective discrete upper bounds are 1.153403, 1.3076795, 1.2336084. They differ from whole-width Q96 integration by at most 1.24×10⁻⁷ µm/MPa. At 128 the maxima rise to 1.150465, 1.306996 and 1.231569. The smallest scaled corner determinant on the study grids is 0.14128. A preliminary N=16 geometry outside this series inverted a cell (−0.31460). Its mechanics were excluded.
7. **Additional resolution.** At 128 the unrefined taper Green matrix first missed the internal 10⁻¹⁰ reciprocity diagnostic at a largest defect of 1.01772×10⁻¹⁰ between zero-based rows 251 and 256 (s=0.280370 and 0.292969 m). After solving the signed row defects once the maximum fell to 7.82×10⁻¹⁴. The taper locked drive changed by at most 5.41×10⁻⁹ MPa. The same correction was used on all three 128 grids. An interrupted concurrent attempt ended with status 143. The recorded results come from successful separate solves. No production threshold was adjusted.

## Cost and checks for replay

One process per job, one numerical thread, no MPI. The 96 grid had 82,370 free bulk rows. Building the shared intact response took 35.17 s. The flat, taper and control reductions took 56.29, 48.10 and 37.14 s with peak process RSS 1124 MiB. The respective 1,664-step weakening trajectories took 1.96, 0.87 and 0.62 s with 2195, 4128 and 2075 diagonal corrections. The 128 grid had 146,690 rows, up to 2222 MiB and 120–197 s per reduction plus setup. The three independent 32 native replays took 38.2, 47.8 and 56.2 s. All measured costs are for these local reduced calculations, including concurrent load. There are no rejection retries on a prescribed clock. Clock violations are recorded separately from solver failures.

To check regeneration after the commands above use a fresh subdirectory. Timings and process high-water marks belong to the original trajectory jobs. Regenerating the tables from those jobs preserves those fields. Independent reruns may differ in their costs.

~~~sh
mkdir "$w/recheck"
python3 "$t/collect.py" "$w" "$w/recheck/data" --companion
diff -qr "$w/data" "$w/recheck/data"
python3 "$t/figure.py" "$w/recheck/data"
cmp "$w/profiles.png" "$w/recheck/profiles.png"
~~~
