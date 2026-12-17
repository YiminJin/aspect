# Verification record for 16C and 16D

## Scope and provenance

The revised stop condition is a discriminating test of the velocity-weakening acceleration sign over D/64. The ramp endpoint must pass the physical checks, and the hold branches must share it. The first report covers arrival times and the second covers the paired intervention. All generated native checkpoints, SI states, trial records and superseded observations remain local. Only compact tables, figures, code and review notes belong in Git.

~~~text
refactoring/phase-field-fault/results/first-state-distance/README.md
refactoring/phase-field-fault/results/fixed-load-damage-feedback/README.md
refactoring/phase-field-fault/results/first-state-distance/CONTRACT.md
~~~

* YiminJin/aspect, branch `experiment/nodal-cohesive-friction`, start `57cebf044e530797cd07689b41ac74bcab55d2af`. Tracked tree clean. Preserved 163 unrelated untracked entries, initial short status SHA-256 `46925be221a3aedb46a6c01588e87cb11e691f4ea61a3884507d631aec81120f`. The two briefs and optional pilot were among the local material. No production, input default, manuscript, geometry or acceptance changes.
* Same release executable as 16B, SHA-256 `01f83af6f74006876d922edc66616e9867cbfbd7b8245fb54be0014fc3357d90`. The production trees agree with `7996d3d62`. GCC 12.4, deal.II 9.6.2, libquadmath, Open MPI 5.0.6, one rank and one numerical thread per process. At most four concurrent workers. The checkout formatter's `indent_file` was applied to the C++ change. Built the private library separately, SHA-256 `0110c1d68a05cd2af63c3db9598d987bfeffd4f64d5469d43d1261f17adc9ce1`.
* Unit executable passed 3,592 assertions in 89 cases. Each new ASPECT job runs parameter validation before solving. Frozen station, field, native point and step outputs in the compared groups match the unmodified input checks byte for byte. The private call returns with production history still at step zero.

The Simulator's first post-nonlinear-solver signal calls `FiniteSlip::initialize`'s callback, then `run` and `continue_strip` in the test library. The strip owns the two private equilibria, signed local return, Newton rows and obstacle checks. The driver restores the parent, supplies body force and duration, and saves a completed pair. Ordinary ASPECT continues the prescribed frozen calculation. No production class depends on this experiment. The reference constructs independent SI bulk and phase operators, keeps the station reaction unknown, and solves the signed aged inverse. The C++ assembly eliminates that reaction. The reference supplies times only. Read the first two files for the private operator and its caller.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/strip.h
refactoring/phase-field-fault/results/first-finite-slip-damage/finite_slip.cc
refactoring/phase-field-fault/results/first-finite-slip-damage/mixed_path.py
refactoring/phase-field-fault/results/first-state-distance/resolve.py
refactoring/phase-field-fault/results/first-state-distance/native.py
refactoring/phase-field-fault/results/first-state-distance/match.py
refactoring/phase-field-fault/results/fixed-load-damage-feedback/hold.py
~~~

## Inherited state and forcing

Re-evaluated the saved 16B transfer, approach, 3.5D fork, both controls, 3.75D histories, prior brackets, tangent records and retries from the original grid and law. Recomputed all 16B driver and SI summary CSVs in a separate destination and compared each byte for byte. Coverage includes the 404 original main and control stages, both approach resolutions and the N = 32, 64, 128 branches. Rechecked all 72 incoming SI stage records ending at 3.75D with independent face traces. All evolving rows pass. The direct C++ histories resume from the accepted 3.75D endpoint on each path. The old 10 nm trial supplies no physical state.

The full 15F load unit test compared both grid vectors at the actual midpoint and endpoint of the input intervals through the knots 4, 8, 9 and 13. Largest relative difference $2.56\times10^{-15}$, exact zero at 13. Rechecked the 56 signed instantaneous cases, near-zero rates, 24 aged cases and the earlier failed aged scalar solve. Smooth A has no finite sticking interval. Only the strengthening ramp crossed 4D. These checks of inputs do not qualify a continuation through subsequent kinks. No unloading trajectory ran. The actual hold multipliers were identical across both stages of every step. The maximum ramp discrepancy in β was $1.12\times10^{-16}$.

## Failed checks retained and resolved

**Certified inverse.** On the coarse weakening D/32 path at 3.9375D the peak was 18.828696 mm/s and travel .61456059 Dc. The prediction for the step to 3.96875D failed before correction at station 31, $x=.497518116$ m. For $h=15.258789$ µs the certified interval was [0, .0294912] m/s. From .542973629 s the age would fall to .346227559 s at the cap $z=.45$. The cap resistance 58.365359 MPa misses the requested 58.584390 MPa by .219030 MPa. The slope there is positive at 14.88452945 MPa s/m and agrees with a centered finite difference to better than $10^{-8}$ relative. The fixed-phase bound was .693862. This diagnoses an uncertified prediction. There is no evidence here that equilibrium disappeared.

A separate injected candidate below unit damage gave bound 4085.63 and was refused. The running maximum remains an audit quantity. Each candidate tests its own bound. The exception clears the cached factor and iteration flags. The untouched parent retried at D/64 and reproduced both complete states and rates of a clean solve exactly, ending at 1.00136824 Dc. This was a private diagnostic. The accepted ramp instead used small scheduled steps and a shortened endpoint.

**SIPG cancellation in the independent reference.** The assembled binary64 stencil qualified the following moving rows incorrectly. Direct evaluation of both face jumps and exact rational integration of the polynomial stiffness increment disagree with that classification. Units are $10^{-12}$ J/m. The last column evaluates the independently integrated row after a fresh solve.

| Grid and stage | q | Row | Stencil | Face traces | Rational | Limit | Re-solved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine weak, shortened midpoint | 3.8594144452 | 4544 | 1.3640 | 2.1203 | 2.1190 | 2.0833 | .00484 |
| Fine strong, probe midpoint | 3.8507527678 | 4680 | 1.1453 | 2.1491 | 2.1477 | 2.0833 | −.00164 |
| Coarse weak R4, endpoint 127 | 3.93310546875 | 1115 | 3.4038 | 4.2604 | 4.2547 | 4.1667 | .78006 |

Multiplying the two nearly equal traces by the penalty before subtracting loses digits. The reference now forms the jump first in extended precision, keeping the analytical operator, assembled tangent and original row limits. Its predictor can carry a previous admissible growth increment when the preceding solution is the actual previous stage. Every free and bound row is tested again. Rebuilt the affected paths from valid 3.75D parents. The two original coarse R1 paths passed full trace re-evaluation and are retained. All refined references and the holds use the trace residual. The old stencil can also report false failures on the new paths, up to $3.982\times10^{-12}$ J/m on fine C. Both series remain available.

**Tangent and rollback.** In four fresh ASPECT restarts an injected singular fully damaged coefficient failed on the endpoint. Each produced the expected rejection, no rejected checkpoint, and a replay of the last two physical pairs identical byte for byte in exports and native states. Tested both the mechanical and moving phase directions at both stages of the penultimate interval, including the midpoint age derivative and eliminated reaction. At ε = .001 the worst raw mechanical difference is $1.816\times10^{-7}$ against $2\times10^{-7}$. At ε = .0001 raw subtraction fails at $1.586\times10^{-6}$. For phase perturbations the bulk elasticity, pressure and imposed force cancel analytically. Subtracting the two native shear responses before integration yields worst mechanical, phase and station errors of $2.88\times10^{-9}$, $1.38\times10^{-9}$ and $2.76\times10^{-9}$ at that ε. The complete subtraction and compensated results are both archived. No tangent or tolerance was adjusted.

~~~text
refactoring/phase-field-fault/results/first-state-distance/data/failure.csv
refactoring/phase-field-fault/results/first-state-distance/data/roundoff.csv
refactoring/phase-field-fault/results/first-state-distance/data/coarse-roundoff.csv
refactoring/phase-field-fault/results/first-state-distance/data/derivatives.csv
refactoring/phase-field-fault/results/first-state-distance/data/subtraction.csv
~~~

## Independent equation checks

The following maxima are from independent evaluation of exported C++ fields at both stages, covering 800 ramp stages including samples, controls and bracket sides, and 16 hold stages. The additional 24 restart stages include deliberately rejected pairs and repeated solutions. Their counts appear separately in the cost data. The normalized mechanical stopping limits inside the C++ and SI solves are $2\times10^{-17}$ and $2\times10^{-18}$ respectively. The export audit also reconstructs equilibrium from measured stress and continuity. KKT limits are applied to the absolute moving row and the negative part of a lower row.

| Check | Ramp | Hold | Limit |
|---|---:|---:|---:|
| Scaled free momentum | 1.81e−17 | 7.10e−18 | 1e−13 |
| Continuity | 2.25e−20 | 3.90e−21 | 1e−13 |
| Cut compatibility (m) | 2.69e−21 | 1.60e−21 | 1e−15 |
| Moving row, 8 × 32 (J/m) | 2.70e−12 | — | 4.16667e−12 |
| Moving row, 16 × 64 (J/m) | 1.08e−12 | 1.741e−12 | 2.08333e−12 |
| Negative lower reaction, evolving | 0 | 0 | same as moving |
| Mass-scaled projection, evolving | 3.30e−13 | 5.35e−13 | 5e−10 |
| Native variation recurrence | 1.09e−19 | 1.09e−19 | 1e−16 |
| Storage from measured fields (J/m) | 1.57e−10 | 1.11e−10 | 1e−9 |
| Product-rule residual (J/m) | 1.49e−10 | 1.00e−10 | 1e−9 |

All matched stages check both obstacles, zero gap for frozen equality, unchanged intact outer traces, positive age, the signed inverse, exact constant-rate age recurrence, signed slip, travel and native absolute variation. A negative frozen drive is physical, reaching −1.58936 J/m on the coarse ramp and −.10118 J/m on the fine hold. The minimum evolving lower reactions were $1.945\times10^{-7}$ and $5.35\times10^{-8}$ J/m in the native groups. The maximum native midpoint and diagnostic endpoint travel fractions in the hold were .17794 and .18749, below the .25 warning. No cut reached zero integrated compliance or singular phase.

The SI nonlinear solver tested equilibrium and the full admissible obstacle on every evolving solve. The product rule and compatibility were checked for each pair. There were 7,772 recorded SI ramp stages including trials, with a separate field audit on 1,716. This repeat audit covers all coarse R1, fine weak R1 and R2, plus event pairs on the other histories and the disputed coarse endpoint. It is not exhaustive for every refined trajectory. Hold coverage is 384 of 384. Across these repeat checks the maximum evolving trace rows on coarse and fine were 3.100e−12 and 2.070e−12 J/m on the ramp, 1.662e−12 and 5.791e−13 J/m in the hold. The maximum compatibility errors were 2.994e−16 and 1.260e−16 m. The largest SI work-identity residuals were 8.925e−10 and 9.574e−11 J/m. The physical finite-step defects can be larger and are reported separately. The maximum recorded trial bound was .702 on the ramp and .707 in holds, rounded up. Maximum recorded $z$ was .02514 and .09404, respectively. These sufficient checks do not bound the growth of perturbations with evolving damage.

The fine weakening R1 path went from 1,824 to 1,812 moving coefficients. In the eight-step fine coupled hold the count fell from 1,784 to 1,780. Coefficients returned to the obstacle. The audited initial zeros stayed intact. No healing or new flank activation was observed.

## Inter-implementation discrepancies

The earlier 16A absolute comparisons between **different solutions** still fail on parts of the histories, as in 16B. These counts overlap. They are retained separately from the checks of the equations at one solution. The tables of sources give each group's worst stage per quantity and the contributions at that stage.

| Quantity | 16A comparison level | Ramp max | Above / 800 | Hold max | Above / 16 |
|---|---:|---:|---:|---:|---:|
| Pressure (Pa) | 1e−4 | 5.336e−4 | 180 | 5.138e−4 | 16 |
| Reaction (Pa) | 1e−4 | 3.668e−4 | 16 | 9.801e−5 | 0 |
| Phase row (J/m) | 1e−10 Δx/3 | 8.067e−11 | 309 | 2.118e−11 | 16 |
| Age (s) | 1e−14 | 1.089e−11 | 602 | 1.579e−11 | 16 |
| Storage component (J/m) | 1e−9 | 4.880e−9 | 227 | 4.660e−9 | 16 |

* At the weak ramp reaction maximum, 3.828125D, cut 64, the SI displacement mismatch of $2.9931\times10^{-16}$ m divided by compliance accounts for +.00036988 Pa. Include the elastic, phase and slip differences and the residual is $1.33\times10^{-8}$ Pa there. Across both groups the maximum unaccounted reaction is $2.87\times10^{-8}$ Pa.
* The pressure split uses the pinned saddle matrix with native shear, momentum residual and continuity residual as separate sources. At the fine weakening midpoint 3.93994140625D the pressure shift at node (1,0) is −.00053110 Pa, of which −.00053238 Pa comes from continuity. Maximum shear-induced change over the two groups is $7.80\times10^{-6}$ Pa and relative pressure change is below $6.73\times10^{-12}$. No pressure shift was subtracted from the measurements.
* Raw row differences include constrained reactions. For example hold row 5550 at the last coupled endpoint is about +.81058 J/m on both lower bounds. The difference in the surface derivative and the independently reconstructed drive accounts for the offset within the original tolerance. The largest measured-stress versus reported C++ row difference is $5.70\times10^{-13}$ J/m. The largest storage shift is primarily the change of fields. The same-state storage checks above isolate the actual integration error.
* Integrating the two midpoint-rate histories independently from their own incoming ages in extended precision leaves at most $4.89\times10^{-15}$ s unexplained on the ramp and $6.67\times10^{-16}$ s in the hold. Across both experiments the largest relative rate difference is $5.75\times10^{-10}$ and the largest travel offset is $6.68\times10^{-17}$ m. The raw offsets cannot explain the acceleration sign.

~~~text
refactoring/phase-field-fault/results/first-state-distance/data/native.csv
refactoring/phase-field-fault/results/first-state-distance/data/equilibrium.csv
refactoring/phase-field-fault/results/first-state-distance/data/offsets.csv
refactoring/phase-field-fault/results/first-state-distance/data/sources.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/native.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/equilibrium.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/offsets.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/sources.csv
~~~

## Cost and retained coverage

| Completed group | Stages | Direct solves | Corrections or factorizations | Sum of job times (s) |
|---|---:|---:|---:|---:|
| C++ ramps, coarse controls, probes and four restarts | 824 | 960 | 952 Newton corrections | 4790.2 |
| SI ramps, controls and probes | 7772 | 22517 | 1573 factorizations | 4942.0 |
| C++ 16 × 64 weak, four steps per hold branch | 16 | 26 | 23 Newton corrections | 277.1 |
| SI holds, seven pairs | 384 | 1532 | 960 factorizations | 444.6 |

The C++ jobs use the existing direct prescribed-row solve, with repeated solves when a proposal crosses an obstacle. No Krylov iterations are involved. The maximum is three accepted Newton corrections per stage. The SI count is calls for corrections, each with a residual refinement backsolve. Its modified Newton iteration can reuse factors. The weak native fine ramp took 1,662.2 s, 144 solves, 140 corrections, peak 804,272 KiB. The matched four-step reference hold took 112.2 s, peak 441,400 KiB. The eight-step reference took 149.2 s, peak 442,148 KiB. Reported sums are group wall times under concurrent load. They exclude compilation, prehistory, superseded paths, scouting, separate local subdivision tests and offline audits. A stage count includes successful private probes and can exceed twice the accepted step count.

There were four intentional C++ rejections and no spontaneous rejected native steps on the retained schedules. The independent inverse, guard and stencil failures above are separate negative evidence. The already advanced strengthening C++ ramp and restart were allowed to finish. The queued extra fine reference hold was cancelled after the eight-step pair finished. Only its dispatcher stopped. No unfinished pair enters these tables. The stopping decision follows the reduced scope. No additional refinement is needed to establish the two signs at the sampled resolution.

## Checkpoints and reproduction

Use the accepted scratch root below. It includes symbolic links to the existing 16B inputs and some completed groups. Preserve the linked destinations. The second and third entries are the native incoming state and its identical copy at the fork. Their SHA-256 is `81bf2c41ef3a27d53db09df56717b88127c91a5d6856a748f71aee77457be884`. All four incoming native digests appear in the endpoint table.

~~~text
build-16cd-57cebf044/direct
build-16cd-57cebf044/direct/ramp/16-weak/event4-coupled.state
build-16cd-57cebf044/direct/hold/16-weak/event4-coupled.state
build-16cd-57cebf044/direct/hold/16-weak/coupled4.state
build-16cd-57cebf044/direct/hold/16-weak/frozen4.state
build-16cd-57cebf044/direct/r1/16-weak/event4-coupled-e.npz
build-16cd-57cebf044/direct/r1/16-weak/event4-coupled-m.npz
build-16cd-57cebf044/logs
build-16cd-57cebf044/tests/tests.log
build-16cd-57cebf044/verify
build-16b-39a3eb124
build-15f-626901131/replay/build/aspect-release
refactoring/phase-field-fault/results/first-state-distance/data/endpoints.csv
~~~

The following original SI paths are retained for diagnosis. They are **excluded** from the accepted set. The first two sit outside the accepted scratch root. The last contains superseded coarse refinements.

~~~text
build-16cd-57cebf044/r1/16-weak
build-16cd-57cebf044/r1/16-strength
build-16cd-57cebf044/stencil
~~~

A native restart requires the same executable, private library, section, mesh, law and memory layout. The private `.state` stores the accepted physical state in native precision, station counters and preceding midpoint predictor. The `.bin` pair supplies the comparison only. Use the original unrounded clock from the header. SI restarts read complete `.npz` snapshots. Never seed a trajectory from a plotted value, CSV, private probe, earlier frozen branch or other grid. The runner refuses to reuse an existing job directory.

The following **postprocessing only** was repeated in a fresh directory. Both CSV and PNG archives compared byte for byte. It reads the saved audits and native exports without solving.

~~~bash
set -e
c=refactoring/phase-field-fault/results/first-state-distance
h=refactoring/phase-field-fault/results/fixed-load-damage-feedback
r=$PWD/build-16cd-57cebf044
o=$r/direct
out=$(mktemp -d "$r/review-XXXXXXXX")
echo "$out"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=$out/mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 "$c/review_tables.py" "$o" "$out/c"
python3 "$c/figure.py" "$out/c"
python3 "$h/compare.py" "$o" "$out/d"
python3 "$h/figure.py" "$out/d"
diff -qr "$c/data" "$out/c"
diff -qr "$h/data" "$out/d"
echo 'Both archives reproduced.'
~~~

For a **fresh reconstruction**, run at the repository root with the preserved 16B history. The scripts collect the commands run in checkpointed groups, with a new output directory and the same single-thread environment. They also reconstruct the rejected rows. The complete wrappers were syntax checked. Their constituent jobs ran separately during the investigation. A second end-to-end run was deferred. Feed the freshly printed verified directory to the second script. Never point its writer at the archived hold.

~~~bash
set -euo pipefail
c=refactoring/phase-field-fault/results/first-state-distance
h=refactoring/phase-field-fault/results/fixed-load-damage-feedback
log=$(mktemp)
bash "$c/verify.sh" build-16b-39a3eb124 | tee "$log"
fresh=$(sed -n 's/^Verified //p' "$log" | tail -1)
test -n "$fresh"
bash "$h/verify.sh" "$fresh"
~~~

For a **native-only matched replay** from the existing checkpoint the following command sequence uses a fresh destination and links read-only inputs. The original four steps are explicit. It avoids any history integration before the hold.

~~~bash
set -e
c=refactoring/phase-field-fault/results/first-state-distance
o=$PWD/build-16cd-57cebf044/direct
r=$(mktemp -d "$PWD/build-16d-replay-XXXXXXXX")
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
export OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
for name in controls cpp input baseline ramp r1 h1-4; do
    ln -s "$o/$name" "$r/$name"
done
python3 "$c/native.py" "$r" 16 weak hold --parts 4
python3 "$c/match.py" "$r" 16 weak hold
~~~

All observation tables use SI units unless the header specifies a scale. Indices start at zero. The schedule contains the accepted coupled clocks after 3.75D. The original fork controls use those clocks. Other milestone observations and bracket probes are separate. In the events table `accepted` is the separately solved center, `first_k` is the raw maximizing travel index and `peak_k` is the positive speed leader. Only the final center supplies descendants. In the hold tables `refine` selects the incoming history and `parts` divides D/64. Raw solver records remain unrounded locally. The review tables retain full clocks and round most observations to eleven significant digits. Timing and binary digests describe the recorded build and can vary on reconstruction.
