# When does the resolved band carry friction alone?

**Keep the present cohesive law for the measured granite startup.** In the developed seed, excess shear accounts for less than 0.1% of the measured increase in frictional resistance. The taper still carries substantial spring traction. Peak phase alone cannot identify a permanently frictional segment. The fast-sliding compact band retains measurable spring work even at peak phase 0.98. Assigning mature mechanics to every formed strip would remove a measured part of the response.

![Whole-band excess shear, refinement, granite stations and accepted slip](band-traction.png)

*The upper panels integrate the shear above friction through the compact band in the straight specimen. The right panel varies only the normal mesh spacing. The lower left compares spring resistance with the change in friction from the actual granite prestress, both at the 11.25 µs midpoint. The lower right subtracts the 15 pm of steady sliding from each solver's accepted 15 µs slip. The remaining loading signal is about 4.2 fm. Each point uses an independent fresh matched pair.*

## What was tested

The installed mature Newton and growing midpoint entries both ran. On each straight mesh they had the same pressure, phase, prestress, walls, fault orientation, initial age and accepted velocity parent. The mature trace uses Q1 vertices. The growing route solves for one signed rate per strip and includes the coupled irreversible phase row. All its physical steps kept the prescribed incoming phase within 2e−13, and all the strips were formed with their original orientation. The specimen transfers the mature initialization velocity to the growing run at time zero. The positive-duration stress transports still use their own accepted velocities. The original fixed-phase controls were rerun independently.

For a horizontal fault the native stage shear traction is τxy. Write q = τxy − f in Pa, where f is the signed RSF resistance at that strip's stage age. With H = mφ(1+φ)/(1−φ)², normalized mature slip weight χ = H/I and I = ∫H dn in metres, the test reports three different whole-band observables.

| Reported shear | Integration and physical meaning |
|---|---|
| Compliance-weighted excess | ∫H q dA / ∫H dA. The straight, x-independent profile makes this the traction on a unit virtual mature line slip. |
| Slip-work-weighted excess | ∫r q dA / ∫r dA, using the **actual signed engineering slip rate** r at every native point. Multiplying this number by net slip rate and trace length recovers excess power. The table also reports time-integrated work per accumulated slip and the integral of absolute work for detecting cancellation. |
| Area mean | ∫q dA / ∫dA on positive phase. This gives weakly damaged shoulders their physical area. Local minimum and maximum and the middle strip's work-weighted excess are in the CSV. |

The test observer reconstructs the returned midpoint in the ordinary growing residual. Before projection it averages the transported and recovered endpoint stress tensors, then subtracts the signed root resistance. An independent check uses the recoverable stage shear a = 2A:P to predict q = Ga/H at each positive-phase native point. Integrating the signed increments reproduces each strip's published rate, and the resistance times the increments reproduces its frictional work. Adding 0.05 Pa to one high-phase native traction failed that pointwise identity by 0.05 Pa. On the mature side the observer reads the accepted Q1 projection of the physical section shear. Testing it at each vertex against independently integrated fixed-parent-age friction checks every ordinary Q8 section row. The largest final mass-normalized mature residual over the whole experiment was 3.53e−5 Pa on the 52.5 MPa prestressed specimen.

## Increasing the damage

In the 1 m square the compact AT1 profile is peak × max(0,1−|y−0.5|/0.25)². Its cusp and support edges are mesh faces. The half-width is 2ℓ, G = 100 Pa, viscosity = 20 Pa s and m = 4. Both solvers start from 8 Pa shear, 2 Pa normal compression and the same four prescribed walls. The table uses the final growing midpoint at 10.9375 ms on the 4 × 16 mesh, before the 12.5 ms accepted endpoint.

| Peak phase | Compliance-weighted excess (Pa) | Slip-work-weighted excess (Pa) | Area mean (Pa) | Slip-work-weighted friction (Pa) |
|---:|---:|---:|---:|---:|
| 0.20 | 3.5430 | 3.5873 | 4.0141 | 2.3609 |
| 0.60 | 0.5955 | 0.8053 | 1.3800 | 4.4872 |
| 0.90 | 0.0730 | 0.4050 | 0.9167 | 4.8834 |
| 0.95 | 0.0320 | 0.3789 | 0.8738 | 4.9215 |
| 0.98 | 0.0126 | 0.3658 | 0.8505 | 4.9424 |

At peak 0.98, refining from 16 to 128 cells across the box changes the native integral I from 83.582 to 91.313 m. Independent integration gives 91.316 m. The work-weighted excess reaches **0.36654 Pa**, 7.42% of friction. The material below half the peak phase carries 39.1% of net slip and 84.3% of excess work. The definition of this bin enters only the diagnostic. A spatially uniform 0.95 phase gives just 0.0004115 Pa of excess on the same loading schedule. Keeping the compact band and increasing the distance between the two vertical prescribed walls also matters. On a 4 m long trace at peak 0.98 the whole-length excess is 0.09132 Pa and the central strip gives 0.03041 Pa. Each of these averages still spans the entire normal.

On the short, fast-sliding specimen at peak 0.95 with 64 normal cells, halving Δt twice gives mature slip of 7.4844, 7.8312 and 8.0154 mm and growing slip of 11.9679, 11.9538 and 11.9503 mm at 12.5 ms. The gap survives time refinement. Normal resolution also affects mature slip because the imposed distribution χV gets narrow. The growing transfer solves for the signed local r and can accommodate sliding in the shoulders. The independently integrated I and the convergence of spring work alone do not certify convergence of the mature velocity field. This fast fixed-phase specimen is a partially cohesive band under its applied loading.

## The granite seed

The 738-cell, two-rank granite startup is the previously qualified transport-on run and the 15 µs continuation of the matched 7.5 µs checkpoint. This investigation read both owners' accepted records. An actual tensor-product Bernstein transect at x = 0.609375 m was reconstructed at 15 µs, including the intact tails. The eight supported cells have a 31.25 mm normal size, the peak FE trace on y = 0.375 m is 0.95 and the largest sampled native phase is 0.9340292. The replay writes each captured polynomial into the straight fixture. It checks the accepted FE values of both routes and integrates the archived polynomials independently to obtain I = 1.830342393 m. Native Q6 gives 1.816834262 m on the original normal mesh and 1.829605748 m after one refinement.

At each original granite point, let a₁ be its accepted endpoint engineering cohesive shear. From a₁ = 2aₕ − a₀ and h r = aₕ/B − a₀, eliminate the transported parent to obtain aₕ = (a₁ − h r)/(1 − hG/η). This uses the signed history increment to measure r. The first physical interval also admits an independent stress check because the incoming tensor is uniform. Each positive-phase transect occupies eight complete cells of its own strip. Their projected shear moments preserve the stage area mean. At x = 0.609375 m, direct shear minus friction gives 0.116878459 Pa and the cohesive-strain reconstruction gives 0.116878497 Pa. All three stations pass within 1e−6 Pa on a 52.5 MPa prestress.

| x (m) | Midpoint (µs) | Slip-work excess (Pa) | Compliance-weighted excess (Pa) | Friction increase over prestress (Pa) |
|---:|---:|---:|---:|---:|
| 0.609375 | 3.75 | 0.104765 | 0.055048 | 133.025 |
| 0.609375 | 11.25 | 0.312736 | 0.165161 | 399.077 |
| 0.984375 | 11.25 | 0.386037 | 0.165160 | 398.407 |
| 1.109375 | 11.25 | 384.709 | 384.707 | 14.580 |

On the seed plateau the maximum local spring shear at 11.25 µs is 0.5861 Pa at strip 19 and 1.2643 Pa at strip 31. In the taper at strip 35 every active point carries between 382.4 and 386.1 Pa. Peak 0.95 refers to the plateau. The largest native phase on strip 35 is only 0.05450.

As a longer-window cross-check, the historical pre-transport granite native frame at 1.004775 ms gives an **endpoint** compliance-weighted spring traction of 15.03 Pa at strip 19, where the accumulated slip is 0.001024 Dc. The same endpoint gives 34.38 kPa on strip 35. That archive has no preceding native frame in the same output, so the table reports recoverable endpoint stress rather than assigning it a midpoint slip power. The current two-rank material was sampled through 15 µs. A new post-rupture granite trajectory is outside this evidence.

### Common physical time

Both straight solvers replay the granite transect in a 1 × 0.75 m box using the granite G, viscosity, m, RSF parameters, 70 MPa compression, initial 52,500,004.2031734 Pa shear and 1 mm/s relative wall drive. Eight equal strips and nine trace vertices cover the full length. Phase is independent of x in this replay. The original granite taper and its along-strike stresses are retained only in the separate native measurements above.

| Δt (µs) | Mature slip above 15 pm (fm) | Growing slip above 15 pm (fm) |
|---:|---:|---:|
| 7.5 | 6.12226 | 4.15888 |
| 3.75 | 5.11505 | 4.15892 |
| 1.875 | 4.61145 | 4.15893 |
| 0.9375 | 4.35966 | 4.15591 |
| 0.46875 | 4.23376 | 4.15593 |
| 0.234375 | 4.17081 | 4.15595 |

All entries are accumulated slip at 15 µs. At the finest step the total slips differ by **1.49e−17 m**, or 0.36% of the slip increment above the steady rate. The mature increment continues decreasing by about half its previous change. First-order extrapolation of its last two results gives 4.10786 fm, about 1.2% below the growing result. The experiment supports close early-time agreement, while exact equality of time-continuous slip remains unverified. Time integration, spatial distribution of slip and finite cohesive stiffness all enter this comparison.

The SI work fixture needed explicit attention to momentum cancellation. With an initialization interval of 1 ns, a 1e−10 relative Newton momentum target demanded 5.91e−11 while the residual stalled around 4.19e−9. With a 7.5 µs initialization interval, the first physical step hit a similar floor. On the 32-step trajectory the 0.001 momentum tolerance stalled at physical step 3 with a 3.50e−9 target after accepting 0.9375 µs. These exploratory runs were retained. All main startup pairs use 7.5 µs initialization, independent of physical Δt. For 2–16 steps the SI fixture uses 0.001 relative bulk tolerance and 1e−10 growing tolerance. A repeated 16-step pair and both finer runs use 0.02 bulk and 1e−12 growing. The 16-step mature slip was identical and the growing loading increment changed by 0.00302 fm. Accepted bulk residuals on the three fine runs were at most 1.11e−8 in solver units. The separate mature section test remained at 1e−12 relative. Time-integrated spring work per net slip on the fine sequence was 0.262, 0.258 and 0.252 Pa. Individual last-stage work weights are sensitive to local reversals and ranged from 0.180 to 0.663 Pa. The 48-normal-cell, 16-step comparison and each signed/unsigned work integral are in the measured table.

## Stored energy and scope of the material decision

For a material point on a fixed plane, write k = G/H and ψ = k a²/2. The existing spring gives q = k a and its damage driving force is Y = −a²(∂k/∂φ)/2. Along a material trajectory dψ = q da − Y dφ. Continuing slip also does viscous work because da/dt = r − Ga/η. At complete local damage k and ψ vanish for finite a. The release contributes to the phase driving work. The midpoint scheme records its finite chain-rule remainder alongside the discrete fracture and dissipation terms.

A new unit test calls the production cohesive Maxwell response during development, a pause in damage with further sliding, completion and further sliding. It independently integrates both energy conjugates along each imposed path on a uniform unit segment. During the pause at φ = 0.70 the stored energy rises from 0.000453782 to 0.000910714 J/m. During completion to φ = 1 the spring receives 0.000166377 J/m of work and releases 0.001077091 J/m to damage. The remaining storage is zero. The midpoint remainder is 0.00000340027 J/m on that interval. A further shear increment from 0.11 to 0.16 at φ = 1 has zero spring work and zero storage. This is a prescribed constitutive path. It does not establish that a granite strip develops a fully damaged cross-section.

For a band in normal shear equilibrium, the loading scale from a slip increment δ much faster than η/G is Gδ/I. On the measured plateau the scale at one Dc is about 14.6 kPa, approximately 11% of (b−a)σ. The experiments qualify early sliding at the measured displacements. A large-slip event, unloading and arrest could enter a different regime. Permanent friction-only behavior of a compact band cannot be inferred from its central phase or its formed flag. Retain the separate mature Newton balance and the growing midpoint stress, damage tangent and energy ledger.

## Reproduce

From the repository root, use a fresh work directory and the matching installed SDK and executable. The default script runs sequentially. During qualification we ran independent groups concurrently, each ordinary solve serial with one numerical thread, at most four workers. The paired experiment has 31 fresh solver pairs and 282 matched positive-time clocks. The separate fixed-phase regression passed all 78 reference records. The rebuilt Release test executable passed 3,311 assertions in 78 cases.

```sh
R=refactoring/phase-field-fault/results/band-maturation
B=benchmarks/growing_fault/formed_reduction
P=$PWD/build-formed-mechanics/install
W=$PWD/build-band-replay
bash "$R/replay.sh" "$P" "$W" all
python3 "$B/plot_band.py" "$R/measured.csv" "$R/granite-strips.csv" "$W/from-reference.png"
cmake --build build-6b/release --target aspect -j1
env OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build-6b/release/aspect-release --test
```

The replay normally consumes the retained profile. To repeat its extraction from the archived native fields and verify their identity, use the following commands. The earlier two-rank launch, checkpoint and extraction inputs are documented in the formed-mechanics and continued-granite records. The installed solver used for the new ordinary runs has SHA-256 `e92dab6733622d8ab99d1dded3c198358679d38e5a56816268fd9c37a151ddc4`.

The benchmark observer and unit-test commit is `38fcdf00f`. The actual local qualification directory was `build-band-damage/qual`. The 32-step strict-bulk control can be reproduced after building the observer by running the following command with a fresh destination. Its first failed operation is the Newton line search on step 3. The finer successful variant is the `fine` group in the replay script.

```sh
python3 "$B/damage_sweep.py" "$P/bin/aspect-release" "$W/plugin/libformed_reduction.release.so" "$W/strict-bulk-32" --granite-profile "$R/granite-profile.csv" --steps 32 --ny 24
```

```sh
S=build-formed-mechanics/final/granite-package/example2_granite
H=build-example2-seed/legacy-overlap/output-granite-driven-continuation
sha256sum -c "$R/granite-inputs.sha256"
OPENBLAS_NUM_THREADS=1 python3 "$B/granite_transect.py" "$S/output-granite-startup" "$S/output-resume" "$W/extracted" --historical-endpoint "$H"
for table in granite-profile.csv granite-strips.csv legacy-endpoint.csv; do cmp "$W/extracted/$table" "$R/$table"; done
```

Read the two normal solver entries in `source/simulator/solver/mature_fault_newton.cc` and `source/simulator/solver/midpoint_fault.cc`. The accepted mature section traction is computed in `FaultStokesCoupling::accept_step`. On the growing side `MidpointSystem::assemble_stage` calls `CohesiveMaxwell::response` with the transported parent and current phase, then recovers the endpoint from the converged stage. Only the test observer exports an extra trial evaluation. The finite-width physical sampling, independent checks and figure live with the existing straight specimen in `benchmarks/growing_fault/formed_reduction/`.
