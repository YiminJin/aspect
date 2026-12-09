# Midpoint timing, sharp-profile refinement and damage ordering

Experimental branch `experiment/nodal-cohesive-friction`, base `44275bc0e`, production change `8d00cbed9`. The smooth moving 45° timing check passes on one and two ranks. The original sharp moving tents improve overall through 80×40 but still exceed the physical error budgets. The outgoing damage-ordering defect is fixed, including when the prescribed reservoir gives nonzero net flux. Stage B remains open.

## A clock test with a resolved stress signal

The test retains the four-node material curve, normal projection, signed dashpot, rigid translation at 6 m/s and a 10 ms step. The midpoint and endpoint displacements are 0.03 and 0.06 m. The smooth case uses a different manufactured loading so that time-level errors and spatial errors have different measurable sizes.

In material coordinates (X,Y), set q = 2500 + 1200(X+Y−1.5) Pa. The equilibrated stage tensor has xx = −q, yy = q and xy = 1200(Y−X) Pa, with X,Y in metres. Its divergence vanishes. A wrong half-step changes its resolved shear by 36 Pa. Use bulk viscosity 10²⁸ Pa s, so the midpoint Maxwell weight B rounds to one at this duration. The two signed loads use compact C³ bumps at the original tent centers with the original halfwidth w = 1/16 m. Each one-dimensional factor is max(0,1−z²)⁴, z being the offset divided by w. If the two product bumps are L and R, damage is 4e−6(L+R) and engineering shear rate r is 4e−4(L−0.65R) s⁻¹. Their supports lie inside the inclined band.

Independent Cartesian quadrature, split at the support boundaries and material knots, gives MV = ∫N r dA and f = ηV. The 12- and 16-point rules agree to the reference budget. Initialize the resolved stress with q+Gh r and the engineering cohesive strain with C(q−Nᵀf)/G−hr. Here h=0.005 s, G=1 MPa, C is the local excess compliance and η=30000 Pa s/m. The exact recovered resolved stress is q−Gh r. Inflow supplies the translating affine tensor and zero damage and strain outside the bumps. The material solves for all nodal rates. The observer compares the arriving parent and full-duration recovery at midpoint receivers and the published tensor at endpoint receivers.

| 64×32 clock check | 1 rank | 2 ranks | Acceptance or negative control |
|---|---:|---:|---|
| Incoming resolved stress, max error (Pa) | 0.104626 | 0.104626 | 1 Pa |
| Midpoint stage stress at rigid trial, max error (Pa) | 0.201725 | 0.201725 | 1 Pa |
| Recovered resolved stress, max error (Pa) | 0.446321 | 0.446321 | 1 Pa |
| Published resolved stress, max error (Pa) | 0.205918 | 0.205918 | 1 Pa |
| Wrong departure, incoming / recovered / published (Pa) | 37.509 / 37.571 / 37.568 | same | must distinguish >30 Pa |
| Midpoint / endpoint damage centroid (m) | 0.967259 / 0.997409 | same | 0.9675 / 0.9975, each ±0.001 |
| Knot-cell momentum at rigid trial (Pa m) | −5.013e−5 | −5.013e−5 | 0 ± 0.01 |
| Worst signed nodal rate error (m/s) | 8.27e−8 | 8.27e−8 | each node within 4% and 1e−5 m/s |
| Measured / exact work (J/m) | 1.6270e−9 / 1.6781e−9 | same | within 5% and 1e−5 J/m |

The smooth fixture deliberately has small slip. Its four signed rates and work therefore have relative checks as well. The clock discrimination comes from the moving stress gradient. Stage coordinates and endpoint coordinates of all four nodes agree with the independent translation within 3e−14 m.

**Representation check.** At each clock, integrate the exact translated field on every Cartesian cell against the first three Legendre modes per axis. Split at each profile break. Gauss order eight integrates the resulting polynomial products exactly up to roundoff. Recombine the tensor-product modes to obtain the cell L² projection onto DGQ2. The affine tensor is represented exactly. For each bump axis, evaluate the difference polynomial at the piece endpoints and every real interior derivative root to bound the one-dimensional sup error e. Since the exact factors have height at most one, the two-dimensional product error is bounded by eₓ+eᵧ+eₓeᵧ. Sum the two weighted bounds. On 64×32 the resulting **whole-domain representation bounds** are 0.19812 Pa at the midpoint and 0.19909 Pa at the endpoint. The maximum projection errors sampled at the native receivers are 0.06798 and 0.06911 Pa. The 1 Pa timing target is enforced independently of either estimate. In an exploratory run with tenfold larger smooth bumps and a spatially constant background, the recovered stress missed by 4.446 Pa on that mesh. The timing result applies to the resolved loading specified above.

## Original sharp tents at fixed physical time

The geometry, load amplitude (4 s⁻¹), finite bulk viscosity (10⁸ Pa s), time step, friction law and tolerances are the original pilot’s. Exact work is 0.384578237 J/m. Errors below are maxima over the four material nodes or over all native quadrature points, as applicable.

| Mesh | Max nodal rate error (m/s) | Measured work (J/m) | Work error (J/m) | Recovered stress error (Pa) | Published stress error (Pa) | Published RMS error (Pa) |
|---|---:|---:|---:|---:|---:|---:|
| 16×8 | 0.0247232 | 0.194404 | 0.190175 | 7421.12 | 10405.39 | 404.61 |
| 32×16 | 0.00373139 | 0.348974 | 0.0356045 | 3595.35 | 3273.77 | 103.10 |
| 48×24 | 0.00131030 | 0.371086 | 0.0134918 | 2086.69 | 1624.32 | 62.57 |
| 64×32 | 0.00162353 | 0.368398 | 0.0161803 | 1269.38 | 1145.23 | 40.64 |
| 80×40 | 0.000480607 | 0.379691 | 0.00488703 | 1071.05 | 709.16 | 30.10 |

Across the two dyadic refinements 16→32 and 32→64, observed orders are 2.73 and 1.20 for the rate, 2.42 and 1.14 for work, and 1.67 and 1.52 for published maximum stress. These are measured ratios. Rate and work errors both rise from 48 to 64, while recovered and published stress errors decrease across all five meshes. At 80×40 the rate, work and published stress errors are still approximately 48, 489 and 709 times their budgets.

| Mesh | Exact midpoint projected (Pa) | Actual first transport (Pa) | Exact endpoint projected (Pa) | Actual second transport in isolation (Pa) | Coupled published (Pa) |
|---|---:|---:|---:|---:|---:|
| 16×8 | 4552.68 | 4917.46 | 1389.85 | 7632.58 | 10405.39 |
| 32×16 | 824.17 | 1243.61 | 112.81 | 2838.97 | 3273.77 |
| 48×24 | 1174.56 | 1920.70 | 358.58 | 2177.93 | 1624.32 |
| 64×32 | 57.39 | 1351.30 | 465.39 | 1159.49 | 1145.23 |
| 80×40 | 520.27 | 1157.23 | 503.41 | 1004.77 | 709.16 |

All five columns use maximum absolute error relative to the analytic stress at the matching receivers. The projection columns have **no time integration**. The actual first transport starts from the normal ASPECT initial field. The isolated second transport starts a separate run from the analytically recovered midpoint profile, represented by the normal initializer. Its source representation errors are 5246.05, 2077.90, 1830.38, 586.03 and 699.76 Pa, respectively. Its observer reads the actual DG output before any new constitutive update. The coupled publication column includes incoming transport, mechanics, local recovery, projection and outgoing transport. The CSV also measures actual minus projected at the same points and area-weighted RMS errors. Subtracting two maxima would mix different points.

The tent corners coincide with cell edges initially on 32×16 and 64×32 (source stress error <2e−11 Pa). At the midpoint their offset from the grid changes with cell size. For example, 64×32 represents the exact midpoint stress to 57.39 Pa at the sampled points, yet actually transporting it there misses by 1351.30 Pa. Both representation and evolution matter.

![Sharp-tent error versus mesh refinement](refinement.png)

Each point is one 10 ms physical interval. The right panel compares the coupled endpoint, the isolated outgoing DG leg and the reference endpoint’s cellwise projection, all in Pa.

**Cost and resolution limit.** In mesh order the coupled runs required one full correction each, with 152, 490, 1194, 1400 and 2100 FGMRES iterations. Wall times including observers were 0.34, 1.25, 4.44, 8.98 and 15.0 s. The first four used two MPI ranks and 80×40 used four, one thread per rank. On four ranks 96×48 and 128×64 failed the first prescribed correction at true relative residuals 1.66e−11 and 1.09e−6 (required 8e−13). On two ranks the corresponding residuals were 2.09e−8 and 7.89e−5. A serial direct cross-check at 128×64 also failed its auxiliary continuity correction. These attempted resolutions have no accepted endpoint in the tables.

## Ordered and conservative outgoing damage

In `StripMaterialHistory::transport_history_leg`, let b be the arriving parcel damage and g = φ_recovered−b the nonnegative full-duration production, both at midpoint coordinates. On the outgoing half-step both satisfy Dₜb=Dₜg=0. The existing DG volume operator and shared upwind face terms act on the pair with the accepted physical velocity. The incoming reservoir supplies (φ_in(t),0) at the SSPRK stage time.

After each stage, apply the existing physical enclosure limiter to b. If needed, contract b about its mapped mean to keep its largest Bernstein coefficient at most one. This leaves room cᵢ=1−bᵢ for the production on each coefficient. A feasible reference distribution for g is cᵢ times mean(g)/mean(c). It has the required mean. Contract the proposed g coefficients toward that distribution by the largest common fraction satisfying 0≤gᵢ≤cᵢ. Fully saturated cells admit zero production. Both contractions retain their respective cell means up to floating-point roundoff. The SSPRK stage means therefore evolve by the DG fluxes (and the standard advective divergence term for compressible velocity). The inherited channel is independent of the mechanical increment, so a frozen solve from the same accepted parent obtains the same b. Publication sets φ₁=b+g. The ordering applies to the coefficients and to their Bernstein polynomial. The established subdivided enclosure continues to certify the inherited field’s physical lower bound.

**Coupled counterexample, one and two ranks.** All 8,576 initialized FE records match between the growing and frozen runs. The prepatch rerun gives 480 endpoint coefficients below their frozen counterparts by more than 1e−12. At local 5 of cell `122_0:` the frozen value is 0.005167032068, and the prepatch grown value is 0.002255677612 (deficit 0.002911354456). Simply clipping the negative differences in that run would add 0.000340821 m² of damage inventory. With the fix, the same frozen coefficient is 0.005167032068 and the grown value is **0.008216385353**. The midpoint production range is unchanged. The full-duration production before transport spans [0, 0.02559704], and after transport it spans **[0, 0.02159727]**. The integrated endpoint production is 0.00129700351047 m² on both ranks, with zero coefficient violations.

**Independent open-boundary balance.** A 2×1 m box carries two different advected profiles at u=6 m/s. Interior jumps include a saturated total and an adjacent zero-production band. At the outlet the initial inherited damage is 0.4+0.15x and production is 0.3−0.06x. The inlet prescribes 0.4−0.15ut inherited damage and zero production. Interior jumps cannot reach the outlet stencil during this 5 ms leg. With δ=uh=0.03 m, integrate inlet minus outlet to get Δ∫b = −0.3δ = −0.009 m² and Δ∫g = −δ(0.18+0.03δ) = −0.005427 m². The production operator gives both to within **1e−16 m²** on one and two ranks. Minimum production is zero and maximum total damage is one in both runs. Both inlet and outlet matter to the inherited balance. Production leaves through the outlet.

The 10 kPa frozen-parcel traction and storage/flux checks, growing retry and checkpoint continuation, mature Picard/Newton midpoint checks, mixed ordinary compositions and all **3,525 unit assertions in 86 cases** pass. The change introduces no persistent damage channel. The pair is attempt-local scratch for the outgoing leg; checkpointing continues to store accepted endpoint damage.

## Reproduce

From the worktree root, use the matching Release build (GCC 12.4, deal.II 9.6.2, Trilinos 14.2, Open MPI 5.0.6) and a new output directory. Supply an MPI launcher that supports four ranks. The script builds its plugins against that executable, generates all ordinary inputs and runs the comparisons.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
b="$PWD/build-maxwell-curve/release"
p=refactoring/phase-field-fault/results/ordered-damage-and-spatial-accuracy
cmake --build "$b" -j4
bash "$p/replay.sh" "$b" /opt/openmpi/5.0.6/bin/mpiexec /tmp/fault-ordered-fresh
```

The closest examples are the existing moving nodal friction pilot and the translating frozen band. Select `--mode smooth` for the timing test or `--mode moving` for the original spatial study. Use `--cells` to change spatial resolution at fixed physical time. The original failing report and inputs remain available. The [CSV](accuracy.csv) contains per-node rates, matched-location projection and transport errors, whole-domain representation bounds and wrong-clock controls. The [verification output](verification.txt) records the separate base and candidate ordering checks.
