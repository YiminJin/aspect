# Finite slip on the prescribed translating 45° fault

**Stage B remains open.** The static control passed every physical gate. Under translation both MPI layouts first exceeded the stress budget at the rigid midpoint. They also failed the individual slip-force and recovered-stress checks. The accepted slip speeds, work and endpoint resolved stress passed. The prescribed physical stopping point was reached after the three planned runs.

The preflight and physical candidate are commit `68bfb8920dfd8d5df2712e5bc717479309273b68`. Its references and budgets were committed before ASPECT ran. The release executable SHA-256 was `1d24acf6aa5e2f8812ab226ff902233686eb389f2fd9351fc4dd6b226eda0dfa` and the loaded pilot plugin SHA-256 was `a254f2949dbd86a576da2263c6579674863bdba88fe43136ec7e8362e455db3c`. The post-run checker change prints every failed MPI column at the frozen tolerances using the same saved fields.

## Measured physical results

| Observable | Static, 1 rank | Translating, 1 rank | Translating, 2 ranks |
|---|---:|---:|---:|
| Largest relative nodal speed error (2% limit) | 0.01165% | 0.8510% | 0.8510% |
| Accepted frictional work (J/m) | 0.40223834 | 0.40052561 | 0.40052561 |
| Rigid bubble slip force (Pa m) | −18.517488 | **−17.659730** | **−17.659730** |
| Rigid bubble Maxwell force (Pa m) | +18.517593 | +17.664852 | +17.664852 |
| Assembled total bubble force (Pa m) | +0.000104 | +0.005122 | +0.005122 |
| Arriving stress, max / support RMS (Pa) | <1e−9 / <1e−9 | 184.12 / 35.62 | 184.12 / 35.62 |
| Rigid stage stress, max / support RMS (Pa) | 0.074 / 0.024 | **675.68** / 62.30 | **675.68** / 62.30 |
| Recovered stress, max / support RMS (Pa) | 0.115 / 0.037 | **745.56** / 70.44 | **745.56** / 70.44 |
| Published stress, max / support RMS (Pa) | 0.115 / 0.037 | 499.74 / 68.48 | 499.74 / 68.48 |
| Full corrections / FGMRES iterations / retries | 1 / 2100 / 0 | 1 / 1400 / 0 | 1 / 1400 / 0 |
| True relative linear residual (limit 8e−13) | 4.92e−15 | 2.17e−13 | 7.38e−16 |
| ASPECT wall time with observers (s) | 15.0 | 12.3 | 11.3 |

All four material nodes retained their signs. On one rank the translating speeds were −0.04540267, +0.09275907, −0.03493512 and −0.02188457 m/s. Bulk and nodal step work agreed within 7e−16 J/m, and the moving work differed from the continuum reference by 0.4192%. All free resistance reactions met the 2e−12 Pa m tolerance. The native work used the converged signed shear inventory increments with normal Q1 interpolation of traction and physical area weights. The line work independently used the consistent mass and accepted speeds.

Both translating layouts gave 2500.125, 2500.000 and 2499.875 Pa at the undisturbed rigid receiver (1.498945, 0.800603) m. Comparing the saved incoming field with the endpoint departure gave 10567.55 Pa error. The moving centroid reached 0.95195309 m at midpoint and 0.98207434 m at publication. Ordered node IDs, positions, material segment weights, cell measures, returned history identities and the centered fixed-history tangent passed. The largest moving tangent defect was 1.05e−11 (limit 1e−7).

## First failing receiver and mechanics row

The initial native stress, phase and strain matched the manufactured parent within 3.01e−11 Pa, 9.37e−17 and 3.13e−17. The arriving stress passed on all 73728 receivers. Scanning rigid midpoint receivers in spatial (x,y) order, the first over 600 Pa was cell `472_0:`, q=5 at (0.87605516, 0.34269484) m, with **3171.4865 Pa** against 2500 Pa. The largest error was in cell `496_0:`, q=0 at (0.87605516, 0.37605516) m. Both sites lie on the downstream side of the positive lobe.

At the worst receiver the arriving phase was **0.00177147** against **0.00355979**. The incoming parent stress was 4236.090 Pa against 4280.022 Pa, and the engineering recoverable strain was −0.000837901 against −0.001525962. The rigid trial gave 0.2120512 s⁻¹ against 0.3559795 s⁻¹. In the local equation the diminished slip leaves 3175.675 Pa of resolved stage stress. After converged recovery at this receiver the simulation gave 1465.536 Pa against 719.978 Pa. Endpoint publication then passed the 600 Pa maximum across the whole box.

Using the saved geometry and quadrature, an independent dense four-node solve with **all exact midpoint histories** gives a worst rigid stress error of **0.05479 Pa**. Substituting the three measured incoming histories reproduces the physical maximum to 3e−10 Pa. Substituting measured strain alone gives 3033.65 Pa at the worst physical receiver, measured phase alone gives 2612.26 Pa, and measured stress alone gives 2465.87 Pa. These substitutions are independent offline sensitivity tests. Production reconstructs strain with the receiving mobile fraction F=C/(1+C), so phase and strain errors are coupled. At this receiver F fell from the exact 0.223508 to 0.124706. Of the +0.000688061 strain error, +0.000674554 comes from changing F at exact a/F and +0.000013507 from the remaining change in a/F. This localizes the dominant strain error there to the incoming damage profile. Intermediate SSPRK stages and limiter activations were not exported.

The independent bubble integral in moving cell `457_0:`, physical momentum row 3856, is −17.036185 Pa m for slip and +17.036185 Pa m for Maxwell. The measured slip term misses by **−0.623544 Pa m** (3.66%, allowed 0.340724 Pa m). The measured Maxwell term misses by +0.628667 Pa m, leaving the small total in the table. Exact histories on the same native rule recover −17.036250 Pa m for slip. This distinguishes incoming transport error from integration of the rigid momentum row. The saved receivers suffice to identify the earliest failing clock.

![Native stress error at four material times](stress-errors.png)

Signed stress errors in Pa on the one-rank translating case, displayed in material coordinates. Rectangles mark the exact bump supports and the dotted line marks the material fault. All four panels use the same scale with saturation at the 600 Pa gate. Whole-domain maxima and RMS on the supports, each lobe and the tails are recorded in the per-run stress CSVs. On the positive/negative lobes the moving stage maxima are 675.68/459.12 Pa, rising to 745.56/516.65 Pa at recovery. The largest moving shear-rate errors on successive arclength intervals [0,0.2], [0.2,0.5] and [0.5,0.8] m were 0.05316, 0.15320 and 0.10368 s⁻¹. The corresponding returned engineering strain errors were 0.000236, 0.000844 and 0.000105. The profiles CSVs include weighted RMS and published strain errors.

**MPI comparison.** The arriving histories agreed exactly by cell and quadrature index, and accepted speeds differed by at most 1.74e−17 m/s by material ID. The physical failures reproduced on both ranks. Separately, four published zz stress samples and 28 published xy stress samples exceeded the existing componentwise MPI comparison tolerance (absolute 1e−8 Pa plus relative 3e−11). The largest differences were 1.16e−8 Pa at cell `1_0:`, q=12 and 2.58e−8 Pa in that cell at q=23. The accepted rigid-trial inputs already agree at the earlier physical failure. The two Krylov runs reached different true linear residuals within the same tolerance. The componentwise differences are recorded separately from the physical gate errors.

The ordinary Simulator calls the material’s `StripMaterialHistory::transport_history_leg` on the accepted parent, then solves the midpoint equations through `FaultStageSystem::assemble_stage`. The material transports phase, Cartesian stress and recoverable strain histories. The stage solver uses `NodalCohesiveTransfer` for the line/area moments and `CohesiveMaxwell::response` for the local update. The fixture records the rigid physical row, the converged recovery at midpoint coordinates, and accepted endpoint fields. The next review is the accuracy of incoming damage and its coupled strain reconstruction near the downstream support edge.

## Preflight agreement and frozen design

Reviewed base `e27d3ed3e574e67e339e3ca3c8152262273e5f86` on `experiment/nodal-cohesive-friction`. The production executable, distributed Krylov tolerances and six-point rule come from this base. The benchmark adds the `finite-slip` load to the existing nodal pilot. Its static control uses zero rock, boundary and curve speed. The translating control uses 6 m/s for all three. Each has 64 × 32 cells, one 10 ms step, four free material vertices, frozen cohesive damage, G = 1 MPa, bulk viscosity 100 MPa s, dashpot impedance 30000 Pa s/m, and one thread per rank.

In material coordinates, the initial damage and engineering slip rate are 0.04(L+R) and 4(L−0.65R) s⁻¹. L and R are unit-peak tensor-product quadratic B-splines at (0.78125, 0.359375) and (1.0625, 0.640625) m, spaced internally at 1/16 and 1/32 m along x and y. The signed moment is the area integral of the Q1 material shape function times the local rate. The consistent arclength mass times the four reference speeds equals these moments. Quadrature splits both axes at the spline breaks and splits the Cartesian integration at the projections of all element knots. Orders 8 and 12 agree to 5.21e−18 m²/s in the moments and 2.23e−16 J/m in work. The independent coordinates, support ranges, line mass, signed rates and force-row integrals are in [preflight.json](preflight.json).

With h = 0.005 s and B = 1/(1+hG/η), the reference parent is p₀ = 2500/B + Gh r and a₀ = C(φ)(2500−Nᵀf)/(GB)−hr, where f = η_d V. Only the initialization uses the reference tractions. The ordinary solver determines its local rate and free nodal velocities. The resolved rigid stage is 2500 Pa, and the full-duration recoveries at midpoint receivers are p₁ = 5000−p₀ and a₁ = (2B−1)a₀+2Bh r. Material x is x−0.03 m at midpoint and x−0.06 m at endpoint in translation. The intact reservoir prescribes 2500.125 Pa resolved stress, zero damage and zero strain throughout, including the outgoing leg. Whole-domain errors include that trace and numerical tails.

For the Q2 representation bound, cellwise L² moments use split Gauss integration and extrema of the polynomial error on each piece. The y factors are represented to rounding error, and the two projected supports are disjoint. At shifts 0, 0.03 and 0.06 m the whole-domain bounds are 3.8e−10, 14.156 and 49.836 Pa. Deliberately using 0.06 m in place of 0.03 m in the analytic parent changes the native samples by up to 10544.27 Pa.

## Gates fixed before the first simulation

- Each signed nodal rate and step work must agree within 2%. Reference work is 0.402211779108324 J/m. Weak nodal resistance reactions, bulk versus nodal work, and the accepted slip increments use the existing pilot tolerances.
- At the rigid trial the physical Q2 x-bubble total and slip-term error must each be within 2% of the reference slip magnitude. The static slip term is −18.51759264 Pa m, and the translating term is −17.03618523 Pa m. In each case the Maxwell term has equal positive magnitude.
- For each arriving, rigid stage, recovered and published stress field, gate the maximum over all native receivers at 600 Pa and the physical-area-weighted RMS over the union of exact supports at 200 Pa. Save each lobe and the exterior as separate diagnostics.
- At the native receiver nearest (1.5,0.8) m, require the rigid arriving/stage/recovered values to agree with 2500.125/2500.000/2499.875 Pa within 0.01 Pa each. The moving incoming field compared offline with the endpoint departure must miss by more than 7000 Pa.
- Check ordered vertex IDs, node coordinates, segment membership and interpolation weights, mapped integration weights, constitutive identities on the actual incoming histories, and the fixed-history tangent. Frozen-damage centroid tolerance is 0.001 m, with initial x = 0.921875 m. Save shear-rate and engineering-strain errors for each material segment. Compare MPI outputs keyed by physical cell and quadrature index, or by material vertex.

## Reproduction

From the repository root, with the reviewed Release build and its MPI environment, use a fresh output directory.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
bash refactoring/phase-field-fault/results/finite-slip-45/replay.sh \
  build-maxwell-curve/release /opt/openmpi/5.0.6/bin/mpiexec /tmp/aspect-finite-slip-45-replay
```

The replay exits nonzero for the recorded failures and writes each run’s CSVs. Recreate the figure and independent receiver substitutions from those saved fields:

```sh
out=/tmp/aspect-finite-slip-45-replay
r=refactoring/phase-field-fault/results/finite-slip-45
OPENBLAS_NUM_THREADS=1 python3 -B "$r/diagnose.py" "$out/moving-1" "$out/rigid-history-replay.csv"
OPENBLAS_NUM_THREADS=1 python3 -B "$r/plot.py" "$out/moving-1" 6 "$out/stress-errors.png"
```
