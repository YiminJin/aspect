# Stage 13A · Inclined cohesive cuts

**Use fitted Q8 along the band, Q4 on each normal segment and one material station per mechanical cut for the small centered 30° N=16 pilot.** At 128 subdivisions per load interval, 352 cuts and 5,184 native points gave relative errors of 3.84×10⁻⁶ in the actual band correction and 1.85×10⁻⁸ in its directional derivative for 82.9 CPU s. Fitted Q4 took 42.2 s and gave 3.30×10⁻⁴ in the correction. Doubling the tangential order bought an 86-fold reduction for this front. Retain Q4 × Q4 as the polynomial check and lower-cost comparison. These are operator errors on a prescribed trial. The equilibrium error and Newton cost are open.

**Strongest counterexample.** Shift a horizontal band by (0.37, −0.259) cells at N=64. The original 192 uniform cuts miss the assembled polynomial load by **311%** while reproducing affine work 0.0875 J/m. At the most affected y row (0.8671875, 0.5078125) m the reference is −3.3131×10⁻⁵ N/m and the signed error is +0.01404 N/m. Matching the fitted count with 196 uniform cuts still misses by 173%. Moving those cuts to the fitted panels gives 2.16×10⁻¹⁴ at the same 7,056 points. The offset moves tangential derivative jumps inside the panels. Smooth fields can mask the opposing row errors.

![Inclined force errors, cost, reconstructed slip and age](data/review.png)

*All panels use N=16. A compares the polynomial load with clipped cells. B compares the nonlinear correction with a raised-order passive return at the same 1,536 imposed steps. Triangles keep 176 mechanical cuts. C isolates the bulk projection error on the front. D shows linear reconstruction of station ages minus independent passive ages on that same Q2 field. C and D show the active part of the band at 20 ms. Reconstruction is diagnostic only.*

## What ran

The test freezes the curve and phase, with elastic B=1, local L, signed A, endpoint M and the Stage 12D age update. No production edits, coupled solve, changed acceptance test, external loading on the square, transport or R0 changes. The square and the original 1 × 0.5 m rectangle have different walls. All figures compare each layout with its own reference.

Read `CONTRACT.md` for the equations, then `rays.h`, `element.h` and `return.h`. The private executable calls `Mesh::samples` → `BandOperator::gather_parent/evaluate` → `publish` from `history.h`. The last call advances only an imposed history after all evaluations of its parent. Only rank zero writes. The ordinary Simulator's cohesive system caches native shapes and assembles bulk response after transport. Its material history builds Cartesian rules and expects an ordered square block for native interpolation. A variable number of segments per normal violates that contract. The private cache stores a stable ray, segment and Gauss index in increasing physical order, with a separate cell lookup. It never interpolates irregular samples through the Cartesian API.

C++ uses the actual deal.II continuous Q2 pair and Q1 pressure, hierarchical then component block ordering, mapped shape gradients, homogeneous velocity walls, one pressure pin, and ASPECT's viscous work and pressure-divergence pair. A reference weight ds dr / |cell| gives physical JxW on these affine cells. The normal moment uses JxW/ds. All cells are translations, so one complete-cell matrix integrated with Q3 suffices. Use both pressure couplings on z=h u and π=p/G. Only cumulative elastic displacement enters parent strain. The constant initial stress cancels on free rows. The complete scaled momentum contribution is

    ∫Ω [2 E(uₙ+z):E(v) + τ₀ γ(v)/G − π div v] dA
      − ∫band [(aₙ−a₀) + h q] γ(v) dA .

Here uₙ is accumulated displacement, E the 3D deviator in plane strain, γ(v)=t·∇v n+n·∇v t. The second integral includes accepted shear once and the current negative hq correction once. The full continuity term is −∫p_test div z dA. The pressure datum maps to the first Cartesian node. Residual and derivative comparisons include every free velocity and pressure row. The patch also compares the unconstrained rows locally before assembly.

### Geometry and the polynomial check

Use the assignment's 0.75 × 0.125 m strip, midpoint (0.5,0.5) m or its specified shift, with t=(cos α,sin α), n=(−sin α,cos α) and x=x₀+s t+r n. The independent Python reference clips each Cartesian square by four half-planes, fans its polygon into triangles and applies a Duffy map. Raising 5 × 5 to 7 × 7 changed local arrays by at most 1.05×10⁻¹⁴ relatively. A second construction projects interior grid vertices and intersects the two long edges with grid lines directly. C++ walks grid edges, sorts projected events and splits each normal at the faces it crosses. All rules use positive physical weights.

For f=1+0.5ξ−0.2ξ² Pa, ξ=s/(0.375 m), test ∫f γ(ψᵢ)dA. Also test ∫F γ(z)γ(ψᵢ)dA with nodal samples of (sin(5x+2y)+xy, cos(8y−3x)−x²) in the unit-square coordinates. On an affine Q2 cell a rotated gradient has total degree ≤3. Integrating the product of two gradients in r between affine limits gives degree ≤7 in s **within an event panel**. Q4 in each direction is exact there. Uniform panels spanning events lose that guarantee.

Centered 30°, N=16, C++ versus clipped cells

| Panel rule | Cuts | Points | Relative load | Relative local load | Largest row error (N/m) |
|---|---:|---:|---:|---:|---:|
| Uniform | 48 | 720 | 0.0982 | 0.0793 | 0.00402 |
| Uniform | 96 | 1,440 | 0.0170 | 0.0267 | 0.000741 |
| Uniform, matched | 176 | 2,640 | 0.00461 | 0.00442 | 0.000339 |
| Uniform | 192 | 2,832 | 0.00438 | 0.00623 | 0.000212 |
| Uniform | 384 | 5,712 | 0.00100 | 0.00132 | 0.0000617 |
| Fitted, 44 panels | 176 | 2,592 | 5.64×10⁻¹⁵ | 2.75×10⁻¹⁵ | 3.31×10⁻¹⁶ |

At 48 cuts, local cell 157 row 12 misses by 0.00721 N/m. The largest assembled error is −0.004018 N/m at (0.53125,0.5625) m in y. Smooth virtual work differs by 4.49×10⁻¹⁷ J/m, alternating nodal work by 6.23×10⁻⁴ J/m. Reducing fitted tangential order to Q2 or Q3 gives relative bilinear errors 0.0178 and 1.13×10⁻⁵.

Across 30 square layouts and the rectangle, fitted Q4 reproduced both forms within 9.21×10⁻¹⁵ locally and 3.70×10⁻¹⁴ after assembly. Area is 0.09375 m², first moments are area times center (maximum fitted error 8.63×10⁻¹⁵ m³). These moments use the independent ray geometry. C++ checks mapped coordinates, ray length, point ownership and work. Rigid translation and rotation give zero to roundoff. The affine field (x·n)t gives 0.09375(1−0.2/3)=0.0875 J/m for **every** Q4 rule. The supplied pilot agrees on all 72 counts and within 4.82×10⁻¹⁰ on printed relative errors. Independent Python first gave 0.0982033, 0.00460604 and 4.79×10⁻¹⁵.

A central one-cut control lies on a vertical face at 0° (positive-x cell by floor), or traverses the central vertex at 30° and 45°. Coincident crossings within 10⁻¹⁴ m are merged. The 45.00001° perturbation retains segments down to 1.84×10⁻¹⁰ m, with no duplication or loss. Each native sample had exactly one owner, and maximum fitted ray length error was 1.12×10⁻¹⁶ m. The count can change abruptly as tied projections split.

| Centered Q4 | Cuts | Native points | Patch setup CPU s | Physical front correction error, 12 steps |
|---|---:|---:|---:|---:|
| N=16, 30° | 176 | 2,592 | 0.00075 | 4.18×10⁻⁴ |
| N=32, 30° | 536 | 13,984 | 0.00383 | 1.71×10⁻⁶ |
| N=64, 30° | 1,856 | 88,320 | 0.0290 | 1.84×10⁻⁸ |
| N=64, 0° | 192 | 6,144 | 0.00270 | untested |
| N=64, 45° | 544 | 26,112 | 0.00762 | untested |
| N=64, 45.00001° | 2,024 | 97,760 | 0.0290 | untested |

At fixed width there can be O(N²) event panels and O(N³) native points. At 30° N=64 the original uniform density gives 17.2% polynomial load error. Fitted Q4 already takes 14.4 times the aligned point count and 5.00 CPU s for 12 physical increments. Q8 along the same panels would require 3,712 cuts and 176,640 points by construction. The small pilot avoids committing a growing-fault solver to that cost.

## Nonlinear response on a fixed field

Use G=80/3 GPa, H=2G(60 kPa)·0.25·1.25/[(85 MPa)²·0.75²] in the inherited SI calibration, F=H/(1+H), τ₀=95 MPa and a₀=Hτ₀/G. The 60 kPa AT1 density scale follows from 5,000 J/m² and 0.03125 m with the phase held at 0.25 inside the band. Compression is 70 MPa. Initially d=0 and θ=1+0.4 sin(10π(s+0.375)/0.75) s. With x=h|v|/D_c and D_c=1 μm,

    A_h = θ exp(−x) + h (1−exp(−x))/x
    R(v,T) = 959000 asinh[(v/2e−6) exp((0.75+0.01 ln T)/0.0137)] + 4203173.4 v

in Pa with v in m/s and T in s, using the continuous limit at zero. For g=∫F γ(z)dr and c=∫F/G dr, solve hW+cR(W,A_h)=dℓ+gℓ at each station, map T=P A_h and solve hV+cR(V,T)=d+g at every cut. P interpolates linearly with constant end continuation. Each set integrates its own Q2 field on each normal. No horizontal polynomial reconstruction or extrapolated traction is used. Evaluate the native correction hq=F[(τ−f)/G+a+γ(z)]−a with f=R(V,T). Advance dℓ by 2(gℓ−hW), θ by A₂ₕ, and native τ,a by the midpoint rule in the contract. Endpoint reaction is d_end/c. Signed line work is 2h∑ds fV. Only the mechanical cuts contribute.

The imposed cumulative displacement is the Q2 interpolant of λ r p(s) t with the wall values set to zero. Use p=1, 0.82+0.16 cos(12s)+0.09 sin(9s), or (0.55+0.45 tanh((s−0.001)/0.025))(0.96+0.06 cos(12s)) in SI coordinates. The centered front is 1 mm from a grid vertex. Each 5 ms interval linearly joins the following dimensionless amplitudes in units of 10⁻³.

    0   1.45   1.99   2.12   2.22   2.26   2.21   1.10   −0.20   −1.70   −2.12   −2.21   −2.16

At each subdivision z is half the displacement increment and π is half the amplitude increment times 0.04(x+2y) at free pressure nodes. This pressure exercises the mixed rows. It does not drive friction.

### How errors were separated

Python independently evaluates explicit tensor polynomials, sparse Cartesian gradients, the complete elastic and pressure matrices, and monotone log-speed bisection from the earlier nonuniform test. With constant F an independent elimination gives a−a₀=F[λγ(shape)−(d/c)/G] at an endpoint. Thus the scaled correction at a midpoint is the positive column ∫(F/G) f γ(v) minus λ_mid ∫F γ(shape)γ(v). The native travel follows by summing absolute endpoint increments of a. Expanding the two squares in the shear storage gives

    E = E₀ + τ₀ λ ∫γ(shape) dA + (1−F)G λ²/2 ∫γ(shape)² dA
        + c/2 ∫(d/c)² ds .

The C++ path instead evaluates native q, updates stress and shear, and sums their energy directly. At each of 12 block ends compare the last midpoint rows and the corresponding endpoint states. Use the Euclidean norm over all 12 snapshots and all rows, divided by the respective refined norm. Report the band separately so the intact action cannot hide errors. Cumulative work and endpoint storage use the same norm over time. For off-grid layouts,

    measured − refined = (measured − passive at those cuts)
                         + (passive at those cuts − refined).

The first term measures age interpolation including its subsequent effect on d, the second quadrature. Both use the same denominator. Their norms need not add. Each passive return starts from its own d and θ and never feeds the physical solve. The reference uses fitted Q24 in s, checked against Q16, with Q4 per normal segment. For the N=16 one-step-per-block survey, both orders additionally split panels to ≤3 mm. This matters. On the centered horizontal front unsplit Q16 and Q24 differed by 0.00393 relatively in the correction. After splitting they differ by 6.32×10⁻¹⁴. The largest such difference in the coarse survey is 1.30×10⁻¹³. At 128 subdivisions on the centered 30° front the unsplit Q16–Q24 difference is 2.21×10⁻⁹. The order change estimates sensitivity without bounding the true error.

### Selecting the pilot rule

Centered N=16, 30° front, 60 ms, 128 subdivisions per block. Each cut supplies one mechanical force, statically evaluated here. A separate station adds a scalar material solve and normal samples, with no extra mechanical row. Qn means n tangential points per fitted panel throughout this table.

| Rule | Cuts | Ages | Native + separate points | Correction error | Tangent error | Work error | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q2 | 88 | 88 | 1,296 + 0 | 0.0209 | 0.0283 | 0.00157 | 21.1 |
| Q3 | 132 | 132 | 1,944 + 0 | 0.00119 | 0.000484 | 0.000131 | 31.3 |
| Q4 | 176 | 176 | 2,592 + 0 | 0.000330 | 5.43×10⁻⁶ | 8.22×10⁻⁵ | 42.2 |
| Q4, ≤1 cm panels | 392 | 392 | 5,824 + 0 | 2.26×10⁻⁵ | 1.08×10⁻⁷ | 6.02×10⁻⁶ | 93.8 |
| **Q8** | **352** | **352** | **5,184 + 0** | **3.84×10⁻⁶** | **1.85×10⁻⁸** | **1.02×10⁻⁶** | **82.9** |
| Q4, separate | 176 | 128 | 2,592 + 1,904 | 0.0144 | 6.57×10⁻⁶ | 0.00715 | 36.4 |
| Q4, separate | 176 | 256 | 2,592 + 3,824 | 0.00466 | 8.26×10⁻⁶ | 0.00259 | 52.0 |
| Q4, separate | 176 | 512 | 2,592 + 7,648 | 0.00182 | 5.46×10⁻⁶ | 0.000697 | 79.6 |

For Q8 the positive force column error is 2.69×10⁻⁷ and the largest scaled correction error +2.15×10⁻¹¹ m on y at (0.53125,0.46875) m in block 11. The relative storage discrepancy is 1.22×10⁻⁹. At the saved midpoints the largest sampled |V| and |f| are 4.092 mm/s and 57.78 MPa. Minimum saved endpoint age is 0.3731 ms. At 60 ms maximum absolute net slip is 5.057 μm, maximum section travel 15.35 μm, maximum normal integral of native absolute travel 17.03 μm. Integrating absolute local increments before section cancellation changes the quantity. Work is 62.558 J/m and remaining shear energy 12,306.17 J/m.

CPU sums rank process clocks for the physical evaluation including station setup, publication, checks and text exports. The table excludes the initial mesh and mechanical cache (<0.005 s each here). No finite differences in this table. Wall times depend on overlapping batches. High-water RSS per process was 165–203 MiB across these batches, up to 207 MiB in the full physical survey and about 226 MiB in the patch survey. Batch RSS includes earlier cases. Topology, DoF maps and reduced section arrays are replicated in this private MPI test. Native histories and cell assembly have disjoint owners. These measurements cannot predict distributed matrix or Newton costs.

### Rotation, position and nonlinear resolution

Relative correction errors for the N=16 front on the deliberately coarse 12-step path. Each entry uses the same field and same time sampling as its reference. The ≤1 cm rule splits each long panel into equal parts while preserving every event.

| Angle | Q4 centered | Q4 shifted | Q8 centered | Q8 shifted | ≤1 cm Q4 centered | ≤1 cm Q4 shifted |
|---|---:|---:|---:|---:|---:|---:|
| 0° | 0.0992 | 0.0381 | 0.0204 | 0.00396 | 0.000209 | 0.000667 |
| 30° | 0.000418 | 0.00352 | 0.00000454 | 0.000240 | 0.0000263 | 0.000167 |
| 45° | 0.00505 | 0.000910 | 0.000329 | 0.00000543 | 0.000142 | 0.0000967 |
| 60° | 0.000418 | 0.00360 | 0.00000454 | 0.0000827 | 0.0000263 | 0.0000534 |

Even centered horizontal Q4 can miss where slip switches rapidly within a long panel. At 30° the smooth field gave 0.00207, 4.45×10⁻⁵ and 6.82×10⁻⁷ for Q4, Q8 and Q12. The front with 48, 96, 176, 192 and 384 uniform cuts gave 0.144, 0.0165, 0.00635, 0.00520 and 0.000630. Event fitting resolves the FE polynomial pieces. Nonlinear response requires its own refinement test before changing angle, offset or path. The 1 cm cap is an experimental comparison only.

## Which histories are independent?

On a stationary grid each mechanical ray needs its native stress and recoverable shear at every band sample. These determine d=∫[F(τ/G+a)−a]dr. With collocation, add one age per cut. The same parent, g and c enter both scalar balances, so P=I and W=V on the same return branch. Substituting T′=A_v W′ into the mechanical derivative gives V′=W′. The C++ test deliberately solves both scalar equations and reconstructs the station inventory independently for the check. It uses the native d at collocation. Maximum rate difference was 1.08×10⁻³³ m/s, force derivative difference 7.64×10⁻²⁴ Pa per unit perturbation and history difference 6.85×10⁻³⁷ m. Diagnostic signed slip and absolute travel counters do not enter the residual.

Separate stations each need **both** age and d. Eight equal material edges have 2, 4 or 8 Q8 panels apiece, independent of mechanical events. A station has no mechanical force row or work weight. At N=16, 30°, 128 subdivisions, keep the same 176 mechanical rays. The pure integration contribution is 3.30×10⁻⁴ in every row of this table. The peak slip discrepancy follows from changing d at a fixed cumulative projected strain.

| Separate stations | Relative correction from age alone | Total | Max stage age difference (s) | Max force difference (MPa) | Max mechanical slip difference (μm) |
|---|---:|---:|---:|---:|---:|
| 128 | 0.01418 | 0.01438 | 0.0900 | 0.822 | 0.763 |
| 256 | 0.00447 | 0.00466 | 0.0937 | 1.176 | 1.089 |
| 512 | 0.00155 | 0.00182 | 0.0128 | 0.169 | 0.157 |

The integrated errors decrease, yet the peak increases at 256. The actual grid locations matter near the transition. On 222 additional common probes (37 panels of Q6) a diagnostic linear reconstruction of endpoint age misses the independent passive age by up to 93.8, 64.1 and 12.4 ms respectively. The collocated Q4 and Q8 maxima are 14.8 and 4.64 ms. Age errors at the actual collocated cuts vanish by construction apart from arithmetic. This distinguishes a readout between samples from a residual defect. No claim about moving labels, remeshing or AMR follows.

### Field refinement and time resolution

The Python probe check holds s, t and the continuous prescribed displacement fixed. Replacing the interpolated shape by the analytic normal projection g=0.125 F p(s) m isolates bulk field representation. At 128 subdivisions, maximum discrepancies over all saved times are

| Field | N | Relative projection norm | Force (MPa) | Slip (μm) | Age (ms) |
|---|---:|---:|---:|---:|---:|
| Front | 16 | 0.0125 | 2.40 | 1.08 | 199 |
| Front | 32 | 0.000942 | 0.268 | 0.359 | 53.5 |
| Front | 64 | 0.000191 | 0.0463 | 0.0590 | 7.15 |
| Smooth | 16 | 0.000332 | 0.0998 | 0.116 | 11.6 |
| Smooth | 32 | 0.0000487 | 0.0130 | 0.0153 | 2.74 |
| Smooth | 64 | 0.00000378 | 0.00100 | 0.00116 | 0.167 |

The affine projection is exact to 2.09×10⁻¹⁷ m on all three meshes. Even then the initial age varies along s. The N=16 centered 30° affine C++ trial has 1.1×10⁻⁶ relative nonlinear correction error with fitted Q4. Geometry exactness alone cannot resolve RSF.

Subdivide the same piecewise linear path. Compare at common endpoints against 256 subdivisions per 5 ms block. For Q4 collocated the largest mechanical slip differences at 1, 4, 8, 32 and 128 subdivisions are 4.90, 0.645, 0.115, 0.00683 and 0.000325 μm. At 128 the endpoint reaction changes by 351 Pa, age by 13.1 μs and work by 0.000385 J/m. These are remaining differences with a finer discretization. No comparison of unequal midpoint times enters those endpoint numbers. On the Q4 path at 128 subdivisions the last stage of block 4 reaches +0.575 mm/s and block 10 reaches −4.03 mm/s. The collocated relative correction errors at 128 and 256 are 0.00032965 and 0.00032968, versus 0.014380 and 0.014370 with 128 separate stations.

Monitor Δt max|V|/D_c and Δt max|W|/D_c on every increment. The 12-step path intentionally exceeds the prior 0.25 travel comparison level. At 32 subdivisions and 128 separate stations, steps 326 and 327 show (0.24692,0.27146) and (0.21507,0.25614). Only the station check catches both. At 128 subdivisions every layout tested at that resolution stays below 0.162. These are imposed increments with no acceptance driver or retries. The 12-step trajectory is a quadrature stress test only.

## Direct controls on implementation

- All 77 single-rank prescribed histories, 20,220 increments, satisfy the original signed-work gate |area−line| ≤ 10⁻¹¹ max(10⁻¹²,|line|) J/m. The largest rounded discrepancy uses 2.53×10⁻⁶ of its allowance. The binary128 absolute difference stays below 2.96×10⁻³⁰ J/m. Omitting the first four-point segment of the largest weighted power ray from the area check fails the gate on every increment. The largest failure is 6.61 J/m.
- The virtual action ∑ds f∫Fγ(z′)dr matches the native weighted transpose within 1.85×10⁻³⁰ J/m. Inventory defects in d_end+d_parent−2cf are below 6.82×10⁻³⁷ m, the rate defect in ∫q dr=V below 3.59×10⁻³² m/s, and local rate discrepancies below 7.77×10⁻³² s⁻¹. Shear input minus work and storage change closes to 7.81×10⁻²⁸ J/m. These are internal balance checks.
- Against independent double arithmetic on **the same rule**, maxima are 5.76×10⁻¹⁸ m in intact rows, 2.49×10⁻¹⁹ m in correction rows, and 4.07×10⁻¹⁶ and 4.88×10⁻¹⁹ m in the respective tangent actions. Maximum traction discrepancy is 1.94×10⁻⁶ Pa, speed 6.30×10⁻¹⁶ m/s, age 1.21×10⁻¹³ s, absolute native travel 7.56×10⁻¹⁹ m, cumulative work 1.48×10⁻¹² J/m and storage 4.37×10⁻¹¹ J/m.
- Frozen-parent centered differences use steps 10⁻⁴ through 10⁻⁷ at blocks 4 and 11 on the coarse front, with collocation and 128 separate stations. A deterministic oscillating direction crosses cells in both components and pressure. In the second direction only upper-slab nodes move. The test observes the lower open slab, where the intact response is zero. All contributing age derivatives use the same interpolation as their values. At difference step 10⁻⁶ the worst relative infinity errors for cut force, correction, complete rows and opposite slab are respectively 5.09×10⁻¹¹, 4.61×10⁻¹², 5.43×10⁻¹⁰ and 6.85×10⁻¹¹. Freezing age gives at least 0.0147, 0.00183 and 0.000272 in the first three tests, and 0.0148–0.141 on the opposite slab. Omitting the correction loses at least 14.8% on the full action.
- Of 176 cuts, 48 cross the MPI slab interface. Of 128 stations, 38 cross it. At 22 cuts the two interpolated station feet lie in different cells. Their feet do not straddle the midplane in this particular layout. The upper-only perturbation exercises communication along split normals directly. Reassigning slab owners and rebuilding from initial data leaves ordered physical exports unchanged. Two-rank row differences from one rank are at most 6.78×10⁻²⁰ m. Binary128 collective moments are summed in rank order. FE rows use double MPI reduction.
- The original 16 × 8 rectangle replays the **accepted Stage 12D first 0.25 s trial**, with its actual Q2/Q1 field, 48 cuts and 256 labels. Subtracting the independently integrated 55 MPa forcing yields a free-row norm of 1.477023×10⁻¹⁴ versus 1.477037×10⁻¹⁴ originally. Omitting the band, reversing its sign and adding intact response twice give 9.83×10⁻⁶, 1.97×10⁻⁵ and 1.07×10⁻³. Maximum rate, traction, age and work differences are 9.32×10⁻²⁰ m/s, 7.46×10⁻⁹ Pa, 1.03×10⁻¹⁴ s and 3.56×10⁻¹⁴ J/m. This checks one equilibrium trial without calling Newton.

**Implementation findings.** An early assertion exposed the local pressure entries interleaved at vertices. The final cache uses system component indices and support coordinates for all 22 shapes. The first physical run faulted because a brace-initialized prestress vector held one entry. Explicit sizing and a preassembly dimension check fixed it. The stand-alone build also needed explicit MPI linkage. In the reference, shadowing the stiffness matrix with its first action caused a dimension error, and one early analysis read an incomplete timing list. No partial runs enter the tables. The complete exports were checked again after all groups finished.

## Evidence and reproduction

Reviewed base `07a431c3898210ebe0f5c8fa51aceb950145f6ed`, branch `experiment/nodal-cohesive-friction`. No tracked differences at entry. The 140 pre-existing untracked paths (including the assignment and reference) are unchanged in `git status --short -uall`, SHA-256 `170f9d151357aa9f0f30d95c238cd77ffecbecbffd64c001e9c962e1bcb11078`. The supplied singular-name script hashes to `1363ab72bbeaad9a7db9c530ed9b254dbd14c7d26a0bab99b9093bbc272f0a5e`. It ran after the independent clipped-cell calculation and was never imported.

Release ASPECT 3.1 SDK in `build-handoff/build` with checkout headers, deal.II 9.6.2, GCC 12.4.0, libquadmath, Open MPI 5.0.6, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. The CMake target extracts only Stage 12D's two local aging and resistance helpers. The older horizontal assembly stays out. The existing binary128 signed scalar balance handles the station return with h and the instantaneous return with zero aging duration. Final executable SHA-256 `01af730292ffb6e05ad9ab177826e2764ee88d32eb6a41c737a1ec26966a2b6d`. Built in stages, adding the rectangular replay, panel limit and upper-only direction. Identical numerical exports on repeated patch, spatial and MPI batches, plus repeat checks of the rectangle, reduced orders and selected physical cases as these options were added. The final binary also reproduced the original MPI exports and aligned rows.

Use one numerical thread per rank, one rank unless a comparison explicitly calls two. At most four local workers including independent batches. The reproduction script runs groups sequentially in fresh scratch. Run from the checkout root. The first command after assigning g rebuilds and regenerates everything. The second reanalyzes this run's existing raw output. Only the third needs just the committed tables.

```sh
g=refactoring/phase-field-fault/results/inclined-cut-operator
bash "$g/verify.sh" /tmp/stage13a-fresh
bash "$g/verify.sh" /tmp/rf13a-07a431c38 review
python3 "$g/figure.py" "$g/data"
```

The archived rectangle input comes from the earlier Stage 12D accepted fields, cuts, stations and ages. To reconstruct it from that original scratch, run the archive command below. The pilot fallback is its archived CSV when the untracked reference script is absent. The numerical groups ran individually using the same commands as the script. The review pass used a separate output directory with the completed raw groups linked in.

```sh
python3 "$g/aligned.py" archive /tmp/rf12d-5f6d31478/simulator/history
/opt/astyle/2.04/bin/astyle --options=contrib/utilities/astyle.rc --suffix=none "$g"/*.h "$g"/*.cc
bash "$g/verify.sh" /tmp/rf13a-07a431c38/final review
git diff --check 07a431c38 HEAD
git diff --name-only 07a431c38 HEAD
```

The `data` directory contains the following compact records. All numerical columns use SI unless the header specifies another unit. A case name identifies N, angle in degrees, shift flag, field, panel rule and order, number of separate labels (zero means collocated), subdivisions k and rank reversal flag. Block and step counts start at one. Cartesian row component 0 is x and 1 is y. Cell numbers start at zero with x fastest. Local rows are grouped by component with x fastest within each 3 × 3 stencil.

| Records | Interpretation |
|---|---|
| `first-check.txt`, `supplied.csv`, `pilot.csv` | Independent preliminary results, supplied output and matched comparisons |
| `patch.csv`, `controls.csv` | Two actions per rule, local and assembled errors, worst cells and nodes, work, moments, tie and order tests |
| `rectangle.npz`, `aligned.csv` | Original trial and replay with force-sign controls |
| `independent.csv` | Dimensional absolute maxima of C++ minus the independent same-rule return and scatter |
| `accuracy.csv` | Relative column, correction (load), tangent, work and storage errors. Suffixes `_age` and `_integration` separate sources, `_ref` measures the Q16–Q24 difference. The worst row and its signed error refer to the correction |
| `physical.csv` | Timers, memory, counts, actual maxima over steps for both travel monitors, balance defects, and sampled physical extrema. Timings include FD probes only for the two coarse 30° front Q4 cases with zero and 128 separate stations |
| `path.csv`, `time.csv`, `monitor.csv` | Stage and endpoint trajectory, matched endpoint differences, steps where monitors disagree |
| `profiles.csv`, `field.csv`, `probes.csv` | Common-location projection and history samples, field refinement and reconstruction errors. The RMS uses line quadrature and equal weights on the 12 snapshots |
| `fd.csv`, `mpi.csv` | Centered difference sweep and ownership controls. Opposite-slab rows use the upper-only direction. MPI files include rank-summed CPU and maximum per-rank high-water memory |

The local evidence commits are `4ca831c3d` for the clipped-cell comparison, `4328de541` for the constrained FE operator and ownership controls, and `ee06fd3a9` for the independent histories, comparisons and figure. The scoped diff check against `07a431c38` passed. Changes are confined to this private result directory and the working record. The figure regenerates byte for byte from the compact CSVs here. No push or cluster run.

## Smallest next equilibrium and retry test

Use the centered N=16 square at 30° with fitted Q8 × Q4 and collocated histories. Apply one smooth nonuniform independent body load that drives a patch into slip, using the existing homogeneous walls and pressure pin. Solve the actual coupled rows, then exercise a travel-limit rejection and a shorter retry from the identical accepted parent. Compare that retry with a clean shorter solve and repeat on two ranks. Record true free-row norms, corrections, linear iterations, signed work, age and native history before and after rejection. Reintegrate the converged trial on a finer fitted rule before interpreting any equilibrium difference. Stop there.
