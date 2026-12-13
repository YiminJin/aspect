# Phase time and native cohesive transport

The tracked checkout on `experiment/nodal-cohesive-friction` was clean at `b67c17095b86d2f00658bc3f556016e16c0d6ef7`. The 104 untracked files at entry stayed separate. The two groups ran in order. [Commands and build details](REPRODUCE.md) include the independent checks, replay and ordinary refinement.

| Local revision | Change |
|---|---|
| `dd3a176f2` | Observe returned Picard fields, stress recovery, rejection and acceptance on the original solver. |
| `a22332551` | Share the private endpoint layout with midpoint phase preparation. |
| `07b4a391e` | Check projection, characteristic transfer, native reconstruction and energy before extraction. |
| This revision | Give the two existing cohesive legs the same local reconstruction. Adapt only observer access to the new variable names. |

## Mature interior phase

Read `Simulator::assemble_and_solve_composition` at the first stress field and again just before the linearization update. Follow `PhaseFieldFault::prepare_stress_history_for_attempt`, `retain_endpoint_phase_and_install_midpoint`, `stage_transported_endpoint` and the acceptance slot in `initialize`. The release scalar dispatch and final linearization copy have no separate phase time for Stokes. The only Simulator edit names the existing handoff there.

With accepted physical velocity and $h=Δt/2$, both $T(t_n,h,φ_n)$ and $T(t_n,2h,φ_n)$ start from `old_solution`. The material supplies a midpoint FE view explicitly to `prepare_parent`. The sweep still signals its ordinary endpoint. One exchange of layout-identical ghosted phase blocks retains the full step in `attempt_fields` and gives the working solution the midpoint. This temporary replacement lets ordinary FE assembly read the linearization and lets returned Picard, traction, recovery and pre-acceptance callbacks read the solution. Only the phase block is populated in the private FE layout before recovery. It reuses the storage needed for endpoint stress. There is no second complete solution copy for the interior scalar.

The candidate trace takes two half steps. Recovery precedes the second leg and the profile computed with the retained scalar. Static phase copies the parent block. Fixed interior geometry skips vertex motion. Zero duration uses initial fields. The boundary-spanning and supplied-curve routes bypass the exchange. Only the material's post-acceptance callback publishes endpoint blocks and history. A veto leaves accepted phase, labels, memory and rates intact.

### Independent controls

The two-cell Bernstein calculation matches all six prescribed means and traces. The coupled 3 × 1 m fixture starts with $0.30+0.05x+0.04y$, adds $0.50t$ at inflow and uses one Q2 SSPRK3 substep per call. The reference evaluates upwind traces at each stage. For the first positive step with zero initial stress it integrates the cell mean
$10Δt(⟨∂_y u_x+∂_x u_y⟩_{Q3}-⟨χV⟩_{Q8})/(1+Δt/2)$
in Pa from the measured returned velocity and speeds. It independently integrates the normal compliance and solves the two-node consistent mass system for the profile. The velocity perturbation from rigid translation is below 5.5e−9 m/s. The checks allow for its effect and the small final stress rotation. The recovery mean check covers the first step, including veto and retry. The later step checks the observed fields and clean-run agreement.

| Largest error across 16 runs | Measured upper bound | Tolerance |
|---|---:|---:|
| Phase | 1.84e−11 | 2e−9 |
| Trace coordinate (m) | 1.19e−10 | 2e−9 |
| Nodal normal integral (m) | 1.88e−9 | 2e−6 |
| Transfer density (1/m) | 1.20e−10 | 5e−8 |
| Recovered cell mean (Pa) | 3.01e−17 | 2e−15 |

With the moving trace at 0.08 s, substituting the endpoint in mechanics misses the recovered mean by 6.27e−12 Pa. Publishing midpoint or split phase misses by 0.00426043 or 0.000239788. Both field orders and both MPI layouts reproduce the clean two-step history exactly after vetoing the recovered 0.08 s attempt and retrying at 0.04 s. The fixed trace covers transported and static phase on both layouts.

## Supplied cohesive curve

Read the two transport methods in `CohesiveCurveHistory`. The first leg starts from accepted native records and DG stress. The second starts from the trial recovered at midpoint locations. Damage production stays frozen. Each leg owns one `MobileStrainLeg`. No remainder or limiting bound persists between calls.

1. `project_mobile_strain` forms $Z=A/F$ with $F=C/(1+C)$ on damaged material. Intact material requires zero strain. It subtracts the first sample before projection, keeps the exact Gauss(3) mass even at native order two and saves $r=Z-P_h Z$ at each source point.
2. `advect_tensors` uses the accepted velocity. The inlet contributes to the bounds on $a/C$ before converting its prescribed Cartesian strain to $Z$. The DG companion becomes the resolved increment in place. Physical stress returns as a full Cartesian tensor.
3. `transported_native_history` reduces bounds across ranks and pulls back the departure records. At a single quadrature index, follow `resolved_increment`, `donor` and `local` into `reconstruct_native_strain_and_shear`. The change is $\Delta Z=\Delta(P_h Z)+r_{donor}-r_{local}$. The local value already includes its own remainder. Only this change is projected onto $P_{arr}$, with $P_{arr}:P_{arr}=1/2$.
4. Keep the native value if the fraction is unchanged. Otherwise rescale by dividing by the positive old fraction before multiplying by the new one, or start from zero for intact source material. Add $2F_{arr}(\Delta Z:P_{arr})P_{arr}$ and limit the conjugate in extended precision where applicable. Reuse unchanged signed and absolute shear exactly. Otherwise reconstruct from the nonnegative donor populations. Exterior donors have zero remainder and inventory.

### Independent controls

The isolated pilot adds two private calls after the ordinary incoming leg. The production material retains its ordinary parent. The box has 8 × 4 cells of width 0.25 m. A 0.005 s leg at 4 m/s translates by 0.08 cell widths. On the fixed 45° frame, $Z=10^{-5}[2+P_3(ξ)]P$ has projection $2×10^{-5}P$ by orthogonality. The resolved shear change vanishes. The off-plane inlet component tests rejection of transverse increments independently of the constant 1.25 Pa Cartesian stress component.

At $y=0.008441310725$ m the receiver at $x=1.008441310725$ m on rank 1 pulls from $x=0.988441310725$ m on rank 0. The measured normalized shear was **2.507335820582**. It lies strictly inside [1.371750075356, 2.628249924644]. Dropping the remainder change gives 1.371750075356, omitting the local subtraction gives 1.879085895938 and using a final value as the increment gives 4.507335820582 before limiting and 2.628249924644 after limiting. Zero motion preserves the cubic shear exactly.

A second field uses a piecewise linear ramp and a controlled column of intact source material. Receiver phase is set at the point for this test, including 0, 1e−12, 1−1e−9 and 1. The reference evaluates the discrete SSPRK3 flux for the nonzero resolved changes. At order six, 168 values require limiting beyond roundoff, 144 require the wider inlet range and the largest discarded xy component is 2.59e−6. The same point calculation runs at order two. Serial and distributed runs check 7,040 native records in all.

| Quantity | Maximum absolute error | Limit |
|---|---:|---:|
| Projected shear, local and departure remainders | 2.72e−20 | 2e−17 |
| Resolved increment | 2.43e−20 | 2e−17 |
| Native strain, signed and absolute shear | 1.09e−19 | 2e−17 |
| Native cohesive energy (Pa) | 2.55e−20 | 2e−17 |
| Cartesian xy stress (Pa) | 8.89e−16 | 3e−14 |
| Endpoint bulk and cohesive energy (J/m) | 1.06e−20 | 1e−18 |
| Stress projection energy (J/m) | 3.95e−19 | 1e−18 |
| Outgoing transport energy (J/m) | 4.94e−16 | 2e−13 |

Native energy uses $G A:A/C$ with zero energy at intact and fully damaged points. The two near-limit columns additionally pass a relative energy tolerance of 2e−11. Separately, the ordinary pilot's recovered stress is projected in an orthonormal Legendre basis. The change in integrated $\tau:\tau/(4G)$ due to this projection is −1.80849e−10 J/m on the moving six-point rule. Subtracting projected bulk and recovered cohesive energies from the endpoint gives 1.09893e−7 J/m for outgoing transport. Uniform phase leaves the 16 J/m fracture term unchanged analytically. Its discrete subtraction contributes roundoff.

## Behavioral comparison

Release, one thread per rank, one and two ranks, at most four local workers. The base and both candidates passed 3,422 assertions in 83 cases, including 109 in three focused driver cases. The only failure among 13 scoped CTests was the original `pressure_constraint` difference from the stored reference. Minimum and average pressure differed by 2.5e−6 and 2.0e−6 Pa. The actual and reference tables and normalized diagnostic were unchanged between builds.

Each ordinary replay compares 314 CSVs against the original. The 310 physical files agree byte for byte. The other four differ only in elapsed time. All 38 decision logs agree, including iteration counts, failed attempts and retries. The signed 10–20 ms restart from the baseline checkpoint agrees with uninterrupted fields, native records, work, ages and slip. The one-correction exhaustion publishes no positive step. The separate two-rank refinement at 10 ms grows 128 cells to 134, with 4,824 native records at 20 ms and all 26 CSVs identical. An earlier attempt with a periodic refinement interval left the level limit at zero and transferred no history.

| Two ranks | Corrections | True linear relative residual, maximum | Check and outcome |
|---|---:|---:|---|
| Signed 64 × 32, either sense | 1 (59 FGMRES iterations) | 1.315e−13 | Final mechanics 9.87e−18, frictional work 0.361818916 J/m, accepted |
| Signed 16 × 8, distributed | 2 (46 and 47 iterations) | 1.072e−13 | Final mechanics 3.14e−17, accepted |
| Signed 16 × 8, direct | 2 | 5.51019e−16 | Final mechanics 3.16e−17, accepted |
| Mature Picard, full correction | 6 | Dense increment defect 9.88e−15 m/s | Prescribed reaction −0.067319 to +0.006190 Pa m, free residual 1.23e−17, accepted |
| Blocked mature section | 0 | Zero admissible fraction | Reaction −0.466931 Pa m, rejected |

The signed free-row linear tolerance is 8e−13 and the nonlinear input tolerance is 1e−9. The phase increment is fixed with zero projected phase residual and zero phase work. The dense section budget is 3e−12 in the corresponding physical units. The separate stateless and moving controls match 71 CSVs exactly and two outside elapsed time. The 16 mature test cases and all 54 CSVs from the isolated cohesive runs match their respective pre-change samples. The receiver probe text also matches byte for byte. The supplementary prescribed-speed, mature Newton, hanging-node, stage-pressure and pressure-closure checks match all 334 retained CSVs exactly.

**First observed difference and cause.** During a plugin rebuild, the MPI compiler wrapper picked up GCC 12.4 for the pilot source alongside GCC 16.2.1 objects. At step zero, cell `13_0:`, point 26, the segment coordinate changed from 0.084185761876496526 to 0.084185761876496415 before any transport. Disassembly of the pilot's `curve_at` showed fused multiply-add versus separate operations. Rebuilding the pilot with the baseline `OMPI_CXX=/usr/bin/g++` restored exact agreement. The ASPECT executable uses GCC 12.4 throughout. No tolerance or reference changes were made.

**Remaining limitations.** The sharp 6 m/s signed translation still fails its physical check at 680.831 Pa stage and 752.692 Pa recovered versus 600 Pa. The slip and Maxwell knot terms are −17.6537 and +17.6649 Pa m versus −17.0362 and +17.0362 within 0.340724 Pa m. Comparing ranks still fails for zz and xy (1.142e−8 and 2.595e−8 Pa maximum differences). The translated-shear Picard control still reaches the minimum admissible speed. These are baseline outcomes. No changes were made to the mechanical solver, underlying transport discretization, refinement fit, checkpoint layout, friction API or geometry. Qualification remains limited to the prescribed, frozen-production cohesive curve.

The checkout formatter (AStyle 2.04) was checked on touched lines and `git diff --check` passed. The following SHA-256 digests identify the Release programs. The stored banner reflects configuration time (`b76836edd` for the baseline, `b67c17095` for the candidates).

| Stage | SHA-256 |
|---|---|
| Original | `03a7a832da59d20079cc61eeedec6de01f414c8a975ba3080e0a4c3eb47ed18e` |
| Mature | `059a43783c693bb93fd18ec479aaa2ceb7d07ad283940b67da425a915d61d3b2` |
| Both | `4ee001a8d58b7de829f53a5a3e606e6c19734e45d73d9a9e58d564441b5a39c9` |
