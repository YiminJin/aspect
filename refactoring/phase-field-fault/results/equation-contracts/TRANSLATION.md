# Where the sharp profile loses accuracy

[Commands](REPRODUCE.md) · [Frozen criteria](../signed-rsf-45/GATES.md) · [Stage 3 experiment](../moving-profiles/SHARP.md)

## Conservative translation and independent checks

[overlap.py](overlap.py) translates the upstream DGQ2 polynomial in x. For displacement in cell widths $k+\alpha$, $k=\lfloor\Delta x/h_x\rfloor$, the receiver intervals $[0,\alpha]$ and $[\alpha,1]$ use cells $i-k-1$ and $i-k$. Integrate the upstream quadratic against each receiver test with three Gauss points per interval (degree four integrand), then multiply by the inverse Legendre mass $\mathrm{diag}(1,3,5)$ on the unit cell. Transverse modes are unchanged. The same floor rule works for negative motion.

A separate reference integrates the analytic pieces at their own breakpoints with five points, solves the centered monomial mass system and integrates squared error there. Orthogonality adds the squared distance to this projection to the irreducible squared error. For the sharp spline this factors into two one-dimensional integrations per lobe. Source breaks align with faces. Translation moves them into receivers.

Use the existing depth-four Bernstein scaling about the mean. Independently reconstruct each polynomial from three native sites per axis, convert to Bernstein coefficients using endpoint and midpoint values, and subdivide suspect cells into 32 pieces per axis to enclose the full range. A sampled negative value is a witness. A negative hull coefficient alone would be inconclusive. Require bounds within 128 double epsilons. No sample clipping. Unbounded phase rows are diagnostics only. DG bounds act at every stage. The difference between two complete DG trajectories can therefore include a **mean** change despite mean preservation at every limiter application.

[Control table](tables/controls.csv) covers ±30 mm on 32, 64 and 128 cells across a metre. Use unit transverse width. In the reflected flow coordinate, constant .375 has equal inlet and outlet .01125 m². For $p(x)=.2+.1x+.05x^2$ integrate $p$ on [−.03,0] and [.97,1] for inflow and outflow. The polynomial extension reaches beyond every explicit stage's numerical domain of dependence. The compact spline has zero physical boundary flux. Defects are signed mass change less net inflow. Across layouts of this grid and both signs, constant and quadratic native errors stayed below 7.78e−16, mass errors below 1.03e−16 m². Maximum edge mass defects were 2.49e−13 m² (DG) and 1.39e−17 m² (overlap).

At 32 cells the unrestricted edge projection has a value −2.03e−6 despite mean error below 1.42e−16. Bounding changes two cells. Maximum first and second longitudinal Legendre coefficient changes are 2.75e−5 and 9.96e−6. RMS against the continuous edge is 3.38e−6 after bounding, versus 2.01e−4 for bounded DG. The overlap RMS falls to 1.77e−6 and 1.36e−6 on refinement.

## Incoming leg

The [replay](incoming.py) uses the Stage 3 crop [0.5,1.5] × [0.25,0.75] m, six points per axis, known background 2500.125 Pa, zero exterior phase and mobile remainder. At 64 × 32 the baseline reproduces the full pilot parent, rate, peak, RMS and both knot terms. This is a manufactured translation by 6 m/s over 5 ms. The support RMS uses area weights restricted to the **analytic** lobes. The maximum includes all receivers. Thresholds remain 600 Pa maximum and 200 Pa support RMS.

[Phase table](tables/phase.csv) reports the cell mean, first and second x coefficients (max absolute differences to best projection with constant transverse test), continuous RMS, and native peak. Affected cells change any coefficient by over 10⁻¹². Extra cells have mean above 10⁻¹³ where the reference mean is at most 10⁻¹³. Extra nodes exceed 10⁻¹³ where the exact phase vanishes. These counting thresholds never change a field.

| Phase at 64 × 32 | Mean error | Native peak | Continuous RMS | Extra cells / sites |
|---|---:|---:|---:|---:|
| DG, unrestricted | 4.90e−5 | 3.68e−4 | 2.30e−5 | 24 / 1148 |
| DG, bounded | 1.69e−4 | .001788 | 5.33e−5 | 63 / 2430 |
| Overlap, unrestricted | 6.56e−17 | 2.39e−6 | 2.38e−7 | 0 / 72 |
| Overlap, bounded | 6.56e−17 | 3.35e−5 | 7.97e−7 | 0 / 216 |

The overlap projection agrees with independent cell moments within 8e−16 here. A negative sample −7.96e−7 requires bounding. Scaling changes 12 cells and increases first and second coefficient errors to 1.10e−5 and 3.98e−6 at the same means. Both bounded methods conserve total phase to within 8e−16 m². Discrete support can still extend past the analytic edge within a cell. This does not prescribe how an evolving material should acquire history.

**First discrepancy.** In the [original substage replay](../moving-profiles/diagnostics/stages.csv) substep one, stage three, a negative sample −2.19e−6 makes the DG limiter reduce point 5 in cell `472_0:` from 9.57e−6 to 1.85e−6 at fixed mean 4.37e−7. After 10 substeps the incoming phase at that point and point 0 in `496_0:` is .00177147 versus .00355979. The error enters the receiving fraction (.124706 versus .223508), then the strain, resistance solve and stress. The first and worst rigid errors are +677.158 and +680.831 Pa. Overlap gives phase .00352625, fraction .221852 and errors +75.713 and +72.387 Pa at those two sites. See [native operands](tables/points.csv) and [spatial cut](tables/section.csv).

Use $Z=a/F$ on support, zero outside this known source, the transported Q2 projection plus the same degree-five native departure remainder, then $a'=F'Z'$ with $F'$ from the receiving phase. Apply the original global source interval for $a/H$ to that reconstruction. Every phase substitution follows that ordering. The before-limit diagnostic stops at the remultiplication. The analytic-parent control supplies the known native strain. Re-solve the same 96-station friction law in every case with the same incoming ages. Compare $B(\tau_{parent}-Gh q)$ with 2500 Pa. At the interior Q2 bubble compare slip and Maxwell contributions separately with −17.03618523 and +17.03618523 Pa m. The split integral uses spline and line-knot cuts, a by-parts check and orders six and ten. The 2% budget here is .340724 Pa m.

| Changed from DG at 64 × 32 | Peak / RMS (Pa) | Slip error / Maxwell error (Pa m) |
|---|---:|---:|
| None | 680.831 / 63.392 | −.61755 / +.62867 |
| Only phase by overlap | 110.404 / 19.65 | −.3753 / +.6287 |
| Only stress by overlap | 719.205 / 64.21 | −.3468 / <1e−12 |
| Only mobile field by overlap | 708.682 / 64.15 | −.4857 / +.6287 |
| All three by overlap | 124.358 / 9.115 | +.02814 / <1e−12 |
| Exact phase, before strain limit | 142.841 / 26.53 | −.3754 / +.6287 |
| Exact phase, after strain limit | 110.405 / 19.80 | −.3753 / +.6287 |
| Bounded best phase with exact stress and mobile field | 10.842 / .865 | −.000028 / <1e−12 |
| Exact parents | .029477 / .01016 | −.000032 / <1e−12 |

The resolvable phase polynomial and its bound do impose a floor here, well below the stress budget. The extra phase transport error dominates the original peak. Improving stress alone can expose cancellation. The original net bubble error of +.01112 Pa m hides failures of both terms. All [trial results](tables/trials.csv) retain separate pass flags.

| Mesh | DG substeps | DG peak / RMS (Pa) | Overlap peak / RMS (Pa) | DG slip / Maxwell error, budget (Pa m) | DG / overlap (ms) |
|---|---:|---:|---:|---:|---:|
| 64 × 32 | 10 | 680.83 / 63.39 | 124.36 / 9.12 | −.618 / +.629, .341 | 14.5 / 2.17 |
| 64 × 32 | 40 | 672.52 / 62.87 | 124.36 / 9.12 | −.637 / +.621, .341 | 58.2 / 2.04 |
| 128 × 64 | 40 | 77.98 / 9.59 | 82.18 / 3.65 | −.265 / +.216, .252 | 167 / 5.47 |
| 256 × 128 | 40 | 22.71 / 2.25 | 25.30 / .80 | −.070 / +.048, .099 | 619 / 23.5 |

Here `dg_steps` describes the paired DG run. Overlap always uses one shift. The fine DG peak is slightly smaller than the overlap peak. Overlap already meets these four incoming thresholds on the coarse grid. Timings compare Python field operations only. Neither the timing nor the refined incoming solve measures cost at qualified coupled accuracy.

## Second leg and energy

[energy.py](energy.py) first holds each recorded source fixed. The second starts with the **existing coupled** reflected native tensors and the same stress projection for both transports. The gradient of a prescribed rigid velocity is zero. For a distinct kinematic control, repeat the first translation, solve just the signed line at that zero gradient, reflect both tensors at the midpoint and translate them through the second leg by the same method. This control has no Stokes correction.

| State | Peak / support RMS (Pa) | Surface | Bulk | Spring |
|---|---:|---:|---:|---:|
| Continuous incoming reference | 0 / 0 | .04587654 | 6.84263423 | .48904778 |
| Incoming DG | 184.12 / 35.62 | .04763756 | 6.84244859 | .48663700 |
| Incoming overlap | 1.19 / .15 | .04587826 | 6.84263422 | .48891791 |
| Continuous endpoint reference | 0 / 0 | .04587654 | 6.71985645 | .24876090 |
| Existing coupled reflection | 752.69 / 71.59 | .04763756 | 6.71771343 | .24966304 |
| Existing publication | 504.17 / 70.06 | .05307062 | 6.71751473 | .25059524 |
| Overlap on the same projected source | 760.11 / 66.42 | .04708834 | 6.71771232 | .24967224 |
| Rigid DG, reflected then translated | 947.21 / 112.86 | .05307062 | 6.71788813 | .25036382 |
| Rigid overlap, reflected then translated | 104.80 / 11.16 | .04588922 | 6.71972572 | .24885811 |

Inventories are J/m over the 2 × 1 m box. See [matched sources and fluxes](tables/energy.csv) and [prescribed motion](tables/prescribed.csv). The reference integrates the two disjoint lobes and constant exterior, splitting at polynomial breaks and Q1 foot changes. For AT1 integrate the analytic squared gradient. Orders 12 and 20 agree within 3.56e−15 J/m for the same prescribed traction. Six-point native sampling alone changes the initial spring integral by 6.67e−6 J/m. Discrete surface energy includes both gradient traces, consistency and penalty as in the [Stage 3 ledger](../moving-profiles/production/inventory.py). Bulk energy uses the full Cartesian norm including zz and both xy entries. Both published cumulative shear errors reach .001594 against rigid motion.

Net is the change from projected source minus inlet plus outlet. It includes the strain limiter. DG uses the three stage face fluxes, overlap integrates the outgoing .96 cell and the same known inlet. Only background stress enters, .093759375 J/m each leg. The first outlet carries that amount, the second carries .093740626 J/m. DG net changes are −.00084208 and +.00615037 J/m. Removing its limiter contributions gives the Stage 3 +.00054626 and +.00615475 J/m. Overlap net changes at the same sources are −.00013483 and −.00055731 J/m. Report the second stress projection separately (−2.5654e−6 J/m). These translation differences are numerical. No physical dissipation was added to close them.

The existing projection already carries large error into leg two. DG smooths part of it. The 760.11 Pa result prohibits claiming that a different last leg alone qualifies publication. With rigid kinematics the reflected peaks were 1405.59 Pa for DG and 248.81 Pa for overlap. No coupled overlap solve, corresponding accepted recovery, restart, MPI result or refined publication was obtained. The rigid control cannot qualify any of those operations.

## Common correction and MPI

The [observer](observe.py) reuses the Stage 3 two-leg and reduction records. It makes private copies of unity inputs only. The [row probe](watch.inc) uses the global coarse cell and position in the local FE list on this unrefined pilot. It compares all 2048 × 31 incidences. Adjacent cells must agree on every shared serial direction value, and every owned row must be assigned. Native records use cell and quadrature index. Nodal, station and line data retain material IDs.

Both layouts first compute their own correction. In the second pair of runs, immediately after the solve, apply the same serial vector on both partitions and continue through the ordinary line search, reassembly, recovery and publication. The original returned steps must match their corresponding independent runs exactly. Apply the assembled blocks independently as $(A-BC)\delta$ before masking, with the four border moments summed across ranks. These action and residual comparisons include prescribed rows. They are separate from the Krylov free-row convergence test.

| Largest absolute layout gap | Independent directions | Common direction |
|---|---:|---:|
| Initial fields and incoming history | 0 | 0 |
| First free load / mobility | 7.37e−18 / 1.06e−22 | same |
| Initial momentum / continuity row | 2.71e−20 / 5.42e−20 | same |
| Returned correction in hu / p over G | 1.07e−16 / 1.16e−13 | same before substitution |
| Applied correction in hu / p over G | 1.07e−16 / 1.16e−13 | 0 / 0 |
| Tangent action, momentum / continuity | 2.08e−15 / 1.72e−18 | 2.12e−22 / 9.40e−25 |
| Retained hu / p over G | 1.08e−16 / 1.16e−13 | 0 / 0 |
| Reassembled momentum / continuity | 2.07e−15 / 1.72e−18 | 3.24e−20 / 1.06e−19 |
| Native zz / xy (Pa) | 1.58e−8 / 3.19e−8 | 3.64e−12 / 0 |
| Projected zz / xy (Pa) | 1.53e−8 / 3.14e−8 | 5.46e−12 / 0 |
| Published zz / xy (Pa) | 1.14e−8 / 2.59e−8 | 9.09e−12 / 0 |

[Stage maxima](tables/stages.csv) use stage units including hu in m and dimensionless p/G. For the first two quantities the index pair identifies line entries. [Tensor maxima](tables/stresses.csv) include the exact native identity and owner. Both ranks own 36,864 native sites with nonzero load. All 16 line sums equal the sums of their local parts. The rigid rate differs by 6.66e−16 s⁻¹. Independent publication violates the 1e−8 Pa plus 3e−11 relative budget at six zz and thirty xy samples. No differences exceed the original rank tests with common input, including the 1e−11 absolute budget on other fields. This isolates sensitivity to the step returned by the linear solve. The experiment cannot identify an individual reduction or preconditioner operation as the cause.

Each original 10 ms case accepted one full correction, without backtracking. True linear relative residuals were 1.16e−13 and 9.41e−14 after 59 and 60 FGMRES iterations (limit 8e−13). The retained nonlinear errors were 2.13e−12 against 1e−11, with zero projected phase error. A private veto discarded one solved 10 ms attempt. The 5 ms retry and clean control each used two corrections of 59 iterations each and reached 3.11e−16. Both legs, reflected records, nodes, ages, work and native endpoints matched byte for byte. The maximum first timestep was held fixed to avoid changing the manufactured parent.

**Physical verdict.** [All four original checker invocations](tables/gates.csv) exit 1. Both layouts in both pairs still exceed the rigid peak, recovered peak and both separate knot tolerances. A successful check of that failure list is only a reproducibility check.
