# Spatial transport of physical stress

## Operator and reference

At fixed accepted velocity $u^n$, each stress component $s$ in Pa satisfies $\partial_t s + u^n\!\cdot\nabla s=0$. For a discontinuous biquadratic test $v$ on each cell $K$, the spatial RHS is

$$
 \int_K s\,(u^n\cdot\nabla v + v\,\nabla\cdot u^n)\,dA
 -\int_{\partial K}v(u^n\cdot n)\,\widehat{s}\,d\ell.
$$

The trace is the local value on outflow and the upstream stage value on inflow. External inflow uses the prescribed perturbation stress at the appropriate RK stage time. Cell and face Gauss-8 quadrature include the physical Jacobians. A cell-local mass solve converts the integrated RHS to Pa/s. With fixed geometry, stage-local ghost exchange by active `CellId` carries all three components. At a hanging face each coarse row integrates its subfaces separately. The fine receiver integrates over its whole face and samples the coarse polynomial at the same physical points. The bounded scalar solver and phase limiter retain their existing conforming-mesh scope.

The ASPECT postprocessor in `benchmarks/fixed_fault/stress_translation` builds a prescribed continuous Q2 velocity and native DGQ2 tensor, calls the production `Transport::advect_stress`, and exports every owned coefficient. It resolves the deliberately reordered fields by name. The spatial test has zero spin, zero relaxation and exact stage-time boundary values. The ordinary material/field-stage, nonzero spin, Maxwell response, Stokes feedback, retry and restart are exercised in the separate mechanics tests. The spatial test measures the returned DG fields before the constitutive update. The full plane-strain error norm includes the implied zz component, $s_{zz}=-(s_{xx}+s_{yy})$, and counts xy twice.

For the smooth control, a Gaussian xx component and distinct trigonometric yy and xy components translate with $u=(\pm0.4,\pm0.2)$ m/s for 0.2 s. Independent Gauss-10 and Gauss-12 integration uses the analytic value at the characteristic foot. The constant control translates (1000, −400, 700) Pa. On the 16-cell nonuniform control eight fine cells feed eight coarse cells across x = 0.5 m. A discontinuous stress supplies 300 Pa xx on the lower incoming subface and 1000 Pa on the upper one. In the coarse cell, the initial rates of the moments against 1 and y are 260 Pa m²/s and 165 Pa m³/s. Extrapolating the returned moments at 10 and 20 µs to zero separates the two contributions. Interchanging the two subfaces preserves the unweighted moment and changes the moment against y to 95 Pa m³/s. A separate transverse quadratic crosses the same interface in both directions.

The signed jump uses the donor's PF4 specimen from `abbc9b0c0`. In the 1 × 1 m box the tensor equals (1000, −400, 700) Pa on [0.25, 0.5), its negative on [0.5, 0.75), and zero elsewhere. The velocity is (0.4, 0) m/s and incoming material carries zero stress. In 0.2 s the three fronts travel 0.08 m. On 32 × 64 cells the production CFL is 0.1. The donor standalone fixture used 0.025. A second production run uses the donor's 103 short intervals to compare both at identical time spacing. Each short interval reads the previous three returned fields. An independent one-dimensional strong P2 derivative and the left-face mass-inverted lift (9, −1.5, 3)/h replay both time grids. The full-tensor error integrates squared differences after cutting each affected cell at the exact translated front. Extrema are cellwise Gauss–Lobatto-9 samples. Front widths measure total 10–90% length using 1,024 midpoints per cell in ±0.115 m windows about the three exact fronts.

## Measurements

Tested core `0e45beeccf1cc233cd7b77b6391c9e35519baad3` (Release). Smooth translation used each field's physical units in the full-tensor L2 norm. The final pairwise spatial orders were 3.12 in each direction. On the finest mesh the forward discrepancies for a stationary pattern, reversed travel and exchanging xx with xy were 0.490, 0.922 and 1.138, respectively. The corresponding reverse-translation discrepancies were 0.490, 0.922 and 1.142. All six exceed the correct-solution tolerance of 0.005. The constant component test passed to 1.60e−12 Pa across the entire refinement study.

| Cells | Forward relative L2 | Reverse relative L2 | Signed pulse relative L2 at production CFL |
|---|---:|---:|---:|
| 4 × 8 | 0.0315472 | 0.0375626 | 0.3810533 |
| 8 × 16 | 0.00533548 | 0.00536113 | 0.3223085 |
| 16 × 32 | 0.000618450 | 0.000613811 | 0.2185347 |
| 32 × 64 | 0.0000710065 | 0.0000704287 | 0.1777724 |

| Fine signed pulse at 0.2 s | Min xx (Pa) | Max xx (Pa) | Relative full-tensor L2 | 10–90% width, each of three fronts (m) |
|---|---:|---:|---:|---:|
| This branch, 26 production substeps | −1155.2744 | 1161.7902 | 0.17777235 | 0.02362061 |
| This branch, 103 donor intervals | −1158.2165 | 1165.0332 | 0.17754778 | 0.02352905 |
| Archived unlimited donor | −1158.22 | 1165.03 | 0.17755 | 0.02353 |

The maximum native coefficient discrepancies from the independent P2 recurrence were 2.73e−12 Pa on 26 substeps and 6.03e−12 Pa on 103 intervals. At the smaller step the measured extrema, error and front widths reproduce the donor at its published precision. The 26-substep result retains 16.18% positive overshoot and 15.53% negative overshoot. On this grid the two experimental donor limiters increased relative L2 to 0.3763 and 0.3766 and the first front width to 0.09967 and 0.09686 m. These limiter measurements are historical.

![Computed signed xx stress and characteristic at 0.2 seconds](signed-jump.png)

**Figure.** After 8 cm of travel the three DG fronts oscillate around the translated steps. Each blue interval shows the actual quadratic xx polynomial from the accepted-input spatial test, sampled on its own cell, on 32 × 64 cells with 26 production substeps. The dashed line is the characteristic solution.

In the hanging-face test, the coarse cell lay on one MPI rank and both incoming fine neighbors on the other. All owned DG coefficients matched serial exactly by cell and local node. The two-way polynomial translation maximum errors were 4.55e−12 Pa for fine-to-coarse transport and 6.37e−12 Pa for coarse-to-fine transport. Extrapolated xx force moments were 259.99999887 Pa m²/s and 164.99999928 Pa m³/s. Both finite-interval measurements also passed the independent cubic-in-duration SSPRK moment, to 1.71e−13 in absolute component error. With $r=0.4\,\Delta t/h_x$, that reference multiplies the initial moment rate by $1-3r/2+51r^2/6$. This accounts for stress starting to leave the right side of the coarse cell. The `cbff5ed69` executable stopped on this same 16-cell mesh at its conforming-face guard.

## Replay

Run in Bash from the worktree root with the matching installed Release executable and SDK. Use a fresh `D` for each replay. During this verification the sandbox denied Open MPI local sockets. The two-rank command was rerun with local MPI sockets available on the same input and completed successfully. One rank and one numerical thread are sufficient for the four uniform grids, the donor clock and the serial hanging grid. The final case also runs on two ranks with one thread each.

```bash
set -eu
W=$PWD/build-mature-transport
I=$W/install
P=$PWD/benchmarks/fixed_fault/stress_translation
D=$W/isolated
R=$PWD/refactoring/phase-field-fault/results/mature-stress-transport
mkdir -p "$D"
cmake -S "$P" -B "$D/plugin-final" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$D/plugin-final" -j1
L=$D/plugin-final/libstress_translation.release.so
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
for level in 2 3 4 5; do
  python3 -B "$P/run.py" "$I/bin/aspect-release" "$L" "$D/level-$level" --level "$level"
done
python3 -B "$P/run.py" "$I/bin/aspect-release" "$L" "$D/donor-clock" --level 5 --donor-clock
for ranks in 1 2; do
  python3 -B "$P/run.py" "$I/bin/aspect-release" "$L" "$D/hanging-$ranks" --hanging --ranks "$ranks" --mpiexec /opt/openmpi/5.0.6/bin/mpiexec
done
python3 -B "$P/check.py" "$D" --figure "$R/signed-jump.png" | tee "$D/check.log"
```
