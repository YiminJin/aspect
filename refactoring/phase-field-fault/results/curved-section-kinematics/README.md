# Stage 17C · Shear on a fixed curved strip

**Retain the direct candidate $V=\int q/J\,dz$ and return $f/J^2$ for its work pair on a regular fixed normal strip.** When inferring this V from velocities at the faces, use $V=W-B+N$. B includes the bulk inside the support. N measures the tangential change of normal velocity at fixed offset. The shortcut $V=W-B$ requires N to vanish. Adding N to an already measured V double counts it.

This is a kinematic identity and a conditional adjoint. It cannot choose the rate entering friction or solve for q. These are manufactured fields. No equilibrium or rate and state law is assumed in the transfer tests.

## Evidence

Use the map and equations in the derivation. The straight tangent angle is .37 rad. The circle and ellipse have ten wavelengths per perimeter. The straight length is $.2\pi$ m with ten periods. The stream amplitude is $10^{-5}$ m²/s. The nonzero-face field adds $\beta z$ along the tangent with $\beta=.23$ s⁻¹. All reported maxima use 97 fixed rays with $u=2\pi(i+.23)/97$ unless indicated.

* The straight clockwise rotation gives −4 mm/s across the scaled faces at .2 rad/s despite zero strain. Translation at 1 mm/s on the circle gives +.416667 mm/s at the added $\pi/2$ ray with faces ±2 cm. N cancels W in both. The 17A angular field $\Omega=3.2+.4\xi+.3\xi^2$ s⁻¹ gives an 80 mm/s shear integral and zero N.
* For the stream alone both faces are stationary. The elliptical shear integral peaks in magnitude at 1.07051 mm/s and follows N pointwise. Superimposing the linear shear changes W up to 4.76747 mm/s without changing N. The largest smooth identity error across all tests is $1.37\times10^{-13}$ m/s. Cartesian derivatives used a fourth-order centered stencil of 10 µm after a 20 µm repeat. Halving changed the integrals by at most $2.07\times10^{-13}$ m/s. Peak absolute divergence was $3.27\times10^{-11}$ s⁻¹ or less. The $10^{-11}$ m/s identity tolerance is small relative to the millimetre-per-second signal and allows differentiation error.
* **Retained failure.** The initial rigid-motion control treated the metric derivative of the weighted normal integral as zero. For the ellipse at $u=.403548912$ rad this gave −2301.137 instead of −2375.409 µm/s. Adding the derivative of $J^{-2}$ to the prediction for the outside derivative explains the 74.272 µm/s discrepancy. The corrected residual is $2.04\times10^{-14}$ m/s or less for the rigid ellipse. The stream also distinguishes the two derivatives by 3.351 µm/s. Both discrepancies remain in the smooth table.
* The imposed splits use the combined field, $q_0=.4$ s⁻¹, biases 0, $10^{-9}$ and .35 in the derivation, a zero fault field, and independently a bulk field $.17\sin(ks+.4)(1+.4\xi)$ s⁻¹. Recover the other field by subtraction. The largest mismatch was $1.5\times10^{-14}$ m/s, below $10^{-10}$ times the sum of absolute bulk, fault and face scales including N. At near cancellation the ellipse has a peak direct V of $4.27\times10^{-12}$ m/s. Omitting N misses .001071 m/s even for zero q.

## Cartesian interpolation

Interpolate the prescribed velocities at Cartesian Q2 nodes, continuing the smooth field beyond the faces. Keep the exact curve, split every ray at both sets of cell boundaries and integrate within each segment. Measure shear from real Cartesian shape gradients and face motion from endpoint values. Compute N on the same discrete field by complex differentiation of the local power polynomial dotted with the rotating normal, following the curved chart at fixed z, divided by $ds/du$. The step in u is $10^{-20}i$. The curve inverse uses the orthogonality equation. The maximum Cartesian round trip error was $2.23\times10^{-16}$ m. There is no polygonal geometry approximation.

| Cells per w | Grid spacing (mm) | W error (µm/s) | N error (µm/s) | Integrated shear error (µm/s) |
|---:|---:|---:|---:|---:|
| 1 | 10 | 508.5 | 256.3 | 359.1 |
| 2 | 5 | 75.58 | 30.93 | 57.19 |
| 4 | 2.5 | 8.190 | 4.899 | 5.917 |
| 8 | 1.25 | 1.157 | .906 | 1.056 |
| 16 | .625 | .105 | .160 | .163 |

The table compares the combined ellipse Q2 observations at Gauss 8 against direct smooth face values and the prescribed stream derivative integrated by Gauss 36. The independent smooth Cartesian check precedes this comparison. For the same Q2 field, the maximum identity defect on all grids, both fields and three geometries was $5.14\times10^{-17}$ m/s. The finest integrated shear errors were below .2 µm/s across the six cases. The test requires progressive reduction and less than .5 µm/s.

At 5 mm spacing the combined ellipse shear differences against split Gauss 12 were 303, .241, .000102 and $6.8\times10^{-8}$ µm/s for split orders 1–4. Even unsplit order 32 missed by 15.93 µm/s. Thus the very small same-field defect at split order 8 is consistent with the exact continuous Q2 trace and resolved quadrature. It does not itself bound mesh error.

## Adjoint and equilibrium

Use nonuniform 80-point angular Gauss weights mapped to arclength, 12 transverse points and the absolute Cartesian map determinant for area. Apply $35[\cos(ks)+.3\sin(3u)]$ MPa to an independent biased direction and a seeded random direction. The transpose agreed within $3.73\times10^{-8}$ Pa and the powers within $1.5\times10^{-11}$ W/m. A uniform return missed 12.82% of the absolute work scale on the circle and 12.48% on the ellipse for the biased direction. The corresponding flat test passed. For a velocity variation given by the stream on the ellipse, face work is zero. The strain term alone gives 11730.83 W/m. Subtracting the derivative term gives $1.88\times10^{-8}$ W/m.

A separate exact equilibrium example uses constant Cartesian stress with xx, xy, yy components 32, 13, −9 MPa and matching boundary tractions. Across the ellipse $J^2T$ changes by up to 15.69 MPa. The tangential derivative of tangential stress $\sigma_{mm}$ balances this change with numerical residual below .004 Pa/m. Thus the 17B scalar compliance reduction cannot be inferred for general variations along the trace.

The fixed map is essential. Oblique material cuts need their actual Jacobian, velocity projections and metric. Multiple feet need an ownership decision. Time-dependent frames and evolving support need material and boundary terms. A surface in 3D has two tangent directions and a surface metric. A scalar normal-strip result does not supply these extensions.

## Reproduce

~~~bash
bash refactoring/phase-field-fault/results/curved-section-kinematics/verify.sh
~~~

The one-worker standalone run took 5.22 s wall time and 109,988 KiB peak resident memory. The CSV tables retain the smooth controls, imposed splits, mesh and quadrature errors, sampled trace, work, velocity and equilibrium tests. In the figure A marks the first quarter of the ellipse. B compares the analytic correction and integrated Q2 shear with stationary faces. C shows errors for their superposition with linear shear.

~~~text
refactoring/phase-field-fault/results/curved-section-kinematics/DERIVATION.md
refactoring/phase-field-fault/results/curved-section-kinematics/cartesian.py
refactoring/phase-field-fault/results/curved-section-kinematics/study.py
refactoring/phase-field-fault/results/curved-section-kinematics/data/kinematics.png
~~~
