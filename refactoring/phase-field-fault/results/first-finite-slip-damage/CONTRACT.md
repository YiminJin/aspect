# Finite sliding on the stationary strip

Use the Stage 16A discrete equations, admitted states, Q2/Q1 wall and gauge constraints and native AT1 Q4 donor exactly as specified there. The private driver runs inside the Stage 15F frozen control. The production clock does not advance along the private histories. Hold the physical geometry and the station labels fixed. Motion is signed in the original +x direction, weights are ds along strike and dr normal to it.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/CONTRACT.md
refactoring/phase-field-fault/results/overnight-matched-sliding/FORMULATION.md
~~~

## Clocks and inversions

Use q = t/D with D = 1/1024 s. The peak strip force density is 2.46 × 10¹⁰ r exp(−[(s/.24)²+(r/.08)²]/2) N/m³ in +x, with s = x−.5 m and r = y−.25 m. Multiply the existing endpoint vector by β(q)/(.9/64), where β interpolates (0,0), (4,.9), (8,1). Never straddle a kink. Test each sample time separately. Over [q₀,q₁], h = D(q₁−q₀)/2. The stage times are D(q₀+q₁)/2 and Dq₁.

For fixed endpoint age θ in seconds define V* = 2V₀ exp[−(μ₀+b ln(θV₀/Dc))/a]. The signed force f = σa asinh(V/V*) + ηV in Pa is strictly increasing. For f ≠ 0 bracket |asinh(V/V*)| between zero and min(|f|/(σa), asinh(|f|/(ηV*))). Reapply sign. Check the returned speed in the shared forward law. This is diagnostic only. In the independent mixed reference, inversions at h > 0 use the exponential age from the unchanged parent. For z = h|V|/Dc, −z ≤ d ln θ / d ln |V| ≤ 0 follows from the exponential age integral. Require a positive slope on that branch, and record the margin. A failed numerical inverse is not evidence of loss of mechanical stability.

## Experiments

Start each path with its own eight Δt = D/128 accepted increments. At 3.5D clone all fields and histories. Use identical times on the coupled, phase-frozen and integrated-slip-locked branches. Keep both equilibria, including on the locked branch. Freeze phase at the fork by equality rows, retaining the raw phase residual as a diagnostic. Lock integrated slip by zero increments at both stages, advance age at rest, treat f as the compatibility reaction, and allow local redistribution. In the free cases the obstacles are the actual incoming and midpoint coefficients. Reject singular damage explicitly. Always evaluate the weakening estimate including at trial fields. It controls only fixed-phase feedback.

For all branches advance the local variation by |Aₘ−Aₙ| + |Aₑ−Aₘ|, and station slip and travel by 2h Vₘ and 2h |Vₘ|. Count only added travel from transfer for the 10 nm event. Locate the first endpoint diagnostic speed of 1 µm/s separately. Bracket each using a private calculation from the unchanged left endpoint. Stop at the first travel event or 8D. Never continue through a failed guard. A single endpoint beyond a threshold serves only to bracket it.

At matched times evaluate W − ΔE − ∫ fₘ ΔU ds and all terms of the 16A product rule, in J/m. Compare peak and local phase differences since the shared fork, rate, travel, age deficit from rest, frictional work and Γ. At each station use the coupled compliance on the left and the three separate contributions on the right, all in metres,

\[
 C_c(f_c-f_b)=\int F_c\gamma(u_c-u_b)\,dr+
 \int(F_c-F_b)(Z_b-f_b/G)\,dr-(\Delta U_c-\Delta U_b).
\]

Report numerical errors in the paired differences themselves. Keep timestep warnings diagnostic. Do not generalize a result at these loads to an instability or to propagation.

## Discrete continuation and error tests

From q = 1/16 visit .25, .5, 1, 1.5, 2, 2.5, 2.75 and 3, then step by 1/16 to the fork. Bisect **all** these approach steps in the second approach experiment. After the fork use 1/N for N = 32, 64, 128 on the first approach and N = 64 on the second. For each threshold retain the last incoming and first crossing records. For each new candidate time shorten the interval from the **same** incoming state, solve its two equilibria afresh and bisect down to 1/65536. This width measures event localization on one trajectory. It excludes integration error. Keep the original schedule at the speed crossing. The upper travel bracket has no descendants.

For the driver, extrapolate the previous two stages for an initial guess, including only the free-to-evolve phase on the evolving paths. Re-evaluate every physical lower row. The reference starts from the previous stage scaled by the load ratio after transfer. Its modified Newton iteration may reuse a mixed factor with the identical row set. Refresh on a change of rows and after three corrections within a solve. Recheck the original nonlinear equations after each correction. A full refactorization control tests this choice. The two implementations neither exchange guesses nor use the same condensation.

Check the discrete SI equations at the exported C++ state independently of the difference between the two converged trajectories. For a row difference, form Γ″(b₁−b₂) and the difference of ∫ N H′τ²/(2G) dS. For an age difference, integrate each rate history in extended precision including the elapsed source term. Report crossings of the earlier cross-run comparison levels separately from the row and one-step clock checks. Use the Stage 16A limits throughout the physical checks.

Report maxima at the symmetric pair with the positive s representative. For each paired comparison take the *same* cut in all controls. Across meshes also sample at the second positive coarse Gauss station and the first positive normal Gauss point. Evaluate phase directly in its Bernstein basis. Compare degree-seven interpolation of station data within the column against linear interpolation between neighbors. These observations never enter the equilibria or the event tests. Surface differences use the exact quadratic polarization of Γ, including both sets of interior faces.
