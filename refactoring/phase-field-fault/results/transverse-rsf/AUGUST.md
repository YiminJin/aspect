# What can be recovered from August

**The stored increment has a small but measurable restoring tangent. The archived patch was far from steady sliding.** No transverse eigenvalue for that calculation has been measured. There is substantial variation across August inputs, including AT1 and CZM and CZM peak .95. I used the Aug 20 local four-rank history with consecutive steps and a separate Aug 21 archive with a late snapshot. These are distinct sources. The user's intended job ID and a matching build manifest are unknown.

## Evidence and version conflict

Read Y. Jin's working draft dated Aug 14 (PDF SHA256 `3d731f14040e8bd7c06424c668cf787dfb3829021a73f6fb9957600c275a136b`). Eq. 43 normalizes H over a full stationary profile. Eqs. 58–59 give an obstacle with a positive reaction. The claim following 59 that the solution equals the transverse maximum everywhere fails in any free open subinterval with nonzero maximum. Section 2.4 describes particle stress evaluation followed by mapping to bulk quadrature. A particle value and a transverse average are different observables.

The two saved input and output groups are `output-tmp3` and `output_tacc` in the August BP3 archive. Both logs identify pf-cpdi 5890e5103. Both expanded parameter files **lack** its switch `Use adiabatic pressure in friction`, whose default there was false. That switch is visible in earlier local outputs. The next commit e3ef3ae89 uses adiabatic pressure unconditionally. The two revisions agree on the relevant normalization and exponential history formulas. The snapshot test below discriminates the pressure choices. The later log only covers setup. I cannot certify that its separate output 00160 came from precisely that input or executable. Output indices need not be step numbers. The separate long cumulative-slip series ends at 2.44413×10⁹ s, earlier than 00160. No joining by file index.

The August configuration shared by the two expanded files and the surviving plugin has these values. The log IDs alone cannot establish local source contents.

| Quantity | Recovered setting |
|---|---|
| Geometry | 100 × 70 km box, dip 60°, 10 × 7 coarse cells, level 8 near trace, 39.0625 m cell width |
| Kinematics | Opposite side speeds of 0.5 nm/s along dip, prescribed starting V 1 nm/s, Airy regularization radius 1.5 km |
| Weakening | a=.010 to 15 km down dip, rising to .025 over 3 km, b=.015, Dc=.008 m, μ₀=.6, V₀=10⁻⁶ m/s |
| Elastic and viscous data | G=3.204×10¹⁰ Pa, viscosity 10²² Pa s, Maxwell time 9890 yr to three significant digits, damping 4.624×10⁶ Pa s/m |
| Compression and density | Adiabatic function 50 MPa and 2670 kg/m³. Material density entry 3300 kg/m³. Damping entered separately. |
| Phase | Frozen production, CZM, ℓ=400 m, prescribed peak .9, curvature 1, activation and lock .01, cohesion 10⁶ Pa, fracture energy 10⁵ J/m² |
| Normalization | Diffusion ratio 10⁶, r=1, κₜ=diameter², κₙ=10⁶κₜ. The locally refined square gives √κₙ≈55.24 km. |
| Dynamics | Regularized friction, rate bounds 10⁻²⁰ to 100 m/s, startup parameter 4×10⁶ s, ceiling 2×10⁷ s, Q2 velocity, Q1 pressure, particle history |

The plugin initializes age by inverting friction for local prestress after subtracting the cohesive and radiation tractions. It uses the strengthening coefficient to set reference shear. In particular the weakening region need not start at Dc/V. The threshold comparison in the main report deliberately initializes differently. The archive also uses a slightly different radiation coefficient.

## Path and local derivative

Inspect the following at 5890e5103 and compare with e3ef3ae89.

~~~sh
git show 5890e5103:source/simulator/solver_schemes.cc | sed -n '1090,1105p'
git show 5890e5103:source/simulator/phase_field.cc | sed -n '140,305p;532,590p;760,776p;1253,1300p'
git show 5890e5103:source/material_model/phase_field_rsf.cc | sed -n '155,179p;531,626p;918,954p;1195,1221p;1248,1256p'
git show 5890e5103:source/material_model/rheology/rate_state_friction.cc | grep -A14 'slip_state('
git diff 5890e5103 e3ef3ae89 -- source/simulator/phase_field.cc source/material_model/phase_field_rsf.cc
~~~

In `solve_single_advection_iterated_newton_stokes` the Simulator calls phase evolution and `extend_core_phase_field` before the bulk solves. The handler builds the stationary normalizer and supplies χ=H/I(ψ). The normal conductivity in its assembled weak form is κₙ wherever the prescribed normal is available. `PhaseFieldRSF::perform_return_mapping` runs before Stokes assembly. Its scalar iteration holds the current age estimate fixed. After nonlinear solution `update_history_states` stores the particle's cohesive force C=H(t−f), stress and age. For duration h, β=exp(−hG/η), ηᵥₑ=η(1−β),

~~~text
C₁ = β C₀ + ηᵥₑ H V / I(ψ)
∂[(C₁/H)]/∂(hV) = ηᵥₑ / [h I(ψ)]   at fixed parent, H, ψ and duration.
θ₁ = θ₀ exp(−x) + Dc (1−exp(−x))/V,  x=hV/Dc.
~~~

This tangent relates the restoring shear increment to slip. At fixed imposed strain the physical stress also changes with V. The return residual includes that additional term. Neither derivative by itself is the time advance of an internal mode with equilibrium, transport, changing section geometry and age coupling.

## A startup convention that matters

There is a separate inconsistency between initialization and the subsequent use of C. Keep the dimensionless H=1/g−1 distinct from the crack driving energy density D (named H locally in C++). From the historical stationary formula,

~~~text
D = Gc α(ψ) / [π ℓ H(ψ) g(φ)²]
τ* = g(φ) √(2G D).
~~~

The surviving plugin's `initial_slip_state` subtracts τ* itself at nominal peak .9, giving 53,802.76 Pa of initial cohesive shear. In the material's first nonlinear iteration, `perform_return_mapping` writes τ* with the computed core ψ into `cohesive_force` (5890e5103 line 518, e3ef3ae89 line 480). Its subsequent row reads that number as H times traction, adding β C₀/H to the shear. Even with exactly the same core the two conventions disagree unless H=1 or τ*=0.

Recover the incoming C at 00000 by undoing the stored increment with the 4×10⁶ s startup relaxation parameter. The age update uses zero physical duration there. Across 1,061 particles the recovered C agrees with τ*(ψ) within 54 Pa. The alternative H τ*(ψ) misses by a median 1.47 MPa in C. Median H is 31.35. The median **incoming shear actually represented** by C/H is 1,558 Pa, compared with 48,522 Pa for τ*(ψ). This separates the storage issue from the smaller nominal versus computed core difference. It is consistent with the initializer assignment in both revisions. Initializing H τ* would encode the plugin's intended shear at a given core. The historical branch has not been modified or rerun.

## Output check

`archive.py` uses all four pieces per field. At 8 km down dip take ±100 m along and ±450 m across the initial plane. Interpolate the saved phase, core and pressure from the surrounding Q1 corners to each particle. Resolve the particle stress on the prescribed plane. On the 1,061 matching IDs at outputs 00000 and 00001, h=2,062,198.141063 s from statistics. With no fitting, use the measured increment (C₁−βC₀)/(H₁ V₁ h). For this linear update the quotient isolates its frozen restoring slope. Relative differences include Float32 output, interpolation at exported positions and subtraction of large forces.

| Local check | Result |
|---|---|
| Measured restoring slope | Median .162231 MPa/m, range .155079–.177282 |
| Reconstructed slope | Median .162357 MPa/m to shown precision for G/I, Maxwell factor .99999670 |
| Absolute relative error against relaxed slope | Median .0578%, p95 .458%, maximum 1.171% |
| Age reconstructed from incoming age | Maximum relative error 3.03×10⁻⁸ |
| Centered log-rate derivative of resistance at ±10⁻⁴ | Median 500000.1 Pa with held age, 499975.5 Pa including the exact exponential update |
| Resolved shear minus C/H, friction and radiation at 00001 | Fixed pressure, maximum absolute 5.05 Pa. Projected pressure minus normal deviatoric stress, maximum absolute 827 kPa. |
| Same pressure check at output 00160, 1,062 particles | Fixed pressure, maximum absolute 2.95 Pa. Projected pressure, median residual −413 kPa. |

At output zero the maximum fixed-pressure discrepancy was larger, 4.46 kPa at ID 726054, (33782.55, 63092.45) m, φ=.906779, ψ=.911811. This tests the exported traction balance **after** the startup update. The finite nonlinear solve and saved outputs do not resolve the source of this smaller residual. The incoming C comparison above uses a different equation. No exact initial equilibrium is claimed. The later balances favor the fixed-pressure interpretation. This inference is limited by reconstruction from visualization data. The stored particle friction coefficients themselves match regularized friction to within 10⁻⁷.

Median Vθ/Dc was .001071 at 00000 and .0000657 at 00001. Median speed fell from 1.10×10⁻⁹ to 2.54×10⁻¹³ m/s. The later snapshot at about 2.44565×10⁹ s has median Vθ/Dc=.0000825. Even the initial core samples (.9033–.9124) differ from the nominal .9. Using the ideal straight-profile value .1843 MPa/m for the actual patch would overestimate the measured median by about 14%.

`august.txt` preserves hashes and aggregate distributions only. The binary data digests concatenate the four sorted solution pieces then the four sorted particle pieces at each index. No checkpoint or private run file is copied into this change. Attribution would require the specific matching executable and parent, a perturbation of that trajectory with constraint and transfer intact, and a controlled comparison of the resulting growth. The measured tangent establishes no such attribution.
