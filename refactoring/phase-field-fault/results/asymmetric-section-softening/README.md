# Stage 17B · The center of a band can move without migration

**The compliance centroid moved 68.0272 µm outwards while every material point stayed on the same section.** The prescribed asymmetric increase in compliance caused the shift. A passive 3.7 mm change of coordinate origin preserved the physical fields in both the fixed and softening bands. A centroid shift alone cannot identify fault migration.

**Rotational slip lost the local sign property of the frozen annulus.** Under identical wall motion, the two softening paths had the same section speed, slip, travel, age, torque, storage, friction work and mechanical exchange throughout the hold. Only the asymmetric path had opposing local rates. The displacement solve confirmed the sign change independently from material shear increments.

| At 25 µs elapsed | Speed (µm/s) | q at −5 mm (s⁻¹) | q at +5 mm (s⁻¹) | Negative power integral (kW/m²) | Net (kW/m²) |
|---|---:|---:|---:|---:|---:|
| Fixed compliance | 79.51739 | +.004606 | +.003771 | 0 | 4.26839 |
| Asymmetric increase | 91.28143 | −.080263 | +.087528 | −24.69848 | 4.90780 |
| Uniform increase | 91.28143 | +.005288 | +.004329 | 0 | 4.90780 |

Offsets are from the physical radius, positive outwards. Power is the signed contribution of the returned reaction, integrated with physical area per unit reference length. The negative column integrates just the negative contributions. Requiring nonnegative reaction power at every point would impose an additional physical constraint. Signed A dissipates at the section in all these runs.

**Figure.** At left the curves use the product rule at fixed radius. Circles use centered differences of independently solved local strains on 27 cells per half-width and 256 timesteps. Shading marks reversed shear. At right the two rotational growth histories coincide. The dashed curve is the speed one would infer by replacing the physical radius with the moving centroid after the solve.

~~~text
refactoring/phase-field-fault/results/asymmetric-section-softening/data/softening.png
~~~

## What changed

We held the Stage 17A wall angle for 50 µs starting from its weakening state at 0.59375 ms. We prescribed H on fixed support. Mechanics determined the local fields. No rate profile, growth kinetics or material exchange was prescribed. Angular labels and the physical length per radian R were fixed. The two ramps match $C=\int H/(GJ^3)\,dr$ at every time, with $J=r/R$.

For rotational slip $a=HU/(GJ^2C)$. The sign of $\dot a$ on support depends on $V+U(\dot H/H-\dot C/C)$. With appreciable stored slip U, the inner portion can shed shear even as both H and U increase. The redistribution integrates to zero against $dr/J$. The same mechanism survives the flat limit at fixed U and V.

* Both rotation ramps added 4.57537 nm of travel and left the station age at .10462868 s. Without growth those numbers were 3.97590 nm and .10469141 s. Replaying from the 17A numerical state on its original mesh preserved the signs.
* Under rotational growth the mechanical store fell by .438200 J/m². Friction consumed .246016 J/m² and the prescribed compliance change accounted for .192184 J/m². Omitting exchange leaves that deficit. The 256-step energy discrepancy was .00000147 J/m² and decreased by a factor of four per halving.
* With area-weighted slip and its own 17A initial state, matching C left two other moments unequal. Final speeds differed by 10.1125 µm/s. The rotational equivalence relies on the particular measurement, return and torque field tested here.

## Recommendation

Retain the physical line metric independently of the plotting point. Persistent section labels can carry the physical map, orientation, owned material points and area weights, along with signed slip, travel and station age. Preserve H and elastic and spring histories at material points. The model must specify or derive a physical length per label and a work-conjugate slip definition. A separate line mesh is optional for this calculation.

At 25 µs the moving-centroid diagnostic gives 137.34549 µm/s. Rescaling the true speed gives 91.31324 µm/s and the motion of the measuring length alone adds 46.03225 µm/s. Aging must use the true 91.28143 µm/s here. No moving-length value entered the solver.

**Next check.** Prescribe a smooth divergence-free velocity field with angular variation on a fixed curved patch. For a circle, compare the directly measured $R[\Omega]$ with $\int 2D_{r\theta}/J\,dr - R\int\partial_\theta v_r/r^2\,dr$ before removing the bulk contribution. Vary the normal-velocity gradient independently and include rigid translation. Check the result and its work adjoint using Cartesian FE gradients. Leave material entry, exit, transport, tips and reconstruction for separate decisions.

## Replay from the checkout root

~~~bash
bash refactoring/phase-field-fault/results/asymmetric-section-softening/verify.sh
~~~

~~~text
refactoring/phase-field-fault/results/asymmetric-section-softening/DERIVATION.md
refactoring/phase-field-fault/results/asymmetric-section-softening/VERIFICATION.md
~~~
