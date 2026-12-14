# Stage 2 · Can one slip history represent a stationary band?

**Yes for the uniform, compatible shear control. The along-strike wave gives a counterexample at both tested widths.** At 1.5 s and 0.5 m half-width, the local law stores 0.014846 J/m² and the restricted law stores 0.013843 J/m². Their difference is 31 times the summed resolution changes. The gap in **line speed** is too small to separate from numerical error. It would be unsafe to judge the history approximation by speed alone.

These are two equilibrated stationary models. L retains a recoverable strain at each point. R prescribes a transverse shape and retains one recoverable slip per section. The test-only Q2/Q1 FE solver enforces momentum and continuity with both laws. Production operators were replayed on converged data. No full application or moving-band calculation was run. Which law best represents a physical fault remains open.

## Decision by observable

All gaps below are absolute spatial RMS differences, or differences of integrated energies per unit area, maximized over 0.5, 1, 1.5 and 2 s. The change estimate sums the last bulk, line, time and quadrature changes of **both** solutions. It measures sensitivity to the sampled resolutions. It cannot bound every discretization error. The two widths keep integrated compliance fixed.

| Regime | Observation | Implication for review |
|---|---|---|
| Equal-shear patch and uniform band | Both laws recover the same 1-D solution under refinement. | One compatible history and a prescribed rate shape suffice in this limit. |
| Patch with −0.04 Pa interior traction | Both speeds are .204 m/s. Interior velocities are .074 and .089 m/s. Work differs by .00030 J/m². | First exact disagreement. The force acts at a different velocity. |
| Wave, half-widths .5 / .25 m | Cohesive energy gaps .001003 / .000278 J/m² exceed changes .0000324 / .0000367. External work gaps .00277 / .000711 J/m² also persist. | Local history matters for storage and work at both widths. |
| Wave, local fields | Slip shear rate gaps .0215 / .0163 s⁻¹ exceed changes .00183 / .00269. Cohesive traction and recoverable strain also separate. | A common resistance permits distinct local cohesive tractions. The prescribed shape misses this redistribution. |
| Wave, resolved shear | Gaps .0320 / .00903 Pa versus changes .0129 / .0165. | Evidence at .5 m is weaker than for storage. The .25 m comparison is unresolved. Neither model enforces uniform bulk shear. |
| Wave, line speed and accumulated slip | At .5 m the largest gaps are .000159 m/s and .000165 m versus .00142 m/s and .000295 m. Both narrow-band comparisons are also unresolved. | A reduced law might suffice for these observables at a specified accuracy. No equivalence established. |
| Localized force | All primary gaps are below their change estimates at both widths. | Unresolved. The spurious shear variation in the uniform FE control matters at this scale. |
| Prescribed frictional fault | R approaches the separately initialized storage-free R0 in this finite sweep. Zero local point stiffness L0 loses rank. | Retaining a shape is an independent physical choice. Deleting the spring alone does not justify that choice. |

**First smooth separation.** At 0.5 s in the .5 m wave case, the slip shear rate gap is .01074 s⁻¹, already above the .00183 s⁻¹ change estimate. The first unresolved observable is the line speed. The full trajectory's largest cohesive energy gap is .001005 J/m² at 1.46875 s.

![Matched transverse fields and temporal cancellation](section.png)

*Both solutions see the same wall loading. In the last panel the two terms of the local rate identity substantially cancel. The line projection error is measured separately. Curves connect active Gauss points.*

![Differences relative to measured resolution changes](resolution.png)

*Markers left of one lie below the summed changes. Values close to one are inconclusive. The figure uses the four matched times, with common spatial samples and separate per-law changes.*

The smallest follow-up for slip is to refine line spacing and time independently in the wave case, comparing rates at matched interior times and removing the final half-step extrapolation from that decision. For the localized force, first reduce the uniform-control error by refining the normal spacing at fixed width. A physical tolerance for each intended observable is still needed. Two widths cannot establish a sharp-interface limit.

[Measured results and load histories](MEASUREMENTS.md) · [Proposed stationary theory](PROPOSED_THEORY.md) · [Reproduction and table guide](REPRODUCE.md)
