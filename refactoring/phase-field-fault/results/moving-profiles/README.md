# Stage 3 · Stored shear in a moving profile

**Recommendation for review.** Keep finite-stiffness L as the material
reference on supported, co-moving profiles. Carry the native Cartesian
history and account for any plane or compliance change explicitly.
R requires internal redistribution even when its net power vanishes.
R0 remains an independently initialized frictional case. No production
physics, accepted theory, inputs, reference outputs or manuscripts changed.

| Situation | Evidence | Decision |
|---|---|---|
| Material and profile translate together | Exact shifts and a translating equilibrium mesh preserve the perturbed inventory at matching parcels. Both actual DG legs reproduce the discrete equations. | Retain local history. The 64 × 32 sharp 45° case at 6 m/s and 10 ms fails the physical and MPI gates. |
| Rock crosses a prescribed spatial profile | Carrying shear, mobile content or spring traction gives different work. Bounds can add shear even on specified unloaded entry. | Require a prescribed phase source, a carrier and its exchange law. See `ENTRY.md` for the smallest counterexample and a separate proposal. |
| Shape changes at fixed line | At peak asymmetry L stores .01493476 and R .01395518 J/m². R transfers .003559 J/m² over the cycle. | Keep local and restricted laws distinct. Storage is resolved. The accumulated-slip difference remains unresolved. |
| Support disappears | Fixed nonzero shear gives divergent energy and traction. Mobile and traction continuations can reach zero energy with finite last traction. | Refuse unbalanced deletion. Supply a transfer and its recipient before extending support. Unknown exterior closure remains open. |

![Cohesive inventory and spatial error at the advancing edge](moving.png)

**Figure.** A and B follow the 1–2 s equilibrated cycle and the change
from each law's own stationary continuation. The dotted line marks
maximum asymmetry. C and D show the 5 ms sharp translation at
$y=.376055$ m. Shading marks the first newly occupied column containing
the peak. The first over-budget site in spatial order at $y=.342695$ m
has identical phase error. Lines connect native samples. To redraw from
the compact CSVs, run `python3 -B figure.py diagnostics /tmp/moving.png`
in this directory.

- `BALANCE.md` derives the energy split, admissible rates, flux, frame and measure terms.
- `SMOOTH.md` reports the independent checks, resolution changes and ledger units.
- `SHARP.md` follows the two legs, phase bounding, substitutions, force split, MPI and retry.
- `REPRODUCE.md` lists exact commands, identities, run costs and regression outcomes.

**Stop here.** Test conservative bounded translation independently before
qualifying the sharp regime. The existing translated mature Picard
speed-floor failure and pressure reference mismatch remain separate.
No Stage 4 work or adoption of a new evolution equation is included.
