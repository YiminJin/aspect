# Stage 18D · Does a slower ramp change where the fault grows?

**Connected growth still favors strike. Loading time changes when
it happens and leaves a smaller, measurable difference near the front.**
On the fixed plane, the 82/6 MPa disk passes the .002 and .020 levels
one ℓ beyond the relaxed end for all three main ramps on grids 3, 4 and
4s. At equal 55–70 µm near-center slip, the smallest strike advance
minus normal widening is .277 ℓ at .020 and .298 ℓ at .002, against a
.100 ℓ threshold. This preference is intermittent. The wake still widens.

| Linear ramp | Core slip at ramp end | One-length .020 passage | Last accepted hold | .020 half-length there |
|---:|---:|---:|---:|---:|
| 8 µs | 25.14 µm | +28.9375–29.00 µs | 32 µs | 2.485 ℓ |
| 80 µs | 35.14 µm | +25.125–25.25 µs | 32 µs | 2.702 ℓ |
| 800 µs | 50.55 µm | +7.875–8.00 µs | 19.375 µs | 3.003 ℓ |

Halved grid 3, 6 × 4 half-box. The slowest path reaches .002 there
**during loading**, at 81.77–81.78 MPa. A negative exterior reaction
ends its hold. In 8 × 6 it reaches +24 µs before that stop. The
intermediate 253 µs ramp misses the full hold by less than .18 µs.
The weak and high-compression controls move the seed without comparable
finite passage.

**Matching slip does not reproduce the state.** At 70 µm all walls
are held. The 8–80 pilot phase difference of .1038% in weighted L2
survives paired time, mesh and alignment changes of at most .013
percentage points. Individual field shifts reach .19%, so the precise
continuum difference remains unresolved. At 8–800 the difference is
.69–.77%, larger even than those individual mesh shifts. At 2.25 ℓ
the transverse profile differs by 3.49% on refined grid 3. Much larger
early discrepancies include different applied strain.

**Long seed.** The original 8 × 6 grid 3 stop is exterior row 209 at
24.750 µs. The 14 × 8 grid 2 stop is the sufficient weakening test
at 38.875 µs. On a common 14 × 8 grid 3 the long seed passes one
length at .020 by 24.375 µs versus 33.5 for the disk. The long seed
then hits the same weakening test at 38.65625 µs with positive wall
margin. On the archived grid 2 interval the signed, damped midpoint
derivative is positive and the independent mechanical and active-phase
checks support a local solution. They cannot establish global coupled
solvability or physical stability. All official paths keep both gates.

**Next uncertainty is numerical resolution and boundary extent.**
Resolve the moving front and the changing wake at fixed physical
positions in a larger box before using their amplitudes to evaluate
a constitutive change or path selection. The 2% goal fails for some
local increments and mesh comparisons. Peak acceleration remains
unresolved. The quasistatic model has no propagation time. No change
to production, path, history transport, friction law or default guard.

## Reading the evidence

The first four figures use the three halved grid 3 paths. Distances
are measured in ℓ = 0.0625 m. The only rejected states displayed are
the two archived failures in figure 5.

![Phase and gain for three linear ramps](data/fields.png)

**1.** Reflected quadrants at +16 µs and at equal near-center slip.
Gain is relative to the prepared disk. Blue traces show total phase
.020. Shared scales and equal physical aspect within each comparison.

![Connected strike and normal extents by time and slip](data/contours.png)

**2.** Horizontal lines mark the one-length target at 7/3 ℓ.
Circles mark the change in loading slope. Crosses mark the last
admissible slow state. Matching slip brings late contours much closer.

![Differences and weighted norms at equal slip](data/matched.png)

**3.** Slower minus 8 µs phase at 70 µm, multiplied by 1000.
The shaded slip interval has fixed walls on both paths. The horizontal
line marks 2%. Relative errors beyond the initial support use only
that part of the reference field. The early field can be extremely
small there.

![Ramp loading and fixed-wall energy partition](data/work.png)

**4.** Nominal shear and near-center slip during loading. On hold
the wall work is zero. Bulk release feeds recoverable shear, AT1,
friction and radiation. The 800 µs energy series ends at the last
scheduled admissible snapshot, +16 µs.

![Long-seed limits and the two seeds on a common mesh](data/limits.png)

**5.** Red endpoints mark rejected proposals on the archived tests.
Dashed lines are the corresponding limits. The right panel compares
accepted .020 advance relative to each prepared end under the same
8 µs ramp on the larger grid 3 box. Circles indicate the right sides
of the first one-length brackets.

Read the results and verification first. METHOD gives the discrete
equations. RETURN gives the fixed-phase proof, its limitations and the
diagnostic replay. The serial recipe and the short plotting command
are described in the verification record.

```text
refactoring/phase-field-fault/results/loading-timescale/RESULTS.md
refactoring/phase-field-fault/results/loading-timescale/VERIFICATION.md
refactoring/phase-field-fault/results/loading-timescale/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/RETURN.md
refactoring/phase-field-fault/results/loading-timescale/PLAN.md
refactoring/phase-field-fault/results/loading-timescale/verify.sh
```
