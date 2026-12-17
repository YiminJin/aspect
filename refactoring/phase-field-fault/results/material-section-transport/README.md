# Stage 17D · A current normal can cut across a material history

**A changing section inventory can register slip when no parcel slips.** The two initial fields have the same signed inventory and section spring energy at every station. At the start, the positive and negative fields give apparent rates of −1.52381 and +1.52381 µm/s at the origin. Both material rates are zero. The trace and support stay fixed.

After one excursion the original material arrangement returns. At the origin the correct travel is zero and the age rises from 2.3 to 3.870796 s. A copy aged from the absolute derivative of the current inventory accumulates **1.518526 µm of false travel**, ending at **1.305488 s**. Signed changes cancel. Travel and age do not. This counterexample holds on both the straight strip and the annulus with the prescribed J factor in the initial shear.

**Figure.** A shows the tilted material line at maximum forward displacement and the instantaneous normal at the same trace station. B follows the two opposite fields on the flat strip. The curves use characteristics and the circles use the conservative calculation on 256 fixed cuts. C compares a physical station clock and the incorrect copy for either sign. No plotted diagnostic affects a material history.

~~~text
refactoring/phase-field-fault/results/material-section-transport/data/transport.png
~~~

## What was tested

The supplied motion is $s=S+\Gamma(t)Z$, $z=Z$. At a fixed cut the signed material increment equals the change in $M=\int a/J\,dz$ **plus the net outward flux integrated over the step**. Direct parcel sampling and an independent periodic conservative update agree under refinement. The instantaneous shear measure from 17C counts $D_t a=q$ in this scalar problem. The bulk carries the rest of the manufactured deformation. No stress equilibrium or friction law was imposed.

| Geometry and source amplitude | Signed slip at half cycle (µm) | Final travel (µm) | Final age at origin (s) | Source work to half cycle (J/m) |
|---|---:|---:|---:|---:|
| Flat or circle, zero | 0 | 0 | 3.870796 | 0 |
| Flat, +.0001 | +1.066667 | 2.133333 | .936566 | .059574 |
| Flat, −.00005 | −.533333 | 1.066667 | 1.763058 | .014893 |
| Circle, +.0001 | +1.068196 | 2.136391 | .935098 | .595739 |

The continuum source reverses to zero signed slip and zero cumulative source work. The half-cycle work is for one flat period or the full circumference per unit thickness. Suppressing every change would discard real slip in the last three cases. On 256 cuts and steps, the largest errors in travel and age over the sampled histories were .054 nm and 34.6 µs. The transport-only cases preserved the clocks to roundoff.

**One check failed.** The independently advected energy density became negative locally in all 26 driven runs, although the conservative total closed. A signed stencil variance explains the discrepancy. The separate storage calculated from the solved shear remained nonnegative and its balance converged. Both fields, the first negative states and refinement records are retained. Do not use the auxiliary energy update as a physical state integrator.

## What history belongs where

| Owner | Persistent physical information | What can be recalculated |
|---|---|---|
| Trace station | Material identity, meaning of the physical line length, positive age, signed accumulated slip and travel, and any independently evolved station state | Its current location and sampling of mechanical fields given the physical map |
| Rock parcel | Identity or trajectory, material compliance or phase, bulk stress, recoverable shear or tensor, and the frame convention | Stored energy and traction from a compatible constitutive state |
| Geometric section | The chosen observable, orientation, coverage rule and a physical trace or equivalent metric | Current feet, member points, Jacobian, line and area weights, instantaneous moments and known fluxes |
| Numerical sample | An index into a particular discretization | Cell, quadrature position, interpolation weights and cache entries. Reordering cannot advance a clock. |

The original stationary $I-U$ update had fixed material membership. The derivation shows the extra divergence for the corresponding current inventory. A single current M, even augmented with the current spring energy, does not determine how much signed shear is crossing the cut. Reconstructing age or travel from that M would corrupt the physical clock. This also does not justify discarding a station's own accepted elastic inventory or replacing it with interpolation from mechanical cuts.

Parcel flux between sections in this test is known. A passive chart change only relabels samples. Formation and loss of a loaded spring are different physical questions. In the earlier entry example an unloaded incoming state was raised to $a=.015$ by bounds on the donor ratio, adding .000375 J/m³ at 10 Pa. A transition needs an identified physical carrier, initialization for newly supported material and a recipient for released energy or source for added energy. Age assignment to genuinely new stations is also open. No such rule follows here.

## Smallest next investigation

**Transport the actual mechanical state on intact, fixed support before adding phase evolution.** Use the same forward and reverse path, nonzero stored shear and nonuniform station ages. Begin with a flat strip. Compare the Cartesian tensor and stress update on tracked material points with the current-cut inventory and its explicitly integrated flux. Check objective rigid carriage, endpoint equilibrium, the separate work and storage terms, rejection and return. The annular scalar used a carried frame. A tensor implementation also needs its chosen objective rate, frame rotation and the contribution of the rotating basis to projected shear. These remain unqualified. No reconstruction change, age mixing, healing or tip law is warranted.

## Standalone replay

~~~bash
bash refactoring/phase-field-fault/results/material-section-transport/verify.sh
~~~

The intentional diagnostic prints the count of runs failing auxiliary energy positivity. The script checks the transport, source and clock assertions and preserves the failing records without clipping.

~~~text
refactoring/phase-field-fault/results/material-section-transport/DERIVATION.md
refactoring/phase-field-fault/results/material-section-transport/VERIFICATION.md
refactoring/phase-field-fault/results/material-section-transport/data/first_negative.csv
~~~
