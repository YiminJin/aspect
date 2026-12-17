# Stage 17A · What does slip mean on a curved fault?

**Recommendation. Retain the reconstruction baseline. Give persistent sections a physical line measure and an explicit definition of slip before choosing a new reconstruction algorithm.** Bare cuts determine neither a unique speed in m/s for rate and state friction nor the corresponding resistance distribution. An oriented family of sections with a physical measure, a specified slip functional and material history can support the calculation without an explicit line mesh. A plotting point may move independently.

| If the intended observable is… | Rate | Local reaction required by work | Fault rotation remaining when locked, w/R = .1 |
|---|---|---|---:|
| Integrated engineering shear | $\int q\,dr$ | $f/J$ | 0.143679% |
| Rate conjugate to a uniform local resistance | $\int Jq\,dr$ | $f$ | 0.572522% |
| Relative rotation due to the fault, converted at R | $\int q/J\,dr$ | $f/J^2$ | 0 |

Here $J=r/R$ and $q=\dot a$. The last column is the fraction of unconstrained **fault** rotational compliance, excluding bulk compliance. The verified mathematical identity is the pairing of each row with its own return. **If slip means the relative tangential speed contributed by the fault at physical radius R, choose the third row for this annulus.** Extending local L that way requires a physical decision. Preserving its uniform reaction selects the second row. Constant torque fixes total traction, $T=T_R/J^2$, independently of that decision. All three agree on a flat cut.

## Why the choice matters

* In signed redistribution with $q/q_0=x(1-x^2)$ and $w/R=.1$, the three rates in units of $q_0 w$ are 0, +.026666667 and −.026781591. This is a kinematic field. The inner and outer lobes cancel for the plain integral. An intentionally uniform return paired with rotational slip misses 5.69% of the absolute virtual-power scale in a separate multi-cut test.
* With total shear 58 MPa at R, the locked displacement solutions give extra wall arc lengths of 50.43 nm, 200.96 nm and effectively zero. Independent radial FE and continuum remaining fractions agree within $2.1\times10^{-12}$ across all four radii. A constrained reaction at rest is a multiplier. Smooth A has no such static interval.
* A single 2 ms wall displacement cycle with fixed positive compliance gives different signed slip, accumulated travel, torque, work and age. At $w/R=.1$ the smallest pairwise gap in weakening travel is .17485 µm. The largest fine-grid integration error in travel over all tested clocks and laws is .000058 µm. The differences survive separate time, mesh and reference checks.
* Positive section dissipation permits local redistribution. At .25 ms in the weakening area case, the local fault shear rates at $x=-.5,+.5$ are +.4594 and −.4068 s⁻¹ while the section speed is only $5.45\times10^{-13}$ m/s. If resistance must dissipate at every point, this example raises an additional physical constraint. For rotational slip in this particular torque field, the local rates have the section sign.

| Law and measure | Final slip (µm) | Travel (µm) | Age (ms) | Downward rate crossing (ms) | Friction (J/m) |
|---|---:|---:|---:|---:|---:|
| Strengthening, plain | −1.07305 | 2.44236 | 87.681 | .991924 | 92.528 |
| Strengthening, area | −.90937 | 2.12738 | 119.936 | .992796 | 80.558 |
| Strengthening, rotation | −.95145 | 2.20761 | 110.733 | .992623 | 83.609 |
| Weakening, plain | −4.26861 | 8.92439 | .66810 | .972510 | 313.912 |
| Weakening, area | −4.08511 | 8.50905 | .73595 | .973806 | 299.893 |
| Weakening, rotation | −4.17262 | 8.68390 | .70345 | .973480 | 305.812 |

These are continuous-time reference results for identical motion, initial state and friction parameters within each law. The wall returns to zero displacement with residual elastic storage. The rate becomes positive again near the end, with very small magnitude. A nearly horizontal speed trace around zero is not evidence of sticking.

**Figure.** A shows one radial ray in orange, physical radius R dashed and the supported band shaded. B compares the positive-square prediction (lines joining four radii) and FE locking fractions (circles). C and D show the weakening cycle and travel differences relative to rotational slip. Lines sample the independent solution every 3.90625 µs. Circles show selected 4,096-step FE observations. Energy and work use the full circumference per metre out of plane.

~~~text
refactoring/phase-field-fault/results/curved-section-measures/data/annulus.png
~~~

## What geometry and history to retain

1. Keep a persistent material label and orientation, a physical point map and the portion of each section actually owned. Require coverage and resolve overlap. Store or derive the area per label per transverse distance and the line length per label. In this annulus these are $r$ and $R$ per radian. The pressure or normal load convention, friction parameters and $D_c$ must refer to the chosen physical measure.
2. Specify which signed local shears contribute to slip and return their conjugate traction on the same measure. Separate bulk deformation when interpreting a wall measurement. Work consistency cannot choose between the rows above. General nonaxisymmetric motion can have additional tangential derivatives. The circular rotational weight has only been derived here for axisymmetric tangential motion.
3. Preserve station age, signed slip and travel and the local elastic and cohesive inventories at material points. Advance age from the selected section speed. Changing a plotting origin leaves these quantities unchanged. A physical rule must identify the radius or equivalent line metric for friction. It could be supplied with labels or by a prescribed physical interface. The damage centroid alone does not supply it.

Changing only the radial origin by .37w preserved all observables. Changing the **physical** reference radius from 10 to 10.5 cm while holding the actual walls, angle labels and fields fixed increased rotational speed by 5% and reduced its conjugate traction by $1-1/1.05^2$. Angular motion, total torque and total power stayed fixed. At the original one-second age, unchanged weakening A then demands 5.461 MPa more than the transformed reaction. The stored age itself has no instantaneous jump. Prescribing the transformed speed for 50 µs gives .57424 s instead of .58961 s. With the new physical radius, these same fields would have to re-equilibrate under the unchanged friction law.

Even with fixed material membership, changing the physical weight gives $d(\int k a\,dr)/dt=V_k+\int \dot k a\,dr$ on a fixed integration interval. For rotational slip the extra term is $\dot R U_k/R$. Counting it as sliding would age the station differently even with $q=0$. Changing the material interval adds boundary terms as well. Keep these effects separate from accumulated physical slip.

## Smallest next test

Take one nonzero stored-shear state before reversal. Hold the wall angle, keep angle labels, material points and R fixed, and compare three short paths. Keep H fixed in the control, shift only the chart origin in a second copy, and prescribe a small one-sided increase $H(x,t)=H(x,0)[1+\lambda(t)(1+x)]$ on the same support in the third. The first two should agree in local state, measured slip, work and age. Check the third against the mechanical exchange $\int JGa^2\dot H/(2H^2)\,dr$ and the signed station ledger. This separates asymmetric growth from motion of material. Only a later test with actual entry and exit should require a choice of how history and stored energy cross section boundaries. No such transfer rule is adopted here.

## Reproduce

Run from the checkout root. The script checks the retained 16D benchmark tables, then generates new standalone results in a fresh directory. No ASPECT run is required.

~~~bash
bash refactoring/phase-field-fault/results/curved-section-measures/verify.sh
~~~

~~~text
refactoring/phase-field-fault/results/curved-section-measures/DERIVATION.md
refactoring/phase-field-fault/results/curved-section-measures/VERIFICATION.md
refactoring/phase-field-fault/results/fixed-load-damage-feedback/README.md
~~~
