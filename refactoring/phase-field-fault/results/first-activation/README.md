# Stage 7 · First activation on a supplied plane

| Model | Finding | Decision for growth |
|---|---|---|
| Local isostress | In invariant quasistatic shear without tangential body force, equilibrium gives ∂zt=0. The loaded ramp spans 400–1000 Pa. Substituting the weighted mean misses activation. | Require equilibrium or a verified small error relative to the onset margin. Body forces and along-strike stress gradients can break isostress. |
| Local constitutive L | Initially intact rock acquires cohesive strain in the same step as first damage. Signed rate projects onto the line while storage evolves locally. | Keep L as the reference for a resolved growing band. Physical validation remains open. |
| Restricted finite R | Prescribing a=χU and q=χV together requires a source Uχ̇ when shape changes. Without it, the extra rate can produce reaction work. | Restrict to fixed profiles until redistribution and its power are specified. R0 removes storage and answers a separate question. |

**Keep the production freeze.** The smallest discriminating test is a resolved finite-thickness layer under uniform and ramped transverse loads at matched mean traction, normal compression and signed line rate. Compare transverse traction, local slip, first damage and shear-transfer work. On a supplied plane the first missing physical input is resistance before local slip, including state initialization if needed. A freely forming fault would also need an orientation and nucleation criterion.

## Evidence

* [Intact onset](INTACT.md) occurs at .15788308 s. Midpoint sampling and endpoint reflection give d(.5)=.05771 in one step and .16693 in two. The continuous value is .12302. The accumulated compliance remainder falls in magnitude from 5.17e−4 to 3.18e−8 J/m³ through 1024 steps.
* [Frozen ramp](SECTIONS.md) gives both laws V=.000267585136232 m/s. In a flat intact upper cell Kf−Y is **−2.68319 Pa for L** and **+2.12556 Pa for R storage**. The last mesh doubling changes each by less than 4e−8 Pa. A zero-net shape exchange can involve reaction work equivalent to 2.70960 Pa per test integral. The R decision is conditional.
* [Coupled L](RELEASE.md) preserves the uniform control. The ramp activates the upper .25 m and leaves the lower .25 m intact. On 256 cells the wall phase is .33490773. The independent remainder and obstacle pairing account for a −.0130581 J/m² defect to 2.01e−12 J/m². The wall peak gives no evidence of connected tip advance.

![Traction, shear rate, driving force, released phase and uniform refinement](activation.png)

**Figure.** Top row shows the frozen ramp. Tractions overlap, the inset resolves rate differences and Kf applies directly on the flat plateau. R shows the storage derivative. Below are the released endpoint and uniform time errors, with smaller steps to the right. [Signed values](time.csv) accompany the plot. Run `python3 -B refactoring/phase-field-fault/results/first-activation/plot.py`.

[Commands and coverage](REPRODUCE.md) distinguish the uniform C++ FE solve, coupled reduction, 30 C++ replays and independent [companion comparison](companion.txt). All 86 normal tests and the 12-case two-rank filter passed. Acceptance was private to the test driver.

**One production check failed.** At d=0 the energy guard admits a=10⁻²⁰⁰ because the norm underflows. [Evidence](invalid.csv) supports a separate componentwise fix. Valid histories stayed admissible. The [unscaled linear solve](equilibration.csv) and [two cycling starts](iterations.csv) are preserved. Every exact-parent solve passed after row scaling at unchanged tolerances.
