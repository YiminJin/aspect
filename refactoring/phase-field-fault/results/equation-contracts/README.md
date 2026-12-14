# Stage 4A · Existing fault equations and common checks

**Stationary mechanics passed. Sharp translation remains unqualified.** Start at [the working equations](../../IMPLEMENTATION.md#working-equations-for-fixed-frame-sections), then see [patches and coupled checks](MECHANICS.md), [translation and MPI](TRANSLATION.md) and [reproduction](REPRODUCE.md).

The Maxwell stage, native cohesive storage, signed projection and mature weighted force balance already existed. Commit `d0148d719` adds two normal [Catch tests](../../../../unit_tests/fixed_fault.cc) and records the equations. The second change contains only experiments and review material. No production edit or new scientific assumption.

- Both laws give the same friction power for the matched affine field. The forced section gives **.204 m/s for L and .275 m/s for R0**. A loaded spring cannot be discarded by matching integrated slip. Uniform shear is conditional.
- 85 Catch cases passed. All 98 trajectory and control exports matched byte for byte. The original pressure statistics discrepancy and translated mature Picard minimum-speed failure remain separate.
- On the original mesh bounded overlap reduces the incoming rigid peak from **680.831 to 124.358 Pa**. Both knot terms then meet their own 2% targets. The original coupled route still fails four physical checks. Replaying one correction eliminates the MPI violations, with all four physical failures retained.

![Translation errors, force contributions and replay times](translation.png)

*The native cut crosses point 0 in cell 496. Panel B substitutes one transported field at a time, always rebuilding strain at receiving phase. “All” translates phase, stress and the resolved mobile history. The lower panels keep the displacement and duration fixed. Times cover the cropped single-thread field replay only.* [Plot command](REPRODUCE.md#replot-or-rerun-the-numerical-checks)

## Smallest proposed shared solver boundary

Keep the existing `FaultNewton::iterate` search and the Simulator attempt, retry and acceptance boundary. At one retained midpoint iterate ask each law for its signed mechanical residual, consistent action and constraints against the same immutable parent. Pass the selected rows and increments to the applicable linear solve. Re-evaluate the retained solution for endpoint recovery before publication. No additional driver or common history container is needed for these checks.

- **L** owns finite compliance, the native strain and its loss, possible counter-slip, Q1 moment projection, signed station age, eliminated resistance derivative and fixed phase rows.
- **R0** owns prescribed normalized density, trace and loading lift, background shear, compression closure, positive vertex rates and ages, foot evaluation, prescribed reactions and speed floor. Keep its actual Stokes coupling and Picard controls.
- The transferable parts are the Maxwell coefficients and reflection, physical work pairing, trial lifetime and Newton control. Residual scaling, admissibility, stage unknowns and recovery data remain explicit per route. Finite R remains a research comparison.

## Separate transport recommendation

Keep conservative overlap as a test reference. The original incoming field replay cost 14.5 ms for DG and 2.17 ms for overlap. Applying only overlap to the original recovered parent gives **760.1 Pa** outgoing error. The next useful experiment is a bounded, fully coupled two-leg comparison at matched accuracy, with the same gates, common-direction control and independent inventory checks. Leave production transport, tolerances and the two solver routes in place pending review.
