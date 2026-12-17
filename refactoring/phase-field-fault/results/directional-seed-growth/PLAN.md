# Stage 18C • Tests fixed before continuing the hold

Base 3a21c338b31cb135b16f6db1c8462bb8d220e9a3 on
experiment/nodal-cohesive-friction. No tracked changes. Private calculations
only. The Stage 18B equations, loading ramp, symmetry, units, section
inventories, age convention, constitutive choices, quadrature, bound
classification and physical acceptance gates apply. Keep the walls fixed
from 8 to 40 µs total time. The prescribed frame and all material stations
remain stationary. No physical rupture speed will be inferred.

* Recheck the saved 16 µs states against the committed Stage 18B outputs.
  Challenge the cancellation report on the grid 3 original 64-step parent
  at 16 steps/µs. Keep the failed proposal if it occurs. Use direct
  volume and face residuals in the corrected solve and independent
  one-sided energy variations. Audit before committing each step.
  Reject any second crossing while a first release is pending, split
  the step and retain the same parent and pending column. Require a
  native restart with identical outgoing fields. Stop on an unresolved
  gate, loss of the last intact cell layer, nonpositive wall margin,
  nonseparated event after subdivision or singular phase.
* Primary comparisons at 82 MPa nominal wall shear, 6 MPa compression
  in the 6 × 4 half-box, in units of ℓ. Run grids 3, 4 and 4s at 64
  steps per 8 µs. Halve on 3 and 4 with refined parents. Include a
  conditional grid 3 refinement. Repeat 30/6 and 82/70 on grid 3 and
  keep the affine intact twin. Compare the grid 3 disk on 8 × 6 and
  check 6 × 6 for aspect sensitivity. Each box has its own ramp.
  Then test the elongated seed (half straight length 2 ℓ, unchanged
  caps) and disk at both loads in a common enlarged box. Use grid 3
  if practical and at least a grid 2 pilot if cost intervenes.
* On both axes require an unbroken superlevel path from the core,
  with both DG traces at a face. Record first accepted brackets
  at .002 and .020, plus .05 and .10, at offsets .25, .50 and 1
  from the relaxed end and absolute strike positions 1.75, 2.25,
  2.40 and 2.50. Use the nearest live-or-intact station on the right,
  never blend clocks across unformed material. Measure formation,
  10 nm slip and one state distance of travel separately. Retain
  Stage 18B's two-level, one-length test and require strong-minus-weak
  motion greater than twice empirical uncertainty, floor .05 ℓ.
* For each level and window compute D = Δs − Δr in units of ℓ.
  Compare 8–16, 16–28, 28–40 and overlapping windows. Require both
  principal levels to exceed twice max(.05, largest change in D under
  time halving, mesh or alignment). Use the smallest D across these
  variants for the positive test. Evaluate larger-box dependence
  separately. A material difference in direction, target classification
  or amplitudes is evidence of sensitivity even with admissible walls.
  Treat a switch between windows or boxes as mixed evidence. Check
  the stronger contours independently. Look for connected .05 and
  .10 sections behind the end, their peak, transverse profile and
  late width change at fixed strike. Distinguish a growing wake from a
  developed band with stable width (last-window change below .05 ℓ
  at two separated wake sections) and assess both against refinement.
* Refine locally from common native parents near first new passage
  and maximum positive station acceleration. Compare bracket widths,
  integrated slip, travel, age, inverse-law argument excursions and
  work at matched times. Use 2% for resolved travel and work as in
  Stage 18B. Do not use that relative test at zero or near cancellation.
  Use the full signed inventories and energy identity. Show global AT1
  and the spatial distribution of friction, radiation and recoverable
  energy without assigning a local fracture toughness.
