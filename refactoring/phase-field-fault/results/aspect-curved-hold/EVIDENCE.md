# Stage 20C.10 · What moves after the walls stop?

**Connected damage and fresh sliding advance into both prescribed
bends.** I recommend accepting this finite-interval observation.
Keep propagation speed, pointwise time accuracy and the choice
of a production retry rule open.

## What distinguishes advance from widening or old slip

At the stop (8 µs), the connected 0.020 phase trace reaches
76.508 mm from the centre. The seed support ends at 83.333 mm
and each bend begins at 93.750 mm. Positive section compliance
already extends to 125.696 mm. It would give a false impression
of passage.

Using the original 20B requirements of connected phase, 10 nm
lifetime signed slip and 1 µm lifetime travel, the first entrance
passes in (12.70, 12.75] µs in private ASPECT and the nominal FE
run. Nested FE gives (12.70, 12.72929]. The independent 48 × 32
mesh confirms entry by 12.60 µs on both clocks. Its front leads
by about 0.368 mm at 13 µs.

At 13 µs widening still exceeds the longitudinal gain. In each
bend, newly born sections already contribute 6.666 mm with at
least 10 nm of fresh positive slip on the nominal nested grid.
They lie ahead of the connected trace. **By 31 µs, 22 later
births per side also pass all three joint tests**, in both FE
runs and ASPECT. By 44 µs both nominal FE runs give 297 such
sections per side, weighing 40.271 mm. On the nested clock
the front reaches 165.932 mm, beyond the 2.5ℓ marker.

## Energy source and limits

Added wall work is zero at every hold stage. Bulk elastic
release supplies 921.649 J/m over the nested 36 × 24 hold.
Spring storage gains 334.816, fracture energy 448.975,
friction 52.782 and radiation 85.077 J/m. The signed numerical
supply is 0.000193 J/m. The wall reaction changes.

The fixed-time native comparison passes through 27 µs and
fails a held reaction ratio at 28.594595 µs (1.94 versus 0.5).
ASPECT independently grants the same sections and continues
on its own state through 31 µs. At the 831 shared nominal FE
times, the rate target fails at all 831 and traction at 296.
The largest gap is 3.48 MPa at 40.5 µs on sections dissipating
very little. Startup errors, missed switches and Newton limits
remain. The finer mesh reaches 13 µs and the higher quadrature
order 9 µs.

Loss of connected passage or fresh positive slip on further
refinement, a materially different admissible continuation
near zero compliance, or a significant unaccounted source
would challenge the conclusion. A curvature effect requires
a matched straight TR-BDF2 control.
