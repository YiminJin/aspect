# Example 2 — Track the rapid-slip pulse toward strip 35

Use the existing granite run and postprocess its saved output. Decide whether the right-going slip pulse was still advancing at the last accepted frame. Leave the simulation stopped and the checkpoints untouched.

## 1. Recover the accepted strip histories

Find the original `granite-strips-*.csv` files for the 48-strip specimen. Join the parent run to the continuation from step 207 through step 1562. Use the accepted production history. Check overlapping restart frames agree and keep one copy. Record gaps. The exported `trajectory.csv` has selected strips and the fastest strip only. It can cross-check the result but cannot supply the missing profiles. If the originals are unavailable, report which intervals or strips are missing.

Read each strip's ID, centre coordinate, formed flag and signed rate in m/s. The file clock is the accepted endpoint. The rate belongs at the midpoint of its accepted interval. Use the two actual bounding endpoints or the recorded midpoint. Exclude initialization from the midpoint series. As checks, strip 19 should have +0.053583 m/s at the 99.818883 ms midpoint and strip 35 about +2.424 µm/s at the 99.996139 ms midpoint.

## 2. Plot first arrivals

For each formed strip and each threshold (0.01 and 0.1 m/s), find the first upward crossing using the signed rate in the positive slip direction of this event. Flag any reverse slip of comparable magnitude separately. Bracket the crossing by the last midpoint below and first midpoint at or above threshold. A linear interpolation inside that bracket is fine for the plotted marker. Retain both bracket times in the CSV. Mark strips already above threshold in their first available sample, gaps, strips that never crossed during observation, and unformed strips distinctly. Strip 19 had already crossed 0.01 m/s when the continuation began, so use the parent history if available.

Plot arrival time against physical strip centre for both thresholds. Add a space–time panel of the saved rates with both threshold contours, a close view of the final part of the pulse, and markers for strip 19, strip 35 and the original seed end. Use the actual, uneven midpoint times.

## 3. Decide whether the right-going pulse was still advancing

Follow the leading edge outward from the nucleation region near strip 19 across neighboring strips toward 35. Inspect the strips **currently** above each threshold as well as their first arrivals. A first-arrival plot records the farthest extent even after a pulse has retreated. Allow the pulse tail to fall below threshold behind the front. Flag isolated crossings that appear ahead of the pulse.

For each threshold, report the farthest strip reached, the rightmost strip still active in the last frame, and the recent crossing times on consecutive strips. At the next tipward strip, give the last measured rate and whether it was rising or falling. Compare the time since the last advance with the most recent times needed to cross one strip. Give the remaining distance to strip 35 using strip centres. If the thresholds give different answers, describe the lower-rate leading edge and the faster part separately. Keep slip-pulse arrival distinct from advance of the phase-field contours.

Deliver one figure, the crossing CSV, the analysis command, and a short verdict. Recommend a bounded continuation if the pulse is still moving toward 35. If both edges have stalled or retreated and the next strips are quiet, recommend keeping this run as the stationary-tip control. If the saved record ends too early to distinguish the two, report the uncertainty and estimate the shortest informative extension from the measured strip-to-strip times. Leave the decision to launch with the user.
