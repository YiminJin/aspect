# Stage 20B.3 · Local integration plan

Recorded before testing new settings. Base and starting HEAD
980517855dc4d6ebf6a4562b486bc079209e8318 on experiment/nodal-cohesive-friction.
No tracked edits. Preserve the 195 untracked paths, original outputs,
plugins and checkpoints. The portable baseline manifest and evidence pass.
Strict exits 1 on the four recovered lower signs at three distinct states.
The original 14 historical A field differences remain separate from the
passing, independently refined full A and D comparisons.

The previous build symlink points into cleared temporary storage. Rebuild
the same Release sources and options in fresh space and test replay
agreement before using that build. Use one direct rank per run, one
numerical thread per process, at most four workers in total. No production
change or full trajectory. All test inputs use the original v2 signature.

## Two independent questions

1. Reconstruct all four native A397 records and matched probes, preserving
   the original strict comparison. Use independently integrated phase rows,
   rational moments and the sampled quadrature at the same state. Estimate
   numerical spread and repeats at the low and negative high. Try a test-only
   interior target of order 1e−13 in normalized reaction, well above the
   earlier 2e−15 spread. Require an actual solved nonnegative low, negative
   high, relative width below 2e−6, low below 2e−9, and common ties within
   1e−12 of both minima. Re-evaluate on repeat, leaving the loading queue
   intact. Compare A and D controls. Keep failures separate from temporal
   errors. Neither solver can borrow the other's clock.
2. Compare coupled paths from the same physical parent within each code.
   Each path fully processes any entry, repeat and first positive pair up
   to its common endpoint. Probe both sides of an entry. Only the selected
   finer path publishes work and history. Compare event order, eligibility
   and pending sets before measuring event timing, neighboring damage, DG
   face and row changes, spring stress on common live sections, and slip
   with an absolute floor. Inspect masks separately. Compare decision-only
   with continuous control, using an extra doubling near a crossing to
   detect false agreement. Bound reductions and require a small indicator
   before increasing step size. Check rejection by clean reintegration.
   Replay selected partitions through the test-only ASPECT step cap.

## Design and decision

* Develop solely from A397 at 43.625 µs through 44 µs. Compare nominal,
  uniform, decision-only, continuous, tighter and looser settings, including
  a shifted grid with the same endpoints. Compare the full free reference
  and a shifted free reference from that parent. Use about 4 ns nominal
  fine spacing or finer. Check the previously reported algebraic swaps
  and fixed-grant slip and cost controls separately.
* Freeze settings before testing A349 through 39.25 µs, D1370 through
  39.25 µs, D1558 through 44 µs and a short quiet hold from D1306.
  Verify saved clocks, cursor, pending columns and hashes first. Keep each
  incoming history separate. Where a new station is absent, compare
  membership explicitly and omit its rate.
* Provisional goals are event error at most 1 ns and at most 1% error in
  nonzero interval slip at 231 in the first window and 64 in the second.
  Report both stations and both references, plus their uncertainty and
  all-station extrema at common targets. No relative threshold for
  infinitesimal new slip. Check both connected traces and passage.
  Keep the 20B physical gates, 1 Pa field bound at matched four-ulp
  clocks, 1 ps event comparison, work identities, birth and restart tests.
  Record actual pairs, corrections, rejected work, probes, wall time and
  recovery. Compare costs only at stated accuracy.
* Hold curved coupled growth if any new strict check fails or there is
  unresolved held-out timing, eligibility, damage or propagation. Assess
  the sign treatment and the cost of retaining midpoint separately.
  End with a recommendation. No geometry or production controller work.
