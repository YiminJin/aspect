# Stage 20C.9 · How far did sliding reach?

**Sliding reached both bends.** By the end of the unchanged ramp
at 82 MPa and 8.00 µs, the last sample with at least 10 nm of new
travel lay **14.287 mm into each bend**. It recorded 11.980 nm.
The next sample, 17.099 mm in, recorded 8.358 nm. A refined history
that keeps the entrance samples below 10 nm or breaks the connected
path from the seed would challenge this conclusion.

| Travel since 5.75 µs or later birth | Furthest sample into either bend | Occupied length per bend |
|---|---:|---:|
| 0.01 Dc (10 nm) | 14.287 mm | 15.573 mm |
| 0.1 Dc (100 nm) | 5.818 mm | 6.895 mm |
| 1 Dc (1 µm) | Confined to the seed | 0 mm |

The first bend samples reached 10 nm near 6.328 µs and 100 nm
near 7.359 µs. Both levels persisted and advanced. From 7.85
to 7.90 µs the count at 10 nm rose from 6 to 23 per side, yet
the quadrature weights added only 0.215 mm. Sections born at
7.753 µs contributed by 8.00. The three levels describe travel
without defining rupture.

**Code agreement.** Private ASPECT imported the corrected 20C.7
finite-element (FE) state at 5.71875 µs and advanced its own fields.
It reproduced the first crossing on both schedules and the second
on coarse. It ran to 6.40 µs on fine and 7.40 µs on coarse. Two
free-search stage times differed by one floating-point increment.
Matched clocks recovered agreement. The earlier unloaded reaction
test still fails.

**Time accuracy.** Both FE time grids and the shifted history give
the same reach at 8.00 µs. A further split gives an observation
bracket about 0.157 ns wide for the first crossing. This measures
sampling resolution. Rate and traction tests still fail.
Splitting the last 50 ns changes travel at the outermost hit by
under 5 × 10⁻⁹ Dc, yet the traction difference elsewhere reaches
8,398 Pa against an 822 Pa limit. Coarse steps also miss
two brief pauses in damage growth. At three times, substituting
coarse tractions would reverse a pair of fine held reactions.

**Decision for review.** I recommend accepting qualitative entry
on this mesh. The furthest hit lies on a tangent inclined just 0.506°.
Propagation speed and the effect of curvature remain unresolved.

![Signed rate, travel and occupied arclength on nominal 64](reach.png)

*Dashed lines mark seed edges and solid lines mark bend entrances.
Strips use physical weights. Grey lies outside live support. Numbers
mark birth cohorts, the first already present at 5.75 µs. Panel C
uses actual station positions. Overlapping curves in D give the
weight sum per side.*

[Replay](RUN.md) · [Hashes](checksums.sha256) ·
[Traces](data/blocks) · [Rejected trials and states](data/states) ·
[Failures](data/summary/failures.csv.gz) · [Reactions](data/reactions.csv) ·
[Checks](data/recheck.txt) ·
[Decisions](DECISIONS.md) · [Reviews](REVIEWS.md) ·
[Costs](data/summary/costs.csv) · [Results](RESULTS.md) · [Equations](METHODS.md)
