# Stage 20C.10 · Displacement hold on the prescribed curve

Base 5feebe184f537285e8cdf46016ea3e97047dfa79. Use disk scratch,
at most two single-thread jobs and one direct MPI rank per native
solve. Begin 03:39:13 UTC, 22 December 2026. Stop by 07:39:13 UTC.
Retain the old startup and temporal failures. No production change.

Use the [20C.9 weak form and section history](../aspect-curved-spread/METHODS.md).
Keep the 36 × 24 Q2/Q1 correction with zero trace, pressure pin,
Bernstein DG2 obstacle, reciprocal normal measure, stationary guide
and 0.0625 m length. At n, g and e use the affine strain S/G with
S = 82 MPa times min(t / 8 µs, 1). No pair straddles the corner.
Keep n immutable through both TR-BDF2 solves, negative virgin
probes, line search and reassembly. Only the accepted e advances
the work, lower obstacle, cumulative histories and pending grant.
A newly formed section has the right-limit age 1 s.

The hold fixes wall displacement. Compare the resultant from the
section integral against the boundary virtual work. The applied
rate is zero for the entire first hold pair including its incoming
power evaluation. Test zero wall increments at g and e, unchanged
cumulative wall ledger, and the polarized identity in J/m. Report
bulk release, spring and fracture changes, friction, radiation,
signed defect, obstacle work and numerical remainder. A false use
of the loading rate must be detected even on a constant lift.

Reconstruct the connected trace on the actual guide, observing both
traces on faces. Compare longitudinal growth with transverse widening.
Distinguish support, historical travel, increments after the stop,
and [20B passage](../aspect-sustained-growth/VERIFICATION.md) using
the original signed slip and absolute travel. Keep observation
brackets and measured lengths separate. Test nested and shifted
clocks, and an independently relaxed 48 × 32 seed before committing
the remaining budget to duration. A matched straight TR-BDF2
control would be needed to attribute a result to curvature.
