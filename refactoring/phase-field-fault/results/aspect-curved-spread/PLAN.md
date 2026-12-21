# Stage 20C.9 decision and scope

Working base 533e6b5a386848c0ecf3df90d63e50d987da255b. The supplied
goal SHA-256 is f562180fbd759955bf96269c353507e2eda32cc31d68d0fcb45c079fec8c1748.
Start 03:33:58 UTC on 21 December. Stop by 07:33:58 UTC, allowing
time for review. One local MPI rank per private ASPECT job, at most
four single-thread workers including independent numerical reviews.

## What would change the inference

Measure where the increments of absolute travel exceed 0.01, 0.1
and 1 times Dc = 1 µm. The measurements start at 5.75 µs or at the
section's own birth, whichever is later. Look for persistent nonzero
arclength in the curved part, progression across consecutive outputs
on both sides, and changes of that interpretation with history or
resolution. Keep maxima, contiguous reach and isolated exceedances
separate. These are descriptive levels. No dynamics, rupture criterion
or production policy is inferred from them. If nothing reaches the
bend, test the margin to the resistance at 1 µm/s with the observed
age and distinguish small capacity from a failed solve.

The original section keys at birth time zero form the seed. Its
boundary is the edge of the original integration support, distinct
from the 78.125 mm phase obstacle radius. Use the integral of
sqrt(1 + y′²) from the centre for locations, and ds for weights.
The bend is 93.75 < |x| < 250 mm. Keep any later outer flat distinct.
The normal quadrature maximum of the phase change at fixed material
points describes damage on a section. A phase or support change by
itself cannot establish sliding.

## Equations and gates

Use the full 20C.8 contract in the adjacent replay PLAN.md. The
36 × 24 grid, 0.08 guide, 82 MPa ramp over 8 µs, implicit-age signed
TR-BDF2, material parameters and all thresholds are unchanged.
At n, g and e use the same Cartesian Q2/Q1 equilibrium, pinned
pressure, Bernstein DG2 phase inequality and measures. Check the
actual uncondensed stationary equations, the independent wall reaction
and polarized energy identity. The obstacles at g and e are d_n and
d_g. At its solved low a virgin section still has no active
history. Its stored age is zero. Use a right-limit age of 1 s
and zero mechanical histories to start the first positive pair.
At either stage the live support must agree with positive capacity. The four-section and single-cohort
diagnostics are retired for this extension. Compare physical station
IDs and each origin. Recompute all 7776 phase rows including blocked
and exterior tests, and all normal samples including intact drive.
A fixed geometry does not imply fixed support.

Per-section frictional work in J/m² integrates (f − ηV)V with
Δt(α,α) for g, Δt(β,β,α) for e, as in the replay. Summing with ds
gives J/m. Preserve both levels of work, rates, signed slip, ages,
nonnegative variation and travel. Only a checked endpoint changes
the ledger or the starting fields. Restore full pairs, permission
and cumulative work after a stop. Keep the virgin sign, tied-row
and bracket limits. Locate from the immutable old state. Never
silently accept a failed trial or replace a sign by zero.

## Audit of earlier restrictions

* experiment.Run and time_paths.PathRun require one permission,
  two particular ties, a single birth and a terminal count of 260.
  Reuse Coupled.trial and evolution.locate with dynamic incidence.
  Preserve the old entry bounds and each rejected trial and bracket.
* timing_audit.Observer and audit_tr.Sensitivity use selected rays,
  four tip rows and fixed output extents. The old Observer remains
  valid for the pre-extension fixed replay only. On continuation
  use the full uncondensed check_pair and recompute cohort widths,
  movement and margins on all rows. Preserve relative margin failures
  even when the absolute KKT test passes.
* states.py and verify.py describe old archive formats and fixed
  sample counts. Use their readers only for the original checkpoint.
  Derive the continuation data from current identities. The ASPECT
  overlay changes the time bound to the original ramp end, keeps
  separate bracket records and reports the imported work. It makes
  no changes to the equations, entry search, convergence or tolerance.

## Sequence

1. Verify both archives and original strict exits. Run the unchanged
   regeneration check. Report exact time equality independently from
   replay on the archive clocks. Reuse each solver's own checkpoint.
   Prove a split restart, including work and the obligation to form.
2. From each nominal incoming history use blocks of 50 ns, first to
   5.80 µs and then to 6.00 µs if stable. Begin with 32 equal steps
   per block and an independent 64-step placement split at the coarse
   internal times. The fine endpoints observe both coarse stages.
   Also carry the shifted 20C.7 input on the latter clocks. For the
   first material change distinguish the influence of the starting
   state and timestep placement by additional matched trials.
3. Keep the original absolute 1e−8 m/s and 822 Pa scores, mixed and
   tighter rate allowances on the original seed only, transfer and
   timing checks, exact movement comparisons on common grids, two-way
   substitutions, matched growth and fully held margins across grids.
   Diagnose smooth-step errors separately from events. Use bounded
   local refinement around the consequential observation. Extend only
   while informative up to 8 µs. Preserve every early stop and its
   limiting equation. Reserve resources for ASPECT and reviews.
