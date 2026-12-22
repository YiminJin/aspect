# Decisions · 22 December 2026 UTC

* 03:39. Branch experiment/20c10-curved-hold based on 5feebe184.
  The task SHA-256 is b9fb43730dda7b0878db35ab18197d31063f0bcb775ad04546ffe13797336283.
  The previous temporary build was absent. Start a single-job
  private Release build while checking all 20C.9 records on disk.
* 03:44. Reproduced 21,356 archived stages, 16 fixed-clock suffix
  stages, 16,254 shared observations, prior negative exits and
  the figure. Begin the hold with 32 uniform and 64 nested pairs
  to 8.05 µs. Use each history's own full endpoint. Separate wall
  velocity in the physical replay from the simulator harness.
* 03:45. The first 32 hold pairs have zero wall work at both stages.
  Attempt an independently minimized 48 × 32 case before extending
  the main histories. Use a matching preparation schedule to
  separate mesh, clock and quadrature effects.
