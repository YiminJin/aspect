# Cost and physical verification

All cases are local and single-threaded, including BLAS,
deal.II and the independent FE calculations. Each private ASPECT
invocation uses one MPI rank. There were at most two simultaneous
computing jobs including numerical analysis. The permitted
interval runs from 20:30:03 UTC on 22 December 2026 to 00:30:03
on 23 December. The UTC records for the different processes
overlap. Adding solver times does not give elapsed campaign time.

## New work only

A step counts one physically verified endpoint, including a
permission low if accepted. The underlying pair count includes
repeated requests, failed iterations, local searches, witness
replays and forced rejections. A pair can terminate at g.
Limits count exhausted Newton calls, including any on a retry.
Denials count proposals rejected by a virgin sign, including
those followed by successful localization. Each such denial
replaces that proposal with one accepted low. The probe count
includes its low and high solves and their repeat checks.
The range of accepted durations is in ns. Times are per group
in seconds. Numbers of solves, direct factorizations and
reporting intervals are deliberately separate.

| Group | Steps | Δt (ns) | Pair calls | Limits | Denials | Probes | Factors | Seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 39 to 40 µs parent | 9 | 30.148–125 | 17 | 0 | 1 | 8 | 106 | 89.0 | 1,008,416 |
| Scalar pilots | 1 | 20.711 | 6 | 5 | 0 | 0 | 459 | 307.5 | 1,050,076 |
| Interrupted regular prefix | 7 | 21.447–42.893 | 8 | 1 | 0 | 0 | 179 | 145.4 | 1,002,960 |
| Five windows, excluding that prefix | 46 | 21.447–125 | 49 | 3 | 0 | 0 | 1,006 | 861.1 | 1,040,092 |
| Three original early recoveries | 3 | 20.711–50 | 7 | 4 | 0 | 0 | 358 | 141.5 | 1,761,212 |
| Incoming starts | 5 | 21.447–51.777 | 15 | 10 | 0 | 0 | 972 | 555.5 | 1,761,680 |
| Reverse brackets | 6 | 20.711–51.777 | 13 | 7 | 0 | 0 | 671 | 400.0 | 1,755,768 |
| Seed with competing rows | 1 | 20.711 | 3 | 2 | 0 | 0 | 185 | 40.9 | 909,340 |
| Neighboring alternative starts | 4 | 20.711–125 | 6 | 2 | 0 | 0 | 384 | 152.6 | 1,758,496 |
| Cold neighbors | 4 | 20.711–125 | 4 | 0 | 0 | 0 | 52 | 34.4 | 1,769,076 |
| Discard shorter proposals | 4 | 20.711–125 | 8 | 0 | 0 | 0 | 98 | 66.3 | 1,767,468 |
| Discard full recoveries | 2 | 21.447–29.289 | 10 | 6 | 0 | 0 | 572 | 347.5 | 1,760,932 |
| Five continuations to 44 µs | 145 | 1.201–125 | 240 | 0 | 10 | 95 | 1,493 | 1,707.3 | 1,126,032 |
| 48 × 32 nominal, 13–44 µs | 277 | 4.026–125 | 470 | 0 | 21 | 193 | 3,435 | 5,907.0 | 1,993,228 |
| 48 × 32 nested, 13–44 µs | 533 | 3.353–73.223 | 701 | 2 | 21 | 166 | 4,475 | 8,282.6 | 1,995,308 |
| Private ASPECT, from 31 µs | 31 | 0.167–125 | 56 | 0 | 3 | see below | 436 | 976.0 | 1,029,840 |

For FE groups the excess of pair calls over steps is the
sum of the probes, limits and intentional discards (four
short and two full). The FE code uses a direct mixed
factorization. Each constrained correction, refactorization
at an obstacle crossing and factorization to produce a seed
is counted. There is no Krylov iteration. For example, the
five completed windows include 35 scalar probes and 46 step
length tests. Their 22 seed factorizations are included above.
The failed scalar-only late pilots alone cost 367 factors
and 286.6 s. The failed incoming predictor adds 187 and
40.7 s. Replaying an earlier failure after the recorder
exception is also charged. No discarded proposal adds to
the accepted energy history.

The 48 × 32 nominal history averages 190.5 s per physical µs
after 13 µs. Its cost rises from 147.0 s/µs between 13 and 39 µs
to 416.9 s/µs between 39 and 44 µs. The nested history to
39 µs takes 5,313.7 s, or 204.4 s/µs over the first of
those same intervals. Between 39 and 44 µs it takes 593.8 s/µs,
including both failures on the request to 43.698223 µs. Over
13–44 µs the nested average is 267.2 s/µs. Its final block
consists of 11 accepted steps before the limit and 6 on the
resumed clock. The first part cost 215 factors, 92 of them
on the failed request. The second cost 178, including the
92-factor cold repeat. Each of the 533 accepted pairs is
counted once.

Over all groups the 81 cost records charge 14,881 direct
factorizations and 20,014.5 solver seconds. The 1,078 verified
steps include controls and replicated windows. These are direct machine measurements
at the specified discretizations. The continuing absolute
rate and traction failures preclude an efficiency claim at
a prescribed local accuracy.

### The rejected native block is charged exactly once

The new private ASPECT calls report 164 + 245 + 12 Newton
corrections. The direct factor counts are 172 + 252 + 12.
The worst reported true residual is 1.17e−13. The first
two runs include 24 and 31 pair calls respectively. The
second process reported 18 steps. The verified part consists
of its first 14 steps, 27 pair calls and 221 factors. There
are 20 additional calls over the two accepted prefixes for
localization, including the denials. The four excluded pairs
cost 31 more factors. The last process is the refused cold
repeat, one pair. Thus five dumped pairs add cost but no
verified advance. The failed 35 µs output is excluded even
though the program itself exited normally.

FE timings include the experiment's live physical audits and
output during advancement. Native elapsed times measure the
program calls. The separate recorded audits for its first
block and verified prefix cost another 14.5 and 15.2 s.
Setup, independent postprocessing, repeated reassembly,
high-precision checks and packaging are outside the table.
Peak resident set is the per-process high-water mark in KiB.
A later block in the same process can inherit that peak. The
record does not sum peak memory across jobs.

### Machine-readable records

The summary directory contains costs by interval, with scalar
and line-search counts, accepted step ranges in seconds,
maximum defects and minimum margins, and their group totals.
Reassembly records give the number of stages checked again
from closed FE data. Each event has six additional checks, g
and e at the low, high and discarded longer proposal. The raw
stage, attempted-target, event and solver tables retain the
actual clocks. The original 20C.10 accuracy and cost tables
remain in the original directory. No previous compute time
is counted in this campaign.

## From simulation to the review package

The final physical pair was archived just after 00:00 UTC.
The last repeated field assembly finished at 00:06:20 and
the first complete fresh-directory check at 00:08:34. This
includes the readback of all ten histories and leaves time
inside the four-hour limit to check the final inventory.
The independent pass and packaging are measured on the
campaign clock, separately from the summed solver timings.
Subsequent inventory checks involve no physical continuation.

The isolated experiment directory uses about 1.89 GiB on
disk. Of this, 406 named local companions contain 1,631,963,994
bytes. They share disk blocks with retained scratch where
possible. The Git objects for the rest use additional space.
About 0.7 GiB of free disk remained after the local evidence
commit. No swap was in use at the final resource check.
The full simulation suite needs substantially more disk than
the read-only check. Use a fresh disk location before replay.
