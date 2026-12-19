# Stage 20A · first finite-seed growth in ASPECT

**Pass for the specified straight guide through 8 µs.** Two previously
intact columns on each side form and carry signed slip. The ordinary
C++ Simulator computes both entries from the phase reactions. The
example supplies the direction, disk and loading. No reference data
enter the simulation.

| Step | Physical time (µs) | Accepted change | Formed stations |
|---|---|---|---|
| 0 | 0 | AT1 relaxation, columns 14–21 | 64 |
| 88 | 5.736849293057 | Grant 13 and 22 | 64 |
| 89 | 5.750000 | Form both split columns | 96 |
| 105 | 7.742235149693 | Grant 12 and 23 | 96 |
| 106 | 7.750000 | Form both ordinary columns | 112 |
| 108 | 8.000000 | Twelve columns, no pending grants | 112 |

| Right / left IDs | Absolute x / ℓ | Right slip (µm) | Left slip (µm) |
|---|---|---|---|
| 184 / 119 | 1.336642512 | 0.945580140 | 0.945580140 |
| 192 / 111 | 1.503309179 | 0.304946948 | 0.304946948 |
| 200 / 103 | 1.673285024 | 0.012649665 | 0.012649665 |

![Formation, signed tip slip and the two-dimensional damage field](activation.png)

**Figure 1.** Red dashed lines mark the computed permission times.
The count increases on the following accepted step. Right-hand lines
and open left-hand markers overlap to plotting precision. Colors locate
the station pairs in the central part of the box. The image evaluates
both DG traces cell by cell with a cube-root color scale to expose
low damage. The slip curves begin at formation. RUN.md gives the command.

* **Verified.** All 216 direct equilibria, 32 replay equilibria,
  both Jacobians, both four-row grants, force and energy balances,
  changed ownership, cold restart and forced rejection pass. The
  maximum common-time slip difference is $5.44\,10^{-20}$ m or less.
  The minimum C is $1.44421\,10^{-49}$ m/Pa. Interpreting that first
  positive capacity as measurable propagation would overstate the result.
  Slip becomes measurable in later increments.
* **Partial.** Full ramp qualification uses one direct rank. Two-rank
  distributed Krylov covers both entry windows through measurable slip.
  Arithmetic changes can exchange a near-zero increment between adjacent
  traces. The 28 direct mask differences disappear by steps 91 and 108.
  Stored masks reload exactly.
* **Failed and retained.** A pilot with a cap exactly equal to the
  nominal interval generated roundoff timesteps and later failed the
  prescribed linear tolerance. Six CTest comparisons fail identically
  on the clean pre-growth and current builds. All fault controls pass.
  VERIFICATION.md gives the individual diagnoses and the qualification
  boundary.

The ordinary deck took 487 s. The checkpoint-heavy run took 507 s,
including 110 attempts, 15 extra localization pairs, 536 Newton
corrections and 608 full prescribed-row solves. Direct and Krylov
residual tolerances are unchanged. Stop here for scientific review.
Longer propagation, refinement, moving or curved integration, autonomous
direction, AMR and application runs remain open.

## Review order

Start with the example, then the accepted pair and coupled stage solve.

```text
benchmarks/growing_fault/finite_seed/seed.prm
benchmarks/growing_fault/finite_seed/README.md
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/simulator/solver/stationary_growth.cc
refactoring/phase-field-fault/results/aspect-first-growth/EQUATIONS.md
refactoring/phase-field-fault/results/aspect-first-growth/VERIFICATION.md
refactoring/phase-field-fault/results/aspect-first-growth/RUN.md
```

The data directory includes events, physical extrema, worst error
locations, both increments and reactions at each changed mask, slip
trajectories, balances, costs, compressed logs and retained native hashes.
The original plan and the independent checkers are in this directory.
The retained native calculations occupy the ignored run root.

```text
build-20a-31f9811d5
```
