# Stage 19D · Forming material sections as the guide loads

**Yes on this prescribed, mapped grid.** Starting at the relaxed disk,
on-demand construction preserved the full-guide solution at both physical
stages of all 577 accepted steps. The two continuations used their own
common 28 µs pair. Both tips passed at 2.25ℓ with newly formed material.
No future field, permission or event time was supplied. The first use
of the entire guide is the initial bulk coordinate map, before disk
preparation. A guide-independent grid and a free path remain open.

| Grid 3 rising tip | First joint passage at 2.25ℓ (µs) | Station slip / interpolated slip (µm) | F / B at 40 µs (mm) |
|---|---:|---:|---:|
| Neutral left | (35.750, 35.875] | 2.204 / 2.246 | +0.889 / +0.266 |
| Neutral right | (35.750, 35.875] | 2.204 / 2.246 | −0.889 / −0.266 |
| +2 MPa left | (37.125, 37.250] | 2.998 / 3.050 | +8.762 / +8.139 |
| +2 MPa right | (36.875, 37.000] | 2.961 / 3.010 | +6.449 / +7.072 |

Both station conventions gave the same brackets. All four 2.50ℓ
observations remain censored at 40 µs. The split-flat control reached
8 µs with 0.946 µm of peak slip in a new split column.

![Clock start, first capacity and later passage](passage.png)

*The open circle marks entry into the regular provisional neighborhood.
A temporary search can visit earlier. The two times above each line
give the start of the new clock and first positive midpoint capacity.
Solid dots mark accepted joint passage. Dashed thresholds in B and C
show the connected 0.020 trace and 1 µm travel requirements. Signed
slip also had to reach 0.01 µm.*

**Recommendation.** Port the straight finite-seed update first.
The screen worked, including an isolated all-column challenge, but took
6.82 CPU seconds versus 2.37 for a preassembled vectorized full search.
Use direct intact margins where straight projection is already known.
Separate material allocation from the search optimization.

### Review order

The verification report includes the event table, independent gates,
rejected work, timing and observation limits. The map covers the next
ASPECT increment. Equations, commands and offline checks follow.

```text
refactoring/phase-field-fault/results/online-section-growth/VERIFICATION.md
refactoring/phase-field-fault/results/online-section-growth/ASPECT.md
refactoring/phase-field-fault/results/online-section-growth/EQUATIONS.md
refactoring/phase-field-fault/results/online-section-growth/RUN.md
refactoring/phase-field-fault/results/online-section-growth/verify19d.py
```

Read `Growth.decide`, `Registry`, `screen` and `proposed` for the
candidate. `campaign19d.run` coordinates independent audit and publication.
All code is private Python finite-element verification. No production edits.

```text
refactoring/phase-field-fault/results/online-section-growth/growth19d.py
refactoring/phase-field-fault/results/online-section-growth/sections19d.py
refactoring/phase-field-fault/results/online-section-growth/screen19d.py
refactoring/phase-field-fault/results/online-section-growth/material19d.py
refactoring/phase-field-fault/results/online-section-growth/campaign19d.py
refactoring/phase-field-fault/results/online-section-growth/auditor19d.py
```
