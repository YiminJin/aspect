# Stage 20C.1 · Curved sections on a fixed ASPECT mesh

**Use Q6 on vertex-split bend panels, Q8 on horizontal panels and Q4
on each crossed normal span** for these spatial tests. This is the
least expensive tested rule passing both meshes and both bend directions.
The plugin runs at initialization. No damage, time step, curve choice
or material history is involved.

| Question | Verdict | Evidence |
|---|---|---|
| Geometry | Pass for the three certified graphs | J ≥ 0.5953518753. Maximum relative cell area and basis mass errors 2.69e-14 and 1.15e-13. A folded chart was rejected. |
| FE transfer | Pass on these fields | Maximum normalized force error 5.14e-13, margin error 1.07e-12 and smooth work error 7.60e-14. No false negative rows. |
| MPI ownership | Pass on 1 and 2 ranks | Exact point occupancy and sorted keys. Maximum normalized change across all replays 1.29e-14. |
| Cost | Suitable for a spatial reference | Q6 × Q4 uses 24% fewer points than Q8 × Q4, yet requires 7.8 and 10.2 times the straight station counts. The persistent friction discretization remains open. |

## Why split at vertices

ASPECT's rising 36 × 24 case covers 0.375 m² with either rule. The
original strike panels give 16.00% worst cell area error and 336 negative
rows after excluding the outer cell ring. The first discrepant phase row is 54,
the first negative row is 68 and the first negative interior row is 387.
For row 411, cell (9,1), test (0,2), the supporting cell, mapped basis,
pointwise shear and metric checks pass to 2e-14. The strike rule samples
**1.311053 times** the exact basis mass. The mean squared projection only
changes from 0.983009 to 0.983649. The misplaced weight reverses the sign
when the true AT1 mass is retained. The direct horizontal transfer passes this
manufactured test. No coupled simulation was run.

| Rising 36 × 24 | Stations | Samples | Worst cell area error | Interior negatives | Row 411 |
|---|---:|---:|---:|---:|---:|
| Original Q8 × Q4 | 304 | 29,664 | 0.1600085 | 336 | −0.2001910526 |
| Vertex Q6 × Q4 | 2,372 | 239,568 | 2.69e-14 | 0 | +0.0851553128 |
| Vertex Q8 × Q4 | 3,104 | 313,792 | 2.69e-14 | 0 | +0.0851553128 |
| Independent Cartesian Q20 | | | | 0 | +0.0851553128 |

![Guide, clipped rays, and cell minima on the rising 36 × 24 grid](margins.png)

**Figure.** The orange guide and a subset of the actual normal sections
are shown in metres. Dots mark clipped endpoints near cell (9,1). The
common color scale shows the smallest dimensionless margin among nine
tests per cell, before and after adding vertex events at Q8 × Q4.
Labels give the specific row 411 value.

## Cost versus accuracy

One numerical thread on one MPI rank. Times are median milliseconds for
construction, FE checks, accumulation and reduction combined. Errors
are maxima over both bends on the indicated mesh. The bend order varies
while horizontal pieces retain Q8. The full tables include Q7, Q3
normal and increased Q6 normal controls.

| Mesh | Strike × normal | Stations | Samples | ms | Basis error | Force error | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| 36 × 24 | straight Q8 × Q4 | 304 | 29,184 | 21.6 | 2.74e-14 | 3.76e-14 | pass |
| | Q4 × Q4 | 1,640 | 165,344 | 104 | 7.04e-8 | 1.03e-7 | fail |
| | Q5 × Q4 | 2,006 | 202,456 | 130 | 7.57e-11 | 3.58e-10 | fail |
| | Q6 × Q4 | 2,372 | 239,568 | 148 | 1.14e-13 | 5.14e-13 | pass |
| | Q8 × Q4 | 3,104 | 313,792 | 192 | 2.84e-14 | 3.76e-14 | pass |
| 48 × 32 | straight Q8 × Q4 | 384 | 49,152 | 36.4 | 1.33e-15 | 3.35e-15 | pass |
| | Q4 × Q4 | 2,680 | 359,968 | 219 | 1.86e-8 | 3.00e-8 | fail |
| | Q5 × Q4 | 3,294 | 442,792 | 272 | 1.25e-11 | 5.92e-11 | pass |
| | Q6 × Q4 | 3,908 | 525,616 | 343 | 1.31e-14 | 5.99e-14 | pass |
| | Q8 × Q4 | 5,136 | 691,264 | 430 | 4.22e-15 | 4.87e-15 | pass |

Read the proposed guide for the operator and equations, and the working
record for exact build, run, verification and plot commands. The plan
predates the measurements. These tests cannot resolve event signs near
zero. The next question is how to represent fewer material labels while
preserving inventory, local load accuracy and conjugate work.

~~~text
refactoring/phase-field-fault/results/aspect-curved-quadrature/GUIDE.md
refactoring/phase-field-fault/results/aspect-curved-quadrature/STATUS.md
refactoring/phase-field-fault/results/aspect-curved-quadrature/PLAN.md
~~~
