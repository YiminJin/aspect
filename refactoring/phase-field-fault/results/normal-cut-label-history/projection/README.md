# What failed in the continuity projection

All 13 interrupted Stage 12B continuations had a weak divergence at roundoff before projection. The ratio of the logged full Q1 norm to the independently integrated unsigned scale ranges from 2.09×10⁻¹⁷ to 5.04×10⁻¹⁷. The existing continuity diagnostic compares against 64 ε ≈ 1.42×10⁻¹⁴. On the direct path the auxiliary linear solve runs even when that diagnostic passes. After three residual polishes its relative error exceeded the unchanged 8×10⁻¹³ gate in every failed attempt. No physical Newton correction was attempted in the interrupted step.

## Equations, scale and datum

The prior accepted Q2 midpoint field supplies z = h u in m. These continuations have unchanged, binary-exact step lengths. Reconstructing u and multiplying by the next h preserves z. The wall has zero displacement. The old pressure is shifted to the prescribed datum. Neither the fault law nor its history enters this correction.

In `restore_continuity`, K integrates 2 ε(v) : ε(z) for the full symmetric gradient with B = 1. This follows from restoring div(v) div(z)/3 to the three-dimensional deviatoric product. D integrates −p div(z) for Q1 tests p. The auxiliary free matrix is

```text
[K  Dᵀ] [δz  ]   [ 0  ]
[D  0 ] [δp/G] = [−D z]
```

There are 930 free Q2 velocity coefficients and 152 independent Q1 pressure coefficients. All 13 exported fields have one zero pressure coefficient at the bottom left corner. Rows and columns for fixed wall increments and the pressure datum are eliminated. The withheld pressure row remains in the diagnostic. With all increments on constrained rows zero, the three-scale denominator in `check_condensed_residual` reduces to the free pressure norm ‖(D z)free‖₂ in m². The numerator combines velocity residuals in m and continuity residuals in m² numerically in the original SI scaling. Giving their combined norm units of m² would obscure this difference.

The old logs give the full norm including the datum. Thus multiplying that value by the final linear relative residual gives an upper bound on the numerical residual norm. The bounds in `parents.csv` include slack for the six significant figures in each old log. They are at most 1.535×10⁻³³. The independently reintegrated free norm cannot substitute for the actual solver denominator because the integrals suffer cancellation at machine precision.

## Independent checks

`condition.py` verifies the hashes of the last accepted exports. The two saved 0.25 s parents are read directly from the compressed bundles. The other eleven are checked when the original scratch directory is available. The script builds D from exact 1-D moments, applies it to the exported binary64 coefficients in rational arithmetic and rounds only the finished rows. It checks the matrix against Q5 × Q5 Gauss quadrature. It independently integrates the unsigned scale at the corresponding native Q4 × Q4 or Q8 × Q4 points, with agreement to printed precision.

| Scale (MPa) | Full norm in log (m²) | Exact full (m²) | Exact free (m²) | Exact withheld row (m²) |
|---|---:|---:|---:|---:|
|55|1.34951e−21|1.36354e−21|6.03807e−22|−1.22257e−21|
|110|1.05276e−21|1.32539e−21|1.25522e−21|+4.25556e−22|

The exact and logged norms differ by much less than one machine epsilon times the unsigned scale. The gauge can account for a substantial part of the norm. A subtraction involving rounded norms can lose the very scale being audited.

For the conditioning diagnostic, K uses Q5 × Q5 quadrature. The 2-norm condition numbers of the unscaled free saddle matrix and its pressure Schur complement D K⁻¹ Dᵀ are 3.36818×10⁷ and 4,300 with the corner datum. For comparison, projecting pressure coefficients onto the Euclidean orthogonal complement of the constant vector gives 2.57420×10⁵ and 32.86. See `conditioning.csv`. These are coordinate-dependent sensitivity indicators. The comparison makes no change to the gauge, test or matrix used in the Simulator.

As a discriminating operator control, impose boundary z = (10⁻⁶ x, 0). Its net flux is +5×10⁻⁷ m². Even after a free-row projection achieves a 1.15×10⁻¹⁹ m² free continuity norm, the withheld row remains −5×10⁻⁷ m², as required by the divergence theorem. See `incompatible.csv`. An all-zero velocity guess is feasible only for this fixture's homogeneous wall data. Always preserve the datum and inspect the boundary before using that guess.

## Reproduction

Run from the checkout root with a fresh output directory. Omitting `--runs` repeats the two archived parent checks and all matrix and flux controls.

```bash
g=refactoring/phase-field-fault/results/normal-cut-label-history/projection
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 "$g/condition.py" /tmp/rf12c-projection-fresh --runs /tmp/rf12b-7fe33af2d/candidate
```
