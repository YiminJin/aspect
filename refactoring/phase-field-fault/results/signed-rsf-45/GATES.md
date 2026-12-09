# Prescribed straight cohesive curve, signed RSF

The independent Cartesian spline integral and consistent line mass determine the four free reference speeds. Integrate the regularized law in material arclength, splitting each segment at every speed zero. The reference uses 40 and 56 Gauss points per smooth interval. Production uses four panels of eight Gauss points per element, with 96 persistent station identities. The strain and stress initializers use the reference projected traction. All four speeds and all four tractions are solved during mechanics.

| Gate | Budget |
|---|---|
| Reference refinement, coefficient and step work | 1e−5 Pa and 1e−9 J/m |
| Fixed rule against refined at analytic speeds | 0.25 Pa and 1e−5 J/m |
| Every signed free speed and projected force | Correct sign and 0.5% stationary, 2% moving |
| Four kinematic and four resistance rows | 1e−9 of the respective maximum analytic row scale |
| Parent-based station age, midpoint and endpoint | 1e−11 s + 1e−10 relative |
| Centered differences, signed curve and condensed bulk tangent | 1e−6 on two adjacent resolved steps for the curve, 1e−7 for bulk |
| Discrete work identity and refined actual-speed work | 1e−10 and 1e−5 J/m |
| Work at the reference load | 0.5% stationary total, 1% each sign interval, 2% moving total |
| Rigid knot slip term, Maxwell term, assembled force | 2% of the analytic slip term |
| Stress, finite Maxwell relaxation, geometric clocks, publication and repeat | Stage B budgets, including 600 Pa maximum and 200 Pa support RMS |

Continuum plus-load force coefficients are −1235.938365, +2300.519793, −1103.916315 and −1094.431693 Pa. Step work is 0.361798778 J/m, including 0.040221178 J/m damping. Positive and negative intervals contribute 0.231652390 and 0.130146388 J/m. The mirror reverses all rates, resolved shears and forces while preserving the material ages. The collocation control gives 0.282732033 J/m. Substituting incoming age changes a coefficient by 24.50625 Pa. The offline frozen-age derivative control uses the same signed nonsymmetric perturbation as the production comparison.

Run both stationary rank layouts, the serial mirror and repeat first. A persistent stationary failure blocks moving RSF. If the moving case fails, substitute all three exact incoming fields together on the same receivers and keep the law, ages, geometry, pressure and production rule fixed.
