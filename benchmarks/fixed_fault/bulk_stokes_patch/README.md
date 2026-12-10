# Mature bulk Stokes patch

The mature observer exports physical momentum and continuity rows on the unit square, prescribed boundary reactions, a directional derivative, endpoint DG stresses and a Q8 finite-band projection. The uniform and graded profiles use identical wall motion. The checker builds its own tensor-product quadrature and tests the rows in Pa m and m²/s.

```sh
python3 run.py "$aspect" "$plugin" "$work" --ranks 1 2
```

Revision `9299265e07d9fa5aa887342dbc34794657e27db2` retains the original two-formulation experiment, input decks, cost comparison and plots. The historical measurements are recorded in `refactoring/phase-field-fault/results/bulk-stokes-patch/README.md`.

The uniform patch’s accepted-stress check currently fails after the outgoing DG half-step. At 25 ms the lower-left xx coefficient differs from the untransported Maxwell prediction by −1.22e−9 Pa on both the reviewed build and the candidate. See the retirement report for the inlet control.
