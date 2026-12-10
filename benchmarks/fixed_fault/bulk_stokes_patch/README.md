# Mature bulk Stokes patch

The mature observer exports physical momentum and continuity rows on the unit square, prescribed boundary reactions, a directional derivative, endpoint DG stresses and a Q8 finite-band projection. The uniform and graded profiles use identical wall motion. The checker builds its own tensor-product quadrature and tests the rows in Pa m and m²/s.

```sh
python3 run.py "$aspect" "$plugin" "$work" --ranks 1 2
```

Revision `9299265e07d9fa5aa887342dbc34794657e27db2` retains the original two-formulation experiment, input decks, cost comparison and plots. The historical measurements are recorded in `refactoring/phase-field-fault/results/bulk-stokes-patch/README.md`.

The observer samples the actual recovered DG stress at the end of mechanics and the published coefficients after outgoing transport. The checker predicts the two stages separately. Its outgoing reference uses the accepted horizontal shear velocity, the prescribed inlet tensor and a Cartesian strong-form DGQ2 operator with SSPRK3. A second uniform run adds 1 Pa to inlet xx strictly after 12.5 ms. At 25 ms the upper-left published coefficient increases by 0.02988 Pa while recovery is invariant.
