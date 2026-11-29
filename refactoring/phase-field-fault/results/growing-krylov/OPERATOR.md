# Growing midpoint correction on the nine-strip seed

At the first physical attempt (5 ms), the oracle keeps the accepted native stress, cohesive strain and signed slip, the section histories and compression, the strip geometry, half-step duration and velocity/pressure prescriptions fixed. Each solve uses the same interior trial phase and bound intervals. The compact stage consists of Q2 `h*v` in m, Q1 `p/G`, and the dimensionless DG Bernstein midpoint coefficients. Native area quadrature supplies the mechanical tests and constitutive phase drive. The local DG phase operator also includes the mapped interior-face terms.

The rank-local Jacobian entries assembled by `MidpointSystem::assemble_stage` have physical block `A`, strip-force load columns `B`, and signed section derivative rows `C`. The converged signed section roots make the linearized strip row `C d + df = 0`. The physical action is `A d − B (C d)`. The positive search replaces the physical phase test rows with the SIPG stiffness plus mass. Momentum retains its phase and strip couplings. Each matrix uses the same wall constraints, pressure datum and obstacle bounds as the nonlinear solve.

The small benchmark explicitly assembles the bordered matrix from all local entries. It applies the last rows in global-index order and compares the result against `MidpointKrylov::apply`. A second check differences independently evaluated nonlinear residuals, with only free phase coefficients on rank zero perturbed at ±1e−4 times the test direction. With two ranks, displacement test 185 on rank one lies outside the cells supporting that perturbation. Its nonzero response passes through the strip roots. Strip 5 contributes 3.59830e−10 of the total 6.01887e−10 in scaled row units. The maximum absolute centered-difference error over these remote mechanical tests is 1.37e−16. Omitting the strip response would give zero on every one of these rows.

For each matrix the benchmark manufactures a linear residual by multiplying the bordered reference by a known correction and adding a negative upper-bound gradient to one phase row. The first phase coefficient starts on its lower bound and must release. The next starts strictly interior and must bind at the upper limit. All other free gradients must vanish. The benchmark sends this residual to the selected production obstacle solver, then independently evaluates the corrected free gradient, the upper-bound multiplier divided by its mass, the remaining gap on the released coefficient and the worst bound violation. Both bound changes require three working-set passes in the direct oracle.

## Replay

Run from the worktree root using an empty output destination. The benchmark plugin is compiled against the same Release sources as the executable. Each MPI process uses one numerical thread.

```sh
cmake -S benchmarks/growing_fault -B build-growing-krylov/operator/plugin -DAspect_DIR="$PWD/build-6b/release"
cmake --build build-growing-krylov/operator/plugin -j1
python3 benchmarks/growing_fault/check_midpoint_correction.py \
  build-6b/release/aspect build-growing-krylov/operator/plugin/libgrowing_fault_checks.release.so \
  build-growing-krylov/operator/replay
```

The run also exercises the existing mixed-, velocity- and phase-direction tests and the independent deviatoric stress work pairing. The ordinary first accepted solution follows the manufactured checks. The manufactured residual is local to the observer.

## Final measured errors

Each row uses the identical nine-strip parent and the phase bind/release described above. Errors are maximum absolute differences in the production stage units. The centered-difference column is the relative physical residual error at epsilon 1e−4. The positive search metric has its own assembled direct reference.

| MPI ranks | Correction solver | Matrix | Action error against border | Centered difference | Correction error | Free gradient |
|---:|---|---|---:|---:|---:|---:|
| 1 | direct | physical | 1.39e−17 | 5.46e−11 | 1.45e−16 | 2.60e−18 |
| 1 | direct | positive | 1.39e−17 | — | 2.69e−17 | 2.60e−18 |
| 1 | Krylov | physical | 1.39e−17 | 5.46e−11 | 6.08e−15 | 4.62e−17 |
| 1 | Krylov | positive | 1.39e−17 | — | 4.53e−15 | 2.70e−17 |
| 2 | direct | physical | 1.39e−17 | 6.61e−11 | 1.48e−16 | 2.60e−18 |
| 2 | direct | positive | 6.94e−18 | — | 2.77e−17 | 1.73e−18 |
| 2 | Krylov | physical | 1.39e−17 | 6.61e−11 | 2.98e−15 | 3.43e−17 |
| 2 | Krylov | positive | 6.94e−18 | — | 3.93e−15 | 5.18e−17 |

All eight corrections bound the second row at its upper limit, with gradient/mass −0.05, and release the first row by 0.0203589838486 above its lower limit. All eight have zero measured infeasibility. Over three active-set passes the two-rank Krylov physical correction took 2,381 linear iterations and its largest true relative linear residual was 5.52e−13. The positive correction took 713 iterations and its largest residual was 1.50e−13. The acceptance threshold was 8e−13 in both cases.

The final installed run used the command above with `build-growing-krylov/install/bin/aspect` and destination `build-growing-krylov/operator/final-rounding`. The executable SHA-256 was `8080953439d774832cb6830b4a3e8b983ac4e1b880fe1752f609190985549654`. The earlier diagonal-preconditioner and ILU measurements below were retained separately.

## Earlier preconditioner measurements

- Diagonal phase scaling matched the matrix action but failed the first physical working-set solve. The true relative residual was 2.79716e−6 on one rank and 5.15686e−6 on two ranks, versus the 8e−13 acceptance threshold. Logs are in `build-growing-krylov/operator/qualification` and `build-growing-krylov/operator/qualification-mpi`.
- The free-phase SIPG-plus-mass ILU(2) reduced the one-rank physical and positive correction errors to 2.53e−13 and 3.52e−13. On two ranks the first physical solve passed, then the second working-set pass stopped at 2.25618e−4. Logs are in `build-growing-krylov/operator/phase-ilu-serial` and `build-growing-krylov/operator/phase-ilu-mpi`. All failures went through the configured nonlinear failure policy.

## Where the direct remesh comparison first differed

A two-rank observer replayed the initial direct solve up to and through its first plane choice, using each binary’s own midpoint assembly and UMFPACK. At this stage all 32 cells are still unrefined. The pre-change writer and the first distributed-storage implementation had identical accepted native point geometry and phase on all 6,408 integration points, all 639 bounds, masses and lifted stage coefficients, and the complete continuity-projected predictor. At the first physical assembly all 18 signed roots (including resistance and slope) and all 19,582 native Jacobian entries per rank also matched exactly.

The first difference was the residual assembled on that common state. Its largest difference was 2.22e−16 at DG phase row 413, from 0.16366714961857450 to 0.16366714961857473. The largest velocity-row difference was 5.51e−20 and the largest pressure-row difference 4.26e−23. The first UMFPACK update differed by 3.52e−15 in scaled pressure row 333. The first direction decision, at nonlinear iteration 3, differed by up to 3.97e−8 rad in strip 15. At 5 ms the largest angle difference was 1.08e−7 rad in strip 14 before the first mesh change.

A separate contraction held the same shape values, native responses and strip roots fixed. Adding a rounded stiffness product to the phase residual reproduced all 288 new phase rows exactly. Fusing the product and accumulation reproduced all 288 historical phase rows exactly. Fusing the native quadrature-weighted contribution reproduced all 45 historical pressure rows. Rounding that product separately reproduced all 45 new pressure rows. Thus a moved floating-point rounding boundary in residual assembly precedes both LU and plane selection. The scratch inputs, rank-specific contributions and full vectors are under `build-growing-krylov/operator/preturn`.

The two explicit fused accumulations restored **every** residual, Jacobian, correction and trial field through the first direction decision at iteration 3. With those inputs identical the intermediate executable still chose an angle 2.61e−8 rad different on strip 13. Gathering the cell's independent stage coefficients in local shape order before evaluating its quadrature points then restored every captured selector call and all nine iterations at 5 ms, including every tested row of both rank-local Jacobians. The local gather uses one cell of storage. It leaves the angular search and material score intact. The resulting direct 32→77-cell remesh trajectory through 15 ms reproduced all accepted native field and section values exactly. Across all three energy ledgers the maximum absolute difference was 1.87e−14 J/m.

### Reproduce the pre-turn comparison

The retired numeric writer reports `faea95bb1`. Its production headers and sources match the `a58cd87ef` baseline. Its executable SHA-256 is `336239682179167dfb7789dc3cf9c35389b44db129a1b7f61ddbc4c47bdbd7fe`. Each capture compiles its small observer against the specified SDK, loads the matching remesh plugin and runs the same loaded-remesh input through the first physical step. With the final candidate, the strict comparison should report zero differences in every captured production quantity. Fused/split arithmetic controls are written to separate `r0-FMA-*.csv` files. Bit 0 of the file number selects fused stiffness accumulation, and bit 1 selects fused native quadrature accumulation.

```sh
probe=refactoring/phase-field-fault/results/growing-krylov/preturn/trace.py
work=build-growing-krylov/operator
old=build-unified-stress/install
current=build-growing-krylov/install
python3 "$probe" capture "$old/bin/aspect" "$old/lib/cmake/Aspect" \
  build-growing-krylov/previous-plugin/libgrowing_fault_checks.release.so "$work/documented-old" --api legacy
python3 "$probe" capture "$current/bin/aspect" "$current/lib/cmake/Aspect" \
  "$work/plugin/libgrowing_fault_checks.release.so" "$work/documented-current" --api distributed
python3 "$probe" compare "$work/documented-old" "$work/documented-current" --identical
```

To reproduce the intermediate discrepancy locally, substitute the retained `build-growing-krylov/operator/preturn/pre-fma` executable (SHA-256 `761ce36e89408673e0740af21ca0cde1abf75fa34c01381604a606d604d02d20`) for the current binary in the capture command, retaining the distributed SDK and a fresh destination. Alternatively, apply `before-contraction.patch` in a separate checkout of the tested revision and build and install it in its own prefix. This patch removes just the two explicit fused accumulations and the cell-local gather. Run the same capture with that installation and compare without `--identical` to inspect the discrepant rows.

### Fresh starts using the final direct and Krylov solvers

Use the same two-rank fixture with the installed executable and SDK above. Each backend starts from its own identical initial conditions. The small observer gathers the distributed vector by its authoritative owner for output.

```sh
python3 "$probe" capture "$current/bin/aspect" "$current/lib/cmake/Aspect" \
  "$work/plugin/libgrowing_fault_checks.release.so" "$work/documented-krylov" \
  --api distributed --solver 'distributed Krylov'
python3 "$probe" compare "$work/documented-current" "$work/documented-krylov" \
  > "$work/documented-backend-trace.csv"
```

All 6,408 native point records and all 639 initial coefficients, bounds and masses agree exactly. The first observed difference is at the **return from the continuity projection**. This precedes the first physical midpoint residual and the first choice of a new strip angle. On this projection FGMRES took 97 iterations and attained a true relative residual of 1.66e−13 against 8e−13. Differences below are Krylov minus direct, at the largest absolute difference in each block.

| Measurement | Row | Direct | Krylov | Difference |
|---|---:|---:|---:|---:|
| Projected `h*v` (m) | 167 | 3.2780471832462551e−7 | 3.2780471832325051e−7 | −1.3750e−18 |
| Projected `p/G` | 324 | 0.0015825104029507523 | 0.0015825104029509097 | +1.5743e−16 |
| Projected phase | all 288 | | | 0 |
| First coupled correction, `h*v` (m) | 179 | −1.1033904567641912e−6 | −1.1033904570768326e−6 | −3.1264e−16 |
| First coupled correction, `p/G` | 333 | −0.0006882969499953437 | −0.0006882969499828075 | +1.2536e−14 |
| First coupled correction, phase | 586 | 0.045599169917889586 | 0.045599169917890224 | +6.3838e−16 |

The 18 incoming strip angles match. The following values for strip 14 track the first failed accepted-angle check, before any cell is refined.

| Midpoint iteration | Direct angle (rad) | Krylov angle (rad) | Difference (rad) |
|---:|---:|---:|---:|
| 3 | −0.48552394655569675 | −0.48552396240755047 | −1.58519e−8 |
| 5 | −0.49046999177455908 | −0.49046995650228548 | +3.52723e−8 |
| 7 | −0.49047549772989707 | −0.49047534117701597 | +1.56553e−7 |
| 8, accepted | −0.49047549772989707 | −0.49047534117701597 | +1.56553e−7 |

At 5 ms both captured final angles reproduce the respective independently run physical trajectory. The angle difference exceeds the frozen 1.49048e−7 rad allowance by 7.51e−9 rad. Later stresses and the separate common-parent restart comparison are recorded in REFINED.md. The trace localizes the first field difference to the continuity projection; it does not identify an individual multiply or MPI sum inside the projection as its source.
