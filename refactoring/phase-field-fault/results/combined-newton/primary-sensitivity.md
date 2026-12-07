## Accepted states at matched clocks

The table gives the first failure in the shipped comparison order for each run from initial conditions. The signed difference is the final combined Newton executable (SHA-256 prefix `9de51933`) minus Increment 1 (`8b329b12`). UMFPACK and FGMRES use the same input and two MPI ranks. All listed values are from published endpoints.

| Input and endpoint | Backend | First differing physical row | Difference | Allowed |
|---|---|---|---:|---:|
| Seed, 10 ms | Both | Native zz stress, cell `0_0:`, quadrature point 29 | −2.635e−6 Pa | 1.103e−6 Pa |
| Loaded mesh, 5 ms | UMFPACK | Prospective angle of section 16 | −1.810e−7 rad | 1.485e−7 rad |
| Loaded mesh, 5 ms | FGMRES | DG xx stress, cell `25_0:`, local coefficient 8 | +3.423e−7 Pa | 2.908e−7 Pa |
| Granite, 7.5 µs | UMFPACK | DG xx stress, cell `0_1:0`, local coefficient 1 | −3.487e−9 Pa | 1.041e−10 Pa |
| Granite, 7.5 µs | FGMRES | Same granite coefficient | +2.855e−9 Pa | 1.041e−10 Pa |

On the seed, the direct/FGMRES comparison passed for each algorithm through 15 ms. On the loaded mesh, the original cross-backend failure on section 14 at 5 ms (1.566e−7 rad difference, 1.490e−7 rad allowance) passed with combined Newton (−5.294e−8 rad). Its first cross-backend failure moved to DG xx stress on `25_0:`, coefficient 5 (+1.562e−7 Pa versus 1.542e−7 Pa). In granite the same DG coefficient failed with both algorithms. The cross-backend difference changed from −4.680e−8 to −4.046e−8 Pa.

**Shared remeshed parent.** All four runs restored the same 5 ms Increment 1 direct checkpoint. At 10 ms both like-backend comparisons first failed on DG xx stress, cell `0_1:2`, coefficient 8 (−5.2373e−8 Pa direct and −5.2365e−8 Pa distributed, allowance 1.4517e−9 Pa). The largest native xx difference for FGMRES within this cell was +7.772e−8 Pa at point 71, below its 1.472e−6 Pa allowance. Each algorithm passed the full cross-backend comparison through 15 ms.

**Halving the timestep.** The CSV follows fixed global row identities at matched endpoints with FGMRES. The values below are combined minus Increment 1.

- **Seed, 10 ms.** For 5, 2.5 and 1.25 ms steps, native zz on `0_0:` point 29 differed by −2.635e−6, −1.572e−5 and −1.337e−7 Pa. The finest pair passed its 1.295e−6 Pa allowance. The Increment 1 stress itself rose from 1.02766 to 2.47569 to 2.94563 Pa. Both algorithms chose approximately −0.147868 rad on section 8 for the coarse step and exactly zero for both finer steps. All nine formation flags agreed. This identifies a shared timestep-dependent plane choice.
- **Loaded mesh, 5 ms.** At 5 and 2.5 ms steps, section 14 differed by −1.383e−7 and −1.319e−8 rad. DG xx on `25_0:` coefficient 8 differed by +3.423e−7 and −2.353e−5 Pa. The reference coefficient moved by −0.04843 Pa. Both policies published the same 32 cell identities at both resolutions before refinement to 77 cells. At 1.25 ms both failed the native-slip certificate before publishing step 1. Increment 1 recovered −4.655e−21 m/s against a +2.537e−20 m/s root on strip 3. Combined Newton recovered −1.983e−20 against +2.588e−20 m/s on strip 4. Both lost the sign of the nonzero root within their inventory roundoff budgets (3.615e−18 and 5.049e−18 m/s).
- **Granite, 7.5 µs.** For 7.5, 3.75 and 1.875 µs steps, the first failing DG xx coefficient differed by +2.855e−9, +6.518e−8 and −7.588e−8 Pa, all exceeding its approximately 1.041e−10 Pa allowance. Native xx on point 23 in the same cell differed by −2.915e−8, −1.142e−7 and +1.242e−7 Pa, within its 1.002e−6 Pa allowance. The two policies produced identical section angles and the same 36 formed sections at all three resolutions. The DG differences do not decrease monotonically under refinement.

The comparison order, budgets and physical row keys come from

```text
benchmarks/growing_fault/check_midpoint_solvers.py
```

Regenerate the table from the retained runs with

```bash
python3 -B build-combined-newton/primary_sensitivity.py build-combined-newton-final
```

The extractor reads Increment 1 refinement outputs from the original verification tree and all combined outputs from the final tree. Complete commands and inputs for the primary comparisons, common-parent replay, half/quarter timestep series and seed continuation to 10 ms are under

```text
build-combined-newton-final/verify.py
build-combined-newton-final/common_parent.py
build-combined-newton-final/accuracy.py
build-combined-newton-final/seed_10ms.py
build-combined-newton/refinement
build-combined-newton-final/refinement
```
