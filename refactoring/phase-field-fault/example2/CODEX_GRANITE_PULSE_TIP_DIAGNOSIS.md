# Codex task — Diagnose why the right-going granite pulse faded

Use the existing Example 2 granite thread. Use the saved production fields through **step 3318 at 100.300 ms** to answer two questions separately. **Where did the seed stop transmitting rapid slip? How close did the first intact material come to developing damage?** Begin with the four-rank output in `build-granite-pulse-front/stage3-warm-from-2583/output` and the corrected `refactoring/phase-field-fault/example2/warm-release/completion/observations-complete.csv`. Preserve the production output and final checkpoint.

## 1. Locate the loss of rapid slip

Extract the signed rate histories for **strips 30–35**. Plot them with the 0.01 and 0.1 m/s thresholds, and mark the taper start and strip centres on the spatial profiles. For each strip, report its peak rate, peak time, and accumulated slip over the continuation. Give **strip 32’s actual peak rate** particular attention. Its centre at 1.015625 m lies only 0.19 mm beyond the furthest interpolated front, while the stations are 31.25 mm apart.

| Step | Physical observation |
|---|---|
| **2584** | Incoming pulse at the start of the continuation. Use an earlier pre-event frame as the baseline for stress and state changes. |
| **2914** | Closest approach of the right-hand 0.01 m/s front, at the **100.193065 ms midpoint**. The 0.1 m/s front reaches its maximum at step 2918. |
| **3133–3134** | The right branch loses its last station above 0.1 m/s. Track the two branches separately so remaining activity on the left is identified correctly. |
| **3318** | Final rate midpoint at **100.299868 ms** and accepted endpoint at **100.300000 ms**. |

## 2. Explain the drop across the taper

At steps **2584, 2914, and 3318**, compare the following across strips 30–35: initial seed phase, evolved phase, the phase-dependent weight actually used by the strip mechanics, resolved shear traction, effective normal compression, frictional resistance, and state age. Include radiation damping if it enters the implemented balance. Use the solver’s projection, units, and time level for each quantity.

Identify the first pair of neighbouring strips with a sharp rate drop. **What changed across that pair?** Show whether the taper reduced the shear loading transmitted to the fault, whether frictional resistance changed, or whether the saved fields leave those explanations unresolved. The individual traction terms matter here because the converged friction residual can be small on both a fast strip and a slow one.

## 3. Measure how close strip 36 came to growing damage

Use the existing **physical phase-residual diagnostic** on the first intact strip. Across all eligible rows and MPI ranks, find the row where increasing damage costs the least. Report its location, driving contribution, fracture cost, other assembled terms, and signed net cost in **J/m**. Explain the sign convention. If the minimizing row changes, also follow one fixed physical row so we can see how its balance evolved.

Recover that balance before closest approach, near step 2914, and at shutdown. Use any additional frames for which the tip-row tables already exist. The decisive result is **whether the cost stayed well above zero, approached zero and recovered, or was still decreasing at shutdown**. Check this against strip 36’s eligibility, its formation flag, and the phase bound ahead of the seed.

## 4. Keep recovery bounded and recommend one next experiment

Use archived diagnostic tables and native fields first. If a quantity is missing, allow **about 15 minutes total** for short diagnostic replays from copies of nearby **preceding** checkpoints. Verify the rates, phase fields, and clocks against the archive before interpreting the added diagnostics. If step 2914 cannot be reconstructed within that budget, identify the missing measurement and the nearest verified frame. The final checkpoint’s pending step 3319 belongs to a new interval.

Return **one figure, a compact numerical table, the extraction command, and a recommendation**. If attenuation localizes in the taper while the intact tip retains a substantial energy deficit, specify a resolution test that preserves the physical seed and friction parameters. If the deficit keeps closing through shutdown, propose a bounded continuation and say what observation would settle the question. If the assembled balance favors damage while an eligible coefficient stays fixed, isolate that discrepancy first.
