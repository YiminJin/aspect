## Production interval and external-law checks

Run from the pf-rsf worktree root. The checker launches the installed Release executable in a fresh directory for each serial, single-thread input. It verifies the accepted frame or the exact refusal at the requested physical step. The existing SDK plugin registers its own independent stateless law.

```sh
python3 refactoring/phase-field-fault/example2/friction-solvers/check_policy.py \
  build-growing-friction/install/bin/aspect-release \
  build-6b/release/benchmarks/growing_fault/parameter_compatibility/libfault_parameter_probe.release.so \
  build-growing-friction/policy-final
```

The nine-strip physical step is 5 ms with 200 Pa compression, 0.01 m slip distance and 0.75 Pa s/m damping. The global damping certificate alone needs 1 Pa s/m. For the reference coefficients a = 0.015 and b = 0.02 the cap certifies monotonicity if its effective fraction is less than 1.5.

| Active policy | Input | Observed result |
|---|---|---|
| Uniform | Fraction 0.1 | Step 1 accepted. Strip 8 speed 1.5301387482446003×10⁻¹³ m/s |
| Weakening dependent | Fraction 0.1 | Same speed and accepted endpoint |
| Uniform | Fraction 1.7 | Strip 0 lacks a monotonicity certificate; no physical endpoint |
| Weakening dependent | Fraction 1.7 | Effective fraction 1.275. Same accepted strip 8 speed |
| Weakening dependent | Fraction 0.1, a = b = 0.02 | Step 1 accepted, strip 8 speed 4.2818064612869613×10⁻¹¹ m/s |
| Disabled cap | Fraction 0 | Strip 0 lacks a monotonicity certificate; no physical endpoint |
| Inactive fault RSF plugin | Function timestep only | Same refusal |
| Strengthening ID | Weakening policy, a = 0.025 > b | Same refusal |
| Disabled cap with adequate damping | Fraction 0, damping 1.25 Pa s/m | Conservative admission, strip 8 speed 1.5301387475744583×10⁻¹³ m/s |
| Weighted dashpot | Default solver selection | Step 1 accepted, nine stateless strips, f/V = 1000 Pa s/m at every strip |
| Weighted dashpot | Lagged state | Material setup identifies the unsupported law and selection before a physical step |

The proposal safety factor was 0.77. Multiplying the uniform 1.7 by that factor would admit the rejected interval. The two 1.7 cases discriminate both the per-ID coefficient weighting and the separation of the proposal factor from the admissible interval.

The normal midpoint construction queries the active timestep manager via SimulatorAccess. The controller's slip-budget method supplies exactly the same fraction and slip distance as its post-solve proposal and endpoint check. The built-in RSF law has the same Dc in both paths. The physical strip and candidate onset roots use the frozen per-ID budget, componentwise reduced mechanical transfer and accepted age. External laws retain their original virtual call and duration guard. The root work report counts every fixed- or stage-age traction evaluation, age refresh and fallback performed by the built-in root on a single replica, including failed attempts after construction. At step zero the existing growing-phase initialization does not enter the friction solve. On failure the midpoint candidate is discarded and publication still uses the ordinary accepted-step hook.
