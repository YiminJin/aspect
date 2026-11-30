# Native publication, work and returned residual

Four serial, single-thread runs used the public growing seed and the installed Release executable. Each friction solver advanced a 5 ms cold-creep case with the reference friction coefficient raised from 0.6 to 0.9. The ordinary seed with coefficient 0.6 took three 5 ms steps with each solver. The accepted stress, phase, strip and work records came from the public history postprocessor. At 15 ms the existing test timestep plugin also reconstructed the coupled midpoint prior to publication and checked both residuals and the condensed tangent.

## Replay

The CMake package in this particular relocated installation recorded its original prefix. The following commands recreate the matching plugin from the installed headers in a fresh directory, then run the existing independent history and signed-friction checkers.

```sh
W=build-growing-friction
R=refactoring/phase-field-fault/example2/friction-solvers
mkdir "$W/native-sdk"
for file in "$W"/install/lib/cmake/Aspect/*.cmake; do
  sed "s|$PWD/build-prescribed-slip/install|$PWD/$W/install|g" "$file" > "$W/native-sdk/${file##*/}"
done
cmake -S benchmarks/growing_fault -B "$W/native-plugin-fixed" \
  -DAspect_DIR="$PWD/$W/native-sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$W/native-plugin-fixed" -j1
bash "$R/native.sh" "$W/install/bin/aspect-release" \
  "$W/native-plugin-fixed/libgrowing_fault_checks.release.so" "$W/native-scratch"
```

## Physical checks

The signed RSF check evaluates friction independently from the published rate and accepted parent age. A second measurement integrates the stored point increments with native area weights and the actual strip length. Both algorithms gave strip 0 a rate of +1.51442146194×10⁻²² m/s at +49.9987500525 Pa. Across all nine strips the maximum constitutive defect was 2.132×10⁻¹⁴ Pa. The stored native rate agreed within 2.989×10⁻²⁷ m/s. Each strip passed its own roundoff budget, with the largest budget 1.352×10⁻²⁴ m/s. All nine frictional works were positive. Their sum was 8.45045273302×10⁻²³ J/m and the signed transfer-work defect was 2.85135×10⁻²⁷ J/m.

| Quantity for the ordinary seed | Safeguarded Newton | Lagged state |
|---|---:|---:|
| Largest returned mechanics residual, three clocks | 3.043×10⁻¹² | 3.043×10⁻¹² |
| Largest projected phase residual, three clocks | 3.452×10⁻¹⁰ | 3.452×10⁻¹⁰ |
| Returned coupled tangent directional-difference relative error, 15 ms | 4.199×10⁻¹⁰ | 4.461×10⁻¹⁰ |
| Largest independent accepted stress reconstruction error (Pa) | 2.98×10⁻¹² | 1.48×10⁻¹² |
| Largest independent fracture-energy error, including interior faces (J/m) | 5.51×10⁻¹⁴ | 5.51×10⁻¹⁴ |
| Largest energy closure error after accounting for free-row work (J/m) | 7.00×10⁻¹⁵ | 6.28×10⁻¹⁵ |

Both algorithms gave interval frictional losses of 4.64569414258×10⁻¹⁴, 0.00510280654356 and 0.0187394772805 J/m at 5, 10 and 15 ms respectively. The physical-work defect including the finite mechanics residual reached −9.29×10⁻¹¹ J/m at 10 ms. The independently integrated discrete fracture energies were 6.54571263385, 6.54571849515 and 6.54587047485 J/m. At 10 ms, substituting the frozen phase in the reconstruction changed the solved rate by 8.377×10⁻⁵ m/s and local stress by 8.233 Pa.

## Counter coverage

The production work counter lives on the timestep's midpoint system. Scope exit prints the final count on successful return and during unwinding. The qualification sums every printed scalar work line, including line searches, prospective-plane searches and rejected attempts. A rejected monotonicity precheck can precede construction of this counter and performs zero local traction evaluations. The externally invoked tangent diagnostic has its own midpoint system.

The strict stock granite control illustrates the difference between local and spatial work. Its five accepted steps spent 2,755 scalar evaluations. All ten failed step-6 attempts printed zero evaluations because continuity restoration failed before the section solve. Each of those attempts ran the spatial solver. Its pre-existing FGMRES iteration report is printed only on successful return from a correction. If a spatial correction throws, the sum of printed FGMRES counts is a lower bound; the measured elapsed time includes its full cost. The stock run printed 14,264 FGMRES iterations from the five successful steps. The existing granite counters sum those successful-correction lines even in attempts that subsequently repeat.
```sh
grep -aE 'Timestep [0-9]+:|Growing (FGMRES iterations|Krylov failed|Krylov returned|RSF work)|Repeating the current time step' \
  build-growing-friction/granite/newton-1250-stock/stdout
```
