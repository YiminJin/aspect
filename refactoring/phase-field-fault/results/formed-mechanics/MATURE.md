# Mature mechanics requalification

The Release qualification used one numerical thread per MPI rank. The face and coupled Newton drivers invoked one- and two-rank runs, including independent cell, weak load, rate, retry and directional-derivative checks. The public curved example and layered material-crossing example each ran on one rank from their own initial conditions.

## Commands

Run from the checkout root using a fresh qualification directory and a Release installation with examples enabled. The baseline generator writes the three observed frames before its historical comparison stops at the documented 25 ms age difference. When the baseline output already exists, use it read-only.

```bash
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export BASELINE=$PWD/build-fault-parcel
export PREFIX=$PWD/build-formed-mechanics/install
export WORK=$PWD/build-formed-mechanics/mature-replay
mkdir "$WORK"
r=refactoring/phase-field-fault/results
if python3 -Bu "$r/mature-release/run_curve.py" "$BASELINE/install" \
    "$BASELINE/plugins/layered/liblayered_moving_fault.release.so" "$WORK/transport-baseline-curve" \
    > "$WORK/historical-curve.log" 2>&1; then
  echo "The historical reference unexpectedly passed" >&2
  exit 1
fi
grep -F '0.025 s, native labels on rank 0, ID 0, Theta_s' "$WORK/historical-curve.log"
bash -n "$r/formed-mechanics/requalify.sh"
bash "$r/formed-mechanics/requalify.sh" plugins
bash "$r/formed-mechanics/requalify.sh" mature
```

The recorded final replay reused the separately built probes and the independent transport-on curved output from the first qualification. The frozen recipe matched the tracked recipe byte for byte at invocation (SHA-256 `706593a87abe714443da992d629dd11bbfe5414126154fc1ea8c6b145eef2e87`).

```bash
export WORK=$PWD/build-formed-mechanics/final
export PREFIX=$PWD/build-formed-mechanics/install
bash "$WORK/requalify.sh" mature > "$WORK/mature.log" 2>&1
```

The final command exited zero. The earlier `cdba46c6a` qualification ran every checker, but reading the recipe while the moving invocation was being edited caused a trailing shell parse error after the last check. A separate installed-data run passed, followed by the complete frozen-script replay above.

## Corrected shared-response build

The solver reported `6e30a69b1`. Each comparison used the existing test tolerances.

| Check | Measurement |
|---|---|
| Actual receiving-cell Stokes action | −0.29364437004440325 Pa m². Independent transported parent −0.29364437004440386 Pa m²; previous receiving-cell value −0.3084580370518121 Pa m². |
| Interprocessor face transfer (xx, yy, xy) | 14.666666666666663, 29.333333333333325, 43.999999999999964 Pa m²/s. Largest signed defect 3.55×10⁻¹⁴ Pa m²/s. Serial and distributed spatial coefficients matched exactly. |
| Slip after stress transport | Picard and Newton gave 0.0755989521878976 m/s in the translated-shear case. The stale-parent prediction was 0.0621828412259187 m/s. Maximum analytic stress error was 1.64×10⁻¹⁴ Pa with Picard and 3.61×10⁻¹⁵ Pa with Newton. |
| Fixed-parent directional difference | At the second physical step, the resolved-pressure mixed-direction errors in momentum, continuity and section rows at perturbation 10⁻⁴ were 1.26×10⁻¹³, 2.12×10⁻¹³, 3.17×10⁻¹² on one rank and 1.42×10⁻¹³, 2.60×10⁻¹³, 3.51×10⁻¹² on two. With prescribed friction pressure, changing the Stokes pressure gave identically zero section action. |
| Retry and restart | Rejecting 25 ms and taking 12.5 ms from the accepted parent matched the clean three clocks exactly for all five labels and 144 native samples. The final signed work was −3.15999922643126×10⁻⁵ J/m. Restarting Newton from the accepted Picard checkpoint at 12.5 ms gave differences of 5.87×10⁻¹⁵ m/s in rate and 9.472×10⁻¹⁵ Pa in stress at 25 ms. |
| Curved fault | At 0, 12.5 and 25 ms the five IDs, 2304 native sample identities per clock, public headers and all measured fields passed the strict comparison to the transport-on baseline. The largest stress, rate and age differences over the three clocks were 5.968×10⁻¹⁶ Pa, 1.111×10⁻¹⁶ m/s and 1.777×10⁻¹⁵ s. Independent rotated-parent mean shear defect 5.941×10⁻¹⁷ Pa; reversing slip spin gives 8.22963×10⁻⁴ Pa. Maximum normal-integral defect 1.67×10⁻¹⁶ m. |
| Moving fault | All 20 labels retained identity, age and slip updates. ID 9 crossed x = 0 from −0.0151685423 m at 12.5 ms to +0.0100441541 m at 25 ms, with speeds 0.162394328437344 and 0.156010926697695 m/s. The installed run resolved the ordered input to `$PREFIX/benchmarks/layered_moving_fault/layered_vertices.txt`. |

The strict **historical** curved comparator passed 0 and 12.5 ms on the transport-on baseline and stopped at 25 ms on label 0. The historical age is 7.1332214066652906 s and the transport-on age is 7.1334168401870599 s (difference 0.00019543 s). Its data and tolerances are unchanged. The transport-on curve-to-curve check above compared independently generated output.

SHA-256 identities of the executables, separately built plugins, and public inputs:

```text
e81a9c0ab92ec9d401023d6d6377f661591270b0b9e937dbb1ad10d62de8ae20  build-fault-parcel/install/bin/aspect-release
99818f7bb229b6f6757a564413dc7da908c68f5435f8464e64ed715aee54b056  build-formed-mechanics/first-candidate/aspect-release
e92dab6733622d8ab99d1dded3c198358679d38e5a56816268fd9c37a151ddc4  build-formed-mechanics/install/bin/aspect-release
816596cecb008b03dc3e3b8e8e89175839ea42241797c12f1c7c7182d14ed694  plugins/layered/liblayered_moving_fault.release.so
6375650ecfbc85268521b6571441e4993800c9cdcb8da09fac6b82afb2538f9f  plugins/probe/libmature_newton_probe.release.so
b826edc23ed843ffd81e5380271dcc7628cc8bcabb505e6f077efe88d0da5296  plugins/regression/libfixed_fault.release.so
a049a5cfe0b7ad06e83a4ccb12f43569d08da2af0c4835d2117b0a37dad4f547  plugins/regression/libdg_stress_spin_order.release.so
eb4c07314e3689a5b1b14bde32e477f6f2cf71e752d4a0eb7b16ca9718c175c9  plugins/regression/libdg_stress_transport.release.so
d26d98659436cc3288432b4aac5d723e49dbd1c420d6b5887b81d016a5600e85  benchmarks/fixed_fault/curved_mature/curved_mature.prm
df118da08cef92a3a6567660fb2c3a0e5639cc45e750a95043cb2c6da1d90d96  benchmarks/fixed_fault/curved_mature/vertices.txt
9f628e72a2c724c400d6caf759f05a1e7bebc05cb7f470a81349e70bb33d2534  benchmarks/layered_moving_fault/layered.prm
2aef87b0dd6520c5157023564fff06c07984084a6390b1e9711b7019a5df4dc7  benchmarks/layered_moving_fault/layered_vertices.txt
```
