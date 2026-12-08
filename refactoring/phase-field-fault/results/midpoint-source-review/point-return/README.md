# Local constitutive return

The probe measures the physical point response and the discarded resistance derivative in the previous implementation, then the physical-only response in the revised implementation. Both see the same 4,096 manufactured plane-strain point states, including intact and fully damaged limits. Each timed sample evaluates this array 512 times. Compilation uses the ASPECT Release flags and separate translation units for the caller and point implementation.

| Point evaluation | Median ns/point | Range over 8 samples, ns/point |
|---|---:|---:|
| Eager response and resistance derivative, revision `00bfcfc7944d1f2e32e5d9867caf2945449ccf0a` | 43.122 | 42.630–45.096 |
| Physical-only response | 26.978 | 26.824–27.711 |

The local return took 37.4% less time. All 17 returned physical doubles per point matched bitwise, including stress, cohesive strain, shear rate, driving force and their physical scalar coefficients. The SHA-256 of the 557,056 physical output bytes was `c701b7ac71ef7c8c798b2a2dff576f61e70403a1eeceadda8bdc595ce4078e43`. Timing excludes input generation, FE assembly, strip reduction, linear solves and MPI. Both versions ran on logical CPU 12 with GCC 12.4.0, one untimed warm-up each and alternating order in successive pairs.

Run from the repository root with a configured and built ASPECT Release CMake directory using exported compile commands and the Makefile generator.

```sh
python3 -B refactoring/phase-field-fault/results/midpoint-source-review/point-return/run.py \
  build-midpoint-source-review/release --cpu 12 > /tmp/point-return-times.csv
```
