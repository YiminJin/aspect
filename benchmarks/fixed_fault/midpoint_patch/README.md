# Manufactured mature Maxwell patch

Run the Newton and Picard schemes on the same fixed Cartesian unit square. The initial maximum-refinement function subdivides the lower-left quarter one additional level, giving 28 cells, Q2 velocity, Q1 pressure, and 41 pressure coefficients including four hanging rows and one prescribed datum. The phase is 0.35 throughout a 1 m wide vertical section. Its normal integral gives a uniform weight of 1/m. The ordered tangent points up and its left normal points toward decreasing x, so positive slip contributes **positive** xy stress.

The fixture has `G = 10 Pa`, `η = 1 Pa s`, `Δt = 0.1 s`, `h = Δt/2`. At the stage, `β = 1/(1+hG/η) = 2/3` and `κ = hGβ = 1/3 Pa s`. The transported parent has in-plane entries `Txx = Tyy = 0.3 + 0.5y Pa`, `Txy = 0`. Translation in x leaves this field fixed, and its equal in-plane eigenvalues remove any dependence on the spin. The driver still performs its DG SSPRK3 transport. With imposed x velocity `0.125 + 0.25t m/s` on the walls, the physical stage solution is rigid translation at 0.1375 m/s. The prescribed interior x velocity at (0.75,0.5) is active at 0.05 s and inactive at 0.1 s. A corner pressure coefficient fixes the physical datum at `0.4 + 2t Pa` (0.5 Pa at the stage). The section receives a 1 Pa background shear and a dashpot with impedance 4 Pa s/m. Uniform positive speed follows from `1 − κV − 4V = 0` in these units.

## What the rows measure

For an arbitrary continuous piecewise Q2 field satisfying the actual lift, the native free-row measurement is `A x_free − b_lifted`. The plugin reads the ordinary global matrix, snapshots each completed cell RHS after the material load assembler, and applies the ordinary affine scatter with the actual cell matrix. The returned Stokes solution independently checks that the reconstructed lifted RHS balances the matrix consumed by the solver. Both pressure sign and pressure scaling enter this check.

An independent five-point Gauss rule per axis integrates `∫ ε(w):τm − p div(w) − S q div(u) dA`, where `S` is the simulator's pressure scaling. The test differentiates its manufactured shape analytically. It evaluates `τm = βT + 2κ[ε(u) − I div(u)/3] + κV (ex⊗ey + ey⊗ex)` using the fixture constants. The manufactured fields extend exactly across the hanging rows. Removing their transpose contributions changes one x-momentum master by 0.06163568 Pa m. The section quadrature and ordinary Stokes assembly use Q8 and Q3 respectively. All five-point reference integrals are polynomial-exact on each cell.

The mixed direction perturbs velocity, pressure, and `V(y)` by `0.07 + 0.1y m/s`. It includes the production bulk matrix, projected slip-load columns, and section derivatives in both directions. At the fixed transported parent, centered trials difference the production material and Stokes load assembler with relative parameter step 1e−4. The section balances are separately differenced at 1e−3 and 1e−4. The independent section integral tests `−δτxy − 4 δV` against each of the three linear station functions.

The analytic Maxwell endpoint in the midpoint frame is `2τm − T`, with diagonal entries `T/3` and xy shear `2κV`. The recovery observer evaluates the local material response at the converged strain rate, checks the parent and converged speeds and records the rotated coefficients. For this polynomial example the nodal values equal the projected coefficients. The independent calculation rotates by `hV/2` radians and projects using a four-point Gauss rule per direction. It advances all cells together at the accepted horizontal velocity 0.125 m/s, integrating jumps on each physical upwind face intersection, including hanging and interprocess faces. The left inlet prescribes the original tensor at 50, 100 and 75 ms. After acceptance the probe measures the coefficients and physical moments with the five-point cell mass matrix. Keys cover the prescribed tree, three components and nine basis functions exactly once.

At `ec47a8736` the original checker compared the published field directly to the unrotated Maxwell endpoint. All four runs failed first on `0_2:00`, xx basis 0 at 0.1 s, with 0.178266554829 Pa against 0.100000000000 Pa. The intervening rotated value is 0.098224891460 Pa. Omitting the remaining rotation gives 0.179337500000 Pa and dropping the incoming flux gives 0.059260304829 Pa. Both fail. With the complete calculation the maximum errors over the four runs were 7.57e−12 Pa at Maxwell recovery, 7.62e−12 Pa after rotation, 7.57e−12 Pa after transport and 9.69e−15 Pa m² in the moments. The two original private substitutions remain in the test.

## Reproduction

From the worktree root, use the build-tree SDK corresponding to the executable. The last argument is a new output directory. Each case uses one thread per MPI rank.

```sh
cmake -S benchmarks/fixed_fault/midpoint_patch -B build-maxwell-curve/patch \
  -DAspect_DIR="$PWD/build-maxwell-curve/release"
cmake --build build-maxwell-curve/patch -j1
python3 benchmarks/fixed_fault/midpoint_patch/check.py \
  build-maxwell-curve/release/aspect-release \
  build-maxwell-curve/patch/libmature_midpoint_patch.release.so \
  build-maxwell-curve/patch-replay --mpiexec "$PWD/build-combined-newton-final/mpi-local"
```

A standard MPI installation can use the default launcher, `mpiexec`. Use `--inspect` to repeat the comparisons on existing shards.

## Historical results before split transport

On the 73f1fe97d working baseline plus A, executable SHA-256 `fbd40aaa0fbb591012a6288c5ae8dc662d5005e6e9fa7f2e8991737816399165`, all 213 free rows and 756 published coefficients passed for each rank/solver pair. The probe SHA-256 was `83a29314a2be8e69156056f553468a8a451411eb7ee09f81aaa99e0edc7d4078`.

| Method | Ranks | Max stage row error, Pa m | Mixed native FD error, Pa m | Max published coefficient error, Pa | Max moment error, Pa m² |
|---|---:|---:|---:|---:|---:|
| Newton | 1 | 2.62e−16 | 1.39e−13 | 4.62e−14 | 2.31e−16 |
| Newton | 2 | 5.04e−16 | 1.39e−13 | 4.26e−14 | 1.34e−16 |
| Picard | 1 | 8.00e−16 | 1.39e−13 | 7.58e−12 | 1.07e−14 |
| Picard | 2 | 8.29e−16 | 1.36e−13 | 7.52e−12 | 1.06e−14 |
| Absolute tolerance | | 2e−11 | 2e−10 | 2e−10 | 2e−12 |

The largest section analytic-action error was 1.67e−16 Pa m. The maximum lifted RHS discrepancy on the actual returned solution was 8.14e−14 Pa m. Comparing one with two ranks by physical node or cell identity gave maximum absolute differences of 7.69e−16 Pa m for the row residual and 5.50e−14 Pa for an endpoint coefficient.

One free y-momentum row at (0.625,0.625), global row 257 in the singleton, had matrix action −0.01461419753, unlifted RHS +0.00925925926, lifted RHS +0.00246913580, physical pressure contribution −0.00347222222 and residual −0.01708333333 Pa m. The unrelaxed parent integral on this row was −0.01388888889 Pa m.

Two private substitutions operate on copies of these measured quantities. Inserting `2τm−T` into the measured stage stress action and retaining pressure first fails free x row 16 at (0.0625,0.0625). It gives +0.00343942901235 against +0.00278742283951 Pa m, an error of +6.52006e−4 Pa m. Publishing the stage value recovered from the measured endpoint and parent first fails xx coefficient 0 of cell `0_2:00`. It gives 0.2 against 0.1 Pa, an error of +0.1 Pa.

The preserved pre-midpoint binary SHA-256 `4701c927997f71a7d53d163c6ca1e381234e0b8cec0a8868ef4952107d8f78fb` ran the same specimen with its supported surface gauge. Its endpoint-clock wall row 0 at (0,0) supplied 0.15 against 0.1375 m/s. Its first free momentum row 16 gave −0.0261271032263 against +0.00278742283951 Pa m. At free y row 41, (0.0625,0.1875), where the lift contribution to the RHS was below 2e−17 Pa m, it gave −0.00361922909862 against −0.00418161651235 Pa m. The first xx coefficient at (0,0) was 0.110363832351 Pa, as expected for the old exponential endpoint, against 0.1 Pa under the assigned midpoint update.

```sh
python3 benchmarks/fixed_fault/midpoint_patch/check.py \
  build-midpoint-source-review/release/aspect-release \
  build-maxwell-curve/patch/libmature_midpoint_patch.release.so \
  build-maxwell-curve/patch-old-replay --ranks 1 --methods Newton --surface-gauge --export-only
```

## Initial Picard trial on a translating specimen

The unmodified spin-order and stress-transport CTest decks prescribe 8 m/s translation in x with quadratic and linear transverse shear respectively. In both cases the equilibrated initial stage has `∂ux/∂x = ∂uy/∂y = 0`, and its free horizontal traction sets `p = τm,yy`. Its compression is uniformly `5 − (0.4−(−0.2))/1.05 = 4.42857142857 Pa`.

The first version of A applied the wall velocity to an otherwise zero interior iterate and immediately asked Picard to equilibrate the fault law. On the left cell this predictor has x derivative `16 (8x−3)·4y(1−y) /s` from the wall Q2 shapes. A private Q8 probe recorded the first invalid input on cell `0_0:`, quadrature index 23, at (0.4900724641, 0.2372337950) m. Both fixtures had `p = 0`, `∂ux/∂x = 10.66128059 /s`, and `∂uy/∂y = 0`. The transport parent had `Txx = 0.5470217392 Pa`, yielding `τm,xx = 7.2900401234 Pa` and compression −2.2900401234 Pa. The spin-order parent gave `Txx = 0.4 Pa`, `τm,xx = 7.1500194194 Pa`, and compression −2.1500194194 Pa.

Picard evaluates the section balance first for a closed predictor. If the first resolved predictor opens at finite compression, it takes one bulk solve with prescribed and accepted rates and rechecks the returned field. Nonfinite inputs and later opening remain failures. On the separate curved boundary-spanning fixture, always using the incoming rates made the relative residual jump from 1 to 77.4707 and stall at 1.03852e−11 against 1e−12. Balancing the admissible predictor gives 5.77e−13 in 32 initial iterations and convergence in 13 iterations on each of the next two steps. The original test inputs pass without changes to their pressure or driving. The receiver spin check measured 0.0559849081398180 against 0.0559849081398175 Pa. Reversing rotation and transport gives 0.0552373851372509 Pa. The transported load action was −0.2954521768379964 against −0.2954521768379962 Pa m², with a maximum accepted endpoint error of 1.51e−14 Pa.

```sh
ctest --test-dir build-maxwell-curve/retry \
  -R '^dg_stress_(spin_order|transport)$' --output-on-failure -j1
```

The fixed-interior restart control uses five diagonal material stations from (0.2,0.2) to (0.8,0.8) m. At 0.025 s the clean and restarted runs produced identical records for all 860 owned Q8 pressure and friction samples (SHA-256 `71eb0abf3e485e7c804cd7887fd7d574470f2e01022a99d3e8b25c172438eff5` on one rank). The restart reads the checkpoint written at the preceding accepted step.

```sh
cmake -S benchmarks/fixed_fault/phase_ridge -B build-maxwell-curve/ridge \
  -DAspect_DIR="$PWD/build-maxwell-curve/release"
cmake --build build-maxwell-curve/ridge -j1
python3 benchmarks/fixed_fault/phase_ridge/check_pressure.py \
  build-maxwell-curve/release/aspect-release \
  build-maxwell-curve/ridge/libphase_ridge.release.so \
  build-maxwell-curve/qualified-fixed-interior --lifecycle
```

The companion `check_step_signals.py` loads the patch plugin as a signal observer.
It records the timestep, returned nonlinear iteration count and success flag at
ASPECT's ordinary completion signal. It exercises mature Newton and Picard, growing
Newton with a one-correction budget, and the ordinary incompressible Newton scheme.

```sh
python3 -B benchmarks/fixed_fault/midpoint_patch/check_step_signals.py \
    "$exe" "$plugin" "$work/signals" --mpiexec "$mpi" --ranks 1
```

Supplying `--retry-plugin /path/to/libfixed_fault.release.so` also exercises
a converged mature step rejected by the timestep manager. The observer checks
one accept notification at startup and each accepted endpoint, including after
the retry. It checks the ordinary nonlinear failure diagnostic and the absence
of positive-duration history when the growing correction budget is exhausted.
