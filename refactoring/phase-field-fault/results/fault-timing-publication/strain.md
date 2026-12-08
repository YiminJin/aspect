# Physical strain rate under balanced loading

ASPECT’s Stokes unknown under balanced loading is a velocity correction. The bulk and surface tensor, bulk strain-rate invariant, signed boundary residual and its statistics now consume the symmetric part of the stored gradient plus the reference gradient, in s⁻¹. The scalar plugin then uses ASPECT’s existing consistent deviator and second invariant, and the tensor plugins retain their compressible plane-strain convention and row-major component order. Where selected, the visualization plugins average the resulting samples over the cell. Since the reference is divergence free, the volumetric strain-rate plugin continues to use the divergence of the stored velocity.

The boundary provider can implement `FaultLoadingVelocityGradient::velocity_gradient` independently of a fault material. The BP3 provider differentiates its own integrated transverse slip distribution. For signed normal distance $r=(\sqrt3/2)x+(y-y_{top})/2$, the tangent in its positive slip sense is $a=(-1/2,\sqrt3/2)$, so $\nabla u_{ref}=V_{plate}\rho(r)\,a\otimes(\sqrt3/2,1/2)$. A previously built provider using the existing mature simple-shear contract supplies $V_{ref}$ and $\rho$ and validates the straight trace and slip sense. These determine the same gradient through its signed dyad. With no reference the shared operation returns the stored gradient. For a balanced provider used without a mature trace, its analytic derivative supplies the missing orientation.

## Ordinary executable checks

The fixture uses the homogeneous mature section and the release pointwise strain-rate example. A 1 Pa right-wall normal traction sets the datum on the mature box. All stations are prescribed at 1 m/s to balance the reference contribution in mechanics. The stored velocity still comes from the ordinary FE solve. The reference can be selected independently of the wall velocity. Pointwise output is read from both the volume and surface gnuplot files, including both orders of the shear component. Top-boundary differences and the minimum, maximum and RMS of their magnitude are checked from the separate residual plugin and statistics table. The zero measured strain is provided by a constant ASCII dataset.

| Material / loading | Expected physical strain rate |
| --- | --- |
| Mature, $u_{ref}=(y,0)$ and physical wall $u_{ref}$ | $D_{xy}=D_{yx}=0.5$ s⁻¹, both diagonals zero, invariant $0.5$ s⁻¹ |
| Same lift with fixed physical walls | Stored correction $(-y,0)$, all physical tensor components and invariant zero |
| Mature, oblique provider using the existing interface | $r=0.6x+0.8y$, $u=(0.8,-0.6)(r+r^2/2)$, $(D_{xx},D_{xy},D_{yx},D_{yy})=(0.48,0.14,0.14,-0.48)(1+r)$ s⁻¹, invariant $(1+r)/2$ s⁻¹ |
| Ordinary simple material and analytic oblique provider | Same quadratic velocity and physical gradients |
| Ordinary simple material, zero reference, $u=(y,0)$ | Both shear components and invariant $0.5$ s⁻¹ |

On the top of the oblique box, zero observations give signed residual $-(0.9+0.3x)$ s⁻¹. The statistics use the extrema at the six Gauss points over two faces and RMS $\sqrt{1.11}$ s⁻¹. The analytic-provider and actual BP3 gradient checks additionally compare all four components against centered differences of the provider’s own returned velocity at nine positions, with perturbation $10^{-5}$ times the box width. The derivative tolerance is $2\times10^{-7}$ times the peak finite difference. The existing stable mechanical inputs, including contact normalization, rate-floor constraints and reference-shear cancellation, use the original solver code.

Before the fix the horizontal mature case’s first point at $(0,0)$ m had both reported off-diagonals zero against $+0.5$ s⁻¹. The opposing correction produced $-0.5$ s⁻¹ against zero. The peak oblique tensor defect was $1.152$ s⁻¹. These differences are independently observable even though the earlier velocity export already included the physical lift.

The corrected executable gave the following maximum absolute errors over all emitted times. Each frame contained 36 bulk and 24 surface samples. The tensor, scalar, volumetric and signed residual bounds were $2\times10^{-10}$ s⁻¹. The statistics bound was $6\times10^{-9}$ s⁻¹, accounting for the nine-digit statistics file. The stock no-reference control uses $8\times10^{-6}$ s⁻¹ for its ordinary iterative solution.

| Material / loading | Bulk tensor (s⁻¹) | Surface tensor (s⁻¹) | Invariant (s⁻¹) | Volumetric (s⁻¹) | Signed residual (s⁻¹) | Statistics (s⁻¹) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mature horizontal | 9.87e-14 | 9.87e-14 | 0 | 9.87e-14 | 0 | 0 |
| Mature opposing | 1.39e-12 | 1.39e-12 | 8.64e-13 | 1.39e-12 | 3.79e-13 | 3.57e-13 |
| Mature oblique | 1.11e-16 | 1.11e-16 | 1.11e-16 | 9.87e-14 | 1.11e-16 | 4.71e-9 |
| Ordinary reference-free | 8.42e-8 | 4.65e-8 | 0 | 8.42e-8 | 0 | 6.00e-8 |
| Ordinary analytic oblique | 1.11e-16 | 1.11e-16 | 1.11e-16 | 0 | 1.11e-16 | 4.71e-9 |

The oblique top boundary reported a minimum magnitude of 0.916905250 s⁻¹, maximum 1.18309475 s⁻¹ and RMS 1.05356538 s⁻¹. The direct check of the analytic oblique provider's gradient against its returned velocity gave an error of $1.48112\times10^{-11}$ s⁻¹ at a peak derivative of 1.3312 s⁻¹. The corresponding check of the actual BP3 provider gave $1.07852\times10^{-19}$ s⁻¹ at a peak of $4.14015\times10^{-11}$ s⁻¹. Both satisfied the relative bound of $2\times10^{-7}$.

Turning the diagnostic group on and off produced identical written physical velocity, pressure, temperature, three stress components and phase at 0 and 0.0125 s in all three mature runs. The Newton residual records at each iteration matched exactly between each pair. Each initialization and positive step required one correction. The final bulk residual was $4.77072\times10^{-17}$ for the horizontal and oblique runs and $3.60944\times10^{-16}$ for the fixed-wall run. The section residuals were zero.

The three mature cases loaded a binary built against the original interface before the gradient capability was added. A provider running without a mature trace supplies its own derivative, since the original scalar density and speed do not specify a signed shear plane. The ordinary oblique material exercises this combination.

The stock surface residual, averaged strain-rate and pointwise tensor regression tests also passed (3/3).

## Commands

Start at the checkout root with a configured Release build and a fresh output directory. Each model runs on one MPI rank with one computational thread. The BP3 plugin is built against the same SDK. Set `ASPECT_SOURCE_DIR` to the checkout for the included inputs and ASCII observation file.

```sh
sdk=$PWD/build-maxwell-curve/release
fixture=$PWD/benchmarks/fixed_fault/strain_rate_output
work=$PWD/build-fault-timing-publication/replay
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cmake -S "$fixture" -B "$work/plugin" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/plugin" -j1
cmake -S benchmarks/bp3_qd_thrust -B "$work/bp3" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/bp3" -j1
python3 -B "$fixture/check.py" "$sdk/aspect-release" "$work/plugin/libstrain_rate_loading.release.so" \
    "$work/outputs" --bp3-plugin "$work/bp3/libbp3_qd.release.so"
```

For the binary compatibility check, build the same fixture with the pre-change ASPECT SDK and `-DLEGACY_LOADING_INTERFACE_ONLY=ON`, then pass that library to the invocation above with `--legacy-plugin`. To reproduce the original discrepancies, run the same command with the baseline executable, a fresh destination and `--record-failures`.

The recorded baseline executable SHA-256 was `f8f9eb08748b0ca3ad0eb4483fd0b52a7c872de54180440e530ebdefee6471c9`. The corrected executable SHA-256 was `7a713b17981e7eb42b61a59ee8cc8b4c68fcab0a525481c9356ef71362b40c48`. The corrected run used the following command and archived libraries.

```sh
work=$PWD/build-fault-timing-publication/strain
pin=$PWD/build-fault-timing/fix2
python3 -B benchmarks/fixed_fault/strain_rate_output/check.py \
    "$pin/prefix/bin/aspect-release" "$work/current-plugin/libstrain_rate_loading.release.so" "$work/candidate" \
    --bp3-plugin "$pin/plugins/libbp3_qd.release.so" --legacy-plugin "$work/plugin/libstrain_rate_loading.release.so"
ctest --test-dir build-maxwell-curve/retry --output-on-failure -j1 \
    -R '^(visualization_strain_rate_tensor_pointwise|box_simple_surface_strain_rate_residual|visualization_averaged_strain_rate)$'
```
