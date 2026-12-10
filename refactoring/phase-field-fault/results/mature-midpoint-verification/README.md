# Mature fault midpoint and publication checks

The starting revision was `499efc58b9fdfaa01cdc0cb2d82153b7725be835`, on the experimental branch. The checks used a Release build, one thread per rank and both one and two MPI ranks. The corrections are in the references and the homogeneous exterior fixture. A read-only fault signal exposes the exact DG coefficients returned by mechanics immediately before they enter transport. The benchmark observes the existing recovery on each owner. With the original uniform and ridge inputs, every published stress coefficient equals the saved pre-change value on the same layout.

## Moving material

The accepted positions and Q2 velocity samples are taken from the completed parent. Independent tensor interpolation reconstructs the accepted velocity on the owning Cartesian cells. With \(h=\Delta t/2=0.00625\) s, the trajectory is \(X_m=X_n+h u_n(X_n)\), then \(X_1=X_m+h u_n(X_m)\). The midpoint viscosity is \(\eta_m=5.5+4.5\tanh(y_m/0.35)\) Pa s. The sampled viscosity column in the accepted label file describes the arrival position.

For \(G=10\) Pa, \(V\) in m/s and memory \(Z\) in Pa m, the scalar equation is \(\dot Z=G(V-Z/\eta)\). Centering its derivative gives

\[
 Z_1-Z_n=G\Delta t\left(V-\frac{Z_n+Z_1}{2\eta_m}\right),\qquad
 Z_1=Z_n+\frac{G\Delta t(V-Z_n/\eta_m)}{1+hG/\eta_m}.
\]

The separate RSF equation is \(\dot\Theta=1-V\Theta/D_c\) with \(D_c=0.008\) m and constant returned rate over the step. Its exact update is \(\Theta_1=e^{-V\Delta t/D_c}\Theta_n-(D_c/V)\operatorname{expm1}(-V\Delta t/D_c)\). Accumulated slip advances by \(\Delta t V\).

No label crossed during the first 12.5 ms. On the second step the **first crossing in time was label 15**, at 16.509844097 ms through x = 0.5 m. Its accepted position was (0.49137903, 0.27803791) m, midpoint (0.50481623, 0.27812095) m and endpoint (0.51824512, 0.27819857) m. With parent memory 0.01326126417852848 Pa m, rate 0.1047847334139307 m/s and midpoint viscosity 8.474610924616991 Pa s, the predicted and measured memories were both 0.02606929417351610 Pa m on one rank. The endpoint viscosity of 8.475172727246459 Pa s gives 0.02606931326038214 Pa m. Its error of +1.909e−8 Pa m fails both the existing 3e−15 Pa m equation budget and the older quick-check tolerance of 1e−14 Pa m or 2e−13 relative. The measured age advanced from 9.826545441170857 to 8.354016701559898 s.

| Crossing label in time order | Crossing time (ms) | Midpoint viscosity (Pa s) | Measured memory (Pa m), one rank | Error using endpoint viscosity (Pa m) |
|---:|---:|---:|---:|---:|
| 15 | 16.509844 | 8.474610925 | 0.02606929417351610 | +1.909e−8 |
| 9 | 20.156600 | 5.177829045 | 0.04096586615793994 | +1.121e−7 |
| 3 | 24.415282 | 2.195471242 | 0.02359960553274938 | +1.081e−7 |

Label 3 is the first crossing in material-ID order. Its midpoint was (−0.51062082, −0.32832865) m. Across both steps and all 20 labels, the largest memory errors were 6.94e−18 and 1.39e−17 Pa m on one and two ranks. The exact age check agreed to the recorded precision. The benchmark budgets were 3e−14 s for age, 2e−15 m for slip and 3e−13 m for position. Replicated label files agreed exactly between rank owners.

The previous quick check first stopped at label 0, whose 25 ms memory is 0.0145904932420 Pa m. Its exact-exponential, endpoint-viscosity reference gave 0.0145868602639 Pa m.

The two former donor speed assertions on label 9 used archived rates of 0.1623943282 and 0.1560109258 m/s. The updated test checks the physical rate as well as conditioning the memory test on it. At each positive step it takes native section quadrature data from converged mechanics, interpolates incoming age with Q1 functions and solves all 20 virtual-work rows with a separate dense Jacobian. Its integrand is \(N_i\chi[\tau_d-K\chi(V-V_{ref})-\sigma\mu(V,\Theta_n)-V]\) in the bulk area measure. The returned label-9 rates were 0.1718874987 and 0.1638959896 m/s. The largest speed difference over all rows and both ranks was 1.31e−12 m/s against the existing 1e−8 m/s tolerance. The rate check is conditional on exported section quadrature loads. The memory, mapping and age calculations use independent equations and the accepted fields.

## Bulk stress at 25 ms

The unit square has 8 × 8 cells with nine DGQ2 support points per cell and three Cartesian stress components. With \(G=100\) Pa, \(\eta=20\) Pa s and \(h=0.0125\) s, \(B=(1+hG/\eta)^{-1}=16/17\) and \(K=hGB\). For the two patch inputs, the recovered diagonal stresses are \((2B-1)(1+0.3y)\) Pa and the shear is \(2K(0.6-V\rho(y))\) Pa. Here \(\rho\) is the normalized band density in inverse metres. On the uniform patch the accepted bulk and slip spins cancel. The ridge bootstrap slip is at the specified positive floor, with a recovery projection contribution below 4e−21 Pa. The stress gate is 2e−10 Pa plus 2e−11 times the magnitude of the reference.

The observer reads the returned recovery field before the outgoing DG call and the accepted solution after publication. Its independent spatial reference uses the accepted velocity \((Vy,0)\), verified at each DG support point. The converged mechanical velocity is \((0.3y,0.3x)\) m/s. For a cell width \(\ell\), scalar stress component \(s\) and flow-aligned local coordinate \(\xi\in[0,1]\), the reference evaluates

\[
 Ls=\ell^{-1}\Pi_2\{Vy[-\partial_\xi s+
 (s_{\rm up}-s(0))(1-3P_1(2\xi-1)+5P_2(2\xi-1))]\}.
\]

\(\Pi_2\) is the transverse L2 projection, evaluated by four-point Gauss integration, exact for these polynomials. On interior faces the upstream trace comes from the adjacent one-sided DG field. The left inlet supplies \((1+0.3y,1+0.3y,0)\) Pa. One SSPRK3 substep evaluates it at 12.5, 25 and 18.75 ms. The perturbation adds 1 Pa to inlet xx strictly after 12.5 ms. It first acts in the second RK stage.

| Ordinary input or pulse | Ranks | Maximum recovered error (Pa) | Maximum published error (Pa) |
|---|---:|---:|---:|
| Uniform | 1 | 5.0171e−12 | 5.0182e−12 |
| Uniform | 2 | 5.0071e−12 | 5.0082e−12 |
| Uniform, +1 Pa outgoing xx | 1 | 5.0171e−12 | 5.0182e−12 |
| Uniform, +1 Pa outgoing xx | 2 | 5.0071e−12 | 5.0082e−12 |
| Ridge | 1 | 3.8509e−12 | 3.8509e−12 |
| Ridge | 2 | 3.1238e−12 | 3.1238e−12 |

At the original first failed coefficient (lower-left cell, x = y = 0), the one-rank recovered xx is 0.8823529411764737 Pa against 0.8823529411764706 Pa. The published xx is 0.8823529399539203 Pa against the transported prediction of 0.8823529399539131 Pa. Comparing publication directly with recovery produced the old −1.22e−9 Pa discrepancy.

The inlet perturbation changed every recovered coefficient by exactly zero and increased upper-left published xx by 0.029880000000 Pa. The maximum error in the entire published difference field was 2.22e−15 Pa on one rank and 6.66e−16 Pa on two. The original physical-row, reaction, directional-derivative, cut-area and power gates passed. Finite-slip power was 0.02823529412 W/m for both profiles.

![Measured and independently predicted change in inlet xx with height](pulse.png)

The figure samples the leftmost cell on each row at its DG support points. The applied change is the same 1 Pa along the inlet. The response increases with height because the accepted inflow velocity is proportional to height.

## The earlier homogeneous fixture

The original 12.5 ms fixed-fault run used a zero top inlet. At its first failing sample, cell `0_1:0`, Q3 point 0, the homogeneous checker predicted zero xx. Its spin calculation treated the full rotation as preceding mechanics. Starting from zero stress, midpoint wall shear is 0.02625 Pa and the outgoing half spin rotates the newly recovered shear. Independent recovery gives xx = −1.378124984173096e−5 Pa. Using the original top inlet and accepted downward velocity gives published xx = −1.378124972695316e−5 Pa at that point. Production gives −1.378124972695568e−5 Pa. All 36 point samples and all three components match the outgoing reference to 1.67e−16 Pa on both ranks.

The homogeneous regression now solves the exterior column independently and supplies the incoming parent on the incoming leg and the recovered tensor on the outgoing leg. This maintains the intended spatially homogeneous solution through both steps. It tests both label rates, age, slip, pressure, velocity, phase, temperature and all bulk stress samples at the three accepted clocks using the original 1e−10 absolute plus 1e−8 relative gate. Selecting the layered material wrapper with its homogeneous 10 Pa s viscosity also passed this fixture on both layouts. The historical input is preserved for the separate spatially varying inlet replay.

## Production path and reproduction

ASPECT schedules preparation and publication. For a moving trace the fault material prepares midpoint geometry from accepted velocity, evaluates its Maxwell memory there and completes the second leg before publishing. For bulk stress the material calls `FaultStokesCoupling::recover_endpoint`, passes its return value to `Transport::advect_stress` with the old velocity and stage-time boundary function, and publishes on acceptance. The fault-specific observer sees the const recovered map in that call. The ordinary post-solve signal precedes recovery, and the acceptance signal already sees the transported field.

```text
source/material_model/phase_field_fault.cc
include/aspect/simulator/solver/fault_stokes_coupling.h
source/simulator/solver/fault_stokes_coupling.cc
benchmarks/fixed_fault/bulk_stokes_patch/check.py
benchmarks/layered_moving_fault/check.py
tests/layered_moving_fault.sh
tests/fixed_fault.cc
```

From the worktree root, these commands use the configured Release build and fresh output directories. The replay script writes the input files, sets the rank/thread layout and checks each result. The plot can be regenerated from the retained fields alone.

```sh
export ASPECT_SOURCE_DIR="$PWD"
export PATH="/opt/openmpi/5.0.6/bin:$PATH" OMPI_MCA_accelerator=null
export LD_LIBRARY_PATH="/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
b=/tmp/retire-strips/release
w=/tmp/mature-stage-verification
r=refactoring/phase-field-fault/results/mature-midpoint-verification
cmake --build "$b" --target aspect -j3
for spec in bulk:fixed_fault/bulk_stokes_patch layered:layered_moving_fault; do
  name=${spec%%:*}
  source_dir=${spec#*:}
  cmake -S "benchmarks/$source_dir" -B "$w/$name-plugin" -DAspect_DIR="$b" \
    -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
  cmake --build "$w/$name-plugin" -j1
done
cmake --build "$b/tests" --target fixed_fault layered_moving_fault -j1
"$r/run.sh" "$b/aspect-release" "$w/bulk-plugin/libbulk_stokes_patch.release.so" \
  "$w/layered-plugin/liblayered_moving_fault.release.so" "$b/tests/libfixed_fault.release.so" /tmp/mature-stage-final
python3 "$r/replay.py" /tmp/mature-stage-final "$r/pulse.png"
"$b/aspect-release" --test
ctest --test-dir "$b/tests" --output-on-failure -R '^(fixed_fault|layered_moving_fault)$'
ctest --test-dir "$b/tests" --output-on-failure -R '^(stationary_fault|layered_fault_traction_step)$'
```

The unit suite passed 3,233 assertions in 79 cases. The two corrected CTests passed. The last CTest command reproduces the two open failures. The stationary snapshot expects a first label rate of 0.09665291451835846 m/s at initialization and gets 0.09661166491397276 m/s. The Picard stopping fixture needs a first residual below 0.001 before testing its projection veto. The measured first and second residuals are 0.00150223 and 1.45276e−8. Each needs its own equation-level explanation before changing its reference or stopping gate.
