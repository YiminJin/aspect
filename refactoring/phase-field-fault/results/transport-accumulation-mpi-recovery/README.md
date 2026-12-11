# Transport accumulation and MPI stress recovery

Experimental nodal branch, 128 × 64 cells, 45° translating signed-RSF fixture, one thread per MPI rank. The one-rank run supplied the ten-leg sequence. One repeat of the original coupled 10 ms step on each layout supplied the constraint-applied binary64 displacement coefficients. Both accepted on the first attempt. FGMRES took 137 and 110 iterations with true relative residuals of 1.49326e−13 and 1.31601e−13 against 8e−13.

## A. Frozen transport over 0.30 m

**Proceed with the frozen profile and four-node response over the tested distance. Keep the 5 ms knot-force gate open.** Both lobes broaden progressively and the largest nodal-rate drift reaches 0.297% of its continuum rate scale. The local slip force already exceeds its 2% budget at the first arrival and its error changes sign as node 1 changes position within its cell.

Production (P) advances one continuous history at 6 m/s through ten 5 ms incoming legs, with 20 SSPRK3 substeps per leg. The diagnostic carries the DG coefficients, native cohesive strain, signed shear inventories and phase between legs. The curve follows the rock. Mechanics, Maxwell relaxation, aging and damage production are inactive between arrivals. At each arrival the direct reference (D) evaluates the *original* discrete fields at the donor coordinate. It samples DGQ2 Cartesian stress, Bernstein damage and DGQ2 mobile strain plus its native 6 × 6 remainder. It restores the physical strain by multiplying by the fraction at the donor damage. An exterior donor takes the prescribed inlet at crossing time, with zero damage and strain and 2500.125 Pa resolved stress (rounded). The positive-damage parent cells span x = 0.6875–1.15625 m and y = 0.3125–0.6875 m in the 2 × 1 m domain. The translated right edge reaches 1.45625 m. The largest production damage sampled in boundary cells is 3.23e−28.

The first whole-mesh P arrival reproduces the archive exactly. The slip forces in cell 1830 are **−12.868004 Pa m (P)** and **−12.601478 Pa m (D)**. Against the independently integrated continuum target of −12.599679 Pa m, P misses by −0.268325 Pa m with a 0.251994 Pa m allowance. Reintegrating the cell containing the knot at every shift gives slip violations on legs 1–10, Maxwell violations on legs 2–9 and zero summed-force violations. Slip P−D goes from −0.387 to +0.439 Pa m when the local x coordinate wraps from 0.043 to 0.963 on leg 4. It reaches +0.737 Pa m on leg 7 and ends at +0.375 Pa m. The final summed force differs by +0.082 Pa m.

Each row below uses the same four-node signed friction solve on paired P and D fields, with identical incoming ages, 3,000 Pa compression, half-duration, translated trace and physical area weights. These evaluations never feed back into transport.

| Node | Final P (m/s) | Final D (m/s) | Final P−D (m/s) | Largest absolute P−D, % of continuum speed |
|---:|---:|---:|---:|---:|
| 0 | −0.04547520 | −0.04548298 | +7.7802e−6 | 0.0320 |
| 1 | +0.09289712 | +0.09290431 | −7.1924e−6 | 0.0322 |
| 2 | −0.03498162 | −0.03501914 | +3.7521e−5 | 0.1071 |
| 3 | −0.02200704 | −0.02207251 | +6.5469e−5 | 0.2966 |

Lobe statistics use the same native quadrature and material windows within 0.25 m in x and 0.125 m in y of each lobe center. Width is the damage-weighted standard deviation in x. Both widths grow from 31.2500 to 31.3249 mm (+0.240%). Their final centroids lead D by 10.07 µm each. Each lobe retains its reference damage integral of 1.38888889e−4 m² to within 7.5e−15 m² at every snapshot. The sampled peak initially falls below D and finishes at 0.04002756 against 0.03998168. There is no sustained peak erosion. At 0.30 m the whole-domain peak / area-weighted RMS errors are 4.0411e−4 / 1.2189e−5 for damage, 110.47 / 2.89 Pa for resolved stress and 2.3082e−4 / 6.7244e−6 for engineering shear strain.

**Figure.** The upper panels show signed rate errors and sampled lobe heights. The lower panels show the separate and summed forces and the lobe widths. Circles and crosses coincide for the two lobes. The CSV tables give every sample from 0 to 0.30 m, including both signed speeds, the knot cell and its local coordinates, and support-restricted RMS errors. The evidence covers 50 ms of frozen transport.

```text
refactoring/phase-field-fault/results/transport-accumulation-mpi-recovery/transport.png
```

## B. Stress recovered from the stage displacement

**Both gradient arithmetic and differences in the solved coefficients contribute. The next check is the first donor-cell correction on the two layouts.** Compare the physical right-hand side at the same linearization and the corresponding delivered displacement coefficients. The existing MPI gate remains open.

The ordinary recovery reproduces the full archived native tensors exactly on each layout. On each cell we also recover using its own solved displacement after subtracting the FE constant (0.030, 0) m coefficient by coefficient. We retain the original constraint values, mapped shape order, plane, pressure, phase, friction and incoming state. At all 72 native points in cells 0 and 4 the rigid control gives exactly zero centered strain on both layouts. Maximum strain errors for the manufactured affine displacement are 2.82e−19 without the offset and 2.42e−16 with it removed after storage.

The independent prediction uses the aligned physical cell, Q2 basis and component to difference the original binary64 coefficients before differentiation. With 64 significand bits it evaluates
$\Delta\sigma=(2B-1)\Delta\sigma_{in}+4BG\sum_i(d_{2i}-d_{1i})\,\mathrm{dev}\,\mathrm{sym}\nabla N_i-4G P\Delta\gamma$,
where $G=10^6$ Pa, $B=(1+hG/\eta)^{-1}$, $\eta=10^8$ Pa s and $h=0.005$ s. The incoming term is zero across the mesh. The slip-plane term is zero at all four tracked components. The maximum x and y displacement differences are 1.006e−16 and 1.020e−16 m.

| Cell, point | Ordinary MPI (nPa) | Centered MPI (nPa) | Prediction (nPa) | Ordinary remainder (nPa) | Centered remainder (nPa) |
|---|---:|---:|---:|---:|---:|
| Donor 0, q23 xy | +59.357532 | +57.889182 | +57.889182 | +1.468350 | −1.47e−12 |
| Donor 0, q12 zz | +28.340361 | +28.267082 | +28.267082 | +0.073278 | +8.57e−12 |
| Receiver 4, q23 xy | +1.279418 | +2.642043 | +2.642043 | −1.362625 | +7.51e−11 |
| Receiver 4, q12 zz | +3.524123 | +2.671814 | +2.671814 | +0.852309 | +6.25e−13 |

MPI differences are two ranks minus one. The table below gives whole-mesh **maximum absolute difference in nPa / count over tolerance**. The original component tolerance is $10^{-8}\,\mathrm{Pa}+3\times10^{-11}|\sigma_2|$. Within each layout, switching recovery produces zero component violations against that layout’s ordinary result. The largest such changes are 13.227 and 13.711 nPa in native xx on one and two ranks. The centered diagnostic endpoints use the original outgoing velocity, boundary callbacks and 20-substep transport.

| Stage and recovery | xx | yy | zz | xy |
|---|---:|---:|---:|---:|
| Native, ordinary | 55.761 / 0 | 52.473 / 0 | 28.340 / 28 | 60.259 / 62 |
| Native, centered | 51.829 / 0 | 52.277 / 0 | 28.267 / 31 | 58.748 / 67 |
| Endpoint, ordinary | 28.826 / 0 | 37.853 / 0 | 19.208 / 19 | 45.327 / 63 |
| Endpoint, centered diagnostic | 29.384 / 0 | 37.960 / 0 | 20.037 / 19 | 45.286 / 62 |

## Ownership and reproduction

The Simulator starts history preparation via `PhaseFieldFault::prepare_stress_history_for_attempt`. The material owns the incoming native history. In `CohesiveCurveHistory::transport_history_leg`, the added observation continues from the first normal arrival using `advect_scalar_into`, `project_mobile_strain`, `advect_stress` and `transported_native_history`. It restores the first arrival for the mechanical solve. `FaultStageSystem::assemble_stage(candidate_recovery)` computes the ordinary and centered endpoint on the same trial. At `PhaseFieldFault::stage_transported_endpoint` the diagnostic substitutes the centered native fields into a copy passed through the outgoing transport. Only two copied Release translation units are instrumented.

```text
include/aspect/material_model/phase_field_fault/cohesive_curve_history.h
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/simulator/solver/phase_field_fault_assembly.cc
```

Production solver `35485d77c`, checker `6bee928a9`, archived checkout `991bf7537`, archive diagnostics `1b06a49d5`, current starting checkout `30172d789`, new diagnostics `e879ce51b`. The build banner retains the Release SDK configuration revision. The instrumented executable SHA-256 was `6c10bf0dd491662458fac48f2c3fd1d7f3cfacc34091606087f6a25a8bb0fff1`. The only coupled repeats were the two coefficient captures. Their initial fields, trial exports, ordinary native recovery, returned scalar histories, ages and nodal outputs reproduced their respective archives.

Run from the worktree root with the matching Release SDK, pilot library, archived whole-mesh captures and a fresh output directory. The offline checks use Python with NumPy, SciPy, Matplotlib, binary64 fused multiply-add and extended precision.

```bash
source /tmp/rsf128-build/env
export SDK=$PWD/build-maxwell-curve/release
export ARCHIVE=$PWD/build-maxwell-curve/trace-mpi-stress
export OUT=$PWD/build-maxwell-curve/accumulation-recovery-repeat
r=refactoring/phase-field-fault/results/transport-accumulation-mpi-recovery
bash "$r/run.sh"
```

To regenerate only the tables and figure from this execution, run the following after setting the environment above. This replay reproduced all eight CSVs and the figure byte for byte.

```bash
w=$PWD/build-maxwell-curve/accumulation-recovery
mkdir -p "$w/recheck"
python3 "$r/analyze_transport.py" "$w" "$ARCHIVE" "$w/recheck"
python3 "$r/analyze_recovery.py" "$w" "$ARCHIVE" "$w/recheck"
python3 "$r/plot.py" "$w/recheck"
```
