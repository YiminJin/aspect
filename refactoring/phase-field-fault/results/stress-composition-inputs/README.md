# Initial stress and incoming rock in the two fault formulations

The reviewed numerical parent is `d59b4e5f4`. The production changes are `3cb00bb11` (composition sources) and `760c4bbd3` (native state available to observers immediately after initial composition setup). The archives in this directory pin the latter revision. The earlier installation from the [formed-mechanics qualification](../formed-mechanics/README.md) has the same production source as the reviewed parent. Its executable, fields and checkpoint were preserved for these comparisons.

## Inputs and call path

The BP3 initial model `BP3 historical AT1` returns its phase only for `phase_field` and zero for each stress. The merged input has the following inlet. The separately prescribed 50 MPa compression and 26.546122365133367 MPa thrust shear continue to enter the fault balance.

```text
subsection Boundary composition model
  set Fixed composition boundary indicators = left, right, bottom, top
  set List of model names = function
  subsection Function
    set Function expression = 0; 0; 0; 0
  end
end
```

The granite defines xx, yy and xy in Pa followed by the existing seed phase. Change the third initial entry to change the specimen's initial shear. The third boundary entry controls the shear carried by incoming rock independently.

```text
subsection Initial composition model
  set List of model names = function
  subsection Function
    set Variable names = x,y
    set Function constants = yc=0.375, xtip=1.125, taper=0.125, halfwidth=0.125, peak=0.95
    set Function expression = 0; 0; 52500004.2031734; peak * max(0, 1-abs(y-yc)/halfwidth)^2 * \
                              min(1, max(0, (xtip-x)/taper))^2
  end
end
subsection Boundary composition model
  set Fixed composition boundary indicators = left, right
  set List of model names = function
  subsection Function
    set Function expression = 0; 0; 52500004.2031734; 0
  end
end
```

1. ASPECT populates the DG composition fields, then signals `post_set_initial_state`. `PhaseFieldFault` binds `StripMaterialHistory::initialize_native_history` to this signal. It evaluates the three named polynomials in each owned cell at the native points and recovers zz = −(xx + yy). The mature initial solve already reads the initialized FE fields. The growing cohesive strain and strip friction history retain their own initialization. On resume, `post_resume_load_user_data` restores the archived records after mesh restoration.
2. For a physical attempt `Transport::advance_fault_stress_fields` reads the accepted DG tensor and velocity. `BoundaryComposition::Manager::stage_time_boundary_composition` supplies the selected boundary models and their operators to the tensor and scalar callers. The tensor operator blends the three stages around the same substep parent. Incoming stress uses the boundary ID, mapped face point and stage clock. Outflow uses the interior trace. Growing inflow has zero recoverable cohesive strain. A failed attempt can discard all of these transported coefficients.
3. The mature solve rotates and relaxes the transported tensor for the section balance and weak Stokes load. The growing solver samples the transported stress and cohesive strain into the native midpoint parent. Both publish their own accepted mechanics after the repeat decision. The weak operator, friction law, angular selection, damage solve, subcycling and checkpoint format retain their previous contracts.

For a source review start in `source/material_model/phase_field_fault.cc`, `source/material_model/phase_field_fault/strip_material_history.cc`, `source/simulator/solver/explicit_composition.cc` and `source/boundary_composition/interface.cc`. The optional stage-time interface lets `function` use an independent clock for explicit fields, `box` use the prescribed per-face constants, and the layered benchmark query its accepted column snapshot. An implicit-only plugin can run on a closed wall. A request for its value on an actual explicit inlet reports the unsupported plugin. The ordinary boundary clock for implicit fields is preserved.

## Replay from the worktree root

The following uses the existing Release build and a fresh prefix. Use fresh output destinations for the checks. The example package drivers refuse to replace an archive.

```sh
R=$PWD/refactoring/phase-field-fault/results/stress-composition-inputs
export PREFIX=$PWD/build-stress-inputs/install WORK=$PWD/build-stress-inputs/qualified
export BASELINE=$PWD/build-formed-mechanics/final
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake -S . -B build-6b/release -DCMAKE_INSTALL_PREFIX="$PREFIX" -DASPECT_INSTALL_EXAMPLES=ON
cmake --build build-6b/release --target aspect -j3
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -P build-6b/release/cmake_install.cmake
bash "$R/check_packages.sh" bp3
bash "$R/check_packages.sh" granite
```

To rebuild the archives into a fresh directory and check their identity:

```sh
mkdir "$WORK/repacked"
python3 -B benchmarks/bp3_qd_thrust/stampede3/package.py "$WORK/repacked/bp3-stampede3.zip"
python3 -B refactoring/phase-field-fault/results/fault-parcel/package_granite.py "$WORK/repacked/example2_granite.zip"
cmp "$R/bp3-stampede3.zip" "$WORK/repacked/bp3-stampede3.zip"
cmp "$R/example2_granite.zip" "$WORK/repacked/example2_granite.zip"
sha256sum "$R"/*.zip
```

The two-cell [inflow measurements and plotting command](INFLOW.md) exercise both signed normal flow directions on the same wall. [layered.sh](layered.sh) rebuilds the column plugin against the installation and compares accepted labels, tensors, stage queries and wall work with the archived case.

## Measured package comparisons

The final Release executable reported `760c4bbd3`, SHA-256 `424c11cbee273367bd56eb77236241aeed288b94dbfa8c71773f19d424b57ddf`. Each MPI run used two ranks with one thread per rank. The two ZIPs reproduced byte for byte when regenerated in a fresh directory.

| Local archive | SHA-256 | Installed plugin SHA-256 |
|---|---|---|
| `bp3-stampede3.zip` | `2cbc1e81e2a42b414b0293f95960d032c074339676adc71fe6a3b6c69b0dab32` | `a05e76523214052a61fd6b535f80f7ff30c328d53071c8943855fe7572283f5f` |
| `example2_granite.zip` | `e3ba6462959f3a45d90afbf8e4094762d0373ad0fdf3c4cd576735ec9d6be96f` | `107f8bb0a545f142480ce691085ec8ca302a727972fe0ef8d31415bfe47e72b4` |

* **BP3.** The extracted full deck passed syntax validation and inspection of the executable's merged JSON. The shipped 5,776-vertex table verified. The local 1,388-cell crop solved with 16 material IDs. Its own checkpoints continued the run through 0, 1755.4596432233723, 3896.2184419825326, 6506.038054754817 and 9687.713629712427 s. The five Newton counts were 1, 2, 4, 4 and 4. All station data, pressure, velocity, phase, temperature and the three stored and physical stress components on 5,552 bulk patches per clock matched the preceding transport-on release exactly. The last peak was 4.115020134e−10 m/s. Full-grid physical execution remains for Stampede3.
* **Granite.** All three extracted inputs passed syntax validation. On the two-rank startup, all 31,536 native points on the final 738-cell mesh had xy = 52,500,004.2031734 Pa and zero xx, yy, zz and recoverable strain. The 48-strip startup advanced to 7.5 µs. The migrated input also continued generation 01 written by the earlier executable to 15 µs. All compared native, FE, strip and physical ledger entries matched the same-backend reference exactly at the measured clocks, including the phase coefficients and native phase. The nonlinear residuals passed their original bounds. The long growth inputs were validated only.

| Granite endpoint | Peak signed rate on strip 19 (µm/s) | Rate on strip 35 (µm/s) | Interval external work (J/m) |
|---:|---:|---:|---:|
| 7.5 µs, fresh | 1.000138722255397 | 1.000005067855620 | 0.5906265461586870 |
| 15 µs, previous checkpoint | 1.000416226343959 | 1.000015203406875 | 0.5906295439043515 |

## Regression evidence

[Initial state and adaptive history](INITIAL.md) gives the previous executable's first failed value, the final refined polynomial samples, the pre-solve observer, the deliberately invalid zz and a loaded positive-rate remesh/retry/restart. [Inflow and projection](INFLOW.md) gives independent quadrature, receiving stresses and loads, subcycling, units, signs and MPI identity. Temperature and phase retain their ordinary callers.

The final parameter compatibility suite built an external law against the installed SDK. Explicit legacy prestress in either material subsection and explicit legacy exterior stress failed with the respective composition migration diagnostic. New prestress left cohesive strain and accumulated slip zero. Identical physical law values under canonical and legacy spellings retained their accepted results. The existing Release unit suite passed 3,311 assertions in 78 test cases.

```sh
aspect=$PREFIX/bin/aspect-release
cmake -S "$PREFIX/benchmarks/growing_fault/parameter_compatibility" -B "$WORK/plugins/parameter" \
  -DAspect_DIR="$PREFIX/lib/cmake/Aspect"
cmake --build "$WORK/plugins/parameter" -j1
python3 -Bu "$PREFIX/benchmarks/growing_fault/parameter_compatibility/check.py" "$aspect" \
  "$WORK/plugins/parameter/libfault_parameter_probe.release.so" "$WORK/interface-release"
mkdir "$WORK/unit"
(cd "$WORK/unit" && "$aspect" --test)
```

For the independent scalar controls use the regression build in [INFLOW.md](INFLOW.md). Both field orders in the mixed explicit/implicit suite reproduced the signed tracer to 3.05e−16 on the first core commit. The `box` and `function` inlet values gave identical coefficients. The implicit-only plugin was accepted at rest and diagnosed on an actual inlet. On the final core the bounded-phase suite matched one and two ranks exactly in both translation directions. Its largest nodal error was 5.11e−15. Freezing limiting until the endpoint changed the result by 0.00604. The three-field retry reproduced the clean coefficients exactly.

```sh
reg=$PWD/build-stress-inputs/inflow/regression
cmake --build "$reg" --target explicit_dg_compositions fixed_fault -j1
python3 -Bu benchmarks/explicit_dg_transport/check.py "$aspect" "$reg" build-stress-inputs/scalar-mixed --only mixed
python3 -Bu benchmarks/explicit_dg_transport/check.py "$aspect" "$reg" build-stress-inputs/scalar-phase --only phase
ASPECT_SOURCE_DIR=$PWD python3 -Bu benchmarks/fixed_fault/check_lifecycle.py "$aspect" \
  "$reg/libfixed_fault.release.so" "$WORK/mature-lifecycle"
```

The historical material-specific launch inputs and their replayers under `results/mature-stress-transport` belong to their pinned executable. They remain available with the original measurements and archives.

The translated-shear Picard/Newton driver also ran on the final executable. In the Newton run the named components gave 0.0755989521878976 m/s at 12.5 ms. The reordered two-rank run reproduced that speed and the independent stress to 3.11e−15 Pa. The clean/retried Newton check and the independent homogeneous clock check passed.

```sh
cmake -S "$PREFIX/benchmarks/fixed_fault/coupled_newton" -B "$WORK/plugins/newton" \
  -DAspect_DIR="$PREFIX/lib/cmake/Aspect"
cmake --build "$WORK/plugins/newton" -j1
python3 -Bu benchmarks/fixed_fault/coupled_newton/check.py "$PREFIX" \
  "$WORK/plugins/newton/libmature_newton_probe.release.so" \
  build-stress-inputs/layered-replay/plugin/liblayered_moving_fault.release.so \
  "$reg/libfixed_fault.release.so" "$WORK/newton"
```
