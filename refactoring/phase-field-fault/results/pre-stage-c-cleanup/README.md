# Source cleanup before signed nodal friction

The [stationary 45° reading map](../../IMPLEMENTATION.md#read-the-stationary-45-finite-slip-case) follows a bulk quadrature point to the two adjacent vertices, back into the momentum equation, and through accepted-history publication. It identifies the separate material integration stations proposed for C1.

## Revisions and scope

The experimental branch started at `5a20641882347ae7c6c896814dfc3fa4dc8d8e8e`. The tracked tree was clean. The untracked assignment and review files, example 1 and 2 archives, and earlier run directories were present at the start. There were no local C1 source edits to reconcile. The [production inventory](production-inventory.tsv) covers all 137 changed paths under `include/aspect` and `source` between the ASPECT 3.1.0 release (`0d97d2d3311154ca3f01d801b18f3945dc8b8bad`) and the starting revision. The status letter is Git's change relative to that release.

The pinned parent executable is in the ignored build directory `build-maxwell-curve/pre-stage-c-5a2064188/bin/aspect-release`, SHA-256 `1d24acf6aa5e2f8812ab226ff902233686eb389f2fd9351fc4dd6b226eda0dfa`. It matches the recorded Stage B binary, including its older configure-time banner. The final production revision is `8bd477b0bde5b5c11f389fdc501df77e85282d31`, executable SHA-256 `8e854ab0b844f083bb59b102aa8328f9f088e687c31ad88e4eeb913baae70235`. Subsequent benchmark and documentation commits do not enter the executable.

| Owner and consumers | Reading path and decision | Verification |
| --- | --- | --- |
| Material dispatch, Simulator and plugins | `PhaseFieldFault::uses_growing_strips()` → `uses_coupled_phase_mechanics()`. The midpoint phase method selects the native cohesive history and coupled bulk solve, including frozen prescribed curves. The old public spelling forwards for external source compatibility. Private `require_mature_trace()` → `require_accepted_trace()` checks the persistent trace used by the accessor. | Curved Stokes trace, ordinary signed strip roots, both nodal cases, rebuilt affected plugins. |
| Geometry and force transfer | `MaterialFaultTrace::Projection::shape_values()` supplies the two projected Q1 values used by interpolation, section reduction, normalized profile loads and nodal moments. No extra projection or integration. Balanced loading retains its difference-form interpolation around the reference speed. The differentiated nodal force columns retain their original scalar expressions. | Independent Stokes/section virtual work, Stage B nodal balance and signed work, moving tangent dump and accepted FE solution. |
| Material declarations | `FaultInputCompatibility` now tracks each declared scope with its validator in one map. Raw SDK declarations can register a scope before a typed validator is available. Both `observe_entry` overloads use one path decoder. | Nested SDK coefficients, different native ranges, omitted/explicit defaults, numeric spellings, conflicting aliases and consumed compression. |
| Phase, geometry, rheology and history | Bulk phase laws, Bernstein bounds and SIPG fracture rows have independent callers. The section and curve operators own geometry and measures. Maxwell response, resistance laws and accepted history have distinct units and lifetimes. The history object shared by both coupled routes retains its public type and archive. `GrowingFault::advance_step` calls the concrete stage solver. Its name is kept for the C1 branch point. | Fault-free affine AT1 with an SDK law loaded, growing and curved checkpoint continuations, zero-growth finite slip. |
| Core hooks, output and timing | Shared Stokes cell operators, DG transport, boundary clocks, AMR transfer, timestep reactions and checkpoint layout were reviewed in the release delta. This increment changes the dispatch predicate at the existing core and checkpoint call sites. Native-history export and mesh refinement need the history owner. Mature statistics, vertex slip output and balanced-loading orientation need the accepted trace. Actual strip friction is selected inside the stage by the absence of a prescribed cohesive curve. | Zero-difference FE, native and label frames, wrong-route reporter and checkpoint guards, pilot transfer checks. |
| Small headers | The AT1 include preserves a public include path. The section balance header retains the existing include path to the Stokes coupling implementation. Keep the coherent geometry, law, stage and transport operators in their current files. No production files moved. | No SDK include migration. The plugins compile against the current headers. |

The bulk Stokes patch and formed-reduction adapters choose the trial operator and history exporter. The transport and initial-stress probes need the native quadrature and stress storage. The public-input and SDK adapters choose material setup and property observation. The BP3 adapter needs the prescribed trace for its loading orientation. None of these checks makes the prescribed nodal pilot a per-strip resistance law.

## Input compatibility decision

deal.II 9.6.2 supplies declarations, cloned patterns, scalar conversions, relative subsection reads and writes, and assignment actions. The resolver uses an action with `execute_action=false` at registration to distinguish a value written explicitly at its default from an omission. `declare_alias` addresses an entry in the *current* subsection. It cannot resolve the public material subsection, the historical subsection and Simple viscosity across different scopes. The mandatory-entry query does not report assignments to optional parameters. An external law may declare unknown nested keys using an ordinary `ParameterHandler &`. For those callbacks the XML view retains encoded subsection boundaries, literal periods such as the one in `Dashpot impedance (Pa.s/m)`, and machine-readable patterns. The typed declaration API can additionally preserve an opaque validator by cloning it. The public APIs and the active formulation's physical defaults and ranges are retained.

A **canonical-only migration** could retire the cross-scope copies, alias conflicts, historical selector and its special treatment of Simple viscosity. In the tracked benchmark/test/cookbook decks, `benchmarks/growing_fault/onecut.prm` directly uses the old material selector and subsection. The adiabatic-pressure and prescribed-compression decks include it. Other `Growing fault` subsections in the granite inputs belong to other plugins. Generated compatibility fixtures, archived inputs and out-of-tree laws also need a transition. Move root friction pressure and any intended Simple viscosity into the public material subsection. A legacy growing deck with only Simple viscosity uses the growing Maxwell default, so blindly copying that entry would change its relaxation time.

A single spelling still has to select omitted physical defaults. Mature/strip defaults are respectively G = 10¹⁰/10⁶ Pa, viscosity = 5×10²⁴/10⁸ Pa s, RSF initial age = 1/10 s, direct effect = 0.01/0.015, evolution effect = 0.015/0.02, reference speed = 10⁻⁶/10⁻³ m/s and damping = 0/1000 Pa s/m. Default compression is resolved on the trace and prescribed on ordinary strips. A canonical-only SDK needs an explicit contract for route-specific defaults, admissibility and validator ranges, including raw callbacks currently invoked in both native subsections. Preserving the rule that an explicitly supplied inapplicable setting fails still requires observing assignments. These decisions are separate from C1.

## Matched controls

All comparisons used Release, deal.II 9.6.2, GCC 12.4, one MPI rank and one thread. The Stage B cases used the frozen 64×32 mesh, order-six native quadrature, distributed Krylov and a 10 ms step. The [Stage B report and spatial figure](../finite-slip-45/README.md) give the reference fields and physical budgets.

| Control | Parent and cleanup |
| --- | --- |
| Unit suite and plugins | 3,525 assertions in 86 cases passed on the final build. All seven plugin directories with changed callers and the two transfer pilots compiled. |
| Public growing seed, old expanded input, continued generation 02 | All 18 scientific CSVs in the fresh runs were byte-identical. At 0, 5, 10 and 15 ms FE coefficients, native stress/strain, section membership, signed rates, slip, compression and work matched. The old 5 ms checkpoint reproduced 10 and 15 ms. At 15 ms section 0 has +0.007756194835391 m/s, and frictional work is 0.01873896665915 J/m for that interval. |
| Curved prescribed Stokes trace | All five label histories and three accepted Cartesian stress arrays were identical at 0, 12.5 and 25 ms, including the continued endpoint. Vertex 4 ends at +0.16971594951575836 m/s. The independent middle-vertex perturbation gave normalized section and Stokes virtual work of 0.49423596829273664 and 0.4942359682927358 m on both builds. |
| Stationary 45° dashpot | All physical gates passed. All four signed speeds and 0.4022383373287854 J/m of accepted work were identical. |
| Translating 45° dashpot, 6 m/s | Both builds fail the same three physical checks. Rigid midpoint and recovered maximum stress errors are 675.675058 and 745.558700 Pa against 600 Pa. In cell `457_0:`, row 3856, the signed slip term is −17.6597295561 Pa m versus −17.0361852278 ± 0.3407237046 Pa m. Total force +0.00512220956 Pa m, four signed speeds, work 0.4005256050115784 J/m, and the published stress budget all pass. |
| Stationary and moving field comparison | Each of the nine CSVs per case is byte-identical, including the 137,216 FE coefficients at each clock, every native point, recovered values, nodal values and work. Both builds took one prescribed correction and zero retries per case. |
| Material settings, SDK and pressure | Omitted growing coefficients yield 75.978862642462 Pa shear at 5 ms. Changing viscosity to 10⁶ Pa s gives 75.791283904269 Pa, and doubling G at the original viscosity gives 151.954055339141 Pa. The plugin recovered impedance 750, 1500 and 2500 Pa s/m with the distinct nested coefficients. Both invalid cross-route ranges rejected. SDK check outputs matched byte for byte. The strip pressure check measured 248.350246981238 Pa at 0.967004940 m depth, consistent with 200 Pa + 50 Pa/m × depth. |

**Rounding during cleanup.** The first version shared a two-element array in the nodal-force Jacobian columns as well. At the rigid moving trial every residual agreed, but 1,958 entries in the four border columns differed. The first entry (3418,37347) was 2.968099492903216e−12 versus 2.9680994929032156e−12 in solver coordinates. The accepted moving FE solution then exceeded the existing same-mesh comparison at cell `1220_0:`, component 6, local basis 0, by 2.0702e−12 Pa against 1.8569e−12 Pa allowed. Restoring only those two scalar accumulation expressions reproduced all 2,234,871 ordered Jacobian entries and 37,347 residual entries byte for byte. The diagnostic inserted a binary dump immediately after the Stage B adapter’s `op.assemble_stage(op.initial, EvaluationMode::linearization)` call. It wrote Jacobian entries in map order as (uint64 row, uint64 column, double value), followed in a separate file by `base.residual[i]` for each owned row. On this layout the parent/final SHA-256 hashes were `53fc382526e5e994e4713d4703289a74785c33d3e5f1b88e26029a49af2cefcc` for the matrix and `9d8b4bd23b7720c04954737b88869655f551335d9f92244714166f828a088726` for the residual. The existing field and physical tolerances were retained.

**Historical public-input test.** Both unmodified builds returned 0.1911875 m/s at the first vertex at 12.5 ms. The old checker expected 0.190875 m/s by evaluating the wall traction at the endpoint. The mature dashpot sees 20 V = 3.85 − (0.02 + 0.00625) Pa at the first midpoint. At 25 ms the incoming stress is spatially variable. Summing the two equally weighted force rows gives a mean rate of 0.1905625 m/s. The checker now compares both pointwise histories to the equivalent scalar-shear input at every clock, checks both first-stage rates independently, and checks the midpoint mean with the original 2e−12 m/s tolerance. The opposite-route checkpoint guard also requires the current transported-stress archive diagnostic. The complete adjusted checker passed on both builds with identical output, including both cross-formulation restarts and both changed-law rejections.

For C1, the optional RSF timestepper indexes accepted age, material coefficients and completed speed together. Ordinary strip roots and prescribed Stokes vertices already supply one speed per law state. A C1 station needs its own adjacent-node interpolation before age prediction, retry selection and accepted age update. The experiment's translating stress and slip-force investigation remains open.

## Reproduce the comparison

From the worktree root, use a fresh run directory. The original run used `/tmp/pre-c-cleanup` with separate parent and candidate outputs. The command below uses the retained parent binary and its archived source and headers. The candidate uses the existing Release build tree. The public-input checker in the final checkout is used for both binaries.

```bash
set -eu
w=$(mktemp -d /tmp/pre-c-replay.XXXXXXXX)
r=$PWD/refactoring/phase-field-fault/results
g=$PWD/benchmarks/growing_fault
b=$PWD/build-maxwell-curve/release
export ASPECT_SOURCE_DIR=$PWD DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
mkdir -p "$w"/{base,final}/bin
git archive 5a2064188 include benchmarks | tar -x -C "$w/base"
ln -s "$PWD/build-maxwell-curve/pre-stage-c-5a2064188/bin/aspect-release" "$w/base/bin/aspect-release"
cmake --build "$b" --target aspect -j2
ln -s "$b/aspect-release" "$w/final/bin/aspect-release"
ln -s "$PWD/benchmarks" "$w/final/benchmarks"

build_plugin() {
  cmake -S "$1" -B "$2" -DAspect_DIR="$b" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ "${@:3}"
  cmake --build "$2" -j1
}
for side in base final; do
  root=$w/$side
  src=$root/benchmarks
  flags=()
  if test "$side" = base; then flags+=("-DCMAKE_CXX_FLAGS=-I$root/include"); fi
  for pair in 'nodal:growing_fault/nodal_friction' 'sdk:growing_fault/parameter_compatibility' \
              'transfer:fixed_fault/transfer_work' 'growing:growing_fault'; do
    build_plugin "$src/${pair#*:}" "$root/${pair%%:*}" "${flags[@]}"
  done
done
for pair in 'patch:fixed_fault/bulk_stokes_patch' 'bp3:bp3_qd_thrust' \
            'reduction:growing_fault/formed_reduction' 'initial:growing_fault/stress_initialization' \
            'transport:growing_fault/transport'; do
  build_plugin "$PWD/benchmarks/${pair#*:}" "$w/final/${pair%%:*}"
done

"$w/final/bin/aspect-release" --test
python3 -Bu "$r/canonical-material/compare_inputs.py" "$w/base" "$w/base/frames"
python3 -Bu "$r/canonical-material/compare_inputs.py" "$w/final" "$w/final/frames" --reference "$w/base/frames"
for side in base final; do
  root=$w/$side
  exe=$root/bin/aspect-release
  python3 -Bu "$g/parameter_compatibility/check.py" "$exe" "$root/sdk/libfault_parameter_probe.release.so" \
    "$root/sdk-check" > "$root/sdk.log"
  python3 -Bu "$g/check_interface.py" "$exe" "$root/growing/libgrowing_fault_checks.release.so" \
    "$root/interface" > "$root/interface.log"
  python3 -Bu "$PWD/benchmarks/fixed_fault/transfer_work/run.py" "$exe" \
    "$root/transfer/libtransfer_work.release.so" "$root/work"
  for pair in static:0 moving:6; do
    python3 -Bu "$g/nodal_friction/run.py" "$exe" "$root/nodal/libnodal_pilot.release.so" \
      "$root/${pair%%:*}" --mode finite-slip --cells 64 --speed "${pair#*:}" --ranks 1
  done
done
cmp "$w/base/sdk.log" "$w/final/sdk.log"
cmp "$w/base/interface.log" "$w/final/interface.log"
cmp "$w/base/work/work.json" "$w/final/work/work.json"
python3 -Bu "$g/check_material_settings.py" "$w/final/bin/aspect-release" "$w/final/settings"
python3 -Bu "$g/check_adiabatic_pressure.py" "$w/final/bin/aspect-release" \
  "$w/final/growing/libgrowing_fault_checks.release.so" "$w/final/pressure" profile
python3 -Bu "$r/pre-stage-c-cleanup/compare_dashpot.py" "$w/base" "$w/final" "$w/comparison"
```

The last command exits successfully only when the stationary physical checks pass, the moving case has exactly its three recorded failures, and the cross-build field, rate and work comparisons pass. The [original spatial comparison and plot command](../finite-slip-45/README.md) use the same manufactured profile and frozen budgets.

To repeat the inventory:

```sh
git diff --name-status 0d97d2d3311154ca3f01d801b18f3945dc8b8bad 5a20641882347ae7c6c896814dfc3fa4dc8d8e8e -- include/aspect source
git diff --stat 5a2064188 8bd477b0b -- include/aspect source benchmarks
```

## Revised assignment on the experimental branch

Parent c3c297f1f. The public-input deletion is b48560555 and the cleanup tip for C1 is 881a59273. The earlier 5a2064188 comparison above remains historical evidence. The tested material selector and settings are in Material model / Phase field fault. The old growing selector/subsection, root friction pressure override, cross-subsection viscosity copying, retired prestress/exterior spellings and dual-scope law declarations were removed. Simple model retains its ordinary ASPECT inputs. Both routes now require explicit Maxwell viscosity in Pa s. The factory resolves omitted formulation-dependent RSF coefficients.

| Canonical run | G (Pa), viscosity (Pa s) | f0, a, b, V0 (m/s), Dc (m), damping (Pa s/m), age (s) | Compression |
|---|---|---|---|
| Prescribed curved trace | 10, 10 | 0.6, 0.025, 0.015, 0.001, 0.008, 1, 10 | 5 Pa background plus resolved stress |
| Growing seed | 1e6, 1e8 | 0.6, 0.015, 0.02, 0.001, 0.01, 1000, 10 | ASPECT adiabatic profile. At 0.967004940 m the strip consumed 248.350246981238 Pa. |

Growing fresh and continued frames reproduced all FE coefficients, native histories, pressure and work at steps 0–3. Mature fresh and continued frames reproduced the five material IDs and all three accepted stress fields. The external registered law gave 750, 1500 and 2500 Pa s/m and the ordinary fault-free AT1 check gave 3.1171875 J/m. The public selector rejection, parameter validation, public-interface tests and unit suite passed (3,525 assertions, 86 cases).

A first tensor rule placed the same six-by-six abscissas directly in reference space. Its first physical x difference was 1.73e−18 m. It changed the recovered moving shear by up to 3.56e−6 Pa and published xy stress by 4.50e−6 Pa, outside the component comparison. The final ordinary Cartesian tensor rule maps the physical abscissa back along both cell edges. It preserves the old floating-point receiver locations, weights and point order on the comparison mesh. It allocates no material strips or strip roots. Assertions in the loaded material verify both conditions.

| 64 × 32, 10 ms, one thread per rank | Ranks | Knot slip / Maxwell / sum (Pa m) | Frictional work (J/m) | Corrections / rejected attempts |
|---|---:|---|---:|---|
| Stationary | 1, 2 | −18.5174883 / +18.5175926 / +0.000104335 | 0.402238337329 | 1 / 0 |
| Translating at 6 m/s | 1, 2 | −17.6597296 / +17.6648518 / +0.00512221 | 0.400525605012 | 1 / 0 |

The moving rigid-stage maximum remained 675.675058 Pa and the recovered maximum remained 745.558700 Pa, both against 600 Pa. The slip term remained 0.623544 Pa m from its −17.0361852 Pa m reference, against 0.340724 Pa m. All four signed rates, nodal slip and traction, native snapshots, local forces, FE coefficients and work were byte-identical for matched rank layouts. A forced repeat reproduced all nine clean serial CSVs. A separate 16 × 8 two-step test resumed from the first accepted checkpoint and reproduced the second vertex, native, FE and balance exports byte for byte. An adaptive startup traversed 128 and 512 cells and completed both accepted steps.

The reproduction uses the environment and plugin build commands above, with separate output trees and matching plugin headers for each binary. Generate the historical MPI fixtures with the parent runner. Generate the candidate fixtures with the current runner. For continuation, set End time to 0.02 and Steps between checkpoint to 1 on the 16 × 8 stationary fixture. In a second directory stop at 0.01, set Resume computation to true, and continue to 0.02.

~~~sh
python3 benchmarks/growing_fault/parameter_compatibility/check.py "$exe" "$sdk" "$out/sdk-check"
python3 benchmarks/growing_fault/check_interface.py "$exe" "$growing_plugin" "$out/interface"
python3 benchmarks/growing_fault/check_material_settings.py "$exe" "$out/settings"
python3 benchmarks/growing_fault/check_adiabatic_pressure.py "$exe" "$growing_plugin" "$out/pressure" profile
python3 refactoring/phase-field-fault/results/canonical-material/compare_inputs.py "$layout" "$out/frames" --reference "$parent_frames"
python3 benchmarks/growing_fault/nodal_friction/run.py "$exe" "$nodal_plugin" "$out/static-2" --mode finite-slip --cells 64 --speed 0 --ranks 2
python3 refactoring/phase-field-fault/results/pre-stage-c-cleanup/verify_removal.py "$parent_serial" "$parent_mpi" "$out" "$report"
~~~

Use speeds 0 and 6, ranks 1 and 2, and the serial stationary --retry fixture for the other comparison directories. The recorded list contains 61 identical exports. The working directories on this machine were /tmp/pre-c-cleanup/final, /tmp/pre-c-removal/base and /tmp/pre-c-removal/matched.
