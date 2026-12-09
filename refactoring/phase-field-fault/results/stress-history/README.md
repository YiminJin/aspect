# Fault stress history handoff

## Stage A. Solver organization

The pre-patch branch was `42fc81296f6462db0a907959646a18cc298dbb23`. Its only changes since the reviewed parent `864b03ef7` were the 5 ms replay records and scripts. The Release executable preserved before reconfiguration had SHA-256 `41012338111a7a828259e434e9c10ca8aa201bb3d31471f6e95c02b421f69342`. Each build used its own SDK, benchmark plugin sources, DSOs, executable and output directories.

The mailbox SHA-256 was `b234cce3e09b556bd1ecef89a12e65aeebbfee3d9f7b2173d0d8fb3128947776`. Applying it with `git am --3way` produced `3db08e6d9` and `3d3a8e41f`. A temporary Git index rooted at the reviewed parent reproduced both expected tree IDs, `a6757139ad582f823d1249063707c3772d705bb2` and `ff5d52251b7cea233ac4f5b03deb142474210888`. On the actual branch the corresponding trees are `4f85a73883c103221abf2f99653809069f068017` and `039720b0391be18a9c06c1d8a9d49b730544f05d`.

The merged translation unit contains the direct solve and dispatch, followed by the Krylov implementation with their shared index alias. The nested section linearization carries the same replicated residuals, active flags and locally owned cell couplings. Including the former section header now includes its owning coupling header.

The merged source appeared in Release unity unit 53. The executable contains the local direct helper, public prescribed-row dispatch and distributed Krylov solve. The Stage A executable SHA-256 is `b12086aba0208b8e3450e24dad8d67a8c29162201bf60fe9e78e8f8caf0646d1`. Pre-patch and Stage A matched exactly on 60 correction summaries, 16 trace summaries and all 24 physical CSV shards. Each build passed 3,525 assertions in the stock serial suite. Three stock fixtures have rank-dependent expectations in a two-rank launch. Their first failures and the result with rank-aware fixtures are in the focused report.

```text
refactoring/phase-field-fault/results/stress-history/focused.md
```

Starting in the configured implementation checkout at the pre-patch revision, the following commands identify the mailbox, apply it and rebuild. Before applying the mail, preserve the pre-patch executable, configured headers, SDK and benchmark inputs. For each build, adjust the SDK's include directories to address its preserved headers and compile its four plugins as recorded in the focused report. The local build used GCC 12.4.0, deal.II 9.6.2 and Open MPI 5.0.6.

```sh
source build-pressure-velocity/env-bulk.sh
patch_file="$HOME/Downloads/fault-file-organization.patch"
release="$PWD/build-maxwell-curve/release"
handoff="$PWD/build-history-handoff"
git status --short --branch
sha256sum "$patch_file"
pre_patch=$(git rev-parse HEAD)
mkdir -p "$handoff/pre/prefix/bin"
cp "$release/aspect-release" "$handoff/pre/prefix/bin/"
git am --3way "$patch_file"
git log --oneline "$pre_patch"..HEAD
git diff --check "$pre_patch" HEAD
git rev-parse 'HEAD~1^{tree}' 'HEAD^{tree}'
cmake -S . -B "$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$release" --target aspect.exe.release -j2
mkdir -p "$handoff/A/prefix/bin"
cp "$release/aspect-release" "$handoff/A/prefix/bin/"
```

## Stage B. Material preparation and Simulator scheduling

`1dfc0db0b` is the transport change, compared against `3d3a8e41f`. The rebuild used the same configured Release target and SDK settings. Its executable SHA-256 is `3fcebaa09496e10b181f4ec02e927f6bc0acecb790f3382d88a493f43cbf5e25`.

`Simulator::assemble_and_solve_composition` schedules one collective call at the first owned stress component per field sweep. Each tensor component still emits its completion signal. Ordinary scalar compositions continue through `Transport::advance_composition`. Both routes call the same MPI check for prescribed DoFs.

`PhaseFieldFault::prepare_stress_history_for_attempt` owns the choice of accepted inputs. Its three DG blocks contain physical xx, yy and xy stress in Pa. A positive trial uses accepted velocity and the full attempted interval in seconds. The existing batched DG operator advects the tensor with the same stage-time incoming boundary values. For strips it also transports the projected accepted recoverable strain with zero exterior strain. Subtracting its DG input gives an arriving increment. The strip material projects that increment into the receiving native shear space and adds it once to the accepted strain. This dispatch uses the presence of strip history and also handles fixed cohesive phase.

At zero duration the trace projects its original DG parent. Strips clear attempt scratch and their mechanics use the accepted parent. A repeat re-enters preparation with its own step interval. The material’s `post_accept_timestep` subscriber still publishes the converged endpoint. The trace retains ownership of the bulk-minus-slip rotation and Stokes parent projection. These are ASPECT field-scheduling and branch-material changes. The spatial operator, time integration and checkpoint serialization use their previous implementations.

Both revisions reproduced the same accepted fields in the growing remesh and frozen cases and in the mature trace and scalar controls. The two-rank growing continuation reproduced the accepted DG and native history through 15 ms from the common 5 ms checkpoint. The mature continuation from the common 12.5 ms checkpoint reproduced 432 DG stress coefficients, 144 native quadrature records and all five material labels at 25 ms. The reports give the physical checks, clean and retry substep counts, checkpoint comparisons, fixture changes and commands for the corresponding runs.

```text
refactoring/phase-field-fault/results/stress-history/cohesive.md
refactoring/phase-field-fault/results/stress-history/trace.md
```

Read the dispatch, material contract and implementation, and shared transport operator in this order.

```text
source/simulator/solver_schemes.cc
include/aspect/material_model/phase_field_fault.h
source/material_model/phase_field_fault.cc
source/simulator/solver/dg_transport.cc
source/material_model/phase_field_fault/strip_material_history.cc
source/simulator/solver/fault_stokes_coupling.cc
```
