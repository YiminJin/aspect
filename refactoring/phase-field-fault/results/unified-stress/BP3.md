# BP3 with one explicit DG SSPRK3 field method

In the 60° thrust input the three named compositions store the accepted plane-strain deviatoric stress perturbation in Pa. BP3 supplies the background compression and thrust shear separately to friction. Incoming material carries that background and zero perturbation. The full production deck uses the following settings.

```prm
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
subsection Compositional fields
  set Names of fields = stress_xx, stress_yy, stress_xy, phase_field
  set Types of fields = stress, stress, stress, generic
  set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3, static
end
subsection Material model
  subsection Phase field fault
    subsection Exterior parent stress
      set Function expression = 0; 0; 0
    end
  end
end
```

For Picard, set the solver line to `set Nonlinear solver scheme = single Advection, iterated Stokes`. The three stresses travel together with accepted rock velocity. The fixed trace, static AT1 phase, 50 MPa background compression, 26.546122365 MPa thrust shear, 20 m traction filter and RSF parameters are the same in both solvers.

## Deployment and comparison

The source ZIP pins `faea95bb12be5f784fdb7673400e40fe40dd5f7b`. Two independently generated archives were byte-identical, SHA-256 `ba1c08dfc171e158f08ec901b68997dd29f5856ea394f507d502a62ab8c12555`.

The scientific baseline is the transport-on build `1571296ecaaa715ad8f2955119dc928086ecbedd` and the source package in the preceding mature transport record, SHA-256 `f4ee1224d182ac7834d38949d48a40f031495d3bf8946680ef36837b5b85822c`. A separate output directory holds each run. The comparison uses the complete native frames of each step, including a dense final replay from each build's own step-3 checkpoint. The production-cadence continuation separately reaches step 4 with quiet output. The independent historical test checks phase, Q2 wall velocities, the traction filter, RSF and the two contact tractions.

The keyed comparison covers material ID, coordinates, station, age, slip, speed, section shear, raw and filtered compression and normal integral. The native comparison keeps all four ordered corners of each physical patch, including the two traces across a DG face. It compares velocity, pressure, temperature, phase and the output diagnostics `fault_tau_xx/yy/xy`. It also compares the stored `fault_stress_xx/yy/xy` of the preceding package to `stress_xx/yy/xy` of the new package by physical component. The archived BP3 tolerances apply to the original observables. The added comparisons of the three stored Float32 stresses use the same 1e−5 Pa absolute plus 2e−6 relative error budget as their physical stress diagnostics. The actual temperatures in K are checked to the same numerical precision. Raw native output is kept for every clock.

The extracted full-grid deck validated and its shipped table passed the independent check of all 5,776 coordinates and equilibrium ages. Its installed Release executable and extension had SHA-256 `336239682179167dfb7789dc3cf9c35389b44db129a1b7f61ddbc4c47bdbd7fe` and `f35bf7e6023669695d0e4a1c076f9cb12d6ae25be1c2516a8c8fd461548f6f84`, respectively. The extension's CMake configuration used `build-unified-stress/install/lib/cmake/Aspect`; its solver symlink resolved to `build-unified-stress/install/bin/aspect-release`. The packaged scientific input SHA-256 is `d0081a3ea2631063be456e0d48fa6984566eae46278cfe39c11f219faa671070`; its material vertex table is `710623919be54bd508ae87a8cd58d064742f252ca83fb35c110a04918f1c346a`. The loaded scientific settings differed only at `Names of fields` and `Compositional field methods`. The fresh input, restart inputs, plugin sources, physical data and executable paths are checked in the unpacked workflow.

| Accepted physical time (s) | Newton corrections | Grouped SSPRK3 substeps | Tensor transport wall time (s) |
|---:|---:|---:|---:|
| 0 | 1 | 0 | 0 |
| 1,755.4596432233723 | 2 | 1 | 0.0302004 |
| 3,896.2184419825326 | 4 | 1 | 0.0299467 |
| 6,506.038054754817 | 4 | 1 | 0.0285788 |
| 9,687.713629712427 | 4 | 1 | 0.0309878 |

The independently started two-rank calculations agreed exactly in every compared observable at all five clocks. Each frame had 16 material IDs, 1,388 bulk cells and 5,552 four-corner patches, including the hanging interfaces. The final peak speed was 4.115020134e−10 m/s. As an independent control, the resolution-specific startup test found a 4.26e−8 maximum phase error and wall velocity errors below 1.94e−17 m/s. The reconstructed initial raw normal and shear tractions matched the output to 1.99e−6 and 7.06e−6 Pa, respectively.

A private continuation also read the previous executable's step-3 checkpoint and accepted the same fourth step with the new input and installed binary. Its three stored stress components, physical diagnostics, temperature, pressure, velocities, phase and station fields were identical to the new build's own continuation. The four older PVTU files and their pieces remained byte-identical. The original field names remain visible in these retained frames; the new endpoint contains the three canonical composition names. The local test exercises the native ASPECT checkpoint reader. The Stampede3 launcher still binds production `resume` to the input, vertex table, extension and executable hashes saved when the run began.

As a negative control, exchanging the names of just the stored xx and xy arrays in a private copy of the genuine candidate's fourth frame left every `fault_tau_*` diagnostic unchanged. The physical-component comparison rejected 22,206 of the 22,208 xx corner samples, with a maximum error of 7,914.27 Pa. The current startup verifier also rejected the unmodified old expanded parameter file with its old field names and field-method mapping. The historical ZIP retains its original verifier and inputs.

![Accepted BP3 shear stress and fault speed](bp3.png)

At 9,687.714 s the upper-side shear perturbation at mid-height (left) and the speed at all 16 stations (right) coincide between builds. The left panel preserves the two bottom-corner values of each patch above y = 62.5 m, including jumps between DG traces. The right panel uses accepted full-precision material output. The field names changed while the stress carried with the rock and the solved fault response stayed the same.

## Reproduce from the worktree root

Use the Release core and SDK at this assignment's production revision. The older installed core and its outputs for the reference can be generated separately using the previous mature stress package and its own build and launch record. `O` below is the retained output root of that exact two-rank run. All three stages of the new crop run two local MPI ranks with one numerical thread per rank. The local driver changes the mesh extent and substitutes a two-rank MPI command for Stampede3's `ibrun`. The package's own launcher generates the fresh, resume and continuation inputs and checks the native checkpoints.

```sh
set -eu
ROOT=$PWD
I=$ROOT/build-unified-stress/install
O=$ROOT/build-mature-transport/guarded-package
R=$ROOT/refactoring/phase-field-fault/results
A=$R/unified-stress
B=$ROOT/benchmarks/bp3_qd_thrust
W=$ROOT/build-unified-stress/package-replay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$W"
python3 "$B/stampede3/package.py" "$W/reproduced.zip"
cmp "$W/reproduced.zip" "$A/bp3-stampede3.zip"
unzip -q "$A/bp3-stampede3.zip" -d "$W"
PKG=$W/bp3
cmake -S "$PKG/plugins" -B "$PKG/plugins" -DCMAKE_BUILD_TYPE=Release -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$PKG/plugins" -j2
cd "$PKG"
test "$(realpath plugins/aspect-release)" = "$I/bin/aspect-release"
sha256sum plugins/aspect-release plugins/libbp3_qd.release.so
./plugins/aspect-release --validate production.prm
python3 "$B/make_historical_vertices.py" --verify-shipped historical-vertices.txt
./plugins/aspect-release --output-json production.prm > "$W/production.json"
python3 "$R/bp3-fresh-start/local_launch.py" "$PKG" "$W/two-rank" --ranks 2
python3 "$PKG/tools/check_historical.py" "$W/two-rank/historical-output" --through-step 3
python3 "$R/mature-newton-scheme/replay_final.py" "$PKG" "$W/two-rank" "$W/dense"
python3 "$A/compare_package.py" "$R/mature-stress-transport/bp3-stampede3.zip" "$A/bp3-stampede3.zip" \
  "$O" "$W" "$W/compared"
python3 "$A/plot.py" "$W/compared" "$W/bp3.png"
python3 "$A/resume_previous.py" "$PKG" "$O/two-rank" "$W/two-rank" "$W/dense" "$W/from-previous"
```

On Stampede3, follow the packaged README. Build the extension in `$SCRATCH/bp3/plugins/` against the matching Release SDK. Submit from `$SCRATCH/bp3/`. The server run controls full-grid resource measurements and first-event timing.
