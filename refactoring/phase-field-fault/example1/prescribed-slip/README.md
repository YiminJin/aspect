# Prescribed slip on the BP3 deep continuation

The package for a **fresh** Stampede3 calculation is `bp3-deep-creep-stampede3.zip` in this directory. SHA-256 is `0bb15dae27748bbcfcedde70799116b5f6684c063a13ae4fd395eb24e979eb5d`. Build the ASPECT core at `294e7bb235a98e3cbe29d18f6d6785cfbc20255e` and compile the shipped plugin against its SDK. The archived, all-friction server run remains a separate experiment. The core's default leaves every station free.

The only new scientific choice is in the material section of the historical production input.

```prm
subsection Material model
  subsection Phase field fault
    set Slip speed prescription = BP3 deep creep
    set Deep creep start arclength = 40000
  end
end
```

One change, `set Slip speed prescription = none`, restores full-fault friction on a fresh start. Both the rule and the integrated boundary velocity use the plate speed of 1 nm/s. Positive speed is updip under the existing slip sense. The initial speed is an initial guess for free stations, and the RSF reference speed is a constitutive parameter.

### Local qualification

| Measurement | Expected | Observed |
|---|---:|---:|
| Full historical model after material setup | 4,001 free, 1,775 prescribed | All 5,776 IDs agree. Last free ID 4000 at 39,990.004543 m. First imposed ID 4001 at 40,000 m. ID 4002 at 40,009.997197 m. |
| Control after changing just the selector | All 5,776 free | All 5,776 free |
| First assembled deep speed, 0.02 m/s initial guess | 1 nm/s | 1 nm/s within 7e−25 m/s in Newton and Picard |
| Coarse last free station at 160,000 s | 0.9298782883 nm/s | 0.9298782883 nm/s |
| Fine last free station at 160,000 s | 0.9291456160 nm/s | 0.9291456160 nm/s |
| Interior of prescribed elements | 1 nm/s | Maximum deviation 2.07e−25 m/s across nine clocks on either mesh |
| Packaged startup and two continuations | Accept through step 1, resume through step 3, continue with production cadence | Reached step 4 at 9,686.905658 s on 1,388 cells, two ranks, eight free and eight imposed IDs |
| Original 40 km pilot | All stations free | All 179 histories match the previous two-rank values at 0, 400 and 900 s |

The four 2 km × 1 km crops used the archived age disturbance, walls, 20 m compression filter and eight steps of 20,000 s. All had two ranks and one numerical thread per rank. A is the fully frictional control. B imposes the plate speed from the original shared junction through the base. Local arclength at the junction is 577.350269 m. It represents 40 km in the full calculation. Ratios below are also numerically speeds in nm/s.

| Grid | Cells | Station spacing | A at junction | B two stations updip | B last free | B at junction |
|---|---:|---:|---:|---:|---:|---:|
| Coarse | 5,564 | 9.954 m | 0.94345243 | 0.95008851 | 0.92987829 | 1 |
| Fine | 16,103 | 4.977 m | 0.94351879 | 0.94928659 | 0.92914562 | 1 |

**Figure.** In `junction.png`, the circles show the two ordinary ASPECT solutions at 160,000 s and the crosses show the archived solutions. Distance increases down dip. The vertical line marks the original shared node. Prescribing creep reproduces the trough one station updip. Refining moves the trough from −9.954 to −4.977 m and retains its depth of about 2% of the plate speed below both neighbors. The fully frictional control stays smooth. These short replays compare against the original reference without repeating 92.593 days. In the saved long runs the strict rate trough disappeared on days 81.71 and 88.43 while the last free station still showed a slip deficit of about 0.19 and 0.21 mm at one state time. Full-domain event timing, sustained compression and the long-term slip gradient under the new condition remain server measurements.

### What the checks consume

The material evaluates the selected kinematic rule at each initial material arclength once, stores one optional speed per ID, and releases the rule. On this machine the replicated array takes 92,416 bytes per rank for the historical table. The input parser rejects an active prescription on growing strips or an interior seed. The restart signature records the ordered constrained IDs and their speeds. A legacy checkpoint with no signature means that every station is free. An ineffective rule giving no constrained IDs has the same physical identity.

Both solvers stage the complete rate field before assembling the slip load. For Q1 label test function Nᵢ the section integrates χ Nᵢ (τ − R) over physical bulk area at Q8. Here χ has units of inverse metres, τ is resolved mechanical shear including slip relief, and R is the damped friction resistance at the interpolated rate, incoming age and friction-used compression. The row has units Pa m in plane strain. Prescribed rates enter all of those terms, including the segment shared with the last free station. Condensation eliminates their increments, so the corresponding reactions do not enter the free convergence norm. Lower-bound activity on free stations retains its existing Newton criterion. Picard solves the free section system against its current Stokes iterate. Newton includes the free response in its coupled bulk correction and line search. The ordinary post-accept hook advances stress, slip and RSF age together after the repeat decision. The timestep controller continues to see the completed rates and accepted history.

The crop observer uses accepted phase at the owned Q8 points, the public Q1 mechanical shear and filtered compression, measured speeds, and the previous accepted nodal ages. It evaluates the asinh law independently. The consistent shear projection preserves the tested shear moments, and the filter returns a Q1 compression field. This yields an independent integrated residual for every station, including the reaction, using the same physical quadrature. The original reference instead accumulated raw bulk shear and friction before acceptance. Both ranks integrate their own areas and reduce by material ID. The small mixed fixture separately samples the first actual Q3 Stokes load and compares the condensed tangent to residual differences at fixed incoming history. See MIXED.md for the fixed-state action, all initial targets, MPI, retry and checkpoint commands.

Accumulated slip on the last free station at 160,000 s was 0.1485505 mm coarse and 0.1484695 mm fine, next to 0.1600000 mm at the imposed junction. At that same shared node the signed driving-minus-resistance moment divided by its traction scale was −0.002228 coarse and −0.002209 fine. This moment measures the reaction and is omitted from the free-row norm.

A second run with the revision-stamped executable read the frozen reference archive and reproduced the first replay’s numerical comparisons exactly. Each replay matched all 36 archived profiles. Maximum absolute discrepancies were 4.14e−24 m/s in speed, 8.14e−20 m in slip, 9.32e−10 s in age, and 6.71e−8 Pa across the three traction columns. The largest independently recomputed normalized free residual was 1.20e−13 (limit 1e−12). The largest difference from an archived section row, including prescribed reactions, was 8.45e−15 of the reference row scale. Each frame had 81,956 strict interior deep samples on the coarse mesh and 312,072 on the fine mesh. The independent one-/two-rank five-station check measured a shared-element tangent contribution of 0.000943885446 Pa m. Deleting it from the action exceeds the observed centered-difference error by over nine orders of magnitude.

The matched rejected/clean and checkpoint/uninterrupted tests reproduced all accepted rates, ages, slip, section tractions and native stresses exactly on one rank. Both changes of active constraint set and changing the cutoff failed during restore. A target below the minimum and an active growing prescription failed at setup. The old fully frictional writer resumed with both the default selection and an all-free rule. The growing control with the default matched the old writer's two native frames, nine sections and energy ledger byte for byte. The existing all-free mature Newton suite also passed its Picard, Newton, active-bound, transported-stress, retry and input-admission controls. The Release unit suite passed 3,311 assertions in 78 cases.

The pinned core executable used for the final qualification has SHA-256 `f5b1c862d069dc08e2c36fa0bf1bd7bf52b45f959f9fa8328f666b57aedb94fb`. The plugin built from the archive against its installed SDK has SHA-256 `3abb440a6cc1eb84e49f8c0b9d99a76562c3a8dc65b6df7d447060548a9aa788`. The old independent checkpoint writer has SHA-256 `424c11cbee273367bd56eb77236241aeed288b94dbfa8c71773f19d424b57ddf`. The four pinned runs used up to two two-rank jobs concurrently. ASPECT reported about 130 and 120 wall seconds for free and imposed coarse runs, respectively, and about 340 s for each fine run, including the diagnostic. These are local qualification costs.

### Source order

1. `include/aspect/material_model/phase_field_fault/slip_speed_prescription.h` defines the registered arclength-to-optional-speed interface. `benchmarks/bp3_qd_thrust/historical_profile.cc` owns the BP3 cutoff and the plate speed also used by the wall loading.
2. `source/material_model/phase_field_fault.cc` configures the material-ID array, checks the signature on restart and supplies the accepted history for timestep control.
3. `source/reconstructed_fault/stokes_coupling.cc` stages speeds, assembles the load and section, eliminates constrained increments for Picard and Newton, and publishes history. `source/simulator/solver/mature_fault_newton.cc` consumes that section in the coupled correction and line search.
4. `benchmarks/bp3_qd_thrust/event_profiles.cc` writes the actual ranges of prescribed IDs. The shipped traction tool preserves mechanical shear and leaves the frictional-shear column blank on the prescribed rows where the applied reaction is unknown.

### Replay from the worktree root

Use a fresh output directory. The isolated reference archive here contains the original four station tables and crop inputs and the nine untouched public profiles and raw independently assembled row tables from each old run. Its SHA-256 is `0f9791f7d79b0b64ce2d03f9c141b31f4e2d293a4f9991c9805a21eee5c9be97`. The original unmodified experiment, diagnostic patch and 92.593-day outputs remain in their prior locations. The generator builds exclusively from maintained sources and refuses to overwrite an existing archive.

```bash
r=$PWD/refactoring/phase-field-fault/example1/prescribed-slip
d=$PWD/build-prescribed-slip-replay
mkdir "$d"
export PATH="/opt/openmpi/5.0.6/bin:$PATH"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake -S . -B build-6b/release -DCMAKE_INSTALL_PREFIX="$d/install" -DASPECT_INSTALL_EXAMPLES=ON
cmake --build build-6b/release --target aspect -j4
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -P build-6b/release/cmake_install.cmake
mkdir "$d/package" "$d/reference"
unzip -q "$r/bp3-deep-creep-stampede3.zip" -d "$d/package"
pkg="$d/package/bp3"
sdk="$d/install/lib/cmake/Aspect"
cmake -S "$pkg/plugins" -B "$pkg/plugins" -DAspect_DIR="$sdk"
cmake --build "$pkg/plugins" -j2
cmake -S "$r/crop_probe" -B "$d/probe" -DAspect_DIR="$sdk"
cmake --build "$d/probe" -j2
probe="$d/probe/libjunction_balance.release.so"
(cd "$pkg" && plugins/aspect-release --validate production.prm)
python3 "$r/check_deployment.py" refactoring/phase-field-fault/results/stress-composition-inputs/bp3-stampede3.zip "$pkg"
python3 "$r/full_setup.py" "$pkg" "$probe" "$d/full-setup"
tar xf "$r/junction-reference.tar.xz" -C "$d/reference"
for name in A-coarse B-coarse A-fine B-fine; do
  python3 "$r/crop.py" run "$d/reference/$name" "$d/$name" --package "$pkg" --probe "$probe"
done
MPLCONFIGDIR=/tmp/bp3-mpl python3 "$r/plot.py" "$d" "$d/reference" "$d/junction.png"
python3 refactoring/phase-field-fault/results/bp3-fresh-start/local_launch.py "$pkg" "$d/startup" --ranks 2 --creep-at-id 8
python3 "$pkg/tools/check_historical.py" "$d/startup/historical-output" --through-step 3
python3 "$pkg/tools/tractions.py" "$d/startup/historical-output/fault-profile-0000003.txt" > "$d/tractions.csv"
python3 "$r/check_deployment.py" refactoring/phase-field-fault/results/stress-composition-inputs/bp3-stampede3.zip \
  "$pkg" --profile "$d/startup/historical-output/fault-profile-0000003.txt"
python3 "$r/check_restart.py" build-stress-inputs/install/bin/aspect-release \
  build-stress-inputs/qualified/bp3/plugins/libbp3_qd.release.so "$pkg/plugins/aspect-release" \
  "$pkg/plugins/libbp3_qd.release.so" "$d/admission"
```

For the pilot copy the maintained `pilot.prm`, `bp3.prm`, `bp3-common.prm` and `vertices.txt` into a fresh directory, and make the extension available as `libbp3_qd.release.so` there. The actual replay used:

```bash
mkdir "$d/pilot"
cp benchmarks/bp3_qd_thrust/{pilot.prm,bp3.prm,bp3-common.prm,vertices.txt} "$d/pilot/"
ln -s "$pkg/plugins/libbp3_qd.release.so" "$d/pilot/libbp3_qd.release.so"
(cd "$d/pilot" && mpiexec -n 2 "$pkg/plugins/aspect-release" pilot.prm > run.log)
python3 benchmarks/bp3_qd_thrust/check_pilot.py "$d/pilot/output" --read-vtu \
  --mpi-output build-mature-transport/guarded-package/pilot/output
```

The existing all-free solver suite and the Release unit suite ran with the same installed executable. The plugin paths here are created by the build commands in MIXED.md.

```bash
python3 benchmarks/fixed_fault/coupled_newton/check.py "$d/install" \
  "$d/fixtures/probe/libmature_newton_probe.release.so" "$d/fixtures/layered/liblayered_moving_fault.release.so" \
  "$d/fixtures/ctests/libfixed_fault.release.so" "$d/default-newton" --mpiexec /opt/openmpi/5.0.6/bin/mpiexec
"$d/install/bin/aspect-release" --test
```

DEPLOYMENT.md identifies the previous server deck, the exact effective diff, the local crop overrides and both contact checks. The README inside the ZIP gives the build environment and the fresh-launch command. No full-grid solve or server submission was part of the qualification.
