# BP3 deployment baseline

The starting checkout was `b831f10136133a00f288c38b16bdfa9d311b6275` on `pf-rsf`. The tracked tree was clean. Untracked Example 1 and Example 2 assignments, diagnostic runs, ZIPs and figures already existed. The shared-node patch, 160,000 s crops, 8,000,000 s trajectories, server profiles and checkpoints are input evidence.

## Which earlier run the new input follows

| Evidence | SHA-256 | Meaning |
| --- | --- | --- |
| Example 1 deployment ZIP | `92baeb7cd7da0cc38606fcef4a6406f8485ee5735be4bb785e7e040798d0849a` | Old Picard/static stress case, 0.1 slip fraction and 0.1 logarithmic state budget. |
| Stress-composition deployment ZIP | `2cbc1e81e2a42b414b0293f95960d032c074339676adc71fe6a3b6c69b0dab32` | Same bytes as the copy beside the downloaded server run. |
| Expanded production input in the latter ZIP | `6ff23c016880b74b3b683c619498186f9eb5c6474f1b03f883a1985e57347128` | Matches both the copied server directory's input and the previous maintained generator output. |
| Historical vertices and initial state ages | `710623919be54bd508ae87a8cd58d064742f252ca83fb35c110a04918f1c346a` | Same ordered 5,776 station table in the two deployments. |

The server log in the copied Documents run identifies ASPECT 3.1.0, deal.II 9.7.0, a Release build on 160 ranks, 552,081 cells, 27,330,334 DoFs, coupled Newton, and batched DG stress transport. At initialization the limiting state budget is 0.2, the raw age limit is 1,773.1915588 s at ID 2, and 0.99 times that limit gives the observed first step of 1,755.4596432 s. The log contains accepted intervals of 40,000,000 s and successive growth-limited proposals in a 1.25 ratio.

The 97-profile server archive carries no effective parameter dump or staged Slurm inputs. It cannot confirm unprinted values such as the 4,000,000 s first-step ceiling independently of the copied input. The package inherits that input's weakening-dependent slip budget (0.5 a/b on eligible stations), 25% growth, Newton tolerance 1e−8, linear tolerance 1e−9, 100 s initialization interval and 20 m normal-traction filter. The new prescription consumes the wall ramp's 1e−9 m/s plate-speed constant. The initial guess and the RSF reference speed remain independent.

To inspect the input and reproduce the table and effective-parameter comparison, build the plugin from the extracted ZIP as described in its README, then run from the worktree root.

```sh
python3 refactoring/phase-field-fault/example1/prescribed-slip/check_deployment.py \
  refactoring/phase-field-fault/results/stress-composition-inputs/bp3-stampede3.zip "$EXTRACTED/bp3"
python3 benchmarks/bp3_qd_thrust/make_historical_vertices.py --verify-shipped "$EXTRACTED/bp3/historical-vertices.txt"
```

The comparison expands both inputs with the same binary and extension and checks every active parameter value. The only effective change is the selection. The historical input already resolves the new extension's default cutoff of 40,000 m. The new input writes it explicitly.

```diff
+    set Slip speed prescription = BP3 deep creep
+    set Deep creep start arclength = 40000
```

For a fresh fully frictional control, change the first of these settings to `none`. The original 40 km pilot continues to use the default. The two historical resolution controls which include the production input explicitly select `none`.

The prescribed station at 40 km is a shared vertex. The free element immediately above it uses both endpoint rates. In an accepted profile, the second comment line records inclusive runs of prescribed material IDs as read from the core. The startup checker independently computes the expected set from the straight vertex coordinates. The traction CSV reports mechanical shear, its difference from radiation damping, raw and friction-used compression at every ID. At a prescribed ID a reaction can contribute to the shear, and the CSV leaves the frictional-shear entry empty.

## Local deployment checks

The following replay launches the shipped plugin and executable, checks step 1, resumes through step 3, and resumes once more through step 4 with the sparse production output cadence. It uses a 250 × 125 m box, 16 regenerated stations and an interior creep cutoff at station 8. It uses two MPI ranks, one thread per rank, and the production timestep criteria. The historical table and exact production parameter validation are separate checks.

```sh
export PATH="/opt/openmpi/5.0.6/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -Bu refactoring/phase-field-fault/results/bp3-fresh-start/local_launch.py \
  "$EXTRACTED/bp3" "$CROP" --ranks 2 --creep-at-id 8
python3 "$EXTRACTED/bp3/tools/check_historical.py" "$CROP/historical-output" --through-step 3
python3 "$EXTRACTED/bp3/tools/tractions.py" "$CROP/historical-output/fault-profile-0000003.txt"
```

The two-rank run used the extracted extension and the installed core at `294e7bb235a98e3cbe29d18f6d6785cfbc20255e`. The crop contained 1,388 cells with 3.90625 m finest spacing. Eight stations solved friction and eight slid at plate speed. The reference arclength of the first prescribed station, ID 8, was 76.9800358919501 m. The accepted clocks were 0, 1,755.459643223, 3,896.218441979, 6,505.802570932 and 9,686.905658358 s. The startup checks passed the checkpoint after step 1 and the continuation through step 3. Step 4 advanced with the sparse production cadence and preserved all four startup frames. No physical timestep ceiling or solver tolerance was overridden.

Independent comparisons on the native fields gave a maximum phase error of 4.26e−8 and maximum errors of 1.48e−17 and 1.93e−17 m/s in the x and y wall components. The initial raw normal and mechanical shear projections agreed with the reconstructed values to 1.88e−6 and 7.17e−6 Pa over all IDs. The direct cut integrals at the base, mid-depth and surface were 1.0044863, 1.0044852 and 1.0045032. All passed the existing 1% tolerance.

The traction CSV conversion preserved mechanical shear and both compressions at all 16 IDs. At step 3, ID 7 had a free speed of 4.491387730829016e−10 m/s and ID 8 retained 1e−9 m/s. The mechanical shear at ID 8 was 26,546,045.329541 Pa. Subtracting radiation damping gave 26,546,045.32491656 Pa. The converter labelled the row prescribed and left its frictional shear blank. The cumulative slip and exponential age updates were checked independently on every material ID through accepted step 3.
