# The unchanged BP3 pilot and the public curved fault

Fresh Release runs on `cbff5ed69ea3f4ec297e3f447625272b5cef2b40` used one MPI process and one numerical thread. The executable was `build-newton-scheme/install/bin/aspect-release` (SHA-256 `de209e7376e0cfa42f077a883790039e7cd187b4756ac71b17cab514dac3efb9`). The observer in `build-newton-scheme/local/layered` and the BP3 plugin from `build-newton-scheme/package-final/bp3/plugins` were compiled against that installation's `lib/cmake/Aspect` SDK.

## 900 s BP3 pilot

The installed, unchanged input ran the original no-advection Picard schedule, with physical stress transport off. On 10,722 cells it reached 0, 400 and 900 s in 23 wall seconds. All 179 public material rows were byte-identical to the archived pilot at each clock. The load at the prescribed initial speed differed from the friction law by at most 1.49e−8 Pa. The maximum relative initial speed error was 0.000166304%, and five FE wall probes differed from the boundary function by at most 2.981e−16 m/s. The largest accepted slip increment divided by the critical slip distance was 6.250005718e−5 and the largest absolute log-age change was 0.05776585197.

The installed checker read the 0 and 900 s native frames. In an independent comparison against the archived pilot, all 42,888 ordered visualization patches matched by physical coordinates at each clock. Across both frames the maximum differences were zero in phase, 8.47e−22 m/s in velocity, 4.66e−10 Pa in pressure and 1.86e−9 Pa in a deviatoric stress component. The 400 s endpoint supplies labels and statistics. Its slip did not trigger a graphical frame.

## Public 16 × 16 curve

Each of the three choices reached 0, 12.5 and 25 ms from the initial conditions in the public curved input. Each passed the installed frozen-reference checker for five material IDs, 2,304 native samples per frame keyed by `(CellId, q)`, public headers and units, and slip increments integrated from the endpoint rates. The reference comes from `ae676e24095909196f885073b1146babce50292b`. The two Picard schedules gave byte-identical accepted label and native CSV files, and the startup messages reported the requested global scheme, actual mechanics solver and physical stress transport off in all three runs.

Maximum absolute differences from that frozen reference over all clocks, IDs and native samples are below. Stress is the largest error over the three in-plane deviatoric components.

| Global scheme | Slip speed (m/s) | Slip (m) | Age (s) | Pressure (Pa) | Stress (Pa) |
|---|---:|---:|---:|---:|---:|
| no Advection, iterated Stokes | 0 | 0 | 0 | 0 | 0 |
| single Advection, iterated Stokes | 0 | 0 | 0 | 0 | 0 |
| single Advection, iterated Newton Stokes | 4.18e−14 | 1.21e−16 | 1.40e−13 | 2.54e−13 | 3.42e−14 |

## Replay

Run the following with Bash from the checkout root after building the installed SDK, the layered probe and the standalone package as in `VERIFY.md` and `PACKAGE.md`. `R` must be a fresh result directory. The ASPECT binary loads the installed example files and separately built probe. The copied BP3 DSO has SHA-256 `14f50c20045d3a2ead59aa5fd86d16d2f458e6961830c3a41ea8ae060dcb7840`. The curved-fault observer has SHA-256 `8c38fe19cdf41db8af5cc7c471795e01d0d118c8156424d32633f73441ec9981`.

```bash
set -eu
W=$PWD/build-newton-scheme
I=$W/install
R=$W/public
B=$I/benchmarks/bp3_qd_thrust
C=$I/benchmarks/fixed_fault/curved_mature
L=$W/local/layered/liblayered_moving_fault.release.so
export ASPECT_SOURCE_DIR="$I" OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
mkdir "$R" "$R/pilot"
cp "$B"/{pilot.prm,bp3.prm,bp3-common.prm,vertices.txt} "$R/pilot/"
cp "$W/package-final/bp3/plugins/libbp3_qd.release.so" "$R/pilot/"
(cd "$R/pilot" && "$I/bin/aspect-release" pilot.prm > run.log 2>&1)
python3 -B "$B/check_pilot.py" "$R/pilot/output" --read-vtu

# Compare to the previously retained local pilot. Its independent replay
# procedure is in refactoring/phase-field-fault/results/bp3-fresh-start/README.md.
A=$PWD/build-bp3-fresh/science/output
for n in 00000 00001 00002; do
  cmp "$A/fault-labels-$n.txt" "$R/pilot/output/fault-labels-$n.txt"
done
python3 -B "$B/native_frames.py" "$A" "$R/pilot/output"

for mode in legacy picard newton; do
  D=$R/$mode
  mkdir "$D"
  cat > "$D/case.prm" <<PRM
include $C/curved_mature.prm
set Output directory = output
set Additional shared libraries = $L
subsection Postprocess
  set List of postprocessors = mature fault statistics, moving fault samples
end
PRM
  case $mode in
    picard) echo 'set Nonlinear solver scheme = single Advection, iterated Stokes' >> "$D/case.prm" ;;
    newton) echo 'set Nonlinear solver scheme = single Advection, iterated Newton Stokes' >> "$D/case.prm" ;;
  esac
  (cd "$D" && "$I/bin/aspect-release" case.prm > run.log 2>&1)
  python3 -B "$C/check_public_reference.py" "$D/output"
done
for f in "$R/legacy/output/"{fault-labels-*.txt,material-*.csv}; do
  cmp "$f" "$R/picard/output/${f##*/}"
done
```
