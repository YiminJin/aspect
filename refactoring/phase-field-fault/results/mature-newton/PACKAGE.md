# Historical BP3 fresh-start deployment

This is the historical no-advection Newton qualification at `b46834416`. For an exact replay, start the commands below in a checkout of that revision and use its core, benchmark sources and installed inputs together. The current one-line solver selection and commands are in the [global-scheme replay](../mature-newton-scheme/PACKAGE.md).

The standalone archive in this directory, `bp3-stampede3.zip`, pins the mature solver core at `96441032f034347564ed16b48ce922bd0b59862a`. Its SHA-256 is `c0a55e57c11b18fce8b717d35ee51aef3eae4f9356311d79b19fdecfb788f2d3`. Rebuilding the ZIP from the shipped benchmark sources reproduced those bytes.

The Stampede3 run starts from the prescribed 5,776 initial ages, zero accumulated slip and the static 60° trace. The scientific experiment uses the same 150 × 50 km domain, 57.735 km fault, 20 m compression filter, 100 s initialization interval, and adaptive physical timesteps as the qualified historical input. The launcher's two-node, 160-rank layout and checkpoint/startup procedure are shared with the earlier package. Production selects the coupled solver under the ordinary no-advection Stokes scheme.

```text
subsection Material model
  subsection Phase field fault
    set Mature fault solver = coupled Newton
  end
end
```

The default is Picard. Set the same entry to `Picard` in a separate fresh experiment to compare both methods. The 900 s pilot inherits the default. The previous Picard archive remains in the earlier fresh-start results with SHA-256 `cbfb491b99593165441aa98a87d8ba89901050fe09aca5252786b2ff034af28c`. The new entry is the only scientific input change. Every vertex and every other scientific, extension and launcher file in the ZIP matches the earlier delivery byte for byte. An installation built before the new selector was introduced rejected the production PRM during validation with an undeclared mature fault solver entry.

## Installed package results

The extracted full production input passed `--validate` with the installed Release executable. The effective parameter trees for the new deck and the previous archive's deck differed solely in the solver selection. All 5,776 input ages and coordinates passed the independent table check. The loaded extension was built in the final extracted package against `build-mature-newton/install/lib/cmake/Aspect`. Its executable link resolved to `build-mature-newton/install/bin/aspect-release`. The input, vertex table, archive, executable and loaded DSO hashes are in `package.sha256`. The compiled Git stamp comes from the build-tree configuration at `5d1372676`; the tested core sources are committed in `96441032f`.

The fully resolved crop had 1,388 cells and 16 material IDs. One thread on each of two local MPI ranks exercised every startup and continuation segment of the shipped launcher. The Newton correction counts for initialization and the four accepted steps were 1, 2, 4, 4 and 4. The production tolerances remained in effect. The first physical step accepted at 1,755.459643223372 s with peak rate 1.000018254997e−9 m/s. After restart, steps 2 and 3 accepted at 3,896.218441982533 and 6,506.038054754817 s. A second restart reached 9,687.713629712420 s at step 4 and retained the four original startup frames under the production write cadence. The independent startup checks recovered normal-slip-density integrals of 1.00448–1.00450 and a maximum 20 m filter residual of 6.45e−6 Pa through step 3. Step logs, native traction checks and accepted-history results are in `package-checks.txt`. Server convergence and event timing require the full-grid Stampede3 run.

## Reproduce locally

These commands start at the repository root and use a fresh destination. Point `ASPECT_PREFIX` to the installed core used for the local solver checks. The crop uses the production transfer resolution (3.90625 m in the band and both contacts) and shortens the box and vertex table for the local allocation. The full 150 × 50 km parameter deck is validated separately with its shipped vertex table.

```sh
set -eu
ROOT=$PWD
REC=$ROOT/refactoring/phase-field-fault/results/mature-newton
OLD=$ROOT/refactoring/phase-field-fault/results/bp3-fresh-start
BENCH=$ROOT/benchmarks/bp3_qd_thrust
ASPECT_PREFIX=$ROOT/build-mature-newton/install
WORK=$ROOT/build-mature-newton/package-replay
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$WORK"
python3 "$BENCH/stampede3/package.py" "$WORK/reproduced.zip"
cmp "$WORK/reproduced.zip" "$REC/bp3-stampede3.zip"
unzip -q "$REC/bp3-stampede3.zip" -d "$WORK"
PKG=$WORK/bp3
cmake -S "$PKG/plugins" -B "$PKG/plugins" -DAspect_DIR="$ASPECT_PREFIX/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release
cmake --build "$PKG/plugins" -j2
cd "$PKG"
test "$(realpath plugins/aspect-release)" = "$(realpath "$ASPECT_PREFIX/bin/aspect-release")"
python3 "$BENCH/make_historical_vertices.py" --verify-shipped historical-vertices.txt
./plugins/aspect-release --validate production.prm
unzip -p "$OLD/bp3-stampede3.zip" bp3/production.prm > "$WORK/previous.prm"
./plugins/aspect-release --output-json "$WORK/previous.prm" > "$WORK/previous.json"
./plugins/aspect-release --output-json production.prm > "$WORK/production.json"
python3 "$OLD/local_launch.py" "$PKG" "$WORK/two-rank" --ranks 2
python3 "$REC/check_package.py" "$OLD/bp3-stampede3.zip" "$REC/bp3-stampede3.zip" "$WORK/previous.json" "$WORK/production.json" "$WORK/two-rank"
python3 "$PKG/tools/check_historical.py" "$WORK/two-rank/historical-output" --through-step 3
```

The launcher first starts from initial conditions, writes a checkpoint after accepted step 1, resumes to step 3 and checks both contact profiles, native output and the next-step checkpoint. The cropped continuation stops after step 4 with production output cadence. The local adapter invokes Open MPI in place of Stampede3's `ibrun`. On the server follow the archive's README to compile the plugin against the installed Intel core and submit from a new extracted package directory. The user performs the server submission and full-grid timing.
