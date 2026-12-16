# Stage 15B reproduction

Reviewed and actual starting commit `918bfedc2f01d4f21c83054b24317af0af9da6c7` on `experiment/nodal-cohesive-friction`. No tracked changes. The starting `git status --short -uall` listed 147 untracked paths, SHA-256 `db00fd84d25506aad51c095d74bc4cb0bb813d74a1180bf02d618b736f401742`. Left them in place. The supplied reference SHA-256 was `c35e426afca7eabc1f346692a3f32aa2f7325db852be858b2fd06b8aadab6077`. The study uses the in-tree reduced forms from 13B/15A and the 14 pre-acceptance observer. The standalone calculations need no external attachment.

Run in Bash from the worktree root with fresh directories. The recorded run used GCC 12.4, deal.II 9.6, OpenMPI 5.0.6, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1 and Matplotlib 3.11.2. At most four workers, one numerical thread each. The commands below serialize independent jobs. No cluster jobs.

~~~sh
set -e
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
d=refactoring/phase-field-fault
u=$d/results/stationary-cut-weakening
f=benchmarks/growing_fault/stationary_cuts
n=benchmarks/growing_fault/nodal_friction
w=$(mktemp -d /tmp/rf15b-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
z=$(mktemp -d "$PWD/build-15b-XXXXXXXX")
b=$z/build
mkdir "$w/data"
~~~

## Independent studies before opening admission

~~~sh
for size in 32 40 48; do
  python3 "$u/space.py" "$w/l$size" "$size" 5
done
python3 "$u/space.py" "$w/h32" 32 4 --history
python3 "$u/space.py" "$w/higher" 32 5 --history
python3 "$u/fitted.py" "$w"
python3 "$u/bounds.py" "$w"
python3 "$u/history.py" "$w/r16" 16
python3 "$u/history.py" "$w/r32" 32
python3 "$u/history.py" "$w/weak-edge" 32 --edge
python3 "$u/collect.py" "$w" "$w/data"
python3 "$u/figure.py"
~~~

The figure uses the committed tables. The collector writes fresh tables to the given destination. The first discarded fitted grid used a linear angle multiplier `clip((.5−radius)/.11,0,1)`. The corner determinant check in `bulk` catches the inversion. The final calculation uses cubic blending and checks every corner. For the optional additional comparisons, run with the local companion present.

~~~sh
python3 "$d/locked_edge_check.py" --meshes 32 40 48 > "$w/locked.log"
python3 "$d/locked_edge_check.py" --meshes 32 40 --order 4 --history > "$w/history.log"
python3 "$u/collect.py" "$w" "$w/data" --companion
~~~

## Original and current executables

In the recorded run the first build used the starting production sources. I saved that executable as `pre-guard`, then reran the same build target after the scoped edit. For reproduction from the completed branch, unpack the starting tree in scratch and configure it separately. The current installation and plugins use the same flags.

~~~sh
configure_stage15b() {
  cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
    -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
    -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
    -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  cmake --build "$2" --target aspect -j2
}
build_stage15b_plugin() {
  cmake -S "$1" -B "$2" -DAspect_DIR="$b" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
  cmake --build "$2" -j1
}
mkdir "$z/original-source"
git archive 918bfedc2f01d4f21c83054b24317af0af9da6c7 | tar -x -C "$z/original-source"
configure_stage15b "$z/original-source" "$z/original-build"
cp "$z/original-build/aspect-release" "$z/pre-guard"
configure_stage15b . "$b"
mkdir "$z/last-unit"
(cd "$z/last-unit" && "$b/aspect-release" --test)
build_stage15b_plugin "$f" "$z/plugin"
build_stage15b_plugin "$u" "$z/audit"
build_stage15b_plugin benchmarks/fixed_fault/phase_ridge "$z/ridge"
build_stage15b_plugin "$n" "$z/pilot"
~~~

The observer builds the Stage 14 source with its tangent trigger at parent time 8D. The step number varies with the law. This changes measurement only. The ordinary runner validates each positive input, executes the Release binary and records wall time and per-rank child CPU and peak RSS. Two ranks use `mpirun --bind-to none -np 2`. The default production timestep settings remain in force.

~~~sh
python3 -u "$u/ordinary.py" "$z" original
for version in old new; do
  exe="$b/aspect-release"
  if test "$version" = old; then exe="$z/pre-guard"; fi
  python3 benchmarks/fixed_fault/phase_ridge/check_pressure.py \
    "$exe" "$z/ridge/libphase_ridge.release.so" "$z/$version-ridge"
  python3 "$n/run.py" "$exe" "$z/pilot/libnodal_pilot.release.so" "$z/$version-nodal" \
    --mode signed-rsf --cells 16 --speed 0
done
python3 -u "$u/ordinary.py" "$z" outside wide zero transported neutral_curve
python3 -u "$u/ordinary.py" "$z" strong equal weak
python3 -u "$u/ordinary.py" "$z" pair resume
mkdir "$z/repeat"
ln -s "$z"/{build,audit,plugin} "$z/repeat/"
python3 -u "$u/ordinary.py" "$z/repeat" pair
mkdir -p "$z/baseline/build"
ln -s "$z/pre-guard" "$z/baseline/build/aspect-release"
ln -s "$z"/{audit,plugin} "$z/baseline/"
python3 -u "$u/ordinary.py" "$z/baseline" strong
python3 -u "$u/replay.py" "$z" "$w/data"
git diff --check 918bfedc2
~~~

The original and updated control files must agree byte for byte. The first parallel run in this study overlapped the serial solves. Compare its cost with the isolated repeat. The restart copies checkpoint 01 into a fresh destination with no trial logs. Replay reconstructs the first six accepted steps before testing the restarted suffix.

For the scoped style check I ran the checkout's indentation function on copies. Artistic Style 2.04 proposed two differences on unchanged lines in the friction implementation, both present at the starting revision. All edited lines matched.

~~~sh
mkdir "$w/formatted"
sed -n '/^indent_file() {/,/^}/p' contrib/utilities/indent > "$w/style.sh"
for name in source/material_model/phase_field_fault/cohesive_curve_history.cc \
            source/material_model/rheology/rate_and_state_friction.cc \
            include/aspect/material_model/phase_field_fault/cohesive_curve_history.h \
            include/aspect/material_model/rheology/fault_resistance.h unit_tests/stationary_cuts.cc; do
  target="$w/formatted/$(basename "$name")"
  cp "$name" "$target"
  TMPDIR="$w" astyle=/opt/astyle/2.04/bin/astyle bash -c 'source "$1"; indent_file "$2"' bash "$w/style.sh" "$target"
  diff -u "$name" "$target" || test "$?" = 1
done
~~~

## Table key

The CSVs under the results data directory use seconds, metres and Pa in ASPECT, µm and MPa in reduced calculations unless marked. Work and storage use J/m out of plane, local density J/m². Each cost is a wall time in seconds, memory is peak process or rank RSS in MiB. Setup times for a shared space are repeated across histories. Do not add them for each row.

* `locked` and `central` give the common-grid solves and 41 unweighted probes. `gaps` uses RMS over these sites. `fitted` and `fitted_cost` give the independent aligned mesh results. `alignment` subtracts fitted at N from the indicated other solution. `companion` records independent minus printed readings. `companion_history` contains the optional script's three fresh histories per mesh.
* `strengthening` and `strengthening_probes` hold the two panel orders on the projected spaces. `panels` gives the largest absolute changes. `shoulders` includes signed site values at −25, 0 and +25 mm and maximum absolute differences to uniform. A projected space is labeled by the coarse N, including its uniform 2N comparator.
* `bounds` reports the weighted eigenvalues and the elastic energy check. `scalar` uses SI and lists the nonnegative sign. Negative sign symmetry is checked independently. `runs`, `phases` and `probes` hold reduced clocks, interval work, endpoint extrema and passive cuts. `split` is D/Δt. `direct` holds maximum trajectory differences to dense Newton, with `probe` the largest numerical difference in slip (µm) or age (s). `time` compares split to twice split at coincident endpoints.
* `attempts` includes vetoed candidates. `raw_J_m` is measured minus ideal storage, `shift_J_m` is the predicted signed shift, `remaining_J_m` is measured minus perturbed storage. `errors` reports maxima in each replay (perturbed = 0 or 1). `rows` records maximum row and balance checks. `cost` covers the five primary runs. `controls` reports the original strengthening and isolated parallel reruns. `guards` lists checked rejection messages. `restart` compares the suffix. `actions` and the two tangent sweeps test actual distributed actions.
