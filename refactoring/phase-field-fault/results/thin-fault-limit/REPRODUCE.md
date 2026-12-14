# Stage 8 reproduction

## Inputs and identity

Reviewed and actual start `32e36d36be121990fd6132448770e58dc58255b4` on `experiment/nodal-cohesive-friction`. No tracked or staged changes. Preserved 118 untracked files including the assignment, note and optional reference. Entry SHA-256 of `git status --porcelain -uall` was `a733ce34d746ffdbd36fa43d8dca31ff63ddb8f23e6a0ff0d82c63ffda2b5375`. Only verification sources, results and the working record are in the patch.

Used the [Stage 7 Release link](../first-activation/REPRODUCE.md) copied into fresh scratch. Confirmed no change in include, source, unit_tests or benchmarks from 77d4e19bf to this review. ASPECT 3.1.0, deal.II 9.6.2, Trilinos 14.2.0, GCC 12.4.0, Open MPI 5.0.6. The configured b67c17095 banner predates the SDK and the Stage 4C relink. The pilot and our private postprocessor use `OMPI_CXX=/usr/bin/g++` 16.2.1. CMake 4.4 and AStyle 2.04. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 on x86-64 Linux. NumPy's long double is extended precision on this machine. Use a matching environment for the roundoff experiments.

| Artifact | SHA-256 |
|---|---|
| Supplied thin_fault_limit.tex | `bc9891855ac1cc0021f2fe5c35441428fc07ba9ea53d56c6b5313333e1af2b61` |
| Supplied stage8_reference.py | `51fc0e419a0e77aba77a1c1a57a8ae070cc82e160f6776244ec124823e3c2289` |
| aspect-release | `45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a` |
| libnodal_pilot.release.so | `59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f` |
| probe.cc | `c86a26f3088cba783954cdeca39869d13d203bf90e73269693642e1de0fb435a` |
| Initial libfracture_rows.release.so | `2db044d66c5147db6a0f9c39900681276b1d08b1bbfe823dd4db4d71dd8bea3d` |
| Fresh verification build of same plugin | `9cea74644f1a162001908278e97aebbc1cfd1b5b69078a6b54df54d53d9f9c5d` |

The plugin embeds its source path. The two local builds used `/tmp/stage8-32e36d36b` and its `clean` subdirectory. Scratch files include the actual physical input samples, raw rank exports and logs. No checkpoint, production input changes, tolerances or reference changes were needed.

## Commands from the worktree root

Use Bash, the existing handoff SDK and pilot. These commands rebuild the same Release unity units into fresh scratch if the matching Stage 7 executable is unavailable. The companion is optional for the FE and other independent calculations. The committed [stdout](companion.txt) and [comparison](comparison.csv) retain its results.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset ASPECT_GENERATE_REFERENCE_OUTPUT
d=$PWD/refactoring/phase-field-fault
g=$d/results/thin-fault-limit
w=$(mktemp -d /tmp/stage8-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
exe=/tmp/stage7-77d4e19bf/final/aspect-release
if [[ ! -x "$exe" ]]; then
  python3 -B "$d/results/overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" "$w/final" > "$w/build.log" 2>&1
  exe=$w/final/aspect-release
fi
cp "$exe" "$w/aspect-release"
time bash "$g/verify.sh" "$w" 2> "$w/timing.log"
for f in "$w"/tables/*; do cmp "$f" "$g/$(basename "$f")"; done
cp "$g/probe.cc" "$w/format.cc"
astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
cmp "$w/format.cc" "$g/probe.cc"
git diff --check 32e36d36be121990fd6132448770e58dc58255b4 HEAD
~~~

[verify.sh](verify.sh) gives each individual command. [run.sh](run.sh) uses the existing fracture_rows CMake recipe, the frozen nodal pilot base input and time-zero postprocessing. One thread per rank, one or two local ranks, serial build. The second clean run reproduced all 23 CSVs, both figures and the companion output byte for byte. Binary equality is a local repeatability observation. Use the physical checks on other platforms. To regenerate only the figures from these data run `python3 -B refactoring/phase-field-fault/results/thin-fault-limit/plot.py`.

## Scoped checks and costs

The 79.54 s repeat took 63.46 s user and 10.26 s system time. The matching executable was already linked. Elapsed seconds by group from Bash timing follow.

| Work | Seconds | Coverage |
|---|---:|---|
| Normal tests and focused two-rank tests |3.68 + 1.53|3490 assertions in 86 cases, then 12 cases on each rank with 222 and 223 assertions|
| Private plugin build |6.51|One compiler process|
| Kernel, reference and comparison |.27 + .74 + 1.44|54 families of profile, ρ and width combinations|
| Mixed harmonic and resolution checks |3.97|190 solves plus precision controls and replay exports|
| C++ harmonic and independent line checks |5.11 + .48|24 one/two-rank signed replays|
| Slab onset, C++ rows, independent check |1.35 + 29.35 + 1.94|135 slab solves plus seed comparisons and 24 frozen replays|
| Private coupled steps and clock control |3.20 + .41|186 accepted steps, 858 Newton evaluations, zero failed solves|
| C++ coupled replay and independent check |15.79 + 2.01|24 accepted-stage replays|
| Moving profiles and plots |.24 + 1.48|Two orders, five widths, three material times|

The private scripts use explicit checks even when inputs are signed or near zero. Default scalar tolerance is 1e−10 absolute plus 1e−9 relative with tighter limits for many moments. FE error estimates are resolution comparisons. The raw double-precision deficiencies are retained in [work](roundoff.csv), [force](onset.csv) and [tangent](actions.csv) data. The Stage 7 invalid-state guard failure remains separate.

## Operator boundary

Read [CohesiveMaxwell](../../../../include/aspect/material_model/rheology/cohesive_maxwell.h) and [implementation](../../../../source/material_model/rheology/cohesive_maxwell.cc), then [probe.cc](probe.cc). The ordinary [Simulator dispatch](../../../../source/simulator/solver_schemes.cc) calls [advance_step](../../../../source/simulator/solver/growing_fault_step.cc). [CohesiveFaultSystem](../../../../source/simulator/solver/phase_field_fault_assembly.cc) gathers projections and free responses, solves the line and assembles the stage, with [material acceptance](../../../../source/material_model/phase_field_fault.cc) publishing the staged history. That route still fixes cohesive phase on a supplied curve. Here the C++ operations begin at actual projection, point response, transfer and physical fracture rows in the postprocessor. The harmonic Stokes solve, nonlinear section solve, active sets and history publication are private. No production growth, migration, restart or coupled rupture validation is implied.
