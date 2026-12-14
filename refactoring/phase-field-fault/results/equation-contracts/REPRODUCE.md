# Reproduce Stage 4A

The reviewed and actual starting revision of YiminJin/aspect on `experiment/nodal-cohesive-friction` was `299b9d62f46764fdf2a1476d8ea2b788e07de0ee`. Clean tracked start, 111 pre-existing untracked files including the brief. No relevant local source differences. Use both Stage 4A commits. Run from the root in Bash with Python assertions enabled. Use a fresh working directory outside the checkout for generated executables, cases, logs and tables.

## Matched artifacts

Use the [Stage 3 environment and retained binaries](../moving-profiles/REPRODUCE.md), including the [handoff Release build and plugin recipes](../phase-handoff-and-history/REPRODUCE.md). ASPECT 3.1.0, deal.II 9.6.2, Open MPI 5.0.6, GCC 12.4.0 for ASPECT, `OMPI_CXX=/usr/bin/g++` (16.2.1) for the pilot. Keep the Release native flags and fused operations. The configured banner says `b67c17095`. The SDK includes the handoff sources at `b350de655`, unchanged through the reviewed revision in the scope below. Use the [first](../transverse-mechanics/REPRODUCE.md) and [second](../stationary-sections/REPRODUCE.md) private probe recipes if rebuilding. No historical executable is evidence of equation correctness on its own.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
g=$PWD/refactoring/phase-field-fault/results/equation-contracts
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
w=$(mktemp -d /tmp/aspect-4a-XXXXXXXX)
git diff --exit-code b350de655 299b9d62f -- include source unit_tests tests benchmarks/growing_fault
git diff --exit-code 299b9d62f -- include source tests benchmarks
sha256sum "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so" \
  build-transverse/first/probe build-stationary-sections/link/probe
bash "$g/mechanics.sh" "$w"
bash "$g/translation.sh" "$w"
git diff --check 299b9d62f
~~~

SHA256 in that order follows.

~~~text
4ee001a8d58b7de829f53a5a3e606e6c19734e45d73d9a9e58d564441b5a39c9
59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f
6789db4c8683575286eae1b790f33cb89287aa07d60f74d82c985c2b0872935d
7e590f918f8ee81255858d365ff3be8bc7c98688006c324c982c495737da7a0e
~~~

## What runs

- [mechanics.sh](mechanics.sh) lists the commands in execution order. First reproduce the old patch, nonuniform section and Stage 3 controls. [link.py](link.py) recompiles affected unity objects from `compile_commands.json`, substitutes them in the original link command and keeps the SDK intact. Compare the same one- and two-rank physical records with the unmodified binary. Run the normal Catch tests, scoped CTests, restart, phase and mature controls. See [mechanical results](MECHANICS.md) for the optional full-precision assertion log. For style use `astyle --options=contrib/utilities/astyle.rc --suffix=none` (2.04) on scratch copies of the touched C++ and observer fragment. Restrict changes to the new test hunks. The formatter proposes unrelated changes later in the existing file.
- [translation.sh](translation.sh) builds a separate observer and a copy of the shorter-retry time plugin. Use the original stationary and moving outputs in `$w/prod`. In this investigation the mechanical commands ran in groups and the complete translation script ran again in a fresh child with a symlink to that read-only directory. The observer uses `common.txt` only inside the two scratch common-correction cases. The initial solve and the direction it returns remain observable there. No hooks are installed. The shell checks the **expected failure** of the original moving checker. [partition.py](partition.py) requires the exact physical and MPI failure lists. Inspect `$w/prod/sharp/check-status`, each `check.log`, `$w/common/legs{1,2}/check.log` and `$w/tables/gates.csv`. The pressure regression is also an expected **failure**. Its data and normalized diff are compared to the retained baseline.
- Run with one thread per rank and at most four local workers. The scripts run cases in sequence, CTest and CMake with one worker, MPI with one or two ranks. No BP3. Timings are medians of three single-process Python evaluations of the transported fields, including projection, limiter and native remainder. They exclude plotting, reference integration, friction solves, FE assembly and communication. Do not infer executable speedup. The initial crop sweep with reference work took 4.42 s and reached 258628 KiB peak RSS on this host.

## Replot or rerun the numerical checks

~~~bash
python3 -B "$g/plot.py" "$g/tables" "$w/replot.png"
export PYTHONPATH=$PWD/benchmarks/growing_fault/nodal_friction:$g/../moving-profiles/production:$g/../moving-profiles:$g
mkdir "$w/recheck"
python3 -B "$g/overlap.py" "$w/recheck"
for script in incoming energy partition; do
  python3 -B "$g/$script.py" "$w" "$w/recheck"
done
~~~

The [translation report](TRANSLATION.md) defines the fields, budgets and units. Retain the ten small CSVs written by the four scripts. Stage 3 additionally rebuilds the native transport evidence in scratch, including the raw reduction contributions, discrete errors and storage ledger. Timing columns vary.
