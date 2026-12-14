# Reproduce Stage 3

Start at the source root, branch `experiment/nodal-cohesive-friction`,
reviewed and actual starting HEAD `bf776375ba64f187e395044fff70d085050d148e`.
No tracked differences. The 110 original untracked files, including the
brief and prior research material, were left alone. The first Stage 3
commit adds the standalone tests. Run the commands below with both
commits available. Use a new scratch destination every time.

## Environment and provenance

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
g=$PWD/refactoring/phase-field-fault/results/moving-profiles
p=benchmarks/growing_fault/nodal_friction
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
exe=$sdk/aspect-release
pilot=$sdk/pilot/libnodal_pilot.release.so
w=$(mktemp -d /tmp/aspect-moving-XXXXXXXX)
git rev-parse HEAD
git status --porcelain -uall
git diff --exit-code b350de655 bf776375b -- include source unit_tests tests benchmarks/growing_fault
sha256sum "$exe" "$pilot" build-stationary-sections/link/probe
readelf -p .comment "$exe"
readelf -p .comment "$pilot"
~~~

The existing handoff Release artifacts were used. The ASPECT 3.1.0
banner retains the configured b67c17095 revision. The final handoff
build incorporates b350de655 and its relevant source matches the
reviewed tip. deal.II 9.6.2, Open MPI 5.0.6, ASPECT GCC 12.4.0 and
pilot `mpic++` with `OMPI_CXX=/usr/bin/g++` (GCC 16.2.1). Both use
`-march=native -O2 -funroll-loops -funroll-all-loops -fstrict-aliasing`
after Release defaults. Preserve this pairing and fused-operation
behavior. The earlier plugin compiler discrepancy is documented in
`../phase-handoff-and-history/README.md`. Use that directory's
`REPRODUCE.md` for a fresh build including the comparison CTests, and
`../stationary-sections/REPRODUCE.md` for the Stage 2 private link.
The probes use the full unity compile commands and original link files.
No changes to source-tree translation units are needed. Artifact hashes
can depend on absolute paths and build metadata.

| Artifact | SHA-256 |
|---|---|
| Handoff Release | `4ee001a8d58b7de829f53a5a3e606e6c19734e45d73d9a9e58d564441b5a39c9` |
| Original pilot | `59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f` |
| Stationary operator probe | `7e590f918f8ee81255858d365ff3be8bc7c98688006c324c982c495737da7a0e` |
| Leg and reduction observer | `d8f8be2b2dcdd20639a72e48132937f6f50cdee7b138e16a8efbf3b4a2f84424` |
| Short-veto pilot | `e34d972234cb389bb09ec71f75fe4a07aa8a1c923bec4a7b5a30aea71742976d` |
| Entry probe | `d3c0b44b68bb5d3f04583714ee6fa55e354be2f48103ec7467e4ae4861705617` |

Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.
The run here used `/tmp/aspect-moving-bf776375`. Probes were rebuilt
under its `final` subdirectory after formatting. That subdirectory used
a relative `prod` symlink to the original controls. The following
fresh-run sequence uses a single new root for the same commands.

## Run and check

~~~bash
measure_run() {
  python3 -c 'import resource, subprocess, time, sys
t=time.perf_counter()
r=subprocess.call(sys.argv[1:])
print(time.perf_counter()-t, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
sys.exit(r)' "$@"
}
measure_run bash "$g/standalone.sh" "$w/suite"
diff -qr "$g/tables" "$w/suite/tables"
measure_run bash "$g/production/controls.sh" "$sdk" "$w/prod"
cat "$w/prod/sharp/check-status"
measure_run python3 -B "$g/production/probe.py" "$b" "$w/probe"
measure_run bash "$g/production/short.sh" "$b" "$w"
measure_run bash "$g/production/legs.sh" "$sdk" "$w"
measure_run python3 -B "$g/production/entry.py" "$b" "$w/entry"
measure_run python3 -B "$p/run.py" "$w/entry/aspect-release" "$pilot" "$w/entry-run" \
  --mode static --cells 32 --ranks 1
sha256sum "$w/probe/aspect-release" "$w/short-plugin/libnodal_pilot.release.so" "$w/entry/aspect-release"
measure_run bash "$g/production/analyze.sh" "$w" "$w/report"
bash "$g/production/regress.sh" "$w"
git diff --check bf776375b
~~~

The analysis reads native binary doubles in the column order in
`production/record.inc` and `production/records.py`. Each point is
identified by coarse cell and q on this unrefined grid. Compare
`report/*.csv` with `diagnostics/*.csv`. Run times and RSS vary.
`report/moving.png` is regenerated using the committed fine ledger.
The first 128 stationary ledger records were independently reproduced
at archive precision. The patch maximum error was 1.38112e−13.
No entire stationary sweep is needed.

For the formatter, use the temporary instrumented translation units.
The inserted fragments were unchanged by the following check. AStyle
also reindents pre-existing signature and archive extraction lines in
the history file. Leave the originals alone.

~~~bash
mkdir -p "$w/style"
cp "$w/probe/cohesive_curve_history.cc" "$w/style/record.cc"
cp "$w/probe/phase_field_fault_assembly.cc" "$w/style/sums.cc"
cp "$w/entry/cohesive_curve_history.cc" "$w/style/entry.cc"
astyle --version
astyle --options=contrib/utilities/astyle.rc "$w/style"/*.cc
cmp "$w/probe/phase_field_fault_assembly.cc" "$w/style/sums.cc"
diff -U0 "$w/entry/cohesive_curve_history.cc" "$w/style/entry.cc" || test "$?" = 1
diff -U0 "$w/probe/cohesive_curve_history.cc" "$w/style/record.cc" || test "$?" = 1
for f in "$g"/*.sh "$g"/production/*.sh; do bash -n "$f"; done
~~~

## Cost and failures

Single thread per rank. The pilot uses one or two ranks. The standalone
runs use one worker. No more than four local workers. The recorded
elapsed times are local observations, including concurrent independent
checks. RSS is a largest individual process peak, never an estimate of
simultaneous aggregate use. `diagnostics/runs.csv` also lists sums of
rank peaks. Builds are separate from solves.

| Group | Wall s | Peak KiB |
|---|---:|---:|
| Standalone controls, scalar and FE | 69.48 | 367632 |
| Original stationary and sharp controls | 90.80 | 874236 |
| Observer build | 74.69 | 2833452 |
| Short-veto plugin build | 19.92 | 1312152 |
| Two observer layouts, clean short run and veto | 59.89 | 878920 |
| Entry probe build / run | 20.87 / 5.29 | 1691656 / 384812 |
| Analysis including targeted refinement and plot | 6.21 | 269508 |

The actual moving case used one correction, zero rejected attempts
and 59 / 60 Krylov iterations on one / two ranks. True relative linear
residuals were 1.15933e−13 and 9.41183e−14 against 8e−13. Wall times
8.04 and 5.20 s with peak per-rank RSS 831332 and 542472 KiB. The
stationary same-duration repeat and the separate short retry each
deliberately vetoed one solved step. No unintended nonlinear rejections.
The first translating-mesh harness mistakenly assigned drift to free
entries of the Dirichlet lift. Its linear residual .148 caught the
mistake. Only wall entries are prescribed in the verified calculation.

The serial suite passed 3,422 assertions in 83 cases. The 16 focused
cases passed on both layouts (255 assertions serial and 332 on each
rank with two). The L/R0 operator replay matched the archived table
exactly with maximum error 2.38e−14. The 13 focused CTests took 169.12 s.
Twelve passed. `pressure_constraint` repeated its statistics differences
in columns 13 and 14 (2.5e−6 and 2.0e−6 absolute). Both time-stripped
files and the path-normalized diff matched the handoff. The independent
translated mature Picard case previously reached its minimum admissible
speed. It was left unchanged and was not requalified here.
