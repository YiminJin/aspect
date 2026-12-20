# Stage 20C.1 working record · 2026-12-19

The shared checkout was at 9170e2b4e with untracked assignments and
review materials. The isolated branch experiment/20c1-curved-quadrature
started clean at 980517855dc4d6ebf6a4562b486bc079209e8318.
The existing build's generated headers named the changing source tree.
A private Release build used the pinned sibling tree. All changes are
local to this test directory. No other thread's executable, controller,
checkpoint, run data or changing source was used in the tests.

~~~text
/home/ein/repository/aspect-pf-rsf-20c1
/tmp/20c1
~~~

Commit 7914ee2fd records the limits before measurement. Implementation
a14cce132 and the static input correction 0ef7e4982 provide the test.
The initial explicit DG input passed syntax validation but required
advection at startup. The corrected plugin assigns the same native
element with ASPECT's variable signal and keeps the field static.

## Reproduction

Start at the review worktree root with a fresh private directory. The
launcher needs host-local MPI sockets. On another installation supply a
matching ASPECT Release build, configure the plugin against it and use
the last three commands. The verifier needs Python and NumPy. Plotting
also requires Matplotlib. The recorded versions were Python 3.14.7,
NumPy 2.5.3 and Matplotlib 3.11.2.

~~~bash
set -eu
R=refactoring/phase-field-fault/results/aspect-curved-quadrature
OUT=$(mktemp -d /tmp/aspect-20c1.XXXXXXXX)
mkdir "$OUT/cache"
export TMPDIR="$OUT/cache" XDG_CACHE_HOME="$OUT/cache" MPLCONFIGDIR="$OUT/cache"
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PATH=/opt/cmake3/bin:/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:/opt/astyle/2.04/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export CC=/opt/gcc/12.4.0/bin/gcc CXX=/opt/gcc/12.4.0/bin/g++
sha256sum -c "$R/SHA256SUMS"
cmake -S . -B "$OUT/aspect" -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_BUILD_TYPE=Release -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so
cmake --build "$OUT/aspect" --target aspect -j1
cmake -S "$R" -B "$OUT/plugin" -DAspect_DIR="$OUT/aspect"
cmake --build "$OUT/plugin" -j1
bash "$R/run.sh" "$OUT/aspect" "$OUT/plugin" "$OUT/static"
python3 "$R/verify.py" "$OUT/static" "$OUT/recheck"
python3 "$R/plot.py" "$OUT/static" "$OUT/recheck/margins.png"
~~~

The driver validates both inputs and launches eight fresh ASPECT runs
with mpirun --bind-to none, one and two ranks, normal and reversed.
The larger box input differs only in cell counts. The source outside
the test directory is identical to the pinned base. A new configure
at the review commit will show the review revision in the banner.

### Actual build and recovery

OUT was the private directory above. The plugin, driver and analysis
sources were staged in its src subdirectory and checked byte for byte
against 0ef7e4982. The committed verifier and plotter regenerated all
eight CSVs and the figure in recheck with byte-identical results.
Formatting used Artistic Style 2.04 with the checkout configuration.

The initial configure omitted CMAKE_CXX_STANDARD_LIBRARIES. The first
command ended after all 59 unity objects had been built. Resuming the
target compiled main and exposed missing MPI symbols with the GCC
driver. The following commands describe the local formatting and link
recovery. A fresh configure with the explicit library as above generated
the identical link command, checked with cmp.

~~~bash
astyle --options=contrib/utilities/astyle.rc "$OUT"/src/*.cc "$OUT"/src/*.h
cd "$OUT/aspect"
sed 's|$| /opt/openmpi/5.0.6/lib/libmpi.so|' CMakeFiles/aspect.exe.release.dir/link.txt > "$OUT/mpi-link.txt"
cmake -E cmake_link_script "$OUT/mpi-link.txt"
cmake --build . --target aspect -j1
~~~

ASPECT 3.1.0, GCC 12.4, deal.II 9.6.2, Trilinos 14.2 and p4est 2.8.7.
GCC found the system Open MPI 5.0.11 header. Its diff against the
plugin's 5.0.6 header contained only compiler and release version macros.
Both binaries loaded the same 5.0.6 library. Sandboxed mpirun could
not open a PMIx socket. The recorded runs used host-local MPI.
Measured executable and plugin SHA-256 respectively follow.

~~~text
74262bc415d29ebabd12e75e631fa41ace2696f5a260fd20d7fdc3ec7b0c93c3
c828e73e60fb66a1f2e7c666cf03137bb82f143432c2c88607c38f46bb434155
~~~

The sandbox process list hid the parallel thread's four busy workers.
The initial single compiler overlapped them until the host check, then
paused for about 23 minutes. Independent object targets used spare
workers as capacity returned. Three-second host samples also recorded
four transient counts of five during worker changes. The combined
four-worker cap was therefore exceeded during build scheduling. All
eight measured runs were sequential with one numerical thread per
rank and no compiler. No cluster job or publication was involved.

## Numerical checks

For the least expensive common passing rule Q6 × Q4, take maxima over
both grids and signs. Each number below bounds an absolute defect divided
by the stated scale, including at zero. Replays cover **all** rules.

| Check | Scale | Observed | Limit |
|---|---|---:|---:|
| Arc length | 0.75 m | 2.97e-16 | 1e-11 |
| Ray endpoints, length, log I(1) | 0.5 m | 3.34e-15 | 1e-11 |
| Ray first moments in z, x, y | 0.25 m² | 1.34e-15 | 1e-11 |
| Cell moments including area | h² with 1 m per coordinate | 2.69e-14 | 1e-10 |
| Nine DG masses per cell | h²/9 | 1.15e-13 | 1e-10 |
| Cell impulse | h² | 4.13e-15 | 1e-10 |
| Q2 mechanical rows | 0.001 G h in N/m | 5.14e-13 | 1e-10 |
| Phase rows | Kf h²/9 in J/m | 1.07e-12 | 1e-9 |
| Lower bound deficit | 1 | 3.00e-14 | 1e-9 |
| Mechanical virtual work | 10⁷ J/m | 5.59e-16 | 1e-11 |
| Signed and smooth transpose | 375 J/m | 4.82e-15 | 1e-11 |
| Independent smooth line and area work | 375 J/m | 7.60e-14 | 1e-11 |
| Replay station / cell / load / work | fixed-rule scales | 9.77e-15 / 1.19e-14 / 6.43e-15 / 1.29e-14 | 1e-11 |

The rising 36 × 24 Q6 case gives mechanical work −4,578,846.149695759 J/m
and signed discrete line and area work −0.03788028153916176 and
−0.03788028153915893 J/m. Independent smooth line work is
110.17040849477908 J/m versus 110.1704084947506 J/m from ASPECT.
The reflected case gives 112.68043712309984 J/m independently. Dropping
R changes normalized smooth work by 1.72e-4 to 1.10e-2. A single
horizontal tangent changes a margin by up to 0.02339. Both controls
fail. Even the original strike panels pass the transpose identity and
smooth global work test.

The independent Cartesian results change by at most 1.34e-14 between
orders 12 and 20, including 5.11e-15 in any margin. The separate smooth
normal orders 28 and 44 agree within 3.80e-16 of the force work scale.
Independent line and area work agree within 4.55e-16. The curved arc is
0.7504058712111674 m. The analytic mass check differs by at most
1.30e-14. These are estimates of numerical reference error.

### Controls and first discrepancies

* The straight direct and clipped rules have 304 / 29,184 and 384 / 49,152
  stations / samples and cover 0.375 m². Their largest difference in
  point data, gradients or weights on the declared scales was 3.09e-14.
  Station data including signed inventory and assembled rows differed
  by at most 5.56e-17 and 8.75e-15 respectively. Across all tests the
  basis defect was below 4.45e-16, Q1 reproduction 6.67e-16 and relative
  JxW defect 2.50e-14.
* There are 15,855 and 28,051 physical rows excluding temperature.
  The largest mixed action error against the Cartesian reference was
  2.32e-14 on scale h. Absolute change on repartition or reverse traversal
  was below 9.84e-17. The DoF permutation happened to stay unchanged.
  Ownership changed. Rising Q6 rank counts were 116,984 + 122,584 and
  262,808 + 262,808, with 242 and 708 shared rays. All 54,554,048 sample
  visits across 160 rule evaluations passed the exact occupancy assertion.
  Sorted keys and span endpoints agreed exactly. Q8 prefix checks compared
  1,592 and 2,616 stations exactly.
* On the original rising 36 × 24 panels, the first bad phase row 54
  is in cell (6,0), test (0,0). Its basis ratio is 1.00007324 and margin
  0.06930038 versus 0.06936846. The first wrong mechanical row is 12 at
  (−0.25,−0.25) m. On 48 × 32, rows 72 and 16 fail first. Both bends
  have 336 and 638 negative interior rows on the two grids respectively.
* Even with vertex events, Q4 × Q4 fails the nine-mass and force tests,
  the margin comparison and smooth work. Q5 × Q4 misses the force limit
  on 36 × 24, first rising row 3635. Q3 along normals fails even with
  Q8 strike, first rising rows 23 and 128. Along an oblique ray the
  bilinear A, cubic Q2 test derivative and linear J can give degree six.
  Three-point Gauss is exact only through five. Increasing normal order
  to six confirms Q4 on the tested data. All original limits stand.

### Cost and next action

Geometry is replicated. Estimated storage for sections, spans, points
and cell addresses for Q6 × Q4 is 20.79 and 46.09 MiB per rank versus
26.42 and 62.38 MiB for Q8 × Q4. Peak whole-process RSS reached
374.04 MiB per rank including ASPECT and earlier tests. Timings exclude
file output, reference, prefix and intact-control rebuilds. FE timing
includes diagnostics. Reduction includes occupancy verification and
waiting. Components use the slowest rank. Total is the median sum of
these maxima across signs and traversals. Two-rank Q6 totals were
234 and 427 ms versus 148 and 343 ms on one rank. The ownership audit
shows no speedup with replicated geometry and per-point collectives.

**Next review** should determine how fewer fixed material stations
can supply forces to the integration points while preserving inventory,
local load accuracy and conjugate work. Assigning every integration
station a permanent unknown would multiply the potential signed returns.
No material state is created here.

### Evidence index

In the tables p and n denote rising and falling. The digits are bend
and normal orders. Base uses the original strike panels, direct uses
StationaryCuts and flat uses clipped sections. First-failure index −1
means none. Rows are zero based. Reference and metrics report normalized
errors except explicitly dimensional values, minima, counts and row
411. Observations contains ASPECT summary scalars, seconds, bytes and
peak KiB. Cost uses ms and MiB. Raw samples, binaries and builds are
outside version control.

~~~text
refactoring/phase-field-fault/results/aspect-curved-quadrature/SHA256SUMS
refactoring/phase-field-fault/results/aspect-curved-quadrature/bulk.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/observations.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/reference.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/metrics.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/row411.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/failures.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/force_failures.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/repeat.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/cost.csv
refactoring/phase-field-fault/results/aspect-curved-quadrature/margins.png
~~~
