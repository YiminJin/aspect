# Reproducing Stage 20B.3

Run from the worktree root in Bash. The portable checks use Python's
standard library. The figure uses Matplotlib. The full experiment uses
the previous full-plane Python environment, including NumPy, SciPy and
UMFPACK, and the ASPECT Release toolchain. Use assertions throughout.

~~~sh
set -eu
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
export r=refactoring/phase-field-fault/results
export b=$r/aspect-local-time-control p=$r/aspect-endpoint-resolution
(cd "$p" && sha256sum --check --quiet checksums.sha256)
python3 "$p/verify.py" --evidence
strict_result=0
python3 "$p/verify.py" || strict_result=$?
test "$strict_result" = 1
(cd "$b" && sha256sum --check --quiet checksums.sha256)
python3 "$b/verify.py" --evidence
python3 "$b/verify.py"
python3 "$b/comparison.py"
MPLBACKEND=Agg python3 "$b/accuracy.py"
~~~

The first strict command above is the separate 20B.2 result. Its output
and status are archived. Check its *four specific* failures. The figure
command regenerates the PNG and may change its hash on another system.
The checksums refer to the distributed files.

## Full experiment from the verified saved states

Use the recorded 20B.2 private inputs for the referenced parent directories,
stage records, nominal histories, grid controls, plugin, decks and native
logs. Leave them in place. This procedure never restarts from zero.
Use **fresh** run and build destinations. The recorded run used the
following roots, with the run root ignored by Git.

~~~text
build-20b2-e7e2912c8
build-20b3-980517855
/tmp/aspect-20b3-980517855
~~~

The following commands give an order by dependency. The measured run
overlapped independent jobs with at most four local workers in total,
including build jobs and numerical postprocessing. Each mpirun launches
one direct rank. Run from a separate checkout or copy of the results
tree for evidence regeneration, which writes compact files.

~~~sh
export ASPECT_SOURCE_DIR=$PWD
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export u=$PWD/build-20b2-e7e2912c8
export z=$PWD/build-20b3-repeat t=/tmp/aspect-20b3-repeat
export a=$t/build MPLCONFIGDIR=$z/mpl
mkdir "$z" "$t" "$z/logs" "$z/case" "$z/mpl" "$z/bin"
git status --porcelain -uall > "$z/initial"
python3 "$p/verify.py" --evidence > "$z/logs/evidence"
strict_result=0
python3 "$p/verify.py" > "$z/logs/strict" || strict_result=$?
echo "$strict_result" > "$z/logs/strict.status"
test "$strict_result" = 1
cp "$u/case"/{libfinite_seed.release.so,hold.prm,seed.prm} "$z/case"
repo=$PWD; sha256sum --check --quiet "$p/data/source.sha256"
(cd "$u" && for group in parents build windows replays independent; do sha256sum --check --quiet "$repo/$p/data/$group.sha256"; echo "$group pass"; done)
for run in A D; do (cd "$u/$run" && sha256sum --check --quiet "$u/native/$run.sha256"); echo "$run raw passed"; done
(cd "$z" && grep "  case/" "$repo/$p/data/original.sha256" | sha256sum --check --quiet)
echo "source and original plugin passed"
python3 "$b/cases.py" parents
python3 "$b/controls.py"
~~~

ASPECT 3.1.0 with GCC 12.4, deal.II 9.6.2 and Open MPI 5.0.6. The
original executable symlink no longer resolved in temporary storage.
Build at the reviewed production sources. The commit of the test scripts
can affect the version banner. Pin the executable actually used and check
the unchanged replay against archived values. The optional diagnostic
object replaces exactly one unity compilation unit in a second executable.
The only change to search is the substituted expression for retry duration
and its probe writer. The production tree remains unchanged.

~~~sh
cmake -S . -B "$a" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON > "$z/logs/configure" 2>&1 &&
cmake --build "$a" --target aspect -j3 > "$z/logs/build" 2>&1
python3 "$b/test_build.py" compile > "$z/logs/diagnostic" 2>&1
python3 "$b/test_build.py" link >> "$z/logs/diagnostic" 2>&1
cp "$a/CMakeCache.txt" "$z"
cp "$a/aspect" "$z/bin/release"
cp "$t/interior/aspect" "$z/bin/interior"
cp "$u/cap/libwindow_partition.release.so" "$z/bin"
cp "$t/interior/stationary_growth.cc" "$z/diagnostic.cc"
bash "$b/replay.sh" A397 w399-incoming-1 release
python3 "$b/native_checks.py" A397-w399-incoming-1-release
~~~

The first sandbox launch could not open the Open MPI PMIx socket and
exited 213 before any physical step (0.097 s). Its log was retained. All
reported ASPECT comparisons used a working local launcher. Each replay
validates its parameter file before timing the restart. The test cap can
ask for a repeat of the original checkpoint proposal to reach the first
inserted endpoint. It reads the list of proposed endpoints only.

## Development and checks from the frozen settings

~~~sh
python3 "$b/cases.py" A397 fine shift 1 > "$z/logs/A397-ref" 2>&1
for method in control loose relaxed decision; do
  python3 "$b/control.py" A397 "$method" > "$z/logs/A397-$method" 2>&1
done
python3 "$b/clean.py" A397 loose > "$z/logs/clean" 2>&1
python3 "$b/measure_windows.py" A397 > "$z/logs/observe-A397" 2>&1
~~~

The selection record predates the first held-out solve. The original
factor-one run had a maximum depth of seven. It passed at that depth.
The final driver uses nine for every case. The extra budget only affects
a rejection at depth seven or eight.

~~~sh
# One serial worker per invocation. Concurrent copies in the same fresh
# run directory claim different jobs. Check all exit statuses.
bash "$b/held.sh"
for case in A349 D1370 D1558 D1306; do
  python3 "$b/measure_windows.py" "$case" > "$z/logs/observe-$case" 2>&1
done
for part in w399-upstream-2 w399-upstream-8 w399-uniform-32 w399-incoming-1 1; do
  bash "$b/replay.sh" A397 "$part" interior
  python3 "$b/native_checks.py" "A397-$part-interior"
done
bash "$b/replay.sh" D1558 1 interior
python3 "$b/native_checks.py" D1558-1-interior
python3 "$b/signs.py"
for case in A397 A349; do
  bash "$b/replay.sh" "$case" loose release
  python3 "$b/native_checks.py" "$case-loose-release"
done
~~~

For the two continuous replays only the respective independent controller
partition is needed. The sign checks also consume the archived low and
negative witness from the corresponding nominal or capped ASPECT replay.
All independent grids localize freely. The existing time cap does not
implement the estimator in ASPECT.

## Archive and inspect

The portable data include hash manifests for the new private files.
Verify those against the recorded private run before attempting any new
calculation. Absolute output paths, timings, binary padding and compressed
containers can vary on repeats. The repeat tests compare the numerical
values inside these containers.

~~~sh
python3 "$b/evidence.py"
python3 "$b/comparison.py"
python3 "$b/accuracy.py"
repo=$PWD
(cd "$z" && for group in inputs native independent; do
  sha256sum --check --quiet "$repo/$b/data/$group.sha256"
done)
(cd "$b" && find . -type f ! -name checksums.sha256 ! -path '*/__pycache__/*' \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256)
python3 "$b/verify.py" --evidence
python3 "$b/verify.py"
~~~

### Verifier negative control

In an isolated copy, increase a shared-clock resistance discrepancy to
1.01 Pa. Recompute the copy's checksums so that this tests the physical
limit itself. The strict command returned 1 and named A397 step 403,
midpoint, station 64. Leave the measured files untouched.

~~~sh
(
set -eu
testdir=$(mktemp -d "$z/negative.XXXXXX")
cp -r "$b" "$testdir/test"
cd "$testdir/test"
python3 - <<'PY'
import csv, gzip
from pathlib import Path
p = Path("data/A397-loose-release/errors.csv.gz")
with gzip.open(p, "rt") as f:
    rows = list(csv.DictReader(f))
row, = [r for r in rows if r["group"] == "common" and r["quantity"] == "f"]
row["maximum"] = "1.01"
with gzip.open(p, "wt") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
PY
find . -type f ! -name checksums.sha256 ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
result=0
python3 verify.py > "$testdir/negative.log" || result=$?
test "$result" = 1
grep "'maximum': '1.01'" "$testdir/negative.log"
)
~~~
