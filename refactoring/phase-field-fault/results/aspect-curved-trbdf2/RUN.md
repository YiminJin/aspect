# Stage 20C.4 · reproduction

Run Bash in the integration worktree on `experiment/20c4-coupled-trbdf2`.
The baseline is `experiment/20c3-curved-activation` at
`179e47b105cf57e5847e2568cd4dfb940eda62a0`. All numerical work is
local. The host used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1,
mpmath 1.4.1 and Matplotlib 3.11.2. Long double has a 64-bit
significand. Each process uses one numerical thread. Independent
jobs were interleaved with at most four workers. There were no MPI
jobs or new native builds.

## Offline checks

The normal verifier needs NumPy and the unchanged 20C.2 limits.
It checks the package hashes, the expected negative controls,
physical residuals and reconstructed clock comparisons. The strict
run additionally requires temporal qualification. Expect exit **1**
with the indicated scientific diagnostic. Another failure is an error.

~~~bash
set -euo pipefail
export d=refactoring/phase-field-fault
export r=$d/results
export h=$r/aspect-curved-trbdf2 c=$r/aspect-curved-activation b=$r/aspect-curved-entry
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OMP_PROC_BIND=false
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg LC_ALL=C.UTF-8
unset PYTHONOPTIMIZE
git rev-parse experiment/20c3-curved-activation
git status --short
(cd "$b" && sha256sum --quiet -c checksums.sha256)
(cd "$c" && sha256sum --quiet -c checksums.sha256)
python3 "$c/verify.py"
log=$(mktemp)
rc=0
python3 "$c/verify.py" --strict > "$log" 2>&1 || rc=$?
test "$rc" = 1
cmp "$log" "$h/data/c3-negative"
(cd "$h" && sha256sum --quiet -c checksums.sha256)
python3 "$h/verify.py"
rc=0
python3 "$h/verify.py" --strict > "$log" 2>&1 || rc=$?
test "$rc" = 1
grep -Fx 'The half-margin requirement fails. Stop before the ASPECT port.' "$log"
~~~

The two disputed pairs are small enough to reassemble in isolation.
The optional solve uses the UMFPACK symbols in the local deal.II
installation. The earlier scratch paths can be empty. A clean export
also needs the shared experiment Python modules at **all** directory
depths, the binary-coordinate record and the old FE trace for panel A.

~~~bash
export t=$(mktemp -d /tmp/20c4-replay.XXXXXXXX)
export z=$t old=$t MPLCONFIGDIR=$t/mpl
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp
python3 "$h/minimal.py"
python3 "$h/minimal.py" --solve
copy=$(mktemp -d /tmp/20c4-export.XXXXXXXX)
git archive HEAD "$h" "$c/data/inputs.hex" "$c/data/traces/fe-e16.npz" \
    ':(glob)refactoring/phase-field-fault/results/**/*.py' | tar -x -C "$copy"
(cd "$copy" && python3 "$h/minimal.py" --solve && python3 "$h/figure.py")
cmp "$copy/$h/response.png" "$h/response.png"
~~~

## Numerical recreation

Data from the original scratch run are identified by the raw manifest.
The retained raw files occupy about 1.6 GiB, can disappear on reboot
and are unnecessary for the short replay. The committed inputs include
both unmodified incoming parent files. They also match the original
20C.3 raw manifest. The companion archive was supplied separately.

~~~bash
recorded=/tmp/aspect-20c4-179e47b10
gzip -dc "$h/data/raw.sha256.gz" | (cd "$recorded" && sha256sum --quiet -c -)
export prev=$PWD/$h/data/incoming
grep 'fe/fresh/step10[02].npz' "$c/data/archive.sha256" | (cd "$prev" && sha256sum -c -)
export t=$(mktemp -d /tmp/20c4-fresh.XXXXXXXX)
export old=$t z=$t MPLCONFIGDIR=$t/mpl
mkdir "$t"/{fe,controls,logs,failed}
zip=/home/ein/repository/aspect-pf-rsf/$d/Stage_20C3_review.zip
echo "a804bce55f06b765294d88a06c86787672e8dc0b6b929fe35e0914836726e3a3  $zip" | sha256sum -c -
unzip -q "$zip" -d "$t/review"
python3 "$t/review/check_tables.py"
t="$t/controls" python3 "$c/section_time.py" > "$t/controls/scalar.log"
cmp "$t/controls/scalar.log" "$t/review/scalar.log"
for name in scale schedule timing; do
  python3 "$t/review/$name"_test.py "$PWD/$c" > "$t/controls/$name.csv"
  cmp "$t/review/$name.csv" "$t/controls/$name.csv"
done
python3 "$t/review/native_hold.py" "$PWD/$c" > "$t/controls/hold.txt"
cmp "$t/review/hold.txt" "$t/controls/hold.txt"
python3 "$h/controls.py"
python3 "$h/sharp.py"
~~~

Run the coupled comparisons in fresh destinations. The serial sequence
below has the same dependencies as the concurrent queues. Wall times
and process high water marks depend on grouping. The original three
negative trials predate the predictor. The reproduction selector
restores their original initial iterate. Their accepted prefixes remain
separate. Expect the bounded Newton failures.

~~~bash
python3 "$h/stages.py" > "$t/logs/ramp"
python3 "$h/onset.py" cold
python3 "$h/experiment.py" tlow
for name in e8 u8 te16; do
  label=$name
  if test "$name" = te16; then label=tlow; fi
  rc=0
  python3 "$h/experiment.py" "negative$name" > "$t/failed/$label.log" 2>&1 || rc=$?
  test "$rc" = 1
  grep -F "ArithmeticError: ('Newton'" "$t/failed/$label.log"
  mv "$t/fe/$name" "$t/failed/$name"
done
rc=0
python3 "$h/diagnose.py" > "$t/logs/pivot" 2>&1 || rc=$?
test "$rc" = 1
grep -F "ArithmeticError: ('Newton'" "$t/logs/pivot"
fixed=(e8 s8 e16 s16 e32 s32 e64 s64)
free=(u8 v8 u16 v16 u32 v32 u64 v64)
hot=(te16 te32 tu16 tv16 tu32 tv32)
split=(e8-4 s8-4 e16-4 s16-4 e32-4 s32-4 e64-4 s64-4
       u8-4 v8-4 u16-4 v16-4 u32-4 v32-4 u64-4 v64-4
       e32-7 u32-7 tu32-7 tu32-4 tv32-4 te32-4 te32-7)
for group in fixed free hot split; do
  declare -n series=$group
  python3 "$h/experiment.py" "${series[@]}"
  python3 "$h/audit_tr.py" "${series[@]}"
  unset -n series
done
python3 "$h/audit_tr.py" ramp tlow
python3 "$h/refined.py" fixed free free64
python3 "$h/audit_tr.py" fixed free free64
python3 "$h/derivatives.py"
python3 "$h/replays.py" > "$t/logs/replays" 2>&1
python3 "$h/targets.py" edge corner free free64
python3 "$h/audit_tr.py" edge corner
python3 "$h/resolution.py"
python3 "$h/audit_tr.py" same4 other4 same16 other16
python3 "$h/confirm.py" e64-4 u64-4
python3 "$h/audit_tr.py" cparent cref bparent bref
python3 "$h/quadrature.py" fixed free free64
python3 "$h/clock_errors.py"
python3 "$h/witness.py"
for worker in 0 1 2; do python3 "$h/neighbors.py" "$worker" 3; done
(cd "$h" && python3 -c 'from record import *;combine((root/"logs").glob("neighbors*.csv"),root/"neighbors.csv")')
~~~

The observer jobs in the original run also included the final event
probes in later batches. The combined command covers the same 27
searches. To make a new package use the disposable export only.
Generate the hash list inside that export after adding the reductions.

~~~bash
(cd "$copy/$h" && python3 record.py && python3 record.py --raw && python3 figure.py &&
 find . -type f ! -name checksums.sha256 ! -path '*/__pycache__/*' -printf '%P\n' |
 LC_ALL=C sort | xargs sha256sum > checksums.sha256 &&
 python3 verify.py)
~~~

## Reading the records

All times are seconds, forces Pa, rates m/s, compliance m/Pa and
distances m. Line-integrated work is J/m. Single-section loss uses
J/m². The portable files are under the following directories.

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/data
refactoring/phase-field-fault/results/aspect-curved-trbdf2/data/audit
refactoring/phase-field-fault/results/aspect-curved-trbdf2/data/counterexample
refactoring/phase-field-fault/results/aspect-curved-trbdf2/data/controls
~~~

* The audit tables are ordered g then e, tagged 0 and 1. In raw
  solver files the legacy storage prefix `m` now holds **g**.
  The accepted parent input still has its original earlier stage.
  Each trace array has axes stage, field, key. The seven fields are
  C, D, U, age, travel, signed f, signed V. Physical keys run from
  1056 through 1315. Zero C and age denote absence. Phase arrays
  contain the exact signed linear and quadratic coefficients and
  drive on 3689, 4007, 4086 and 3768 in that order.
* `event`, `probes` and `entry` distinguish searches, restricted
  rejected/high/low checks and matched off-grid internal probes.
  `changes` includes discarded pairs. `brackets` uses accepted
  increments. `cost` stores cumulative counts and seconds, including
  all discarded solves. `pairs−step` includes repeated low/high
  checks. `negative.log` and `pivot` preserve nonconvergence.
* `differences` uses matched clocks only for point errors. `peaks`
  retains every individual signed extremum and its clock. In a g
  comparison `peaks_f` compares **different sampling horizons**.
  `sampled_f` compares extrema at shared samples and `both_f` covers
  the entire interval. `swaps` contains both directions. `neighbors`
  adds blocked minima, the 24 outer keys, the single-key probe and
  all-force checks. `witness` saves each of 196 terms for each tip
  row at selected clocks.
* `fixed` merges e16, e32, s32 g and e clocks. `free` merges u16,
  u32, v32 and `free64` merges u32, u64, v64. The independent solves
  discover events. `corner` and `edge` bisect local observation
  intervals on fixed and free trajectories. `same` and `other` start
  from e32-7 and corner at the common clock before release. The
  number gives the subdivision count. `cparent, cref` test fixed
  cessation and `bparent, bref` free cessation, from the matching
  split parent and the local reference respectively.
