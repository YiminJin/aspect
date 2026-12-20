# Reproduce Stage 20C.3

Run Bash at the root of `experiment/20c3-curved-activation`, based on
`experiment/20c2-curved-entry` at 7be6174b34c6ff9ac77debf760b275bcef4b8bf4.

## Offline review

The verifier needs Python with NumPy and the sibling 20C.2 limits at
their original hash. The ordinary run checks the pass conditions and
requires the observed negative controls. Strict qualification also
requires temporal accuracy. Its expected exit is 1 with the diagnostic
below. An unexpected assertion fails either run.

~~~bash
set -eu
export d=refactoring/phase-field-fault
export r=$d/results
export b=$r/aspect-curved-entry c=$r/aspect-curved-activation
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
(cd "$c" && sha256sum --quiet -c checksums.sha256)
python3 "$c/verify.py"
log=$(mktemp)
status=0
python3 "$c/verify.py" --strict > "$log" 2>&1 || status=$?
cat "$log"
test "$status" = 1
grep -Fx 'Unresolved endpoint response. Defer sustained growth.' "$log"
~~~

Redraw and recompute both tables in a disposable copy.

~~~bash
copy=$(mktemp -d)
cp -r "$c" "$copy/"
view=$copy/aspect-curved-activation
python3 "$view/reduction.py"
cmp "$c/data/intervals.csv" "$view/data/intervals.csv"
cmp "$c/data/differences.csv" "$view/data/differences.csv"
MPLBACKEND=Agg MPLCONFIGDIR="$copy/cache" python3 "$view/figure.py"
~~~

## Inputs and retained artifacts

The host used ASPECT 3.1.0, GCC 12.4.0, deal.II 9.6.2, Open MPI
5.0.6, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1
and Matplotlib 3.11.2. NumPy long double has a 64-bit significand.
The original 68 checksums, control and original strict failure precede
new observations. The two scratch manifests cover 883 previous and
1,841 new files. Scratch can disappear on reboot. Offline checks
require only the Git evidence. The new raw manifest covers the
observer, native runs, original probes, independent states, supplied
review, partitions, per-run audits and logs. Package checksums cover
the portable reductions.

~~~bash
export old=/tmp/aspect-20c2-9169db03e
recorded=/tmp/aspect-20c3-7be6174b3
main=/home/ein/repository/aspect-pf-rsf
zip=$main/$d/Stage_20C2_review.zip
echo "1cd314fa877e7f72edc4df00a1eb3e81d7b1d3975f747dd105e7f8aba29c2024  $zip" | sha256sum -c -
(cd "$b" && sha256sum --quiet -c checksums.sha256)
python3 "$b/verify.py"
status=0
python3 "$b/verify.py" --strict || status=$?
test "$status" = 1
prior=$PWD/$b/data/native.sha256
current=$PWD/$c/data/archive.sha256
(cd "$old" && sha256sum --quiet -c "$prior")
(cd "$recorded" && sha256sum --quiet -c "$current")
~~~

On a new host recover the supplied zip and regenerate the original
private build, rising history and replays first, in a separate destination.
Use the 20C.2 run record below. Point `old` there and verify the
original gates and slots. The two scratch manifest checks above are
specific to this host's retained results.

~~~text
refactoring/phase-field-fault/results/aspect-curved-entry/RUN.md
refactoring/phase-field-fault/results/aspect-curved-entry/entry_limits.py
refactoring/phase-field-fault/results/aspect-curved-activation/data/archive.sha256
~~~

## New calculations

The equivalent serial sequence follows. Independent queues overlapped
in the recorded run. Use at most four workers, one numerical thread
per rank or Python job. The two MPI jobs use two ranks each.

~~~bash
export t=$(mktemp -d /tmp/aspect-20c3.XXXXXXXX)
export z=$old a=$old/build
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export ASPECT_SOURCE_DIR=$PWD UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export MPLBACKEND=Agg MPLCONFIGDIR=$t/mpl LC_ALL=C.UTF-8
unset grid keep save checkpoint backend manufactured
mkdir "$t"/{entry,logs,native,legacy}
for x in seed cap; do ln -s "$old/$x" "$t/$x"; done
for x in seed cap entry; do ln -s "$old/$x" "$t/native/$x"; done
unzip -q "$zip" -d "$t/review"
(cd "$t/review" && python3 check_probes.py && python3 stage_20c2_corner_check.py "$ASPECT_SOURCE_DIR/$b/data") > "$t/logs/companion"
python3 "$c/export.py" > "$t/logs/build"
z=$t bash "$b/run.sh" observe .08 6 6 1.5625e-8
cmp "$old/rising/stage/geometry0.txt" "$t/observe/stage/geometry0.txt"
sed 's/ *$//' "$t/observe/inputs.hex" | cmp - "$c/data/inputs.hex"
python3 "$c/windows.py"
python3 "$c/geometry_audit.py" > "$t/logs/geometry"
python3 "$c/weights.py"
~~~

Only the observer links a new geometry object. The ASPECT histories
use the original private binary. Verify slot metadata, payload clock,
keys, ties, permissions and previously restored values before use.
Each new replay also checks its restored payload. Run the original
independent experiment separately from the corrected FE branches.

~~~bash
(
  export z=$t/legacy PYTHONPATH=$PWD/$b
  python3 "$b/evolution.py" ref 6 6 1 0 > "$z/ramp.log"
  for p in sweep alternate grids common offset; do
    python3 "$t/review/probe_entry.py" "$p" > "$z/$p.log"
  done
)
bash "$c/series.sh" fresh
python3 "$c/priority.py" > "$t/logs/priority"
set -- e1 s1 e2 s2 e4 s4 e8 s8 e16 s16 e32 s32 e64 s64 \
  l1 l2 l4 l8 l16 l32 g8 g16 g32 u4 u8 v8 u16 v16 u32 v32 normal strike
bash "$c/series.sh" "$@"
python3 "$c/response.py" fe fresh "$@"
set -- e1 e8 s8 e16 s16 l8 g8 u4 u8 v8 mpie8 mpiu4
bash "$c/native.sh" "$@"
python3 "$c/response.py" as "$@"
python3 "$c/native_audit.py" "$@" > "$t/logs/rollback"
python3 "$c/crosscheck.py" > "$t/logs/free"
python3 "$c/signed_terms.py" > "$t/logs/signed"
python3 "$c/phase_sensitivity.py" > "$t/logs/sens"
python3 "$c/witness.py"
python3 "$c/section_time.py" > "$t/logs/section-final"
python3 "$c/affine_control.py"
~~~

Regenerate portable evidence in a copy using Python 3.11 or later.
The final command is the expected strict failure.

~~~bash
package=$(mktemp -d)
cp -r "$c" "$package/"
run=$package/aspect-curved-activation
mkdir "$package/aspect-curved-entry"
cp "$b/entry_limits.py" "$package/aspect-curved-entry/"
python3 "$run/package.py"
python3 "$run/reduction.py"
python3 "$run/figure.py"
python3 "$run/verify.py"
python3 "$run/verify.py" --strict
~~~

## Reading the evidence

* `as` identifies native ASPECT and `fe` independent FE. `eN,sN`
  advance the pending low by 7.8125 ns with equal and shifted clocks.
  `lN,gN` end at 5.75 µs. `uN,vN` search from step 100 with N
  subdivisions per original interval and one extra interval per shifted
  partition. `mpi` marks two ranks. `fresh` is the independent nominal
  control from zero through 5.78125 µs. `normal,strike` use fresh ramps
  then free 8. `base,flip` encode the sweep duration in units of 1e−5 ns.
* `moments` contains each positive legacy station stage and the
  corrected moments. `reclip` counts masks, `precise` compares full
  contractions, `geometry` compares maps and `rounding` separates
  substitutions. `companion` and `failing` without extensions retain
  the original diagnostic text. The compressed companion table compares
  the repeated probes.
* `stages` has both stages in time order, 0 midpoint and 1 endpoint.
  `added` is relative to the parent at both stages. `births` counts live
  keys new to this window. `grant` counts permissions per pair.
  `d`, `r`, `drive`, `swap` and `budget` suffixed by a row give its
  coefficient, normalized residual, normalized driving term, force
  substitution from endpoint to midpoint, and ±822 Pa envelope.
  `near` uses the least positive blocked reaction in the tip cells and
  face neighbors. `near_after` is the minimum after substitution.
  `near_fraction` is the maximum envelope divided by the corresponding
  blocked margin. The actual KKT test includes all rows.
* Each NumPy archive contains `keys` and `trace[stage,field,key]` with
  fields $C,D,Cf,U,f,V,\theta$ and travel in SI. Zero age marks an
  absent key. All formed labels start at the low recorded for that run.
  Binary64 copies serve plotting. Physical gates used unrounded
  observations. `drive` and `swap` resolve contributions to 3689,
  4007, 4086, 3768 and the stage-specific `near_row`. All neighboring
  contributions are assembled and tested before retaining that least
  stable row. The independent residual verifies the full sum.
* `intervals` reports maxima over steps and the switch bracket.
  `differences` compares final fields, common endpoints with positive
  newborns and per-key absolute peaks. Shifted one duplicates uniform
  two. `signed` contains 65-digit contractions recorded to 30 significant
  digits. `sensitivity` tests force changes on all new keys, the exclusive
  24 and 1304 alone. `witness` resolves the sign change by key.
* `entry, sign, birth, rows, probes, fe-grants` cover low/high,
  original proposals, repeated pairs, origins and tip decomposition.
  `free` compares independent histories. `mpi` checks replays.
  `reported` checks the observer. `attempts, native-cost, fe-cost`
  give attempts, corrections, factors or evaluations, wall seconds and
  peak KiB. FE counters are cumulative within each branch.
* `section, affine, steady` are scalar tests. The first growing inverse
  diagnostic demanded residuals below the available precision. Its
  failure is retained in `initial-inverse`. The final inverse brackets
  the root using both positive upper bounds and checks the traction
  residual to 1e−52 Pa. In `steady-before` the default scalar velocity
  correction gave a 1.06e−48 Pa identity error above the 1e−60 Pa
  arithmetic check. The 105-digit affine test tightens its correction
  to 1e−106 m/s. The original smooth and growing trajectories reproduced
  byte for byte after that separate option was added. These diagnostics
  do not enter either FE solver.
