# Reproduce the stationary runs

Run from the repository root in Bash. All calculations are local.
The clean tracked entry was e3cb8be0aae82d72f65e2bc1740544c75a64e73c
on experiment/nodal-cohesive-friction. The inventory of 193 pre-existing
untracked paths is preserved in the run root. The plan was committed as
42d1fcb29 before implementation. The build banner shows the configure
revision. The initial code is 899eae070 and the numerical correction
is ce5b0ff1f. The second executable was linked before a formatter
space was added in one map subscript. The subsequent incremental build also
contains the adjacent-time change in 26070f222 and a fallback that retains
the direct increment in long double (80040508a). The last build
(f5dfc25d5) permits that recovery after differencing as well. See
EQUATIONS.md for the order and residual checks.

The ordinary example is under the benchmark directory. The release
recipe uses ASPECT 3.1, GCC 12.4, deal.II 9.6.2 with 32-bit indices,
Trilinos 14.2.0, p4est 2.8.7, Open MPI 5.0.6, binary128 and libquadmath.
Native output uses the build host's long-double representation. Use the
Python environment of Stage 20A with assertions enabled. No model,
entry, step or permission is supplied to ASPECT by Python. The timed
wrapper records resource usage of mpirun.

## Clean reproduction

~~~sh
set -eu
export ASPECT_SOURCE_DIR=$PWD
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
unset PYTHONOPTIMIZE
r=refactoring/phase-field-fault/results
ea=$r/aspect-first-growth
e=$r/aspect-sustained-growth
p=benchmarks/growing_fault/finite_seed
for stage in aspect-first-growth online-section-growth curved-centroid-audit forced-steering; do
  (cd "$r/$stage" && sha256sum --quiet -c checksums.sha256) || exit 1
done
python3 "$r/online-section-growth/verify19d.py"
export x=$PWD/build-20b-repeat w=/tmp/aspect-20b-repeat
export y=$PWD/build-20a-31f9811d5
export a=$x/build MPLCONFIGDIR=$x/mpl
mkdir "$x" "$w" "$x/logs" "$x/checks" "$w/build"
ln -s "$w/build" "$a"
cmake -S . -B "$a" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON
cmake --build "$a" --target aspect -j3
for inputs in "$p:case" "$ea:probe"; do
  name=$x/${inputs#*:}
  cmake -S "${inputs%:*}" -B "$name" -DAspect_DIR="$a"
  cmake --build "$name" -j1
done
(cd "$x/case" && "$a/aspect" --validate seed.prm && "$a/aspect" --validate hold.prm)
bash "$e/keep.sh" A 76 87 88 107 108 109 127 128 129 130 131 133 134 184 203 206 269 270 300 398 399 &
keeper=$!
bash "$e/run.sh" A
wait "$keeper"
bash "$e/keep.sh" C 58 224 248 249 303 304 347 348 364 384 385 &
fine_keeper=$!
bash "$e/run.sh" C &
space=$!
bash "$e/run.sh" B
wait "$space"
wait "$fine_keeper"
bash "$e/run.sh" cap
bash "$e/run.sh" ramp
PYTHONPATH="$e" python3 -c 'import os,early,pathlib as p
early.prefix(p.Path(os.environ["w"])/"ramp",p.Path(os.environ["y"])/"direct2")'
~~~

Use at most four workers total, one numerical thread per rank. The
three histories and cap regression all use one direct rank. The ring
of 64 checkpoints is for recovery during long calculations. The shell
copy loop only saves post-accept restore points. The indices used by
the copy loop do not affect a simulation. The independent audit can
run in parallel as one more process once all three calculations have
written a work file. It reads only completed snapshots.

~~~sh
# A nonzero exit retains all discrepancies for inspection. Continue the
# independent measurements below after checking for complete physical rows.
python3 "$e/monitor.py" "$w" "$x/stream" > "$x/logs/stream" 2>&1 || tail -15 "$x/logs/stream"
for run in A B C; do
  python3 "$e/passage.py" "$run" "$w/$run" "$x/observations/$run"
done
python3 "$ea/check20a.py" "$w/cap" "$PWD/build-19d-aead5ac32/flat" "$x/checks/cap"
~~~

Alternatively run the following command for one complete trajectory
or a selected inclusive range with `--first` and `--last`. The same
routine is used by the serial monitor.

~~~sh
python3 "$e/check20b.py" A "$w/A" "$x/single/A"
~~~

### Legacy cap and checkpoint controls

The archived executable and plugin stay read-only. The legacy cap
case intentionally ends after the first two spurious intervals.

~~~sh
mkdir "$x/old" "$w/old"
cp "$y/case/seed.prm" "$y/case/"*.release.so "$x/old/"
cat > "$x/old/cap.prm" <<EOF
include seed.prm
set End time = 4.375e-6
set Maximum time step = 1.25e-7
set Output directory = $w/old
EOF
(cd "$x/old" && python3 "$ASPECT_SOURCE_DIR/$ea/timed.py" mpirun --bind-to none -np 1 \
  "$y/build/aspect" cap.prm > "$x/logs/old" 2>&1)
bash "$e/replay.sh" old-resume 88 5.75e-6 1 old
python3 "$ea/check20a.py" "$w/old-resume" "$PWD/build-19d-aead5ac32/flat" \
   "$x/checks/old-resume" --first 89 --last 89 --base "$y/direct2"
python3 "$e/early.py" "$w" "$y" hold cap
for control in incompatible wrong-schedule wrong-law; do
  if bash "$e/replay.sh" "$control" 88 5.75e-6 1 "$control"; then exit 1; fi
done
if bash "$e/replay.sh" wrong-wall 108 8.125e-6 1 wrong-wall; then exit 1; fi
bash "$e/replay.sh" preentry 76 4.3749999999999996e-6 1 check
bash "$e/replay.sh" ending 107 8e-6 1 check
bash "$e/replay.sh" opening 108 8.125e-6 1 check
bash "$e/replay.sh" clean 107 8.0009765624999972e-6 1 direct
bash "$e/replay.sh" cut 108 8.0009765624999972e-6 1 limited
python3 "$e/replay_checks.py" "$x" "$w"
~~~

The cap failure was also reconstructed arithmetically. The first limited
pilot used a longer end time and was stopped after two complete cutback
sequences. The bounded replay above stops immediately after the first
accepted shortened interval. The earlier starting probe produced valid
fields but the surrounding script was edited while active and returned
a shell error. The complete clean rerun is named opening.

## Actual retained segments

The actual roots are below. The permanent root contains copies of
needed checkpoint parents, logs and compressed native output. Scratch
contains the uncompressed per-run directories and build.

~~~text
build-20b-e3cb8be0a
/tmp/aspect-20b-e3cb8be0a
~~~

The 200 ns A pilot used the original 20000% growth parameter, later
increased in the hold input only. Through step 134 it never restricted
a proposal. The first linear failure is the attempted step 135. Its
subsequent cutbacks are stored separately with the entire pilot. The
original C process already running on the same build reached its first
failed direction at step 59. The runs were stopped, the raw output and
logs renamed A0 and C0, and the respective parents 134 and 58 retained.
After the local incremental build with `-j1` the following commands
continued the histories. B ran from preparation on the corrected build.
No direction in the reused prefixes had encountered the new fallback.
The new maximum relative increase is independent of the physical
loading schedule. No checkpoint was given additional targets.

~~~sh
export prefix=A0 grid=A
bash "$e/replay.sh" A 134 44e-6 1 direct
export prefix=C0 grid=C
bash "$e/replay.sh" C 58 44e-6 1 direct
unset prefix grid
~~~

The script links the completed binary output prefix and copies its
accepted text ledger up to the checkpoint. It reads history only
through the normal ASPECT restore mechanism. Attempts and solver logs
remain separate for cost accounting.

The second A segment exhausted the original search at step 399 after
reaching two adjacent representable times. Saved the earlier directory,
input and logs as A1. Rebuilt the executable after the search fix.
The segment from A1 at parent 398 started with a cold restore.

~~~sh
cmake --build "$a" --target aspect -j1
grid=A prefix=A1 bash "$e/replay.sh" A 398 44e-6 1 direct
~~~

The laptop was suspended during the runs. All three launcher logs
ended before suspension. Each ASPECT log completed one more physical
increment, followed by a partial checkpoint write. There was no
numerical failure message. Avoid those slots, including two with
metadata remaining from the previous use. The preceding complete
restart files had valid compression headers, decompressed lengths,
mesh sizes and next-step numbers. Save them and both last state records
separately under `sleep-recovery`. Keep the interrupted directories and
the corresponding launcher logs and inputs with a `-sleep` suffix.
For all three calculation segments use the corresponding ASPECT
`log.txt` for the complete attempt counts where the launcher stopped.
The following commands describe these cold restarts from the retained
checkpoint copies in `parents`.

~~~sh
grid=A prefix=A-sleep bash "$e/replay.sh" A 398 44e-6 1 direct
grid=C prefix=C-sleep bash "$e/replay.sh" C 224 44e-6 1 direct
grid=B prefix=B-sleep bash "$e/replay.sh" B 516 44e-6 1 direct
bash "$e/keep.sh" B 569 570 688 689 782 783
bash "$e/keep.sh" C 248 249 303 304 347 348 384 385
python3 "$e/clock_check.py" "$x" "$w"
python3 "$e/replay_checks.py" "$x" "$w"
~~~

Run the copy loops alongside the calculations. The accepted binary
prefixes are hard links. No interrupted proposal supplies the new parent.
The first new output is compared with the saved pair and ledger. The old
calculation at the same time is counted only in the interruption ledger.
The audit was restarted from preparation in a fresh output directory.

### Precision check and completion of the primary run

The resumed A segment is preserved as A2. It reproduced step 399,
accepted the split tail to step 403, then stopped on the usual repeat
limit at step 404. The full failed segment remains available. Save the
complete checkpoint in slot 16 from step 399. Keep the A2 native results
and launcher log in their own directories. From that parent the final
executable takes steps 400 and 401 at the two original targets.

~~~sh
cp -r "$w/A2/restart/16" "$x/parents/A/399"
cmake --build "$a" --target aspect -j1
grid=A prefix=A2 bash "$e/replay.sh" A 399 44e-6 1 direct
python3 "$e/clock_check.py" "$x" "$w"
python3 "$e/replay_checks.py" "$x" "$w"
python3 "$e/subdivide.py" "$w" "$x/checks/subdivide-A" A2
python3 "$e/passage.py" A "$w/A" "$x/observations/A"
python3 -u "$e/check20b.py" A "$w/A" "$x/stream/A"
~~~

Preserve the first pass of the concurrent checker separately. It stopped
on A at step 335 when I moved the A2 directory during the audit. The
independent A check above starts over at the relaxed state, checks the
entire final sequence and reports common-time errors after writing the
tables. The monitor continues independently for B and C.

For the numerical experiment I also replayed the first failed full
proposal from 399 on a diagnostic build of 26070f222. At the first
empty group in the catch block of Growth::Equilibrium::correction,
I recorded the assembled linearization then stopped that diagnostic
process. No diagnostic hook remains. The snapshot starts with n, the
first phase row, the number of border rows and the unmodified phase
scale. The next n records give solver index, physical index, scale,
residual and fixed bit. The remaining records give matrix row, column
and value. All indices are zero based. All fixed increments are zero.
The identity in the border is implicit. The saved matrix allows this
check with a different sparse factorization, independent of ASPECT.

~~~sh
zstd -qdc "$x/native/operator.txt.zst" > "$w/failed-direction.txt"
python3 "$e/correction.py" "$w/failed-direction.txt"
~~~

### Completion of B and C

The first B continuation (B2) reached 43.75 on the build before
80040508a. The next proposal needed the direct precision recovery.
Keep the accepted split tail of B2, including the later bounded failure,
separate from the original schedule. The 80040508a executable continued
from 784, the last common point. The concurrent audit of B2 stopped at
785 when the shorter duration correctly left the nominal time queued.
The new independent check starts from preparation. Keep the original
partial audits in checks/stream-interrupted and checks/stream-B2.

~~~sh
cp -r "$w/B/restart/17" "$x/parents/B/784"
grid=B prefix=B bash "$e/replay.sh" refined 784 44e-6 1 direct
python3 -u "$e/check20b.py" B "$w/refined" "$x/stream/B"
# After preserving B as B2 and making B a hard-linked copy of refined
python3 "$e/subdivide.py" "$w" "$x/checks/subdivide-B" B2
python3 "$e/passage.py" B "$w/B" "$x/observations/B"
~~~

The resumed C launcher exited with status 143 during the checkpoint
after 365. The last usable slot was 45 at 364. After verifying the
restore, keep that segment as C2 and point C at space. The serial
monitor continued from its prior shared clock through 382 and was
then terminated (143) independently of ASPECT. Preserve its tables
in checks/stream-C382. Use the final C-only audit below, which starts
at the relaxed state. All three complete checks therefore have their
own logs. The earlier mixed stream records the interruptions.

~~~sh
cp -r "$w/C/restart/45" "$x/parents/C/364"
grid=C prefix=C bash "$e/replay.sh" space 364 44e-6 1 direct
python3 -u "$e/monitor.py" "$w" "$x/stream" C
~~~

At the original proposal for 390 the direct solve in phase differences
also needed extended precision. The previous run, space, is preserved
as C3. I copied the post-389 slot, applied f5dfc25d5 and continued in
combined. Point C at combined after the cold restore. The serial
checker had completed 383, so it consumed the common prefix and then
the unsplit solution. The C3 pilot was stopped during a retry after
four accepted pieces. Its last complete slot and the later failed
attempts are archived. The first independent check below starts just
before the final grant. The second repeats only the recovered step
from its own incoming state. The third repeats all four split pieces.

~~~sh
cp -r "$w/space/restart/06" "$x/parents/C/389"
cmake --build "$a" --target aspect -j1
grid=C prefix=space bash "$e/replay.sh" combined 389 44e-6 1 direct
python3 "$e/check20b.py" C "$w/combined" "$x/checks/combined" --first 384 --last 390
python3 "$e/subdivide.py" "$w" "$x/checks/subdivide-C" C
python3 "$e/subdivide.py" "$w" "$x/checks/subdivide-C3" C3
python3 "$e/passage.py" C "$w/C" "$x/observations/C"
~~~

### Replay windows and clock sensitivity

~~~sh
bash "$e/replay.sh" pivotA 134 1.1249999999999999e-05 1 direct
grid=C bash "$e/replay.sh" pivotC 58 2e-6 1 direct
for pilot in A0 C0; do python3 "$e/subdivide.py" "$w" "$x/checks/subdivide-$pilot" "$pilot"; done
python3 "$e/replay_checks.py" "$x" "$w"
bash "$e/replay.sh" bridge 203 2.0124999999999998e-05 1 direct
test -d "$x/parents/A/206" || cp -r "$w/bridge/restart/15" "$x/parents/A/206"
python3 "$e/replay_checks.py" "$x" "$w" bridge
bash "$e/replay.sh" veto 127 1.0499999999999999e-05 1 veto
python3 "$e/replay_checks.py" "$x" "$w" veto
bash "$e/replay.sh" corner 108 8.249999999999999e-6 2 direct
bash "$e/replay.sh" pending 128 1.0749999999999999e-5 2 direct
bash "$e/replay.sh" krylov 206 2.0375000000000001e-5 2 krylov
bash "$e/replay.sh" tail 399 44e-6 2 direct
python3 "$e/replay_checks.py" "$x" "$w" corner pending tail krylov
python3 "$e/sensitivity.py" "$w" A 351 362 231 "$x/checks/shift-A.csv"
python3 "$e/sensitivity.py" "$w" B 689 696 231 "$x/checks/shift-B.csv"
python3 "$e/sensitivity.py" "$w" A 128 130 184 "$x/checks/shift-early.csv"
~~~

Bridge recovers the native pre-grant parent from a previously saved
checkpoint. The three intervening steps must match exactly. The
two-clock experiment is entirely offline. The program starts two
unreflected Python continuations from the same neutral endpoint
immediately before an event. It varies only the grant clock and then
resumes common targets, with the common membership independently checked.

### Other regressions and formatting

~~~sh
mkdir "$w/ctest"
ln -s "$w/ctest" "$x/ctest"
for test in unit frozen strip; do bash "$ea/controls.sh" "$test"; done
bash "$ea/controls.sh" ctest || tail -10 "$x/logs/ordinary"
python3 "$e/baselines.py" "$y" "$x"
for test in examples mature transported history; do bash "$ea/controls.sh" "$test"; done
~~~

The same sequence ran again on 80040508a with a fresh test root.
For that repeat use the commands below, leaving the earlier root intact.

~~~sh
final=$w/final-tests
mkdir -p "$final/logs"
for test in unit frozen strip; do x="$final" bash "$ea/controls.sh" "$test"; done
x="$final" bash "$ea/controls.sh" ctest || tail -10 "$final/logs/ordinary"
python3 "$e/baselines.py" "$y" "$final"
for test in examples mature transported history; do x="$final" bash "$ea/controls.sh" "$test"; done
~~~

The last incremental build changes only a previously rejected stationary
direction. Revalidated the two inputs and repeated the directly affected
C window, unit, 16D and CTest controls in a separate destination.

~~~sh
z=$w/combined-tests
mkdir -p "$z/logs"
(cd "$x/case" && "$a/aspect" --validate seed.prm && "$a/aspect" --validate hold.prm)
x="$z" bash "$ea/controls.sh" unit
x="$z" bash "$ea/controls.sh" ctest || tail -10 "$z/logs/ordinary"
python3 "$e/baselines.py" "$y" "$z"
~~~

The pre-growth and 20A CTest differences retained by the preceding
stage supply the two controls. Compare just the numerical diagnostics
before the run-specific paths. No test reference files are modified.
The checkout formatter function was run on scratch copies of all
modified C++ sources using Artistic Style 2.04. Retain pre-existing
unrelated formatting.

~~~sh
export astyle=/opt/astyle/2.04/bin/astyle TMPDIR=/tmp
source <(sed -n '111,135p' contrib/utilities/indent)
for path in "$p/loading.cc" include/aspect/material_model/phase_field_fault/stationary_cut_history.h \
    source/material_model/phase_field_fault/{stationary_cut_history,stationary_growth}.cc \
    include/aspect/simulator/solver/phase_field_fault_assembly.h \
    source/simulator/solver/{stationary_growth,fault_stage_linear_solver}.cc; do
  copy="$x/format/$path"
  mkdir -p "$(dirname "$copy")"
  cp "$path" "$copy"
  indent_file "$copy"
  diff -u "$path" "$copy" || true
done
git diff --check
~~~

## Retain and inspect the numerical record

The checked-in checker needs Python 3 and the standard library only.
The default invocation deliberately returns nonzero on a common-time
failure. The evidence mode checks the portable manifest, physical thresholds,
passage and timing controls, then lists the same exceptions for review.
Run the plot script separately with NumPy and Matplotlib.

~~~sh
(cd "$e" && sha256sum --quiet -c checksums.sha256)
python3 "$e/verify.py" --evidence
mkdir -p "$x/figures"
python3 "$e/figure.py" "$e/data" "$x/figures"
python3 "$e/verify.py"
~~~

The following are the archive and reduction commands for the retained
campaign. Use a fresh destination for repetitions. A clean forward run
does not need the pilot segments or suspension controls. The retention
script additionally records failed-pilot evidence and the actual build,
parent and sleep recovery manifests from this checkout.

~~~sh
for name in A B C cap ramp old old-resume preentry ending starting opening \
            clean cut limited bridge veto corner pending tail krylov pivotA pivotC A0 C0; do
  bash "$e/native.sh" "$name" >> "$x/logs/archives"
done
for name in A1 A-sleep B-sleep C-sleep; do
  bash "$e/native.sh" "$name" segment >> "$x/logs/archives"
done
bash "$e/native.sh" A2 segment 399 >> "$x/logs/archives"
bash "$e/native.sh" B2 segment 784 >> "$x/logs/archives"
bash "$e/native.sh" C2 segment 364 >> "$x/logs/archives"
bash "$e/native.sh" C3 segment 389 >> "$x/logs/archives"
out=$x/reduced
mkdir -p "$out/data"
python3 "$e/cost.py" "$x" "$w" "$out/data" A B C cap bridge veto corner pending tail krylov ramp
python3 "$e/report.py" "$x" "$out/data" A B C corner pending tail krylov veto bridge
python3 "$e/retain.py" "$x" "$w" "$out/data"
python3 "$e/figure.py" "$out/data" "$out"
~~~

The pilot suffixes omit the accepted binary prefix already present in
A, B or C. To recheck a physical history without the scratch directory,
use the matching platform and the original neutral histories with
their manifests. Check the native container and its embedded file list
before running the independent check. Example for B follows.

~~~sh
x=$PWD/build-20b-e3cb8be0a
repo=$PWD
for manifest in native parents sleep-recovery; do
  (cd "$x" && sha256sum --quiet -c "$repo/$e/data/$manifest.sha256")
done
restore=$(mktemp -d)
mkdir "$restore/B"
zstd -qdc "$x/native/B.tar.zst" | tar -xf - -C "$restore/B"
(cd "$restore/B" && sha256sum --quiet -c "$x/native/B.sha256")
python3 "$e/check20b.py" B "$restore/B" "$restore/audit"
python3 "$e/passage.py" B "$restore/B" "$restore/observations"
~~~

The build and pilot hashes identify binaries used during the work.
Rebuilding or clearing scratch can change their availability. The
permanent native archives and saved restart parents are independent
of those binaries. The review tables contain the accumulated scalar
evidence and the compressed per-stage tests. A native archive is needed
to reevaluate the FE rows.
