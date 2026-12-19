# Reproduction from the worktree root

Use the 20B Release build and Python environment. The configure banner
42d1fcb29 predates incremental compilation. The last solver correction
is f5dfc25d5. The diff from there to e7e2912c83d5fa72cbdfc3e6da2e585ca234dcb2
in source, headers and the finite-seed example changes only the example
README. The launch comparison pins the executable itself, both decks, plugin,
old native archives, parents and sleep recovery records. Use the 20B recipe
if rebuilding. Local ranking and the phase and friction equations are unchanged.

Use Bash and a fresh destination with room for the raw data (7.7 GiB in this run). The recorded run used
`build-20b2-e7e2912c8`. Keep ASPECT, its output folder and the containing
libraries separate from the new test plugin. The old raw root in /tmp
was verified against the manifests. It can be populated again by extracting
each 20B native tar.zst into its named subdirectory and verifying the
per-file hashes. Historical A also requires the original full-plane 19B.2
reference checked by 20B. Leave all those sources read-only.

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
export e=$r/aspect-sustained-growth b=$r/aspect-endpoint-resolution
export x=$PWD/build-20b-e3cb8be0a w=/tmp/aspect-20b-e3cb8be0a
export a=$x/build u=$PWD/build-20b2-repeat
mkdir "$u" "$u/logs" "$u/checks" "$u/mpl"
export MPLCONFIGDIR=$u/mpl
bash "$b/baseline.sh" > "$u/logs/baseline" 2>&1
bash "$b/run.sh" &
d_pid=$!
# After D validates and the immutable example deck and plugin have been copied
wait_for_stage_dump() {
  until test -s "$1"; do
    kill -0 "$2" || { wait "$2"; return 1; }
    sleep 2
  done
}
wait_for_stage_dump "$u/D/step0000.bin" "$d_pid"
x="$u" w="$u" bash "$e/run.sh" A &
a_pid=$!
python3 "$b/integrate.py" "$u/ref" A > "$u/logs/refA" 2>&1 &
ra_pid=$!
python3 "$b/integrate.py" "$u/ref" D > "$u/logs/refD" 2>&1 &
rd_pid=$!
~~~

The commands below give one ordering by dependency. The original jobs
overlapped according to available workers. Schedule at most four
concurrent jobs, including single-process audits and builds. An available
checkpoint pass returns immediately. Run it again at the corner after
the first hold interval has closed. The streamed verification below
also saves late parents by actual permission and checks them against
both stage dumps. Start it before any late grant can rotate out of
the 64-slot ring. The clean A ring covers both late windows through
completion. Do not use an incomplete restart folder as input.

~~~sh
wait "$ra_pid"
wait_for_stage_dump "$u/A/step0110.bin" "$a_pid"
python3 "$b/checkpoints.py" "$u" A --available > "$u/logs/Acorners"
python3 "$b/checkpoints.py" "$u" A --step 105
python3 "$b/inventory.py" "$w" "$u/checks" > "$u/logs/scalar"
wait_for_stage_dump "$u/D/step0339.bin" "$d_pid"
python3 "$b/checkpoints.py" "$u" D --step 338
wait_for_stage_dump "$u/D/step0414.bin" "$d_pid"
python3 "$b/checkpoints.py" "$u" D --available > "$u/logs/Dcorners"
for j in 412 413; do python3 "$b/checkpoints.py" "$u" D --step "$j"; done
python3 "$b/qualification.py" "$u" A --historical "$w" > "$u/logs/original-A" 2>&1
wait "$rd_pid"
python3 "$b/growth.py" "$u" D --independent
python3 "$b/qualification.py" "$u" D --stream > "$u/logs/check-D" 2>&1 &
audit_pid=$!
bash "$b/sweep.sh" first 4 8 1 2 > "$u/logs/sweep-1"
bash "$b/sweep.sh" first 16 32 > "$u/logs/sweep-2"
python3 "$e/sensitivity.py" "$w" A 351 362 231 "$u/checks/shift-A.csv" > "$u/logs/shift-A"
cmp "$e/data/shift-A.csv" "$u/checks/shift-A.csv"
bash "$b/sweep.sh" whole 2 4 8 16 32 > "$u/logs/whole"
bash "$b/sweep.sh" shifted 4 8 16 32 > "$u/logs/shifted"
bash "$b/sweep.sh" before 2 4 8 > "$u/logs/before1"
python3 "$b/brackets.py" "$u" "$w" > "$u/logs/bisection"
bash "$b/sweep.sh" before 16 32 > "$u/logs/before2"
~~~

In a new execution the early checkpoint commands should be scheduled
while those slots are current, irrespective of other job durations.
They are extra archived examples. The permission checkpoints for both
specified windows are saved by the state-driven pass. The original
wrapper passed a mutable list into advancement and exported 13 empty
text lists after consumption. The initial snapshots retained their
complete lists. The export now uses a private copy. The totals script
keeps any empty file and reconstructs its text from that initial
snapshot, verifying every endpoint against the original list.

## Verification of complete histories

~~~sh
wait "$a_pid"
python3 "$b/checkpoints.py" "$u" A --available > "$u/logs/Aparents"
python3 "$b/qualification.py" "$u" A --archive "$w" > "$u/logs/check-A" 2>&1
python3 "$b/growth.py" "$u" A
python3 "$b/growth.py" "$u" A --independent
x="$u" w="$u" bash "$e/native.sh" A > "$u/logs/native-A" 2>&1
wait "$d_pid"
wait "$audit_pid"
python3 "$b/growth.py" "$u" D
python3 "$b/growth.py" "$u" D --cross "$w"
x="$u" w="$u" bash "$e/native.sh" D > "$u/logs/native-D" 2>&1
~~~

The D checker can instead run offline after D, omitting `--stream`,
if a concurrent `python3 "$b/checkpoints.py" "$u" D` has saved the late
parents during the run. The same accepted records, stages and absolute
targets are used in both cases.

## Actual interruption and restart

In the recorded execution both the D launch and the streaming audit exited
with status 143 during checkpoint writing. The internal log and the dump
for 1307 were complete. The ring pointer still selected slot 27. The mesh
in slot 28 had 59,200 of the required 69,568 bytes and its metadata and
resume payload belonged to an earlier rotation. That slot was ineligible.
After confirming there was no remaining writer, the following commands
resumed the run. Use them **only on the interrupted prefix** with that
verified parent, in place of continuing the original D and audit processes.

~~~sh
python3 "$b/checkpoints.py" "$u" D --step 1306
bash "$b/resume.sh" 1306 &
d_pid=$!
wait_for_stage_dump "$u/D/restored.bin" "$d_pid"
python3 "$b/checkpoints.py" "$u" D > "$u/logs/parents-watch" 2>&1 &
cp_pid=$!
python3 "$b/qualification.py" "$u" D --stream --external-parents > "$u/logs/check-D" 2>&1
wait "$cp_pid"
wait "$d_pid"
~~~

The recovery command moves the terminated outputs and their original
input and logs aside. The suffix `-sleep` selects the existing 20B
cost reader for an interrupted process. The cause of termination is
unknown. Only the complete slot is copied into the empty restart ring.
The output prefix for offline analysis stops at 1306. The 1307 attempt
before interruption is checked separately and excluded from physical time.
The original incomplete slot and partial audit are preserved. The new audit
reconstructs the entire history from zero.

## Native windows

The additional library contains one time stepping model. It reads an
ordered list of physical times derived from the native parent's clock
and the original targets. It cannot read a Python history, change the
material or commit a trial. ASPECT takes the minimum proposed step and
honors physical retries. The unchanged validator sees the original v2
signature. The nominal control loads the same library without inserting
any times. This exercises the checkpoint's already scheduled proposal
as well as every subsequent proposal.

~~~sh
cmake -S "$b" -B "$u/cap" -DAspect_DIR="$a" > "$u/logs/cap-build" 2>&1
cmake --build "$u/cap" -j1 >> "$u/logs/cap-build" 2>&1
for j in 399 351; do
  raw=$w
  if test "$j" = 351; then raw=$u; fi
  for level in 1 2 32; do
    bash "$b/replay.sh" "$j" first "$level"
    python3 "$b/window_review.py" "$u" "$raw" "$j" first "$level"
  done
  for family in whole before; do
    bash "$b/replay.sh" "$j" "$family" 2
    python3 "$b/window_review.py" "$u" "$raw" "$j" "$family" 2
  done
done
~~~

The A399 parents are the archived A398 and A399 ASPECT checkpoints.
A351 uses the clean rerun. The comparison of all original A values and
the entire work ledger also checks the bridge from A300. Each replay
has its own validated input, full launch log, restored pair, physical
partitions, attempts, native accepted stages and per-stage audit.
No job installs a timestep by editing a checkpoint.

## Extra controls and reduction

The runs in this section start two accepted increments before a permission
when the interval ending at the pre-grant state is under test. A349 starts
the first upstream family. A397 starts all three new A399 families.
The input to each algorithm comes from its own history.

~~~sh
bash "$b/sweep.sh" first 64 128 > "$u/logs/extra"
bash "$b/sweep.sh" whole 64 > "$u/logs/whole-64"
bash "$b/sweep.sh" shifted 64 > "$u/logs/shifted-64"
bash "$b/sweep.sh" upstream 2 4 8 16 > "$u/logs/upstream"
bash "$b/incoming.sh" > "$u/logs/incoming"
for level in 2 8; do
  bash "$b/replay.sh" 399 upstream "$level"
  python3 "$b/window_review.py" "$u" "$u" 399 upstream "$level"
done
bash "$b/replay.sh" 399 incoming 1
python3 "$b/window_review.py" "$u" "$u" 399 incoming 1
bash "$b/replay.sh" 399 uniform 32
python3 "$b/window_review.py" "$u" "$u" 399 uniform 32
~~~

The first two ASPECT upstream audits stopped at the strict sign assertion
on the reconstructed low. The final checker records that same comparison,
continues the other tests, and passes the failures to the strict verifier.
The original tracebacks remain in the data. For upstream 2 the external
timer log was empty, although ASPECT wrote a complete internal log and
attempt timers. That first calculation is retained separately under
`untimed` in the raw root. Repeating from the same checkpoint gave the
same physical stages and work. Count the additional attempt costs
separately. A fresh reproduction only requires one run.

The arrays in the independent subdirectories include the exact initial
queue, positive pairs, restriction witnesses and histories. The nominal
first-window extensions return to the original schedule after 39.25 µs.
The follow option is set for subdivision counts 1, 2 and 16 or greater at
that window. For a window with a later event, the code locates it freely.
Both separate ASPECT control replays at level 1 compare the original stages
as numerical arrays. No uninitialized padding bytes are compared.

~~~sh
python3 "$b/window_totals.py" "$u" > "$u/logs/totals"
python3 "$b/window_fields.py" "$u" "$u/checks/coupled" > "$u/logs/coupled"
python3 "$b/window_fields.py" "$u" "$u/checks/native" --native > "$u/logs/local-native"
python3 "$b/permission.py" "$u" > "$u/logs/permission"
python3 "$b/polynomial.py" "$u" > "$u/logs/polynomial"
python3 "$b/evidence.py" "$u" "$x"
python3 "$b/figures.py"
~~~

Run the last two commands in a separate reproduction worktree. The
evidence writer populates the tracked data directory from the local
raw histories. For a fresh analysis use an empty data directory there
to avoid carrying over the interruption or duplicate run records.
Regenerate its manifest as shown below before checking that copy.

## Portable checks on the committed evidence

Run these from the original checkout without regenerating any data.
Only Python's standard library and gzip support are required.

~~~sh
(cd "$b" && sha256sum --check --quiet checksums.sha256)
python3 "$b/verify.py" --evidence
strict_result=0
strict_output=$(python3 "$b/verify.py") || strict_result=$?
printf '%s\n' "$strict_output"
echo "Strict status $strict_result"
grep -Fxq 'Outstanding comparison failures 4' <<< "$strict_output"
test "$strict_result" -eq 1
~~~

The recorded strict result is 1 with exactly four lower-sign exceptions.
The evidence command exits 0 and lists them as well. The earlier baseline
script separately requires the 14 historical failures. The formatter
check uses Artistic Style 2.04 with the checkout's settings on a copy.

~~~sh
cp "$b/partition.cc" "$u/partition.cc"
astyle --options=contrib/utilities/astyle.rc "$u/partition.cc"
cmp "$b/partition.cc" "$u/partition.cc"
~~~

For a local integrity check after the original run, use these additional
commands. The first group is relative to the repository, the old Release
binaries to the original root, and the new native, reference and checkpoint
records to the fresh root. The comparison of source files covers production
and example sources. The analysis and test plugin sources are in the local
result manifest.

~~~sh
u=$PWD/build-20b2-e7e2912c8
sha256sum --check --quiet "$b/data/source.sha256"
sha256sum --check --quiet "$b/data/retired.sha256"
awk -F '\t' '$1 ~ /^build-1[678]/ {print $4 "  build-archives/" $1 ".tar.zst"}' \
  build-archives/index.tsv | LC_ALL=C sort > "$u/checks/retired-index"
LC_ALL=C sort "$b/data/retired.sha256" | cmp - "$u/checks/retired-index"
repo=$PWD
(cd "$x" && sha256sum --check --quiet "$repo/$b/data/original.sha256")
for group in build parents native independent windows replays window-logs untimed interruption; do
  (cd "$u" && sha256sum --check --quiet "$repo/$b/data/$group.sha256")
done
for run in A D; do
  (cd "$u/$run" && sha256sum --check --quiet "$u/native/$run.sha256")
done
~~~

To regenerate the portable manifest after generating the reports and plots,
run the following in the reproduction worktree.

~~~sh
(cd "$b" && find . -type f ! -name checksums.sha256 -printf '%P\0' |
 LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256)
~~~
