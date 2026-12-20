# Local reproduction and restart

Use Bash from the root of the integration worktree, starting at
a03efb831d1f42bd81b53297a03a03ee28bdc9e4 with the Stage 20C.6
commits applied. Keep runs in a fresh directory. The supplied Python
drivers call the independent Cartesian FE implementation and local
UMFPACK. There are no ASPECT processes or MPI ranks in these tests.
Run independent command lines concurrently only while the total number
of numerical workers is at most four. The measured interpreter was
Python 3.14.7 with NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.
The original author-supplied inputs were outside this integration
checkout. The assignment SHA-256 was
`4e5845daffc22585f27f0841b1e393309d566518afd0b50668fdac6c1f7ee70f`
and the review archive SHA-256 was
`0255fd2221357fca5dfff770b702ce9bb1a02db4e619476c95512bd3163fa26b`.

~~~bash
set -euo pipefail
export d=refactoring/phase-field-fault r=refactoring/phase-field-fault/results
export h=$r/aspect-curved-trbdf2 j=$r/aspect-curved-timing c=$r/aspect-curved-activation
export k=$r/aspect-curved-overnight
export LC_ALL=C.UTF-8 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export t=$(mktemp -d /tmp/20c6.XXXXXXXX)
mkdir "$t"/{fe,logs,audit}
export old=$t z=$t prior=$t MPLCONFIGDIR=$t/mpl
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp
git rev-parse experiment/20c5-coupled-timing
git status --short
df -B1 /tmp .
(cd "$h" && sha256sum --quiet -c checksums.sha256)
(cd "$j" && sha256sum --quiet -c checksums.sha256)
python3 "$j/verify.py"
for kind in original coupled
do
  rc=0
  python3 "$j/verify.py" --strict-"$kind" > "$t/$kind" 2>&1 || rc=$?
  test "$rc" = 1
  cmp "$t/$kind" "$j/data/strict-$kind.txt"
done
python3 "$j/failing_pair.py"
~~~

## Prior states

The old scratch directories were absent. Recover the independent
midpoint state through step 102 using the old positive-capacity
search. The final unrefined midpoint proposal through 5.75 µs is used
only to cause that search. Start the free control by solving the last
TR pair of the historical r8 from the archived penultimate state.

~~~bash
(cd "$c" && python3 -c 'from solve import *; integrate(ActivationPlane(),root/"fe/fresh",list(ramp())+[v for v in window() if v<=5.75e-6])')
(cd "$j" && python3 -c 'from failing_pair import *; from stages import save,root,partition; from experiment import Run; o=ActivationPlane(); s=restore(saved/"r8.npz",o)[0]; p=Unpredicted(o).trial(s[1],5.71875e-6,[]); save(root/"r8_start",p,[]); r=Run(o,"verify_free",root/"r8_start.npz",depth=4); r.integrate(partition("u64",r.old.time))')
~~~

The supplied review archive also includes the free replay above. In the
original run the following supplementary checks replaced the second
command. Use the author-provided archive in the original worktree.

~~~bash
main=/home/ein/repository/aspect-pf-rsf
unzip -q "$main/Stage_20C5_review.zip" -d "$t/review"
(cd "$t/review" && sha256sum --quiet -c sha256sums.txt)
(cd "$j"
 python3 "$t/review/check.py"
 python3 "$t/review/free.py"
 for name in pending free earlier
 do
   python3 "$t/review/local.py" "$name"
 done)
~~~

## FE runs

The first two full ramps use the same stage solver and initial iterate
as the prior TR loading. A completed interval is marked by its compressed
log. Repeating the identical loading command restores each complete knot
and skips it. A partial last knot is recomputed from the previous one.
For short paths the complete flag is `done.csv`. Never run a different
schedule into an existing folder. A failed short path retains the last
accepted checkpoint. Use a fresh path for a complete repeat. The
non-publishing probe cache skips exact previously measured clocks.

~~~bash
for n in 16 32 64
do
  python3 "$k/fe_stream.py" r"$n" "$n"
done
python3 "$k/switch_pilot.py" pending_64a r8_64a
python3 "$k/pair_retry.py" pending r8
python3 "$k/time_paths.py" pending_a512 pending_q512 r8_a512 r8_q512
python3 "$k/rollback.py" pending_64a_g4 r8_64a_g4 pending_64a_u4 r8_64a_u4
python3 "$k/embedded_load.py" pilot
~~~

~~~bash
python3 "$k/compare_ramps.py" r16 r32 r16:r32
python3 "$k/loading_probes.py" prefix
python3 "$k/compare_ramps.py" prefix:r16:23 prefix:r32:23
python3 "$k/embedded_load.py" grade 0
python3 "$k/embedded_load.py" offset .31
python3 "$k/compare_ramps.py" grade offset grade:r16 grade:r32 offset:r16 offset:r32 grade:offset
python3 "$k/compare_ramps.py" r64 r32:r64 r16:r64 grade:r64 offset:r64
python3 "$k/force_history.py" r16:r32 r32:r64
python3 "$k/refine_load.py" 128
python3 "$k/compare_ramps.py" i128 r64:i128 r32:i128
python3 "$k/matrix.py" i128 64a old
for level in 256 512
do
  python3 "$k/refine_load.py" "$level"
  s=i$level
  python3 "$k/compare_ramps.py" "$s" i128:"$s" r64:"$s"
  python3 "$k/matrix.py" "$s" 64a old
  python3 "$k/time_paths.py" "$s"_a512 "$s"_q512
done
~~~

The partial forecast also used `python3 "$k/compare_ramps.py" r16:r32:48`.
It is superseded by the complete result. The probe cache can be queried
while independent paths are progressing. The commands here put completed
paths before their observers to make a sequential re-run simpler.

~~~bash
python3 "$k/run_receipts.py" screen pending_old64a r8_old64a pending_64a_g4 r8_64a_g4 pending_64a_u4 r8_64a_u4
for f in pending_a512 pending_q512
do
  python3 "$k/observe_time.py" "$f" pending_old64a pending_64a_g4 pending_64a_u4
  python3 "$k/crest.py" "$f" 4 .1 pending_old64a pending_64a_g4 pending_64a_u4
done
python3 "$k/intervals.py" pending screen a512 q512 old64a 64a_g4 64a_u4
python3 "$k/linked_span.py" pending first 4 old64a 64a_g4 64a_u4
python3 "$k/matrix.py" pending,r8 32a,64v,64q old,g4,u4
python3 "$k/compact.py"
python3 "$k/matrix.py" pending,r8 64a,32a,64v,64q,128a p4
python3 "$k/trigger_check.py" pending_old64a r8_old64a
python3 "$k/linked_span.py" r8 first 4 old64a 64a_g4 64a_u4 64a_p4
python3 "$k/matrix.py" pending,r8 64a g2,g8,p2,p8
python3 "$k/matrix.py" pending,r8 64b,32b,32v,32q old,g4,u4,p4
python3 "$k/matrix.py" pending,r8 128a old,g4,u4
python3 "$k/matrix.py" pending,r8 128a,64a,64x,64q,32x c4
python3 "$k/matrix.py" i128 64a c4
python3 "$k/loading_probes.py" r16 r32 dense 1
python3 "$k/loading_probes.py" grade offset lateral 3
python3 "$k/all_rows.py" pending_old64a r8_old64a pending_a512 pending_q512 r8_a512 r8_q512
python3 "$k/across.py" observe pending r8
python3 "$k/check_cases.py" observe pending r8
python3 "$k/check_cases.py" tight pending r8
python3 "$k/check_cases.py" compare pending r8
python3 "$k/across.py" collect pending r8
~~~

## Failures and restarts

The first free aligned fine run encountered an incoming clock and
a new window boundary separated by one binary64 ulp. The internal
clock could not be represented. The assertion stopped the run before
publishing the invalid pair. The window now drops redundant outer
clocks within four ulps, consistent with the original matching rule.
The original failed path remains under `$t/failed/r8_a512`. The actual
continuation ran `python3 "$k/resume_fine.py" r8_a512`, after moving
the failed directory intact. This reuses the first 768 pairs, verifies
their times and charges the additional 21 attempts, 100 factorizations
and 19.60 seconds. A cold run on the corrected grid needs no recovery.

Three Python import collisions occurred during development. They were
resolved with local module names. The probe reader initially assumed
monotonically ordered stages across independent solves and now checks
ordered endpoints and each individual pair. A reporting key collision
discarded the first pending crest measurement after 52 attempts. Its
repeat used 105 factorizations. These failures did not modify the
physical tests. Timing costs refer to successful measured workloads
with the stated recovery, excluding development and analysis time.

The same clock issue affected a separate tighter endpoint diagnostic
on free a512. Requested clock 35 was one ulp past an endpoint.
The complete nominal path was unchanged. The probe cache retained
32 observations, so two unflushed repeats plus one invalid attempt
are additional diagnostic work. Re-running the tight command above
now recognizes that endpoint and repeats its pair from the original
parent.

## Higher-resolution and independent controls

~~~bash
python3 "$k/matrix.py" pending,r8 256a c4
for s in pending r8
do
  python3 "$k/linked_span.py" "$s" confirmed 8 old64a 64a_g4 64a_u4 64a_c4 128a_c4 256a_c4 64x_c4 64q_c4 32x_c4 32a_p4 32b_p4 32v_p4 32q_p4 64b_p4 64v_p4 64a_p2 64a_p8 64a_g2 64a_g8
  python3 "$k/linked_span.py" "$s" reference 8 a512 q512 64a_c4 128a_c4 256a_c4
  python3 "$k/linked_span.py" "$s" matrix 4 old32a old32b old32v old32q old64b old64v old64q old128a 128a_g4 128a_u4 32a_g4 32a_u4 32b_g4 32b_u4 32v_g4 32v_u4 32q_g4 32q_u4 64b_g4 64b_u4 64q_g4 64q_u4 64v_g4 64v_u4
done
python3 "$k/check_cases.py" observe pending r8
python3 "$k/check_cases.py" tight pending r8
python3 "$k/all_rows.py" +pending_a512 +pending_q512 +r8_a512 +r8_q512
python3 "$k/resolve_events.py" pending r8
python3 "$k/stop_replay.py" --prepare
python3 "$k/compare_ramps.py" i256:i512
python3 "$k/force_history.py" r64:i128 i128:i256 i128:i512 i256:i512
python3 "$k/anchor_checks.py" i128 i256
python3 "$k/anchor_checks.py" i256 i512
python3 "$k/local_loading.py"
python3 "$k/loading_pair.py" --prepare
python3 "$k/rate_budget.py"
python3 "$k/loading_rows.py"
python3 "$k/loading_holds.py"
for test in mixed tight shift measure
do
  python3 "$k/budget_replay.py" "$test"
done
python3 "$k/matrix.py" i512,i256 32a,32x c4
python3 "$k/matrix.py" i512,i256 32a,32x c2
python3 "$k/matrix.py" pending,r8 32a,32b,32v,32q,32x c2
for s in i512 i256
do
  python3 "$k/matrix.py" "$s" 64a,128a,64x c4
  python3 "$k/time_paths.py" "$s"_a256 "$s"_v256
  python3 "$k/resolve_events.py" "$s"
  python3 "$k/linked_span.py" "$s" confirmed 4 old64a 64a_c4 128a_c4 64x_c4
  python3 "$k/linked_span.py" "$s" reference 8 a512 q512 32a_c4 32x_c4
  python3 "$k/linked_span.py" "$s" floor 4 32a_c2 32x_c2
done
for s in pending r8
do
  python3 "$k/linked_span.py" "$s" floor 4 32a_c2 32b_c2 32v_c2 32q_c2 32x_c2
done
python3 "$k/check_cases.py" observe pending r8 i256 i512
python3 "$k/check_cases.py" tight i256 i512
python3 "$k/across.py" observe i256 i512
python3 "$k/check_cases.py" compare pending r8 i256 i512
python3 "$k/across.py" collect pending r8 i256 i512
python3 "$k/matrix.py" i512,i256 64a,64x c2
python3 "$k/matrix.py" pending,r8 64x c2
for s in pending r8 i256 i512
do
  aligned=64a_c2
  if [[ "$s" = pending || "$s" = r8 ]]; then aligned=64a_p2; fi
  python3 "$k/linked_span.py" "$s" cheaper 4 "$aligned" 64x_c2
  python3 "$k/check_cases.py" observe "$s"
  python3 "$k/check_cases.py" tight "$s"
  python3 "$k/check_cases.py" compare "$s"
  python3 "$k/across.py" collect "$s"
done
for s in pending r8 i256 i512
do
  tags=128a
  if [[ "$s" = pending || "$s" = r8 ]]; then tags=64b,64v,64q,128a; fi
  python3 "$k/matrix.py" "$s" "$tags" c2
  if [[ "$tags" = 128a ]]
  then
    python3 "$k/linked_span.py" "$s" economy 4 128a_c2
  else
    python3 "$k/linked_span.py" "$s" economy 4 64b_c2 64v_c2 64q_c2 128a_c2
  fi
  python3 "$k/check_cases.py" observe "$s"
  python3 "$k/check_cases.py" compare "$s"
  python3 "$k/across.py" collect "$s"
done
~~~

One more linked diagnostic isolates apparent negative increments
between endpoint probes on the two independently refined inputs.
Run after the high paths are complete.

~~~bash
python3 "$k/common_grid.py"
~~~

The order here describes dependencies. The measured run ran independent
parts concurrently. The 512 pilot, its two short windows and two
other controls were scheduled as soon as its ramp finished. The same
rule applied on 256. Direct observations were repeated after later
paths finished. The observer filled missing clocks only. The plus
prefix in the row audit requests any missing distant reaction bounds.
The four earlier independent controls are reused from the verified
20C.5 tables. They do not require old temporary files.

On the second late loading replay the independently reconstructed
midpoint fell one binary64 ulp above the original knot-based time
(8.47×10⁻²² s). Exact endpoint replication failed. The two-piece
control now reads the native midpoint for **both** incoming states.
The complete replay was repeated with the same array equality checks.
The original diagnostic log remains in scratch as `logs/hold`.

The stricter local budget replay received SIGTERM (exit 143) during
the block after knot 84. No Python traceback or failed physical receipt
was present. Repeating `python3 "$k/budget_replay.py" tight` restored
the eight completed blocks, then repeated the incomplete one. The logs
are `logs/tight` and `logs/retight`. Reported costs use complete blocks
only. Approximately 110 additional worker seconds elapsed between
the last completed block and this interruption.

An additional check compared timestamps read directly from the native
decimal record with the comparison reader. Parsing through extended
precision rounded some binary64 times twice. Four of the 13,741
primary times differed by one ulp. Read the time field directly as
binary64 and retain the original precision for phase and reaction.
The previous scratch comparison tables were saved under `clock_old`.
Reread all ramps, re-request observations and recompute all scores.
These operations are included in a cold run above. The exact repeat
on the original archive used the following commands.

~~~bash
python3 "$k/compare_ramps.py" r16 r32 r64 grade offset i128 i256 i512 prefix:r16:23 prefix:r32:23 grade:r16 grade:r32 offset:r16 offset:r32 grade:offset grade:r64 offset:r64 r16:r32:48 r16:r32 r32:r64 r16:r64 r64:i128 r32:i128 i128:i256 i128:i512 i256:i512 r64:i256 r64:i512
python3 "$k/force_history.py" r16:r32 r32:r64 r64:i128 i128:i256 i128:i512 i256:i512
python3 "$k/rate_budget.py"
python3 "$k/loading_rows.py"
for s in pending r8 i256 i512
do
  python3 "$k/across.py" observe "$s"
  python3 "$k/check_cases.py" observe "$s"
  python3 "$k/check_cases.py" tight "$s"
  python3 "$k/check_cases.py" compare "$s"
  python3 "$k/across.py" collect "$s"
done
~~~

Only 21 time fields differed in 68,309 loading comparisons, by
at most 8.48×10⁻²² s. Three additional pending probes were made.
Of 276 short comparison summaries only 12 external work gap fields
changed, by at most 1.39×10⁻¹¹ J/m. All 296 event rows, 148 path
summaries and 13 comparisons across placements or inputs were
unchanged. The existing four-ulp matching criterion was retained.
The `clock_conversions` table identifies every such read discrepancy
in the raw ramps, paths and probes.

## Completing the independent observations

For the final audit retain the scores before adding the other
candidate stage clocks. The original screening archive, including
all response tables and its first raw inventory, was kept separately
in the transient directory under `screen`. The two smaller before
tables are also in the Git evidence. In a fresh reproduction use the
following commands after the complete screen. Run the four `all`
commands separately, up to four at a time. Wait for all four to
finish before the second comparison. They only populate additional
diagnostic endpoints. They do not replay or change any accepted path.

~~~bash
python3 "$k/collect.py" controls activation
python3 "$k/judgments.py"
for key in scores decisions
do
  cp "$k/data/$key.csv.gz" "$k/data/screen_$key.csv.gz"
done
python3 "$k/check_cases.py" all r8_q
python3 "$k/check_cases.py" all r8_a
python3 "$k/check_cases.py" all pending_q i256_a i512_a
python3 "$k/check_cases.py" all pending_a i256_q i512_q
python3 "$k/check_cases.py" compare pending r8 i256 i512
python3 "$k/across.py" collect pending r8 i256 i512
~~~

A separate check showed a wider stop bracket at 0.41 on pending
permission even as the overlap width decreased. The following two
resolutions address that observation. Both use the same frozen rule
and have no effect on the reference bounds. The original screen
does not contain either case. The full comparison and physical audit
include them. The final two endpoint commands write separate caches.

~~~bash
python3 "$k/matrix.py" pending 128x,256x c4
python3 "$k/linked_span.py" pending narrower 8 128x_c4 256x_c4
for ref in a512 q512
do
  python3 "$k/observe_time.py" pending_"$ref" pending_128x_c4 pending_256x_c4 --tight
done
python3 "$k/observe_time.py" pending_a512 +pending_128x_c4 +pending_256x_c4
python3 "$k/observe_time.py" pending_q512 +pending_128x_c4 +pending_256x_c4
python3 "$k/check_cases.py" compare pending
python3 "$k/across.py" collect pending
~~~

## Scheduling and storage

The original budget starts at 23:49 Pacific. One worker per ramp
and two for the independent short references and retry controls,
then up to four concurrent single-threaded local jobs. No cluster
jobs. The first 128 loading pairs took 51.33, 43.25 and 52.06 s at
16, 32 and 64. The first 128 accepted pairs of the pending reference
took 117.02 s, including 36.00 s of stage checks. Free r8 original
and grouped controls reached 128 accepted with 140 and 157 attempts
in 113.94 and 115.20 s. On the high loading runs the first 151,
279 and 214 pairs through knot 24 took 59.68, 117.07 and 92.62 s.
Early loading has many zero-correction pairs. The revised forecast
of about 0.7 s per pair including I/O and checking is recorded with
the decision to continue on 128 and 256. The two final full ramps
actually averaged 0.708 and 0.726 s. Use measured time for each
comparison, without dividing by four. Process peak RSS can include
previous paths run by the same interpreter.

Initially 16,529,522,688 bytes were free on the transient filesystem.
The operational cap of 7.5 GiB is smaller than half of that. The
transient directory used 4.7 GiB before the clean export. Its
16,901-file inventory passed a complete byte count and SHA-256
check. The main repository remained untouched. Integration and local commits
use the nested existing worktree on branch `experiment/20c6-overnight`.

The full-clock audit used 8,391 new endpoint solves for the original
controllers, including 1773 aligned and 2385 shifted r8 requests.
The two final pending paths needed 844 additional probes per fine
placement at elapsed costs of 659 and 641 s respectively. Their
two continuous comparisons used 72 pairs each and about 35 s each.
The independent diagnostic solves are outside the cost of stepping
a candidate forward.

## Checkpoints, raw hashes and portable evidence

The actual transient root on this machine is
`/tmp/aspect-20c6-a03efb831`. It is on tmpfs. The local Git results
preserve the reduced evidence and independent FE counterexamples
across reboot. The raw inventory records paths relative to the
transient root, file lengths and SHA-256. A corrected fresh run
has different costs, archive bytes and diagnostic cache ordering.
Do not overwrite the recorded costs with the output of a cold replay.

| Relative location in the transient directory | Meaning and recovery |
|---|---|
| `fe/$s/kNNN.npz`, `logNNN.csv.gz`, `obsNNN.npz` | Accepted loading pair, completion receipt, both stages of the whole original interval. Rerun with the same name and schedule to resume the ramp. |
| `fe/$s/anchorNNN_PPPP.npz` | Accepted 32-piece boundary for local high-grid checks. |
| `fe/$s/start.npz`, `stateNNNN.npz`, `rollbackNN.npz` | Initial, committed and pre-retry pairs, including grants. The original command in a fresh path replays a short run. |
| `fe/$s/low.npz`, `high.npz`, `rejected.npz` | Formation search with unchanged 196-key permission test. |
| `fe/$s/rowsNNN.csv.gz`, `blockNNN.npz`, `parentsNNN.npz` | Stage receipts and compact key and phase history every 16 accepted pairs. The optional exact endpoint cache supports independent regular probes. A predictor alone cannot resume a formation search. |
| `at/$s`, `tight/$s`, `rows/$s` | Direct probes, tighter repeats, supplementary nonlocal reaction bins. |
| `budget_$test/blockNNNN.npz`, `signalsNNNN.npz`, `blockNNNN.csv.gz` | Each set covers 32 original pilot cells. Resume the same local budget by rerunning its command. |
| `failed/r8_a512` | Original unrepresentable stage and the intact accepted prefix. |

The following were copied into this result during packaging. For
a re-run use a separate export of the result directory.

~~~bash
cp "$t/fe/r16/k084.npz" "$k/data/replay/r16.npz"
cp "$t/fe/r32/k084.npz" "$k/data/replay/r32.npz"
cp "$t/fe/r8_old64a/state0103.npz" "$k/data/replay/free.npz"
cp "$t"/{stop.npz,span.csv,loading_pair.npz,loading_clock.csv} "$k/data/replay/"
python3 "$k/audit_archive.py"
python3 "$k/collect.py"
python3 "$k/judgments.py"
python3 "$k/review_table.py"
python3 "$k/timeline.py"
~~~

Check the existing transient archive using the recorded inventory.

~~~bash
python3 - "$k/data/scratch.csv.gz" "$t" <<'PY'
import csv, gzip, hashlib, pathlib, sys
with gzip.open(sys.argv[1],"rt") as manifest:
    for r in csv.DictReader(manifest):
        path = pathlib.Path(sys.argv[2])/r["path"]
        assert path.stat().st_size == int(r["bytes"]), path
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest() == r["sha256"], path
print("Raw manifest verified")
PY
~~~

## Portable review

For the compact replays use the initial environment block and an
empty temporary directory. The previous committed results alongside
this directory supply the FE operators and earlier states. The
following checks do not use the raw overnight cache. In an existing
tree the offline verifier only requires Python and the nearby entry
limits. Run it with assertions enabled. The initial environment block
includes the 20C.4 and 20C.5 checks. To repeat those in the same
export, repeat the commands from the two SHA-256 checks through
the four-pair replay after changing directory. This loop distinguishes
an expected scientific failure from an unrelated Python error.

~~~bash
review=$(mktemp -d /tmp/20c6-export.XXXXXXXX)
git archive HEAD "$r" | tar -x -C "$review"
cd "$review"
export t="$review/empty"
export old="$t" prior="$t" z="$t" MPLCONFIGDIR="$t/mpl"
mkdir -p "$t/logs"
python3 "$k/loading_pair.py"
python3 "$k/stop_replay.py"
python3 "$k/compact.py"
python3 "$k/timeline.py"
(
  cd "$k"
  sha256sum --quiet -c checksums.sha256
  python3 verify.py
  python3 verify.py --strict-growth
  python3 verify.py --strict-handoff
  python3 verify.py --strict-warning
  for command in events loading original coupled interval mixed tight economy
  do
    rc=0
    python3 verify.py --strict-"$command" > "$t/logs/gate-$command" 2>&1 || rc=$?
    test "$rc" = 1
    grep -Fx "Stage 20C.6 qualification failed under the $command test." "$t/logs/gate-$command"
  done
)
~~~

The figure is a deterministic Matplotlib rendering in the measured
environment. Use a separate export when recreating it. A different
font or library version can change the file hash. The raw inventory
excludes logs, Matplotlib's cache, the supplied review and unrelated
temporary folders. The following is the portable hash generation
command in an export containing only the result files.

~~~bash
(
  cd "$k"
  python3 timeline.py
  find . -type f ! -name checksums.sha256 ! -path "*/__pycache__/*" -printf "%P\n" |
    LC_ALL=C sort | xargs sha256sum > checksums.sha256
  sha256sum --quiet -c checksums.sha256
)
~~~
