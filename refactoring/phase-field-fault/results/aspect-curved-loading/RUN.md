# Reproducing Stage 20C.7

Run from the root of the integration checkout on experiment/20c7-loading.
The experiment reuses the independent Python FE solvers and the local
sparse direct solver. No ASPECT executable or MPI ranks. Each command
is single-threaded. Use a fresh working directory on tmpfs and no more
than four simultaneous numerical workers, respecting the dependencies
below. Assertions must be enabled. The assignment and optional review
archive had SHA-256 digests
`8995ede1b99d5163f84b2e4a074052e613377e92f0f03680333b4c794df50360` and
`a8005e2dc38611ab4eb48f0a024b80830ab4999233103855ac93df9173b0555d`.
Use a disposable export for regeneration, which rewrites evidence
tables and timings. Verification alone leaves the archive unchanged.

~~~bash
set -euo pipefail
export d=refactoring/phase-field-fault r=refactoring/phase-field-fault/results
export k=$r/aspect-curved-overnight a=$r/aspect-curved-loading
export t=$(mktemp -d /tmp/20c7.XXXXXXXX)
mkdir "$t"/{fe,logs,audit}
export old=$t z=$t prior=$t prev=$t MPLCONFIGDIR=$t/mpl
export LC_ALL=C.UTF-8 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp
git diff --exit-code c6fee518c -- "$k"
(cd "$k" && sha256sum --quiet -c checksums.sha256 && python3 verify.py)
python3 "$k/loading_pair.py"
python3 "$k/compact.py"
python3 "$k/stop_replay.py"
~~~

## Controls

The first new command replays the isolated failure with adaptive
refinement. The delayed test injects a late notification into the test
harness only. It compares every state array and reaction in the rebuilt
pair against an independent restart. The unadorned command computes all
four tails, the two-interval retries and the groups from archived data.

~~~bash
python3 "$a/controls.py" adaptive
python3 "$a/controls.py" delayed
python3 "$a/controls.py"
python3 "$a/controls.py" fine 0
python3 "$a/controls.py" fine .31
python3 "$a/loading_evidence.py" controls
~~~

For the optional external check unpack the supplied archive at
`$t/review`. Run the following before collecting controls to include
the floating-point comparison. The experiment also works without it.

~~~bash
(
  cd "$k"
  python3 "$t/review/loading_episodes.py"
  for n in 1 2 8 32; do python3 "$t/review/tail_check.py" "$n"; done
  python3 "$t/review/tail_check.py" report
  python3 "$t/review/retry_next.py"
  cmp "$t/episodes.csv" "$t/review/episodes.csv"
  cmp "$t/window.csv" "$t/review/window.csv"
)
~~~

## Upstream histories, instrumentation checks and window

Both prefix commands start at zero. Later commands take source names
for the accepted state immediately before the first requested interval.
A saved original knot, identified by a completed cost record, is a
restart boundary. For a continuation use the same output and source
name and the next knot. Solver counters are cumulative within a single
invocation. Each trial index is local to one knot.

~~~bash
(
  cd "$k"
  python3 -c 'from fe_stream import *; load_ramp(ActivationPlane(),"iStart",np.rint(np.diff(knots[:82])/3.90625e-9))'
  python3 -c 'from fe_stream import *; load_ramp(ActivationPlane(),"iOffset",np.rint(np.diff(knots[:82])/1.953125e-9),.31)'
)
python3 "$a/loading_evidence.py" prefix
python3 "$a/adaptive_ramp.py" quiet screen zero 1 1
python3 "$a/adaptive_ramp.py" noise screen iStart 30 31
python3 "$a/adaptive_ramp.py" quietFine fine zero 1 1
python3 "$a/adaptive_ramp.py" quietShift shift zero 1 1
for ref in quietFine quietShift; do python3 "$a/matched_loading.py" probes "$ref" 1 1 quiet; done
python3 "$a/matched_loading.py" scores quiet 1 1 quietFine quietShift quiet
python3 "$a/local_defects.py" quiet 1 1
python3 "$a/adaptive_ramp.py" iAll all iStart 82 86
python3 "$a/adaptive_ramp.py" iScreen screen iStart 82 86
python3 "$a/adaptive_ramp.py" iFine fine iStart 82 86
python3 "$a/adaptive_ramp.py" iPlain plain iStart 82 100
python3 "$a/adaptive_ramp.py" iShift shift iOffset 82 100
~~~

## Resolution and consequence tests

In the first comparison, iAll cleared the traction test and gave the
smallest maximum discrepancy at common endpoints. The mixed target
failed against iFine. The following calculations continue this
**conditional** comparison without repeating an adaptive path from
zero. iDeep is the added short resolution control. Schedules are
independent. The commands below are in dependency order. The two
iFine observation batches can also run as a single 82–86 command.

~~~bash
python3 "$a/replay.py" --prepare
python3 "$a/adaptive_ramp.py" iDeep deep iStart 82 86
python3 "$a/adaptive_ramp.py" iAll all iAll 87 100
python3 "$a/adaptive_ramp.py" iFine fine iFine 87 100
for ref in iFine iShift iDeep; do
  python3 "$a/matched_loading.py" probes "$ref" 82 86 iAll iScreen iPlain
done
for ref in iFine iShift; do
  python3 "$a/matched_loading.py" probes "$ref" 87 100 iAll iPlain
done
for name in iAll iScreen; do
  python3 "$a/local_defects.py" "$name" 82 86
done
python3 "$a/alias_check.py" --prepare
for n in 256 512 1024; do python3 "$a/alias_check.py" --extra "$n"; done
python3 "$a/matched_loading.py" scores window 82 86 iFine iShift iAll iScreen iPlain
python3 "$a/matched_loading.py" scores resolved 82 86 iDeep iShift iAll iScreen iPlain
python3 "$a/matched_loading.py" scores continued 87 100 iFine iShift iAll iPlain
python3 "$a/inheritance.py" --prepare 32
python3 "$a/inheritance.py" 64
python3 "$a/loading_evidence.py" quiet quietFine quietShift noise iAll iScreen iPlain iFine iShift iDeep
python3 "$a/window_evidence.py"
~~~

The inheritance test selects the largest resolved iAll versus iDeep
discrepancy for diagnosis only. It restarts both calculations at the
last exact common endpoint before that discrepancy. The other compact
tests need one parent each.

The second one-parent replay is chosen from the largest same-parent four versus
shifted-sixteen spread among the already accepted checks. It proceeds
to 128, then 256 pieces. For 512 and 1024 the spacing still refers to
the one original 244.14 ps interval. Stop at the first internal stage
and solve exactly to it. No permission or output path consumes these
results. The zero-shift and 0.31-shift comparisons use separate
histories from one parent. The counterexamples can also be run directly
without the original scratch directory or any selection step.

~~~bash
python3 "$a/replay.py" --short
python3 "$a/alias_check.py" --short
python3 "$a/inheritance.py" 32
~~~

## Activation

The 20C.6 matrix runs the old pilot for the independent references,
then the fixed bounded four-piece candidate. Both use the original
search. Keep the pilot out of the new method verdicts. The two 512
runs must complete before the linked checks. The linked refinement
factor of eight uses the original 20C.6 diagnostic tolerance factor
of 0.01. Acceptance checks retain the original scales. Probe storage
is incremental. Keep the calls writing a given reference directory
sequential.

~~~bash
python3 "$k/matrix.py" iPlain 64a c4
for name in iAll iShift; do
  python3 "$k/matrix.py" "$name" 64a old
  python3 "$k/matrix.py" "$name" 64a,32a c4
  python3 "$k/time_paths.py" "${name}_a512" "${name}_q512"
  for place in a q; do
    python3 "$a/activation_check.py" observe "$name" "$place"
    python3 "$a/activation_check.py" 8 "$name" "$place"
    python3 "$a/activation_check.py" resolve "$name" "$place"
  done
done
python3 "$a/activation_check.py" between iPlain iAll
python3 "$a/activation_check.py" between iAll iShift
python3 "$a/activation_evidence.py" iAll iShift
python3 "$a/figure.py"
~~~

The resolve command repeats the shifted and aligned references on
the union of their own stop clocks, at factors 8 and 16. These
additional runs test apparent misses between references separately
from candidate qualification.
The campaign uses Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1 and
Matplotlib 3.11.2. Different library builds or pivot ties can change
the last digits and select the other member of a symmetric pair.
Raw FE states depend on the platform's extended precision layout.
The stored comparison tables and plotting script are portable.

## Verification without FE solves

From the integration root run the following on the archived checkout.
The verifier uses NumPy and the neighboring reference modules. No
solver directories are required. The checksum command covers the
complete result directory, including the local counterexamples
and their native FE parents. To generate the manifest on a new export,
use the commented command after regenerating the tables and figure.

~~~bash
(
  cd "$a"
  # find . -type f ! -name checksums.sha256 ! -path "*/__pycache__/*" -printf "%P\n" | LC_ALL=C sort | xargs sha256sum > checksums.sha256
  sha256sum --quiet -c checksums.sha256
  python3 verify.py
)
~~~

The ordinary verifier requires the observed successes and failures.
The separate qualification flags apply to the complete window and
nominal 64 activation comparisons. Expected exit status is one for
loading and both published tests. The matched-interval flags exit
successfully.

~~~bash
(
  cd "$a"
  for gate in loading original coupled; do
    rc=0
    python3 verify.py --strict-"$gate" > "$t/logs/gate-$gate" 2>&1 || rc=$?
    test "$rc" = 1
    grep -Fx "Stage 20C.7 qualification failed under the $gate test." "$t/logs/gate-$gate"
  done
  python3 verify.py --strict-interval
  python3 verify.py --strict-relaxed_scale
)
~~~

## Evidence index

* `data/groups`, `tail`, `retry`, `control_*` and `review` cover the
  archive and supplied checks. Table names here omit `.csv.gz`.
* `data/trials` uses one-based trial indices per run and original knot,
  with zero for its initial parent. `left` and `right` identify the two
  solves used for each estimator. `data/paired.npz` retains the two
  endpoint vectors in the order full, halves, with fields traction and
  rate, keys 1154–1217. `data/stages` includes rejected work. `screening`
  compares the actual trial with the finally retained answer.
* `window_matched` uses iFine and iShift. `resolved_matched` uses iDeep
  and iShift. `continued_matched` covers the continuation. In each
  table stage 0 is g and 1 is e. The last block compares references on
  the union of candidate clocks. `local` has the same-parent replay
  and signed decomposition. `alias_*` and `history_*` carry the two
  targeted refinement sequences. The latter uses the two earlier
  FE states and the saved rate vectors at the worst clock.
* `paths` and `formation` include pilot and validation paths. `events`,
  `widths`, `tips`, `holds`, `linked` and `verdict` distinguish the
  tests on the nominal methods. `across_*` and `suffix` compare inputs.
  `reference_links` compares the fine paths on their own stop spans.
  Empty net growth denotes a missing initial observation.
* Cost tables retain cumulative counters per invocation. The verifier
  reconciles these counts with the checked stages and the extra
  search and rollback work. `physical` is the activation audit.
  Loading, controls and probes have separate audit tables.
