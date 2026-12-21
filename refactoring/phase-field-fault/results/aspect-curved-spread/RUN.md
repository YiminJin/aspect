# Reproduce the curved spread experiment

Use a local integration checkout based on
`533e6b5a386848c0ecf3df90d63e50d987da255b` with this directory added.
The source, earlier experiment directories and installed benchmark
inputs are unchanged. Use x86-64 little-endian Linux with extended
precision stored in 16 bytes, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1,
Matplotlib 3.11.2, GCC 12.4.0, deal.II 9.6.2 and Open MPI 5.0.6.
Keep assertions enabled. Use a new scratch directory for every fresh
run. The full-run commands below show dependencies in serial order. Independent
processes shared at most four workers, each with one computational
thread. All private ASPECT invocations are single-rank. After
the memory check we used at most two workers. The portable check
runs serially. Its scratch occupied about 6 MiB on this machine.

Allow space for the 521 MiB evidence directory and Git storage.
The full run retained about 4.4 GiB of RAM-backed temporary
files and 1.04 GiB in a separate local cache after lossless
compression. A fresh run needs more space for uncompressed
fields, any new build and the optional second export. Check
both scratch and disk space first. A temporary filesystem
backed by RAM can consume swap even when process memory looks
modest.

## Read-only verification

From the integration root, run just this block to validate the
retained evidence without rebuilding ASPECT or replaying costly
physical histories. The checker creates a fresh local temporary
directory, checks both earlier archives and their expected strict
exits, reintegrates both time stages, reassembles the saved entry
witnesses, scores the raw histories and compares the tables and
figure. Its final success includes the expected negative temporal
and startup results.

~~~bash
s=refactoring/phase-field-fault/results/aspect-curved-spread
bash "$s/check.sh"
~~~

## Full calculation

~~~bash
set -euo pipefail
export d=refactoring/phase-field-fault
export r=$d/results
export s=$r/aspect-curved-spread w=$r/aspect-curved-replay a=$r/aspect-curved-loading
export b=$r/aspect-curved-entry
export t=$(mktemp -d /tmp/aspect-20c9.XXXXXXXX)
export z=$t old=$t prior=$t prev=$t MPLCONFIGDIR=$t/mpl
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_PROC_BIND=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 ASPECT_SOURCE_DIR=$PWD
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
unset PYTHONOPTIMIZE
mkdir -p "$t"/{mpl,logs,seed,fe}
git diff --exit-code 533e6b5a3 -- source include benchmarks "$w" "$a" "$b"
(cd "$s" && sha256sum --quiet -c checksums.sha256)
bash "$s/baseline.sh"
~~~

## Clock controls and full incoming states

Use the 20C.8 instructions to prepare a separate private Release
build in `$eight` if one is unavailable. In the original experiment
`eight=/tmp/aspect-20c8-22a1241fa` was already present. The overlay
reads the 20C.8 build commands, checks the associated private translation
unit against the earlier source and compiles only the private replay.
The native files in `data/start` are each solver's own serialized
material history. Preserve the exact plugin, ABI and serialization
versions. The earlier FE handoff is already in the replay archive.
The shifted handoff and both end states are also included.

~~~bash
export eight=/tmp/aspect-20c8-22a1241fa
z="$eight" python3 "$s/build_spread.py"
cp "$eight"/seed/{libfinite_seed.release.so,seed.prm} "$t/seed/"
python3 "$s/native.py" cold 32 64
for n in 32 64; do
  mkdir -p "$t/regen$n/fe"
  t="$t/regen$n" python3 -u "$w/cases.py" activation "$n"
done
python3 "$s/fixed.py" proposals
for label in python32 python64 history64; do python3 -u "$s/fixed.py" "$label"; done
python3 -u "$s/native.py" across 32
python3 -u "$s/native.py" across 64
~~~

The old exact proposal assertion is unchanged. Its failure remains a
failure. The proposals command records every generated stage time
and signed difference, independent of the fixed-clock runs. If a
different numerical stack changes the clocks, use the completed raw
proposal tables for that comparison. Run the fixed replay directly
in a separate invocation, without passing those proposals as data.
The reference fields, birth permissions, old reactions, work and
comparison to cold native states were exported by
`incoming.py`. That one-time collector writes the input tables in
this directory. Use a disposable copy if regenerating the archive.

## Continue or resume

The FE command takes inclusive block numbers. Block i ends at
(5750 + 50i) ns. The start and end archives preserve both stage
fields and reactions, sparse point variation and a possible pending
grant. The ledger file contains the work totals and cumulative
section work. The history file contains the ordered station
identities, every stage and five packed bit masks over all phase
rows. See [the methods](METHODS.md) for units. A completed block
can be followed by calling the same command with its successor
as the first argument. A failed block stays in its original folder.
Restart from its incoming accepted pair in a separate destination.
Never reconstruct history from the reduced tables.

~~~bash
for label in coarse fine shifted; do
  python3 -u "$s/advance.py" "$label" 1 1
done
python3 -u "$s/reach20.py" coarse,fine,shifted 1 1
for label in python32 python64 history64; do python3 -u "$s/fixed.py" "$label" --cross; done
for label in coarse fine; do
  python3 -u "$s/native.py" "$label" 1 1
  python3 -u "$s/native_audit.py" "$label" 1 1
done
python3 -u "$s/restart.py"
python3 -u "$s/reach20.py" @coarse,@fine 1 1
python3 "$s/compact.py" cold32 cold64 across32 across64 coarse01 fine01
for label in coarse fine shifted; do
  python3 -u "$s/advance.py" "$label" 2 5
  python3 -u "$s/advance.py" "$label" 6 10
  python3 -u "$s/advance.py" "$label" 11 13
  python3 -u "$s/reach20.py" "$label" 2 13
  python3 -u "$s/formation20.py" "$label/13"
done
python3 -u "$s/challenge.py" fine double 3 3 doubleAccel
python3 -u "$s/reach20.py" doubleAccel 3 3 fine
python3 -u "$s/challenge.py" fine double 12 13 doubleReach
python3 -u "$s/reach20.py" doubleReach 12 13 fine
python3 -u "$s/formation20.py" doubleReach/13
python3 -u "$s/comparison.py" coarse fine 1 13
python3 -u "$s/comparison.py" fine shifted 1 13
bash "$s/match.sh" coarse 2 3
bash "$s/match.sh" coarse 4 13
python3 -u "$s/formation20.py" @coarse13
python3 -u "$s/free_entry.py" coarse 13
~~~

The split tests need two post-boundary observations. The continuous
native tests begin at the earlier unconsumed permission, cross 5.75
and include two subsequent accepted pairs. The FE cross tests repeat
the full fixed run and use the in-memory state and the same solver to
step through that boundary. For native work, `match.sh` invokes
the actual private executable and checks every step. It compresses
the already checked native dumps using a byte-for-byte round trip.
Use `python3 "$s/compact.py" --expand coarse02` before re-auditing
a compressed interval. Native accepted material histories and the
last pair remain available for the next run.

## Separate history and placement

~~~bash
bash "$s/match.sh" fine 2 13
python3 -u "$s/formation20.py" @fine13
python3 -u "$s/free_entry.py" fine 13
for label in coarse fine; do
  python3 -u "$s/reach20.py" "@free-$label" 13 13 "@$label"
done
python3 -u "$s/challenge.py" fine equal 1 13 equalFine
python3 -u "$s/reach20.py" equalFine 1 13 fine
python3 -u "$s/formation20.py" equalFine/13
~~~

For the interrupted equalFine job the last command of the solve was
replaced by the following after moving the incomplete block to
a separate scratch directory. The new run retained the same origin
for the travel increments. It took its parent from the end of the
successful previous block on this path.

~~~bash
python3 -u "$s/challenge.py" fine equal 13 13 equalFine --resume
~~~

## Follow the next stations

~~~bash
for label in coarse fine shifted; do
  python3 -u "$s/advance.py" "$label" 14 18
  python3 -u "$s/advance.py" "$label" 19 23
  python3 -u "$s/reach20.py" "$label" 14 23
done
python3 -u "$s/challenge.py" fine double 22 22 doubleHold
python3 -u "$s/reach20.py" doubleHold 22 22 fine
python3 -u "$s/balance20.py" release coarse,fine,shifted,doubleHold 22 6.815e-6 6.823e-6 2746 2755 5020 5029
python3 -u "$s/comparison.py" fine doubleHold 22 22
python3 -u "$s/challenge.py" fine equal 17 17 equalArrest
python3 -u "$s/challenge.py" fine double 17 17 doubleArrest
python3 -u "$s/reach20.py" equalArrest,doubleArrest 17 17 fine
python3 -u "$s/balance20.py" arrest coarse,fine,shifted,equalArrest,doubleArrest 17 6.589e-6 6.596e-6 2746 2755 5020 5029
python3 -u "$s/comparison.py" equalArrest fine 17 17
python3 -u "$s/comparison.py" fine doubleArrest 17 17
~~~

The offset test starts from the fine incoming state at 6.55 µs.
It has half steps at the ends of its block and 63 equal intervals
between them. The aggregate comparison uses exact common clocks.
The individual observations around arrest are in the cell sums.

~~~bash
python3 -u "$s/challenge.py" fine offset 17 17 offsetArrest
python3 -u "$s/reach20.py" offsetArrest 17 17 fine
python3 -u "$s/balance20.py" offset fine,offsetArrest 17 6.589e-6 6.596e-6 2746 2755 5020 5029
python3 -u "$s/comparison.py" fine offsetArrest 17 17
for label in coarse fine shifted; do
  python3 -u "$s/advance.py" "$label" 24 28
  python3 -u "$s/advance.py" "$label" 29 33
  python3 -u "$s/reach20.py" "$label" 24 33
  python3 -u "$s/formation20.py" "$label/33"
done
~~~

The native time comparison reads the original C++ dumps at shared
times, including dumps that were compressed after the matched audit.
The separate search omits the preselected low but keeps the same
requested block limits. Its overlap check runs after the physical
audit and compares the serialized prefix up to the first unequal
clock. All independent clock differences stay in clocks.csv.
The separate localization check below reruns the FE search
from its own parent, then prescribes the native times if unequal.
In that case both fields at the unequal pair and every following
stage are compared at the requested native times.

~~~bash
for label in coarse fine; do
  python3 -u "$s/free_entry.py" "$label" 13 --overlap
  python3 -u "$s/comparison.py" "@free-$label" "@$label" 13 13
done
python3 -u "$s/comparison.py" @coarse @fine 1 3
python3 -u "$s/comparison.py" @coarse @fine 4 13
bash "$s/match.sh" coarse 14 23
python3 -u "$s/challenge.py" fine double 33 33 doubleTenth
python3 -u "$s/reach20.py" doubleTenth 33 33 fine
python3 -u "$s/formation20.py" doubleTenth/33
python3 -u "$s/comparison.py" fine doubleTenth 33 33
~~~

For the interrupted postprocessing at block 18 the completed
ASPECT process, accepted dumps and ledgers were retained. The
recovery finished the missing commands inside match.sh and then
resumed with block 19.

~~~bash
# Recovery only, before compressing the raw pairs
python3 -u "$s/native_audit.py" coarse 18 18
python3 -u "$s/reach20.py" @coarse 18 18
python3 -u "$s/compact.py" coarse18
bash "$s/match.sh" coarse 19 21
~~~

## Continue to the end of the prescribed ramp

Use the following grouping for the last 600 ns. Each block closes
and checks the ledger before its successor. Repeat the veto and the
cold trial at every new event in that group. For a single path the
commands can also stop and resume after any completed block.

~~~bash
for label in coarse fine shifted; do
  for interval in "34 38" "39 43" "44 45"; do
    read -r lo hi <<< "$interval"
    python3 -u "$s/advance.py" "$label" "$lo" "$hi"
    python3 -u "$s/reach20.py" "$label" "$lo" "$hi"
    for ((i=lo; i<=hi; ++i)); do
      if test -f "$t/$label/$i/events.csv"; then
        python3 -u "$s/formation20.py" "$label/$i"
      fi
    done
  done
done
python3 -u "$s/comparison.py" coarse equalFine 1 13
python3 -u "$s/comparison.py" equalFine fine 1 13
python3 -u "$s/comparison.py" fine doubleAccel 3 3
python3 -u "$s/comparison.py" fine doubleReach 12 13
python3 -u "$s/comparison.py" coarse fine 14 45
python3 -u "$s/comparison.py" fine shifted 14 45
~~~

When counting phase motion, retain the two extra short arrests
that appear on the finer clock. The following sums use only the
recorded states from the three completed FE histories. Run these
before collecting the data.

~~~bash
python3 -u "$s/balance20.py" pause37 coarse,fine,shifted 37 7.583e-6 7.5875e-6 3687 4088
python3 -u "$s/balance20.py" pause41 coarse,fine,shifted 41 7.7605e-6 7.764e-6 3767 4008
~~~

The comparison commands are independent by block. Repeating the
uninterrupted ranges above avoids dependence on the order in which
jobs finished. The original coarse versus fine and fine versus
shifted comparisons through block 13 also need to be present.

### Disk-limited replay

The following optional commands pack closed scratch diagnostics.
Use them on completed blocks after reassembly, native matching and
event checks. Leave the physical ledger and the restart pair in
place. The temporal comparison and export scripts can read the
packed FE pairs directly. Native packing requires that all
comparisons and event exports have finished on the affected pairs.
These examples show the round trip for each format.

~~~bash
python3 -u "$s/pack_pairs.py" compact coarse/14 fine/14
python3 -u "$s/pack_pairs.py" expand coarse/14 fine/14
python3 -u "$s/compact.py" --pack-closed coarse14
python3 -u "$s/compact.py" --expand coarse14
~~~

The FE script transposes the ordered arrays by byte and checks
the SHA-256 and bytes of every reconstructed npz before replacing
the temporary per-step copies. The optional native compression
uses Python 3.14's standard zstd module on 16-byte planes, keeping
the long-double padding bytes too. It verifies the entire original
binary and gzip stream. Expand before doing more pair comparisons.
This option is unnecessary for reading the portable results.
Keep controls and their immutable parents in separate directories.
Here a private local temporary cache also held closed secondary
FE pairs. A manifest of 2,175 files was checked before and after
the move. No earlier experiment supplied scratch space.

### Check the rapid advance over the last 50 ns

Use the nominal 64 accepted pair at 7.95 µs, with its own complete
clock history and work. Split every requested step into two new
TR-BDF2 pairs. This tests the end of the fast advance of the
fourth cohort separately from errors already present at 7.95.

~~~bash
python3 -u "$s/challenge.py" fine double 45 45 doubleEnd
python3 -u "$s/reach20.py" doubleEnd 45 45 fine
python3 -u "$s/comparison.py" fine doubleEnd 45 45
~~~

The split agrees on reach but still fails the rate test. To
distinguish inherited error from the different clock placements
use the same 7.95 state on the equal schedule too.

~~~bash
python3 -u "$s/challenge.py" fine equal 45 45 equalEnd
python3 -u "$s/reach20.py" equalEnd 45 45 fine
python3 -u "$s/comparison.py" coarse equalEnd 45 45
python3 -u "$s/comparison.py" equalEnd fine 45 45
~~~

### Native continuation

The two schedules continue with only their own material checkpoints
and work. The following extra commands complete the coarse replay
through the first 0.1 crossing. The native search without an
inserted low is identified by a new name because the earlier free
run was an independent control, ending at 6.40 µs.

~~~bash
bash "$s/match.sh" coarse 24 28
bash "$s/match.sh" coarse 29 33
python3 -u "$s/formation20.py" @coarse33
python3 -u "$s/free_entry.py" coarse 33 --tag third
python3 -u "$s/free_entry.py" coarse 33 --tag third --overlap
python3 -u "$s/reach20.py" @free-third 33 33 @coarse
python3 -u "$s/comparison.py" @free-third @coarse 33 33
~~~

### Collect and recheck the histories

The portable archive already contains the initial pairs, immutable
inputs and recorded historical controls. To collect a fresh copy
under scratch, use these commands after the preceding runs. The
manifest and the prescribed input records in the repository apply
to the recorded run. A newly timed run has its own costs and its
compressed files need not have identical byte hashes. To replace
the incoming tables too, use a disposable experiment checkout and
run `python3 "$s/incoming.py"` after the prescribed FE inputs and
cold native pairs have been regenerated there.

~~~bash
export export20="$t/portable"
mkdir "$export20"
cp -a "$s/data"/{campaign.csv,start,inputs} "$export20/"
args=()
while IFS=, read -r label source first last placement; do
  if test "$label" != label; then
    args+=("$label:$first:$last")
  fi
done < "$export20/campaign.csv"
python3 -u "$s/evidence.py" "${args[@]}" controls
python3 -u "$s/verify20.py" "$export20" | tee "$export20/recheck.txt"
python3 -u "$s/localization.py" "$export20" "$export20/search"
python3 -u "$s/score20.py" "$export20" "$export20/summary"
python3 "$s/figure.py" "$export20" "$t/reach.png"
~~~

The fresh localization pass reconstructs the complete refused
proposal, low and high with the FE solver, then compares proposal
times in order with the native trace. For any unequal accepted
clocks it tests the fixed native times from the two distinct
accepted parents. The ordinary data check also verifies permissions,
stored fields, physical tolerances, work ledgers and the original
archive and split controls. Run it against the selected data
directory with the same environment as the calculation.

In this run the postprocessor for the first comparison using
the alternate incoming history was stopped at the user's memory
check. Its first three files were complete. The remaining command
was `python3 -u "$s/comparison.py" coarse equalFine 4 13`.
A later exit 143 after the tenth equalFine/fine block left all
earlier outputs intact. The next invocation was
`python3 -u "$s/comparison.py" equalFine fine 11 13` before the
acceleration and reach controls. To check that reading packed
FE fields preserved the result, the
following calculation used byte-reconstructed frames on one
uniform/nested and one nested/shifted block. These two comparisons
also exercise reading a packed control from a different directory.

~~~bash
PYTHONPATH="$s" python3 - <<'PY'
from comparison import ActivationPlane, compare_paths, folder, root, read
o = ActivationPlane()
for left, right, i in (("coarse","fine",2), ("fine","shifted",5)):
    path = root/"roundtrip"/f"{left}_{right}_{i:02}.csv.gz"
    compare_paths(o,folder(left,i),folder(right,i),path)
    assert read(path)==read(root/"comparisons"/path.name)
PY
~~~
