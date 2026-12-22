# Reproducing the 20C.11 hold experiment

Use the isolated experiment checkout at the recorded commit. Keep the
20C.10 tree and outputs read-only. All simulation data below use SI.
The two lab jobs can proceed independently. Never exceed two jobs in
total, including numerical postprocessing. Use one thread per process
and one MPI rank per private ASPECT invocation. No compiler or release
change is required to reproduce the FE tests.

## Environment

From the repository root set `t` to a **fresh absolute disk path**.
For a sparse checkout set `src` to the full dab77b871 checkout. The
two trees must agree on the older inputs. The scratch library is a
copy of the same small Python overlays prepared by 20C.10. The
20C.10 data symlinks in that library are read-only inputs. The run
uses Python 3.14 with NumPy, SciPy and Matplotlib, and the same
deal.II UMFPACK library as 20C.10. Use Bash and do not optimize away
assertions. Leave ample disk room for temporary pair files.

```bash
export t=$PWD/build-20c11-fresh
export v=refactoring/phase-field-fault/results/aspect-curved-recovery
source "$v/env.sh"
bash "$v/preflight.sh"
```

When replaying with this sparse checkout the source can be set first.

```bash
export src=/home/ein/repository/aspect-pf-rsf/build-20c10-integration-5feebe184
```

## Recovery and identical-time tests

Use a separate destination per replay. The first two pilot requests
intentionally reach the Newton limit. The recorded original regular
window reached that failure and then a recorder indexing exception
before a retry could begin. The corrected program can replay the
same failed proposal without reproducing the recorder exception.

```bash
python3 -u "$v/origin.py"
python3 -u "$v/previous_guess.py"
if python3 -u "$v/trials.py" window even2 guard/even2 --mode original; then
  echo 'Expected the regular cycle at 40.25 microseconds' >&2
  exit 1
fi
grep -F "ArithmeticError: ('Newton'" "$t/guard/even2/failure.txt"
python3 -u "$v/retry.py" guard/even2 guarded/even2 --n 3
python3 -u "$v/trials.py" window shift1 guarded/shift1 --mode guard
for name in even0 even1 shift0; do
  python3 -u "$v/trials.py" window "$name" "guarded/$name" --mode guard
done
python3 -u "$v/assess.py"
for name in even2 shift1; do
  python3 -u "$v/trials.py" request "$name" "incoming/$name" --mode incoming
  index=1
  if [ "$name" = shift1 ]; then index=6; fi
  python3 -u "$v/assess.py" "guarded/$name" "incoming/$name" --step "$index"
done
for name in early mesh nested; do
  python3 -u "$v/trials.py" request "$name" "retry/$name" --mode guard
done
python3 -u "$v/prefix.py"
python3 -u "$v/window_checks.py"
```

Before retrying, inspect `cost.csv` and `failure.txt`. Only the
endpoint, pending section keys, solved rows and ledger of the last
accepted pair are restart material. The two cycling iterates, any
rejected proposal and all unaccepted states are evidence only.

## Data layout

Each FE block stores the incoming and terminal pairs in `start.npz`
and `end.npz`. Prefix m denotes the internal stage, e the endpoint.
`pending` is the ordered permission. `ledger.npz` contains totals in
J/m and station losses in J/m². A restart requires the original
geometry, endpoint pair and ledger together. The 5.75 and 8 µs
origins used for the two definitions of travel are defined by
`Origins` in the 20C.10 measures reader. Keep those archives with
the block. There is no projection of a mechanical state between grids.

`bundle.py --reduce 3` for the nominal grid or `--reduce 4` for the
finer grid takes a list of closed FE blocks. This packs intermediate
steps after the run. For example, to reduce the first five blocks of
the finer continuation run

```bash
python3 -u "$v/bundle.py" --reduce 4 mesh48/{17..21}
```

The original reader handles `history.npz` and `phase.npz`. The local
`fields.pairs` iterator also restores both mixed fields and signed
phase residuals, and reconstructs the diagnostic point variation.
Before removing any generated temporary pair, packing must reproduce
all fields, including point variation, exactly. The full start and
end remain readable by `hold_fe.checkpoint`. The clock, material keys
and sign masks are retained even when a formal comparison fails.
Reports distinguish independent stage reassembly from time partition
and mesh comparisons.

## Cold control and continuation

The cold solve and the rejection run in different Python processes.
The second run discards a complete half-duration proposal after
testing its fields. It then submits the first run's unchanged target.

```bash
for name in even0 early mesh nested; do
  python3 -u "$v/controls.py" cold "$name"
  python3 -u "$v/controls.py" veto "$name"
done
python3 -u "$v/bundle.py" --reduce 3 origin/21 pilot/early guard/even2 \
  guarded/{even0,even1,even2,shift0,shift1} incoming/{even2,shift1} retry/early
python3 -u "$v/bundle.py" --reduce 4 retry/{mesh,nested}
python3 -u "$v/divergence.py"
python3 -u "$v/recheck.py" guarded/even2 guarded/shift1 incoming/even2 incoming/shift1 retry/early
python3 -u "$v/recheck.py" --n 4 retry/mesh retry/nested
for name in even2 shift1 even0 even1 shift0; do
  python3 -u "$v/trials.py" suffix "$name" "suffix/$name" --mode guard --source "guarded/$name"
  python3 -u "$v/bundle.py" --reduce 3 "suffix/$name"
done
```

Pack the control histories too. Two additional tests reject the
**recovered** proposal itself and submit the same target again in
the same process. Compare with a separate process that restored
the same incoming pair.

```bash
python3 -u "$v/bundle.py" --reduce 3 {cold,veto}/{even0,early}
python3 -u "$v/bundle.py" --reduce 4 {cold,veto}/{mesh,nested}
python3 -u "$v/seed_checks.py"
python3 -u "$v/local_return.py"
for name in even2 nested; do
  python3 -u "$v/controls.py" repeat "$name"
done
python3 -u "$v/bundle.py" --reduce 3 repeat/even2
python3 -u "$v/bundle.py" --reduce 4 repeat/nested
```

## Two independent 48 × 32 histories

Start with the two original 13 µs checkpoints, separately.
The mesh label selects the origin as well as the schedule.
The initial quiet segment ends at 15 µs and the first leg
at 31 µs. The 20C.10 input list ends at 44 µs. A logical stop
for diagnosis is the most recent complete block. On the first
clock the run was launched in the following parts.

```bash
python3 -u "$v/mesh.py" mesh48 17 17
python3 -u "$v/mesh.py" mesh48 18 25
python3 -u "$v/bundle.py" --reduce 4 mesh48/{17..25}
python3 -u "$v/measure_paths.py" mesh48 --through 25 --output "$t/at31"
python3 -u "$v/mesh.py" mesh48 26 32
python3 -u "$v/bundle.py" --reduce 4 mesh48/{26..32}
python3 -u "$v/mesh.py" time48 17 32 --pack
```

The initial campaign packed 17–21 and 22–25 in two groups.
Packing these together after 25 produces the same numerical
archive. The `--pack` option checks each completed block before
starting the next. Reproduction can run the two mesh schedules
in separate processes if all other jobs are stopped. Do not
transfer a field between meshes or reset the work at a restart.

## Private single-rank ASPECT

Use the unchanged private 20C.10 executable and seed plugin on
the same machine. A rebuild uses the private build instructions
in the preceding hold experiment. Run the ASPECT executable
directly, in singleton MPI mode on one thread, with local MPI
communication enabled. The executable and plugin are accessed
read-only. All case files are created in new directories. Set
`ten` to the previous disk scratch containing the private program
and retained FE mixed fields. The second argument to the script
is the last requested block, inclusive. The original command
at df51aa89a requested blocks 17 through 23, stopping at the
first failed block, 18. The reproduction below sets 18 as its
upper limit. Never extend the program's final 35 µs file.

```bash
export ten=/home/ein/repository/aspect-pf-rsf/build-20c10-scratch-5feebe184
ln -s "$ten/fixed" "$t/fixed"
if python3 -u "$v/continue_native.py" 17 18 --prior-scratch "$ten"; then
  echo 'Expected the independent equation check to stop at block 18' >&2
  exit 1
fi
python3 -u "$v/section_failure.py" "$t/native/coarse18"
python3 -u "$v/cut_precision.py" "$t/native/coarse18"
python3 -u "$v/native_boundary.py" extract --prior-scratch "$ten"
python3 -u "$v/native_boundary.py" cold
python3 -u "$v/native_boundary.py" pack
python3 -u "$v/native_restart.py" 18
```

The optional `--prior-scratch` is used only after each ASPECT
process exits to compare the entire mixed fields. It requires
the previous FE `intermediate.npz` archives. Verify the earlier
station histories and file hashes before using them. Omit that
option on both commands if rebuilding without these intermediates. This leaves
the independent ASPECT evolution and its own physical audits
unchanged. Only the shared-clock mixed-field comparison needs
the old intermediates.

Each native block retains its incoming and outgoing physical
records, accepted-step list, native work, vetoes, witnesses and
cost. A compressed `.bin.zst` file stores a transpose of the
raw bytes in groups of 16. Restore it by decompressing, reshaping
as 16 rows of unsigned bytes and transposing. Files with a
different alignment use ordinary gzip. The compressor reads back
and checks every byte before releasing temporary scratch files.
A raw native restart must use the committed binary, never the
diagnostic pair, phase or ledger alone.

The boundary check must reproduce the failure on pair 15, then
reassemble both physical stages and any formation brackets for
pairs 1–14. The permission file for pair 14 is the last usable
serialized parent. The verb `cold` retries only the refused
proposal from it, with one MPI rank. Save both full processes
as refused. The original 35 µs binary and the cold 34.625 µs
binary are forensic evidence. The `pack` step requires the
verified prefix and the refusal reproduction. It is safe to
repeat either geometry diagnostic on the packed copy.

## Independent checks after the runs

The following commands operate only on closed results. They
can share the disk with the other solver while it finishes
if they occupy one job in total.

```bash
python3 -u "$v/recheck.py" origin/21 guard/even2 guarded/{even0,even1,shift0} \
  suffix/{even0,even1,even2,shift0,shift1} cold/{even0,early} veto/{even0,early}
python3 -u "$v/recheck.py" --n 4 cold/{mesh,nested} veto/{mesh,nested}
python3 -u "$v/local_return.py" --adjacent
```

The geometric and section checks use the same fixed fields
in different ways. A tiny support length remains in the
normal integration. The residual tests apply even when the
rate and loss are several orders of magnitude below those
of the neighboring sections. No row is exempt.

The combined reduction can be run after all physical solves.

```bash
bash "$v/analyze.sh"
```

The longer individual reductions for the 48 × 32 comparison
use `full_compare.py 48 --first 17 --last 26` and then the
remaining closed block ranges. All ranges write separate
files. Generating the figure alone uses the following command.

```bash
python3 "$v/figure.py" "$t/measure" "$t/guarded/focus.csv" "$t/recovery.png"
```
