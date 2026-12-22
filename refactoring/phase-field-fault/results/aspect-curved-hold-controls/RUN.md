# Replaying the hold controls

Start in the isolated controls worktree, based on
dab77b871ec49893bb1ee7956c43b94a3416d750. Use Bash on the
original host with NumPy, SciPy, Matplotlib, mpmath and the 20C.10
UMFPACK library. The histories require little-endian NumPy long
double with a 64-bit significand. The host here exposes CPU 20 as
a low-power core. Change the affinity to a suitable available CPU
on another host. Use a single serial worker. No ASPECT build or
MPI launch is needed. The measured environment used Python 3.14.7,
NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 and mpmath 1.4.1.
Include nested Python dependencies below the results directory when
using a sparse checkout. Run all commands from the controls worktree.

## Retained results

The following commands use the checked-in data. They verify the
package, run the independent table and work audit and redraw the figure
in fresh disk scratch. The figure command only needs the series CSV.

```bash
set -euo pipefail
r=refactoring/phase-field-fault/results
c=$r/aspect-curved-hold-controls
v=$r/aspect-curved-hold
export t="$PWD/build-hold-control-review"
source "$v/env.sh"
export PYTHONPATH="$t:$PWD/$v" XDG_CACHE_HOME="$t/cache"
export BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1
(cd "$c" && sha256sum --quiet -c checksums.sha256)
(cd "$r" && sha256sum --quiet -c aspect-curved-hold-controls/data/inputs.sha256)
t="$PWD/$c/data" nice -n 19 taskset -c 20 python3 -u "$c/review.py"
nice -n 19 taskset -c 20 python3 "$c/figure.py" "$c/data/tables" "$t/controls.png"
cmp "$c/controls.png" "$t/controls.png"
```

For a fresh full-system check of B at the selected pairs, continue
in the same shell. The links point to read-only evidence. All
generated modules live in the private review tree.

```bash
nice -n 19 taskset -c 20 python3 "$v/prepare.py"
nice -n 19 taskset -c 20 python3 "$c/sources.py"
cmp "$t/inputs.sha256" "$c/data/inputs.sha256"
(cd "$t" && sha256sum --quiet -c "$OLDPWD/$c/data/modules.sha256")
patch -o "$t/control_audit.py" "$t/lib/aspect-curved-trbdf2/audit_tr.py" < "$c/control.patch"
ln -s "$PWD/$c/data/B" "$t/B"
ln -s "$PWD/$c/data/tables" "$t/tables"
nice -n 19 taskset -c 20 python3 "$c/direct_check.py"
```

The control patch makes a separate copy of the stage audit.
It retains the unconstrained scores in B while replacing the
phase acceptance test by equality. In C it measures the reaction
and enforces zero rate, unchanged slip and travel. The unmodified
hold audit remains in use for A. The private FE library is
prepared by the original hold recipe. The source check validates
the seven patched modules against the recorded 20C.10 hashes.

## Full generation

Use a fresh absolute directory on disk. The generation command
performs the runs serially. The second command collects verified
closed blocks and losslessly repacks the station histories.
Allow space for both trees. The measured run used the same individual
commands under a low-priority, single-CPU wrapper which monitored
swap, available memory and disk. It paused before the runs for thermal
pressure. That pause was removed at the user's request. The original
environment script sets BLAS, OpenMP, MKL, NumExpr and deal.II to
one thread and redirects temporary files and the figure cache.

```bash
set -euo pipefail
r=refactoring/phase-field-fault/results
c=$r/aspect-curved-hold-controls
v=$r/aspect-curved-hold
export t="$PWD/build-hold-control-replay"
nice -n 19 taskset -c 20 bash "$c/run.sh"
source "$v/env.sh"
export PYTHONPATH="$t:$PWD/$v" XDG_CACHE_HOME="$t/cache"
export BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1
nice -n 19 taskset -c 20 python3 "$c/retain.py" "$t/retained"
cmp "$c/controls.png" "$t/controls.png"
```

The actual generation ran the coarse B then warm and cold C,
an intermediate comparison before the second B, then the fine
history and checks. The short common-parent experiment rereads
A's existing corner windows. All B and C trials start from
the appropriate committed pair. The main B grid includes every
low of A solely to sample identical times. The separate controls
accept no support changes. Failed attempts and cost records are
described in the review. Timing and memory depend on host load.
Compare numerical CSV contents after decompressing. NPZ padding
and archive metadata need not have the same hash in a fresh run.

## Restart during generation

Each B block writes its internal and endpoint fields, reactions,
pending set, ledgers and per-stage histories before closing. Only
blocks with a complete flag can be skipped. The first, second
and final milestones are blocks 07, 16 and 23. In a prepared
generation tree, for example, the commands below can be used in
place of the single full coarse call. Changing the stop does
not change any earlier target.

```bash
for stop in 7 16 23; do
    nice -n 19 taskset -c 20 python3 -u "$c/controls.py" B coarse --stop "$stop"
done
```

For a failed or interrupted block, preserve that directory
under a distinct name before resuming from its closed predecessor.
Keep a single clock per directory. Cold C explicitly starts in
another process and reads its own constrained first pair from disk.
Do not restart from the compact start of A, the plotted observations,
a rejected trial or the relaxed state.
