# Reproduce Stage 19B.2

Run from the worktree root with assertions enabled. The clean tracked
base was 6d0726bffb63aa1d67d2a86469381e6e823ba210 on
experiment/nodal-cohesive-friction. Linux x86-64, Python 3.14.7,
NumPy 2.5.3 with extended long double, SciPy 1.18.1, Matplotlib
3.11.2, deal.II 9.6.2 bundled long-index UMFPACK. Private Python study only. The
retained inputs are the original tracked files and the read-only native
prefixes and full trajectories in these directories.

~~~text
refactoring/phase-field-fault/results/prescribed-curved-growth
refactoring/phase-field-fault/results/directional-seed-growth/data/fields.npz
build-18f-71d094f04
build-19-aa6b59673
~~~

New ignored destination for the recorded computations

~~~text
build-19b2-6d0726bff
~~~

## Inputs and independent observations

The commands below create a *new* destination. The original job list,
the 19B checksum manifest, the quadrant path table and the projected
control input must match the base blobs. The archive verifier also checks
the original manifest, SHA-256 chains for every native path (including
entry brackets, initial states and failed searches), restores the last
state and verifies the four quadrant prefixes and continuations.
No new full evolution is needed for any of those paths.

~~~sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
d=refactoring/phase-field-fault/results
h="$d/prescribed-curved-growth"
k="$d/curved-centroid-audit"
x="$PWD/build-19b2-repeat"
mkdir "$x" "$x/data" "$x/logs"
export MPLBACKEND=Agg MPLCONFIGDIR="$x/mpl"
python3 "$k/archive.py"
python3 "$k/decompose.py" "$x" archive controls
python3 "$k/drive.py" "$x" archive
python3 "$k/slices.py" "$x" archive
python3 "$k/clipped.py" "$x" archive
python3 "$k/check_observer.py" "$x"
python3 "$k/test_decisions.py"
~~~

The original chart has a shared positive Y mesh warp, independent of
the sign of α. Orders 6 and 12 in the split integration are observer
orders. Evolution is 8 × 4 (8 × 8 mixed) or 10 × 6 (10 × 10 mixed).

## Wall regression

Only this first legacy command should fail. The same rejected state
is also retained with its native parent and the original exception
under the review data. Check the error, step number and new reaction
on that proposal before continuing.

~~~sh
if python3 "$h/propagate.py" "$x/rejection" 3_f_1 .875 --umfpack "$UMFPACK" --inversion > "$x/logs/old" 2>&1; then
    echo "Expected the legacy wall assertion"
    exit 1
fi
tail "$x/logs/old"
python3 "$k/work.py" "$x" failure 3_p_0
python3 "$k/campaign.py" "$x" 10 --until 8
for j in 11 12 13; do
    python3 "$k/campaign.py" "$x" "$j" --until .875
done
python3 "$k/work.py" "$x" 3_f_1 3_f_-1 3_p_1 3_m_-1
~~~

The first corrected flat pilot checks all keys against the first 48
accepted records and the rejected proposal, including the start state,
bound masks and future targets. The corrected ramp at β = 0 is checked
on archived states. Re-examining the ramps after the full evolutions
also checks the old diagnostic over each nonzero work increment.

## Complete controls and native verification

The numbered inputs come from the original zero-based list. Job 27 is
the additional flat split 10 × 6 control. A plus suffix on an index
explicitly resumes an existing case. No suffix requires fresh data.
The private campaign entry point binds the exact wall test in the
single factory used by the runtime and every original observer. This
includes fresh workers in the array path. The original worker script
is unsuitable for these runs. The versioned JSON beside each case
pins its parameter identity, library, wrapper sources and reference
checksums. Full uncondensed physical checks precede publication at
every step. Retain the 19B inversion correction subspace with its
original full-space fallback, UMFPACK and tested cycle rejection.

~~~sh
bash "$k/run.sh" "$x" 9 10+ 11+ 12+ 13+ 14 15 16 17 27 18 19 20 21 22 23
python3 "$k/verify.py" "$x" 9 m9 10 11 m10 12 13 m12 14 15 m14 16 17 m16 27 m27
python3 "$k/verify.py" "$x" 18 19 m18 20 21 m20 22 23 m22
python3 "$k/track.py" "$x"
python3 "$k/decide.py" "$x"
python3 "$k/agreement.py" "$x"
python3 "$k/search.py" "$x"
python3 "$k/compact.py" "$x"
python3 "$k/figures.py" "$x"
~~~

Each verification can also follow the corresponding completed run
while the next case evolves. That was the local order. The m-prefix
compares *all* saved stages under reflection, reversing both α and β.
For a split unwarped flat this is a self-reflection. The program
checks physical samples, releases, stationary storage/return, both
wall tests, the signed drive, AT1 rows, contours, clipped moments and
native support. It hashes the results. The decision reader verifies
those hashes and the actual mirror results before combining any pair.
The completeness regression removes individual required cases,
supplies a missing measurement, tests the strict threshold and rejects
wrong counterpart, truncated and failed mirror records.

One single-threaded worker per case. No MPI or cluster submission.
For an already authorized array allocation one task may invoke the
same shell command with a separate scratch directory and the array
index, for example

~~~sh
bash "$k/run.sh" "$scratch" 14
~~~

Omitting the final argument uses SLURM_ARRAY_TASK_ID. Use a distinct
new root for each task. Collect each unique case directory and its
sibling manifest into a fresh common results tree before the verification
commands above. On an orderly stop at an accepted target, restart e.g.

~~~sh
bash "$k/run.sh" "$scratch" 14+
~~~

For an interruption preserve the interrupted folder first. Use the
last consistent audit/cost write and archive any newer unlogged
snapshots separately, as in 19B. Resume only with the original tagged
inputs and matching queue. A physical gate failure preserves the
parent and failed trial and precludes that resume. Search failures
are logged with rejected data before any successful retry.
The wall fix gives no permission to change time steps or tolerances.
