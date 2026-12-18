# Reproducing the private Stage 19 study

Base aa6b596736b412115089f8a95866374585f0a706 on
experiment/nodal-cohesive-friction. No tracked delta at the start.
The local assignment and older untracked notes were kept separate.
No production edits or upstream dependencies added. Linux x86-64,
Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2.
Use extended long double, single-thread processes and assertions
enabled. No MPI. One CPU visible locally, up to three single-thread
workers concurrently for independent checks. One worker for the
initial solve. Timings are machine-specific. All commands below run
from the repository root.

## Setup

Use a fresh ignored destination. For inspection only, the actual
campaign destination is `build-19-aa6b59673`. The 18F native prefix
is read-only. If it is unavailable the new solver remains independent.
The old reproduction below requires that prefix or a fresh independent
rerun with the old driver and its own digest register.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
h=refactoring/phase-field-fault/results/prescribed-curved-growth
x=$(mktemp -d "$PWD/build-19-rerun.XXXXXXXX")
z="$PWD/build-18f-71d094f04"
export MPLCONFIGDIR="$x/mpl"
lib=/opt/dealii/9.6-local/lib/libdeal_II.so
export UMFPACK="$lib"
mkdir "$x/data" "$x/logs"
~~~

The alternative LU requires the long-index, double real
`umfpack_dl_*` symbols (64-bit long). Here they are exported by
the local deal.II library. Without it omit `--umfpack "$lib"`,
use SuperLU, and skip the library-specific profiling commands.
Do not expect binary-identical clocks from different factorizations.
A solver's cold replay must use that solver's own library.

## Stage 19A

~~~sh
python3 "$h/verify_chart.py" "$x/data"
python3 "$h/variations.py" "$x/data"
python3 "$h/test_observation.py" "$x/data"
python3 "$h/straight.py" "$x" "$z" extend 3 4 3h 4s
python3 "$h/flat_passage.py" "$x" "$z" 3 4 4s 3h
python3 "$h/propagate.py" "$x" 3_f_0 16
python3 "$h/straight.py" "$x" "$z" 16
python3 "$h/controls19.py" "$x" 3_f_0 null
python3 "$h/profile19.py" "$x" 3_f_0 "$lib" 65 108 150
for t in 24 40 44; do
    python3 "$h/propagate.py" "$x" 3_f_0 "$t" --resume
    python3 "$h/straight.py" "$x" "$z" "$t"
done
python3 "$h/compare_solve.py" "$x" 3_f_0 "$lib" 89 175 200
for n in 3_f_0_weak 3_f_0_strong; do
    python3 "$h/propagate.py" "$x" "$n" 16
done
for n in 3_f_0 3_f_0_weak 3_f_0_strong; do
    python3 "$h/sections19.py" "$x" "$n"
    python3 "$h/observe19.py" "$x" "$n"
done
python3 "$h/flat_passage.py" "$x" "$z" check
python3 "$h/release19.py" "$x" 3_f_0 --probe
python3 "$h/release19.py" "$x" 3_f_0_strong --probe
python3 "$h/summary19.py" "$x" 3_f_0 3_f_0_weak 3_f_0_strong
~~~

The early full-box prototype passed a long-double phase interpolation
matrix to binary64 SuperLU and stopped during assembly. The retained
failed prototype is in the ignored `lu-type` directory. Cast only
the Newton block to binary64 and start clean. Keep the uncondensed
long-double evaluations. The replay test initially passed a residual
array to a comparator expecting a State. The corrected test compares
each field and each residual array separately.
For the other discrepancies and the actual signal-15 recovery see
VERIFICATION.md.

## Signed controls

Only after the flat comparators and original checks pass, run the short
gate. Inspect 8, 16 and 24 µs in the samples, then continue.

~~~sh
python3 "$h/propagate.py" "$x" 3_p_0 24 --umfpack "$lib"
python3 "$h/sections19.py" "$x" 3_p_0 --gate
python3 "$h/observe19.py" "$x" 3_p_0
python3 "$h/compare_solve.py" "$x" 3_p_0 "$lib" 89 175 200
python3 "$h/controls19.py" "$x" 3_p_0
python3 "$h/propagate.py" "$x" 3_p_0 44 --resume --inversion --umfpack "$lib" --exhaust
python3 "$h/propagate.py" "$x" 3_m_0 44 --inversion --umfpack "$lib" --exhaust
python3 "$h/mirror19.py" "$x" 3_p_0 3_m_0
python3 "$h/rejection19.py" "$x" 3_p_0 "$lib"
python3 "$h/cycles19.py" "$x" 3_p_0 "$lib"
for n in 3_p_0 3_m_0; do
    python3 "$h/sections19.py" "$x" "$n"
    python3 "$h/observe19.py" "$x" "$n"
    python3 "$h/release19.py" "$x" "$n" --probe
done
python3 "$h/integration19.py" "$x" 3_f_0 3_p_0
python3 "$h/equilibrate19.py" "$x" 3_p_0 3_f_0
python3 "$h/propagate.py" "$x" 4_p_0 44 --umfpack "$lib" --inversion --exhaust
python3 "$h/cycles19.py" "$x" 4_p_0 "$lib"
python3 "$h/propagate.py" "$x" 4_m_0 44 --umfpack "$lib" --inversion
python3 "$h/mirror19.py" "$x" 4_p_0 4_m_0
~~~

## Restart and server array

For a true resume use the same name, scheduler, library and solver
switches. Rebuild from the previous accepted native state. The archive
contains the release mask and remaining targets. The input identity
includes both ages and the chart. In particular these commands
exercised the committed native reload from 24 and 40 µs, and the
signal-15 recovery after archiving unlogged files.

~~~sh
python3 "$h/propagate.py" "$x" 3_f_0 40 --resume
python3 "$h/propagate.py" "$x" 3_f_0 44 --resume
python3 "$h/propagate.py" "$x" 4_p_0 44 --umfpack "$lib" --inversion --exhaust --resume
~~~

These are examples at the indicated saved steps, already included
in the runs above. Do not reuse a directory for a fresh run.
If interrupted between log writes, preserve the folder first.
Use the last complete audit/cost pair (two records per step), move
any later unlogged snapshots to a separate archive and rerun
`--resume` therefrom. For the actual restart after step 107 the last
complete block was 100. Kept steps 101–107 in `terminated` and compared
the replay by loading each file in both locations and testing every key
with `np.array_equal`. Avoid continuing past a failed physical gate.
Use its stored state and parent for diagnosis.

The array is for independent fresh 44 µs cases after the successful
primary signed comparison. No cluster work submitted. Use a dedicated
writable results location, single CPU and one task per case.
Pass an explicit zero-based index or let the task use
`SLURM_ARRAY_TASK_ID`. No account, partition or allocation is assumed.
Inspect the manifest before selecting outstanding work.

~~~sh
nl -v 0 -ba "$h/jobs.txt"
RESULTS="$x/check-array" UMFPACK="$lib" bash "$h/array.sh" 3 dry
~~~

Tested this short job on grid 4. It prepared from scratch and took
32 intervals to .5 µs, then restored through step 40 at .625 µs,
with 19 and 36 corrections (`dry.csv`). Each job prints a unique
directory and writes its own log, work tree and tables. For example,
for a deployed copy with the setup variables above, run one index as

~~~sh
RESULTS="$x/array" UMFPACK="$lib" bash "$h/array.sh" 10
~~~

Unset UMFPACK for SuperLU. Each server case has the identical
obstacle and physical acceptance tests. The accelerated array
defaults to the tested early cycle rejection on inversion runs.
The full unsplit flat comparison is unrestricted. Neither a dry
run nor an incomplete archive qualifies for analysis.

~~~sh
python3 "$h/attach19.py" "$x/array" "$x/new-analysis"
~~~

The helper links complete cases into a fresh directory and checks
available (α, β) ↔ (−α, −β) pairs using the raw stages. Tested with
the primary pair in separate job folders and reproduced the mirror
table exactly. To combine with the existing campaign use links to
the retained completed folders and reflected histories in a fresh
analysis directory, without overwriting duplicate cases. Keep
the corresponding mirror files, observer tests and old suffix
directory. Re-run summary and decisions on the combined list. For
a fixed β the centroid comparison uses the same β on both signs.
The separate mirror comparison reverses both α and β.

## Refinements and reduction

These refinements use the same tested cycles and the original
physical gates. The 3h runs were sequential. The shifted pair used
two concurrent single-thread processes and a native checkpoint
at 40 µs. These commands can also be run sequentially.

~~~sh
for n in 3h_p_0 3h_m_0; do
    python3 "$h/propagate.py" "$x" "$n" 44 --umfpack "$lib" --inversion
done
python3 "$h/mirror19.py" "$x" 3h_p_0 3h_m_0
for n in 4s_p_0 4s_m_0; do
    python3 "$h/propagate.py" "$x" "$n" 40 --umfpack "$lib" --inversion
done
for n in 4s_p_0 4s_m_0; do
    python3 "$h/propagate.py" "$x" "$n" 44 --umfpack "$lib" --inversion --resume
done
python3 "$h/mirror19.py" "$x" 4s_p_0 4s_m_0
for n in 4_p_0 4_m_0 3h_p_0 3h_m_0 4s_p_0 4s_m_0; do
    python3 "$h/sections19.py" "$x" "$n"
    python3 "$h/observe19.py" "$x" "$n"
    python3 "$h/release19.py" "$x" "$n"
done
python3 "$h/support19.py" "$x" 3_f_0 3_p_0 3_m_0 4_p_0 4_m_0 3h_p_0 3h_m_0 4s_p_0 4s_m_0
python3 "$h/summary19.py" "$x" 3_f_0 3_f_0_weak 3_f_0_strong 3_p_0 3_m_0 4_p_0 4_m_0 3h_p_0 3h_m_0 4s_p_0 4s_m_0
python3 "$h/decisions19.py" "$x/data"
python3 "$h/figures19.py" "$x"
(cd "$h" && sha256sum -c checksums.sha256)
~~~

The figure command uses accepted native states for the fields and
the full time histories for the event and slip plots. The numerical
decision tables can also be reproduced without native states by
copying the tracked CSVs into a scratch directory and running
`decisions19.py` on that directory. The jobs file covers nominal
and high-order paths and the shifted charts. Jobs 9–17 are the
outstanding grid-3 checks. Use 18–23 to repeat the most sensitive
transverse-grid comparison on grid 4. Jobs 24–26 are optional
full-domain alternatives to the verified reflected straight controls.
