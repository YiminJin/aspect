# Reproduce the first curved entry

All commands below use Bash in the root of the local integration worktree.
The short verification needs only Python and NumPy. Assertions must be
enabled. The usual command verifies the evidence including the retained
failures. The strict command returns **1** on the recorded discrepancies.
It would be misleading to use the evidence check as a scientific pass.

~~~bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export r=refactoring/phase-field-fault/results
export b=$r/aspect-curved-entry
(cd "$b" && sha256sum --quiet -c checksums.sha256)
python3 "$b/stage_20c2_checks.py"
python3 "$b/verify.py"
result=0
python3 "$b/verify.py" --strict || result=$?
test "$result" = 1
(cd "$r/aspect-local-time-control" && sha256sum --quiet -c checksums.sha256 && python3 verify.py)
sha256sum --quiet -c "$r/aspect-curved-quadrature/SHA256SUMS"
~~~

To redraw the figure with Matplotlib in a disposable copy, run

~~~bash
scratch=$(mktemp -d)
cp -r "$b" "$scratch/entry"
MPLBACKEND=Agg MPLCONFIGDIR="$scratch/cache" python3 "$scratch/entry/figure.py"
~~~

## Provenance and merged baseline

Reviewed local and origin refs were at the requested heads. Fetched
the geometry branch and inspected the two diffs from the common base,
including normal clipping, span ownership, vertex breaks, Cartesian
checks and the longitudinal rule. The additions were disjoint evidence
directories. A fresh local branch from 20B.3 allowed a two-parent
merge without rewriting either original branch. No conflicts. The
original tree had 198 untracked paths including the task and reference.
Their status listing was compared unchanged. The sibling remained clean.
These are the revisions underlying this review.

| Purpose | Git object |
|---|---|
| Common base | 980517855dc4d6ebf6a4562b486bc079209e8318 |
| 20B.3, first parent | 9169db03eda2a4c63bacfdf4599cf45c82dade43 |
| 20C.1, second parent | 88ac32ae4c6a91cf16ca910faf6a7c21fb21adf3 |
| Merge and private Release banner | f95f048a03e1d5473fdfb43abd83b8fdf6b4f1ff |
| Baseline verification and pre-measurement plan | ad6a8689e354ee4f730ed8de4ebbf0cc3ece81b1 |
| C++ overlay and controls | e6d00c89ba9586dd8496ff6bd30d9f436b12a2ad |
| Independent FE, audits and retained failures | 6a4619759fd8258eaf2210a4bada1b62a9a97ed5 |
| Established observable, final flat run and figure | c6ae890e29613cd66da3a3a42411434473012a09 |

~~~bash
git show -s --format='%H %P' f95f048a0
git diff --exit-code 9169db03e HEAD -- source include benchmarks
git diff --exit-code 88ac32ae4 HEAD -- "$r/aspect-curved-quadrature"
git diff --exit-code 9169db03e HEAD -- "$r/aspect-local-time-control"
~~~

On the pinned and merged inputs the 20B.3 strict verifier passed for 36
independent paths and nine ASPECT records, zero prospective failures.
The newly linked private interior experiment also passed a cold A397
replay with five pairs and zero flags (257.41 s). The earlier 20B.2
evidence verifier passes and its separate strict result still fails at
four negative low witnesses on three clocks. Preserve that result as
well as the original 20B field discrepancies. The 20C.1 source hashes
passed. Its eight rebuilt 36 and 48 column cases, forward and reversed,
one and two ranks, reproduced all nine CSVs excluding timing and memory.
The original rejected low-order controls remain visible. These checks
preceded new measurement.

## Rebuild and rerun

Use a disposable checkout of this review revision for regenerating
reductions. The collector writes into the results directory of that
checkout. Keep the committed original for comparison. The commands
consolidate the actual build, checks and runs into sequential order.
They do not require the scratch paths of the recorded run except for
the optional historical cold replay. No checkpoint is needed to start
the new curved run.

The recorded host used ASPECT 3.1.0, GCC 12.4.0, deal.II 9.6.2,
Open MPI 5.0.6, Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1,
Matplotlib 3.11.2 and extended-precision NumPy long doubles. The native
dumps are host format. The independent sparse solve uses UMFPACK from
the indicated shared library. Use the Unix Makefiles generator, GNU
patch and the private Release flags in the baseline script. Use at most
four total workers and one numerical thread per rank. The recorded
build used up to three compile workers. Separate short jobs overlapped
within the worker bound.

~~~bash
export z=$(mktemp -d /tmp/aspect-20c2.XXXXXXXX)
export a=$z/build
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export ASPECT_SOURCE_DIR=$PWD UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export MPLBACKEND=Agg MPLCONFIGDIR=$z/mpl
export u=/home/ein/repository/aspect-pf-rsf/build-20b2-e7e2912c8
if ! test -d "$u/parents/A/397"; then unset u; fi
bash "$b/baseline.sh"
cmake -S "$r/aspect-endpoint-resolution" -B "$z/cap" -DAspect_DIR="$a"
cmake --build "$z/cap" -j1
python3 "$b/build.py" geometry test
"$z/entry/support" > "$z/support.txt"
cmp "$z/support.txt" "$b/data/support.txt"
python3 "$b/spatial.py"
python3 "$b/build.py" patch compile link
~~~

The builder copies five branch sources under the fresh scratch root,
applies the test patch there, compiles the affected unity objects and
links them with the geometry object and remaining Release objects.
The standalone support link is a separate invocation. No tracked source
is patched. The manufactured flag invokes the diagnostic before the
ordinary first solve. It does not replace the accepted disk.

~~~bash
unset grid keep save checkpoint backend manufactured
bash "$b/run.sh" straight-final 0 6 4 7.5e-7
python3 "$b/flat_control.py" "$z/straight-final/stage" "$z/straight-ramp/output-seed" | tee "$z/logs/straight-final"
manufactured=1 bash "$b/run.sh" fixed .08 6 6 1.5625e-8
manufactured=1 bash "$b/run.sh" normal .08 6 8 1.5625e-8
manufactured=1 bash "$b/run.sh" strike .08 8 6 1.5625e-8
python3 "$b/fixed.py"
cp "$b/data/proposals" "$z/proposals"
save=1 keep=12 grid="$z/proposals" bash "$b/run.sh" rising .08 6 6 5.78125e-6
~~~

The proposal file contains $j(8\,10^{-6})/512$ seconds for integers
352 through 370. There is no event time. Use independent initial states
on every spatial rule. The half and quarter windows start at independent
step 86. The two short comparisons use step 100. The last uses step
102 with permission already granted.

~~~bash
python3 "$b/evolution.py" ref 6 6 1 0 > "$z/logs/ref"
python3 "$b/evolution.py" along 8 6 1 0 > "$z/logs/along"
python3 "$b/evolution.py" across 6 8 1 0 > "$z/logs/across"
python3 "$b/evolution.py" half 6 6 2 0 "$z/ref/step086.npz" > "$z/logs/half"
python3 "$b/evolution.py" fine 6 6 4 0 "$z/ref/step086.npz" > "$z/logs/fine"
python3 "$b/evolution.py" shift 6 6 4 1 "$z/ref/step086.npz" > "$z/logs/shift"
python3 "$b/short.py" > "$z/logs/short"
python3 "$b/short.py" pending > "$z/logs/fe-shorter"
python3 "$b/check_reference.py" ref fe-two fe-offset half fine shift along across
python3 "$b/isolate.py"
~~~

The saved slot numbers below are for this run. The metadata gives
the next timestep number. Verify both before cold replay. Each job
copies its source to a new output directory.

~~~bash
export keep=12 checkpoint=$z/rising/stage/restart/05
grep -qx 'timestep_number 101' "$checkpoint/metadata.txt"
grid="$z/two.grid" bash "$b/run.sh" two .08 6 6 5.75e-6
grid="$z/offset.grid" bash "$b/run.sh" offset .08 6 6 5.75e-6
grid="$z/proposals" bash "$b/run.sh" parallel .08 6 6 5.7656249999999995e-6 2
export checkpoint=$z/rising/stage/restart/07
grep -qx 'timestep_number 103' "$checkpoint/metadata.txt"
grid="$z/proposals" bash "$b/run.sh" serial .08 6 6 5.7656249999999995e-6
grid="$z/proposals" bash "$b/run.sh" mpi .08 6 6 5.7656249999999995e-6 2
grid="$z/two.grid" bash "$b/run.sh" shorter .08 6 6 5.75e-6
result=0
grid="$z/proposals" bash "$b/run.sh" mismatch .08 6 8 5.75e-6 || result=$?
test "$result" = 1
grep -a 'Stationary cut checkpoint layout' "$z/mismatch/run.log"
unset keep checkpoint
python3 "$b/check_entry.py" rising ref 0 105 two fe-two 100 105 offset fe-offset 100 107 \
  serial ref 102 104 mpi ref 102 104 shorter fe-shorter 102 104 parallel ref 100 104
python3 "$b/bracket.py" rising two offset parallel
python3 "$b/restarts.py"
python3 "$b/observables.py"
python3 "$b/slivers.py"
python3 "$b/collect.py"
python3 "$b/verify.py"
python3 "$b/figure.py"
~~~

The support and reference outputs, tangent samples, historical
diagnostics and deliberate failures are retained as original evidence.
The collector regenerates the numerical tables and native manifest.
Timing, memory, absolute paths, version banners, binary padding and
native hashes can vary. Use field comparisons for new runs. Recheck
formatter stability on copies of the new C++ fragments with the
checkout's Artistic Style 2.04 options.

~~~bash
mkdir "$z/format"
for file in entry.h geometry.cc support.cc fixed.h; do
  cp "$b/$file" "$z/format/$file"
  /opt/astyle/2.04/bin/astyle --options=contrib/utilities/astyle.rc "$z/format/$file"
  cmp "$b/$file" "$z/format/$file"
done
~~~

## How to audit the record

The committed summary and reductions are portable. The raw local
scratch archive was retained on temporary storage (about 3.1 GiB).
Its 883 manifest entries cover binaries, logs, selected inputs, FE
states, native dumps and the two restart slots used as parents. These
hashes verify this run only. No dependency on temporary storage remains
in the evidence check.

~~~bash
manifest=$PWD/$b/data/native.sha256
(cd /tmp/aspect-20c2-9169db03e && sha256sum --quiet -c "$manifest")
~~~

| Object | SHA-256 |
|---|---|
| Supplied Python reference | 9e333d29329c4881eb1759ca56aff687478ca849d0bcebd6e45534dff7e63533 |
| Merged ASPECT | 5ac152c2f7ce3cf4fe86e94ca2aa57e327e3eb304856e9336ae35464e874f1a5 |
| Private curved ASPECT | fa571c6b7973c76c6b78077d9361acfc727c23df17c58c36db4fdb4d174066a2 |
| Standalone spatial test | 7d9f32992daa45bfa0d95ef8c165bbe93c20d8c92df5b1588e251746ed975650 |

The tables use SI units, zero-based keys, stage 0 for midpoint and
stage 1 for endpoint. In the C++ tangent logs the first column is the
boolean `midpoint`. In FE windows resumed from a parent, the new step
count starts at one. The native histories keep the ASPECT step number.

| Reduction | Content |
|---|---|
| `support`, `reference`, `fixed`, `*-tangent` | Spatial identities, inverse-map integration, manufactured controls and derivative steps |
| `accepted`, `audit`, `probes` | Reconstructed ASPECT, independent FE and restricted physical rows, histories and work |
| `entry`, `sign`, `rows`, `birth` | Clocks, both high tests, decomposed neighboring rows and individual candidate outcomes |
| `free`, `restart` | All free-clock differences, including nonshared times, and cold comparisons |
| `trace`, `observables`, `isolate` | Independent windows, ASPECT foot and work increments, and the same-low duration sweep |
| `clipping`, `failed-rays`, `slivers` | All stages, every failed key, and four detailed point and weight substitutions |
| `attempts`, `cost`, `fe-cost` | Every ASPECT attempt, run totals and independent integration timings |
| `initial-checks`, `single_gradient`, `perturbed_scale`, `mismatch` | Early failed checks and incompatible-rule restart |

The independent FE uses these earlier reference modules. The newer
scripts beside this record supply the section incidence, moving active
rows, free localization, cold comparison and numerical audit.

~~~text
refactoring/phase-field-fault/results/prescribed-curved-growth/operators.py
refactoring/phase-field-fault/results/prescribed-curved-growth/mechanics.py
refactoring/phase-field-fault/results/prescribed-curved-growth/physical.py
refactoring/phase-field-fault/results/aspect-curved-entry/plane.py
refactoring/phase-field-fault/results/aspect-curved-entry/evolution.py
refactoring/phase-field-fault/results/aspect-curved-entry/check_entry.py
refactoring/phase-field-fault/results/aspect-curved-entry/check_reference.py
refactoring/phase-field-fault/results/aspect-curved-entry/slivers.py
refactoring/phase-field-fault/results/aspect-curved-entry/data/native.sha256
~~~
