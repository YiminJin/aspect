# Reproduce Stage 20C.5

Use the local integration checkout and Bash. The starting commit is
1618705d013bacfefa314264b1c3034b4ea023e3 on
`experiment/20c4-coupled-trbdf2`. The experiment is on
`experiment/20c5-coupled-timing`. No production, C++ or MPI run is
involved. Python 3.14, NumPy, SciPy, Matplotlib, extended precision and
the same local UMFPACK library as 20C.4 were used. The shell below
orders dependencies serially. Independent runs were interleaved on
at most four workers. Every process used one numerical thread.

## Portable checks

~~~bash
set -euo pipefail
export d=refactoring/phase-field-fault r=refactoring/phase-field-fault/results
export h=$r/aspect-curved-trbdf2 j=$r/aspect-curved-timing
export LC_ALL=C.UTF-8 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
git rev-parse experiment/20c4-coupled-trbdf2
git status --short
export t=$(mktemp -d /tmp/20c5.XXXXXXXX)
export old=$t z=$t prior=$t MPLCONFIGDIR=$t/mpl
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp
(cd "$h" && sha256sum --quiet -c checksums.sha256)
python3 "$h/verify.py"
rc=0
python3 "$h/verify.py" --strict > "$t/old_failure" 2>&1 || rc=$?
test "$rc" = 1
grep -Fx 'The half-margin requirement fails. Stop before the ASPECT port.' "$t/old_failure"
python3 "$h/minimal.py" --solve
python3 "$j/failing_pair.py"
python3 "$j/verify.py"
for kind in original coupled
do
  rc=0
  python3 "$j/verify.py" --strict-"$kind" > "$t/$kind" 2>&1 || rc=$?
  test "$rc" = 1
  grep "^FAIL $kind" "$t/$kind"
  cmp "$t/$kind" "$j/data/strict-$kind.txt"
done
python3 "$j/figure.py" "$t/timing.png"
~~~

Both strict exits are expected. A traceback or a hash mismatch is a
different failure. The replay uses four complete input pairs. The last
two loading steps check the effect of a different accepted history.
The other two compare the coarse internal increment with a refined
endpoint at the same clock. Use the complete histories below to see
where those inputs came from.

## Raw experiment

Keep 20C.4 scratch read-only. The local original roots were

~~~text
/tmp/aspect-20c4-179e47b10
/tmp/aspect-20c5-1618705d0
~~~

The raw manifests describe the retained originals. To regenerate a
missing baseline follow the preceding run record first. Compare
physical numbers across reruns. Runtime, memory, stored precision
padding and exact archive bytes can depend on the environment.

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/RUN.md
~~~

Use a fresh `t` as above. These are the generating commands. Collection
and checksum generation replace portable artifacts, so run those steps
in an independent checkout if regenerating the evidence.

~~~bash
export prior=/tmp/aspect-20c4-179e47b10
gzip -dc "$h/data/raw.sha256.gz" | (cd "$prior" && sha256sum -c --quiet -)
mkdir "$t"/{fe,audit,logs}
cd "$j"
python3 controls.py
python3 incoming_ramp.py r1 r2 r4
python3 -c 'from incoming_ramp import *; incoming(ActivationPlane(),"r8x",lambda i:8 if 24<=i<=54 else (4 if i>=55 else 1))'
python3 -c 'from incoming_ramp import *; incoming(ActivationPlane(),"r8",lambda i:8 if i>=24 else 1)'
for a in r1 r2 r4 r8x r8
do
  python3 window_run.py "$a"_u64-4
  python3 timing_audit.py "$a" "$a"_u64-4
done
python3 results.py ramp
python3 window_run.py pending_e64-4 r8_v64-4 r8_u64
python3 timing_audit.py pending_e64-4 r8_v64-4 r8_u64
for n in after_cparent after_cref pending_{a128,v128,a256,v256,w64} r8_{a128,v128,a256,v256,w64}
do
  python3 grids.py "$n"
  python3 timing_audit.py "$n"
done
python3 following.py
python3 retry_group.py pending_e64-4 r8_u64-4 r1_u64-4 r2_u64-4 r4_u64-4 r8x_u64-4 u64-4 v64-4
python3 probes.py decision
python3 probes.py half_fixed pending_e64-4
python3 probes.py half_initial r1_u64-4
python3 clock_probes.py pending_a256 pending_e64-4 s64-4 pending_w64 pending_a128 e64 s64 e32-7 e32-4 deep_pending_e64-4
python3 clock_probes.py pending_v256 pending_e64-4 s64-4 pending_w64 pending_v128 pending_a256 deep_pending_e64-4
python3 clock_probes.py r8_a256 r8_u64-4 r8_v64-4 r8_w64 r8_a128 r8_u64 deep_r8_u64-4
python3 clock_probes.py r8_v256 r8_u64-4 r8_v64-4 r8_w64 r8_v128 r8_a256 deep_r8_u64-4
python3 probes.py tight_fixed pending_e64-4 pending_a128 pending_a256 pending_v256 pending_w64
python3 probes.py tight_free r8_u64-4 r8_a128 r8_a256 r8_v256 r8_w64
python3 probes.py half_free r8_u64-4
python3 precursor.py early1 r1_u64-4 r2_u64-4
python3 precursor.py early2 r4_u64-4 r8x_u64-4
python3 precursor.py early3 r8_u64-4
python3 precursor.py continue
python3 results.py power pending_e64-4 pending_a128 pending_a256 pending_v256 r8_u64-4 r8_a128 r8_a256 r8_v256
python3 other_changes.py
python3 results.py
python3 marginal.py
python3 results.py
python3 package.py
python3 figure.py timing.png
sha256sum *.py *.md timing.png data/*gz data/strict-*.txt data/replay/*.npz > checksums.sha256
python3 verify.py
~~~

The interactive sequence performed pilot replays and measured the
loading differences before starting the fine short grids. Wall times
are process elapsed seconds. Counts include discarded proposals,
search trials, repeats, accepted pairs and independent probes. The
two small portable reproductions use another six pair evaluations
per invocation outside the timed population.
