# Local reproduction and restart

Use Bash from the root of the integration worktree, starting at
a03efb831d1f42bd81b53297a03a03ee28bdc9e4 with the Stage 20C.6
commits applied. Keep runs in a fresh directory. The supplied Python
drivers call the independent Cartesian FE implementation and local
UMFPACK. There are no ASPECT processes or MPI ranks in these tests.
Run independent command lines concurrently only while the total number
of numerical workers is at most four.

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
