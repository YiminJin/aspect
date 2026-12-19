# Reproducing 19C locally

Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, SymPy 1.14.0,
Matplotlib 3.11.2 and the bundled long-index UMFPACK in deal.II 9.6.2.
Python assembles and solves the private FE systems. No MPI, ASPECT run,
parameter changes, production edits, external jobs or push. One thread
per process. Three workers at most including observers after the
four-worker throughput test. Use assertions. The archived parents below
belong to this worktree. Keep those directories read-only.

~~~text
build-19-aa6b59673
build-19b2-6d0726bff
build-19c-de4621cb7
~~~

## Inputs and executed order

Commands are relative to the worktree. The original scratch name below
is occupied. Use a new x to replay. Native trajectories and logs remain
in x. Generated CSVs and PNGs for publication go under k.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
unset PYTHONOPTIMIZE
d=refactoring/phase-field-fault
e=$d/results
h=$e/prescribed-curved-growth
r=$e/curved-centroid-audit
k=$e/forced-steering
x=$PWD/build-19c-de4621cb7
export MPLCONFIGDIR=$x/mpl
git rev-parse HEAD
git status --short --untracked-files=no
(cd "$h" && sha256sum --quiet -c checksums.sha256)
(cd "$r" && sha256sum --quiet -c checksums.sha256)
mkdir "$x" "$x/data" "$x/logs" "$x/manifests" "$x/parent"
git status --short -uall > "$x/initial"
python3 "$k/throughput.py" | tee "$x/data/throughput.csv"
python3 "$k/calibrate.py" "$x/data"
python3 "$k/flanks.py" "$x/data"
python3 "$k/parents.py" "$x"
python3 "$k/evolve.py" "$x" 3_f_0_split 0
python3 "$k/probes.py" "$x/data"
python3 "$k/contours.py"
bash "$k/schedule.sh" "$x" pilot
python3 "$k/restart.py" "$x"
python3 "$k/releases.py" "$x" 3_f_0_split 2 --challenge
python3 "$k/reflect.py" "$x" 3_f_0_split 2 3_f_0_split
mkdir "$x/pilot"
cp "$x/data"/mirror-*.csv "$x/pilot/"
~~~

The pilot calls the same worker at 30, 32 and 34 µs on +2, with
`--resume` on the last two calls, then from the parent to 34 µs on
−2. Cold replay deliberately discards a proposal at 30 µs. The first
pre-fix zero comparison is retained in x/roundoff. The successful
replay checks every stored stage and target against the old history.

The following three commands exited on the wall gate, including the
first job of the original `bash "$k/schedule.sh" "$x" main space time`
call. The equivalent worker commands are listed separately. Check
the saved rejected stages with the wall observer before continuing.
Do not resume from a rejected state. The group driver then continued
independent cases, retaining each physical stop.

~~~sh
python3 "$k/evolve.py" "$x" 3_f_0_split 2 --resume
python3 "$k/evolve.py" "$x" 3_f_0_split -2 --resume
python3 "$k/evolve.py" "$x" 3_p_0 2
python3 "$k/campaign19c.py" "$x" first dose 4x2 3hx2
python3 "$k/retry19c.py" "$x" 4_p_0 2
python3 "$k/retry19c.py" "$x" 3h_p_0 2
~~~

The driver generates the two missing flat full paths from preparation
with the prior inversion-enabled solver before branching. The sign
runs are always full-domain. One process runs through each group.
A successful native step stores its parent-relative masks, midpoint,
endpoint, next permission mask and remaining absolute times. A cold
continuation from a completed target uses the same root, case, signed
integer and `--resume`. The worker verifies the case identity and
manifest again. Checkpoint bytes can differ due to padding in extended
precision, so compare physical arrays and masks, not file hashes between
replays. File hashes certify the specific retained files.

## Reductions

The following is a serial equivalent of the independent postprocessing
calls, which also ran during later solves. Pairs include their neutral
history. Explicit cross-bend calls verify vertical reflection. For a
censored run keep only observations through its last accepted endpoint.

~~~sh
python3 "$k/post.py" "$x" 3_f_0_split@2 3_p_0@2 3_m_0@2
python3 "$k/reflect.py" "$x" 3_p_0 -2 3_m_0
python3 "$k/reflect.py" "$x" 3_p_0 2 3_m_0
python3 "$k/post.py" "$x" 3_f_0_split@1 3_p_0@1
python3 "$k/post.py" "$x" 4_f_0_split@2 4_p_0@2
python3 "$k/post.py" "$x" 3h_f_0_split@2 3h_p_0@2
python3 "$k/sensitivity.py" "$x"
~~~

The sensitivity command includes its own 40 µs postprocessing, neutral
flats and bends, and warped mirror. The older full-path certificates
bind the two observation entry points to e84c65f9b. The only change
in their later versions is the explicit observation horizon. The solver
and all archived files retained their hashes.

## Lower amplitude and dry array

The last local pair repeats the 44 µs rising-guide test at 1 MPa on
grid 4. Resource estimates below cover native evolution per independent
signed history. Run only the dry checks for the pending study.

~~~sh
python3 "$k/campaign19c.py" "$x" 4_p_0@1 4_p_0@-1
PYTHONPATH="$k" python3 -u -c 'from pathlib import Path; from post import process; import sys; process(Path(sys.argv[1]),"4_p_0",1)' "$x"
python3 "$k/post.py" "$x" 4_p_0@1
bash "$k/array.sh" "$x" "$x/array" --prepare \
  3_m_0@+1 3_m_0@-1 4_f_0_split@+1 4_f_0_split@-1 \
  3h_f_0_split@+1 3h_f_0_split@-1 3h_p_0@+1 3h_p_0@-1 \
  3_p_0_q@+1 3_p_0_q@-1 3_p_1@+1 3_p_1@-1 3_p_-1@+1 3_p_-1@-1
bash "$k/array.sh" "$x" "$x/array"
~~~

The two dry passes produced identical output. The array checks the
parent, preceding step, source, certificate, numerical library, loaded
case and new destination. It requires the same read-only archive roots
and runtime. Each row specifies one process, one thread and 2 GiB.
Allow 40 minutes per grid 4 child and 25 otherwise, 380 single-core
minutes reserved in all. Indices 0–13 are independent, each with its
own fresh task directory. An index can be selected with `--index` or
`SLURM_ARRAY_TASK_ID`. Without `--execute` no simulation is created.
A future run would also need paired postprocessing and sign checks.
No server job was submitted. The 40 µs high-order and warped controls
are deliberately bounded. They do not provide a 44 µs strong-load
comparison on the meshes that failed earlier.

The first grid 4 dose reduction ran after the positive solve while
the negative solve ran. The following paired reduction checked its
certificate and included the completed opposite branch.

## Archive and offline checks

~~~sh
python3 "$k/compact19c.py" "$x"
python3 "$k/verify_review.py"
python3 "$k/figures19c.py" "$x"
(cd "$h" && sha256sum --quiet -c checksums.sha256)
(cd "$r" && sha256sum --quiet -c checksums.sha256)
(cd "$k" && sha256sum --quiet -c checksums.sha256)
git diff --check
~~~

The offline review uses only the compact evidence and checked-out
Python modules. Rebuilding the tables or contour plot requires the
native archives. Run checksums against the retained version. A fresh
run changes timing and file identities. Rebuild `pending.csv` against
the actual source hashes before reusing the dry array in a new tree.
