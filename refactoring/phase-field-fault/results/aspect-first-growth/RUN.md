# Reproduction and retained runs

All commands start at the worktree root in Bash. No submission or push.
Reviewed and actual entry HEAD 31f9811d5de23f5c3fe6b31d8875567d3d735341,
experiment/nodal-cohesive-friction. No tracked edits at entry. The 192
unrelated untracked entries are listed in the ignored root's `initial`.
The pre-implementation plan is 8965f1a27. The build was configured there
and shows that revision in logs. It includes the in-tree changes committed
as e468f6ebe and 68f5e73c7. A fresh build will display the new checkout ID.

Release ASPECT 3.1.0, GCC 12.4, deal.II 9.6.2 (6890ca740b, 32-bit indices),
Trilinos 14.2.0, p4est 2.8.7, Open MPI 5.0.6, binary128 with libquadmath,
Python 3.14.7 with assertions, NumPy 2.5.3, SciPy 1.18.1, matplotlib
3.11.2. One numerical thread per rank, one or two ranks, at most four
local workers. Use the system's sorted Q1/Q2 and long-double ABI for
these native dumps. The retained roots are

```text
build-19d-aead5ac32/flat
build-20a-31f9811d5
build-20a-31f9811d5/direct2
build-20a-31f9811d5/case/output-seed
build-20a-31f9811d5/report
build-20a-31f9811d5/recheck
build-20a-31f9811d5/logs
```

## Build and run in fresh destinations

~~~sh
set -eu
export ASPECT_SOURCE_DIR="$PWD"
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
unset PYTHONOPTIMIZE ASPECT_GENERATE_REFERENCE_OUTPUT
r=refactoring/phase-field-fault/results
k=$r/online-section-growth
e=$r/aspect-first-growth
p=benchmarks/growing_fault/finite_seed
flat=$PWD/build-19d-aead5ac32/flat
(cd "$k" && sha256sum --quiet -c checksums.sha256)
python3 "$k/verify19d.py"
(cd "$e" && sha256sum --quiet -c checksums.sha256)
export x="$PWD/build-20a-repeat"
mkdir "$x"
mkdir "$x/logs"
export a="$x/build" MPLCONFIGDIR="$x/mpl"
cmake -S . -B "$a" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON
cmake --build "$a" --target aspect -j3
cmake -S "$p" -B "$x/case" -DAspect_DIR="$a"
cmake --build "$x/case" -j1
cmake -S "$e" -B "$x/probe" -DAspect_DIR="$a"
cmake --build "$x/probe" -j1
~~~

The reference was present. If it is missing, follow Stage 19D RUN.md
and generate just the flat path in a different directory.

~~~sh
fresh_root=$PWD/build-19d-flat-repeat
mkdir "$fresh_root"
python3 -u "$k/campaign19d.py" "$fresh_root" flat 8
flat=$fresh_root/flat
~~~

One ordinary invocation uses the unmodified example. The timer only
launches the executable and records child resource use.

~~~sh
timer=$PWD/$e/timed.py
(cd "$x/case" && "$a/aspect" --validate seed.prm && \
  python3 "$timer" mpirun --bind-to none -np 1 "$a/aspect" seed.prm > "$x/logs/final" 2>&1)
~~~

The measured order was pilot, instrumented checkpoint ramp, controls
and the independent repeat above. To recreate the checkpoint, restart
and verification matrix, run the following. The commands use separate
output trees and work in either order relative to the single example run.

~~~sh
bash "$e/campaign.sh" ramp
bash "$e/campaign.sh" direct
bash "$e/campaign.sh" krylov
python3 "$e/guards.py" "$x" > "$x/logs/guards"
for group in ramp direct krylov; do bash "$e/verify.sh" "$x" "$flat" "$group"; done
python3 "$e/controls.py" "$x" "$flat" --repeat "$x/case/output-seed" > "$x/logs/controls"
python3 "$e/summarize.py" "$x" "$x/summary"
python3 "$e/figure.py" "$x/direct2" "$x/activation.png"
~~~

The two restart groups can run concurrently with separate names. The
campaign script writes only ordinary parameter includes and cold copies
of ASPECT checkpoints. The early checkpoints are copied once a later
accepted record exists, before the 32 slots turn over. No stage, release
time or history value comes from Python. The verification, reporting and plotting
programs import earlier numerical studies only after the simulation.

| Case | Accepted parent | MPI | Backend | End (µs) |
|---|---|---|---|---|
| direct2 | fresh | 1 | direct, checkpoint every step | 8 |
| earlympi | 40 | 2 | distributed Krylov | 0.65625 |
| fd1 | 76 | 1 | direct with matrix observer | 4.375 |
| krylov | 87 | 2 | distributed Krylov | 6 |
| veto | 87 | 1 | direct with two vetoes | 5.75 |
| pending2 | 88 | 2 | direct | 5.75 |
| formed1 | 89 from pending2 | 1 | direct | 6 |
| secondK | 104 | 2 | distributed Krylov | 8 |

For parent $j$, copy slot $1+(j\bmod32)$, checking that its metadata
contains step $j+1$. The ordinary deck instead saves every 89 steps.
Its default first checkpoint has metadata time 5.75 µs and physical
accepted time 5.736849293056983 µs. This additional two-rank command
tested the documented default restart with no slot override.

~~~sh
mkdir "$x/ordinary-resume"
cp -r "$x/case/output-seed/restart" "$x/ordinary-resume/"
(cd "$x/case"
cat > ordinary-resume.prm <<EOF
include seed.prm
set Output directory = $x/ordinary-resume
set Resume computation = true
set End time = 5.75e-6
EOF
python3 "$timer" mpirun --bind-to none -np 2 "$a/aspect" ordinary-resume.prm > "$x/logs/ordinary-resume" 2>&1)
~~~

## Regression commands

The controls script expands each invocation, including existing plugins
built against this ASPECT and the 15F mixed operator. The installed review
uses a private prefix with the benchmark tree and matching libraries.
The CTest setup here extracts numdiff 5.9.0 from a local package cache.
Substitute an existing executable if necessary. Its three lists come
from the test-cleanup record. CTest reports the six differences described
in VERIFICATION.md. Keep comparison enabled.

~~~sh
for test in unit frozen strip; do bash "$e/controls.sh" "$test"; done
bash "$e/controls.sh" ctest || tail -10 "$x/logs/ordinary"
for test in examples mature transported history; do bash "$e/controls.sh" "$test"; done
bash "$e/compare-tests.sh"
~~~

The paired CTest comparison uses the retained clean 7996d3d62 binary.
That revision has identical include, source and tests trees to 31f9811d5.
It predates this assignment and is used read-only. Both sides have their
own fresh test directories. Check the identity of the earlier build here.

```text
build-15f-626901131/replay/build/aspect-release
build-15f-626901131/replay/build/include/aspect/revision.h
refactoring/phase-field-fault/results/test-cleanup/REPRODUCE.md
```

## Audit the existing output

The retained report directory assembles the original full direct run and
the last replays by symbolic link. Its fd1 is the additional field probe
in the run named fields. The original checkpoint copies from steps 40
and 76 are also retained. All observers are offline except for the
test-only matrix and veto plugins. The matrix plugin compiles the exact
assembly prefix in a private namespace without a Newton or timestep
driver. It stops the build if the correction boundary moves.

~~~sh
root=$PWD/build-20a-31f9811d5
z=$root/report
python3 "$e/controls.py" "$z" "$flat" --repeat "$root/case/output-seed"
python3 "$e/summarize.py" "$z" "$x/review"
python3 "$e/figure.py" "$z/direct2" "$x/review/activation.png"
(cd "$root" && sha256sum --quiet -c "$ASPECT_SOURCE_DIR/$e/data/native.sha256")
~~~

The log header retains the configuration revision. The direct2 run
preceded the extraction of the fixed-row matrix for the observer.
The ordinary repeat includes that extraction, the independent inventory
test and the additional archive checks. Its 113 native dumps agree
numerically, including phase masks, and both text files agree bytewise.
The last input-only check for finite positive ages on the entire guide
was exercised again on the one-step smoke run, the default pending
restart, the field probe, the Krylov replays and invalid inputs. The
retained build corresponds to the final source. Control costs reflect overlapping
work. Early sessions used spread binding, which pinned separate jobs
to the first core on this host. The direct2 process was moved to CPU 4
and early MPI workers to 6 and 8. Later runs use the environment above.
