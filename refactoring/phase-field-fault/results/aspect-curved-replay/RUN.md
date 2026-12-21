# Reproducing Stage 20C.8

Use the root of the experiment/20c8-aspect-replay integration worktree.
The source baseline is 22a1241fa565f903daada570742bb3b6ece18929. The
assignment in the parent checkout had SHA-256
`eaa2b37d3faed4097211f030cd524e6ba90309503fe411ce1e99cdcd1005ecdf`.
The verifier needs the adjacent entry and loading archives. Run on
little-endian x86-64 Linux with 16-byte NumPy long double storage
and 64-bit significands. Leave assertions enabled. The recorded runs
used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2
and mpmath 1.4.1.

## Read-only evidence check

~~~bash
set -euo pipefail
export r=refactoring/phase-field-fault/results
export w=$r/aspect-curved-replay b=$r/aspect-curved-entry a=$r/aspect-curved-loading
export t=$(mktemp -d /tmp/aspect-replay.XXXXXXXX)
export z=$t old=$t prior=$t prev=$t MPLCONFIGDIR=$t/mpl
export LC_ALL=C.UTF-8 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
unset PYTHONOPTIMIZE
mkdir -p "$t"/{fe,logs,mpl}
(cd "$w" && sha256sum --quiet -c checksums.sha256)
(cd "$a" && sha256sum --quiet -c checksums.sha256 && python3 verify.py)
python3 "$w/verify.py"
python3 "$w/verify.py" --strict-loaded
for gate in startup temporal; do
  rc=0
  python3 "$w/verify.py" --strict-"$gate" > "$t/logs/fail-$gate" 2>&1 || rc=$?
  test "$rc" = 1
done
grep -Fx 'Startup half-margin test failed on the relaxed seed.' "$t/logs/fail-startup"
grep -Fx 'Temporal target failed on independently replayed histories.' "$t/logs/fail-temporal"
python3 "$w/figure.py" "$t/regenerated.png"
cmp "$w/replay.png" "$t/regenerated.png"
~~~

The usual check requires the observed seed sign conflict, physical
checks, agreement over every loaded matched stage and reproduction of
known timing failures. The loaded check also tests signed rates and
the tighter scale. The two negative exits are separate scientific
tests. A Python error or a missing input fails the command sequence.

## Fresh FE runs

Continue with the variables above and fresh scratch. The commands are
shown in serial dependency order. Independent jobs ran concurrently on
up to four single-thread workers. Compilation used at most three jobs.
Each ASPECT process uses one rank, the UMFPACK direct backend and one
numerical thread. The earlier manufactured control uses mpirun. The
replays launch singleton MPI processes. Allow local MPI sockets.
Scratch occupied about 4 GiB before the clean export.

~~~bash
export ASPECT_SOURCE_DIR=$PWD
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
git diff --exit-code 22a1241fa -- source include benchmarks "$b" "$a"
bash "$w/baseline.sh"
python3 "$w/cases.py" prepare
python3 "$w/cases.py" native import-quiet import-alias import-parent import-iAll import-iDeep
python3 "$w/imports.py"
python3 "$w/cases.py" reference quiet alias alias-half parent parent-half iAll iDeep iAll-quiet
python3 "$w/cases.py" native quiet alias alias-half parent parent-half veto first restart iAll iDeep iAll-quiet
python3 "$w/seed_check.py"
python3 "$w/controls.py" controls
rc=0
python3 "$w/matched_stages.py" quiet > "$t/logs/no_margin" 2>&1 || rc=$?
test "$rc" = 1
grep -Fx 'Half-margin failure in quiet at 2.2882282719800975e-09 s.' "$t/logs/no_margin"
python3 "$w/matched_stages.py" alias alias-half parent parent-half iAll-quiet iAll iDeep
~~~

The baseline script repeats all 20C.7 verdicts, including the three
expected failures, extracts the original Release and finite seed plugin
builds, compiles the private 20C.2 setup and checks a rising manufactured
step. It then overlays one private translation unit. GCC 12.4.0,
deal.II 9.6.2 and Open MPI 5.0.6 were used. The first restricted launch
of the control could not open MPI sockets. The same one-rank command
completed with local sockets available.

The first ASPECT comparison used c551e2550. Commit 9a5f83d69 also
records the two terms of the old reaction before subtraction in the
import-only branch. For an exact reconstruction of the sequence, the
first build can use the earlier patch in a disposable checkout. The
later build below uses the committed observer. Both builds gave equal
physical pairs and accepted ledgers in the cold checks. The final
patch suffices for the full run from scratch.

~~~bash
python3 "$w/cases.py" prepare handoff
python3 "$w/cases.py" native import-handoff
python3 "$w/imports.py" handoff
for n in 32 64; do
  python3 "$w/cases.py" activation "$n"
  python3 "$w/cases.py" native "active$n" "free$n"
  python3 "$w/matched_stages.py" "active$n" "free$n"
  python3 "$w/controls.py" formation "active$n" "free$n"
done
python3 "$w/controls.py" restart active32
python3 "$w/build_replay.py"
PYTHONPATH="$w" python3 -c 'import cases; cases.native=cases.root/"terms"; [cases.replay(i) for i in ("import-iAll","import-iDeep","alias","parent-half")]'
python3 "$w/controls.py" confirmation
python3 "$w/forecast.py" alias alias-half parent parent-half iAll iDeep iAll-quiet active32 active64
python3 "$w/states.py"
python3 "$w/collect.py"
python3 "$w/reduce.py" "$t/series"
python3 "$w/verify.py" --strict-loaded --data "$t/series"
~~~

The archived proposal lists are checked against a new independent
calculation before use. The native search omits the extra low clock
in the free runs. The optional `--stream` argument to the stage check
audits closed pairs during a native run. It gives the same checks as
the serial command. A repeat needs a new scratch directory. Timing,
peak memory and gzip metadata can differ. The verifier compares
numerical observations and regenerates summary tables. The 20C.7
predecessors and handoff are already in the input directory. No
previous scratch area is needed.

## Reading the measurements

From the experiment root, the following prints signed velocities at
the first new section on the right, retaining full numerical precision.

~~~bash
PYTHONPATH="$w" python3 - <<'PY'
from reduce import here, signals, table
s = signals(here/"data","active64")
i = list(s["keys"]).index(1218)
print(table(here/"data/sections.csv")[1218])
for t, rates in zip(s["time"], s["V"]):
    print(*t, *rates[:,i])
PY
~~~

* `data/traces` contains a file per case. `time` is in s with axes
  observation and solver (ASPECT then Python). Observations 0 and 1
  are the incoming internal stage and endpoint. Subsequent observations
  alternate g and e. `V` (m/s), `f` (Pa), `slip` and `travel` (m),
  `theta` and `birth` (s) add the section key axis. The live union
  covers keys 1056–1315. Inactive sections have zero age. Always
  check the age before interpreting a rate. The section table lists
  every foot and arclength weight in m.
* `states.block(path)` reads each file in `data/fields`. Its frames
  mark pair index, stage (0 or 1) and validity of cross-solver
  subtraction. Array order is frame, solver, physical ID. The mixed
  vector omits zero walls and the pressure pin. It stores both Q2
  corrections in m followed by Q1 pressure divided by G. Restore
  the pin before removing the weighted mean. The layout file gives
  the free indices, pressure weights, phase masses, admissible rows
  and offsets into the normal samples. Reaction is in J/m. Rebuilt
  reactions and signed substitution changes are divided by the
  phase masses. These two comparison fields are present only for
  valid frames. Sparse `*_ids` give the retained phase or quadrature
  indices. Other entries are zero. Variation is accumulated point
  history. `local_A` stores the native local shear, with one solver
  slot. The independent value follows from the physical fields.
  Packing drops only x87 padding and is checked by exact round trip.
* `data/matched.csv.gz` and `data/extrema.csv` give stage observations,
  first nonzero and worst differences. An empty first time means
  exact agreement. `data/audit.csv.gz` and `data/reference.csv.gz`
  hold the two independent physical audits, including unequal spans.
  The reference is reused for the free searches. `data/ledger.csv.gz`
  retains native powers and work. Costs and native trial minima have
  their own tables. `data/formation.csv.gz` records both restricted
  pairs. Event and span tables isolate the two tips. The timing table
  compares histories within each solver at exact common observations.
* The two incoming forecasts in `data/declining.csv.gz` have distinct
  native and independent assemblies. For auxiliary cases the term
  split is a common independent reassembly, identified by `assembly`.
  The rankings use each solver's own reactions. The warning table
  retains individual hits, false warnings and misses. The forecast
  table includes horizons with no events.
