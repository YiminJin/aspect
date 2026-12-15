# Stage 9D run record

Actual start and reviewed commit `f6df3b3422ef05e3a2803e6c17b556feb68e7244` on `experiment/nodal-cohesive-friction`. No tracked or staged changes and no difference from review. Preserved 125 untracked entries, including assignment and archive. No source, include, benchmark or unit-test differences since `77d4e19bf`. Use the same Stage 7 Release relink and handoff SDK as Stage 9C. The configured banner `b67c17095` predates the relink.

| Artifact | SHA-256 |
|---|---|
|Entry porcelain status with all untracked files|b666c48a614370947a38b308dc94cb1a98e2ac46b47b2f72d19f54bd6f00d394|
|Stage 9D archive|be270fe2477a56e8a01835df1f23d122c437ef204792cb9200114ee98b1a0122|
|Unmodified Release executable used for replay|45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a|
|Private instrumented executable|c16fcdded5c97f2fb4fba2a7771d5b9846161f5fc9bd3222638da549126cb0c8|
|Existing pilot library|59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f|
|Clean endpoint plugin|a06000761f14ec4afa3391641532e435ebef944b218ddee6aff5f0b17a78687a|
|Clean hold fixture|8fb49399800ab520600366fcdd410a48c4037749baacd766c3dc1d41dcb28e66|
|Original second export, Stage 9C and both fresh twins|de4eebb2e057457046d29e2dbab323a95a50c11c66a787f7e38097af013a45b8|
|Compatible second export and restart|dd6cd9da676c68efe8f0c555ea5dbf32519a0d2e9e483427c9d839e7dbd916bd|
|Signed second export and restart|bf5421ed087b66d94addf8bfe96703f7907fe2e083a6b93f883befff042e1132|

## Commands

Bash from the worktree root, Linux x86-64, local MPI sockets. ASPECT 3.1.0 Release, deal.II 9.6.2, Trilinos 14.2.0, p4est 2.8.7, Open MPI 5.0.6, GCC 12.4.0, plugins built through OMPI_CXX=/usr/bin/g++ 16.2.1. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. AStyle 2.04. The commands use the existing handoff Release build tree and pilot. The fresh destination passed to the script must be absent. The three optional inputs in order are the earlier Stage 9B stationary fields, unmodified executable and private executable. With only the destination, the script regenerates all three from this checkout. Scratch outputs can embed build paths in binary hashes.

~~~bash
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset ASPECT_GENERATE_REFERENCE_OUTPUT
d=$PWD/refactoring/phase-field-fault
g=$d/results/endpoint-equilibrium
w=$(mktemp -d /tmp/stage9d-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
git diff --stat 77d4e19bf f6df3b342 -- include source benchmarks unit_tests
base=/tmp/stage9b-51915d976/clean
exe=/tmp/stage7-77d4e19bf/final/aspect-release
time python3 "$g/instrument.py" "$PWD/build-handoff/build" "$w/traced" > "$w/relink.log" 2>&1
time bash "$g/verify.sh" "$w/clean" "$base" "$exe" "$w/traced/aspect-release" > "$w/clean.log" 2>&1
for script in "$g"/*.sh; do bash -n "$script"; done
cp "$g/probe.cc" "$w/format.cc"
astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
cmp "$w/format.cc" "$g/probe.cc"
git diff --check f6df3b342 HEAD
~~~

If the two earlier scratch inputs are unavailable use `bash "$g/verify.sh" "$w/clean"` for the run instead. To regenerate the figure alone use `python3 "$g/plot.py" "$g"`. To compare retained outputs on this stack, omit timings.

~~~bash
python3 - "$g" "$w/clean/data" <<'PY'
import csv
from pathlib import Path
import sys
stored, fresh = map(Path,sys.argv[1:])
def records(path):
    with path.open() as stream:
        return [{k:v for k,v in r.items() if k!="seconds"} for r in csv.DictReader(stream)]
for path in stored.glob("*.csv"):
    assert records(path)==records(fresh/path.name),path.name
PY
cmp "$g/holds.png" "$w/clean/data/holds.png"
~~~

## Execution and coverage

Recorded scratch root `/tmp/stage9d-f6df3b342`. One thread per rank, one process per Python study, one and two ranks for operator replay, one rank for each Simulator run and restart. At most four concurrent workers including serial compilation. An initial scratch instrumentation build failed on generated C++ quoting and a parameter rename. The corrected scratch build completed in 309.40 s. No production file was edited. The consolidated clean rerun took 255.46 s with existing fields and executables, including fresh plugins. The supplemental strip quadrature was run on both sets of Simulator exports afterward and added to the same script. All 27 retained CSVs matched excluding seconds. The PNG and original second-step export matched byte for byte. Use the physical tests in the contract across different software stacks.

| Clean operation | Seconds | Coverage |
|---|---:|---|
|Elastic and projection controls|22.94 + 2.20|12 ramps, 216 quiet comparisons, 16 assembled solves, 144 tangent measurements|
|Station integration and equal-error cost|8.64 + 5.22|Both methods, both laws, fixed and adaptive paths|
|Compatible ramps and frozen continuations|55.09|40 ramp records, 400 interval records|
|Growing reversal and independent reference|46.87 + 3.39|24 trajectories, two spatial meshes and two reference resolutions|
|Plane-strain patch|1.24|32 relaxation runs|
|Endpoint plugin|.51 + 9.02 + 8.04 + 2.66|Export, compile, execute, check|
|Frozen Simulator|.77 + 11.64 + 61.78 + 3.92|Export, compile, run controls and restarts, measure legs|
|Catch tests|2.28 + 1.75|3,490 assertions in 86 cases, two-rank cohesive and signed filter 222 and 223 assertions in 12 cases per rank|
|Supplied line script, comparison and figure|4.90 + .41 + 2.14|Separate from measured paths|

The private relink rewrites one translation unit in scratch, using the same rebuilt Simulator and test units as Stage 9C. The two controls change the transport duration and native stress sampling only in that copy. A copy of the Stage 9C provider adds optional native injection. The original Simulator control uses the historical Q2 side data, projection, direct solver and all original tolerances. The compatible control uses zero boundary velocities. The signed restart control extends the Stage 9C fixture to a second step with the same reversing side-trace prescription. It checks publication only. None of the runs enables production growth. No general integration scheme is installed.

### Data guide

All physical quantities are SI except normalized u, row indices, solver counts and explicitly stated relative errors. The signed laws use the same preexisting age convention as Stage 9C. A frozen sign failure is a failure of a hypothetical unconstrained growth test. No new production acceptance threshold is implied.

* `elastic`, `quiet`, `reflected`, `incompatible`, `assembled` and `tangent` separate the three histories and the independent weak solve. A zero unload count denotes direct equilibrium. The complete `growth` and `return_path` rows are regenerated in scratch. `projected` predicts the response to stress projection alone.
* `fixed` and `adaptive` use the Stage 9C original or six-step compatible section. `common` holds a single accurate entry, `paired` runs each method's own unload then hold. `unload-N` fixes the hold at 1,024 steps after N unload steps. `local` integrates absolute local speed, `local_increments` sums absolute local increments. `balance` measures the worst algebraic traction mismatch in Pa. `rk` measures the error against the quadratic identity in J/m². `peak` includes the incoming U. `fails` checks free-growth signs at the sampled maximum magnitude. `decisions` in scratch records all signed compatible timestep attempts, including rejected durations. `oracle` has both tolerances. `sharp` extends the common-entry test on the compatible section.
* `loaded` includes stage and endpoint obstacle solves with fixed U rate and actual wall output. The spatial solves are shared by linear and signed law evaluations because the effective reaction is identical. `relaxation` continues each resulting state. `coupled` and `turn` allow fresh growth during initial wall unloading. `failed_guess` retains the rejected branch, `doubling` compares independent trajectories, `cost` records repeats, `retry` summarizes private parent and reload tests. `maxwell` records physical loss in both terms. `peak` there is the maximum of absolute errors in dimensionless z and U in metres, a numerical check on the two coordinates.
* `spatial_reference`, `common_reference` and `line_reference` contain absolute differences to the archive, generated after solving. `operators` records real C++ errors. `publication` measures changes from accepted parent to accepted endpoint. `legs` resolves the intervening maps. `projected` there compares transported stress with pure projection, `limit` is the residual after the resolved, native and fraction terms, `active` measures positive phase support per trace length. `exchange` is a separate boundary estimate. The raw site records, checkpoints, unit logs and binaries stay in scratch.

### Source reading order

Start with the independent endpoint and evolution drivers, followed by the C++ point header and response, cohesive assembly, trial handoff, native transport, signed law and line operator. The private probe calls the existing point, phase and transfer operators. The ordinary route continues through the material acceptance hook.

~~~text
refactoring/phase-field-fault/results/endpoint-equilibrium/endpoint.py
refactoring/phase-field-fault/results/endpoint-equilibrium/evolution.py
refactoring/phase-field-fault/results/endpoint-equilibrium/probe.cc
include/aspect/material_model/rheology/cohesive_maxwell.h
source/material_model/rheology/cohesive_maxwell.cc
include/aspect/material_model/rheology/fault_maxwell.h
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver/growing_fault_step.cc
source/material_model/phase_field_fault.cc
include/aspect/material_model/phase_field_fault/cohesive_curve_history.h
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/simulator/solver/dg_transport.cc
source/material_model/rheology/rate_and_state_friction.cc
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
source/phase_field/fracture_rows.cc
~~~
