# Stage 9B run record

## Identity and scope

Branch `experiment/nodal-cohesive-friction` at `51915d97619c415dff40e0a4f174d50a5da4f11e`, matching the reviewed Stage 8 tip. Clean tracked files and index. All 121 existing untracked files preserved, including the assignment and author inputs. No production source, test, tolerance, manuscript or application changes. The only changes outside the private results directory are in the working record.

| Item | SHA-256 |
|---|---|
| Entry `git status --porcelain -uall` | `e8bafd0cb017e156ff72d714992e5174726389b9b51a942e795d02f5bca9e467` |
| Author PDF | `1309e394ff1c120f283eb20c27f1fef6891e87b9288b82fc3bb91d6a18f3180b` |
| Author Python reference | `72ce02eb803eeaa050d5d7b95fd143c533b2d36cda43745518b17dbe23da02e7` |
| Release ASPECT | `45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a` |
| Probe source | `561664e60227a666b774e5e6d8a5b123031dd674cdb3736d35fe87fcd4793a1a` |
| First plugin | `b35f06018f869eedf46a0c0d41485d84568ba677a11f3ede4c14dfa91890e59f` |
| Clean plugin | `58c11fd5e8a85acba3b61058e66150e73c2f881356d28fe20926717852884447` |

The plugin embeds the build path. Used `/tmp/stage9b-51915d976` and its `clean` subdirectory. The retained Stage 7 Release link uses the handoff SDK. No differences from `77d4e19bf` through the review tip under include, source, unit_tests or benchmarks. The configured ASPECT banner `b67c17095` predates the relink.

Linux x86-64, ASPECT 3.1.0 Release, deal.II 9.6.2, Trilinos 14.2.0, p4est 2.8.7, GCC 12.4.0, Open MPI 5.0.6, plugin via `OMPI_CXX=/usr/bin/g++` 16.2.1, CMake 4.4.4 and AStyle 2.04. Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. Long double has extended precision here. Residuals and state use extended precision, sparse factorizations use double.

## Commands

From the worktree root in Bash. Use the matching executable if retained. The fallback rebuilds the same Release units in scratch. MPI requires local sockets. The author script runs separately and is never imported. Only the final matched comparison uses its printed targets. The plugin uses the repository fracture-row probe build recipe, with a private source copy and a fresh fixed box. No pilot library required.

~~~bash
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset ASPECT_GENERATE_REFERENCE_OUTPUT
d=$PWD/refactoring/phase-field-fault
g=$d/results/cohesive-section
w=$(mktemp -d /tmp/stage9b-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
git diff --stat 77d4e19bf..51915d976 -- include source benchmarks unit_tests
pdftotext -layout "$d/stage9.pdf" "$w/stage9.txt"
time python3 -B "$d/stage9_check.py" > "$w/reference.log"
cmp "$g/companion.txt" "$w/reference.log"
exe=/tmp/stage7-77d4e19bf/final/aspect-release
if [[ ! -x "$exe" ]]; then
  python3 -B "$d/results/overnight-4b-to-6/4c/build.py" "$PWD/build-handoff/build" \
    "$w/final" > "$w/build.log" 2>&1
  exe=$w/final/aspect-release
fi
time bash "$g/verify.sh" "$w/clean" "$exe" > "$w/clean.log" 2>&1
for f in "$g"/*.csv "$g/section.png"; do
  cmp "$f" "$w/clean/$(basename "$f")"
done
cp "$g/probe.cc" "$w/format.cc"
astyle --options=contrib/utilities/astyle.rc --suffix=none "$w/format.cc"
cmp "$w/format.cc" "$g/probe.cc"
git diff --check 51915d976 HEAD
~~~

Exact byte comparisons apply to the recorded stack, including the plot renderer. On a different stack inspect numerical errors against the contract. To rerender just the figure from the committed tables use `python3 -B "$g/plot.py" "$g"` in the environment above.

## Evidence map

In this directory, the following stems identify the tables. Regeneration keeps large arrays and raw rank output in the chosen scratch destination.

* `directions` and `loaded_actions` are fixed-U Jacobian checks. `attempts` retains the terminal records of failed first guesses. `reuse-128` is the entire original five-cycle trace through iteration 59, confirmed byte-for-byte. `first-small` records the .025 failure. `quad-64-failed` preserves the rejected high-peak attempt. `reintegration` holds fixed-state quadrature diagnostics.
* `base-2048` retains every accepted primary load. `base-2048-points` records phase, engineering shear and signed step changes at fixed z in metres on the positive half. Reflect to negative z. `selected` gives all main sweeps at the ten specified loads. `summary` gives maxima and cumulative obstacle work. `errors`, `changes` and `profile_errors` separate finite references and sensitivities. In the state tables `dx` and `inner_dx` are the two dimensionless spacings, `support` is half-length in x, `moment` is ∫d dx, `face` is signed face energy, `jump` is max |[d]|, `slip_check` is postintegrated minus prescribed u, `total` is storage, `work` uses steps and `deficit` is GII minus step work.
* The same complete CSV pair for each sweep and its NPZ archive are regenerated. The archive includes every reduced phase and every full original physical residual before replacement. Use `paths.read` to expand the coefficients via `D[s.ids]`. `measure.phase` evaluates the exact piecewise polynomial using the right trace at an internal face. `measure.shear` evaluates Ht/G at any physical coordinate divided by ℓ. Consecutive differences compare the same point. A sample extraction follows.
* `matched` holds the two extra solves per path including work up to the preceding accepted state plus the actual partial increment. `redistribution` compares those states, `matched_errors` checks the author targets, and `profile` gives dense samples. `cycle` has signed work relative to the 1.8 turning state. `onset` contains independent small loads from virgin. `walls`, `wall_bump`, `homogeneous`, `variation` and `historical` cover the two separate loading controls. Undefined entries are NaN.
* `operators` records the aggregate and row comparisons on each rank layout. In the output tree `states.txt` contains the physical inputs. Each replay directory has the parameter file, ASPECT log and all original rows in the per-rank output files. The postprocessor is the sole caller of the private replay. Production definitions used are listed below.

~~~bash
(cd "$g" && python3 -B - "$w/clean" <<'PY'
from pathlib import Path
import sys
import numpy as np
from paths import read
from measure import phase, shear
s,u,fields = read(Path(sys.argv[1]),"base-2048")
z = np.linspace(-4*s.ell,4*s.ell,1001)
last = np.zeros_like(z)
for v,D in zip(u,fields):
    state = s.evaluate(D,v)
    d = phase(s,D,z/s.ell)
    a = shear(s,state,z/s.ell)
    print(v, d.max(), a.max(), (a-last).min())
    last = a
PY
)
~~~

~~~text
include/aspect/phase_field/fracture_rows.h
source/phase_field/fracture_rows.cc
include/aspect/material_model/rheology/cohesive_maxwell.h
source/material_model/rheology/cohesive_maxwell.cc
include/aspect/reconstructed_fault/material_fault_trace.h
source/reconstructed_fault/material_fault_trace.cc
~~~

## Cost and failures

Single-threaded local Python and builds. MPI runs used one or two ranks, one thread per rank. Timings are elapsed seconds, not production performance estimates. The reference took 1.11 s. The clean verification took 90.24 s including build, tests and plot. Representative measured times follow.

| Task | s | Result |
|---|---:|---|
| First directions | .19 | six cases |
| Main sweeps and failed start probes | 62.03 | 15 paths, 1,999 accepted states, 4,646 accepted Newton corrections, no path retries |
| Primary 2048 / finer 4096, included above | 4.25 / 9.72 | 297 / 366 corrections, 129 states each |
| Caps .05 / .0125 at 2048, included above | 2.48 / 8.01 | 191 / 532 corrections, 65 / 257 states |
| Matched peaks, unload and onset | 5.51 | 13 matched pairs, 3 cycles, 16 independent starts |
| Loading controls and comparisons | 1.14 + .38 | signed limits, ties, finite references |
| Export, plugin build, both rank layouts, check | .29 + 6.16 + 6.99 + 1.08 | 12 stationary replays |
| All ASPECT unit tests, one rank | 1.91 | 3,490 assertions in 86 tests |
| Cohesive and signed filter, two ranks | 1.53 | 222 and 223 assertions in 12 tests per rank |
| Additional coarse solves, reintegration, plot | 1.68 + .49 + .85 | one rejected attempt, 260 accepted steps, 612 accepted corrections |

Each correction uses one sparse direct bordered solve, no Krylov iteration. Counts exclude the small startup guess solves, failed attempts and diagnostic root trials. Timings include startup. The final matched-target comparison was added to postprocessing and rerun separately in .35 s, reproducing the existing tables.

Setup failures were isolated before operator comparisons. The pilot's own interior curve lay outside the smaller box. Changing only the material left incompatible solver scheduling and stress ownership. The minimal phase-only box also required the regular refinement interval to be zero. The final driver uses one Bernstein field on a fixed mesh with end time zero and directly calls the intended operators. No pilot physics or experimental production selector is required. The first and clean plugin runs produced identical comparison tables.
