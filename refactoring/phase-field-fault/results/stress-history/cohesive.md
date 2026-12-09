# Cohesive transport from accepted history

The parcel check evaluates the second 10 ms step on two receiving slabs with the actual Q2 accepted velocity. The independent calculation projects the three accepted DG stresses and the three in-plane native strain components, imposes the time-dependent stress and zero strain of exterior material, and advances all six components by SSPRK3. It projects just the arriving-minus-input strain increment onto the receiving fault plane and adds the accepted native strain. The signed strip equation then yields the midpoint rate and the work of the bulk equation. Extrapolating the stage tensor gives the endpoint checked at every native quadrature point.

## Receiving slab and frozen strain

The receiving slab has nonzero accepted strain before the second step. The largest absolute tensor component is tabulated below, with dimensionless strains, at the 20 ms endpoint. The projected increment is the change to the receiving native parent after restriction to its fault plane. The error compares the independent endpoint reconstruction to the published native components at every point.

| MPI ranks | Incoming strain | DG companion increment | Projected increment | Reconstructed endpoint | Max absolute endpoint error |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.2859395400e−5 | 7.92722532e−7 | 7.44444825e−7 | 1.6097422423e−5 | 6.5222e−19 |
| 2 | 1.2859395391e−5 | 7.92722536e−7 | 7.44444838e−7 | 1.6097422415e−5 | 6.8271e−19 |

For the two-rank case the reconstructed rate and momentum work are −0.001480222828 m/s and 31.4787005593 Pa m². Holding the cohesive strain stationary gives −0.00145748734 m/s and 31.4673714 Pa m². The shifts of 2.27e−5 m/s and 1.13e−2 Pa m² exceed the existing rate and work budgets of 1e−11 m/s and 1e−8 Pa m². The endpoint strain test uses 1e−10 absolute and 1e−7 relative tolerances.

The imposed frozen phase case holds every phase coefficient and all four planes fixed while the engineering strain accumulates. At 50 ms its midpoint traction excess is 0.09042675894 Pa. Clearing the incoming strain in the independent trial gives 0.03137254902 Pa against the 3.64e−12 Pa traction budget. The 75 ms endpoint retains 0.0001378764420 J/m cohesive inventory and 0.0025 m slip. Both rank layouts satisfy the independent three-step storage, dissipation, stress and strain checks.

## Attempts and checkpoint continuation

| Trajectory | MPI ranks | Positive tensor advances | SSPRK3 substeps in attempt order |
|---|---:|---:|---|
| Receiving, 10 and 20 ms | 1, 2 | 2 | 1, 1 |
| Frozen, 25, 50 and 75 ms | 1, 2 | 3 | 0, 1, 1 |
| Remesh clean, 5, 10 and 15 ms | 2 | 3 | 0, 1, 1 |
| Remesh with two discards | 2 | 5 | 0, 1, 1, 1, 1 |
| Remesh resumed from 5 ms | 2 | 2 | 1, 1 |

The zero-duration initialization emits zero tensor advances. At positive duration with exactly stationary accepted velocity, preparation runs once and the DG operator returns zero substeps. After the 5 ms clean parent the retry fixture first discards a 9.55 ms attempt, then discards a 5 ms attempt, then accepts the repeated 5 ms interval. Repeating an already transported trial tensor would change the 10 ms field. The accepted DG stress coefficients, native cohesive strains, slip, age and energy columns agree exactly with clean. The only difference in the four physical tables is a 1.735e−18 s rounding difference in the reported end time of the retried second step.

The same-rank A/B comparisons of the clean, discarded-attempt, restarted, receiving and imposed frozen trajectories gave zero maximum numeric difference in every checked field, native point, section and balance column. Both executables also resumed the identical A generation 02 checkpoint (5 ms, resume.z SHA-256 `2fae204e6ba43cfe06989a26a9e292319e9813181aaad9007dc54e644411535a`). The cross-version fields, point histories, slip/age and full balance at 10 and 15 ms agree exactly with both the uninterrupted A run and its restarted counterpart. The check uses keys (cell, component, local coefficient), (cell, native point), section ID, and step respectively. The accepted inventory and slip are published only at the subsequent accepted endpoint.

## Commands

Run from the worktree root with the handoff SDKs, one thread per MPI rank and the comparison launcher. The runs used the following commands.

The commands for one revision are below. Set `rev=A` or `rev=B` and choose a fresh output root for each. The first-interval checkpoint in the remesh driver includes the 5 ms accepted fields. Its restart resumes at step 2.

```sh
source build-pressure-velocity/env-bulk.sh
rev=A
d="$PWD/build-history-handoff/$rev"
b="$PWD/benchmarks/growing_fault"
e="$d/prefix/bin/aspect-release"
g="$d/growing/libgrowing_fault_checks.release.so"
f="$d/bulk/libbulk_stokes_patch.release.so"
parcel="$d/parcel/libparcel_probe.release.so"
t="$d/cohesive"
mkdir -p "$t"
cmake -S "$b/transport" -B "$d/parcel" -DAspect_DIR="$d/sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$d/parcel" -j1
for n in 1 2; do
  MPIEXEC="$mpi" taskset -c 8 python3 -B "$b/transport/run.py" "$e" "$parcel" "$t/receiving-$n" --ranks "$n" --steps 2
done
taskset -c 8 python3 -Bu refactoring/phase-field-fault/results/transport-all-faults/lifecycle.py \
  "$e" "$g" "$t/remesh" --remesh --ranks 2 --mpiexec "$mpi"
PYTHONPATH="$b/formed_reduction" taskset -c 8 python3 -Bu - "$e" "$f" "$g" "$t" "$mpi" <<'PY'
from pathlib import Path
from types import SimpleNamespace
import sys
from frozen_trial import run
from check_frozen_trial import measure

e, bulk, growing, work, mpi = sys.argv[1:]
args = SimpleNamespace(aspect=Path(e), plugin=Path(bulk), dashpot_plugin=Path(growing), work=Path(work), mpiexec=mpi)
for ranks in (1,2):
    name = f'frozen-{ranks}'
    run(args, name, 'growing', ranks=ranks, prescribed=True)
    print(measure(args.work/name/'output', mature=False, imposed=True))
PY
```

To use the same A checkpoint as the parent of the A and B continuations, run once more with B and compare the keyed fields, point histories, section histories and balances at the two subsequent accepted clocks.

```sh
c="$t/remesh/from-A"
a="$PWD/build-history-handoff/A/cohesive/remesh"
mkdir -p "$c/output/restart"
cp -r "$a/clean/output/restart/02" "$c/output/restart/02"
sed "s|^set Output directory = .*|set Output directory = $c/output|" "$t/remesh/restart/input.prm" > "$c/input.prm"
(cd "$c" && "$mpi" -np 2 "$e" "$c/input.prm")
python3 -B "$b/compare.py" "$a/clean/output" "$c/output" --continuation 2 3
python3 -B "$b/compare.py" "$a/restart/output" "$c/output" --continuation 2 3
```

To repeat the second-step strain measurement from the saved output, call the same receiving-slab checker directly. The two previous commands using `compare.py` apply the existing keyed continuation tolerances. The additional byte comparison below checks all 124 same-rank A/B physical table files, and all 12 tables from the common-parent continuation, for exact agreement.

```sh
PYTHONPATH="$b/transport" python3 -B - "$PWD/build-history-handoff" <<'PY'
from pathlib import Path
import sys
from repeated import check_repeated

root = Path(sys.argv[1])
for revision in ('A', 'B'):
    for rank_count in (1, 2):
        output = root/revision/'cohesive'/f'receiving-{rank_count}'/'output'
        print(output)
        check_repeated(output, 2)

def tables(output):
    return {p.name: p for prefix in ('fields', 'points', 'sections', 'balance')
            for p in output.glob(f'{prefix}-*.csv')}

for case in ('receiving-1', 'receiving-2', 'frozen-1', 'frozen-2',
             'remesh/clean', 'remesh/retry', 'remesh/restart', 'remesh/from-A'):
    reference = 'remesh/restart' if case == 'remesh/from-A' else case
    a = tables(root/'A/cohesive'/reference/'output')
    b = tables(root/'B/cohesive'/case/'output')
    if not a or a.keys() != b.keys():
        raise ValueError(f'Missing or different frames in {case}')
    for name in sorted(a):
        if a[name].read_bytes() != b[name].read_bytes():
            raise ValueError(f'First differing table: {b[name]}')
    print(f'{case}: {len(a)} identical tables')
PY
```
