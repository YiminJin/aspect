# Morning review · 4B through 6

**Bounded overlap improves the real coupled endpoint on this fixture. Keep it private.** At 64 × 32, the recovered peak drops from 752.69 to 218.28 Pa and the published peak from 504.17 to 73.19 Pa. Both independent overlap solves pass every single-layout physical check. Their published zz and xy fields still fail the cross-rank gate. Keep ordinary transport in production. The shared Newton change is ready for review independently.

| Stage and decision | Tested domain and evidence | Cost | First open point |
|---|---|---|---|
| [4B · Physical pass, MPI fail](4b/README.md) | One 45° frozen cohesive step. 96 signed stations, order six, 60 mm translation. Both methods and layouts at 64 × 32 and 128 × 64 for 10 ms, also 64 × 32 at 8 ms | Original two-rank DG 7.74 s vs overlap 7.10 s, 60 vs 59 FGMRES iterations, about 530 MiB peak per rank | Overlap still misses 9 zz and 32 xy points. Common correction clears them, tighter linear solve does not |
| [4C · Accept the consolidation](4c/README.md) | Selected trial errors travel with selected fields in both Newton callers. Full Release suite passed, 98/98 history CSVs identical, 12/13 CTests with existing pressure statistics difference | Saves one cohesive assembly on noninitial convergence, retains recovery and solve counts | Same translated Picard floor, same sharp DG failures and pressure_constraint difference. No new mismatch |
| [5 · Startup passes](5/README.md) | Fresh balanced BP3-QD crop, 60°, 2750 cells, 16 IDs, initialization plus four steps to 9686.470 s. Step-2 restart identical. Minimum raw 49.997551 MPa across controls. No cuts | Free two-rank 17.60 s, serial 23.36 s. Four Newton corrections per positive step | Local interval only. The physical 40 km creep transition lies outside this crop. ID 10 and all-creeping inputs test reactions separately |
| [6 · Control discriminates](6/README.md) | Four fixed meshes. Equilibrated zero-load schedule difference ≤3.1e−15. Supercritical one-step peak .319525 vs .32 continuum on the finest mesh, pair difference .02759 near edges | 60 stage replays, .115 to 2.92 s per mesh on one rank | History and energy at new or lost support. Local activation alone cannot establish tip advance |

![Peak errors and changes in mechanical and surface energy](4b/legs.png)

Original 64 × 32 experiment, 6 m/s for 10 ms. Left, maximum stress error against each clock's reference. Right, mechanical storage change corrected for inlet and outlet flux, alongside discrete surface change on the two rigid legs. Projection and bounded reconstruction change gradients and jumps even at conserved phase mass. The surface change is numerical inventory. [Full ledger](4b/storage.csv) and [costs and checker exits](4b/cases.csv). The finer mesh reverses the ranking of the recovered peaks, 92.72 Pa DG vs 136.94 Pa overlap, while the published comparison still favors overlap. This is insufficient evidence for a general transport replacement.

**First decision for the author.** Before adding coupled growth, specify how recoverable shear and energy are supplied or released as support changes. At fixed nonzero shear the local storage diverges as excess compliance vanishes. An unloaded new point, a transfer from existing material and an unloading rule on disappearing support entail different balances. No such rule was selected. The MPI failure needs numerical investigation under the existing gate. It requires no change of physical model or tolerance. A next independent investigation could isolate accumulation of the constrained load by physical row before the correction solve.

**Limits and deferrals.** The reverse-motion fix is confined to the Python departure reference. The private translation rejected a nonuniform second step. The supported restart evidence uses ordinary transport. Mixed transport orders were unnecessary after passing the single-layout physical checks. Common-vector and tighter-solve controls completed the planned partition diagnosis. No private small direct transport reference, variable-flow qualification, curved-cell/AMR remap, full earthquake cycle, new support law, autonomous growth, granite or regional run. No production transport, constitutive, tolerance or reference-output changes.

## Review order

| Local commits | Scope |
|---|---|
| 64704cced | Reverse-inflow regression and Python reference repair |
| 37841296e, 7e544b048 | Private two-leg harness, measurements and figure |
| e15225580, e996f3820 | Only production edit and its verification. Start at FaultNewton::Callbacks and iterate, then read the two callers in the [guide](../../IMPLEMENTATION.md) |
| e8cfa3c13 | Fresh crop, tensor observation and station checks |
| 7dac0cd68 | Fixed-section obstacle, derivatives and replay |

## Reproduce or resume

Started 2026-12-14 07:53 UTC on experiment/nodal-cohesive-friction at c5a7a9e8a70b8d277efa0eb50eae9f50ca377c4d. Deadline 14:53 UTC. Finished early. Clean tracked start and 112 pre-existing untracked files retained. One writer, at most four local workers and one numerical thread per rank. [Checkpoints](PROGRESS.md). ASPECT 3.1.0 Release, deal.II 9.6.2, Open MPI 5.0.6, GCC 12.4.0, pilot compiler /usr/bin/g++ 16.2.1. The banner b67c17095 predates this SDK. The executable, pilot and both section probes matched the [Stage 4A checksums and build recipe](../equation-contracts/REPRODUCE.md). The 4C and later links include the modified sources. No old event checkpoints.

Start in Bash at the worktree root. Use the same setup for the commands in each stage note.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
e=$PWD/refactoring/phase-field-fault/results
g=$e/overnight-4b-to-6
three=$e/moving-profiles
a=$e/equation-contracts
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
export PYTHONPATH=$PWD/benchmarks/growing_fault/nodal_friction:$three/production:$three:$a:$g/4b
sha256sum "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so" \
  build-transverse/first/probe build-stationary-sections/link/probe
~~~

**Next command for review** uses the retained local observations while scratch is available. It repeats the physical reconstruction and the raw BP3 and phase checks without launching a solve. The comparisons require the same numbers, including recorded timings, as the review tables.

~~~bash
w=/tmp/overnight-c5a7a9e8a
out=$(mktemp -d /tmp/overnight-review-XXXXXXXX)
mkdir "$out"/{4b,5,6}
python3 -B "$g/4b/departure.py"
python3 -B "$g/4b/verify.py" "$w" "$out/4b"
python3 -B "$g/5/check.py" "$w" "$out/5"
python3 -B "$g/6/section.py" "$w" "$out/6" verify
for stage in 4b 5 6; do
  for file in "$g/$stage/"*.csv; do cmp "$file" "$out/$stage/$(basename "$file")"; done
done
~~~

For new numerical runs set `w=$(mktemp -d /tmp/fault-pilot-XXXXXXXX)`. Follow the linked notes in order. For exact 4B reproduction use a separate checkout and matched build at 7e544b048, which includes the final 4B checker and predates the Newton edit. For 4C–6 use the final checkout with a fresh scratch destination and rerun the SDK controls there. Figure scripts read the adjacent archived CSVs. The original scratch directory (about 5.4 GiB) contains binaries, failed guard cases and native arrays, excluded from git. No live jobs, remote submissions or publishing.
