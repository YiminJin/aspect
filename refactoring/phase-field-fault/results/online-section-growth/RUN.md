# Reproduce the Stage 19D study

**Checkout.** Local branch `experiment/nodal-cohesive-friction` at
`aead5ac32669f3597b1e12bbc9b7857f28276810` before the planning
commit. Tracked files clean. The initial listing has 191 unrelated
untracked files including the assignment. No upstream edits, push,
cluster job or change to any of the three earlier archives.

### Fast review from the repository root

The offline checker reads the committed compact tables with standard
Python only. It checks the recorded evidence. Rebuilding the physical
fields requires the native archives and commands below.

```sh
set -e
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
e=refactoring/phase-field-fault/results
h=$e/prescribed-curved-growth
r=$e/curved-centroid-audit
f=$e/forced-steering
k=$e/online-section-growth
for p in "$h" "$r" "$f" "$k"
do
  (cd "$p" && sha256sum --quiet -c checksums.sha256)
done
python3 "$f/verify_review.py"
python3 "$k/verify19d.py"
```

### Native reproduction

Use Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 and
the long-index UMFPACK in the library above. One Python process per
history, one numerical thread per process, no MPI or ASPECT execution.
The retained inputs are the grid 3 straight split and positive bend
under the following read-only roots. The neutral reference includes
preparation through 40 µs. The earlier signed observations additionally
read both ±2 MPa paths on both geometries.

```text
build-19-aa6b59673
build-19b2-6d0726bff
build-19c-de4621cb7
```

Our actual run used the following private root. The native pairs, high
brackets, split, rejected diagnostics, immutable inputs listing and
process logs remain there. To reproduce without overwriting the
accepted run, use a fresh ignored root. Each destination is created
once. Use a disposable checkout for regeneration of the compact files.
Timing and native byte hashes can vary on another machine.

```text
build-19d-aead5ac32
```

The following commands use the working environment from the first
block. The complete new histories ran in the order shown. We overlapped
the independent profile observations and comparisons with evolution.
The extra control continuation overlapped the pivot replay. Running
these commands sequentially avoids contention and preserves the same
dependencies. The name of the fork file comes from the candidate's
own final step at the prescribed 28 µs boundary.

```sh
x=$PWD/build-19d-aead5ac32-repeat
mkdir "$x"
mkdir "$x/logs" "$x/mpl"
export MPLCONFIGDIR=$x/mpl
git status --porcelain -uall > "$x/initial"
python3 "$f/throughput.py" | tee "$k/data/throughput.csv"
python3 -u "$k/replay19d.py" > "$x/logs/replay"
python3 -u "$k/campaign19d.py" "$x" rise 28 > "$x/logs/rise"
python3 "$k/profiles19d.py" > "$x/logs/profiles-final"
fork=$(find "$x/rise" -name 'step*.npz' | LC_ALL=C sort | tail -1)
python3 -u "$k/campaign19d.py" "$x" neutral 40 --start "$fork" > "$x/logs/neutral"
python3 -u "$k/campaign19d.py" "$x" plus 40 --start "$fork" > "$x/logs/plus"
python3 -u "$k/campaign19d.py" "$x" flat 8 > "$x/logs/flat"
python3 -u "$k/compare19d.py" "$x" rise neutral plus flat
python3 -u "$k/challenges19d.py" "$x" challenges
python3 -u "$k/challenges19d.py" "$x" extended --continue
python3 -u "$k/passage19d.py" "$x"
python3 -u "$k/bound19d.py" "$x"
python3 -u "$k/retry19d.py" "$x"
python3 -u "$k/pivots19d.py" "$x" rise neutral plus flat
python3 "$k/summarize19d.py" "$x"
python3 "$k/figure19d.py"
python3 "$k/verify19d.py"
(cd "$k" && find . -type f ! -name checksums.sha256 ! -path '*/__pycache__/*' -print0 |
  LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256 &&
  sha256sum --quiet -c checksums.sha256)
```

The fork was `step0270`. The cold tests begin with candidate steps
108, 128, 129, 27, 28 and 87 in their respective branches. These
numbers select recorded controls only. The history driver uses the
physical target list and current decision. Runs include the parent at
time zero and any rejected work. All analysis requires assertions enabled.

### Evidence index

The four compressed CSVs preserve every attempt, physical stage,
allocation event and search. Decisions appear in evaluation order
within each attempt. The last two physical audit rows of a step
record its midpoint and endpoint and duplicate that step's work.
Sum work on endpoints only. The match tables index worst values by
branch, local accepted step, stage, physical time and array index.
An identically zero difference is recorded at its first tie. Native
chains hash the concatenation of the raw SHA-256 digests in sorted
filename order. The 19B and 19B.2 reference initial hashes are also
one-file chains. The +2 reference and all candidate initial hashes
use the direct file digest, following their respective manifests.
Reference fingerprints and candidate fingerprints are separate.

```text
refactoring/phase-field-fault/results/online-section-growth/data/inputs.csv
refactoring/phase-field-fault/results/online-section-growth/data/native.csv
refactoring/phase-field-fault/results/online-section-growth/data/attempts.csv.gz
refactoring/phase-field-fault/results/online-section-growth/data/stages.csv.gz
refactoring/phase-field-fault/results/online-section-growth/data/allocations.csv.gz
refactoring/phase-field-fault/results/online-section-growth/data/decisions.csv.gz
refactoring/phase-field-fault/results/online-section-growth/data/formation.csv
refactoring/phase-field-fault/results/online-section-growth/data/stations.csv
refactoring/phase-field-fault/results/online-section-growth/data/joint.csv
refactoring/phase-field-fault/results/online-section-growth/data/gates.csv
refactoring/phase-field-fault/results/online-section-growth/data/search.csv
refactoring/phase-field-fault/results/online-section-growth/data/cost.csv
refactoring/phase-field-fault/results/online-section-growth/checksums.sha256
```
