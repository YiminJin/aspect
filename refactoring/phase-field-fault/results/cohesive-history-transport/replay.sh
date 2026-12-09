#!/usr/bin/env bash
# Run from the worktree root with the single-thread ASPECT environment loaded.
# The loaded/band verifiers exit nonzero if any material-label check fails.
set -eu -o pipefail
e=$(realpath "$1")
g=$(realpath "$2")
parcel=$(realpath "$3")
bulk=$(realpath "$4")
probe=$(realpath "$5")
w=$(realpath -m "$6")
mpi=$(realpath "$7")
r=$(dirname "$(realpath "$0")")
seed=$(realpath "${8:-build-seed-job1}")
mkdir "$w"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$e" --test > "$w/unit.log" 2>&1
failure=0
for n in 8 16; do
  solver=direct
  if (( n==16 )); then solver='distributed Krylov'; fi
  python3 -B "$r/translation.py" "$e" "$g" "$probe/libloaded_parcel.release.so" "$w/rigid-$n" --cells "$n" --solver "$solver" > "$w/rigid-$n.log" 2>&1 || failure=1
done
python3 -B "$r/band.py" "$e" "$g" "$probe/libloaded_parcel.release.so" "$w/band" > "$w/band.log" 2>&1 || failure=1
python3 -B "$r/band.py" "$e" "$g" "$probe/libloaded_parcel.release.so" "$w/evolving" --evolving "$w/band/output" > "$w/evolving.log" 2>&1
python3 -B "$r/limits.py" "$e" "$w/rigid-8/case.prm" "$w/band/output" "$w/limits" > "$w/limits.log" 2>&1
python3 -B "$r/translation.py" "$e" "$g" "$probe/libloaded_parcel.release.so" "$w/gradient" --cells 16 --solver 'distributed Krylov' --gradient .1 > "$w/gradient.log" 2>&1 || failure=1
python3 -B "$r/tail.py" "$e" "$g" "$probe/libcohesive_parent_probe.release.so" "$w/tails" > "$w/tails.log" 2>&1
for history in constant hold; do
  for n in 1 2; do
    layout=(--ranks "$n" --mpi "$mpi")
    if (( n==2 )); then layout+=(--solver 'distributed Krylov'); fi
    python3 -B "$r/../seed-equilibrium/control.py" "$e" "$g" "$w/$history-$n" --history "$history" --dt .00125 --seed "$seed/seed.txt" "${layout[@]}"
  done
done
for s in clean tail100; do
  python3 -B "$r/../seed-equilibrium/control.py" "$e" "$g" "$w/$s" --history constant --dt .00125 --seed "$seed/$s.txt"
done
python3 -B "$r/candidate.py" "$w" > "$w/scientific.log"
for n in 1 2; do
  MPIEXEC="$mpi" python3 -B benchmarks/growing_fault/transport/run.py "$e" "$parcel" "$w/slab-$n" --steps 3 --ranks "$n" > "$w/slab-$n.log"
done
for experiment in positive remesh; do
  python3 -B "$r/../transport-all-faults/lifecycle.py" "$e" "$g" "$w/lifecycle-$experiment" "--$experiment" --ranks 2 --mpiexec "$mpi" > "$w/lifecycle-$experiment.log"
done
frozen="$PWD/build-crack-czm/rows/frozen-czm"
PYTHONPATH="$frozen/input:$PWD/benchmarks/growing_fault/formed_reduction" python3 -B "$frozen/check.py" "$e" "$bulk" "$g" "$w/frozen" "$mpi" > "$w/frozen.log"
python3 -B "$r/labels.py" "$w/rigid-8/output" "$w/translation.png" > "$w/labels.log"
python3 -B "$r/continuation.py" "$e" "$w" "$PWD/build-crack-czm/restart-final-one/resume-legacy" "$mpi" > "$w/continuation.log"
mkdir "$w/prepared-probe"
python3 - "$w" "$probe" <<'PYINPUT'
from pathlib import Path
import sys
w,probe=map(Path,sys.argv[1:])
src=w/'constant-1'
dest=w/'prepared-probe'
deck=(src/'case.prm').read_text().replace(str(src/'output'),str(dest/'output'))
deck=deck.replace('libgrowing_fault_checks.release.so','libgrowing_fault_checks.release.so, '+str(probe/'libcohesive_parent_probe.release.so'))
deck=deck.replace('phase field fault history, returned phase rows','phase field fault history, returned phase rows, cohesive parent probe')
(dest/'case.prm').write_text(deck)
PYINPUT
"$e" "$w/prepared-probe/case.prm" > "$w/prepared-probe/run.log" 2>&1
python3 -B "$r/candidate.py" --receiver "$w/prepared-probe/output" > "$w/prepared-probe.log"
exit "$failure"
