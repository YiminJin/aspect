#!/usr/bin/env bash
# From the worktree root, after loading the ASPECT build and MPI environment.
set -eu
exe=$(realpath "$1")
plugin=$(realpath "$2")
mpi=$(realpath "$3")
out=$(realpath -m "$4")
mkdir "$out"
pilot=$(dirname "$(realpath "$0")")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
for n in 1 2; do
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/A-$n" --mode operator --ranks "$n" --mpi "$mpi"
done
run() {
  local name=$1
  shift
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/$name" --mpi "$mpi" "$@"
}
run static --mode static
run static-2 --mode static --ranks 2
run static-high --mode static --order 10
run moving-1 --mode moving
run moving-2 --mode moving --ranks 2
run moving-fine --mode moving --cells 64 --ranks 2
run rigid-1 --mode rigid
run retry-2 --mode moving --ranks 2 --retry
python3 -B "$pilot/check.py" "$out" "$out/report"
